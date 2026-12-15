// Copyright 2026 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Python module for weight sync from the tensors of another framework, such as
// PyTorch CUDA tensors, through DLPack.
//
// The module links neither a machine learning framework nor a PJRT plugin. A
// tensor reaches it as a DLPack capsule, and the device is reached through the
// PJRT C API of a plugin that the process provides.

#include <Python.h>
#include <dlfcn.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "nanobind/nanobind.h"
#include "nanobind/stl/optional.h"
#include "nanobind/stl/string.h"
#include "nanobind/stl/unique_ptr.h"
#include "nanobind/stl/unordered_map.h"
#include "nanobind/stl/variant.h"
#include "nanobind/stl/vector.h"
#include "absl/base/attributes.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "dlpack/dlpack.h"
#include "xla/future.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_common.h"
#include "tpu_sync/core/raw_transfer_core.h"
#include "tpu_sync/frameworks/dlpack/dlpack_buffer.h"
#include "tpu_sync/frameworks/dlpack/dlpack_compat.h"
#include "tpu_sync/weight_sync/weight_synchronizer_base.h"

namespace nb = nanobind;

namespace tpu_raiden::dlpack {
namespace {

using ::tpu_raiden::weight_sync::WeightSynchronizerBase;

constexpr char kDLPackCapsuleName[] = "dltensor";
// A consumer renames the capsule to this after it takes the tensor, so the
// capsule does not release the tensor again.
constexpr char kUsedDLPackCapsuleName[] = "used_dltensor";

void ThrowIfError(const absl::Status& status) {
  if (!status.ok()) {
    throw std::runtime_error(status.ToString());
  }
}

template <typename T>
T ValueOrThrow(absl::StatusOr<T> value) {
  ThrowIfError(value.status());
  return std::move(value).value();
}

constexpr int kMaxPort = 65535;

void ValidatePort(std::optional<int> port, const char* name) {
  if (port.has_value() && (*port < 0 || *port > kMaxPort)) {
    throw std::invalid_argument(absl::StrCat(name, " must be between 0 and ",
                                             kMaxPort, ", got ", *port));
  }
}

void ValidateParallelism(int parallelism) {
  if (parallelism <= 0) {
    throw std::invalid_argument(
        absl::StrCat("parallelism must be positive, got ", parallelism));
  }
}

void ValidateGlobalShardIndices(
    const std::optional<std::vector<int64_t>>& global_shard_indices,
    size_t num_shards) {
  if (global_shard_indices.has_value() &&
      global_shard_indices->size() != num_shards) {
    throw std::invalid_argument(absl::StrCat(
        "global_shard_indices length (", global_shard_indices->size(),
        ") must match num_shards (", num_shards, ")"));
  }
}

// Restores the CUDA context of the calling thread when it goes out of scope.
// The CUDA PJRT plugin can make a GPU current on the calling thread and leave
// it current, for example when it opens the GPUs or maps host memory for DMA.
// This would change PyTorch's current device, and PyTorch only exports tensors
// of the current device. So every entry point of this module that calls into
// PJRT keeps the context. The CUDA driver functions are looked up only
// if the process has loaded the driver, so the module links no CUDA library.
class CudaContextRestorer {
 public:
  // CFI cannot check calls through function pointers from dlsym.
  ABSL_ATTRIBUTE_NO_SANITIZE_CFI CudaContextRestorer() {
    if (Load() && get_current_(&context_) != 0) {
      context_ = nullptr;
    }
  }

  // `context_` is null if no context was current, and then none is left
  // current.
  ABSL_ATTRIBUTE_NO_SANITIZE_CFI ~CudaContextRestorer() {
    if (Load()) set_current_(context_);
  }

  CudaContextRestorer(const CudaContextRestorer&) = delete;
  CudaContextRestorer& operator=(const CudaContextRestorer&) = delete;

 private:
  // Finds the driver functions if the driver is loaded in the process.
  bool Load() {
    if (get_current_ != nullptr && set_current_ != nullptr) return true;
    void* driver = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
    if (driver == nullptr) return false;
    get_current_ =
        reinterpret_cast<GetCurrent>(dlsym(driver, "cuCtxGetCurrent"));
    set_current_ =
        reinterpret_cast<SetCurrent>(dlsym(driver, "cuCtxSetCurrent"));
    // Drops the reference from dlopen. The process keeps the driver loaded.
    dlclose(driver);
    return get_current_ != nullptr && set_current_ != nullptr;
  }

  // CUresult cuCtxGetCurrent(CUcontext*) and cuCtxSetCurrent(CUcontext).
  using GetCurrent = int (*)(void**);
  using SetCurrent = int (*)(void*);
  GetCurrent get_current_ = nullptr;
  SetCurrent set_current_ = nullptr;
  void* context_ = nullptr;
};

// A PJRT client of a plugin. The plugin is loaded from the shared library at
// `library_path`, or, without a path, has to be registered in the process
// under `plugin_name` already.
struct PjrtClient {
  PjrtClient(
      const std::string& plugin_name,
      const std::optional<std::string>& library_path,
      const std::unordered_map<std::string, xla::PjRtValueType>& options) {
    CudaContextRestorer restore_cuda_context;
    client = ValueOrThrow(
        CreatePjRtClient(plugin_name, library_path,
                         absl::flat_hash_map<std::string, xla::PjRtValueType>(
                             options.begin(), options.end())));
  }

  ~PjrtClient() {
    CudaContextRestorer restore_cuda_context;
    client.reset();
  }

  std::shared_ptr<xla::PjRtClient> client;
};

// A weight synchronizer with the views and the client that it uses.
//
// `FromTensors` and `HostOnly` take the same endpoint arguments as the
// synchronizer of the torch module. A Raiden controller drives the
// synchronizer through `listener_port` and plans the transfer from
// `global_shard_indices`, the global index of each local shard.
// TODO(b/592773664): Group the endpoint arguments in a struct if more of them
// are added. Once a PJRT buffer is a first-class Raiden handle, configure the
// endpoint in one place for all modules instead.
class DLPackWeightSynchronizer {
 public:
  // `layers[l][s]` is shard `s` of layer `l`: a DLPack capsule, or an object
  // with a `__dlpack__()` method that returns one.
  static std::unique_ptr<DLPackWeightSynchronizer> FromTensors(
      const PjrtClient& client,
      const std::vector<std::vector<nb::object>>& layers,
      std::optional<int> local_port, std::optional<int> listener_port,
      int parallelism, std::optional<std::string> bind_ip,
      std::optional<std::vector<int64_t>> global_shard_indices) {
    ValidatePort(local_port, "local_port");
    ValidatePort(listener_port, "listener_port");
    ValidateParallelism(parallelism);
    if (layers.empty()) {
      throw std::invalid_argument("layers must not be empty");
    }
    const size_t num_shards = layers[0].size();
    for (size_t layer_idx = 0; layer_idx < layers.size(); ++layer_idx) {
      if (layers[layer_idx].empty()) {
        throw std::invalid_argument(
            absl::StrCat("layer ", layer_idx, " has no shards"));
      }
      if (layers[layer_idx].size() != num_shards) {
        throw std::invalid_argument(
            absl::StrCat("layer ", layer_idx, " has ", layers[layer_idx].size(),
                         " shards, expected ", num_shards));
      }
    }
    ValidateGlobalShardIndices(global_shard_indices, num_shards);
    auto result = std::make_unique<DLPackWeightSynchronizer>();
    result->client_ = client.client;
    std::vector<std::vector<raiden::RaidenBufferHandle>> handles;
    handles.reserve(layers.size());
    for (const std::vector<nb::object>& layer : layers) {
      std::vector<raiden::RaidenBufferHandle>& shard_handles =
          handles.emplace_back();
      for (const nb::object& tensor : layer) {
        result->views_.push_back(View(result->client_.get(), tensor));
        shard_handles.push_back(ValueOrThrow(
            raiden::RaidenBufferHandle::Acquire(result->views_.back().get())));
      }
    }
    result->base_ = ValueOrThrow(WeightSynchronizerBase::Create(
        handles, local_port, /*external_host_ptrs=*/std::nullopt,
        /*unsafe_skip_buffer_lock=*/false, parallelism, listener_port,
        std::move(bind_ip)));
    result->ConfigureShardIndices(std::move(global_shard_indices));
    return result;
  }

  // A synchronizer with host memory only, such as the receiving side of a
  // test. `slice_byte_size` is the size of one shard, for all layers or per
  // layer.
  static std::unique_ptr<DLPackWeightSynchronizer> HostOnly(
      size_t num_layers, size_t num_shards,
      std::variant<size_t, std::vector<size_t>> slice_byte_size,
      std::optional<int> local_port, std::optional<int> listener_port,
      int parallelism, std::optional<std::string> bind_ip,
      std::optional<std::vector<int64_t>> global_shard_indices) {
    ValidatePort(local_port, "local_port");
    ValidatePort(listener_port, "listener_port");
    ValidateParallelism(parallelism);
    ValidateGlobalShardIndices(global_shard_indices, num_shards);
    std::vector<size_t> slice_byte_sizes;
    if (std::holds_alternative<size_t>(slice_byte_size)) {
      slice_byte_sizes.assign(num_layers, std::get<size_t>(slice_byte_size));
    } else {
      slice_byte_sizes =
          std::get<std::vector<size_t>>(std::move(slice_byte_size));
      if (slice_byte_sizes.size() != num_layers) {
        throw std::invalid_argument(
            absl::StrCat("slice_byte_size length (", slice_byte_sizes.size(),
                         ") must match num_layers (", num_layers, ")"));
      }
    }
    auto result = std::make_unique<DLPackWeightSynchronizer>();
    result->base_ = ValueOrThrow(WeightSynchronizerBase::Create(
        num_layers, num_shards, std::move(slice_byte_sizes), local_port,
        /*host_blocks_to_allocate=*/1, parallelism, listener_port,
        std::move(bind_ip)));
    result->ConfigureShardIndices(std::move(global_shard_indices));
    return result;
  }

  ~DLPackWeightSynchronizer() {
    CudaContextRestorer restore_cuda_context;
    // The synchronizer refers to the views, and the views to the client.
    base_.reset();
    views_.clear();
    client_.reset();
  }

  WeightSynchronizerBase& base() { return *base_; }
  const WeightSynchronizerBase& base() const { return *base_; }

 private:
  void ConfigureShardIndices(
      std::optional<std::vector<int64_t>> global_shard_indices) {
    std::vector<int> local_shard_indices(base_->num_shards());
    std::iota(local_shard_indices.begin(), local_shard_indices.end(), 0);
    base_->SetLocalShardIndices(std::move(local_shard_indices));
    if (global_shard_indices.has_value()) {
      ValidateGlobalShardIndices(global_shard_indices, base_->num_shards());
      base_->SetGlobalShardIndices(*std::move(global_shard_indices));
    }
  }

  static std::unique_ptr<xla::PjRtBuffer> View(xla::PjRtClient* client,
                                               const nb::object& tensor) {
    nb::object capsule = tensor;
    if (!PyCapsule_CheckExact(capsule.ptr())) {
      nb::object exported = tensor;
      // PyTorch does not export a tensor that requires gradient, such as a
      // model parameter. The detached tensor shares the memory, so the view
      // still sees in-place updates.
      if (nb::hasattr(tensor, "requires_grad") &&
          nb::cast<bool>(tensor.attr("requires_grad")) &&
          nb::hasattr(tensor, "detach")) {
        exported = tensor.attr("detach")();
      }
      capsule = exported.attr("__dlpack__")();
    }
    if (!PyCapsule_IsValid(capsule.ptr(), kDLPackCapsuleName)) {
      throw std::invalid_argument(
          absl::StrCat("Expected a DLPack capsule named \"", kDLPackCapsuleName,
                       "\" that has not been consumed"));
    }
    auto* managed = static_cast<DLManagedTensor*>(
        PyCapsule_GetPointer(capsule.ptr(), kDLPackCapsuleName));
    // Marks the capsule as used before the view takes the tensor, so the
    // capsule and the view never both release it.
    if (PyCapsule_SetName(capsule.ptr(), kUsedDLPackCapsuleName) != 0) {
      throw nb::python_error();
    }
    absl::StatusOr<std::unique_ptr<xla::PjRtBuffer>> view =
        PjRtBufferFromDLPack(client, managed);
    if (!view.ok()) {
      // On error the tensor is not taken, so the capsule releases it again.
      PyCapsule_SetName(capsule.ptr(), kDLPackCapsuleName);
      ThrowIfError(view.status());
    }
    return *std::move(view);
  }

  std::shared_ptr<xla::PjRtClient> client_;
  std::vector<std::unique_ptr<xla::PjRtBuffer>> views_;
  std::unique_ptr<WeightSynchronizerBase> base_;
};

}  // namespace

NB_MODULE(_tpu_raiden_dlpack, m) {
  nb::class_<PjrtClient>(m, "PjrtClient")
      .def(nb::init<
               const std::string&, const std::optional<std::string>&,
               const std::unordered_map<std::string, xla::PjRtValueType>&>(),
           nb::arg("plugin_name"), nb::arg("library_path") = nb::none(),
           nb::arg("options") =
               std::unordered_map<std::string, xla::PjRtValueType>(),
           "Creates a client of the PJRT plugin `plugin_name` with the "
           "plugin's create `options`. With `library_path`, first loads the "
           "plugin from that shared library; without it, the plugin has to "
           "be registered in the process already. A plugin name can only be "
           "loaded from one library path in a process.")
      .def_prop_ro("platform_name", [](const PjrtClient& self) {
        return std::string(self.client->platform_name());
      });

  nb::class_<DLPackWeightSynchronizer>(m, "WeightSynchronizer")
      .def_static(
          "from_tensors", &DLPackWeightSynchronizer::FromTensors,
          nb::arg("client"), nb::arg("layers"),
          nb::arg("local_port") = nb::none(),
          nb::arg("listener_port") = nb::none(), nb::arg("parallelism") = 1,
          nb::arg("bind_ip") = nb::none(),
          nb::arg("global_shard_indices") = nb::none(),
          nb::call_guard<CudaContextRestorer>(),
          "Creates a sender-only synchronizer whose device buffers are views "
          "of `layers[layer][shard]`, each a DLPack capsule or an object with "
          "`__dlpack__()`. The tensors must be on a device of `client` and "
          "contiguous. Any writes to them must finish before starting a push "
          "or controller transfer (for example after "
          "`torch.cuda.synchronize()`), and the tensors must not be written "
          "until the transfer completes. A tensor that requires gradient is "
          "read through `detach()`. With `listener_port`, a Raiden controller "
          "can drive the synchronizer; register its variables with "
          "`untiled=True` (or pass `skip_tiling={layer: False, ...}` to "
          "`start_transfer`) because GPU tensors are row-major rather than "
          "TPU-tiled. `global_shard_indices` gives the global index of each "
          "local shard.")
      .def_static(
          "host_only", &DLPackWeightSynchronizer::HostOnly,
          nb::arg("num_layers"), nb::arg("num_shards"),
          nb::arg("slice_byte_size"), nb::arg("local_port") = nb::none(),
          nb::arg("listener_port") = nb::none(), nb::arg("parallelism") = 1,
          nb::arg("bind_ip") = nb::none(),
          nb::arg("global_shard_indices") = nb::none(),
          nb::call_guard<CudaContextRestorer>(),
          "Creates a synchronizer with host memory only. `slice_byte_size` "
          "is the size of one shard, for all layers or per layer.")
      .def_prop_ro("local_port",
                   [](DLPackWeightSynchronizer& self) {
                     return self.base().local_port();
                   })
      .def_prop_ro("listener_port",
                   [](DLPackWeightSynchronizer& self) {
                     return self.base().listener_port();
                   })
      .def(
          "wait_for_transfer_completion",
          [](DLPackWeightSynchronizer& self, std::optional<uint64_t> uuid) {
            ThrowIfError(
                self.base().WaitForTransferCompletion(uuid.value_or(0)));
          },
          nb::arg("uuid") = nb::none(),
          nb::call_guard<nb::gil_scoped_release, CudaContextRestorer>(),
          "Waits until the transfer `uuid` (or any transfer when `None`) "
          "has arrived.")
      .def(
          "push_weights",
          [](DLPackWeightSynchronizer& self,
             const std::vector<std::string>& peers) {
            ThrowIfError(self.base().PushWeights(peers));
          },
          nb::arg("peers"),
          nb::call_guard<nb::gil_scoped_release, CudaContextRestorer>(),
          "Copies the weights from the device and pushes them to `peers` "
          "(\"ip:port\" of the receivers).")
      .def(
          "host_buffer",
          [](const DLPackWeightSynchronizer& self, size_t layer_idx,
             size_t shard_idx) {
            xla::Future<absl::Span<const uint8_t>> future =
                self.base().GetHostBufferWithLocalIndex(layer_idx, shard_idx);
            absl::StatusOr<absl::Span<const uint8_t>> buffer;
            {
              nb::gil_scoped_release release;
              buffer = std::move(future).Await();
            }
            absl::Span<const uint8_t> span = ValueOrThrow(std::move(buffer));
            return nb::bytes(reinterpret_cast<const char*>(span.data()),
                             span.size());
          },
          nb::arg("layer_idx") = 0, nb::arg("shard_idx") = 0,
          "Returns a copy of the host staging buffer of one local shard.");
}

}  // namespace tpu_raiden::dlpack

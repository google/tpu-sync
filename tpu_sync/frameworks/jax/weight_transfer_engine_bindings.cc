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

#include "tpu_sync/frameworks/jax/weight_transfer_engine_bindings.h"

#include <Python.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/cleanup/cleanup.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>  // IWYU pragma: keep
#include <nanobind/stl/pair.h>  // IWYU pragma: keep
#include <nanobind/stl/string.h>  // IWYU pragma: keep
#include <nanobind/stl/tuple.h>  // IWYU pragma: keep
#include <nanobind/stl/unique_ptr.h>  // IWYU pragma: keep
#include <nanobind/stl/vector.h>  // IWYU pragma: keep
#include "tpu_sync/common/control_pipe/control_pipe_types.h"
#include "tpu_sync/weight_sync/host_staging_store.h"
#include "tpu_sync/weight_sync/weight_transfer_engine.h"

namespace nb = ::nanobind;

namespace tpu_raiden::jax {
namespace {

using ::tpu_raiden::weight_sync::HostStagingStore;
using ::tpu_raiden::weight_sync::WeightTransferEngine;

using ConstByteArray =
    nb::ndarray<const uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using MutableByteArray =
    nb::ndarray<uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

void ThrowIfError(const absl::Status& status) {
  if (!status.ok()) {
    throw std::runtime_error(status.ToString());
  }
}

template <typename T>
T ValueOrThrow(absl::StatusOr<T> result) {
  ThrowIfError(result.status());
  return *std::move(result);
}

// Keeps a Python object alive and reacquires the GIL before destroying it from
// C++ threads or after nb::gil_scoped_release.
std::shared_ptr<nb::object> MakeGilSafeObject(nb::object obj) {
  return std::shared_ptr<nb::object>(
      new nb::object(std::move(obj)), [](nb::object* held) {
        if (Py_IsInitialized()) {
          nb::gil_scoped_acquire gil;
          delete held;
        }
      });
}

absl::StatusOr<WeightTransferEngine::Options> BuildEngineOptions(
    int data_port, int control_port,
    const std::optional<std::string>& control_backend,
    std::string transfer_plan_holder) {
  WeightTransferEngine::Options options;
  options.data_port = data_port;
  options.control_port = control_port;
  options.transfer_plan_holder = std::move(transfer_plan_holder);
  if (control_backend.has_value()) {
    std::optional<ControlPipeBackendType> backend =
        ParseControlPipeBackendType(*control_backend);
    if (!backend.has_value() || *backend != ControlPipeBackendType::kGrpc) {
      return absl::InvalidArgumentError(
          absl::StrCat("Unsupported control_backend '", *control_backend,
                       "'; only 'grpc' is supported"));
    }
    ControlPipeConfig pipe_config;
    pipe_config.backend_type = *backend;
    pipe_config.allow_legacy_framing = false;
    options.control_pipe_config = std::move(pipe_config);
  }
  return options;
}

struct ShardView {
  size_t buffer_idx = 0;
  uint32_t shard_idx = 0;
  const uint8_t* data = nullptr;
  size_t size = 0;
};

struct InstallTargetState {
  absl::Mutex mu;
  bool shut_down ABSL_GUARDED_BY(mu) = false;
  // Install callbacks snapshot this shared_ptr before releasing |mu| and
  // acquiring the GIL, so neither lock is ever held while acquiring the other.
  std::shared_ptr<nb::object> callback ABSL_GUARDED_BY(mu);
};

// Guards a borrowed HostStagingStore* for the duration of a single install
// callback so even a callback-spawned thread cannot read staging after return.
struct ScopedStaging {
  explicit ScopedStaging(const HostStagingStore* store) : staging(store) {}

  absl::Mutex mu;
  const HostStagingStore* staging ABSL_GUARDED_BY(mu);
};

class JaxWeightTransferEngine {
 public:
  static std::unique_ptr<JaxWeightTransferEngine> Create(
      const std::vector<size_t>& buffer_shard_byte_sizes, size_t num_shards,
      int data_port, int control_port,
      std::optional<std::string> control_backend,
      std::string transfer_plan_holder) {
    WeightTransferEngine::Options options = ValueOrThrow(BuildEngineOptions(
        data_port, control_port, control_backend,
        std::move(transfer_plan_holder)));

    nb::gil_scoped_release release;
    std::shared_ptr<HostStagingStore> host_staging =
        ValueOrThrow(HostStagingStore::CreateAllocated(buffer_shard_byte_sizes,
                                                       num_shards));

    auto install_target = std::make_shared<InstallTargetState>();
    options.install_weights_callback =
        [install_target](uint64_t uuid,
                         const HostStagingStore& staging) -> absl::Status {
      std::shared_ptr<nb::object> callback;
      {
        absl::MutexLock lock(install_target->mu);
        if (install_target->callback == nullptr) {
          return absl::FailedPreconditionError(
              "No destination weights bound on WeightTransferEngine; call "
              "bind_weights() before InstallWeights");
        }
        callback = install_target->callback;
      }
      if (!Py_IsInitialized()) {
        return absl::FailedPreconditionError(
            "Python interpreter is shutting down");
      }

      auto scoped = std::make_shared<ScopedStaging>(&staging);
      // Declared before |gil| so the GIL is released before locking scoped->mu.
      absl::Cleanup invalidate = [scoped]() {
        absl::MutexLock lock(scoped->mu);
        scoped->staging = nullptr;
      };

      absl::Status status;
      {
        nb::gil_scoped_acquire gil;
        nb::object copy_from_staging = nb::cpp_function(
            [scoped](size_t buffer_idx, uint32_t shard_idx,
                     MutableByteArray dst) {
              uint8_t* dst_ptr = dst.data();
              const size_t dst_size = dst.size();
              nb::gil_scoped_release copy_release;
              absl::MutexLock lock(scoped->mu);
              if (scoped->staging == nullptr) {
                throw std::runtime_error(
                    "Staging reader is only valid during the install callback");
              }
              absl::Span<const uint8_t> src = ValueOrThrow(
                  scoped->staging->GetBuffer(buffer_idx, shard_idx));
              if (dst_size != src.size()) {
                throw std::runtime_error(absl::StrCat(
                    "buffer ", buffer_idx, " shard ", shard_idx,
                    ": destination byte size ", dst_size,
                    " does not match host staging slot size ", src.size()));
              }
              if (dst_size > 0) {
                std::memcpy(dst_ptr, src.data(), dst_size);
              }
            },
            nb::arg("buffer_idx"), nb::arg("shard_idx"),
            nb::arg("dst").noconvert());
        try {
          (*callback)(uuid, copy_from_staging);
        } catch (const std::exception& e) {
          status = absl::InternalError(e.what());
        }
        copy_from_staging.reset();
        callback.reset();
      }
      return status;
    };

    std::unique_ptr<WeightTransferEngine> engine = ValueOrThrow(
        WeightTransferEngine::Create(std::move(host_staging),
                                     std::move(options)));
    return std::unique_ptr<JaxWeightTransferEngine>(
        new JaxWeightTransferEngine(std::move(install_target),
                                    std::move(engine)));
  }

  ~JaxWeightTransferEngine() {
    if (Py_IsInitialized() && PyGILState_Check()) {
      nb::gil_scoped_release release;
      Shutdown();
    } else {
      Shutdown();
    }
  }

  JaxWeightTransferEngine(const JaxWeightTransferEngine&) = delete;
  JaxWeightTransferEngine& operator=(const JaxWeightTransferEngine&) = delete;

  std::pair<int, int> Start() {
    WeightTransferEngine::BoundPorts ports = ValueOrThrow(engine_->Start());
    return {ports.data_port, ports.control_port};
  }

  void Shutdown() {
    if (engine_ != nullptr) {
      engine_->Shutdown();
    }
    std::shared_ptr<nb::object> old_callback;
    if (install_target_ != nullptr) {
      absl::MutexLock lock(install_target_->mu);
      install_target_->shut_down = true;
      old_callback = std::move(install_target_->callback);
    }
    old_callback.reset();
  }

  // Copies caller-provided host byte arrays into HostStagingStore via
  // WeightTransferEngine::StageWeights, marking each tensor ready once its
  // listed shards are copied. |owner| keeps all source buffers alive until
  // return. Called with the GIL held.
  void StageBuffers(
      uint64_t uuid,
      const std::vector<std::tuple<size_t, uint32_t, ConstByteArray>>& shards,
      nb::object owner) {
    std::vector<ShardView> views;
    views.reserve(shards.size());
    for (const auto& [buffer_idx, shard_idx, arr] : shards) {
      views.push_back(ShardView{
          .buffer_idx = buffer_idx,
          .shard_idx = shard_idx,
          .data = arr.data(),
          .size = arr.size(),
      });
    }

    absl::Status status;
    {
      nb::gil_scoped_release release;
      {
        absl::MutexLock lock(install_target_->mu);
        if (install_target_->shut_down) {
          status = absl::FailedPreconditionError(
              "WeightTransferEngine has been shut down");
        }
      }
      // Pre-validate against the immutable, lock-free slot geometry before
      // calling StageWeights() so invalid arguments do not reset or fail a
      // previously staged epoch.
      std::vector<absl::Span<uint8_t>> dsts;
      std::vector<size_t> remaining;
      if (status.ok()) {
        std::shared_ptr<HostStagingStore> host_staging =
            engine_->host_staging();
        dsts.reserve(views.size());
        remaining.assign(host_staging->num_buffers(), 0);
        for (const ShardView& view : views) {
          absl::StatusOr<absl::Span<uint8_t>> dst =
              host_staging->GetMutableBuffer(view.buffer_idx, view.shard_idx);
          if (!dst.ok()) {
            status = dst.status();
            break;
          }
          if (view.size != dst->size()) {
            status = absl::InvalidArgumentError(absl::StrCat(
                "buffer ", view.buffer_idx, " shard ", view.shard_idx,
                ": staged byte size ", view.size,
                " does not match host staging slot size ", dst->size()));
            break;
          }
          dsts.push_back(*dst);
          ++remaining[view.buffer_idx];
        }
      }
      if (status.ok()) {
        status = engine_->StageWeights(
            uuid,
            [&views, &dsts, &remaining](
                uint64_t /*stage_uuid*/,
                HostStagingStore& staging) -> absl::Status {
              for (size_t i = 0; i < views.size(); ++i) {
                const ShardView& view = views[i];
                if (view.size > 0) {
                  std::memcpy(dsts[i].data(), view.data, view.size);
                }
                if (--remaining[view.buffer_idx] == 0) {
                  ABSL_RETURN_IF_ERROR(staging.MarkReady(view.buffer_idx));
                }
              }
              return absl::OkStatus();
            });
      }
    }
    (void)owner;
    ThrowIfError(status);
  }

  // Registers a Python install callback invoked with (uuid, copy_from_staging)
  // on InstallWeightsRequest. Called with the GIL held.
  void SetInstallCallback(nb::callable callback) {
    std::shared_ptr<nb::object> next_callback =
        MakeGilSafeObject(std::move(callback));
    absl::Status status;
    std::shared_ptr<nb::object> old_callback;
    {
      nb::gil_scoped_release release;
      {
        absl::MutexLock lock(install_target_->mu);
        if (install_target_->shut_down) {
          status = absl::FailedPreconditionError(
              "WeightTransferEngine has been shut down");
        } else {
          old_callback = std::move(install_target_->callback);
          install_target_->callback = std::move(next_callback);
        }
      }
      old_callback.reset();
      next_callback.reset();
    }
    ThrowIfError(status);
  }

 private:
  JaxWeightTransferEngine(std::shared_ptr<InstallTargetState> install_target,
                          std::unique_ptr<WeightTransferEngine> engine)
      : install_target_(std::move(install_target)),
        engine_(std::move(engine)) {}

  std::shared_ptr<InstallTargetState> install_target_;
  std::unique_ptr<WeightTransferEngine> engine_;
};

}  // namespace

void BindWeightTransferEngine(nb::module_& m) {
  nb::class_<JaxWeightTransferEngine>(m, "WeightTransferEngine")
      .def(nb::new_(&JaxWeightTransferEngine::Create),
           nb::arg("buffer_shard_byte_sizes"), nb::arg("num_shards"),
           nb::arg("data_port") = 0, nb::arg("control_port") = 0,
           nb::arg("control_backend") = nb::none(),
           nb::arg("transfer_plan_holder") = "")
      .def("start", &JaxWeightTransferEngine::Start,
           nb::call_guard<nb::gil_scoped_release>())
      .def("shutdown", &JaxWeightTransferEngine::Shutdown,
           nb::call_guard<nb::gil_scoped_release>())
      .def("stage_buffers", &JaxWeightTransferEngine::StageBuffers,
           nb::arg("uuid"), nb::arg("shards").noconvert(), nb::arg("owner"))
      .def("set_install_callback", &JaxWeightTransferEngine::SetInstallCallback,
           nb::arg("callback"));
}

}  // namespace tpu_raiden::jax

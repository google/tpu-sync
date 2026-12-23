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
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/cleanup/cleanup.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>  // IWYU pragma: keep
#include <nanobind/stl/pair.h>  // IWYU pragma: keep
#include <nanobind/stl/string.h>  // IWYU pragma: keep
#include <nanobind/stl/unique_ptr.h>  // IWYU pragma: keep
#include "tpu_sync/core/raw_transfer_core.h"
#include "tpu_sync/frameworks/jax/jax_compat.h"
#include "tpu_sync/proto/transfer_plan.pb.h"
#include "tpu_sync/weight_sync/pjrt_host_staging_store.h"
#include "tpu_sync/weight_sync/weight_transfer_engine.h"

namespace nb = ::nanobind;

namespace tpu_raiden::jax {
namespace {

using ::tpu_raiden::weight_sync::DeviceTransferOptions;
using ::tpu_raiden::weight_sync::DeviceWeightBuffers;
using ::tpu_raiden::weight_sync::PjRtHostStagingStore;
using ::tpu_raiden::weight_sync::WeightTransferEngine;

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
std::shared_ptr<const void> MakeGilSafeOwner(nb::object owner) {
  if (owner.is_none()) {
    return nullptr;
  }
  return std::shared_ptr<const void>(
      new nb::object(std::move(owner)), [](const void* held) {
        if (Py_IsInitialized()) {
          nb::gil_scoped_acquire gil;
          delete static_cast<const nb::object*>(held);
        }
      });
}

// Unpacks a nested sequence of per-tensor, per-local-slot single-device JAX
// shard arrays (|shard.data|) into DeviceWeightBuffers. Called with GIL held.
DeviceWeightBuffers UnpackShardBuffers(nb::sequence shard_arrays,
                                       nb::object owner) {
  DeviceWeightBuffers buffers;
  buffers.owner = MakeGilSafeOwner(std::move(owner));
  for (nb::handle tensor_obj : shard_arrays) {
    nb::sequence tensor_shards = nb::cast<nb::sequence>(tensor_obj);
    std::vector<raiden::RaidenBufferHandle> handles;
    for (nb::handle shard_obj : tensor_shards) {
      handles.push_back(raiden::AcquireShardBuffer(
          shard_obj.ptr(), /*unsafe_skip_buffer_lock=*/false));
    }
    buffers.shards.push_back(std::move(handles));
  }
  return buffers;
}

std::optional<std::string> ExtractOptionalBytes(
    const std::optional<nb::bytes>& maybe_bytes) {
  if (!maybe_bytes.has_value()) {
    return std::nullopt;
  }
  return std::string(maybe_bytes->c_str(), maybe_bytes->size());
}

absl::StatusOr<DeviceTransferOptions> ParseHostPlanOptions(
    const std::optional<std::string>& serialized_host_plan,
    size_t num_buffers) {
  if (!serialized_host_plan.has_value()) {
    return DeviceTransferOptions{};
  }
  ::tpu_sync::proto::HostTransferPlan host_plan;
  if (!host_plan.ParseFromString(*serialized_host_plan)) {
    return absl::InvalidArgumentError(
        "Failed to parse serialized HostTransferPlan bytes");
  }
  return DeviceTransferOptions::FromHostTransferPlan(host_plan, num_buffers);
}

// Thin nanobind handle pairing WeightTransferEngine with its
// PjRtHostStagingStore. All staging, validation, D2H/H2D, and lifecycle logic
// lives inside C++ WeightTransferEngine / PjRtHostStagingStore.
class BoundWeightTransferEngine {
 public:
  static std::unique_ptr<BoundWeightTransferEngine> Create(
      nb::sequence shard_arrays, int data_port, int control_port,
      std::optional<std::string> control_backend,
      std::string transfer_plan_holder, std::string data_host) {
    DeviceWeightBuffers template_buffers =
        UnpackShardBuffers(shard_arrays, nb::none());
    WeightTransferEngine::Options options;
    options.data_host = std::move(data_host);
    options.data_port = data_port;
    options.control_port = control_port;
    options.transfer_plan_holder = std::move(transfer_plan_holder);
    if (control_backend.has_value()) {
      options.control_pipe_config = ValueOrThrow(
          WeightTransferEngine::ParseControlBackend(*control_backend));
    }

    nb::gil_scoped_release release;
    std::shared_ptr<PjRtHostStagingStore> staging =
        ValueOrThrow(PjRtHostStagingStore::Create(template_buffers));
    template_buffers = {};
    std::unique_ptr<WeightTransferEngine> engine =
        ValueOrThrow(WeightTransferEngine::Create(staging, std::move(options)));
    return std::unique_ptr<BoundWeightTransferEngine>(
        new BoundWeightTransferEngine(std::move(staging), std::move(engine)));
  }

  ~BoundWeightTransferEngine() {
    if (Py_IsInitialized() && PyGILState_Check()) {
      nb::gil_scoped_release release;
      Shutdown();
    } else {
      Shutdown();
    }
  }

  BoundWeightTransferEngine(const BoundWeightTransferEngine&) = delete;
  BoundWeightTransferEngine& operator=(const BoundWeightTransferEngine&) =
      delete;

  std::pair<int, int> Start() {
    WeightTransferEngine::BoundPorts ports = ValueOrThrow(engine_->Start());
    return {ports.data_port, ports.control_port};
  }

  void Shutdown() {
    if (engine_ != nullptr) {
      engine_->Shutdown();
    }
    absl::MutexLock lock(binding_mu_);
    stopped_ = true;
    has_persistent_binding_ = false;
  }

  void StageWeights(uint64_t uuid, nb::sequence shard_arrays, nb::object owner,
                    std::optional<nb::bytes> host_plan) {
    DeviceWeightBuffers buffers =
        UnpackShardBuffers(shard_arrays, std::move(owner));
    std::optional<std::string> serialized_plan =
        ExtractOptionalBytes(host_plan);
    absl::Status status;
    {
      nb::gil_scoped_release release;
      {
        absl::MutexLock lock(binding_mu_);
        binding_mu_.Await(absl::Condition(
            +[](bool* busy) { return !*busy; }, &bind_op_in_progress_));
        if (stopped_) {
          status = absl::FailedPreconditionError(
              "WeightTransferEngine has been shut down");
        } else if (has_persistent_binding_) {
          status = absl::FailedPreconditionError(
              "Cannot call stage_weights while destination weights are bound; "
              "call unbind_weights() first");
        } else if (staging_in_progress_) {
          status = absl::FailedPreconditionError(
              "Another stage_weights call is already in progress");
        } else {
          staging_in_progress_ = true;
        }
      }
      if (status.ok()) {
        absl::Cleanup finish_staging = [this]() {
          absl::MutexLock lock(binding_mu_);
          staging_in_progress_ = false;
        };
        absl::StatusOr<DeviceTransferOptions> opts =
            ParseHostPlanOptions(serialized_plan, staging_->num_buffers());
        if (!opts.ok()) {
          status = opts.status();
        } else {
          status = staging_->BindWeights(std::move(buffers), *opts);
          if (status.ok()) {
            absl::Cleanup unbind_weights = [this]() {
              staging_->UnbindWeights();
            };
            status = engine_->StageWeights(uuid);
          }
        }
      }
    }
    ThrowIfError(status);
  }

  void BindWeights(nb::sequence shard_arrays, nb::object owner,
                   std::optional<nb::bytes> host_plan) {
    DeviceWeightBuffers buffers =
        UnpackShardBuffers(shard_arrays, std::move(owner));
    std::optional<std::string> serialized_plan =
        ExtractOptionalBytes(host_plan);
    absl::Status status;
    {
      nb::gil_scoped_release release;
      {
        absl::MutexLock lock(binding_mu_);
        binding_mu_.Await(absl::Condition(
            +[](bool* busy) { return !*busy; }, &bind_op_in_progress_));
        if (stopped_) {
          status = absl::FailedPreconditionError(
              "WeightTransferEngine has been shut down");
        } else if (staging_in_progress_) {
          status = absl::FailedPreconditionError(
              "Cannot call bind_weights while stage_weights is in progress");
        } else {
          bind_op_in_progress_ = true;
        }
      }
      if (status.ok()) {
        absl::Cleanup finish_bind = [this, &status]() {
          absl::MutexLock lock(binding_mu_);
          if (status.ok() && !stopped_) {
            has_persistent_binding_ = true;
          }
          bind_op_in_progress_ = false;
        };
        absl::StatusOr<DeviceTransferOptions> opts =
            ParseHostPlanOptions(serialized_plan, staging_->num_buffers());
        if (!opts.ok()) {
          status = opts.status();
        } else {
          status = staging_->BindWeights(std::move(buffers), *opts);
        }
      }
    }
    ThrowIfError(status);
  }

  void UnbindWeights() {
    {
      absl::MutexLock lock(binding_mu_);
      binding_mu_.Await(absl::Condition(
          +[](bool* busy) { return !*busy; }, &bind_op_in_progress_));
      if (staging_in_progress_) {
        // Persistent bindings are already absent while stage_weights is active;
        // do not unbind the active staging call's source buffers.
        return;
      }
      has_persistent_binding_ = false;
      bind_op_in_progress_ = true;
    }
    absl::Cleanup finish_unbind = [this]() {
      absl::MutexLock lock(binding_mu_);
      bind_op_in_progress_ = false;
    };
    staging_->UnbindWeights();
  }

  void InstallWeights(uint64_t uuid) {
    ThrowIfError(engine_->InstallWeights(uuid));
  }

 private:
  BoundWeightTransferEngine(std::shared_ptr<PjRtHostStagingStore> staging,
                            std::unique_ptr<WeightTransferEngine> engine)
      : staging_(std::move(staging)), engine_(std::move(engine)) {}

  std::shared_ptr<PjRtHostStagingStore> staging_;
  std::unique_ptr<WeightTransferEngine> engine_;
  absl::Mutex binding_mu_;
  bool stopped_ ABSL_GUARDED_BY(binding_mu_) = false;
  bool has_persistent_binding_ ABSL_GUARDED_BY(binding_mu_) = false;
  bool staging_in_progress_ ABSL_GUARDED_BY(binding_mu_) = false;
  bool bind_op_in_progress_ ABSL_GUARDED_BY(binding_mu_) = false;
};

}  // namespace

void BindWeightTransferEngine(nb::module_& m) {
  nb::class_<BoundWeightTransferEngine>(m, "WeightTransferEngine")
      .def(nb::new_(&BoundWeightTransferEngine::Create),
           nb::arg("shard_arrays"), nb::arg("data_port") = 0,
           nb::arg("control_port") = 0, nb::arg("control_backend") = nb::none(),
           nb::arg("transfer_plan_holder") = "",
           nb::arg("data_host") = "127.0.0.1")
      .def("start", &BoundWeightTransferEngine::Start,
           nb::call_guard<nb::gil_scoped_release>())
      .def("shutdown", &BoundWeightTransferEngine::Shutdown,
           nb::call_guard<nb::gil_scoped_release>())
      .def("stage_weights", &BoundWeightTransferEngine::StageWeights,
           nb::arg("uuid"), nb::arg("shard_arrays"), nb::arg("owner"),
           nb::arg("host_plan") = nb::none())
      .def("bind_weights", &BoundWeightTransferEngine::BindWeights,
           nb::arg("shard_arrays"), nb::arg("owner"),
           nb::arg("host_plan") = nb::none())
      .def("unbind_weights", &BoundWeightTransferEngine::UnbindWeights,
           nb::call_guard<nb::gil_scoped_release>())
      .def("install_weights", &BoundWeightTransferEngine::InstallWeights,
           nb::arg("uuid"), nb::call_guard<nb::gil_scoped_release>());
}

}  // namespace tpu_raiden::jax

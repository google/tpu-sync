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

#include "tpu_sync/frameworks/torch/weight_synchronizer.h"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "peregrine/src/api/v1/rate_limiter.h"
#include "xla/future.h"
#include "tpu_sync/core/raiden_transfer_endpoint.h"
#include "tpu_sync/core/raw_transfer_core.h"
#include "tpu_sync/rpc/raiden_service.pb.h"
#include "tpu_sync/weight_sync/weight_synchronizer_base.h"

#ifndef WITHOUT_PYTHON
#include "ATen/core/TensorBody.h"
#include "csrc/api/tensor_buffer.h"
#include "tpu_sync/frameworks/torch/torch_tpu_utils.h"
#include "tpu_sync/frameworks/torch/torch_utils.h"
#endif

namespace tpu_raiden {
namespace torch {

#ifndef WITHOUT_PYTHON
namespace {

// WeightSynchronizer copies whole device buffers, tiled or raw, so it accepts
// tensors that fold leading dimensions of their base buffer when that buffer
// holds its bytes as a buffer of the tensor's shape would.
constexpr FoldedViews kFoldedViews = FoldedViews::kAcceptIfLayoutMatches;

}  // namespace

struct WeightSynchronizer::BoundTensors {
  explicit BoundTensors(bool unsafe_skip_buffer_lock)
      : unsafe_skip_buffer_lock(unsafe_skip_buffer_lock) {}

  const bool unsafe_skip_buffer_lock;
  absl::Mutex mu;
  std::vector<std::vector<at::Tensor>> tensors ABSL_GUARDED_BY(mu);
  // Handles of the most recently resolved device buffers, and of the buffers
  // resolved before them, which the base may hold until it rebinds.
  std::vector<torch_tpu::TensorBufferHandle> refs ABSL_GUARDED_BY(mu);
  std::vector<torch_tpu::TensorBufferHandle> previous_refs ABSL_GUARDED_BY(mu);
};

WeightSynchronizer::WeightSynchronizer(
    std::unique_ptr<weight_sync::WeightSynchronizerBase> base,
    std::shared_ptr<BoundTensors> bound)
    : base_(std::move(base)), bound_(std::move(bound)) {}

absl::StatusOr<std::vector<std::vector<raiden::RaidenBufferHandle>>>
WeightSynchronizer::ResolveDeviceBuffers(BoundTensors& bound) {
  absl::MutexLock lock(bound.mu);
  if (bound.tensors.empty()) {
    return absl::FailedPreconditionError(
        "WeightSynchronizer device weights are unbound; call bind_weights() "
        "before transferring.");
  }
  try {
    UnpackedTensors unpacked = UnpackTorchTensors(
        bound.tensors, bound.unsafe_skip_buffer_lock, kFoldedViews);
    // Raw device copies do not wait for TorchTPU's pending executions.
    for (torch_tpu::TensorBufferHandle& ref : unpacked.refs) {
      ABSL_RETURN_IF_ERROR(ref.Synchronize());
    }
    bound.previous_refs = std::exchange(bound.refs, std::move(unpacked.refs));
    return std::move(unpacked.buffers);
  } catch (const std::exception& e) {
    return absl::InternalError(absl::StrCat(
        "WeightSynchronizer: resolving the device buffers of the bound tensors "
        "failed: ",
        e.what()));
  }
}

absl::StatusOr<std::unique_ptr<WeightSynchronizer>> WeightSynchronizer::Create(
    const std::vector<std::vector<at::Tensor>>& device_tensors,
    std::optional<int> local_port, int parallelism,
    std::optional<int> listener_port, std::optional<std::string> bind_ip,
    bool unsafe_skip_buffer_lock, bool auto_h2d,
    std::optional<std::vector<int64_t>> global_shard_indices) {
  return CreateWithDelta(device_tensors, weight_sync::DeltaSyncOptions{},
                         local_port, parallelism, listener_port,
                         std::move(bind_ip), unsafe_skip_buffer_lock, auto_h2d,
                         std::move(global_shard_indices));
}

absl::StatusOr<std::unique_ptr<WeightSynchronizer>>
WeightSynchronizer::CreateWithDelta(
    const std::vector<std::vector<at::Tensor>>& device_tensors,
    const weight_sync::DeltaSyncOptions& delta, std::optional<int> local_port,
    int parallelism, std::optional<int> listener_port,
    std::optional<std::string> bind_ip, bool unsafe_skip_buffer_lock,
    bool auto_h2d, std::optional<std::vector<int64_t>> global_shard_indices) {
  try {
    UnpackedTensors unpacked = UnpackTorchTensors(
        device_tensors, unsafe_skip_buffer_lock, kFoldedViews);
    if (unpacked.buffers.empty()) {
      return absl::InvalidArgumentError(
          "WeightSynchronizer::Create: device_tensors yielded no layer "
          "buffers");
    }
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<weight_sync::WeightSynchronizerBase> base,
        CreateBase(unpacked.buffers, delta, local_port, parallelism,
                   listener_port, std::move(bind_ip), unsafe_skip_buffer_lock,
                   auto_h2d, std::move(global_shard_indices)));
    auto bound = std::make_shared<BoundTensors>(unsafe_skip_buffer_lock);
    {
      absl::MutexLock lock(bound->mu);
      bound->tensors = device_tensors;
      bound->refs = std::move(unpacked.refs);
    }
    base->SetDeviceBufferResolver(
        [bound]() { return ResolveDeviceBuffers(*bound); });
    return absl::WrapUnique(
        new WeightSynchronizer(std::move(base), std::move(bound)));
  } catch (const std::exception& e) {
    return absl::InternalError(
        absl::StrCat("WeightSynchronizer::Create failed: ", e.what()));
  }
}

absl::Status WeightSynchronizer::BindWeights(
    const std::vector<std::vector<at::Tensor>>& device_tensors) {
  try {
    if (!bound_) {
      return absl::FailedPreconditionError(
          "WeightSynchronizer::BindWeights: instance has no Python tensor "
          "binding; use BindLayerBuffers instead");
    }
    if (device_tensors.empty()) {
      UnbindWeights();
      return absl::OkStatus();
    }
    UnpackedTensors unpacked = UnpackTorchTensors(
        device_tensors, bound_->unsafe_skip_buffer_lock, kFoldedViews);
    const std::vector<std::vector<raiden::RaidenBufferHandle>>& layer_buffers =
        unpacked.buffers;
    if (layer_buffers.empty()) {
      UnbindWeights();
      return absl::OkStatus();
    }
    ABSL_RETURN_IF_ERROR(CheckLayerBuffers(layer_buffers));
    // `base_->BindWeights` drains any in-flight D2H before taking its resolver
    // lock and invoking `on_rebind`, so `bound_->mu` is never held across a
    // future and concurrent resolves see either the old or new tensors/buffers.
    ABSL_RETURN_IF_ERROR(base_->BindWeights(layer_buffers, [&]() {
      absl::MutexLock lock(bound_->mu);
      bound_->tensors = device_tensors;
      bound_->refs = std::move(unpacked.refs);
      bound_->previous_refs.clear();
    }));
    return absl::OkStatus();
  } catch (const std::exception& e) {
    return absl::InternalError(e.what());
  }
}
#endif

absl::StatusOr<std::unique_ptr<WeightSynchronizer>>
WeightSynchronizer::CreateFromLayerBuffers(
    const std::vector<std::vector<raiden::RaidenBufferHandle>>& layer_buffers,
    const weight_sync::DeltaSyncOptions& delta, std::optional<int> local_port,
    int parallelism, std::optional<int> listener_port,
    std::optional<std::string> bind_ip, bool unsafe_skip_buffer_lock,
    bool auto_h2d, std::optional<std::vector<int64_t>> global_shard_indices) {
  if (layer_buffers.empty()) {
    return absl::InvalidArgumentError(
        "WeightSynchronizer::CreateFromLayerBuffers: no layer buffers");
  }
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<weight_sync::WeightSynchronizerBase> base,
      CreateBase(layer_buffers, delta, local_port, parallelism, listener_port,
                 std::move(bind_ip), unsafe_skip_buffer_lock, auto_h2d,
                 std::move(global_shard_indices)));
  return absl::WrapUnique(new WeightSynchronizer(std::move(base)));
}

absl::StatusOr<std::unique_ptr<weight_sync::WeightSynchronizerBase>>
WeightSynchronizer::CreateBase(
    const std::vector<std::vector<raiden::RaidenBufferHandle>>& layer_buffers,
    const weight_sync::DeltaSyncOptions& delta, std::optional<int> local_port,
    int parallelism, std::optional<int> listener_port,
    std::optional<std::string> bind_ip, bool unsafe_skip_buffer_lock,
    bool auto_h2d, std::optional<std::vector<int64_t>> global_shard_indices) {
  std::unique_ptr<weight_sync::WeightSynchronizerBase> base;
  if (delta.layers.empty()) {
    ABSL_ASSIGN_OR_RETURN(
        base, weight_sync::WeightSynchronizerBase::Create(
                  layer_buffers, local_port,
                  /*external_host_ptrs=*/std::nullopt, unsafe_skip_buffer_lock,
                  parallelism, listener_port, std::move(bind_ip),
                  /*layer_names=*/std::vector<std::string>{}, auto_h2d));
  } else {
    ABSL_ASSIGN_OR_RETURN(
        base, weight_sync::WeightSynchronizerBase::CreateWithDelta(
                  layer_buffers, delta, local_port, unsafe_skip_buffer_lock,
                  parallelism, listener_port, std::move(bind_ip),
                  /*layer_names=*/std::vector<std::string>{}, auto_h2d));
  }
  std::vector<int> local_shard_indices(base->num_shards());
  std::iota(local_shard_indices.begin(), local_shard_indices.end(), 0);
  base->SetLocalShardIndices(std::move(local_shard_indices));
  if (global_shard_indices.has_value()) {
    base->SetGlobalShardIndices(*std::move(global_shard_indices));
  }
  return base;
}

absl::Status WeightSynchronizer::CheckLayerBuffers(
    const std::vector<std::vector<raiden::RaidenBufferHandle>>& layer_buffers)
    const {
  if (layer_buffers.empty()) {
    return absl::InvalidArgumentError(
        "Empty layer buffers provided to BindWeights");
  }
  if (layer_buffers.size() != num_weight_layers()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Layer count mismatch in BindWeights: expected ",
                     num_weight_layers(), ", got ", layer_buffers.size()));
  }
  for (size_t i = 0; i < layer_buffers.size(); ++i) {
    if (layer_buffers[i].size() != num_shards()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Shard count mismatch in BindWeights at layer ", i, ": expected ",
          num_shards(), ", got ", layer_buffers[i].size()));
    }
  }
  return absl::OkStatus();
}

absl::Status WeightSynchronizer::BindLayerBuffers(
    const std::vector<std::vector<raiden::RaidenBufferHandle>>& layer_buffers) {
#ifndef WITHOUT_PYTHON
  if (bound_) {
    return absl::FailedPreconditionError(
        "WeightSynchronizer::BindLayerBuffers: cannot bind raw buffers on a "
        "tensor-bound instance; use BindWeights instead");
  }
#endif
  ABSL_RETURN_IF_ERROR(CheckLayerBuffers(layer_buffers));
  return base_->BindWeights(layer_buffers);
}

void WeightSynchronizer::UnbindWeights() {
  if (base_) {
    base_->UnbindWeights();
  }
#ifndef WITHOUT_PYTHON
  if (bound_) {
    absl::MutexLock lock(bound_->mu);
    bound_->tensors.clear();
    bound_->refs.clear();
    bound_->previous_refs.clear();
  }
#endif
}

WeightSynchronizer::WeightSynchronizer(
    std::unique_ptr<weight_sync::WeightSynchronizerBase> base)
    : base_(std::move(base)) {}

WeightSynchronizer::~WeightSynchronizer() = default;

absl::StatusOr<raiden::PjRtCopyFuture> WeightSynchronizer::D2h(uint64_t uuid) {
  return base_->D2h(uuid);
}

absl::StatusOr<raiden::PjRtCopyFuture> WeightSynchronizer::H2d(uint64_t uuid) {
  return base_->H2d(uuid);
}

absl::Status WeightSynchronizer::PushWeights(
    const std::vector<std::string>& peers) {
  return base_->PushWeights(peers);
}

absl::Status WeightSynchronizer::PushWeightsResharded(
    const tpu_sync::rpc::StartTransferRequest& request) {
  return base_->PushWeightsResharded(request);
}

void WeightSynchronizer::SetSkipTiling(const std::vector<bool>& skip_tiling) {
  base_->SetSkipTiling(skip_tiling);
}

void WeightSynchronizer::SetSkipTiling(bool skip_all) {
  base_->SetSkipTiling(skip_all);
}

void WeightSynchronizer::DrainPendingH2d() { base_->DrainPendingH2d(); }

absl::Status WeightSynchronizer::WaitForTransferCompletion(uint64_t uuid) {
  return base_->WaitForTransferCompletion(uuid);
}

std::vector<weight_sync::DeltaPatchLayerInfo>
WeightSynchronizer::delta_patch_layers() const {
  return base_->delta_patch_layers();
}

uint64_t WeightSynchronizer::StagingGeneration(size_t layer_idx) const {
  return base_->StagingGeneration(layer_idx);
}

weight_sync::WeightSyncMetrics WeightSynchronizer::GetMetrics() const {
  return base_->GetMetrics();
}

void WeightSynchronizer::ResetMetrics() { base_->ResetMetrics(); }

xla::Future<absl::Span<const uint8_t>>
WeightSynchronizer::GetHostBufferWithLocalIndex(size_t layer_idx,
                                                size_t local_shard_idx) const {
  return std::as_const(*base_).GetHostBufferWithLocalIndex(layer_idx,
                                                           local_shard_idx);
}

xla::Future<absl::Span<uint8_t>>
WeightSynchronizer::GetHostBufferWithLocalIndex(size_t layer_idx,
                                                size_t local_shard_idx) {
  return base_->GetHostBufferWithLocalIndex(layer_idx, local_shard_idx);
}

std::optional<int> WeightSynchronizer::local_port() const {
  return base_->local_port();
}

std::optional<int> WeightSynchronizer::listener_port() const {
  return base_->listener_port();
}

bool WeightSynchronizer::is_listener_active() const {
  return base_->is_listener_active();
}

std::vector<std::string> WeightSynchronizer::local_ips() const {
  return base_->local_ips();
}

std::vector<RaidenTransferEndpoint> WeightSynchronizer::get_local_endpoints()
    const {
  return base_->get_local_endpoints();
}

size_t WeightSynchronizer::num_layers() const { return base_->num_layers(); }

size_t WeightSynchronizer::num_weight_layers() const {
  return base_->num_weight_layers();
}

size_t WeightSynchronizer::num_shards() const { return base_->num_shards(); }

size_t WeightSynchronizer::slice_byte_size() const {
  return base_->slice_byte_size();
}

void WeightSynchronizer::test_only_set_bandwidth_limit(
    double test_only_simulated_egress_gbps,
    double test_only_simulated_ingress_gbps) {
  std::shared_ptr<peregrine::v1::TestOnlyRateLimiter> egress_limiter;
  if (test_only_simulated_egress_gbps > 0.0) {
    egress_limiter = std::make_shared<peregrine::v1::TestOnlyRateLimiter>(
        static_cast<uint64_t>(test_only_simulated_egress_gbps * 1e9 / 8.0));
  }
  std::shared_ptr<peregrine::v1::TestOnlyRateLimiter> ingress_limiter;
  if (test_only_simulated_ingress_gbps > 0.0) {
    ingress_limiter = std::make_shared<peregrine::v1::TestOnlyRateLimiter>(
        static_cast<uint64_t>(test_only_simulated_ingress_gbps * 1e9 / 8.0));
  }
  base_->SetTestOnlyRateLimiters(std::move(egress_limiter),
                                 std::move(ingress_limiter));
}

absl::StatusOr<std::unique_ptr<WeightSynchronizer>>
WeightSynchronizer::test_only_create_cpu_instance(
    size_t num_layers, size_t num_shards, size_t slice_byte_size,
    std::optional<int> local_port, int parallelism,
    std::optional<int> listener_port, std::optional<std::string> bind_ip,
    bool auto_h2d, std::optional<std::vector<int64_t>> global_shard_indices,
    double test_only_simulated_egress_gbps,
    double test_only_simulated_ingress_gbps) {
  return test_only_create_cpu_instance(
      num_layers, num_shards, std::vector<size_t>(num_layers, slice_byte_size),
      local_port, parallelism, listener_port, std::move(bind_ip), auto_h2d,
      std::move(global_shard_indices), test_only_simulated_egress_gbps,
      test_only_simulated_ingress_gbps);
}

absl::StatusOr<std::unique_ptr<WeightSynchronizer>>
WeightSynchronizer::test_only_create_cpu_instance(
    size_t num_layers, size_t num_shards, std::vector<size_t> slice_byte_sizes,
    std::optional<int> local_port, int parallelism,
    std::optional<int> listener_port, std::optional<std::string> bind_ip,
    bool auto_h2d, std::optional<std::vector<int64_t>> global_shard_indices,
    double test_only_simulated_egress_gbps,
    double test_only_simulated_ingress_gbps) {
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<weight_sync::WeightSynchronizerBase> base,
      weight_sync::WeightSynchronizerBase::Create(
          num_layers, num_shards, std::move(slice_byte_sizes), local_port,
          /*host_blocks_to_allocate=*/std::nullopt, parallelism, listener_port,
          std::move(bind_ip), /*layer_names=*/std::vector<std::string>{},
          auto_h2d));
  std::vector<int> local_shard_indices(base->num_shards());
  std::iota(local_shard_indices.begin(), local_shard_indices.end(), 0);
  base->SetLocalShardIndices(std::move(local_shard_indices));
  if (global_shard_indices.has_value()) {
    base->SetGlobalShardIndices(*std::move(global_shard_indices));
  }
  auto ws = absl::WrapUnique(new WeightSynchronizer(std::move(base)));
  if (test_only_simulated_egress_gbps > 0.0 ||
      test_only_simulated_ingress_gbps > 0.0) {
    ws->test_only_set_bandwidth_limit(test_only_simulated_egress_gbps,
                                      test_only_simulated_ingress_gbps);
  }
  return ws;
}

}  // namespace torch
}  // namespace tpu_raiden

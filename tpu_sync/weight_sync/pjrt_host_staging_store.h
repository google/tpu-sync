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

#ifndef THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_PJRT_HOST_STAGING_STORE_H_
#define THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_PJRT_HOST_STAGING_STORE_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "xla/pjrt/pjrt_client.h"
#include "tpu_sync/core/raw_transfer_core.h"
#include "tpu_sync/proto/transfer_plan.pb.h"
#include "tpu_sync/weight_sync/host_staging_store.h"

namespace tpu_raiden::weight_sync {

// Per-host local device weight buffers: |shards[tensor_index][local_shard_idx]|
// holds the PJRT buffer handle for tensor |tensor_index| at host-local slot
// |local_shard_idx|. |owner| keeps backing framework objects (e.g.,
// jax.Arrays, Cerebro hal::Buffers, or at::Tensors) alive until handles are
// released.
struct DeviceWeightBuffers {
  std::vector<std::vector<raiden::RaidenBufferHandle>> shards;
  std::shared_ptr<const void> owner;

  // Acquires handles from raw PjRtBuffer pointers laid out as
  // |device_buffers[tensor_index][local_shard_idx]| (for direct C++ callers
  // such as Cerebro coprocessors). |owner| keeps the backing buffers alive.
  static absl::StatusOr<DeviceWeightBuffers> FromPjRtBuffers(
      absl::Span<const std::vector<xla::PjRtBuffer*>> device_buffers,
      std::shared_ptr<const void> owner = nullptr,
      bool unsafe_skip_buffer_lock = false);
};

// Optional per-tensor / per-shard execution controls for BindWeights().
// Default-constructed options stage or install all non-empty local shards in
// ROW_MAJOR_LOGICAL format with 1:1 slot mapping.
struct DeviceTransferOptions {
  // Selects one local shard (|tensor_index|, |device_slot|) and the
  // |staging_slot| in HostStagingStore it writes (D2H) or reads (H2D).
  struct SelectedShard {
    size_t tensor_index = 0;
    uint32_t device_slot = 0;
    uint32_t staging_slot = 0;
  };

  // Optional per-tensor staging format (empty = all ROW_MAJOR_LOGICAL, or
  // size == num_tensors). When STAGING_FORMAT_DEVICE_TILED, unpadded tiled
  // shards (tiled_bytes == logical_bytes) bypass DetileBuffer/TileBuffer and
  // transfer raw physical tiled bytes directly.
  std::vector<::tpu_sync::proto::StagingFormat> staging_formats;

  // Optional subset of local shards to stage (D2H) or install (H2D). When
  // std::nullopt, all non-empty local shards are processed with
  // |staging_slot| == |device_slot|. When set to an empty vector (for example,
  // from a HostTransferPlan with zero ops for this host), zero shards are
  // processed. Duplicate (|tensor_index|, |device_slot|) entries are rejected
  // with InvalidArgumentError.
  std::optional<std::vector<SelectedShard>> selected_shards;

  // Derives options from a V2 |host_plan| (PLAN_ROLE_SEND or PLAN_ROLE_RECV)
  // covering |num_tensors| canonical tensors.
  static absl::StatusOr<DeviceTransferOptions> FromHostTransferPlan(
      const ::tpu_sync::proto::HostTransferPlan& host_plan, size_t num_tensors);
};

// PJRT-backed HostStagingStore encapsulating DMA-mapped NUMA-local host
// staging memory, PJRT buffer holds, and the D2H/H2D bridge in one class
// owned by WeightTransferEngine.
//
// Supports JAX, TorchTPU, and pure-C++ callers (such as Cerebro coprocessors)
// without callbacks or Python GIL hops on the hot path.
//
// Thread-safe.
class PjRtHostStagingStore final : public HostStagingStore {
 public:
  // Creates a store sized from |template_buffers| shard shapes and devices,
  // allocating DMA-mapped, NUMA-local host staging buffers up front. Inspects
  // only shape/device metadata; does not issue D2H copies or retain
  // |template_buffers| handles or |template_buffers.owner|.
  static absl::StatusOr<std::shared_ptr<PjRtHostStagingStore>> Create(
      const DeviceWeightBuffers& template_buffers);

  ~PjRtHostStagingStore() override;

  PjRtHostStagingStore(const PjRtHostStagingStore&) = delete;
  PjRtHostStagingStore& operator=(const PjRtHostStagingStore&) = delete;

  // Validates |buffers| and |options| against this store's staging geometry
  // and binds them as the active device weight buffers for subsequent
  // WeightTransferEngine::StageWeights(uuid) (D2H) and
  // WeightTransferEngine::InstallWeights(uuid) / InstallWeightsRequest (H2D)
  // calls. Any previously bound targets (or rejected |buffers| on error) are
  // destroyed outside the store mutex. Returns FailedPreconditionError after
  // ReleaseDeviceBindings().
  absl::Status BindWeights(DeviceWeightBuffers buffers,
                           const DeviceTransferOptions& options = {});

  // Releases any currently bound device weight targets outside the store
  // mutex while keeping host staging buffers intact for a later BindWeights().
  // Idempotent; safe to call after ReleaseDeviceBindings().
  void UnbindWeights();

  // HostStagingStore device-bridge overrides.
  absl::Status StageWeights(uint64_t uuid) override;
  absl::Status InstallWeights(uint64_t uuid) override;
  void ReleaseDeviceBindings() override;

 private:
  struct AllocatorPool;

  struct PreparedShard {
    size_t tensor_index = 0;
    uint32_t slot = 0;
    uint32_t staging_slot = 0;
    raiden::RaidenBufferHandle handle;
    bool needs_tile_convert = false;
    int64_t copy_bytes = 0;
    std::optional<int> numa_node;
    std::string name;
  };

  struct BoundTargets {
    // Declared first so |owner| is destroyed last, after all handles in
    // |shards| release their holds.
    std::shared_ptr<const void> owner;
    std::vector<PreparedShard> shards;
  };

  PjRtHostStagingStore(std::vector<std::vector<BufferSlot>> buffers,
                       std::vector<std::vector<size_t>> slot_byte_sizes,
                       std::shared_ptr<AllocatorPool> allocator_pool);

  absl::StatusOr<std::vector<PreparedShard>> ValidateAndPrepareShards(
      DeviceWeightBuffers& buffers, const DeviceTransferOptions& options) const;

  const std::vector<std::vector<size_t>> slot_byte_sizes_;
  const std::shared_ptr<AllocatorPool> allocator_pool_;

  mutable absl::Mutex bridge_mu_;
  bool stopped_ ABSL_GUARDED_BY(bridge_mu_) = false;
  std::shared_ptr<const BoundTargets> bound_weights_
      ABSL_GUARDED_BY(bridge_mu_);
};

}  // namespace tpu_raiden::weight_sync

#endif  // THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_PJRT_HOST_STAGING_STORE_H_

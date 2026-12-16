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

#ifndef THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_KV_CACHE_DIRECT_STORAGE_MANAGER_H_
#define THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_KV_CACHE_DIRECT_STORAGE_MANAGER_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "tpu_sync/core/host_memory_allocator.h"
#include "tpu_sync/core/raw_transfer_core.h"
#include "tpu_sync/kv_cache/kv_cache_manager_base.h"
#include "tpu_sync/kv_cache_offload/backends/backend.h"

namespace tpu_raiden::kv_cache {

// Shared storage-telemetry helpers defined in `kv_cache_manager_base.cc` so
// direct and host-staged transfers share the same I/O busy watermarks.
std::vector<std::string> GetActiveShardLocalRanks(
    const KVCacheManagerBase& manager);
int64_t SteadyClockNowNs();
void RecordStorageBytes(absl::Span<const std::string> shard_local_ranks,
                        absl::string_view direction, uint64_t bytes_per_shard,
                        absl::string_view direct_mode = "");
void RecordStorageIoTimeMs(absl::Span<const std::string> shard_local_ranks,
                           absl::string_view direction, int64_t start_ns);
void RecordStorageIoError(absl::Span<const std::string> shard_local_ranks,
                          absl::string_view direction,
                          absl::StatusCode status_code);

// Manages direct HBM-to-storage transfers for a `KVCacheManagerBase` using a
// single Direct Storage backend. Uses pinned BAR2 `dma-buf` P2P DMA when
// available, falling back to a small pool of reusable host bounce buffers.
//
// Callers must configure the backend once before use, run one `Transfer()` at
// a time, and await the returned future before destroying the manager.
class KVCacheManagerBase::DirectStorageManager {
 public:
  explicit DirectStorageManager(KVCacheManagerBase& manager)
      : manager_(manager) {}

  // Registers BAR2 `dma-buf` ranges and records the single Direct Storage
  // backend (non-owning; must stay alive until after all transfers finish, and
  // be called before the caller publishes `backend` into `manager_.backends_`
  // under `backends_mu_`).
  void SetBackend(backends::KVBackend* backend);

  std::optional<backends::DeviceBufferDescriptor> external_dma_region(
      size_t layer_idx, size_t shard_idx) const;

  absl::StatusOr<raiden::PjRtCopyFuture> Transfer(
      const std::vector<backends::BlockKey>& block_keys,
      const std::vector<int64_t>& device_block_ids, bool is_write);

 private:
  using BounceSlot = std::vector<HostBufferAllocation>;
  struct BatchState;

  void RecordIoError(const absl::Status& s, bool is_write) const;
  void FinishChunk(BatchState& state, bool is_write,
                   const absl::Status& s) const;
  absl::Status RegisterDeviceBuffers(backends::KVBackend* backend);
  absl::StatusOr<BounceSlot> AcquireBounceSlot(size_t per_shard_bytes);
  void ReleaseBounceSlot(BounceSlot slot);
  void CopyBlockWithBounceSlot(int64_t device_block_id,
                               absl::Span<const HostBufferAllocation> buffers,
                               bool device_to_host,
                               std::function<void(absl::Status)> done) const;
  void TransferViaBounce(const std::vector<backends::BlockKey>& block_keys,
                         const std::vector<int64_t>& device_block_ids,
                         size_t per_shard_bytes, bool is_write,
                         const std::shared_ptr<BatchState>& state);
  std::vector<backends::DeviceBufferDescriptor> ResolveDeviceBlockSlices(
      int64_t device_block_id) const;

  KVCacheManagerBase& manager_;
  // Active PJRT external DMA pins indexed by `layer * num_shards_ + shard`.
  // Declared before `bounce_allocator_` and `free_bounce_slots_` so pins are
  // released last, after backends are destroyed and before `buffer_holds_`.
  std::vector<raiden::ExternalDmaAccess> external_dma_accesses_;
  // Resolved `{size, fd, offset}` BAR2 regions for `external_dma_accesses_`.
  std::vector<backends::DeviceBufferDescriptor> external_dma_regions_;
  // Single Direct Storage backend (non-owning; null when disabled/unset).
  backends::KVBackend* backend_ = nullptr;
  std::unique_ptr<HostMemoryAllocator> bounce_allocator_;
  std::vector<BounceSlot> free_bounce_slots_
      ABSL_GUARDED_BY(manager_.backends_mu_);
};

}  // namespace tpu_raiden::kv_cache

#endif  // THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_KV_CACHE_DIRECT_STORAGE_MANAGER_H_

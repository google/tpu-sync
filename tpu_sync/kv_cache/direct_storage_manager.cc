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

#include "tpu_sync/kv_cache/direct_storage_manager.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "xla/future.h"
#include "tpu_sync/core/host_memory_allocator.h"
#include "tpu_sync/core/raw_transfer_core.h"
#include "tpu_sync/kv_cache/kv_cache_manager_base.h"
#include "tpu_sync/kv_cache_offload/backends/backend.h"
#include "tpu_sync/telemetry/metrics_backend.h"

namespace tpu_raiden::kv_cache {

struct KVCacheManagerBase::DirectStorageManager::BatchState {
  std::atomic<size_t> remaining{0};
  std::atomic<bool> failed{false};
  absl::Status first_error;
  xla::Promise<> promise;
  uint64_t total_bytes_per_shard = 0;
  int64_t start_ns = 0;
};

void KVCacheManagerBase::DirectStorageManager::RecordIoError(
    const absl::Status& s, bool is_write) const {
  namespace ml = telemetry::metric_labels;
  if (!s.ok()) {
    RecordStorageIoError(GetActiveShardLocalRanks(manager_),
                         is_write ? ml::kDirectionWrite : ml::kDirectionRead,
                         s.code());
  }
}

void KVCacheManagerBase::DirectStorageManager::FinishChunk(
    BatchState& state, bool is_write, const absl::Status& s) const {
  // At most one thread writes `first_error`; the final `fetch_sub(acq_rel)`
  // synchronizes-with it before reading and resolving `promise`, ensuring no
  // chunk callback or DMA remains active once callers return from `Await()`.
  if (!s.ok() && !state.failed.exchange(true, std::memory_order_relaxed)) {
    state.first_error = s;
  }
  if (state.remaining.fetch_sub(1, std::memory_order_acq_rel) != 1) return;
  if (state.first_error.ok()) {
    namespace ml = telemetry::metric_labels;
    const std::vector<std::string> ranks = GetActiveShardLocalRanks(manager_);
    const absl::string_view dir =
        is_write ? ml::kDirectionWrite : ml::kDirectionRead;
    const absl::string_view mode = external_dma_regions_.empty()
                                       ? ml::kModeDirectBouncePool
                                       : ml::kModeBar2P2p;
    RecordStorageIoTimeMs(ranks, dir, state.start_ns);
    RecordStorageBytes(ranks, dir, state.total_bytes_per_shard, mode);
  }
  state.promise.Set(std::move(state.first_error));
}

void KVCacheManagerBase::DirectStorageManager::SetBackend(
    backends::KVBackend* backend) {
  if (backend_ != nullptr) {
    LOG(FATAL) << "[Worker] Direct storage backend already set";
  }
  // Register each `(layer, shard)` BAR2 `dma-buf` once before the caller
  // publishes `backend` into `manager_.backends_` under `backends_mu_`; that
  // publish gives the happens-before edge for `backend_`,
  // `external_dma_regions_`, and unsynchronized `RegisterDeviceMemory()`
  // implementations. On failure, `external_dma_accesses_` stays empty and
  // transfers fall back to private bounce buffers.
  const absl::Status reg_status = RegisterDeviceBuffers(backend);
  LOG(INFO) << "[Worker] BAR2 device registration status: " << reg_status;
  backend_ = backend;
}

// Dispatches a batch of Direct Storage transfers (`HBM -> Storage` when
// `is_write` is true, `Storage -> HBM` when false) without allocating Host DRAM
// `StagingArena` slots.
//
// Device synchronization:
//   - Offload (`is_write = true`): caller ensures TPU compute writing
//     `device_block_ids` has finished before `Save()`, and `backend` completes
//     its BAR2 P2P batch before invoking `done`.
//   - Recall (`is_write = false`): `backend` completes its BAR2 P2P read into
//     HBM before invoking `done`, so awaiting the returned `PjRtCopyFuture`
//     guarantees recalled bytes are visible in HBM before the next TPU step.
absl::StatusOr<raiden::PjRtCopyFuture>
KVCacheManagerBase::DirectStorageManager::Transfer(
    const std::vector<backends::BlockKey>& block_keys,
    const std::vector<int64_t>& device_block_ids, bool is_write) {
  const size_t num_chunks = block_keys.size();
  if (device_block_ids.size() != num_chunks) {
    return absl::InvalidArgumentError(
        "Mismatch between block_keys and device_block_ids sizes");
  }
  if (num_chunks == 0) {
    return raiden::PjRtCopyFuture(raiden::BufferHolders{});
  }
  if (backend_ == nullptr) {
    return absl::FailedPreconditionError("Direct storage is not enabled");
  }
  size_t num_device_blocks =
      (manager_.buffer_holds_.size() < manager_.num_layers_ ||
       manager_.num_layers_ == 0 || manager_.num_shards_ == 0)
          ? 0
          : SIZE_MAX;
  size_t bytes_per_shard = 0;
  for (size_t l = 0; l < manager_.num_layers_; ++l) {
    const size_t slice_bytes = manager_.block_bytes(l);
    bytes_per_shard += slice_bytes;
    if (num_device_blocks > 0) {
      num_device_blocks =
          std::min(num_device_blocks,
                   slice_bytes == 0
                       ? 0
                       : manager_.buffer_holds_[l].physical_size / slice_bytes);
    }
  }
  for (int64_t id : device_block_ids) {
    if (id < 0 || static_cast<size_t>(id) >= num_device_blocks) {
      return absl::FailedPreconditionError(
          absl::StrCat("No device block ", id));
    }
  }
  std::vector<std::vector<backends::DeviceBufferDescriptor>> chunk_slices;
  if (!external_dma_regions_.empty()) {
    chunk_slices.reserve(num_chunks);
    for (int64_t id : device_block_ids) {
      chunk_slices.push_back(ResolveDeviceBlockSlices(id));
    }
  }
  auto [promise, aggregate_future] = xla::MakePromise();
  auto state = std::make_shared<BatchState>();
  state->remaining.store(num_chunks, std::memory_order_relaxed);
  state->promise = std::move(promise);
  state->total_bytes_per_shard = num_chunks * bytes_per_shard;
  state->start_ns = SteadyClockNowNs();
  if (chunk_slices.empty()) {
    TransferViaBounce(block_keys, device_block_ids, bytes_per_shard, is_write,
                      state);
    return raiden::PjRtCopyFuture(std::move(aggregate_future), /*holds=*/{});
  }

  for (size_t i = 0; i < num_chunks; ++i) {
    auto done = [this, state, is_write](absl::Status s) {
      RecordIoError(s, is_write);
      FinishChunk(*state, is_write, s);
    };
    if (is_write) {
      backend_->WriteDeviceAsync(block_keys[i], chunk_slices[i],
                                 std::move(done));
    } else {
      backend_->ReadDeviceAsync(block_keys[i], chunk_slices[i],
                                std::move(done));
    }
  }
  return raiden::PjRtCopyFuture(std::move(aggregate_future), /*holds=*/{});
}

// Acquires external DMA access on every `(layer, shard)` hold and registers
// their BAR2 ranges with `backend` all-or-nothing: handles are collected in a
// local vector first and committed into `external_dma_accesses_` only after
// `RegisterDeviceMemory` succeeds, so any failure releases every newly
// acquired access via RAII.
absl::Status KVCacheManagerBase::DirectStorageManager::RegisterDeviceBuffers(
    backends::KVBackend* backend) {
  const size_t num_layers = manager_.buffer_holds_.size();
  const size_t num_shards = manager_.num_shards_;
  const size_t total_buffers = num_layers * num_shards;
  if (total_buffers == 0) {
    return absl::FailedPreconditionError("No device buffers to register");
  }

  // libtdsul requires 4096-byte aligned slice sizes (region offset alignment is
  // checked by `RegisterDeviceMemory`); reject misaligned `block_bytes` up
  // front so transfers fall back to the bounce pool.
  constexpr size_t kDirectStorageAlignment = 4096;
  std::vector<backends::DeviceBufferDescriptor> device_regions;
  device_regions.reserve(total_buffers);
  std::vector<raiden::ExternalDmaAccess> new_accesses;
  new_accesses.reserve(total_buffers);
  for (size_t l = 0; l < num_layers; ++l) {
    const size_t layer_block_bytes = manager_.block_bytes(l);
    if (layer_block_bytes == 0 ||
        (layer_block_bytes & (kDirectStorageAlignment - 1)) != 0) {
      return absl::FailedPreconditionError(absl::StrCat(
          "Layer ", l, " block_bytes ", layer_block_bytes, " is not ",
          kDirectStorageAlignment, "-byte aligned for BAR2 P2P"));
    }
    for (size_t s = 0; s < num_shards; ++s) {
      absl::StatusOr<raiden::ExternalDmaAccess> access =
          manager_.buffer_holds_[l].holds[s].AcquireExternalDmaAccess();
      if (!access.ok()) {
        return absl::FailedPreconditionError(
            absl::StrCat("AcquireExternalDmaAccess failed for layer ", l,
                         " shard ", s, ": ", access.status().message()));
      }
      device_regions.push_back({
          .size = static_cast<size_t>(access->size()),
          .fd = access->fd(),
          .offset = static_cast<int64_t>(access->offset()),
      });
      new_accesses.push_back(*std::move(access));
    }
  }
  ABSL_RETURN_IF_ERROR(backend->RegisterDeviceMemory(device_regions));
  external_dma_accesses_ = std::move(new_accesses);
  external_dma_regions_ = std::move(device_regions);
  return absl::OkStatus();
}

std::optional<backends::DeviceBufferDescriptor>
KVCacheManagerBase::DirectStorageManager::external_dma_region(
    size_t layer_idx, size_t shard_idx) const {
  if (layer_idx >= manager_.buffer_holds_.size() ||
      shard_idx >= manager_.num_shards_) {
    return std::nullopt;
  }
  const size_t buffer_id = layer_idx * manager_.num_shards_ + shard_idx;
  if (buffer_id >= external_dma_regions_.size()) {
    return std::nullopt;
  }
  return external_dma_regions_[buffer_id];
}

absl::StatusOr<KVCacheManagerBase::DirectStorageManager::BounceSlot>
KVCacheManagerBase::DirectStorageManager::AcquireBounceSlot(
    size_t per_shard_bytes) {
  {
    absl::MutexLock lock(manager_.backends_mu_);
    if (!free_bounce_slots_.empty()) {
      BounceSlot slot = std::move(free_bounce_slots_.back());
      free_bounce_slots_.pop_back();
      return slot;
    }
  }
  if (bounce_allocator_ == nullptr) {
    ABSL_ASSIGN_OR_RETURN(bounce_allocator_, HostMemoryAllocator::Create(
                                                 manager_.GetPjRtClient()));
  }
  BounceSlot slot;
  slot.reserve(manager_.num_shards_);
  for (size_t s = 0; s < manager_.num_shards_; ++s) {
    ABSL_ASSIGN_OR_RETURN(
        HostBufferAllocation alloc,
        bounce_allocator_->AllocateDmaMappedForDevice(
            per_shard_bytes, manager_.buffer_holds_[0].holds[s].device));
    slot.push_back(std::move(alloc));
  }
  return slot;
}

void KVCacheManagerBase::DirectStorageManager::ReleaseBounceSlot(
    BounceSlot slot) {
  constexpr size_t kMaxCachedBounceSlots = 8;
  {
    absl::MutexLock lock(manager_.backends_mu_);
    if (free_bounce_slots_.size() < kMaxCachedBounceSlots) {
      free_bounce_slots_.push_back(std::move(slot));
      return;
    }
  }
  // Destroy overflow slots outside `backends_mu_` so `DmaUnmap` / `munmap` run
  // unlocked.
}

void KVCacheManagerBase::DirectStorageManager::CopyBlockWithBounceSlot(
    int64_t device_block_id, absl::Span<const HostBufferAllocation> buffers,
    bool device_to_host, std::function<void(absl::Status)> done) const {
  std::vector<raiden::PjRtCopyFuture> futures;
  futures.reserve(manager_.num_layers_ * manager_.num_shards_);
  size_t layer_off = 0;
  for (size_t l = 0; l < manager_.num_layers_; ++l) {
    const size_t slice_bytes = manager_.block_bytes(l);
    const int64_t dev_off = static_cast<int64_t>(
        static_cast<size_t>(device_block_id) * slice_bytes);
    for (size_t s = 0; s < manager_.num_shards_; ++s) {
      uint8_t* host_ptr = buffers[s].ptr + layer_off;
      absl::StatusOr<raiden::PjRtCopyFuture> fut_or =
          device_to_host ? raiden::IssueD2hShard(
                               manager_.buffer_holds_[l].holds[s],
                               {{.dst = host_ptr,
                                 .src_off = dev_off,
                                 .size = static_cast<int64_t>(slice_bytes)}})
                         : raiden::IssueH2dShard(
                               manager_.buffer_holds_[l].holds[s],
                               {{.src = host_ptr,
                                 .dst_off = dev_off,
                                 .size = static_cast<int64_t>(slice_bytes)}});
      if (!fut_or.ok()) {
        absl::Status err = fut_or.status();
        // Wait for already-submitted copies before signaling `done` so the
        // bounce slot is not released while DMA is still touching it.
        raiden::JoinPjRtCopyFutures(futures).OnReady(
            [done = std::move(done), err = std::move(err)](
                absl::StatusOr<raiden::BufferHolders>) mutable {
              if (done) done(std::move(err));
            });
        return;
      }
      futures.push_back(*std::move(fut_or));
    }
    layer_off += slice_bytes;
  }
  raiden::JoinPjRtCopyFutures(futures).OnReady(
      [done = std::move(done)](absl::StatusOr<raiden::BufferHolders> status) {
        if (done) done(status.status());
      });
}

void KVCacheManagerBase::DirectStorageManager::TransferViaBounce(
    const std::vector<backends::BlockKey>& block_keys,
    const std::vector<int64_t>& device_block_ids, size_t per_shard_bytes,
    bool is_write, const std::shared_ptr<BatchState>& state) {
  const size_t num_chunks = block_keys.size();
  const size_t total_bytes = per_shard_bytes * manager_.num_shards_;

  for (size_t i = 0; i < num_chunks; ++i) {
    absl::StatusOr<BounceSlot> slot_or = AcquireBounceSlot(per_shard_bytes);
    if (!slot_or.ok()) {
      FinishChunk(*state, is_write, slot_or.status());
      continue;
    }
    auto slot = std::make_shared<BounceSlot>(*std::move(slot_or));
    const BounceSlot* slot_ptr = slot.get();

    // Single-shard blocks are contiguous in `slot[0]` (page-aligned when
    // DMA-mapped via `XlaHostMemoryAllocator`); multi-shard blocks emit
    // layer-major slices.
    std::vector<backends::HostBufferDescriptor> host_slices;
    if (manager_.num_shards_ == 1) {
      host_slices.push_back({.ptr = (*slot_ptr)[0].ptr, .size = total_bytes});
    } else {
      host_slices.reserve(manager_.num_layers_ * manager_.num_shards_);
      size_t layer_off = 0;
      for (size_t l = 0; l < manager_.num_layers_; ++l) {
        const size_t slice_bytes = manager_.block_bytes(l);
        for (size_t s = 0; s < manager_.num_shards_; ++s) {
          host_slices.push_back(
              {.ptr = (*slot_ptr)[s].ptr + layer_off, .size = slice_bytes});
        }
        layer_off += slice_bytes;
      }
    }

    // Return `slot` explicitly before `FinishChunk` so `ReleaseBounceSlot`
    // completes before the final chunk resolves the batch future; if `finish`
    // is dropped uncalled, the default deleter frees `slot` without touching
    // `this`.
    auto finish = [this, state, is_write,
                   slot = std::move(slot)](absl::Status s) mutable {
      ReleaseBounceSlot(std::move(*slot));
      slot.reset();
      FinishChunk(*state, is_write, s);
    };
    const int64_t dev_block_id = device_block_ids[i];
    if (is_write) {
      CopyBlockWithBounceSlot(
          dev_block_id, *slot_ptr, /*device_to_host=*/true,
          [this, key = block_keys[i], host_slices = std::move(host_slices),
           total_bytes,
           finish = std::move(finish)](absl::Status copy_status) mutable {
            if (!copy_status.ok()) {
              finish(std::move(copy_status));
              return;
            }
            backend_->WriteAsync(key, host_slices, total_bytes,
                                 [this, finish = std::move(finish)](
                                     absl::Status io_status) mutable {
                                   RecordIoError(io_status, /*is_write=*/true);
                                   finish(std::move(io_status));
                                 });
          });
    } else {
      backend_->ReadAsync(
          block_keys[i], host_slices, total_bytes,
          [this, dev_block_id, slot_ptr,
           finish = std::move(finish)](absl::Status io_status) mutable {
            if (!io_status.ok()) {
              RecordIoError(io_status, /*is_write=*/false);
              finish(std::move(io_status));
              return;
            }
            CopyBlockWithBounceSlot(dev_block_id, *slot_ptr,
                                    /*device_to_host=*/false,
                                    std::move(finish));
          });
    }
  }
}

std::vector<backends::DeviceBufferDescriptor>
KVCacheManagerBase::DirectStorageManager::ResolveDeviceBlockSlices(
    int64_t device_block_id) const {
  const size_t block = static_cast<size_t>(device_block_id);
  std::vector<backends::DeviceBufferDescriptor> slices;
  slices.reserve(manager_.num_layers_ * manager_.num_shards_);
  for (size_t l = 0; l < manager_.num_layers_; ++l) {
    const size_t slice_bytes = manager_.block_bytes(l);
    const size_t off = block * slice_bytes;
    for (size_t s = 0; s < manager_.num_shards_; ++s) {
      const backends::DeviceBufferDescriptor& ext =
          external_dma_regions_[l * manager_.num_shards_ + s];
      slices.push_back(backends::DeviceBufferDescriptor{
          .size = slice_bytes,
          .fd = ext.fd,
          .offset = ext.offset + static_cast<int64_t>(off),
      });
    }
  }
  return slices;
}

}  // namespace tpu_raiden::kv_cache

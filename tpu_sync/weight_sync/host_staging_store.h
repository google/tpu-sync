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

#ifndef THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_HOST_STAGING_STORE_H_
#define THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_HOST_STAGING_STORE_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "xla/tsl/concurrency/future.h"

namespace tpu_raiden::weight_sync {

// Host-memory staging store and optional device bridge for
// WeightTransferEngine, with no PJRT, device-transfer, or RPC proto
// dependencies in the base class. Buffer accessors are lock-free on a fixed
// slot layout; higher-level read/write exclusion and session draining are
// managed by WeightTransferEngine. Device-backed subclasses (such as
// PjRtHostStagingStore) override the virtual D2H/H2D hooks to own device
// buffer holds and staging/installation directly. Thread-safe.
class HostStagingStore {
 public:
  // Backing host memory for one `(buffer_id, shard_id)` slot, where
  // `buffer_id` is a zero-based weight tensor index.
  struct BufferSlot {
    absl::Span<uint8_t> data;
    std::shared_ptr<const void> owner;
  };

  // Allocates 64-byte aligned, zeroed host buffers for each weight tensor's
  // shard byte size.
  static absl::StatusOr<std::shared_ptr<HostStagingStore>> CreateAllocated(
      absl::Span<const size_t> buffer_shard_byte_sizes, size_t num_shards);

  // Adopts caller-supplied host buffers (`buffers[buffer_id][shard_id]`).
  static absl::StatusOr<std::shared_ptr<HostStagingStore>> CreateFromBuffers(
      std::vector<std::vector<BufferSlot>> buffers);

  virtual ~HostStagingStore();

  HostStagingStore(const HostStagingStore&) = delete;
  HostStagingStore& operator=(const HostStagingStore&) = delete;

  size_t num_buffers() const { return buffers_.size(); }
  size_t num_shards() const { return num_shards_; }

  // Returns the mutable host buffer for `(buffer_id, shard_id)` (lock-free).
  absl::StatusOr<absl::Span<uint8_t>> GetMutableBuffer(uint64_t buffer_id,
                                                       uint32_t shard_id);

  // Returns the read-only host buffer for `(buffer_id, shard_id)` (lock-free).
  absl::StatusOr<absl::Span<const uint8_t>> GetBuffer(uint64_t buffer_id,
                                                      uint32_t shard_id) const;

  // Returns the transfer `uuid` currently associated with the staged buffers,
  // if any.
  std::optional<uint64_t> uuid() const;

  // Resets readiness for all buffers and updates `uuid`. Callers must ensure
  // all prior readers and writers have drained before calling `Reset`.
  void Reset(std::optional<uint64_t> uuid = std::nullopt);

  // Returns the readiness future for weight tensor `buffer_id`.
  tsl::Future<> GetDataReadyFuture(uint64_t buffer_id) const;

  // Resolves readiness for `buffer_id`, or all pending buffers when omitted.
  absl::Status MarkReady(std::optional<uint64_t> buffer_id = std::nullopt);

  // Resolves all still-pending readiness futures with non-OK `status` without
  // allocating fresh pending futures, so both current waiters and subsequent
  // `GetDataReadyFuture` calls observe the failure until the next `Reset`.
  absl::Status FailPending(const absl::Status& status);

  // Stages bound source device weights into this store for |uuid| (D2H),
  // calling MarkReady(buffer_id) incrementally as tensors finish. Invoked by
  // WeightTransferEngine::StageWeights(uuid) after resetting this store.
  // Default implementation returns FailedPreconditionError (host-only store).
  virtual absl::Status StageWeights(uint64_t uuid);

  // Installs staged weights for |uuid| from this store onto bound destination
  // device buffers (H2D). Invoked by WeightTransferEngine::InstallWeights()
  // while this store is pinned against concurrent resets and staging writes.
  // Default implementation returns FailedPreconditionError (host-only store).
  virtual absl::Status InstallWeights(uint64_t uuid);

  // Releases any bound device buffer references or owners held by this store
  // and marks the device bridge shut down. Called by
  // WeightTransferEngine::Shutdown() outside |mu_| after all in-flight
  // StageWeights and InstallWeights calls have drained.
  virtual void ReleaseDeviceBindings() {}

 protected:
  // Precondition: |buffers| is non-empty, rectangular, and every non-empty
  // BufferSlot has a non-null data pointer.
  explicit HostStagingStore(std::vector<std::vector<BufferSlot>> buffers);

 private:

  absl::StatusOr<const BufferSlot*> GetSlot(uint64_t buffer_id,
                                            uint32_t shard_id) const;

  const std::vector<std::vector<BufferSlot>> buffers_;
  const size_t num_shards_;

  mutable absl::Mutex mu_;
  std::optional<uint64_t> uuid_ ABSL_GUARDED_BY(mu_);
  // Valid while unsettled; moved out and resolved unlocked upon settlement.
  std::vector<tsl::Promise<>> ready_promises_ ABSL_GUARDED_BY(mu_);
  std::vector<tsl::Future<>> ready_futures_ ABSL_GUARDED_BY(mu_);
};

}  // namespace tpu_raiden::weight_sync

#endif  // THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_HOST_STAGING_STORE_H_

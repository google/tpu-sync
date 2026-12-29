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

#ifndef THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_KV_CACHE_TRANSFER_SEND_SESSION_H_
#define THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_KV_CACHE_TRANSFER_SEND_SESSION_H_

#include <atomic>
#include <chrono>  // NOLINT(build/c++11)
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/optional.h"
#include "absl/types/span.h"
#include "xla/tsl/concurrency/future.h"
#include "tpu_sync/core/raw_transfer_core.h"
#include "tpu_sync/core/staging_arena.h"
#include "tpu_sync/kv_cache/data_connection_policy.h"
#include "tpu_sync/kv_cache/kv_cache_manager_base.h"
#include "tpu_sync/kv_cache/kv_cache_manager_with_transfer.h"
#include "tpu_sync/kv_cache/staging_manager.h"
#include "tpu_sync/kv_cache/transfer_plan.h"
#include "tpu_sync/rpc/raiden_service.pb.h"
#include "tpu_sync/transport/peer_endpoint.h"
#include "tpu_sync/transport/transfer_session.h"

namespace tpu_raiden {

// Encapsulates the per-transfer state and execution lifecycle of a producer
// pull-serve send operation, including block registration/validation,
// reference-counted drain and sticky-failure tracking, block readiness
// callbacks, and pipelined multi-layer D2H -> H2H execution. A send whose
// blocks are already host-resident (`BlockLocation::kHost`) skips staging and
// D2H and pushes every layer from the registered host blocks.
//
// Thread-safe: all mutable session state is synchronized via internal |mu_|.
// Lock ordering: when both |KVCacheManagerWithTransfer::mu_| and |mu_| are
// acquired, |KVCacheManagerWithTransfer::mu_| must be acquired first. |mu_| is
// a leaf lock and is never held across callbacks or manager calls.
class TransferSendSession
    : public TransferSession,
      public std::enable_shared_from_this<TransferSendSession> {
 public:
  // Resolves the data connection policy (TPU_RAIDEN_DATA_CONN_REUSE) and
  // creates a send session for |block_ids|, which name device blocks or, with
  // |source| kHost, blocks of the manager's host pool.
  static absl::StatusOr<std::shared_ptr<TransferSendSession>> Create(
      kv_cache::KVCacheManagerBase* base,
      StagingBlockAllocator* absl_nullable staging_allocator, uint64_t uuid,
      absl::Span<const int64_t> block_ids,
      std::chrono::steady_clock::time_point deadline,
      std::chrono::steady_clock::time_point register_start,
      BlockLocation source = BlockLocation::kDevice);

  // Creates a send session for a block-addressed resharding plan, acquiring
  // dynamic host staging when enabled.
  static absl::StatusOr<std::shared_ptr<TransferSendSession>>
  CreateFromActivePlan(kv_cache::KVCacheManagerBase* base,
                       StagingBlockAllocator* absl_nullable staging_allocator,
                       uint64_t uuid,
                       const ::tpu_sync::rpc::StartTransferRequest& request);

  ~TransferSendSession() override { ReleaseStagingBlocks(); }

  // The consumer's pull drives this send (see StartPush), so there is nothing
  // to start.
  absl::Status Start() override { return absl::OkStatus(); }

  void Finish(const absl::Status& status = absl::OkStatus()) override;

  bool TryBeginOp() override { return false; }

  // Counts one finished copy or push; marks the send done and releases its
  // staging resources if it was draining and waiting for this operation.
  // Under kPerTransfer that last operation first closes the idle data
  // connections to the consumer's endpoints.
  void EndOp() override;

  absl::Status GetStatus() const override {
    absl::MutexLock lock(mu_);
    return status_;
  }

  tsl::Future<> GetDoneFuture() const override { return done_future_; }

  // Returns summary metadata and failure diagnostics for this send session.
  // Only meaningful after `GetDoneFuture().IsReady()` returns true.
  TransferDetails Details() const;

  bool IsDraining() const override {
    absl::MutexLock lock(mu_);
    return draining_;
  }

  absl::optional<std::shared_ptr<const TransferPlan>> plan() const override {
    if (transfer_plan_ == nullptr || done_future_.IsReady()) {
      return absl::nullopt;
    }
    return transfer_plan_;
  }

  static constexpr char kReadWithdrawnReason[] =
      "host read withdrawn before pull";

  // Returns true only when this call withdrew an unpulled host read.
  bool TryCancelRead();

  // Validates deadline, requested blocks, and single-pull invariant, then marks
  // |pull_started_| true. Throws std::runtime_error or std::invalid_argument on
  // violation.
  void ValidateAndBeginPull(const std::vector<int64_t>& requested_block_ids,
                            std::chrono::steady_clock::time_point now);

  // Returns layer |major_dimension_idx|'s D2H copy future once StartPush has
  // created it (its copy may not have been issued yet): it resolves with the
  // copy's status, or with the send's failure if the copy is never issued.
  // Returns an already-OK future if the session holds no future for the layer
  // (StartPush has not run, or the send released its staging).
  tsl::Future<> GetDataReadyFuture(size_t major_dimension_idx) override;

  // Serves a pull of |src_block_ids| into the consumer's host blocks
  // |dst_block_ids|: stages device blocks into host staging and runs the
  // multi-layer D2H copy and pipelined H2H push, or pushes host-resident
  // blocks directly.
  void StartPush(
      const std::vector<transport::PeerEndpoint>& remote_data_endpoints,
      const std::vector<int64_t>& src_block_ids,
      const std::vector<int64_t>& dst_block_ids);

  // Coalesces contiguous (src_block_ids, dst_block_ids) block runs into
  // CopySpec segments.
  static CopySpec BuildCoalescedCopySpec(
      const std::vector<int64_t>& src_block_ids,
      const std::vector<int64_t>& dst_block_ids);

  // Returns the buffer the device-to-host copy leased to |layer_idx|.
  absl::StatusOr<size_t> ResolveStagingSlot(size_t layer_idx) override {
    return LookupStagingSlot(layer_idx);
  }

  // Always returns kFailedPrecondition: a send session never receives data.
  absl::Status OnDataReceived(size_t major_dimension_idx,
                              absl::Span<const int> minor_dimension_indices,
                              absl::Span<const int> shard_ids) override;

  std::chrono::steady_clock::time_point deadline() const override {
    return deadline_;
  }

 private:
  // Returns the host layer buffer leased to |layer_idx|, leasing one when it
  // has none and blocking while every buffer is in use. There is one buffer
  // per layer on a full host mirror, so the lease is then layer_idx itself
  // and never waits. A timeout fails the send in the staging phase.
  absl::StatusOr<size_t> AcquireStagingSlot(size_t layer_idx);

  // Returns the host layer buffer currently leased to |layer_idx|, or
  // kFailedPrecondition if |layer_idx| holds no lease.
  absl::StatusOr<size_t> LookupStagingSlot(size_t layer_idx) const;

  TransferSendSession(kv_cache::KVCacheManagerBase* base,
                      StagingBlockAllocator* staging_allocator, uint64_t uuid,
                      std::chrono::steady_clock::time_point deadline,
                      std::chrono::steady_clock::time_point register_start,
                      DataConnectionReuse data_connection_reuse,
                      std::shared_ptr<const TransferPlan> plan = nullptr,
                      BlockLocation source = BlockLocation::kDevice);

  // Describes a block ID that appears more than once in a single registration,
  // along with the indices of its first two occurrences.
  struct DuplicateBlock {
    int64_t block_id;
    size_t first_index;
    size_t duplicate_index;
  };

  // Populates `registered_block_set_` from `block_ids`. Returns the first
  // duplicate block ID and its indices if any duplicate is present, or
  // `std::nullopt` when all IDs are unique.
  std::optional<DuplicateBlock> PopulateRegisteredBlocks(
      absl::Span<const int64_t> block_ids);
  void ValidateRequestedBlocksLocked(
      const std::vector<int64_t>& requested_block_ids) const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  void ReleaseStagingBlocks();
  void ReleaseStagingBlocksLocked() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  // RAII helper that resolves |done_promise_| after |mu_| is released.
  // Declare before `absl::MutexLock lock(mu_)` so destruction runs unlocked.
  struct DoneSettlement {
    tsl::Promise<> promise;
    absl::Status status;
    DoneSettlement() = default;
    DoneSettlement(const DoneSettlement&) = delete;
    DoneSettlement& operator=(const DoneSettlement&) = delete;
    ~DoneSettlement() {
      if (promise) {
        promise.Set(std::move(status));
      }
    }
  };

  // Marks the session as draining with `status`. If `status` is not OK,
  // attributes the failure to `phase` if provided, or else to the earliest
  // step still running (see `CurrentPhaseLocked()`).
  void FinishLocked(const absl::Status& status,
                    std::optional<absl::string_view> phase,
                    DoneSettlement* settlement)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  // Returns the earliest step of this send still running, as named in
  // `TransferDetails::phase`.
  absl::string_view CurrentPhaseLocked() const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  void EndSendOpLocked(DoneSettlement* settlement)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  absl::Status AcquireStagingWithRetry(int64_t num_blocks);
  void SendNextLayer(size_t l);

  mutable absl::Mutex mu_;
  kv_cache::KVCacheManagerBase* const base_ = nullptr;
  StagingBlockAllocator* const staging_allocator_ = nullptr;
  const uint64_t uuid_ = 0;
  const std::chrono::steady_clock::time_point deadline_;
  const std::chrono::steady_clock::time_point register_start_;
  // TPU_RAIDEN_DATA_CONN_REUSE as resolved when the session was created.
  const DataConnectionReuse data_connection_reuse_;
  const std::shared_ptr<const TransferPlan> transfer_plan_;
  // Where the registered blocks live.
  const BlockLocation source_;
  StagingAllocation staging_ ABSL_GUARDED_BY(mu_);
  absl::flat_hash_set<int64_t> registered_block_set_ ABSL_GUARDED_BY(mu_);
  absl::Status status_ ABSL_GUARDED_BY(mu_);
  // The transfer phase in which the send failed; populated when `status_` is
  // set to a non-OK status.
  absl::string_view failed_phase_ ABSL_GUARDED_BY(mu_);
  bool pull_started_ ABSL_GUARDED_BY(mu_) = false;
  // Copies and pushes issued for this send whose completion has not been
  // observed. The staging they read and write is held until it is zero.
  int in_flight_ ABSL_GUARDED_BY(mu_) = 0;
  // The outcome is decided (failed, or every push done) and the send
  // waits for its in-flight work before it is reported.
  bool draining_ ABSL_GUARDED_BY(mu_) = false;
  // Valid while unsettled; moved out and resolved unlocked upon settlement.
  tsl::Promise<> done_promise_ ABSL_GUARDED_BY(mu_);
  tsl::Future<> done_future_;
  // The last op already closed the idle data connections (kPerTransfer).
  bool connections_released_ ABSL_GUARDED_BY(mu_) = false;
  std::chrono::steady_clock::time_point completed_at_ ABSL_GUARDED_BY(mu_);
  std::vector<raiden::PjRtCopyFuture> d2h_layer_futures_ ABSL_GUARDED_BY(mu_);
  // The consumer's data endpoints, populated once `StartPush` serves its pull.
  std::vector<transport::PeerEndpoint> remote_data_endpoints_
      ABSL_GUARDED_BY(mu_);
  std::vector<int> src_ints_ ABSL_GUARDED_BY(mu_);
  std::vector<int> dst_ints_ ABSL_GUARDED_BY(mu_);
  std::atomic<size_t> remaining_h2h_layers_{0};
  std::atomic<bool> cancelled_{false};
  StagingLayerManager staging_layer_manager_;
};

}  // namespace tpu_raiden

#endif  // THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_KV_CACHE_TRANSFER_SEND_SESSION_H_

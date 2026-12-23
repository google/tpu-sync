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

#ifndef THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_WEIGHT_TRANSFER_SESSION_MANAGER_H_
#define THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_WEIGHT_TRANSFER_SESSION_MANAGER_H_

#include <chrono>  // NOLINT(build/c++11)
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/optional.h"
#include "absl/types/span.h"
#include "xla/tsl/concurrency/future.h"
#include "tpu_sync/common/control_pipe/control_pipe.h"
#include "tpu_sync/proto/transfer_plan.pb.h"
#include "tpu_sync/proto/weight_transfer_service.pb.h"
#include "tpu_sync/transport/transfer_session.h"
#include "tpu_sync/weight_sync/lib/grpc_transport_client.h"
#include "tpu_sync/weight_sync/weight_grpc_transport_delegate.h"

namespace tpu_raiden::weight_sync {

enum class WeightTransferSessionType {
  kPushSend,
  kPullSend,
  kPushReceive,
  kPullReceive,
};

// Creation options for WeightTransferSessionManager::CreateSession().
// TODO(justinlu): Simplify WeightTransferSessionOptions instead of combining
// send-only and receive-only fields in a single flat struct.
struct WeightTransferSessionOptions {
  std::chrono::steady_clock::time_point deadline =
      std::chrono::steady_clock::time_point::max();

  // Send-only (kPushSend, kPullSend).
  std::shared_ptr<const void> host_buffer_owner = nullptr;
  std::function<tsl::Future<>(size_t major_dimension_idx)>
      data_ready_future_provider = nullptr;

  // Receive-only (kPushReceive, kPullReceive).
  std::function<absl::Status(uint64_t layer_idx)> on_layer_received = nullptr;
  // Pull-mode (kPullSend, kPullReceive): per-bundle control server endpoints
  // queried/published via the manager's ControlPipe, plus (for kPullReceive)
  // optional per-(bundle_id, src_host) overrides and (for kPullSend) the local
  // data-plane endpoint ("host:port") published via PublishBundlesRequest.
  absl::flat_hash_map<uint64_t, std::string> bundle_controllers;
  absl::flat_hash_map<std::pair<uint64_t, int32_t>, std::string>
      src_host_bundle_controllers;
  std::string publish_peer_endpoint;
  std::chrono::steady_clock::time_point publish_deadline =
      std::chrono::steady_clock::time_point::max();
  // Expected number of destination jobs pulling each batch for V2
  // HostTransferPlan pull-send sessions (0 defaults to 1).
  uint32_t expected_pull_count = 0;
};

// Manages weight transfer sessions keyed by caller-provided session_id, while
// transfer uuid identifies the overall transfer across hops. Enforces at most
// one ongoing transfer (active_transfer_uuid_) and at most one active receive
// session within it (to avoid host staging buffer collisions), while allowing
// multiple concurrent send sessions for the same transfer (supporting weight
// relay). Thread-safe.
class WeightTransferSessionManager {
 public:
  using HostBufferProvider = std::function<absl::StatusOr<absl::Span<uint8_t>>(
      uint64_t buffer_id, uint32_t shard_id)>;

  // |client| (required for push-send/pull-receive), optional |delegate|
  // (registers passive kPushReceive and kPullSend sessions by transfer uuid),
  // and optional |control_pipe| (required for pull-mode discovery/publishing)
  // are non-owning and must outlive this manager.
  WeightTransferSessionManager(GrpcTransportClient* client,
                               WeightGrpcTransportDelegate* delegate,
                               HostBufferProvider host_buffer_provider,
                               ControlPipe* control_pipe);

  // Cancels, drains, and unregisters all active sessions.
  ~WeightTransferSessionManager();

  WeightTransferSessionManager(const WeightTransferSessionManager&) = delete;
  WeightTransferSessionManager& operator=(const WeightTransferSessionManager&) =
      delete;

  // Creates and registers a session executing a |host_plan| for transfer
  // |uuid|. Supports kPushSend, kPushReceive, kPullSend, and kPullReceive.
  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> CreateSession(
      uint64_t session_id, WeightTransferSessionType type, uint64_t uuid,
      std::shared_ptr<const ::tpu_sync::proto::HostTransferPlan> host_plan,
      absl::Span<const uint64_t> bundle_ids,
      absl::Span<const ::tpu_sync::proto::JobEntityProto> dst_jobs,
      WeightTransferSessionOptions options = {});

  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> GetSession(
      uint64_t session_id) const;

  // Returns true if any session (other than |exclude_session_id| if provided)
  // is still unsettled.
  bool HasActiveSession(
      absl::optional<uint64_t> exclude_session_id = absl::nullopt) const;

  // Returns a completion future covering all sessions of |uuid| on this host
  // (or its archived terminal status if |uuid| was evicted by a newer
  // transfer), or an immediately ready NotFoundError future if unknown or
  // evicted from completed-transfer history.
  tsl::Future<> GetTransferDoneFuture(uint64_t uuid) const;

  absl::Status DeleteSession(uint64_t session_id, const absl::Status& status);

 private:
  friend class WeightTransferEngine;

  static constexpr size_t kMaxCompletedTransferOutcomes = 256;

  // Expires past-deadline sessions (matching CreateSession), moves all settled
  // sessions out of the manager, and returns them so callers can destroy them
  // outside their own locks (e.g. when a session destructor joins worker
  // threads). Archives completed transfer outcomes when all sessions of the
  // active transfer have settled.
  std::vector<std::shared_ptr<::tpu_raiden::TransferSession>>
  ExpireAndEvictSettledSessions() ABSL_LOCKS_EXCLUDED(mu_);

  // Finishes sessions whose deadline has passed outside |mu_| so a subsequent
  // GarbageCollectSessions() can evict them.
  void ExpireTimedOutSessions() ABSL_LOCKS_EXCLUDED(mu_);

  // Moves settled sessions out of |sessions_| into |evicted| so callers can
  // destroy them after releasing |mu_|, archiving the terminal transfer status
  // when all sessions of |active_transfer_uuid_| have settled.
  void GarbageCollectSessions(
      std::vector<std::shared_ptr<::tpu_raiden::TransferSession>>& evicted)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);

  void RecordCompletedTransferOutcomeLocked(uint64_t uuid, absl::Status status)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);

  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>>
  CreateAndRegisterSession(
      uint64_t session_id, WeightTransferSessionType type, uint64_t uuid,
      absl::FunctionRef<
          absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>>()>
          factory);

  GrpcTransportClient* const client_;
  WeightGrpcTransportDelegate* const delegate_;
  ControlPipe* const control_pipe_;
  HostBufferProvider host_buffer_provider_;

  mutable absl::Mutex mu_;
  // Non-null while a transfer is ongoing; absl::nullopt means safe to start a
  // new transfer.
  absl::optional<uint64_t> active_transfer_uuid_ ABSL_GUARDED_BY(mu_);
  // Non-null while a receive session is active; absl::nullopt means safe to
  // start a new receive session.
  absl::optional<uint64_t> active_receive_session_id_ ABSL_GUARDED_BY(mu_);
  absl::flat_hash_map<uint64_t, std::shared_ptr<::tpu_raiden::TransferSession>>
      sessions_ ABSL_GUARDED_BY(mu_);
  // First non-OK terminal status observed among settled sessions of
  // |active_transfer_uuid_| that were evicted while sibling sessions remained.
  absl::Status active_transfer_evicted_status_ ABSL_GUARDED_BY(mu_);
  // Bounded FIFO of recent completed transfer outcomes retained after GC so
  // uuid-based waiters can inspect terminal status even after a newer transfer
  // starts.
  std::deque<uint64_t> completed_transfer_order_ ABSL_GUARDED_BY(mu_);
  absl::flat_hash_map<uint64_t, absl::Status> completed_transfer_outcomes_
      ABSL_GUARDED_BY(mu_);
};

}  // namespace tpu_raiden::weight_sync

#endif  // THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_WEIGHT_TRANSFER_SESSION_MANAGER_H_

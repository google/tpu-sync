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

#ifndef THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_WEIGHT_SEND_SESSION_H_
#define THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_WEIGHT_SEND_SESSION_H_

#include <chrono>  // NOLINT(build/c++11)
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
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
#include "tpu_sync/weight_sync/lib/grpc_transport_types.h"
#include "tpu_sync/weight_sync/weight_transfer_spec.h"

namespace tpu_raiden::weight_sync {

struct WeightSendSessionOptions {
  std::chrono::steady_clock::time_point deadline =
      std::chrono::steady_clock::time_point::max();
  // Optional owner keeping source host buffers alive until transfer completion.
  std::shared_ptr<const void> host_buffer_owner = nullptr;
  // Optional provider returning a valid future that resolves once host memory
  // for |major_dimension_idx| (layer_idx) is ready to read (e.g. D2H complete).
  // Must be thread-safe for concurrent calls across push workers and pull RPCs.
  // When unset, all layers are treated as immediately ready.
  std::function<tsl::Future<>(size_t major_dimension_idx)>
      data_ready_future_provider = nullptr;
  // Optional worker concurrency cap for V2 HostTransferPlan push-send sessions
  // (0 uses the default).
  int max_concurrency = 0;
  // Optional pull-send publishing configuration: non-owning |control_pipe|
  // (must outlive the session) whose client publishes |publish_peer_endpoint|
  // via PublishBundlesRequest in PullSendSession::Start(). When
  // |controller_address| or |bundle_controllers| is non-empty, every bundle in
  // |specs| must resolve to a non-empty controller endpoint, and both
  // |control_pipe| and |publish_peer_endpoint| must be set.
  ControlPipe* control_pipe = nullptr;
  std::string controller_address;
  absl::flat_hash_map<uint64_t, std::string> bundle_controllers;
  std::string publish_peer_endpoint;
  // Optional upper bound on the PublishBundles phase in PullSendSession::Start
  // (further capped by |deadline| and a finite internal maximum).
  std::chrono::steady_clock::time_point publish_deadline =
      std::chrono::steady_clock::time_point::max();
};

// Base class for whole-model weight send sessions implementing TransferSession
// from per-bundle WeightTransferSpec entries (host-buffer transfer only; D2H
// is handled externally). Thread-safe.
class WeightSendSession : public ::tpu_raiden::TransferSession {
 public:
  using ConstHostBufferProvider =
      std::function<absl::StatusOr<absl::Span<const uint8_t>>(
          uint64_t buffer_id, uint32_t shard_id)>;

  // Creates an active push-based send session from |specs| using non-owning
  // |client| (which must outlive the session) and |host_buffer_provider| to
  // resolve source host buffers for each (buffer_id, src_shard_idx). |specs|
  // must be non-empty, share a single non-negative uuid, have unique
  // bundle_ids, and map disjoint buffer_id values across bundles.
  static absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>>
  CreatePushSendSession(GrpcTransportClient* client,
                        const std::vector<WeightTransferSpec>& specs,
                        ConstHostBufferProvider host_buffer_provider,
                        WeightSendSessionOptions options = {});

  // Creates an active push-based send session from a V2 |host_plan|
  // (PLAN_ROLE_SEND), streaming N-D CopyDescriptors lazily across
  // |dst_jobs| via |client|. CopyOps whose src_host != host_plan->host_id() are
  // dropped. |bundle_ids| optionally restricts execution to a subset of bundles
  // (empty selects all).
  static absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>>
  CreatePushSendSession(
      GrpcTransportClient* client, uint64_t uuid,
      std::shared_ptr<const ::tpu_sync::proto::HostTransferPlan> host_plan,
      absl::Span<const uint64_t> bundle_ids,
      absl::Span<const ::tpu_sync::proto::JobEntityProto> dst_jobs,
      ConstHostBufferProvider host_buffer_provider,
      WeightSendSessionOptions options = {});

  // Creates a passive pull-based send session from |specs| using
  // |host_buffer_provider| to resolve source host buffers for each
  // (buffer_id, src_shard_idx). |specs| must be non-empty, share a single
  // non-negative uuid, have unique bundle_ids, and map disjoint buffer_id
  // values across bundles.
  static absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>>
  CreatePullSendSession(const std::vector<WeightTransferSpec>& specs,
                        ConstHostBufferProvider host_buffer_provider,
                        WeightSendSessionOptions options = {});

  ~WeightSendSession() override = default;

  uint64_t uuid() const { return uuid_; }

  // Serves an incoming PullChunks RPC for passive pull-based send sessions.
  // Push send sessions return FailedPreconditionError. Thread-safe.
  virtual absl::StatusOr<PullChunksResponse> OnPullChunks(
      const PullChunksRequest& request);

  tsl::Future<> GetDoneFuture() const override;
  void Finish(const absl::Status& status = absl::OkStatus()) override;
  // Send sessions never accept external incoming pushes.
  bool TryBeginOp() override { return false; }
  void EndOp() override;
  absl::Status GetStatus() const override;
  bool IsDraining() const override;
  absl::StatusOr<size_t> ResolveStagingSlot(size_t unit) override;
  // Send sessions never receive data; always returns FailedPreconditionError.
  absl::Status OnDataReceived(size_t major_dimension_idx,
                              absl::Span<const int> minor_dimension_indices,
                              absl::Span<const int> shard_ids) override;
  tsl::Future<> GetDataReadyFuture(size_t major_dimension_idx) override;
  absl::optional<std::shared_ptr<const ::tpu_raiden::TransferPlan>> plan()
      const override;
  std::chrono::steady_clock::time_point deadline() const override;

 protected:
  using DataReadyFutureProvider =
      std::function<tsl::Future<>(size_t major_dimension_idx)>;

  WeightSendSession(
      uint64_t uuid, std::chrono::steady_clock::time_point deadline,
      std::shared_ptr<const void> host_buffer_owner = nullptr,
      DataReadyFutureProvider data_ready_future_provider = nullptr);

  absl::Status MarkStarted(bool allow_already_succeeded = false);
  bool TryBeginInternalOp();
  void EndInternalOp();

  const uint64_t uuid_;
  const std::chrono::steady_clock::time_point deadline_;
  std::shared_ptr<const void> host_buffer_owner_;
  DataReadyFutureProvider data_ready_future_provider_;

  mutable absl::Mutex mu_;
  bool started_ ABSL_GUARDED_BY(mu_) = false;
  size_t in_flight_ ABSL_GUARDED_BY(mu_) = 0;
  bool draining_ ABSL_GUARDED_BY(mu_) = false;
  absl::Status status_ ABSL_GUARDED_BY(mu_);
  // Valid while unsettled; moved out and resolved unlocked upon settlement.
  tsl::Promise<> done_promise_ ABSL_GUARDED_BY(mu_);
  tsl::Future<> done_future_;
};

}  // namespace tpu_raiden::weight_sync

#endif  // THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_WEIGHT_SEND_SESSION_H_

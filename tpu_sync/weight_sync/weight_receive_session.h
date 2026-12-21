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

#ifndef THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_WEIGHT_RECEIVE_SESSION_H_
#define THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_WEIGHT_RECEIVE_SESSION_H_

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
#include "tpu_sync/rpc/raiden_service.pb.h"
#include "tpu_sync/transport/transfer_session.h"
#include "tpu_sync/weight_sync/lib/grpc_transport_client.h"
#include "tpu_sync/weight_sync/weight_transfer_spec.h"

namespace tpu_raiden::weight_sync {

struct WeightReceiveSessionOptions {
  std::chrono::steady_clock::time_point deadline =
      std::chrono::steady_clock::time_point::max();
  std::function<absl::Status(uint64_t layer_idx)> on_layer_received = nullptr;
  // Required for pull receive: non-owning |control_pipe| (must outlive the
  // session) whose client queries each bundle's control server via
  // GetAvailablePeersRequest and publishes |publish_peer_endpoint| via
  // PublishBundlesRequest as each bundle completes. Every bundle in the session
  // must have a non-empty entry in |bundle_controllers|; different bundles may
  // share the same control server endpoint.
  ControlPipe* control_pipe = nullptr;
  absl::flat_hash_map<uint64_t, std::string> bundle_controllers;
  std::string publish_peer_endpoint;
};

// Base class for whole-model weight receive sessions implementing
// TransferSession from per-bundle WeightTransferSpec entries (host-buffer
// transfer only; H2D is handled externally). Incoming pushes and data are
// admitted only after Start(). Thread-safe.
class WeightReceiveSession : public ::tpu_raiden::TransferSession {
 public:
  using HostBufferProvider = std::function<absl::StatusOr<absl::Span<uint8_t>>(
      uint64_t buffer_id, uint32_t shard_id)>;
  using OnLayerReceivedCallback =
      std::function<absl::Status(uint64_t layer_idx)>;

  // Creates an active pull-based receive session from |specs| using non-owning
  // |client| (must be non-null and outlive the session) and
  // |host_buffer_provider| to resolve destination host buffers for each
  // (buffer_id, dst_shard_idx). |specs| must be non-empty, share a single
  // non-negative uuid, have unique bundle_ids, and map disjoint buffer_id
  // values across bundles.
  static absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>>
  CreatePullReceiveSession(GrpcTransportClient* client,
                           const std::vector<WeightTransferSpec>& specs,
                           HostBufferProvider host_buffer_provider,
                           WeightReceiveSessionOptions options = {});

  // Creates a passive push-based receive session from a V1 StartTransferRequest
  // (used by WeightSynchronizerBase::PrepareVersionedReceive), tracking
  // expected chunk batches per buffer from |expected_layer_chunk_counts()|.
  // Admits incoming pushes and data only after Start(); Start() takes only
  // session-internal leaf locks and neither blocks nor calls back into the
  // manager.
  static absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>>
  CreatePushReceiveSession(const ::tpu_sync::rpc::StartTransferRequest& request,
                           WeightReceiveSessionOptions options = {});

  // Creates a passive push-based receive session from |specs|, tracking
  // expected chunk batches per buffer from |expected_layer_chunk_counts()|.
  // |specs| must be non-empty, share a single non-negative uuid, have unique
  // bundle_ids, and map disjoint buffer_id values across bundles. Admits
  // incoming pushes and data only after Start(); Start() takes only
  // session-internal leaf locks and neither blocks nor calls back into the
  // manager.
  static absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>>
  CreatePushReceiveSession(const std::vector<WeightTransferSpec>& specs,
                           WeightReceiveSessionOptions options = {});

  // Creates a passive push-based receive session from a V2 |host_plan|
  // (PLAN_ROLE_RECV), tracking expected incoming chunk batches per tensor
  // from distinct (src_host, dst_targets[0].local_shard_indices[0]) pairs and
  // fanning out completed primary shard buffers to any secondary
  // local_shard_indices[1..] via |host_buffer_provider| before invoking
  // |options.on_layer_received|. |bundle_ids| optionally restricts tracking to
  // a subset of bundles (empty selects all).
  static absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>>
  CreatePushReceiveSession(uint64_t uuid,
                           const ::tpu_sync::proto::HostTransferPlan& host_plan,
                           absl::Span<const uint64_t> bundle_ids,
                           HostBufferProvider host_buffer_provider,
                           WeightReceiveSessionOptions options = {});

  ~WeightReceiveSession() override;

  uint64_t uuid() const { return uuid_; }

  tsl::Future<> GetDoneFuture() const override;
  void Finish(const absl::Status& status = absl::OkStatus()) override;
  bool TryBeginOp() override;
  void EndOp() override;
  absl::Status GetStatus() const override;
  bool IsDraining() const override;
  absl::StatusOr<size_t> ResolveStagingSlot(size_t unit) override;
  absl::Status OnDataReceived(size_t major_dimension_idx,
                              absl::Span<const int> minor_dimension_indices,
                              absl::Span<const int> shard_ids) override;
  tsl::Future<> GetDataReadyFuture(size_t major_dimension_idx) override;
  absl::optional<std::shared_ptr<const ::tpu_raiden::TransferPlan>> plan()
      const override;
  std::chrono::steady_clock::time_point deadline() const override;

 protected:
  using BufferCountsPerBundle =
      absl::flat_hash_map<uint64_t, absl::flat_hash_map<uint64_t, size_t>>;
  using OnBundleCompletedCallback = std::function<void(uint64_t bundle_id)>;

  WeightReceiveSession(uint64_t uuid, BufferCountsPerBundle expected_per_bundle,
                       std::chrono::steady_clock::time_point deadline,
                       OnLayerReceivedCallback on_layer_received = nullptr,
                       OnBundleCompletedCallback on_bundle_completed = nullptr);

  // Marks the session as started; returns FailedPreconditionError if already
  // started, draining, or done. When |complete_immediately| is true, also marks
  // the session draining and done under the same lock.
  absl::Status MarkStarted(bool complete_immediately = false);

  // Internal operation reference counting for subclasses that reject external
  // TryBeginOp() calls. TryBeginInternalOp() returns OkStatus() after
  // incrementing in_flight_, or the sticky failure status /
  // FailedPreconditionError if not started, draining, or done.
  absl::Status TryBeginInternalOp();
  void EndInternalOp();

  // Returns true when no expected chunk batches remain.
  bool HasNoRemainingBatches() const;

  const uint64_t uuid_;
  const std::chrono::steady_clock::time_point deadline_;
  OnLayerReceivedCallback on_layer_received_;
  OnBundleCompletedCallback on_bundle_completed_;

  mutable absl::Mutex mu_;
  bool started_ ABSL_GUARDED_BY(mu_) = false;
  size_t in_flight_ ABSL_GUARDED_BY(mu_) = 0;
  bool draining_ ABSL_GUARDED_BY(mu_) = false;
  absl::Status status_ ABSL_GUARDED_BY(mu_);
  // Valid while unsettled; moved out and resolved unlocked upon settlement.
  tsl::Promise<> done_promise_ ABSL_GUARDED_BY(mu_);
  tsl::Future<> done_future_;

 private:
  // Tracks per-buffer chunk batch progress and buffer completion for a single
  // bundle, fulfilling its promise once all expected buffers complete (or
  // settling it on early session termination). Thread-safe.
  class BundleTracker {
   public:
    explicit BundleTracker(
        absl::flat_hash_map<uint64_t, size_t> expected_per_buffer);

    BundleTracker(const BundleTracker&) = delete;
    BundleTracker& operator=(const BundleTracker&) = delete;

    // Returns the bundle's readiness future generated from |promise_|
    // (lock-free).
    tsl::Future<> GetReadyFuture() const { return promise_.future(); }

    // Records arrival of one chunk batch for |buffer_id|. When |buffer_id|'s
    // remaining batch count reaches zero, invokes |on_buffer_received| (if
    // non-null) unlocked; if it succeeds and this was the final buffer in the
    // bundle, fulfills |promise_| with OkStatus (unlocked).
    absl::Status RecordBufferBatch(
        uint64_t buffer_id, const OnLayerReceivedCallback& on_buffer_received);

    // Aborts the bundle with non-OK |status| (unlocked) if not already
    // completed.
    void Abort(const absl::Status& status);

   private:
    // Records completion of one buffer in this bundle. Returns true when the
    // final buffer completes.
    bool OnBufferCompletedLocked() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);

    tsl::PromiseOnce<> promise_;
    absl::Mutex mu_;
    absl::flat_hash_map<uint64_t, size_t> remaining_per_buffer_
        ABSL_GUARDED_BY(mu_);
    size_t remaining_buffers_ ABSL_GUARDED_BY(mu_) = 0;
  };

  // Aborts any still-incomplete bundle trackers (outside locks) and resolves
  // |done_promise| with |terminal_status|.
  void AbortPendingBundlesAndComplete(tsl::Promise<> done_promise,
                                      const absl::Status& terminal_status);

  // Populated once in the constructor and never mutated; map lookups are
  // lock-free.
  absl::flat_hash_map<uint64_t, uint64_t> buffer_to_bundle_;
  absl::flat_hash_map<uint64_t, std::unique_ptr<BundleTracker>> bundles_;
};

}  // namespace tpu_raiden::weight_sync

#endif  // THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_WEIGHT_RECEIVE_SESSION_H_

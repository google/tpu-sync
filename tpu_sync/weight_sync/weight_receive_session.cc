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

#include "tpu_sync/weight_sync/weight_receive_session.h"

#include <algorithm>
#include <chrono>  // NOLINT(build/c++11)
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <tuple>
#include <utility>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/time.h"
#include "absl/types/optional.h"
#include "absl/types/span.h"
#include "xla/tsl/concurrency/future.h"
#include "tpu_sync/common/control_pipe/control_pipe.h"
#include "tpu_sync/common/control_pipe/control_pipe_client.h"
#include "tpu_sync/proto/transfer_plan.pb.h"
#include "tpu_sync/proto/weight_transfer_service.pb.h"
#include "tpu_sync/rpc/raiden_service.pb.h"
#include "tpu_sync/transport/transfer_session.h"
#include "tpu_sync/weight_sync/lib/grpc_transport_client.h"
#include "tpu_sync/weight_sync/lib/grpc_transport_types.h"
#include "tpu_sync/weight_sync/weight_transfer_rpc_traits.h"
#include "tpu_sync/weight_sync/weight_transfer_spec.h"

namespace tpu_raiden::weight_sync {
namespace {

using BundleControllerMap = absl::flat_hash_map<uint64_t, std::string>;

constexpr absl::Duration kInitialPeerRetryBackoff = absl::Milliseconds(10);
constexpr absl::Duration kMaxPeerRetryBackoff = absl::Milliseconds(200);

bool IsRetryablePeerDiscoveryError(const absl::Status& status) {
  return status.code() == absl::StatusCode::kNotFound ||
         status.code() == absl::StatusCode::kUnavailable;
}

absl::Status MakePeerDiscoveryDeadlineError(const absl::Status& last_error) {
  if (last_error.ok()) {
    return absl::DeadlineExceededError(
        "PullReceiveSession deadline exceeded before GetAvailablePeers");
  }
  return absl::DeadlineExceededError(
      absl::StrCat("PullReceiveSession deadline exceeded waiting for available "
                   "peers (last error: ",
                   last_error.ToString(), ")"));
}

absl::string_view ResolveControllerAddress(
    const BundleControllerMap& bundle_controllers, uint64_t bundle_id) {
  auto it = bundle_controllers.find(bundle_id);
  if (it != bundle_controllers.end()) {
    return it->second;
  }
  return {};
}

// Queries |control_pipe| at |controller_address| for available source peers
// serving (|uuid|, |bundle_id|).
absl::StatusOr<std::vector<std::string>> GetAvailablePeers(
    ControlPipe* control_pipe, absl::string_view controller_address,
    uint64_t uuid, uint64_t bundle_id, absl::Duration timeout) {
  ::tpu_sync::proto::GetAvailablePeersRequest peer_req;
  peer_req.set_uuid(uuid);
  peer_req.set_bundle_id(bundle_id);
  ABSL_ASSIGN_OR_RETURN(
      ::tpu_sync::proto::GetAvailablePeersResponse peer_resp,
      control_pipe->client()->Call(controller_address, peer_req, timeout));
  if (peer_resp.peer_endpoints().empty() ||
      peer_resp.peer_endpoints(0).empty()) {
    return absl::NotFoundError(
        absl::StrCat("Controller returned no available peers for uuid=", uuid,
                     ", bundle_id=", bundle_id));
  }
  return std::vector<std::string>(peer_resp.peer_endpoints().begin(),
                                  peer_resp.peer_endpoints().end());
}

// Publishes availability of (|uuid|, |bundle_id|) at |peer_endpoint| to
// |controller_address| over |control_pipe|.
absl::Status PublishBundle(ControlPipe* control_pipe,
                           absl::string_view controller_address, uint64_t uuid,
                           uint64_t bundle_id, absl::string_view peer_endpoint,
                           absl::Duration timeout) {
  ::tpu_sync::proto::PublishBundlesRequest req;
  req.set_uuid(uuid);
  req.add_bundle_ids(bundle_id);
  req.set_peer_endpoint(std::string(peer_endpoint));
  return control_pipe->client()
      ->Call(controller_address, req, timeout)
      .status();
}

// Builds a best-effort bundle completion callback that publishes each completed
// bundle to its assigned control server in |bundle_controllers| over
// |control_pipe|.
std::function<void(uint64_t)> MakePublishBundleCallback(
    ControlPipe* control_pipe,
    std::shared_ptr<const BundleControllerMap> bundle_controllers,
    std::string publish_peer_endpoint, uint64_t uuid,
    std::chrono::steady_clock::time_point deadline) {
  return [control_pipe, bundle_controllers = std::move(bundle_controllers),
          publish_peer_endpoint = std::move(publish_peer_endpoint), uuid,
          deadline](uint64_t bundle_id) {
    absl::Duration timeout = absl::ZeroDuration();
    if (deadline != std::chrono::steady_clock::time_point::max()) {
      auto now = std::chrono::steady_clock::now();
      if (now >= deadline) {
        LOG(WARNING) << "Skipping PublishBundles for uuid=" << uuid
                     << ", bundle_id=" << bundle_id
                     << ": session deadline exceeded";
        return;
      }
      timeout = absl::FromChrono(deadline - now);
    }
    const absl::string_view target_controller =
        ResolveControllerAddress(*bundle_controllers, bundle_id);
    absl::Status status =
        PublishBundle(control_pipe, target_controller, uuid, bundle_id,
                      publish_peer_endpoint, timeout);
    if (!status.ok()) {
      LOG(WARNING) << "Failed to publish bundle_id=" << bundle_id
                   << " for uuid=" << uuid << " at " << publish_peer_endpoint
                   << " to " << target_controller << ": " << status;
    }
  };
}

// Active weight receive session that pulls model weight chunk batches across
// one or more bundles, resolving each bundle's source peer via
// ControlPipe::client() (GetAvailablePeersRequest), pulling via
// GrpcTransportClient::PullChunks(), and publishing completed bundles via
// PublishBundlesRequest (best-effort).
class PullReceiveSession final : public WeightReceiveSession {
 public:
  struct PullTask {
    uint64_t bundle_id = 0;
    uint64_t buffer_id = 0;
    uint32_t shard_id = 0;
    uint64_t chunk_batch_id = 0;
    absl::Span<uint8_t> dst_buffer;
  };

  PullReceiveSession(
      GrpcTransportClient* client, uint64_t uuid, int max_concurrency,
      std::vector<PullTask> tasks, BufferCountsPerBundle expected_per_bundle,
      std::shared_ptr<const BundleControllerMap> bundle_controllers,
      WeightReceiveSessionOptions options)
      : WeightReceiveSession(
            uuid, std::move(expected_per_bundle), options.deadline,
            std::move(options.on_layer_received),
            MakePublishBundleCallback(options.control_pipe, bundle_controllers,
                                      std::move(options.publish_peer_endpoint),
                                      uuid, options.deadline)),
        client_(client),
        control_pipe_(options.control_pipe),
        bundle_controllers_(std::move(bundle_controllers)),
        tasks_(std::move(tasks)),
        max_concurrency_(max_concurrency) {}

  ~PullReceiveSession() override {
    Finish(absl::CancelledError("PullReceiveSession destroyed"));
    std::vector<std::thread> workers;
    {
      absl::MutexLock lock(workers_mu_);
      workers = std::move(workers_);
    }
    for (std::thread& worker : workers) {
      if (worker.joinable()) {
        worker.join();
      }
    }
  }

  absl::Status Start() override {
    const bool empty = tasks_.empty();
    ABSL_RETURN_IF_ERROR(MarkStarted(/*complete_immediately=*/empty));
    if (empty) {
      return absl::OkStatus();
    }

    const size_t num_workers =
        std::min<size_t>(static_cast<size_t>(max_concurrency_), tasks_.size());
    absl::MutexLock lock(workers_mu_);
    workers_.reserve(num_workers);
    for (size_t i = 0; i < num_workers; ++i) {
      if (!TryBeginInternalOp().ok()) {
        break;
      }
      workers_.emplace_back(&PullReceiveSession::WorkerLoop, this);
    }
    return absl::OkStatus();
  }

  bool TryBeginOp() override { return false; }

 private:
  // Sleeps up to |delay| (clamped to |deadline_|), waking immediately when
  // |draining_| becomes true. Returns false if draining or deadline exceeded.
  bool WaitForRetryBackoff(absl::Duration delay) {
    absl::Duration sleep_duration = delay;
    if (deadline_ != std::chrono::steady_clock::time_point::max()) {
      const auto now = std::chrono::steady_clock::now();
      if (now >= deadline_) {
        return false;
      }
      const absl::Duration remaining = absl::FromChrono(deadline_ - now);
      if (remaining < sleep_duration) {
        sleep_duration = remaining;
      }
    }
    auto is_draining = [this]() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
      return draining_;
    };
    absl::MutexLock lock(mu_);
    mu_.AwaitWithTimeout(absl::Condition(&is_draining), sleep_duration);
    if (draining_) {
      return false;
    }
    return deadline_ == std::chrono::steady_clock::time_point::max() ||
           std::chrono::steady_clock::now() < deadline_;
  }

  absl::StatusOr<std::vector<std::string>> GetAvailablePeersWithRetry(
      absl::string_view target_controller, uint64_t bundle_id) {
    absl::Duration backoff = kInitialPeerRetryBackoff;
    absl::Status last_error;
    while (!IsDraining()) {
      absl::Duration peer_timeout = absl::ZeroDuration();
      if (deadline_ != std::chrono::steady_clock::time_point::max()) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline_) {
          return MakePeerDiscoveryDeadlineError(last_error);
        }
        peer_timeout = absl::FromChrono(deadline_ - now);
      }

      absl::StatusOr<std::vector<std::string>> peers = GetAvailablePeers(
          control_pipe_, target_controller, uuid_, bundle_id, peer_timeout);
      if (peers.ok() || !IsRetryablePeerDiscoveryError(peers.status())) {
        return peers;
      }
      last_error = peers.status();
      if (!WaitForRetryBackoff(backoff)) {
        if (IsDraining()) {
          return absl::CancelledError("PullReceiveSession is draining");
        }
        return MakePeerDiscoveryDeadlineError(last_error);
      }
      backoff = std::min(backoff * 2, kMaxPeerRetryBackoff);
    }
    return absl::CancelledError("PullReceiveSession is draining");
  }

  void WorkerLoop() {
    absl::Cleanup end_op = [this]() { EndInternalOp(); };
    while (!IsDraining()) {
      size_t task_idx = 0;
      {
        absl::MutexLock lock(task_mu_);
        if (next_task_idx_ >= tasks_.size()) {
          return;
        }
        task_idx = next_task_idx_++;
      }

      const PullTask& task = tasks_[task_idx];
      const absl::string_view target_controller =
          ResolveControllerAddress(*bundle_controllers_, task.bundle_id);
      absl::StatusOr<std::vector<std::string>> peers =
          GetAvailablePeersWithRetry(target_controller, task.bundle_id);
      if (IsDraining()) {
        return;
      }
      if (!peers.ok()) {
        Finish(peers.status());
        return;
      }

      absl::Duration timeout = absl::ZeroDuration();
      if (deadline_ != std::chrono::steady_clock::time_point::max()) {
        auto now = std::chrono::steady_clock::now();
        if (now >= deadline_) {
          Finish(absl::DeadlineExceededError(
              "PullReceiveSession deadline exceeded before PullChunks"));
          return;
        }
        timeout = absl::FromChrono(deadline_ - now);
      }

      PullChunksRequest request;
      request.uuid = uuid_;
      request.buffer_id = task.buffer_id;
      request.shard_id = task.shard_id;
      request.chunk_batch_id = task.chunk_batch_id;

      absl::Status pull_status =
          client_->PullChunks((*peers)[0], request, task.dst_buffer, timeout);
      if (!pull_status.ok()) {
        Finish(pull_status);
        return;
      }
      if (IsDraining()) {
        return;
      }

      const int shard_id = static_cast<int>(task.shard_id);
      absl::Status data_status =
          OnDataReceived(static_cast<size_t>(task.buffer_id), {},
                         absl::MakeConstSpan(&shard_id, 1));
      if (!data_status.ok()) {
        Finish(data_status);
        return;
      }
    }
  }

  GrpcTransportClient* const client_;
  ControlPipe* const control_pipe_;
  const std::shared_ptr<const BundleControllerMap> bundle_controllers_;
  std::vector<PullTask> tasks_;
  const int max_concurrency_;

  absl::Mutex task_mu_;
  size_t next_task_idx_ ABSL_GUARDED_BY(task_mu_) = 0;

  absl::Mutex workers_mu_;
  std::vector<std::thread> workers_ ABSL_GUARDED_BY(workers_mu_);
};

// Passive weight receive session that waits for incoming PushChunks RPCs
// matching StartTransferRequest::expected_layer_chunk_counts routed from
// GrpcTransportServer via OnDataReceived().
class PushReceiveSession final : public WeightReceiveSession {
 public:
  PushReceiveSession(uint64_t uuid, BufferCountsPerBundle expected_per_bundle,
                     WeightReceiveSessionOptions options)
      : WeightReceiveSession(uuid, std::move(expected_per_bundle),
                             options.deadline,
                             std::move(options.on_layer_received)) {}

  ~PushReceiveSession() override = default;

  absl::Status Start() override {
    return MarkStarted(/*complete_immediately=*/HasNoRemainingBatches());
  }
};

}  // namespace

WeightReceiveSession::BundleTracker::BundleTracker(
    absl::flat_hash_map<uint64_t, size_t> expected_per_buffer)
    : remaining_per_buffer_(std::move(expected_per_buffer)),
      remaining_buffers_(remaining_per_buffer_.size()) {
  auto [promise, unused_future] = tsl::MakePromiseOnce<>();
  promise_ = std::move(promise);
}

absl::Status WeightReceiveSession::BundleTracker::RecordBufferBatch(
    uint64_t buffer_id, const OnLayerReceivedCallback& on_buffer_received) {
  bool buffer_completed = false;
  {
    absl::MutexLock lock(mu_);
    auto it = remaining_per_buffer_.find(buffer_id);
    if (it == remaining_per_buffer_.end()) {
      return absl::InvalidArgumentError(
          absl::StrCat("Unexpected data for buffer_id=", buffer_id));
    }
    if (it->second == 0) {
      return absl::FailedPreconditionError(
          absl::StrCat("Excess data for buffer_id=", buffer_id));
    }
    --it->second;
    buffer_completed = (it->second == 0);
  }
  if (!buffer_completed) {
    return absl::OkStatus();
  }
  if (on_buffer_received) {
    ABSL_RETURN_IF_ERROR(on_buffer_received(buffer_id));
  }
  bool bundle_completed = false;
  {
    absl::MutexLock lock(mu_);
    bundle_completed = OnBufferCompletedLocked();
  }
  if (bundle_completed) {
    promise_.Set(absl::OkStatus());
  }
  return absl::OkStatus();
}

bool WeightReceiveSession::BundleTracker::OnBufferCompletedLocked() {
  if (remaining_buffers_ == 0) {
    return false;
  }
  --remaining_buffers_;
  return remaining_buffers_ == 0;
}

void WeightReceiveSession::BundleTracker::Abort(const absl::Status& status) {
  promise_.Set(status.ok() ? absl::CancelledError("BundleTracker aborted")
                           : status);
}

WeightReceiveSession::WeightReceiveSession(
    uint64_t uuid, BufferCountsPerBundle expected_per_bundle,
    std::chrono::steady_clock::time_point deadline,
    OnLayerReceivedCallback on_layer_received,
    OnBundleCompletedCallback on_bundle_completed)
    : uuid_(uuid),
      deadline_(deadline),
      on_layer_received_(std::move(on_layer_received)),
      on_bundle_completed_(std::move(on_bundle_completed)) {
  auto [promise, future] = tsl::MakePromise<>();
  done_promise_ = std::move(promise);
  done_future_ = std::move(future);

  bundles_.reserve(expected_per_bundle.size());
  std::vector<tsl::Future<>> bundle_futures;
  bundle_futures.reserve(expected_per_bundle.size());
  for (auto& [bundle_id, expected_per_buffer] : expected_per_bundle) {
    if (expected_per_buffer.empty()) {
      continue;
    }
    for (const auto& [buffer_id, unused_count] : expected_per_buffer) {
      buffer_to_bundle_.emplace(buffer_id, bundle_id);
    }
    auto tracker =
        std::make_unique<BundleTracker>(std::move(expected_per_buffer));
    tsl::Future<> bundle_done = tracker->GetReadyFuture();
    if (on_bundle_completed_) {
      bundle_done = bundle_done.Map([this, bundle_id]() {
        if (!IsDraining()) {
          on_bundle_completed_(bundle_id);
        }
      });
    }
    bundle_futures.push_back(std::move(bundle_done));
    bundles_.emplace(bundle_id, std::move(tracker));
  }
  if (!bundle_futures.empty()) {
    tsl::JoinFutures(bundle_futures).OnReady([this](absl::Status status) {
      Finish(status);
    });
  }
}

WeightReceiveSession::~WeightReceiveSession() {
  Finish(absl::CancelledError("WeightReceiveSession destroyed"));
}

tsl::Future<> WeightReceiveSession::GetDoneFuture() const {
  return done_future_;
}

void WeightReceiveSession::AbortPendingBundlesAndComplete(
    tsl::Promise<> done_promise, const absl::Status& terminal_status) {
  const absl::Status bundle_status =
      terminal_status.ok()
          ? absl::CancelledError(
                "WeightReceiveSession finished before bundle completed")
          : terminal_status;
  for (const auto& [bundle_id, tracker] : bundles_) {
    tracker->Abort(bundle_status);
  }
  if (done_promise) {
    done_promise.Set(terminal_status);
  }
}

void WeightReceiveSession::Finish(const absl::Status& status) {
  tsl::Promise<> promise_to_set;
  absl::Status terminal_status;
  {
    absl::MutexLock lock(mu_);
    if (!status.ok() && status_.ok() && done_promise_) {
      status_ = status;
    }
    draining_ = true;
    if (in_flight_ == 0 && done_promise_) {
      promise_to_set = std::move(done_promise_);
      terminal_status = status_;
    }
  }
  if (promise_to_set) {
    AbortPendingBundlesAndComplete(std::move(promise_to_set), terminal_status);
  }
}

bool WeightReceiveSession::TryBeginOp() { return TryBeginInternalOp().ok(); }

void WeightReceiveSession::EndOp() { EndInternalOp(); }

absl::Status WeightReceiveSession::TryBeginInternalOp() {
  absl::MutexLock lock(mu_);
  if (!started_ || draining_) {
    ABSL_RETURN_IF_ERROR(status_);
    return absl::FailedPreconditionError(
        absl::StrCat("WeightReceiveSession(uuid=", uuid_,
                     draining_ ? ") is draining or done" : ") is not started"));
  }
  ++in_flight_;
  return absl::OkStatus();
}

void WeightReceiveSession::EndInternalOp() {
  tsl::Promise<> promise_to_set;
  absl::Status terminal_status;
  {
    absl::MutexLock lock(mu_);
    if (in_flight_ > 0) {
      --in_flight_;
    }
    if (draining_ && in_flight_ == 0 && done_promise_) {
      promise_to_set = std::move(done_promise_);
      terminal_status = status_;
    }
  }
  if (promise_to_set) {
    AbortPendingBundlesAndComplete(std::move(promise_to_set), terminal_status);
  }
}

absl::Status WeightReceiveSession::GetStatus() const {
  absl::MutexLock lock(mu_);
  return status_;
}

bool WeightReceiveSession::IsDraining() const {
  absl::MutexLock lock(mu_);
  return draining_;
}

absl::StatusOr<size_t> WeightReceiveSession::ResolveStagingSlot(size_t unit) {
  return absl::NotFoundError(
      "WeightReceiveSession addresses host buffers in place");
}

absl::Status WeightReceiveSession::OnDataReceived(
    size_t major_dimension_idx, absl::Span<const int> minor_dimension_indices,
    absl::Span<const int> shard_ids) {
  if (!minor_dimension_indices.empty()) {
    return absl::OkStatus();
  }
  ABSL_RETURN_IF_ERROR(TryBeginInternalOp());
  absl::Cleanup end_op = [this]() { EndInternalOp(); };
  if (deadline_ != std::chrono::steady_clock::time_point::max() &&
      std::chrono::steady_clock::now() >= deadline_) {
    absl::Status err = absl::DeadlineExceededError(
        "WeightReceiveSession deadline exceeded on incoming data");
    Finish(err);
    return err;
  }

  const uint64_t buffer_id = static_cast<uint64_t>(major_dimension_idx);
  auto bundle_it = buffer_to_bundle_.find(buffer_id);
  if (bundle_it == buffer_to_bundle_.end()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Unexpected data for buffer_id=", buffer_id));
  }
  BundleTracker* tracker = bundles_.at(bundle_it->second).get();
  if (!on_layer_received_) {
    return tracker->RecordBufferBatch(buffer_id,
                                      /*on_buffer_received=*/nullptr);
  }
  return tracker->RecordBufferBatch(
      buffer_id, [this](uint64_t completed_buffer_id) {
        absl::Status cb_status = on_layer_received_(completed_buffer_id);
        if (!cb_status.ok()) {
          Finish(cb_status);
        }
        return cb_status;
      });
}

tsl::Future<> WeightReceiveSession::GetDataReadyFuture(
    size_t major_dimension_idx) {
  return tsl::Future<>(absl::OkStatus());
}

absl::optional<std::shared_ptr<const ::tpu_raiden::TransferPlan>>
WeightReceiveSession::plan() const {
  return std::nullopt;
}

std::chrono::steady_clock::time_point WeightReceiveSession::deadline() const {
  return deadline_;
}

absl::Status WeightReceiveSession::MarkStarted(bool complete_immediately) {
  tsl::Promise<> promise_to_set;
  absl::Status terminal_status;
  {
    absl::MutexLock lock(mu_);
    if (started_) {
      return absl::FailedPreconditionError(absl::StrCat(
          "WeightReceiveSession(uuid=", uuid_, ")::Start() already called"));
    }
    if (draining_) {
      return absl::FailedPreconditionError(
          absl::StrCat("WeightReceiveSession(uuid=", uuid_,
                       ") is already draining or done"));
    }
    started_ = true;
    if (complete_immediately) {
      draining_ = true;
      promise_to_set = std::move(done_promise_);
      terminal_status = status_;
    }
  }

  if (promise_to_set) {
    AbortPendingBundlesAndComplete(std::move(promise_to_set), terminal_status);
  }
  return absl::OkStatus();
}

bool WeightReceiveSession::HasNoRemainingBatches() const {
  return bundles_.empty();
}

absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>>
WeightReceiveSession::CreatePullReceiveSession(
    GrpcTransportClient* client, const std::vector<WeightTransferSpec>& specs,
    HostBufferProvider host_buffer_provider,
    WeightReceiveSessionOptions options) {
  if (client == nullptr) {
    return absl::InvalidArgumentError(
        "PullReceiveSession requires a non-null GrpcTransportClient");
  }
  if (options.control_pipe == nullptr) {
    return absl::InvalidArgumentError(
        "PullReceiveSession requires a non-null ControlPipe");
  }
  if (options.bundle_controllers.empty()) {
    return absl::InvalidArgumentError(
        "PullReceiveSession requires non-empty bundle_controllers");
  }
  for (const auto& [bundle_id, endpoint] : options.bundle_controllers) {
    if (endpoint.empty()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "PullReceiveSession bundle_controllers endpoint must be non-empty "
          "for bundle_id=",
          bundle_id));
    }
  }
  if (options.publish_peer_endpoint.empty()) {
    return absl::InvalidArgumentError(
        "PullReceiveSession requires a non-empty publish_peer_endpoint");
  }
  if (!host_buffer_provider) {
    return absl::InvalidArgumentError(
        "PullReceiveSession requires a non-empty HostBufferProvider");
  }
  if (specs.empty()) {
    return absl::InvalidArgumentError(
        "PullReceiveSession requires at least one WeightTransferSpec");
  }

  const int64_t expected_uuid = specs[0].request.uuid();
  if (expected_uuid < 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "StartTransferRequest uuid must be non-negative, got ", expected_uuid));
  }

  using TaskKey = std::tuple<uint64_t, uint32_t, uint64_t>;
  BufferCountsPerBundle expected_per_bundle;
  expected_per_bundle.reserve(specs.size());
  absl::flat_hash_set<TaskKey> seen_tasks;
  std::vector<PullReceiveSession::PullTask> tasks;
  absl::flat_hash_map<uint64_t, uint64_t> seen_buffer_to_bundle;
  int max_concurrency = 1;

  for (const WeightTransferSpec& bundle_spec : specs) {
    const uint64_t bundle_id = bundle_spec.bundle_id;
    auto [bundle_entry, bundle_inserted] =
        expected_per_bundle.try_emplace(bundle_id);
    if (!bundle_inserted) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Duplicate bundle_id ", bundle_id, " in PullReceiveSession"));
    }
    if (ResolveControllerAddress(options.bundle_controllers, bundle_id)
            .empty()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "PullReceiveSession has no bundle_controllers entry for bundle_id=",
          bundle_id));
    }
    const ::tpu_sync::rpc::StartTransferRequest& spec = bundle_spec.request;
    if (spec.uuid() != expected_uuid) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Mismatched StartTransferRequest uuid across bundles: expected ",
          expected_uuid, ", got ", spec.uuid(), " for bundle_id=", bundle_id));
    }
    if (spec.parallelism() > max_concurrency) {
      max_concurrency = spec.parallelism();
    }

    std::vector<int32_t> src_shards;
    src_shards.reserve(spec.shard_push_schedules_size());
    for (const auto& [src_shard_idx, unused] : spec.shard_push_schedules()) {
      if (src_shard_idx < 0) {
        return absl::InvalidArgumentError(
            absl::StrCat("Negative src_shard_idx ", src_shard_idx));
      }
      src_shards.push_back(src_shard_idx);
    }
    std::sort(src_shards.begin(), src_shards.end());

    for (int32_t src_shard_idx : src_shards) {
      const ::tpu_sync::rpc::ShardPushScheduleProto& schedule =
          spec.shard_push_schedules().at(src_shard_idx);
      for (int i = 0; i < schedule.entries_size(); ++i) {
        const ::tpu_sync::rpc::ShardPushEntryProto& entry = schedule.entries(i);
        const int32_t layer_idx = entry.has_layer_idx() ? entry.layer_idx() : 0;
        if (layer_idx < 0) {
          return absl::InvalidArgumentError(
              absl::StrCat("Negative layer_idx ", layer_idx));
        }
        if (entry.dst_shard_idx() < 0) {
          return absl::InvalidArgumentError(
              absl::StrCat("Negative dst_shard_idx ", entry.dst_shard_idx()));
        }
        const uint64_t buffer_id = static_cast<uint64_t>(layer_idx);
        const uint32_t shard_id = static_cast<uint32_t>(entry.dst_shard_idx());
        const uint64_t chunk_batch_id = static_cast<uint64_t>(src_shard_idx);

        auto [bundle_it, inserted] =
            seen_buffer_to_bundle.emplace(buffer_id, bundle_id);
        if (!inserted && bundle_it->second != bundle_id) {
          return absl::InvalidArgumentError(absl::StrCat(
              "Buffer ", buffer_id, " appears in multiple bundles (",
              bundle_it->second, " and ", bundle_id, ")"));
        }

        TaskKey key{buffer_id, shard_id, chunk_batch_id};
        if (!seen_tasks.insert(key).second) {
          continue;
        }
        ABSL_ASSIGN_OR_RETURN(absl::Span<uint8_t> dst_buffer,
                              host_buffer_provider(buffer_id, shard_id));
        tasks.push_back(PullReceiveSession::PullTask{
            .bundle_id = bundle_id,
            .buffer_id = buffer_id,
            .shard_id = shard_id,
            .chunk_batch_id = chunk_batch_id,
            .dst_buffer = dst_buffer,
        });
        ++bundle_entry->second[buffer_id];
      }
    }
  }

  auto bundle_controllers = std::make_shared<const BundleControllerMap>(
      std::move(options.bundle_controllers));
  return std::make_shared<PullReceiveSession>(
      client, static_cast<uint64_t>(expected_uuid), max_concurrency,
      std::move(tasks), std::move(expected_per_bundle),
      std::move(bundle_controllers), std::move(options));
}

absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>>
WeightReceiveSession::CreatePushReceiveSession(
    const ::tpu_sync::rpc::StartTransferRequest& request,
    WeightReceiveSessionOptions options) {
  const int64_t uuid = request.uuid();
  if (uuid < 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "StartTransferRequest uuid must be non-negative, got ", uuid));
  }

  BufferCountsPerBundle expected_per_bundle;
  auto& bundle_counts = expected_per_bundle[0];
  size_t total_expected = 0;
  for (const auto& [raw_buffer_id, count] :
       request.expected_layer_chunk_counts()) {
    if (raw_buffer_id < 0) {
      return absl::InvalidArgumentError(
          absl::StrCat("Negative buffer_id in expected_layer_chunk_counts: ",
                       raw_buffer_id));
    }
    if (count < 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Negative expected chunk count for buffer_id=", raw_buffer_id, ": ",
          count));
    }
    if (count == 0) {
      continue;
    }
    const uint64_t count_u64 = static_cast<uint64_t>(count);
    if (count_u64 > std::numeric_limits<size_t>::max() - total_expected) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Overflow accumulating expected_layer_chunk_counts at buffer_id=",
          raw_buffer_id));
    }
    bundle_counts[static_cast<uint64_t>(raw_buffer_id)] =
        static_cast<size_t>(count_u64);
    total_expected += static_cast<size_t>(count_u64);
  }
  return std::make_shared<PushReceiveSession>(static_cast<uint64_t>(uuid),
                                              std::move(expected_per_bundle),
                                              std::move(options));
}

absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>>
WeightReceiveSession::CreatePushReceiveSession(
    const std::vector<WeightTransferSpec>& specs,
    WeightReceiveSessionOptions options) {
  if (specs.empty()) {
    return absl::InvalidArgumentError(
        "PushReceiveSession requires at least one WeightTransferSpec");
  }

  const int64_t expected_uuid = specs[0].request.uuid();
  if (expected_uuid < 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "StartTransferRequest uuid must be non-negative, got ", expected_uuid));
  }

  BufferCountsPerBundle expected_per_bundle;
  expected_per_bundle.reserve(specs.size());
  absl::flat_hash_map<uint64_t, uint64_t> seen_buffer_to_bundle;
  size_t total_expected = 0;

  for (const WeightTransferSpec& bundle_spec : specs) {
    const uint64_t bundle_id = bundle_spec.bundle_id;
    auto [bundle_entry, bundle_inserted] =
        expected_per_bundle.try_emplace(bundle_id);
    if (!bundle_inserted) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Duplicate bundle_id ", bundle_id, " in PushReceiveSession"));
    }
    const ::tpu_sync::rpc::StartTransferRequest& spec = bundle_spec.request;
    if (spec.uuid() != expected_uuid) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Mismatched StartTransferRequest uuid across bundles: expected ",
          expected_uuid, ", got ", spec.uuid(), " for bundle_id=", bundle_id));
    }
    for (const auto& [raw_buffer_id, count] :
         spec.expected_layer_chunk_counts()) {
      if (raw_buffer_id < 0) {
        return absl::InvalidArgumentError(
            absl::StrCat("Negative buffer_id in expected_layer_chunk_counts: ",
                         raw_buffer_id));
      }
      if (count < 0) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Negative expected chunk count for buffer_id=", raw_buffer_id, ": ",
            count));
      }
      if (count == 0) {
        continue;
      }
      const uint64_t buffer_id = static_cast<uint64_t>(raw_buffer_id);
      auto [bundle_it, inserted] =
          seen_buffer_to_bundle.emplace(buffer_id, bundle_id);
      if (!inserted) {
        return absl::InvalidArgumentError(
            absl::StrCat("Buffer ", buffer_id, " appears in multiple bundles (",
                         bundle_it->second, " and ", bundle_id, ")"));
      }
      const uint64_t count_u64 = static_cast<uint64_t>(count);
      if (count_u64 > std::numeric_limits<size_t>::max() - total_expected) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Overflow accumulating expected_layer_chunk_counts at buffer_id=",
            raw_buffer_id));
      }
      bundle_entry->second[buffer_id] = static_cast<size_t>(count_u64);
      total_expected += static_cast<size_t>(count_u64);
    }
  }
  return std::make_shared<PushReceiveSession>(
      static_cast<uint64_t>(expected_uuid), std::move(expected_per_bundle),
      std::move(options));
}

absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>>
WeightReceiveSession::CreatePushReceiveSession(
    uint64_t uuid, const ::tpu_sync::proto::HostTransferPlan& host_plan,
    absl::Span<const uint64_t> bundle_ids,
    HostBufferProvider host_buffer_provider,
    WeightReceiveSessionOptions options) {
  if (!host_buffer_provider) {
    return absl::InvalidArgumentError(
        "HostPlanPushReceiveSession requires a non-empty HostBufferProvider");
  }
  if (host_plan.role() != ::tpu_sync::proto::PLAN_ROLE_RECV) {
    return absl::InvalidArgumentError(absl::StrCat(
        "HostPlanPushReceiveSession requires PLAN_ROLE_RECV, got ",
        ::tpu_sync::proto::PlanRole_Name(host_plan.role())));
  }
  if (host_plan.host_id() < 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "HostPlanPushReceiveSession requires host_id >= 0, got ",
        host_plan.host_id()));
  }

  absl::flat_hash_map<int32_t, const ::tpu_sync::proto::TensorTransferPlan*>
      tensor_by_index;
  tensor_by_index.reserve(host_plan.tensors_size());
  for (const ::tpu_sync::proto::TensorTransferPlan& tensor :
       host_plan.tensors()) {
    if (tensor.tensor_index() < 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "HostPlanPushReceiveSession tensor_index must be non-negative, got ",
          tensor.tensor_index()));
    }
    if (!tensor_by_index.emplace(tensor.tensor_index(), &tensor).second) {
      return absl::InvalidArgumentError(absl::StrCat(
          "HostPlanPushReceiveSession duplicate tensor_index ",
          tensor.tensor_index()));
    }
  }

  struct SelectedBundle {
    uint64_t bundle_id = 0;
    std::vector<const ::tpu_sync::proto::TensorTransferPlan*> tensors;
  };
  std::vector<SelectedBundle> selected_bundles;

  if (host_plan.bundles().empty()) {
    if (!bundle_ids.empty()) {
      absl::flat_hash_set<uint64_t> seen_req;
      for (uint64_t bundle_id : bundle_ids) {
        if (!seen_req.insert(bundle_id).second) {
          return absl::InvalidArgumentError(
              absl::StrCat("Duplicate bundle_id ", bundle_id));
        }
        if (bundle_id != 0 || host_plan.tensors().empty()) {
          return absl::NotFoundError(absl::StrCat(
              "Bundle ", bundle_id, " not found in HostTransferPlan"));
        }
      }
    }
    if (!host_plan.tensors().empty()) {
      SelectedBundle implicit_bundle{.bundle_id = 0};
      implicit_bundle.tensors.reserve(host_plan.tensors_size());
      for (const ::tpu_sync::proto::TensorTransferPlan& tensor :
           host_plan.tensors()) {
        implicit_bundle.tensors.push_back(&tensor);
      }
      selected_bundles.push_back(std::move(implicit_bundle));
    }
  } else {
    absl::flat_hash_map<uint64_t, const ::tpu_sync::proto::TransferBundle*>
        bundle_by_id;
    bundle_by_id.reserve(host_plan.bundles_size());
    absl::flat_hash_set<int32_t> seen_bundle_tensors;
    for (const ::tpu_sync::proto::TransferBundle& bundle :
         host_plan.bundles()) {
      if (!bundle_by_id.emplace(bundle.bundle_id(), &bundle).second) {
        return absl::InvalidArgumentError(absl::StrCat(
            "HostPlanPushReceiveSession duplicate bundle_id ",
            bundle.bundle_id()));
      }
      if (bundle.tensor_indices().empty()) {
        return absl::InvalidArgumentError(absl::StrCat(
            "HostPlanPushReceiveSession bundle ", bundle.bundle_id(),
            " must have non-empty tensor_indices"));
      }
      for (int32_t tensor_index : bundle.tensor_indices()) {
        if (!seen_bundle_tensors.insert(tensor_index).second) {
          return absl::InvalidArgumentError(absl::StrCat(
              "HostPlanPushReceiveSession tensor_index ", tensor_index,
              " appears in multiple bundles"));
        }
        if (!tensor_by_index.contains(tensor_index)) {
          return absl::InvalidArgumentError(absl::StrCat(
              "HostPlanPushReceiveSession bundle ", bundle.bundle_id(),
              " references missing tensor_index ", tensor_index));
        }
      }
    }
    if (seen_bundle_tensors.size() != tensor_by_index.size()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "HostPlanPushReceiveSession bundles cover ",
          seen_bundle_tensors.size(), " of ", tensor_by_index.size(),
          " tensors; bundles must partition all tensors"));
    }

    auto append_bundle = [&](const ::tpu_sync::proto::TransferBundle& bundle) {
      SelectedBundle entry{.bundle_id = bundle.bundle_id()};
      entry.tensors.reserve(bundle.tensor_indices_size());
      for (int32_t tensor_index : bundle.tensor_indices()) {
        entry.tensors.push_back(tensor_by_index.at(tensor_index));
      }
      selected_bundles.push_back(std::move(entry));
    };

    if (bundle_ids.empty()) {
      selected_bundles.reserve(host_plan.bundles_size());
      for (const ::tpu_sync::proto::TransferBundle& bundle :
           host_plan.bundles()) {
        append_bundle(bundle);
      }
    } else {
      absl::flat_hash_set<uint64_t> seen_req;
      seen_req.reserve(bundle_ids.size());
      selected_bundles.reserve(bundle_ids.size());
      for (uint64_t bundle_id : bundle_ids) {
        if (!seen_req.insert(bundle_id).second) {
          return absl::InvalidArgumentError(
              absl::StrCat("Duplicate bundle_id ", bundle_id));
        }
        auto it = bundle_by_id.find(bundle_id);
        if (it == bundle_by_id.end()) {
          return absl::NotFoundError(absl::StrCat(
              "Bundle ", bundle_id, " not found in HostTransferPlan"));
        }
        append_bundle(*it->second);
      }
    }
  }

  struct LocalFanoutCopy {
    absl::Span<const uint8_t> src;
    absl::Span<uint8_t> dst;
  };
  absl::flat_hash_map<uint64_t, std::vector<LocalFanoutCopy>> fanout_by_tensor;

  BufferCountsPerBundle expected_per_bundle;
  expected_per_bundle.reserve(selected_bundles.size());
  for (const SelectedBundle& bundle : selected_bundles) {
    auto& counts = expected_per_bundle[bundle.bundle_id];
    for (const ::tpu_sync::proto::TensorTransferPlan* tensor : bundle.tensors) {
      // Matches HostPlanPushSendSession grouping: one PushChunksRequest per
      // distinct (src_host, dst_slot = dst_targets[0].local_shard_indices[0])
      // per tensor.
      // TODO(raiden-eng): Mirror deterministic sub-chunk counting once sender
      // splits large MoE batches by byte budget.
      const uint64_t tensor_index =
          static_cast<uint64_t>(tensor->tensor_index());
      absl::flat_hash_set<std::pair<int32_t, int32_t>> distinct_batches;
      struct ReplicaGroup {
        int32_t primary_slot = 0;
        std::vector<int32_t> local_shard_indices;
      };
      std::vector<ReplicaGroup> replica_groups;
      absl::flat_hash_map<int32_t, size_t> group_by_primary;
      absl::flat_hash_set<int32_t> seen_local_slots;

      for (int op_idx = 0; op_idx < tensor->ops_size(); ++op_idx) {
        const ::tpu_sync::proto::CopyOp& op = tensor->ops(op_idx);
        if (op.src_host() < 0) {
          return absl::InvalidArgumentError(absl::StrCat(
              "HostPlanPushReceiveSession tensor=", tensor_index, " op[",
              op_idx, "] src_host must be non-negative, got ", op.src_host()));
        }
        if (op.dst_targets_size() != 1 ||
            op.dst_targets(0).host() != host_plan.host_id() ||
            op.dst_targets(0).local_shard_indices().empty()) {
          return absl::InvalidArgumentError(absl::StrCat(
              "HostPlanPushReceiveSession tensor=", tensor_index, " op[",
              op_idx, "] requires exactly one DstTarget matching host_id=",
              host_plan.host_id(),
              " with non-empty strictly ascending non-negative "
              "local_shard_indices"));
        }
        const ::tpu_sync::proto::DstTarget& target = op.dst_targets(0);
        std::vector<int32_t> indices;
        indices.reserve(target.local_shard_indices_size());
        for (int i = 0; i < target.local_shard_indices_size(); ++i) {
          const int32_t shard_idx = target.local_shard_indices(i);
          if (shard_idx < 0 || (i > 0 && shard_idx <= indices.back())) {
            return absl::InvalidArgumentError(absl::StrCat(
                "HostPlanPushReceiveSession tensor=", tensor_index, " op[",
                op_idx,
                "] dst_targets[0].local_shard_indices must be non-negative and "
                "strictly ascending, invalid value ",
                shard_idx, " at index ", i));
          }
          indices.push_back(shard_idx);
        }

        const int32_t primary_slot = indices[0];
        auto [it, inserted] =
            group_by_primary.emplace(primary_slot, replica_groups.size());
        if (inserted) {
          for (int32_t shard_idx : indices) {
            if (!seen_local_slots.insert(shard_idx).second) {
              return absl::InvalidArgumentError(absl::StrCat(
                  "HostPlanPushReceiveSession tensor=", tensor_index, " op[",
                  op_idx, "] local_shard_idx ", shard_idx,
                  " appears in multiple replica groups"));
            }
          }
          replica_groups.push_back(ReplicaGroup{
              .primary_slot = primary_slot,
              .local_shard_indices = std::move(indices),
          });
        } else if (replica_groups[it->second].local_shard_indices != indices) {
          return absl::InvalidArgumentError(absl::StrCat(
              "HostPlanPushReceiveSession tensor=", tensor_index, " op[",
              op_idx, "] has inconsistent local_shard_indices for primary slot ",
              primary_slot));
        }

        distinct_batches.emplace(op.src_host(), primary_slot);
      }

      if (!distinct_batches.empty()) {
        counts[tensor_index] = distinct_batches.size();
      }

      // Resolve primary -> secondary host buffers for local replica fanout.
      std::vector<LocalFanoutCopy> tensor_fanouts;
      for (const ReplicaGroup& group : replica_groups) {
        if (group.local_shard_indices.size() <= 1) {
          continue;
        }
        ABSL_ASSIGN_OR_RETURN(
            absl::Span<uint8_t> primary_buf,
            host_buffer_provider(tensor_index,
                                 static_cast<uint32_t>(group.primary_slot)));
        for (size_t i = 1; i < group.local_shard_indices.size(); ++i) {
          const uint32_t secondary_slot =
              static_cast<uint32_t>(group.local_shard_indices[i]);
          ABSL_ASSIGN_OR_RETURN(
              absl::Span<uint8_t> secondary_buf,
              host_buffer_provider(tensor_index, secondary_slot));
          if (secondary_buf.size() != primary_buf.size()) {
            return absl::InvalidArgumentError(absl::StrCat(
                "HostPlanPushReceiveSession tensor=", tensor_index,
                " local fanout buffer size mismatch: primary slot ",
                group.primary_slot, " has ", primary_buf.size(),
                " bytes, secondary slot ", secondary_slot, " has ",
                secondary_buf.size(), " bytes"));
          }
          if (secondary_buf.data() != primary_buf.data() &&
              !primary_buf.empty()) {
            tensor_fanouts.push_back(LocalFanoutCopy{
                .src = primary_buf,
                .dst = secondary_buf,
            });
          }
        }
      }
      if (!tensor_fanouts.empty()) {
        fanout_by_tensor.emplace(tensor_index, std::move(tensor_fanouts));
      }
    }
  }

  if (!fanout_by_tensor.empty()) {
    OnLayerReceivedCallback user_on_layer_received =
        std::move(options.on_layer_received);
    options.on_layer_received =
        [fanout_by_tensor = std::move(fanout_by_tensor),
         user_cb = std::move(user_on_layer_received)](
            uint64_t buffer_id) -> absl::Status {
      auto it = fanout_by_tensor.find(buffer_id);
      if (it != fanout_by_tensor.end()) {
        for (const LocalFanoutCopy& copy : it->second) {
          std::memmove(copy.dst.data(), copy.src.data(), copy.src.size());
        }
      }
      return user_cb ? user_cb(buffer_id) : absl::OkStatus();
    };
  }

  return std::make_shared<PushReceiveSession>(
      uuid, std::move(expected_per_bundle), std::move(options));
}

}  // namespace tpu_raiden::weight_sync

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

#include "tpu_sync/weight_sync/weight_transfer_session_manager.h"

#include <algorithm>
#include <chrono>  // NOLINT(build/c++11)
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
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
#include "tpu_sync/weight_sync/weight_receive_session.h"
#include "tpu_sync/weight_sync/weight_send_session.h"
#include "tpu_sync/weight_sync/weight_transfer_spec.h"

namespace tpu_raiden::weight_sync {
namespace {

bool IsReceiveType(WeightTransferSessionType type) {
  return type == WeightTransferSessionType::kPushReceive ||
         type == WeightTransferSessionType::kPullReceive;
}

bool IsPassiveType(WeightTransferSessionType type) {
  return type == WeightTransferSessionType::kPushReceive ||
         type == WeightTransferSessionType::kPullSend;
}

void UnregisterFromDelegateIfMatching(
    WeightGrpcTransportDelegate* delegate, absl::optional<uint64_t> uuid,
    const std::shared_ptr<::tpu_raiden::TransferSession>& session) {
  if (delegate == nullptr || !uuid.has_value()) {
    return;
  }
  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> registered =
      delegate->GetSession(*uuid);
  if (registered.ok() && *registered == session) {
    delegate->UnregisterSession(*uuid).IgnoreError();
  }
}

absl::string_view SessionTypeName(WeightTransferSessionType type) {
  switch (type) {
    case WeightTransferSessionType::kPushSend:
      return "PushSendSession";
    case WeightTransferSessionType::kPullSend:
      return "PullSendSession";
    case WeightTransferSessionType::kPushReceive:
      return "PushReceiveSession";
    case WeightTransferSessionType::kPullReceive:
      return "PullReceiveSession";
  }
  return "UnknownSession";
}

// Upper bound on OS worker threads spawned by PullReceiveSession::Start(),
// matching PushSendSession's concurrency cap.
constexpr int kMaxPullReceiveConcurrency = 64;

absl::StatusOr<uint64_t> ExtractSpecsUuid(
    const std::vector<WeightTransferSpec>& specs, absl::string_view kind) {
  if (specs.empty()) {
    return absl::InvalidArgumentError(
        absl::StrCat(kind, " requires at least one WeightTransferSpec"));
  }
  const int64_t expected_uuid = specs[0].request.uuid();
  if (expected_uuid <= 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "StartTransferRequest uuid must be positive, got ", expected_uuid));
  }
  for (size_t i = 1; i < specs.size(); ++i) {
    if (specs[i].request.uuid() != expected_uuid) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Mismatched StartTransferRequest uuid across bundles: expected ",
          expected_uuid, ", got ", specs[i].request.uuid(),
          " for bundle_id=", specs[i].bundle_id));
    }
  }
  return static_cast<uint64_t>(expected_uuid);
}

WeightSendSession::ConstHostBufferProvider MakeConstHostBufferProvider(
    const WeightTransferSessionManager::HostBufferProvider&
        host_buffer_provider) {
  if (!host_buffer_provider) {
    return nullptr;
  }
  return [provider = host_buffer_provider](
             uint64_t buffer_id,
             uint32_t shard_id) -> absl::StatusOr<absl::Span<const uint8_t>> {
    ABSL_ASSIGN_OR_RETURN(absl::Span<uint8_t> buf,
                          provider(buffer_id, shard_id));
    return absl::Span<const uint8_t>(buf.data(), buf.size());
  };
}

}  // namespace

WeightTransferSessionManager::WeightTransferSessionManager(
    GrpcTransportClient* client, WeightGrpcTransportDelegate* delegate,
    HostBufferProvider host_buffer_provider, ControlPipe* control_pipe)
    : client_(client),
      delegate_(delegate),
      control_pipe_(control_pipe),
      host_buffer_provider_(std::move(host_buffer_provider)) {}

WeightTransferSessionManager::~WeightTransferSessionManager() {
  absl::optional<uint64_t> uuid;
  std::vector<std::shared_ptr<::tpu_raiden::TransferSession>> entries;
  {
    absl::MutexLock lock(mu_);
    uuid = active_transfer_uuid_;
    entries.reserve(sessions_.size());
    for (auto& [session_id, session] : sessions_) {
      entries.push_back(std::move(session));
    }
    sessions_.clear();
    active_transfer_uuid_.reset();
    active_receive_session_id_.reset();
    active_transfer_evicted_status_ = absl::OkStatus();
    completed_transfer_order_.clear();
    completed_transfer_outcomes_.clear();
  }

  const absl::Status cancel_status =
      absl::CancelledError("WeightTransferSessionManager destroyed");
  for (const auto& session : entries) {
    session->Finish(cancel_status);
  }
  for (const auto& session : entries) {
    session->GetDoneFuture().Await().IgnoreError();
    UnregisterFromDelegateIfMatching(delegate_, uuid, session);
  }
}

absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>>
WeightTransferSessionManager::CreateAndRegisterSession(
    uint64_t session_id, WeightTransferSessionType type, uint64_t uuid,
    absl::FunctionRef<
        absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>>()>
        factory) {
  ExpireTimedOutSessions();

  // Declare |evicted| and |session| before |lock| so any TransferSession
  // destructor (which may join worker threads) runs after |mu_| is released.
  std::vector<std::shared_ptr<::tpu_raiden::TransferSession>> evicted;
  std::shared_ptr<::tpu_raiden::TransferSession> session;
  {
    absl::MutexLock lock(mu_);
    GarbageCollectSessions(evicted);

    if (active_transfer_uuid_.has_value() && *active_transfer_uuid_ != uuid) {
      // TODO(justinlu): Support aborting the active transfer when a new
      // transfer is requested.
      return absl::FailedPreconditionError(absl::StrCat(
          "An active weight transfer (uuid=", *active_transfer_uuid_,
          ") is already in progress"));
    }

    if (IsReceiveType(type) && active_receive_session_id_.has_value()) {
      return absl::FailedPreconditionError(absl::StrCat(
          "An active weight receive session (session_id=",
          *active_receive_session_id_, ") is already in progress"));
    }

    if (sessions_.contains(session_id)) {
      return absl::AlreadyExistsError(absl::StrCat(
          "An active weight transfer session (session_id=", session_id,
          ") already exists"));
    }

    ABSL_ASSIGN_OR_RETURN(session, factory());
    if (session == nullptr) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Unknown WeightTransferSessionType: ", static_cast<int>(type)));
    }

    if (IsPassiveType(type) && delegate_ != nullptr) {
      absl::Status reg_status = delegate_->RegisterSession(uuid, session);
      if (!reg_status.ok()) {
        session->Finish(reg_status);
        return reg_status;
      }
    }

    if (!active_transfer_uuid_.has_value()) {
      active_transfer_evicted_status_ = absl::OkStatus();
      if (completed_transfer_outcomes_.erase(uuid) > 0) {
        auto order_it = std::find(completed_transfer_order_.begin(),
                                  completed_transfer_order_.end(), uuid);
        if (order_it != completed_transfer_order_.end()) {
          completed_transfer_order_.erase(order_it);
        }
      }
    }
    sessions_.emplace(session_id, session);
    active_transfer_uuid_ = uuid;
    if (IsReceiveType(type)) {
      active_receive_session_id_ = session_id;
    }
  }
  return session;
}

absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>>
WeightTransferSessionManager::CreateSession(
    uint64_t session_id, WeightTransferSessionType type,
    const std::vector<WeightTransferSpec>& specs,
    WeightTransferSessionOptions options) {
  ABSL_ASSIGN_OR_RETURN(const uint64_t uuid,
                        ExtractSpecsUuid(specs, SessionTypeName(type)));
  if (type == WeightTransferSessionType::kPullReceive) {
    for (const WeightTransferSpec& bundle_spec : specs) {
      const int parallelism = bundle_spec.request.parallelism();
      if (parallelism < 0 || parallelism > kMaxPullReceiveConcurrency) {
        return absl::InvalidArgumentError(
            absl::StrCat("PullReceiveSession parallelism must be in [0, ",
                         kMaxPullReceiveConcurrency, "], got ", parallelism));
      }
    }
  }

  return CreateAndRegisterSession(
      session_id, type, uuid,
      [&]() -> absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> {
        switch (type) {
          case WeightTransferSessionType::kPushSend:
            return WeightSendSession::CreatePushSendSession(
                client_, specs,
                MakeConstHostBufferProvider(host_buffer_provider_),
                WeightSendSessionOptions{
                    .deadline = options.deadline,
                    .host_buffer_owner = std::move(options.host_buffer_owner),
                    .data_ready_future_provider =
                        std::move(options.data_ready_future_provider),
                });
          case WeightTransferSessionType::kPullSend:
            return WeightSendSession::CreatePullSendSession(
                specs, MakeConstHostBufferProvider(host_buffer_provider_),
                WeightSendSessionOptions{
                    .deadline = options.deadline,
                    .host_buffer_owner = std::move(options.host_buffer_owner),
                    .data_ready_future_provider =
                        std::move(options.data_ready_future_provider),
                    .control_pipe = control_pipe_,
                    .bundle_controllers = std::move(options.bundle_controllers),
                    .publish_peer_endpoint =
                        std::move(options.publish_peer_endpoint),
                    .publish_deadline = options.publish_deadline,
                });
          case WeightTransferSessionType::kPushReceive:
            return WeightReceiveSession::CreatePushReceiveSession(
                specs, WeightReceiveSessionOptions{
                           .deadline = options.deadline,
                           .on_layer_received =
                               std::move(options.on_layer_received),
                       });
          case WeightTransferSessionType::kPullReceive:
            return WeightReceiveSession::CreatePullReceiveSession(
                client_, specs, host_buffer_provider_,
                WeightReceiveSessionOptions{
                    .deadline = options.deadline,
                    .on_layer_received = std::move(options.on_layer_received),
                    .control_pipe = control_pipe_,
                    .bundle_controllers = std::move(options.bundle_controllers),
                    .publish_peer_endpoint =
                        std::move(options.publish_peer_endpoint),
                });
        }
        return nullptr;
      });
}

absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>>
WeightTransferSessionManager::CreateSession(
    uint64_t session_id, WeightTransferSessionType type, uint64_t uuid,
    std::shared_ptr<const ::tpu_sync::proto::HostTransferPlan> host_plan,
    absl::Span<const uint64_t> bundle_ids,
    absl::Span<const ::tpu_sync::proto::JobEntityProto> dst_jobs,
    WeightTransferSessionOptions options) {
  if (uuid == 0) {
    return absl::InvalidArgumentError(
        "CreateSession requires a positive uuid");
  }
  if (host_plan == nullptr) {
    return absl::InvalidArgumentError(
        "CreateSession requires a non-null HostTransferPlan");
  }
  if (type == WeightTransferSessionType::kPullSend ||
      type == WeightTransferSessionType::kPullReceive) {
    // TODO(raiden-eng): Support V2 HostTransferPlan pull-mode execution.
    return absl::UnimplementedError(
        "Pull-mode execution of V2 HostTransferPlan is not implemented yet");
  }

  return CreateAndRegisterSession(
      session_id, type, uuid,
      [&]() -> absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> {
        switch (type) {
          case WeightTransferSessionType::kPushSend:
            return WeightSendSession::CreatePushSendSession(
                client_, uuid, std::move(host_plan), bundle_ids, dst_jobs,
                MakeConstHostBufferProvider(host_buffer_provider_),
                WeightSendSessionOptions{
                    .deadline = options.deadline,
                    .host_buffer_owner = std::move(options.host_buffer_owner),
                    .data_ready_future_provider =
                        std::move(options.data_ready_future_provider),
                });
          case WeightTransferSessionType::kPushReceive:
            return WeightReceiveSession::CreatePushReceiveSession(
                uuid, *host_plan, bundle_ids, host_buffer_provider_,
                WeightReceiveSessionOptions{
                    .deadline = options.deadline,
                    .on_layer_received = std::move(options.on_layer_received),
                });
          case WeightTransferSessionType::kPullSend:
          case WeightTransferSessionType::kPullReceive:
            return absl::UnimplementedError(
                "Pull-mode execution of V2 HostTransferPlan is not implemented "
                "yet");
        }
        return nullptr;
      });
}

absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>>
WeightTransferSessionManager::GetSession(uint64_t session_id) const {
  absl::MutexLock lock(mu_);
  auto it = sessions_.find(session_id);
  if (it == sessions_.end() || it->second->GetDoneFuture().IsReady()) {
    return absl::NotFoundError(absl::StrCat(
        "No active weight transfer session for session_id=", session_id));
  }
  return it->second;
}

bool WeightTransferSessionManager::HasActiveSession(
    absl::optional<uint64_t> exclude_session_id) const {
  absl::MutexLock lock(mu_);
  for (const auto& [session_id, session] : sessions_) {
    if (exclude_session_id.has_value() && session_id == *exclude_session_id) {
      continue;
    }
    if (!session->GetDoneFuture().IsReady()) {
      return true;
    }
  }
  return false;
}

std::vector<std::shared_ptr<::tpu_raiden::TransferSession>>
WeightTransferSessionManager::ExpireAndEvictSettledSessions() {
  ExpireTimedOutSessions();
  std::vector<std::shared_ptr<::tpu_raiden::TransferSession>> evicted;
  absl::MutexLock lock(mu_);
  GarbageCollectSessions(evicted);
  return evicted;
}

tsl::Future<> WeightTransferSessionManager::GetTransferDoneFuture(
    uint64_t uuid) const {
  std::vector<tsl::Future<>> futures;
  {
    absl::MutexLock lock(mu_);
    if (active_transfer_uuid_.has_value() && *active_transfer_uuid_ == uuid) {
      futures.reserve(sessions_.size() +
                      (active_transfer_evicted_status_.ok() ? 0 : 1));
      for (const auto& [session_id, session] : sessions_) {
        futures.push_back(session->GetDoneFuture());
      }
      if (!active_transfer_evicted_status_.ok()) {
        futures.push_back(tsl::Future<>(active_transfer_evicted_status_));
      }
    } else {
      auto it = completed_transfer_outcomes_.find(uuid);
      if (it != completed_transfer_outcomes_.end()) {
        return tsl::Future<>(it->second);
      }
      return tsl::Future<>(absl::NotFoundError(
          absl::StrCat("No weight transfer found for uuid=", uuid)));
    }
  }
  return tsl::JoinFutures(futures);
}

absl::Status WeightTransferSessionManager::DeleteSession(
    uint64_t session_id, const absl::Status& status) {
  std::shared_ptr<::tpu_raiden::TransferSession> session;
  {
    absl::MutexLock lock(mu_);
    auto it = sessions_.find(session_id);
    if (it == sessions_.end()) {
      return absl::NotFoundError(absl::StrCat(
          "No active weight transfer session for session_id=", session_id));
    }
    session = it->second;
  }

  session->Finish(status);
  session->GetDoneFuture().Await().IgnoreError();

  absl::MutexLock lock(mu_);
  auto it = sessions_.find(session_id);
  if (it != sessions_.end() && it->second == session) {
    UnregisterFromDelegateIfMatching(delegate_, active_transfer_uuid_, session);
    if (active_receive_session_id_ == session_id) {
      active_receive_session_id_.reset();
    }
    sessions_.erase(it);
    if (sessions_.empty()) {
      active_transfer_uuid_.reset();
      active_transfer_evicted_status_ = absl::OkStatus();
    }
  }
  return absl::OkStatus();
}

void WeightTransferSessionManager::ExpireTimedOutSessions() {
  const std::chrono::steady_clock::time_point now =
      std::chrono::steady_clock::now();
  std::vector<std::shared_ptr<::tpu_raiden::TransferSession>> expired;
  {
    absl::MutexLock lock(mu_);
    for (const auto& [session_id, existing] : sessions_) {
      if (!existing->IsDraining() && existing->deadline() <= now) {
        expired.push_back(existing);
      }
    }
  }
  if (expired.empty()) {
    return;
  }
  const absl::Status timeout_status =
      absl::DeadlineExceededError("Weight transfer session deadline exceeded");
  for (const auto& session : expired) {
    session->Finish(timeout_status);
  }
}

void WeightTransferSessionManager::GarbageCollectSessions(
    std::vector<std::shared_ptr<::tpu_raiden::TransferSession>>& evicted) {
  for (auto it = sessions_.begin(); it != sessions_.end();) {
    if (it->second->GetDoneFuture().IsReady()) {
      active_transfer_evicted_status_.Update(
          it->second->GetDoneFuture().Await());
      UnregisterFromDelegateIfMatching(delegate_, active_transfer_uuid_,
                                       it->second);
      if (active_receive_session_id_ == it->first) {
        active_receive_session_id_.reset();
      }
      evicted.push_back(std::move(it->second));
      sessions_.erase(it++);
    } else {
      ++it;
    }
  }
  if (sessions_.empty()) {
    if (active_transfer_uuid_.has_value()) {
      RecordCompletedTransferOutcomeLocked(*active_transfer_uuid_,
                                           active_transfer_evicted_status_);
    }
    active_transfer_uuid_.reset();
    active_transfer_evicted_status_ = absl::OkStatus();
  }
}

void WeightTransferSessionManager::RecordCompletedTransferOutcomeLocked(
    uint64_t uuid, absl::Status status) {
  auto [it, inserted] =
      completed_transfer_outcomes_.insert_or_assign(uuid, std::move(status));
  if (!inserted) {
    auto order_it = std::find(completed_transfer_order_.begin(),
                              completed_transfer_order_.end(), uuid);
    if (order_it != completed_transfer_order_.end()) {
      completed_transfer_order_.erase(order_it);
    }
  }
  completed_transfer_order_.push_back(uuid);
  while (completed_transfer_outcomes_.size() > kMaxCompletedTransferOutcomes &&
         !completed_transfer_order_.empty()) {
    uint64_t oldest_uuid = completed_transfer_order_.front();
    completed_transfer_order_.pop_front();
    completed_transfer_outcomes_.erase(oldest_uuid);
  }
}

}  // namespace tpu_raiden::weight_sync

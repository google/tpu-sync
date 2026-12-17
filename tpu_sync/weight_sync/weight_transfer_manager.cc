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

#include "tpu_sync/weight_sync/weight_transfer_manager.h"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xla/tsl/concurrency/future.h"
#include "tpu_sync/common/control_pipe/control_pipe_client.h"
#include "tpu_sync/proto/weight_transfer_service.pb.h"
#include "tpu_sync/weight_sync/job_entity.h"
#include "tpu_sync/weight_sync/parallel_dispatcher.h"
#include "tpu_sync/weight_sync/transfer_plan_cache.h"
#include "tpu_sync/weight_sync/weight_transfer_engine.h"
#include "tpu_sync/weight_sync/weight_transfer_rpc_traits.h"

namespace tpu_raiden::weight_sync {
namespace {

constexpr size_t kMaxControlHostLength = 1000;
constexpr size_t kMaxFanOutConcurrency = 64;

absl::Status ValidateControlHost(absl::string_view control_host) {
  if (control_host.empty()) {
    return absl::InvalidArgumentError(
        "WeightTransferManager control_host must not be empty");
  }
  if (control_host.size() > kMaxControlHostLength) {
    return absl::InvalidArgumentError(
        absl::StrCat("WeightTransferManager control_host exceeds ",
                     kMaxControlHostLength, " bytes"));
  }
  for (unsigned char c : control_host) {
    if (std::isspace(c)) {
      return absl::InvalidArgumentError(
          "WeightTransferManager control_host must not contain whitespace");
    }
  }
  return absl::OkStatus();
}

std::string FormatEndpoint(absl::string_view host, int port) {
  if (absl::StrContains(host, ':') && host.front() != '[') {
    return absl::StrCat("[", host, "]:", port);
  }
  return absl::StrCat(host, ":", port);
}

absl::string_view ModeLabel(::tpu_sync::proto::WeightTransferMode mode) {
  switch (mode) {
    case ::tpu_sync::proto::WEIGHT_TRANSFER_MODE_PULL_SEND:
      return "PULL_SEND";
    case ::tpu_sync::proto::WEIGHT_TRANSFER_MODE_PULL_RECEIVE:
      return "PULL_RECEIVE";
    case ::tpu_sync::proto::WEIGHT_TRANSFER_MODE_PUSH_SEND:
      return "PUSH_SEND";
    case ::tpu_sync::proto::WEIGHT_TRANSFER_MODE_PUSH_RECEIVE:
      return "PUSH_RECEIVE";
    default:
      return "UNSPECIFIED";
  }
}

int64_t DurationToRequestTimeoutMs(absl::Duration duration) {
  if (duration <= absl::ZeroDuration()) {
    return 0;
  }
  return std::max<int64_t>(1, absl::ToInt64Milliseconds(duration));
}

absl::Status ValidateTransferArgs(absl::string_view op_name,
                                  absl::Span<const JobEntity> dsts,
                                  uint64_t uuid, absl::Duration timeout) {
  if (uuid == 0 ||
      uuid > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
    return absl::InvalidArgumentError(
        absl::StrCat(op_name, " uuid must be in [1, ",
                     std::numeric_limits<int64_t>::max(), "], got ", uuid));
  }
  if (timeout < absl::ZeroDuration() || timeout == absl::InfiniteDuration()) {
    return absl::InvalidArgumentError(
        absl::StrCat(op_name, " timeout must be finite and non-negative"));
  }
  if (dsts.empty()) {
    return absl::InvalidArgumentError(
        absl::StrCat(op_name, " requires at least one destination JobEntity"));
  }
  return absl::OkStatus();
}

std::vector<absl::string_view> CollectWorkerEndpoints(
    absl::Span<const JobEntity> jobs) {
  size_t total_workers = 0;
  for (const JobEntity& job : jobs) {
    total_workers += job.workers().size();
  }
  std::vector<absl::string_view> endpoints;
  endpoints.reserve(total_workers);
  for (const JobEntity& job : jobs) {
    for (const JobEntity::Worker& worker : job.workers()) {
      endpoints.push_back(worker.control_endpoint);
    }
  }
  return endpoints;
}

template <typename ReqProto>
void EnqueueWorkerRequests(ParallelDispatcher& dispatcher,
                           ControlPipeClient* absl_nonnull client,
                           absl::Span<const absl::string_view> endpoints,
                           const ReqProto& base_req, absl::string_view op_label,
                           uint64_t uuid, absl::Time deadline,
                           std::vector<tsl::Future<void>>& futures) {
  for (absl::string_view endpoint : endpoints) {
    ReqProto req = base_req;
    futures.push_back(dispatcher.Enqueue(
        [client, endpoint = std::string(endpoint), req = std::move(req),
         op_label = std::string(op_label), uuid,
         deadline]() mutable -> absl::Status {
          absl::Duration rpc_timeout = absl::ZeroDuration();
          if (deadline != absl::InfiniteFuture()) {
            rpc_timeout = deadline - absl::Now();
            if (rpc_timeout <= absl::ZeroDuration()) {
              return absl::DeadlineExceededError(absl::StrCat(
                  op_label, " timed out before dispatching to worker '",
                  endpoint, "' for uuid=", uuid));
            }
            req.set_timeout_ms(DurationToRequestTimeoutMs(rpc_timeout));
          }
          absl::Status status =
              client->Call(endpoint, req, rpc_timeout).status();
          if (!status.ok()) {
            return absl::Status(
                status.code(), absl::StrCat(op_label, " failed for worker '",
                                            endpoint, "': ", status.message()));
          }
          return absl::OkStatus();
        }));
  }
}

void EnqueueStartTransferRequests(ParallelDispatcher& dispatcher,
                                  ControlPipeClient* absl_nonnull client,
                                  absl::Span<const absl::string_view> endpoints,
                                  uint64_t uuid, uint64_t plan_id,
                                  ::tpu_sync::proto::WeightTransferMode mode,
                                  absl::string_view controller_address,
                                  absl::Time deadline,
                                  std::vector<tsl::Future<void>>& futures) {
  ::tpu_sync::proto::StartWeightTransferRequest base_req;
  base_req.set_uuid(uuid);
  base_req.set_plan_id(plan_id);
  base_req.set_mode(mode);
  base_req.set_controller_address(std::string(controller_address));
  EnqueueWorkerRequests(dispatcher, client, endpoints, base_req,
                        absl::StrCat("StartTransfer (", ModeLabel(mode), ")"),
                        uuid, deadline, futures);
}

}  // namespace

absl::StatusOr<std::unique_ptr<WeightTransferManager>>
WeightTransferManager::Create(Options options) {
  ABSL_RETURN_IF_ERROR(ValidateControlHost(options.control_host));
  ABSL_ASSIGN_OR_RETURN(
      absl_nonnull std::unique_ptr<WeightTransferEngine> engine,
      WeightTransferEngine::Create(
          /*host_staging=*/nullptr,
          WeightTransferEngine::Options{
              .credential_factory = std::move(options.credential_factory),
              .control_mode = true,
              .control_port = options.control_port,
              .control_pipe_config = std::move(options.control_pipe_config),
          }));
  return std::unique_ptr<WeightTransferManager>(new WeightTransferManager(
      std::move(options.control_host), std::move(engine)));
}

WeightTransferManager::WeightTransferManager(
    std::string control_host,
    absl_nonnull std::unique_ptr<WeightTransferEngine> engine)
    : control_host_(std::move(control_host)),
      engine_(std::move(engine)),
      dispatcher_(kMaxFanOutConcurrency) {}

WeightTransferManager::~WeightTransferManager() { Shutdown(); }

absl::StatusOr<int> WeightTransferManager::Start() {
  ABSL_ASSIGN_OR_RETURN(WeightTransferEngine::BoundPorts ports,
                        engine_->Start());
  {
    absl::MutexLock lock(mu_);
    controller_address_ = FormatEndpoint(control_host_, ports.control_port);
  }
  return ports.control_port;
}

std::string WeightTransferManager::controller_address() const {
  absl::MutexLock lock(mu_);
  return controller_address_;
}

void WeightTransferManager::Shutdown() {
  {
    absl::MutexLock lock(mu_);
    stopped_ = true;
    controller_address_.clear();
  }
  dispatcher_.Shutdown();
  engine_->Shutdown();
}

absl::Status WeightTransferManager::RegisterTransferPlan(
    uint64_t plan_id, std::shared_ptr<const CompiledTransferPlan> plan) {
  return engine_->RegisterTransferPlan(plan_id, std::move(plan));
}

tsl::Future<void> WeightTransferManager::StartTransfer(
    const JobEntity& src, absl::Span<const JobEntity> dsts, uint64_t uuid,
    uint64_t plan_id, absl::Duration timeout) {
  if (absl::Status valid =
          ValidateTransferArgs("StartTransfer", dsts, uuid, timeout);
      !valid.ok()) {
    return tsl::Future<void>(std::move(valid));
  }

  std::string controller_address;
  {
    absl::MutexLock lock(mu_);
    if (stopped_) {
      return tsl::Future<void>(absl::FailedPreconditionError(
          "WeightTransferManager has been shut down"));
    }
    if (controller_address_.empty()) {
      return tsl::Future<void>(absl::FailedPreconditionError(
          "WeightTransferManager has not been started"));
    }
    controller_address = controller_address_;
  }

  ControlPipeClient* client = engine_->control_client();
  if (client == nullptr) {
    return tsl::Future<void>(absl::FailedPreconditionError(
        "WeightTransferManager has been shut down"));
  }

  const std::vector<absl::string_view> src_endpoints =
      CollectWorkerEndpoints(absl::MakeConstSpan(&src, 1));
  const std::vector<absl::string_view> dst_endpoints =
      CollectWorkerEndpoints(dsts);

  const absl::Time deadline = timeout > absl::ZeroDuration()
                                  ? absl::Now() + timeout
                                  : absl::InfiniteFuture();

  std::vector<tsl::Future<void>> futures;
  futures.reserve(src_endpoints.size() + dst_endpoints.size());
  EnqueueStartTransferRequests(
      dispatcher_, client, src_endpoints, uuid, plan_id,
      ::tpu_sync::proto::WEIGHT_TRANSFER_MODE_PULL_SEND, controller_address,
      deadline, futures);
  EnqueueStartTransferRequests(
      dispatcher_, client, dst_endpoints, uuid, plan_id,
      ::tpu_sync::proto::WEIGHT_TRANSFER_MODE_PULL_RECEIVE, controller_address,
      deadline, futures);
  return tsl::JoinFutures(futures);
}

absl::Status WeightTransferManager::WaitTransfer(
    absl::Span<const JobEntity> /*dsts*/, uint64_t /*uuid*/,
    absl::Duration /*timeout*/) {
  return absl::UnimplementedError(
      "WeightTransferManager::WaitTransfer is not implemented yet");
}

tsl::Future<void> WeightTransferManager::InstallWeights(
    absl::Span<const JobEntity> dsts, uint64_t uuid, absl::Duration timeout) {
  if (absl::Status valid =
          ValidateTransferArgs("InstallWeights", dsts, uuid, timeout);
      !valid.ok()) {
    return tsl::Future<void>(std::move(valid));
  }

  {
    absl::MutexLock lock(mu_);
    if (stopped_) {
      return tsl::Future<void>(absl::FailedPreconditionError(
          "WeightTransferManager has been shut down"));
    }
    if (controller_address_.empty()) {
      return tsl::Future<void>(absl::FailedPreconditionError(
          "WeightTransferManager has not been started"));
    }
  }

  ControlPipeClient* client = engine_->control_client();
  if (client == nullptr) {
    return tsl::Future<void>(absl::FailedPreconditionError(
        "WeightTransferManager has been shut down"));
  }

  const std::vector<absl::string_view> dst_endpoints =
      CollectWorkerEndpoints(dsts);
  const absl::Time deadline = timeout > absl::ZeroDuration()
                                  ? absl::Now() + timeout
                                  : absl::InfiniteFuture();

  ::tpu_sync::proto::InstallWeightsRequest base_req;
  base_req.set_uuid(uuid);

  std::vector<tsl::Future<void>> futures;
  futures.reserve(dst_endpoints.size());
  EnqueueWorkerRequests(dispatcher_, client, dst_endpoints, base_req,
                        "InstallWeights", uuid, deadline, futures);
  return tsl::JoinFutures(futures);
}

}  // namespace tpu_raiden::weight_sync

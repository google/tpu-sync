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
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xla/tsl/concurrency/future.h"
#include "tpu_sync/common/control_pipe/control_pipe_client.h"
#include "tpu_sync/proto/transfer_plan.pb.h"
#include "tpu_sync/proto/weight_transfer_service.pb.h"
#include "tpu_sync/weight_sync/job_entity.h"
#include "tpu_sync/weight_sync/parallel_dispatcher.h"
#include "tpu_sync/weight_sync/transfer_plan_cache.h"
#include "tpu_sync/weight_sync/weight_transfer_engine.h"
#include "tpu_sync/weight_sync/weight_transfer_rpc_traits.h"
#include "tpu_sync/weight_sync/weight_transfer_spec.h"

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
void EnqueueWorkerRequest(ParallelDispatcher& dispatcher,
                          ControlPipeClient* absl_nonnull client,
                          absl::string_view endpoint, ReqProto req,
                          absl::string_view op_label, uint64_t uuid,
                          absl::Time deadline,
                          std::vector<tsl::Future<void>>& futures) {
  futures.push_back(dispatcher.Enqueue(
      [client, endpoint = std::string(endpoint), req = std::move(req),
       op_label = std::string(op_label), uuid,
       deadline]() mutable -> absl::Status {
        absl::Duration rpc_timeout = absl::ZeroDuration();
        if (deadline != absl::InfiniteFuture()) {
          rpc_timeout = deadline - absl::Now();
          if (rpc_timeout <= absl::ZeroDuration()) {
            return absl::DeadlineExceededError(absl::StrCat(
                op_label, " timed out before dispatching to worker '", endpoint,
                "' for uuid=", uuid));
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

template <typename ReqProto>
void EnqueueWorkerRequests(ParallelDispatcher& dispatcher,
                           ControlPipeClient* absl_nonnull client,
                           absl::Span<const absl::string_view> endpoints,
                           const ReqProto& base_req, absl::string_view op_label,
                           uint64_t uuid, absl::Time deadline,
                           std::vector<tsl::Future<void>>& futures) {
  for (absl::string_view endpoint : endpoints) {
    EnqueueWorkerRequest(dispatcher, client, endpoint, base_req, op_label, uuid,
                         deadline, futures);
  }
}

absl::Status ValidateHostTransferPlanList(
    absl::Span<const ::tpu_sync::proto::HostTransferPlan> plans,
    ::tpu_sync::proto::PlanRole expected_role, absl::string_view label) {
  if (plans.empty()) {
    return absl::InvalidArgumentError(
        absl::StrCat("RegisterTransferPlan ", label, " must not be empty"));
  }
  for (size_t h = 0; h < plans.size(); ++h) {
    if (plans[h].role() != expected_role) {
      const std::string got_role =
          ::tpu_sync::proto::PlanRole_IsValid(plans[h].role())
              ? ::tpu_sync::proto::PlanRole_Name(plans[h].role())
              : absl::StrCat(static_cast<int>(plans[h].role()));
      return absl::InvalidArgumentError(absl::StrCat(
          "RegisterTransferPlan ", label, "[", h, "] has role ", got_role,
          "; expected ", ::tpu_sync::proto::PlanRole_Name(expected_role)));
    }
    if (plans[h].host_id() != static_cast<int32_t>(h)) {
      return absl::InvalidArgumentError(
          absl::StrCat("RegisterTransferPlan ", label, "[", h,
                       "] has host_id=", plans[h].host_id(), "; expected ", h));
    }
  }
  return absl::OkStatus();
}

absl::StatusOr<std::vector<::tpu_sync::proto::JobEntityProto>>
ValidateAndBuildPushDstJobs(uint64_t plan_id, const JobEntity& src,
                            absl::Span<const JobEntity> dsts,
                            size_t expected_src_workers,
                            size_t expected_dst_workers) {
  if (src.workers().size() != expected_src_workers) {
    return absl::InvalidArgumentError(absl::StrCat(
        "StartTransfer plan_id=", plan_id, " expects ", expected_src_workers,
        " source worker(s), got ", src.workers().size()));
  }
  absl::flat_hash_set<absl::string_view> seen_job_ids;
  seen_job_ids.reserve(dsts.size());
  std::vector<::tpu_sync::proto::JobEntityProto> dst_job_protos;
  dst_job_protos.reserve(dsts.size());
  for (const JobEntity& dst : dsts) {
    if (!seen_job_ids.insert(dst.job_id()).second) {
      return absl::InvalidArgumentError(absl::StrCat(
          "StartTransfer dsts contains duplicate job_id '", dst.job_id(), "'"));
    }
    if (dst.workers().size() != expected_dst_workers) {
      return absl::InvalidArgumentError(absl::StrCat(
          "StartTransfer plan_id=", plan_id, " expects ", expected_dst_workers,
          " destination worker(s) for dst job '", dst.job_id(), "', got ",
          dst.workers().size()));
    }
    ::tpu_sync::proto::JobEntityProto job_proto;
    job_proto.set_job_id(dst.job_id());
    for (size_t w = 0; w < dst.workers().size(); ++w) {
      const JobEntity::Worker& worker = dst.workers()[w];
      if (worker.devices.empty()) {
        return absl::InvalidArgumentError(absl::StrCat(
            "StartTransfer dst job '", dst.job_id(), "' worker[", w,
            "] must have at least one device for push mode"));
      }
      auto* worker_proto = job_proto.add_workers();
      worker_proto->set_control_endpoint(worker.control_endpoint);
      for (size_t d = 0; d < worker.devices.size(); ++d) {
        const JobEntity::Device& device = worker.devices[d];
        if (device.data_endpoints.empty()) {
          return absl::InvalidArgumentError(absl::StrCat(
              "StartTransfer dst job '", dst.job_id(), "' worker[", w,
              "] device[", d,
              "] must have at least one data_endpoint for push mode"));
        }
        auto* device_proto = worker_proto->add_devices();
        device_proto->set_device_id(device.device_id);
        for (const std::string& ep : device.data_endpoints) {
          device_proto->add_data_endpoints(ep);
        }
      }
    }
    dst_job_protos.push_back(std::move(job_proto));
  }
  return dst_job_protos;
}

std::vector<uint64_t> ExtractSortedPlanBundleIds(
    const CompiledTransferPlan& plan) {
  std::vector<uint64_t> bundle_ids;
  if (plan.is_v2()) {
    bundle_ids.reserve(plan.host_plan->bundles_size());
    for (const ::tpu_sync::proto::TransferBundle& bundle :
         plan.host_plan->bundles()) {
      bundle_ids.push_back(bundle.bundle_id());
    }
  } else {
    bundle_ids.reserve(plan.bundle_specs.size());
    for (const WeightTransferSpec& spec : plan.bundle_specs) {
      bundle_ids.push_back(spec.bundle_id);
    }
  }
  std::sort(bundle_ids.begin(), bundle_ids.end());
  bundle_ids.erase(std::unique(bundle_ids.begin(), bundle_ids.end()),
                   bundle_ids.end());
  return bundle_ids;
}

std::string FormatBundleControllerAssignment(
    const absl::flat_hash_map<uint64_t, std::string>& bundle_controllers,
    size_t& num_controllers) {
  std::map<absl::string_view, std::vector<uint64_t>> by_controller;
  for (const auto& [bundle_id, endpoint] : bundle_controllers) {
    by_controller[endpoint].push_back(bundle_id);
  }
  for (auto& [unused, ids] : by_controller) {
    std::sort(ids.begin(), ids.end());
  }
  num_controllers = by_controller.size();
  return absl::StrJoin(
      by_controller, ", ", [](std::string* out, const auto& entry) {
        absl::StrAppend(out, entry.first, "=[",
                        absl::StrJoin(entry.second, ", "), "]");
      });
}

void EnqueueStartTransferRequests(
    ParallelDispatcher& dispatcher, ControlPipeClient* absl_nonnull client,
    absl::Span<const absl::string_view> endpoints, uint64_t uuid,
    uint64_t plan_id, bool is_pull_send,
    const absl::flat_hash_map<uint64_t, std::string>& bundle_controllers,
    absl::Time deadline, std::vector<tsl::Future<void>>& futures) {
  ::tpu_sync::proto::StartWeightTransferRequest base_req;
  base_req.set_uuid(uuid);
  base_req.set_plan_id(plan_id);
  if (is_pull_send) {
    auto* pull_send = base_req.mutable_pull_send();
    for (const auto& [bundle_id, endpoint] : bundle_controllers) {
      (*pull_send->mutable_bundle_controllers())[bundle_id] = endpoint;
    }
  } else {
    auto* pull_receive = base_req.mutable_pull_receive();
    for (const auto& [bundle_id, endpoint] : bundle_controllers) {
      (*pull_receive->mutable_bundle_controllers())[bundle_id] = endpoint;
    }
  }
  EnqueueWorkerRequests(
      dispatcher, client, endpoints, base_req,
      absl::StrCat("StartTransfer (",
                   is_pull_send ? "PULL_SEND" : "PULL_RECEIVE", ")"),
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

absl::StatusOr<absl::flat_hash_map<uint64_t, std::string>>
WeightTransferManager::AssignBundleControllers(
    uint64_t plan_id, absl::Span<const absl::string_view> src_endpoints) const {
  if (src_endpoints.empty()) {
    return absl::InvalidArgumentError(
        "StartTransfer requires at least one source worker control endpoint "
        "to assign per-bundle controllers");
  }
  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<const CompiledTransferPlan> plan,
                        engine_->GetRegisteredPlan(plan_id));
  if (plan == nullptr) {
    return absl::NotFoundError(
        absl::StrCat("Transfer plan ", plan_id, " is not registered"));
  }
  const std::vector<uint64_t> bundle_ids = ExtractSortedPlanBundleIds(*plan);
  if (bundle_ids.empty()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Transfer plan ", plan_id,
                     " has no bundles to assign per-bundle controllers for"));
  }
  absl::flat_hash_map<uint64_t, std::string> bundle_controllers;
  bundle_controllers.reserve(bundle_ids.size());
  for (size_t i = 0; i < bundle_ids.size(); ++i) {
    bundle_controllers.emplace(
        bundle_ids[i], std::string(src_endpoints[i % src_endpoints.size()]));
  }
  return bundle_controllers;
}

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

uint64_t WeightTransferManager::AllocateInternalPlanIdLocked(
    uint64_t reserved_logical_id) {
  while (next_internal_plan_id_ == reserved_logical_id ||
         registered_plan_ids_.contains(next_internal_plan_id_)) {
    ++next_internal_plan_id_;
  }
  return next_internal_plan_id_++;
}

absl::Status WeightTransferManager::RegisterTransferPlan(
    uint64_t plan_id, std::shared_ptr<const CompiledTransferPlan> plan) {
  absl::MutexLock lock(mu_);
  if (stopped_) {
    return absl::FailedPreconditionError(
        "WeightTransferManager has been shut down");
  }
  if (logical_host_plans_.contains(plan_id)) {
    return absl::AlreadyExistsError(
        absl::StrCat("WeightTransferManager already contains plan_id=",
                     plan_id));
  }
  ABSL_RETURN_IF_ERROR(engine_->RegisterTransferPlan(plan_id, std::move(plan)));
  registered_plan_ids_.insert(plan_id);
  return absl::OkStatus();
}

absl::Status WeightTransferManager::RegisterHostTransferPlan(
    uint64_t plan_id, ::tpu_sync::proto::HostTransferPlan host_plan) {
  absl::MutexLock lock(mu_);
  if (stopped_) {
    return absl::FailedPreconditionError(
        "WeightTransferManager has been shut down");
  }
  if (logical_host_plans_.contains(plan_id)) {
    return absl::AlreadyExistsError(
        absl::StrCat("WeightTransferManager already contains plan_id=",
                     plan_id));
  }
  ABSL_RETURN_IF_ERROR(
      engine_->RegisterHostTransferPlan(plan_id, std::move(host_plan)));
  registered_plan_ids_.insert(plan_id);
  return absl::OkStatus();
}

absl::Status WeightTransferManager::RegisterTransferPlan(
    uint64_t plan_id,
    std::vector<::tpu_sync::proto::HostTransferPlan> send_plans,
    std::vector<::tpu_sync::proto::HostTransferPlan> recv_plans) {
  ABSL_RETURN_IF_ERROR(ValidateHostTransferPlanList(
      send_plans, ::tpu_sync::proto::PLAN_ROLE_SEND, "send_plans"));
  ABSL_RETURN_IF_ERROR(ValidateHostTransferPlanList(
      recv_plans, ::tpu_sync::proto::PLAN_ROLE_RECV, "recv_plans"));

  absl::MutexLock lock(mu_);
  if (stopped_) {
    return absl::FailedPreconditionError(
        "WeightTransferManager has been shut down");
  }
  if (registered_plan_ids_.contains(plan_id)) {
    return absl::AlreadyExistsError(
        absl::StrCat("WeightTransferManager already contains plan_id=",
                     plan_id));
  }

  LogicalHostTransferPlan entry;
  entry.send_plan_ids.reserve(send_plans.size());
  entry.recv_plan_ids.reserve(recv_plans.size());
  for (::tpu_sync::proto::HostTransferPlan& send_plan : send_plans) {
    const uint64_t internal_id = AllocateInternalPlanIdLocked(plan_id);
    ABSL_RETURN_IF_ERROR(
        engine_->RegisterHostTransferPlan(internal_id, std::move(send_plan)));
    registered_plan_ids_.insert(internal_id);
    entry.send_plan_ids.push_back(internal_id);
  }
  for (::tpu_sync::proto::HostTransferPlan& recv_plan : recv_plans) {
    const uint64_t internal_id = AllocateInternalPlanIdLocked(plan_id);
    ABSL_RETURN_IF_ERROR(
        engine_->RegisterHostTransferPlan(internal_id, std::move(recv_plan)));
    registered_plan_ids_.insert(internal_id);
    entry.recv_plan_ids.push_back(internal_id);
  }
  registered_plan_ids_.insert(plan_id);
  logical_host_plans_.emplace(plan_id, std::move(entry));
  return absl::OkStatus();
}

tsl::Future<void> WeightTransferManager::StartTransfer(
    const JobEntity& src, absl::Span<const JobEntity> dsts, uint64_t uuid,
    uint64_t plan_id, absl::Duration timeout) {
  if (absl::Status valid =
          ValidateTransferArgs("StartTransfer", dsts, uuid, timeout);
      !valid.ok()) {
    return tsl::Future<void>(std::move(valid));
  }

  std::optional<LogicalHostTransferPlan> logical_plan;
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
    if (auto it = logical_host_plans_.find(plan_id);
        it != logical_host_plans_.end()) {
      logical_plan = it->second;
    }
  }

  ControlPipeClient* client = engine_->control_client();
  if (client == nullptr) {
    return tsl::Future<void>(absl::FailedPreconditionError(
        "WeightTransferManager has been shut down"));
  }

  const absl::Time deadline = timeout > absl::ZeroDuration()
                                  ? absl::Now() + timeout
                                  : absl::InfiniteFuture();

  if (!logical_plan.has_value()) {
    const std::vector<absl::string_view> src_endpoints =
        CollectWorkerEndpoints(absl::MakeConstSpan(&src, 1));
    const std::vector<absl::string_view> dst_endpoints =
        CollectWorkerEndpoints(dsts);

    absl::StatusOr<absl::flat_hash_map<uint64_t, std::string>>
        bundle_controllers = AssignBundleControllers(plan_id, src_endpoints);
    if (!bundle_controllers.ok()) {
      return tsl::Future<void>(std::move(bundle_controllers).status());
    }
    size_t num_controllers = 0;
    const std::string assignment_summary =
        FormatBundleControllerAssignment(*bundle_controllers, num_controllers);
    LOG(INFO) << "WeightTransferManager::StartTransfer (pull, uuid=" << uuid
              << ", plan_id=" << plan_id << "): assigned "
              << bundle_controllers->size() << " bundle(s) across "
              << num_controllers << " controller(s): " << assignment_summary;

    std::vector<tsl::Future<void>> futures;
    futures.reserve(src_endpoints.size() + dst_endpoints.size());
    EnqueueStartTransferRequests(dispatcher_, client, src_endpoints, uuid,
                                 plan_id, /*is_pull_send=*/true,
                                 *bundle_controllers, deadline, futures);
    EnqueueStartTransferRequests(dispatcher_, client, dst_endpoints, uuid,
                                 plan_id, /*is_pull_send=*/false,
                                 *bundle_controllers, deadline, futures);
    return tsl::JoinFutures(futures);
  }

  absl::StatusOr<std::vector<::tpu_sync::proto::JobEntityProto>>
      dst_job_protos_or = ValidateAndBuildPushDstJobs(
          plan_id, src, dsts, logical_plan->send_plan_ids.size(),
          logical_plan->recv_plan_ids.size());
  if (!dst_job_protos_or.ok()) {
    return tsl::Future<void>(std::move(dst_job_protos_or).status());
  }

  // Phase 1: arm all destination workers concurrently with PUSH_RECEIVE so
  // receive sessions are registered before any sender starts pushing data.
  std::vector<tsl::Future<void>> recv_futures;
  recv_futures.reserve(dsts.size() * logical_plan->recv_plan_ids.size());
  for (const JobEntity& dst : dsts) {
    for (size_t h = 0; h < dst.workers().size(); ++h) {
      ::tpu_sync::proto::StartWeightTransferRequest recv_req;
      recv_req.set_uuid(uuid);
      recv_req.set_plan_id(logical_plan->recv_plan_ids[h]);
      recv_req.mutable_push_receive();
      EnqueueWorkerRequest(dispatcher_, client,
                           dst.workers()[h].control_endpoint,
                           std::move(recv_req), "StartTransfer (PUSH_RECEIVE)",
                           uuid, deadline, recv_futures);
    }
  }

  std::vector<std::string> src_endpoints;
  src_endpoints.reserve(src.workers().size());
  for (const JobEntity::Worker& worker : src.workers()) {
    src_endpoints.push_back(worker.control_endpoint);
  }

  // Phase 2: once every receiver is armed, dispatch PUSH_SEND concurrently to
  // all source workers.
  auto [out_promise, out_future] = tsl::MakePromise<>();
  tsl::JoinFutures(recv_futures)
      .OnReady([this, client, src_endpoints = std::move(src_endpoints),
                src_plan_ids = std::move(logical_plan->send_plan_ids),
                dst_job_protos = *std::move(dst_job_protos_or), uuid, deadline,
                out_promise = std::move(out_promise)](
                   absl::Status recv_status) mutable {
        if (!recv_status.ok()) {
          out_promise.Set(std::move(recv_status));
          return;
        }
        {
          absl::MutexLock lock(mu_);
          if (stopped_) {
            out_promise.Set(absl::FailedPreconditionError(
                "WeightTransferManager has been shut down"));
            return;
          }
        }
        std::vector<tsl::Future<void>> send_futures;
        send_futures.reserve(src_endpoints.size());
        for (size_t h = 0; h < src_endpoints.size(); ++h) {
          ::tpu_sync::proto::StartWeightTransferRequest send_req;
          send_req.set_uuid(uuid);
          send_req.set_plan_id(src_plan_ids[h]);
          auto* push_send = send_req.mutable_push_send();
          push_send->mutable_dst_jobs()->Reserve(
              static_cast<int>(dst_job_protos.size()));
          for (const auto& dst_job : dst_job_protos) {
            *push_send->add_dst_jobs() = dst_job;
          }
          EnqueueWorkerRequest(dispatcher_, client, src_endpoints[h],
                               std::move(send_req), "StartTransfer (PUSH_SEND)",
                               uuid, deadline, send_futures);
        }
        tsl::JoinFutures(send_futures)
            .OnReady([out_promise = std::move(out_promise)](
                         absl::Status send_status) mutable {
              out_promise.Set(std::move(send_status));
            });
      });
  return out_future;
}

absl::Status WeightTransferManager::WaitTransfer(
    absl::Span<const JobEntity> dsts, uint64_t uuid, absl::Duration timeout) {
  ABSL_RETURN_IF_ERROR(
      ValidateTransferArgs("WaitTransfer", dsts, uuid, timeout));

  {
    absl::MutexLock lock(mu_);
    if (stopped_) {
      return absl::FailedPreconditionError(
          "WeightTransferManager has been shut down");
    }
    if (controller_address_.empty()) {
      return absl::FailedPreconditionError(
          "WeightTransferManager has not been started");
    }
  }

  ControlPipeClient* client = engine_->control_client();
  if (client == nullptr) {
    return absl::FailedPreconditionError(
        "WeightTransferManager has been shut down");
  }

  const std::vector<absl::string_view> dst_endpoints =
      CollectWorkerEndpoints(dsts);
  const absl::Time deadline = timeout > absl::ZeroDuration()
                                  ? absl::Now() + timeout
                                  : absl::InfiniteFuture();

  ::tpu_sync::proto::WaitWeightTransferRequest base_req;
  base_req.set_uuid(uuid);

  std::vector<tsl::Future<void>> futures;
  futures.reserve(dst_endpoints.size());
  EnqueueWorkerRequests(dispatcher_, client, dst_endpoints, base_req,
                        "WaitTransfer", uuid, deadline, futures);
  return tsl::JoinFutures(futures).Await();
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

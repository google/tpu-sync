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

#include "tpu_sync/weight_sync/transfer_plan_cache.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/time.h"
#include "tpu_sync/common/control_pipe/control_pipe.h"
#include "tpu_sync/common/control_pipe/control_pipe_client.h"
#include "tpu_sync/proto/transfer_plan.pb.h"
#include "tpu_sync/proto/weight_transfer_service.pb.h"
#include "tpu_sync/weight_sync/weight_transfer_rpc_traits.h"
#include "tpu_sync/weight_sync/weight_transfer_spec.h"

namespace tpu_raiden::weight_sync {
namespace {

absl::Status ValidatePlan(
    uint64_t plan_id, const std::shared_ptr<const CompiledTransferPlan>& plan) {
  if (plan == nullptr) {
    return absl::InvalidArgumentError(absl::StrCat(
        "TransferPlanCache plan must not be null for plan_id=", plan_id));
  }
  if (plan->plan_id != plan_id) {
    return absl::InvalidArgumentError(
        absl::StrCat("TransferPlanCache plan_id mismatch: key=", plan_id,
                     ", plan.plan_id=", plan->plan_id));
  }
  if (plan->host_plan.has_value()) {
    if (!plan->bundle_specs.empty()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "TransferPlanCache cannot combine host_plan with legacy bundle_specs "
          "for plan_id=",
          plan_id));
    }
    // TODO(raiden-eng): Add full wire-level HostTransferPlan invariant
    // validation (shared with experimental/weight_sync_v2/reshard) after E2E
    // bringup.
    const ::tpu_sync::proto::HostTransferPlan& host_plan = *plan->host_plan;
    if (!::tpu_sync::proto::PlanRole_IsValid(host_plan.role()) ||
        host_plan.role() == ::tpu_sync::proto::PLAN_ROLE_UNSPECIFIED) {
      return absl::InvalidArgumentError(absl::StrCat(
          "TransferPlanCache HostTransferPlan requires a valid non-unspecified "
          "role for plan_id=",
          plan_id, ", got role=", static_cast<int>(host_plan.role())));
    }
    if (host_plan.host_id() < 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "TransferPlanCache HostTransferPlan requires host_id >= 0 for "
          "plan_id=",
          plan_id, ", got host_id=", host_plan.host_id()));
    }
    return absl::OkStatus();
  }
  absl::flat_hash_set<uint64_t> seen_bundle_ids;
  seen_bundle_ids.reserve(plan->bundle_specs.size());
  for (const WeightTransferSpec& spec : plan->bundle_specs) {
    if (!seen_bundle_ids.insert(spec.bundle_id).second) {
      return absl::InvalidArgumentError(
          absl::StrCat("TransferPlanCache duplicate bundle_id=", spec.bundle_id,
                       " in plan_id=", plan_id));
    }
  }
  return absl::OkStatus();
}

}  // namespace

TransferPlanCache::TransferPlanCache(ControlPipe* control_pipe,
                                     std::string transfer_plan_holder)
    : control_pipe_(control_pipe),
      transfer_plan_holder_(std::move(transfer_plan_holder)) {}

absl::Status TransferPlanCache::Put(
    uint64_t plan_id, std::shared_ptr<const CompiledTransferPlan> plan) {
  ABSL_RETURN_IF_ERROR(ValidatePlan(plan_id, plan));
  absl::MutexLock lock(mu_);
  if (!plans_.try_emplace(plan_id, std::move(plan)).second) {
    return absl::AlreadyExistsError(
        absl::StrCat("TransferPlanCache already contains plan_id=", plan_id));
  }
  return absl::OkStatus();
}

absl::Status TransferPlanCache::PutHostPlan(
    uint64_t plan_id, ::tpu_sync::proto::HostTransferPlan host_plan) {
  auto plan = std::make_shared<CompiledTransferPlan>();
  plan->plan_id = plan_id;
  plan->host_plan = std::move(host_plan);
  return Put(plan_id, std::move(plan));
}

absl::StatusOr<std::shared_ptr<const CompiledTransferPlan>>
TransferPlanCache::Get(uint64_t plan_id) const {
  absl::MutexLock lock(mu_);
  auto it = plans_.find(plan_id);
  if (it == plans_.end()) {
    return absl::NotFoundError(
        absl::StrCat("No compiled transfer plan cached for plan_id=", plan_id));
  }
  return it->second;
}

absl::StatusOr<std::shared_ptr<const CompiledTransferPlan>>
TransferPlanCache::GetOrCompute(uint64_t plan_id, absl::Duration timeout) {
  {
    absl::MutexLock lock(mu_);
    if (auto it = plans_.find(plan_id); it != plans_.end()) {
      return it->second;
    }
  }
  if (control_pipe_ == nullptr) {
    return absl::FailedPreconditionError(
        "TransferPlanCache requires a non-null ControlPipe to fetch plans");
  }
  if (transfer_plan_holder_.empty()) {
    return absl::FailedPreconditionError(
        "TransferPlanCache requires a non-empty transfer_plan_holder to fetch "
        "plans");
  }
  ::tpu_sync::proto::FetchTransferPlanRequest req;
  req.set_plan_id(plan_id);
  ABSL_ASSIGN_OR_RETURN(
      ::tpu_sync::proto::FetchTransferPlanResponse resp,
      control_pipe_->client()->Call(transfer_plan_holder_, req, timeout));

  if (!resp.bundle_specs().empty() && resp.has_host_plan()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "FetchTransferPlanResponse cannot set both bundle_specs and host_plan "
        "for plan_id=",
        plan_id));
  }

  auto plan = std::make_shared<CompiledTransferPlan>();
  plan->plan_id = resp.plan_id();
  if (resp.has_host_plan()) {
    plan->host_plan = std::move(*resp.mutable_host_plan());
  } else {
    plan->bundle_specs.reserve(resp.bundle_specs_size());
    for (::tpu_sync::proto::WeightTransferSpecProto& spec_proto :
         *resp.mutable_bundle_specs()) {
      plan->bundle_specs.push_back(WeightTransferSpec{
          .bundle_id = spec_proto.bundle_id(),
          .request = std::move(*spec_proto.mutable_request()),
      });
    }
  }
  ABSL_RETURN_IF_ERROR(ValidatePlan(plan_id, plan));
  absl::MutexLock lock(mu_);
  auto [it, inserted] = plans_.try_emplace(plan_id, std::move(plan));
  return it->second;
}

}  // namespace tpu_raiden::weight_sync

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
#include <utility>

#include "absl/container/flat_hash_set.h"
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/mutex.h"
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
TransferPlanCache::GetOrCompute(
    uint64_t plan_id,
    absl::FunctionRef<
        absl::StatusOr<std::shared_ptr<const CompiledTransferPlan>>()>
        compute_fn) {
  absl::MutexLock lock(mu_);
  if (auto it = plans_.find(plan_id); it != plans_.end()) {
    return it->second;
  }
  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<const CompiledTransferPlan> computed,
                        compute_fn());
  ABSL_RETURN_IF_ERROR(ValidatePlan(plan_id, computed));
  plans_.emplace(plan_id, computed);
  return computed;
}

}  // namespace tpu_raiden::weight_sync

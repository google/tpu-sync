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

#ifndef THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_TRANSFER_PLAN_CACHE_H_
#define THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_TRANSFER_PLAN_CACHE_H_

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/time.h"
#include "tpu_sync/common/control_pipe/control_pipe.h"
#include "tpu_sync/proto/transfer_plan.pb.h"
#include "tpu_sync/weight_sync/weight_transfer_spec.h"

namespace tpu_raiden::weight_sync {

// Immutable weight transfer plan decoupled from transfer `uuid` and peers.
struct CompiledTransferPlan {
  uint64_t plan_id = 0;
  std::vector<WeightTransferSpec> bundle_specs;
  std::optional<::tpu_sync::proto::HostTransferPlan> host_plan;

  bool is_v2() const { return host_plan.has_value(); }
};

// Thread-safe, non-evicting cache mapping `plan_id` to immutable
// `CompiledTransferPlan`s for the engine's lifetime.
class TransferPlanCache {
 public:
  TransferPlanCache() = default;
  // Creates a cache configured to fetch missing plans from
  // |transfer_plan_holder| via non-owning |control_pipe| (must outlive this
  // cache when RPC fetching is used).
  TransferPlanCache(ControlPipe* control_pipe,
                    std::string transfer_plan_holder);
  ~TransferPlanCache() = default;

  TransferPlanCache(const TransferPlanCache&) = delete;
  TransferPlanCache& operator=(const TransferPlanCache&) = delete;

  // Inserts |plan| under |plan_id|. Fails on null/invalid plan
  // (InvalidArgument) or if |plan_id| already exists (AlreadyExists).
  // TODO(raiden-eng): Deprecate and remove once all callers migrate to
  // PutHostPlan().
  absl::Status Put(uint64_t plan_id,
                   std::shared_ptr<const CompiledTransferPlan> plan);

  // Validates and inserts V2 |host_plan| under |plan_id|.
  absl::Status PutHostPlan(uint64_t plan_id,
                           ::tpu_sync::proto::HostTransferPlan host_plan);

  // Returns the cached plan for |plan_id|, or NotFoundError if absent.
  absl::StatusOr<std::shared_ptr<const CompiledTransferPlan>> Get(
      uint64_t plan_id) const;

  // Returns the cached plan for |plan_id|, or sends a FetchTransferPlanRequest
  // RPC to |transfer_plan_holder_| over |control_pipe_| (using |timeout|, or
  // the client's default timeout when ZeroDuration) and caches the returned
  // plan locally. Errors and invalid plans are not cached.
  absl::StatusOr<std::shared_ptr<const CompiledTransferPlan>> GetOrCompute(
      uint64_t plan_id, absl::Duration timeout);

 private:
  ControlPipe* const control_pipe_ = nullptr;
  const std::string transfer_plan_holder_;

  mutable absl::Mutex mu_;
  absl::flat_hash_map<uint64_t, std::shared_ptr<const CompiledTransferPlan>>
      plans_ ABSL_GUARDED_BY(mu_);
};

}  // namespace tpu_raiden::weight_sync

#endif  // THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_TRANSFER_PLAN_CACHE_H_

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

#ifndef THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_WEIGHT_TRANSFER_MANAGER_H_
#define THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_WEIGHT_TRANSFER_MANAGER_H_

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xla/tsl/concurrency/future.h"
#include "tpu_sync/common/control_pipe/control_pipe_types.h"
#include "tpu_sync/platform/grpc_credential_factory.h"
#include "tpu_sync/proto/transfer_plan.pb.h"
#include "tpu_sync/weight_sync/job_entity.h"
#include "tpu_sync/weight_sync/parallel_dispatcher.h"
#include "tpu_sync/weight_sync/transfer_plan_cache.h"
#include "tpu_sync/weight_sync/weight_transfer_engine.h"

namespace tpu_raiden::weight_sync {

// Control-plane-only manager for distributed weight transfers.
// Wraps a control-only WeightTransferEngine (no host staging or data plane) to
// register and serve transfer plans (FetchTransferPlanRequest), track bundle
// availability (PublishBundlesRequest / GetAvailablePeersRequest), and dispatch
// control commands to remote worker WeightTransferEngine instances.
// Callers must not invoke methods concurrently with Shutdown() or destruction.
class WeightTransferManager {
 public:
  struct Options {
    // Hostname or IP advertised to remote workers as |controller_address|
    // ("<control_host>:<bound_port>") in StartWeightTransferRequest.
    std::string control_host = "127.0.0.1";
    // Port to bind the control-plane server on; 0 selects an ephemeral port.
    int control_port = 0;
    // Optional ControlPipeConfig override; when unset, defaults to gRPC without
    // legacy framing.
    std::optional<ControlPipeConfig> control_pipe_config;
    // Optional credential factory used by gRPC ControlPipe.
    std::shared_ptr<GrpcCredentialFactory> credential_factory;
  };

  static absl::StatusOr<std::unique_ptr<WeightTransferManager>> Create(
      Options options);

  ~WeightTransferManager();

  WeightTransferManager(const WeightTransferManager&) = delete;
  WeightTransferManager& operator=(const WeightTransferManager&) = delete;

  // Starts the control-plane server and returns its bound port.
  absl::StatusOr<int> Start();

  // Returns the advertised control-plane address ("<control_host>:<port>")
  // while started, or empty string before Start() or after Shutdown().
  std::string controller_address() const;

  // Idempotently stops control-plane ingress, clears the bundle registry, and
  // destroys owned components.
  void Shutdown();

  // Registers an immutable compiled transfer |plan| under |plan_id| in the
  // manager's TransferPlanCache so remote workers can fetch it via
  // FetchTransferPlanRequest.
  // Returns InvalidArgumentError on null/invalid |plan|, AlreadyExistsError if
  // |plan_id| is already registered, or FailedPreconditionError if shut down.
  absl::Status RegisterTransferPlan(
      uint64_t plan_id, std::shared_ptr<const CompiledTransferPlan> plan);

  // Registers an immutable V2 per-host transfer |host_plan| under |plan_id| in
  // the manager's TransferPlanCache so remote workers can fetch it via
  // FetchTransferPlanRequest.
  // Returns InvalidArgumentError on invalid |host_plan|, AlreadyExistsError if
  // |plan_id| is already registered, or FailedPreconditionError if shut down.
  absl::Status RegisterHostTransferPlan(
      uint64_t plan_id, ::tpu_sync::proto::HostTransferPlan host_plan);

  // Registers a V2 push transfer plan under |plan_id| from per-host
  // |send_plans| and |recv_plans| (indexed by host_id == h), internally
  // mapping |plan_id| to per-host worker IDs. High-level orchestrators do not
  // need to pass per-host plans directly; a thin planner helper will compile
  // and register them under a single |plan_id|.
  // Returns InvalidArgumentError on empty/invalid plans, AlreadyExistsError on
  // duplicate |plan_id|, or FailedPreconditionError if shut down.
  absl::Status RegisterTransferPlan(
      uint64_t plan_id,
      std::vector<::tpu_sync::proto::HostTransferPlan> send_plans,
      std::vector<::tpu_sync::proto::HostTransferPlan> recv_plans);

  // Starts transfer |uuid| using |plan_id| from |src| to destination jobs in
  // |dsts| (using |timeout|, or the client's default timeout when
  // ZeroDuration).
  //
  // If |plan_id| was registered as a V2 logical host transfer plan via
  // RegisterTransferPlan(plan_id, send_plans, recv_plans), dispatches in V2
  // push mode: arms all destination workers in parallel with push_receive
  // (using each host's internal receive plan ID), and only once every receiver
  // succeeds dispatches push_send (with serialized |dsts| and each host's
  // internal send plan ID) in parallel to all source workers.
  //
  // Otherwise dispatches in pull mode: enqueues StartWeightTransferRequest with
  // pull_send to all workers in |src| and pull_receive to all workers across
  // |dsts| (carrying this manager's |controller_address()| as default plus any
  // per-bundle |bundle_controllers| assigned across `src.workers()`)
  // concurrently on the dispatcher pool.
  tsl::Future<void> StartTransfer(const JobEntity& src,
                                  absl::Span<const JobEntity> dsts,
                                  uint64_t uuid, uint64_t plan_id,
                                  absl::Duration timeout);

  // Waits for transfer |uuid| to complete across all workers in |dsts|
  // (using |timeout|, or the client's default timeout when ZeroDuration).
  // Enqueues WaitWeightTransferRequest concurrently across all workers in
  // |dsts| and blocks until every worker RPC finishes.
  absl::Status WaitTransfer(absl::Span<const JobEntity> dsts, uint64_t uuid,
                            absl::Duration timeout);

  // Installs staged weights for transfer |uuid| across destination jobs in
  // |dsts| (using |timeout|, or the client's default timeout when
  // ZeroDuration). Enqueues InstallWeightsRequest to all workers across |dsts|
  // concurrently on the dispatcher pool and returns a joined future resolving
  // once every worker RPC finishes.
  tsl::Future<void> InstallWeights(absl::Span<const JobEntity> dsts,
                                   uint64_t uuid, absl::Duration timeout);

 private:
  WeightTransferManager(
      std::string control_host,
      absl_nonnull std::unique_ptr<WeightTransferEngine> engine);

  struct LogicalHostTransferPlan {
    std::vector<uint64_t> send_plan_ids;
    std::vector<uint64_t> recv_plan_ids;
  };

  uint64_t AllocateInternalPlanIdLocked(uint64_t reserved_logical_id)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);

  absl::flat_hash_map<uint64_t, std::string> AssignBundleControllers(
      uint64_t plan_id,
      absl::Span<const absl::string_view> src_endpoints) const;
  const std::string control_host_;
  const absl_nonnull std::unique_ptr<WeightTransferEngine> engine_;
  ParallelDispatcher dispatcher_;

  mutable absl::Mutex mu_;
  bool stopped_ ABSL_GUARDED_BY(mu_) = false;
  std::string controller_address_ ABSL_GUARDED_BY(mu_);
  absl::flat_hash_set<uint64_t> registered_plan_ids_ ABSL_GUARDED_BY(mu_);
  absl::flat_hash_map<uint64_t, LogicalHostTransferPlan> logical_host_plans_
      ABSL_GUARDED_BY(mu_);
  // High-bit namespace (within positive int64 range) for internally minted
  // worker-facing per-host plan IDs.
  uint64_t next_internal_plan_id_ ABSL_GUARDED_BY(mu_) =
      (uint64_t{1} << 62) + 1;
};

}  // namespace tpu_raiden::weight_sync

#endif  // THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_WEIGHT_TRANSFER_MANAGER_H_

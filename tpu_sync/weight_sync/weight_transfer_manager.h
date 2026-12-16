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

#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "tpu_sync/common/control_pipe/control_pipe_types.h"
#include "tpu_sync/platform/grpc_credential_factory.h"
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

  // Starts transfer |uuid| using |plan_id| across |src_endpoints| and
  // |dst_endpoints| (using |timeout|, or the client's default timeout when
  // ZeroDuration).
  absl::Status StartTransfer(absl::Span<const std::string> src_endpoints,
                             absl::Span<const std::string> dst_endpoints,
                             uint64_t uuid, uint64_t plan_id,
                             absl::Duration timeout);

  // Waits for transfer |uuid| to complete across |dst_endpoints| (using
  // |timeout|, or the client's default timeout when ZeroDuration).
  absl::Status WaitTransfer(absl::Span<const std::string> dst_endpoints,
                            uint64_t uuid, absl::Duration timeout);

  // Installs staged weights for transfer |uuid| across |dst_endpoints| (using
  // |timeout|, or the client's default timeout when ZeroDuration).
  absl::Status InstallWeights(absl::Span<const std::string> dst_endpoints,
                              uint64_t uuid, absl::Duration timeout);

 private:
  explicit WeightTransferManager(
      absl_nonnull std::unique_ptr<WeightTransferEngine> engine);

  const absl_nonnull std::unique_ptr<WeightTransferEngine> engine_;
};

}  // namespace tpu_raiden::weight_sync

#endif  // THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_WEIGHT_TRANSFER_MANAGER_H_

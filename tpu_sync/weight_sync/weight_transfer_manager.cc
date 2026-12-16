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

#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "tpu_sync/weight_sync/transfer_plan_cache.h"
#include "tpu_sync/weight_sync/weight_transfer_engine.h"

namespace tpu_raiden::weight_sync {

absl::StatusOr<std::unique_ptr<WeightTransferManager>>
WeightTransferManager::Create(Options options) {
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
  return std::unique_ptr<WeightTransferManager>(
      new WeightTransferManager(std::move(engine)));
}

WeightTransferManager::WeightTransferManager(
    absl_nonnull std::unique_ptr<WeightTransferEngine> engine)
    : engine_(std::move(engine)) {}

WeightTransferManager::~WeightTransferManager() { Shutdown(); }

absl::StatusOr<int> WeightTransferManager::Start() {
  ABSL_ASSIGN_OR_RETURN(WeightTransferEngine::BoundPorts ports,
                        engine_->Start());
  return ports.control_port;
}

void WeightTransferManager::Shutdown() { engine_->Shutdown(); }

absl::Status WeightTransferManager::RegisterTransferPlan(
    uint64_t plan_id, std::shared_ptr<const CompiledTransferPlan> plan) {
  return engine_->RegisterTransferPlan(plan_id, std::move(plan));
}

absl::Status WeightTransferManager::StartTransfer(
    absl::Span<const std::string> /*src_endpoints*/,
    absl::Span<const std::string> /*dst_endpoints*/, uint64_t /*uuid*/,
    uint64_t /*plan_id*/, absl::Duration /*timeout*/) {
  return absl::UnimplementedError(
      "WeightTransferManager::StartTransfer is not implemented yet");
}

absl::Status WeightTransferManager::WaitTransfer(
    absl::Span<const std::string> /*dst_endpoints*/, uint64_t /*uuid*/,
    absl::Duration /*timeout*/) {
  return absl::UnimplementedError(
      "WeightTransferManager::WaitTransfer is not implemented yet");
}

absl::Status WeightTransferManager::InstallWeights(
    absl::Span<const std::string> /*dst_endpoints*/, uint64_t /*uuid*/,
    absl::Duration /*timeout*/) {
  return absl::UnimplementedError(
      "WeightTransferManager::InstallWeights is not implemented yet");
}

}  // namespace tpu_raiden::weight_sync

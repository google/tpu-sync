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

#ifndef THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_WEIGHT_TRANSFER_ENGINE_H_
#define THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_WEIGHT_TRANSFER_ENGINE_H_

#include <memory>
#include <optional>

#include "absl/base/nullability.h"
#include "absl/base/thread_annotations.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "tpu_sync/common/control_pipe/control_pipe.h"
#include "tpu_sync/common/control_pipe/control_pipe_types.h"
#include "tpu_sync/platform/grpc_credential_factory.h"
#include "tpu_sync/weight_sync/host_staging_store.h"
#include "tpu_sync/weight_sync/lib/grpc_transport_client.h"
#include "tpu_sync/weight_sync/lib/grpc_transport_service.h"
#include "tpu_sync/weight_sync/transfer_plan_cache.h"
#include "tpu_sync/weight_sync/weight_bundle_registry.h"
#include "tpu_sync/weight_sync/weight_grpc_transport_delegate.h"
#include "tpu_sync/weight_sync/weight_transfer_session_manager.h"

namespace tpu_raiden::weight_sync {

// Single-host weight transfer engine owning host staging, data transport,
// control pipe, plan cache, bundle registry, and session manager with explicit
// reverse-order teardown. Callers must not invoke methods concurrently with
// Shutdown() or destruction.
class WeightTransferEngine {
 public:
  struct BoundPorts {
    int data_port = 0;
    int control_port = 0;
  };

  struct Options {
    // Data plane.
    // Port to bind the data transport server on; 0 selects an ephemeral port.
    int data_port = 0;
    GrpcTransportClientConfig client_config;
    GrpcTransportServerConfig server_config;
    std::shared_ptr<GrpcCredentialFactory> credential_factory;

    // Control plane.
    // Port to bind the control-plane server on; 0 selects an ephemeral port.
    int control_port = 0;
    // Optional ControlPipeConfig override; when unset, defaults to gRPC without
    // legacy framing.
    std::optional<ControlPipeConfig> control_pipe_config;
  };

  // Creates an engine backed by non-null |host_staging|.
  static absl::StatusOr<std::unique_ptr<WeightTransferEngine>> Create(
      std::shared_ptr<HostStagingStore> host_staging);
  static absl::StatusOr<std::unique_ptr<WeightTransferEngine>> Create(
      std::shared_ptr<HostStagingStore> host_staging, Options options);

  ~WeightTransferEngine();

  WeightTransferEngine(const WeightTransferEngine&) = delete;
  WeightTransferEngine& operator=(const WeightTransferEngine&) = delete;

  // Returns the host staging store backing this engine.
  std::shared_ptr<HostStagingStore> host_staging() const {
    return host_staging_;
  }

  // Starts the data transport server and the control-plane server, returning
  // their bound ports.
  absl::StatusOr<BoundPorts> Start();

  // Idempotently stops control-plane ingress, fails pending staging readiness
  // futures, cancels active sessions, stops data transport ingress, clears the
  // registry, and destroys owned components in reverse dependency order.
  void Shutdown();

 private:
  enum class State {
    kCreated,
    kStarted,
    kStopped,
  };

  WeightTransferEngine(
      std::shared_ptr<HostStagingStore> host_staging, Options options,
      absl_nonnull std::unique_ptr<WeightBundleRegistry> bundle_registry,
      absl_nonnull std::unique_ptr<ControlPipe> control_pipe);

  const Options options_;
  // Outlives all transport, session, and control-plane components.
  const std::shared_ptr<HostStagingStore> host_staging_;

  // Explicit reverse-order teardown runs in Shutdown().
  mutable absl::Mutex mu_;
  State state_ ABSL_GUARDED_BY(mu_) = State::kCreated;

  // Data plane.
  // TODO(justinlu): Unify transport_client_, transport_delegate_, and
  // transport_server_ behind a pluggable WeightTransport interface.
  std::unique_ptr<GrpcTransportClient> transport_client_ ABSL_GUARDED_BY(mu_);
  std::unique_ptr<WeightGrpcTransportDelegate> transport_delegate_
      ABSL_GUARDED_BY(mu_);
  std::unique_ptr<GrpcTransportServer> transport_server_ ABSL_GUARDED_BY(mu_);

  // Control plane.
  // Non-null until Shutdown(). Shutdown() runs two-phase teardown: stop
  // control_pipe_->server() before draining sessions, then destroy
  // control_pipe_ after sessions drain.
  std::unique_ptr<ControlPipe> control_pipe_ ABSL_GUARDED_BY(mu_);

  // Host state & sessions.
  // Non-null until Shutdown() moves owned components out for teardown.
  std::unique_ptr<WeightBundleRegistry> bundle_registry_ ABSL_GUARDED_BY(mu_);
  std::unique_ptr<TransferPlanCache> plan_cache_ ABSL_GUARDED_BY(mu_);
  std::unique_ptr<WeightTransferSessionManager> session_manager_
      ABSL_GUARDED_BY(mu_);
};

}  // namespace tpu_raiden::weight_sync

#endif  // THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_WEIGHT_TRANSFER_ENGINE_H_

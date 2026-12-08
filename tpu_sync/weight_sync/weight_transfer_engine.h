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

#include "absl/base/thread_annotations.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "tpu_sync/common/control_pipe/control_pipe_server.h"
#include "tpu_sync/common/control_pipe/control_pipe_types.h"
#include "tpu_sync/platform/grpc_credential_factory.h"
#include "tpu_sync/weight_sync/lib/grpc_transport_client.h"
#include "tpu_sync/weight_sync/lib/grpc_transport_service.h"
#include "tpu_sync/weight_sync/transfer_plan_cache.h"
#include "tpu_sync/weight_sync/weight_bundle_registry.h"
#include "tpu_sync/weight_sync/weight_grpc_transport_delegate.h"
#include "tpu_sync/weight_sync/weight_transfer_controller_client.h"
#include "tpu_sync/weight_sync/weight_transfer_session_manager.h"

namespace tpu_raiden::weight_sync {

// Single-host weight transfer engine owning data transport, control-plane
// server, plan cache, optional bundle registry, controller client, and session
// manager with explicit reverse-order teardown. Callers must not invoke methods
// concurrently with Shutdown() or destruction.
class WeightTransferEngine {
 public:
  using HostBufferProvider = WeightTransferSessionManager::HostBufferProvider;

  struct BoundPorts {
    int data_port = 0;
    // 0 when Options::enable_control_server is false.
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
    // Mounts a ControlPipeServer on this host for control-plane RPCs
    // (StartTransfer, PublishBundles, GetAvailablePeers).
    bool enable_control_server = true;
    // Port to bind the control-plane server on when |enable_control_server| is
    // true; 0 selects an ephemeral port.
    int control_port = 0;
    // Optional ControlPipeConfig override; when unset, defaults to gRPC without
    // legacy framing.
    std::optional<ControlPipeConfig> control_pipe_config;
    // Default controller client for pull-mode peer discovery.
    std::shared_ptr<WeightTransferControllerClient> controller_client;

    // Host state.
    // Mounts an in-memory WeightBundleRegistry on this host (Trainer nodes).
    bool enable_bundle_registry = false;
  };

  // Creates an engine backed by |host_buffer_provider|.
  // TODO(justinlu): Replace HostBufferProvider with engine-owned
  // HostStagingStore once available.
  static absl::StatusOr<std::unique_ptr<WeightTransferEngine>> Create(
      HostBufferProvider host_buffer_provider);
  static absl::StatusOr<std::unique_ptr<WeightTransferEngine>> Create(
      HostBufferProvider host_buffer_provider, Options options);

  ~WeightTransferEngine();

  WeightTransferEngine(const WeightTransferEngine&) = delete;
  WeightTransferEngine& operator=(const WeightTransferEngine&) = delete;

  // Starts the data transport server and (if enabled) the control-plane server,
  // returning their bound ports.
  absl::StatusOr<BoundPorts> Start();

  // Idempotently stops control-plane ingress, cancels active sessions, stops
  // data transport ingress, clears the registry, and destroys owned components
  // in reverse dependency order.
  void Shutdown();

 private:
  enum class State {
    kCreated,
    kStarted,
    kStopped,
  };

  WeightTransferEngine(HostBufferProvider host_buffer_provider,
                       Options options);

  const Options options_;

  // Explicit reverse-order teardown runs in Shutdown().
  HostBufferProvider host_buffer_provider_;
  mutable absl::Mutex mu_;
  State state_ ABSL_GUARDED_BY(mu_) = State::kCreated;

  // Data plane.
  // TODO(justinlu): Unify transport_client_, transport_delegate_, and
  // transport_server_ behind a pluggable WeightTransport interface.
  std::unique_ptr<GrpcTransportClient> transport_client_ ABSL_GUARDED_BY(mu_);
  std::unique_ptr<WeightGrpcTransportDelegate> transport_delegate_
      ABSL_GUARDED_BY(mu_);
  std::unique_ptr<GrpcTransportServer> transport_server_ ABSL_GUARDED_BY(mu_);

  // Host state & sessions.
  std::unique_ptr<WeightBundleRegistry> bundle_registry_ ABSL_GUARDED_BY(mu_);
  std::unique_ptr<TransferPlanCache> plan_cache_ ABSL_GUARDED_BY(mu_);
  std::unique_ptr<WeightTransferSessionManager> session_manager_
      ABSL_GUARDED_BY(mu_);

  // Control plane.
  // TODO(justinlu): Encapsulate controller_client_ and control_server_ in a
  // single ControlPipe class (preserving two-phase teardown: stop inbound
  // control server before draining sessions, destroy client after sessions
  // drain).
  std::shared_ptr<WeightTransferControllerClient> controller_client_
      ABSL_GUARDED_BY(mu_);
  std::unique_ptr<ControlPipeServer> control_server_ ABSL_GUARDED_BY(mu_);
};

}  // namespace tpu_raiden::weight_sync

#endif  // THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_WEIGHT_TRANSFER_ENGINE_H_

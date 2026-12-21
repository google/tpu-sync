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

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>

#include "absl/base/nullability.h"
#include "absl/base/thread_annotations.h"
#include "absl/functional/any_invocable.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/time.h"
#include "xla/tsl/concurrency/future.h"
#include "tpu_sync/common/cancel_scope.h"
#include "tpu_sync/common/control_pipe/control_pipe.h"
#include "tpu_sync/common/control_pipe/control_pipe_client.h"
#include "tpu_sync/common/control_pipe/control_pipe_types.h"
#include "tpu_sync/platform/grpc_credential_factory.h"
#include "tpu_sync/proto/transfer_plan.pb.h"
#include "tpu_sync/proto/weight_transfer_service.pb.h"
#include "tpu_sync/transport/transfer_session.h"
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

  // Framework-specific H2D callback invoked by InstallWeightsRequest once
  // |uuid| is verified as staged in |host_staging| and no active receive
  // session or staging write is running. The engine blocks concurrent
  // host_staging_->Reset() (new receive sessions or StageWeights calls) and
  // concurrent InstallWeights calls until this callback returns.
  using InstallWeightsCallback = std::function<absl::Status(
      uint64_t uuid, const HostStagingStore& host_staging)>;

  // Framework-specific D2H callback invoked by StageWeights() after resetting
  // |host_staging| to |uuid|. Callers may call host_staging.MarkReady(layer)
  // incrementally so concurrent send sessions for |uuid| can pipeline sends.
  using StageWeightsCallback = absl::AnyInvocable<absl::Status(
      uint64_t uuid, HostStagingStore& host_staging) &&>;

  // Parses a control-plane backend name (currently only "grpc") into a
  // ControlPipeConfig suitable for WeightTransferEngine::Options.
  static absl::StatusOr<ControlPipeConfig> ParseControlBackend(
      absl::string_view control_backend);

  struct Options {
    // Data plane.
    // Hostname or IP advertised as this worker's data-plane peer endpoint
    // ("<data_host>:<bound_data_port>") when publishing ready bundles in pull
    // mode.
    std::string data_host = "127.0.0.1";
    // Port to bind the data transport server on; 0 selects an ephemeral port.
    int data_port = 0;
    GrpcTransportClientConfig client_config;
    GrpcTransportServerConfig server_config;
    std::shared_ptr<GrpcCredentialFactory> credential_factory;

    // Control plane.
    // When true, disables host staging and the data plane (requires
    // |host_staging| == nullptr, |data_port| == 0, and
    // |install_weights_callback| == nullptr); only plan-holder and
    // bundle-registry RPCs are served.
    bool control_mode = false;
    // Port to bind the control-plane server on; 0 selects an ephemeral port.
    int control_port = 0;
    // Optional ControlPipeConfig override; when unset, defaults to gRPC without
    // legacy framing.
    std::optional<ControlPipeConfig> control_pipe_config;

    // Optional initial framework-specific H2D installer invoked by
    // InstallWeightsRequest. Can be set, replaced, or cleared later via
    // SetInstallWeightsCallback(). When unset, InstallWeights delegates to
    // host_staging_->InstallWeights(). Must be null when |control_mode| is
    // true.
    InstallWeightsCallback install_weights_callback;

    // Transfer planning.
    // Control-plane endpoint ("host:port") of the transfer plan holder queried
    // via FetchTransferPlanRequest on a TransferPlanCache miss. When unset,
    // StartWeightTransfer RPCs succeed only for plans registered locally via
    // RegisterTransferPlan() and fail with FailedPreconditionError on a miss.
    std::string transfer_plan_holder;
  };

  // Creates an engine backed by |host_staging| (must be non-null unless
  // |options.control_mode| is true, in which case it must be null).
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

  // Returns true once Shutdown() has begun tearing down this engine.
  bool is_stopped() const;

  // Registers an immutable compiled transfer |plan| under |plan_id| in the
  // engine's local TransferPlanCache so this engine can use it directly and
  // serve it to remote peers via FetchTransferPlanRequest.
  // Returns InvalidArgumentError on null/invalid |plan|, AlreadyExistsError if
  // |plan_id| is already registered, or FailedPreconditionError if the engine
  // has been shut down.
  absl::Status RegisterTransferPlan(
      uint64_t plan_id, std::shared_ptr<const CompiledTransferPlan> plan);

  // Registers an immutable V2 per-host transfer |host_plan| under |plan_id| in
  // the engine's local TransferPlanCache so this engine can use it directly and
  // serve it to remote peers via FetchTransferPlanRequest.
  // Returns InvalidArgumentError if |host_plan| is invalid, AlreadyExistsError
  // if |plan_id| is already registered, or FailedPreconditionError if the
  // engine has been shut down.
  absl::Status RegisterHostTransferPlan(
      uint64_t plan_id, ::tpu_sync::proto::HostTransferPlan host_plan);

  // Resets |host_staging_| for |uuid| and runs
  // host_staging_->StageWeights(uuid) while blocking concurrent receive
  // sessions, InstallWeights calls, and overlapping StageWeights calls.
  absl::Status StageWeights(uint64_t uuid);

  // Resets |host_staging_| for |uuid| and runs |stage_fn| while blocking
  // concurrent receive sessions, InstallWeights calls, and overlapping
  // StageWeights calls. Concurrent send sessions for |uuid| remain permitted
  // and pipeline on HostStagingStore::GetDataReadyFuture(). If |stage_fn|
  // returns a non-OK status, fails any remaining pending readiness futures with
  // that status; on OK return, marks any remaining pending buffers ready.
  // Returns InvalidArgumentError if |uuid| is outside [1, int64_max] or
  // |stage_fn| is null, or FailedPreconditionError if in control_mode, shut
  // down, or another transfer session, install, or staging write is active.
  absl::Status StageWeights(uint64_t uuid, StageWeightsCallback stage_fn);

  // Sets, replaces, or clears (when |callback| is null) the H2D callback
  // invoked by InstallWeightsRequest. Does not wait for an in-flight
  // InstallWeights call; any in-flight call completes with the previous
  // callback and releases it before finishing. The replaced callback (or
  // rejected |callback| on error) is destroyed outside |mu_|, so callers must
  // not hold locks acquired by the callback's destructor (such as the Python
  // GIL).
  // Returns FailedPreconditionError if in control_mode or shut down.
  absl::Status SetInstallWeightsCallback(InstallWeightsCallback callback);

  // Synchronously installs staged weights for |uuid| from |host_staging_| onto
  // device memory via host_staging_->InstallWeights(uuid) (or legacy
  // install_weights_callback if configured) while blocking concurrent staging
  // resets, receive sessions, and overlapping installs. Equivalent to handling
  // an InstallWeightsRequest RPC on the control plane; useful for local C++
  // callers (e.g., Cerebro coprocessors).
  absl::Status InstallWeights(uint64_t uuid);

  // Starts the data transport server and the control-plane server, returning
  // their bound ports.
  absl::StatusOr<BoundPorts> Start();

  // Idempotently cancels blocking WaitTransfer calls, stops control-plane
  // ingress, fails pending staging readiness futures, cancels active sessions,
  // stops data transport ingress, clears the registry, destroys owned
  // components in reverse dependency order, drains in-flight StageWeights and
  // InstallWeights calls, calls host_staging_->ReleaseDeviceBindings(), and
  // destroys any configured install callback outside |mu_| before returning.
  void Shutdown();

 private:
  friend class WeightTransferEngineTestPeer;
  friend class WeightTransferManager;

  enum class State {
    kCreated,
    kStarted,
    kStopped,
  };

  // Encapsulates host staging lifecycle flags, generation tracking, and
  // receive-completion gating. All methods must be called with |mu_| held.
  class StagingState {
   public:
    bool is_busy() const { return install_in_progress_ || write_in_progress_; }

    absl::Status CheckCanStage() const;
    void BeginWrite(HostStagingStore& host_staging, uint64_t uuid);
    void EndWrite(absl::Status status);

    absl::Status CheckCanStartReceive() const;
    absl::Status CheckCanStartSend(const HostStagingStore& host_staging,
                                   uint64_t uuid) const;
    uint64_t BeginReceive(HostStagingStore& host_staging, uint64_t uuid,
                          tsl::Future<> receive_done);
    void CleanupFailedReceive(HostStagingStore& host_staging,
                              uint64_t generation, uint64_t uuid,
                              bool has_active_session, const absl::Status& err);

    absl::Status CheckCanInstall(const HostStagingStore& host_staging,
                                 uint64_t uuid) const;
    void BeginInstall() { install_in_progress_ = true; }
    void EndInstall() { install_in_progress_ = false; }

    void ClearReceiveDone() { receive_done_.reset(); }

   private:
    uint64_t ResetLocked(
        HostStagingStore& host_staging, std::optional<uint64_t> uuid,
        std::optional<tsl::Future<>> receive_done = std::nullopt);

    uint64_t generation_ = 0;
    bool install_in_progress_ = false;
    bool write_in_progress_ = false;
    absl::Status last_status_;
    // Completion future of the receive session that populated |host_staging_|,
    // or nullopt when host staging was populated by StageWeights() or cleared.
    // Survives session eviction in WeightTransferSessionManager without keeping
    // the TransferSession object alive.
    std::optional<tsl::Future<>> receive_done_;
  };

  WeightTransferEngine(
      std::shared_ptr<HostStagingStore> host_staging, Options options,
      InstallWeightsCallback initial_install_callback,
      absl_nonnull std::unique_ptr<WeightBundleRegistry> bundle_registry,
      absl_nonnull std::unique_ptr<ControlPipe> control_pipe);

  // Returns the outbound ControlPipeClient, or nullptr if shut down.
  ControlPipeClient* control_client() const;
  // Returns the locally registered plan for |plan_id|, or NotFoundError.
  absl::StatusOr<std::shared_ptr<const CompiledTransferPlan>> GetRegisteredPlan(
      uint64_t plan_id) const {
    return plan_cache_.Get(plan_id);
  }

  void RegisterControlHandlers();
  absl::Status StartTransfer(
      const ::tpu_sync::proto::StartWeightTransferRequest& request,
      absl::Time rpc_deadline = absl::InfiniteFuture());
  absl::Status WaitTransfer(uint64_t uuid, int64_t timeout_ms = 0,
                            absl::Time rpc_deadline = absl::InfiniteFuture());
  absl::Status InstallWeights(
      const ::tpu_sync::proto::InstallWeightsRequest& request);
  // Returns the completion future covering all sessions of |uuid| on this
  // engine (or its archived terminal status if evicted by a newer transfer),
  // CancelledError if the engine has shut down, or an immediately ready future
  // with NotFoundError if unknown or evicted.
  tsl::Future<> GetTransferDoneFuture(uint64_t uuid) const;

  const Options options_;
  // Outlives all transport, session, and control-plane components.
  const std::shared_ptr<HostStagingStore> host_staging_;
  // Thread-safe plan cache with no teardown dependencies; outlives RPC handlers
  // until destruction so StartTransfer can fetch plans outside mu_.
  TransferPlanCache plan_cache_;
  // Cancelled in Shutdown() before stopping control-plane ingress so in-flight
  // blocking WaitTransfer RPC handlers unwind without deadlocking Stop().
  CancelScope shutdown_scope_;
  // Bounds concurrent blocking WaitTransfer calls to prevent handler thread
  // exhaustion under stalled sessions or repeated client retries.
  static constexpr size_t kDefaultMaxConcurrentWaiters = 64;
  size_t max_concurrent_waiters_ = kDefaultMaxConcurrentWaiters;
  std::atomic<size_t> active_waiters_{0};

  // Explicit reverse-order teardown runs in Shutdown().
  mutable absl::Mutex mu_;
  State state_ ABSL_GUARDED_BY(mu_) = State::kCreated;
  uint64_t next_session_id_ ABSL_GUARDED_BY(mu_) = 1;
  StagingState staging_state_ ABSL_GUARDED_BY(mu_);
  std::shared_ptr<const InstallWeightsCallback> install_weights_callback_
      ABSL_GUARDED_BY(mu_);
  // Test-only hook invoked without |mu_| right before session->Start().
  std::function<void(::tpu_raiden::TransferSession&)>
      before_session_start_for_test_ ABSL_GUARDED_BY(mu_);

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
  std::unique_ptr<WeightTransferSessionManager> session_manager_
      ABSL_GUARDED_BY(mu_);
};

}  // namespace tpu_raiden::weight_sync

#endif  // THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_WEIGHT_TRANSFER_ENGINE_H_

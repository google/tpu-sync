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

#include "tpu_sync/weight_sync/weight_transfer_engine.h"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "tpu_sync/common/control_pipe/control_dispatcher.h"
#include "tpu_sync/common/control_pipe/control_pipe_server.h"
#include "tpu_sync/common/control_pipe/control_pipe_types.h"
#include "tpu_sync/common/control_pipe/grpc_control_pipe.h"
#include "tpu_sync/platform/grpc_credential_factory.h"
#include "tpu_sync/proto/weight_transfer_service.pb.h"
#include "tpu_sync/weight_sync/lib/grpc_transport_client.h"
#include "tpu_sync/weight_sync/lib/grpc_transport_service.h"
#include "tpu_sync/weight_sync/transfer_plan_cache.h"
#include "tpu_sync/weight_sync/weight_bundle_registry.h"
#include "tpu_sync/weight_sync/weight_grpc_transport_delegate.h"
#include "tpu_sync/weight_sync/weight_transfer_controller_client.h"
#include "tpu_sync/weight_sync/weight_transfer_session_manager.h"

namespace tpu_raiden::weight_sync {
namespace {

constexpr int kMaxPort = 65535;
constexpr size_t kMaxStartTransferPayloadBytes = 64 * 1024;
constexpr size_t kMaxPublishBundlesPayloadBytes = 1024 * 1024;
constexpr size_t kMaxGetAvailablePeersPayloadBytes = 4 * 1024;
constexpr int kMaxBundleIdsPerPublish = 65536;
constexpr size_t kMaxEndpointLength = 1024;

ControlPipeConfig ResolveControlPipeConfig(
    const std::optional<ControlPipeConfig>& override_config) {
  if (override_config.has_value()) {
    return *override_config;
  }
  ControlPipeConfig config;
  config.backend_type = ControlPipeBackendType::kGrpc;
  config.allow_legacy_framing = false;
  return config;
}

absl::StatusOr<::tpu_sync::proto::StartWeightTransferResponse>
HandleStartTransfer(const ::tpu_sync::proto::StartWeightTransferRequest& req) {
  if (req.mode() == ::tpu_sync::proto::WEIGHT_TRANSFER_MODE_UNSPECIFIED ||
      !::tpu_sync::proto::WeightTransferMode_IsValid(req.mode())) {
    return absl::InvalidArgumentError(absl::StrCat(
        "StartWeightTransferRequest mode is invalid for uuid=", req.uuid(),
        ": ", static_cast<int>(req.mode())));
  }
  if (req.timeout_ms() < 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("StartWeightTransferRequest timeout_ms must be "
                     "non-negative, got ",
                     req.timeout_ms()));
  }
  // TODO(justinlu): Wire StartTransfer into WeightTransferEngine once
  // HostStagingStore lands.
  return absl::UnimplementedError(
      "WeightTransferService::StartTransfer is not implemented yet");
}

absl::StatusOr<::tpu_sync::proto::PublishBundlesResponse> HandlePublishBundles(
    WeightBundleRegistry* registry,
    const ::tpu_sync::proto::PublishBundlesRequest& req) {
  if (registry == nullptr) {
    return absl::FailedPreconditionError(
        "WeightBundleRegistry is not enabled on this host");
  }
  ABSL_RETURN_IF_ERROR(registry->PublishBundles(
      req.uuid(), absl::MakeConstSpan(req.bundle_ids()), req.peer_endpoint()));
  return ::tpu_sync::proto::PublishBundlesResponse{};
}

absl::StatusOr<::tpu_sync::proto::GetAvailablePeersResponse>
HandleGetAvailablePeers(
    WeightBundleRegistry* registry,
    const ::tpu_sync::proto::GetAvailablePeersRequest& req) {
  if (registry == nullptr) {
    return absl::FailedPreconditionError(
        "WeightBundleRegistry is not enabled on this host");
  }
  ABSL_ASSIGN_OR_RETURN(
      std::vector<std::string> peers,
      registry->GetAvailablePeers(req.uuid(), req.bundle_id()));
  ::tpu_sync::proto::GetAvailablePeersResponse resp;
  resp.mutable_peer_endpoints()->Reserve(static_cast<int>(peers.size()));
  for (std::string& peer : peers) {
    resp.add_peer_endpoints(std::move(peer));
  }
  return resp;
}

std::unique_ptr<ControlPipeServer> MakeControlServer(
    const ControlPipeConfig& config,
    std::shared_ptr<GrpcCredentialFactory> credential_factory,
    WeightBundleRegistry* bundle_registry) {
  std::unique_ptr<ControlPipeServer> server =
      (config.backend_type == ControlPipeBackendType::kGrpc &&
       credential_factory != nullptr)
          ? std::make_unique<GrpcControlPipeServer>(
                config, std::move(credential_factory))
          : CreateControlPipeServer(config);
  ControlDispatcher& dispatcher = server->dispatcher();
  dispatcher.RegisterHandler<::tpu_sync::proto::StartWeightTransferRequest,
                             ::tpu_sync::proto::StartWeightTransferResponse>(
      [](const ControlContext& /*ctx*/,
         const ::tpu_sync::proto::StartWeightTransferRequest& req) {
        return HandleStartTransfer(req);
      },
      HandlerOptions<::tpu_sync::proto::StartWeightTransferRequest>()
          .WithMaxPayloadBytes(
              std::min(kMaxStartTransferPayloadBytes, config.max_frame_bytes))
          .WithValidator(
              [](const ControlContext& /*ctx*/,
                 const ::tpu_sync::proto::StartWeightTransferRequest& req)
                  -> absl::Status {
                if (req.controller_address().size() > kMaxEndpointLength) {
                  return absl::InvalidArgumentError(absl::StrCat(
                      "StartWeightTransferRequest controller_address exceeds ",
                      kMaxEndpointLength, " bytes"));
                }
                return absl::OkStatus();
              }));
  dispatcher.RegisterHandler<::tpu_sync::proto::PublishBundlesRequest,
                             ::tpu_sync::proto::PublishBundlesResponse>(
      [bundle_registry](const ControlContext& /*ctx*/,
                        const ::tpu_sync::proto::PublishBundlesRequest& req) {
        return HandlePublishBundles(bundle_registry, req);
      },
      HandlerOptions<::tpu_sync::proto::PublishBundlesRequest>()
          .WithMaxPayloadBytes(
              std::min(kMaxPublishBundlesPayloadBytes, config.max_frame_bytes))
          .WithValidator([](const ControlContext& /*ctx*/,
                            const ::tpu_sync::proto::PublishBundlesRequest& req)
                             -> absl::Status {
            if (req.bundle_ids_size() > kMaxBundleIdsPerPublish) {
              return absl::InvalidArgumentError(absl::StrCat(
                  "PublishBundlesRequest bundle_ids count exceeds ",
                  kMaxBundleIdsPerPublish));
            }
            if (req.peer_endpoint().size() > kMaxEndpointLength) {
              return absl::InvalidArgumentError(
                  absl::StrCat("PublishBundlesRequest peer_endpoint exceeds ",
                               kMaxEndpointLength, " bytes"));
            }
            return absl::OkStatus();
          }));
  dispatcher.RegisterHandler<::tpu_sync::proto::GetAvailablePeersRequest,
                             ::tpu_sync::proto::GetAvailablePeersResponse>(
      [bundle_registry](
          const ControlContext& /*ctx*/,
          const ::tpu_sync::proto::GetAvailablePeersRequest& req) {
        return HandleGetAvailablePeers(bundle_registry, req);
      },
      HandlerOptions<::tpu_sync::proto::GetAvailablePeersRequest>()
          .WithMaxPayloadBytes(std::min(kMaxGetAvailablePeersPayloadBytes,
                                        config.max_frame_bytes)));
  return server;
}

}  // namespace

absl::StatusOr<std::unique_ptr<WeightTransferEngine>>
WeightTransferEngine::Create(HostBufferProvider host_buffer_provider) {
  return Create(std::move(host_buffer_provider), Options{});
}

absl::StatusOr<std::unique_ptr<WeightTransferEngine>>
WeightTransferEngine::Create(HostBufferProvider host_buffer_provider,
                             Options options) {
  if (!host_buffer_provider) {
    return absl::InvalidArgumentError(
        "WeightTransferEngine host_buffer_provider must not be null");
  }
  if (options.data_port < 0 || options.data_port > kMaxPort) {
    return absl::InvalidArgumentError(
        absl::StrCat("WeightTransferEngine data_port must be in [0, ", kMaxPort,
                     "], got ", options.data_port));
  }
  if (options.control_port < 0 || options.control_port > kMaxPort) {
    return absl::InvalidArgumentError(
        absl::StrCat("WeightTransferEngine control_port must be in [0, ",
                     kMaxPort, "], got ", options.control_port));
  }
  return std::unique_ptr<WeightTransferEngine>(new WeightTransferEngine(
      std::move(host_buffer_provider), std::move(options)));
}

WeightTransferEngine::WeightTransferEngine(
    HostBufferProvider host_buffer_provider, Options options)
    : options_(std::move(options)),
      host_buffer_provider_(std::move(host_buffer_provider)),
      transport_client_(std::make_unique<GrpcTransportClient>(
          options_.client_config, options_.credential_factory)),
      transport_delegate_(
          std::make_unique<WeightGrpcTransportDelegate>(host_buffer_provider_)),
      transport_server_(std::make_unique<GrpcTransportServer>(
          transport_delegate_.get(), options_.server_config,
          options_.credential_factory)),
      bundle_registry_(options_.enable_bundle_registry
                           ? std::make_unique<WeightBundleRegistry>()
                           : nullptr),
      plan_cache_(std::make_unique<TransferPlanCache>()),
      session_manager_(std::make_unique<WeightTransferSessionManager>(
          transport_client_.get(), transport_delegate_.get(),
          host_buffer_provider_)),
      controller_client_(options_.controller_client),
      control_server_(
          options_.enable_control_server
              ? MakeControlServer(
                    ResolveControlPipeConfig(options_.control_pipe_config),
                    options_.credential_factory, bundle_registry_.get())
              : nullptr) {}

WeightTransferEngine::~WeightTransferEngine() { Shutdown(); }

absl::StatusOr<WeightTransferEngine::BoundPorts> WeightTransferEngine::Start() {
  absl::MutexLock lock(mu_);
  if (state_ == State::kStopped) {
    return absl::FailedPreconditionError(
        "WeightTransferEngine has been shut down");
  }
  if (state_ == State::kStarted) {
    return absl::FailedPreconditionError(
        "WeightTransferEngine is already started");
  }
  ABSL_ASSIGN_OR_RETURN(const int bound_data_port,
                        transport_server_->Start(options_.data_port));
  int bound_control_port = 0;
  if (control_server_ != nullptr) {
    absl::StatusOr<int> control_port =
        control_server_->Start(options_.control_port);
    if (!control_port.ok()) {
      transport_server_->Stop();
      return control_port.status();
    }
    bound_control_port = *control_port;
  }
  state_ = State::kStarted;
  return BoundPorts{.data_port = bound_data_port,
                    .control_port = bound_control_port};
}

void WeightTransferEngine::Shutdown() {
  std::unique_ptr<ControlPipeServer> control_server;
  std::unique_ptr<WeightTransferSessionManager> session_manager;
  std::unique_ptr<TransferPlanCache> plan_cache;
  std::shared_ptr<WeightTransferControllerClient> controller_client;
  std::unique_ptr<WeightBundleRegistry> bundle_registry;
  std::unique_ptr<GrpcTransportServer> transport_server;
  std::unique_ptr<WeightGrpcTransportDelegate> transport_delegate;
  std::unique_ptr<GrpcTransportClient> transport_client;
  {
    absl::MutexLock lock(mu_);
    if (state_ == State::kStopped) {
      return;
    }
    state_ = State::kStopped;
    control_server = std::move(control_server_);
    session_manager = std::move(session_manager_);
    plan_cache = std::move(plan_cache_);
    controller_client = std::move(controller_client_);
    bundle_registry = std::move(bundle_registry_);
    transport_server = std::move(transport_server_);
    transport_delegate = std::move(transport_delegate_);
    transport_client = std::move(transport_client_);
  }

  // 1. Stop control-plane ingress and drain in-flight RPC handlers while all
  //    engine components remain alive.
  if (control_server != nullptr) {
    control_server->Stop();
    control_server.reset();
  }
  // 2. Cancel and drain active sessions while data transport and controller
  //    client remain alive.
  session_manager.reset();
  // 3. Stop inbound data transport ingress and await active RPCs before
  //    destroying the delegate.
  if (transport_server != nullptr) {
    transport_server->Stop();
  }
  // 4. Clear registry and destroy remaining components in reverse order.
  if (bundle_registry != nullptr) {
    bundle_registry->Clear();
  }
  plan_cache.reset();
  controller_client.reset();
  bundle_registry.reset();
  transport_server.reset();
  transport_delegate.reset();
  transport_client.reset();
}

}  // namespace tpu_raiden::weight_sync

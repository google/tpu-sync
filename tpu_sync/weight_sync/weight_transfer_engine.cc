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
#include <atomic>
#include <cctype>
#include <chrono>  // NOLINT(build/c++11)
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/base/thread_annotations.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xla/tsl/concurrency/future.h"
#include "tpu_sync/common/cancel_scope.h"
#include "tpu_sync/common/control_pipe/control_dispatcher.h"
#include "tpu_sync/common/control_pipe/control_pipe.h"
#include "tpu_sync/common/control_pipe/control_pipe_client.h"
#include "tpu_sync/common/control_pipe/control_pipe_server.h"
#include "tpu_sync/common/control_pipe/control_pipe_types.h"
#include "tpu_sync/platform/grpc_credential_factory.h"
#include "tpu_sync/proto/transfer_plan.pb.h"
#include "tpu_sync/proto/weight_transfer_service.pb.h"
#include "tpu_sync/rpc/raiden_service.pb.h"
#include "tpu_sync/transport/transfer_session.h"
#include "tpu_sync/weight_sync/host_staging_store.h"
#include "tpu_sync/weight_sync/lib/grpc_transport_client.h"
#include "tpu_sync/weight_sync/lib/grpc_transport_service.h"
#include "tpu_sync/weight_sync/transfer_plan_cache.h"
#include "tpu_sync/weight_sync/weight_bundle_registry.h"
#include "tpu_sync/weight_sync/weight_grpc_transport_delegate.h"
#include "tpu_sync/weight_sync/weight_transfer_rpc_traits.h"
#include "tpu_sync/weight_sync/weight_transfer_session_manager.h"
#include "tpu_sync/weight_sync/weight_transfer_spec.h"

namespace tpu_raiden::weight_sync {
namespace {

constexpr int kMaxPort = 65535;
constexpr size_t kMaxControlPayloadBytes = 100 * 1024 * 1024;
constexpr int kMaxBundleIdsPerRequest = 65536;
constexpr size_t kMaxEndpointLength = 1024;
// Hard upper bound on a single WaitWeightTransfer wait duration even when no
// finite request timeout or ControlPipe deadline is present.
constexpr absl::Duration kMaxWaitDuration = absl::Minutes(10);
// Hard upper bound on the PublishBundles seeding phase in StartTransfer().
constexpr absl::Duration kMaxPublishDuration = absl::Minutes(2);

std::string FormatEndpoint(absl::string_view host, int port) {
  if (absl::StrContains(host, ':') && host.front() != '[') {
    return absl::StrCat("[", host, "]:", port);
  }
  return absl::StrCat(host, ":", port);
}

absl::Status ValidateDataHost(absl::string_view data_host) {
  if (data_host.empty()) {
    return absl::InvalidArgumentError(
        "WeightTransferEngine data_host must not be empty");
  }
  if (data_host.size() > kMaxEndpointLength) {
    return absl::InvalidArgumentError(
        absl::StrCat("WeightTransferEngine data_host exceeds ",
                     kMaxEndpointLength, " bytes"));
  }
  for (unsigned char c : data_host) {
    if (std::isspace(c)) {
      return absl::InvalidArgumentError(
          "WeightTransferEngine data_host must not contain whitespace");
    }
  }
  return absl::OkStatus();
}

absl::Status ValidateHostPortEndpoint(absl::string_view endpoint,
                                      absl::string_view field_name) {
  if (endpoint.empty() || endpoint.size() > kMaxEndpointLength) {
    return absl::InvalidArgumentError(absl::StrCat(
        field_name, " must be non-empty and at most ", kMaxEndpointLength,
        " bytes"));
  }
  for (unsigned char c : endpoint) {
    if (c <= 0x20 || c >= 0x7f || c == '/') {
      return absl::InvalidArgumentError(absl::StrCat(
          field_name,
          " must be a host:port endpoint without URI schemes, whitespace, or "
          "control characters"));
    }
  }
  absl::string_view port_str;
  if (endpoint.front() == '[') {
    const size_t close_bracket = endpoint.find("]:");
    if (close_bracket == absl::string_view::npos || close_bracket == 1) {
      return absl::InvalidArgumentError(
          absl::StrCat(field_name, " must be a valid [ipv6]:port endpoint"));
    }
    const absl::string_view host = endpoint.substr(1, close_bracket - 1);
    if (absl::StrContains(host, '[') || absl::StrContains(host, ']')) {
      return absl::InvalidArgumentError(absl::StrCat(
          field_name, " contains unbalanced brackets in IPv6 host"));
    }
    port_str = endpoint.substr(close_bracket + 2);
  } else {
    const size_t colon = endpoint.find(':');
    if (colon == absl::string_view::npos || colon == 0 ||
        endpoint.find(':', colon + 1) != absl::string_view::npos) {
      return absl::InvalidArgumentError(
          absl::StrCat(field_name, " must be a valid host:port endpoint"));
    }
    port_str = endpoint.substr(colon + 1);
  }
  if (port_str.empty() ||
      !std::all_of(port_str.begin(), port_str.end(),
                   [](unsigned char c) { return std::isdigit(c) != 0; })) {
    return absl::InvalidArgumentError(absl::StrCat(
        field_name, " must have a numeric port in [1, ", kMaxPort, "]"));
  }
  int port = 0;
  if (!absl::SimpleAtoi(port_str, &port) || port <= 0 || port > kMaxPort) {
    return absl::InvalidArgumentError(
        absl::StrCat(field_name, " port must be in [1, ", kMaxPort, "]"));
  }
  return absl::OkStatus();
}

std::chrono::steady_clock::time_point ComputePublishDeadline(
    std::chrono::steady_clock::time_point session_deadline,
    absl::Time rpc_deadline) {
  const auto now = std::chrono::steady_clock::now();
  auto effective = now + absl::ToChronoMilliseconds(kMaxPublishDuration);
  if (session_deadline < effective) {
    effective = session_deadline;
  }
  if (rpc_deadline != absl::InfiniteFuture()) {
    const absl::Duration rpc_remaining = rpc_deadline - absl::Now();
    if (rpc_remaining <= absl::ZeroDuration()) {
      return now;
    }
    if (rpc_remaining < kMaxPublishDuration) {
      const auto rpc_tp = now + absl::ToChronoNanoseconds(rpc_remaining);
      if (rpc_tp < effective) {
        effective = rpc_tp;
      }
    }
  }
  return effective;
}

using BundlesByController = std::map<std::string, std::vector<uint64_t>>;

template <typename MapT>
absl::StatusOr<BundlesByController> GroupBundlesByController(
    absl::Span<const WeightTransferSpec> specs, const MapT& bundle_controllers,
    absl::string_view mode_name) {
  BundlesByController grouped;
  for (const WeightTransferSpec& spec : specs) {
    auto it = bundle_controllers.find(spec.bundle_id);
    if (it == bundle_controllers.end() || it->second.empty()) {
      return absl::InvalidArgumentError(absl::StrCat(
          mode_name,
          " has no bundle_controllers entry for bundle_id=", spec.bundle_id));
    }
    grouped[it->second].push_back(spec.bundle_id);
  }
  return grouped;
}

std::string FormatBundlesByController(const BundlesByController& grouped) {
  return absl::StrJoin(grouped, ", ", [](std::string* out, const auto& entry) {
    absl::StrAppend(out, entry.first, "=[", absl::StrJoin(entry.second, ", "),
                    "]");
  });
}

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

absl::StatusOr<WeightTransferSessionType> ToSessionType(
    const ::tpu_sync::proto::StartWeightTransferRequest& req) {
  switch (req.transfer_config_case()) {
    case ::tpu_sync::proto::StartWeightTransferRequest::kPushSend:
      return WeightTransferSessionType::kPushSend;
    case ::tpu_sync::proto::StartWeightTransferRequest::kPullSend:
      return WeightTransferSessionType::kPullSend;
    case ::tpu_sync::proto::StartWeightTransferRequest::kPushReceive:
      return WeightTransferSessionType::kPushReceive;
    case ::tpu_sync::proto::StartWeightTransferRequest::kPullReceive:
      return WeightTransferSessionType::kPullReceive;
    case ::tpu_sync::proto::StartWeightTransferRequest::TRANSFER_CONFIG_NOT_SET:
      return absl::InvalidArgumentError(
          "StartWeightTransferRequest transfer_config must be set");
  }
  return absl::InvalidArgumentError(absl::StrCat(
      "StartWeightTransferRequest transfer_config is invalid: ",
      static_cast<int>(req.transfer_config_case())));
}

absl::string_view TransferConfigLabel(
    const ::tpu_sync::proto::StartWeightTransferRequest& req) {
  switch (req.transfer_config_case()) {
    case ::tpu_sync::proto::StartWeightTransferRequest::kPushSend:
      return "push_send";
    case ::tpu_sync::proto::StartWeightTransferRequest::kPullSend:
      return "pull_send";
    case ::tpu_sync::proto::StartWeightTransferRequest::kPushReceive:
      return "push_receive";
    case ::tpu_sync::proto::StartWeightTransferRequest::kPullReceive:
      return "pull_receive";
    case ::tpu_sync::proto::StartWeightTransferRequest::TRANSFER_CONFIG_NOT_SET:
      return "UNSET";
  }
  return "UNKNOWN";
}

bool IsReceiveSessionType(WeightTransferSessionType type) {
  return type == WeightTransferSessionType::kPushReceive ||
         type == WeightTransferSessionType::kPullReceive;
}

absl::Status ValidateStartRequest(
    const ::tpu_sync::proto::StartWeightTransferRequest& req) {
  if (req.uuid() == 0 ||
      req.uuid() > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
    return absl::InvalidArgumentError(absl::StrCat(
        "StartWeightTransferRequest uuid must be in [1, ",
        std::numeric_limits<int64_t>::max(), "], got ", req.uuid()));
  }
  if (req.transfer_config_case() ==
      ::tpu_sync::proto::StartWeightTransferRequest::TRANSFER_CONFIG_NOT_SET) {
    return absl::InvalidArgumentError(absl::StrCat(
        "StartWeightTransferRequest transfer_config must be set for uuid=",
        req.uuid()));
  }
  if (req.timeout_ms() < 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("StartWeightTransferRequest timeout_ms must be "
                     "non-negative, got ",
                     req.timeout_ms()));
  }
  if (req.bundle_ids_size() > kMaxBundleIdsPerRequest) {
    return absl::InvalidArgumentError(
        absl::StrCat("StartWeightTransferRequest bundle_ids count exceeds ",
                     kMaxBundleIdsPerRequest));
  }
  auto validate_bundle_controllers =
      [](const auto& bundle_controllers,
         absl::string_view field_prefix) -> absl::Status {
    if (bundle_controllers.empty()) {
      return absl::InvalidArgumentError(
          absl::StrCat("StartWeightTransferRequest ", field_prefix,
                       ".bundle_controllers must be non-empty"));
    }
    if (bundle_controllers.size() > kMaxBundleIdsPerRequest) {
      return absl::InvalidArgumentError(absl::StrCat(
          "StartWeightTransferRequest ", field_prefix,
          ".bundle_controllers count exceeds ", kMaxBundleIdsPerRequest));
    }
    for (const auto& [bundle_id, endpoint] : bundle_controllers) {
      ABSL_RETURN_IF_ERROR(ValidateHostPortEndpoint(
          endpoint, absl::StrCat("StartWeightTransferRequest ", field_prefix,
                                 ".bundle_controllers[", bundle_id, "]")));
    }
    return absl::OkStatus();
  };
  if (req.has_pull_send()) {
    ABSL_RETURN_IF_ERROR(validate_bundle_controllers(
        req.pull_send().bundle_controllers(), "pull_send"));
  }
  if (req.has_pull_receive()) {
    ABSL_RETURN_IF_ERROR(validate_bundle_controllers(
        req.pull_receive().bundle_controllers(), "pull_receive"));
  }
  if (req.has_push_send()) {
    const ::tpu_sync::proto::PushSendConfig& push_send = req.push_send();
    absl::flat_hash_set<absl::string_view> seen_job_ids;
    seen_job_ids.reserve(push_send.dst_jobs_size());
    for (int j = 0; j < push_send.dst_jobs_size(); ++j) {
      const ::tpu_sync::proto::JobEntityProto& job = push_send.dst_jobs(j);
      if (job.job_id().empty() || job.job_id().size() > kMaxEndpointLength) {
        return absl::InvalidArgumentError(absl::StrCat(
            "StartWeightTransferRequest push_send.dst_jobs[", j,
            "].job_id must be non-empty and at most ", kMaxEndpointLength,
            " bytes"));
      }
      if (!seen_job_ids.insert(job.job_id()).second) {
        return absl::InvalidArgumentError(absl::StrCat(
            "StartWeightTransferRequest push_send.dst_jobs contains duplicate "
            "job_id '",
            job.job_id(), "'"));
      }
      if (job.workers().empty()) {
        return absl::InvalidArgumentError(absl::StrCat(
            "StartWeightTransferRequest push_send.dst_jobs[", j,
            "].workers must not be empty"));
      }
      for (int w = 0; w < job.workers_size(); ++w) {
        const ::tpu_sync::proto::WorkerEndpoint& worker = job.workers(w);
        if (worker.control_endpoint().size() > kMaxEndpointLength) {
          return absl::InvalidArgumentError(absl::StrCat(
              "StartWeightTransferRequest push_send.dst_jobs[", j, "].workers[",
              w, "].control_endpoint exceeds ", kMaxEndpointLength, " bytes"));
        }
        if (worker.devices().empty()) {
          return absl::InvalidArgumentError(absl::StrCat(
              "StartWeightTransferRequest push_send.dst_jobs[", j, "].workers[",
              w, "].devices must not be empty"));
        }
        for (int d = 0; d < worker.devices_size(); ++d) {
          const ::tpu_sync::proto::DeviceEndpoint& device = worker.devices(d);
          if (device.device_id() < 0) {
            return absl::InvalidArgumentError(absl::StrCat(
                "StartWeightTransferRequest push_send.dst_jobs[", j,
                "].workers[", w, "].devices[", d,
                "].device_id must be non-negative, got ", device.device_id()));
          }
          if (device.data_endpoints().empty()) {
            return absl::InvalidArgumentError(absl::StrCat(
                "StartWeightTransferRequest push_send.dst_jobs[", j,
                "].workers[", w, "].devices[", d,
                "].data_endpoints must not be empty"));
          }
          for (int e = 0; e < device.data_endpoints_size(); ++e) {
            const std::string& endpoint = device.data_endpoints(e);
            if (endpoint.empty() || endpoint.size() > kMaxEndpointLength) {
              return absl::InvalidArgumentError(absl::StrCat(
                  "StartWeightTransferRequest push_send.dst_jobs[", j,
                  "].workers[", w, "].devices[", d, "].data_endpoints[", e,
                  "] must be non-empty and at most ", kMaxEndpointLength,
                  " bytes"));
            }
          }
        }
      }
    }
  }
  return absl::OkStatus();
}

absl::Status ValidateInstallWeightsRequest(
    const ::tpu_sync::proto::InstallWeightsRequest& req) {
  if (req.uuid() == 0 ||
      req.uuid() > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
    return absl::InvalidArgumentError(absl::StrCat(
        "InstallWeightsRequest uuid must be in [1, ",
        std::numeric_limits<int64_t>::max(), "], got ", req.uuid()));
  }
  if (req.timeout_ms() < 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("InstallWeightsRequest timeout_ms must be "
                     "non-negative, got ",
                     req.timeout_ms()));
  }
  return absl::OkStatus();
}

std::chrono::steady_clock::time_point ComputeDeadline(int64_t timeout_ms) {
  if (timeout_ms == 0) {
    return std::chrono::steady_clock::time_point::max();
  }
  const auto now = std::chrono::steady_clock::now();
  const int64_t max_remaining_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::steady_clock::time_point::max() - now)
          .count();
  if (timeout_ms >= max_remaining_ms) {
    return std::chrono::steady_clock::time_point::max();
  }
  return now + std::chrono::milliseconds(timeout_ms);
}

absl::StatusOr<std::vector<WeightTransferSpec>> SelectAndBindSpecs(
    const CompiledTransferPlan& plan, uint64_t uuid,
    absl::Span<const uint64_t> bundle_ids) {
  std::vector<WeightTransferSpec> selected;
  if (bundle_ids.empty()) {
    selected = plan.bundle_specs;
  } else {
    absl::flat_hash_map<uint64_t, const WeightTransferSpec*> by_bundle_id;
    by_bundle_id.reserve(plan.bundle_specs.size());
    for (const WeightTransferSpec& spec : plan.bundle_specs) {
      by_bundle_id.emplace(spec.bundle_id, &spec);
    }
    if (bundle_ids.size() > by_bundle_id.size()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "StartWeightTransferRequest bundle_ids count (", bundle_ids.size(),
          ") exceeds bundles in plan_id=", plan.plan_id, " (",
          by_bundle_id.size(), ")"));
    }
    absl::flat_hash_set<uint64_t> seen;
    seen.reserve(bundle_ids.size());
    selected.reserve(bundle_ids.size());
    for (uint64_t bundle_id : bundle_ids) {
      if (!seen.insert(bundle_id).second) {
        return absl::InvalidArgumentError(
            absl::StrCat("StartWeightTransferRequest contains duplicate "
                         "bundle_id=",
                         bundle_id));
      }
      auto it = by_bundle_id.find(bundle_id);
      if (it == by_bundle_id.end()) {
        return absl::NotFoundError(absl::StrCat(
            "Bundle ", bundle_id, " not found in plan_id=", plan.plan_id));
      }
      selected.push_back(*it->second);
    }
  }
  for (WeightTransferSpec& spec : selected) {
    spec.request.set_uuid(static_cast<int64_t>(uuid));
  }
  return selected;
}

absl::StatusOr<::tpu_sync::proto::PublishBundlesResponse> HandlePublishBundles(
    WeightBundleRegistry* absl_nonnull registry,
    const ::tpu_sync::proto::PublishBundlesRequest& req) {
  ABSL_RETURN_IF_ERROR(registry->PublishBundles(
      req.uuid(), absl::MakeConstSpan(req.bundle_ids()), req.peer_endpoint()));
  return ::tpu_sync::proto::PublishBundlesResponse{};
}

absl::StatusOr<::tpu_sync::proto::GetAvailablePeersResponse>
HandleGetAvailablePeers(
    WeightBundleRegistry* absl_nonnull registry,
    const ::tpu_sync::proto::GetAvailablePeersRequest& req) {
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

absl::StatusOr<::tpu_sync::proto::FetchTransferPlanResponse>
HandleFetchTransferPlan(
    const TransferPlanCache* absl_nonnull plan_cache,
    const ::tpu_sync::proto::FetchTransferPlanRequest& req) {
  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<const CompiledTransferPlan> plan,
                        plan_cache->Get(req.plan_id()));
  ::tpu_sync::proto::FetchTransferPlanResponse resp;
  resp.set_plan_id(plan->plan_id);
  if (plan->is_v2()) {
    *resp.mutable_host_plan() = *plan->host_plan;
  } else {
    resp.mutable_bundle_specs()->Reserve(
        static_cast<int>(plan->bundle_specs.size()));
    for (const WeightTransferSpec& spec : plan->bundle_specs) {
      ::tpu_sync::proto::WeightTransferSpecProto* spec_proto =
          resp.add_bundle_specs();
      spec_proto->set_bundle_id(spec.bundle_id);
      *spec_proto->mutable_request() = spec.request;
    }
  }
  return resp;
}

absl::StatusOr<absl_nonnull std::unique_ptr<ControlPipe>> MakeControlPipe(
    const ControlPipeConfig& config,
    std::shared_ptr<GrpcCredentialFactory> credential_factory) {
  if (config.backend_type == ControlPipeBackendType::kGrpc) {
    return CreateGrpcControlPipe(config, std::move(credential_factory));
  }
  return ControlPipe::Create(CreateControlPipeClient(config),
                             CreateControlPipeServer(config));
}

WeightTransferSessionManager::HostBufferProvider MakeHostBufferProvider(
    std::shared_ptr<HostStagingStore> host_staging) {
  return [store = std::move(host_staging)](
             uint64_t buffer_id,
             uint32_t shard_id) -> absl::StatusOr<absl::Span<uint8_t>> {
    return store->GetMutableBuffer(buffer_id, shard_id);
  };
}

}  // namespace

absl::StatusOr<ControlPipeConfig> WeightTransferEngine::ParseControlBackend(
    absl::string_view control_backend) {
  std::optional<ControlPipeBackendType> backend =
      ParseControlPipeBackendType(control_backend);
  if (!backend.has_value() || *backend != ControlPipeBackendType::kGrpc) {
    return absl::InvalidArgumentError(
        absl::StrCat("Unsupported control_backend '", control_backend,
                     "'; only 'grpc' is supported"));
  }
  ControlPipeConfig pipe_config;
  pipe_config.backend_type = *backend;
  pipe_config.allow_legacy_framing = false;
  return pipe_config;
}

absl::StatusOr<std::unique_ptr<WeightTransferEngine>>
WeightTransferEngine::Create(std::shared_ptr<HostStagingStore> host_staging) {
  return Create(std::move(host_staging), Options{});
}

absl::StatusOr<std::unique_ptr<WeightTransferEngine>>
WeightTransferEngine::Create(std::shared_ptr<HostStagingStore> host_staging,
                             Options options) {
  if (options.control_mode) {
    if (host_staging != nullptr) {
      return absl::InvalidArgumentError(
          "WeightTransferEngine control_mode requires host_staging to be null");
    }
    if (options.data_port != 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "WeightTransferEngine control_mode requires data_port == 0, got ",
          options.data_port));
    }
    if (options.install_weights_callback != nullptr) {
      return absl::InvalidArgumentError(
          "WeightTransferEngine control_mode requires install_weights_callback "
          "to be null");
    }
  } else {
    if (host_staging == nullptr) {
      return absl::InvalidArgumentError(
          "WeightTransferEngine host_staging must not be null");
    }
    if (options.data_port < 0 || options.data_port > kMaxPort) {
      return absl::InvalidArgumentError(
          absl::StrCat("WeightTransferEngine data_port must be in [0, ",
                       kMaxPort, "], got ", options.data_port));
    }
    ABSL_RETURN_IF_ERROR(ValidateDataHost(options.data_host));
  }
  if (options.control_port < 0 || options.control_port > kMaxPort) {
    return absl::InvalidArgumentError(
        absl::StrCat("WeightTransferEngine control_port must be in [0, ",
                     kMaxPort, "], got ", options.control_port));
  }
  if (options.transfer_plan_holder.size() > kMaxEndpointLength) {
    return absl::InvalidArgumentError(
        absl::StrCat("WeightTransferEngine transfer_plan_holder exceeds ",
                     kMaxEndpointLength, " bytes"));
  }
  auto bundle_registry = std::make_unique<WeightBundleRegistry>();
  ABSL_ASSIGN_OR_RETURN(
      absl_nonnull std::unique_ptr<ControlPipe> control_pipe,
      MakeControlPipe(ResolveControlPipeConfig(options.control_pipe_config),
                      options.credential_factory));
  InstallWeightsCallback initial_install_callback =
      std::move(options.install_weights_callback);
  options.install_weights_callback = nullptr;
  return std::unique_ptr<WeightTransferEngine>(new WeightTransferEngine(
      std::move(host_staging), std::move(options),
      std::move(initial_install_callback), std::move(bundle_registry),
      std::move(control_pipe)));
}

WeightTransferEngine::WeightTransferEngine(
    std::shared_ptr<HostStagingStore> host_staging, Options options,
    InstallWeightsCallback initial_install_callback,
    absl_nonnull std::unique_ptr<WeightBundleRegistry> bundle_registry,
    absl_nonnull std::unique_ptr<ControlPipe> control_pipe)
    : options_(std::move(options)),
      host_staging_(std::move(host_staging)),
      plan_cache_(control_pipe.get(), options_.transfer_plan_holder),
      install_weights_callback_(
          initial_install_callback != nullptr
              ? std::make_shared<const InstallWeightsCallback>(
                    std::move(initial_install_callback))
              : nullptr),
      control_pipe_(std::move(control_pipe)),
      bundle_registry_(std::move(bundle_registry)) {
  if (!options_.control_mode) {
    absl::MutexLock lock(mu_);
    transport_client_ = std::make_unique<GrpcTransportClient>(
        options_.client_config, options_.credential_factory);
    transport_delegate_ = std::make_unique<WeightGrpcTransportDelegate>(
        MakeHostBufferProvider(host_staging_));
    transport_server_ = std::make_unique<GrpcTransportServer>(
        transport_delegate_.get(), options_.server_config,
        options_.credential_factory);
    session_manager_ = std::make_unique<WeightTransferSessionManager>(
        transport_client_.get(), transport_delegate_.get(),
        MakeHostBufferProvider(host_staging_), control_pipe_.get());
  }
  RegisterControlHandlers();
}

WeightTransferEngine::~WeightTransferEngine() { Shutdown(); }

bool WeightTransferEngine::is_stopped() const {
  absl::MutexLock lock(mu_);
  return state_ == State::kStopped;
}

ControlPipeClient* WeightTransferEngine::control_client() const {
  absl::MutexLock lock(mu_);
  return control_pipe_ != nullptr ? control_pipe_->client() : nullptr;
}

void WeightTransferEngine::RegisterControlHandlers() {
  const ControlPipeConfig resolved_config =
      ResolveControlPipeConfig(options_.control_pipe_config);
  const size_t max_payload_bytes =
      std::min(kMaxControlPayloadBytes, resolved_config.max_frame_bytes);
  const absl::Duration default_rpc_timeout = resolved_config.default_timeout;
  absl::MutexLock lock(mu_);
  ControlDispatcher& dispatcher = control_pipe_->server()->dispatcher();
  WeightBundleRegistry* bundle_registry = bundle_registry_.get();
  const TransferPlanCache* plan_cache = &plan_cache_;

  if (!options_.control_mode) {
    dispatcher.RegisterHandler<::tpu_sync::proto::StartWeightTransferRequest>(
        [this](const ControlContext& ctx,
               const ::tpu_sync::proto::StartWeightTransferRequest& req)
            -> absl::StatusOr<::tpu_sync::proto::StartWeightTransferResponse> {
          ABSL_RETURN_IF_ERROR(StartTransfer(req, ctx.deadline));
          return ::tpu_sync::proto::StartWeightTransferResponse{};
        },
        HandlerOptions<::tpu_sync::proto::StartWeightTransferRequest>()
            .WithMaxPayloadBytes(max_payload_bytes)
            .WithValidator(
                [](const ControlContext& /*ctx*/,
                   const ::tpu_sync::proto::StartWeightTransferRequest& req) {
                  return ValidateStartRequest(req);
                }));

    dispatcher.RegisterHandler<::tpu_sync::proto::WaitWeightTransferRequest>(
        [this, default_rpc_timeout](
            const ControlContext& ctx,
            const ::tpu_sync::proto::WaitWeightTransferRequest& req)
            -> absl::StatusOr<::tpu_sync::proto::WaitWeightTransferResponse> {
          absl::Time rpc_deadline = ctx.deadline;
          if (rpc_deadline == absl::InfiniteFuture() &&
              ctx.backend_type != ControlPipeBackendType::kGrpc &&
              default_rpc_timeout > absl::ZeroDuration() &&
              default_rpc_timeout < absl::InfiniteDuration()) {
            rpc_deadline = absl::Now() + default_rpc_timeout;
          }
          ABSL_RETURN_IF_ERROR(
              WaitTransfer(req.uuid(), req.timeout_ms(), rpc_deadline));
          return ::tpu_sync::proto::WaitWeightTransferResponse{};
        },
        HandlerOptions<::tpu_sync::proto::WaitWeightTransferRequest>()
            .WithMaxPayloadBytes(max_payload_bytes)
            .WithValidator(
                [](const ControlContext& /*ctx*/,
                   const ::tpu_sync::proto::WaitWeightTransferRequest& req)
                    -> absl::Status {
                  if (req.uuid() == 0 ||
                      req.uuid() > static_cast<uint64_t>(
                                       std::numeric_limits<int64_t>::max())) {
                    return absl::InvalidArgumentError(absl::StrCat(
                        "WaitWeightTransferRequest uuid must be in [1, ",
                        std::numeric_limits<int64_t>::max(), "], got ",
                        req.uuid()));
                  }
                  if (req.timeout_ms() < 0) {
                    return absl::InvalidArgumentError(absl::StrCat(
                        "WaitWeightTransferRequest timeout_ms must be "
                        "non-negative, got ",
                        req.timeout_ms()));
                  }
                  return absl::OkStatus();
                }));

    dispatcher.RegisterHandler<::tpu_sync::proto::InstallWeightsRequest>(
        [this](const ControlContext& /*ctx*/,
               const ::tpu_sync::proto::InstallWeightsRequest& req)
            -> absl::StatusOr<::tpu_sync::proto::InstallWeightsResponse> {
          ABSL_RETURN_IF_ERROR(InstallWeights(req));
          return ::tpu_sync::proto::InstallWeightsResponse{};
        },
        HandlerOptions<::tpu_sync::proto::InstallWeightsRequest>()
            .WithMaxPayloadBytes(max_payload_bytes)
            .WithValidator(
                [](const ControlContext& /*ctx*/,
                   const ::tpu_sync::proto::InstallWeightsRequest& req) {
                  return ValidateInstallWeightsRequest(req);
                }));
  }

  dispatcher.RegisterHandler<::tpu_sync::proto::PublishBundlesRequest>(
      [bundle_registry](const ControlContext& /*ctx*/,
                        const ::tpu_sync::proto::PublishBundlesRequest& req) {
        return HandlePublishBundles(bundle_registry, req);
      },
      HandlerOptions<::tpu_sync::proto::PublishBundlesRequest>()
          .WithMaxPayloadBytes(max_payload_bytes)
          .WithValidator([](const ControlContext& /*ctx*/,
                            const ::tpu_sync::proto::PublishBundlesRequest& req)
                             -> absl::Status {
            if (req.bundle_ids_size() > kMaxBundleIdsPerRequest) {
              return absl::InvalidArgumentError(absl::StrCat(
                  "PublishBundlesRequest bundle_ids count exceeds ",
                  kMaxBundleIdsPerRequest));
            }
            if (req.peer_endpoint().size() > kMaxEndpointLength) {
              return absl::InvalidArgumentError(
                  absl::StrCat("PublishBundlesRequest peer_endpoint exceeds ",
                               kMaxEndpointLength, " bytes"));
            }
            return absl::OkStatus();
          }));

  dispatcher.RegisterHandler<::tpu_sync::proto::GetAvailablePeersRequest>(
      [bundle_registry](
          const ControlContext& /*ctx*/,
          const ::tpu_sync::proto::GetAvailablePeersRequest& req) {
        return HandleGetAvailablePeers(bundle_registry, req);
      },
      HandlerOptions<::tpu_sync::proto::GetAvailablePeersRequest>()
          .WithMaxPayloadBytes(max_payload_bytes));

  dispatcher.RegisterHandler<::tpu_sync::proto::FetchTransferPlanRequest>(
      [plan_cache](const ControlContext& /*ctx*/,
                   const ::tpu_sync::proto::FetchTransferPlanRequest& req) {
        return HandleFetchTransferPlan(plan_cache, req);
      },
      HandlerOptions<::tpu_sync::proto::FetchTransferPlanRequest>()
          .WithMaxPayloadBytes(max_payload_bytes));
}

absl::Status WeightTransferEngine::RegisterTransferPlan(
    uint64_t plan_id, std::shared_ptr<const CompiledTransferPlan> plan) {
  {
    absl::MutexLock lock(mu_);
    if (state_ == State::kStopped) {
      return absl::FailedPreconditionError(
          "WeightTransferEngine has been shut down");
    }
  }
  return plan_cache_.Put(plan_id, std::move(plan));
}

absl::Status WeightTransferEngine::RegisterHostTransferPlan(
    uint64_t plan_id, ::tpu_sync::proto::HostTransferPlan host_plan) {
  {
    absl::MutexLock lock(mu_);
    if (state_ == State::kStopped) {
      return absl::FailedPreconditionError(
          "WeightTransferEngine has been shut down");
    }
  }
  return plan_cache_.PutHostPlan(plan_id, std::move(host_plan));
}

uint64_t WeightTransferEngine::StagingState::ResetLocked(
    HostStagingStore& host_staging, std::optional<uint64_t> uuid,
    std::optional<tsl::Future<>> receive_done) {
  ++generation_;
  last_status_ = absl::OkStatus();
  receive_done_ = std::move(receive_done);
  host_staging.Reset(uuid);
  return generation_;
}

absl::Status WeightTransferEngine::StagingState::CheckCanStage() const {
  if (write_in_progress_) {
    return absl::FailedPreconditionError(
        "Another StageWeights call is already in progress");
  }
  if (install_in_progress_) {
    return absl::FailedPreconditionError(
        "Cannot stage weights while InstallWeights is in progress");
  }
  return absl::OkStatus();
}

void WeightTransferEngine::StagingState::BeginWrite(
    HostStagingStore& host_staging, uint64_t uuid) {
  write_in_progress_ = true;
  ResetLocked(host_staging, uuid);
}

void WeightTransferEngine::StagingState::EndWrite(absl::Status status) {
  last_status_ = std::move(status);
  write_in_progress_ = false;
}

absl::Status WeightTransferEngine::StagingState::CheckCanStartReceive() const {
  if (install_in_progress_) {
    return absl::FailedPreconditionError(
        "Cannot start a weight receive session while InstallWeights is in "
        "progress");
  }
  if (write_in_progress_) {
    return absl::FailedPreconditionError(
        "Cannot start a weight receive session while host staging is being "
        "written");
  }
  return absl::OkStatus();
}

absl::Status WeightTransferEngine::StagingState::CheckCanStartSend(
    const HostStagingStore& host_staging, uint64_t uuid) const {
  // Reject sending for a new epoch if staging still holds a different epoch
  // uuid (Trainers leaving uuid unset or resetting to the matching uuid
  // remain permitted).
  const std::optional<uint64_t> staged_uuid = host_staging.uuid();
  if (staged_uuid.has_value() && *staged_uuid != uuid) {
    return absl::FailedPreconditionError(absl::StrCat(
        "Cannot start a weight send session for uuid=", uuid,
        " while host staging holds uuid=", *staged_uuid));
  }
  if (staged_uuid.has_value() && !last_status_.ok()) {
    return absl::FailedPreconditionError(absl::StrCat(
        "Cannot start a weight send session for uuid=", uuid,
        ": host staging failed: ", last_status_.message()));
  }
  return absl::OkStatus();
}

uint64_t WeightTransferEngine::StagingState::BeginReceive(
    HostStagingStore& host_staging, uint64_t uuid,
    tsl::Future<> receive_done) {
  return ResetLocked(host_staging, uuid, std::move(receive_done));
}

void WeightTransferEngine::StagingState::CleanupFailedReceive(
    HostStagingStore& host_staging, uint64_t generation, uint64_t uuid,
    bool has_active_session, const absl::Status& err) {
  // Guard cleanup with |generation_| so we touch only this failed receive's
  // slot without clobbering a concurrent StageWeights() or newer receive. If
  // an install or send session is still active, avoid calling Reset() out from
  // under it; instead record the failure and fail pending futures under |mu_|
  // (so FailPending() cannot race a later Reset() for a newer transfer).
  if (generation_ != generation || write_in_progress_ ||
      host_staging.uuid() != uuid) {
    return;
  }
  if (!install_in_progress_ && !has_active_session) {
    ResetLocked(host_staging, std::nullopt);
  } else {
    last_status_ = err;
    host_staging.FailPending(err).IgnoreError();
  }
}

absl::Status WeightTransferEngine::StagingState::CheckCanInstall(
    const HostStagingStore& host_staging, uint64_t uuid) const {
  if (install_in_progress_) {
    return absl::FailedPreconditionError(
        "Another InstallWeights call is already in progress");
  }
  if (write_in_progress_) {
    return absl::FailedPreconditionError(
        "Cannot install weights while host staging is being written");
  }
  const std::optional<uint64_t> staged_uuid = host_staging.uuid();
  if (!staged_uuid.has_value()) {
    return absl::FailedPreconditionError(
        absl::StrCat("Cannot install weights for uuid=", uuid,
                     ": no weights are currently staged in host staging"));
  }
  if (*staged_uuid != uuid) {
    return absl::FailedPreconditionError(absl::StrCat(
        "Cannot install weights for uuid=", uuid,
        " while host staging holds uuid=", *staged_uuid));
  }
  if (!last_status_.ok()) {
    return absl::FailedPreconditionError(absl::StrCat(
        "Cannot install weights for uuid=", uuid,
        ": host staging failed: ", last_status_.message()));
  }
  if (receive_done_.has_value()) {
    if (!receive_done_->IsReady()) {
      return absl::FailedPreconditionError(absl::StrCat(
          "Cannot install weights for uuid=", uuid,
          " while a weight receive session is active"));
    }
    const absl::Status recv_status = receive_done_->Await();
    if (!recv_status.ok()) {
      return absl::FailedPreconditionError(absl::StrCat(
          "Cannot install weights for uuid=", uuid,
          ": receive session failed: ", recv_status.message()));
    }
  }
  return absl::OkStatus();
}

absl::Status WeightTransferEngine::StageWeights(uint64_t uuid) {
  return StageWeights(
      uuid, [](uint64_t stage_uuid, HostStagingStore& staging) -> absl::Status {
        return staging.StageWeights(stage_uuid);
      });
}

absl::Status WeightTransferEngine::StageWeights(uint64_t uuid,
                                                StageWeightsCallback stage_fn) {
  if (uuid == 0 ||
      uuid > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
    return absl::InvalidArgumentError(absl::StrCat(
        "StageWeights uuid must be in [1, ",
        std::numeric_limits<int64_t>::max(), "], got ", uuid));
  }
  if (!stage_fn) {
    return absl::InvalidArgumentError("StageWeights callback must not be null");
  }
  // Declare before |lock| so evicted session destructors (which may join worker
  // threads) run after releasing |mu_|.
  std::vector<std::shared_ptr<::tpu_raiden::TransferSession>> evicted_sessions;
  {
    absl::MutexLock lock(mu_);
    if (options_.control_mode) {
      return absl::FailedPreconditionError(
          "WeightTransferEngine has no host staging in control-only mode");
    }
    if (state_ == State::kStopped) {
      return absl::FailedPreconditionError(
          "WeightTransferEngine has been shut down");
    }
    ABSL_RETURN_IF_ERROR(staging_state_.CheckCanStage());
    // Expire past-deadline passive sessions (matching CreateSession) and evict
    // settled sessions before checking HasActiveSession() so a timed-out
    // session does not wedge StageWeights().
    evicted_sessions = session_manager_->ExpireAndEvictSettledSessions();
    if (session_manager_->HasActiveSession()) {
      return absl::FailedPreconditionError(
          "Cannot stage weights while a weight transfer session is active");
    }
    staging_state_.BeginWrite(*host_staging_, uuid);
  }

  absl::Status status;
  absl::Cleanup release_staging = [this, &status]() {
    absl::MutexLock lock(mu_);
    staging_state_.EndWrite(status);
  };
  evicted_sessions.clear();

  status = std::move(stage_fn)(uuid, *host_staging_);
  if (!status.ok()) {
    host_staging_->FailPending(status).IgnoreError();
  } else {
    host_staging_->MarkReady().IgnoreError();
  }
  return status;
}

absl::Status WeightTransferEngine::SetInstallWeightsCallback(
    InstallWeightsCallback callback) {
  std::shared_ptr<const InstallWeightsCallback> next;
  if (callback != nullptr) {
    next = std::make_shared<const InstallWeightsCallback>(std::move(callback));
  }
  std::shared_ptr<const InstallWeightsCallback> old;
  {
    absl::MutexLock lock(mu_);
    if (options_.control_mode) {
      return absl::FailedPreconditionError(
          "WeightTransferEngine control_mode does not support "
          "install_weights_callback");
    }
    if (state_ == State::kStopped) {
      return absl::FailedPreconditionError(
          "WeightTransferEngine has been shut down");
    }
    old = std::move(install_weights_callback_);
    install_weights_callback_ = std::move(next);
  }
  // |old| (or |next| on error) is destroyed outside |mu_|.
  return absl::OkStatus();
}

absl::Status WeightTransferEngine::StartTransfer(
    const ::tpu_sync::proto::StartWeightTransferRequest& request,
    absl::Time rpc_deadline) {
  ABSL_RETURN_IF_ERROR(ValidateStartRequest(request));
  ABSL_ASSIGN_OR_RETURN(const WeightTransferSessionType session_type,
                        ToSessionType(request));

  // Reject before invoking FetchTransferPlan if the engine is not started;
  // re-check under mu_ after GetOrCompute in case Shutdown() raced.
  {
    absl::MutexLock lock(mu_);
    if (state_ == State::kStopped) {
      return absl::FailedPreconditionError(
          "WeightTransferEngine has been shut down");
    }
    if (state_ != State::kStarted) {
      return absl::FailedPreconditionError(
          "WeightTransferEngine has not been started");
    }
  }

  ABSL_ASSIGN_OR_RETURN(
      std::shared_ptr<const CompiledTransferPlan> plan,
      plan_cache_.GetOrCompute(request.plan_id(),
                               request.timeout_ms() > 0
                                   ? absl::Milliseconds(request.timeout_ms())
                                   : absl::ZeroDuration()));

  std::vector<WeightTransferSpec> legacy_specs;
  if (plan->is_v2()) {
    const ::tpu_sync::proto::PlanRole expected_role =
        IsReceiveSessionType(session_type)
            ? ::tpu_sync::proto::PLAN_ROLE_RECV
            : ::tpu_sync::proto::PLAN_ROLE_SEND;
    if (plan->host_plan->role() != expected_role) {
      return absl::InvalidArgumentError(absl::StrCat(
          "HostTransferPlan role ",
          ::tpu_sync::proto::PlanRole_Name(plan->host_plan->role()),
          " does not match StartWeightTransferRequest transfer_config ",
          TransferConfigLabel(request), " for plan_id=", request.plan_id()));
    }
    if (session_type == WeightTransferSessionType::kPullSend ||
        session_type == WeightTransferSessionType::kPullReceive) {
      // TODO(raiden-eng): Support V2 HostTransferPlan pull-mode execution.
      return absl::UnimplementedError(
          "Pull-mode execution of V2 HostTransferPlan is not implemented yet");
    }
  } else {
    if (request.has_push_send() && !request.push_send().dst_jobs().empty()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "StartWeightTransferRequest push_send.dst_jobs is not supported for "
          "legacy bundle_specs plan_id=",
          request.plan_id()));
    }
    ABSL_ASSIGN_OR_RETURN(
        legacy_specs,
        SelectAndBindSpecs(*plan, request.uuid(),
                           absl::MakeConstSpan(request.bundle_ids())));
  }

  absl::ReleasableMutexLock lock(mu_);
  if (state_ == State::kStopped) {
    return absl::FailedPreconditionError(
        "WeightTransferEngine has been shut down");
  }
  if (state_ != State::kStarted) {
    return absl::FailedPreconditionError(
        "WeightTransferEngine has not been started");
  }

  const bool is_receive = IsReceiveSessionType(session_type);
  if (is_receive) {
    ABSL_RETURN_IF_ERROR(staging_state_.CheckCanStartReceive());
  } else {
    ABSL_RETURN_IF_ERROR(
        staging_state_.CheckCanStartSend(*host_staging_, request.uuid()));
  }

  const std::string publish_peer_endpoint =
      transport_server_ != nullptr
          ? FormatEndpoint(options_.data_host, transport_server_->local_port())
          : "";
  const std::chrono::steady_clock::time_point deadline =
      ComputeDeadline(request.timeout_ms());

  WeightTransferSessionOptions session_options;
  session_options.deadline = deadline;
  if (is_receive) {
    session_options.on_layer_received =
        [store = host_staging_](uint64_t layer_idx) {
          return store->MarkReady(layer_idx);
        };
    if (request.has_pull_receive()) {
      session_options.bundle_controllers.insert(
          request.pull_receive().bundle_controllers().begin(),
          request.pull_receive().bundle_controllers().end());
      session_options.publish_peer_endpoint = publish_peer_endpoint;
    }
  } else {
    session_options.host_buffer_owner = host_staging_;
    session_options.data_ready_future_provider =
        [store = host_staging_](size_t layer_idx) {
          return store->GetDataReadyFuture(layer_idx);
        };
    if (request.has_pull_send()) {
      session_options.bundle_controllers.insert(
          request.pull_send().bundle_controllers().begin(),
          request.pull_send().bundle_controllers().end());
      session_options.publish_peer_endpoint = publish_peer_endpoint;
      session_options.publish_deadline =
          ComputePublishDeadline(deadline, rpc_deadline);
    }
  }

  const uint64_t session_id = next_session_id_++;
  std::shared_ptr<::tpu_raiden::TransferSession> session;
  if (plan->is_v2()) {
    std::shared_ptr<const ::tpu_sync::proto::HostTransferPlan> host_plan(
        plan, &(*plan->host_plan));
    std::vector<::tpu_sync::proto::JobEntityProto> dst_jobs;
    if (request.has_push_send()) {
      dst_jobs.assign(request.push_send().dst_jobs().begin(),
                      request.push_send().dst_jobs().end());
    }
    ABSL_ASSIGN_OR_RETURN(
        session,
        session_manager_->CreateSession(
            session_id, session_type, request.uuid(), std::move(host_plan),
            absl::MakeConstSpan(request.bundle_ids()), dst_jobs,
            std::move(session_options)));
  } else {
    ABSL_ASSIGN_OR_RETURN(session, session_manager_->CreateSession(
                                       session_id, session_type, legacy_specs,
                                       std::move(session_options)));
  }

  // CreateSession permits a receive for the same uuid while sends are still
  // active; reject here (after CreateSession has expired timed-out sessions and
  // before Start() admits data) so host_staging_->Reset() never runs while
  // prior sessions are still accessing staging buffers.
  uint64_t receive_staging_generation = 0;
  if (is_receive) {
    if (session_manager_->HasActiveSession(/*exclude_session_id=*/session_id)) {
      absl::Status conflict = absl::FailedPreconditionError(
          "Cannot start a weight receive session while another weight transfer "
          "session is active");
      session_manager_->DeleteSession(session_id, conflict).IgnoreError();
      return conflict;
    }
    receive_staging_generation = staging_state_.BeginReceive(
        *host_staging_, request.uuid(), session->GetDoneFuture());
  }

  std::function<void(::tpu_raiden::TransferSession&)> before_session_start;
  if (before_session_start_for_test_) {
    before_session_start = before_session_start_for_test_;
  }

  // Release |mu_| before session->Start() because PullSendSession::Start()
  // issues synchronous PublishBundles RPCs over |control_pipe_|.
  lock.Release();

  auto cleanup_failed_session = [&](const absl::Status& err) {
    // Finish and drain the session outside |mu_| with a shutdown_scope_ wakeup
    // so an in-flight PullChunksReactor cannot circularly deadlock Shutdown()
    // Step 2 (control_pipe->server()->Stop()) waiting for Step 5
    // (transport_server->Stop()).
    session->Finish(err);
    tsl::Future<> done_future = session->GetDoneFuture();
    if (!done_future.IsReady() && !shutdown_scope_.cancelled()) {
      struct DrainState {
        absl::Mutex mu;
        bool done ABSL_GUARDED_BY(mu) = false;

        void Notify() {
          absl::MutexLock lock(mu);
          done = true;
        }

        bool IsDone() const ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu) { return done; }
      };
      auto drain_state = std::make_shared<DrainState>();
      absl::StatusOr<CancelScope::Registration> drain_cancel =
          shutdown_scope_.OnCancel([drain_state]() { drain_state->Notify(); });
      if (drain_cancel.ok()) {
        done_future.OnReady(
            [drain_state](const absl::Status&) { drain_state->Notify(); });
        absl::MutexLock lock(drain_state->mu);
        drain_state->mu.Await(
            absl::Condition(drain_state.get(), &DrainState::IsDone));
      }
      // |drain_cancel| is destroyed after |drain_state->mu| is released so
      // ~Registration() cannot deadlock with Shutdown() invoking the callback.
    }
    if (shutdown_scope_.cancelled()) {
      return;
    }
    absl::MutexLock cleanup_lock(mu_);
    if (session_manager_ == nullptr) {
      return;
    }
    // Delete before inspecting staging because GetSession() rejects already
    // settled sessions.
    session_manager_->DeleteSession(session_id, err).IgnoreError();
    if (is_receive) {
      staging_state_.CleanupFailedReceive(
          *host_staging_, receive_staging_generation, request.uuid(),
          session_manager_->HasActiveSession(), err);
    }
  };

  absl::Status start_status;
  {
    // Cancel |session| immediately if Shutdown() runs while Start() is issuing
    // PublishBundles RPCs so this RPC handler unwinds before
    // control_pipe->server()->Stop() waits for in-flight handlers.
    absl::StatusOr<CancelScope::Registration> cancel_reg =
        shutdown_scope_.OnCancel([session]() {
          session->Finish(
              absl::CancelledError("WeightTransferEngine shut down"));
        });
    if (!cancel_reg.ok()) {
      start_status = absl::CancelledError("WeightTransferEngine shut down");
    } else {
      if (before_session_start) {
        before_session_start(*session);
      }
      start_status = session->Start();
    }
  }
  if (!start_status.ok()) {
    cleanup_failed_session(start_status);
    return start_status;
  }

  if (request.has_pull_receive() && !plan->is_v2()) {
    if (absl::StatusOr<BundlesByController> grouped = GroupBundlesByController(
            legacy_specs, request.pull_receive().bundle_controllers(),
            "PullReceive");
        grouped.ok()) {
      LOG(INFO) << "WeightTransferEngine::StartTransfer (pull_receive, uuid="
                << request.uuid() << ", plan_id=" << request.plan_id()
                << ", peer=" << publish_peer_endpoint
                << "): " << grouped->size() << " bundle controller(s): "
                << FormatBundlesByController(*grouped);
    }
  }

  return absl::OkStatus();
}

tsl::Future<> WeightTransferEngine::GetTransferDoneFuture(uint64_t uuid) const {
  absl::MutexLock lock(mu_);
  if (state_ == State::kStopped) {
    return tsl::Future<>(
        absl::CancelledError("WeightTransferEngine shut down"));
  }
  if (session_manager_ == nullptr) {
    return tsl::Future<>(absl::FailedPreconditionError(
        "WeightTransferEngine has no data plane in control-only mode"));
  }
  return session_manager_->GetTransferDoneFuture(uuid);
}

absl::Status WeightTransferEngine::WaitTransfer(uint64_t uuid,
                                                int64_t timeout_ms,
                                                absl::Time rpc_deadline) {
  if (uuid == 0 ||
      uuid > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
    return absl::InvalidArgumentError(
        absl::StrCat("WaitWeightTransferRequest uuid must be in [1, ",
                     std::numeric_limits<int64_t>::max(), "], got ", uuid));
  }
  if (timeout_ms < 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "WaitWeightTransferRequest timeout_ms must be non-negative, got ",
        timeout_ms));
  }
  tsl::Future<> done_future = GetTransferDoneFuture(uuid);
  if (done_future.IsReady()) {
    return done_future.Await();
  }

  size_t current_waiters = active_waiters_.load(std::memory_order_relaxed);
  while (true) {
    if (current_waiters >= max_concurrent_waiters_) {
      return absl::ResourceExhaustedError(absl::StrCat(
          "Too many concurrent WaitWeightTransfer requests (limit=",
          max_concurrent_waiters_, ")"));
    }
    if (active_waiters_.compare_exchange_weak(
            current_waiters, current_waiters + 1, std::memory_order_acq_rel,
            std::memory_order_relaxed)) {
      break;
    }
  }
  struct WaiterGuard {
    std::atomic<size_t>* active_waiters;
    ~WaiterGuard() { active_waiters->fetch_sub(1, std::memory_order_acq_rel); }
  } waiter_guard{&active_waiters_};

  struct WaitState {
    absl::Mutex mu;
    bool done ABSL_GUARDED_BY(mu) = false;
    absl::Status status ABSL_GUARDED_BY(mu);

    void Complete(absl::Status s) {
      absl::MutexLock lock(mu);
      if (!done) {
        status = std::move(s);
        done = true;
      }
    }

    bool IsDone() const ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu) { return done; }
  };
  auto state = std::make_shared<WaitState>();

  absl::StatusOr<CancelScope::Registration> cancel_reg =
      shutdown_scope_.OnCancel([state]() {
        state->Complete(absl::CancelledError("WeightTransferEngine shut down"));
      });
  if (!cancel_reg.ok()) {
    if (done_future.IsReady()) {
      return done_future.Await();
    }
    return absl::CancelledError("WeightTransferEngine shut down");
  }

  done_future.OnReady(
      [state](const absl::Status& status) { state->Complete(status); });

  absl::Status result;
  bool completed = false;
  enum class TimeoutSource { kRequestTimeout, kRpcDeadline, kMaxDuration };
  TimeoutSource timeout_source = TimeoutSource::kMaxDuration;
  {
    absl::MutexLock lock(state->mu);
    const absl::Condition cond(state.get(), &WaitState::IsDone);
    const absl::Time now = absl::Now();
    const absl::Time max_deadline = now + kMaxWaitDuration;
    absl::Time effective_deadline = max_deadline;
    if (rpc_deadline <= effective_deadline) {
      effective_deadline = rpc_deadline;
      timeout_source = TimeoutSource::kRpcDeadline;
    }
    if (timeout_ms > 0 && absl::Milliseconds(timeout_ms) <= kMaxWaitDuration) {
      const absl::Time request_deadline = now + absl::Milliseconds(timeout_ms);
      if (request_deadline <= effective_deadline) {
        effective_deadline = request_deadline;
        timeout_source = TimeoutSource::kRequestTimeout;
      }
    }
    completed = state->mu.AwaitWithDeadline(cond, effective_deadline);
    if (completed) {
      result = state->status;
    }
  }
  // cancel_reg is destroyed after state->mu is released so ~Registration()
  // cannot deadlock with a concurrent Shutdown() running the cancel callback.
  if (!completed) {
    if (timeout_source == TimeoutSource::kRpcDeadline) {
      return absl::DeadlineExceededError(
          absl::StrCat("Timed out waiting for weight transfer uuid=", uuid,
                       " (RPC deadline exceeded)"));
    }
    if (timeout_source == TimeoutSource::kMaxDuration) {
      return absl::DeadlineExceededError(
          absl::StrCat("Timed out waiting for weight transfer uuid=", uuid,
                       " (max wait duration exceeded)"));
    }
    return absl::DeadlineExceededError(
        absl::StrCat("Timed out waiting for weight transfer uuid=", uuid,
                     " after ", timeout_ms, "ms"));
  }
  return result;
}

absl::Status WeightTransferEngine::InstallWeights(
    const ::tpu_sync::proto::InstallWeightsRequest& request) {
  ABSL_RETURN_IF_ERROR(ValidateInstallWeightsRequest(request));
  // TODO(raiden-eng): Propagate and enforce request.timeout_ms() and RPC
  // deadlines once H2D install copies support cancellation.
  return InstallWeights(request.uuid());
}

absl::Status WeightTransferEngine::InstallWeights(uint64_t uuid) {
  if (uuid == 0 ||
      uuid > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
    return absl::InvalidArgumentError(
        absl::StrCat("InstallWeights uuid must be in [1, ",
                     std::numeric_limits<int64_t>::max(), "], got ", uuid));
  }
  std::shared_ptr<const InstallWeightsCallback> callback;
  {
    absl::MutexLock lock(mu_);
    if (options_.control_mode) {
      return absl::FailedPreconditionError(
          "WeightTransferEngine has no host staging in control-only mode");
    }
    if (state_ == State::kStopped) {
      return absl::FailedPreconditionError(
          "WeightTransferEngine has been shut down");
    }
    if (state_ != State::kStarted) {
      return absl::FailedPreconditionError(
          "WeightTransferEngine has not been started");
    }
    ABSL_RETURN_IF_ERROR(staging_state_.CheckCanInstall(*host_staging_, uuid));
    callback = install_weights_callback_;
    staging_state_.BeginInstall();
  }

  absl::Cleanup release_install = [this]() {
    absl::MutexLock lock(mu_);
    staging_state_.EndInstall();
  };
  // Declared after |release_install| so snapshot is destroyed outside |mu_|
  // before EndInstall() wakes a waiting Shutdown(), including on exception.
  absl::Cleanup release_callback = [&callback]() { callback.reset(); };

  if (callback != nullptr) {
    return (*callback)(uuid, *host_staging_);
  }
  return host_staging_->InstallWeights(uuid);
}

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
  int bound_data_port = 0;
  if (transport_server_ != nullptr) {
    ABSL_ASSIGN_OR_RETURN(bound_data_port,
                          transport_server_->Start(options_.data_port));
  }
  absl::StatusOr<int> control_port =
      control_pipe_->server()->Start(options_.control_port);
  if (!control_port.ok()) {
    if (transport_server_ != nullptr) {
      transport_server_->Stop();
    }
    return control_port.status();
  }
  state_ = State::kStarted;
  return BoundPorts{.data_port = bound_data_port,
                    .control_port = *control_port};
}

void WeightTransferEngine::Shutdown() {
  std::shared_ptr<const InstallWeightsCallback> install_callback;
  std::unique_ptr<ControlPipe> control_pipe;
  std::unique_ptr<WeightTransferSessionManager> session_manager;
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
    staging_state_.ClearReceiveDone();
    install_callback = std::move(install_weights_callback_);
    control_pipe = std::move(control_pipe_);
    session_manager = std::move(session_manager_);
    bundle_registry = std::move(bundle_registry_);
    transport_server = std::move(transport_server_);
    transport_delegate = std::move(transport_delegate_);
    transport_client = std::move(transport_client_);
  }

  // 1. Cancel any blocking WaitTransfer calls before stopping control-plane
  //    ingress so control_pipe->server()->Stop() cannot deadlock waiting for
  //    in-flight WaitWeightTransfer RPC handlers to unwind.
  shutdown_scope_.Cancel();
  // 2. Stop control-plane ingress and drain in-flight RPC handlers while
  //    keeping the outbound ControlPipe client and all engine components alive.
  control_pipe->server()->Stop();
  // 3. Fail pending staging readiness futures so any active send worker or
  //    suspended pull RPC wakes immediately before session/server teardown.
  if (host_staging_ != nullptr) {
    host_staging_
        ->FailPending(absl::CancelledError("WeightTransferEngine shut down"))
        .IgnoreError();
  }
  // 4. Cancel and drain active sessions while data transport and outbound
  //    ControlPipe client remain alive.
  session_manager.reset();
  // 5. Stop inbound data transport ingress and await active RPCs before
  //    destroying the delegate.
  if (transport_server != nullptr) {
    transport_server->Stop();
  }
  // 6. Clear registry and destroy remaining components in reverse order.
  bundle_registry->Clear();
  control_pipe.reset();
  bundle_registry.reset();
  transport_server.reset();
  transport_delegate.reset();
  transport_client.reset();
  // 7. Drain any in-flight StageWeights or InstallWeights call before
  //    returning so host staging is quiescent on exit.
  {
    absl::MutexLock lock(mu_);
    auto no_staging_io = [this]() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
      return !staging_state_.is_busy();
    };
    mu_.Await(absl::Condition(&no_staging_io));
  }
  // 8. Destroy the install callback and release bound device buffer references
  //    on |host_staging_| outside |mu_| after draining in-flight I/O.
  install_callback.reset();
  if (host_staging_ != nullptr) {
    host_staging_->ReleaseDeviceBindings();
  }
}

}  // namespace tpu_raiden::weight_sync

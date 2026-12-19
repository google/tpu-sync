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

#include "tpu_sync/frameworks/jax/weight_synchronizer_ffi.h"

#include <arpa/inet.h>
#include <ifaddrs.h>
#include <netdb.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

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
#include "xla/ffi/api/ffi.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "tpu_sync/core/tpu_utils.h"
#include "tpu_sync/frameworks/jax/weight_synchronizer_ffi_internal.h"
#include "tpu_sync/telemetry/metrics_api.h"
#include "tpu_sync/telemetry/metrics_backend.h"
#include "tpu_sync/transport/block_transport_delegate.h"
#include "tpu_sync/weight_sync/delta/segment_encoder.h"
#include "tpu_sync/weight_sync/delta/segment_format.h"
#include "tpu_sync/weight_sync/weight_synchronizer_base.h"

namespace tpu_raiden {
namespace weight_sync {

std::unique_ptr<stream_executor::Stream> g_streams[kMaxShards] = {nullptr};

void ClearSharedWsMap() {
  WeightSynchronizerFfiManager::Default().Clear(/*delete_instances=*/false);
  for (size_t i = 0; i < kMaxShards; ++i) {
    g_streams[i].reset();
  }
}

namespace {

constexpr size_t kDescriptorBaseWidth = 4;
constexpr size_t kEndpointsMinWidth = 5;
constexpr size_t kEndpointsListenerWidth = 6;
constexpr size_t kEndpointsControlIpWidth = 10;

// `xla::ffi::ErrorCode` mirrors the canonical `absl::StatusCode` values.
xla::ffi::Error StatusToFfiError(const absl::Status& status) {
  return xla::ffi::Error(static_cast<xla::ffi::ErrorCode>(status.code()),
                         std::string(status.message()));
}

absl::StatusOr<absl::Span<uint8_t>> CheckedLocalHostBuffer(
    WeightSynchronizerBase& ws, size_t layer_idx, size_t local_slot,
    size_t required_bytes) {
  ABSL_ASSIGN_OR_RETURN(
      absl::Span<uint8_t> host_buf,
      ws.GetHostBufferWithLocalIndex(layer_idx, local_slot).Await());
  if (required_bytes > host_buf.size()) {
    return absl::OutOfRangeError(
        absl::StrCat("Host buffer smaller than block_bytes for layer ",
                     layer_idx, " local shard ", local_slot, ": ",
                     host_buf.size(), " < ", required_bytes));
  }
  return host_buf;
}

constexpr absl::string_view kClearRegistryHint =
    " Re-initializing with different arguments requires deleting the "
    "instances first (destroy_weight_synchronizer() in Python); a clear that "
    "keeps them also keeps their ports bound.";

// Returns FailedPrecondition for |action| ("register" or "re-initialize")
// |shard_idx| with |field| |requested| while the registry holds |registered|.
template <typename Registered, typename Requested>
absl::Status ReuseMismatchError(absl::string_view action, int32_t shard_idx,
                                absl::string_view field,
                                const Registered& registered,
                                const Requested& requested) {
  return absl::FailedPreconditionError(
      absl::StrCat("Cannot ", action, " shard_idx ", shard_idx, " with ", field,
                   " ", requested, ": the registry holds ", field, " ",
                   registered, ".", kClearRegistryHint));
}

absl::Span<const int32_t> Int32Span(const xla::ffi::AnyBuffer& buf) {
  return absl::MakeConstSpan(
      reinterpret_cast<const int32_t*>(buf.untyped_data()),
      buf.element_count());
}

bool IsVirtualInterface(absl::string_view name) {
  return name == "lo" || absl::StartsWith(name, "docker") ||
         absl::StartsWith(name, "cilium") || absl::StartsWith(name, "lxc") ||
         absl::StartsWith(name, "veth") || absl::StartsWith(name, "br-") ||
         absl::StartsWith(name, "virbr") || absl::StartsWith(name, "cni") ||
         absl::StartsWith(name, "flannel");
}

std::string ProbeDefaultRouteIp() {
  struct sockaddr_in dst4{};
  dst4.sin_family = AF_INET;
  dst4.sin_port = htons(80);
  if (inet_pton(AF_INET, "8.8.8.8", &dst4.sin_addr) == 1) {
    int fd = socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0);
    if (fd >= 0) {
      struct sockaddr_in local4{};
      socklen_t len = sizeof(local4);
      char buf[INET_ADDRSTRLEN] = {0};
      const bool ok =
          connect(fd, reinterpret_cast<const struct sockaddr*>(&dst4),
                  sizeof(dst4)) == 0 &&
          getsockname(fd, reinterpret_cast<struct sockaddr*>(&local4), &len) ==
              0 &&
          inet_ntop(AF_INET, &local4.sin_addr, buf, sizeof(buf)) != nullptr;
      close(fd);
      if (ok && buf[0] != '\0' && std::string(buf) != "0.0.0.0" &&
          !absl::StartsWith(buf, "127.")) {
        return std::string(buf);
      }
    }
  }
  struct sockaddr_in6 dst6{};
  dst6.sin6_family = AF_INET6;
  dst6.sin6_port = htons(80);
  if (inet_pton(AF_INET6, "2001:4860:4860::8888", &dst6.sin6_addr) == 1) {
    int fd = socket(AF_INET6, SOCK_DGRAM | SOCK_CLOEXEC, 0);
    if (fd >= 0) {
      struct sockaddr_in6 local6{};
      socklen_t len = sizeof(local6);
      char buf[INET6_ADDRSTRLEN] = {0};
      const bool ok =
          connect(fd, reinterpret_cast<const struct sockaddr*>(&dst6),
                  sizeof(dst6)) == 0 &&
          getsockname(fd, reinterpret_cast<struct sockaddr*>(&local6), &len) ==
              0 &&
          inet_ntop(AF_INET6, &local6.sin6_addr, buf, sizeof(buf)) != nullptr;
      close(fd);
      if (ok && buf[0] != '\0' && std::string(buf) != "::" &&
          std::string(buf) != "::1") {
        return std::string(buf);
      }
    }
  }
  return "";
}

}  // namespace

std::string ResolveControlPlaneIp(absl::Span<const HostNicAddress> host_nics,
                                  absl::string_view fallback_ip,
                                  bool use_default_route_probe) {
  if (use_default_route_probe) {
    std::string route_ip = ProbeDefaultRouteIp();
    if (!route_ip.empty()) {
      return route_ip;
    }
  }
  for (const auto& nic : host_nics) {
    if (nic.interface_name == "eth0" && !nic.ip_address.empty()) {
      return nic.ip_address;
    }
  }
  for (const auto& nic : host_nics) {
    if (nic.classification == NicClassification::kControlPlane &&
        !IsVirtualInterface(nic.interface_name) && !nic.ip_address.empty()) {
      return nic.ip_address;
    }
  }
  return std::string(fallback_ip);
}

void PackIpToInt32s(absl::string_view ip_str, int32_t* dst) {
  uint8_t ipv6[16] = {0};
  const std::string ip(ip_str);
  if (absl::StrContains(ip, ".")) {
    struct in_addr ipv4{};
    inet_pton(AF_INET, ip.c_str(), &ipv4);
    ipv6[10] = 0xff;
    ipv6[11] = 0xff;
    std::memcpy(ipv6 + 12, &ipv4.s_addr, 4);
  } else {
    inet_pton(AF_INET6, ip.c_str(), ipv6);
  }
  std::memcpy(dst, ipv6, 16);
}

absl::StatusOr<FfiShardDescriptor> FfiShardDescriptor::FromSpan(
    absl::Span<const int32_t> raw, int32_t num_shards) {
  if (raw.empty()) {
    return absl::InvalidArgumentError(
        "Shard descriptor is empty; expected [shard_idx, local_slot, "
        "submanager_idx, global_shard_idx, numa_0..numa_{num_shards-1}] with "
        "at least shard_idx.");
  }
  FfiShardDescriptor desc;
  desc.shard_idx = raw[0];
  if (raw.size() >= 2) desc.local_slot = raw[1];
  if (raw.size() >= 3) desc.submanager_idx = raw[2];
  if (raw.size() >= 4) desc.global_shard_idx = raw[3];
  if (desc.shard_idx < 0 || static_cast<size_t>(desc.shard_idx) >= kMaxShards) {
    return absl::InvalidArgumentError(absl::StrCat(
        "shard_idx out of bounds [0, ", kMaxShards, "): ", desc.shard_idx));
  }
  const std::pair<absl::string_view, int32_t> optional_fields[] = {
      {"local_slot", desc.local_slot},
      {"submanager_idx", desc.submanager_idx},
      {"global_shard_idx", desc.global_shard_idx}};
  for (const auto& [name, value] : optional_fields) {
    if (value < -1) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Shard descriptor for shard_idx ", desc.shard_idx, " has ", name, " ",
          value, "; expected -1 (absent) or a value >= 0."));
    }
  }
  if (raw.size() <= kDescriptorBaseWidth) {
    return desc;
  }
  if (num_shards <= 0 ||
      raw.size() != kDescriptorBaseWidth + static_cast<size_t>(num_shards)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Shard descriptor for shard_idx ", desc.shard_idx, " has ", raw.size(),
        " elements; expected at most ", kDescriptorBaseWidth, " or exactly ",
        kDescriptorBaseWidth, " + num_shards (num_shards=", num_shards, ")."));
  }
  desc.slot_numa_nodes.assign(raw.begin() + kDescriptorBaseWidth, raw.end());
  for (size_t slot = 0; slot < desc.slot_numa_nodes.size(); ++slot) {
    if (desc.slot_numa_nodes[slot] < -1) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Shard descriptor for shard_idx ", desc.shard_idx, " has NUMA node ",
          desc.slot_numa_nodes[slot], " for local slot ", slot,
          "; expected -1 (unknown) or a node >= 0."));
    }
  }
  return desc;
}

int32_t FfiShardDescriptor::effective_submanager_idx(int32_t num_shards) const {
  if (submanager_idx >= 0) {
    return submanager_idx;
  }
  return (num_shards > 0) ? (shard_idx / num_shards) : 0;
}

int64_t FfiShardDescriptor::effective_global_shard() const {
  return has_explicit_global() ? static_cast<int64_t>(global_shard_idx)
                               : static_cast<int64_t>(shard_idx);
}

absl::Status ShardEndpoints::PackToSpan(absl::Span<int32_t> out) const {
  if (out.size() < kEndpointsMinWidth) {
    return absl::InvalidArgumentError(
        absl::StrCat("Output buffer too small for IPv6 and port: got ",
                     out.size(), " int32s, need >= ", kEndpointsMinWidth, "."));
  }
  PackIpToInt32s(data_ip, out.data());
  out[4] = data_port;
  if (out.size() >= kEndpointsListenerWidth) {
    out[5] = listener_port;
  }
  if (out.size() >= kEndpointsControlIpWidth) {
    PackIpToInt32s(control_ip, out.data() + 6);
  }
  return absl::OkStatus();
}

WeightSynchronizerFfiManager& WeightSynchronizerFfiManager::Default() {
  static auto* manager = new WeightSynchronizerFfiManager();
  return *manager;
}

WeightSynchronizerFfiManager& WeightSynchronizerFfiManager::ZeroCopy() {
  static auto* manager = new WeightSynchronizerFfiManager();
  return *manager;
}

// Shards of one submanager share an instance: in multi-device/multi-host JAX
// topologies (`pjit`), local ranks initialize FFI targets independently, and
// sharing avoids re-binding the same socket (`Address already in use`).
absl::StatusOr<WeightSynchronizerBase*>
WeightSynchronizerFfiManager::GetOrCreateSynchronizer(
    const FfiShardDescriptor& desc, int32_t listener_port, int32_t num_layers,
    int32_t parallelism, const std::vector<size_t>& slice_byte_sizes,
    int32_t local_port, int32_t num_shards,
    absl::Span<const uint32_t> patch_capacities,
    absl::Span<const uint32_t> patch_element_sizes) {
  const int32_t shard_idx = desc.shard_idx;
  if (shard_idx < 0 || static_cast<size_t>(shard_idx) >= kMaxShards) {
    return absl::InvalidArgumentError(absl::StrCat(
        "shard_idx out of bounds [0, ", kMaxShards, "): ", shard_idx));
  }
  if (!patch_capacities.empty() &&
      (num_layers <= 0 ||
       patch_capacities.size() != static_cast<size_t>(num_layers))) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Delta encoding for shard_idx ", shard_idx,
        " needs one patch capacity per layer: got ", patch_capacities.size(),
        " capacities for num_layers=", num_layers, "."));
  }
  // All-zero capacities mean no delta encoding, like no capacities at all.
  std::vector<uint32_t> capacities;
  std::vector<uint32_t> element_sizes;
  if (std::any_of(patch_capacities.begin(), patch_capacities.end(),
                  [](uint32_t capacity) { return capacity != 0; })) {
    capacities.assign(patch_capacities.begin(), patch_capacities.end());
    if (slice_byte_sizes.size() != static_cast<size_t>(num_layers)) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Delta encoding for shard_idx ", shard_idx,
          " needs one slice byte size per layer: got ", slice_byte_sizes.size(),
          " sizes for num_layers=", num_layers, "."));
    }
    if (patch_element_sizes.size() != capacities.size()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Delta encoding for shard_idx ", shard_idx,
          " needs one element size per layer: got ", patch_element_sizes.size(),
          " element sizes for num_layers=", num_layers, "."));
    }
    element_sizes.assign(capacities.size(), 0);
    for (size_t layer = 0; layer < capacities.size(); ++layer) {
      if (capacities[layer] == 0) continue;
      const uint32_t elem_size = patch_element_sizes[layer];
      if (elem_size != 1 && elem_size != 2) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Cannot delta-encode layer ", layer, " of shard_idx ", shard_idx,
            ": element size must be 1 or 2 bytes (sub-byte and wider dtypes "
            "are unsupported), got ",
            elem_size, "."));
      }
      element_sizes[layer] = elem_size;
    }
  }
  if (num_shards <= 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("num_shards must be positive for shard_idx ", shard_idx,
                     ": ", num_shards));
  }
  if (!desc.slot_numa_nodes.empty() &&
      desc.slot_numa_nodes.size() != static_cast<size_t>(num_shards)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Shard descriptor for shard_idx ", shard_idx, " has ",
        desc.slot_numa_nodes.size(),
        " slot NUMA nodes; expected none or num_shards=", num_shards, "."));
  }
  if (desc.local_slot >= num_shards) {
    return absl::InvalidArgumentError(
        absl::StrCat("Shard descriptor for shard_idx ", shard_idx,
                     " has local_slot ", desc.local_slot,
                     "; expected a slot in [0, num_shards=", num_shards, ")."));
  }
  const size_t slot = static_cast<size_t>(
      desc.local_slot >= 0 ? desc.local_slot : shard_idx % num_shards);
  const int64_t global_shard = desc.effective_global_shard();
  const int32_t submanager_idx = desc.effective_submanager_idx(num_shards);
  const InstanceKey key{.submanager_idx = submanager_idx,
                        .listener_port = std::max(listener_port, -1),
                        .local_port = std::max(local_port, -1)};

  absl::MutexLock lock(mu_);
  auto ws_it = ws_map_.find(key);
  WeightSynchronizerBase* ws = ws_it == ws_map_.end() ? nullptr : ws_it->second;
  WeightSynchronizerBase* bound = shard_table_[shard_idx];
  if (bound != nullptr && bound != ws) {
    return absl::FailedPreconditionError(absl::StrCat(
        "Cannot re-initialize shard_idx ", shard_idx,
        ": it is bound to the instance of ", instances_.at(bound).key,
        " but this call selects ", key, ".", kClearRegistryHint));
  }
  if (ws != nullptr) {
    ABSL_RETURN_IF_ERROR(ValidateReuse(ws, desc, num_layers, num_shards,
                                       parallelism, slice_byte_sizes,
                                       capacities, element_sizes));
  } else {
    // Positive ports are offset by the submanager index, so another key can
    // derive the same port, which this instance could not bind.
    for (const auto& [other, unused_ws] : ws_map_) {
      if ((listener_port > 0 && other.listener_port > 0 &&
           listener_port + submanager_idx ==
               other.listener_port + other.submanager_idx) ||
          (local_port > 0 && other.local_port > 0 &&
           local_port + submanager_idx ==
               other.local_port + other.submanager_idx)) {
        return absl::FailedPreconditionError(absl::StrCat(
            "Cannot create an instance of ", key, " for shard_idx ", shard_idx,
            ": it derives the same listener or data port as the instance of ",
            other, "."));
      }
    }
    std::optional<int> opt_listener_port =
        (listener_port >= 0)
            ? std::make_optional(
                  listener_port > 0 ? (listener_port + submanager_idx) : 0)
            : std::nullopt;
    std::optional<int> opt_local_port =
        (local_port > 0)
            ? std::make_optional(local_port + submanager_idx)
            : (local_port == 0 ? std::make_optional(0) : std::nullopt);

    // One shard per local slot on its NUMA node. The core derives the distinct
    // NUMA nodes from this placement and binds the data NICs of each; with no
    // known node it binds only the host's first data NIC.
    std::vector<int32_t> slot_numa_nodes =
        desc.slot_numa_nodes.empty()
            ? std::vector<int32_t>(static_cast<size_t>(num_shards), -1)
            : desc.slot_numa_nodes;
    std::vector<transport::ShardInfo> shards;
    shards.reserve(static_cast<size_t>(num_shards));
    for (int32_t s = 0; s < num_shards; ++s) {
      shards.push_back(
          {.local_index = s,
           // Global shard indices are recorded via SetGlobalShardIndices below.
           .global_index = -1,
           .numa_node = slot_numa_nodes[static_cast<size_t>(s)]});
    }

    // With delta encoding, one patch layer per delta-encoded weight layer
    // follows the weight layers. Each shard of it holds one delta segment.
    std::vector<size_t> layer_byte_sizes = slice_byte_sizes;
    std::unique_ptr<FfiDeltaState> delta_state;
    if (!capacities.empty()) {
      delta_state = std::make_unique<FfiDeltaState>();
      delta_state->layer_of_weight_layer.assign(capacities.size(), -1);
      for (size_t layer = 0; layer < capacities.size(); ++layer) {
        if (capacities[layer] == 0) continue;
        const uint32_t elem_size = element_sizes[layer];
        if (slice_byte_sizes[layer] % elem_size != 0) {
          return absl::InvalidArgumentError(absl::StrCat(
              "Cannot delta-encode layer ", layer, " of shard_idx ", shard_idx,
              ": slice byte size ", slice_byte_sizes[layer],
              " is not a multiple of element size ", elem_size, "."));
        }
        absl::StatusOr<delta::SegmentLayout> layout =
            delta::SegmentLayout::Create(slice_byte_sizes[layer] / elem_size,
                                         elem_size, capacities[layer]);
        if (!layout.ok()) {
          return absl::InvalidArgumentError(absl::StrCat(
              "Cannot delta-encode layer ", layer, " of shard_idx ", shard_idx,
              ": ", layout.status().message()));
        }
        if (layout->total_words() >
            std::numeric_limits<size_t>::max() / sizeof(uint32_t)) {
          return absl::InvalidArgumentError(absl::StrCat(
              "Cannot delta-encode layer ", layer, " of shard_idx ", shard_idx,
              ": segment byte size overflows size_t (", layout->total_words(),
              " words)."));
        }
        delta_state->layer_of_weight_layer[layer] =
            static_cast<int>(delta_state->layers.size());
        delta_state->layers.push_back(
            {.weight_layer = layer,
             .patch_layer = capacities.size() + delta_state->layers.size(),
             .layout = *layout});
        layer_byte_sizes.push_back(layout->total_words() * sizeof(uint32_t));
      }
      delta_state->slots.reserve(static_cast<size_t>(num_shards));
      for (int32_t s = 0; s < num_shards; ++s) {
        delta_state->slots.push_back(std::make_unique<FfiDeltaState::Slot>());
      }
    }

    // Shared instances are intentionally never freed (see ClearSharedWsMap).
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<WeightSynchronizerBase> created,
        WeightSynchronizerBase::Create(
            delta_state != nullptr ? layer_byte_sizes.size()
                                   : static_cast<size_t>(num_layers),
            static_cast<size_t>(num_shards), layer_byte_sizes, opt_local_port,
            /*host_blocks_to_allocate=*/std::nullopt, parallelism,
            opt_listener_port, /*bind_ip=*/std::nullopt, /*layer_names=*/{},
            /*auto_h2d=*/false, /*numa_nodes=*/{}, host_nics_(),
            std::move(shards)));
    if (delta_state != nullptr) {
      created->SetPatchLayers(static_cast<size_t>(num_layers));
    }
    ws = created.release();
    ws_map_.emplace(key, ws);
    instances_.emplace(
        ws, InstanceInfo{.key = key,
                         .parallelism = parallelism,
                         .slice_byte_sizes = slice_byte_sizes,
                         .slot_numa_nodes = std::move(slot_numa_nodes),
                         .shards = {},
                         .patch_capacities = std::move(capacities),
                         .patch_element_sizes = std::move(element_sizes),
                         .delta = std::move(delta_state)});
  }
  InstanceInfo& info = instances_.at(ws);
  if (auto it = info.shards.find(shard_idx); it != info.shards.end()) {
    if (it->second.slot != slot) {
      return ReuseMismatchError("re-initialize", shard_idx, "local slot",
                                it->second.slot, slot);
    }
    if (it->second.global_shard != global_shard) {
      return ReuseMismatchError("re-initialize", shard_idx,
                                "global shard index", it->second.global_shard,
                                global_shard);
    }
    return ws;
  }
  for (const auto& [other_idx, other] : info.shards) {
    if (other.slot == slot) {
      return absl::FailedPreconditionError(absl::StrCat(
          "Cannot register shard_idx ", shard_idx, ": local slot ", slot,
          " of the instance of ", info.key, " is already taken by shard_idx ",
          other_idx, ".", kClearRegistryHint));
    }
  }
  info.shards.emplace(shard_idx, SlotAndGlobal{slot, global_shard});
  initialized_shards_.fetch_add(1, std::memory_order_release);
  std::vector<int64_t> indices(ws->num_shards(), -1);
  std::vector<int> local_indices(ws->num_shards(), -1);
  for (const auto& [s_id, s_info] : info.shards) {
    indices[s_info.slot] = s_info.global_shard;
    local_indices[s_info.slot] = static_cast<int>(s_info.slot);
  }
  ws->SetGlobalShardIndices(std::move(indices));
  ws->SetLocalShardIndices(std::move(local_indices));
  shard_table_[shard_idx] = ws;
  return ws;
}

absl::Status WeightSynchronizerFfiManager::ValidateReuse(
    WeightSynchronizerBase* ws, const FfiShardDescriptor& desc,
    int32_t num_layers, int32_t num_shards, int32_t parallelism,
    const std::vector<size_t>& slice_byte_sizes,
    absl::Span<const uint32_t> patch_capacities,
    absl::Span<const uint32_t> patch_element_sizes) const {
  const InstanceInfo& info = instances_.at(ws);
  const int32_t shard_idx = desc.shard_idx;
  const absl::string_view action =
      info.shards.contains(shard_idx) ? "re-initialize" : "register";
  // The instance's patch layers are not part of the caller's layer count.
  const size_t weight_layers =
      ws->num_layers() - (info.delta ? info.delta->layers.size() : 0);
  if (static_cast<int64_t>(weight_layers) != num_layers) {
    return ReuseMismatchError(action, shard_idx, "num_layers", weight_layers,
                              num_layers);
  }
  if (absl::MakeConstSpan(info.patch_capacities) != patch_capacities) {
    return ReuseMismatchError(action, shard_idx, "patch capacities",
                              absl::StrJoin(info.patch_capacities, ","),
                              absl::StrJoin(patch_capacities, ","));
  }
  if (absl::MakeConstSpan(info.patch_element_sizes) != patch_element_sizes) {
    return ReuseMismatchError(action, shard_idx, "patch element sizes",
                              absl::StrJoin(info.patch_element_sizes, ","),
                              absl::StrJoin(patch_element_sizes, ","));
  }
  if (static_cast<int64_t>(ws->num_shards()) != num_shards) {
    return ReuseMismatchError(action, shard_idx, "num_shards", ws->num_shards(),
                              num_shards);
  }
  if (info.parallelism != parallelism) {
    return ReuseMismatchError(action, shard_idx, "parallelism",
                              info.parallelism, parallelism);
  }
  if (info.slice_byte_sizes != slice_byte_sizes) {
    return ReuseMismatchError(action, shard_idx, "slice_byte_sizes",
                              absl::StrJoin(info.slice_byte_sizes, ","),
                              absl::StrJoin(slice_byte_sizes, ","));
  }
  if (!desc.slot_numa_nodes.empty() &&
      desc.slot_numa_nodes != info.slot_numa_nodes) {
    return ReuseMismatchError(action, shard_idx, "slot NUMA nodes",
                              absl::StrJoin(info.slot_numa_nodes, ","),
                              absl::StrJoin(desc.slot_numa_nodes, ","));
  }
  return absl::OkStatus();
}

WeightSynchronizerBase* WeightSynchronizerFfiManager::GetSynchronizerForShard(
    int32_t shard_idx) const {
  if (shard_idx < 0 || static_cast<size_t>(shard_idx) >= kMaxShards) {
    return nullptr;
  }
  absl::MutexLock lock(mu_);
  return shard_table_[shard_idx];
}

FfiDeltaState* WeightSynchronizerFfiManager::GetDeltaState(
    int32_t shard_idx) const {
  if (shard_idx < 0 || static_cast<size_t>(shard_idx) >= kMaxShards) {
    return nullptr;
  }
  absl::MutexLock lock(mu_);
  WeightSynchronizerBase* ws = shard_table_[shard_idx];
  if (ws == nullptr) return nullptr;
  auto it = instances_.find(ws);
  return it == instances_.end() ? nullptr : it->second.delta.get();
}

bool WeightSynchronizerFfiManager::HasActiveListener() const {
  absl::MutexLock lock(mu_);
  for (const WeightSynchronizerBase* ws : shard_table_) {
    if (ws != nullptr && ws->is_listener_active()) {
      return true;
    }
  }
  return false;
}

size_t WeightSynchronizerFfiManager::GetLocalSlot(int32_t shard_idx) const {
  if (shard_idx < 0 || static_cast<size_t>(shard_idx) >= kMaxShards) {
    return 0;
  }
  absl::MutexLock lock(mu_);
  WeightSynchronizerBase* ws = shard_table_[shard_idx];
  if (ws == nullptr) {
    return 0;
  }
  auto it = instances_.find(ws);
  if (it != instances_.end()) {
    auto slot_it = it->second.shards.find(shard_idx);
    if (slot_it != it->second.shards.end()) {
      return slot_it->second.slot;
    }
  }
  return (ws->num_shards() > 0)
             ? (static_cast<size_t>(shard_idx) % ws->num_shards())
             : 0;
}

absl::Status WeightSynchronizerFfiManager::WriteShardEndpoints(
    int32_t shard_idx, absl::Span<int32_t> out) const {
  const WeightSynchronizerBase* ws = GetSynchronizerForShard(shard_idx);
  if (ws == nullptr) {
    return absl::FailedPreconditionError(absl::StrCat(
        "No WeightSynchronizerBase registered for shard_idx ", shard_idx, "."));
  }
  std::optional<int> port = ws->local_port();
  if (!port.has_value()) {
    return absl::InternalError("WS has no local port assigned.");
  }
  const size_t local_slot = GetLocalSlot(shard_idx);
  const std::vector<std::string> slot_ips = ws->local_ips_for_shard(local_slot);
  if (slot_ips.empty()) {
    return absl::InternalError(absl::StrCat("No local IP serves shard_idx ",
                                            shard_idx, " (local slot ",
                                            local_slot, ")."));
  }
  ShardEndpoints endpoints;
  endpoints.data_ip = slot_ips.front();
  endpoints.data_port = *port;
  endpoints.listener_port = ws->listener_port().value_or(0);
  if (out.size() >= kEndpointsControlIpWidth) {
    // Falls back to the instance's bound IP (not the slot's data IP) so that
    // every slot of one instance reports the same control-plane IP.
    endpoints.control_ip = ResolveControlPlaneIp(host_nics_(), ws->local_ip());
  }
  return endpoints.PackToSpan(out);
}

bool WeightSynchronizerFfiManager::RecordMultiH2dCompletion(size_t num_shards) {
  size_t expected_shards =
      std::max({size_t{1}, initialized_shards_.load(std::memory_order_acquire),
                num_shards});
  size_t completed =
      multi_h2d_completed_shards_.fetch_add(1, std::memory_order_acq_rel) + 1;
  return completed % expected_shards == 0;
}

void WeightSynchronizerFfiManager::Clear(bool delete_instances) {
  absl::flat_hash_set<WeightSynchronizerBase*> to_delete;
  {
    absl::MutexLock lock(mu_);
    ws_map_.clear();
    instances_.clear();
    initialized_shards_.store(0, std::memory_order_relaxed);
    multi_h2d_completed_shards_.store(0, std::memory_order_relaxed);
    for (WeightSynchronizerBase*& ws : shard_table_) {
      if (delete_instances && ws != nullptr) {
        to_delete.insert(ws);
      }
      ws = nullptr;
    }
  }
  for (WeightSynchronizerBase* ws : to_delete) {
    delete ws;
  }
}

// FFI Init custom call implementation for WeightSynchronizer (Host CPU
// Executed)
xla::ffi::Error TriggerWeightSynchronizerInitImpl(
    xla::ffi::AnyBuffer x, xla::ffi::AnyBuffer shard_idx_buf,
    xla::ffi::AnyBuffer slice_byte_sizes_buf, int32_t local_port,
    int32_t parallelism, int32_t num_layers, int32_t listener_port,
    int32_t num_shards, xla::ffi::Result<xla::ffi::AnyBuffer> out) {
  (void)x;
  if (shard_idx_buf.untyped_data() == nullptr) {
    return xla::ffi::Error(xla::ffi::ErrorCode::kInvalidArgument,
                           "shard_idx_buf null.");
  }
  absl::StatusOr<FfiShardDescriptor> desc =
      FfiShardDescriptor::FromSpan(Int32Span(shard_idx_buf), num_shards);
  if (!desc.ok()) {
    return StatusToFfiError(desc.status());
  }
  const int32_t shard_idx = desc->shard_idx;

  if (slice_byte_sizes_buf.untyped_data() == nullptr) {
    return xla::ffi::Error(xla::ffi::ErrorCode::kInvalidArgument,
                           "slice_byte_sizes_buf null.");
  }
  const int32_t* sizes_ptr =
      reinterpret_cast<const int32_t*>(slice_byte_sizes_buf.untyped_data());
  size_t num_sizes = slice_byte_sizes_buf.element_count();
  std::vector<size_t> slice_byte_sizes(num_sizes);
  for (size_t i = 0; i < num_sizes; ++i) {
    slice_byte_sizes[i] = static_cast<size_t>(sizes_ptr[i]);
  }

  const bool first_init =
      WeightSynchronizerFfiManager::Default().GetSynchronizerForShard(
          shard_idx) == nullptr;
  if (first_init) {
    VLOG(1)
        << "[TPU Worker FFI] >>> WS LAZY INITIALIZATION TRIGGERED <<< Shard: "
        << shard_idx << ", Local Slot: " << desc->local_slot
        << ", Submanager: " << desc->submanager_idx
        << ", Global Shard: " << desc->global_shard_idx;
  }

  absl::Status init_status =
      WeightSynchronizerFfiManager::Default()
          .GetOrCreateSynchronizer(*desc, listener_port, num_layers,
                                   parallelism, slice_byte_sizes, local_port,
                                   num_shards)
          .status();
  if (!init_status.ok()) {
    return StatusToFfiError(init_status);
  }

  if (first_init && g_streams[shard_idx] == nullptr) {
    // Allocate the StreamExecutor Stream once per shard, and cache E2E!
    int64_t dev_id = static_cast<int64_t>(shard_idx);
    auto platform_or =
        stream_executor::PlatformManager::PlatformWithName("TPU");
    if (!platform_or.ok()) {
      platform_or =
          stream_executor::PlatformManager::PlatformWithName("Deepsea");
    }
    if (!platform_or.ok()) {
      platform_or = stream_executor::PlatformManager::PlatformWithName("Host");
    }
    if (!platform_or.ok()) {
      LOG(WARNING) << "Failed to resolve platform, skipping stream init "
                      "for CPU test.";
    } else {
      auto platform = platform_or.value();

      auto executor_or = platform->ExecutorForDevice(dev_id);
      if (!executor_or.ok()) {
        return xla::ffi::Error(
            xla::ffi::ErrorCode::kInternal,
            "Failed to retrieve StreamExecutor for device: " +
                std::string(executor_or.status().message()));
      }
      auto executor = executor_or.value();

      auto stream_or = executor->CreateStream();
      if (!stream_or.ok()) {
        return xla::ffi::Error(xla::ffi::ErrorCode::kInternal,
                               "Failed to allocate execution Stream: " +
                                   std::string(stream_or.status().message()));
      }
      g_streams[shard_idx] = std::move(stream_or.value());
    }
  }

  absl::Status endpoints_status =
      WeightSynchronizerFfiManager::Default().WriteShardEndpoints(
          shard_idx, absl::MakeSpan(static_cast<int32_t*>(out->untyped_data()),
                                    out->element_count()));
  if (!endpoints_status.ok()) {
    return StatusToFfiError(endpoints_status);
  }

  return xla::ffi::Error::Success();
}

namespace {

constexpr size_t kMaxPendingDenseStatsGenerations = 16;

// The delta arguments of one init-and-D2H call.
struct DeltaRequest {
  // One entry per weight layer; see `GetOrCreateSynchronizer`.
  std::vector<uint32_t> patch_capacities;
  // The generation every receiver holds, if there is one.
  std::optional<uint64_t> base_generation;
  // The generation of the weights this call stages.
  uint64_t new_generation = 0;
};

// Returns the storage bit width of |dtype|, or 0 for INVALID, TOKEN, or
// unknown enum values. Avoids xla::ffi::StorageBitWidth (newer than pinned OSS
// XLA headers) and xla::ffi::ByteWidth (UB on unknown enum values).
uint32_t StorageBitWidthCompat(xla::ffi::DataType dtype) {
  switch (dtype) {
    case xla::ffi::DataType::S1:
    case xla::ffi::DataType::U1:
      return 1;
    case xla::ffi::DataType::S2:
    case xla::ffi::DataType::U2:
      return 2;
    case xla::ffi::DataType::S4:
    case xla::ffi::DataType::U4:
    case xla::ffi::DataType::F4E2M1FN:
      return 4;
    case xla::ffi::DataType::PRED:
    case xla::ffi::DataType::S8:
    case xla::ffi::DataType::U8:
    case xla::ffi::DataType::F8E5M2:
    case xla::ffi::DataType::F8E4M3:
    case xla::ffi::DataType::F8E4M3FN:
    case xla::ffi::DataType::F8E4M3B11FNUZ:
    case xla::ffi::DataType::F8E5M2FNUZ:
    case xla::ffi::DataType::F8E4M3FNUZ:
    case xla::ffi::DataType::F8E3M4:
    case xla::ffi::DataType::F8E8M0FNU:
      return 8;
    case xla::ffi::DataType::S16:
    case xla::ffi::DataType::U16:
    case xla::ffi::DataType::F16:
    case xla::ffi::DataType::BF16:
      return 16;
    case xla::ffi::DataType::S32:
    case xla::ffi::DataType::U32:
    case xla::ffi::DataType::F32:
      return 32;
    case xla::ffi::DataType::S64:
    case xla::ffi::DataType::U64:
    case xla::ffi::DataType::F64:
    case xla::ffi::DataType::C64:
      return 64;
    case xla::ffi::DataType::C128:
      return 128;
    case xla::ffi::DataType::INVALID:
    case xla::ffi::DataType::TOKEN:
      return 0;
    default: {
      // `XLA_FFI_DataType_F8E5M3FNU` (stable enum value 37, mirroring
      // `xla.PrimitiveType`) is newer than older pinned OSS XLA headers; match
      // by numeric value so 8-bit F8E5M3FNU works without breaking older OSS
      // builds.
      constexpr int kFfiDataTypeF8E5M3Fnu = 37;
      return static_cast<int>(dtype) == kFfiDataTypeF8E5M3Fnu ? 8 : 0;
    }
  }
}

// Returns the whole-byte element size of |dtype|, or 0 for sub-byte /
// unsupported / unknown types.
uint32_t DeltaElementByteSize(xla::ffi::DataType dtype) {
  const uint32_t bits = StorageBitWidthCompat(dtype);
  return (bits >= 8 && bits % 8 == 0) ? (bits / 8) : 0;
}

absl::StatusOr<size_t> CheckedBufferByteSize(const xla::ffi::AnyBuffer& buf) {
  const uint32_t bits = StorageBitWidthCompat(buf.element_type());
  if (bits == 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("Unsupported buffer element type: ",
                     static_cast<int>(buf.element_type()), "."));
  }
  size_t elements = 1;
  for (const int64_t dim : buf.dimensions()) {
    if (dim < 0) {
      return absl::InvalidArgumentError(
          absl::StrCat("Buffer has negative dimension: ", dim, "."));
    }
    const size_t udim = static_cast<size_t>(dim);
    if (udim == 0) {
      elements = 0;
    } else if (elements > std::numeric_limits<size_t>::max() / udim) {
      return absl::InvalidArgumentError("Buffer element count overflows.");
    } else {
      elements *= udim;
    }
  }
  if (elements == 0) return 0;
  if (bits % 8 == 0) {
    const size_t elem_bytes = bits / 8;
    if (elements > std::numeric_limits<size_t>::max() / elem_bytes) {
      return absl::InvalidArgumentError("Buffer byte size overflows.");
    }
    return elements * elem_bytes;
  }
  if (elements > (std::numeric_limits<size_t>::max() - 7) / bits) {
    return absl::InvalidArgumentError("Buffer bit size overflows.");
  }
  return (elements * bits + 7) / 8;
}

absl::Status ValidateDeviceBuffer(const xla::ffi::AnyBuffer& buf,
                                  size_t layer_idx, size_t required_bytes,
                                  bool exact = false) {
  if (!exact && required_bytes == 0) return absl::OkStatus();
  if (required_bytes > 0 && buf.untyped_data() == nullptr) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Device buffer for layer ", layer_idx, " has null untyped data."));
  }
  ABSL_ASSIGN_OR_RETURN(const size_t actual_bytes, CheckedBufferByteSize(buf));
  if (exact ? actual_bytes != required_bytes : actual_bytes < required_bytes) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Device buffer for layer ", layer_idx, " has ", actual_bytes,
        " bytes, ", exact ? "expected exactly " : "need at least ",
        required_bytes, "."));
  }
  return absl::OkStatus();
}

absl::Status ValidateInt32Buffer(const xla::ffi::AnyBuffer& buf,
                                 absl::string_view name) {
  if (buf.untyped_data() == nullptr) {
    return absl::InvalidArgumentError(absl::StrCat(name, " is null."));
  }
  if (buf.element_type() != xla::ffi::DataType::S32) {
    return absl::InvalidArgumentError(
        absl::StrCat(name, " must have S32 dtype, got ",
                     static_cast<int>(buf.element_type()), "."));
  }
  return absl::OkStatus();
}

// Copies |size| bytes of device memory at |src_device_ptr| to |dst_host_ptr|
// on |stream|, or with memcpy if |stream| is null. With a stream the copy may
// complete only once the stream is synchronized.
absl::Status CopyDeviceToHost(stream_executor::Stream* stream,
                              const uint8_t* src_device_ptr,
                              uint8_t* dst_host_ptr, size_t size) {
  if (size == 0) return absl::OkStatus();
  if (stream == nullptr) {
    if (dst_host_ptr != src_device_ptr) {
      std::memcpy(dst_host_ptr, src_device_ptr, size);
    }
    return absl::OkStatus();
  }
  stream_executor::DeviceAddressBase device_src(
      const_cast<uint8_t*>(src_device_ptr), size);
  return stream->Memcpy(dst_host_ptr, device_src, size);
}

// Bounds in-flight async D2H copies so large multi-thousand-layer models do not
// saturate device-to-host staging or DMA queues before BlockHostUntilDone().
constexpr size_t kDefaultMaxInFlightD2hLayers = 128;
constexpr size_t kDefaultMaxInFlightD2hBytes = 512ULL * 1024 * 1024;

size_t ReadNonNegativeSizeEnv(const char* name, size_t default_value) {
  const char* env = std::getenv(name);
  if (env == nullptr || env[0] == '\0') return default_value;
  size_t value = 0;
  if (!absl::SimpleAtoi(env, &value)) {
    LOG_FIRST_N(WARNING, 1) << "Ignoring invalid " << name << "=\"" << env
                            << "\"; using default " << default_value << ".";
    return default_value;
  }
  return value;
}

// Batches async D2H `stream->Memcpy` calls and periodically flushes via
// `stream->BlockHostUntilDone()` once either the in-flight layer count or byte
// threshold is reached (and drains any pending copies on error/destruction).
// Bounding in-flight transfers prevents multi-thousand-layer / 100+ GiB weight
// syncs from exhausting DMA queues or host-staging buffers.
class D2hStreamBatcher {
 public:
  explicit D2hStreamBatcher(stream_executor::Stream* stream)
      : stream_(stream),
        max_layers_(ReadNonNegativeSizeEnv("RAIDEN_MAX_IN_FLIGHT_D2H_LAYERS",
                                           kDefaultMaxInFlightD2hLayers)),
        max_bytes_(ReadNonNegativeSizeEnv("RAIDEN_MAX_IN_FLIGHT_D2H_BYTES",
                                          kDefaultMaxInFlightD2hBytes)) {}

  ~D2hStreamBatcher() { Abort(); }

  absl::Status Copy(const uint8_t* src_device_ptr, uint8_t* dst_host_ptr,
                    size_t size) {
    absl::Status status =
        CopyDeviceToHost(stream_, src_device_ptr, dst_host_ptr, size);
    if (!status.ok()) {
      Abort();
      return status;
    }
    if (stream_ != nullptr && size > 0) {
      ++enqueued_count_;
      enqueued_bytes_ += size;
      if ((max_layers_ > 0 && enqueued_count_ >= max_layers_) ||
          (max_bytes_ > 0 && enqueued_bytes_ >= max_bytes_)) {
        return Flush();
      }
    }
    return absl::OkStatus();
  }

  absl::Status Finish() {
    if (enqueued_count_ == 0) return absl::OkStatus();
    return Flush();
  }

  void Abort() {
    if (stream_ != nullptr && enqueued_count_ > 0) {
      stream_->BlockHostUntilDone().IgnoreError();
      enqueued_count_ = 0;
      enqueued_bytes_ = 0;
    }
  }

 private:
  absl::Status Flush() {
    absl::Status status = stream_->BlockHostUntilDone();
    enqueued_count_ = 0;
    enqueued_bytes_ = 0;
    return status;
  }

  stream_executor::Stream* stream_;
  size_t max_layers_;
  size_t max_bytes_;
  size_t enqueued_count_ = 0;
  size_t enqueued_bytes_ = 0;
};

bool IsDenseBf16StatsEnabled() {
  const char* env = std::getenv("RAIDEN_LOG_DENSE_BF16_STATS");
  return env != nullptr && absl::string_view(env) == "1";
}

bool IsHostAccessible(stream_executor::Stream* stream) {
  if (stream == nullptr) return true;
  const stream_executor::StreamExecutor* parent = stream->parent();
  return parent != nullptr && parent->GetPlatform() != nullptr &&
         absl::EqualsIgnoreCase(parent->GetPlatform()->Name(), "host");
}

// Fused 16-bit bit-exact diff and copy for opt-in BF16 dense sparsity probing.
// Uses memcpy per element to avoid strict-aliasing and alignment UB.
uint64_t CompareAndCopyBf16(const uint8_t* src, uint8_t* dst, size_t size) {
  const size_t n = size / sizeof(uint16_t);
  uint64_t changed = 0;
  for (size_t j = 0; j < n; ++j) {
    uint16_t sv;
    uint16_t dv;
    std::memcpy(&sv, src + j * sizeof(uint16_t), sizeof(uint16_t));
    std::memcpy(&dv, dst + j * sizeof(uint16_t), sizeof(uint16_t));
    changed += (sv != dv);
    std::memcpy(dst + j * sizeof(uint16_t), &sv, sizeof(uint16_t));
  }
  return changed;
}

struct DenseBf16LayerSample {
  size_t layer_idx;
  uint64_t changed;
  uint64_t total;
};

// Accumulates one local slot's non-delta BF16 diff counts into |state| and
// emits one per-host LOG(INFO) line once all local slots for |new_generation|
// have reported with a matching |base_generation| and layer layout. Passing
// `std::nullopt` for |base_generation| marks the round invalid so partial
// entries from sibling shards are suppressed and reclaimed without leaking.
void RecordDenseBf16Stats(FfiDeltaState& state, int32_t shard_idx,
                          size_t local_slot,
                          std::optional<uint64_t> base_generation,
                          uint64_t new_generation,
                          absl::Span<const DenseBf16LayerSample> samples) {
  const size_t num_slots = state.slots.size();
  if (local_slot >= num_slots) return;
  std::optional<FfiDeltaState::DenseBf16RoundStats> completed;
  {
    absl::MutexLock lock(state.dense_stats_mu);
    auto it = state.dense_stats_by_gen.find(new_generation);
    if (it == state.dense_stats_by_gen.end()) {
      while (state.dense_stats_by_gen.size() >=
             kMaxPendingDenseStatsGenerations) {
        auto oldest = std::min_element(
            state.dense_stats_by_gen.begin(), state.dense_stats_by_gen.end(),
            [](const auto& a, const auto& b) {
              return a.second.insert_seq < b.second.insert_seq;
            });
        state.dense_stats_by_gen.erase(oldest);
      }
      it = state.dense_stats_by_gen
               .emplace(new_generation, FfiDeltaState::DenseBf16RoundStats{})
               .first;
      it->second.insert_seq = state.next_dense_stats_seq++;
      it->second.reported_slots.assign(num_slots, false);
    }
    FfiDeltaState::DenseBf16RoundStats& agg = it->second;
    if (agg.reported_slots[local_slot]) return;
    agg.reported_slots[local_slot] = true;
    ++agg.slots_reported;
    agg.first_shard = std::min(agg.first_shard, shard_idx);

    if (!base_generation.has_value()) {
      agg.valid = false;
    } else if (agg.valid && !agg.has_base) {
      agg.base_generation = *base_generation;
      agg.has_base = true;
      agg.layer_indices.reserve(samples.size());
      agg.sum_changed.reserve(samples.size());
      agg.max_shard_changed.reserve(samples.size());
      agg.shard_totals.reserve(samples.size());
      for (const DenseBf16LayerSample& sample : samples) {
        agg.layer_indices.push_back(sample.layer_idx);
        agg.sum_changed.push_back(sample.changed);
        agg.max_shard_changed.push_back(sample.changed);
        agg.shard_totals.push_back(sample.total);
      }
    } else if (agg.valid) {
      if (agg.base_generation != *base_generation ||
          samples.size() != agg.layer_indices.size()) {
        agg.valid = false;
      } else {
        for (size_t j = 0; j < samples.size(); ++j) {
          if (samples[j].layer_idx != agg.layer_indices[j] ||
              samples[j].total != agg.shard_totals[j]) {
            agg.valid = false;
            break;
          }
          agg.sum_changed[j] += samples[j].changed;
          agg.max_shard_changed[j] =
              std::max(agg.max_shard_changed[j], samples[j].changed);
        }
      }
    }
    if (agg.slots_reported >= num_slots) {
      if (agg.valid && agg.has_base && !agg.layer_indices.empty()) {
        completed = std::move(agg);
      }
      state.dense_stats_by_gen.erase(it);
    }
  }
  if (!completed.has_value()) return;

  // Keep each LOG(INFO) line comfortably below absl's 15000-byte buffer limit.
  constexpr size_t kMaxLayersChunkBytes = 12000;
  uint64_t total_elements = 0;
  uint64_t changed_elements = 0;
  std::vector<std::string> layer_chunks;
  std::string current_chunk;
  for (size_t j = 0; j < completed->layer_indices.size(); ++j) {
    total_elements += completed->shard_totals[j] * completed->slots_reported;
    changed_elements += completed->sum_changed[j];
    const std::string entry = absl::StrCat(
        completed->layer_indices[j], ":", completed->sum_changed[j], ":",
        completed->max_shard_changed[j], ":", completed->shard_totals[j]);
    if (!current_chunk.empty() &&
        current_chunk.size() + 1 + entry.size() > kMaxLayersChunkBytes) {
      layer_chunks.push_back(std::move(current_chunk));
      current_chunk.clear();
    }
    if (!current_chunk.empty()) current_chunk.push_back(',');
    current_chunk.append(entry);
  }
  if (!current_chunk.empty()) {
    layer_chunks.push_back(std::move(current_chunk));
  }
  const double frac = total_elements > 0
                          ? static_cast<double>(changed_elements) /
                                static_cast<double>(total_elements)
                          : 0.0;
  char frac_buf[32];
  std::snprintf(frac_buf, sizeof(frac_buf), "%.6f", frac);
  for (size_t c = 0; c < layer_chunks.size(); ++c) {
    const std::string part =
        layer_chunks.size() > 1
            ? absl::StrCat(" part=", c + 1, "/", layer_chunks.size())
            : "";
    LOG(INFO) << "DENSE_BF16_STATS gen=" << new_generation
              << " base=" << completed->base_generation
              << " host_shards=" << completed->slots_reported
              << " first_shard=" << completed->first_shard
              << " total=" << total_elements << " changed=" << changed_elements
              << " frac=" << frac_buf << part << " layers=" << layer_chunks[c];
  }
}

// The D2H part of a delta init-and-D2H call for the shard at |local_slot| of
// |ws|: stages every layer of |jax_arrays|, writes the delta segments of the
// delta-encoded layers into the patch layers, and stores the device's delta
// status in |out|, which has at least `kDeltaRowWidth` elements.
//
// A delta-encoded layer is first copied into the slot's scratch buffer; once
// the copies are complete, one pass compares it with the staging buffer, which
// still holds the previous round, and leaves the new bytes in staging.
absl::Status DeltaD2h(WeightSynchronizerBase& ws, int32_t shard_idx,
                      size_t local_slot, FfiDeltaState& state,
                      absl::Span<const xla::ffi::AnyBuffer> jax_arrays,
                      const DeltaRequest& request, absl::Span<int32_t> out) {
  if (local_slot >= state.slots.size()) {
    return absl::InternalError(absl::StrCat("Local slot ", local_slot,
                                            " of shard_idx ", shard_idx,
                                            " has no delta state."));
  }
  const bool log_dense_bf16 = IsDenseBf16StatsEnabled();
  stream_executor::Stream* stream = g_streams[shard_idx].get();
  const bool host_accessible = IsHostAccessible(stream);
  std::optional<uint64_t> prev_dense_gen;
  std::vector<DenseBf16LayerSample> dense_samples;
  {
    FfiDeltaState::Slot& slot = *state.slots[local_slot];
    absl::MutexLock lock(slot.mu);

    // Validate all device and host buffers before clearing staged generations
    // or starting any copy, so malformed calls leave prior base state intact.
    std::vector<absl::Span<uint8_t>> weight_host_bufs;
    weight_host_bufs.reserve(jax_arrays.size());
    for (size_t i = 0; i < jax_arrays.size(); ++i) {
      const size_t size = ws.block_bytes(i);
      const int k = state.layer_of_weight_layer[i];
      ABSL_RETURN_IF_ERROR(
          ValidateDeviceBuffer(jax_arrays[i], i, size, /*exact=*/k >= 0));
      ABSL_ASSIGN_OR_RETURN(absl::Span<uint8_t> host_buf,
                            CheckedLocalHostBuffer(ws, i, local_slot, size));
      if (k >= 0 && size != state.layers[k].layout.shard_bytes()) {
        return absl::InternalError(
            absl::StrCat("Layer ", i, " holds ", size,
                         " bytes per shard but its delta layout was created "
                         "for ",
                         state.layers[k].layout.shard_bytes(), "."));
      }
      weight_host_bufs.push_back(host_buf);
    }
    std::vector<absl::Span<uint8_t>> patch_host_bufs;
    patch_host_bufs.reserve(state.layers.size());
    for (const FfiDeltaState::Layer& layer : state.layers) {
      const size_t segment_bytes =
          layer.layout.total_words() * sizeof(uint32_t);
      ABSL_ASSIGN_OR_RETURN(absl::Span<uint8_t> patch,
                            CheckedLocalHostBuffer(ws, layer.patch_layer,
                                                   local_slot, segment_bytes));
      if (reinterpret_cast<uintptr_t>(patch.data()) % alignof(uint32_t) != 0) {
        return absl::InternalError(absl::StrCat(
            "Patch host buffer for layer ", layer.patch_layer, " local slot ",
            local_slot, " is not ", alignof(uint32_t), "-byte aligned."));
      }
      patch_host_bufs.push_back(patch);
    }

    slot.scratch.resize(state.layers.size());
    // The staging buffers hold no known generation from here until the segments
    // are written, so that a call that fails midway cannot serve as a base.
    std::vector<std::optional<uint64_t>> previous_generation =
        std::move(slot.staged_generation);
    previous_generation.resize(state.layers.size());
    slot.staged_generation.assign(state.layers.size(), std::nullopt);
    prev_dense_gen = slot.dense_staged_generation;
    slot.dense_staged_generation = std::nullopt;

    const bool probe_dense_bf16 =
        log_dense_bf16 && prev_dense_gen.has_value() && host_accessible;
    if (log_dense_bf16 && prev_dense_gen.has_value() && !host_accessible) {
      LOG_FIRST_N(WARNING, 1)
          << "RAIDEN_LOG_DENSE_BF16_STATS=1 skipped on non-host stream.";
    }
    D2hStreamBatcher d2h_batcher(stream);
    for (size_t i = 0; i < jax_arrays.size(); ++i) {
      const size_t size = ws.block_bytes(i);
      uint8_t* dst_host_ptr = weight_host_bufs[i].data();
      const int k = state.layer_of_weight_layer[i];
      if (k >= 0) {
        if (slot.scratch[k] == nullptr) {
          // Left uninitialized: every byte is overwritten by the copy below.
          slot.scratch[k].reset(new uint8_t[size]);
        }
        dst_host_ptr = slot.scratch[k].get();
      } else if (probe_dense_bf16 &&
                 jax_arrays[i].element_type() == xla::ffi::DataType::BF16 &&
                 (size % sizeof(uint16_t)) == 0) {
        const uint64_t changed = CompareAndCopyBf16(
            reinterpret_cast<const uint8_t*>(jax_arrays[i].untyped_data()),
            dst_host_ptr, size);
        dense_samples.push_back({i, changed, size / sizeof(uint16_t)});
        continue;
      }
      absl::Status status = d2h_batcher.Copy(
          reinterpret_cast<const uint8_t*>(jax_arrays[i].untyped_data()),
          dst_host_ptr, size);
      if (!status.ok()) {
        return absl::InternalError(absl::StrCat("D2H Memcpy failed for layer ",
                                                i, ": ", status.message()));
      }
    }
    if (absl::Status sync_status = d2h_batcher.Finish(); !sync_status.ok()) {
      return absl::InternalError(
          absl::StrCat("Stream sync failed at the end of D2H copies: ",
                       sync_status.message()));
    }

    delta::SegmentStatus worst_status = delta::SegmentStatus::kOk;
    uint64_t changed_elements = 0;
    uint64_t max_segment_changed = 0;
    for (size_t k = 0; k < state.layers.size(); ++k) {
      const FfiDeltaState::Layer& layer = state.layers[k];
      const size_t shard_bytes = layer.layout.shard_bytes();
      delta::EncodeOptions options;
      options.new_generation = request.new_generation;
      // The staging buffer is a base only if it is known to hold the generation
      // the caller says the receivers hold.
      if (request.base_generation.has_value() &&
          previous_generation[k] == request.base_generation) {
        options.base_generation = request.base_generation;
      }
      ABSL_ASSIGN_OR_RETURN(
          const delta::EncodeResult result,
          delta::EncodeSegment(
              layer.layout, options,
              absl::MakeConstSpan(slot.scratch[k].get(), shard_bytes),
              weight_host_bufs[layer.weight_layer].first(shard_bytes),
              absl::MakeSpan(
                  reinterpret_cast<uint32_t*>(patch_host_bufs[k].data()),
                  layer.layout.total_words())));
      slot.staged_generation[k] = request.new_generation;
      // NO_BASE outranks OVERFLOW, which outranks OK; the values ascend so.
      worst_status = std::max(worst_status, result.status);
      changed_elements += result.changed_elements;
      max_segment_changed =
          std::max(max_segment_changed, result.changed_elements);
    }
    slot.dense_staged_generation = request.new_generation;

    constexpr uint64_t kInt32Max = std::numeric_limits<int32_t>::max();
    out[kDeltaRowStatus] = static_cast<int32_t>(worst_status);
    out[kDeltaRowChangedLow] =
        static_cast<int32_t>(static_cast<uint32_t>(changed_elements));
    out[kDeltaRowChangedHigh] =
        static_cast<int32_t>(static_cast<uint32_t>(changed_elements >> 32));
    out[kDeltaRowMaxSegmentChanged] =
        static_cast<int32_t>(std::min(max_segment_changed, kInt32Max));
    out[kDeltaRowSegments] = static_cast<int32_t>(state.layers.size());
    out[kDeltaRowSegments + 1] = 0;
  }
  if (log_dense_bf16 && host_accessible) {
    RecordDenseBf16Stats(state, shard_idx, local_slot, prev_dense_gen,
                         request.new_generation, dense_samples);
  }
  return absl::OkStatus();
}

// FFI execution handler for WeightSynchronizer Init and D2H (Host CPU
// Executed). |delta| is null for a call without delta encoding.
xla::ffi::Error InitAndD2h(xla::ffi::AnyBuffer shard_idx_buf,
                           xla::ffi::AnyBuffer slice_byte_sizes_buf,
                           absl::Span<const xla::ffi::AnyBuffer> jax_arrays,
                           int32_t local_port, int32_t parallelism,
                           int32_t num_layers, int32_t listener_port,
                           int32_t num_shards, const DeltaRequest* delta,
                           xla::ffi::Result<xla::ffi::AnyBuffer> out) {
  if (delta != nullptr) {
    if (num_layers <= 0 ||
        jax_arrays.size() != static_cast<size_t>(num_layers)) {
      return xla::ffi::Error(
          xla::ffi::ErrorCode::kInvalidArgument,
          absl::StrCat("Delta D2H needs every layer: got ", jax_arrays.size(),
                       " arrays for num_layers=", num_layers, "."));
    }
    if (absl::Status s = ValidateInt32Buffer(*out, "out"); !s.ok()) {
      return StatusToFfiError(s);
    }
    if (out->element_count() < kDeltaRowWidth) {
      return xla::ffi::Error(
          xla::ffi::ErrorCode::kInvalidArgument,
          absl::StrCat("Delta D2H needs an output row of at least ",
                       kDeltaRowWidth, " elements, got ", out->element_count(),
                       "."));
    }
    if (absl::Status s = ValidateInt32Buffer(shard_idx_buf, "shard_idx_buf");
        !s.ok()) {
      return StatusToFfiError(s);
    }
    if (absl::Status s =
            ValidateInt32Buffer(slice_byte_sizes_buf, "slice_byte_sizes_buf");
        !s.ok()) {
      return StatusToFfiError(s);
    }
  }
  // --- Init Part ---
  if (shard_idx_buf.untyped_data() == nullptr) {
    return xla::ffi::Error(xla::ffi::ErrorCode::kInvalidArgument,
                           "shard_idx_buf has null untyped data.");
  }
  absl::StatusOr<FfiShardDescriptor> desc =
      FfiShardDescriptor::FromSpan(Int32Span(shard_idx_buf), num_shards);
  if (!desc.ok()) {
    return StatusToFfiError(desc.status());
  }
  const int32_t shard_idx = desc->shard_idx;

  if (slice_byte_sizes_buf.untyped_data() == nullptr) {
    return xla::ffi::Error(xla::ffi::ErrorCode::kInvalidArgument,
                           "slice_byte_sizes_buf null.");
  }
  const int32_t* sizes_ptr =
      reinterpret_cast<const int32_t*>(slice_byte_sizes_buf.untyped_data());
  size_t num_sizes = slice_byte_sizes_buf.element_count();
  std::vector<size_t> slice_byte_sizes(num_sizes);
  for (size_t i = 0; i < num_sizes; ++i) {
    if (delta != nullptr && sizes_ptr[i] < 0) {
      return xla::ffi::Error(
          xla::ffi::ErrorCode::kInvalidArgument,
          absl::StrCat("slice_byte_sizes must not be negative, got ",
                       sizes_ptr[i], " at layer ", i, "."));
    }
    slice_byte_sizes[i] = static_cast<size_t>(sizes_ptr[i]);
  }

  const bool first_init =
      WeightSynchronizerFfiManager::Default().GetSynchronizerForShard(
          shard_idx) == nullptr;
  if (first_init) {
    VLOG(1)
        << "[TPU Worker FFI] >>> WS LAZY INITIALIZATION TRIGGERED <<< Shard: "
        << shard_idx << ", Local Slot: " << desc->local_slot
        << ", Submanager: " << desc->submanager_idx
        << ", Global Shard: " << desc->global_shard_idx;
  }

  std::vector<uint32_t> patch_element_sizes;
  if (delta != nullptr) {
    patch_element_sizes.reserve(jax_arrays.size());
    for (size_t i = 0; i < jax_arrays.size(); ++i) {
      const uint32_t elem_size =
          DeltaElementByteSize(jax_arrays[i].element_type());
      patch_element_sizes.push_back(elem_size);
      const bool is_delta_layer = delta->patch_capacities[i] > 0;
      if (slice_byte_sizes.size() >= jax_arrays.size() &&
          (!is_delta_layer || elem_size == 1 || elem_size == 2)) {
        if (absl::Status s =
                ValidateDeviceBuffer(jax_arrays[i], i, slice_byte_sizes[i],
                                     /*exact=*/is_delta_layer);
            !s.ok()) {
          return StatusToFfiError(s);
        }
      }
    }
  }
  absl::Status init_status =
      WeightSynchronizerFfiManager::Default()
          .GetOrCreateSynchronizer(
              *desc, listener_port, num_layers, parallelism, slice_byte_sizes,
              local_port, num_shards,
              delta != nullptr ? absl::MakeConstSpan(delta->patch_capacities)
                               : absl::Span<const uint32_t>(),
              patch_element_sizes)
          .status();
  if (!init_status.ok()) {
    return StatusToFfiError(init_status);
  }

  if (first_init && g_streams[shard_idx] == nullptr) {
    int64_t dev_id = static_cast<int64_t>(shard_idx);
    auto platform_or =
        stream_executor::PlatformManager::PlatformWithName("TPU");
    if (!platform_or.ok()) {
      platform_or =
          stream_executor::PlatformManager::PlatformWithName("Deepsea");
    }
    if (!platform_or.ok()) {
      platform_or = stream_executor::PlatformManager::PlatformWithName("Host");
    }
    if (!platform_or.ok()) {
      LOG(WARNING) << "Failed to resolve platform, skipping stream init "
                      "for CPU test.";
    } else {
      auto platform = platform_or.value();
      auto executor_or = platform->ExecutorForDevice(dev_id);
      if (!executor_or.ok()) {
        return xla::ffi::Error(
            xla::ffi::ErrorCode::kInternal,
            "Failed to retrieve StreamExecutor for device: " +
                std::string(executor_or.status().message()));
      }
      auto executor = executor_or.value();
      auto stream_or = executor->CreateStream();
      if (!stream_or.ok()) {
        return xla::ffi::Error(xla::ffi::ErrorCode::kInternal,
                               "Failed to allocate execution Stream: " +
                                   std::string(stream_or.status().message()));
      }
      g_streams[shard_idx] = std::move(stream_or.value());
    }
  }

  // --- Extract IP/Port Part ---
  absl::Status endpoints_status =
      WeightSynchronizerFfiManager::Default().WriteShardEndpoints(
          shard_idx, absl::MakeSpan(static_cast<int32_t*>(out->untyped_data()),
                                    out->element_count()));
  if (!endpoints_status.ok()) {
    return StatusToFfiError(endpoints_status);
  }

  // --- D2H Part (Loop through all passed layers) ---
  absl::Time d2h_start = absl::Now();
  WeightSynchronizerBase* ws =
      WeightSynchronizerFfiManager::Default().GetSynchronizerForShard(
          shard_idx);
  size_t local_slot =
      WeightSynchronizerFfiManager::Default().GetLocalSlot(shard_idx);

  FfiDeltaState* delta_state = nullptr;
  if (delta != nullptr) {
    const absl::Span<int32_t> row = absl::MakeSpan(
        static_cast<int32_t*>(out->untyped_data()), out->element_count());
    // Without a delta-encoded layer the device reports OK and no segments,
    // and the layers are staged as in a call without delta encoding.
    std::fill(row.begin() + kDeltaRowStatus, row.begin() + kDeltaRowWidth, 0);
    delta_state =
        WeightSynchronizerFfiManager::Default().GetDeltaState(shard_idx);
    if (delta_state != nullptr) {
      absl::Status delta_status = DeltaD2h(
          *ws, shard_idx, local_slot, *delta_state, jax_arrays, *delta, row);
      if (!delta_status.ok()) {
        return StatusToFfiError(delta_status);
      }
    }
  }

  if (delta_state == nullptr) {
    if (delta != nullptr) {
      // Pre-validate every device and host buffer before enqueueing any async
      // copy so an early error never leaves earlier stream copies undrained.
      for (size_t i = 0; i < jax_arrays.size(); ++i) {
        const size_t size = ws->block_bytes(i);
        if (absl::Status s = ValidateDeviceBuffer(jax_arrays[i], i, size);
            !s.ok()) {
          return StatusToFfiError(s);
        }
        if (absl::Status s =
                CheckedLocalHostBuffer(*ws, i, local_slot, size).status();
            !s.ok()) {
          return StatusToFfiError(s);
        }
      }
    }
    D2hStreamBatcher d2h_batcher(g_streams[shard_idx].get());
    for (size_t i = 0; i < jax_arrays.size(); ++i) {
      auto anchor = jax_arrays[i];
      size_t size = ws->block_bytes(i);
      absl::StatusOr<absl::Span<uint8_t>> host_buf =
          CheckedLocalHostBuffer(*ws, i, local_slot, size);
      if (!host_buf.ok()) {
        d2h_batcher.Abort();
        return StatusToFfiError(host_buf.status());
      }
      absl::Status status = d2h_batcher.Copy(
          reinterpret_cast<const uint8_t*>(anchor.untyped_data()),
          host_buf->data(), size);
      if (!status.ok()) {
        return xla::ffi::Error(xla::ffi::ErrorCode::kInternal,
                               absl::StrCat("D2H Memcpy failed for layer ", i,
                                            ": ", status.message()));
      }
    }

    if (absl::Status sync_status = d2h_batcher.Finish(); !sync_status.ok()) {
      return xla::ffi::Error(
          xla::ffi::ErrorCode::kInternal,
          absl::StrCat("Stream sync failed at the end of D2H copies: ",
                       sync_status.message()));
    }
  }
  auto& d2h_store = telemetry::RaidenMetricStore::GetGlobalMetricStore();
  if (d2h_store.HasBackends()) {
    double d2h_time_ms = absl::ToDoubleMilliseconds(absl::Now() - d2h_start);
    d2h_store.ObserveHistogram(
        telemetry::metric_names::kWeightSyncD2hTransferTimeMs, {}, d2h_time_ms);
  }

  return xla::ffi::Error::Success();
}

// Collects the variadic weight operands of an init-and-D2H FFI call.
xla::ffi::ErrorOr<std::vector<xla::ffi::AnyBuffer>> CollectArrays(
    xla::ffi::RemainingArgs jax_arrays) {
  std::vector<xla::ffi::AnyBuffer> arrays;
  arrays.reserve(jax_arrays.size());
  for (size_t i = 0; i < jax_arrays.size(); ++i) {
    auto arr = jax_arrays.get<xla::ffi::AnyBuffer>(i);
    if (arr.has_error()) {
      return xla::ffi::Unexpected(xla::ffi::Error(
          xla::ffi::ErrorCode::kInvalidArgument,
          absl::StrCat("Failed to get anchor: ", arr.error().message())));
    }
    arrays.push_back(arr.value());
  }
  return arrays;
}

}  // namespace

xla::ffi::Error TriggerWeightSynchronizerInitAndD2hHelper(
    xla::ffi::AnyBuffer shard_idx_buf, xla::ffi::AnyBuffer slice_byte_sizes_buf,
    absl::Span<const xla::ffi::AnyBuffer> jax_arrays, int32_t local_port,
    int32_t parallelism, int32_t num_layers, int32_t listener_port,
    int32_t num_shards, xla::ffi::Result<xla::ffi::AnyBuffer> out) {
  return InitAndD2h(shard_idx_buf, slice_byte_sizes_buf, jax_arrays, local_port,
                    parallelism, num_layers, listener_port, num_shards,
                    /*delta=*/nullptr, out);
}

xla::ffi::Error TriggerWeightSynchronizerInitAndD2hDeltaHelper(
    xla::ffi::AnyBuffer shard_idx_buf, xla::ffi::AnyBuffer slice_byte_sizes_buf,
    xla::ffi::AnyBuffer patch_capacities_buf,
    xla::ffi::AnyBuffer generations_buf,
    absl::Span<const xla::ffi::AnyBuffer> jax_arrays, int32_t local_port,
    int32_t parallelism, int32_t num_layers, int32_t listener_port,
    int32_t num_shards, xla::ffi::Result<xla::ffi::AnyBuffer> out) {
  if (absl::Status s =
          ValidateInt32Buffer(patch_capacities_buf, "patch_capacities_buf");
      !s.ok()) {
    return StatusToFfiError(s);
  }
  if (absl::Status s = ValidateInt32Buffer(generations_buf, "generations_buf");
      !s.ok()) {
    return StatusToFfiError(s);
  }
  DeltaRequest request;
  const absl::Span<const int32_t> raw_caps = Int32Span(patch_capacities_buf);
  if (num_layers <= 0 || raw_caps.size() != static_cast<size_t>(num_layers)) {
    return xla::ffi::Error(
        xla::ffi::ErrorCode::kInvalidArgument,
        absl::StrCat("patch_capacities_buf must hold one entry per layer: got ",
                     raw_caps.size(), " capacities for num_layers=", num_layers,
                     "."));
  }
  request.patch_capacities.reserve(raw_caps.size());
  for (const int32_t capacity : raw_caps) {
    if (capacity < 0) {
      return xla::ffi::Error(
          xla::ffi::ErrorCode::kInvalidArgument,
          absl::StrCat("Patch capacities must not be negative, got ", capacity,
                       "."));
    }
    request.patch_capacities.push_back(static_cast<uint32_t>(capacity));
  }
  const absl::Span<const int32_t> generations = Int32Span(generations_buf);
  if (generations.size() != kDeltaGenerationsLength) {
    return xla::ffi::Error(
        xla::ffi::ErrorCode::kInvalidArgument,
        absl::StrCat("generations_buf must hold ", kDeltaGenerationsLength,
                     " elements, got ", generations.size(), "."));
  }
  auto from_halves = [](int32_t low, int32_t high) {
    return uint64_t{static_cast<uint32_t>(low)} |
           uint64_t{static_cast<uint32_t>(high)} << 32;
  };
  if (generations[0] != 0) {
    const uint64_t base_gen = from_halves(generations[1], generations[2]);
    if (base_gen == 0) {
      return xla::ffi::Error(
          xla::ffi::ErrorCode::kInvalidArgument,
          "Delta base_generation must be non-zero when set (0 is reserved for "
          "unknown staging generation).");
    }
    request.base_generation = base_gen;
  }
  request.new_generation = from_halves(generations[3], generations[4]);
  if (request.new_generation == 0) {
    return xla::ffi::Error(
        xla::ffi::ErrorCode::kInvalidArgument,
        "Delta new_generation must be non-zero (0 is reserved for unknown "
        "staging generation).");
  }
  if (request.base_generation.has_value() &&
      *request.base_generation == request.new_generation) {
    return xla::ffi::Error(
        xla::ffi::ErrorCode::kInvalidArgument,
        absl::StrCat("Delta base_generation and new_generation must differ, "
                     "got ",
                     request.new_generation, " for both."));
  }
  return InitAndD2h(shard_idx_buf, slice_byte_sizes_buf, jax_arrays, local_port,
                    parallelism, num_layers, listener_port, num_shards,
                    &request, out);
}

xla::ffi::Error TriggerWeightSynchronizerInitAndD2hDeltaImpl(
    xla::ffi::AnyBuffer shard_idx_buf, xla::ffi::AnyBuffer slice_byte_sizes_buf,
    xla::ffi::AnyBuffer patch_capacities_buf,
    xla::ffi::AnyBuffer generations_buf, xla::ffi::RemainingArgs jax_arrays,
    int32_t local_port, int32_t parallelism, int32_t num_layers,
    int32_t listener_port, int32_t num_shards,
    xla::ffi::Result<xla::ffi::AnyBuffer> out) {
  xla::ffi::ErrorOr<std::vector<xla::ffi::AnyBuffer>> arrays =
      CollectArrays(jax_arrays);
  if (arrays.has_error()) {
    return arrays.error();
  }
  return TriggerWeightSynchronizerInitAndD2hDeltaHelper(
      shard_idx_buf, slice_byte_sizes_buf, patch_capacities_buf,
      generations_buf, arrays.value(), local_port, parallelism, num_layers,
      listener_port, num_shards, out);
}

xla::ffi::Error TriggerWeightSynchronizerInitAndD2hImpl(
    xla::ffi::AnyBuffer shard_idx_buf, xla::ffi::AnyBuffer slice_byte_sizes_buf,
    xla::ffi::RemainingArgs jax_arrays, int32_t local_port, int32_t parallelism,
    int32_t num_layers, int32_t listener_port, int32_t num_shards,
    xla::ffi::Result<xla::ffi::AnyBuffer> out) {
  xla::ffi::ErrorOr<std::vector<xla::ffi::AnyBuffer>> arrays =
      CollectArrays(jax_arrays);
  if (arrays.has_error()) {
    return arrays.error();
  }
  return TriggerWeightSynchronizerInitAndD2hHelper(
      shard_idx_buf, slice_byte_sizes_buf, arrays.value(), local_port,
      parallelism, num_layers, listener_port, num_shards, out);
}

// FFI custom call handler executing asynchronous Host-to-Device (H2D) memory
// transfers from local staging buffers (`GetHostBufferWithLocalIndex`) directly
// onto device memory buffers. Uses multi-host local slot mapping
// (`GetLocalSlot(shard_idx)`) to ensure global shard indices map to the
// correct local staging slot.
xla::ffi::Error TriggerH2DImpl(xla::ffi::AnyBuffer shard_idx_buf,
                               int32_t layer_idx,
                               xla::ffi::Result<xla::ffi::AnyBuffer> out) {
  if (shard_idx_buf.untyped_data() == nullptr) {
    return xla::ffi::Error(xla::ffi::ErrorCode::kInvalidArgument,
                           "shard_idx_buf null.");
  }
  int32_t shard_idx =
      *reinterpret_cast<const int32_t*>(shard_idx_buf.untyped_data());
  WeightSynchronizerBase* ws =
      WeightSynchronizerFfiManager::Default().GetSynchronizerForShard(
          shard_idx);
  if (ws == nullptr) {
    return xla::ffi::Error(xla::ffi::ErrorCode::kInternal,
                           "WS not initialized.");
  }

  absl::Time h2d_start = absl::Now();
  size_t size = ws->block_bytes(layer_idx);
  size_t local_slot =
      WeightSynchronizerFfiManager::Default().GetLocalSlot(shard_idx);
  absl::StatusOr<absl::Span<uint8_t>> host_buf =
      CheckedLocalHostBuffer(*ws, layer_idx, local_slot, size);
  if (!host_buf.ok()) {
    return StatusToFfiError(host_buf.status());
  }
  const uint8_t* src_host_ptr = host_buf->data();

  uint8_t* d_base = reinterpret_cast<uint8_t*>(out->untyped_data());

  if (g_streams[shard_idx] == nullptr) {
    std::memcpy(d_base, src_host_ptr, size);
  } else {
    stream_executor::Stream* stream = g_streams[shard_idx].get();
    stream_executor::DeviceAddressBase device_dst(d_base, size);
    absl::Status status = stream->Memcpy(&device_dst, src_host_ptr, size);
    if (!status.ok()) {
      return xla::ffi::Error(
          xla::ffi::ErrorCode::kInternal,
          "H2D Memcpy failed: " + std::string(status.message()));
    }

    absl::Status sync_status = stream->BlockHostUntilDone();
    if (!sync_status.ok()) {
      return xla::ffi::Error(
          xla::ffi::ErrorCode::kInternal,
          "Stream sync failed: " + std::string(sync_status.message()));
    }
  }
  auto& h2d_store = telemetry::RaidenMetricStore::GetGlobalMetricStore();
  if (h2d_store.HasBackends()) {
    double h2d_time_ms = absl::ToDoubleMilliseconds(absl::Now() - h2d_start);
    h2d_store.ObserveHistogram(
        telemetry::metric_names::kWeightSyncH2dTransferTimeMs, {}, h2d_time_ms);
  }
  return xla::ffi::Error::Success();
}

xla::ffi::Error TriggerMultiH2DImpl(xla::ffi::AnyBuffer shard_idx_buf,
                                    xla::ffi::RemainingRets rets) {
  if (shard_idx_buf.untyped_data() == nullptr) {
    return xla::ffi::Error(xla::ffi::ErrorCode::kInvalidArgument,
                           "shard_idx_buf null.");
  }
  int32_t shard_idx =
      *reinterpret_cast<const int32_t*>(shard_idx_buf.untyped_data());
  WeightSynchronizerBase* ws =
      WeightSynchronizerFfiManager::Default().GetSynchronizerForShard(
          shard_idx);
  if (ws == nullptr) {
    return xla::ffi::Error(xla::ffi::ErrorCode::kInternal,
                           "WS not initialized.");
  }

  absl::Time h2d_start = absl::Now();
  size_t num_layers = rets.size();
  size_t local_slot =
      WeightSynchronizerFfiManager::Default().GetLocalSlot(shard_idx);

  for (size_t i = 0; i < num_layers; ++i) {
    auto ret_or = rets.get<xla::ffi::AnyBuffer>(i);
    if (!ret_or.has_value()) {
      return ret_or.error();
    }
    xla::ffi::AnyBuffer out = **ret_or;
    uint8_t* d_base = reinterpret_cast<uint8_t*>(out.untyped_data());

    size_t size = ws->block_bytes(i);
    absl::StatusOr<absl::Span<uint8_t>> host_buf =
        CheckedLocalHostBuffer(*ws, i, local_slot, size);
    if (!host_buf.ok()) {
      return StatusToFfiError(host_buf.status());
    }
    const uint8_t* src_host_ptr = host_buf->data();

    if (g_streams[shard_idx] == nullptr) {
      std::memcpy(d_base, src_host_ptr, size);
    } else {
      stream_executor::Stream* stream = g_streams[shard_idx].get();
      stream_executor::DeviceAddressBase device_dst(d_base, size);
      absl::Status status = stream->Memcpy(&device_dst, src_host_ptr, size);
      if (!status.ok()) {
        return xla::ffi::Error(xla::ffi::ErrorCode::kInternal,
                               "H2D Memcpy failed for layer " +
                                   std::to_string(i) + ": " +
                                   std::string(status.message()));
      }
    }
  }

  if (g_streams[shard_idx] != nullptr) {
    stream_executor::Stream* stream = g_streams[shard_idx].get();
    absl::Status sync_status = stream->BlockHostUntilDone();
    if (!sync_status.ok()) {
      return xla::ffi::Error(xla::ffi::ErrorCode::kInternal,
                             "Stream sync failed at the end of H2D copies: " +
                                 std::string(sync_status.message()));
    }
  }
  auto& h2d_store = telemetry::RaidenMetricStore::GetGlobalMetricStore();
  if (h2d_store.HasBackends()) {
    double h2d_time_ms = absl::ToDoubleMilliseconds(absl::Now() - h2d_start);
    h2d_store.ObserveHistogram(
        telemetry::metric_names::kWeightSyncH2dTransferTimeMs, {}, h2d_time_ms);
    if (WeightSynchronizerFfiManager::Default().RecordMultiH2dCompletion(
            ws->num_shards())) {
      h2d_store.FlushToCloudLogging("destination_h2d", 0);
    }
  }
  return xla::ffi::Error::Success();
}

// FFI custom call handler executing asynchronous Device-to-Host (D2H) memory
// transfers from device memory directly onto local staging buffers
// (`GetHostBufferWithLocalIndex`).
xla::ffi::Error TriggerD2HImpl(xla::ffi::AnyBuffer anchor,
                               xla::ffi::AnyBuffer shard_idx_buf,
                               int32_t layer_idx,
                               xla::ffi::Result<xla::ffi::AnyBuffer> out) {
  (void)out;
  if (shard_idx_buf.untyped_data() == nullptr) {
    return xla::ffi::Error(xla::ffi::ErrorCode::kInvalidArgument,
                           "shard_idx_buf null.");
  }
  int32_t shard_idx =
      *reinterpret_cast<const int32_t*>(shard_idx_buf.untyped_data());
  WeightSynchronizerBase* ws =
      WeightSynchronizerFfiManager::Default().GetSynchronizerForShard(
          shard_idx);
  if (ws == nullptr) {
    return xla::ffi::Error(xla::ffi::ErrorCode::kInternal,
                           "WS not initialized.");
  }

  absl::Time d2h_start = absl::Now();
  size_t size = ws->block_bytes(layer_idx);
  size_t local_slot =
      WeightSynchronizerFfiManager::Default().GetLocalSlot(shard_idx);
  auto copy_layer = [&]() -> xla::ffi::Error {
    absl::StatusOr<absl::Span<uint8_t>> host_buf =
        CheckedLocalHostBuffer(*ws, layer_idx, local_slot, size);
    if (!host_buf.ok()) {
      return StatusToFfiError(host_buf.status());
    }
    absl::Status status = CopyDeviceToHost(
        g_streams[shard_idx].get(),
        reinterpret_cast<const uint8_t*>(anchor.untyped_data()),
        host_buf->data(), size);
    if (!status.ok()) {
      return xla::ffi::Error(
          xla::ffi::ErrorCode::kInternal,
          absl::StrCat("D2H Memcpy failed: ", status.message()));
    }
    if (g_streams[shard_idx] != nullptr) {
      absl::Status sync_status = g_streams[shard_idx]->BlockHostUntilDone();
      if (!sync_status.ok()) {
        return xla::ffi::Error(
            xla::ffi::ErrorCode::kInternal,
            absl::StrCat("Stream sync failed: ", sync_status.message()));
      }
    }
    return xla::ffi::Error::Success();
  };
  // Hold the slot mutex across invalidation and the copy so a concurrent
  // DeltaD2h cannot stamp a stale staged generation before staging is written.
  xla::ffi::Error copy_err = xla::ffi::Error::Success();
  if (FfiDeltaState* delta_state =
          WeightSynchronizerFfiManager::Default().GetDeltaState(shard_idx);
      delta_state != nullptr && local_slot < delta_state->slots.size() &&
      layer_idx >= 0 &&
      static_cast<size_t>(layer_idx) <
          delta_state->layer_of_weight_layer.size()) {
    FfiDeltaState::Slot& slot = *delta_state->slots[local_slot];
    absl::MutexLock lock(slot.mu);
    if (const int k = delta_state->layer_of_weight_layer[layer_idx];
        k >= 0 && static_cast<size_t>(k) < slot.staged_generation.size()) {
      slot.staged_generation[k] = std::nullopt;
    } else {
      slot.dense_staged_generation = std::nullopt;
    }
    copy_err = copy_layer();
  } else {
    copy_err = copy_layer();
  }
  if (!copy_err.success()) {
    return copy_err;
  }
  auto& d2h_store = telemetry::RaidenMetricStore::GetGlobalMetricStore();
  if (d2h_store.HasBackends()) {
    double d2h_time_ms = absl::ToDoubleMilliseconds(absl::Now() - d2h_start);
    d2h_store.ObserveHistogram(
        telemetry::metric_names::kWeightSyncD2hTransferTimeMs, {}, d2h_time_ms);
  }
  return xla::ffi::Error::Success();
}

// FFI custom call handler executing Device-to-Host (D2H) transfers for a
// contiguous range of layers starting at `start_layer_idx_buf`.
// `out` is used only as an execution barrier; its contents are left unwritten.
xla::ffi::Error TriggerMultiD2HImpl(xla::ffi::AnyBuffer shard_idx_buf,
                                    xla::ffi::AnyBuffer start_layer_idx_buf,
                                    xla::ffi::RemainingArgs jax_arrays,
                                    xla::ffi::Result<xla::ffi::AnyBuffer> out) {
  (void)out;
  if (absl::Status s = ValidateInt32Buffer(shard_idx_buf, "shard_idx_buf");
      !s.ok()) {
    return StatusToFfiError(s);
  }
  if (shard_idx_buf.element_count() < 1) {
    return xla::ffi::Error(xla::ffi::ErrorCode::kInvalidArgument,
                           "shard_idx_buf must have at least 1 element.");
  }
  if (absl::Status s =
          ValidateInt32Buffer(start_layer_idx_buf, "start_layer_idx_buf");
      !s.ok()) {
    return StatusToFfiError(s);
  }
  if (start_layer_idx_buf.element_count() < 1) {
    return xla::ffi::Error(xla::ffi::ErrorCode::kInvalidArgument,
                           "start_layer_idx_buf must have at least 1 element.");
  }
  int32_t start_layer_idx =
      *reinterpret_cast<const int32_t*>(start_layer_idx_buf.untyped_data());
  if (start_layer_idx < 0) {
    return xla::ffi::Error(
        xla::ffi::ErrorCode::kInvalidArgument,
        absl::StrCat("start_layer_idx must be non-negative, got ",
                     start_layer_idx));
  }
  int32_t shard_idx =
      *reinterpret_cast<const int32_t*>(shard_idx_buf.untyped_data());
  WeightSynchronizerBase* ws =
      WeightSynchronizerFfiManager::Default().GetSynchronizerForShard(
          shard_idx);
  if (ws == nullptr) {
    return xla::ffi::Error(
        xla::ffi::ErrorCode::kInternal,
        absl::StrCat("WeightSynchronizer not initialized for shard ", shard_idx,
                     "."));
  }
  FfiDeltaState* delta_state =
      WeightSynchronizerFfiManager::Default().GetDeltaState(shard_idx);
  const size_t max_layers = delta_state != nullptr
                                ? delta_state->layer_of_weight_layer.size()
                                : ws->num_layers();
  if (static_cast<size_t>(start_layer_idx) + jax_arrays.size() > max_layers) {
    return xla::ffi::Error(
        xla::ffi::ErrorCode::kInvalidArgument,
        absl::StrCat("Layer range [", start_layer_idx, ", ",
                     static_cast<size_t>(start_layer_idx) + jax_arrays.size(),
                     ") exceeds num_layers=", max_layers));
  }

  absl::Time d2h_start = absl::Now();
  size_t local_slot =
      WeightSynchronizerFfiManager::Default().GetLocalSlot(shard_idx);

  // Pre-validate every device and host buffer before invalidating delta state
  // or enqueueing any copy, so malformed calls leave staging untouched.
  struct ValidatedLayerCopy {
    size_t layer_idx;
    const uint8_t* src_device_ptr;
    uint8_t* dst_host_ptr;
    size_t size;
  };
  std::vector<ValidatedLayerCopy> validated_copies;
  validated_copies.reserve(jax_arrays.size());
  for (size_t i = 0; i < jax_arrays.size(); ++i) {
    size_t layer_idx = static_cast<size_t>(start_layer_idx) + i;
    auto arg_or = jax_arrays.get<xla::ffi::AnyBuffer>(i);
    if (!arg_or.has_value()) {
      return arg_or.error();
    }
    xla::ffi::AnyBuffer anchor = *arg_or;
    size_t size = ws->block_bytes(layer_idx);
    if (absl::Status s = ValidateDeviceBuffer(anchor, layer_idx, size);
        !s.ok()) {
      return StatusToFfiError(s);
    }
    absl::StatusOr<absl::Span<uint8_t>> host_buf =
        CheckedLocalHostBuffer(*ws, layer_idx, local_slot, size);
    if (!host_buf.ok()) {
      return StatusToFfiError(host_buf.status());
    }
    validated_copies.push_back({
        layer_idx,
        reinterpret_cast<const uint8_t*>(anchor.untyped_data()),
        host_buf->data(),
        size,
    });
  }

  D2hStreamBatcher d2h_batcher(g_streams[shard_idx].get());
  auto copy_layers = [&]() -> xla::ffi::Error {
    for (const ValidatedLayerCopy& copy : validated_copies) {
      absl::Status status = d2h_batcher.Copy(
          copy.src_device_ptr, copy.dst_host_ptr, copy.size);
      if (!status.ok()) {
        return xla::ffi::Error(
            xla::ffi::ErrorCode::kInternal,
            absl::StrCat("D2H Memcpy failed for layer ", copy.layer_idx, ": ",
                         status.message()));
      }
    }
    if (absl::Status sync_status = d2h_batcher.Finish(); !sync_status.ok()) {
      return xla::ffi::Error(
          xla::ffi::ErrorCode::kInternal,
          absl::StrCat("Stream sync failed at the end of D2H copies: ",
                       sync_status.message()));
    }
    return xla::ffi::Error::Success();
  };

  xla::ffi::Error copy_err = xla::ffi::Error::Success();
  if (delta_state != nullptr && local_slot < delta_state->slots.size()) {
    FfiDeltaState::Slot& slot = *delta_state->slots[local_slot];
    absl::MutexLock lock(slot.mu);
    for (size_t i = 0; i < jax_arrays.size(); ++i) {
      size_t layer_idx = static_cast<size_t>(start_layer_idx) + i;
      if (layer_idx < delta_state->layer_of_weight_layer.size()) {
        if (const int k = delta_state->layer_of_weight_layer[layer_idx];
            k >= 0 && static_cast<size_t>(k) < slot.staged_generation.size()) {
          slot.staged_generation[k] = std::nullopt;
        } else {
          slot.dense_staged_generation = std::nullopt;
        }
      }
    }
    copy_err = copy_layers();
  } else {
    copy_err = copy_layers();
  }
  if (!copy_err.success()) {
    return copy_err;
  }
  auto& d2h_store = telemetry::RaidenMetricStore::GetGlobalMetricStore();
  if (d2h_store.HasBackends()) {
    double d2h_time_ms = absl::ToDoubleMilliseconds(absl::Now() - d2h_start);
    d2h_store.ObserveHistogram(
        telemetry::metric_names::kWeightSyncD2hTransferTimeMs, {}, d2h_time_ms);
  }
  return xla::ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER(
    kWSInit, TriggerWeightSynchronizerInitImpl,
    xla::ffi::Ffi::Bind()
        .Arg<xla::ffi::AnyBuffer>()  // anchor JAX input array (Arg 0)
        .Arg<xla::ffi::AnyBuffer>()  // shard_idx JAX input array (Arg 1)
        .Arg<xla::ffi::AnyBuffer>()  // slice_byte_sizes JAX input array (Arg 2)
        .Attr<int32_t>("local_port")
        .Attr<int32_t>("parallelism")
        .Attr<int32_t>("num_layers")
        .Attr<int32_t>("listener_port")
        .Attr<int32_t>("num_shards")
        .Ret<xla::ffi::AnyBuffer>());  // return result buffer

XLA_FFI_DEFINE_HANDLER(
    kWSInitWeightSynchronizerAndD2h, TriggerWeightSynchronizerInitAndD2hImpl,
    xla::ffi::Ffi::Bind()
        .Arg<xla::ffi::AnyBuffer>()  // shard_idx JAX input array (Arg 0)
        .Arg<xla::ffi::AnyBuffer>()  // slice_byte_sizes JAX input array (Arg 1)
        .RemainingArgs()             // jax_arrays (variable count)
        .Attr<int32_t>("local_port")
        .Attr<int32_t>("parallelism")
        .Attr<int32_t>("num_layers")
        .Attr<int32_t>("listener_port")
        .Attr<int32_t>("num_shards")
        .Ret<xla::ffi::AnyBuffer>());  // return result buffer

XLA_FFI_DEFINE_HANDLER(
    kWSInitWeightSynchronizerAndD2hDelta,
    TriggerWeightSynchronizerInitAndD2hDeltaImpl,
    xla::ffi::Ffi::Bind()
        .Arg<xla::ffi::AnyBuffer>()  // shard_idx JAX input array (Arg 0)
        .Arg<xla::ffi::AnyBuffer>()  // slice_byte_sizes JAX input array (Arg 1)
        .Arg<xla::ffi::AnyBuffer>()  // patch capacities, one per layer (Arg 2)
        .Arg<xla::ffi::AnyBuffer>()  // base and new generation (Arg 3)
        .RemainingArgs()             // jax_arrays (variable count)
        .Attr<int32_t>("local_port")
        .Attr<int32_t>("parallelism")
        .Attr<int32_t>("num_layers")
        .Attr<int32_t>("listener_port")
        .Attr<int32_t>("num_shards")
        .Ret<xla::ffi::AnyBuffer>());  // return result buffer

XLA_FFI_DEFINE_HANDLER(kH2D, TriggerH2DImpl,
                       xla::ffi::Ffi::Bind()
                           .Arg<xla::ffi::AnyBuffer>()  // shard_idx_buf
                           .Attr<int32_t>("layer_idx")
                           .Ret<xla::ffi::AnyBuffer>()  // result buffer
);

XLA_FFI_DEFINE_HANDLER(kWSMultiH2D, TriggerMultiH2DImpl,
                       xla::ffi::Ffi::Bind()
                           .Arg<xla::ffi::AnyBuffer>()  // shard_idx_buf
                           .RemainingRets());

XLA_FFI_DEFINE_HANDLER(
    kD2H, TriggerD2HImpl,
    xla::ffi::Ffi::Bind()
        .Arg<xla::ffi::AnyBuffer>()  // anchor
        .Arg<xla::ffi::AnyBuffer>()  // shard_idx_buf
        .Attr<int32_t>("layer_idx")
        .Ret<xla::ffi::AnyBuffer>()  // result (aliased to anchor)
);

XLA_FFI_DEFINE_HANDLER(kWSMultiD2H, TriggerMultiD2HImpl,
                       xla::ffi::Ffi::Bind()
                           .Arg<xla::ffi::AnyBuffer>()  // shard_idx_buf
                           .Arg<xla::ffi::AnyBuffer>()  // start_layer_idx_buf
                           .RemainingArgs()  // jax_arrays (variable count)
                           .Ret<xla::ffi::AnyBuffer>()  // result status buffer
);

XLA_FFI_REGISTER_HANDLER(xla::ffi::GetXlaFfiApi(), "init_weight_synchronizer",
                         "Host", kWSInit);
XLA_FFI_REGISTER_HANDLER(xla::ffi::GetXlaFfiApi(), "init_weight_synchronizer",
                         "TPU", kWSInit);

XLA_FFI_REGISTER_HANDLER(xla::ffi::GetXlaFfiApi(),
                         "init_weight_synchronizer_and_d2h", "Host",
                         kWSInitWeightSynchronizerAndD2h);
XLA_FFI_REGISTER_HANDLER(xla::ffi::GetXlaFfiApi(),
                         "init_weight_synchronizer_and_d2h", "TPU",
                         kWSInitWeightSynchronizerAndD2h);

XLA_FFI_REGISTER_HANDLER(xla::ffi::GetXlaFfiApi(),
                         "init_weight_synchronizer_and_d2h_delta", "Host",
                         kWSInitWeightSynchronizerAndD2hDelta);
XLA_FFI_REGISTER_HANDLER(xla::ffi::GetXlaFfiApi(),
                         "init_weight_synchronizer_and_d2h_delta", "TPU",
                         kWSInitWeightSynchronizerAndD2hDelta);

XLA_FFI_REGISTER_HANDLER(xla::ffi::GetXlaFfiApi(), "ws_h2d", "Host", kH2D);
XLA_FFI_REGISTER_HANDLER(xla::ffi::GetXlaFfiApi(), "ws_h2d", "TPU", kH2D);

XLA_FFI_REGISTER_HANDLER(xla::ffi::GetXlaFfiApi(), "ws_multi_h2d", "Host",
                         kWSMultiH2D);
XLA_FFI_REGISTER_HANDLER(xla::ffi::GetXlaFfiApi(), "ws_multi_h2d", "TPU",
                         kWSMultiH2D);

XLA_FFI_REGISTER_HANDLER(xla::ffi::GetXlaFfiApi(), "ws_d2h", "Host", kD2H);
XLA_FFI_REGISTER_HANDLER(xla::ffi::GetXlaFfiApi(), "ws_d2h", "TPU", kD2H);

XLA_FFI_REGISTER_HANDLER(xla::ffi::GetXlaFfiApi(), "ws_multi_d2h", "Host",
                         kWSMultiD2H);
XLA_FFI_REGISTER_HANDLER(xla::ffi::GetXlaFfiApi(), "ws_multi_d2h", "TPU",
                         kWSMultiD2H);

extern "C" void ForceLinkWeightSynchronizerFfi() {}

}  // namespace weight_sync
}  // namespace tpu_raiden

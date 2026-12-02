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

#include "tpu_sync/weight_sync/weight_transfer_controller_client.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "tpu_sync/rpc/raiden_service.pb.h"
#include "tpu_sync/weight_sync/weight_transfer_spec.h"

namespace tpu_raiden::weight_sync {
namespace {

std::vector<std::string> ExtractEntryPeers(
    const ::tpu_sync::rpc::ShardPushEntryProto& entry) {
  if (!entry.dst_peers().empty()) {
    return std::vector<std::string>(entry.dst_peers().begin(),
                                    entry.dst_peers().end());
  }
  if (!entry.dst_peer().empty()) {
    return {entry.dst_peer()};
  }
  return {};
}

// Immutable, thread-safe WeightTransferControllerClient backed by static
// per-bundle peer lists extracted from WeightTransferSpec entries.
class StaticPeerControllerClient final : public WeightTransferControllerClient {
 public:
  StaticPeerControllerClient(
      uint64_t uuid,
      absl::flat_hash_map<uint64_t, std::vector<std::string>> peers_by_bundle)
      : uuid_(uuid), peers_by_bundle_(std::move(peers_by_bundle)) {}

  ~StaticPeerControllerClient() override = default;

  absl::StatusOr<std::vector<std::string>> GetAvailablePeers(
      uint64_t uuid, uint64_t bundle_id) override {
    if (uuid != uuid_) {
      return absl::NotFoundError(
          absl::StrCat("StaticPeerControllerClient uuid mismatch: requested ",
                       uuid, ", expected ", uuid_));
    }
    auto it = peers_by_bundle_.find(bundle_id);
    if (it == peers_by_bundle_.end()) {
      return absl::NotFoundError(
          absl::StrCat("No static peers registered for uuid=", uuid,
                       ", bundle_id=", bundle_id));
    }
    return it->second;
  }

 private:
  const uint64_t uuid_;
  const absl::flat_hash_map<uint64_t, std::vector<std::string>>
      peers_by_bundle_;
};

}  // namespace

absl::StatusOr<std::unique_ptr<WeightTransferControllerClient>>
CreateStaticPeerControllerClient(
    uint64_t uuid, absl::Span<const WeightTransferSpec> bundle_specs) {
  absl::flat_hash_set<uint64_t> seen_bundle_ids;
  seen_bundle_ids.reserve(bundle_specs.size());
  absl::flat_hash_map<uint64_t, std::vector<std::string>> peers_by_bundle;

  for (const WeightTransferSpec& bundle : bundle_specs) {
    const uint64_t bundle_id = bundle.bundle_id;
    if (!seen_bundle_ids.insert(bundle_id).second) {
      return absl::InvalidArgumentError(
          absl::StrCat("Duplicate bundle_id ", bundle_id));
    }
    const ::tpu_sync::rpc::StartTransferRequest& spec = bundle.request;
    if (spec.uuid() < 0) {
      return absl::InvalidArgumentError(
          absl::StrCat("Bundle ", bundle_id,
                       " StartTransferRequest uuid must be non-negative, got ",
                       spec.uuid()));
    }
    if (spec.uuid() != 0 && static_cast<uint64_t>(spec.uuid()) != uuid) {
      return absl::InvalidArgumentError(
          absl::StrCat("Bundle ", bundle_id, " StartTransferRequest uuid (",
                       spec.uuid(), ") does not match uuid (", uuid, ")"));
    }

    std::vector<int32_t> src_shards;
    src_shards.reserve(spec.shard_push_schedules_size());
    for (const auto& [src_shard_idx, unused] : spec.shard_push_schedules()) {
      src_shards.push_back(src_shard_idx);
    }
    std::sort(src_shards.begin(), src_shards.end());

    absl::flat_hash_set<std::string> seen_peers;
    std::vector<std::string> bundle_peers;
    bool has_entries = false;
    for (int32_t src_shard_idx : src_shards) {
      const ::tpu_sync::rpc::ShardPushScheduleProto& schedule =
          spec.shard_push_schedules().at(src_shard_idx);
      for (int i = 0; i < schedule.entries_size(); ++i) {
        has_entries = true;
        std::vector<std::string> entry_peers =
            ExtractEntryPeers(schedule.entries(i));
        if (entry_peers.empty()) {
          return absl::InvalidArgumentError(
              absl::StrCat("Bundle ", bundle_id, " src_shard=", src_shard_idx,
                           " entry[", i, "] has no peers"));
        }
        for (std::string& peer : entry_peers) {
          if (peer.empty()) {
            return absl::InvalidArgumentError(
                absl::StrCat("Bundle ", bundle_id, " src_shard=", src_shard_idx,
                             " entry[", i, "] has empty peer"));
          }
          if (seen_peers.insert(peer).second) {
            bundle_peers.push_back(std::move(peer));
          }
        }
      }
    }
    if (has_entries) {
      peers_by_bundle.emplace(bundle_id, std::move(bundle_peers));
    }
  }

  return std::make_unique<StaticPeerControllerClient>(
      uuid, std::move(peers_by_bundle));
}

}  // namespace tpu_raiden::weight_sync

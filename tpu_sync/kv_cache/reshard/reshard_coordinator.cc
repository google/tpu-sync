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

#include "tpu_sync/kv_cache/reshard/reshard_coordinator.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/random/random.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "xla/tsl/concurrency/future.h"
#include "tpu_sync/common/control_pipe/control_pipe_client.h"
#include "tpu_sync/common/control_pipe/control_pipe_types.h"
#include "tpu_sync/common/raiden_id.h"
#include "tpu_sync/core/controller/raiden_controller.h"
#include "tpu_sync/core/transfer_program_reshard.h"
#include "tpu_sync/kv_cache/reshard/declaration_types.h"
#include "tpu_sync/kv_cache/reshard/pool_reshard_planner.h"
#include "tpu_sync/kv_cache/reshard/request_block_registry.h"
#include "tpu_sync/kv_cache/reshard/reshard_control_pipe.h"
#include "tpu_sync/kv_cache/reshard/work_unit_directory.h"
#include "tpu_sync/proto/transfer_program.pb.h"

namespace tpu_raiden {
namespace kv_cache {
namespace reshard {

namespace {

// Worker RPC timeout: WorkerRpcClient uses connect_socket(timeout=60).
constexpr absl::Duration kWorkerRpcTimeout = absl::Seconds(60);

// Opt-in: forward each receiver's pool addresses (from its arm reply) to the
// senders as StartTransferRequest.receiver_addrs. Off by default: no sender
// transport consumes the resulting raddr yet.
// Set TPU_RAIDEN_FORWARD_RECEIVER_ADDRS=1 to enable.
bool ForwardReceiverAddrsEnabled() {
  const char* value = std::getenv("TPU_RAIDEN_FORWARD_RECEIVER_ADDRS");
  if (value == nullptr) return false;
  const absl::string_view v(value);
  return v == "1" || absl::EqualsIgnoreCase(v, "true") ||
         absl::EqualsIgnoreCase(v, "yes") || absl::EqualsIgnoreCase(v, "on");
}

// Rollout flag TPU_RAIDEN_ROLLBACK_FAILED_TRANSFERS, off by default: a failed
// coordination cancels the receivers it prepared and reports whether none is
// left.
bool RollbackFailedTransfersEnabled() {
  const char* value = std::getenv("TPU_RAIDEN_ROLLBACK_FAILED_TRANSFERS");
  if (value == nullptr) return false;
  const absl::string_view v(value);
  return v == "1" || absl::EqualsIgnoreCase(v, "true") ||
         absl::EqualsIgnoreCase(v, "yes") || absl::EqualsIgnoreCase(v, "on");
}

// Longest time one round of cancels takes: the cancel RPCs plus the wait for
// pushes or copies that are still in flight. A sender failure runs two
// rounds, the receivers and then the senders.
constexpr absl::Duration kRollbackTimeout = absl::Seconds(5);
constexpr absl::Duration kRollbackPollInterval = absl::Milliseconds(50);

int64_t MonotonicNs() { return absl::GetCurrentTimeNanos(); }

std::string JsonEscape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 2);
  for (char c : s) {
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\t':
        out += "\\t";
        break;
      case '\r':
        out += "\\r";
        break;
      default:
        out += c;
    }
  }
  return out;
}

std::string JsonFloat(double value) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.6f", value);
  return buf;
}

}  // namespace

tpu_sync::rpc::StartTransferRequest BuildStartTransferForTarget(
    const PoolReshardPlan& plan, const RaidenId& target) {
  const bool is_sender = std::find(plan.src_units.begin(), plan.src_units.end(),
                                   target) != plan.src_units.end();
  const bool is_receiver =
      std::find(plan.dst_units.begin(), plan.dst_units.end(), target) !=
      plan.dst_units.end();
  tpu_sync::rpc::StartTransferRequest start_req;
  for (const RaidenId& unit : plan.src_units) {
    *start_req.add_src_units() = RaidenIdToProto(unit);
  }
  if (is_receiver) {
    *start_req.add_dst_units() = RaidenIdToProto(target);
  } else {
    for (const RaidenId& unit : plan.dst_units) {
      *start_req.add_dst_units() = RaidenIdToProto(unit);
    }
  }
  start_req.set_uuid(plan.uuid);
  start_req.set_is_sender(is_sender);
  start_req.set_dst_mem_type(tpu_sync::rpc::MEMORY_TYPE_HBM);
  start_req.set_use_block_chunks(true);
  start_req.set_expected_block_count(plan.expected_block_count);
  start_req.set_req_id(plan.req_id);
  // The plan addresses pools in the destination's index space. A sender
  // executes against its own pool table, which may register only a subset
  // of the destination's tags, so its request is rewritten into its own
  // index space: transferred pools it does not register are dropped (their
  // groups keep their position so entry pool_group references hold), and
  // the dtype tag list is the sender's own.
  const std::map<int32_t, int32_t>* sender_remap = nullptr;
  if (is_sender && !is_receiver) {
    auto remap_it = plan.src_pool_indices.find(target);
    if (remap_it != plan.src_pool_indices.end()) {
      sender_remap = &remap_it->second;
    }
  }
  auto local_pool_index = [sender_remap](int32_t index) -> int32_t {
    if (sender_remap == nullptr) return index;
    auto it = sender_remap->find(index);
    return it == sender_remap->end() ? -1 : it->second;
  };
  for (int32_t index : plan.transfer_pool_indices) {
    const int32_t local = local_pool_index(index);
    if (local >= 0) start_req.add_transfer_pool_indices(local);
  }
  // The receiver resolves each push against its own pool table, so a
  // rewritten sender still names pools on the wire by destination index.
  if (sender_remap != nullptr) {
    for (const auto& [dst_index, local] : *sender_remap) {
      (*start_req.mutable_wire_pool_indices())[local] = dst_index;
    }
  }
  if (sender_remap != nullptr) {
    for (const std::string& tag : plan.src_pool_dtype_tags.at(target)) {
      start_req.add_pool_dtype_tags(tag);
    }
  } else {
    for (const std::string& tag : plan.pool_dtype_tags) {
      start_req.add_pool_dtype_tags(tag);
    }
  }
  start_req.set_parallelism(plan.parallelism);
  // Python assigns transfer_plan.skip_d2h unconditionally, which marks the
  // optional field present even when false — mirror that for G1.
  start_req.set_skip_d2h(plan.skip_d2h);
  // Sub-transfer chain position (all zero for a single-plan request, so
  // the legacy wire bytes are unchanged).
  if (plan.sub_plan_count > 1) {
    start_req.set_sub_plan_index(plan.sub_plan_index);
    start_req.set_sub_plan_count(plan.sub_plan_count);
    if (plan.root_uuid != 0) {
      start_req.set_root_uuid(plan.root_uuid);
    }
  }
  // Pool plans leave skip_tiling empty: absent map on the wire.

  for (const PlanPoolGroup& group : plan.pool_groups) {
    tpu_sync::rpc::PoolGroupProto* group_proto = start_req.add_pool_groups();
    for (int32_t index : group.pool_indices) {
      const int32_t local = local_pool_index(index);
      if (local >= 0) group_proto->add_pool_indices(local);
    }
    for (int64_t block_id : group.dst_device_block_ids) {
      group_proto->add_dst_device_block_ids(block_id);
    }
    int32_t expected_pushes = 0;
    if (is_receiver) {
      auto by_dst_it = group.expected_pushes_by_dst.find(target);
      if (by_dst_it != group.expected_pushes_by_dst.end()) {
        expected_pushes = by_dst_it->second;
      }
    } else {
      // Senders carry the largest per-destination count: sender-side plan
      // validation only requires a positive value, and with sharded
      // destinations the per-receiver counts differ.
      for (const auto& [unit, count] : group.expected_pushes_by_dst) {
        expected_pushes = std::max(expected_pushes, count);
      }
    }
    group_proto->set_expected_pushes(expected_pushes);
    for (int64_t extent : group.dst_expected_extent_bytes) {
      group_proto->add_dst_expected_extent_bytes(extent);
    }
    group_proto->set_order_rank(group.order_rank);
  }

  auto entries_to_proto =
      [](const std::vector<ScheduleEntry>& entries,
         tpu_sync::rpc::ShardPushScheduleProto* schedule_proto) {
        for (const ScheduleEntry& entry : entries) {
          tpu_sync::rpc::ShardPushEntryProto* entry_proto =
              schedule_proto->add_entries();
          entry_proto->set_dst_peer(entry.dst_peer);
          entry_proto->set_dst_shard_idx(entry.dst_shard_idx);
          entry_proto->set_dst_offset_bytes(entry.dst_offset_bytes);
          entry_proto->set_src_offset_bytes(entry.src_offset_bytes);
          entry_proto->set_size_bytes(entry.size_bytes);
          entry_proto->set_src_block_id(
              static_cast<int32_t>(entry.src_block_id));
          entry_proto->set_dst_block_id(
              static_cast<int32_t>(entry.dst_block_id));
          entry_proto->set_src_stride_bytes(entry.src_stride_bytes);
          entry_proto->set_dst_stride_bytes(entry.dst_stride_bytes);
          entry_proto->set_count(entry.count);
          entry_proto->set_layer_idx(entry.layer_idx);
          entry_proto->set_pool_group(entry.pool_group);
          if (!entry.dst_peregrine_peer.empty()) {
            entry_proto->set_dst_peregrine_peer(entry.dst_peregrine_peer);
          }
        }
      };

  if (is_receiver) {
    // Receiver path: every source's schedule, keyed by the source's transfer
    // rank (the node id its pushes carry), filtered to entries targeting
    // this receiver (single-endpoint pool plans always match).
    const std::string& target_peer = plan.dst_peers.at(target);
    for (const auto& [src_unit, entries] : plan.schedules) {
      auto key_it = plan.src_schedule_keys.find(src_unit);
      if (key_it == plan.src_schedule_keys.end()) continue;
      std::vector<ScheduleEntry> filtered;
      for (const ScheduleEntry& entry : entries) {
        if (entry.dst_peer == target_peer) filtered.push_back(entry);
      }
      if (filtered.empty()) continue;
      tpu_sync::rpc::ShardPushScheduleProto schedule_proto;
      entries_to_proto(filtered, &schedule_proto);
      (*start_req.mutable_shard_push_schedules())[key_it->second] =
          schedule_proto;
    }
  } else {
    auto schedule_it = plan.schedules.find(target);
    if (schedule_it != plan.schedules.end() && !schedule_it->second.empty()) {
      tpu_sync::rpc::ShardPushScheduleProto schedule_proto;
      entries_to_proto(schedule_it->second, &schedule_proto);
      (*start_req.mutable_shard_push_schedules())[0] = schedule_proto;
    }
  }
  if (is_sender) {
    for (const auto& [unit, addrs] : plan.receiver_addrs) {
      (*start_req.mutable_receiver_addrs())[plan.dst_peers.at(unit)] = addrs;
    }
  }

  return start_req;
}

tpu_sync::rpc::ControlRequest BuildStartTransferControlRequest(
    const PoolReshardPlan& plan, const RaidenId& target) {
  tpu_sync::rpc::ControlRequest req;
  req.set_command(tpu_sync::rpc::ControlRequest::COMMAND_START_TRANSFER);
  // peers: the destination units' data endpoints (one dst, one endpoint).
  for (const RaidenId& unit : plan.dst_units) {
    req.add_peers(plan.dst_peers.at(unit));
  }
  *req.mutable_start_transfer_request() =
      BuildStartTransferForTarget(plan, target);
  return req;
}

ReshardCoordinator::ReshardCoordinator(WorkUnitDirectory* directory,
                                       RequestBlockRegistry* registry,
                                       ControlPipeClient* client,
                                       WorkerDelivery delivery,
                                       absl::Duration chain_budget)
    : directory_(directory),
      registry_(registry),
      client_(client),
      delivery_(delivery),
      chain_budget_(chain_budget) {
  CHECK(chain_budget_ > absl::ZeroDuration())
      << "chain_budget must be positive, got "
      << absl::FormatDuration(chain_budget_);
}

void ReshardCoordinator::Shutdown() { stopping_.store(true); }

// Everything a request's sub-transfers share: the decoded request, the
// metadata fetched once for the whole chain, the request uuid (registry
// claim key), the claim owner and the chain layout.
struct ReshardCoordinator::ChainContext {
  PoolReshardArgs args;
  std::vector<tpu_sync::rpc::RegisterWorkUnitRequest> src_metadata;
  std::vector<tpu_sync::rpc::RegisterWorkUnitRequest> dst_metadata;
  int64_t uuid = 0;
  const void* claim_owner = nullptr;
  SubTransferChain chain;
  // Per-tag start offsets into args.dst_device_block_ids.
  std::vector<int64_t> tag_starts;
  std::vector<int64_t> tag_counts;
  int64_t controller_start_ns = 0;
  // MonotonicNs() after which the chain is not extended (chain_budget_).
  int64_t chain_deadline_ns = 0;
};

absl::StatusOr<std::vector<tpu_sync::rpc::RegisterWorkUnitRequest>>
ReshardCoordinator::QueryRemoteMetadata(const std::string& address) {
  tpu_sync::rpc::ControlRequest req;
  req.set_command(tpu_sync::rpc::ControlRequest::COMMAND_GET_METADATA);
  auto resp = CallReshardControlPipe<tpu_sync::rpc::ControlRequest,
                                     tpu_sync::rpc::ControlResponse>(
      client_, address, req, kWorkerRpcTimeout);
  if (!resp.ok()) return resp.status();
  if (!resp->success()) {
    return absl::InternalError(
        absl::StrCat("Failed to query remote metadata: ", resp->message()));
  }
  std::vector<tpu_sync::rpc::RegisterWorkUnitRequest> metadata(
      resp->get_metadata_response().metadata().begin(),
      resp->get_metadata_response().metadata().end());
  return metadata;
}

absl::StatusOr<tpu_sync::rpc::ControlResponse>
ReshardCoordinator::SendWorkerRpc(
    const std::string& address, const tpu_sync::rpc::ControlRequest& request) {
  auto resp = CallReshardControlPipe<tpu_sync::rpc::ControlRequest,
                                     tpu_sync::rpc::ControlResponse>(
      client_, address, request, kWorkerRpcTimeout);
  if (!resp.ok()) return resp.status();
  if (!resp->success()) {
    return absl::InternalError(absl::StrCat(
        "Raiden remote native execution failed: ", resp->message()));
  }
  return resp;
}

int64_t SubPlanUuid(int64_t uuid, int32_t index) {
  if (index <= 0) return uuid;
  // splitmix64 over (uuid, index); the result stays positive so the engine
  // plan uuid satisfies the same contract as a request uuid.
  uint64_t z = static_cast<uint64_t>(uuid) +
               0x9E3779B97F4A7C15ull * static_cast<uint64_t>(index);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  z ^= z >> 31;
  const int64_t mixed = static_cast<int64_t>(z & 0x7FFFFFFFFFFFFFFFull);
  return mixed > 0 ? mixed : 1;
}

absl::StatusOr<SubTransferChain> PlanSubTransfers(const PoolReshardArgs& args) {
  SubTransferChain chain;
  const size_t num_tags = args.transfer_pool_tags.size();
  bool any_window = false;
  for (int64_t window : args.dst_window_blocks) {
    if (window < 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "dst_window_blocks must be non-negative; got ", window));
    }
    if (window > 0) any_window = true;
  }
  if (!any_window) return chain;
  if (args.dst_window_blocks.size() != num_tags) {
    return absl::InvalidArgumentError(absl::StrCat(
        "dst_window_blocks must align 1:1 with transfer_pool_tags: ",
        args.dst_window_blocks.size(), " windows for ", num_tags, " tags"));
  }
  // Per-tag destination block counts; a malformed split is left to the
  // planner's own validation (the request then plans as one transfer and
  // fails there with the canonical error).
  std::vector<int64_t> counts = args.dst_block_counts;
  if (counts.empty()) {
    if (num_tags != 1) return chain;
    counts = {static_cast<int64_t>(args.dst_device_block_ids.size())};
  } else if (counts.size() != num_tags) {
    return chain;
  }
  {
    int64_t sum = 0;
    for (int64_t count : counts) {
      if (count <= 0) return chain;
      sum += count;
    }
    if (sum != static_cast<int64_t>(args.dst_device_block_ids.size())) {
      return chain;
    }
  }
  std::vector<int32_t> windows_per_tag(num_tags, 1);
  int32_t longest = 1;
  for (size_t i = 0; i < num_tags; ++i) {
    const int64_t window = args.dst_window_blocks[i];
    if (window > 0 && counts[i] > window) {
      windows_per_tag[i] =
          static_cast<int32_t>((counts[i] + window - 1) / window);
      longest = std::max(longest, windows_per_tag[i]);
    }
  }
  // A windowed tag whose destination ids another tag also names would land
  // those ids in a different sub-transfer than the other tag's copy, so the
  // intra-plan H2D ordering of aliased arena pages (order_rank) could no
  // longer be guaranteed: such a request is never split. Unwindowed tags may
  // share ids among themselves (a GDN group's conv and ssm pools address the
  // same state block); they ride together in the last sub-transfer exactly as
  // in a single plan.
  {
    std::vector<std::set<int64_t>> ids_by_tag(num_tags);
    size_t cursor = 0;
    for (size_t i = 0; i < num_tags; ++i) {
      ids_by_tag[i].insert(args.dst_device_block_ids.begin() + cursor,
                           args.dst_device_block_ids.begin() + cursor +
                               counts[i]);
      cursor += static_cast<size_t>(counts[i]);
    }
    for (size_t i = 0; i < num_tags; ++i) {
      if (windows_per_tag[i] == 1) continue;
      for (size_t j = 0; j < num_tags; ++j) {
        if (j == i) continue;
        for (int64_t id : ids_by_tag[j]) {
          if (ids_by_tag[i].count(id) == 0) continue;
          LOG_FIRST_N(WARNING, 1)
              << "Pool reshard req_id=" << args.req_id << ": windowed tag "
              << args.transfer_pool_tags[i]
              << " shares destination block ids with tag "
              << args.transfer_pool_tags[j]
              << "; bounded-staging windows are ignored for such requests";
          return chain;
        }
      }
    }
  }
  if (longest == 1) return chain;
  chain.count = longest;
  chain.sub_plans.resize(static_cast<size_t>(longest));
  for (size_t i = 0; i < num_tags; ++i) {
    const int32_t k_i = windows_per_tag[i];
    const int32_t first = longest - k_i;
    for (int32_t w = 0; w < k_i; ++w) {
      SubTransferSlice slice;
      slice.tag_index = i;
      if (k_i == 1) {
        slice.offset = 0;
        slice.count = counts[i];
        slice.total = 0;  // whole tag, not windowed
      } else {
        const int64_t window = args.dst_window_blocks[i];
        slice.offset = static_cast<int64_t>(w) * window;
        slice.count = std::min(window, counts[i] - slice.offset);
        slice.total = counts[i];
      }
      chain.sub_plans[static_cast<size_t>(first + w)].push_back(slice);
    }
  }
  return chain;
}

absl::Status ReshardCoordinator::StartPoolReshard(const PoolReshardArgs& args,
                                                  bool* released) {
  const bool rollback = RollbackFailedTransfersEnabled();
  // No receiver is prepared yet, so a failure leaves nothing behind.
  *released = rollback;
  // _start_pool_reshard_transfer's synchronous validation.
  if (args.src_units.empty()) {
    return absl::InvalidArgumentError("src_units must not be empty");
  }
  if (args.dst_units.empty()) {
    return absl::InvalidArgumentError("dst_units must not be empty");
  }
  if (args.req_id.empty()) {
    return absl::InvalidArgumentError(
        "req_id must not be empty for pool resharding");
  }
  if (!args.has_dst_device_block_ids) {
    return absl::InvalidArgumentError(
        "dst_device_block_ids are required for pool resharding");
  }
  const int64_t num_tokens = args.num_tokens.value_or(0);
  if (num_tokens < 0) {
    return absl::InvalidArgumentError(
        "num_tokens must be non-negative for pool resharding");
  }
  if (args.transfer_pool_tags.empty()) {
    return absl::InvalidArgumentError(
        "transfer_pool_tags must name the pools to move for pool "
        "resharding");
  }
  if (!args.use_block_chunks) {
    return absl::InvalidArgumentError(
        "Pool resharding requires use_block_chunks=true");
  }
  if (args.dst_mem_type != tpu_sync::rpc::MEMORY_TYPE_HBM) {
    return absl::InvalidArgumentError(
        "Pool resharding requires dst_mem_type=HBM");
  }
  if (args.parallelism.has_value() && *args.parallelism <= 0) {
    return absl::InvalidArgumentError("parallelism must be positive");
  }

  {
    absl::MutexLock lock(status_mu_);
    transfer_status_[args.req_id] = Status::kInProgress;
    ++calls_in_flight_;
  }
  bool chain_failed = false;
  absl::Status status =
      ExecutePoolReshard(args, &chain_failed, rollback ? released : nullptr);
  // A chained request stays kInProgress until its last sub-transfer has been
  // dispatched, which is also when this call returns.
  {
    absl::MutexLock lock(status_mu_);
    transfer_status_[args.req_id] =
        (status.ok() && !chain_failed) ? Status::kCompleted : Status::kFailed;
    --calls_in_flight_;
  }
  if (status.ok()) *released = false;
  return status;
}

absl::Status ReshardCoordinator::ExecutePoolReshard(const PoolReshardArgs& args,
                                                    bool* chain_failed,
                                                    bool* released) {
  *chain_failed = false;
  if (!args.is_sender) {
    return absl::InvalidArgumentError(
        "Pool reshard coordination must target the source controller: "
        "the consumer coordinates with src_controller_address directly "
        "(the destination-side relay is retired)");
  }

  const int64_t controller_start_ns = MonotonicNs();

  auto src_metadata = directory_->LocalMetadata(args.src_units);
  if (!src_metadata.ok()) return src_metadata.status();
  std::vector<tpu_sync::rpc::RegisterWorkUnitRequest> dst_metadata;
  if (!args.dst_controller_address.empty()) {
    auto remote = QueryRemoteMetadata(args.dst_controller_address);
    if (!remote.ok()) return remote.status();
    dst_metadata = *std::move(remote);
  } else {
    auto local = directory_->LocalMetadata(args.dst_units);
    if (!local.ok()) return local.status();
    dst_metadata = *std::move(local);
  }

  int64_t uuid = args.uuid;
  if (uuid <= 0) {
    // Python: random.randint(1, 2**63 - 1) when the wire carries no uuid.
    absl::BitGen gen;
    uuid = absl::Uniform<int64_t>(gen, 1, std::numeric_limits<int64_t>::max());
  }

  auto chain = PlanSubTransfers(args);
  if (!chain.ok()) return chain.status();

  // _build_pool_reshard_plan: claim under a unique owner; abandon on any
  // planning failure. Every sub-transfer of the request plans under this
  // one owner, so the registry sees one claim for the whole chain.
  static std::atomic<uintptr_t> claim_counter{1};
  const void* claim_owner =
      reinterpret_cast<const void*>(claim_counter.fetch_add(1));

  auto ctx = std::make_shared<ChainContext>();
  ctx->args = args;
  ctx->src_metadata = *std::move(src_metadata);
  ctx->dst_metadata = std::move(dst_metadata);
  ctx->uuid = uuid;
  ctx->claim_owner = claim_owner;
  ctx->chain = *std::move(chain);
  ctx->controller_start_ns = controller_start_ns;
  // absl::Time arithmetic saturates, so the deadline of an infinite (or huge)
  // budget is the int64 maximum instead of a sum wrapped into the past.
  ctx->chain_deadline_ns = absl::ToUnixNanos(
      absl::FromUnixNanos(controller_start_ns) + chain_budget_);
  if (ctx->chain.count > 1) {
    // Chained requests have validated per-tag counts (PlanSubTransfers).
    std::vector<int64_t> counts = args.dst_block_counts;
    if (counts.empty()) {
      counts = {static_cast<int64_t>(args.dst_device_block_ids.size())};
    }
    int64_t cursor = 0;
    for (int64_t count : counts) {
      ctx->tag_starts.push_back(cursor);
      ctx->tag_counts.push_back(count);
      cursor += count;
    }
  }

  absl::Status first = RunSubPlan(ctx, 0, released);
  if (!first.ok()) return first;
  if (ctx->chain.count == 1) return absl::OkStatus();

  // The rest of the chain runs before the call returns (see the class
  // comment). A failure from here on does not fail the call: sub-transfer 0
  // is dispatched, so the request settles through its receivers' and
  // senders' sub-plan chain deadline.
  for (int32_t index = 1; index < ctx->chain.count; ++index) {
    if (stopping_.load()) {
      LOG(WARNING) << "Pool reshard sub-transfer chain for req_id="
                   << args.req_id << " abandoned at sub-plan " << index
                   << " of " << ctx->chain.count
                   << ": coordinator shutting down";
      *chain_failed = true;
      break;
    }
    if (MonotonicNs() >= ctx->chain_deadline_ns) {
      LOG(ERROR) << "Pool reshard sub-transfer chain for req_id=" << args.req_id
                 << " uuid=" << ctx->uuid << " abandoned at sub-plan " << index
                 << " of " << ctx->chain.count << ": its budget of "
                 << absl::FormatDuration(chain_budget_) << " is spent";
      *chain_failed = true;
      break;
    }
    absl::Status status = RunSubPlan(ctx, index);
    if (!status.ok()) {
      LOG(ERROR) << "Pool reshard sub-transfer " << index << " of "
                 << ctx->chain.count << " failed for req_id=" << args.req_id
                 << " uuid=" << ctx->uuid << ": " << status
                 << " (the request's receivers and senders settle through "
                    "their sub-plan chain deadline)";
      *chain_failed = true;
      break;
    }
  }
  return absl::OkStatus();
}

void ReshardCoordinator::WaitForSubTransferChains() {
  absl::MutexLock lock(status_mu_);
  auto no_call_running = [this]() ABSL_EXCLUSIVE_LOCKS_REQUIRED(status_mu_) {
    return calls_in_flight_ == 0;
  };
  status_mu_.Await(absl::Condition(&no_call_running));
}

namespace {

// A receiver arm refused because the destination's bounded staging arena is
// still held by earlier sub-transfers: the lease wait timed out. Chained
// sub-transfers retry such arms (the arena frees as the chain drains).
bool ArmRefusedForBusyStaging(const absl::Status& status) {
  return absl::StrContains(status.message(), "pool staging:") &&
         absl::StrContains(status.message(), "waited");
}

// Arm attempts per chained sub-transfer before the chain gives up: each
// refused attempt already waited the receiver's lease timeout.
constexpr int kChainArmAttempts = 12;

}  // namespace

bool ReshardCoordinator::CancelUnits(const PoolReshardPlan& plan,
                                     const std::vector<RaidenId>& units,
                                     bool is_sender) {
  tpu_sync::rpc::ControlRequest request;
  request.set_command(tpu_sync::rpc::ControlRequest::COMMAND_CANCEL_TRANSFER);
  request.mutable_cancel_transfer_request()->set_uuid(plan.uuid);
  request.mutable_cancel_transfer_request()->set_is_sender(is_sender);

  const absl::Time deadline = absl::Now() + kRollbackTimeout;
  // One byte per unit: each thread writes its own slot.
  std::vector<char> settled(units.size(), 0);
  std::vector<std::thread> cancellers;
  cancellers.reserve(units.size());
  for (size_t i = 0; i < units.size(); ++i) {
    cancellers.emplace_back([this, &plan, &units, &request, &settled, i,
                             is_sender, deadline]() {
      auto addr_it = plan.worker_rpc_addresses.find(units[i]);
      if (addr_it == plan.worker_rpc_addresses.end()) {
        // No address: the prepare was never sent to this unit.
        settled[i] = 1;
        return;
      }
      while (true) {
        const absl::Duration budget =
            std::max(deadline - absl::Now(), absl::Seconds(1));
        auto reply = CallReshardControlPipe<tpu_sync::rpc::ControlRequest,
                                            tpu_sync::rpc::ControlResponse>(
            client_, addr_it->second, request, budget, budget);
        const bool answered = reply.ok() && reply->success();
        if (answered && reply->cancel_settled()) {
          settled[i] = 1;
          return;
        }
        // Answered but not settled: a push or copy is still in flight, so
        // ask again until the deadline.
        if (!answered || absl::Now() >= deadline) {
          const std::string why =
              answered ? "still in flight"
                       : reply.ok() ? reply->message()
                                    : std::string(reply.status().message());
          LOG(ERROR) << "Pool reshard rollback for req_id=" << plan.req_id
                     << " uuid=" << plan.uuid
                     << (is_sender ? ": sender " : ": receiver ")
                     << PythonRepr(units[i]) << " is not confirmed: " << why;
          return;
        }
        absl::SleepFor(kRollbackPollInterval);
      }
    });
  }
  for (std::thread& t : cancellers) t.join();
  return std::all_of(settled.begin(), settled.end(),
                     [](char unit_settled) { return unit_settled != 0; });
}

absl::Status ReshardCoordinator::RunSubPlan(
    const std::shared_ptr<ChainContext>& ctx, int32_t index, bool* released) {
  const PoolReshardArgs& args = ctx->args;
  const int64_t uuid = ctx->uuid;
  const bool chained = ctx->chain.count > 1;
  const int64_t sub_plan_start_ns = MonotonicNs();
  const int64_t controller_start_ns =
      index == 0 ? ctx->controller_start_ns : sub_plan_start_ns;
  const int64_t plan_build_start_ns = sub_plan_start_ns;

  PlanRequest plan_request;
  plan_request.src_units = args.src_units;
  plan_request.dst_units = args.dst_units;
  plan_request.src_metadata = ctx->src_metadata;
  plan_request.dst_metadata = ctx->dst_metadata;
  plan_request.req_id = args.req_id;
  plan_request.uuid = uuid;
  plan_request.num_tokens = args.num_tokens.value_or(0);
  plan_request.parallelism = args.parallelism;
  if (!chained) {
    plan_request.dst_device_block_ids = args.dst_device_block_ids;
    plan_request.transfer_pool_tags = args.transfer_pool_tags;
    plan_request.dst_block_counts = args.dst_block_counts;
    plan_request.dst_skip_bytes = args.dst_skip_bytes;
  } else {
    plan_request.plan_uuid = SubPlanUuid(uuid, index);
    for (const SubTransferSlice& slice :
         ctx->chain.sub_plans[static_cast<size_t>(index)]) {
      const int64_t start = ctx->tag_starts[slice.tag_index] + slice.offset;
      plan_request.dst_device_block_ids.insert(
          plan_request.dst_device_block_ids.end(),
          args.dst_device_block_ids.begin() + start,
          args.dst_device_block_ids.begin() + start + slice.count);
      plan_request.transfer_pool_tags.push_back(
          args.transfer_pool_tags[slice.tag_index]);
      plan_request.dst_block_counts.push_back(slice.count);
      plan_request.dst_skip_bytes.push_back(
          slice.tag_index < args.dst_skip_bytes.size()
              ? args.dst_skip_bytes[slice.tag_index]
              : 0);
      plan_request.dst_window_offset_blocks.push_back(slice.offset);
      plan_request.dst_window_total_blocks.push_back(slice.total);
    }
  }

  auto plan_or = BuildPoolReshardPlan(plan_request, registry_, ctx->claim_owner);
  if (!plan_or.ok()) {
    if (index == 0) registry_->AbandonClaim(args.req_id, uuid, ctx->claim_owner);
    return plan_or.status();
  }
  PoolReshardPlan& plan = *plan_or;
  plan.skip_d2h = args.skip_d2h;
  if (chained) {
    plan.sub_plan_index = index;
    plan.sub_plan_count = ctx->chain.count;
    plan.root_uuid = uuid;
  }
  const int64_t plan_build_end_ns = MonotonicNs();

  // Receivers must be armed before any sender can put bytes on the wire.
  // Multi-destination plans arm every receiver concurrently and join
  // before dispatching senders. A chained sub-transfer's arm may find the
  // receiver's staging arena still held by its predecessors; such a
  // refusal is retried per destination until the arena drains.
  const int64_t receiver_arm_start_ns = MonotonicNs();
  // Receivers may be prepared from here on.
  if (released != nullptr) *released = false;
  {
    std::vector<absl::Status> arm_status(plan.dst_units.size());
    // One byte per destination (std::vector<bool> packs bits, which the
    // concurrent armer threads could not write independently).
    std::vector<char> armed(plan.dst_units.size(), 0);
    std::vector<tpu_sync::rpc::ControlResponse> arm_replies(
        plan.dst_units.size());
    const int attempts = index == 0 ? 1 : kChainArmAttempts;
    for (int attempt = 0; attempt < attempts; ++attempt) {
      std::vector<std::thread> armers;
      armers.reserve(plan.dst_units.size());
      for (size_t i = 0; i < plan.dst_units.size(); ++i) {
        if (armed[i]) continue;
        const RaidenId& unit = plan.dst_units[i];
        armers.emplace_back(
            [this, &plan, &arm_status, &arm_replies, &armed, i, unit]() {
              auto addr_it = plan.worker_rpc_addresses.find(unit);
              if (addr_it == plan.worker_rpc_addresses.end()) {
                arm_status[i] = absl::InternalError(absl::StrCat(
                    "No control endpoint recorded for ", PythonRepr(unit)));
                return;
              }
              absl::StatusOr<tpu_sync::rpc::ControlResponse> reply =
                  SendWorkerRpc(addr_it->second,
                                BuildStartTransferControlRequest(plan, unit));
              if (!reply.ok()) {
                arm_status[i] = reply.status();
                return;
              }
              arm_status[i] = absl::OkStatus();
              arm_replies[i] = *std::move(reply);
              armed[i] = 1;
            });
      }
      for (std::thread& t : armers) t.join();
      bool retry = false;
      for (size_t i = 0; i < plan.dst_units.size(); ++i) {
        if (armed[i]) continue;
        if (attempt + 1 < attempts && ArmRefusedForBusyStaging(arm_status[i]) &&
            !stopping_.load() && MonotonicNs() < ctx->chain_deadline_ns) {
          retry = true;
          continue;
        }
        if (index == 0) {
          registry_->AbandonClaim(args.req_id, uuid, ctx->claim_owner);
        }
        if (released != nullptr) {
          // Still claimed without this coordination's claim: the request is
          // coordinated twice, and a worker may hold the other one's receive.
          const bool coordinated_twice =
              registry_->Status({{args.req_id, uuid}})[0] ==
              RequestBlockRegistry::RequestBlockStatus::kClaimed;
          // Cancel what this prepare may have reached; when coordinated twice,
          // only what it prepared itself.
          std::vector<RaidenId> contacted;
          for (size_t j = 0; j < plan.dst_units.size(); ++j) {
            if (armed[j] || (!coordinated_twice &&
                             !IsControlPipeNotSent(arm_status[j]))) {
              contacted.push_back(plan.dst_units[j]);
            }
          }
          *released = CancelUnits(plan, contacted, /*is_sender=*/false) &&
                      !coordinated_twice;
        }
        return arm_status[i];
      }
      if (!retry) break;
      LOG(INFO) << "Pool reshard sub-transfer " << index << " of "
                << ctx->chain.count << " for req_id=" << args.req_id
                << ": receiver staging arena busy, re-arming (attempt "
                << attempt + 2 << " of " << attempts << ")";
    }
    // Each receiver reports its pool addresses in its arm reply; when
    // forwarding is enabled, senders look them up by the receiver's data
    // endpoint. Otherwise plan.receiver_addrs stays empty and senders fall
    // back to receiver-resolved addressing (raddr = nullptr).
    if (ForwardReceiverAddrsEnabled()) {
      for (size_t i = 0; i < plan.dst_units.size(); ++i) {
        if (arm_replies[i].receiver_pool_addrs().empty()) continue;
        *plan.receiver_addrs[plan.dst_units[i]].mutable_pools() =
            arm_replies[i].receiver_pool_addrs();
      }
    }
  }
  const int64_t receiver_arm_ack_ns = MonotonicNs();

  // Dispatch the senders in parallel, joining before the RPC returns
  // (Python gathers the same fan-out on its per-connection event loop).
  const int64_t sender_dispatch_ns = MonotonicNs();
  std::vector<absl::Status> sender_status(plan.src_units.size());
  // One byte per sender: its start was never sent.
  std::vector<char> never_sent(plan.src_units.size(), 0);
  if (delivery_.mode == WorkerDelivery::Mode::kController) {
    if (delivery_.controller == nullptr) {
      if (index == 0) {
        registry_->AbandonClaim(args.req_id, uuid, ctx->claim_owner);
      }
      return absl::InternalError(
          "WorkerDelivery::Mode::kController requires a non-null controller");
    }
    // Senders route via the local controller's persistent WorkerService
    // channels. Workers are registered as "worker_<schedule_key>" (where
    // schedule_key matches the shard_id the worker was initialized with).
    std::vector<tsl::Future<::tpu_sync::proto::TransferProgramResponse>>
        futures;
    futures.reserve(plan.src_units.size());
    // src_units index of each future.
    std::vector<size_t> dispatched;
    for (size_t i = 0; i < plan.src_units.size(); ++i) {
      const RaidenId& unit = plan.src_units[i];
      auto key_it = plan.src_schedule_keys.find(unit);
      if (key_it == plan.src_schedule_keys.end()) {
        sender_status[i] = absl::InternalError(absl::StrCat(
            "No schedule key assigned for ", PythonRepr(unit)));
        never_sent[i] = 1;
        continue;
      }
      const std::string worker_id = absl::StrCat("worker_", key_it->second);
      auto compiled =
          core::CompileStartTransfer(BuildStartTransferForTarget(plan, unit));
      if (!compiled.ok()) {
        sender_status[i] = compiled.status();
        never_sent[i] = 1;
        continue;
      }
      dispatched.push_back(i);
      futures.push_back(
          delivery_.controller->SubmitTransferProgram(worker_id, *compiled));
    }
    for (size_t k = 0; k < futures.size(); ++k) {
      const size_t i = dispatched[k];
      auto resp = futures[k].Await();
      if (!resp.ok()) {
        sender_status[i] = resp.status();
      } else if (!resp->success()) {
        sender_status[i] = absl::InternalError(absl::StrCat(
            "Raiden remote native execution failed: ", resp->message()));
      }
    }
  } else {
    std::vector<std::thread> senders;
    senders.reserve(plan.src_units.size());
    for (size_t i = 0; i < plan.src_units.size(); ++i) {
      const RaidenId& unit = plan.src_units[i];
      senders.emplace_back([this, &plan, &sender_status, &never_sent, i,
                            unit]() {
        auto addr_it = plan.worker_rpc_addresses.find(unit);
        if (addr_it == plan.worker_rpc_addresses.end()) {
          sender_status[i] = absl::InternalError(absl::StrCat(
              "No control endpoint recorded for ", PythonRepr(unit)));
          return;
        }
        sender_status[i] =
            SendWorkerRpc(addr_it->second,
                          BuildStartTransferControlRequest(plan, unit))
                .status();
        never_sent[i] = IsControlPipeNotSent(sender_status[i]);
      });
    }
    for (std::thread& t : senders) t.join();
  }
  const int64_t sender_dispatch_end_ns = MonotonicNs();
  for (const absl::Status& status : sender_status) {
    if (!status.ok()) {
      if (released != nullptr) {
        *released = CancelUnits(plan, plan.dst_units, /*is_sender=*/false);
        // Stop the senders this dispatch may have reached. When the request
        // is coordinated twice, only those that accepted its start: a send on
        // another sender may belong to the other coordination.
        const bool coordinated_twice =
            registry_->ClaimIsShared(args.req_id, uuid, ctx->claim_owner);
        std::vector<RaidenId> started;
        for (size_t j = 0; j < plan.src_units.size(); ++j) {
          if (sender_status[j].ok() || (!coordinated_twice && !never_sent[j])) {
            started.push_back(plan.src_units[j]);
          }
        }
        // They may still read the source blocks the claim protects, so it
        // goes only once every one of them has stopped. When coordinated
        // twice, not every sender was asked, so the claim stays.
        if (CancelUnits(plan, started, /*is_sender=*/true) &&
            (coordinated_twice ||
             !registry_->CancelClaim(args.req_id, uuid, ctx->claim_owner))) {
          LOG(ERROR) << "Pool reshard rollback for req_id=" << args.req_id
                     << " uuid=" << uuid << ": the claim is not cancelled, "
                     << "another coordination holds it or it is already gone";
        }
      }
      return status;
    }
  }

  // Milestone event (D5): schema-identical JSON line on stderr,
  // sort_keys=True ordering. Chained sub-transfers add their chain
  // position; a single-plan request's event is unchanged.
  std::vector<std::string> sorted_tags(plan_request.transfer_pool_tags.begin(),
                                       plan_request.transfer_pool_tags.end());
  std::sort(sorted_tags.begin(), sorted_tags.end());
  sorted_tags.erase(std::unique(sorted_tags.begin(), sorted_tags.end()),
                    sorted_tags.end());
  std::string tags_json;
  for (size_t i = 0; i < sorted_tags.size(); ++i) {
    absl::StrAppend(&tags_json, i ? ", " : "", "\"", JsonEscape(sorted_tags[i]),
                    "\"");
  }
  std::string skipped_json;
  {
    bool first = true;
    for (const auto& [tag, count] : plan.skipped_pool_counts) {
      absl::StrAppend(&skipped_json, first ? "" : ", ", "\"", JsonEscape(tag),
                      "\": ", count);
      first = false;
    }
  }
  std::string chain_json;
  if (chained) {
    chain_json = absl::StrCat(", \"sub_plan_count\": ", ctx->chain.count,
                              ", \"sub_plan_index\": ", index);
  }
  const std::string event = absl::StrCat(
      "{\"active_source_ranks\": ", plan.src_units.size(),
      ", \"controller_total_ms\": ",
      JsonFloat((sender_dispatch_end_ns - controller_start_ns) / 1e6),
      ", \"destination_pages\": ", plan.expected_block_count,
      ", \"destination_units\": ", plan.dst_units.size(),
      ", \"event\": \"raiden_pool_reshard_senders_dispatched\"",
      ", \"expected_pushes_per_pool\": ", plan.expected_pushes_per_pool,
      ", \"num_tokens\": ", plan.num_tokens, ", \"plan_build_ms\": ",
      JsonFloat((plan_build_end_ns - plan_build_start_ns) / 1e6),
      ", \"receiver_arm_ack_monotonic_ns\": ", receiver_arm_ack_ns,
      ", \"receiver_arm_rpc_ms\": ",
      JsonFloat((receiver_arm_ack_ns - receiver_arm_start_ns) / 1e6),
      ", \"receiver_armed_before_sender_dispatch\": true", ", \"req_id\": \"",
      JsonEscape(plan.req_id), "\"",
      ", \"sender_dispatch_monotonic_ns\": ", sender_dispatch_ns,
      ", \"sender_dispatch_ms\": ",
      JsonFloat((sender_dispatch_end_ns - sender_dispatch_ns) / 1e6),
      ", \"skipped_pool_counts\": {", skipped_json, "}", chain_json,
      ", \"transfer_pool_tags\": [", tags_json, "]",
      ", \"transferred_pools\": ", plan.transfer_pool_indices.size(),
      ", \"uuid\": ", plan.uuid, "}");
  std::fprintf(stderr, "%s\n", event.c_str());
  std::fflush(stderr);
  return absl::OkStatus();
}

ReshardCoordinator::Status ReshardCoordinator::GetTransferStatus(
    const std::string& req_id) const {
  absl::MutexLock lock(status_mu_);
  auto it = transfer_status_.find(req_id);
  if (it == transfer_status_.end()) return Status::kNotStarted;
  return it->second;
}

}  // namespace reshard
}  // namespace kv_cache
}  // namespace tpu_raiden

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

// Regression tests for multi-rank bounded-staging deadlocks in windowed KV
// sub-transfer chains, wired against real KVCacheManagerBase bounded staging
// leases (no TPU required).
//
// With windowed pool-reshard chains running inline inside the coordination RPC,
// a single serial Decode submitter never overlaps receiver arming across
// requests, so TP2 (staging_leases=1) and TP4 (staging_leases=2) windowed
// workloads complete without staging deadlocks or leaked leases. If
// coordination regresses to returning early before all sub-plans are armed
// while arming destination ranks concurrently without a cross-rank order, the
// bounded scheduling hooks induce the cross-rank staging cycle and fail these
// tests.

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "absl/base/thread_annotations.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/synchronization/notification.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "tpu_sync/common/control_pipe/control_pipe_client.h"
#include "tpu_sync/common/control_pipe/control_pipe_types.h"
#include "tpu_sync/common/raiden_id.h"
#include "tpu_sync/kv_cache/kv_cache_manager_base.h"
#include "tpu_sync/kv_cache/pool_layout.h"
#include "tpu_sync/kv_cache/reshard/declaration_types.h"
#include "tpu_sync/kv_cache/reshard/reshard_coordinator.h"
#include "tpu_sync/kv_cache/reshard/reshard_service.h"
#include "tpu_sync/proto/control_pipe.pb.h"
#include "tpu_sync/rpc/controller_service.pb.h"
#include "tpu_sync/rpc/raiden_service.pb.h"

namespace tpu_raiden {
namespace kv_cache {
namespace reshard {
namespace {

using ::tpu_sync::rpc::ControllerRequest;
using ::tpu_sync::rpc::ControllerResponse;
using ::tpu_sync::rpc::ControlRequest;
using ::tpu_sync::rpc::ControlResponse;

constexpr int64_t kBlockStrideBytes = 1024;
constexpr int64_t kNumDeviceBlocks = 32;
constexpr char kRollbackEnvVar[] = "TPU_RAIDEN_ROLLBACK_FAILED_TRANSFERS";

// Bounded scheduling-rendezvous windows: if coordination regresses to
// overlapping cross-rank arming, racing arm threads arrive in < 1 ms and enter
// the deadlock cycle within these windows; under inline chain execution (or
// canonical rank-ordered arming), waiting threads pass the timeout without
// hanging the harness.
constexpr absl::Duration kArmRendezvousTimeout = absl::Milliseconds(50);
constexpr absl::Duration kChainReleaseTimeout = absl::Seconds(1);

// Strictly > kArmRendezvousTimeout with headroom for TSan/loaded hosts so a
// single non-deadlocking holder waiting up to 50 ms on a hook never hits a
// spurious lease timeout, while adding 0 ms to passing runs.
constexpr absl::Duration kDeadlockLeaseTimeout = absl::Seconds(1);
constexpr absl::Duration kControlLeaseTimeout = absl::Seconds(2);
constexpr absl::Duration kControlDrainDelay = absl::Milliseconds(15);

absl::string_view StatusName(ReshardCoordinator::Status status) {
  static constexpr std::array<absl::string_view, 5> kNames = {
      "kUnknown", "kNotStarted", "kInProgress", "kCompleted", "kFailed"};
  const int idx = static_cast<int>(status);
  return (idx >= 1 && idx <= 4) ? kNames[idx] : kNames[0];
}

class ScopedEnvVar {
 public:
  ScopedEnvVar(const char* name, std::optional<std::string> value)
      : name_(name) {
    if (const char* prev = std::getenv(name_)) previous_ = prev;
    Apply(value);
  }
  ScopedEnvVar(const ScopedEnvVar&) = delete;
  ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;
  ~ScopedEnvVar() { Apply(previous_); }

 private:
  void Apply(const std::optional<std::string>& value) {
    if (value.has_value()) {
      setenv(name_, value->c_str(), /*overwrite=*/1);
    } else {
      unsetenv(name_);
    }
  }

  const char* name_;
  std::optional<std::string> previous_;
};

RaidenId MakeUnit(std::string job_name, int replica) {
  return RaidenId{.job_name = std::move(job_name),
                  .job_replica_id = absl::StrCat(replica),
                  .data_name = "kv_cache",
                  .data_replica_idx = 0};
}

std::string DecodeControlAddr(int tp_rank) {
  return absl::StrCat("10.0.0.2:", 9600 + tp_rank);
}

tpu_sync::rpc::PoolSpecProto MakePoolProto(absl::string_view tag) {
  tpu_sync::rpc::PoolSpecProto pool;
  pool.set_tag(std::string(tag));
  pool.set_storage_index(0);
  pool.set_base_offset_bytes(0);
  pool.set_block_stride_bytes(kBlockStrideBytes);
  pool.set_num_blocks(kNumDeviceBlocks);
  pool.set_dtype_tag("uint8");
  auto* region = pool.add_regions();
  region->set_name("live");
  region->set_offset_bytes(0);
  region->set_stride_bytes(kBlockStrideBytes);
  region->set_unit_bytes(kBlockStrideBytes);
  region->set_num_units(1);
  region->set_units_per_stride(1);
  return pool;
}

// Host-only KVCacheManagerBase with device-backed storage 0, matching
// pool_staging_test.cc's StagingTestManager (no TPU needed).
class StagingReceiverRank : public KVCacheManagerBase {
 public:
  StagingReceiverRank()
      : KVCacheManagerBase(/*num_layers=*/1, /*num_shards=*/1,
                           /*slice_byte_size=*/kBlockStrideBytes,
                           /*local_port=*/std::nullopt, /*host_blocks=*/1,
                           /*parallelism=*/1) {}

  absl::Status Init(int64_t blocks_per_request, int64_t staging_leases) {
    buffer_holds_.resize(1);
    buffer_holds_[0].holds.resize(1);
    buffer_holds_[0].physical_size = kBlockStrideBytes * kNumDeviceBlocks;
    major_dim_size_ = 1;
    layers_[0].shards[0].device_size = kBlockStrideBytes * kNumDeviceBlocks;
    PoolSpec spec{
        .tag = "fa",
        .storage_index = 0,
        .base_offset_bytes = 0,
        .block_stride_bytes = kBlockStrideBytes,
        .num_blocks = kNumDeviceBlocks,
        .regions = {RegionSpec{.name = "live",
                               .offset_bytes = 0,
                               .stride_bytes = kBlockStrideBytes,
                               .unit_bytes = kBlockStrideBytes,
                               .num_units = 1,
                               .units_per_stride = 1}},
        .dtype_tag = "uint8",
        .staging_blocks_per_request = blocks_per_request,
    };
    return RegisterPools({std::move(spec)}, staging_leases);
  }

  int64_t FreeSlots() const { return PoolStagingSummary()[0].free_slots; }
  int64_t NumSlots() const { return PoolStagingSummary()[0].num_slots; }
};

// Routes ReshardCoordinator worker RPCs to real per-rank KVCacheManagerBase
// bounded staging arenas. Receiver arms call AcquirePoolStagingLease; cancels
// release the rank's lease and tombstone (dst_rank, plan_uuid) so re-arming a
// cancelled UUID is refused just like
// KVCacheManagerWithTransfer::PoolReshardRegisterRecv.
//
// Harness simplifications vs. full worker sessions:
//   - Single bounded storage (storage 0) per decode rank.
//   - Sender dispatch releases all ranks together instead of per-rank on H2D.
//   - No receive-session deadline (models an unbounded session timeout) and no
//     SubPlanChainProgress terminal-failure bookkeeping on receiver cancel.
//   - Fixed per-arm lease_timeout_ regardless of future coordinator wait hints.
class MultiRankStagingTransport final : public ControlPipeClient {
 public:
  struct ArmEvent {
    int dst_rank = -1;
    std::string req_id;
    int64_t plan_uuid = 0;
    int32_t sub_plan_index = 0;
  };

  explicit MultiRankStagingTransport(
      absl::Duration lease_timeout,
      absl::Duration transfer_drain_delay = absl::ZeroDuration())
      : lease_timeout_(lease_timeout),
        transfer_drain_delay_(transfer_drain_delay) {}

  ~MultiRankStagingTransport() override { WaitForPendingDrains(); }

  absl::Status Init(int num_dst, int64_t blocks_per_lease,
                    int64_t staging_leases) {
    ranks_.reserve(num_dst);
    for (int i = 0; i < num_dst; ++i) {
      auto rank = std::make_unique<StagingReceiverRank>();
      ABSL_RETURN_IF_ERROR(rank->Init(blocks_per_lease, staging_leases));
      ranks_.push_back(std::move(rank));
      rank_by_addr_[DecodeControlAddr(i)] = i;
    }
    return absl::OkStatus();
  }

  void WaitForPendingDrains() {
    std::vector<std::thread> threads;
    {
      absl::MutexLock lock(mu_);
      threads.swap(drain_threads_);
    }
    for (std::thread& t : threads) {
      if (t.joinable()) t.join();
    }
  }

  // Optional scheduling hooks controlling ONLY thread arrival order (never
  // altering lease semantics or faking errors). Configure before coordination.
  std::function<void(const ArmEvent&)> before_arm;
  std::function<void(const ArmEvent&, const absl::Status&)> after_arm;

  absl::StatusOr<control_pipe::proto::ControlResponseEnvelope> SendRaw(
      absl::string_view endpoint,
      const control_pipe::proto::ControlEnvelope& envelope,
      absl::Duration /*timeout*/) override {
    ControlRequest req;
    if (!req.ParseFromString(envelope.payload())) {
      return absl::InvalidArgumentError(
          absl::StrCat("Failed to parse ControlRequest for ", endpoint));
    }

    if (req.command() == ControlRequest::COMMAND_CANCEL_TRANSFER) {
      const auto& cancel = req.cancel_transfer_request();
      if (!cancel.is_sender()) {
        ABSL_ASSIGN_OR_RETURN(const int dst_rank, ResolveDstRank(endpoint));
        const uint64_t plan_uuid = static_cast<uint64_t>(cancel.uuid());
        {
          absl::MutexLock lock(mu_);
          cancelled_recv_uuids_.insert({dst_rank, plan_uuid});
          ++receiver_cancels_;
        }
        ranks_[dst_rank]->ReleasePoolStagingLeases(plan_uuid);
      }
      return MakeReply(envelope, /*success=*/true, /*message=*/"",
                       /*cancel_settled=*/true);
    }

    if (req.command() != ControlRequest::COMMAND_START_TRANSFER) {
      return absl::InvalidArgumentError(
          absl::StrCat("Unexpected ControlRequest command ", req.command(),
                       " for endpoint ", endpoint));
    }
    const auto& start = req.start_transfer_request();
    const uint64_t plan_uuid = static_cast<uint64_t>(start.uuid());
    if (!start.is_sender()) {
      ABSL_ASSIGN_OR_RETURN(const int dst_rank, ResolveDstRank(endpoint));
      {
        absl::MutexLock lock(mu_);
        if (cancelled_recv_uuids_.count({dst_rank, plan_uuid}) > 0) {
          return MakeReply(
              envelope, /*success=*/false,
              absl::StrCat("pool reshard recv UUID was cancelled: ",
                           plan_uuid));
        }
      }
      ArmEvent ev{.dst_rank = dst_rank,
                  .req_id = start.req_id(),
                  .plan_uuid = start.uuid(),
                  .sub_plan_index = start.sub_plan_index()};
      if (before_arm) before_arm(ev);

      std::vector<int64_t> dst_blocks;
      for (const auto& group : start.pool_groups()) {
        dst_blocks.insert(dst_blocks.end(),
                          group.dst_device_block_ids().begin(),
                          group.dst_device_block_ids().end());
      }
      absl::Status status = ranks_[dst_rank]->AcquirePoolStagingLease(
          plan_uuid, /*storage_idx=*/0, dst_blocks, lease_timeout_);

      if (after_arm) after_arm(ev, status);
      if (!status.ok()) {
        absl::MutexLock lock(mu_);
        ++busy_refusals_;
      }
      return MakeReply(envelope, status.ok(),
                       status.ok() ? "" : std::string(status.message()));
    }

    if (transfer_drain_delay_ == absl::ZeroDuration()) {
      ReleaseAllRanks(plan_uuid);
    } else {
      absl::MutexLock lock(mu_);
      drain_threads_.emplace_back([this, plan_uuid]() {
        absl::SleepFor(transfer_drain_delay_);
        ReleaseAllRanks(plan_uuid);
      });
    }
    return MakeReply(envelope, /*success=*/true);
  }

  ControlPipeBackendType backend_type() const override {
    return ControlPipeBackendType::kTcp;
  }

  const StagingReceiverRank& rank(int idx) const { return *ranks_.at(idx); }
  int busy_refusals() const {
    absl::MutexLock lock(mu_);
    return busy_refusals_;
  }
  int receiver_cancel_count() const {
    absl::MutexLock lock(mu_);
    return receiver_cancels_;
  }

 private:
  absl::StatusOr<int> ResolveDstRank(absl::string_view endpoint) const {
    auto it = rank_by_addr_.find(std::string(endpoint));
    if (it == rank_by_addr_.end()) {
      return absl::NotFoundError(
          absl::StrCat("Unknown destination endpoint: ", endpoint));
    }
    return it->second;
  }

  static control_pipe::proto::ControlResponseEnvelope MakeReply(
      const control_pipe::proto::ControlEnvelope& envelope, bool success,
      absl::string_view message = "", bool cancel_settled = false) {
    ControlResponse reply;
    reply.set_success(success);
    if (!message.empty()) reply.set_message(std::string(message));
    if (cancel_settled) reply.set_cancel_settled(true);
    control_pipe::proto::ControlResponseEnvelope resp_env;
    resp_env.set_request_id(envelope.request_id());
    resp_env.set_status_code(0);
    resp_env.set_payload(reply.SerializeAsString());
    return resp_env;
  }

  void ReleaseAllRanks(uint64_t plan_uuid) {
    for (auto& rank : ranks_) rank->ReleasePoolStagingLeases(plan_uuid);
  }

  absl::Duration lease_timeout_;
  absl::Duration transfer_drain_delay_;
  std::vector<std::unique_ptr<StagingReceiverRank>> ranks_;
  std::map<std::string, int> rank_by_addr_;

  mutable absl::Mutex mu_;
  int busy_refusals_ ABSL_GUARDED_BY(mu_) = 0;
  int receiver_cancels_ ABSL_GUARDED_BY(mu_) = 0;
  std::set<std::pair<int, uint64_t>> cancelled_recv_uuids_ ABSL_GUARDED_BY(mu_);
  std::vector<std::thread> drain_threads_ ABSL_GUARDED_BY(mu_);
};

// One Prefill controller (ReshardService) wired to the shared Decode ranks.
class PrefillInstance {
 public:
  PrefillInstance(int prefill_idx, int num_dst, ControlPipeClient* transport)
      : prefill_idx_(prefill_idx), num_dst_(num_dst), transport_(transport) {}
  PrefillInstance(const PrefillInstance&) = delete;
  PrefillInstance& operator=(const PrefillInstance&) = delete;
  ~PrefillInstance() {
    if (service_ != nullptr) {
      service_->coordinator()->Shutdown();
      service_->coordinator()->WaitForSubTransferChains();
    }
  }

  absl::Status Init() {
    ReshardService::Options options;
    options.port = 0;
    options.client = transport_;
    options.clock = []() { return 1000.0; };
    service_ = std::make_unique<ReshardService>(options);
    const std::string prefill_ip = absl::StrCat("10.0.0.", 10 + prefill_idx_);
    ABSL_RETURN_IF_ERROR(RegisterWorkUnit(
        MakeUnit(absl::StrCat("prefill", prefill_idx_), 0),
        absl::StrCat(prefill_ip, ":9000"), absl::StrCat(prefill_ip, ":9100")));
    for (int d = 0; d < num_dst_; ++d) {
      ABSL_RETURN_IF_ERROR(RegisterWorkUnit(MakeUnit("decode", d),
                                            absl::StrCat("10.0.0.2:", 9400 + d),
                                            DecodeControlAddr(d)));
    }
    return absl::OkStatus();
  }

  absl::Status RegisterFourPageRequest(absl::string_view req_id, int64_t uuid) {
    ControllerRequest req;
    req.set_command(ControllerRequest::COMMAND_REGISTER_REQUEST_BLOCKS);
    auto* block_req = req.mutable_register_request_blocks_request();
    block_req->set_req_id(std::string(req_id));
    block_req->set_uuid(uuid);
    *block_req->mutable_unit() =
        RaidenIdToProto(MakeUnit(absl::StrCat("prefill", prefill_idx_), 0));
    auto* entry = block_req->add_pool_spans();
    entry->set_tag("fa");
    for (int64_t b : {3, 4, 5, 6}) {
      block_req->add_block_ids(b);
      entry->add_block_ids(b);
    }
    for (int64_t i = 0; i < 4; ++i) {
      auto* span = entry->add_spans();
      span->set_src_block_ordinal(i);
      span->set_src_offset_bytes(0);
      span->set_dst_block_index(0);
      span->set_dst_offset_bytes(i * kBlockStrideBytes);
      span->set_size_bytes(kBlockStrideBytes);
      span->set_count(1);
    }
    entry->set_declared_bytes(4 * kBlockStrideBytes);
    entry->set_dst_space_version(1);
    ControllerResponse resp = service_->HandleControllerCommand(req);
    if (!resp.success()) {
      return absl::InternalError(absl::StrCat(
          "RegisterFourPageRequest failed for ", req_id, ": ", resp.message()));
    }
    return absl::OkStatus();
  }

  ControllerResponse Coordinate(absl::string_view req_id, int64_t uuid,
                                const std::vector<int64_t>& dst_blocks,
                                const std::vector<int64_t>& dst_window = {}) {
    ControllerRequest req;
    req.set_command(ControllerRequest::COMMAND_COORDINATE_TRANSFER);
    auto* coord = req.mutable_coordinate_transfer_request();
    *coord->add_src_units() =
        RaidenIdToProto(MakeUnit(absl::StrCat("prefill", prefill_idx_), 0));
    for (int d = 0; d < num_dst_; ++d) {
      *coord->add_dst_units() = RaidenIdToProto(MakeUnit("decode", d));
    }
    coord->set_uuid(uuid);
    coord->set_is_sender(true);
    coord->set_dst_mem_type(tpu_sync::rpc::MEMORY_TYPE_HBM);
    coord->set_use_block_chunks(true);
    coord->set_req_id(std::string(req_id));
    for (int64_t block : dst_blocks) coord->add_dst_device_block_ids(block);
    coord->add_transfer_pool_tags("fa");
    for (int64_t w : dst_window) coord->add_dst_window_blocks(w);
    return service_->HandleControllerCommand(req);
  }

  void WaitForChains() { service_->coordinator()->WaitForSubTransferChains(); }

  ReshardCoordinator::Status Status(const std::string& req_id) const {
    return service_->coordinator()->GetTransferStatus(req_id);
  }

 private:
  absl::Status RegisterWorkUnit(const RaidenId& unit, std::string shard,
                                std::string control_addr) {
    ControlRequest req;
    req.set_command(ControlRequest::COMMAND_REGISTER_WORK_UNIT);
    auto* reg = req.mutable_register_work_unit_request();
    *reg->mutable_unit() = RaidenIdToProto(unit);
    reg->add_shards(std::move(shard));
    reg->set_control_plane_rpc_address(std::move(control_addr));
    *reg->add_pools() = MakePoolProto("fa");
    reg->set_layout_fingerprint("fp1");
    reg->set_page_tokens(512);
    reg->set_transfer_parallelism(1);
    reg->set_transfer_rank(0);
    ControlResponse resp;
    if (!resp.ParseFromString(service_->HandleFrame(req.SerializeAsString())) ||
        !resp.success()) {
      return absl::InternalError(
          absl::StrCat("Failed to register ", unit.job_name, "/",
                       unit.job_replica_id, ": ", resp.message()));
    }
    return absl::OkStatus();
  }

  int prefill_idx_;
  int num_dst_;
  ControlPipeClient* transport_;
  std::unique_ptr<ReshardService> service_;
};

struct AbbaScenarioResult {
  ControllerResponse resp1;
  ReshardCoordinator::Status req0_status = ReshardCoordinator::Status::kFailed;
  ReshardCoordinator::Status req1_status = ReshardCoordinator::Status::kFailed;
  std::array<int64_t, 2> free_slots = {0, 0};
  std::array<int64_t, 2> num_slots = {0, 0};
  int busy_refusals = 0;
  int receiver_cancels = 0;
};

// Runs the TP2 (staging_leases=1) windowed AB-BA scenario across two prefill
// controllers under a single serial submitter. If a controller returned early
// after sub-plan 0, req0's sub-plan 1 and incoming req1's sub-plan 0 would
// collide across D0/D1. Sync primitives are declared before
// transport/PrefillInstances so teardown joins all threads before
// notifications/atomics are destroyed.
absl::Status RunAbbaWindowedScenario(
    std::optional<std::string> rollback_env_value, AbbaScenarioResult* out) {
  ScopedEnvVar rollback_env(kRollbackEnvVar, std::move(rollback_env_value));

  absl::Notification armed_d0;
  absl::Notification armed_d1;
  std::array<std::atomic<bool>, 2> notified = {false, false};
  std::array<std::atomic<bool>, 2> waited = {false, false};

  MultiRankStagingTransport transport(kDeadlockLeaseTimeout);
  ABSL_RETURN_IF_ERROR(transport.Init(/*num_dst=*/2, /*blocks_per_lease=*/2,
                                      /*staging_leases=*/1));
  std::array<PrefillInstance, 2> prefills = {
      PrefillInstance(0, /*num_dst=*/2, &transport),
      PrefillInstance(1, /*num_dst=*/2, &transport),
  };
  for (int i = 0; i < 2; ++i) {
    ABSL_RETURN_IF_ERROR(prefills[i].Init());
    ABSL_RETURN_IF_ERROR(prefills[i].RegisterFourPageRequest(
        absl::StrCat("req", i), (i + 1) * 100));
  }

  transport.before_arm = [&](const MultiRankStagingTransport::ArmEvent& ev) {
    if (ev.req_id == "req0" && ev.sub_plan_index == 1 && ev.dst_rank == 1 &&
        !waited[0].exchange(true)) {
      armed_d1.WaitForNotificationWithTimeout(kArmRendezvousTimeout);
    } else if (ev.req_id == "req1" && ev.sub_plan_index == 0 &&
               ev.dst_rank == 0 && !waited[1].exchange(true)) {
      armed_d0.WaitForNotificationWithTimeout(kArmRendezvousTimeout);
    }
  };
  transport.after_arm = [&](const MultiRankStagingTransport::ArmEvent& ev,
                            const absl::Status& status) {
    if (!status.ok()) return;
    if (ev.req_id == "req0" && ev.sub_plan_index == 1 && ev.dst_rank == 0 &&
        !notified[0].exchange(true)) {
      armed_d0.Notify();
    } else if (ev.req_id == "req1" && ev.sub_plan_index == 0 &&
               ev.dst_rank == 1 && !notified[1].exchange(true)) {
      armed_d1.Notify();
    }
  };

  ControllerResponse resp0 =
      prefills[0].Coordinate("req0", 100, {7, 8, 9, 10}, /*dst_window=*/{2});
  if (!resp0.success()) {
    return absl::InternalError(
        absl::StrCat("req0 Coordinate failed: ", resp0.message()));
  }
  out->resp1 =
      prefills[1].Coordinate("req1", 200, {11, 12, 13, 14}, /*dst_window=*/{2});
  for (auto& p : prefills) p.WaitForChains();
  transport.WaitForPendingDrains();

  out->req0_status = prefills[0].Status("req0");
  out->req1_status = prefills[1].Status("req1");
  for (int d = 0; d < 2; ++d) {
    out->free_slots[d] = transport.rank(d).FreeSlots();
    out->num_slots[d] = transport.rank(d).NumSlots();
  }
  out->busy_refusals = transport.busy_refusals();
  out->receiver_cancels = transport.receiver_cancel_count();
  return absl::OkStatus();
}

void ExpectAbbaCompleted(const AbbaScenarioResult& result) {
  EXPECT_TRUE(result.resp1.success())
      << "incoming req1 failed (transfer_released="
      << result.resp1.transfer_released()
      << ", busy_refusals=" << result.busy_refusals
      << ", receiver_cancels=" << result.receiver_cancels
      << "): " << result.resp1.message();
  EXPECT_EQ(result.req0_status, ReshardCoordinator::Status::kCompleted)
      << "req0 got " << StatusName(result.req0_status)
      << ", busy_refusals=" << result.busy_refusals;
  EXPECT_EQ(result.req1_status, ReshardCoordinator::Status::kCompleted)
      << "req1 got " << StatusName(result.req1_status);
  for (int d = 0; d < 2; ++d) {
    EXPECT_EQ(result.free_slots[d], result.num_slots[d])
        << "D" << d << " leaked staging slots";
  }
}

bool IsThreeChainLoser(const MultiRankStagingTransport::ArmEvent& ev) {
  return (ev.dst_rank == 0 && ev.req_id == "req2") ||
         (ev.dst_rank == 1 && ev.req_id == "req0") ||
         (ev.dst_rank == 2 && ev.req_id == "req1");
}

// Control case: without windowing (dst_window={}), a single serial submitter on
// Decode strictly serializes multi-rank arming across P0 and P1. Every request
// completes with zero contention and zero leaked leases.
TEST(ReshardStagingDeadlockTest,
     ControlUnwindowedSerialSubmitterNeverDeadlocksOnTP4) {
  MultiRankStagingTransport transport(kControlLeaseTimeout, kControlDrainDelay);
  ABSL_ASSERT_OK(transport.Init(/*num_dst=*/4, /*blocks_per_lease=*/4,
                                /*staging_leases=*/2));
  std::array<PrefillInstance, 2> prefills = {
      PrefillInstance(0, /*num_dst=*/4, &transport),
      PrefillInstance(1, /*num_dst=*/4, &transport),
  };
  for (auto& p : prefills) ABSL_ASSERT_OK(p.Init());

  for (int i = 0; i < 4; ++i) {
    const std::string req_id = absl::StrCat("req", i);
    const int64_t uuid = (i + 1) * 100;
    const int64_t base = i * 4;
    ABSL_ASSERT_OK(prefills[i % 2].RegisterFourPageRequest(req_id, uuid));
    ControllerResponse resp = prefills[i % 2].Coordinate(
        req_id, uuid, {base, base + 1, base + 2, base + 3});
    ASSERT_TRUE(resp.success()) << req_id << ": " << resp.message();
  }

  transport.WaitForPendingDrains();
  for (int i = 0; i < 4; ++i) {
    EXPECT_EQ(prefills[i % 2].Status(absl::StrCat("req", i)),
              ReshardCoordinator::Status::kCompleted);
  }
  EXPECT_EQ(transport.busy_refusals(), 0);
  for (int d = 0; d < 4; ++d) {
    EXPECT_EQ(transport.rank(d).FreeSlots(), transport.rank(d).NumSlots());
  }
}

// Regression test for the TP2 (staging_leases=1) AB-BA deadlock with rollback
// unset: because windowed chains run inline inside the coordination RPC, req0
// completes sub-plan 1 before P0 responds, so serial submission of req1 never
// overlaps req0 across D0/D1 and both requests complete with zero leaked
// leases. If coordination regresses to early return after sub-plan 0, the
// scheduling hooks induce the D0/D1 AB-BA cycle, fail both requests, and leak
// D0/D1 staging slots.
TEST(ReshardStagingDeadlockTest,
     WindowedSerialSubmitterAbbaCompletesRollbackOff) {
  AbbaScenarioResult result;
  ABSL_ASSERT_OK(RunAbbaWindowedScenario(std::nullopt, &result));
  ExpectAbbaCompleted(result);
}

// Regression test for the TP2 (staging_leases=1) AB-BA collision with rollback
// enabled: both req0 and incoming req1 complete cleanly with zero leaked
// leases. If coordination regresses to early return after sub-plan 0, incoming
// req1.s0 stalls for the lease timeout and fails even though rollback cancels
// its D1 lease.
TEST(ReshardStagingDeadlockTest,
     WindowedAbbaWithRollbackOnCompletesIncomingRequest) {
  AbbaScenarioResult result;
  ABSL_ASSERT_OK(RunAbbaWindowedScenario("1", &result));
  ExpectAbbaCompleted(result);
}

// Regression test for the 3-request TP4 (staging_leases=2) windowed workload
// with rollback enabled: with inline chain execution, a serial submitter
// completes req0..req2 without overlapping their sub-plan 1 arms and leaves
// zero leaked leases across D0..D3. If coordination regresses to background
// chains returning early after sub-plan 0, all three sub-plan 1 arms
// synchronize behind release_chains and enter a 3-chain cycle across D0..D3
// (D0 holds {req0,req1}, D1 {req1,req2}, D2 {req2,req0}, D3 first two
// arrivals) that exhausts retries and leaks staging slots even with rollback
// enabled.
TEST(ReshardStagingDeadlockTest,
     WindowedThreeChainTp4Leases2CompletesWithRollbackOn) {
  ScopedEnvVar rollback_env(kRollbackEnvVar, "1");

  absl::Notification release_chains;
  std::array<std::atomic<int>, 3> winners_left = {2, 2, 2};
  std::array<absl::Notification, 3> rank_full;

  MultiRankStagingTransport transport(kDeadlockLeaseTimeout);
  ABSL_ASSERT_OK(transport.Init(/*num_dst=*/4, /*blocks_per_lease=*/2,
                                /*staging_leases=*/2));
  std::array<PrefillInstance, 3> prefills = {
      PrefillInstance(0, /*num_dst=*/4, &transport),
      PrefillInstance(1, /*num_dst=*/4, &transport),
      PrefillInstance(2, /*num_dst=*/4, &transport),
  };
  for (int i = 0; i < 3; ++i) {
    ABSL_ASSERT_OK(prefills[i].Init());
    ABSL_ASSERT_OK(prefills[i].RegisterFourPageRequest(absl::StrCat("req", i),
                                                       (i + 1) * 100));
  }

  transport.before_arm = [&](const MultiRankStagingTransport::ArmEvent& ev) {
    if (ev.sub_plan_index != 1) return;
    release_chains.WaitForNotificationWithTimeout(kChainReleaseTimeout);
    if (IsThreeChainLoser(ev)) {
      rank_full[ev.dst_rank].WaitForNotificationWithTimeout(
          kArmRendezvousTimeout);
    }
  };
  transport.after_arm = [&](const MultiRankStagingTransport::ArmEvent& ev,
                            const absl::Status& status) {
    if (ev.sub_plan_index != 1 || !status.ok() || IsThreeChainLoser(ev)) return;
    if (ev.dst_rank < 3 && winners_left[ev.dst_rank].fetch_sub(1) == 1) {
      rank_full[ev.dst_rank].Notify();
    }
  };

  for (int i = 0; i < 3; ++i) {
    const std::string req_id = absl::StrCat("req", i);
    const int64_t base = i * 4;
    ControllerResponse resp = prefills[i].Coordinate(
        req_id, (i + 1) * 100, {base, base + 1, base + 2, base + 3},
        /*dst_window=*/{2});
    ASSERT_TRUE(resp.success()) << req_id << ": " << resp.message();
  }

  for (int d = 0; d < 4; ++d) {
    ASSERT_EQ(transport.rank(d).FreeSlots(), transport.rank(d).NumSlots());
  }

  release_chains.Notify();
  for (auto& p : prefills) p.WaitForChains();
  transport.WaitForPendingDrains();

  for (int i = 0; i < 3; ++i) {
    const std::string req_id = absl::StrCat("req", i);
    EXPECT_EQ(prefills[i].Status(req_id),
              ReshardCoordinator::Status::kCompleted)
        << req_id << " deadlocked under TP4 leases=2 (got "
        << StatusName(prefills[i].Status(req_id))
        << ", busy_refusals=" << transport.busy_refusals()
        << ", receiver_cancels=" << transport.receiver_cancel_count() << ")";
  }
  for (int d = 0; d < 4; ++d) {
    EXPECT_EQ(transport.rank(d).FreeSlots(), transport.rank(d).NumSlots())
        << "D" << d << " leaked staging slots after 3-chain cycle deadlock";
  }
}

}  // namespace
}  // namespace reshard
}  // namespace kv_cache
}  // namespace tpu_raiden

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

// Deviceless executor unit tier (X1/X4): the ValidatePoolReshardPlan
// accept/reject table, the device-only rejection at the public entry points,
// the tag-neutral skip summary, and the sender-side pool selection (including
// the no-bytes-owned sender completing without device work). The executor
// byte path and the pool receive lifecycle are device-only by design and are
// exercised on real chips by the D-series harness.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/thread_annotations.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xla/future.h"
#include "tpu_sync/core/raw_transfer_core.h"
#include "tpu_sync/fault_injection/fault_injector.h"
#include "tpu_sync/kv_cache/kv_cache_manager_base.h"
#include "tpu_sync/kv_cache/kv_cache_manager_with_transfer.h"
#include "tpu_sync/kv_cache/pool_layout.h"
#include "tpu_sync/kv_cache/reshard_send_session.h"
#include "tpu_sync/rpc/raiden_service.pb.h"
#include "tpu_sync/telemetry/metrics_backend.h"
#include "tpu_sync/telemetry/mock_metrics_backend.h"
#include "tpu_sync/transport/peer_endpoint.h"
#include "tpu_sync/transport/transfer_session.h"

namespace tpu_raiden {

namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::_;
using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::Ge;
using ::testing::IsEmpty;
using ::tpu_sync::rpc::MEMORY_TYPE_DRAM;
using ::tpu_sync::rpc::MEMORY_TYPE_HBM;
using ::tpu_sync::rpc::StartTransferRequest;

// A CPU-only base whose pool host-to-device upload of a pool armed with
// ArmPoolUpload() completes with the armed status instead of copying to a
// device. Other uploads take the real (device-only) path.
class FakeH2dBase : public kv_cache::KVCacheManagerBase {
 public:
  using kv_cache::KVCacheManagerBase::KVCacheManagerBase;

  void ArmPoolUpload(size_t pool_idx, absl::Status status) {
    absl::MutexLock lock(fake_mu_);
    armed_uploads_.insert_or_assign(pool_idx, std::move(status));
  }

  absl::StatusOr<raiden::PjRtCopyFuture> H2dPoolBlocks(
      size_t pool_idx, absl::Span<const int64_t> block_ids,
      std::optional<size_t> shard_idx, std::optional<uint64_t> uuid,
      std::optional<size_t> host_layer_idx) override {
    std::optional<absl::Status> armed;
    {
      absl::MutexLock lock(fake_mu_);
      if (auto it = armed_uploads_.find(pool_idx); it != armed_uploads_.end()) {
        armed = std::move(it->second);
        armed_uploads_.erase(it);
      }
    }
    if (!armed.has_value()) {
      return kv_cache::KVCacheManagerBase::H2dPoolBlocks(
          pool_idx, block_ids, shard_idx, uuid, host_layer_idx);
    }
    auto [promise, future] = xla::MakePromise();
    promise.Set(*std::move(armed));
    return raiden::PjRtCopyFuture(std::move(future), raiden::BufferHolders{});
  }

 private:
  absl::Mutex fake_mu_;
  absl::flat_hash_map<size_t, absl::Status> armed_uploads_
      ABSL_GUARDED_BY(fake_mu_);
};

class TestManager : public KVCacheManagerWithTransfer {
 public:
  explicit TestManager(double timeout_s = 30.0)
      : KVCacheManagerWithTransfer(
            std::make_unique<FakeH2dBase>(
                /*num_layers=*/1, /*num_shards=*/1,
                /*slice_byte_sizes=*/std::vector<size_t>{128},
                /*local_port=*/std::nullopt,
                /*host_blocks_to_allocate=*/std::make_optional(4),
                /*parallelism=*/1, /*host_allocator=*/nullptr),
            /*node_id=*/0, /*local_control_port=*/-1, /*max_blocks=*/0,
            /*num_slots=*/0, timeout_s) {}

  // Lands pool `pool_idx` of pool-reshard receive `uuid` and completes its
  // upload with `status`, through the session's public interface as the
  // transport (lease, then pool completion) and the device copy would.
  void FinishPoolReshardRecvPool(uint64_t uuid, size_t pool_idx,
                                 const absl::Status& status) {
    absl::StatusOr<std::shared_ptr<TransferSession>> session = GetSession(uuid);
    ABSL_ASSERT_OK(session);
    static_cast<FakeH2dBase&>(*base_).ArmPoolUpload(pool_idx, status);
    // kNotFound: a full host mirror stages the pool in place.
    absl::StatusOr<size_t> slot = (*session)->ResolveStagingSlot(pool_idx);
    ASSERT_TRUE(slot.ok() || absl::IsNotFound(slot.status())) << slot.status();
    ABSL_ASSERT_OK((*session)->OnDataReceived(
        pool_idx, /*minor_dimension_indices=*/{}, /*shard_ids=*/{}));
  }
  absl::Status AddPoolReshardSend(const StartTransferRequest& plan,
                                  absl::Span<const int64_t> src_block_ids) {
    absl::StatusOr<std::shared_ptr<TransferSession>> session =
        CreateReshardSendSession(base(), staging_allocator_.get(),
                                 src_block_ids,
                                 /*parallelism=*/1, DeadlineFromNow(), plan);
    if (!session.ok()) {
      return session.status();
    }
    absl::MutexLock lock(mu_);
    std::shared_ptr<TransferSession> send_session = *std::move(session);
    const uint64_t root_uuid = ResolvePoolReshardRootUuidLocked(plan);
    sessions_[plan.uuid()] = SessionEntry{
        send_session, plan.req_id(), SessionRole::kPoolReshardSend, root_uuid};
    NoteSubPlanRegisteredLocked(plan.req_id(), send_session,
                                plan.sub_plan_index(), plan.sub_plan_count(),
                                root_uuid);
    return absl::OkStatus();
  }
  using KVCacheManagerWithTransfer::PoolReshardRegisterRecv;

  // Passes the device-attached gate with no real device state. Only paths
  // that never touch the holds (validation and the no-bytes-owned sender
  // completion) may rely on it.
  void AttachPlaceholderDeviceHold() {
    base()->AttachPlaceholderDeviceHoldForTest();
  }
  // Stages plans in per-transfer host blocks, as
  // TPU_RAIDEN_DYNAMIC_HOST_STAGING=1 does for device-attached managers.
  void EnableDemandStaging() {
    staging_allocator_ = CreateStagingBlockAllocator(
        base_.get(), staging_allocator_->num_slots(),
        staging_allocator_->max_blocks(), /*dynamic_host_staging=*/true);
  }
};

kv_cache::PoolSpec DensePool(std::string tag, int64_t block_stride = 128,
                             std::string dtype_tag = "bf16") {
  return kv_cache::PoolSpec{
      .tag = std::move(tag),
      .storage_index = 0,
      .base_offset_bytes = 0,
      .block_stride_bytes = block_stride,
      .num_blocks = 4,
      .regions = {kv_cache::RegionSpec{
          .name = "block",
          .offset_bytes = 0,
          .stride_bytes = block_stride,
          .unit_bytes = block_stride,
          .num_units = 1,
          .units_per_stride = 1,
      }},
      .dtype_tag = std::move(dtype_tag),
  };
}

StartTransferRequest ValidPlan(
    int64_t uuid, const std::vector<std::string>& dtype_tags = {"bf16"},
    const std::vector<int32_t>& transferred_pools = {0}) {
  StartTransferRequest plan;
  plan.set_uuid(uuid);
  plan.set_req_id("pool_reshard_req_" + std::to_string(uuid));
  plan.set_dst_mem_type(MEMORY_TYPE_HBM);
  plan.set_use_block_chunks(true);
  plan.set_parallelism(1);
  for (int32_t pool_idx : transferred_pools) {
    plan.add_transfer_pool_indices(pool_idx);
  }
  for (const std::string& tag : dtype_tags) {
    plan.add_pool_dtype_tags(tag);
  }
  auto* group = plan.add_pool_groups();
  for (int32_t pool_idx : transferred_pools) {
    group->add_pool_indices(pool_idx);
  }
  group->add_dst_device_block_ids(0);
  group->set_expected_pushes(1);
  group->add_dst_expected_extent_bytes(16);
  auto* entry = (*plan.mutable_shard_push_schedules())[0].add_entries();
  entry->set_dst_peer("127.0.0.1:1");
  entry->set_dst_shard_idx(0);
  entry->set_src_block_id(0);
  entry->set_dst_block_id(0);
  entry->set_src_offset_bytes(0);
  entry->set_dst_offset_bytes(0);
  entry->set_size_bytes(16);
  entry->set_src_stride_bytes(0);
  entry->set_dst_stride_bytes(0);
  entry->set_count(1);
  return plan;
}

// A receiver plan for `uuid` landing `dst_blocks` on pool 0 in one group:
// every block but the last is covered in full, the last one gets ValidPlan's
// 16-byte head slice.
StartTransferRequest MultiBlockPlan(int64_t uuid,
                                    const std::vector<int64_t>& dst_blocks) {
  StartTransferRequest plan = ValidPlan(uuid);
  auto* group = plan.mutable_pool_groups(0);
  group->clear_dst_device_block_ids();
  group->clear_dst_expected_extent_bytes();
  auto* schedule = &(*plan.mutable_shard_push_schedules())[0];
  schedule->clear_entries();
  for (size_t i = 0; i < dst_blocks.size(); ++i) {
    const int64_t bytes = i + 1 == dst_blocks.size() ? 16 : 128;
    group->add_dst_device_block_ids(dst_blocks[i]);
    group->add_dst_expected_extent_bytes(bytes);
    auto* entry = schedule->add_entries();
    entry->set_dst_peer("127.0.0.1:1");
    entry->set_dst_shard_idx(0);
    entry->set_src_block_id(static_cast<int32_t>(i));
    entry->set_dst_block_id(static_cast<int32_t>(dst_blocks[i]));
    entry->set_src_offset_bytes(0);
    entry->set_dst_offset_bytes(0);
    entry->set_size_bytes(bytes);
    entry->set_src_stride_bytes(0);
    entry->set_dst_stride_bytes(0);
    entry->set_count(1);
  }
  return plan;
}

// A block-addressed plan (no pool groups) that moves `src` to `dst` on one
// shard, destined for HBM or for host memory.
StartTransferRequest BlockPlan(int64_t uuid, const std::vector<int32_t>& src,
                               const std::vector<int32_t>& dst,
                               ::tpu_sync::rpc::MemoryType dst_mem_type) {
  StartTransferRequest plan;
  plan.set_uuid(uuid);
  plan.set_req_id("block_plan_req_" + std::to_string(uuid));
  plan.set_dst_mem_type(dst_mem_type);
  plan.set_use_block_chunks(true);
  plan.set_parallelism(1);
  auto* schedule = &(*plan.mutable_shard_push_schedules())[0];
  for (size_t i = 0; i < src.size(); ++i) {
    auto* entry = schedule->add_entries();
    entry->set_dst_peer("127.0.0.1:1");
    entry->set_dst_shard_idx(0);
    entry->set_src_block_id(src[i]);
    entry->set_dst_block_id(dst[i]);
    entry->set_src_offset_bytes(0);
    entry->set_dst_offset_bytes(0);
    entry->set_size_bytes(16);
    entry->set_src_stride_bytes(0);
    entry->set_dst_stride_bytes(0);
    entry->set_count(1);
  }
  return plan;
}

TEST(ExpectedPushSendersTest, CountsReceiverPlanSchedules) {
  TestManager manager;
  EXPECT_EQ(manager.base()->ExpectedPushSenders(/*uuid=*/1), std::nullopt);

  // A block-addressed receive plan assembled from two source ranks, each
  // writing its own head slice of the same destination block.
  StartTransferRequest receive_plan;
  receive_plan.set_uuid(1);
  receive_plan.set_use_block_chunks(true);
  for (int source_rank : {4, 5}) {
    auto* entry =
        (*receive_plan.mutable_shard_push_schedules())[source_rank].add_entries();
    entry->set_dst_peer("127.0.0.1:1");
    entry->set_src_block_id(0);
    entry->set_dst_block_id(1);
    entry->set_dst_offset_bytes(source_rank == 4 ? 0 : 16);
    entry->set_size_bytes(16);
    entry->set_src_stride_bytes(16);
    entry->set_dst_stride_bytes(32);
    entry->set_count(2);
  }
  ASSERT_TRUE(
      manager.RegisterActivePlan(1, receive_plan, /*is_sender=*/false).ok());
  EXPECT_EQ(manager.base()->ExpectedPushSenders(1), std::optional<size_t>(2));

  // A sender's own plan never gates what it receives.
  StartTransferRequest send_plan;
  send_plan.set_uuid(2);
  send_plan.set_is_sender(true);
  send_plan.set_use_block_chunks(true);
  auto* entry = (*send_plan.mutable_shard_push_schedules())[0].add_entries();
  entry->set_dst_peer("127.0.0.1:1");
  entry->set_src_block_id(0);
  entry->set_dst_block_id(0);
  entry->set_size_bytes(16);
  entry->set_count(1);
  ASSERT_TRUE(manager.RegisterActivePlan(2, send_plan, /*is_sender=*/true).ok());
  EXPECT_EQ(manager.base()->ExpectedPushSenders(2), std::nullopt);

  // A plan without schedules declares nothing about its senders.
  StartTransferRequest bare_plan;
  ASSERT_TRUE(
      manager.RegisterActivePlan(3, bare_plan, /*is_sender=*/false).ok());
  EXPECT_EQ(manager.base()->ExpectedPushSenders(3), std::nullopt);

  ASSERT_TRUE(manager.UnregisterActivePlan(1).ok());
  EXPECT_EQ(manager.base()->ExpectedPushSenders(1), std::nullopt);
}

// A sender plan's send session belongs to whoever registered the plan: the
// CompleteReadWithDetails sweep never reports it, neither while it is
// registered nor after unregistering cancels it.
TEST(ActivePlanTest, SenderPlanIsNeverReportedAsATransfer) {
  TestManager manager;
  StartTransferRequest send_plan;
  send_plan.set_uuid(7);
  send_plan.set_req_id("sender_plan");
  send_plan.set_is_sender(true);
  send_plan.set_use_block_chunks(true);
  auto* entry = (*send_plan.mutable_shard_push_schedules())[0].add_entries();
  entry->set_dst_peer("127.0.0.1:1");
  entry->set_src_block_id(0);
  entry->set_dst_block_id(0);
  entry->set_size_bytes(16);
  entry->set_count(1);
  ASSERT_TRUE(
      manager.RegisterActivePlan(7, send_plan, /*is_sender=*/true).ok());

  CompleteReadResult registered = manager.CompleteReadWithDetails();
  EXPECT_THAT(registered.sent, IsEmpty());
  EXPECT_THAT(registered.failed, IsEmpty());

  ASSERT_TRUE(manager.UnregisterActivePlan(7).ok());
  EXPECT_THAT(manager.GetSession(7), StatusIs(absl::StatusCode::kNotFound));
  CompleteReadResult unregistered = manager.CompleteReadWithDetails();
  EXPECT_THAT(unregistered.sent, IsEmpty());
  EXPECT_THAT(unregistered.failed, IsEmpty());
  EXPECT_FALSE(unregistered.details.contains("sender_plan"));
}

TEST(PoolReshardValidationTest, DeviceOnlyRejectionAtPublicEntryPoints) {
  TestManager manager;
  ASSERT_TRUE(manager.base()->RegisterPools({DensePool("fa")}).ok());
  StartTransferRequest plan = ValidPlan(/*uuid=*/1004);

  const absl::Status recv_status =
      manager.PoolReshardRegisterRecv(plan, std::vector<int64_t>{0});
  EXPECT_EQ(recv_status.code(), absl::StatusCode::kFailedPrecondition)
      << recv_status.ToString();
  EXPECT_NE(std::string(recv_status.message()).find("device-attached"),
            std::string::npos);

  const absl::Status push_status =
      manager.PoolReshardPush(plan, std::vector<int64_t>{0});
  EXPECT_EQ(push_status.code(), absl::StatusCode::kFailedPrecondition)
      << push_status.ToString();
}

// Extends ValidPlan's single-group shape with a second group holding pool 1;
// the base plan's only schedule entry stays in group 0.
StartTransferRequest TwoGroupPlan(int64_t uuid) {
  StartTransferRequest plan = ValidPlan(uuid, /*dtype_tags=*/{"bf16", "bf16"},
                                        /*transferred_pools=*/{0});
  auto* group = plan.add_pool_groups();
  group->add_pool_indices(1);
  group->add_dst_device_block_ids(0);
  group->set_expected_pushes(1);
  group->add_dst_expected_extent_bytes(16);
  return plan;
}

TEST(PoolReshardSendTest,
     SenderWithNoBytesForAnyTransferredPoolRefusedUpFront) {
  TestManager manager;
  ASSERT_TRUE(manager.base()
                  ->RegisterPools({DensePool("fa"), DensePool("state")})
                  .ok());
  manager.AttachPlaceholderDeviceHold();

  // The sender's only schedule entry names group 1, while the transfer set
  // holds just pool 0 (group 0) — the shape of a PCP rank owning no bytes of
  // any transferred pool. With CountPoolReshardSendSlots, a plan that
  // schedules zero pushes is refused up front (and unregisters itself).
  StartTransferRequest plan = TwoGroupPlan(/*uuid=*/2004);
  (*plan.mutable_shard_push_schedules())[0].mutable_entries(0)->set_pool_group(
      1);

  const absl::Status push_status =
      manager.PoolReshardPush(plan, std::vector<int64_t>{0});
  EXPECT_FALSE(push_status.ok());
  EXPECT_EQ(push_status.code(), absl::StatusCode::kInvalidArgument);
  EXPECT_THAT(push_status.message(),
              ::testing::HasSubstr("sender plan schedules no pushes"));
  EXPECT_FALSE(manager.base()->HasActivePlan(plan.uuid()));
}

TEST(PoolReshardRecvTest, FinishPoolReshardRecvRecordsDurationMetric) {
  TestManager manager;
  ASSERT_TRUE(manager.base()->RegisterPools({DensePool("fa")}).ok());
  manager.AttachPlaceholderDeviceHold();

  auto mock_backend = std::make_unique<telemetry::MockMetricsBackend>();
  telemetry::MockMetricsBackend* raw_mock = mock_backend.get();
  EXPECT_CALL(*raw_mock,
              ObserveHistogram(telemetry::metric_names::kTransferDurationMs,
                               IsEmpty(), Ge(0.0)))
      .Times(1);
  telemetry::ScopedMetricsBackendReset scoped_metrics_reset(
      std::move(mock_backend));

  StartTransferRequest plan = ValidPlan(/*uuid=*/3001);
  ASSERT_TRUE(
      manager.PoolReshardRegisterRecv(plan, std::vector<int64_t>{0}).ok());

  // Simulate pool completion
  manager.FinishPoolReshardRecvPool(3001, /*pool_idx=*/0, absl::OkStatus());
}

TEST(PoolReshardRecvTest, FinishPoolReshardRecvDoesNotRecordMetricOnFailure) {
  TestManager manager;
  ASSERT_TRUE(manager.base()->RegisterPools({DensePool("fa")}).ok());
  manager.AttachPlaceholderDeviceHold();

  auto mock_backend = std::make_unique<telemetry::MockMetricsBackend>();
  telemetry::MockMetricsBackend* raw_mock = mock_backend.get();
  EXPECT_CALL(*raw_mock, ObserveHistogram(_, _, _)).Times(0);
  telemetry::ScopedMetricsBackendReset scoped_metrics_reset(
      std::move(mock_backend));

  StartTransferRequest plan = ValidPlan(/*uuid=*/3002);
  ASSERT_TRUE(
      manager.PoolReshardRegisterRecv(plan, std::vector<int64_t>{0}).ok());

  // Simulate pool failure
  manager.FinishPoolReshardRecvPool(3002, /*pool_idx=*/0,
                                    absl::InternalError("simulated failure"));
}

TEST(SendDeadlineTest, ExpiredSendSessionFailsInsteadOfReportingDone) {
  TestManager manager(/*timeout_s=*/0.05);
  ASSERT_GT(manager.NotifyForRead("expired_send_req", 31, {0, 1}), 0);

  absl::SleepFor(absl::Milliseconds(120));
  const auto [done_sending, done_recving, failed_recving] =
      manager.CompleteReadRaw();
  EXPECT_THAT(done_sending, IsEmpty());
  EXPECT_THAT(failed_recving, Contains("expired_send_req"));
}

TEST(DemandStagingTest, SenderPlanReturnsStagingOnUnregister) {
  TestManager manager;
  manager.EnableDemandStaging();
  auto* pool = manager.base()->host_block_manager();
  const int free_before = pool->num_free_blocks();
  ASSERT_TRUE(manager
                  .RegisterActivePlan(21, BlockPlan(21, {0, 1}, {2, 3},
                                                    MEMORY_TYPE_HBM),
                                      /*is_sender=*/true)
                  .ok());
  EXPECT_EQ(pool->num_free_blocks(), free_before - 2);
  EXPECT_EQ(pool->num_locked_blocks(), 2);
  ASSERT_TRUE(manager.UnregisterActivePlan(21).ok());
  EXPECT_EQ(pool->num_free_blocks(), free_before);
  EXPECT_EQ(pool->num_locked_blocks(), 0);
}

TEST(DemandStagingTest, HostReceiverPlanReturnsStagingOnUnregister) {
  TestManager manager;
  manager.EnableDemandStaging();
  auto* pool = manager.base()->host_block_manager();
  const int free_before = pool->num_free_blocks();
  ASSERT_TRUE(manager
                  .RegisterActivePlan(22, BlockPlan(22, {0, 1}, {2, 3},
                                                    MEMORY_TYPE_DRAM),
                                      /*is_sender=*/false)
                  .ok());
  EXPECT_EQ(pool->num_free_blocks(), free_before - 2);
  EXPECT_EQ(pool->num_locked_blocks(), 2);
  ASSERT_TRUE(manager.UnregisterActivePlan(22).ok());
  EXPECT_EQ(pool->num_free_blocks(), free_before);
  EXPECT_EQ(pool->num_locked_blocks(), 0);
}

TEST(DemandStagingTest, DuplicateSenderRegistrationKeepsOriginalStaging) {
  TestManager manager;
  manager.EnableDemandStaging();
  auto* pool = manager.base()->host_block_manager();
  const int free_before = pool->num_free_blocks();
  const StartTransferRequest plan =
      BlockPlan(23, {0, 1}, {2, 3}, MEMORY_TYPE_HBM);
  ASSERT_TRUE(manager.RegisterActivePlan(23, plan, /*is_sender=*/true).ok());
  const int free_registered = pool->num_free_blocks();
  EXPECT_EQ(free_registered, free_before - 2);

  // The second registration is refused and must neither keep its own
  // staging nor disturb the first plan's.
  const absl::Status duplicate =
      manager.RegisterActivePlan(23, plan, /*is_sender=*/true);
  EXPECT_EQ(duplicate.code(), absl::StatusCode::kAlreadyExists)
      << duplicate.ToString();
  EXPECT_EQ(pool->num_free_blocks(), free_registered);
  EXPECT_EQ(pool->num_locked_blocks(), 2);

  ASSERT_TRUE(manager.UnregisterActivePlan(23).ok());
  EXPECT_EQ(pool->num_free_blocks(), free_before);
  EXPECT_EQ(pool->num_locked_blocks(), 0);
}


TEST(DemandStagingTest, UnregisteringIdleReceiverReleasesPlanAtOnce) {
  TestManager manager;
  manager.EnableDemandStaging();
  manager.AttachPlaceholderDeviceHold();
  auto* pool = manager.base()->host_block_manager();
  const int free_before = pool->num_free_blocks();
  ASSERT_TRUE(manager
                  .RegisterActivePlan(24, BlockPlan(24, {0, 1}, {2, 3},
                                                    MEMORY_TYPE_HBM),
                                      /*is_sender=*/false)
                  .ok());
  EXPECT_EQ(pool->num_free_blocks(), free_before - 2);

  // No push was ever admitted, so unregistering cancels the receive and it
  // settles at once: the plan and its staging go immediately instead of
  // waiting for the deadline sweep.
  ASSERT_TRUE(manager.UnregisterActivePlan(24).ok());
  EXPECT_EQ(manager.base()->PlanHostBlocks(24, {2, 3}).status().code(),
            absl::StatusCode::kNotFound);
  EXPECT_EQ(pool->num_free_blocks(), free_before);
  EXPECT_EQ(pool->num_locked_blocks(), 0);

  const auto [done_sending, done_recving, failed_recving] =
      manager.CompleteReadRaw();
  EXPECT_THAT(failed_recving, Contains("block_plan_req_24"));
}

TEST(DemandStagingTest, UnregisteringInFlightReceiverDefersUntilItSettles) {
  TestManager manager;
  manager.EnableDemandStaging();
  manager.AttachPlaceholderDeviceHold();
  auto* pool = manager.base()->host_block_manager();
  const int free_before = pool->num_free_blocks();
  ASSERT_TRUE(manager
                  .RegisterActivePlan(26, BlockPlan(26, {0, 1}, {2, 3},
                                                    MEMORY_TYPE_HBM),
                                      /*is_sender=*/false)
                  .ok());
  const auto staged = manager.base()->PlanHostBlocks(26, {2, 3});
  ASSERT_TRUE(staged.ok()) << staged.status();
  // The transport has admitted a push that is still writing.
  TF_ASSERT_OK_AND_ASSIGN(auto session, manager.base()->GetSession(26));
  EXPECT_TRUE(session->TryBeginOp());

  // Unregistering cancels the receive, but the admitted push keeps the
  // plan's mapping and its staging, so its writes still land in the plan's
  // blocks ...
  ASSERT_TRUE(manager.UnregisterActivePlan(26).ok());
  const auto still_staged = manager.base()->PlanHostBlocks(26, {2, 3});
  ASSERT_TRUE(still_staged.ok()) << still_staged.status();
  EXPECT_EQ(*still_staged, *staged);
  EXPECT_EQ(pool->num_free_blocks(), free_before - 2);
  // ... while no further push is admitted.
  EXPECT_FALSE(session->TryBeginOp());

  // When the admitted push ends the receive settles, and the plan, its
  // staging and the receive session go together.
  session->EndOp();
  EXPECT_TRUE(session->GetDoneFuture().IsReady());
  EXPECT_EQ(session->GetStatus().code(), absl::StatusCode::kCancelled);
  EXPECT_EQ(manager.base()->PlanHostBlocks(26, {2, 3}).status().code(),
            absl::StatusCode::kNotFound);
  EXPECT_EQ(pool->num_free_blocks(), free_before);
  EXPECT_EQ(pool->num_locked_blocks(), 0);

  const auto [done_sending, done_recving, failed_recving] =
      manager.CompleteReadRaw();
  EXPECT_THAT(failed_recving, Contains("block_plan_req_26"));
}

TEST(DemandStagingTest, PlanHostBlocksFailsClosed) {
  TestManager manager;
  manager.EnableDemandStaging();
  auto* pool = manager.base()->host_block_manager();
  EXPECT_EQ(manager.base()->PlanHostBlocks(25, {0}).status().code(),
            absl::StatusCode::kNotFound);

  // Occupy the identity blocks first, so the plan's host blocks provably
  // differ from its device blocks.
  const auto occupied = pool->Allocate(2, /*lock=*/true);
  ASSERT_TRUE(occupied.ok());
  ASSERT_TRUE(manager
                  .RegisterActivePlan(25, BlockPlan(25, {0, 1}, {2, 3},
                                                    MEMORY_TYPE_HBM),
                                      /*is_sender=*/true)
                  .ok());
  const auto staged = manager.base()->PlanHostBlocks(25, {0, 1});
  ASSERT_TRUE(staged.ok()) << staged.status();
  ASSERT_EQ(staged->size(), 2u);
  EXPECT_NE(*staged, (std::vector<int64_t>{0, 1}));
  EXPECT_TRUE(pool->IsLocked(static_cast<int>((*staged)[0])));
  EXPECT_TRUE(pool->IsLocked(static_cast<int>((*staged)[1])));
  // A block the plan does not stage is refused rather than passed through.
  EXPECT_EQ(manager.base()->PlanHostBlocks(25, {0, 7}).status().code(),
            absl::StatusCode::kInvalidArgument);

  ASSERT_TRUE(manager.UnregisterActivePlan(25).ok());
  EXPECT_EQ(manager.base()->PlanHostBlocks(25, {0}).status().code(),
            absl::StatusCode::kNotFound);
}

TEST(DemandStagingTest, PlanHostBlocksIsIdentityForFixedStaging) {
  TestManager manager;
  ASSERT_TRUE(manager
                  .RegisterActivePlan(26, BlockPlan(26, {0, 1}, {2, 3},
                                                    MEMORY_TYPE_HBM),
                                      /*is_sender=*/true)
                  .ok());
  const auto staged = manager.base()->PlanHostBlocks(26, {0, 1});
  ASSERT_TRUE(staged.ok()) << staged.status();
  EXPECT_EQ(*staged, (std::vector<int64_t>{0, 1}));
  // Identity covers only the blocks the plan names.
  EXPECT_EQ(manager.base()->PlanHostBlocks(26, {7}).status().code(),
            absl::StatusCode::kInvalidArgument);
  ASSERT_TRUE(manager.UnregisterActivePlan(26).ok());
}

TEST(DemandStagingTest, PlanHostBlocksRejectsBlocksOfAnEmptyPlan) {
  TestManager manager;
  manager.EnableDemandStaging();
  ASSERT_TRUE(manager
                  .RegisterActivePlan(28, BlockPlan(28, {}, {},
                                                    MEMORY_TYPE_HBM),
                                      /*is_sender=*/true)
                  .ok());
  EXPECT_EQ(manager.base()->PlanHostBlocks(28, {0}).status().code(),
            absl::StatusCode::kInvalidArgument);
  ASSERT_TRUE(manager.UnregisterActivePlan(28).ok());
}

TEST(DemandStagingTest, DemandStagedReceiverPlanUnregistersWhenItSettles) {
  TestManager manager(/*timeout_s=*/0.05);
  manager.EnableDemandStaging();
  manager.AttachPlaceholderDeviceHold();
  auto* pool = manager.base()->host_block_manager();
  const int free_before = pool->num_free_blocks();
  ASSERT_TRUE(manager
                  .RegisterActivePlan(27, BlockPlan(27, {0, 1}, {2, 3},
                                                    MEMORY_TYPE_HBM),
                                      /*is_sender=*/false)
                  .ok());
  ASSERT_TRUE(manager.base()->PlanHostBlocks(27, {2, 3}).ok());

  // Nobody unregisters; the plan still goes when the receive settles (here
  // by timeout), leaving neither a stale mapping nor held blocks behind.
  absl::SleepFor(absl::Milliseconds(120));
  const auto [done_sending, done_recving, failed_recving] =
      manager.CompleteReadRaw();
  EXPECT_THAT(failed_recving, Contains("block_plan_req_27"));
  EXPECT_EQ(manager.base()->PlanHostBlocks(27, {2, 3}).status().code(),
            absl::StatusCode::kNotFound);
  EXPECT_EQ(pool->num_free_blocks(), free_before);
  EXPECT_EQ(pool->num_locked_blocks(), 0);
}

// Declares storage 0 device-backed so RegisterPools configures bounded staging
// without TPU hardware.
class DeviceBackedTestBase : public kv_cache::KVCacheManagerBase {
 public:
  DeviceBackedTestBase(size_t slice_byte_size, int host_blocks,
                       size_t physical_size)
      : KVCacheManagerBase(/*num_layers=*/1, /*num_shards=*/1, slice_byte_size,
                           /*local_port=*/std::nullopt,
                           std::make_optional(host_blocks)) {
    buffer_holds_.resize(1);
    buffer_holds_[0].holds.resize(1);
    buffer_holds_[0].physical_size = physical_size;
    major_dim_size_ = 1;
    layers_[0].shards[0].device_size = physical_size;
  }
};

class BoundedPoolTestManager : public KVCacheManagerWithTransfer {
 public:
  BoundedPoolTestManager(size_t slice_byte_size, int host_blocks,
                         size_t physical_size)
      : KVCacheManagerWithTransfer(
            std::make_unique<DeviceBackedTestBase>(slice_byte_size, host_blocks,
                                                   physical_size),
            /*node_id=*/0, /*local_control_port=*/-1, /*max_blocks=*/0,
            /*num_slots=*/0, /*timeout_s=*/30.0) {}

  using KVCacheManagerWithTransfer::PoolReshardRegisterRecv;
};

TEST(PoolStagingRecvRegistrationTest,
     DuplicatePoolRecvRegistrationKeepsOriginalStagingLease) {
  constexpr int64_t kStride = 128;
  constexpr int64_t kNumBlocks = 16;
  BoundedPoolTestManager manager(/*slice_byte_size=*/kStride, /*host_blocks=*/1,
                                 /*physical_size=*/kStride * kNumBlocks);

  kv_cache::PoolSpec pool = DensePool("fa", kStride, "bf16");
  pool.num_blocks = kNumBlocks;
  pool.staging_blocks_per_request = 1;
  ABSL_ASSERT_OK(manager.base()->RegisterPools({pool}, /*staging_leases=*/2));
  ASSERT_TRUE(manager.base()->PoolStorageStagingBounded(0));
  ASSERT_EQ(manager.base()->PoolStagingSummary()[0].free_slots, 2);

  const StartTransferRequest plan_a = ValidPlan(/*uuid=*/4001);
  ABSL_ASSERT_OK(
      manager.PoolReshardRegisterRecv(plan_a, std::vector<int64_t>{0}));

  EXPECT_EQ(manager.base()->PoolStagingSummary()[0].free_slots, 1);
  const auto chunks_a_before = manager.base()->GetBlockChunks(
      /*layer_idx=*/0, /*shard_idx=*/0, std::vector<int64_t>{0},
      /*total_bytes=*/64, /*uuid=*/4001, /*sender_node_id=*/0);
  ASSERT_EQ(chunks_a_before.size(), 1u);
  const uint8_t* slot_a_ptr = chunks_a_before[0].ptr;
  ASSERT_NE(slot_a_ptr, nullptr);

  // The duplicate registration is refused and must not release 4001's lease.
  const absl::Status duplicate =
      manager.PoolReshardRegisterRecv(plan_a, std::vector<int64_t>{0});
  EXPECT_THAT(duplicate, StatusIs(absl::StatusCode::kAlreadyExists));

  EXPECT_EQ(manager.base()->PoolStagingSummary()[0].free_slots, 1);
  const auto chunks_a_after = manager.base()->GetBlockChunks(
      /*layer_idx=*/0, /*shard_idx=*/0, std::vector<int64_t>{0},
      /*total_bytes=*/64, /*uuid=*/4001, /*sender_node_id=*/0);
  EXPECT_EQ(chunks_a_after.size(), 1u);

  // The next transfer must get the other free slot, not alias 4001's slot.
  StartTransferRequest plan_b = ValidPlan(/*uuid=*/4002);
  plan_b.mutable_pool_groups(0)->set_dst_device_block_ids(0, 5);
  (*plan_b.mutable_shard_push_schedules())[0]
      .mutable_entries(0)
      ->set_dst_block_id(5);
  ABSL_ASSERT_OK(
      manager.PoolReshardRegisterRecv(plan_b, std::vector<int64_t>{5}));
  const auto chunks_b = manager.base()->GetBlockChunks(
      /*layer_idx=*/0, /*shard_idx=*/0, std::vector<int64_t>{5},
      /*total_bytes=*/64, /*uuid=*/4002, /*sender_node_id=*/0);
  ASSERT_EQ(chunks_b.size(), 1u);
  EXPECT_NE(chunks_b[0].ptr, slot_a_ptr);
}

TEST(PoolStagingRecvRegistrationTest,
     ConcurrentDuplicatePoolRecvRegistrationKeepsWinnerStagingLease) {
  constexpr int64_t kStride = 128;
  constexpr int64_t kNumBlocks = 16;
  BoundedPoolTestManager manager(/*slice_byte_size=*/kStride, /*host_blocks=*/1,
                                 /*physical_size=*/kStride * kNumBlocks);

  kv_cache::PoolSpec pool = DensePool("fa", kStride, "bf16");
  pool.num_blocks = kNumBlocks;
  pool.staging_blocks_per_request = 1;
  ABSL_ASSERT_OK(manager.base()->RegisterPools({pool}, /*staging_leases=*/2));
  ASSERT_TRUE(manager.base()->PoolStorageStagingBounded(0));
  ASSERT_EQ(manager.base()->PoolStagingSummary()[0].free_slots, 2);

  for (int i = 0; i < 2; ++i) {
    const uint64_t blocker_uuid = 3998 + i;
    const int64_t blocker_block = 14 + i;
    StartTransferRequest blocker = ValidPlan(blocker_uuid);
    blocker.mutable_pool_groups(0)->set_dst_device_block_ids(0, blocker_block);
    (*blocker.mutable_shard_push_schedules())[0]
        .mutable_entries(0)
        ->set_dst_block_id(blocker_block);
    ABSL_ASSERT_OK(manager.PoolReshardRegisterRecv(
        blocker, std::vector<int64_t>{blocker_block}));
  }
  ASSERT_EQ(manager.base()->PoolStagingSummary()[0].free_slots, 0);

  const StartTransferRequest plan_a = ValidPlan(/*uuid=*/4001);
  absl::Status status_1;
  absl::Status status_2;
  std::thread t1([&]() {
    status_1 = manager.PoolReshardRegisterRecv(plan_a, std::vector<int64_t>{0});
  });
  std::thread t2([&]() {
    status_2 = manager.PoolReshardRegisterRecv(plan_a, std::vector<int64_t>{0});
  });

  absl::SleepFor(absl::Milliseconds(50));
  ABSL_ASSERT_OK(manager.UnregisterActivePlan(3998));
  ABSL_ASSERT_OK(manager.UnregisterActivePlan(3999));

  t1.join();
  t2.join();

  const bool t1_won = status_1.ok();
  const bool t2_won = status_2.ok();
  ASSERT_NE(t1_won, t2_won)
      << "status_1=" << status_1 << " status_2=" << status_2;
  const absl::Status& loser_status = t1_won ? status_2 : status_1;
  EXPECT_THAT(loser_status, StatusIs(absl::StatusCode::kAlreadyExists));

  EXPECT_EQ(manager.base()->PoolStagingSummary()[0].free_slots, 1);
  const auto chunks_a = manager.base()->GetBlockChunks(
      /*layer_idx=*/0, /*shard_idx=*/0, std::vector<int64_t>{0},
      /*total_bytes=*/64, /*uuid=*/4001, /*sender_node_id=*/0);
  EXPECT_EQ(chunks_a.size(), 1u);
}

TEST(PoolStagingRecvRegistrationTest,
     StagingAcquireFailureReleasesUuidClaim) {
  constexpr int64_t kStride = 128;
  constexpr int64_t kNumBlocks = 16;
  BoundedPoolTestManager manager(/*slice_byte_size=*/kStride, /*host_blocks=*/1,
                                 /*physical_size=*/kStride * kNumBlocks);

  kv_cache::PoolSpec pool = DensePool("fa", kStride, "bf16");
  pool.num_blocks = kNumBlocks;
  pool.staging_blocks_per_request = 1;
  ABSL_ASSERT_OK(manager.base()->RegisterPools({pool}, /*staging_leases=*/2));
  ASSERT_TRUE(manager.base()->PoolStorageStagingBounded(0));
  ASSERT_EQ(manager.base()->PoolStagingSummary()[0].free_slots, 2);

  // Three distinct destination blocks on a two-slot arena: Create claims the
  // uuid, then AcquireStagingLeases fails outright (no wait) and must roll the
  // claim back without touching the arena.
  const std::vector<int64_t> too_many_blocks = {0, 1, 2};
  const StartTransferRequest oversized = MultiBlockPlan(/*uuid=*/4001,
                                                        too_many_blocks);
  EXPECT_THAT(manager.PoolReshardRegisterRecv(oversized, too_many_blocks),
              StatusIs(absl::StatusCode::kResourceExhausted));
  EXPECT_FALSE(manager.base()->HasActivePlan(4001));
  EXPECT_EQ(manager.base()->PoolStagingSummary()[0].free_slots, 2);

  // The uuid is free again: a plan that fits registers normally.
  ABSL_ASSERT_OK(manager.PoolReshardRegisterRecv(ValidPlan(/*uuid=*/4001),
                                                 std::vector<int64_t>{0}));
  EXPECT_TRUE(manager.base()->HasActivePlan(4001));
  EXPECT_EQ(manager.base()->PoolStagingSummary()[0].free_slots, 1);
}

TEST(PoolReshardRecvTest,
     FailedIncomingPushReleasesStagingLeaseBeforeDeadline) {
  constexpr int64_t kStride = 128;
  constexpr int64_t kNumBlocks = 16;
  BoundedPoolTestManager manager(/*slice_byte_size=*/kStride, /*host_blocks=*/1,
                                 /*physical_size=*/kStride * kNumBlocks);

  kv_cache::PoolSpec pool = DensePool("fa", kStride, "bf16");
  pool.num_blocks = kNumBlocks;
  pool.staging_blocks_per_request = 1;
  ABSL_ASSERT_OK(manager.base()->RegisterPools({pool}, /*staging_leases=*/2));
  ASSERT_TRUE(manager.base()->PoolStorageStagingBounded(0));
  ASSERT_EQ(manager.base()->PoolStagingSummary()[0].free_slots, 2);

  const StartTransferRequest plan = ValidPlan(/*uuid=*/3003);
  ABSL_ASSERT_OK(
      manager.PoolReshardRegisterRecv(plan, std::vector<int64_t>{0}));
  EXPECT_EQ(manager.base()->PoolStagingSummary()[0].free_slots, 1);
  EXPECT_TRUE(manager.base()->HasActivePlan(3003));

  // A push that fails mid-stream (socket timeout, peer disconnect) is terminal
  // for the receive: the session must settle now, releasing its staging lease
  // and plan claim, rather than at the session deadline.
  TF_ASSERT_OK_AND_ASSIGN(auto session, manager.base()->GetSession(/*uuid=*/3003));
  EXPECT_TRUE(session->TryBeginOp());
  session->Finish(absl::DeadlineExceededError("Socket read timed out"));
  session->EndOp();
  EXPECT_TRUE(session->GetDoneFuture().IsReady());
  EXPECT_THAT(session->GetStatus(),
              StatusIs(absl::StatusCode::kDeadlineExceeded));
  EXPECT_EQ(manager.base()->PoolStagingSummary()[0].free_slots, 2);
  EXPECT_FALSE(manager.base()->HasActivePlan(3003));

  // The failure is reported on the next poll, not after the deadline sweep.
  const auto [done_sending, done_recving, failed_recving] =
      manager.CompleteReadRaw();
  EXPECT_THAT(done_recving, IsEmpty());
  EXPECT_THAT(failed_recving, Contains("pool_reshard_req_3003"));
}

TEST(PoolReshardRecvTest, CancelFreesTheStagingOfAnIdleReceive) {
  constexpr int64_t kStride = 128;
  constexpr int64_t kNumBlocks = 16;
  BoundedPoolTestManager manager(/*slice_byte_size=*/kStride, /*host_blocks=*/1,
                                 /*physical_size=*/kStride * kNumBlocks);

  kv_cache::PoolSpec pool = DensePool("fa", kStride, "bf16");
  pool.num_blocks = kNumBlocks;
  pool.staging_blocks_per_request = 1;
  ABSL_ASSERT_OK(manager.base()->RegisterPools({pool}, /*staging_leases=*/2));
  ASSERT_EQ(manager.base()->PoolStagingSummary()[0].free_slots, 2);

  // No receive under this uuid: nothing to cancel.
  EXPECT_TRUE(manager.CancelPoolReshardRecv(/*uuid=*/3104));

  const StartTransferRequest plan = ValidPlan(/*uuid=*/3004);
  ABSL_ASSERT_OK(
      manager.PoolReshardRegisterRecv(plan, std::vector<int64_t>{0}));
  EXPECT_EQ(manager.base()->PoolStagingSummary()[0].free_slots, 1);

  // A send cancel finds no send and leaves the receive alone.
  EXPECT_TRUE(manager.CancelPoolReshardSend(/*uuid=*/3004));
  EXPECT_EQ(manager.base()->PoolStagingSummary()[0].free_slots, 1);

  // No push arrived, so the cancel frees the staging at once.
  EXPECT_TRUE(manager.CancelPoolReshardRecv(/*uuid=*/3004));
  EXPECT_EQ(manager.base()->PoolStagingSummary()[0].free_slots, 2);
  EXPECT_FALSE(manager.base()->HasActivePlan(3004));

  // The next poll reports the cancelled receive as failed.
  const auto [done_sending, done_recving, failed_recving] =
      manager.CompleteReadRaw();
  EXPECT_THAT(done_recving, IsEmpty());
  EXPECT_THAT(failed_recving, Contains("pool_reshard_req_3004"));
}

TEST(PoolReshardRecvTest, CancelWaitsForAPushInFlight) {
  constexpr int64_t kStride = 128;
  constexpr int64_t kNumBlocks = 16;
  BoundedPoolTestManager manager(/*slice_byte_size=*/kStride, /*host_blocks=*/1,
                                 /*physical_size=*/kStride * kNumBlocks);

  kv_cache::PoolSpec pool = DensePool("fa", kStride, "bf16");
  pool.num_blocks = kNumBlocks;
  pool.staging_blocks_per_request = 1;
  ABSL_ASSERT_OK(manager.base()->RegisterPools({pool}, /*staging_leases=*/2));

  const StartTransferRequest plan = ValidPlan(/*uuid=*/3005);
  ABSL_ASSERT_OK(
      manager.PoolReshardRegisterRecv(plan, std::vector<int64_t>{0}));
  TF_ASSERT_OK_AND_ASSIGN(auto session, manager.base()->GetSession(/*uuid=*/3005));

  // A push is in flight: the staging stays until it ends.
  ASSERT_TRUE(session->TryBeginOp());
  EXPECT_FALSE(manager.CancelPoolReshardRecv(/*uuid=*/3005));
  EXPECT_EQ(manager.base()->PoolStagingSummary()[0].free_slots, 1);
  // No new push is accepted.
  EXPECT_FALSE(session->TryBeginOp());

  session->EndOp();
  EXPECT_TRUE(manager.CancelPoolReshardRecv(/*uuid=*/3005));
  EXPECT_THAT(session->GetStatus(), StatusIs(absl::StatusCode::kCancelled));
  EXPECT_EQ(manager.base()->PoolStagingSummary()[0].free_slots, 2);
}

TEST(PoolReshardRecvTest, CancelWhileTheReceiveIsBeingPrepared) {
  constexpr int64_t kStride = 128;
  constexpr int64_t kNumBlocks = 16;
  BoundedPoolTestManager manager(/*slice_byte_size=*/kStride, /*host_blocks=*/1,
                                 /*physical_size=*/kStride * kNumBlocks);

  kv_cache::PoolSpec pool = DensePool("fa", kStride, "bf16");
  pool.num_blocks = kNumBlocks;
  pool.staging_blocks_per_request = 1;
  ABSL_ASSERT_OK(manager.base()->RegisterPools({pool}, /*staging_leases=*/1));
  ASSERT_EQ(manager.base()->PoolStagingSummary()[0].free_slots, 1);

  // Receive A holds the only staging slot.
  ABSL_ASSERT_OK(manager.PoolReshardRegisterRecv(ValidPlan(/*uuid=*/5001),
                                                 std::vector<int64_t>{0}));
  ASSERT_EQ(manager.base()->PoolStagingSummary()[0].free_slots, 0);

  // Receive B is being prepared: it waits for a staging slot.
  absl::Status b_status;
  std::thread preparing([&manager, &b_status] {
    b_status = manager.PoolReshardRegisterRecv(ValidPlan(/*uuid=*/5002),
                                               std::vector<int64_t>{0});
  });
  absl::SleepFor(absl::Milliseconds(500));

  // B is cancelled while it waits: the pending prepare is still running, so
  // cancel reports not yet settled until B unblocks and exits.
  const bool settled_while_pending =
      manager.CancelPoolReshardRecv(/*uuid=*/5002);

  // A ends, so B can unblock and observe the cancel.
  EXPECT_TRUE(manager.CancelPoolReshardRecv(/*uuid=*/5001));
  preparing.join();

  EXPECT_FALSE(settled_while_pending);
  EXPECT_TRUE(manager.CancelPoolReshardRecv(/*uuid=*/5002));
  EXPECT_THAT(b_status, StatusIs(absl::StatusCode::kCancelled));
  EXPECT_FALSE(manager.base()->GetSession(/*uuid=*/5002).ok());
  EXPECT_EQ(manager.base()->PoolStagingSummary()[0].free_slots, 1);
}

TEST(PoolReshardRecvTest, PrepareThatArrivesAfterItsCancelIsRefused) {
  constexpr int64_t kStride = 128;
  constexpr int64_t kNumBlocks = 16;
  BoundedPoolTestManager manager(/*slice_byte_size=*/kStride, /*host_blocks=*/1,
                                 /*physical_size=*/kStride * kNumBlocks);

  kv_cache::PoolSpec pool = DensePool("fa", kStride, "bf16");
  pool.num_blocks = kNumBlocks;
  pool.staging_blocks_per_request = 1;
  ABSL_ASSERT_OK(manager.base()->RegisterPools({pool}, /*staging_leases=*/1));

  // The cancel overtakes the prepare: nothing is there yet.
  EXPECT_TRUE(manager.CancelPoolReshardRecv(/*uuid=*/6001));

  // The late prepare is refused and takes no staging.
  EXPECT_THAT(manager.PoolReshardRegisterRecv(ValidPlan(/*uuid=*/6001),
                                              std::vector<int64_t>{0}),
              StatusIs(absl::StatusCode::kCancelled));
  EXPECT_FALSE(manager.base()->GetSession(/*uuid=*/6001).ok());
  EXPECT_EQ(manager.base()->PoolStagingSummary()[0].free_slots, 1);

  // Other plans are not affected.
  ABSL_EXPECT_OK(manager.PoolReshardRegisterRecv(ValidPlan(/*uuid=*/6002),
                                                 std::vector<int64_t>{0}));
  EXPECT_TRUE(manager.CancelPoolReshardRecv(/*uuid=*/6002));
}

TEST(PoolReshardSendTest, CancelStopsAnIdleSend) {
  TestManager manager;
  ABSL_ASSERT_OK(manager.base()->RegisterPools({DensePool("fa")}));
  manager.AttachPlaceholderDeviceHold();

  ABSL_ASSERT_OK(manager.AddPoolReshardSend(ValidPlan(/*uuid=*/6101),
                                            std::vector<int64_t>{0}));
  TF_ASSERT_OK_AND_ASSIGN(auto session, manager.GetSession(/*uuid=*/6101));
  ASSERT_FALSE(session->GetDoneFuture().IsReady());

  // A receive cancel finds no receive and leaves the send alone.
  EXPECT_TRUE(manager.CancelPoolReshardRecv(/*uuid=*/6101));
  EXPECT_FALSE(session->GetDoneFuture().IsReady());

  // No copy or push is in flight, so the cancel stops the send at once.
  EXPECT_TRUE(manager.CancelPoolReshardSend(/*uuid=*/6101));
  EXPECT_TRUE(session->GetDoneFuture().IsReady());
  EXPECT_THAT(session->GetStatus(), StatusIs(absl::StatusCode::kCancelled));
}

TEST(PoolReshardSendTest, StartThatArrivesAfterItsCancelIsRefused) {
  TestManager manager;
  ABSL_ASSERT_OK(manager.base()->RegisterPools({DensePool("fa")}));
  manager.AttachPlaceholderDeviceHold();

  // The cancel overtakes the start: nothing is there yet.
  EXPECT_TRUE(manager.CancelPoolReshardSend(/*uuid=*/6102));

  // The late start is refused and leaves no send.
  EXPECT_THAT(manager.PoolReshardPush(ValidPlan(/*uuid=*/6102),
                                      std::vector<int64_t>{0}),
              StatusIs(absl::StatusCode::kCancelled));
  EXPECT_THAT(manager.GetSession(/*uuid=*/6102),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST(PoolReshardSendTest, CancelWhileTheSendIsBeingSetUp) {
  TestManager manager;
  ABSL_ASSERT_OK(manager.base()->RegisterPools({DensePool("fa")}));
  manager.AttachPlaceholderDeviceHold();

  // Hold the start between its first check and the point where it installs
  // the send.
  ABSL_ASSERT_OK(GetFaultInjector().Install({FaultInjectionRule{
      .hook = std::string(hooks::kKvCacheManagerPoolReshardSendSetup),
      .action = FaultInjectionType::kDelay,
      .probability = 1.0,
      .min_delay_ms = 500,
      .max_delay_ms = 500}}));
  absl::Cleanup reset_faults = []() { GetFaultInjector().Reset(); };

  absl::Status start_status;
  std::thread starter([&manager, &start_status]() {
    start_status = manager.PoolReshardPush(ValidPlan(/*uuid=*/6103),
                                           std::vector<int64_t>{0});
  });
  while (GetFaultInjector().GetHitCount(
             hooks::kKvCacheManagerPoolReshardSendSetup) == 0) {
    absl::SleepFor(absl::Milliseconds(1));
  }

  // Setup is still running, so cancel reports not yet settled until starter
  // observes the cancellation and exits.
  EXPECT_FALSE(manager.CancelPoolReshardSend(/*uuid=*/6103));
  starter.join();

  // The start sees the cancel and installs nothing; a re-check is settled.
  EXPECT_TRUE(manager.CancelPoolReshardSend(/*uuid=*/6103));
  EXPECT_THAT(start_status,
              StatusIs(absl::StatusCode::kCancelled,
                       ::testing::HasSubstr("while it was being started")));
  EXPECT_THAT(manager.GetSession(/*uuid=*/6103),
              StatusIs(absl::StatusCode::kNotFound));
}

// ---------------------------------------------------------------------------
// Sub-plan chains: a request coordinated as several pool-reshard plans
// (bounded-staging windows) reports one terminal per role.

StartTransferRequest ChainedRecvPlan(int64_t uuid, int32_t index,
                                     int32_t count) {
  StartTransferRequest plan = ValidPlan(uuid);
  plan.set_req_id("chained_req");
  plan.set_sub_plan_index(index);
  plan.set_sub_plan_count(count);
  // Each sub-plan lands its own destination block.
  plan.mutable_pool_groups(0)->set_dst_device_block_ids(0, index);
  (*plan.mutable_shard_push_schedules())[0]
      .mutable_entries(0)
      ->set_dst_block_id(index);
  return plan;
}

TEST(SubPlanChainTest, ReceiveTerminalWaitsForTheLastSubPlan) {
  TestManager manager;
  ASSERT_TRUE(manager.base()->RegisterPools({DensePool("fa")}).ok());
  manager.AttachPlaceholderDeviceHold();

  ABSL_ASSERT_OK(manager.PoolReshardRegisterRecv(
      ChainedRecvPlan(/*uuid=*/5001, /*index=*/0, /*count=*/3),
      std::vector<int64_t>{0}));
  manager.FinishPoolReshardRecvPool(5001, /*pool_idx=*/0, absl::OkStatus());
  {
    const auto [sent, received, failed] = manager.CompleteReadRaw();
    EXPECT_THAT(received, IsEmpty());
    EXPECT_THAT(failed, IsEmpty());
  }
  // Sub-plans may arrive and settle in any order; the request completes
  // when every one of them has.
  ABSL_ASSERT_OK(manager.PoolReshardRegisterRecv(
      ChainedRecvPlan(5003, /*index=*/2, /*count=*/3), std::vector<int64_t>{2}));
  manager.FinishPoolReshardRecvPool(5003, /*pool_idx=*/0, absl::OkStatus());
  {
    const auto [sent, received, failed] = manager.CompleteReadRaw();
    EXPECT_THAT(received, IsEmpty());
  }
  ABSL_ASSERT_OK(manager.PoolReshardRegisterRecv(
      ChainedRecvPlan(5002, /*index=*/1, /*count=*/3), std::vector<int64_t>{1}));
  manager.FinishPoolReshardRecvPool(5002, /*pool_idx=*/0, absl::OkStatus());
  {
    const auto [sent, received, failed] = manager.CompleteReadRaw();
    EXPECT_THAT(received, Contains("chained_req"));
    EXPECT_THAT(failed, IsEmpty());
  }
  // Reported exactly once.
  {
    const auto [sent, received, failed] = manager.CompleteReadRaw();
    EXPECT_THAT(received, IsEmpty());
  }
}

TEST(SubPlanChainTest, FirstSubPlanFailureFailsTheRequestOnce) {
  TestManager manager;
  ASSERT_TRUE(manager.base()->RegisterPools({DensePool("fa")}).ok());
  manager.AttachPlaceholderDeviceHold();

  ABSL_ASSERT_OK(manager.PoolReshardRegisterRecv(
      ChainedRecvPlan(5011, /*index=*/0, /*count=*/2), std::vector<int64_t>{0}));
  manager.FinishPoolReshardRecvPool(5011, /*pool_idx=*/0,
                                    absl::InternalError("push failed"));
  CompleteReadResult first = manager.CompleteReadWithDetails();
  EXPECT_THAT(first.failed, Contains("chained_req"));
  ASSERT_TRUE(first.details.contains("chained_req"));
  EXPECT_THAT(first.details.at("chained_req").reason.value_or(""),
              ::testing::HasSubstr("sub-plan 0 of 2"));

  // A later sub-plan of the failed request settling cleanly is swallowed:
  // the connector already recomputed the request.
  ABSL_ASSERT_OK(manager.PoolReshardRegisterRecv(
      ChainedRecvPlan(5012, /*index=*/1, /*count=*/2), std::vector<int64_t>{1}));
  manager.FinishPoolReshardRecvPool(5012, /*pool_idx=*/0, absl::OkStatus());
  const auto [sent, received, failed] = manager.CompleteReadRaw();
  EXPECT_THAT(received, IsEmpty());
  EXPECT_THAT(failed, IsEmpty());
}

TEST(SubPlanChainTest, RetryUnderTheSameReqIdIsTrackedAsANewChain) {
  TestManager manager;
  ASSERT_TRUE(manager.base()->RegisterPools({DensePool("fa")}).ok());
  manager.AttachPlaceholderDeviceHold();

  // The first chain fails at sub-plan 0 and is reported.
  ABSL_ASSERT_OK(manager.PoolReshardRegisterRecv(
      ChainedRecvPlan(6001, /*index=*/0, /*count=*/2), std::vector<int64_t>{0}));
  manager.FinishPoolReshardRecvPool(6001, /*pool_idx=*/0,
                                    absl::InternalError("push failed"));
  {
    const auto [sent, received, failed] = manager.CompleteReadRaw();
    EXPECT_THAT(failed, Contains("chained_req"));
  }
  // Its sub-plan 1 is still in flight when the consumer retries the request
  // under the same req_id (a new uuid).
  ABSL_ASSERT_OK(manager.PoolReshardRegisterRecv(
      ChainedRecvPlan(6002, /*index=*/1, /*count=*/2), std::vector<int64_t>{1}));
  ABSL_ASSERT_OK(manager.PoolReshardRegisterRecv(
      ChainedRecvPlan(7001, /*index=*/0, /*count=*/2), std::vector<int64_t>{0}));

  // The stale sub-plan settling neither completes nor fails the retry.
  manager.FinishPoolReshardRecvPool(6002, /*pool_idx=*/0, absl::OkStatus());
  {
    const auto [sent, received, failed] = manager.CompleteReadRaw();
    EXPECT_THAT(received, IsEmpty());
    EXPECT_THAT(failed, IsEmpty());
  }
  manager.FinishPoolReshardRecvPool(7001, /*pool_idx=*/0, absl::OkStatus());
  {
    const auto [sent, received, failed] = manager.CompleteReadRaw();
    EXPECT_THAT(received, IsEmpty());
    EXPECT_THAT(failed, IsEmpty());
  }
  // The retry completes on its own last sub-plan.
  ABSL_ASSERT_OK(manager.PoolReshardRegisterRecv(
      ChainedRecvPlan(7002, /*index=*/1, /*count=*/2), std::vector<int64_t>{1}));
  manager.FinishPoolReshardRecvPool(7002, /*pool_idx=*/0, absl::OkStatus());
  {
    const auto [sent, received, failed] = manager.CompleteReadRaw();
    EXPECT_THAT(received, Contains("chained_req"));
    EXPECT_THAT(failed, IsEmpty());
  }
}

TEST(SubPlanChainTest, StalledChainFailsAfterTheTransferTimeout) {
  TestManager manager(/*timeout_s=*/0.05);
  ASSERT_TRUE(manager.base()->RegisterPools({DensePool("fa")}).ok());
  manager.AttachPlaceholderDeviceHold();

  ABSL_ASSERT_OK(manager.PoolReshardRegisterRecv(
      ChainedRecvPlan(5021, /*index=*/0, /*count=*/2), std::vector<int64_t>{0}));
  manager.FinishPoolReshardRecvPool(5021, /*pool_idx=*/0, absl::OkStatus());
  {
    const auto [sent, received, failed] = manager.CompleteReadRaw();
    EXPECT_THAT(received, IsEmpty());
    EXPECT_THAT(failed, IsEmpty());
  }
  // The second sub-plan never arrives: once the request has had no session
  // for a whole transfer timeout, the sweep fails it so the consumer can
  // recompute instead of waiting forever.
  absl::SleepFor(absl::Milliseconds(120));
  CompleteReadResult swept = manager.CompleteReadWithDetails();
  EXPECT_THAT(swept.failed, Contains("chained_req"));
  ASSERT_TRUE(swept.details.contains("chained_req"));
  EXPECT_THAT(swept.details.at("chained_req").reason.value_or(""),
              ::testing::HasSubstr("sub-plan chain stalled"));
}

TEST(SubPlanChainTest, SinglePlanRequestsReportAtOnce) {
  TestManager manager;
  ASSERT_TRUE(manager.base()->RegisterPools({DensePool("fa")}).ok());
  manager.AttachPlaceholderDeviceHold();

  // sub_plan_count 0 (legacy) and 1 both mean "the whole request".
  StartTransferRequest plan = ValidPlan(/*uuid=*/5031);
  ABSL_ASSERT_OK(
      manager.PoolReshardRegisterRecv(plan, std::vector<int64_t>{0}));
  manager.FinishPoolReshardRecvPool(5031, /*pool_idx=*/0, absl::OkStatus());
  const auto [sent, received, failed] = manager.CompleteReadRaw();
  EXPECT_THAT(received, Contains("pool_reshard_req_5031"));
}

TEST(SubPlanChainTest, SendTerminalWaitsForTheLastSubPlan) {
  TestManager manager;
  ASSERT_TRUE(manager.base()->RegisterPools({DensePool("fa")}).ok());
  manager.AttachPlaceholderDeviceHold();

  ABSL_ASSERT_OK(manager.AddPoolReshardSend(
      ChainedRecvPlan(/*uuid=*/5041, /*index=*/0, /*count=*/2),
      std::vector<int64_t>{0, 1}));
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<TransferSession> sub0,
                       manager.GetSession(5041));
  sub0->Finish();
  {
    const auto [sent, received, failed] = manager.CompleteReadRaw();
    EXPECT_THAT(sent, IsEmpty());
    EXPECT_THAT(failed, IsEmpty());
  }

  ABSL_ASSERT_OK(manager.AddPoolReshardSend(
      ChainedRecvPlan(/*uuid=*/5042, /*index=*/1, /*count=*/2),
      std::vector<int64_t>{0, 1}));
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<TransferSession> sub1,
                       manager.GetSession(5042));
  sub1->Finish();
  {
    const auto [sent, received, failed] = manager.CompleteReadRaw();
    EXPECT_THAT(sent, Contains("chained_req"));
    EXPECT_THAT(failed, IsEmpty());
  }
}

TEST(PoolReshardSessionLookupTest,
     GetSessionResolvesActiveReshardRecvUntilRetired) {
  TestManager manager;
  ABSL_ASSERT_OK(manager.base()->RegisterPools({DensePool("fa")}));
  manager.AttachPlaceholderDeviceHold();

  EXPECT_THAT(manager.GetSession(/*uuid=*/8001),
              StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(manager.base()->GetSession(/*uuid=*/8001),
              StatusIs(absl::StatusCode::kNotFound));

  ABSL_ASSERT_OK(manager.PoolReshardRegisterRecv(ValidPlan(/*uuid=*/8001),
                                                 std::vector<int64_t>{0}));
  absl::StatusOr<std::shared_ptr<TransferSession>> recv_session =
      manager.GetSession(/*uuid=*/8001);
  ABSL_ASSERT_OK(recv_session);
  ASSERT_NE(*recv_session, nullptr);
  EXPECT_FALSE((*recv_session)->GetDoneFuture().IsReady());
  EXPECT_THAT(manager.base()->GetSession(/*uuid=*/8001),
              IsOkAndHolds(*recv_session));

  manager.FinishPoolReshardRecvPool(/*uuid=*/8001, /*pool_idx=*/0,
                                    absl::OkStatus());
  {
    const auto [sent, received, failed] = manager.CompleteReadRaw();
    EXPECT_THAT(received, Contains("pool_reshard_req_8001"));
    EXPECT_THAT(failed, IsEmpty());
  }
  EXPECT_THAT(manager.GetSession(/*uuid=*/8001),
              StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(manager.base()->GetSession(/*uuid=*/8001),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST(PoolReshardSessionLookupTest,
     GetSessionResolvesActiveReshardSendUntilRetired) {
  TestManager manager;
  ABSL_ASSERT_OK(manager.base()->RegisterPools({DensePool("fa")}));
  manager.AttachPlaceholderDeviceHold();

  EXPECT_THAT(manager.GetSession(/*uuid=*/8002),
              StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(manager.base()->GetSession(/*uuid=*/8002),
              StatusIs(absl::StatusCode::kNotFound));

  ABSL_ASSERT_OK(manager.AddPoolReshardSend(ValidPlan(/*uuid=*/8002),
                                            std::vector<int64_t>{0}));
  absl::StatusOr<std::shared_ptr<TransferSession>> send_session =
      manager.GetSession(/*uuid=*/8002);
  ABSL_ASSERT_OK(send_session);
  ASSERT_NE(*send_session, nullptr);
  EXPECT_FALSE((*send_session)->GetDoneFuture().IsReady());
  EXPECT_THAT(manager.base()->GetSession(/*uuid=*/8002),
              IsOkAndHolds(*send_session));

  (*send_session)->Finish();
  {
    const auto [sent, received, failed] = manager.CompleteReadRaw();
    EXPECT_THAT(sent, Contains("pool_reshard_req_8002"));
    EXPECT_THAT(failed, IsEmpty());
  }
  EXPECT_THAT(manager.GetSession(/*uuid=*/8002),
              StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(manager.base()->GetSession(/*uuid=*/8002),
              StatusIs(absl::StatusCode::kNotFound));
}

// A pool plan armed through RegisterActivePlan lands on a legacy
// TransferReceiveSession, which cannot execute pool completions: the
// completion is rejected before any H2D work, leaving the receive untouched.
TEST(PoolReshardSessionLookupTest,
     PoolCompletionOnLegacyArmedReceiverFailsWithoutH2d) {
  TestManager manager;
  ABSL_ASSERT_OK(manager.base()->RegisterPools({DensePool("fa")}));
  ABSL_ASSERT_OK(manager.RegisterActivePlan(
      /*uuid=*/8003, ValidPlan(/*uuid=*/8003), /*is_sender=*/false));
  absl::StatusOr<std::shared_ptr<TransferSession>> recv_session =
      manager.GetSession(/*uuid=*/8003);
  ABSL_ASSERT_OK(recv_session);
  ASSERT_NE(*recv_session, nullptr);

  EXPECT_THAT((*recv_session)
                  ->OnDataReceived(/*major_dimension_idx=*/0,
                                   /*minor_dimension_indices=*/{},
                                   /*shard_ids=*/{}),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       ::testing::HasSubstr("armed on the legacy path")));

  // The rejection precedes ExecuteLayerH2d, so the receive is still live and
  // unfailed.
  EXPECT_FALSE((*recv_session)->GetDoneFuture().IsReady());
  EXPECT_FALSE((*recv_session)->IsDraining());
  ABSL_EXPECT_OK((*recv_session)->GetStatus());
  ABSL_EXPECT_OK(manager.UnregisterActivePlan(/*uuid=*/8003));
}

TEST(ActivePlanTest, RegisteredPlanRetainsPeregrineEndpointForExplicitH2hPush) {
  auto cleanup =
      absl::MakeCleanup([] { unsetenv("TPU_RAIDEN_ENABLE_PEREGRINE"); });
  setenv("TPU_RAIDEN_ENABLE_PEREGRINE", "6", 1);

  TestManager sender;
  TestManager receiver;
  ASSERT_GT(receiver.base()->peregrine_local_port(), 0);
  const std::string receiver_data_ep =
      absl::StrCat(receiver.base()->local_ip(), ":",
                   receiver.base()->local_port().value_or(0));

  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> sender_host,
                       sender.base()->GetHostBuffer(0, 0));
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> receiver_host,
                       receiver.base()->GetHostBuffer(0, 0));
  std::memset(sender_host.data(), 0x5A, 128);
  std::memset(receiver_host.data(), 0x00, 128);

  StartTransferRequest recv_plan = BlockPlan(8004, {0}, {1}, MEMORY_TYPE_DRAM);
  recv_plan.set_expected_block_count(1);
  (*recv_plan.mutable_shard_push_schedules())[0]
      .mutable_entries(0)
      ->set_dst_peer(receiver_data_ep);
  (*recv_plan.mutable_shard_push_schedules())[0]
      .mutable_entries(0)
      ->set_size_bytes(128);
  ABSL_ASSERT_OK(
      receiver.RegisterActivePlan(8004, recv_plan, /*is_sender=*/false));

  StartTransferRequest send_plan = recv_plan;
  send_plan.set_is_sender(true);
  (*send_plan.mutable_shard_push_schedules())[0]
      .mutable_entries(0)
      ->set_dst_peregrine_peer(
          absl::StrCat(receiver.base()->local_ip(), ":",
                       receiver.base()->peregrine_local_port()));
  ABSL_ASSERT_OK(
      sender.RegisterActivePlan(8004, send_plan, /*is_sender=*/true));

  TF_ASSERT_OK_AND_ASSIGN(auto send_session, sender.GetSession(8004));
  ASSERT_TRUE(send_session->plan().has_value());
  const auto& entry = (*send_session->plan())
                          ->request()
                          .shard_push_schedules()
                          .at(0)
                          .entries(0);
  ASSERT_FALSE(entry.dst_peregrine_peer().empty());
  TF_ASSERT_OK_AND_ASSIGN(
      auto push_res,
      sender.base()->H2hWrite(
          transport::PeerEndpoint{entry.dst_peer(), entry.dst_peregrine_peer()},
          /*src_block_ids=*/{0},
          /*dst_block_ids=*/{1}, /*uuid=*/8004,
          /*layer_idx=*/0));
  ABSL_ASSERT_OK(push_res.second.Await());

  const absl::Time deadline = absl::Now() + absl::Seconds(10);
  while (std::memcmp(receiver_host.data() + 128, sender_host.data(), 128) !=
             0 &&
         absl::Now() < deadline) {
    absl::SleepFor(absl::Milliseconds(10));
  }
  EXPECT_EQ(std::memcmp(receiver_host.data() + 128, sender_host.data(), 128),
            0);
  ABSL_EXPECT_OK(sender.UnregisterActivePlan(8004));
  ABSL_EXPECT_OK(receiver.UnregisterActivePlan(8004));
}

class ControllableDmaTestBase : public kv_cache::KVCacheManagerBase {
 public:
  ControllableDmaTestBase(size_t slice_byte_size, int host_blocks,
                          size_t physical_size,
                          std::optional<int> local_port = std::nullopt,
                          size_t num_layers = 1)
      : KVCacheManagerBase(num_layers, /*num_shards=*/1, slice_byte_size,
                           local_port, std::make_optional(host_blocks)) {
    buffer_holds_.resize(num_layers);
    major_dim_size_ = 1;
    for (size_t l = 0; l < num_layers; ++l) {
      buffer_holds_[l].holds.resize(1);
      buffer_holds_[l].physical_size = physical_size;
      layers_[l].shards[0].device_size = physical_size;
    }
  }

  absl::StatusOr<raiden::PjRtCopyFuture> H2dPoolBlocks(
      size_t /*pool_idx*/, absl::Span<const int64_t> /*block_ids*/,
      std::optional<size_t> /*shard_idx*/, std::optional<uint64_t> /*uuid*/,
      std::optional<size_t> /*host_layer_idx*/) override {
    return h2d_.Enqueue();
  }

  absl::StatusOr<raiden::PjRtCopyFuture> D2hPoolBlocks(
      size_t /*pool_idx*/, absl::Span<const int64_t> /*block_ids*/,
      std::optional<size_t> /*shard_idx*/, std::optional<uint64_t> /*uuid*/,
      std::optional<size_t> /*host_layer_idx*/) override {
    return d2h_.Enqueue();
  }

  bool WaitForH2dCount(size_t count, absl::Duration timeout) {
    return h2d_.WaitForCount(count, timeout);
  }
  bool WaitForD2hCount(size_t count, absl::Duration timeout) {
    return d2h_.WaitForCount(count, timeout);
  }
  void FinishH2d(size_t index, absl::Status status = absl::OkStatus()) {
    h2d_.Finish(index, std::move(status));
  }
  void FinishD2h(size_t index, absl::Status status = absl::OkStatus()) {
    d2h_.Finish(index, std::move(status));
  }
  void FinishAllPendingDma(
      absl::Status status = absl::CancelledError("test teardown")) {
    h2d_.FinishAll(status);
    d2h_.FinishAll(status);
  }

 private:
  struct PromiseQueue {
    raiden::PjRtCopyFuture Enqueue() {
      auto [promise, future] = xla::MakePromise<>();
      absl::MutexLock lock(mu);
      promises.emplace_back(std::move(promise));
      return raiden::PjRtCopyFuture(std::move(future), raiden::BufferHolders{});
    }

    bool WaitForCount(size_t count, absl::Duration timeout) {
      absl::MutexLock lock(mu);
      auto cond = [&]() ABSL_SHARED_LOCKS_REQUIRED(mu) {
        return promises.size() >= count;
      };
      return mu.AwaitWithTimeout(absl::Condition(&cond), timeout);
    }

    void Finish(size_t index, absl::Status status) {
      xla::Promise<> promise;
      {
        absl::MutexLock lock(mu);
        ASSERT_TRUE(promises.at(index).has_value());
        promise = std::move(*promises.at(index));
        promises.at(index).reset();
      }
      promise.Set(std::move(status));
    }

    void FinishAll(const absl::Status& status) {
      std::vector<xla::Promise<>> pending;
      {
        absl::MutexLock lock(mu);
        for (auto& slot : promises) {
          if (slot.has_value()) {
            pending.push_back(std::move(*slot));
            slot.reset();
          }
        }
      }
      for (auto& promise : pending) {
        promise.Set(status);
      }
    }

    absl::Mutex mu;
    std::vector<std::optional<xla::Promise<>>> promises ABSL_GUARDED_BY(mu);
  };

  PromiseQueue h2d_;
  PromiseQueue d2h_;
};

class ControllableDmaTestManager : public KVCacheManagerWithTransfer {
 public:
  ControllableDmaTestManager(size_t slice_byte_size, int host_blocks,
                             size_t physical_size,
                             std::optional<int> local_port = std::nullopt,
                             size_t num_layers = 1)
      : ControllableDmaTestManager(std::make_unique<ControllableDmaTestBase>(
            slice_byte_size, host_blocks, physical_size, local_port,
            num_layers)) {}

  ~ControllableDmaTestManager() override { dma_base_->FinishAllPendingDma(); }

  ControllableDmaTestBase* dma_base() { return dma_base_; }

  bool IsTransferSettledForTest(uint64_t uuid) const {
    absl::MutexLock lock(mu_);
    for (const auto& [pending_uuid, pending_root_uuid] :
         pending_pool_reshard_recvs_) {
      if (pending_uuid == uuid ||
          (pending_root_uuid != 0 && pending_root_uuid == uuid)) {
        return false;
      }
    }
    for (const auto& [pending_uuid, pending_root_uuid] :
         pending_pool_reshard_sends_) {
      if (pending_uuid == uuid ||
          (pending_root_uuid != 0 && pending_root_uuid == uuid)) {
        return false;
      }
    }
    for (const auto& [session_uuid, entry] : sessions_) {
      const bool matches_root = entry.root_uuid != 0 && entry.root_uuid == uuid;
      if (session_uuid != uuid && !matches_root) {
        continue;
      }
      if (!entry.session->GetDoneFuture().IsReady()) {
        return false;
      }
    }
    return true;
  }

  bool WaitUntilSendSettled(uint64_t uuid, absl::Duration timeout) const {
    const absl::Time deadline = absl::Now() + timeout;
    while (!IsTransferSettledForTest(uuid) && absl::Now() < deadline) {
      absl::SleepFor(absl::Milliseconds(1));
    }
    return IsTransferSettledForTest(uuid);
  }

 private:
  explicit ControllableDmaTestManager(
      std::unique_ptr<ControllableDmaTestBase> base)
      : KVCacheManagerWithTransfer(
            std::unique_ptr<kv_cache::KVCacheManagerBase>(base.get()),
            /*node_id=*/0, /*local_control_port=*/-1, /*max_blocks=*/0,
            /*num_slots=*/0, /*timeout_s=*/30.0),
        dma_base_(base.release()) {}

  ControllableDmaTestBase* dma_base_;
};

constexpr int64_t kDmaTestStride = 128;
constexpr int64_t kDmaTestNumBlocks = 16;

absl::StatusOr<std::unique_ptr<ControllableDmaTestManager>> MakeDmaManager(
    int staging_leases = 1, int host_blocks = 1,
    std::optional<int> local_port = std::nullopt, size_t num_layers = 1) {
  auto manager = std::make_unique<ControllableDmaTestManager>(
      /*slice_byte_size=*/kDmaTestStride, host_blocks,
      /*physical_size=*/kDmaTestStride * kDmaTestNumBlocks, local_port,
      num_layers);
  if (local_port.has_value() &&
      manager->base()->InitTransportServer() == nullptr) {
    return absl::InternalError("InitTransportServer returned null");
  }
  if (staging_leases > 0) {
    std::vector<kv_cache::PoolSpec> pools;
    pools.reserve(num_layers);
    for (size_t l = 0; l < num_layers; ++l) {
      kv_cache::PoolSpec pool = DensePool(
          l == 0 ? "fa" : absl::StrCat("state_", l), kDmaTestStride, "bf16");
      pool.storage_index = l;
      pool.num_blocks = kDmaTestNumBlocks;
      pool.staging_blocks_per_request = 1;
      pools.push_back(std::move(pool));
    }
    absl::Status status =
        manager->base()->RegisterPools(std::move(pools), staging_leases);
    if (!status.ok()) return status;
  }
  return manager;
}

void LaunchPoolH2d(ControllableDmaTestManager& manager, uint64_t uuid,
                   int64_t block_id, size_t expected_h2d_count,
                   size_t layer_idx = 0) {
  ASSERT_FALSE(manager.base()
                   ->GetBlockChunks(layer_idx, /*shard_idx=*/0,
                                    std::vector<int64_t>{block_id},
                                    /*total_bytes=*/16, uuid,
                                    /*sender_node_id=*/0)
                   .empty());
  ABSL_ASSERT_OK(manager.base()->OnLayerReceived(layer_idx, uuid));
  ASSERT_TRUE(manager.dma_base()->WaitForH2dCount(expected_h2d_count,
                                                  absl::Seconds(2)));
}

TEST(PoolReshardCancelDrainTest,
     CancelReceiveWaitsForInFlightPoolH2dBeforeSettling) {
  TF_ASSERT_OK_AND_ASSIGN(auto manager, MakeDmaManager());
  ASSERT_EQ(manager->base()->PoolStagingSummary()[0].free_slots, 1);

  const StartTransferRequest plan = ValidPlan(/*uuid=*/8101);
  ABSL_ASSERT_OK(
      manager->PoolReshardRegisterRecv(plan, std::vector<int64_t>{0}));
  TF_ASSERT_OK_AND_ASSIGN(auto recv_session, manager->base()->GetSession(8101));
  EXPECT_FALSE(manager->IsTransferSettledForTest(8101));
  EXPECT_EQ(manager->base()->PoolStagingSummary()[0].free_slots, 0);

  // Lease the receive host staging slot (as incoming transport writes do via
  // GetBlockChunks) and launch the pool H2D DMA; the PJRT copy future stays
  // unresolved.
  LaunchPoolH2d(*manager, /*uuid=*/8101, /*block_id=*/0,
                /*expected_h2d_count=*/1);

  // Cancelling while H2D is in flight must return settled=false and keep both
  // the staging lease and active session pinned until the DMA callback fires.
  EXPECT_FALSE(manager->CancelTransferAndCheckSettled(8101));
  EXPECT_FALSE(manager->IsTransferSettledForTest(8101));
  EXPECT_EQ(manager->base()->PoolStagingSummary()[0].free_slots, 0);
  EXPECT_FALSE(recv_session->TryBeginOp());

  // Once the PJRT H2D DMA finishes, the receive settles, releases its staging
  // lease, retires the session on the next check, and surfaces failed_recving.
  manager->dma_base()->FinishH2d(0, absl::OkStatus());
  EXPECT_TRUE(manager->IsTransferSettledForTest(8101));
  EXPECT_EQ(manager->base()->PoolStagingSummary()[0].free_slots, 1);

  CompleteReadResult polled = manager->CompleteReadWithDetails();
  EXPECT_THAT(polled.failed, Contains("pool_reshard_req_8101"));
  EXPECT_THAT(polled.received, IsEmpty());
  ASSERT_TRUE(polled.details.contains("pool_reshard_req_8101"));
  EXPECT_EQ(polled.details.at("pool_reshard_req_8101").code.value_or(""),
            "CANCELLED");
  EXPECT_TRUE(manager->CancelTransferAndCheckSettled(8101));
  EXPECT_THAT(manager->base()->GetSession(8101),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST(PoolReshardCancelDrainTest,
     CancelIdleReceiveSettlesImmediatelyAndRecordsFailure) {
  TF_ASSERT_OK_AND_ASSIGN(auto manager, MakeDmaManager());

  const StartTransferRequest plan = ValidPlan(/*uuid=*/8102);
  ABSL_ASSERT_OK(
      manager->PoolReshardRegisterRecv(plan, std::vector<int64_t>{0}));
  EXPECT_EQ(manager->base()->PoolStagingSummary()[0].free_slots, 0);

  EXPECT_TRUE(manager->CancelTransferAndCheckSettled(8102));
  EXPECT_TRUE(manager->IsTransferSettledForTest(8102));
  EXPECT_EQ(manager->base()->PoolStagingSummary()[0].free_slots, 1);
  EXPECT_THAT(manager->base()->GetSession(8102),
              StatusIs(absl::StatusCode::kNotFound));

  CompleteReadResult polled = manager->CompleteReadWithDetails();
  EXPECT_THAT(polled.failed, Contains("pool_reshard_req_8102"));
  EXPECT_THAT(polled.received, IsEmpty());
}

TEST(PoolReshardCancelDrainTest,
     CancelReceiveTombstoneRejectsLatePoolReshardRegisterRecvWithFifoCap) {
  TF_ASSERT_OK_AND_ASSIGN(auto manager, MakeDmaManager());

  // Unknown UUID cancellation succeeds with settled=true and records a
  // tombstone that blocks a late receiver arm from touching freed HBM blocks.
  EXPECT_TRUE(manager->IsTransferSettledForTest(8201));
  EXPECT_TRUE(manager->CancelTransferAndCheckSettled(8201));
  EXPECT_THAT(manager->PoolReshardRegisterRecv(ValidPlan(8201),
                                               std::vector<int64_t>{0}),
              StatusIs(absl::StatusCode::kCancelled));
  EXPECT_EQ(manager->base()->PoolStagingSummary()[0].free_slots, 1);
  EXPECT_THAT(manager->base()->GetSession(8201),
              StatusIs(absl::StatusCode::kNotFound));

  // Filling the 4096-entry FIFO ring evicts the oldest tombstone (8201) while
  // keeping newer tombstones active.
  for (uint64_t u = 10000; u < 10000 + 4096; ++u) {
    EXPECT_TRUE(manager->CancelTransferAndCheckSettled(u));
  }
  EXPECT_THAT(manager->PoolReshardRegisterRecv(ValidPlan(10000 + 4095),
                                               std::vector<int64_t>{0}),
              StatusIs(absl::StatusCode::kCancelled));
  ABSL_ASSERT_OK(manager->PoolReshardRegisterRecv(ValidPlan(8201),
                                                  std::vector<int64_t>{0}));
  EXPECT_TRUE(manager->CancelTransferAndCheckSettled(8201));
}

TEST(PoolReshardCancelDrainTest,
     CancelSendWaitsForInFlightPoolD2hWithoutDeadlock) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto manager,
      MakeDmaManager(/*staging_leases=*/1, /*host_blocks=*/1, /*local_port=*/0));

  StartTransferRequest plan = ValidPlan(/*uuid=*/8301);
  plan.set_is_sender(true);
  ABSL_ASSERT_OK(manager->PoolReshardPush(plan, std::vector<int64_t>{0}));
  ASSERT_TRUE(manager->dma_base()->WaitForD2hCount(1, absl::Seconds(2)));
  EXPECT_FALSE(manager->IsTransferSettledForTest(8301));
  EXPECT_EQ(manager->base()->PoolStagingSummary()[0].free_slots, 0);

  // D2H DMA is in flight: CancelTransferAndCheckSettled returns false and keeps
  // source blocks and staging lease pinned until D2H completes.
  EXPECT_FALSE(manager->CancelTransferAndCheckSettled(8301));
  EXPECT_FALSE(manager->IsTransferSettledForTest(8301));
  EXPECT_EQ(manager->base()->PoolStagingSummary()[0].free_slots, 0);

  // Completing D2H invokes EndOp without deadlocking and settles the cancelled
  // send once the pipeline thread finishes, without issuing TCP pushes.
  manager->dma_base()->FinishD2h(0, absl::OkStatus());
  EXPECT_TRUE(manager->WaitUntilSendSettled(8301, absl::Seconds(2)));
  EXPECT_EQ(manager->base()->PoolStagingSummary()[0].free_slots, 1);
  EXPECT_TRUE(manager->CancelTransferAndCheckSettled(8301));
  EXPECT_THAT(manager->base()->GetSession(8301),
              StatusIs(absl::StatusCode::kNotFound));
  EXPECT_TRUE(manager->CancelTransferAndCheckSettled(999999));
  EXPECT_TRUE(manager->IsTransferSettledForTest(999999));
}

TEST(PoolReshardCancelDrainTest,
     ConcurrentCancelSendAndD2hCompletionNeverDeadlocks) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto manager,
      MakeDmaManager(/*staging_leases=*/1, /*host_blocks=*/1, /*local_port=*/0));

  for (size_t i = 0; i < 32; ++i) {
    const uint64_t uuid = 8400 + i;
    StartTransferRequest plan = ValidPlan(static_cast<int64_t>(uuid));
    plan.set_is_sender(true);
    ABSL_ASSERT_OK(manager->PoolReshardPush(plan, std::vector<int64_t>{0}));
    ASSERT_TRUE(manager->dma_base()->WaitForD2hCount(i + 1, absl::Seconds(2)));

    std::thread canceller([&]() {
      (void)manager->CancelTransferAndCheckSettled(uuid);
    });
    std::thread finisher([&]() {
      manager->dma_base()->FinishD2h(
          i, absl::InternalError("simulated concurrent d2h completion"));
    });
    canceller.join();
    finisher.join();

    EXPECT_TRUE(manager->WaitUntilSendSettled(uuid, absl::Seconds(2)));
    EXPECT_EQ(manager->base()->PoolStagingSummary()[0].free_slots, 1);
    EXPECT_TRUE(manager->CancelTransferAndCheckSettled(uuid));
  }
}

StartTransferRequest WindowedSubPlanBase(int64_t sub_uuid, int64_t root_uuid,
                                         const std::string& req_id,
                                         int32_t block_id,
                                         bool is_sender = false,
                                         int32_t sub_plan_index = 0,
                                         int32_t sub_plan_count = 0) {
  StartTransferRequest plan = ValidPlan(sub_uuid);
  plan.set_req_id(req_id);
  plan.set_is_sender(is_sender);
  if (root_uuid != 0) {
    plan.set_root_uuid(root_uuid);
  }
  if (sub_plan_count > 0) {
    plan.set_sub_plan_index(sub_plan_index);
    plan.set_sub_plan_count(sub_plan_count);
  }
  plan.mutable_pool_groups(0)->set_dst_device_block_ids(0, block_id);
  auto* entry = (*plan.mutable_shard_push_schedules())[0].mutable_entries(0);
  entry->set_src_block_id(block_id);
  entry->set_dst_block_id(block_id);
  return plan;
}

TEST(PoolReshardCancelDrainTest,
     CancelReceiveCoversLaterSubPlanH2dDrainBlocksLateArmAndAllowsRetry) {
  TF_ASSERT_OK_AND_ASSIGN(auto manager, MakeDmaManager());

  constexpr int64_t kRootUuid = 8500;
  constexpr int64_t kSub1Uuid = 8501;
  constexpr int64_t kSub2Uuid = 8502;
  const std::string kReqId = "windowed_recv_req";

  // Sub-plan 0 completes H2D and retires cleanly via CompleteReadWithDetails.
  StartTransferRequest sub0_plan = WindowedSubPlanBase(
      kRootUuid, kRootUuid, kReqId, /*block_id=*/0, /*is_sender=*/false, 0, 3);
  ABSL_ASSERT_OK(
      manager->PoolReshardRegisterRecv(sub0_plan, std::vector<int64_t>{0}));
  LaunchPoolH2d(*manager, kRootUuid, /*block_id=*/0, /*expected_h2d_count=*/1);
  manager->dma_base()->FinishH2d(0, absl::OkStatus());
  {
    CompleteReadResult polled = manager->CompleteReadWithDetails();
    EXPECT_THAT(polled.received, IsEmpty());
    EXPECT_THAT(polled.failed, IsEmpty());
  }
  EXPECT_EQ(manager->base()->PoolStagingSummary()[0].free_slots, 1);

  // Sub-plan 1 runs under a derived UUID and launches H2D (unresolved promise).
  StartTransferRequest sub1_plan = WindowedSubPlanBase(
      kSub1Uuid, kRootUuid, kReqId, /*block_id=*/1, /*is_sender=*/false, 1, 3);
  ABSL_ASSERT_OK(
      manager->PoolReshardRegisterRecv(sub1_plan, std::vector<int64_t>{1}));
  TF_ASSERT_OK_AND_ASSIGN(auto sub1_session,
                       manager->base()->GetSession(kSub1Uuid));
  LaunchPoolH2d(*manager, kSub1Uuid, /*block_id=*/1, /*expected_h2d_count=*/2);

  // Caller only knows kRootUuid: both IsTransferSettledForTest and
  // CancelTransferAndCheckSettled must detect and drain sub-plan 1.
  EXPECT_FALSE(manager->IsTransferSettledForTest(kRootUuid));
  EXPECT_FALSE(manager->CancelTransferAndCheckSettled(kRootUuid));
  EXPECT_FALSE(manager->IsTransferSettledForTest(kRootUuid));
  EXPECT_EQ(manager->base()->PoolStagingSummary()[0].free_slots, 0);
  EXPECT_FALSE(sub1_session->TryBeginOp());

  // Late sub-plan 2 arm for the cancelled chain must be refused immediately.
  StartTransferRequest sub2_plan = WindowedSubPlanBase(
      kSub2Uuid, kRootUuid, kReqId, /*block_id=*/2, /*is_sender=*/false, 2, 3);
  EXPECT_THAT(
      manager->PoolReshardRegisterRecv(sub2_plan, std::vector<int64_t>{2}),
      StatusIs(absl::StatusCode::kCancelled));
  EXPECT_THAT(manager->base()->GetSession(kSub2Uuid),
              StatusIs(absl::StatusCode::kNotFound));

  // Once sub-plan 1's H2D finishes, the chain settles and surfaces CANCELLED.
  manager->dma_base()->FinishH2d(1, absl::OkStatus());
  EXPECT_TRUE(manager->IsTransferSettledForTest(kRootUuid));
  EXPECT_EQ(manager->base()->PoolStagingSummary()[0].free_slots, 1);
  EXPECT_TRUE(manager->CancelTransferAndCheckSettled(kRootUuid));
  EXPECT_THAT(manager->base()->GetSession(kSub1Uuid),
              StatusIs(absl::StatusCode::kNotFound));

  CompleteReadResult polled = manager->CompleteReadWithDetails();
  EXPECT_THAT(polled.failed, Contains(kReqId));
  EXPECT_THAT(polled.received, IsEmpty());
  ASSERT_TRUE(polled.details.contains(kReqId));
  EXPECT_EQ(polled.details.at(kReqId).code.value_or(""), "CANCELLED");

  // Retrying the same req_id with a fresh root UUID succeeds cleanly while a
  // stale sub-plan from the cancelled root UUID is still refused.
  constexpr int64_t kRetryRootUuid = 8600;
  constexpr int64_t kRetrySub1Uuid = 8601;
  StartTransferRequest retry_sub0 =
      WindowedSubPlanBase(kRetryRootUuid, kRetryRootUuid, kReqId,
                          /*block_id=*/0, /*is_sender=*/false, 0, 2);
  ABSL_ASSERT_OK(
      manager->PoolReshardRegisterRecv(retry_sub0, std::vector<int64_t>{0}));

  StartTransferRequest stale_sub2 = WindowedSubPlanBase(
      /*sub_uuid=*/8503, kRootUuid, kReqId, /*block_id=*/2, /*is_sender=*/false,
      2, 3);
  EXPECT_THAT(
      manager->PoolReshardRegisterRecv(stale_sub2, std::vector<int64_t>{2}),
      StatusIs(absl::StatusCode::kCancelled));
  LaunchPoolH2d(*manager, kRetryRootUuid, /*block_id=*/0,
                /*expected_h2d_count=*/3);
  manager->dma_base()->FinishH2d(2, absl::OkStatus());
  EXPECT_THAT(manager->CompleteReadWithDetails().received, IsEmpty());

  StartTransferRequest retry_sub1 =
      WindowedSubPlanBase(kRetrySub1Uuid, kRetryRootUuid, kReqId,
                          /*block_id=*/1, /*is_sender=*/false, 1, 2);
  ABSL_ASSERT_OK(
      manager->PoolReshardRegisterRecv(retry_sub1, std::vector<int64_t>{1}));
  LaunchPoolH2d(*manager, kRetrySub1Uuid, /*block_id=*/1,
                /*expected_h2d_count=*/4);
  manager->dma_base()->FinishH2d(3, absl::OkStatus());
  CompleteReadResult retry_polled = manager->CompleteReadWithDetails();
  EXPECT_THAT(retry_polled.received, Contains(kReqId));
  EXPECT_THAT(retry_polled.failed, IsEmpty());
}

TEST(PoolReshardCancelDrainTest,
     CancelReceiveWithoutRootUuidFieldFallsBackToAnchoredSubPlanChain) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto manager, MakeDmaManager(/*staging_leases=*/2, /*host_blocks=*/2));

  constexpr int64_t kRootUuid = 8550;
  constexpr int64_t kSub1Uuid = 8551;
  constexpr int64_t kSub2Uuid = 8552;
  const std::string kReqId = "legacy_windowed_recv_req";

  // root_uuid == 0 simulates a legacy controller: sub-plan 0 anchors the chain.
  StartTransferRequest sub0_plan =
      WindowedSubPlanBase(kRootUuid, /*root_uuid=*/0, kReqId, /*block_id=*/0,
                          /*is_sender=*/false, 0, 3);
  ABSL_ASSERT_OK(
      manager->PoolReshardRegisterRecv(sub0_plan, std::vector<int64_t>{0}));
  LaunchPoolH2d(*manager, kRootUuid, /*block_id=*/0, /*expected_h2d_count=*/1);
  manager->dma_base()->FinishH2d(0, absl::OkStatus());
  EXPECT_THAT(manager->CompleteReadWithDetails().received, IsEmpty());

  StartTransferRequest sub1_plan =
      WindowedSubPlanBase(kSub1Uuid, /*root_uuid=*/0, kReqId, /*block_id=*/1,
                          /*is_sender=*/false, 1, 3);
  ABSL_ASSERT_OK(
      manager->PoolReshardRegisterRecv(sub1_plan, std::vector<int64_t>{1}));
  LaunchPoolH2d(*manager, kSub1Uuid, /*block_id=*/1, /*expected_h2d_count=*/2);

  EXPECT_FALSE(manager->IsTransferSettledForTest(kRootUuid));
  EXPECT_FALSE(manager->CancelTransferAndCheckSettled(kRootUuid));
  StartTransferRequest sub2_plan =
      WindowedSubPlanBase(kSub2Uuid, /*root_uuid=*/0, kReqId, /*block_id=*/2,
                          /*is_sender=*/false, 2, 3);
  EXPECT_THAT(
      manager->PoolReshardRegisterRecv(sub2_plan, std::vector<int64_t>{2}),
      StatusIs(absl::StatusCode::kCancelled));
  EXPECT_THAT(manager->base()->GetSession(kSub2Uuid),
              StatusIs(absl::StatusCode::kNotFound));

  manager->dma_base()->FinishH2d(1, absl::OkStatus());
  EXPECT_TRUE(manager->IsTransferSettledForTest(kRootUuid));
  EXPECT_EQ(manager->base()->PoolStagingSummary()[0].free_slots, 2);
  EXPECT_TRUE(manager->CancelTransferAndCheckSettled(kRootUuid));
  EXPECT_THAT(manager->base()->GetSession(kSub1Uuid),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST(PoolReshardCancelDrainTest,
     CancelSendCoversLaterSubPlanD2hDrainBlocksLateDispatchAndAllowsRetry) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto manager,
      MakeDmaManager(/*staging_leases=*/1, /*host_blocks=*/1, /*local_port=*/0));

  constexpr int64_t kRootUuid = 8700;
  constexpr int64_t kSub1Uuid = 8701;
  constexpr int64_t kSub2Uuid = 8702;
  const std::string kReqId = "windowed_send_req";

  // Sparse sender case: this rank only participates starting at sub-plan 1
  // (never received sub-plan 0), and its D2H DMA stays in flight.
  StartTransferRequest sub1_plan = WindowedSubPlanBase(
      kSub1Uuid, kRootUuid, kReqId, /*block_id=*/1, /*is_sender=*/true, 1, 3);
  ABSL_ASSERT_OK(manager->PoolReshardPush(sub1_plan, std::vector<int64_t>{1}));
  ASSERT_TRUE(manager->dma_base()->WaitForD2hCount(1, absl::Seconds(2)));
  EXPECT_EQ(manager->base()->PoolStagingSummary()[0].free_slots, 0);

  // Caller only knows kRootUuid: both IsTransferSettledForTest and
  // CancelTransferAndCheckSettled must detect and drain sub-plan 1.
  EXPECT_FALSE(manager->IsTransferSettledForTest(kRootUuid));
  EXPECT_FALSE(manager->CancelTransferAndCheckSettled(kRootUuid));
  EXPECT_FALSE(manager->IsTransferSettledForTest(kRootUuid));
  EXPECT_EQ(manager->base()->PoolStagingSummary()[0].free_slots, 0);

  // Late sub-plan 2 dispatch for the cancelled chain must be refused without
  // issuing another D2H.
  StartTransferRequest sub2_plan = WindowedSubPlanBase(
      kSub2Uuid, kRootUuid, kReqId, /*block_id=*/2, /*is_sender=*/true, 2, 3);
  EXPECT_THAT(manager->PoolReshardPush(sub2_plan, std::vector<int64_t>{2}),
              StatusIs(absl::StatusCode::kCancelled));
  EXPECT_THAT(manager->base()->GetSession(kSub2Uuid),
              StatusIs(absl::StatusCode::kNotFound));

  // Completing sub-plan 1's D2H settles the chain and releases staging.
  manager->dma_base()->FinishD2h(0, absl::OkStatus());
  EXPECT_TRUE(manager->WaitUntilSendSettled(kRootUuid, absl::Seconds(2)));
  EXPECT_EQ(manager->base()->PoolStagingSummary()[0].free_slots, 1);
  EXPECT_TRUE(manager->CancelTransferAndCheckSettled(kRootUuid));
  EXPECT_THAT(manager->base()->GetSession(kSub1Uuid),
              StatusIs(absl::StatusCode::kNotFound));

  // Retrying the same req_id under a fresh root UUID succeeds cleanly.
  constexpr int64_t kRetryRootUuid = 8800;
  constexpr int64_t kRetrySub1Uuid = 8801;
  StartTransferRequest retry_sub1 =
      WindowedSubPlanBase(kRetrySub1Uuid, kRetryRootUuid, kReqId,
                          /*block_id=*/1, /*is_sender=*/true, 1, 2);
  ABSL_ASSERT_OK(manager->PoolReshardPush(retry_sub1, std::vector<int64_t>{1}));
  ASSERT_TRUE(manager->dma_base()->WaitForD2hCount(2, absl::Seconds(2)));
  EXPECT_FALSE(manager->IsTransferSettledForTest(kRetryRootUuid));
  EXPECT_FALSE(manager->CancelTransferAndCheckSettled(kRetryRootUuid));
  manager->dma_base()->FinishD2h(1, absl::OkStatus());
  EXPECT_TRUE(manager->WaitUntilSendSettled(kRetryRootUuid, absl::Seconds(2)));
  EXPECT_TRUE(manager->CancelTransferAndCheckSettled(kRetryRootUuid));
}

TEST(PoolReshardCancelDrainTest,
     CancelSendWithoutRootUuidFieldFallsBackToAnchoredSubPlanChain) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto receiver,
      MakeDmaManager(/*staging_leases=*/2, /*host_blocks=*/2, /*local_port=*/0));
  const std::string receiver_ep =
      absl::StrCat(receiver->base()->local_ip(), ":",
                   receiver->base()->local_port().value_or(0));

  TF_ASSERT_OK_AND_ASSIGN(
      auto sender,
      MakeDmaManager(/*staging_leases=*/2, /*host_blocks=*/2, /*local_port=*/0));

  constexpr int64_t kRootUuid = 8650;
  constexpr int64_t kSub1Uuid = 8651;
  constexpr int64_t kSub2Uuid = 8652;
  const std::string kReqId = "legacy_windowed_send_req";

  // root_uuid == 0 simulates a legacy controller: sub-plan 0 anchors the chain.
  StartTransferRequest sub0_recv =
      WindowedSubPlanBase(kRootUuid, /*root_uuid=*/0, kReqId, /*block_id=*/0,
                          /*is_sender=*/false, 0, 3);
  ABSL_ASSERT_OK(
      receiver->PoolReshardRegisterRecv(sub0_recv, std::vector<int64_t>{0}));

  StartTransferRequest sub0_send =
      WindowedSubPlanBase(kRootUuid, /*root_uuid=*/0, kReqId, /*block_id=*/0,
                          /*is_sender=*/true, 0, 3);
  (*sub0_send.mutable_shard_push_schedules())[0]
      .mutable_entries(0)
      ->set_dst_peer(receiver_ep);
  ABSL_ASSERT_OK(sender->PoolReshardPush(sub0_send, std::vector<int64_t>{0}));
  ASSERT_TRUE(sender->dma_base()->WaitForD2hCount(1, absl::Seconds(2)));
  sender->dma_base()->FinishD2h(0, absl::OkStatus());
  ASSERT_TRUE(receiver->dma_base()->WaitForH2dCount(1, absl::Seconds(2)));
  receiver->dma_base()->FinishH2d(0, absl::OkStatus());
  ASSERT_TRUE(sender->WaitUntilSendSettled(kRootUuid, absl::Seconds(2)));
  EXPECT_THAT(sender->CompleteReadWithDetails().sent, IsEmpty());
  EXPECT_EQ(sender->base()->PoolStagingSummary()[0].free_slots, 2);

  // Sub-plan 1 runs under a derived UUID with root_uuid == 0 and in-flight D2H.
  StartTransferRequest sub1_send =
      WindowedSubPlanBase(kSub1Uuid, /*root_uuid=*/0, kReqId, /*block_id=*/1,
                          /*is_sender=*/true, 1, 3);
  ABSL_ASSERT_OK(sender->PoolReshardPush(sub1_send, std::vector<int64_t>{1}));
  ASSERT_TRUE(sender->dma_base()->WaitForD2hCount(2, absl::Seconds(2)));
  EXPECT_EQ(sender->base()->PoolStagingSummary()[0].free_slots, 1);

  EXPECT_FALSE(sender->IsTransferSettledForTest(kRootUuid));
  EXPECT_FALSE(sender->CancelTransferAndCheckSettled(kRootUuid));
  EXPECT_FALSE(sender->IsTransferSettledForTest(kRootUuid));

  StartTransferRequest sub2_send =
      WindowedSubPlanBase(kSub2Uuid, /*root_uuid=*/0, kReqId, /*block_id=*/2,
                          /*is_sender=*/true, 2, 3);
  EXPECT_THAT(sender->PoolReshardPush(sub2_send, std::vector<int64_t>{2}),
              StatusIs(absl::StatusCode::kCancelled));
  EXPECT_THAT(sender->base()->GetSession(kSub2Uuid),
              StatusIs(absl::StatusCode::kNotFound));

  sender->dma_base()->FinishD2h(1, absl::OkStatus());
  EXPECT_TRUE(sender->WaitUntilSendSettled(kRootUuid, absl::Seconds(2)));
  EXPECT_EQ(sender->base()->PoolStagingSummary()[0].free_slots, 2);
  EXPECT_TRUE(sender->CancelTransferAndCheckSettled(kRootUuid));
  EXPECT_THAT(sender->base()->GetSession(kSub1Uuid),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST(PoolReshardCancelDrainTest,
     CancelSendWhileLaterSubPlanPendingSetupBlocksStart) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto manager,
      MakeDmaManager(/*staging_leases=*/1, /*host_blocks=*/1, /*local_port=*/0));

  ABSL_ASSERT_OK(GetFaultInjector().Install({FaultInjectionRule{
      .hook = std::string(hooks::kKvCacheManagerPoolReshardSendSetup),
      .action = FaultInjectionType::kDelay,
      .probability = 1.0,
      .min_delay_ms = 400,
      .max_delay_ms = 400}}));
  absl::Cleanup reset_faults = []() { GetFaultInjector().Reset(); };

  constexpr int64_t kRootUuid = 8750;
  constexpr int64_t kSub1Uuid = 8751;
  StartTransferRequest sub1_send =
      WindowedSubPlanBase(kSub1Uuid, kRootUuid, "pending_windowed_send_req",
                          /*block_id=*/1, /*is_sender=*/true, 1, 2);
  absl::Status start_status;
  std::thread starter([&]() {
    start_status = manager->PoolReshardPush(sub1_send, std::vector<int64_t>{1});
  });
  while (GetFaultInjector().GetHitCount(
             hooks::kKvCacheManagerPoolReshardSendSetup) == 0) {
    absl::SleepFor(absl::Milliseconds(1));
  }

  EXPECT_FALSE(manager->IsTransferSettledForTest(kRootUuid));
  EXPECT_FALSE(manager->CancelTransferAndCheckSettled(kRootUuid));
  starter.join();

  EXPECT_THAT(start_status, StatusIs(absl::StatusCode::kCancelled));
  EXPECT_TRUE(manager->IsTransferSettledForTest(kRootUuid));
  EXPECT_TRUE(manager->CancelTransferAndCheckSettled(kRootUuid));
  EXPECT_THAT(manager->base()->GetSession(kSub1Uuid),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST(PoolReshardCancelDrainTest,
     CancelReceiveWhileLaterSubPlanPendingPrepDrainsActiveSibling) {
  TF_ASSERT_OK_AND_ASSIGN(auto manager, MakeDmaManager());

  constexpr int64_t kRootUuid = 8520;
  constexpr int64_t kSub1Uuid = 8521;
  const std::string kReqId = "pending_windowed_recv_req";

  // Sub-plan 0 holds the only staging slot (idle, no push arrived yet).
  StartTransferRequest sub0_recv = WindowedSubPlanBase(
      kRootUuid, kRootUuid, kReqId, /*block_id=*/0, /*is_sender=*/false, 0, 2);
  ABSL_ASSERT_OK(
      manager->PoolReshardRegisterRecv(sub0_recv, std::vector<int64_t>{0}));
  ASSERT_EQ(manager->base()->PoolStagingSummary()[0].free_slots, 0);

  // Sub-plan 1 blocks in AcquirePoolStagingLease while pending preparation.
  StartTransferRequest sub1_recv = WindowedSubPlanBase(
      kSub1Uuid, kRootUuid, kReqId, /*block_id=*/1, /*is_sender=*/false, 1, 2);
  absl::Status sub1_status;
  std::thread preparing([&]() {
    sub1_status =
        manager->PoolReshardRegisterRecv(sub1_recv, std::vector<int64_t>{1});
  });
  const absl::Time wait_deadline = absl::Now() + absl::Seconds(2);
  while (manager->IsTransferSettledForTest(kSub1Uuid) &&
         absl::Now() < wait_deadline) {
    absl::SleepFor(absl::Milliseconds(1));
  }
  ASSERT_FALSE(manager->IsTransferSettledForTest(kSub1Uuid));
  ASSERT_FALSE(manager->IsTransferSettledForTest(kRootUuid));

  // Cancelling kRootUuid must return false while sub-plan 1 is pending, AND
  // finish sub-plan 0 immediately so sub-plan 1 unblocks and cancels cleanly
  // without waiting for the staging lease timeout.
  EXPECT_FALSE(manager->CancelTransferAndCheckSettled(kRootUuid));
  preparing.join();

  EXPECT_THAT(sub1_status, StatusIs(absl::StatusCode::kCancelled));
  EXPECT_TRUE(manager->IsTransferSettledForTest(kRootUuid));
  EXPECT_EQ(manager->base()->PoolStagingSummary()[0].free_slots, 1);
  EXPECT_TRUE(manager->CancelTransferAndCheckSettled(kRootUuid));
  EXPECT_THAT(manager->base()->GetSession(kRootUuid),
              StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(manager->base()->GetSession(kSub1Uuid),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST(PoolReshardCancelDrainTest,
     CancelAndIsSettledZeroLeavesActiveTransferSessionsUntouched) {
  TestManager manager;
  ABSL_ASSERT_OK(manager.base()->RegisterPools({DensePool("fa")}));

  constexpr uint64_t kRecvUuid = 8901;
  constexpr uint64_t kSendUuid = 8902;
  constexpr uint64_t kActiveRecvUuid = 8903;
  constexpr uint64_t kActiveSendUuid = 8904;

  ABSL_ASSERT_OK(manager.RegisterRecv(kRecvUuid, "legacy_recv",
                                      /*expected_block_count=*/1));
  EXPECT_EQ(
      manager.NotifyForRead("legacy_send", kSendUuid,
                            /*block_ids=*/{0},
                            /*deadline=*/std::nullopt, BlockLocation::kHost),
      static_cast<int64_t>(kSendUuid));
  ABSL_ASSERT_OK(manager.RegisterActivePlan(
      kActiveRecvUuid, BlockPlan(kActiveRecvUuid, {0}, {1}, MEMORY_TYPE_DRAM),
      /*is_sender=*/false));
  StartTransferRequest active_send_plan =
      BlockPlan(kActiveSendUuid, {0}, {1}, MEMORY_TYPE_DRAM);
  active_send_plan.set_is_sender(true);
  ABSL_ASSERT_OK(manager.RegisterActivePlan(kActiveSendUuid, active_send_plan,
                                            /*is_sender=*/true));

  TF_ASSERT_OK_AND_ASSIGN(auto recv_session, manager.GetSession(kRecvUuid));
  TF_ASSERT_OK_AND_ASSIGN(auto send_session, manager.GetSession(kSendUuid));
  TF_ASSERT_OK_AND_ASSIGN(auto active_recv_session,
                       manager.GetSession(kActiveRecvUuid));
  TF_ASSERT_OK_AND_ASSIGN(auto active_send_session,
                       manager.GetSession(kActiveSendUuid));

  // Cancelling uuid=0 must not match unrelated sessions registered under
  // non-zero uuids (regression guard against root_uuid==0 default match).
  EXPECT_TRUE(manager.CancelTransferAndCheckSettled(/*uuid=*/0));

  EXPECT_FALSE(recv_session->GetDoneFuture().IsReady());
  EXPECT_FALSE(send_session->GetDoneFuture().IsReady());
  EXPECT_FALSE(active_recv_session->GetDoneFuture().IsReady());
  EXPECT_FALSE(active_send_session->GetDoneFuture().IsReady());

  // RegisterActivePlan sessions stamped with a root_uuid are drained by their
  // root cancel consistently with the pre-registration root cancel check.
  constexpr uint64_t kActiveChainRoot = 8909;
  constexpr uint64_t kActiveChainSub = 8910;
  StartTransferRequest chained_active_recv =
      BlockPlan(kActiveChainSub, {0}, {1}, MEMORY_TYPE_DRAM);
  chained_active_recv.set_root_uuid(kActiveChainRoot);
  ABSL_ASSERT_OK(manager.RegisterActivePlan(
      kActiveChainSub, chained_active_recv, /*is_sender=*/false));
  EXPECT_TRUE(manager.CancelTransferAndCheckSettled(kActiveChainRoot));
  EXPECT_THAT(manager.GetSession(kActiveChainSub),
              StatusIs(absl::StatusCode::kNotFound));

  // Clean up remaining active sessions.
  EXPECT_TRUE(manager.CancelTransferAndCheckSettled(kRecvUuid));
  EXPECT_TRUE(manager.CancelTransferAndCheckSettled(kSendUuid));
  EXPECT_TRUE(manager.CancelTransferAndCheckSettled(kActiveRecvUuid));
  EXPECT_TRUE(manager.CancelTransferAndCheckSettled(kActiveSendUuid));
}

TEST(PoolReshardCancelDrainTest,
     CancelReceiveWithUnpolledDoneSub0AndActiveSub1DefersFailureUntilDrain) {
  TF_ASSERT_OK_AND_ASSIGN(auto manager, MakeDmaManager());

  constexpr int64_t kRootUuid = 8920;
  constexpr int64_t kSub1Uuid = 8921;
  const std::string kReqId = "r1_unpolled_sub0_active_sub1_req";

  // Sub-plan 0 completes H2D OK without an intervening
  // CompleteReadWithDetails() poll, so it remains in sessions_ with Done() ==
  // true and status OK.
  StartTransferRequest sub0_plan = WindowedSubPlanBase(
      kRootUuid, kRootUuid, kReqId, /*block_id=*/0, /*is_sender=*/false, 0, 2);
  ABSL_ASSERT_OK(
      manager->PoolReshardRegisterRecv(sub0_plan, std::vector<int64_t>{0}));
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<TransferSession> sub0_session,
                       manager->base()->GetSession(kRootUuid));
  LaunchPoolH2d(*manager, kRootUuid, /*block_id=*/0, /*expected_h2d_count=*/1);
  manager->dma_base()->FinishH2d(0, absl::OkStatus());
  ASSERT_TRUE(sub0_session->GetDoneFuture().IsReady());
  ABSL_ASSERT_OK(sub0_session->GetStatus());
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<TransferSession> still_registered_sub0,
                       manager->base()->GetSession(kRootUuid));
  EXPECT_EQ(still_registered_sub0, sub0_session);

  // Sub-plan 1 registers and pauses inside PJRT H2D (!Done()).
  StartTransferRequest sub1_plan = WindowedSubPlanBase(
      kSub1Uuid, kRootUuid, kReqId, /*block_id=*/1, /*is_sender=*/false, 1, 2);
  ABSL_ASSERT_OK(
      manager->PoolReshardRegisterRecv(sub1_plan, std::vector<int64_t>{1}));
  LaunchPoolH2d(*manager, kSub1Uuid, /*block_id=*/1, /*expected_h2d_count=*/2);

  // Cancelling kRootUuid must leave sub0's terminal OK status intact, report
  // settled=false while sub1 H2D is still in flight, and emit no premature
  // terminal via CompleteReadWithDetails().
  EXPECT_FALSE(manager->CancelTransferAndCheckSettled(kRootUuid));
  EXPECT_FALSE(manager->IsTransferSettledForTest(kRootUuid));
  ABSL_EXPECT_OK(sub0_session->GetStatus());
  {
    CompleteReadResult while_draining = manager->CompleteReadWithDetails();
    EXPECT_THAT(while_draining.sent, IsEmpty());
    EXPECT_THAT(while_draining.received, IsEmpty());
    EXPECT_THAT(while_draining.failed, IsEmpty());
  }

  // Releasing sub-plan 1's H2D settles the chain and surfaces failed once.
  manager->dma_base()->FinishH2d(1, absl::OkStatus());
  EXPECT_TRUE(manager->IsTransferSettledForTest(kRootUuid));
  {
    CompleteReadResult settled = manager->CompleteReadWithDetails();
    EXPECT_THAT(settled.sent, IsEmpty());
    EXPECT_THAT(settled.received, IsEmpty());
    EXPECT_THAT(settled.failed, ElementsAre(kReqId));
    ASSERT_TRUE(settled.details.contains(kReqId));
    EXPECT_EQ(settled.details.at(kReqId).code.value_or(""), "CANCELLED");
  }
  {
    CompleteReadResult second_poll = manager->CompleteReadWithDetails();
    EXPECT_THAT(second_poll.sent, IsEmpty());
    EXPECT_THAT(second_poll.received, IsEmpty());
    EXPECT_THAT(second_poll.failed, IsEmpty());
  }
}

TEST(SubPlanChainTest,
     SiblingFailureWhileOtherSubPlanH2dActiveDefersFailureUntilDmaSettles) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto manager, MakeDmaManager(/*staging_leases=*/2, /*host_blocks=*/2));

  constexpr int64_t kRootUuid = 8930;
  constexpr int64_t kSub1Uuid = 8931;
  const std::string kReqId = "sibling_failure_while_dma_active_req";

  StartTransferRequest sub0_plan = WindowedSubPlanBase(
      kRootUuid, kRootUuid, kReqId, /*block_id=*/0, /*is_sender=*/false, 0, 2);
  ABSL_ASSERT_OK(
      manager->PoolReshardRegisterRecv(sub0_plan, std::vector<int64_t>{0}));

  StartTransferRequest sub1_plan = WindowedSubPlanBase(
      kSub1Uuid, kRootUuid, kReqId, /*block_id=*/1, /*is_sender=*/false, 1, 2);
  ABSL_ASSERT_OK(
      manager->PoolReshardRegisterRecv(sub1_plan, std::vector<int64_t>{1}));

  // Pause sub-plan 1 in PJRT H2D (promise index 0).
  LaunchPoolH2d(*manager, kSub1Uuid, /*block_id=*/1, /*expected_h2d_count=*/1);

  // Fail sub-plan 0 via H2D InternalError (promise index 1) while sub-plan 1's
  // H2D is still in flight.
  LaunchPoolH2d(*manager, kRootUuid, /*block_id=*/0, /*expected_h2d_count=*/2);
  manager->dma_base()->FinishH2d(1, absl::InternalError("sub0 h2d failure"));

  // Failure emission must wait until sub-plan 1's H2D finishes so the caller
  // does not free HBM blocks while sub-plan 1 is still writing to them.
  {
    CompleteReadResult while_active = manager->CompleteReadWithDetails();
    EXPECT_THAT(while_active.sent, IsEmpty());
    EXPECT_THAT(while_active.received, IsEmpty());
    EXPECT_THAT(while_active.failed, IsEmpty());
  }
  EXPECT_FALSE(manager->IsTransferSettledForTest(kRootUuid));

  // Sub-plan 1 finishes OK: the chain must still report failed once with
  // sub-plan 0's failure reason and must not report received.
  manager->dma_base()->FinishH2d(0, absl::OkStatus());
  EXPECT_TRUE(manager->IsTransferSettledForTest(kRootUuid));
  {
    CompleteReadResult settled = manager->CompleteReadWithDetails();
    EXPECT_THAT(settled.sent, IsEmpty());
    EXPECT_THAT(settled.received, IsEmpty());
    EXPECT_THAT(settled.failed, ElementsAre(kReqId));
    ASSERT_TRUE(settled.details.contains(kReqId));
    EXPECT_EQ(settled.details.at(kReqId).code.value_or(""), "INTERNAL");
    EXPECT_THAT(settled.details.at(kReqId).reason.value_or(""),
                ::testing::AllOf(::testing::HasSubstr("sub-plan 0 of 2"),
                                 ::testing::HasSubstr("sub0 h2d failure")));
  }
  {
    CompleteReadResult second_poll = manager->CompleteReadWithDetails();
    EXPECT_THAT(second_poll.sent, IsEmpty());
    EXPECT_THAT(second_poll.received, IsEmpty());
    EXPECT_THAT(second_poll.failed, IsEmpty());
  }
}

TEST(PoolReshardCancelDrainTest,
     CancelWithIdleSub0AndActiveSub1DefersChainFailureUntilSub1Drains) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto manager, MakeDmaManager(/*staging_leases=*/2, /*host_blocks=*/2));

  constexpr int64_t kRootUuid = 8940;
  constexpr int64_t kSub1Uuid = 8941;
  const std::string kReqId = "idle_sub0_active_sub1_cancel_req";

  // Sub-plan 0 is registered and idle (in_flight_ == 0); sub-plan 1 is paused
  // in PJRT H2D.
  StartTransferRequest sub0_plan = WindowedSubPlanBase(
      kRootUuid, kRootUuid, kReqId, /*block_id=*/0, /*is_sender=*/false, 0, 2);
  ABSL_ASSERT_OK(
      manager->PoolReshardRegisterRecv(sub0_plan, std::vector<int64_t>{0}));

  StartTransferRequest sub1_plan = WindowedSubPlanBase(
      kSub1Uuid, kRootUuid, kReqId, /*block_id=*/1, /*is_sender=*/false, 1, 2);
  ABSL_ASSERT_OK(
      manager->PoolReshardRegisterRecv(sub1_plan, std::vector<int64_t>{1}));
  LaunchPoolH2d(*manager, kSub1Uuid, /*block_id=*/1, /*expected_h2d_count=*/1);

  // Cancelling settles sub-plan 0 immediately while sub-plan 1 is still
  // draining; failed_recving must stay empty until sub-plan 1 finishes H2D.
  EXPECT_FALSE(manager->CancelTransferAndCheckSettled(kRootUuid));
  EXPECT_FALSE(manager->IsTransferSettledForTest(kRootUuid));
  {
    CompleteReadResult while_draining = manager->CompleteReadWithDetails();
    EXPECT_THAT(while_draining.sent, IsEmpty());
    EXPECT_THAT(while_draining.received, IsEmpty());
    EXPECT_THAT(while_draining.failed, IsEmpty());
  }

  manager->dma_base()->FinishH2d(0, absl::OkStatus());
  EXPECT_TRUE(manager->IsTransferSettledForTest(kRootUuid));
  {
    CompleteReadResult settled = manager->CompleteReadWithDetails();
    EXPECT_THAT(settled.sent, IsEmpty());
    EXPECT_THAT(settled.received, IsEmpty());
    EXPECT_THAT(settled.failed, ElementsAre(kReqId));
    ASSERT_TRUE(settled.details.contains(kReqId));
    EXPECT_EQ(settled.details.at(kReqId).code.value_or(""), "CANCELLED");
    EXPECT_THAT(settled.details.at(kReqId).reason.value_or(""),
                ::testing::HasSubstr("sub-plan 0 of 2"));
  }
}

TEST(PoolReshardCancelDrainTest,
     ReceiveSessionDoneStatusIsImmutableWhileDrainingStillRecordsError) {
  TestManager manager;
  ABSL_ASSERT_OK(manager.base()->RegisterPools({DensePool("fa")}));
  manager.AttachPlaceholderDeviceHold();

  // ReshardReceiveSession: once Done() with OK, Finish(CancelledError) is a
  // no-op and preserves OK status.
  constexpr uint64_t kReshardDoneUuid = 8950;
  ABSL_ASSERT_OK(manager.PoolReshardRegisterRecv(ValidPlan(kReshardDoneUuid),
                                                 std::vector<int64_t>{0}));
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<TransferSession> reshard_done_session,
                       manager.GetSession(kReshardDoneUuid));
  manager.FinishPoolReshardRecvPool(kReshardDoneUuid, /*pool_idx=*/0,
                                    absl::OkStatus());
  ASSERT_TRUE(reshard_done_session->GetDoneFuture().IsReady());
  ABSL_ASSERT_OK(reshard_done_session->GetStatus());
  reshard_done_session->Finish(absl::CancelledError("late cancel after done"));
  EXPECT_TRUE(reshard_done_session->GetDoneFuture().IsReady());
  ABSL_EXPECT_OK(reshard_done_session->GetStatus());

  // ReshardReceiveSession: an error arriving while draining_ && !done_ is
  // still recorded before EndOp() settles the session.
  constexpr uint64_t kReshardDrainingUuid = 8951;
  ABSL_ASSERT_OK(manager.PoolReshardRegisterRecv(
      ValidPlan(kReshardDrainingUuid), std::vector<int64_t>{0}));
  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<TransferSession> reshard_draining_session,
      manager.GetSession(kReshardDrainingUuid));
  ASSERT_TRUE(reshard_draining_session->TryBeginOp());
  reshard_draining_session->Finish(absl::OkStatus());
  ASSERT_TRUE(reshard_draining_session->IsDraining());
  ASSERT_FALSE(reshard_draining_session->GetDoneFuture().IsReady());
  reshard_draining_session->Finish(absl::InternalError("h2d error in drain"));
  reshard_draining_session->EndOp();
  EXPECT_TRUE(reshard_draining_session->GetDoneFuture().IsReady());
  EXPECT_THAT(reshard_draining_session->GetStatus(),
              StatusIs(absl::StatusCode::kInternal));

  // TransferReceiveSession: once Done() with OK, Finish(CancelledError) leaves
  // status OK and CompleteReadWithDetails reports it as received.
  constexpr uint64_t kTransferDoneUuid = 8952;
  ABSL_ASSERT_OK(manager.RegisterRecv(kTransferDoneUuid,
                                      "transfer_recv_done_ok",
                                      /*expected_block_count=*/1));
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<TransferSession> transfer_done_session,
                       manager.GetSession(kTransferDoneUuid));
  transfer_done_session->Finish(absl::OkStatus());
  ASSERT_TRUE(transfer_done_session->GetDoneFuture().IsReady());
  ABSL_ASSERT_OK(transfer_done_session->GetStatus());
  transfer_done_session->Finish(absl::CancelledError("late cancel after done"));
  EXPECT_TRUE(transfer_done_session->GetDoneFuture().IsReady());
  ABSL_EXPECT_OK(transfer_done_session->GetStatus());

  // TransferReceiveSession: an error arriving while draining_ && !done_ is
  // still recorded.
  constexpr uint64_t kTransferDrainingUuid = 8953;
  ABSL_ASSERT_OK(manager.RegisterRecv(kTransferDrainingUuid,
                                      "transfer_recv_draining_err",
                                      /*expected_block_count=*/1));
  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<TransferSession> transfer_draining_session,
      manager.GetSession(kTransferDrainingUuid));
  ASSERT_TRUE(transfer_draining_session->TryBeginOp());
  transfer_draining_session->Finish(absl::OkStatus());
  ASSERT_TRUE(transfer_draining_session->IsDraining());
  ASSERT_FALSE(transfer_draining_session->GetDoneFuture().IsReady());
  transfer_draining_session->Finish(absl::InternalError("h2d error in drain"));
  transfer_draining_session->EndOp();
  EXPECT_TRUE(transfer_draining_session->GetDoneFuture().IsReady());
  EXPECT_THAT(transfer_draining_session->GetStatus(),
              StatusIs(absl::StatusCode::kInternal));

  CompleteReadResult polled = manager.CompleteReadWithDetails();
  EXPECT_THAT(polled.received,
              ::testing::UnorderedElementsAre("pool_reshard_req_8950",
                                              "transfer_recv_done_ok"));
  EXPECT_THAT(polled.failed,
              ::testing::UnorderedElementsAre("pool_reshard_req_8951",
                                              "transfer_recv_draining_err"));
  ASSERT_TRUE(polled.details.contains("pool_reshard_req_8950"));
  EXPECT_TRUE(polled.details["pool_reshard_req_8950"].completed_ns.has_value());
  EXPECT_TRUE(polled.details["pool_reshard_req_8950"].elapsed_ns.has_value());
  ASSERT_TRUE(polled.details.contains("pool_reshard_req_8951"));
  EXPECT_TRUE(polled.details["pool_reshard_req_8951"].code.has_value());
}

TEST(PoolReshardCancelDrainTest, HighBitRootUuidMatchesWindowedSubPlan) {
  TF_ASSERT_OK_AND_ASSIGN(auto manager, MakeDmaManager(/*staging_leases=*/2));

  // Bit 63 set -> negative when round-tripped through proto int64 root_uuid.
  constexpr uint64_t kHighBitRootUuid = (uint64_t{1} << 63) | 0x42ULL;
  constexpr int64_t kSub1Uuid = 8961;
  StartTransferRequest sub1 = WindowedSubPlanBase(
      kSub1Uuid, static_cast<int64_t>(kHighBitRootUuid), "req_high_bit_root",
      /*block_id=*/1, /*is_sender=*/false, 1, 2);
  ABSL_ASSERT_OK(
      manager->PoolReshardRegisterRecv(sub1, std::vector<int64_t>{1}));
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<TransferSession> session,
                       manager->GetSession(kSub1Uuid));
  ASSERT_TRUE(session->TryBeginOp());

  EXPECT_FALSE(manager->IsTransferSettledForTest(kHighBitRootUuid));
  EXPECT_FALSE(manager->CancelTransferAndCheckSettled(kHighBitRootUuid));
  session->EndOp();
  EXPECT_TRUE(manager->IsTransferSettledForTest(kHighBitRootUuid));
  EXPECT_TRUE(manager->CancelTransferAndCheckSettled(kHighBitRootUuid));
}

TEST(PoolReshardCancelDrainTest,
     SymmetricTombstonesRejectLateSendActivePlanNotifyAndStartRead) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto manager, MakeDmaManager(/*staging_leases=*/0, /*host_blocks=*/4));

  // CancelTransferAndCheckSettled(root) blocks late RegisterActivePlan(is_sender)
  // carrying that root_uuid, even with bit 63 set.
  constexpr uint64_t kSendRootUuid = (uint64_t{1} << 63) | 0x99ULL;
  constexpr uint64_t kSendSubUuid = 8971;
  EXPECT_TRUE(manager->CancelTransferAndCheckSettled(kSendRootUuid));
  StartTransferRequest late_send_plan;
  late_send_plan.set_uuid(static_cast<int64_t>(kSendSubUuid));
  late_send_plan.set_root_uuid(static_cast<int64_t>(kSendRootUuid));
  late_send_plan.set_req_id("req_late_send_plan");
  EXPECT_THAT(manager->RegisterActivePlan(kSendSubUuid, late_send_plan,
                                          /*is_sender=*/true),
              StatusIs(absl::StatusCode::kCancelled));

  // CancelTransferAndCheckSettled(uuid) rejects late NotifyForRead(uuid).
  constexpr uint64_t kNotifyUuid = 8972;
  EXPECT_TRUE(manager->CancelTransferAndCheckSettled(kNotifyUuid));
  EXPECT_THROW(
      manager->NotifyForRead("req_late_notify", kNotifyUuid, {0},
                             /*deadline=*/std::nullopt, BlockLocation::kHost),
      std::runtime_error);

  // CancelTransferAndCheckSettled(uuid) rejects late StartRead(uuid).
  constexpr uint64_t kStartReadUuid = 8973;
  EXPECT_TRUE(manager->CancelTransferAndCheckSettled(kStartReadUuid));
  manager->StartRead("req_late_start_read", kStartReadUuid, "127.0.0.1:9999",
                     {0}, {0});
  CompleteReadResult polled = manager->CompleteReadWithDetails();
  EXPECT_THAT(polled.failed,
              ::testing::UnorderedElementsAre("req_late_start_read"));
  ASSERT_TRUE(polled.details.contains("req_late_start_read"));
  EXPECT_THAT(polled.details.at("req_late_start_read").reason,
              ::testing::Optional(::testing::HasSubstr("cancelled")));
}

TEST(PoolReshardCancelDrainTest,
     CancelReceiveAfterSubPlan0RetiresImmediatelyFailsOpenSubPlanChain) {
  TF_ASSERT_OK_AND_ASSIGN(auto manager, MakeDmaManager(/*staging_leases=*/2));

  constexpr uint64_t kRootUuid = 8980;
  const std::string kReqId = "req_open_chain_cancel";
  StartTransferRequest sub0 = WindowedSubPlanBase(
      static_cast<int64_t>(kRootUuid), static_cast<int64_t>(kRootUuid), kReqId,
      /*block_id=*/0, /*is_sender=*/false, 0, 2);
  ABSL_ASSERT_OK(
      manager->PoolReshardRegisterRecv(sub0, std::vector<int64_t>{0}));
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<TransferSession> sub0_session,
                       manager->GetSession(kRootUuid));
  sub0_session->Finish(absl::OkStatus());

  // Retire sub-plan 0 via polling; chain stays open waiting for sub-plan 1.
  CompleteReadResult mid = manager->CompleteReadWithDetails();
  EXPECT_THAT(mid.received, IsEmpty());
  EXPECT_THAT(mid.failed, IsEmpty());
  EXPECT_THAT(manager->GetSession(kRootUuid),
              StatusIs(absl::StatusCode::kNotFound));

  // Cancel before sub-plan 1 arrives: must settle immediately AND mark the
  // open sub_plan_chains_ entry failed with CANCELLED (no 600s stall).
  EXPECT_TRUE(manager->CancelTransferAndCheckSettled(kRootUuid));
  CompleteReadResult after = manager->CompleteReadWithDetails();
  EXPECT_THAT(after.received, IsEmpty());
  EXPECT_THAT(after.failed, ::testing::UnorderedElementsAre(kReqId));
  ASSERT_TRUE(after.details.contains(kReqId));
  EXPECT_EQ(after.details.at(kReqId).code, "CANCELLED");
}

TEST(PoolReshardCancelDrainTest,
     PendingPrepareAbortAfterSubPlan0RetiresImmediatelyFailsOpenSubPlanChain) {
  TF_ASSERT_OK_AND_ASSIGN(auto manager, MakeDmaManager());

  constexpr uint64_t kRootUuid = 8990;
  constexpr uint64_t kSub1Uuid = 8991;
  constexpr uint64_t kBlockerUuid = 8992;
  const std::string kReqId = "req_pending_abort_open_chain";

  // Sub-plan 0 finishes and retires from sessions_; chain stays open waiting
  // for sub-plan 1.
  StartTransferRequest sub0 = WindowedSubPlanBase(
      static_cast<int64_t>(kRootUuid), static_cast<int64_t>(kRootUuid), kReqId,
      /*block_id=*/0, /*is_sender=*/false, 0, 2);
  ABSL_ASSERT_OK(
      manager->PoolReshardRegisterRecv(sub0, std::vector<int64_t>{0}));
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<TransferSession> sub0_session,
                       manager->GetSession(kRootUuid));
  sub0_session->Finish(absl::OkStatus());
  CompleteReadResult mid = manager->CompleteReadWithDetails();
  EXPECT_THAT(mid.received, IsEmpty());
  EXPECT_THAT(mid.failed, IsEmpty());

  // An unrelated receive holds the sole staging slot so sub-plan 1 blocks in
  // pending_pool_reshard_recvs_.
  StartTransferRequest blocker = WindowedSubPlanBase(
      static_cast<int64_t>(kBlockerUuid), static_cast<int64_t>(kBlockerUuid),
      "req_slot_blocker", /*block_id=*/2);
  ABSL_ASSERT_OK(
      manager->PoolReshardRegisterRecv(blocker, std::vector<int64_t>{2}));

  StartTransferRequest sub1 = WindowedSubPlanBase(
      static_cast<int64_t>(kSub1Uuid), static_cast<int64_t>(kRootUuid), kReqId,
      /*block_id=*/1, /*is_sender=*/false, 1, 2);
  absl::Status sub1_status;
  std::thread preparing([&]() {
    sub1_status =
        manager->PoolReshardRegisterRecv(sub1, std::vector<int64_t>{1});
  });
  const absl::Time deadline = absl::Now() + absl::Seconds(2);
  while (manager->IsTransferSettledForTest(kSub1Uuid) &&
         absl::Now() < deadline) {
    absl::SleepFor(absl::Milliseconds(1));
  }
  ASSERT_FALSE(manager->IsTransferSettledForTest(kRootUuid));

  // Cancel while sub-plan 1 is pending: returns false, does not fail chain yet.
  EXPECT_FALSE(manager->CancelTransferAndCheckSettled(kRootUuid));

  // Free the blocker slot so sub-plan 1 unblocks and aborts with CancelledError.
  EXPECT_TRUE(manager->CancelTransferAndCheckSettled(kBlockerUuid));
  preparing.join();
  EXPECT_THAT(sub1_status, StatusIs(absl::StatusCode::kCancelled));

  // Without calling CancelTransferAndCheckSettled again, polling must
  // immediately report kReqId as failed with CANCELLED (no timeout_s_ stall).
  EXPECT_TRUE(manager->IsTransferSettledForTest(kRootUuid));
  CompleteReadResult after = manager->CompleteReadWithDetails();
  EXPECT_THAT(after.failed, ::testing::Contains(kReqId));
  ASSERT_TRUE(after.details.contains(kReqId));
  EXPECT_EQ(after.details.at(kReqId).code, "CANCELLED");
}

TEST(PoolReshardCancelDrainTest,
     PendingPrepareFailureAfterCancelImmediatelyFailsOpenSubPlanChain) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto manager,
      MakeDmaManager(/*staging_leases=*/1, /*host_blocks=*/1,
                     /*local_port=*/std::nullopt, /*num_layers=*/2));

  constexpr uint64_t kRootUuid = 8995;
  constexpr uint64_t kSub1Uuid = 8996;
  constexpr uint64_t kBlockerUuid = 8997;
  const std::string kReqId = "req_pending_failure_open_chain";

  // Sub-plan 0 finishes and retires; chain stays open waiting for sub-plan 1.
  StartTransferRequest sub0 = WindowedSubPlanBase(
      static_cast<int64_t>(kRootUuid), static_cast<int64_t>(kRootUuid), kReqId,
      /*block_id=*/0, /*is_sender=*/false, 0, 2);
  sub0.add_pool_dtype_tags("bf16");
  ABSL_ASSERT_OK(
      manager->PoolReshardRegisterRecv(sub0, std::vector<int64_t>{0}));
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<TransferSession> sub0_session,
                       manager->GetSession(kRootUuid));
  sub0_session->Finish(absl::OkStatus());
  CompleteReadResult mid = manager->CompleteReadWithDetails();
  EXPECT_THAT(mid.received, IsEmpty());
  EXPECT_THAT(mid.failed, IsEmpty());

  // Hold storage 0's sole staging slot so sub-plan 1 blocks in
  // AcquirePoolStagingLease while pending.
  StartTransferRequest blocker = WindowedSubPlanBase(
      static_cast<int64_t>(kBlockerUuid), static_cast<int64_t>(kBlockerUuid),
      "req_slot_blocker_fail", /*block_id=*/2);
  blocker.add_pool_dtype_tags("bf16");
  ABSL_ASSERT_OK(
      manager->PoolReshardRegisterRecv(blocker, std::vector<int64_t>{2}));

  // Sub-plan 1 blocks on storage 0's slot and then immediately fails inside
  // CreateReshardReceiveSession on storage 1 (needs 2 slots on a 1-slot arena),
  // exercising the early-return clear_pending path after root cancel.
  StartTransferRequest sub1 = WindowedSubPlanBase(
      static_cast<int64_t>(kSub1Uuid), static_cast<int64_t>(kRootUuid), kReqId,
      /*block_id=*/1, /*is_sender=*/false, 1, 2);
  sub1.add_transfer_pool_indices(1);
  sub1.add_pool_dtype_tags("bf16");
  auto* group1 = sub1.add_pool_groups();
  group1->add_pool_indices(1);
  group1->add_dst_device_block_ids(3);
  group1->add_dst_device_block_ids(4);
  group1->set_expected_pushes(1);
  group1->add_dst_expected_extent_bytes(kDmaTestStride);
  group1->add_dst_expected_extent_bytes(16);
  auto* schedule = &(*sub1.mutable_shard_push_schedules())[0];
  for (int32_t block_id : {3, 4}) {
    auto* entry = schedule->add_entries();
    entry->set_pool_group(1);
    entry->set_dst_peer("127.0.0.1:1");
    entry->set_dst_shard_idx(0);
    entry->set_src_block_id(block_id);
    entry->set_dst_block_id(block_id);
    entry->set_size_bytes(block_id == 3 ? kDmaTestStride : 16);
    entry->set_count(1);
  }

  absl::Status sub1_status;
  std::thread preparing([&]() {
    sub1_status = manager->PoolReshardRegisterRecv(
        sub1, std::vector<int64_t>{1, 3, 4});
  });
  const absl::Time deadline = absl::Now() + absl::Seconds(2);
  while (manager->IsTransferSettledForTest(kSub1Uuid) &&
         absl::Now() < deadline) {
    absl::SleepFor(absl::Milliseconds(1));
  }
  ASSERT_FALSE(manager->IsTransferSettledForTest(kRootUuid));

  EXPECT_FALSE(manager->CancelTransferAndCheckSettled(kRootUuid));

  // Unblock storage 0 so CreateReshardReceiveSession fails on storage 1.
  EXPECT_TRUE(manager->CancelTransferAndCheckSettled(kBlockerUuid));
  preparing.join();
  EXPECT_THAT(sub1_status, StatusIs(absl::StatusCode::kResourceExhausted));

  EXPECT_TRUE(manager->IsTransferSettledForTest(kRootUuid));
  EXPECT_EQ(manager->base()->PoolStagingSummary()[0].free_slots, 1);
  CompleteReadResult after = manager->CompleteReadWithDetails();
  EXPECT_THAT(after.failed, ::testing::Contains(kReqId));
  ASSERT_TRUE(after.details.contains(kReqId));
  EXPECT_EQ(after.details.at(kReqId).code, "CANCELLED");
}

TEST(PoolReshardCancelDrainTest,
     RoleScopedPoolReshardCancelsDrainRootUuidSubPlansAndPendingPrepares) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto manager,
      MakeDmaManager(/*staging_leases=*/1, /*host_blocks=*/1, /*local_port=*/0));

  // 1. CancelPoolReshardRecv(root_uuid) drains an in-flight derived sub-plan,
  // blocks late sub-plans, retires on settle, and reports CANCELLED.
  constexpr int64_t kRecvRootUuid = 9100;
  constexpr int64_t kRecvSub1Uuid = 9101;
  constexpr int64_t kRecvSub2Uuid = 9102;
  const std::string kRecvReqId = "role_cancel_windowed_recv_req";

  StartTransferRequest recv_sub1 = WindowedSubPlanBase(
      kRecvSub1Uuid, kRecvRootUuid, kRecvReqId, /*block_id=*/1,
      /*is_sender=*/false, /*sub_plan_index=*/1, /*sub_plan_count=*/3);
  ABSL_ASSERT_OK(
      manager->PoolReshardRegisterRecv(recv_sub1, std::vector<int64_t>{1}));
  LaunchPoolH2d(*manager, kRecvSub1Uuid, /*block_id=*/1,
                /*expected_h2d_count=*/1);

  EXPECT_FALSE(manager->CancelPoolReshardRecv(kRecvRootUuid));
  EXPECT_EQ(manager->base()->PoolStagingSummary()[0].free_slots, 0);

  StartTransferRequest recv_sub2 = WindowedSubPlanBase(
      kRecvSub2Uuid, kRecvRootUuid, kRecvReqId, /*block_id=*/2,
      /*is_sender=*/false, /*sub_plan_index=*/2, /*sub_plan_count=*/3);
  EXPECT_THAT(
      manager->PoolReshardRegisterRecv(recv_sub2, std::vector<int64_t>{2}),
      StatusIs(absl::StatusCode::kCancelled));

  manager->dma_base()->FinishH2d(0, absl::OkStatus());
  EXPECT_TRUE(manager->CancelPoolReshardRecv(kRecvRootUuid));
  EXPECT_EQ(manager->base()->PoolStagingSummary()[0].free_slots, 1);
  EXPECT_THAT(manager->GetSession(kRecvSub1Uuid),
              StatusIs(absl::StatusCode::kNotFound));
  CompleteReadResult recv_polled = manager->CompleteReadWithDetails();
  EXPECT_THAT(recv_polled.failed, Contains(kRecvReqId));
  ASSERT_TRUE(recv_polled.details.contains(kRecvReqId));
  EXPECT_EQ(recv_polled.details.at(kRecvReqId).code.value_or(""), "CANCELLED");

  // 2. CancelPoolReshardSend(root_uuid) drains an in-flight derived send
  // sub-plan, blocks late sub-plans, and retires on settle.
  constexpr int64_t kSendRootUuid = 9200;
  constexpr int64_t kSendSub1Uuid = 9201;
  constexpr int64_t kSendSub2Uuid = 9202;
  const std::string kSendReqId = "role_cancel_windowed_send_req";

  StartTransferRequest send_sub1 = WindowedSubPlanBase(
      kSendSub1Uuid, kSendRootUuid, kSendReqId, /*block_id=*/1,
      /*is_sender=*/true, /*sub_plan_index=*/1, /*sub_plan_count=*/3);
  ABSL_ASSERT_OK(manager->PoolReshardPush(send_sub1, std::vector<int64_t>{1}));
  ASSERT_TRUE(manager->dma_base()->WaitForD2hCount(1, absl::Seconds(2)));
  EXPECT_EQ(manager->base()->PoolStagingSummary()[0].free_slots, 0);

  EXPECT_FALSE(manager->CancelPoolReshardSend(kSendRootUuid));
  EXPECT_EQ(manager->base()->PoolStagingSummary()[0].free_slots, 0);

  StartTransferRequest send_sub2 = WindowedSubPlanBase(
      kSendSub2Uuid, kSendRootUuid, kSendReqId, /*block_id=*/2,
      /*is_sender=*/true, /*sub_plan_index=*/2, /*sub_plan_count=*/3);
  EXPECT_THAT(manager->PoolReshardPush(send_sub2, std::vector<int64_t>{2}),
              StatusIs(absl::StatusCode::kCancelled));

  manager->dma_base()->FinishD2h(0, absl::OkStatus());
  EXPECT_TRUE(manager->WaitUntilSendSettled(kSendRootUuid, absl::Seconds(2)));
  EXPECT_TRUE(manager->CancelPoolReshardSend(kSendRootUuid));
  EXPECT_EQ(manager->base()->PoolStagingSummary()[0].free_slots, 1);
  EXPECT_THAT(manager->GetSession(kSendSub1Uuid),
              StatusIs(absl::StatusCode::kNotFound));

  // 3. CancelPoolReshardRecv(root_uuid) returns false while a derived sub-plan
  // is still pending preparation, then true once the prepare unblocks.
  constexpr int64_t kBlockerUuid = 9300;
  constexpr int64_t kPendingRootUuid = 9301;
  constexpr int64_t kPendingSub1Uuid = 9302;
  ABSL_ASSERT_OK(manager->PoolReshardRegisterRecv(
      ValidPlan(kBlockerUuid), std::vector<int64_t>{0}));
  ASSERT_EQ(manager->base()->PoolStagingSummary()[0].free_slots, 0);

  StartTransferRequest pending_sub1 = WindowedSubPlanBase(
      kPendingSub1Uuid, kPendingRootUuid, "role_cancel_pending_recv_req",
      /*block_id=*/1, /*is_sender=*/false, /*sub_plan_index=*/1,
      /*sub_plan_count=*/2);
  absl::Status pending_status;
  std::thread preparing([&]() {
    pending_status =
        manager->PoolReshardRegisterRecv(pending_sub1, std::vector<int64_t>{1});
  });
  const absl::Time deadline = absl::Now() + absl::Seconds(2);
  while (manager->IsTransferSettledForTest(kPendingSub1Uuid) &&
         absl::Now() < deadline) {
    absl::SleepFor(absl::Milliseconds(1));
  }
  ASSERT_FALSE(manager->IsTransferSettledForTest(kPendingRootUuid));

  EXPECT_FALSE(manager->CancelPoolReshardRecv(kPendingRootUuid));
  EXPECT_TRUE(manager->CancelPoolReshardRecv(kBlockerUuid));
  preparing.join();
  EXPECT_THAT(pending_status, StatusIs(absl::StatusCode::kCancelled));
  EXPECT_TRUE(manager->CancelPoolReshardRecv(kPendingRootUuid));
  EXPECT_EQ(manager->base()->PoolStagingSummary()[0].free_slots, 1);
}

}  // namespace
}  // namespace tpu_raiden

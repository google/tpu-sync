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

#include <unistd.h>

#include <algorithm>
#include <chrono>  // NOLINT
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>  // NOLINT(build/c++17)
#include <fstream>
#include <functional>
#include <ios>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>  // NOLINT(build/c++11)
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/log_severity.h"
#include "absl/base/thread_annotations.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/log.h"
#include "absl/log/scoped_mock_log.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/escaping.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/synchronization/notification.h"
#include "absl/types/optional.h"
#include "absl/types/span.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/plugin/xla_cpu/xla_cpu_pjrt_client.h"
#include "xla/tsl/concurrency/future.h"
#include "tpu_sync/core/raiden_manager_base.h"
#include "tpu_sync/core/raw_transfer_core.h"
#include "tpu_sync/core/staging_arena.h"
#include "tpu_sync/kv_cache/kv_cache_manager_base.h"
#include "tpu_sync/kv_cache/kv_cache_manager_with_transfer.h"
#include "tpu_sync/kv_cache/pool_layout.h"
#include "tpu_sync/kv_cache_offload/backends/backend.h"
#include "tpu_sync/kv_cache_offload/backends/plugin/mock_storage_plugin_loader.h"
#include "tpu_sync/kv_cache_offload/backends/storage/posix_backend.h"
#include "tpu_sync/kv_cache_offload/kv_backend_factory.h"
#include "tpu_sync/kv_cache_offload/kv_cache_store_backend_factory.h"
#include "tpu_sync/rpc/raiden_service.pb.h"
#include "tpu_sync/telemetry/metrics_api.h"
#include "tpu_sync/telemetry/metrics_backend.h"
#include "tpu_sync/telemetry/mock_metrics_backend.h"
#include "tpu_sync/transport/block_transport.h"
#include "tpu_sync/transport/block_transport_delegate.h"
#include "tpu_sync/transport/block_transport_session.h"
#include "tpu_sync/transport/peer_endpoint.h"
#include "tpu_sync/transport/transfer_session.h"

namespace tpu_raiden {
namespace kv_cache {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::_;
using ::testing::AllOf;
using ::testing::HasSubstr;

class TestKVCacheManager : public KVCacheManagerBase {
 public:
  TestKVCacheManager(size_t num_layers, size_t num_shards,
                     size_t slice_byte_size, int host_blocks = 0,
                     std::optional<int> num_staging_layers = std::nullopt)
      : KVCacheManagerBase(
            num_layers, num_shards, slice_byte_size,
            /*local_port=*/std::nullopt,
            host_blocks > 0 ? std::make_optional(host_blocks) : std::nullopt,
            /*parallelism=*/1, /*host_allocator=*/nullptr,
            /*bind_ip=*/std::nullopt, num_staging_layers) {
    buffer_holds_.resize(num_layers);
    for (size_t l = 0; l < num_layers; ++l) {
      buffer_holds_[l].holds.resize(num_shards);
      if (l >= layers_.size()) continue;
      for (size_t sh = 0; sh < num_shards; ++sh) {
        layers_[l].shards[sh].device_size = host_blocks > 0
                                                ? host_blocks * slice_byte_size
                                                : num_layers * slice_byte_size;
      }
    }
  }

  void SetLayerPhysicalSizeForTest(size_t layer_idx, size_t physical_size,
                                   int64_t major_dim_size) {
    buffer_holds_[layer_idx].physical_size = physical_size;
    major_dim_size_ = major_dim_size;
  }

  using KVCacheManagerBase::buffer_holds_;
  using KVCacheManagerBase::layers_;
  using KVCacheManagerBase::UpdateAllocatedOccupancyMetric;
};

// Hosts a |Base| test manager behind KVCacheManagerWithTransfer so that
// registered plans live in transfer sessions, the only place plans are
// stored. Base-level plan calls on manager() route through its hooks.
template <typename Base>
class WithPlanSessions : public KVCacheManagerWithTransfer {
 public:
  template <typename... Args>
  explicit WithPlanSessions(Args&&... args)
      : KVCacheManagerWithTransfer(
            std::make_unique<Base>(std::forward<Args>(args)...)) {}

  WithPlanSessions(std::unique_ptr<Base> base, double timeout_s)
      : KVCacheManagerWithTransfer(std::move(base), /*node_id=*/0,
                                   /*local_control_port=*/-1, /*max_blocks=*/0,
                                   /*num_slots=*/0, timeout_s) {}

  Base& manager() { return static_cast<Base&>(*base_); }

  // Stages plans in per-transfer host blocks, as
  // TPU_RAIDEN_DYNAMIC_HOST_STAGING=1 does.
  void EnableDemandStaging() {
    staging_allocator_ = CreateStagingBlockAllocator(
        base_.get(), staging_allocator_->num_slots(),
        staging_allocator_->max_blocks(), /*dynamic_host_staging=*/true);
  }
};

// Pool with one strided live region per block: live [0, 32) and [64, 96)
// within each block, everything else non-live.
PoolSpec StridedPool(const std::string& tag, size_t storage_index,
                     int64_t base_offset, int64_t stride, int64_t num_blocks) {
  return PoolSpec{
      .tag = tag,
      .storage_index = storage_index,
      .base_offset_bytes = base_offset,
      .block_stride_bytes = stride,
      .num_blocks = num_blocks,
      .regions = {RegionSpec{
          .name = "payload",
          .offset_bytes = 0,
          .stride_bytes = 64,
          .unit_bytes = 32,
          .num_units = 2,
          .units_per_stride = 1,
      }},
      .dtype_tag = "dtype_a",
  };
}

// Pool whose single region covers every byte of the block.
PoolSpec DensePool(const std::string& tag, size_t storage_index,
                   int64_t base_offset, int64_t stride, int64_t num_blocks) {
  return PoolSpec{
      .tag = tag,
      .storage_index = storage_index,
      .base_offset_bytes = base_offset,
      .block_stride_bytes = stride,
      .num_blocks = num_blocks,
      .regions = {RegionSpec{
          .name = "block",
          .offset_bytes = 0,
          .stride_bytes = stride,
          .unit_bytes = stride,
          .num_units = 1,
          .units_per_stride = 1,
      }},
      .dtype_tag = "dtype_a",
  };
}

TEST(KVCacheManagerTest, CompilesAndLinksSuccessfully) { EXPECT_TRUE(true); }

TEST(KVCacheManagerTest, RegisterPoolsValidatesAgainstStorage) {
  TestKVCacheManager manager(/*num_layers=*/2, /*num_shards=*/1,
                             /*slice_byte_size=*/128, /*host_blocks=*/2);

  // Overlapping pools on one storage are allowed (aliased-raw pattern).
  ABSL_ASSERT_OK(manager.RegisterPools({
      DensePool("kind_a", 0, 0, 128, 2),
      StridedPool("kind_b", 0, 0, 128, 2),
      DensePool("kind_a", 1, 64, 64, 3),
  }));
  EXPECT_TRUE(manager.has_explicit_pools());
  EXPECT_EQ(manager.num_pools(), 3);

  // storage_index out of range.
  absl::Status status =
      manager.RegisterPools({DensePool("kind_a", 5, 0, 128, 2)});
  EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
  EXPECT_THAT(status.message(), testing::HasSubstr("storage_index"));

  // Pool exceeding the storage: 2 blocks x 128 + base 64 > 256.
  status = manager.RegisterPools({DensePool("kind_a", 0, 64, 128, 2)});
  EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
  EXPECT_THAT(status.message(), testing::HasSubstr("exceeds storage bytes"));

  // The device physical size takes precedence over the host mirror size.
  TestKVCacheManager device_backed(/*num_layers=*/1, /*num_shards=*/1,
                                   /*slice_byte_size=*/256, /*host_blocks=*/2);
  device_backed.SetLayerPhysicalSizeForTest(/*layer_idx=*/0,
                                            /*physical_size=*/128,
                                            /*major_dim_size=*/1);
  ABSL_EXPECT_OK(
      device_backed.RegisterPools({DensePool("kind_a", 0, 0, 128, 1)}));
  status = device_backed.RegisterPools({DensePool("kind_a", 0, 0, 128, 2)});
  EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
  EXPECT_THAT(status.message(), testing::HasSubstr("exceeds storage bytes"));
}

// Pool block pointer math with interior base offsets and per-pool strides.
TEST(KVCacheManagerTest, GetPoolBlockRefPointerMath) {
  TestKVCacheManager manager(/*num_layers=*/1, /*num_shards=*/1,
                             /*slice_byte_size=*/128, /*host_blocks=*/4);
  ABSL_ASSERT_OK(manager.RegisterPools({
      DensePool("kind_a", 0, 0, 128, 2),
      DensePool("kind_b", 0, 256, 64, 4),
  }));

  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> host,
                       manager.GetHostBuffer(/*layer_idx=*/0, /*shard_idx=*/0));
  uint8_t* base = host.data();

  TF_ASSERT_OK_AND_ASSIGN(
      auto ref,
      manager.GetPoolBlockRef(/*pool_idx=*/0, /*shard_idx=*/0, /*block_id=*/1));
  EXPECT_EQ(ref.ptr, base + 128);
  EXPECT_EQ(ref.block_stride_bytes, 128);
  EXPECT_EQ(ref.pool->tag, "kind_a");
  EXPECT_EQ(ref.pool_idx, 0);
  EXPECT_EQ(ref.block_id, 1);

  TF_ASSERT_OK_AND_ASSIGN(
      ref,
      manager.GetPoolBlockRef(/*pool_idx=*/1, /*shard_idx=*/0, /*block_id=*/0));
  EXPECT_EQ(ref.ptr, base + 256);
  TF_ASSERT_OK_AND_ASSIGN(
      ref,
      manager.GetPoolBlockRef(/*pool_idx=*/1, /*shard_idx=*/0, /*block_id=*/3));
  EXPECT_EQ(ref.ptr, base + 256 + 3 * 64);

  EXPECT_EQ(manager.GetPoolBlockRef(0, 0, 2).status().code(),
            absl::StatusCode::kOutOfRange);
  EXPECT_EQ(manager.GetPoolBlockRef(1, 0, 4).status().code(),
            absl::StatusCode::kOutOfRange);
  EXPECT_EQ(manager.GetPoolBlockRef(2, 0, 0).status().code(),
            absl::StatusCode::kOutOfRange);
  EXPECT_EQ(manager.GetPoolBlockRef(0, 1, 0).status().code(),
            absl::StatusCode::kOutOfRange);
}

TEST(KVCacheManagerTest, RegisterPoolsGrowsDeviceBackedHostMirror) {
  TestKVCacheManager manager(/*num_layers=*/1, /*num_shards=*/1,
                             /*slice_byte_size=*/64, /*host_blocks=*/1);
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> original_buffer,
                       manager.GetHostBuffer(/*layer_idx=*/0, /*shard_idx=*/0));
  uint8_t* original = original_buffer.data();
  for (size_t i = 0; i < 64; ++i) {
    original[i] = static_cast<uint8_t>(i);
  }

  manager.SetLayerPhysicalSizeForTest(/*layer_idx=*/0,
                                      /*physical_size=*/256,
                                      /*major_dim_size=*/1);
  ABSL_ASSERT_OK(manager.RegisterPools({DensePool("kind_a", 0, 0, 64, 4)}));
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> grown_buffer,
                       manager.GetHostBuffer(/*layer_idx=*/0, /*shard_idx=*/0));
  EXPECT_GE(grown_buffer.size(), 256);

  uint8_t* grown = grown_buffer.data();
  for (size_t i = 0; i < 64; ++i) {
    EXPECT_EQ(grown[i], static_cast<uint8_t>(i));
  }
  TF_ASSERT_OK_AND_ASSIGN(auto last_ref, manager.GetPoolBlockRef(
                                             /*pool_idx=*/0, /*shard_idx=*/0,
                                             /*block_id=*/3));
  EXPECT_EQ(last_ref.ptr, grown + 3 * 64);
}

TEST(KVCacheManagerTest, PoolIndicesWithTag) {
  TestKVCacheManager manager(/*num_layers=*/2, /*num_shards=*/1,
                             /*slice_byte_size=*/128, /*host_blocks=*/2);
  PoolSpec pool_b = DensePool("kind_b", 1, 0, 128, 2);
  pool_b.dtype_tag = "dtype_b";
  ABSL_ASSERT_OK(manager.RegisterPools({
      DensePool("kind_a", 0, 0, 128, 2),
      pool_b,
      StridedPool("kind_a", 1, 0, 128, 2),
  }));

  EXPECT_THAT(manager.PoolIndicesWithTag("kind_a"), testing::ElementsAre(0, 2));
  EXPECT_THAT(manager.PoolIndicesWithTag("kind_b"), testing::ElementsAre(1));
  EXPECT_THAT(manager.PoolIndicesWithTag("missing"), testing::IsEmpty());
}

TEST(KVCacheManagerTest, RegisterActivePlanChecksPoolDtypeTags) {
  WithPlanSessions<TestKVCacheManager> manager_host(
      /*num_layers=*/2, /*num_shards=*/1,
      /*slice_byte_size=*/128, /*host_blocks=*/2);
  TestKVCacheManager& manager = manager_host.manager();
  PoolSpec pool_b = DensePool("kind_b", 1, 0, 128, 2);
  pool_b.dtype_tag = "dtype_b";
  ABSL_ASSERT_OK(manager.RegisterPools({
      DensePool("kind_a", 0, 0, 128, 2),
      pool_b,
      StridedPool("kind_a", 1, 0, 128, 2),
  }));

  tpu_sync::rpc::StartTransferRequest request;
  request.set_uuid(777);
  request.add_pool_dtype_tags("dtype_a");
  request.add_pool_dtype_tags("dtype_b");
  absl::Status status =
      manager_host.RegisterActivePlan(777, request, /*is_sender=*/true);
  EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
  EXPECT_THAT(status.message(), testing::HasSubstr("pool_dtype_tags count"));

  request.add_pool_dtype_tags("dtype_a");
  request.set_pool_dtype_tags(1, "dtype_wrong");
  status = manager_host.RegisterActivePlan(777, request, /*is_sender=*/true);
  EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
  EXPECT_THAT(status.message(), testing::HasSubstr("dtype tag mismatch"));

  request.set_pool_dtype_tags(1, "dtype_b");
  ABSL_ASSERT_OK(
      manager_host.RegisterActivePlan(777, request, /*is_sender=*/true));
  ABSL_EXPECT_OK(manager_host.UnregisterActivePlan(777));
}

TEST(KVCacheManagerTest, ExplicitPoolAddressingUsesPoolBaseAndStride) {
  TestKVCacheManager manager(/*num_layers=*/2, /*num_shards=*/1,
                             /*slice_byte_size=*/128, /*host_blocks=*/4);
  ABSL_ASSERT_OK(manager.RegisterPools({
      DensePool("kind_a", /*storage_index=*/1,
                /*base_offset=*/128, /*stride=*/64,
                /*num_blocks=*/4),
  }));

  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> storage_buffer,
                       manager.GetHostBuffer(/*layer_idx=*/1, /*shard_idx=*/0));
  uint8_t* storage_base = storage_buffer.data();
  EXPECT_EQ(manager.GetBlockHostPointer(/*pool_idx=*/0, /*shard_idx=*/0,
                                        /*block_id=*/2),
            storage_base + 128 + 2 * 64);

  std::vector<int64_t> block_ids = {0, 2, 3};
  std::vector<transport::BlockChunk> chunks = manager.GetBlockChunks(
      /*pool_idx=*/0, /*shard_idx=*/0, block_ids, /*total_bytes=*/150,
      /*uuid=*/0);
  ASSERT_EQ(chunks.size(), 3);
  EXPECT_EQ(chunks[0].ptr, storage_base + 128);
  EXPECT_EQ(chunks[0].size, 64);
  EXPECT_EQ(chunks[1].ptr, storage_base + 128 + 2 * 64);
  EXPECT_EQ(chunks[1].size, 64);
  EXPECT_EQ(chunks[2].ptr, storage_base + 128 + 3 * 64);
  EXPECT_EQ(chunks[2].size, 22);
}

TEST(KVCacheManagerTest,
     ExplicitPoolTransportUsesBackingStorageBaseAndPoolStride) {
  TestKVCacheManager sender(/*num_layers=*/2, /*num_shards=*/1,
                            /*slice_byte_size=*/64, /*host_blocks=*/8);
  WithPlanSessions<TestKVCacheManager> receiver_host(
      /*num_layers=*/2, /*num_shards=*/1,
      /*slice_byte_size=*/64, /*host_blocks=*/8);
  TestKVCacheManager& receiver = receiver_host.manager();
  const std::vector<PoolSpec> pools = {
      DensePool("kind_a", /*storage_index=*/1, /*base_offset=*/64,
                /*stride=*/128, /*num_blocks=*/2),
  };
  ABSL_ASSERT_OK(sender.RegisterPools(pools));
  ABSL_ASSERT_OK(receiver.RegisterPools(pools));

  TF_ASSERT_OK_AND_ASSIGN(
      auto src_ref,
      sender.GetPoolBlockRef(/*pool_idx=*/0, /*shard_idx=*/0, /*block_id=*/0));
  TF_ASSERT_OK_AND_ASSIGN(auto dst_ref, receiver.GetPoolBlockRef(
                                            /*pool_idx=*/0, /*shard_idx=*/0,
                                            /*block_id=*/1));
  std::vector<uint8_t> pattern(128);
  for (size_t i = 0; i < pattern.size(); ++i) {
    pattern[i] = static_cast<uint8_t>((i * 17 + 3) % 251);
  }
  std::memcpy(src_ref.ptr, pattern.data(), pattern.size());

  const std::optional<int> receiver_port = receiver.local_port();
  ASSERT_TRUE(receiver_port.has_value());
  tpu_sync::rpc::StartTransferRequest dummy_plan;
  ABSL_ASSERT_OK(
      receiver_host.RegisterActivePlan(0, dummy_plan, /*is_sender=*/false));
  ABSL_ASSERT_OK(sender.H2hWriteDirect(
      absl::StrCat(receiver.local_ip(), ":", *receiver_port),
      /*src_block_ids=*/{0}, /*dst_block_ids=*/{1}, /*uuid=*/0,
      /*layer_idx=*/0));
  EXPECT_EQ(std::memcmp(dst_ref.ptr, pattern.data(), pattern.size()), 0);

  TF_ASSERT_OK_AND_ASSIGN(
      absl::Span<const uint8_t> receiver_storage0_buffer,
      receiver.GetHostBuffer(/*layer_idx=*/0, /*shard_idx=*/0));
  const uint8_t* receiver_storage0 = receiver_storage0_buffer.data();
  EXPECT_TRUE(std::all_of(receiver_storage0, receiver_storage0 + 8 * 64,
                          [](uint8_t value) { return value == 0; }));

  // Block 2 is outside the pool but still falls inside storage 1. It must not
  // expose or overwrite the neighboring storage bytes.
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> sender_storage1_buffer,
                       sender.GetHostBuffer(/*layer_idx=*/1, /*shard_idx=*/0));
  TF_ASSERT_OK_AND_ASSIGN(
      absl::Span<uint8_t> receiver_storage1_buffer,
      receiver.GetHostBuffer(/*layer_idx=*/1, /*shard_idx=*/0));
  uint8_t* sender_storage1 = sender_storage1_buffer.data();
  uint8_t* receiver_storage1 = receiver_storage1_buffer.data();
  std::memset(sender_storage1 + 64 + 2 * 128, 0xD4, 128);
  auto rejected = sender.H2hWriteDirect(
      absl::StrCat(receiver.local_ip(), ":", *receiver_port),
      /*src_block_ids=*/{2}, /*dst_block_ids=*/{2}, /*uuid=*/0,
      /*layer_idx=*/0);
  ASSERT_FALSE(rejected.ok());
  EXPECT_TRUE(std::all_of(receiver_storage1 + 64 + 2 * 128,
                          receiver_storage1 + 64 + 3 * 128,
                          [](uint8_t value) { return value == 0; }));
}

TEST(KVCacheManagerTest,
     AliasedPoolTransportCopiesOnlyLiveRegionsAndPreservesPadding) {
  TestKVCacheManager sender(/*num_layers=*/1, /*num_shards=*/1,
                            /*slice_byte_size=*/128, /*host_blocks=*/2);
  WithPlanSessions<TestKVCacheManager> receiver_host(
      /*num_layers=*/1, /*num_shards=*/1,
      /*slice_byte_size=*/128, /*host_blocks=*/2);
  TestKVCacheManager& receiver = receiver_host.manager();
  const std::vector<PoolSpec> pools = {
      StridedPool("aliased", /*storage_index=*/0, /*base_offset=*/32,
                  /*stride=*/128, /*num_blocks=*/2),
  };
  ABSL_ASSERT_OK(sender.RegisterPools(pools));
  ABSL_ASSERT_OK(receiver.RegisterPools(pools));

  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> src_buffer,
                       sender.GetHostBuffer(/*layer_idx=*/0, /*shard_idx=*/0));
  TF_ASSERT_OK_AND_ASSIGN(
      absl::Span<uint8_t> dst_buffer,
      receiver.GetHostBuffer(/*layer_idx=*/0, /*shard_idx=*/0));
  uint8_t* src = src_buffer.data();
  uint8_t* dst = dst_buffer.data();
  std::memset(src, 0xA5, 256);
  std::memset(dst, 0xEE, 256);
  std::memset(src + 32, 0x11, 32);
  std::memset(src + 96, 0x22, 32);

  // The logical two-stride array would end at byte 288. Its last live byte is
  // exactly byte 256, so admission and the last block reference are valid.
  TF_ASSERT_OK_AND_ASSIGN(auto last_ref, sender.GetPoolBlockRef(
                                             /*pool_idx=*/0, /*shard_idx=*/0,
                                             /*block_id=*/1));
  EXPECT_EQ(last_ref.ptr, src + 160);
  TF_ASSERT_OK_AND_ASSIGN(
      const absl::Span<const uint8_t> pool_span,
      sender.GetBlockArrayHostSpan(/*block_array_idx=*/0, /*shard_idx=*/0));
  EXPECT_EQ(pool_span.data(), src + 32);
  EXPECT_EQ(pool_span.size(), 224);

  const std::optional<int> receiver_port = receiver.local_port();
  ASSERT_TRUE(receiver_port.has_value());
  tpu_sync::rpc::StartTransferRequest dummy_plan;
  ABSL_ASSERT_OK(
      receiver_host.RegisterActivePlan(0, dummy_plan, /*is_sender=*/false));
  ABSL_ASSERT_OK(sender.H2hWriteDirect(
      absl::StrCat(receiver.local_ip(), ":", *receiver_port),
      /*src_block_ids=*/{0}, /*dst_block_ids=*/{1}, /*uuid=*/0,
      /*layer_idx=*/0));
  EXPECT_TRUE(std::all_of(dst + 160, dst + 192,
                          [](uint8_t value) { return value == 0x11; }));
  EXPECT_TRUE(std::all_of(dst + 192, dst + 224,
                          [](uint8_t value) { return value == 0xEE; }));
  EXPECT_TRUE(std::all_of(dst + 224, dst + 256,
                          [](uint8_t value) { return value == 0x22; }));
}

TEST(KVCacheManagerTest, ExplicitPoolTransportEnumeratesAllPools) {
  TestKVCacheManager sender(/*num_layers=*/1, /*num_shards=*/1,
                            /*slice_byte_size=*/64, /*host_blocks=*/8);
  WithPlanSessions<TestKVCacheManager> receiver_host(
      /*num_layers=*/1, /*num_shards=*/1,
      /*slice_byte_size=*/64, /*host_blocks=*/8);
  TestKVCacheManager& receiver = receiver_host.manager();
  const std::vector<PoolSpec> pools = {
      DensePool("kind_a", /*storage_index=*/0, /*base_offset=*/0,
                /*stride=*/64, /*num_blocks=*/2),
      DensePool("kind_b", /*storage_index=*/0, /*base_offset=*/256,
                /*stride=*/64, /*num_blocks=*/2),
  };
  ABSL_ASSERT_OK(sender.RegisterPools(pools));
  ABSL_ASSERT_OK(receiver.RegisterPools(pools));
  ASSERT_EQ(sender.num_block_arrays(), 2);
  ASSERT_EQ(receiver.num_block_arrays(), 2);

  TF_ASSERT_OK_AND_ASSIGN(auto sender_a, sender.GetPoolBlockRef(0, 0, 0));
  TF_ASSERT_OK_AND_ASSIGN(auto sender_b, sender.GetPoolBlockRef(1, 0, 0));
  TF_ASSERT_OK_AND_ASSIGN(auto receiver_a, receiver.GetPoolBlockRef(0, 0, 1));
  TF_ASSERT_OK_AND_ASSIGN(auto receiver_b, receiver.GetPoolBlockRef(1, 0, 1));
  std::memset(sender_a.ptr, 0xA1, 64);
  std::memset(sender_b.ptr, 0xB2, 64);

  const std::optional<int> receiver_port = receiver.local_port();
  ASSERT_TRUE(receiver_port.has_value());
  tpu_sync::rpc::StartTransferRequest dummy_plan;
  ABSL_ASSERT_OK(
      receiver_host.RegisterActivePlan(0, dummy_plan, /*is_sender=*/false));
  ABSL_ASSERT_OK(sender.H2hWriteDirect(
      absl::StrCat(receiver.local_ip(), ":", *receiver_port),
      /*src_block_ids=*/{0}, /*dst_block_ids=*/{1}, /*uuid=*/0,
      /*layer_idx=*/-1));
  EXPECT_TRUE(std::all_of(receiver_a.ptr, receiver_a.ptr + 64,
                          [](uint8_t value) { return value == 0xA1; }));
  EXPECT_TRUE(std::all_of(receiver_b.ptr, receiver_b.ptr + 64,
                          [](uint8_t value) { return value == 0xB2; }));

  TF_ASSERT_OK_AND_ASSIGN(auto receiver_a0, receiver.GetPoolBlockRef(0, 0, 0));
  TF_ASSERT_OK_AND_ASSIGN(auto receiver_b0, receiver.GetPoolBlockRef(1, 0, 0));
  std::memset(receiver_a0.ptr, 0, 64);
  std::memset(receiver_b0.ptr, 0, 64);
  const std::optional<int> sender_port = sender.local_port();
  ASSERT_TRUE(sender_port.has_value());
  TF_ASSERT_OK_AND_ASSIGN(
      auto pulled,
      receiver.H2hReadDirect(absl::StrCat(sender.local_ip(), ":", *sender_port),
                             /*src_block_ids=*/{0}));
  ASSERT_EQ(pulled, std::vector<int>({0}));
  EXPECT_TRUE(std::all_of(receiver_a0.ptr, receiver_a0.ptr + 64,
                          [](uint8_t value) { return value == 0xA1; }));
  EXPECT_TRUE(std::all_of(receiver_b0.ptr, receiver_b0.ptr + 64,
                          [](uint8_t value) { return value == 0xB2; }));

  std::vector<uint8_t> external_a(2 * 64, 0);
  std::vector<uint8_t> external_b(2 * 64, 0);
  std::vector<uint8_t*> explicit_pool_bases = {external_a.data(),
                                               external_b.data()};
  TF_ASSERT_OK_AND_ASSIGN(
      auto explicit_pull,
      receiver.H2hReadExplicit(
          absl::StrCat(sender.local_ip(), ":", *sender_port),
          /*src_block_ids=*/{0}, /*local_block_ids=*/{1}, explicit_pool_bases,
          /*parallelism=*/1, transport::MajorOrder::kLayerMajor,
          /*on_block_received=*/nullptr));
  ABSL_ASSERT_OK(explicit_pull.Await());
  EXPECT_TRUE(std::all_of(external_a.begin(), external_a.begin() + 64,
                          [](uint8_t value) { return value == 0; }));
  EXPECT_TRUE(std::all_of(external_a.begin() + 64, external_a.end(),
                          [](uint8_t value) { return value == 0xA1; }));
  EXPECT_TRUE(std::all_of(external_b.begin(), external_b.begin() + 64,
                          [](uint8_t value) { return value == 0; }));
  EXPECT_TRUE(std::all_of(external_b.begin() + 64, external_b.end(),
                          [](uint8_t value) { return value == 0xB2; }));
}

TEST(KVCacheManagerTest, PoolBlockCopiesRejectHostOnlyManager) {
  KVCacheManagerBase manager(/*num_layers=*/1, /*num_shards=*/1,
                             /*slice_byte_size=*/64,
                             /*local_port=*/std::nullopt,
                             /*host_blocks_to_allocate=*/2);
  ABSL_ASSERT_OK(manager.RegisterPools({DensePool("kind_a", 0, 0, 64, 2)}));

  auto d2h = manager.D2hPoolBlocks(/*pool_idx=*/0, /*block_ids=*/{0});
  ASSERT_FALSE(d2h.ok());
  EXPECT_EQ(d2h.status().code(), absl::StatusCode::kFailedPrecondition);
  EXPECT_THAT(d2h.status().message(), testing::HasSubstr("host-only"));

  auto h2d = manager.H2dPoolBlocks(/*pool_idx=*/0, /*block_ids=*/{0});
  ASSERT_FALSE(h2d.ok());
  EXPECT_EQ(h2d.status().code(), absl::StatusCode::kFailedPrecondition);
  EXPECT_THAT(h2d.status().message(), testing::HasSubstr("host-only"));
}

// The torch frontend cannot produce a null base, but this entry point is
// shared with JAX, so the base must reject one itself: the offset arithmetic
// downstream is undefined behaviour on a null pointer, and a nonzero rank
// offset would carry it past the null check in ValidateExternalRangeLocked.
TEST(KVCacheManagerTest, CopyExternalObjectBlocksRejectsNullHostBase) {
  KVCacheManagerBase manager(/*num_layers=*/1, /*num_shards=*/1,
                             /*slice_byte_size=*/64,
                             /*local_port=*/std::nullopt,
                             /*host_blocks_to_allocate=*/2);
  manager.AttachPlaceholderDeviceHoldForTest();

  const absl::Status status = manager
                                  .CopyExternalObjectBlocks(
                                      /*block_ids=*/{0},
                                      /*host_block_bases=*/{nullptr},
                                      /*num_ranks=*/1, /*page_nbytes=*/64,
                                      /*rank_id=*/0, /*is_h2d=*/true,
                                      /*keep_alive=*/nullptr)
                                  .status();
  EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
  EXPECT_THAT(status.message(), testing::HasSubstr("is null"));
}

// Without RegisterPools the manager exposes one implicit Opaque pool per
// storage and reports no explicit pools.
TEST(KVCacheManagerTest, ImplicitPoolsMirrorStorages) {
  TestKVCacheManager manager(/*num_layers=*/2, /*num_shards=*/1,
                             /*slice_byte_size=*/128, /*host_blocks=*/2);
  EXPECT_FALSE(manager.has_explicit_pools());
  EXPECT_EQ(manager.num_pools(), 2);

  const PoolSpec* pool = manager.pool(0);
  ASSERT_NE(pool, nullptr);
  EXPECT_EQ(pool->tag, "opaque");
  EXPECT_EQ(pool->storage_index, 0);
  EXPECT_EQ(pool->base_offset_bytes, 0);
  EXPECT_EQ(pool->block_stride_bytes, 128);
  EXPECT_EQ(pool->num_blocks, 2);

  TF_ASSERT_OK_AND_ASSIGN(
      auto ref, manager.GetPoolBlockRef(/*pool_idx=*/1, /*shard_idx=*/0,
                                        /*block_id=*/1));
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> layer1_buffer,
                       manager.GetHostBuffer(/*layer_idx=*/1, /*shard_idx=*/0));
  EXPECT_EQ(ref.ptr, layer1_buffer.data() + 128);
}

TEST(KVCacheManagerTest,
     GetBlockHostPointerValueMissingBufferIsFailedPrecondition) {
  TestKVCacheManager manager(/*num_layers=*/2, /*num_shards=*/1,
                             /*slice_byte_size=*/128, /*host_blocks=*/2);
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> layer1,
                       manager.GetHostBuffer(/*layer_idx=*/1, /*shard_idx=*/0));
  EXPECT_THAT(manager.GetBlockHostPointerValue(/*layer_idx=*/1,
                                               /*shard_idx=*/0, /*block_id=*/1),
              IsOkAndHolds(reinterpret_cast<uintptr_t>(layer1.data() + 128)));

  manager.layers_[1].shards[0].ReleaseMemory();

  EXPECT_THAT(manager.GetBlockHostPointerValue(/*layer_idx=*/1,
                                               /*shard_idx=*/0, /*block_id=*/0),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("layer 1 shard 0 has no host buffer")));
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> layer0,
                       manager.GetHostBuffer(/*layer_idx=*/0, /*shard_idx=*/0));
  EXPECT_THAT(manager.GetBlockHostPointerValue(/*layer_idx=*/0,
                                               /*shard_idx=*/0, /*block_id=*/1),
              IsOkAndHolds(reinterpret_cast<uintptr_t>(layer0.data() + 128)));
}

TEST(KVCacheManagerTest, GetBlockHostPointerValueBadLayerIsOutOfRange) {
  TestKVCacheManager manager(/*num_layers=*/2, /*num_shards=*/1,
                             /*slice_byte_size=*/128, /*host_blocks=*/2);
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> layer1,
                       manager.GetHostBuffer(/*layer_idx=*/1, /*shard_idx=*/0));
  EXPECT_THAT(manager.GetBlockHostPointerValue(/*layer_idx=*/1,
                                               /*shard_idx=*/0, /*block_id=*/1),
              IsOkAndHolds(reinterpret_cast<uintptr_t>(layer1.data() + 128)));

  EXPECT_THAT(manager.GetBlockHostPointerValue(/*layer_idx=*/2,
                                               /*shard_idx=*/0, /*block_id=*/0),
              StatusIs(absl::StatusCode::kOutOfRange,
                       HasSubstr("layer_idx 2 out of range: 2 host layers")));
}

TEST(KVCacheManagerTest, ImplicitBlockArrayHostSpanWithoutHostBufferIsEmpty) {
  TestKVCacheManager manager(/*num_layers=*/2, /*num_shards=*/1,
                             /*slice_byte_size=*/128, /*host_blocks=*/2);
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> layer1,
                       manager.GetHostBuffer(/*layer_idx=*/1, /*shard_idx=*/0));
  TF_ASSERT_OK_AND_ASSIGN(
      absl::Span<const uint8_t> span,
      manager.GetBlockArrayHostSpan(/*block_array_idx=*/1, /*shard_idx=*/0));
  EXPECT_EQ(span.data(), layer1.data());
  EXPECT_EQ(span.size(), 256);

  manager.layers_[1].shards[0].ReleaseMemory();

  TF_ASSERT_OK_AND_ASSIGN(span, manager.GetBlockArrayHostSpan(
                                 /*block_array_idx=*/1, /*shard_idx=*/0));
  EXPECT_EQ(span.data(), nullptr);
  EXPECT_TRUE(span.empty());
}

TEST(KVCacheManagerTest, ImplicitBlockArrayHostSpanZeroShardLayerIsOutOfRange) {
  TestKVCacheManager manager(/*num_layers=*/2, /*num_shards=*/1,
                             /*slice_byte_size=*/128, /*host_blocks=*/2);
  manager.layers_[1].shards.clear();

  EXPECT_THAT(
      manager.GetBlockArrayHostSpan(/*block_array_idx=*/1, /*shard_idx=*/0),
      StatusIs(absl::StatusCode::kOutOfRange,
               HasSubstr("shard_idx 0 out of range: layer 1 has no shards")));
  TF_ASSERT_OK_AND_ASSIGN(
      absl::Span<const uint8_t> span,
      manager.GetBlockArrayHostSpan(/*block_array_idx=*/0, /*shard_idx=*/0));
  EXPECT_EQ(span.size(), 256);
}

TEST(KVCacheManagerTest,
     ExplicitBlockArrayHostSpanWithoutHostBufferIsFailedPrecondition) {
  TestKVCacheManager manager(/*num_layers=*/2, /*num_shards=*/1,
                             /*slice_byte_size=*/128, /*host_blocks=*/4);
  ABSL_ASSERT_OK(manager.RegisterPools({DensePool(
      "kind_a", /*storage_index=*/1, /*base_offset=*/128, /*stride=*/64,
      /*num_blocks=*/4)}));
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> storage1,
                       manager.GetHostBuffer(/*layer_idx=*/1, /*shard_idx=*/0));
  TF_ASSERT_OK_AND_ASSIGN(
      absl::Span<const uint8_t> span,
      manager.GetBlockArrayHostSpan(/*block_array_idx=*/0, /*shard_idx=*/0));
  EXPECT_EQ(span.data(), storage1.data() + 128);
  EXPECT_EQ(span.size(), 4 * 64);

  manager.layers_[1].shards[0].ReleaseMemory();

  EXPECT_THAT(
      manager.GetBlockArrayHostSpan(/*block_array_idx=*/0, /*shard_idx=*/0),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               HasSubstr("pool 0 storage 1 host layer 1 shard 0 has no host "
                         "buffer: layer 1 shard 0 has no host buffer")));
}

TEST(KVCacheManagerTest,
     RegisterPoolsWithoutHostBufferLeavesStorageSizeUnknown) {
  TestKVCacheManager manager(/*num_layers=*/2, /*num_shards=*/1,
                             /*slice_byte_size=*/128, /*host_blocks=*/2);
  // 4 blocks x 128 bytes exceed the 256-byte host buffer of storage 1.
  const PoolSpec oversized = DensePool("kind_a", /*storage_index=*/1,
                                       /*base_offset=*/0, /*stride=*/128,
                                       /*num_blocks=*/4);
  EXPECT_THAT(manager.RegisterPools({oversized}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("exceeds storage bytes")));

  manager.layers_[1].shards[0].ReleaseMemory();

  ABSL_EXPECT_OK(manager.RegisterPools({oversized}));
}

TEST(KVCacheManagerTest, RegisterPoolsRejectsZeroShardStorage) {
  TestKVCacheManager manager(/*num_layers=*/2, /*num_shards=*/1,
                             /*slice_byte_size=*/128, /*host_blocks=*/2);
  manager.layers_[1].shards.clear();

  EXPECT_THAT(
      manager.RegisterPools({DensePool("kind_a", /*storage_index=*/1,
                                       /*base_offset=*/0, /*stride=*/128,
                                       /*num_blocks=*/2)}),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("invalid pool 0: shard_idx 0 out of range: layer 1 "
                         "has no shards")));
  ABSL_EXPECT_OK(manager.RegisterPools({DensePool(
      "kind_a", /*storage_index=*/0, /*base_offset=*/0, /*stride=*/128,
      /*num_blocks=*/2)}));
}

TEST(KVCacheManagerTest,
     RegisterPoolsWithoutHostLayerLeavesStorageSizeUnknown) {
  TestKVCacheManager manager(/*num_layers=*/2, /*num_shards=*/1,
                             /*slice_byte_size=*/128, /*host_blocks=*/2,
                             /*num_staging_layers=*/1);
  ASSERT_EQ(manager.num_host_layers(), 1);
  ASSERT_EQ(manager.buffer_holds_[1].physical_size, 0);
  // 4 blocks x 128 bytes exceed the 256-byte host buffer of storage 0.
  EXPECT_THAT(manager.RegisterPools(
                  {DensePool("kind_a", /*storage_index=*/0, /*base_offset=*/0,
                             /*stride=*/128, /*num_blocks=*/4)}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("exceeds storage bytes")));

  ABSL_EXPECT_OK(manager.RegisterPools({DensePool(
      "kind_a", /*storage_index=*/1, /*base_offset=*/0, /*stride=*/128,
      /*num_blocks=*/4)}));
  EXPECT_TRUE(manager.has_explicit_pools());
}

TEST(KVCacheManagerTest, ImplicitPoolsSkipStorageWithoutHostLayer) {
  TestKVCacheManager manager(/*num_layers=*/2, /*num_shards=*/1,
                             /*slice_byte_size=*/128, /*host_blocks=*/2,
                             /*num_staging_layers=*/1);
  ASSERT_EQ(manager.num_host_layers(), 1);

  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(log, Log(absl::LogSeverity::kError, _,
                       HasSubstr("No implicit pool for storage")))
      .Times(0);
  log.StartCapturingLogs();
  EXPECT_EQ(manager.num_pools(), 1);
  const PoolSpec* pool = manager.pool(0);
  ASSERT_NE(pool, nullptr);
  EXPECT_EQ(pool->storage_index, 0);
  EXPECT_EQ(pool->num_blocks, 2);
}

TEST(KVCacheManagerTest, ImplicitPoolsSkipStorageWithoutHostBuffer) {
  TestKVCacheManager manager(/*num_layers=*/2, /*num_shards=*/1,
                             /*slice_byte_size=*/128, /*host_blocks=*/2);
  manager.layers_[0].shards[0].ReleaseMemory();

  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(log, Log(absl::LogSeverity::kError, _,
                       HasSubstr("No implicit pool for storage")))
      .Times(0);
  log.StartCapturingLogs();
  EXPECT_EQ(manager.num_pools(), 1);
  const PoolSpec* pool = manager.pool(0);
  ASSERT_NE(pool, nullptr);
  EXPECT_EQ(pool->storage_index, 1);
  EXPECT_EQ(pool->num_blocks, 2);
}

TEST(KVCacheManagerTest, ImplicitPoolsSkipZeroShardStorage) {
  TestKVCacheManager manager(/*num_layers=*/2, /*num_shards=*/1,
                             /*slice_byte_size=*/128, /*host_blocks=*/2);
  manager.layers_[0].shards.clear();

  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(log, Log(absl::LogSeverity::kError, _,
                       AllOf(HasSubstr("No implicit pool for storage 0"),
                             HasSubstr("layer 0 has no shards"))))
      .Times(1);
  log.StartCapturingLogs();
  EXPECT_EQ(manager.num_pools(), 1);
  const PoolSpec* pool = manager.pool(0);
  ASSERT_NE(pool, nullptr);
  EXPECT_EQ(pool->storage_index, 1);
  EXPECT_EQ(pool->num_blocks, 2);
}

TEST(KVCacheManagerTest, ExplicitBlockChunksWithoutHostBufferAreEmpty) {
  TestKVCacheManager manager(/*num_layers=*/2, /*num_shards=*/1,
                             /*slice_byte_size=*/128, /*host_blocks=*/4);
  ABSL_ASSERT_OK(manager.RegisterPools({DensePool(
      "kind_a", /*storage_index=*/1, /*base_offset=*/128, /*stride=*/64,
      /*num_blocks=*/4)}));
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> storage1,
                       manager.GetHostBuffer(/*layer_idx=*/1, /*shard_idx=*/0));
  const std::vector<int64_t> block_ids = {0, 2};
  std::vector<transport::BlockChunk> chunks = manager.GetBlockChunks(
      /*pool_idx=*/0, /*shard_idx=*/0, block_ids, /*total_bytes=*/128,
      /*uuid=*/0);
  ASSERT_EQ(chunks.size(), 2);
  EXPECT_EQ(chunks[1].ptr, storage1.data() + 128 + 2 * 64);

  manager.layers_[1].shards[0].ReleaseMemory();

  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(log, Log(absl::LogSeverity::kError, _,
                       HasSubstr("No block chunks for pool")))
      .Times(0);
  log.StartCapturingLogs();
  chunks = manager.GetBlockChunks(/*pool_idx=*/0, /*shard_idx=*/0, block_ids,
                                  /*total_bytes=*/128, /*uuid=*/0);
  EXPECT_TRUE(chunks.empty());
}

TEST(KVCacheManagerTest, ExplicitBlockChunksZeroShardStorageLogsError) {
  TestKVCacheManager manager(/*num_layers=*/2, /*num_shards=*/1,
                             /*slice_byte_size=*/128, /*host_blocks=*/4);
  ABSL_ASSERT_OK(manager.RegisterPools({DensePool(
      "kind_a", /*storage_index=*/1, /*base_offset=*/128, /*stride=*/64,
      /*num_blocks=*/4)}));
  const std::vector<int64_t> block_ids = {0, 2};
  std::vector<transport::BlockChunk> chunks = manager.GetBlockChunks(
      /*pool_idx=*/0, /*shard_idx=*/0, block_ids, /*total_bytes=*/128,
      /*uuid=*/0);
  ASSERT_EQ(chunks.size(), 2);

  manager.layers_[1].shards.clear();

  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(log,
              Log(absl::LogSeverity::kError, _,
                  AllOf(HasSubstr("No block chunks for pool 0 host layer 1"),
                        HasSubstr("layer 1 has no shards"))))
      .Times(1);
  log.StartCapturingLogs();
  chunks = manager.GetBlockChunks(/*pool_idx=*/0, /*shard_idx=*/0, block_ids,
                                  /*total_bytes=*/128, /*uuid=*/0);
  EXPECT_TRUE(chunks.empty());
}

TEST(KVCacheManagerTest, ImplicitBlockChunksWithoutHostBufferHaveNullPtrs) {
  TestKVCacheManager manager(/*num_layers=*/2, /*num_shards=*/1,
                             /*slice_byte_size=*/128, /*host_blocks=*/2);
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> layer1,
                       manager.GetHostBuffer(/*layer_idx=*/1, /*shard_idx=*/0));
  const std::vector<int64_t> block_ids = {0, 1};
  std::vector<transport::BlockChunk> chunks = manager.GetBlockChunks(
      /*layer_idx=*/1, /*shard_idx=*/0, block_ids, /*total_bytes=*/256,
      /*uuid=*/0);
  ASSERT_EQ(chunks.size(), 2);
  EXPECT_EQ(chunks[1].ptr, layer1.data() + 128);

  manager.layers_[1].shards[0].ReleaseMemory();

  chunks = manager.GetBlockChunks(/*layer_idx=*/1, /*shard_idx=*/0, block_ids,
                                  /*total_bytes=*/256, /*uuid=*/0);
  ASSERT_EQ(chunks.size(), 2);
  EXPECT_EQ(chunks[0].ptr, nullptr);
  EXPECT_EQ(chunks[1].ptr, nullptr);
  EXPECT_EQ(chunks[1].size, 128);
}

TEST(KVCacheManagerTest, ImplicitBlockChunksPastHostLayersAreEmpty) {
  TestKVCacheManager manager(/*num_layers=*/2, /*num_shards=*/1,
                             /*slice_byte_size=*/128, /*host_blocks=*/2);
  const std::vector<int64_t> block_ids = {0, 1};
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> layer1,
                       manager.GetHostBuffer(/*layer_idx=*/1, /*shard_idx=*/0));
  std::vector<transport::BlockChunk> chunks = manager.GetBlockChunks(
      /*layer_idx=*/1, /*shard_idx=*/0, block_ids, /*total_bytes=*/256,
      /*uuid=*/0);
  ASSERT_EQ(chunks.size(), 2);
  EXPECT_EQ(chunks[0].ptr, layer1.data());

  // A layer past num_host_layers() is a bad index, so it is logged.
  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(log,
              Log(absl::LogSeverity::kError, _,
                  AllOf(HasSubstr("No block chunks for layer 2 host layer 2"),
                        HasSubstr("layer_idx 2 out of range: 2 host layers"))))
      .Times(1);
  log.StartCapturingLogs();
  chunks = manager.GetBlockChunks(/*layer_idx=*/2, /*shard_idx=*/0, block_ids,
                                  /*total_bytes=*/256, /*uuid=*/0);
  EXPECT_TRUE(chunks.empty());
}

TEST(KVCacheManagerTest, BlockHostPointerWithoutHostLayerIsNull) {
  TestKVCacheManager manager(/*num_layers=*/2, /*num_shards=*/1,
                             /*slice_byte_size=*/128, /*host_blocks=*/2,
                             /*num_staging_layers=*/1);
  ASSERT_EQ(manager.num_host_layers(), 1);
  ABSL_ASSERT_OK(manager.RegisterPools({
      DensePool("kind_a", /*storage_index=*/0, /*base_offset=*/0,
                /*stride=*/128, /*num_blocks=*/2),
      DensePool("kind_a", /*storage_index=*/1, /*base_offset=*/0,
                /*stride=*/128, /*num_blocks=*/2),
  }));
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> storage0,
                       manager.GetHostBuffer(/*layer_idx=*/0, /*shard_idx=*/0));

  EXPECT_EQ(manager.GetBlockHostPointer(/*pool_idx=*/0, /*shard_idx=*/0,
                                        /*block_id=*/1),
            storage0.data() + 128);

  // A storage past num_host_layers() is tolerated, not logged.
  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(log, Log(absl::LogSeverity::kError, _,
                       HasSubstr("No host pointer for pool")))
      .Times(0);
  log.StartCapturingLogs();
  EXPECT_EQ(manager.GetBlockHostPointer(/*pool_idx=*/1, /*shard_idx=*/0,
                                        /*block_id=*/1),
            nullptr);
}

TEST(KVCacheManagerTest, BlockHostPointerWithoutHostBufferIsNull) {
  TestKVCacheManager manager(/*num_layers=*/2, /*num_shards=*/1,
                             /*slice_byte_size=*/128, /*host_blocks=*/4);
  ABSL_ASSERT_OK(manager.RegisterPools({DensePool(
      "kind_a", /*storage_index=*/1, /*base_offset=*/128, /*stride=*/64,
      /*num_blocks=*/4)}));
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> storage1,
                       manager.GetHostBuffer(/*layer_idx=*/1, /*shard_idx=*/0));
  EXPECT_EQ(manager.GetBlockHostPointer(/*pool_idx=*/0, /*shard_idx=*/0,
                                        /*block_id=*/2),
            storage1.data() + 128 + 2 * 64);

  manager.layers_[1].shards[0].ReleaseMemory();

  // A missing host buffer is tolerated, not logged.
  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(log, Log(absl::LogSeverity::kError, _,
                       HasSubstr("No host pointer for pool")))
      .Times(0);
  log.StartCapturingLogs();
  EXPECT_EQ(manager.GetBlockHostPointer(/*pool_idx=*/0, /*shard_idx=*/0,
                                        /*block_id=*/2),
            nullptr);
}

TEST(KVCacheManagerTest, BlockHostPointerZeroShardStorageLogsError) {
  TestKVCacheManager manager(/*num_layers=*/2, /*num_shards=*/1,
                             /*slice_byte_size=*/128, /*host_blocks=*/4);
  ABSL_ASSERT_OK(manager.RegisterPools({DensePool(
      "kind_a", /*storage_index=*/1, /*base_offset=*/128, /*stride=*/64,
      /*num_blocks=*/4)}));
  manager.layers_[1].shards.clear();

  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(log, Log(absl::LogSeverity::kError, _,
                       AllOf(HasSubstr("No host pointer for pool 0 block 2"),
                             HasSubstr("layer 1 has no shards"))))
      .Times(1);
  log.StartCapturingLogs();
  EXPECT_EQ(manager.GetBlockHostPointer(/*pool_idx=*/0, /*shard_idx=*/0,
                                        /*block_id=*/2),
            nullptr);
}

TEST(KVCacheManagerTest, ResolveBlockSlicesRejectsBlockPastHostBuffer) {
  TestKVCacheManager manager(/*num_layers=*/2, /*num_shards=*/1,
                             /*slice_byte_size=*/128, /*host_blocks=*/2);
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> layer1,
                       manager.GetHostBuffer(/*layer_idx=*/1, /*shard_idx=*/0));
  std::vector<backends::HostBufferDescriptor> slices =
      manager.ResolveBlockSlices(/*staging_block_id=*/1);
  ASSERT_EQ(slices.size(), 2);
  EXPECT_EQ(slices[1].ptr, layer1.data() + 128);
  EXPECT_EQ(slices[1].size, 128);

  // Block 2 starts at byte 256, the end of each 256-byte host buffer.
  EXPECT_TRUE(manager.ResolveBlockSlices(/*staging_block_id=*/2).empty());
  EXPECT_TRUE(manager.ResolveBlockSlices(/*staging_block_id=*/3).empty());

  manager.layers_[1].shards[0].ReleaseMemory();
  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(
      log, Log(absl::LogSeverity::kError, _,
               AllOf(HasSubstr("No host bytes for staging_block_id 0 in layer "
                               "1, shard 0"),
                     HasSubstr("layer 1 shard 0 has no host buffer"))))
      .Times(1);
  log.StartCapturingLogs();
  EXPECT_TRUE(manager.ResolveBlockSlices(/*staging_block_id=*/0).empty());
}

TEST(KVCacheManagerTest, UnregisterActivePlanAllowsUuidReuse) {
  WithPlanSessions<TestKVCacheManager> manager_host(/*num_layers=*/1,
                                                    /*num_shards=*/1,
                                                    /*slice_byte_size=*/128);
  TestKVCacheManager& manager = manager_host.manager();
  tpu_sync::rpc::StartTransferRequest request;
  request.set_uuid(112233);
  request.set_is_sender(true);

  absl::Status status = manager_host.UnregisterActivePlan(112233);
  EXPECT_EQ(status.code(), absl::StatusCode::kNotFound);

  ABSL_EXPECT_OK(
      manager_host.RegisterActivePlan(112233, request, /*is_sender=*/true));

  status = manager_host.RegisterActivePlan(112233, request, /*is_sender=*/true);
  EXPECT_EQ(status.code(), absl::StatusCode::kAlreadyExists);

  ABSL_EXPECT_OK(manager_host.UnregisterActivePlan(112233));

  ABSL_EXPECT_OK(
      manager_host.RegisterActivePlan(112233, request, /*is_sender=*/true));
}

TEST(KVCacheManagerTest, D2hFailsWithMismatchedCopySpecLengths) {
  TestKVCacheManager manager(/*num_layers=*/1, /*num_shards=*/1,
                             /*slice_byte_size=*/128);
  std::vector<int64_t> src_offsets = {0};
  std::vector<int64_t> dst_offsets = {0, 1};  // Mismatch
  std::vector<int64_t> sizes = {1};

  auto status = manager.D2h(src_offsets, dst_offsets, sizes);
  EXPECT_FALSE(status.ok());
  EXPECT_EQ(status.status().code(), absl::StatusCode::kInvalidArgument);
  EXPECT_THAT(status.status().message(),
              testing::HasSubstr("must have the same length"));
}

TEST(KVCacheManagerTest, H2dFailsWithNegativeOffsets) {
  TestKVCacheManager manager(/*num_layers=*/1, /*num_shards=*/1,
                             /*slice_byte_size=*/128);
  std::vector<int64_t> src_offsets = {-1};  // Negative
  std::vector<int64_t> dst_offsets = {0};
  std::vector<int64_t> sizes = {1};

  auto status = manager.H2d(src_offsets, dst_offsets, sizes);
  EXPECT_FALSE(status.ok());
  EXPECT_EQ(status.status().code(), absl::StatusCode::kInvalidArgument);
  EXPECT_THAT(status.status().message(),
              testing::HasSubstr("must be non-negative"));
}

TEST(KVCacheManagerTest, D2hFailsWithCpuOnlyManager) {
  // Use the base class directly to test CPU-only behavior
  KVCacheManagerBase manager(/*num_layers=*/1, /*num_shards=*/1,
                             /*slice_byte_size=*/128);
  std::vector<int64_t> src_offsets = {0};
  std::vector<int64_t> dst_offsets = {0};
  std::vector<int64_t> sizes = {1};

  auto status = manager.D2h(src_offsets, dst_offsets, sizes);
  EXPECT_FALSE(status.ok());
  EXPECT_EQ(status.status().code(), absl::StatusCode::kFailedPrecondition);
  EXPECT_THAT(status.status().message(),
              testing::HasSubstr("requires a device-backed"));
}

TEST(KVCacheManagerTest, H2dFailsWithOutOfRangeLayer) {
  TestKVCacheManager manager(/*num_layers=*/1, /*num_shards=*/1,
                             /*slice_byte_size=*/128);
  std::vector<int64_t> src_offsets;
  std::vector<int64_t> dst_offsets;
  std::vector<int64_t> sizes;

  auto status = manager.H2d(src_offsets, dst_offsets, sizes,
                            /*slot_idx=*/std::nullopt,
                            /*layer_idx=*/1, /*shard_idx=*/0);
  EXPECT_FALSE(status.ok());
  EXPECT_EQ(status.status().code(), absl::StatusCode::kOutOfRange);
  EXPECT_THAT(status.status().message(),
              testing::HasSubstr("layer or shard index out of range"));
}

TEST(KVCacheManagerTest, H2hReadExplicitAcceptsParallelism) {
  KVCacheManagerBase manager(/*num_layers=*/1, /*num_shards=*/1,
                             /*slice_byte_size=*/128);
  std::vector<uint8_t*> ptrs = {nullptr};
  auto status = manager.H2hReadExplicit("127.0.0.1:8080", {0}, {0}, ptrs,
                                        /*parallelism=*/2);
  EXPECT_FALSE(status.ok());
  EXPECT_EQ(status.status().code(), absl::StatusCode::kUnavailable);
  EXPECT_THAT(status.status().message(),
              testing::HasSubstr("Failed to connect to peer"));
}

TEST(KVCacheManagerTest, AsymmetricBlockSizesGetBlockChunks) {
  // 1. Sender (Block size: 256 bytes)
  WithPlanSessions<TestKVCacheManager> sender_host(/*num_layers=*/1,
                                                   /*num_shards=*/1,
                                                   /*slice_byte_size=*/256);
  TestKVCacheManager& sender = sender_host.manager();
  std::vector<uint8_t> sender_buffer(256 * 10, 0);
  std::vector<const uint8_t*> sender_ptrs = {sender_buffer.data()};
  std::vector<size_t> sender_sizes = {sender_buffer.size()};
  sender.SetExternalHostPointers(sender_ptrs, sender_sizes);

  // 2. Receiver (Block size: 512 bytes)
  WithPlanSessions<TestKVCacheManager> receiver_host(/*num_layers=*/1,
                                                     /*num_shards=*/1,
                                                     /*slice_byte_size=*/512);
  TestKVCacheManager& receiver = receiver_host.manager();
  std::vector<uint8_t> receiver_buffer(512 * 10, 0);
  std::vector<const uint8_t*> receiver_ptrs = {receiver_buffer.data()};
  std::vector<size_t> receiver_sizes = {receiver_buffer.size()};
  receiver.SetExternalHostPointers(receiver_ptrs, receiver_sizes);

  // Set up StartTransferRequest with schedules
  tpu_sync::rpc::StartTransferRequest request;
  request.set_uuid(112233);
  request.set_is_sender(true);

  // Schedule:
  // Sender (256B block 0) has shard entry:
  //   - Pushes src_block_id=0, src_offset_bytes=64, size_bytes=128
  //   - To dst_shard_idx=0, dst_block_id=0, dst_offset_bytes=192 on receiver
  auto* schedules = request.mutable_shard_push_schedules();
  auto* src_schedule = &(*schedules)[0];  // shard 0
  auto* entry = src_schedule->add_entries();
  entry->set_dst_peer("127.0.0.1:20025");
  entry->set_dst_shard_idx(0);
  entry->set_dst_offset_bytes(192);
  entry->set_src_offset_bytes(64);
  entry->set_size_bytes(128);
  entry->set_src_block_id(0);
  entry->set_dst_block_id(0);

  // Register active plan on both sides
  ABSL_ASSERT_OK(
      sender_host.RegisterActivePlan(112233, request, /*is_sender=*/true));

  // Receiver schedule should be the same request but marked as is_sender=false
  request.set_is_sender(false);
  ABSL_ASSERT_OK(
      receiver_host.RegisterActivePlan(112233, request, /*is_sender=*/false));

  // 3. Resolve chunks on Sender (should return offset 64 from block 0 base)
  std::vector<int64_t> src_block_ids = {0};
  std::vector<transport::BlockChunk> sender_chunks = sender.GetBlockChunks(
      /*layer_idx=*/0, /*shard_idx=*/0, src_block_ids, /*total_bytes=*/128,
      /*uuid=*/112233, /*sender_node_id=*/-1, /*peer=*/"127.0.0.1:20025");

  ASSERT_EQ(sender_chunks.size(), 1);
  EXPECT_EQ(sender_chunks[0].size, 128);
  // Verify pointer offset
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> sender_host_buffer,
                       sender.GetHostBuffer(/*layer_idx=*/0, /*shard_idx=*/0));
  uint8_t* sender_base = sender_host_buffer.data();
  EXPECT_EQ(sender_chunks[0].ptr, sender_base + 64);

  // 4. Resolve chunks on Receiver (should return offset 192 from block 0 base)
  std::vector<int64_t> dst_block_ids = {0};
  std::vector<transport::BlockChunk> receiver_chunks = receiver.GetBlockChunks(
      /*layer_idx=*/0, /*shard_idx=*/0, dst_block_ids, /*total_bytes=*/128,
      /*uuid=*/112233, /*sender_node_id=*/0, /*peer=*/"127.0.0.1:20025");

  ASSERT_EQ(receiver_chunks.size(), 1);
  EXPECT_EQ(receiver_chunks[0].size, 128);
  // Verify pointer offset
  TF_ASSERT_OK_AND_ASSIGN(
      absl::Span<uint8_t> receiver_host_buffer,
      receiver.GetHostBuffer(/*layer_idx=*/0, /*shard_idx=*/0));
  uint8_t* receiver_base = receiver_host_buffer.data();
  EXPECT_EQ(receiver_chunks[0].ptr, receiver_base + 192);
}

// A plan-less push resolves raddr from the peer's reported layer layout to
// exactly the pointer the peer itself resolves.
TEST(KVCacheManagerTest, PlanlessPushRaddrUsesPeerLayerAddrs) {
  TestKVCacheManager receiver(/*num_layers=*/2, /*num_shards=*/2,
                              /*slice_byte_size=*/128, /*host_blocks=*/4);
  TestKVCacheManager sender(/*num_layers=*/2, /*num_shards=*/2,
                            /*slice_byte_size=*/128, /*host_blocks=*/4);
  std::vector<::tpu_sync::rpc::PoolHostAddrsProto> layer_host_addrs;
  for (size_t l = 0; l < 2; ++l) {
    absl::StatusOr<::tpu_sync::rpc::PoolHostAddrsProto> addrs =
        receiver.PoolHostBaseAddrs(/*uuid=*/5, l);
    ASSERT_TRUE(addrs.ok()) << addrs.status();
    layer_host_addrs.push_back(*std::move(addrs));
  }
  sender.SetRemoteLayerAddrs(/*uuid=*/5, layer_host_addrs);

  std::vector<transport::BlockChunk> recv_chunks = receiver.GetBlockChunks(
      /*layer_idx=*/1, /*shard_idx=*/1, std::vector<int64_t>{3},
      /*total_bytes=*/128, /*uuid=*/5, /*sender_node_id=*/0);
  std::vector<transport::BlockChunk> send_chunks = sender.GetBlockChunks(
      /*layer_idx=*/1, /*shard_idx=*/1, std::vector<int64_t>{2},
      /*total_bytes=*/128, /*uuid=*/5, /*sender_node_id=*/-1, /*peer=*/"peer",
      /*src_block_id=*/-1, /*dst_block_id=*/3);
  ASSERT_EQ(recv_chunks.size(), 1u);
  ASSERT_EQ(send_chunks.size(), 1u);
  EXPECT_EQ(send_chunks[0].raddr, recv_chunks[0].ptr);

  // Without the peer's layout there is no raddr.
  sender.ClearRemoteLayerAddrs(5);
  send_chunks = sender.GetBlockChunks(1, 1, std::vector<int64_t>{2}, 128,
                                      /*uuid=*/5, -1, "peer", -1, 3);
  ASSERT_EQ(send_chunks.size(), 1u);
  EXPECT_EQ(send_chunks[0].raddr, nullptr);
}

TEST(KVCacheManagerTest, PlannedPushRaddrUsesReceiverLayerAddrs) {
  WithPlanSessions<TestKVCacheManager> receiver_host(
      /*num_layers=*/2, /*num_shards=*/2,
      /*slice_byte_size=*/128, /*host_blocks=*/4);
  TestKVCacheManager& receiver = receiver_host.manager();
  WithPlanSessions<TestKVCacheManager> sender_host(
      /*num_layers=*/2, /*num_shards=*/2,
      /*slice_byte_size=*/128, /*host_blocks=*/4);
  TestKVCacheManager& sender = sender_host.manager();
  tpu_sync::rpc::StartTransferRequest request;
  request.set_uuid(9);
  auto* entry = (*request.mutable_shard_push_schedules())[1].add_entries();
  entry->set_dst_peer("peer");
  entry->set_dst_shard_idx(1);
  entry->set_dst_offset_bytes(32);
  entry->set_src_offset_bytes(0);
  entry->set_size_bytes(64);
  entry->set_src_block_id(2);
  entry->set_dst_block_id(3);
  ABSL_ASSERT_OK(
      receiver_host.RegisterActivePlan(9, request, /*is_sender=*/false));
  std::vector<::tpu_sync::rpc::PoolHostAddrsProto> layer_host_addrs =
      receiver.LayerHostAddrs(/*uuid=*/9);
  ASSERT_EQ(layer_host_addrs.size(), 2u);
  auto& pools = *(*request.mutable_receiver_addrs())["peer"].mutable_pools();
  for (int32_t l = 0; l < 2; ++l) pools[l] = layer_host_addrs[l];
  ABSL_ASSERT_OK(
      sender_host.RegisterActivePlan(9, request, /*is_sender=*/true));

  std::vector<transport::BlockChunk> recv_chunks = receiver.GetBlockChunks(
      /*layer_idx=*/1, /*shard_idx=*/1, std::vector<int64_t>{3},
      /*total_bytes=*/64, /*uuid=*/9, /*sender_node_id=*/1, /*peer=*/"peer");
  std::vector<transport::BlockChunk> send_chunks = sender.GetBlockChunks(
      /*layer_idx=*/1, /*shard_idx=*/1, std::vector<int64_t>{2},
      /*total_bytes=*/64, /*uuid=*/9, /*sender_node_id=*/-1, /*peer=*/"peer");
  ASSERT_EQ(recv_chunks.size(), 1u);
  ASSERT_EQ(send_chunks.size(), 1u);
  EXPECT_EQ(send_chunks[0].raddr, recv_chunks[0].ptr);
}

// When a receiver plan stages device blocks in remapped host blocks (demand
// staging), LayerHostAddrs reports that map in host_slot_by_block and
// the sender computes raddr at the remapped host block.
TEST(KVCacheManagerTest, PlannedPushRaddrUsesReceiverRemappedHostBlocks) {
  WithPlanSessions<TestKVCacheManager> receiver_host(
      /*num_layers=*/2, /*num_shards=*/2,
      /*slice_byte_size=*/128, /*host_blocks=*/4);
  TestKVCacheManager& receiver = receiver_host.manager();
  WithPlanSessions<TestKVCacheManager> sender_host(
      /*num_layers=*/2, /*num_shards=*/2,
      /*slice_byte_size=*/128, /*host_blocks=*/4);
  TestKVCacheManager& sender = sender_host.manager();
  tpu_sync::rpc::StartTransferRequest request;
  request.set_uuid(9);
  auto* entry = (*request.mutable_shard_push_schedules())[1].add_entries();
  entry->set_dst_peer("peer");
  entry->set_dst_shard_idx(1);
  entry->set_dst_offset_bytes(32);
  entry->set_src_offset_bytes(0);
  entry->set_size_bytes(64);
  entry->set_src_block_id(2);
  entry->set_dst_block_id(7);
  receiver_host.EnableDemandStaging();
  ABSL_ASSERT_OK(
      receiver_host.RegisterActivePlan(9, request, /*is_sender=*/false));
  std::vector<::tpu_sync::rpc::PoolHostAddrsProto> layer_host_addrs =
      receiver.LayerHostAddrs(/*uuid=*/9);
  ASSERT_EQ(layer_host_addrs.size(), 2u);
  auto& pools = *(*request.mutable_receiver_addrs())["peer"].mutable_pools();
  for (int32_t l = 0; l < 2; ++l) pools[l] = layer_host_addrs[l];
  ABSL_ASSERT_OK(
      sender_host.RegisterActivePlan(9, request, /*is_sender=*/true));

  std::vector<transport::BlockChunk> recv_chunks = receiver.GetBlockChunks(
      /*layer_idx=*/1, /*shard_idx=*/1, std::vector<int64_t>{7},
      /*total_bytes=*/64, /*uuid=*/9, /*sender_node_id=*/1, /*peer=*/"peer");
  std::vector<transport::BlockChunk> send_chunks = sender.GetBlockChunks(
      /*layer_idx=*/1, /*shard_idx=*/1, std::vector<int64_t>{2},
      /*total_bytes=*/64, /*uuid=*/9, /*sender_node_id=*/-1, /*peer=*/"peer");
  ASSERT_EQ(recv_chunks.size(), 1u);
  ASSERT_EQ(send_chunks.size(), 1u);
  EXPECT_EQ(send_chunks[0].raddr, recv_chunks[0].ptr);
}

class TestD2hKVCacheManager : public TestKVCacheManager {
 public:
  TestD2hKVCacheManager(size_t num_layers, size_t num_shards,
                        size_t slice_byte_size, int host_blocks = 0)
      : TestKVCacheManager(num_layers, num_shards, slice_byte_size,
                           host_blocks) {}

  absl::StatusOr<raiden::PjRtCopyFuture> D2hSyncDispatch(
      const std::vector<int64_t>& src_offsets_major_dim = {},
      const std::vector<int64_t>& dst_offsets_major_dim = {},
      const std::vector<int64_t>& copy_sizes_major_dim = {},
      std::optional<int64_t> slot_idx = std::nullopt,
      std::optional<size_t> layer_idx = std::nullopt,
      std::optional<size_t> host_layer_idx = std::nullopt,
      std::optional<size_t> shard_idx = std::nullopt) override {
    d2h_called_ = true;
    last_src_offsets_ = src_offsets_major_dim;
    last_dst_offsets_ = dst_offsets_major_dim;
    last_copy_sizes_ = copy_sizes_major_dim;
    return raiden::PjRtCopyFuture(std::vector<raiden::BufferHolder>{});
  }

  absl::StatusOr<std::vector<raiden::PjRtCopyFuture>> DispatchD2hChunks(
      const std::vector<int64_t>& src_offsets,
      const std::vector<int64_t>& dst_offsets,
      const std::vector<int64_t>& copy_sizes,
      std::optional<int64_t> slot_idx = std::nullopt,
      std::optional<size_t> layer_idx = std::nullopt,
      std::optional<size_t> host_layer_idx = std::nullopt,
      std::optional<size_t> shard_idx = std::nullopt,
      int64_t device_id = -1) override {
    dispatch_d2h_chunks_called_ = true;
    dispatched_src_offsets_.push_back(src_offsets);
    dispatched_dst_offsets_.push_back(dst_offsets);
    dispatched_copy_sizes_.push_back(copy_sizes);
    std::vector<raiden::PjRtCopyFuture> futures;
    futures.push_back(
        raiden::PjRtCopyFuture(std::vector<raiden::BufferHolder>{}));
    return futures;
  }

  bool d2h_called_ = false;
  bool dispatch_d2h_chunks_called_ = false;
  std::vector<int64_t> last_src_offsets_;
  std::vector<int64_t> last_dst_offsets_;
  std::vector<int64_t> last_copy_sizes_;

  std::vector<std::vector<int64_t>> dispatched_src_offsets_;
  std::vector<std::vector<int64_t>> dispatched_dst_offsets_;
  std::vector<std::vector<int64_t>> dispatched_copy_sizes_;
};

class TestH2dKVCacheManager : public TestKVCacheManager {
 public:
  TestH2dKVCacheManager(size_t num_layers, size_t num_shards,
                        size_t slice_byte_size, int host_blocks = 0)
      : TestKVCacheManager(num_layers, num_shards, slice_byte_size,
                           host_blocks) {}

  absl::StatusOr<raiden::PjRtCopyFuture> H2dSyncDispatch(
      const std::vector<int64_t>& src_offsets_major_dim = {},
      const std::vector<int64_t>& dst_offsets_major_dim = {},
      const std::vector<int64_t>& copy_sizes_major_dim = {},
      std::optional<int64_t> slot_idx = std::nullopt,
      std::optional<size_t> layer_idx = std::nullopt,
      std::optional<size_t> host_layer_idx = std::nullopt,
      std::optional<size_t> shard_idx = std::nullopt) override {
    h2d_called_ = true;
    last_h2d_src_offsets_ = src_offsets_major_dim;
    last_h2d_dst_offsets_ = dst_offsets_major_dim;
    last_h2d_copy_sizes_ = copy_sizes_major_dim;
    return raiden::PjRtCopyFuture(std::vector<raiden::BufferHolder>{});
  }

  bool h2d_called_ = false;
  std::vector<int64_t> last_h2d_src_offsets_;
  std::vector<int64_t> last_h2d_dst_offsets_;
  std::vector<int64_t> last_h2d_copy_sizes_;
};

TEST(KVCacheManagerTest, D2hWriteFailsWithCpuOnlyManager) {
  KVCacheManagerBase manager(/*num_layers=*/1, /*num_shards=*/1,
                             /*slice_byte_size=*/128);
  auto res = manager.D2hWrite("127.0.0.1:8080", /*src_device=*/{0},
                              /*src_host=*/{0}, /*dst_host=*/{0}, {1});
  EXPECT_FALSE(res.ok());
  EXPECT_EQ(res.status().code(), absl::StatusCode::kFailedPrecondition);
  EXPECT_THAT(res.status().message(),
              testing::HasSubstr("requires a device-backed"));
}

TEST(KVCacheManagerTest, D2hWriteFailsWithInvalidHostBlockId) {
  TestD2hKVCacheManager manager(/*num_layers=*/1, /*num_shards=*/1,
                                /*slice_byte_size=*/128, /*host_blocks=*/2);
  auto res = manager.D2hWrite("127.0.0.1:8080", /*src_device=*/{0},
                              /*src_host=*/{-1}, /*dst_host=*/{0}, {1});
  EXPECT_FALSE(res.ok());
  EXPECT_EQ(res.status().code(), absl::StatusCode::kInvalidArgument);
  EXPECT_THAT(res.status().message(),
              testing::HasSubstr("Invalid host block ID"));
}

TEST(KVCacheManagerTest, D2hWriteSuccessWithMockD2h) {
  TestD2hKVCacheManager sender(/*num_layers=*/1, /*num_shards=*/1,
                               /*slice_byte_size=*/128, /*host_blocks=*/2);
  TestKVCacheManager receiver(/*num_layers=*/1, /*num_shards=*/1,
                              /*slice_byte_size=*/128, /*host_blocks=*/2);

  const std::optional<int> receiver_port = receiver.local_port();
  ASSERT_TRUE(receiver_port.has_value());
  std::string receiver_peer =
      absl::StrCat(receiver.local_ip(), ":", *receiver_port);

  std::vector<int64_t> src_device_offsets = {0};
  std::vector<int64_t> src_host_offsets = {0};  // local staging (bridge)
  std::vector<int64_t> dst_host_offsets = {1};  // remote destination
  std::vector<int64_t> copy_sizes = {1};

  ABSL_ASSERT_OK(sender.D2hWrite(receiver_peer, src_device_offsets,
                                 src_host_offsets, dst_host_offsets,
                                 copy_sizes));
  EXPECT_TRUE(sender.d2h_called_);
  EXPECT_EQ(sender.last_src_offsets_, src_device_offsets);
  // The D2H stage lands in the EXPLICIT local staging blocks, not in a local
  // alias of the remote destination id.
  EXPECT_EQ(sender.last_dst_offsets_, src_host_offsets);
  EXPECT_EQ(sender.last_copy_sizes_, copy_sizes);
}

TEST(KVCacheManagerTest, D2hWritePipelinedSuccess) {
  TestD2hKVCacheManager sender(/*num_layers=*/1, /*num_shards=*/1,
                               /*slice_byte_size=*/128, /*host_blocks=*/2);
  TestKVCacheManager receiver(/*num_layers=*/1, /*num_shards=*/1,
                              /*slice_byte_size=*/128, /*host_blocks=*/2);

  const std::optional<int> receiver_port = receiver.local_port();
  ASSERT_TRUE(receiver_port.has_value());
  std::string receiver_peer =
      absl::StrCat(receiver.local_ip(), ":", *receiver_port);

  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> sender_buffer,
                       sender.GetHostBuffer(/*layer_idx=*/0, /*shard_idx=*/0));
  TF_ASSERT_OK_AND_ASSIGN(
      absl::Span<uint8_t> receiver_buffer,
      receiver.GetHostBuffer(/*layer_idx=*/0, /*shard_idx=*/0));
  uint8_t* sender_buf = sender_buffer.data();
  uint8_t* receiver_buf = receiver_buffer.data();

  std::memset(sender_buf, 0xAB, 128);
  std::memset(sender_buf + 128, 0xCD, 128);
  std::memset(receiver_buf, 0, 256);

  std::vector<int64_t> src_device_offsets = {0, 1};
  std::vector<int64_t> src_host_offsets = {0, 1};  // local staging (bridge)
  std::vector<int64_t> dst_host_offsets = {0, 1};  // remote destination
  std::vector<int64_t> copy_sizes = {1, 1};

  TF_ASSERT_OK_AND_ASSIGN(
      auto res,
      sender.D2hWrite(receiver_peer, src_device_offsets, src_host_offsets,
                      dst_host_offsets, copy_sizes));
  ABSL_EXPECT_OK(res.Await());

  EXPECT_TRUE(sender.dispatch_d2h_chunks_called_);
  EXPECT_EQ(sender.dispatched_src_offsets_.size(), 2);
  EXPECT_EQ(sender.dispatched_src_offsets_[0], std::vector<int64_t>{0});
  EXPECT_EQ(sender.dispatched_src_offsets_[1], std::vector<int64_t>{1});

  EXPECT_TRUE(std::all_of(receiver_buf, receiver_buf + 128,
                          [](uint8_t v) { return v == 0xAB; }));
  EXPECT_TRUE(std::all_of(receiver_buf + 128, receiver_buf + 256,
                          [](uint8_t v) { return v == 0xCD; }));
}

TEST(KVCacheManagerTest, H2dReadSuccess) {
  TestKVCacheManager sender(/*num_layers=*/1, /*num_shards=*/1,
                            /*slice_byte_size=*/128, /*host_blocks=*/2);
  TestKVCacheManager receiver(/*num_layers=*/1, /*num_shards=*/1,
                              /*slice_byte_size=*/128, /*host_blocks=*/2);

  const std::optional<int> sender_port = sender.local_port();
  ASSERT_TRUE(sender_port.has_value());
  std::string sender_peer = absl::StrCat(sender.local_ip(), ":", *sender_port);

  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> sender_buffer,
                       sender.GetHostBuffer(/*layer_idx=*/0, /*shard_idx=*/0));
  uint8_t* sender_buf = sender_buffer.data();
  std::memset(sender_buf, 0xEF, 128);

  TF_ASSERT_OK_AND_ASSIGN(
      absl::Span<uint8_t> receiver_buffer,
      receiver.GetHostBuffer(/*layer_idx=*/0, /*shard_idx=*/0));
  uint8_t* receiver_buf = receiver_buffer.data();
  std::memset(receiver_buf, 0, 256);

  // Test empty src_offsets returns OK empty future
  TF_ASSERT_OK_AND_ASSIGN(auto empty_res,
                          receiver.H2dRead(sender_peer, {}, {}, {}, {}));
  ABSL_EXPECT_OK(empty_res.Await());

  // Test H2dRead reading sender block 0 via local staging block 0 into
  // receiver device block 0.
  TF_ASSERT_OK_AND_ASSIGN(
      auto res, receiver.H2dRead(sender_peer, /*src_host=*/{0},
                                 /*dst_host(staging)=*/{0}, /*dst_device=*/{0},
                                 /*copy_sizes=*/{1}));
  ABSL_EXPECT_OK(res.Await());

  EXPECT_TRUE(std::all_of(receiver_buf, receiver_buf + 128,
                          [](uint8_t v) { return v == 0xEF; }));
}

TEST(KVCacheManagerTest, H2dReadPipelinedSuccess) {
  TestKVCacheManager sender(/*num_layers=*/1, /*num_shards=*/1,
                            /*slice_byte_size=*/128, /*host_blocks=*/2);
  TestKVCacheManager receiver(/*num_layers=*/1, /*num_shards=*/1,
                              /*slice_byte_size=*/128, /*host_blocks=*/2);

  const std::optional<int> sender_port = sender.local_port();
  ASSERT_TRUE(sender_port.has_value());
  std::string sender_peer = absl::StrCat(sender.local_ip(), ":", *sender_port);

  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> sender_buffer,
                       sender.GetHostBuffer(/*layer_idx=*/0, /*shard_idx=*/0));
  TF_ASSERT_OK_AND_ASSIGN(
      absl::Span<uint8_t> receiver_buffer,
      receiver.GetHostBuffer(/*layer_idx=*/0, /*shard_idx=*/0));
  uint8_t* sender_buf = sender_buffer.data();
  uint8_t* receiver_buf = receiver_buffer.data();

  std::memset(sender_buf, 0x55, 128);
  std::memset(sender_buf + 128, 0x66, 128);
  std::memset(receiver_buf, 0, 256);

  std::vector<int64_t> src_host_offsets = {0, 1};
  std::vector<int64_t> dst_host_offsets = {0, 1};  // local staging (bridge)
  std::vector<int64_t> dst_device_offsets = {0, 1};
  std::vector<int64_t> copy_sizes = {1, 1};

  TF_ASSERT_OK_AND_ASSIGN(
      auto res,
      receiver.H2dRead(sender_peer, src_host_offsets, dst_host_offsets,
                       dst_device_offsets, copy_sizes));
  ABSL_EXPECT_OK(res.Await());

  EXPECT_TRUE(std::all_of(receiver_buf, receiver_buf + 128,
                          [](uint8_t v) { return v == 0x55; }));
  EXPECT_TRUE(std::all_of(receiver_buf + 128, receiver_buf + 256,
                          [](uint8_t v) { return v == 0x66; }));
}

TEST(KVCacheManagerTest, H2dReadCallsH2dForTpuHbmDestination) {
  TestKVCacheManager sender(/*num_layers=*/1, /*num_shards=*/1,
                            /*slice_byte_size=*/128, /*host_blocks=*/2);
  TestH2dKVCacheManager receiver(/*num_layers=*/1, /*num_shards=*/1,
                                 /*slice_byte_size=*/128, /*host_blocks=*/2);

  const std::optional<int> sender_port = sender.local_port();
  ASSERT_TRUE(sender_port.has_value());
  std::string sender_peer = absl::StrCat(sender.local_ip(), ":", *sender_port);

  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> sender_buffer,
                       sender.GetHostBuffer(/*layer_idx=*/0, /*shard_idx=*/0));
  uint8_t* sender_buf = sender_buffer.data();
  std::memset(sender_buf, 0x77, 128);

  TF_ASSERT_OK_AND_ASSIGN(
      auto res, receiver.H2dRead(sender_peer, /*src_host=*/{0},
                                 /*dst_host(staging)=*/{0}, /*dst_device=*/{1},
                                 /*copy_sizes=*/{1}));
  ABSL_EXPECT_OK(res.Await());

  // H2dRead MUST trigger Stage 2 H2d DMA from the explicit staging block {0}
  // into TPU HBM destination offset {1}.
  EXPECT_TRUE(receiver.h2d_called_);
  EXPECT_EQ(receiver.last_h2d_src_offsets_, std::vector<int64_t>{0});
  EXPECT_EQ(receiver.last_h2d_dst_offsets_, std::vector<int64_t>{1});
  EXPECT_EQ(receiver.last_h2d_copy_sizes_, std::vector<int64_t>{1});
}

TEST(KVCacheManagerTest, H2dWriteSuccess) {
  TestKVCacheManager sender(/*num_layers=*/1, /*num_shards=*/1,
                            /*slice_byte_size=*/128, /*host_blocks=*/2);
  TestKVCacheManager receiver(/*num_layers=*/1, /*num_shards=*/1,
                              /*slice_byte_size=*/128, /*host_blocks=*/2);

  const std::optional<int> receiver_port = receiver.local_port();
  ASSERT_TRUE(receiver_port.has_value());
  std::string receiver_peer =
      absl::StrCat(receiver.local_ip(), ":", *receiver_port);

  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> sender_buffer,
                       sender.GetHostBuffer(/*layer_idx=*/0, /*shard_idx=*/0));
  TF_ASSERT_OK_AND_ASSIGN(
      absl::Span<uint8_t> receiver_buffer,
      receiver.GetHostBuffer(/*layer_idx=*/0, /*shard_idx=*/0));
  uint8_t* sender_buf = sender_buffer.data();
  uint8_t* receiver_buf = receiver_buffer.data();

  std::memset(sender_buf, 0xCD, 128);
  std::memset(receiver_buf, 0, 256);

  std::vector<int64_t> src_host_offsets = {0};
  std::vector<int64_t> dst_host_offsets = {1};  // remote staging (bridge)
  std::vector<int64_t> dst_device_offsets = {0};
  std::vector<int64_t> copy_sizes = {1};

  TF_ASSERT_OK_AND_ASSIGN(
      auto res,
      sender.H2dWrite(receiver_peer, src_host_offsets, dst_host_offsets,
                      dst_device_offsets, copy_sizes));
  ABSL_EXPECT_OK(res.Await());

  EXPECT_TRUE(std::all_of(receiver_buf, receiver_buf + 128,
                          [](uint8_t v) { return v == 0; }));
  EXPECT_TRUE(std::all_of(receiver_buf + 128, receiver_buf + 256,
                          [](uint8_t v) { return v == 0xCD; }));
}

TEST(KVCacheManagerTest, H2dWritePipelinedSuccess) {
  TestKVCacheManager sender(/*num_layers=*/1, /*num_shards=*/1,
                            /*slice_byte_size=*/128, /*host_blocks=*/2);
  TestKVCacheManager receiver(/*num_layers=*/1, /*num_shards=*/1,
                              /*slice_byte_size=*/128, /*host_blocks=*/2);

  const std::optional<int> receiver_port = receiver.local_port();
  ASSERT_TRUE(receiver_port.has_value());
  std::string receiver_peer =
      absl::StrCat(receiver.local_ip(), ":", *receiver_port);

  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> sender_buffer,
                       sender.GetHostBuffer(/*layer_idx=*/0, /*shard_idx=*/0));
  TF_ASSERT_OK_AND_ASSIGN(
      absl::Span<uint8_t> receiver_buffer,
      receiver.GetHostBuffer(/*layer_idx=*/0, /*shard_idx=*/0));
  uint8_t* sender_buf = sender_buffer.data();
  uint8_t* receiver_buf = receiver_buffer.data();

  std::memset(sender_buf, 0x33, 128);
  std::memset(sender_buf + 128, 0x44, 128);
  std::memset(receiver_buf, 0, 256);

  std::vector<int64_t> src_host_offsets = {0, 1};
  std::vector<int64_t> dst_host_offsets = {0, 1};  // remote staging (bridge)
  std::vector<int64_t> dst_device_offsets = {0, 1};
  std::vector<int64_t> copy_sizes = {1, 1};

  TF_ASSERT_OK_AND_ASSIGN(
      auto res,
      sender.H2dWrite(receiver_peer, src_host_offsets, dst_host_offsets,
                      dst_device_offsets, copy_sizes));
  ABSL_EXPECT_OK(res.Await());

  EXPECT_TRUE(std::all_of(receiver_buf, receiver_buf + 128,
                          [](uint8_t v) { return v == 0x33; }));
  EXPECT_TRUE(std::all_of(receiver_buf + 128, receiver_buf + 256,
                          [](uint8_t v) { return v == 0x44; }));
}

// Anti-clobber regression: the local staging block for H2dRead is the
// EXPLICIT dst_host block. A local block whose id happens to equal the remote
// src id must NOT be touched (the pre-fix code aliased the remote src id as
// the local staging id and destroyed that block's contents).
TEST(KVCacheManagerTest, H2dReadExplicitStagingDoesNotClobberAliasedBlock) {
  TestKVCacheManager sender(/*num_layers=*/1, /*num_shards=*/1,
                            /*slice_byte_size=*/128, /*host_blocks=*/2);
  TestKVCacheManager receiver(/*num_layers=*/1, /*num_shards=*/1,
                              /*slice_byte_size=*/128, /*host_blocks=*/2);

  const std::optional<int> sender_port = sender.local_port();
  ASSERT_TRUE(sender_port.has_value());
  std::string sender_peer = absl::StrCat(sender.local_ip(), ":", *sender_port);

  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> sender_buffer,
                       sender.GetHostBuffer(/*layer_idx=*/0, /*shard_idx=*/0));
  TF_ASSERT_OK_AND_ASSIGN(
      absl::Span<uint8_t> receiver_buffer,
      receiver.GetHostBuffer(/*layer_idx=*/0, /*shard_idx=*/0));
  uint8_t* sender_buf = sender_buffer.data();
  uint8_t* receiver_buf = receiver_buffer.data();

  std::memset(sender_buf, 0xEF, 128);
  // Sentinel in receiver's local block 0 -- same id as the REMOTE src block.
  // The pre-fix code staged into local block 0 and destroyed this.
  std::memset(receiver_buf, 0x99, 128);
  std::memset(receiver_buf + 128, 0, 128);

  TF_ASSERT_OK_AND_ASSIGN(
      auto res, receiver.H2dRead(sender_peer, /*src_host=*/{0},
                                 /*dst_host(staging)=*/{1}, /*dst_device=*/{0},
                                 /*copy_sizes=*/{1}));
  ABSL_EXPECT_OK(res.Await());

  // Data staged into the explicit staging block 1.
  EXPECT_TRUE(std::all_of(receiver_buf + 128, receiver_buf + 256,
                          [](uint8_t v) { return v == 0xEF; }));
  // The would-be-aliased local block 0 is untouched.
  EXPECT_TRUE(std::all_of(receiver_buf, receiver_buf + 128,
                          [](uint8_t v) { return v == 0x99; }));
}

// Anti-clobber regression: D2hWrite stages through the EXPLICIT src_host
// block and pushes THAT block to the peer. A local block whose id happens to
// equal the remote dst id must NOT be used (the pre-fix code staged into and
// pushed from the local alias of the remote dst id).
TEST(KVCacheManagerTest, D2hWriteExplicitStagingIsPushedNotAliasedBlock) {
  TestD2hKVCacheManager sender(/*num_layers=*/1, /*num_shards=*/1,
                               /*slice_byte_size=*/128, /*host_blocks=*/2);
  TestKVCacheManager receiver(/*num_layers=*/1, /*num_shards=*/1,
                              /*slice_byte_size=*/128, /*host_blocks=*/2);

  const std::optional<int> receiver_port = receiver.local_port();
  ASSERT_TRUE(receiver_port.has_value());
  std::string receiver_peer =
      absl::StrCat(receiver.local_ip(), ":", *receiver_port);

  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> sender_buffer,
                       sender.GetHostBuffer(/*layer_idx=*/0, /*shard_idx=*/0));
  TF_ASSERT_OK_AND_ASSIGN(
      absl::Span<uint8_t> receiver_buffer,
      receiver.GetHostBuffer(/*layer_idx=*/0, /*shard_idx=*/0));
  uint8_t* sender_buf = sender_buffer.data();
  uint8_t* receiver_buf = receiver_buffer.data();

  // Staging block 0 holds the payload (the mocked D2h stage is a no-op, so
  // the pre-seeded content is what gets pushed). Local block 1 -- same id as
  // the REMOTE dst block -- holds a sentinel the pre-fix code would have
  // staged into and pushed.
  std::memset(sender_buf, 0xAB, 128);
  std::memset(sender_buf + 128, 0x99, 128);
  std::memset(receiver_buf, 0, 256);

  TF_ASSERT_OK_AND_ASSIGN(
      auto res, sender.D2hWrite(receiver_peer, /*src_device=*/{0},
                                /*src_host(staging)=*/{0}, /*dst_host=*/{1},
                                /*copy_sizes=*/{1}));
  ABSL_EXPECT_OK(res.Await());

  // The peer received the STAGING block's payload, not the sentinel from the
  // sender's local block 1 (the would-be alias of the remote dst id).
  EXPECT_TRUE(std::all_of(receiver_buf + 128, receiver_buf + 256,
                          [](uint8_t v) { return v == 0xAB; }));
  // The sender's local block 1 is untouched.
  EXPECT_TRUE(std::all_of(sender_buf + 128, sender_buf + 256,
                          [](uint8_t v) { return v == 0x99; }));
}

// The 2-stage remote APIs require the explicit staging list (same length as
// the other offset lists) -- no silent alias fallback.
TEST(KVCacheManagerTest, RemoteTwoStageApisRequireExplicitStaging) {
  TestKVCacheManager manager(/*num_layers=*/1, /*num_shards=*/1,
                             /*slice_byte_size=*/128, /*host_blocks=*/2);

  auto h2d_read = manager.H2dRead("localhost:1", /*src_host=*/{0},
                                  /*dst_host(staging)=*/{}, /*dst_device=*/{0},
                                  /*copy_sizes=*/{1});
  EXPECT_EQ(h2d_read.status().code(), absl::StatusCode::kInvalidArgument);
  EXPECT_THAT(h2d_read.status().message(), testing::HasSubstr("same length"));

  auto d2h_write = manager.D2hWrite("localhost:1", /*src_device=*/{0},
                                    /*src_host(staging)=*/{}, /*dst_host=*/{0},
                                    /*copy_sizes=*/{1});
  EXPECT_EQ(d2h_write.status().code(), absl::StatusCode::kInvalidArgument);
  EXPECT_THAT(d2h_write.status().message(), testing::HasSubstr("same length"));

  auto h2d_write =
      manager.H2dWrite("localhost:1", /*src_host=*/{0},
                       /*dst_host(staging)=*/{}, /*dst_device=*/{0},
                       /*copy_sizes=*/{1});
  EXPECT_EQ(h2d_write.status().code(), absl::StatusCode::kInvalidArgument);
  EXPECT_THAT(h2d_write.status().message(), testing::HasSubstr("same length"));
}

class TestBackgroundKVCacheManager : public TestKVCacheManager {
 public:
  TestBackgroundKVCacheManager(size_t num_layers, size_t num_shards,
                               size_t slice_byte_size, int host_blocks = 0)
      : TestKVCacheManager(num_layers, num_shards, slice_byte_size,
                           host_blocks) {}

  absl::StatusOr<raiden::PjRtCopyFuture> H2dSyncDispatch(
      const std::vector<int64_t>& src_offsets_major_dim,
      const std::vector<int64_t>& dst_offsets_major_dim,
      const std::vector<int64_t>& copy_sizes_major_dim,
      std::optional<int64_t> slot_idx, std::optional<size_t> layer_idx,
      std::optional<size_t> host_layer_idx,
      std::optional<size_t> shard_idx) override {
    absl::MutexLock lock(mu_);
    execution_order_.push_back("H2dSyncDispatch");
    h2d_count_++;
    return raiden::PjRtCopyFuture(std::vector<raiden::BufferHolder>{});
  }

  absl::StatusOr<raiden::PjRtCopyFuture> D2hSyncDispatch(
      const std::vector<int64_t>& src_offsets_major_dim,
      const std::vector<int64_t>& dst_offsets_major_dim,
      const std::vector<int64_t>& copy_sizes_major_dim,
      std::optional<int64_t> slot_idx, std::optional<size_t> layer_idx,
      std::optional<size_t> host_layer_idx,
      std::optional<size_t> shard_idx) override {
    absl::MutexLock lock(mu_);
    execution_order_.push_back("D2hSyncDispatch");
    d2h_count_++;
    return raiden::PjRtCopyFuture(std::vector<raiden::BufferHolder>{});
  }

  absl::Mutex mu_;
  std::vector<std::string> execution_order_ ABSL_GUARDED_BY(mu_);
  int h2d_count_ ABSL_GUARDED_BY(mu_) = 0;
  int d2h_count_ ABSL_GUARDED_BY(mu_) = 0;
};

TEST(KVCacheManagerTest, BackgroundWorkerThreadExecutesInFifoOrder) {
  setenv("RAIDEN_ENABLE_ASYNC_DISPATCH", "1", 1);
  TestBackgroundKVCacheManager manager(/*num_layers=*/1, /*num_shards=*/1,
                                       /*slice_byte_size=*/128,
                                       /*host_blocks=*/2);
  // Queue H2D, D2H, H2D sequentially
  TF_ASSERT_OK_AND_ASSIGN(auto f1, manager.H2d({0}, {0}, {1}));
  TF_ASSERT_OK_AND_ASSIGN(auto f2, manager.D2h({0}, {0}, {1}));
  TF_ASSERT_OK_AND_ASSIGN(auto f3, manager.H2d({0}, {0}, {1}));

  // Await all futures
  ABSL_EXPECT_OK(f1.Await());
  ABSL_EXPECT_OK(f2.Await());
  ABSL_EXPECT_OK(f3.Await());

  absl::MutexLock lock(manager.mu_);
  EXPECT_EQ(manager.h2d_count_, 2);
  EXPECT_EQ(manager.d2h_count_, 1);
  ASSERT_EQ(manager.execution_order_.size(), 3);
  EXPECT_EQ(manager.execution_order_[0], "H2dSyncDispatch");
  EXPECT_EQ(manager.execution_order_[1], "D2hSyncDispatch");
  EXPECT_EQ(manager.execution_order_[2], "H2dSyncDispatch");
  unsetenv("RAIDEN_ENABLE_ASYNC_DISPATCH");
}

TEST(KVCacheManagerTest, BackgroundWorkerThreadDisabledByDefault) {
  unsetenv("RAIDEN_ENABLE_ASYNC_DISPATCH");
  TestBackgroundKVCacheManager manager(/*num_layers=*/1, /*num_shards=*/1,
                                       /*slice_byte_size=*/128,
                                       /*host_blocks=*/2);
  ABSL_ASSERT_OK(manager.H2d({0}, {0}, {1}));
  absl::MutexLock lock(manager.mu_);
  EXPECT_EQ(manager.h2d_count_, 1);
}

struct ScopedUnsetLocalRank {
  std::optional<std::string> saved_rank;
  ScopedUnsetLocalRank() {
    if (const char* prev_rank = std::getenv(telemetry::kLocalRankEnvVar)) {
      saved_rank = prev_rank;
    }
    unsetenv(telemetry::kLocalRankEnvVar);
  }
  ~ScopedUnsetLocalRank() {
    if (saved_rank.has_value()) {
      setenv(telemetry::kLocalRankEnvVar, saved_rank->c_str(), 1);
    } else {
      unsetenv(telemetry::kLocalRankEnvVar);
    }
  }
};

TEST(KVCacheManagerTest, TelemetryMetricsObservedWhenEnabled) {
  ScopedUnsetLocalRank unset_local_rank;

  auto mock_backend = std::make_unique<telemetry::MockMetricsBackend>();
  auto* raw_backend = mock_backend.get();

  TestKVCacheManager manager(/*num_layers=*/2, /*num_shards=*/2,
                             /*slice_byte_size=*/128, /*host_blocks=*/4);
  const std::string expected_ip = manager.local_ip();
  const telemetry::MetricLabel shard0_labels[] = {
      {telemetry::metric_labels::kHostIp, expected_ip},
      {telemetry::metric_labels::kLocalRank, "0"}};
  const telemetry::MetricLabel shard1_labels[] = {
      {telemetry::metric_labels::kHostIp, expected_ip},
      {telemetry::metric_labels::kLocalRank, "1"}};

  EXPECT_CALL(*raw_backend,
              ObserveHistogram(telemetry::metric_names::kH2dTransferTimeMs,
                               testing::IsEmpty(), testing::Ge(0.0)))
      .Times(2);
  EXPECT_CALL(*raw_backend,
              ObserveHistogram(telemetry::metric_names::kH2dDmaTimeMs,
                               testing::ElementsAreArray(shard0_labels),
                               testing::Ge(0.0)))
      .Times(2);
  EXPECT_CALL(*raw_backend,
              ObserveHistogram(telemetry::metric_names::kH2dDmaTimeMs,
                               testing::ElementsAreArray(shard1_labels),
                               testing::Ge(0.0)))
      .Times(2);
  EXPECT_CALL(*raw_backend,
              IncrementCounter(telemetry::metric_names::kH2dBytesTotal,
                               testing::ElementsAreArray(shard0_labels), 256))
      .Times(1);
  EXPECT_CALL(*raw_backend,
              IncrementCounter(telemetry::metric_names::kH2dBytesTotal,
                               testing::ElementsAreArray(shard1_labels), 256))
      .Times(1);
  // Multi-block partial transfer (sizes = {2, 1} -> 3 blocks * 2 layers * 128 B
  // = 768 B per shard).
  EXPECT_CALL(*raw_backend,
              IncrementCounter(telemetry::metric_names::kH2dBytesTotal,
                               testing::ElementsAreArray(shard0_labels), 768))
      .Times(1);
  EXPECT_CALL(*raw_backend,
              IncrementCounter(telemetry::metric_names::kH2dBytesTotal,
                               testing::ElementsAreArray(shard1_labels), 768))
      .Times(1);

  EXPECT_CALL(*raw_backend,
              ObserveHistogram(telemetry::metric_names::kD2hTransferTimeMs,
                               testing::IsEmpty(), testing::Ge(0.0)))
      .Times(1);
  EXPECT_CALL(*raw_backend,
              ObserveHistogram(telemetry::metric_names::kD2hDmaTimeMs,
                               testing::ElementsAreArray(shard0_labels),
                               testing::Ge(0.0)))
      .Times(1);
  EXPECT_CALL(*raw_backend,
              ObserveHistogram(telemetry::metric_names::kD2hDmaTimeMs,
                               testing::ElementsAreArray(shard1_labels),
                               testing::Ge(0.0)))
      .Times(1);
  EXPECT_CALL(*raw_backend,
              IncrementCounter(telemetry::metric_names::kD2hBytesTotal,
                               testing::ElementsAreArray(shard0_labels), 256))
      .Times(1);
  EXPECT_CALL(*raw_backend,
              IncrementCounter(telemetry::metric_names::kD2hBytesTotal,
                               testing::ElementsAreArray(shard1_labels), 256))
      .Times(1);

  telemetry::ScopedMetricsBackendReset scoped_reset(std::move(mock_backend));

  std::vector<int64_t> offsets = {0};
  std::vector<int64_t> sizes = {1};

  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture h2d_res,
                          manager.H2d(offsets, offsets, sizes));
  ABSL_EXPECT_OK(h2d_res.Await());

  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture h2d_multi_res,
                          manager.H2d({0, 2}, {0, 2}, {2, 1}));
  ABSL_EXPECT_OK(h2d_multi_res.Await());

  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture d2h_res,
                          manager.D2h(offsets, offsets, sizes));
  ABSL_EXPECT_OK(d2h_res.Await());
}

TEST(KVCacheManagerTest, SingleShardTransferEmitsTelemetryOnlyForActiveShard) {
  ScopedUnsetLocalRank unset_local_rank;

  auto mock_backend = std::make_unique<telemetry::MockMetricsBackend>();
  auto* raw_backend = mock_backend.get();

  TestKVCacheManager manager(/*num_layers=*/2, /*num_shards=*/2,
                             /*slice_byte_size=*/128, /*host_blocks=*/2);
  ABSL_ASSERT_OK(manager.ConfigureHostStagingSlots(/*num_slots=*/2,
                                                   /*max_major_per_slot=*/1));
  const std::string expected_ip = manager.local_ip();
  const telemetry::MetricLabel shard0_labels[] = {
      {telemetry::metric_labels::kHostIp, expected_ip},
      {telemetry::metric_labels::kLocalRank, "0"}};
  const telemetry::MetricLabel shard1_labels[] = {
      {telemetry::metric_labels::kHostIp, expected_ip},
      {telemetry::metric_labels::kLocalRank, "1"}};

  EXPECT_CALL(*raw_backend,
              ObserveHistogram(telemetry::metric_names::kH2dTransferTimeMs,
                               testing::IsEmpty(), testing::Ge(0.0)))
      .Times(1);
  EXPECT_CALL(*raw_backend,
              ObserveHistogram(telemetry::metric_names::kH2dDmaTimeMs,
                               testing::ElementsAreArray(shard1_labels),
                               testing::Ge(0.0)))
      .Times(1);
  EXPECT_CALL(*raw_backend,
              IncrementCounter(telemetry::metric_names::kH2dBytesTotal,
                               testing::ElementsAreArray(shard1_labels), 256))
      .Times(1);
  EXPECT_CALL(*raw_backend,
              ObserveHistogram(telemetry::metric_names::kD2hTransferTimeMs,
                               testing::IsEmpty(), testing::Ge(0.0)))
      .Times(1);
  EXPECT_CALL(*raw_backend,
              ObserveHistogram(telemetry::metric_names::kD2hDmaTimeMs,
                               testing::ElementsAreArray(shard1_labels),
                               testing::Ge(0.0)))
      .Times(1);
  EXPECT_CALL(*raw_backend,
              IncrementCounter(telemetry::metric_names::kD2hBytesTotal,
                               testing::ElementsAreArray(shard1_labels), 128))
      .Times(1);

  EXPECT_CALL(
      *raw_backend,
      ObserveHistogram(telemetry::metric_names::kH2dDmaTimeMs,
                       testing::ElementsAreArray(shard0_labels), testing::_))
      .Times(0);
  EXPECT_CALL(
      *raw_backend,
      IncrementCounter(telemetry::metric_names::kH2dBytesTotal,
                       testing::ElementsAreArray(shard0_labels), testing::_))
      .Times(0);
  EXPECT_CALL(
      *raw_backend,
      ObserveHistogram(telemetry::metric_names::kD2hDmaTimeMs,
                       testing::ElementsAreArray(shard0_labels), testing::_))
      .Times(0);
  EXPECT_CALL(
      *raw_backend,
      IncrementCounter(telemetry::metric_names::kD2hBytesTotal,
                       testing::ElementsAreArray(shard0_labels), testing::_))
      .Times(0);

  telemetry::ScopedMetricsBackendReset scoped_reset(std::move(mock_backend));

  TF_ASSERT_OK_AND_ASSIGN(
      raiden::PjRtCopyFuture h2d_res,
      manager.H2d({0}, {0}, {1}, /*slot_idx=*/0, /*layer_idx=*/std::nullopt,
                  /*shard_idx=*/1));
  ABSL_EXPECT_OK(h2d_res.Await());

  TF_ASSERT_OK_AND_ASSIGN(
      raiden::PjRtCopyFuture d2h_res,
      manager.D2h({0}, {0}, {1}, /*slot_idx=*/0, /*layer_idx=*/0,
                  /*shard_idx=*/1));
  ABSL_EXPECT_OK(d2h_res.Await());
}

TEST(KVCacheManagerTest, SingleShardUsesLocalRankEnvWhileMultiShardIgnoresIt) {
  ScopedUnsetLocalRank restore_local_rank;
  setenv(telemetry::kLocalRankEnvVar, "3", 1);

  auto mock_backend = std::make_unique<telemetry::MockMetricsBackend>();
  auto* raw_backend = mock_backend.get();

  TestKVCacheManager single_shard_mgr(/*num_layers=*/1, /*num_shards=*/1,
                                      /*slice_byte_size=*/128,
                                      /*host_blocks=*/2);
  TestKVCacheManager multi_shard_mgr(/*num_layers=*/1, /*num_shards=*/2,
                                     /*slice_byte_size=*/128,
                                     /*host_blocks=*/2);
  const std::string single_ip = single_shard_mgr.local_ip();
  const std::string multi_ip = multi_shard_mgr.local_ip();
  const telemetry::MetricLabel single_shard_labels[] = {
      {telemetry::metric_labels::kHostIp, single_ip},
      {telemetry::metric_labels::kLocalRank, "3"}};
  const telemetry::MetricLabel multi_shard0_labels[] = {
      {telemetry::metric_labels::kHostIp, multi_ip},
      {telemetry::metric_labels::kLocalRank, "0"}};
  const telemetry::MetricLabel multi_shard1_labels[] = {
      {telemetry::metric_labels::kHostIp, multi_ip},
      {telemetry::metric_labels::kLocalRank, "1"}};

  EXPECT_CALL(*raw_backend,
              ObserveHistogram(telemetry::metric_names::kH2dTransferTimeMs,
                               testing::IsEmpty(), testing::Ge(0.0)))
      .Times(2);
  EXPECT_CALL(*raw_backend,
              ObserveHistogram(telemetry::metric_names::kH2dDmaTimeMs,
                               testing::ElementsAreArray(single_shard_labels),
                               testing::Ge(0.0)))
      .Times(1);
  EXPECT_CALL(*raw_backend,
              ObserveHistogram(telemetry::metric_names::kH2dDmaTimeMs,
                               testing::ElementsAreArray(multi_shard0_labels),
                               testing::Ge(0.0)))
      .Times(1);
  EXPECT_CALL(*raw_backend,
              ObserveHistogram(telemetry::metric_names::kH2dDmaTimeMs,
                               testing::ElementsAreArray(multi_shard1_labels),
                               testing::Ge(0.0)))
      .Times(1);
  EXPECT_CALL(
      *raw_backend,
      IncrementCounter(telemetry::metric_names::kH2dBytesTotal,
                       testing::ElementsAreArray(single_shard_labels), 128))
      .Times(1);
  EXPECT_CALL(
      *raw_backend,
      IncrementCounter(telemetry::metric_names::kH2dBytesTotal,
                       testing::ElementsAreArray(multi_shard0_labels), 128))
      .Times(1);
  EXPECT_CALL(
      *raw_backend,
      IncrementCounter(telemetry::metric_names::kH2dBytesTotal,
                       testing::ElementsAreArray(multi_shard1_labels), 128))
      .Times(1);

  telemetry::ScopedMetricsBackendReset scoped_reset(std::move(mock_backend));

  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture single_res,
                          single_shard_mgr.H2d({0}, {0}, {1}));
  ABSL_EXPECT_OK(single_res.Await());

  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture multi_res,
                          multi_shard_mgr.H2d({0}, {0}, {1}));
  ABSL_EXPECT_OK(multi_res.Await());
}

TEST(KVCacheManagerTest, TelemetryMetricsSkippedWhenDisabled) {
  telemetry::ScopedMetricsBackendReset scoped_reset;
  telemetry::RaidenMetricStore::GetGlobalMetricStore().SetBackends({});
  EXPECT_FALSE(
      telemetry::RaidenMetricStore::GetGlobalMetricStore().HasBackends());

  TestKVCacheManager manager(/*num_layers=*/1, /*num_shards=*/1,
                             /*slice_byte_size=*/128, /*host_blocks=*/2);
  std::vector<int64_t> offsets = {0};
  std::vector<int64_t> sizes = {1};

  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture h2d_res,
                          manager.H2d(offsets, offsets, sizes));
  ABSL_EXPECT_OK(h2d_res.Await());

  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture d2h_res,
                          manager.D2h(offsets, offsets, sizes));
  ABSL_EXPECT_OK(d2h_res.Await());
}

TEST(KVCacheManagerTest, D2hWritePipelinedTelemetryBatchObservation) {
  ScopedUnsetLocalRank unset_local_rank;

  TestD2hKVCacheManager sender(/*num_layers=*/1, /*num_shards=*/1,
                               /*slice_byte_size=*/128, /*host_blocks=*/2);
  TestKVCacheManager receiver(/*num_layers=*/1, /*num_shards=*/1,
                              /*slice_byte_size=*/128, /*host_blocks=*/2);
  const std::string expected_ip = sender.local_ip();
  const telemetry::MetricLabel sender_labels[] = {
      {telemetry::metric_labels::kHostIp, expected_ip},
      {telemetry::metric_labels::kLocalRank, "0"}};

  auto mock_backend = std::make_unique<telemetry::MockMetricsBackend>();
  auto* raw_backend = mock_backend.get();

  EXPECT_CALL(
      *raw_backend,
      IncrementCounter(testing::Ne(telemetry::metric_names::kD2hBytesTotal),
                       testing::_, testing::_))
      .Times(testing::AnyNumber());
  EXPECT_CALL(*raw_backend,
              ObserveHistogram(
                  testing::AllOf(
                      testing::Ne(telemetry::metric_names::kD2hTransferTimeMs),
                      testing::Ne(telemetry::metric_names::kD2hDmaTimeMs)),
                  testing::_, testing::_))
      .Times(2);

  // Exactly 1 observation for the entire batch of chunks, not 1 per chunk.
  EXPECT_CALL(*raw_backend,
              ObserveHistogram(telemetry::metric_names::kD2hTransferTimeMs,
                               testing::IsEmpty(), testing::Ge(0.0)))
      .Times(1);
  EXPECT_CALL(*raw_backend,
              ObserveHistogram(telemetry::metric_names::kD2hDmaTimeMs,
                               testing::ElementsAreArray(sender_labels),
                               testing::Ge(0.0)))
      .Times(1);
  EXPECT_CALL(*raw_backend,
              IncrementCounter(telemetry::metric_names::kD2hBytesTotal,
                               testing::ElementsAreArray(sender_labels), 256))
      .Times(1);

  telemetry::ScopedMetricsBackendReset scoped_reset(std::move(mock_backend));

  const std::optional<int> receiver_port = receiver.local_port();
  ASSERT_TRUE(receiver_port.has_value());
  std::string receiver_peer =
      absl::StrCat(receiver.local_ip(), ":", *receiver_port);

  std::vector<int64_t> src_device_offsets = {0, 1};
  std::vector<int64_t> src_host_offsets = {0, 1};
  std::vector<int64_t> dst_host_offsets = {0, 1};
  std::vector<int64_t> copy_sizes = {1, 1};

  TF_ASSERT_OK_AND_ASSIGN(
      raiden::PjRtCopyFuture res,
      sender.D2hWrite(receiver_peer, src_device_offsets, src_host_offsets,
                      dst_host_offsets, copy_sizes));
  ABSL_EXPECT_OK(res.Await());
}

TEST(KVCacheManagerTest, BufferAllocatedHostDramTelemetry) {
  auto mock_backend = std::make_unique<telemetry::MockMetricsBackend>();
  telemetry::MockMetricsBackend* raw_mock = mock_backend.get();
  telemetry::ScopedMetricsBackendReset scoped_reset(std::move(mock_backend));

  // Expect initial gauge sets in constructor:
  // num_layers = 2, num_shards = 2, slice_byte_size = 128, host_blocks = 4
  // total allocated host dram = 2 * 2 * (4 * 128) = 2048 bytes
  EXPECT_CALL(
      *raw_mock,
      SetGauge(testing::Eq(telemetry::metric_names::kBufferAllocatedBytes),
               testing::IsEmpty(), testing::DoubleEq(2048.0)))
      .Times(testing::AtLeast(1));
  EXPECT_CALL(
      *raw_mock,
      SetGauge(testing::Eq(telemetry::metric_names::kHostMemoryBreakdownBytes),
               testing::_, testing::Ge(0.0)))
      .Times(testing::AnyNumber());
  EXPECT_CALL(
      *raw_mock,
      SetGauge(testing::Eq(telemetry::metric_names::kHostNumaMemoryBytes),
               testing::_, testing::_))
      .Times(testing::AnyNumber());

  TestKVCacheManager manager(/*num_layers=*/2, /*num_shards=*/2,
                             /*slice_byte_size=*/128,
                             /*host_blocks=*/4);

  EXPECT_EQ(manager.GetAllocatedHostDramBytes(), 2048);
}

TEST(KVCacheManagerTest, BufferAllocatedHostDramMaintenance) {
  auto mock_backend = std::make_unique<telemetry::MockMetricsBackend>();
  telemetry::MockMetricsBackend* raw_mock = mock_backend.get();
  telemetry::ScopedMetricsBackendReset scoped_reset(std::move(mock_backend));

  EXPECT_CALL(
      *raw_mock,
      SetGauge(testing::Eq(telemetry::metric_names::kHostMemoryBreakdownBytes),
               testing::_, testing::Ge(0.0)))
      .Times(testing::AnyNumber());

  // Initial gauge set in constructor (2 * 2 * 4 * 128 = 2048 bytes).
  EXPECT_CALL(
      *raw_mock,
      SetGauge(testing::Eq(telemetry::metric_names::kBufferAllocatedBytes),
               testing::IsEmpty(), testing::DoubleEq(2048.0)))
      .Times(1);
  EXPECT_CALL(
      *raw_mock,
      SetGauge(testing::Eq(telemetry::metric_names::kHostNumaMemoryBytes),
               testing::_, testing::_))
      .Times(testing::AnyNumber());

  TestKVCacheManager manager(/*num_layers=*/2, /*num_shards=*/2,
                             /*slice_byte_size=*/128,
                             /*host_blocks=*/4);

  EXPECT_EQ(manager.GetAllocatedHostDramBytes(), 2048);

  // Calling RegisterPools grows layer 0 host mirror from 4*128 to 8*128 bytes
  // per shard (2 shards = +1024 bytes -> 3072 bytes total).
  EXPECT_CALL(
      *raw_mock,
      SetGauge(testing::Eq(telemetry::metric_names::kBufferAllocatedBytes),
               testing::IsEmpty(), testing::DoubleEq(3072.0)))
      .Times(1);
  manager.SetLayerPhysicalSizeForTest(/*layer_idx=*/0,
                                      /*physical_size=*/1024,
                                      /*major_dim_size=*/1);
  ABSL_ASSERT_OK(manager.RegisterPools(
      {DensePool("kind_a", /*storage_index=*/0, /*base_offset=*/0,
                 /*stride=*/128, /*num_blocks=*/8)}));
  EXPECT_EQ(manager.GetAllocatedHostDramBytes(), 3072);

  // Subsequent call to UpdateAllocatedOccupancyMetric maintains and reports
  // the running value (3072).
  EXPECT_CALL(
      *raw_mock,
      SetGauge(testing::Eq(telemetry::metric_names::kBufferAllocatedBytes),
               testing::IsEmpty(), testing::DoubleEq(3072.0)))
      .Times(1);
  manager.UpdateAllocatedOccupancyMetric();
}

auto HostMemoryComponentLabel(absl::string_view component) {
  return testing::ElementsAre(testing::FieldsAre(
      telemetry::metric_labels::kComponent, std::string(component)));
}

// Points `host_memory_breakdown_bytes` telemetry at `meminfo_path` instead of
// `/proc/meminfo`. Overriding the path is allowed only in tests.
class FakeMeminfoKVCacheManager : public TestKVCacheManager {
 public:
  FakeMeminfoKVCacheManager(size_t num_layers, size_t num_shards,
                            size_t slice_byte_size, int host_blocks,
                            std::string meminfo_path)
      : TestKVCacheManager(num_layers, num_shards, slice_byte_size,
                           host_blocks) {
    proc_meminfo_path_ = std::move(meminfo_path);
  }
};

// Writes `content` to a fresh file under the test temp directory and returns
// its path.
std::string WriteFakeMeminfo(absl::string_view name,
                             absl::string_view content) {
  const std::string path =
      absl::StrCat(testing::TempDir(), "/", name, "_", getpid());
  std::ofstream(path) << content;
  return path;
}

constexpr absl::string_view kFakeProcMeminfo = R"(MemTotal:       16384000 kB
MemFree:         4096000 kB
Buffers:          512000 kB
Cached:          2048000 kB
AnonPages:       3072000 kB
)";

TEST(KVCacheManagerTest, AllocatedOccupancyMetricEmitsHostMemoryBreakdown) {
  ScopedUnsetLocalRank unset_local_rank;
  FakeMeminfoKVCacheManager manager(
      /*num_layers=*/2, /*num_shards=*/2, /*slice_byte_size=*/128,
      /*host_blocks=*/4, WriteFakeMeminfo("meminfo_rank0", kFakeProcMeminfo));

  auto mock_backend = std::make_unique<telemetry::MockMetricsBackend>();
  telemetry::MockMetricsBackend* raw_mock = mock_backend.get();
  telemetry::ScopedMetricsBackendReset scoped_reset(std::move(mock_backend));

  EXPECT_CALL(
      *raw_mock,
      SetGauge(testing::Eq(telemetry::metric_names::kBufferAllocatedBytes),
               testing::IsEmpty(), testing::DoubleEq(2048.0)));
  EXPECT_CALL(*raw_mock,
              SetGauge(telemetry::metric_names::kHostMemoryBreakdownBytes,
                       HostMemoryComponentLabel(
                           telemetry::metric_labels::kComponentKvPool),
                       testing::DoubleEq(2048.0)));
  EXPECT_CALL(*raw_mock,
              SetGauge(telemetry::metric_names::kHostMemoryBreakdownBytes,
                       HostMemoryComponentLabel(
                           telemetry::metric_labels::kComponentProcessHeap),
                       testing::DoubleEq(3072000.0 * 1024 - 2048)));
  EXPECT_CALL(*raw_mock,
              SetGauge(telemetry::metric_names::kHostMemoryBreakdownBytes,
                       HostMemoryComponentLabel(
                           telemetry::metric_labels::kComponentPageCache),
                       testing::DoubleEq((512000.0 + 2048000.0) * 1024)));
  EXPECT_CALL(*raw_mock,
              SetGauge(telemetry::metric_names::kHostMemoryBreakdownBytes,
                       HostMemoryComponentLabel(
                           telemetry::metric_labels::kComponentFree),
                       testing::DoubleEq(4096000.0 * 1024)));
  EXPECT_CALL(
      *raw_mock,
      SetGauge(testing::Eq(telemetry::metric_names::kHostNumaMemoryBytes),
               testing::_, testing::_))
      .Times(testing::AnyNumber());

  manager.UpdateAllocatedOccupancyMetric();
}

TEST(KVCacheManagerTest, HostMemoryBreakdownMetricsSkippedWhenMeminfoMissing) {
  ScopedUnsetLocalRank unset_local_rank;
  FakeMeminfoKVCacheManager manager(
      /*num_layers=*/1, /*num_shards=*/1, /*slice_byte_size=*/128,
      /*host_blocks=*/4,
      absl::StrCat(testing::TempDir(), "/missing_meminfo_", getpid()));

  auto mock_backend = std::make_unique<telemetry::MockMetricsBackend>();
  telemetry::MockMetricsBackend* raw_mock = mock_backend.get();
  telemetry::ScopedMetricsBackendReset scoped_reset(std::move(mock_backend));

  EXPECT_CALL(
      *raw_mock,
      SetGauge(testing::Eq(telemetry::metric_names::kBufferAllocatedBytes),
               testing::IsEmpty(), testing::DoubleEq(512.0)));
  EXPECT_CALL(
      *raw_mock,
      SetGauge(testing::Eq(telemetry::metric_names::kHostMemoryBreakdownBytes),
               testing::_, testing::_))
      .Times(0);
  EXPECT_CALL(
      *raw_mock,
      SetGauge(testing::Eq(telemetry::metric_names::kHostNumaMemoryBytes),
               testing::_, testing::_))
      .Times(testing::AnyNumber());

  manager.UpdateAllocatedOccupancyMetric();
}

TEST(KVCacheManagerTest, HostMemoryBreakdownMetricsSkippedOnNonZeroLocalRank) {
  ScopedUnsetLocalRank restore_local_rank;
  setenv(telemetry::kLocalRankEnvVar, "1", 1);

  FakeMeminfoKVCacheManager worker1_mgr(
      /*num_layers=*/1, /*num_shards=*/1, /*slice_byte_size=*/128,
      /*host_blocks=*/4, WriteFakeMeminfo("meminfo_rank1", kFakeProcMeminfo));

  auto mock_backend = std::make_unique<telemetry::MockMetricsBackend>();
  telemetry::MockMetricsBackend* raw_mock = mock_backend.get();
  telemetry::ScopedMetricsBackendReset scoped_reset(std::move(mock_backend));

  EXPECT_CALL(
      *raw_mock,
      SetGauge(testing::Eq(telemetry::metric_names::kBufferAllocatedBytes),
               testing::IsEmpty(), testing::DoubleEq(512.0)));
  EXPECT_CALL(
      *raw_mock,
      SetGauge(testing::Eq(telemetry::metric_names::kHostMemoryBreakdownBytes),
               testing::_, testing::_))
      .Times(0);
  EXPECT_CALL(
      *raw_mock,
      SetGauge(testing::Eq(telemetry::metric_names::kHostNumaMemoryBytes),
               testing::_, testing::_))
      .Times(0);

  worker1_mgr.UpdateAllocatedOccupancyMetric();
}

// Builds a fake `/sys/devices/system/node` tree under a fresh temp directory
// and removes it on destruction.
class FakeSysfsNodeDir {
 public:
  explicit FakeSysfsNodeDir(absl::string_view name)
      : root_(absl::StrCat(testing::TempDir(), "/", name, "_", getpid())) {
    std::filesystem::remove_all(root_);
    std::filesystem::create_directories(root_);
  }
  ~FakeSysfsNodeDir() {
    std::error_code ec;
    std::filesystem::remove_all(root_, ec);
  }

  // Creates `<root>/<dirname>/` and, if `meminfo` is set, its `meminfo` file.
  void AddDir(absl::string_view dirname,
              std::optional<absl::string_view> meminfo = std::nullopt) {
    const std::filesystem::path dir = root_ / std::string(dirname);
    std::filesystem::create_directories(dir);
    if (meminfo.has_value()) {
      std::ofstream(dir / "meminfo") << *meminfo;
    }
  }

  std::string path() const { return root_.string(); }

 private:
  std::filesystem::path root_;
};

// Points `host_numa_memory_bytes` telemetry at `sysfs_node_dir` instead of
// `/sys/devices/system/node`. Overriding the directory is allowed only in
// tests.
class FakeSysfsKVCacheManager : public TestKVCacheManager {
 public:
  FakeSysfsKVCacheManager(size_t num_layers, size_t num_shards,
                          size_t slice_byte_size, int host_blocks,
                          std::string sysfs_node_dir)
      : TestKVCacheManager(num_layers, num_shards, slice_byte_size,
                           host_blocks) {
    sysfs_node_dir_ = std::move(sysfs_node_dir);
  }
};

auto NumaStateLabels(absl::string_view node, absl::string_view state) {
  return testing::ElementsAre(
      testing::FieldsAre(telemetry::metric_labels::kNumaNode,
                         std::string(node)),
      testing::FieldsAre(telemetry::metric_labels::kState, std::string(state)));
}

TEST(KVCacheManagerTest, AllocatedOccupancyMetricEmitsHostNumaMemoryPerNode) {
  ScopedUnsetLocalRank unset_local_rank;
  FakeSysfsNodeDir sysfs("numa_sysfs_rank0");
  sysfs.AddDir("node0",
               "Node 0 MemTotal: 1000 kB\n"
               "Node 0 MemFree:   400 kB\n"
               "Node 0 MemUsed:   600 kB\n");
  // MemUsed absent: used falls back to MemTotal - MemFree.
  sysfs.AddDir("node1",
               "Node 1 MemTotal: 2000 kB\n"
               "Node 1 MemFree:   500 kB\n");
  // Skipped: non-node directories, a leading-zero id, a node without
  // meminfo, and a node whose meminfo lacks MemFree.
  sysfs.AddDir("cpu0", "Node 9 MemTotal: 1 kB\nNode 9 MemFree: 1 kB\n");
  sysfs.AddDir("node01", "Node 1 MemTotal: 1 kB\nNode 1 MemFree: 1 kB\n");
  sysfs.AddDir("node2");
  sysfs.AddDir("node3", "Node 3 MemTotal: 1000 kB\n");
  FakeSysfsKVCacheManager manager(/*num_layers=*/1, /*num_shards=*/1,
                                  /*slice_byte_size=*/128, /*host_blocks=*/2,
                                  sysfs.path());

  auto mock_backend = std::make_unique<telemetry::MockMetricsBackend>();
  telemetry::MockMetricsBackend* raw_mock = mock_backend.get();
  telemetry::ScopedMetricsBackendReset scoped_reset(std::move(mock_backend));

  EXPECT_CALL(
      *raw_mock,
      SetGauge(testing::Ne(telemetry::metric_names::kHostNumaMemoryBytes),
               testing::_, testing::_))
      .Times(testing::AnyNumber());
  EXPECT_CALL(*raw_mock, SetGauge(telemetry::metric_names::kHostNumaMemoryBytes,
                                  testing::_, testing::_))
      .Times(0);
  for (const auto& [node, state, kib] :
       std::vector<std::tuple<std::string, absl::string_view, double>>{
           {"0", telemetry::metric_labels::kStateUsed, 600},
           {"0", telemetry::metric_labels::kStateFree, 400},
           {"0", telemetry::metric_labels::kStateTotal, 1000},
           {"1", telemetry::metric_labels::kStateUsed, 1500},
           {"1", telemetry::metric_labels::kStateFree, 500},
           {"1", telemetry::metric_labels::kStateTotal, 2000}}) {
    EXPECT_CALL(
        *raw_mock,
        SetGauge(telemetry::metric_names::kHostNumaMemoryBytes,
                 NumaStateLabels(node, state), testing::DoubleEq(kib * 1024.0)))
        .Times(1);
  }

  manager.UpdateAllocatedOccupancyMetric();
  // An immediate second update is throttled and emits no more NUMA samples.
  manager.UpdateAllocatedOccupancyMetric();
}

TEST(KVCacheManagerTest, HostNumaMemoryMetricsSkippedOnNonZeroLocalRank) {
  ScopedUnsetLocalRank restore_local_rank;
  setenv(telemetry::kLocalRankEnvVar, "1", 1);
  FakeSysfsNodeDir sysfs("numa_sysfs_rank1");
  sysfs.AddDir("node0", "Node 0 MemTotal: 1000 kB\nNode 0 MemFree: 400 kB\n");
  FakeSysfsKVCacheManager worker1_mgr(/*num_layers=*/1, /*num_shards=*/1,
                                      /*slice_byte_size=*/128,
                                      /*host_blocks=*/2, sysfs.path());

  auto mock_backend = std::make_unique<telemetry::MockMetricsBackend>();
  telemetry::MockMetricsBackend* raw_mock = mock_backend.get();
  telemetry::ScopedMetricsBackendReset scoped_reset(std::move(mock_backend));

  EXPECT_CALL(
      *raw_mock,
      SetGauge(testing::Ne(telemetry::metric_names::kHostNumaMemoryBytes),
               testing::_, testing::_))
      .Times(testing::AnyNumber());
  EXPECT_CALL(*raw_mock, SetGauge(telemetry::metric_names::kHostNumaMemoryBytes,
                                  testing::_, testing::_))
      .Times(0);

  worker1_mgr.UpdateAllocatedOccupancyMetric();
}

TEST(KVCacheManagerTest, TransferEmitsHostNumaMemoryMetrics) {
  ScopedUnsetLocalRank unset_local_rank;
  FakeSysfsNodeDir sysfs("numa_sysfs_transfer");
  sysfs.AddDir("node0",
               "Node 0 MemTotal: 4000 kB\n"
               "Node 0 MemFree:  1500 kB\n"
               "Node 0 MemUsed:  2500 kB\n");
  FakeSysfsKVCacheManager manager(/*num_layers=*/1, /*num_shards=*/1,
                                  /*slice_byte_size=*/128, /*host_blocks=*/2,
                                  sysfs.path());

  auto mock_backend = std::make_unique<telemetry::MockMetricsBackend>();
  telemetry::MockMetricsBackend* raw_mock = mock_backend.get();
  telemetry::ScopedMetricsBackendReset scoped_reset(std::move(mock_backend));

  EXPECT_CALL(
      *raw_mock,
      SetGauge(testing::Ne(telemetry::metric_names::kHostNumaMemoryBytes),
               testing::_, testing::_))
      .Times(testing::AnyNumber());
  EXPECT_CALL(*raw_mock, ObserveHistogram(testing::_, testing::_, testing::_))
      .Times(testing::AnyNumber());
  EXPECT_CALL(*raw_mock, IncrementCounter(testing::_, testing::_, testing::_))
      .Times(testing::AnyNumber());
  for (const auto& [state, kib] :
       std::vector<std::pair<absl::string_view, double>>{
           {telemetry::metric_labels::kStateUsed, 2500},
           {telemetry::metric_labels::kStateFree, 1500},
           {telemetry::metric_labels::kStateTotal, 4000}}) {
    EXPECT_CALL(
        *raw_mock,
        SetGauge(telemetry::metric_names::kHostNumaMemoryBytes,
                 NumaStateLabels("0", state), testing::DoubleEq(kib * 1024.0)))
        .Times(1);
  }

  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture d2h_res,
                       manager.D2h(/*src=*/{0}, /*dst=*/{0}, /*sizes=*/{1}));
  ABSL_EXPECT_OK(d2h_res.Await());
  // Immediate subsequent transfer is throttled and emits no extra NUMA samples.
  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture h2d_res,
                       manager.H2d(/*src=*/{0}, /*dst=*/{0}, /*sizes=*/{1}));
  ABSL_EXPECT_OK(h2d_res.Await());
}

// ===========================================================================
// Pipelined Storage Offload & Recall Engine
// ===========================================================================

TEST(KVCacheManagerTest, MultiSliceOffloadAndRecallContentValidity) {
  const std::string scratch_dir =
      absl::StrCat(testing::TempDir(), "/multi_rank_e2e_", getpid(), "_",
                   std::chrono::system_clock::now().time_since_epoch().count());
  std::filesystem::create_directories(scratch_dir);

  auto cleanup = absl::MakeCleanup([&scratch_dir]() {
    std::error_code ec;
    std::filesystem::remove_all(scratch_dir, ec);
  });

  const int kTpSize = 2;
  const size_t kBlockSize = 128;
  const int kNumBlocks = 4;
  const size_t kNumLayers = 2;

  LOG(INFO)
      << "[E2E Test] Starting MultiSliceOffloadAndRecallContentValidity with "
      << "kTpSize=" << kTpSize << ", kNumLayers=" << kNumLayers
      << ", kNumBlocks=" << kNumBlocks << ", kBlockSize=" << kBlockSize
      << ", scratch_dir=" << scratch_dir;

  // Realistic 32-byte cryptographic token prefix hashes (SHA-256 digests).
  const std::vector<std::string> kRealisticBlockHashes = {
      absl::HexStringToBytes(
          "4a5e1e4baab89f3a32518a88c31bc87f618f76673e2cc77ab2127b7afdeda33b"),
      absl::HexStringToBytes(
          "d7a8fbb307d7809469ca9abcb0082e4f8d5651e46d3cdb762d02d0bf37c9e592"),
      absl::HexStringToBytes(
          "9b71d224bd62f3785d96d46ad3ea3d73319bfbc2890caadae2dff72519673ca7"),
      absl::HexStringToBytes(
          "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b"),
  };
  ASSERT_EQ(kRealisticBlockHashes.size(), kNumBlocks);

  // 1. Initialize real PJRT device memory environment.
  TF_ASSERT_OK_AND_ASSIGN(auto client,
                          xla::GetXlaPjrtCpuClient(xla::CpuClientOptions()));
  TF_ASSERT_OK_AND_ASSIGN(
      xla::PjRtMemorySpace * memory_space,
      client->addressable_devices()[0]->default_memory_space());

  // Rank-specific resources for TP=2 (Rank 0 and Rank 1).
  struct WorkerRankEnv {
    int rank = 0;
    std::shared_ptr<backends::storage::PosixKVBackend> backend;
    std::unique_ptr<backends::storage::PosixPathMapper> mapper;
    std::vector<std::vector<std::unique_ptr<xla::PjRtBuffer>>> pjrt_buffers;
    std::vector<std::vector<raiden::RaidenBufferHandle>> layer_handles;
    std::unique_ptr<KVCacheManagerBase> manager;
    std::vector<backends::BlockKey> block_keys;
    std::vector<int64_t> dev_block_ids;
    std::vector<int64_t> host_block_ids;
  };

  std::vector<WorkerRankEnv> workers(kTpSize);
  const int64_t total_shard_bytes = kNumBlocks * kBlockSize;

  for (int r = 0; r < kTpSize; ++r) {
    auto& w = workers[r];
    w.rank = r;
    w.backend = std::make_shared<backends::storage::PosixKVBackend>(
        "posix",
        absl::flat_hash_map<std::string, std::string>{
            {"tp_rank", absl::StrCat(r)}, {"tp_size", absl::StrCat(kTpSize)}});
    w.mapper = std::make_unique<backends::storage::PosixPathMapper>(
        scratch_dir, "test_model",
        backends::ParallelismConfig{.tp_size = kTpSize, .tp_rank = r});

    w.pjrt_buffers.resize(kNumLayers);
    w.layer_handles.resize(kNumLayers);

    for (size_t l = 0; l < kNumLayers; ++l) {
      w.pjrt_buffers[l].resize(1);
      w.layer_handles[l].resize(1);
      std::vector<uint8_t> init_data(total_shard_bytes, 0);
      TF_ASSERT_OK_AND_ASSIGN(
          w.pjrt_buffers[l][0],
          client->BufferFromHostBuffer(init_data.data(), xla::U8,
                                       {static_cast<int64_t>(kNumBlocks),
                                        static_cast<int64_t>(kBlockSize)},
                                       /*byte_strides=*/std::nullopt,
                                       xla::PjRtClient::HostBufferSemantics::
                                           kImmutableUntilTransferCompletes,
                                       /*on_done_with_host_buffer=*/nullptr,
                                       memory_space,
                                       /*device_layout=*/nullptr));

      TF_ASSERT_OK_AND_ASSIGN(
          w.layer_handles[l][0],
          raiden::RaidenBufferHandle::Acquire(w.pjrt_buffers[l][0].get()));
    }

    w.manager = std::make_unique<KVCacheManagerBase>(
        w.layer_handles, /*local_port=*/std::nullopt,
        /*host_blocks_to_allocate=*/kNumBlocks,
        /*unsafe_skip_buffer_lock=*/true, /*parallelism=*/1,
        /*host_allocator=*/nullptr, /*bind_ip=*/std::nullopt,
        /*logical_slice_byte_size=*/kBlockSize);

    w.block_keys.reserve(kNumBlocks);
    w.dev_block_ids.reserve(kNumBlocks);
    w.host_block_ids.reserve(kNumBlocks);
    for (int b = 0; b < kNumBlocks; ++b) {
      TF_ASSERT_OK_AND_ASSIGN(
          backends::BlockKey key,
          w.mapper->MapKey(kRealisticBlockHashes[b],
                           {.parallelism = {.tp_rank = r}}));
      LOG(INFO)
          << "[Setup] Rank " << r << " Block " << b << " (hash_hex="
          << absl::BytesToHexString(kRealisticBlockHashes[b]).substr(0, 16)
          << "...)"
          << " mapped to path: " << key.resolved_key;
      w.block_keys.push_back(std::move(key));
      w.dev_block_ids.push_back(b);
      w.host_block_ids.push_back(b);
    }
  }

  // Unique data pattern function parameterized by (layer, rank/shard, block):
  auto get_pattern = [](size_t l, int r, int b) -> uint8_t {
    return static_cast<uint8_t>(0x40 * l + 0x10 * r + b * 2 + 1);
  };

  // Populate device buffers with known patterns for both ranks:
  for (int r = 0; r < kTpSize; ++r) {
    auto& w = workers[r];
    for (size_t l = 0; l < kNumLayers; ++l) {
      for (int b = 0; b < kNumBlocks; ++b) {
        std::vector<uint8_t> block_data(kBlockSize, get_pattern(l, r, b));
        auto fut = w.layer_handles[l][0].CopyRawHostToDevice(
            block_data.data(), b * kBlockSize, kBlockSize);
        ASSERT_OK(fut.Await());
      }
    }
  }

  // 2. OFFLOAD: Device HBM -> Host Staging DRAM -> Posix Storage File for ALL
  // ranks.
  for (int r = 0; r < kTpSize; ++r) {
    auto& w = workers[r];
    LOG(INFO) << "[Offload] Initiating D2hWriteToBackend for Rank " << r << " ("
              << w.block_keys.size() << " blocks)...";
    auto d2h_or = w.manager->D2hWriteToBackend(
        {w.backend}, w.block_keys, w.dev_block_ids, w.host_block_ids);
    ASSERT_TRUE(d2h_or.ok()) << d2h_or.status().ToString();
    ASSERT_OK(d2h_or->Await());
    LOG(INFO) << "[Offload] Completed D2hWriteToBackend for Rank " << r;
  }

  // 3. VERIFY ON DISK: Assert files exist under each rank's namespace and
  // verify bytes.
  const size_t bytes_per_rank_file = kNumLayers * kBlockSize;
  for (int r = 0; r < kTpSize; ++r) {
    auto& w = workers[r];
    for (int b = 0; b < kNumBlocks; ++b) {
      const std::string& filepath = w.block_keys[b].resolved_key;
      // Explicitly verify path structure contains tp2_r<r>
      EXPECT_THAT(filepath, testing::HasSubstr(absl::StrCat("tp2_r", r)));

      std::ifstream file(filepath, std::ios::binary);
      ASSERT_TRUE(file.is_open())
          << "File not found for Rank " << r << ": " << filepath;
      std::vector<uint8_t> file_data(bytes_per_rank_file);
      file.read(reinterpret_cast<char*>(file_data.data()), bytes_per_rank_file);
      EXPECT_EQ(file.gcount(), bytes_per_rank_file);

      for (size_t l = 0; l < kNumLayers; ++l) {
        size_t offset = l * kBlockSize;
        uint8_t expected_val = get_pattern(l, r, b);
        EXPECT_TRUE(std::all_of(file_data.begin() + offset,
                                file_data.begin() + offset + kBlockSize,
                                [&](uint8_t v) { return v == expected_val; }))
            << "Disk mismatch: rank " << r << ", block " << b << ", layer "
            << l;
      }
      LOG(INFO) << "[Disk Audit] Verified Rank " << r << " Block " << b
                << " at " << filepath << " (bytes: " << file_data.size()
                << ", pattern OK)";
    }
  }

  // 4. ZERO OUT DEVICE & HOST MEMORY across ALL ranks:
  for (int r = 0; r < kTpSize; ++r) {
    auto& w = workers[r];
    for (size_t l = 0; l < kNumLayers; ++l) {
      for (int b = 0; b < kNumBlocks; ++b) {
        std::vector<uint8_t> zeros(kBlockSize, 0x00);
        auto fut = w.layer_handles[l][0].CopyRawHostToDevice(
            zeros.data(), b * kBlockSize, kBlockSize);
        ASSERT_OK(fut.Await());
        // Rank r explicitly addresses Shard r in host memory
        std::memset(w.manager->GetBlockHostPointer(l, /*shard_idx=*/r, b), 0x00,
                    kBlockSize);
      }
      TF_ASSERT_OK_AND_ASSIGN(auto literal,
                              w.pjrt_buffers[l][0]->ToLiteral().Await());
      for (uint8_t val : literal->data<uint8_t>()) {
        ASSERT_EQ(val, 0x00);
      }
    }
    LOG(INFO) << "[Zero Memory] Zeroed device HBM and host DRAM for Rank " << r;
  }

  // 5. RECALL: Posix Storage File -> Host Staging DRAM -> Device HBM for ALL
  // ranks.
  for (int r = 0; r < kTpSize; ++r) {
    auto& w = workers[r];
    LOG(INFO) << "[Recall] Initiating H2dReadFromBackend for Rank " << r << " ("
              << w.block_keys.size() << " blocks)...";
    auto h2d_or = w.manager->H2dReadFromBackend(
        {w.backend}, w.block_keys, w.host_block_ids, w.dev_block_ids);
    ASSERT_TRUE(h2d_or.ok()) << h2d_or.status().ToString();
    ASSERT_OK(h2d_or->Await());
    LOG(INFO) << "[Recall] Completed H2dReadFromBackend for Rank " << r;
  }

  // 6. VERIFY RECALLED CONTENTS ON DEVICE & HOST for ALL ranks:
  for (int r = 0; r < kTpSize; ++r) {
    auto& w = workers[r];
    for (size_t l = 0; l < kNumLayers; ++l) {
      TF_ASSERT_OK_AND_ASSIGN(auto literal,
                              w.pjrt_buffers[l][0]->ToLiteral().Await());
      auto dev_data = literal->data<uint8_t>();
      for (int b = 0; b < kNumBlocks; ++b) {
        // Rank r explicitly addresses Shard r in host memory
        uint8_t* host_ptr =
            w.manager->GetBlockHostPointer(l, /*shard_idx=*/r, b);
        uint8_t expected_val = get_pattern(l, r, b);
        size_t block_offset = b * kBlockSize;

        EXPECT_TRUE(std::all_of(host_ptr, host_ptr + kBlockSize,
                                [&](uint8_t v) { return v == expected_val; }))
            << "Host staging mismatch: rank " << r << ", block " << b
            << ", layer " << l;

        EXPECT_TRUE(std::all_of(dev_data.begin() + block_offset,
                                dev_data.begin() + block_offset + kBlockSize,
                                [&](uint8_t v) { return v == expected_val; }))
            << "Device HBM mismatch: rank " << r << ", block " << b
            << ", layer " << l;
      }
    }
    LOG(INFO)
        << "[Verification] Rank " << r
        << " verified bit-for-bit in both Host DRAM and Device HBM across all "
        << kNumLayers << " layers and " << kNumBlocks << " blocks.";
  }
}

TEST(KVCacheManagerTest, RegisterKVBackendsPropagatesParallelismTpSize) {
  std::string scratch_dir =
      absl::StrCat(testing::TempDir(), "/test_manager_tp_size_reg_", getpid());
  std::filesystem::create_directories(scratch_dir);
  auto cleanup = absl::MakeCleanup([&scratch_dir]() {
    std::error_code ec;
    std::filesystem::remove_all(scratch_dir, ec);
  });

  KVCacheManagerBase manager(/*buffers=*/{}, /*local_port=*/std::nullopt,
                             /*host_blocks_to_allocate=*/4,
                             /*unsafe_skip_buffer_lock=*/true,
                             /*parallelism=*/1, /*host_allocator=*/nullptr,
                             /*bind_ip=*/std::nullopt,
                             /*logical_slice_byte_size=*/512);

  BackendConfig cfg;
  cfg.type = "posix";
  cfg.parallelism.tp_rank = 2;
  cfg.parallelism.tp_size = 4;
  cfg.SetProperty("root_dir", scratch_dir);
  cfg.SetProperty("model_name", "test_model_tp");

  manager.RegisterKVBackends({cfg});

  auto backend = manager.GetKVBackend("posix");
  ASSERT_NE(backend, nullptr);
  auto mapper = backend->mapper();
  ASSERT_NE(mapper, nullptr);
  EXPECT_EQ(mapper->tp_size(), 4);

  // Verify that MapKey resolves to tp4_r2 without options override
  TF_ASSERT_OK_AND_ASSIGN(auto key, mapper->MapKey("block_hash_1"));
  EXPECT_THAT(key.resolved_key, ::testing::HasSubstr("/tp4_r2/"));
}

class RegisterKVBackendsTopologyTest : public ::testing::Test {
 protected:
  void SetUp() override {
    scratch_dir_ = absl::StrCat(
        testing::TempDir(), "/",
        ::testing::UnitTest::GetInstance()->current_test_info()->name(), "_",
        getpid());
    std::filesystem::create_directories(scratch_dir_);
  }
  void TearDown() override {
    std::error_code ec;
    std::filesystem::remove_all(scratch_dir_, ec);
  }

  BackendConfig PosixConfig(int tp_rank, int tp_size) const {
    BackendConfig cfg;
    cfg.type = "posix";
    cfg.parallelism.tp_rank = tp_rank;
    cfg.parallelism.tp_size = tp_size;
    cfg.SetProperty("root_dir", scratch_dir_);
    cfg.SetProperty("model_name", "test_model_topology");
    return cfg;
  }

  static std::unique_ptr<KVCacheManagerBase> MakeManager() {
    return std::make_unique<KVCacheManagerBase>(
        /*layer_buffers=*/
        std::vector<std::vector<raiden::RaidenBufferHandle>>{},
        /*local_port=*/std::nullopt,
        /*host_blocks_to_allocate=*/4,
        /*unsafe_skip_buffer_lock=*/true,
        /*parallelism=*/1, /*host_allocator=*/nullptr,
        /*bind_ip=*/std::nullopt,
        /*logical_slice_byte_size=*/512);
  }

  std::string scratch_dir_;
};

// An invalid storage config aborts the worker: registering nothing would leave
// it running without storage, and every lookup would silently miss.
class RegisterKVBackendsTopologyDeathTest
    : public RegisterKVBackendsTopologyTest {
 protected:
  void SetUp() override {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    RegisterKVBackendsTopologyTest::SetUp();
  }
};

// A rank without a size dies (tp_size is no longer defaulted to 1).
TEST_F(RegisterKVBackendsTopologyDeathTest, DiesOnTpRankWithoutTpSize) {
  auto manager = MakeManager();
  EXPECT_DEATH(
      manager->RegisterKVBackends({PosixConfig(/*tp_rank=*/0, /*tp_size=*/-1)}),
      "received topology: pp=undeclared pcp=undeclared tp=undeclared/r0.*"
      "tp_rank 0 was given without tp_size");
}

// With no axis declared every worker would write the same shard files.
TEST_F(RegisterKVBackendsTopologyDeathTest, DiesWhenNoAxisDeclared) {
  auto manager = MakeManager();
  EXPECT_DEATH(manager->RegisterKVBackends(
                   {PosixConfig(/*tp_rank=*/-1, /*tp_size=*/-1)}),
               "received topology: pp=undeclared pcp=undeclared tp=undeclared.*"
               "declares no parallelism axis");
}

TEST_F(RegisterKVBackendsTopologyDeathTest, DiesOnUnsupportedBackendType) {
  auto manager = MakeManager();
  BackendConfig cfg = PosixConfig(/*tp_rank=*/0, /*tp_size=*/1);
  cfg.type = "gcs";
  EXPECT_DEATH(manager->RegisterKVBackends({cfg}),
               "unsupported secondary backend type 'gcs'.*"
               "received topology: pp=undeclared pcp=undeclared tp=1/r0");
}

// The worker loads the storage plugin of an unregistered backend type through
// `KVBackendFactory::CreateBackend`.
TEST_F(RegisterKVBackendsTopologyTest, LoadsStoragePluginOfUnregisteredType) {
  BackendConfig cfg;
  cfg.type = "mock_plugin";
  cfg.dynamically_loaded_backend_path = backends::GetMockPluginSoPath();
  cfg.parallelism.tp_rank = 0;
  cfg.parallelism.tp_size = 1;
  auto manager = MakeManager();
  manager->RegisterKVBackends({cfg});
  std::shared_ptr<backends::KVBackend> backend =
      manager->GetKVBackend("mock_plugin");
  ASSERT_NE(backend, nullptr);
  EXPECT_EQ(backend->name(), "mock_plugin");
}

TEST_F(RegisterKVBackendsTopologyDeathTest, DiesWhenStoragePluginDoesNotLoad) {
  BackendConfig cfg;
  cfg.type = "plugin_without_library";
  cfg.dynamically_loaded_backend_path = "/nonexistent/libmissing_plugin.so";
  cfg.parallelism.tp_rank = 0;
  cfg.parallelism.tp_size = 1;
  auto manager = MakeManager();
  EXPECT_DEATH(manager->RegisterKVBackends({cfg}),
               "invalid plugin_without_library backend config.*Failed to "
               "dlopen");
}

TEST_F(RegisterKVBackendsTopologyDeathTest, DiesOnPcpRankOutOfRange) {
  auto manager = MakeManager();
  BackendConfig cfg = PosixConfig(/*tp_rank=*/0, /*tp_size=*/1);
  cfg.parallelism.pcp_size = 8;
  cfg.parallelism.pcp_rank = 8;
  EXPECT_DEATH(manager->RegisterKVBackends({cfg}),
               "received topology: pp=undeclared pcp=8/r8 tp=1/r0.*"
               "pcp_rank must be in .0, 8. for pcp_size 8; got 8");
}

TEST_F(RegisterKVBackendsTopologyDeathTest, DiesOnPcpRankWithoutPcpSize) {
  auto manager = MakeManager();
  BackendConfig cfg = PosixConfig(/*tp_rank=*/0, /*tp_size=*/1);
  cfg.parallelism.pcp_rank = 3;
  EXPECT_DEATH(manager->RegisterKVBackends({cfg}),
               "pcp_rank 3 was given without pcp_size");
}

TEST_F(RegisterKVBackendsTopologyDeathTest, DiesOnZeroPcpSize) {
  auto manager = MakeManager();
  BackendConfig cfg = PosixConfig(/*tp_rank=*/0, /*tp_size=*/1);
  cfg.parallelism.pcp_size = 0;
  cfg.parallelism.pcp_rank = 0;
  EXPECT_DEATH(manager->RegisterKVBackends({cfg}),
               "pcp_size must be >= 1, or -1 when the pcp axis is undeclared; "
               "got 0");
}

TEST_F(RegisterKVBackendsTopologyDeathTest, DiesOnTpRankOutOfRange) {
  auto manager = MakeManager();
  EXPECT_DEATH(
      manager->RegisterKVBackends({PosixConfig(/*tp_rank=*/4, /*tp_size=*/4)}),
      "tp_rank must be in .0, 4. for tp_size 4; got 4");
}

// A non-topology property error also aborts, naming the property.
TEST_F(RegisterKVBackendsTopologyDeathTest, DiesOnInvalidBackendProperty) {
  auto manager = MakeManager();
  BackendConfig cfg = PosixConfig(/*tp_rank=*/0, /*tp_size=*/1);
  cfg.SetProperty("storage_io_thread_pool_size", "0");
  EXPECT_DEATH(manager->RegisterKVBackends({cfg}),
               "received topology: pp=undeclared pcp=undeclared tp=1/r0.: "
               "storage_io_thread_pool_size must be >= 1, got 0");
}

// A second config for an already-registered backend is ignored: the first
// registration, and its topology, stay in place.
TEST_F(RegisterKVBackendsTopologyTest, DuplicateRegistrationIsNoOp) {
  auto manager = MakeManager();
  manager->RegisterKVBackends({PosixConfig(/*tp_rank=*/1, /*tp_size=*/4)});
  auto first = manager->GetKVBackend("posix");
  ASSERT_NE(first, nullptr);

  manager->RegisterKVBackends({PosixConfig(/*tp_rank=*/0, /*tp_size=*/8)});

  auto backend = manager->GetKVBackend("posix");
  EXPECT_EQ(backend, first);
  ASSERT_NE(backend->mapper(), nullptr);
  EXPECT_EQ(backend->mapper()->tp_size(), 4);
  TF_ASSERT_OK_AND_ASSIGN(auto key, backend->mapper()->MapKey("block_hash"));
  EXPECT_THAT(key.resolved_key, ::testing::HasSubstr("/tp4_r1/"));
}

TEST_F(RegisterKVBackendsTopologyTest, AcceptsPcpAndTp) {
  auto manager = MakeManager();
  BackendConfig cfg = PosixConfig(/*tp_rank=*/0, /*tp_size=*/1);
  cfg.parallelism.pcp_size = 8;
  cfg.parallelism.pcp_rank = 3;
  manager->RegisterKVBackends({cfg});

  auto backend = manager->GetKVBackend("posix");
  ASSERT_NE(backend, nullptr);
  ASSERT_NE(backend->mapper(), nullptr);
  EXPECT_EQ(backend->mapper()->pcp_size(), 8);
  TF_ASSERT_OK_AND_ASSIGN(auto key, backend->mapper()->MapKey("block_hash"));
  EXPECT_THAT(key.resolved_key, ::testing::HasSubstr("/pcp8_r3_tp1_r0/"));
}

TEST_F(RegisterKVBackendsTopologyTest, IgnoresCallerTpProperties) {
  auto manager = MakeManager();
  BackendConfig cfg = PosixConfig(/*tp_rank=*/1, /*tp_size=*/4);
  cfg.SetProperty("tp_size", "8");
  cfg.SetProperty("tp_rank", "0");
  manager->RegisterKVBackends({cfg});

  auto backend = manager->GetKVBackend("posix");
  ASSERT_NE(backend, nullptr);
  ASSERT_NE(backend->mapper(), nullptr);
  EXPECT_EQ(backend->mapper()->tp_size(), 4);
  TF_ASSERT_OK_AND_ASSIGN(auto key, backend->mapper()->MapKey("block_hash"));
  EXPECT_THAT(key.resolved_key, ::testing::HasSubstr("/tp4_r1/"));
}

TEST(KVCacheManagerTest, FailedDmaTransferInH2dAndD2hIsReportedAsError) {
  TF_ASSERT_OK_AND_ASSIGN(auto client,
                          xla::GetXlaPjrtCpuClient(xla::CpuClientOptions()));
  TF_ASSERT_OK_AND_ASSIGN(
      xla::PjRtMemorySpace * memory_space,
      client->addressable_devices()[0]->default_memory_space());

  // Underlying PJRT buffer only holds 1 block (128 bytes), while the manager
  // metadata allows 2 blocks (256 bytes). Copying block 1 therefore passes
  // manager validation and fails inside the PJRT raw DMA transfer future.
  std::vector<uint8_t> init_data(128, 0);
  TF_ASSERT_OK_AND_ASSIGN(
      auto pjrt_buffer, client->BufferFromHostBuffer(
                            init_data.data(), xla::U8, {1, 128},
                            /*byte_strides=*/std::nullopt,
                            xla::PjRtClient::HostBufferSemantics::
                                kImmutableUntilTransferCompletes,
                            /*on_done_with_host_buffer=*/nullptr, memory_space,
                            /*device_layout=*/nullptr));
  TF_ASSERT_OK_AND_ASSIGN(
      raiden::RaidenBufferHandle handle,
      raiden::RaidenBufferHandle::Acquire(pjrt_buffer.get()));

  TestKVCacheManager manager(/*num_layers=*/1, /*num_shards=*/1,
                             /*slice_byte_size=*/128, /*host_blocks=*/2);
  manager.buffer_holds_[0].holds[0] = std::move(handle);
  manager.SetLayerPhysicalSizeForTest(/*layer_idx=*/0, /*physical_size=*/256,
                                      /*major_dim_size=*/2);

  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture h2d_future,
                          manager.H2d({0}, {1}, {1}));
  EXPECT_FALSE(h2d_future.Await().ok());
  EXPECT_FALSE(h2d_future.PollError().ok());

  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture d2h_future,
                          manager.D2h({1}, {0}, {1}));
  EXPECT_FALSE(d2h_future.Await().ok());
  EXPECT_FALSE(d2h_future.PollError().ok());

  // Shared-memory external object block transfers (HiCache path).
  const size_t page_size = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  void* pool = nullptr;
  ASSERT_EQ(posix_memalign(&pool, page_size, page_size), 0);
  auto free_pool = absl::MakeCleanup([pool]() { free(pool); });
  std::memset(pool, 0x33, page_size);
  auto* pool_bytes = static_cast<uint8_t*>(pool);

  manager.SetSharedMemoryMappedForTest(pool, page_size);

  TF_ASSERT_OK_AND_ASSIGN(
      raiden::PjRtCopyFuture ext_h2d_future,
      manager.CopyExternalObjectBlocks(/*block_ids=*/{1},
                                       /*host_block_bases=*/{pool_bytes},
                                       /*num_ranks=*/1, /*page_nbytes=*/128,
                                       /*rank_id=*/0, /*is_h2d=*/true,
                                       /*keep_alive=*/nullptr));
  EXPECT_FALSE(ext_h2d_future.Await().ok());
  EXPECT_FALSE(ext_h2d_future.PollError().ok());

  TF_ASSERT_OK_AND_ASSIGN(
      raiden::PjRtCopyFuture ext_d2h_future,
      manager.CopyExternalObjectBlocks(/*block_ids=*/{1},
                                       /*host_block_bases=*/{pool_bytes},
                                       /*num_ranks=*/1, /*page_nbytes=*/128,
                                       /*rank_id=*/0, /*is_h2d=*/false,
                                       /*keep_alive=*/nullptr));
  EXPECT_FALSE(ext_d2h_future.Await().ok());
  EXPECT_FALSE(ext_d2h_future.PollError().ok());

  manager.ResetSharedMemoryMappedForTest();
}

TEST(KVCacheManagerTest,
     FailedDmaTransferInAsyncDispatchH2dAndD2hIsReportedAsError) {
  setenv("RAIDEN_ENABLE_ASYNC_DISPATCH", "1", 1);
  auto cleanup =
      absl::MakeCleanup([]() { unsetenv("RAIDEN_ENABLE_ASYNC_DISPATCH"); });

  TF_ASSERT_OK_AND_ASSIGN(auto client,
                          xla::GetXlaPjrtCpuClient(xla::CpuClientOptions()));
  TF_ASSERT_OK_AND_ASSIGN(
      xla::PjRtMemorySpace * memory_space,
      client->addressable_devices()[0]->default_memory_space());

  std::vector<uint8_t> init_data(128, 0);
  TF_ASSERT_OK_AND_ASSIGN(
      auto pjrt_buffer, client->BufferFromHostBuffer(
                            init_data.data(), xla::U8, {1, 128},
                            /*byte_strides=*/std::nullopt,
                            xla::PjRtClient::HostBufferSemantics::
                                kImmutableUntilTransferCompletes,
                            /*on_done_with_host_buffer=*/nullptr, memory_space,
                            /*device_layout=*/nullptr));
  TF_ASSERT_OK_AND_ASSIGN(
      raiden::RaidenBufferHandle handle,
      raiden::RaidenBufferHandle::Acquire(pjrt_buffer.get()));

  TestKVCacheManager manager(/*num_layers=*/1, /*num_shards=*/1,
                             /*slice_byte_size=*/128, /*host_blocks=*/2);
  manager.buffer_holds_[0].holds[0] = std::move(handle);
  manager.SetLayerPhysicalSizeForTest(/*layer_idx=*/0, /*physical_size=*/256,
                                      /*major_dim_size=*/2);

  // 1. DMA failure inside the PJRT copy future (WorkerLoop OnReady error path).
  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture h2d_dma_err,
                          manager.H2d({0}, {1}, {1}));
  EXPECT_FALSE(h2d_dma_err.Await().ok());
  EXPECT_FALSE(h2d_dma_err.PollError().ok());

  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture d2h_dma_err,
                          manager.D2h({1}, {0}, {1}));
  EXPECT_FALSE(d2h_dma_err.Await().ok());
  EXPECT_FALSE(d2h_dma_err.PollError().ok());

  // 2. Synchronous dispatch failure on the worker thread (WorkerLoop
  // !future.ok() path, e.g. out-of-range block index 5).
  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture h2d_sync_err,
                          manager.H2d({0}, {5}, {1}));
  EXPECT_FALSE(h2d_sync_err.Await().ok());
  EXPECT_FALSE(h2d_sync_err.PollError().ok());

  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture d2h_sync_err,
                          manager.D2h({5}, {0}, {1}));
  EXPECT_FALSE(d2h_sync_err.Await().ok());
  EXPECT_FALSE(d2h_sync_err.PollError().ok());
}

class ScopedEnvVar {
 public:
  ScopedEnvVar(const char* name, const char* value) : name_(name) {
    const char* prev = std::getenv(name);
    if (prev != nullptr) {
      prev_ = prev;
    }
    setenv(name, value, /*overwrite=*/1);
  }

  ~ScopedEnvVar() {
    if (prev_.has_value()) {
      setenv(name_, prev_->c_str(), /*overwrite=*/1);
    } else {
      unsetenv(name_);
    }
  }

  ScopedEnvVar(const ScopedEnvVar&) = delete;
  ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;

 private:
  const char* name_;
  std::optional<std::string> prev_;
};

struct BoundedStagingTestRig {
  static constexpr size_t kBlockBytes = 128;
  static constexpr size_t kNumLayers = 2;

  std::unique_ptr<xla::PjRtClient> client;
  std::vector<std::unique_ptr<xla::PjRtBuffer>> pjrt_buffers;
  std::vector<std::vector<raiden::RaidenBufferHandle>> layer_handles;
  std::unique_ptr<KVCacheManagerBase> manager;

  void InitDeviceLayers() {
    TF_ASSERT_OK_AND_ASSIGN(client,
                            xla::GetXlaPjrtCpuClient(xla::CpuClientOptions()));
    TF_ASSERT_OK_AND_ASSIGN(
        xla::PjRtMemorySpace * memory_space,
        client->addressable_devices()[0]->default_memory_space());

    layer_handles.resize(kNumLayers);
    for (size_t layer = 0; layer < kNumLayers; ++layer) {
      std::vector<uint8_t> init_data(kBlockBytes,
                                     static_cast<uint8_t>(0xA0 + layer));
      TF_ASSERT_OK_AND_ASSIGN(
          std::unique_ptr<xla::PjRtBuffer> buf,
          client->BufferFromHostBuffer(
              init_data.data(), xla::U8, {1, static_cast<int64_t>(kBlockBytes)},
              /*byte_strides=*/std::nullopt,
              xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
              /*on_done_with_host_buffer=*/nullptr, memory_space,
              /*device_layout=*/nullptr));
      TF_ASSERT_OK_AND_ASSIGN(raiden::RaidenBufferHandle handle,
                              raiden::RaidenBufferHandle::Acquire(buf.get()));
      pjrt_buffers.push_back(std::move(buf));
      layer_handles[layer].push_back(std::move(handle));
    }
  }

  std::unique_ptr<KVCacheManagerBase> CreateManager(
      std::optional<int> num_staging_layers) {
    return std::make_unique<KVCacheManagerBase>(
        layer_handles, /*local_port=*/std::nullopt,
        /*host_blocks_to_allocate=*/1,
        /*unsafe_skip_buffer_lock=*/true, /*parallelism=*/1,
        /*host_allocator=*/nullptr, /*bind_ip=*/std::nullopt,
        /*logical_slice_byte_size=*/kBlockBytes,
        /*logical_dimensions=*/std::vector<int64_t>{},
        /*logical_physical_size=*/std::nullopt, num_staging_layers);
  }

  void Init(int num_staging_layers) {
    ASSERT_NO_FATAL_FAILURE(InitDeviceLayers());
    manager = CreateManager(num_staging_layers);
  }
};

TEST(KVCacheManagerTest, AllLayerDispatchWithBoundedStagingFailsImmediately) {
  ScopedEnvVar async_env("RAIDEN_ENABLE_ASYNC_DISPATCH", "1");

  BoundedStagingTestRig rig;
  ASSERT_NO_FATAL_FAILURE(rig.Init(/*num_staging_layers=*/1));
  ASSERT_EQ(rig.manager->num_host_layers(), 1);

  TF_ASSERT_OK_AND_ASSIGN(
      absl::Span<uint8_t> host,
      rig.manager->GetHostBuffer(/*layer_idx=*/0, /*shard_idx=*/0));
  uint8_t* host_ptr = host.data();
  std::memset(host_ptr, 0x55, BoundedStagingTestRig::kBlockBytes);

  // Sync and async all-layer dispatches (`layer_idx` unset) fail immediately
  // without issuing layer 0's copy or queueing a background task.
  EXPECT_THAT(rig.manager->H2dSyncDispatch({0}, {0}, {1}),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("num_staging_layers")));
  EXPECT_THAT(rig.manager->H2dSyncDispatch(),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("num_staging_layers")));
  EXPECT_THAT(rig.manager->D2hSyncDispatch({0}, {0}, {1}),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("num_staging_layers")));
  EXPECT_THAT(rig.manager->D2hSyncDispatch(),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("num_staging_layers")));
  EXPECT_THAT(rig.manager->H2d({0}, {0}, {1}),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("num_staging_layers")));
  EXPECT_THAT(rig.manager->D2h({0}, {0}, {1}),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("num_staging_layers")));

  // Host buffer 0 was never overwritten by a partial D2H of layer 0, and
  // device layer 0 was never overwritten by a partial H2D of 0x55.
  EXPECT_EQ(std::vector<uint8_t>(host_ptr,
                                 host_ptr + BoundedStagingTestRig::kBlockBytes),
            std::vector<uint8_t>(BoundedStagingTestRig::kBlockBytes, 0x55));

  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture layer0_d2h,
                          rig.manager->D2h({0}, {0}, {1},
                                           /*slot_idx=*/std::nullopt,
                                           /*layer_idx=*/0));
  ABSL_ASSERT_OK(layer0_d2h.Await());
  EXPECT_EQ(std::vector<uint8_t>(host_ptr,
                                 host_ptr + BoundedStagingTestRig::kBlockBytes),
            std::vector<uint8_t>(BoundedStagingTestRig::kBlockBytes, 0xA0));
}

TEST(KVCacheManagerTest, SingleLayerDispatchWithBoundedStagingSucceeds) {
  ScopedEnvVar async_env("RAIDEN_ENABLE_ASYNC_DISPATCH", "1");

  BoundedStagingTestRig rig;
  ASSERT_NO_FATAL_FAILURE(rig.Init(/*num_staging_layers=*/1));
  ASSERT_EQ(rig.manager->num_host_layers(), 1);

  TF_ASSERT_OK_AND_ASSIGN(
      absl::Span<uint8_t> host,
      rig.manager->GetHostBuffer(/*layer_idx=*/0, /*shard_idx=*/0));
  uint8_t* host_ptr = host.data();

  TF_ASSERT_OK_AND_ASSIGN(
      raiden::PjRtCopyFuture layer1_d2h,
      rig.manager->D2hSyncDispatch({0}, {0}, {1}, /*slot_idx=*/std::nullopt,
                                   /*layer_idx=*/1, /*host_layer_idx=*/0));
  ABSL_ASSERT_OK(layer1_d2h.Await());
  EXPECT_EQ(std::vector<uint8_t>(host_ptr,
                                 host_ptr + BoundedStagingTestRig::kBlockBytes),
            std::vector<uint8_t>(BoundedStagingTestRig::kBlockBytes, 0xA1));

  std::memset(host_ptr, 0xB0, BoundedStagingTestRig::kBlockBytes);
  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture layer0_h2d,
                          rig.manager->H2d({0}, {0}, {1},
                                           /*slot_idx=*/std::nullopt,
                                           /*layer_idx=*/0));
  ABSL_ASSERT_OK(layer0_h2d.Await());

  std::memset(host_ptr, 0xB1, BoundedStagingTestRig::kBlockBytes);
  TF_ASSERT_OK_AND_ASSIGN(
      raiden::PjRtCopyFuture layer1_h2d,
      rig.manager->H2dSyncDispatch({0}, {0}, {1}, /*slot_idx=*/std::nullopt,
                                   /*layer_idx=*/1, /*host_layer_idx=*/0));
  ABSL_ASSERT_OK(layer1_h2d.Await());

  // Clear host_ptr and read back both device layers into host buffer 0.
  std::memset(host_ptr, 0, BoundedStagingTestRig::kBlockBytes);
  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture verify_layer0,
                          rig.manager->D2h({0}, {0}, {1},
                                           /*slot_idx=*/std::nullopt,
                                           /*layer_idx=*/0));
  ABSL_EXPECT_OK(verify_layer0.Await());
  EXPECT_EQ(std::vector<uint8_t>(host_ptr,
                                 host_ptr + BoundedStagingTestRig::kBlockBytes),
            std::vector<uint8_t>(BoundedStagingTestRig::kBlockBytes, 0xB0));

  TF_ASSERT_OK_AND_ASSIGN(
      raiden::PjRtCopyFuture verify_layer1,
      rig.manager->D2hSyncDispatch({0}, {0}, {1}, /*slot_idx=*/std::nullopt,
                                   /*layer_idx=*/1, /*host_layer_idx=*/0));
  ABSL_EXPECT_OK(verify_layer1.Await());
  EXPECT_EQ(std::vector<uint8_t>(host_ptr,
                                 host_ptr + BoundedStagingTestRig::kBlockBytes),
            std::vector<uint8_t>(BoundedStagingTestRig::kBlockBytes, 0xB1));
}

TEST(KVCacheManagerTest, NumStagingLayersBoundsHostLayerBuffers) {
  BoundedStagingTestRig rig;
  ASSERT_NO_FATAL_FAILURE(rig.InitDeviceLayers());

  // Unset keeps one host buffer per layer; a value in [1, num_layers]
  // allocates exactly that many.
  EXPECT_EQ(rig.CreateManager(std::nullopt)->num_host_layers(),
            BoundedStagingTestRig::kNumLayers);
  EXPECT_EQ(
      rig.CreateManager(BoundedStagingTestRig::kNumLayers)->num_host_layers(),
      BoundedStagingTestRig::kNumLayers);
  std::unique_ptr<KVCacheManagerBase> bounded = rig.CreateManager(1);
  EXPECT_EQ(bounded->num_layers(), BoundedStagingTestRig::kNumLayers);
  EXPECT_EQ(bounded->num_host_layers(), 1);
  ABSL_EXPECT_OK(bounded->GetHostBuffer(/*layer_idx=*/0, /*shard_idx=*/0));
  EXPECT_THAT(bounded->GetHostBuffer(/*layer_idx=*/1, /*shard_idx=*/0),
              StatusIs(absl::StatusCode::kOutOfRange));

  // Out-of-range values are rejected rather than silently clamped.
  EXPECT_THROW(rig.CreateManager(0), std::invalid_argument);
  EXPECT_THROW(rig.CreateManager(-1), std::invalid_argument);
  EXPECT_THROW(rig.CreateManager(BoundedStagingTestRig::kNumLayers + 1),
               std::invalid_argument);

  // Validation also runs for an empty cache, which otherwise returns early.
  rig.layer_handles.clear();
  EXPECT_THROW(rig.CreateManager(1), std::invalid_argument);
}

class StubTransferSession : public TransferSession {
 public:
  StubTransferSession() {
    auto [promise, future] = tsl::MakePromise<>();
    done_promise_ = std::move(promise);
    done_future_ = std::move(future);
  }
  absl::Status Start() override { return absl::OkStatus(); }
  void Finish(const absl::Status& status) override {}
  bool TryBeginOp() override { return true; }
  void EndOp() override {}
  absl::Status GetStatus() const override { return absl::OkStatus(); }
  tsl::Future<> GetDoneFuture() const override { return done_future_; }
  bool IsDraining() const override { return false; }
  absl::StatusOr<size_t> ResolveStagingSlot(size_t unit) override {
    return size_t{0};
  }
  absl::Status OnDataReceived(size_t major_dimension_idx,
                              absl::Span<const int> minor_dimension_indices,
                              absl::Span<const int> shard_ids) override {
    return absl::OkStatus();
  }
  tsl::Future<> GetDataReadyFuture(size_t major_dimension_idx) override {
    return tsl::Future<>(absl::OkStatus());
  }
  absl::optional<std::shared_ptr<const TransferPlan>> plan() const override {
    return absl::nullopt;
  }
  std::chrono::steady_clock::time_point deadline() const override {
    return std::chrono::steady_clock::time_point::max();
  }

 private:
  tsl::Promise<> done_promise_;
  tsl::Future<> done_future_;
};

TEST(KVCacheManagerTest, GetSessionDefaultsToNotFoundAndDelegatesToHook) {
  TestKVCacheManager manager(/*num_layers=*/1, /*num_shards=*/1,
                             /*slice_byte_size=*/128, /*host_blocks=*/1);
  EXPECT_THAT(manager.GetSession(/*uuid=*/42),
              StatusIs(absl::StatusCode::kNotFound));

  auto expected_session = std::make_shared<StubTransferSession>();
  KVCacheManagerBase::TransferEventHooks hooks;
  hooks.get_session =
      [expected_session](
          uint64_t uuid) -> absl::StatusOr<std::shared_ptr<TransferSession>> {
    if (uuid == 42) {
      return expected_session;
    }
    return absl::NotFoundError(absl::StrCat("Session ", uuid, " not found"));
  };
  manager.SetTransferEventHooks(std::move(hooks));

  EXPECT_THAT(manager.GetSession(/*uuid=*/42), IsOkAndHolds(expected_session));
  EXPECT_THAT(manager.GetSession(/*uuid=*/99),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST(KVCacheManagerTest,
     ZeroBlockAndNonHbmReceiverActivePlansDoNotHangWaitOrTimeout) {
  WithPlanSessions<TestKVCacheManager> host(
      std::make_unique<TestKVCacheManager>(
          /*num_layers=*/1, /*num_shards=*/1, /*slice_byte_size=*/128,
          /*host_blocks=*/4),
      /*timeout_s=*/0.05);
  host.EnableDemandStaging();

  // 1) Non-HBM receiver plan with 1 block in schedule (acquires demand staging
  // while total_blocks() == 0).
  ::tpu_sync::rpc::StartTransferRequest dram_plan;
  dram_plan.set_uuid(9001);
  dram_plan.set_req_id("dram_plan_9001");
  dram_plan.set_dst_mem_type(::tpu_sync::rpc::MEMORY_TYPE_DRAM);
  auto* entry = (*dram_plan.mutable_shard_push_schedules())[0].add_entries();
  entry->set_src_block_id(0);
  entry->set_dst_block_id(0);
  ABSL_ASSERT_OK(host.RegisterActivePlan(9001, dram_plan, /*is_sender=*/false));

  // 2) HBM receiver plan with 0 blocks (total_blocks() == 0).
  ::tpu_sync::rpc::StartTransferRequest zero_hbm_plan;
  zero_hbm_plan.set_uuid(9002);
  zero_hbm_plan.set_req_id("zero_hbm_plan_9002");
  zero_hbm_plan.set_dst_mem_type(::tpu_sync::rpc::MEMORY_TYPE_HBM);
  ABSL_ASSERT_OK(
      host.RegisterActivePlan(9002, zero_hbm_plan, /*is_sender=*/false));

  ABSL_EXPECT_OK(host.WaitForPendingWork());

  // Past the 50ms transfer timeout, neither plan times out or reports a false
  // failure in CompleteReadWithDetails.
  std::this_thread::sleep_for(std::chrono::milliseconds(80));
  CompleteReadResult completions = host.CompleteReadWithDetails();
  EXPECT_THAT(completions.received, testing::IsEmpty());
  EXPECT_THAT(completions.failed, testing::IsEmpty());
  EXPECT_TRUE(host.manager().HasActivePlan(9001));
  EXPECT_TRUE(host.manager().HasActivePlan(9002));

  ABSL_EXPECT_OK(host.UnregisterActivePlan(9001));
  ABSL_EXPECT_OK(host.UnregisterActivePlan(9002));
  completions = host.CompleteReadWithDetails();
  EXPECT_THAT(completions.failed, testing::IsEmpty());
  EXPECT_FALSE(host.manager().HasActivePlan(9001));
  EXPECT_FALSE(host.manager().HasActivePlan(9002));
}

TEST(KVCacheManagerTest,
     RegisterActivePlanReusingSettledUuidPreservesCompletionAndLivePlan) {
  WithPlanSessions<TestKVCacheManager> host(
      /*num_layers=*/1, /*num_shards=*/1, /*slice_byte_size=*/128,
      /*host_blocks=*/4);
  ABSL_ASSERT_OK(host.manager().RegisterPools(
      {DensePool("fa", /*storage_index=*/0, /*base_offset=*/0, /*stride=*/128,
                 /*num_blocks=*/4)}));

  // Subcase 1: Pool-reshard receive settles via UnregisterActivePlan before
  // CompleteReadWithDetails is polled, then the same UUID is reused by
  // RegisterActivePlan.
  ::tpu_sync::rpc::StartTransferRequest pool_recv;
  pool_recv.set_uuid(9101);
  pool_recv.set_req_id("pool_recv_9101");
  pool_recv.set_dst_mem_type(::tpu_sync::rpc::MEMORY_TYPE_HBM);
  pool_recv.set_use_block_chunks(true);
  pool_recv.set_parallelism(1);
  pool_recv.add_transfer_pool_indices(0);
  pool_recv.add_pool_dtype_tags("dtype_a");
  auto* group = pool_recv.add_pool_groups();
  group->add_pool_indices(0);
  group->add_dst_device_block_ids(0);
  group->set_expected_pushes(1);
  group->add_dst_expected_extent_bytes(128);
  auto* pool_entry =
      (*pool_recv.mutable_shard_push_schedules())[0].add_entries();
  pool_entry->set_dst_peer("127.0.0.1:1");
  pool_entry->set_dst_shard_idx(0);
  pool_entry->set_src_block_id(0);
  pool_entry->set_dst_block_id(0);
  pool_entry->set_size_bytes(128);
  pool_entry->set_count(1);

  ABSL_ASSERT_OK(
      host.PoolReshardRegisterRecv(pool_recv, std::vector<int64_t>{0}));
  ABSL_ASSERT_OK(host.UnregisterActivePlan(9101));
  EXPECT_FALSE(host.manager().HasActivePlan(9101));

  ::tpu_sync::rpc::StartTransferRequest sender_plan = pool_recv;
  sender_plan.set_req_id("sender_plan_9101");
  ABSL_ASSERT_OK(
      host.RegisterActivePlan(9101, sender_plan, /*is_sender=*/true));
  EXPECT_TRUE(host.manager().HasActivePlan(9101));

  CompleteReadResult completions = host.CompleteReadWithDetails();
  EXPECT_THAT(completions.failed, testing::ElementsAre("pool_recv_9101"));
  EXPECT_TRUE(host.manager().HasActivePlan(9101));
  ABSL_EXPECT_OK(host.UnregisterActivePlan(9101));

  // Subcase 2: Block receive settles via OnBlockShardsReceived before
  // CompleteReadWithDetails is polled, then the same UUID is reused by a
  // sender RegisterActivePlan.
  ABSL_ASSERT_OK(host.RegisterRecv(/*uuid=*/9102, "block_recv_9102",
                                   /*expected_block_count=*/1));
  ABSL_ASSERT_OK(host.manager().OnBlockShardsReceived(
      /*block_ids=*/{0}, /*shard_ids=*/{0}, /*uuid=*/9102));

  sender_plan.set_uuid(9102);
  sender_plan.set_req_id("sender_plan_9102");
  ABSL_ASSERT_OK(
      host.RegisterActivePlan(9102, sender_plan, /*is_sender=*/true));
  EXPECT_TRUE(host.manager().HasActivePlan(9102));

  completions = host.CompleteReadWithDetails();
  EXPECT_THAT(completions.received, testing::ElementsAre("block_recv_9102"));
  EXPECT_TRUE(host.manager().HasActivePlan(9102));
  ABSL_EXPECT_OK(host.UnregisterActivePlan(9102));
}

TEST(KVCacheManagerTest, ActivePlanWithoutReqIdReportsUnderDefaultReqId) {
  WithPlanSessions<TestKVCacheManager> sender_host(
      /*num_layers=*/1, /*num_shards=*/1, /*slice_byte_size=*/128,
      /*host_blocks=*/4);
  WithPlanSessions<TestKVCacheManager> receiver_host(
      /*num_layers=*/1, /*num_shards=*/1, /*slice_byte_size=*/128,
      /*host_blocks=*/4);
  ::tpu_sync::rpc::StartTransferRequest plan;
  plan.set_uuid(9201);
  plan.clear_req_id();
  plan.set_dst_mem_type(::tpu_sync::rpc::MEMORY_TYPE_HBM);
  auto* entry = (*plan.mutable_shard_push_schedules())[0].add_entries();
  entry->set_dst_peer("127.0.0.1:1");
  entry->set_dst_shard_idx(0);
  entry->set_src_block_id(0);
  entry->set_dst_block_id(1);
  entry->set_size_bytes(128);
  ASSERT_TRUE(plan.req_id().empty());
  ABSL_ASSERT_OK(sender_host.RegisterActivePlan(9201, plan,
                                                /*is_sender=*/true));
  ABSL_ASSERT_OK(receiver_host.RegisterActivePlan(9201, plan,
                                                  /*is_sender=*/false));

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<TransferSession> send_session,
                       sender_host.GetSession(9201));
  send_session->Finish();
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<TransferSession> recv_session,
                       receiver_host.GetSession(9201));
  recv_session->Finish();

  CompleteReadResult sent = sender_host.CompleteReadWithDetails();
  EXPECT_THAT(sent.sent, testing::ElementsAre("resharded_transfer_9201"));
  EXPECT_THAT(sent.failed, testing::IsEmpty());
  EXPECT_THAT(sent.details,
              testing::ElementsAre(testing::Key("resharded_transfer_9201")));
  CompleteReadResult received = receiver_host.CompleteReadWithDetails();
  EXPECT_THAT(received.received,
              testing::ElementsAre("resharded_transfer_9201"));
  EXPECT_THAT(received.failed, testing::IsEmpty());
  EXPECT_THAT(received.details,
              testing::ElementsAre(testing::Key("resharded_transfer_9201")));
}

class ConfigurableFakeKVBackend : public backends::KVBackend {
 public:
  using Handler = std::function<void(std::function<void(absl::Status)>)>;

  explicit ConfigurableFakeKVBackend(
      absl::Status write_status = absl::OkStatus(),
      absl::Status read_status = absl::OkStatus(),
      std::string fail_block_hash = "")
      : write_status_(std::move(write_status)),
        read_status_(std::move(read_status)),
        fail_block_hash_(std::move(fail_block_hash)) {}

  ConfigurableFakeKVBackend(Handler write_handler, Handler read_handler)
      : write_handler_(std::move(write_handler)),
        read_handler_(std::move(read_handler)) {}

  explicit ConfigurableFakeKVBackend(Handler handler)
      : write_handler_(handler), read_handler_(std::move(handler)) {}

  std::string name() const override { return "fake"; }

  void WriteAsync(const backends::BlockKey& key,
                  absl::Span<const backends::HostBufferDescriptor>, size_t,
                  std::function<void(absl::Status)> callback) override {
    if (write_handler_) {
      write_handler_(std::move(callback));
      return;
    }
    if (!fail_block_hash_.empty() && key.block_hash != fail_block_hash_) {
      callback(absl::OkStatus());
      return;
    }
    callback(write_status_);
  }

  void ReadAsync(const backends::BlockKey& key,
                 absl::Span<const backends::HostBufferDescriptor>, size_t,
                 std::function<void(absl::Status)> callback) override {
    if (read_handler_) {
      read_handler_(std::move(callback));
      return;
    }
    if (!fail_block_hash_.empty() && key.block_hash != fail_block_hash_) {
      callback(absl::OkStatus());
      return;
    }
    callback(read_status_);
  }

  void BatchExistsAsync(absl::Span<const backends::BlockKey> keys,
                        std::function<void(std::vector<absl::StatusOr<bool>>)>
                            callback) override {
    callback(std::vector<absl::StatusOr<bool>>(keys.size(), true));
  }

 private:
  absl::Status write_status_;
  absl::Status read_status_;
  std::string fail_block_hash_;
  Handler write_handler_;
  Handler read_handler_;
};

auto StorageBytesLabels(absl::string_view direction,
                        absl::string_view local_rank) {
  return testing::ElementsAre(
      testing::FieldsAre(telemetry::metric_labels::kDirection,
                         std::string(direction)),
      testing::FieldsAre(telemetry::metric_labels::kLocalRank,
                         std::string(local_rank)));
}

TEST(KVCacheManagerTest,
     D2hWriteToBackendAndH2dReadFromBackendEmitStorageBytesTotal) {
  ScopedEnvVar restore_local_rank(telemetry::kLocalRankEnvVar, "3");

  // 2 layers * 128 bytes/slice = 256 bytes per shard per block.
  // For multi_shard_mgr (2 shards), each block has 512 total bytes across both
  // shards (256 bytes for shard 0 and 256 bytes for shard 1).
  TestKVCacheManager single_shard_mgr(/*num_layers=*/2, /*num_shards=*/1,
                                      /*slice_byte_size=*/128,
                                      /*host_blocks=*/2);
  TestKVCacheManager multi_shard_mgr(/*num_layers=*/2, /*num_shards=*/2,
                                     /*slice_byte_size=*/128,
                                     /*host_blocks=*/2);

  auto mock_backend =
      std::make_unique<testing::NiceMock<telemetry::MockMetricsBackend>>();
  telemetry::MockMetricsBackend* raw_mock = mock_backend.get();

  EXPECT_CALL(
      *raw_mock,
      IncrementCounter(testing::Ne(telemetry::metric_names::kStorageBytesTotal),
                       testing::_, testing::_))
      .Times(testing::AnyNumber());

  // 2 blocks transferred across the batch: completed bytes per shard are
  // accumulated (256 * 2 = 512) and recorded once when the final chunk
  // completes.
  EXPECT_CALL(
      *raw_mock,
      IncrementCounter(
          telemetry::metric_names::kStorageBytesTotal,
          StorageBytesLabels(telemetry::metric_labels::kDirectionWrite, "3"),
          512))
      .Times(1);
  EXPECT_CALL(*raw_mock, IncrementCounter(
                             telemetry::metric_names::kStorageBytesTotal,
                             StorageBytesLabels(
                                 telemetry::metric_labels::kDirectionRead, "3"),
                             512))
      .Times(1);

  for (absl::string_view rank : {"0", "1"}) {
    EXPECT_CALL(
        *raw_mock,
        IncrementCounter(
            telemetry::metric_names::kStorageBytesTotal,
            StorageBytesLabels(telemetry::metric_labels::kDirectionWrite, rank),
            512))
        .Times(1);
    EXPECT_CALL(
        *raw_mock,
        IncrementCounter(
            telemetry::metric_names::kStorageBytesTotal,
            StorageBytesLabels(telemetry::metric_labels::kDirectionRead, rank),
            512))
        .Times(1);
  }

  telemetry::ScopedMetricsBackendReset scoped_reset(std::move(mock_backend));

  auto fake_backend = std::make_shared<ConfigurableFakeKVBackend>();

  const std::vector<backends::BlockKey> keys = {
      {.block_hash = "k0", .resolved_key = "/tmp/k0"},
      {.block_hash = "k1", .resolved_key = "/tmp/k1"}};
  const std::vector<int64_t> block_ids = {0, 1};

  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture single_write,
                       single_shard_mgr.D2hWriteToBackend(
                           {fake_backend}, keys, block_ids, block_ids));
  ABSL_EXPECT_OK(single_write.Await());

  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture single_read,
                       single_shard_mgr.H2dReadFromBackend(
                           {fake_backend}, keys, block_ids, block_ids));
  ABSL_EXPECT_OK(single_read.Await());

  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture multi_write,
                       multi_shard_mgr.D2hWriteToBackend({fake_backend}, keys,
                                                         block_ids, block_ids));
  ABSL_EXPECT_OK(multi_write.Await());

  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture multi_read,
                       multi_shard_mgr.H2dReadFromBackend(
                           {fake_backend}, keys, block_ids, block_ids));
  ABSL_EXPECT_OK(multi_read.Await());
}

TEST(KVCacheManagerTest,
     FailedStorageWriteOrReadDoesNotIncrementStorageBytesTotal) {
  TestKVCacheManager manager(/*num_layers=*/2, /*num_shards=*/2,
                             /*slice_byte_size=*/128, /*host_blocks=*/2);

  auto mock_backend =
      std::make_unique<testing::NiceMock<telemetry::MockMetricsBackend>>();
  telemetry::MockMetricsBackend* raw_mock = mock_backend.get();

  EXPECT_CALL(
      *raw_mock,
      IncrementCounter(testing::Ne(telemetry::metric_names::kStorageBytesTotal),
                       testing::_, testing::_))
      .Times(testing::AnyNumber());
  EXPECT_CALL(*raw_mock,
              IncrementCounter(telemetry::metric_names::kStorageBytesTotal,
                               testing::_, testing::_))
      .Times(0);

  telemetry::ScopedMetricsBackendReset scoped_reset(std::move(mock_backend));

  // Block "fail1" fails while block "ok0" succeeds to verify that partial batch
  // completions do not emit metric increments on failure.
  auto fail_backend = std::make_shared<ConfigurableFakeKVBackend>(
      absl::UnavailableError("simulated storage write failure"),
      absl::NotFoundError("simulated storage read failure"),
      /*fail_block_hash=*/"fail1");

  const std::vector<backends::BlockKey> keys = {
      {.block_hash = "ok0", .resolved_key = "/tmp/ok0"},
      {.block_hash = "fail1", .resolved_key = "/tmp/fail1"}};
  const std::vector<int64_t> block_ids = {0, 1};

  TF_ASSERT_OK_AND_ASSIGN(
      raiden::PjRtCopyFuture write_fail,
      manager.D2hWriteToBackend({fail_backend}, keys, block_ids, block_ids));
  EXPECT_THAT(write_fail.Await(), StatusIs(absl::StatusCode::kUnavailable));

  TF_ASSERT_OK_AND_ASSIGN(
      raiden::PjRtCopyFuture read_fail,
      manager.H2dReadFromBackend({fail_backend}, keys, block_ids, block_ids));
  EXPECT_THAT(read_fail.Await(), StatusIs(absl::StatusCode::kNotFound));
}

auto PcieTransferLabels(absl::string_view host_ip,
                        absl::string_view local_rank) {
  return testing::ElementsAre(
      testing::FieldsAre(telemetry::metric_labels::kHostIp,
                         std::string(host_ip)),
      testing::FieldsAre(telemetry::metric_labels::kLocalRank,
                         std::string(local_rank)));
}

TEST(KVCacheManagerTest, D2hWriteToBackendEmitsD2hDmaTelemetry) {
  ScopedEnvVar restore_local_rank(telemetry::kLocalRankEnvVar, "3");

  // 2 layers * 128 bytes/slice = 256 bytes per shard per block.
  TestKVCacheManager single_shard_manager(/*num_layers=*/2, /*num_shards=*/1,
                                          /*slice_byte_size=*/128,
                                          /*host_blocks=*/2);
  TestKVCacheManager multi_shard_manager(/*num_layers=*/2, /*num_shards=*/2,
                                         /*slice_byte_size=*/128,
                                         /*host_blocks=*/2);

  auto mock_backend =
      std::make_unique<testing::NiceMock<telemetry::MockMetricsBackend>>();
  telemetry::MockMetricsBackend* raw_mock_backend = mock_backend.get();

  EXPECT_CALL(*raw_mock_backend,
              IncrementCounter(
                  testing::Ne(telemetry::metric_names::kD2hBytesTotal),
                  testing::_, testing::_))
      .Times(testing::AnyNumber());
  EXPECT_CALL(
      *raw_mock_backend,
      ObserveHistogram(
          testing::AllOf(
              testing::Ne(telemetry::metric_names::kD2hDmaTimeMs),
              testing::Ne(telemetry::metric_names::kD2hTransferTimeMs)),
          testing::_, testing::_))
      .Times(testing::AnyNumber());

  const auto valid_duration_ms =
      testing::AllOf(testing::Ge(0.0), testing::Lt(60'000.0));

  // 2 blocks -> 2 D2hSyncDispatch calls per manager (256 bytes/block/shard).
  EXPECT_CALL(*raw_mock_backend,
              ObserveHistogram(telemetry::metric_names::kD2hTransferTimeMs,
                               testing::IsEmpty(), valid_duration_ms))
      .Times(4);
  EXPECT_CALL(*raw_mock_backend,
              ObserveHistogram(
                  telemetry::metric_names::kD2hDmaTimeMs,
                  PcieTransferLabels(single_shard_manager.local_ip(), "3"),
                  valid_duration_ms))
      .Times(2);
  EXPECT_CALL(*raw_mock_backend,
              IncrementCounter(
                  telemetry::metric_names::kD2hBytesTotal,
                  PcieTransferLabels(single_shard_manager.local_ip(), "3"),
                  256))
      .Times(2);
  for (absl::string_view rank : {"0", "1"}) {
    EXPECT_CALL(*raw_mock_backend,
                ObserveHistogram(
                    telemetry::metric_names::kD2hDmaTimeMs,
                    PcieTransferLabels(multi_shard_manager.local_ip(), rank),
                    valid_duration_ms))
        .Times(2);
    EXPECT_CALL(*raw_mock_backend,
                IncrementCounter(
                    telemetry::metric_names::kD2hBytesTotal,
                    PcieTransferLabels(multi_shard_manager.local_ip(), rank),
                    256))
        .Times(2);
  }

  telemetry::ScopedMetricsBackendReset scoped_reset(std::move(mock_backend));

  auto fake_backend = std::make_shared<ConfigurableFakeKVBackend>();
  const std::vector<backends::BlockKey> keys = {
      {.block_hash = "k0", .resolved_key = "/tmp/k0"},
      {.block_hash = "k1", .resolved_key = "/tmp/k1"}};
  const std::vector<int64_t> block_ids = {0, 1};

  TF_ASSERT_OK_AND_ASSIGN(
      raiden::PjRtCopyFuture single_shard_write_future,
      single_shard_manager.D2hWriteToBackend({fake_backend}, keys, block_ids,
                                             block_ids));
  ABSL_EXPECT_OK(single_shard_write_future.Await());

  TF_ASSERT_OK_AND_ASSIGN(
      raiden::PjRtCopyFuture multi_shard_write_future,
      multi_shard_manager.D2hWriteToBackend({fake_backend}, keys, block_ids,
                                            block_ids));
  ABSL_EXPECT_OK(multi_shard_write_future.Await());
}

TEST(KVCacheManagerTest,
     D2hWriteToBackendTelemetrySurvivesManagerDestructionAndSkipsWhenDisabled) {
  auto fake_backend = std::make_shared<ConfigurableFakeKVBackend>();
  const std::vector<backends::BlockKey> keys = {
      {.block_hash = "k0", .resolved_key = "/tmp/k0"},
      {.block_hash = "k1", .resolved_key = "/tmp/k1"}};
  const std::vector<int64_t> block_ids = {0, 1};

  {
    telemetry::RaidenMetricStore::GetGlobalMetricStore().SetBackends({});
    TestKVCacheManager disabled_telemetry_manager(
        /*num_layers=*/1, /*num_shards=*/1, /*slice_byte_size=*/128,
        /*host_blocks=*/2);
    TF_ASSERT_OK_AND_ASSIGN(
        raiden::PjRtCopyFuture write_future,
        disabled_telemetry_manager.D2hWriteToBackend({fake_backend}, keys,
                                                     block_ids, block_ids));
    ABSL_EXPECT_OK(write_future.Await());
  }

  // Chunk 0 returns a pending DMA future attached to JoinAndRecordTelemetry,
  // chunk 1 fails synchronously in DispatchD2hChunks, and the manager is
  // destroyed before chunk 0 completes. Telemetry must fire without UAF.
  auto [pending_promise, pending_future] = tsl::MakePromise<>();
  class PartialDispatchKVCacheManager : public TestKVCacheManager {
   public:
    explicit PartialDispatchKVCacheManager(tsl::Future<> first_future)
        : TestKVCacheManager(/*num_layers=*/1, /*num_shards=*/2,
                             /*slice_byte_size=*/128, /*host_blocks=*/2),
          first_future_(std::move(first_future)) {}

    absl::StatusOr<std::vector<raiden::PjRtCopyFuture>> DispatchD2hChunks(
        const std::vector<int64_t>&, const std::vector<int64_t>&,
        const std::vector<int64_t>&, std::optional<int64_t>,
        std::optional<size_t>, std::optional<size_t>, std::optional<size_t>,
        int64_t) override {
      if (dispatch_call_count_++ == 0) {
        std::vector<raiden::PjRtCopyFuture> futures;
        futures.push_back(raiden::PjRtCopyFuture(std::move(first_future_), {}));
        return futures;
      }
      return absl::InternalError("simulated partial dispatch failure");
    }

   private:
    int dispatch_call_count_ = 0;
    tsl::Future<> first_future_;
  };

  auto mock_backend =
      std::make_unique<testing::NiceMock<telemetry::MockMetricsBackend>>();
  const auto valid_duration_ms =
      testing::AllOf(testing::Ge(0.0), testing::Lt(60'000.0));
  EXPECT_CALL(*mock_backend,
              ObserveHistogram(telemetry::metric_names::kD2hTransferTimeMs,
                               testing::IsEmpty(), valid_duration_ms))
      .Times(1);
  EXPECT_CALL(*mock_backend,
              ObserveHistogram(telemetry::metric_names::kD2hDmaTimeMs,
                               testing::_, valid_duration_ms))
      .Times(2);
  EXPECT_CALL(*mock_backend,
              IncrementCounter(telemetry::metric_names::kD2hBytesTotal,
                               testing::_, 128))
      .Times(2);
  telemetry::ScopedMetricsBackendReset scoped_reset(std::move(mock_backend));

  {
    PartialDispatchKVCacheManager manager(std::move(pending_future));
    EXPECT_THAT(manager.D2hWriteToBackend({fake_backend}, keys, block_ids,
                                          block_ids),
                StatusIs(absl::StatusCode::kInternal));
  }  // `manager` is destroyed while chunk 0's telemetry callback is pending.
  pending_promise.Set(absl::OkStatus());
}

auto StorageIoErrorLabels(absl::string_view local_rank,
                          absl::string_view direction,
                          absl::string_view error_code) {
  return testing::ElementsAre(
      testing::FieldsAre(telemetry::metric_labels::kLocalRank,
                         std::string(local_rank)),
      testing::FieldsAre(telemetry::metric_labels::kDirection,
                         std::string(direction)),
      testing::FieldsAre(telemetry::metric_labels::kErrorCode,
                         std::string(error_code)));
}

TEST(KVCacheManagerTest, FailedStorageWriteOrReadEmitsStorageIoErrorsTotal) {
  ScopedEnvVar restore_local_rank(telemetry::kLocalRankEnvVar, "3");

  TestKVCacheManager single_shard_manager(/*num_layers=*/1, /*num_shards=*/1,
                                          /*slice_byte_size=*/128,
                                          /*host_blocks=*/2);
  TestKVCacheManager multi_shard_manager(/*num_layers=*/1, /*num_shards=*/2,
                                         /*slice_byte_size=*/128,
                                         /*host_blocks=*/2);

  auto mock_backend =
      std::make_unique<testing::NiceMock<telemetry::MockMetricsBackend>>();
  telemetry::MockMetricsBackend* raw_mock_backend = mock_backend.get();

  EXPECT_CALL(*raw_mock_backend,
              IncrementCounter(
                  testing::Ne(telemetry::metric_names::kStorageIoErrorsTotal),
                  testing::_, testing::_))
      .Times(testing::AnyNumber());

  EXPECT_CALL(
      *raw_mock_backend,
      IncrementCounter(
          telemetry::metric_names::kStorageIoErrorsTotal,
          StorageIoErrorLabels("3", telemetry::metric_labels::kDirectionWrite,
                               "UNAVAILABLE"),
          1))
      .Times(1);
  EXPECT_CALL(
      *raw_mock_backend,
      IncrementCounter(
          telemetry::metric_names::kStorageIoErrorsTotal,
          StorageIoErrorLabels("3", telemetry::metric_labels::kDirectionRead,
                               "NOT_FOUND"),
          1))
      .Times(1);
  for (absl::string_view rank : {"0", "1"}) {
    EXPECT_CALL(
        *raw_mock_backend,
        IncrementCounter(telemetry::metric_names::kStorageIoErrorsTotal,
                         StorageIoErrorLabels(
                             rank, telemetry::metric_labels::kDirectionWrite,
                             "UNAVAILABLE"),
                         1))
        .Times(1);
    EXPECT_CALL(
        *raw_mock_backend,
        IncrementCounter(
            telemetry::metric_names::kStorageIoErrorsTotal,
            StorageIoErrorLabels(rank, telemetry::metric_labels::kDirectionRead,
                                 "NOT_FOUND"),
            1))
        .Times(1);
  }

  telemetry::ScopedMetricsBackendReset scoped_reset(std::move(mock_backend));

  auto succeeding_backend = std::make_shared<ConfigurableFakeKVBackend>();
  auto failing_backend = std::make_shared<ConfigurableFakeKVBackend>(
      absl::UnavailableError("simulated storage write failure"),
      absl::NotFoundError("simulated storage read failure"),
      /*fail_block_hash=*/"fail1");

  const std::vector<backends::BlockKey> keys = {
      {.block_hash = "ok0", .resolved_key = "/tmp/ok0"},
      {.block_hash = "fail1", .resolved_key = "/tmp/fail1"}};
  const std::vector<int64_t> block_ids = {0, 1};

  // Succeeding write/read must not increment storage_io_errors_total.
  TF_ASSERT_OK_AND_ASSIGN(
      raiden::PjRtCopyFuture ok_write_future,
      single_shard_manager.D2hWriteToBackend({succeeding_backend}, keys,
                                             block_ids, block_ids));
  ABSL_EXPECT_OK(ok_write_future.Await());
  TF_ASSERT_OK_AND_ASSIGN(
      raiden::PjRtCopyFuture ok_read_future,
      single_shard_manager.H2dReadFromBackend({succeeding_backend}, keys,
                                              block_ids, block_ids));
  ABSL_EXPECT_OK(ok_read_future.Await());

  // Failing block "fail1" increments storage_io_errors_total once per shard.
  TF_ASSERT_OK_AND_ASSIGN(
      raiden::PjRtCopyFuture single_shard_write_future,
      single_shard_manager.D2hWriteToBackend({failing_backend}, keys, block_ids,
                                             block_ids));
  EXPECT_THAT(single_shard_write_future.Await(),
              StatusIs(absl::StatusCode::kUnavailable));
  TF_ASSERT_OK_AND_ASSIGN(
      raiden::PjRtCopyFuture single_shard_read_future,
      single_shard_manager.H2dReadFromBackend({failing_backend}, keys,
                                              block_ids, block_ids));
  EXPECT_THAT(single_shard_read_future.Await(),
              StatusIs(absl::StatusCode::kNotFound));

  TF_ASSERT_OK_AND_ASSIGN(
      raiden::PjRtCopyFuture multi_shard_write_future,
      multi_shard_manager.D2hWriteToBackend({failing_backend}, keys, block_ids,
                                            block_ids));
  EXPECT_THAT(multi_shard_write_future.Await(),
              StatusIs(absl::StatusCode::kUnavailable));
  TF_ASSERT_OK_AND_ASSIGN(
      raiden::PjRtCopyFuture multi_shard_read_future,
      multi_shard_manager.H2dReadFromBackend({failing_backend}, keys, block_ids,
                                             block_ids));
  EXPECT_THAT(multi_shard_read_future.Await(),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST(KVCacheManagerTest, DmaFailureDoesNotEmitStorageIoErrorsTotal) {
  class FailingDmaKVCacheManager : public TestKVCacheManager {
   public:
    FailingDmaKVCacheManager()
        : TestKVCacheManager(/*num_layers=*/1, /*num_shards=*/1,
                             /*slice_byte_size=*/128, /*host_blocks=*/2) {}

    absl::StatusOr<std::vector<raiden::PjRtCopyFuture>> DispatchD2hChunks(
        const std::vector<int64_t>&, const std::vector<int64_t>&,
        const std::vector<int64_t>&, std::optional<int64_t>,
        std::optional<size_t>, std::optional<size_t>, std::optional<size_t>,
        int64_t) override {
      std::vector<raiden::PjRtCopyFuture> futures;
      futures.push_back(raiden::PjRtCopyFuture(
          xla::Future<>(absl::DataLossError("simulated D2H DMA failure")), {}));
      return futures;
    }

    absl::StatusOr<raiden::PjRtCopyFuture> H2dSyncDispatch(
        const std::vector<int64_t>&, const std::vector<int64_t>&,
        const std::vector<int64_t>&, std::optional<int64_t>,
        std::optional<size_t>, std::optional<size_t>,
        std::optional<size_t>) override {
      return raiden::PjRtCopyFuture(
          xla::Future<>(absl::DataLossError("simulated H2D DMA failure")), {});
    }
  };

  FailingDmaKVCacheManager manager;
  auto mock_backend =
      std::make_unique<testing::NiceMock<telemetry::MockMetricsBackend>>();
  EXPECT_CALL(*mock_backend,
              IncrementCounter(telemetry::metric_names::kStorageIoErrorsTotal,
                               testing::_, testing::_))
      .Times(0);
  telemetry::ScopedMetricsBackendReset scoped_reset(std::move(mock_backend));

  auto succeeding_backend = std::make_shared<ConfigurableFakeKVBackend>();
  const std::vector<backends::BlockKey> keys = {
      {.block_hash = "b0", .resolved_key = "/tmp/b0"}};

  TF_ASSERT_OK_AND_ASSIGN(
      raiden::PjRtCopyFuture d2h_write_future,
      manager.D2hWriteToBackend({succeeding_backend}, keys, {0}, {0}));
  EXPECT_THAT(d2h_write_future.Await(), StatusIs(absl::StatusCode::kDataLoss));

  TF_ASSERT_OK_AND_ASSIGN(
      raiden::PjRtCopyFuture h2d_read_future,
      manager.H2dReadFromBackend({succeeding_backend}, keys, {0}, {0}));
  EXPECT_THAT(h2d_read_future.Await(), StatusIs(absl::StatusCode::kDataLoss));
}

TEST(KVCacheManagerTest,
     FailedStorageIoWithEmptyShardRanksRecordsUnknownLocalRank) {
  TestKVCacheManager manager(/*num_layers=*/1, /*num_shards=*/1,
                             /*slice_byte_size=*/128, /*host_blocks=*/1);
  telemetry::RaidenMetricStore::GetGlobalMetricStore().SetBackends({});

  std::function<void(absl::Status)> pending_read_callback;
  auto deferred_backend = std::make_shared<ConfigurableFakeKVBackend>(
      [&pending_read_callback](std::function<void(absl::Status)> callback) {
        pending_read_callback = std::move(callback);
      });

  const std::vector<backends::BlockKey> keys = {
      {.block_hash = "b0", .resolved_key = "/tmp/b0"}};
  TF_ASSERT_OK_AND_ASSIGN(
      raiden::PjRtCopyFuture read_future,
      manager.H2dReadFromBackend({deferred_backend}, keys, {0}, {0}));
  ASSERT_TRUE(pending_read_callback != nullptr);

  auto mock_backend =
      std::make_unique<testing::NiceMock<telemetry::MockMetricsBackend>>();
  EXPECT_CALL(*mock_backend,
              IncrementCounter(
                  telemetry::metric_names::kStorageIoErrorsTotal,
                  StorageIoErrorLabels("unknown",
                                       telemetry::metric_labels::kDirectionRead,
                                       "UNAVAILABLE"),
                  1))
      .Times(1);
  telemetry::ScopedMetricsBackendReset scoped_reset(std::move(mock_backend));

  pending_read_callback(absl::UnavailableError("simulated read failure"));
  EXPECT_THAT(read_future.Await(), StatusIs(absl::StatusCode::kUnavailable));
}

void AdvanceSteadyClock(std::chrono::nanoseconds delta) {
  const std::chrono::steady_clock::time_point start =
      std::chrono::steady_clock::now();
  while (std::chrono::steady_clock::now() < start + delta) {
  }
}

// Matches the {local_rank, direction} labels of kStorageIoTimeMs.
auto StorageIoLabels(absl::string_view local_rank,
                     absl::string_view direction) {
  return testing::ElementsAre(
      testing::FieldsAre(telemetry::metric_labels::kLocalRank,
                         std::string(local_rank)),
      testing::FieldsAre(telemetry::metric_labels::kDirection,
                         std::string(direction)));
}

TEST(KVCacheManagerTest,
     D2hWriteToBackendAndH2dReadFromBackendEmitStorageIoTimeMs) {
  // LOCAL_RANK=3 so a single-shard label taken from the shard index instead of
  // the rank env var fails.
  ScopedEnvVar restore_local_rank(telemetry::kLocalRankEnvVar, "3");

  TestKVCacheManager single_shard_mgr(/*num_layers=*/1, /*num_shards=*/1,
                                      /*slice_byte_size=*/128,
                                      /*host_blocks=*/2);
  TestKVCacheManager multi_shard_mgr(/*num_layers=*/1, /*num_shards=*/2,
                                     /*slice_byte_size=*/128,
                                     /*host_blocks=*/2);

  auto mock_backend =
      std::make_unique<testing::NiceMock<telemetry::MockMetricsBackend>>();
  telemetry::MockMetricsBackend* raw_mock = mock_backend.get();

  EXPECT_CALL(
      *raw_mock,
      ObserveHistogram(testing::Ne(telemetry::metric_names::kStorageIoTimeMs),
                       testing::_, testing::_))
      .Times(testing::AnyNumber());

  double shard0_write_ms = 0.0;
  double shard1_write_ms = 0.0;

  // Single-shard write must read local rank from env var ("3").
  EXPECT_CALL(
      *raw_mock,
      ObserveHistogram(
          telemetry::metric_names::kStorageIoTimeMs,
          StorageIoLabels("3", telemetry::metric_labels::kDirectionWrite),
          testing::Gt(0.0)));
  // Multi-shard write records one observation per shard with the same duration.
  EXPECT_CALL(
      *raw_mock,
      ObserveHistogram(
          telemetry::metric_names::kStorageIoTimeMs,
          StorageIoLabels("0", telemetry::metric_labels::kDirectionWrite),
          testing::Gt(0.0)))
      .WillOnce(testing::SaveArg<2>(&shard0_write_ms));
  EXPECT_CALL(
      *raw_mock,
      ObserveHistogram(
          telemetry::metric_names::kStorageIoTimeMs,
          StorageIoLabels("1", telemetry::metric_labels::kDirectionWrite),
          testing::Gt(0.0)))
      .WillOnce(testing::SaveArg<2>(&shard1_write_ms));
  // Multi-shard read records one observation per shard with direction="read".
  EXPECT_CALL(*raw_mock, ObserveHistogram(
                             telemetry::metric_names::kStorageIoTimeMs,
                             StorageIoLabels(
                                 "0", telemetry::metric_labels::kDirectionRead),
                             testing::Gt(0.0)));
  EXPECT_CALL(*raw_mock, ObserveHistogram(
                             telemetry::metric_names::kStorageIoTimeMs,
                             StorageIoLabels(
                                 "1", telemetry::metric_labels::kDirectionRead),
                             testing::Gt(0.0)));

  telemetry::ScopedMetricsBackendReset scoped_reset(std::move(mock_backend));

  auto fake_backend = std::make_shared<ConfigurableFakeKVBackend>(
      [](std::function<void(absl::Status)> cb) {
        AdvanceSteadyClock(std::chrono::microseconds(100));
        cb(absl::OkStatus());
      });

  const std::vector<backends::BlockKey> keys = {{.block_hash = "k0"},
                                                {.block_hash = "k1"}};
  const std::vector<int64_t> block_ids = {0, 1};

  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture single_write,
                       single_shard_mgr.D2hWriteToBackend(
                           {fake_backend}, keys, block_ids, block_ids));
  ABSL_EXPECT_OK(single_write.Await());

  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture multi_write,
                       multi_shard_mgr.D2hWriteToBackend({fake_backend}, keys,
                                                         block_ids, block_ids));
  ABSL_EXPECT_OK(multi_write.Await());

  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture multi_read,
                       multi_shard_mgr.H2dReadFromBackend(
                           {fake_backend}, keys, block_ids, block_ids));
  ABSL_EXPECT_OK(multi_read.Await());

  // Both shards in a multi-shard manager must observe the exact same non-zero
  // batch duration (shard 0 must not clamp shard 1 to 0.0 ms).
  EXPECT_DOUBLE_EQ(shard0_write_ms, shard1_write_ms);
}

TEST(KVCacheManagerTest,
     StorageIoTimeMsClampsOverlappingBatchesAndSeparatesDirections) {
  ScopedUnsetLocalRank unset_local_rank;

  TestKVCacheManager manager(/*num_layers=*/1, /*num_shards=*/1,
                             /*slice_byte_size=*/128, /*host_blocks=*/3);

  auto mock_backend =
      std::make_unique<testing::NiceMock<telemetry::MockMetricsBackend>>();
  telemetry::MockMetricsBackend* raw_mock = mock_backend.get();

  EXPECT_CALL(
      *raw_mock,
      ObserveHistogram(testing::Ne(telemetry::metric_names::kStorageIoTimeMs),
                       testing::_, testing::_))
      .Times(testing::AnyNumber());

  double write_sample_1 = 0.0;
  double write_sample_2 = 0.0;
  double read_sample = 0.0;
  EXPECT_CALL(
      *raw_mock,
      ObserveHistogram(
          telemetry::metric_names::kStorageIoTimeMs,
          StorageIoLabels("0", telemetry::metric_labels::kDirectionWrite),
          testing::Ge(0.0)))
      .WillOnce(testing::SaveArg<2>(&write_sample_1))
      .WillOnce(testing::SaveArg<2>(&write_sample_2));
  EXPECT_CALL(*raw_mock, ObserveHistogram(
                             telemetry::metric_names::kStorageIoTimeMs,
                             StorageIoLabels(
                                 "0", telemetry::metric_labels::kDirectionRead),
                             testing::Ge(0.0)))
      .WillOnce(testing::SaveArg<2>(&read_sample));

  telemetry::ScopedMetricsBackendReset scoped_reset(std::move(mock_backend));

  absl::Mutex cb_mu;
  std::vector<std::function<void(absl::Status)>> pending_write_cbs;
  std::function<void(absl::Status)> pending_read_cb;

  auto fake_backend = std::make_shared<ConfigurableFakeKVBackend>(
      [&](std::function<void(absl::Status)> cb) {
        absl::MutexLock lock(cb_mu);
        pending_write_cbs.push_back(std::move(cb));
      },
      [&](std::function<void(absl::Status)> cb) {
        absl::MutexLock lock(cb_mu);
        pending_read_cb = std::move(cb);
      });

  // Start two overlapping write batches and one overlapping read batch so all
  // three capture their start_ns before any batch completes.
  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture write_fut1,
                       manager.D2hWriteToBackend(
                           {fake_backend}, {{.block_hash = "w0"}}, {0}, {0}));
  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture write_fut2,
                       manager.D2hWriteToBackend(
                           {fake_backend}, {{.block_hash = "w1"}}, {1}, {1}));
  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture read_fut,
                       manager.H2dReadFromBackend(
                           {fake_backend}, {{.block_hash = "r0"}}, {2}, {2}));

  {
    absl::MutexLock lock(cb_mu);
    auto all_enqueued = [&]() {
      return pending_write_cbs.size() == 2 && pending_read_cb != nullptr;
    };
    cb_mu.Await(absl::Condition(&all_enqueued));
  }

  AdvanceSteadyClock(std::chrono::milliseconds(15));

  std::function<void(absl::Status)> w_cb1;
  std::function<void(absl::Status)> w_cb2;
  std::function<void(absl::Status)> r_cb;
  {
    absl::MutexLock lock(cb_mu);
    w_cb1 = std::move(pending_write_cbs[0]);
    w_cb2 = std::move(pending_write_cbs[1]);
    r_cb = std::move(pending_read_cb);
  }

  // Complete write batch 1 first (advances write_busy_until_ns after ~15 ms),
  // then immediately complete write batch 2 and the read batch.
  const std::chrono::steady_clock::time_point pre_cb =
      std::chrono::steady_clock::now();
  w_cb1(absl::OkStatus());
  w_cb2(absl::OkStatus());
  const std::chrono::steady_clock::time_point post_cb =
      std::chrono::steady_clock::now();
  r_cb(absl::OkStatus());

  ABSL_EXPECT_OK(write_fut1.Await());
  ABSL_EXPECT_OK(write_fut2.Await());
  ABSL_EXPECT_OK(read_fut.Await());

  const double cb_window_ms =
      std::chrono::duration_cast<std::chrono::nanoseconds>(post_cb - pre_cb)
          .count() /
      1e6;

  EXPECT_GE(write_sample_1, 10.0);
  // Write batch 2 started >= 10 ms before pre_cb, so an unclamped batch 2
  // duration would exceed cb_window_ms by >= 10 ms; clamping against batch 1's
  // completion watermark bounds write_sample_2 to [pre_cb, post_cb].
  EXPECT_LE(write_sample_2, cb_window_ms + 1e-3);
  // Read direction uses an independent watermark and is not clamped by write.
  EXPECT_GE(read_sample, 10.0);
}

TEST(KVCacheManagerTest, StorageIoTimeMsSkippedOnFailedTransfers) {
  auto mock_backend =
      std::make_unique<testing::NiceMock<telemetry::MockMetricsBackend>>();
  telemetry::MockMetricsBackend* raw_mock = mock_backend.get();

  EXPECT_CALL(
      *raw_mock,
      ObserveHistogram(testing::Ne(telemetry::metric_names::kStorageIoTimeMs),
                       testing::_, testing::_))
      .Times(testing::AnyNumber());
  EXPECT_CALL(*raw_mock,
              ObserveHistogram(telemetry::metric_names::kStorageIoTimeMs,
                               testing::_, testing::_))
      .Times(0);

  telemetry::ScopedMetricsBackendReset scoped_reset(std::move(mock_backend));

  TestKVCacheManager manager(/*num_layers=*/1, /*num_shards=*/1,
                             /*slice_byte_size=*/128, /*host_blocks=*/2);

  // Partial batch failure: chunk 0 ("fail") fails while chunk 1 ("ok")
  // succeeds, so a failed chunk that incremented completed_storage_io_chunks
  // would let the succeeding chunk reach total_chunks and emit a sample.
  auto partial_fail_backend = std::make_shared<ConfigurableFakeKVBackend>(
      absl::UnavailableError("simulated storage write failure"),
      absl::NotFoundError("simulated storage read failure"),
      /*fail_block_hash=*/"fail");

  const std::vector<backends::BlockKey> keys = {{.block_hash = "fail"},
                                                {.block_hash = "ok"}};
  const std::vector<int64_t> block_ids = {0, 1};

  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture write_fail,
                       manager.D2hWriteToBackend({partial_fail_backend}, keys,
                                                 block_ids, block_ids));
  EXPECT_THAT(write_fail.Await(), StatusIs(absl::StatusCode::kUnavailable));

  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture read_fail,
                       manager.H2dReadFromBackend({partial_fail_backend}, keys,
                                                  block_ids, block_ids));
  EXPECT_THAT(read_fail.Await(), StatusIs(absl::StatusCode::kNotFound));
}

// D2hWrite (pipelined, 2 chunks) and H2dWrite (single chunk) both push with
// explicit destinations (op 6); with op 6 on Peregrine they must carry the
// receiver's Peregrine endpoint through to the transport.
TEST(KVCacheManagerTest, D2hWriteAndH2dWriteOverPeregrineOp6Succeed) {
  auto cleanup =
      absl::MakeCleanup([] { unsetenv("TPU_RAIDEN_ENABLE_PEREGRINE"); });
  setenv("TPU_RAIDEN_ENABLE_PEREGRINE", "6", 1);

  TestD2hKVCacheManager sender(/*num_layers=*/1, /*num_shards=*/1,
                               /*slice_byte_size=*/128, /*host_blocks=*/2);
  TestKVCacheManager receiver(/*num_layers=*/1, /*num_shards=*/1,
                              /*slice_byte_size=*/128, /*host_blocks=*/2);

  ASSERT_TRUE(receiver.local_port().has_value());
  ASSERT_GT(receiver.peregrine_local_port(), 0);
  const std::string data_ep =
      absl::StrCat(receiver.local_ip(), ":", *receiver.local_port());
  const transport::PeerEndpoint receiver_peer(
      data_ep,
      absl::StrCat(receiver.local_ip(), ":", receiver.peregrine_local_port()));

  TF_ASSERT_OK_AND_ASSIGN(
      absl::Span<uint8_t> sender_span,
      sender.GetHostBuffer(/*layer_idx=*/0, /*shard_idx=*/0));
  TF_ASSERT_OK_AND_ASSIGN(
      absl::Span<uint8_t> receiver_span,
      receiver.GetHostBuffer(/*layer_idx=*/0, /*shard_idx=*/0));
  uint8_t* sender_buf = sender_span.data();
  uint8_t* receiver_buf = receiver_span.data();
  ASSERT_NE(sender_buf, nullptr);
  ASSERT_NE(receiver_buf, nullptr);

  std::memset(sender_buf, 0xA5, 128);
  std::memset(sender_buf + 128, 0x5A, 128);
  std::memset(receiver_buf, 0, 256);

  TF_ASSERT_OK_AND_ASSIGN(
      auto d2h_res,
      sender.D2hWrite(receiver_peer, /*src_device=*/{0, 1}, /*src_host=*/{0, 1},
                      /*dst_host=*/{0, 1}, /*copy_sizes=*/{1, 1}));
  ABSL_ASSERT_OK(d2h_res.Await());
  EXPECT_TRUE(std::all_of(receiver_buf, receiver_buf + 128,
                          [](uint8_t v) { return v == 0xA5; }));
  EXPECT_TRUE(std::all_of(receiver_buf + 128, receiver_buf + 256,
                          [](uint8_t v) { return v == 0x5A; }));

  std::memset(sender_buf, 0x3C, 128);
  std::memset(receiver_buf, 0, 256);
  TF_ASSERT_OK_AND_ASSIGN(
      auto h2d_res,
      sender.H2dWrite(receiver_peer, /*src_host=*/{0}, /*dst_host=*/{1},
                      /*dst_device=*/{0}, /*copy_sizes=*/{1}));
  ABSL_ASSERT_OK(h2d_res.Await());
  EXPECT_TRUE(std::all_of(receiver_buf + 128, receiver_buf + 256,
                          [](uint8_t v) { return v == 0x3C; }));
  // Both writes went over Peregrine: no socket to the data port was pooled.
  EXPECT_EQ(sender.transport_server()->IdleConnectionCount(data_ep), 0u);

  // The data endpoint alone is pushed over the socket backend, which leaves
  // its socket in the pool.
  TF_ASSERT_OK_AND_ASSIGN(
      auto socket_res,
      sender.H2dWrite(data_ep, /*src_host=*/{0}, /*dst_host=*/{1},
                      /*dst_device=*/{0}, /*copy_sizes=*/{1}));
  ABSL_ASSERT_OK(socket_res.Await());
  EXPECT_GT(sender.transport_server()->IdleConnectionCount(data_ep), 0u);
}

class CapturingSliceKVBackend : public backends::KVBackend {
 public:
  CapturingSliceKVBackend() : backends::KVBackend({}) {}
  std::string name() const override { return "capturing"; }

  void WriteAsync(const backends::BlockKey& /*key*/,
                  absl::Span<const backends::HostBufferDescriptor> slices,
                  size_t /*total_bytes*/,
                  std::function<void(absl::Status)> callback) override {
    absl::MutexLock lock(mu_);
    captured_slices_.assign(slices.begin(), slices.end());
    if (callback) callback(absl::OkStatus());
  }

  void ReadAsync(const backends::BlockKey& /*key*/,
                 absl::Span<const backends::HostBufferDescriptor> slices,
                 size_t /*total_bytes*/,
                 std::function<void(absl::Status)> callback) override {
    absl::MutexLock lock(mu_);
    captured_slices_.assign(slices.begin(), slices.end());
    if (callback) callback(absl::OkStatus());
  }

  void BatchExistsAsync(absl::Span<const backends::BlockKey> keys,
                        std::function<void(std::vector<absl::StatusOr<bool>>)>
                            callback) override {
    if (callback) {
      callback(std::vector<absl::StatusOr<bool>>(keys.size(), true));
    }
  }

  std::vector<backends::HostBufferDescriptor> captured_slices() const {
    absl::MutexLock lock(mu_);
    return captured_slices_;
  }

 private:
  mutable absl::Mutex mu_;
  std::vector<backends::HostBufferDescriptor> captured_slices_
      ABSL_GUARDED_BY(mu_);
};

TEST(KVCacheManagerTest, ResolveBlockSlicesPropagatesShmFdAndOffset) {
  int next_region_idx = 0;
  HostBufferAllocator fake_shm_allocator =
      [&](size_t size_bytes, const xla::PjRtDevice* /*device*/)
      -> absl::StatusOr<HostBufferAllocation> {
    auto buf = std::make_shared<std::vector<uint8_t>>(size_bytes, 0);
    HostBufferAllocation alloc;
    alloc.ptr = buf->data();
    alloc.size = size_bytes;
    alloc.fd = 77;
    alloc.fd_offset = 4096 + static_cast<int64_t>(next_region_idx++) * 8192;
    alloc.owner = buf;
    return alloc;
  };

  // 2 layers, 1 shard, 128 bytes per block, 4 host blocks.
  KVCacheManagerBase manager(
      /*num_layers=*/2, /*num_shards=*/1,
      /*slice_byte_size=*/128, /*local_port=*/std::nullopt,
      /*host_blocks_to_allocate=*/4, /*parallelism=*/1, fake_shm_allocator);

  EXPECT_EQ(manager.GetHostFd(0, 0), 77);
  EXPECT_EQ(manager.GetHostFdOffset(0, 0), 4096);
  EXPECT_EQ(manager.GetHostFd(1, 0), 77);
  EXPECT_EQ(manager.GetHostFdOffset(1, 0), 4096 + 8192);

  auto backend = std::make_shared<CapturingSliceKVBackend>();
  // Staging block 2 sits at offset 2 * 128 = 256 within each layer's region.
  TF_ASSERT_OK_AND_ASSIGN(
      raiden::PjRtCopyFuture read_fut,
      manager.H2dReadFromBackend({backend}, {{.block_hash = "b0"}},
                                 /*staging_block_ids=*/{2},
                                 /*dst_block_ids=*/{2}));
  // Manager has no device buffers so H2D fails after ReadAsync finishes,
  // after `backend` has already captured the resolved HostBufferDescriptors.
  (void)read_fut.Await();

  const std::vector<backends::HostBufferDescriptor> slices =
      backend->captured_slices();
  ASSERT_EQ(slices.size(), 2);
  EXPECT_EQ(slices[0].fd, 77);
  EXPECT_EQ(slices[0].offset, 4096 + 2 * 128);
  EXPECT_EQ(slices[0].size, 128);
  EXPECT_EQ(slices[1].fd, 77);
  EXPECT_EQ(slices[1].offset, 4096 + 8192 + 2 * 128);
  EXPECT_EQ(slices[1].size, 128);

  // Replacing host buffers with external pointers clears stale shm metadata.
  std::vector<uint8_t> ext0(4 * 128, 0);
  std::vector<uint8_t> ext1(4 * 128, 0);
  manager.SetExternalHostPointers({ext0.data(), ext1.data()},
                                  {ext0.size(), ext1.size()});
  EXPECT_EQ(manager.GetHostFd(0, 0), -1);
  EXPECT_EQ(manager.GetHostFdOffset(0, 0), 0);
  EXPECT_EQ(manager.GetHostFd(1, 0), -1);
  EXPECT_EQ(manager.GetHostFdOffset(1, 0), 0);
}

class AllocatorTestKVCacheManager : public KVCacheManagerBase {
 public:
  AllocatorTestKVCacheManager(size_t num_layers, size_t num_shards,
                              size_t slice_byte_size, int host_blocks,
                              HostBufferAllocator host_allocator)
      : KVCacheManagerBase(num_layers, num_shards, slice_byte_size,
                           /*local_port=*/std::nullopt, host_blocks,
                           /*parallelism=*/1, std::move(host_allocator)) {
    buffer_holds_.resize(num_layers);
    for (size_t l = 0; l < num_layers; ++l) {
      buffer_holds_[l].holds.resize(num_shards);
    }
  }

  void SetDeviceAndPhysicalSize(size_t layer_idx, const xla::PjRtDevice* device,
                                size_t physical_size) {
    buffer_holds_[layer_idx].physical_size = physical_size;
    major_dim_size_ = 1;
    for (auto& shard : layers_[layer_idx].shards) {
      shard.device = device;
      shard.device_size = physical_size;
    }
  }
};

TEST(KVCacheManagerTest, EnsureHostMirrorCoversUpdatesShmFdAndForwardsDevice) {
  int call_idx = 0;
  const xla::PjRtDevice* last_device = nullptr;
  const auto* fake_device = reinterpret_cast<const xla::PjRtDevice*>(0x1234);

  HostBufferAllocator fake_shm_allocator = [&](size_t size_bytes,
                                               const xla::PjRtDevice* device)
      -> absl::StatusOr<HostBufferAllocation> {
    last_device = device;
    auto buf = std::make_shared<std::vector<uint8_t>>(size_bytes, 0);
    HostBufferAllocation alloc;
    alloc.ptr = buf->data();
    alloc.size = size_bytes;
    alloc.fd = 50 + call_idx;
    alloc.fd_offset = 4096 + static_cast<int64_t>(call_idx) * 16384;
    alloc.owner = buf;
    ++call_idx;
    return alloc;
  };

  // Initial host mirror holds 2 blocks (256 B); RegisterPools grows it to 8.
  AllocatorTestKVCacheManager manager(
      /*num_layers=*/1, /*num_shards=*/1, /*slice_byte_size=*/128,
      /*host_blocks=*/2, fake_shm_allocator);
  EXPECT_EQ(manager.GetHostFd(0, 0), 50);
  EXPECT_EQ(manager.GetHostFdOffset(0, 0), 4096);

  manager.SetDeviceAndPhysicalSize(/*layer_idx=*/0, fake_device, 8 * 128);
  ABSL_ASSERT_OK(manager.RegisterPools({DensePool("kind_a", 0, 0, 128, 8)}));
  EXPECT_EQ(last_device, fake_device);
  EXPECT_EQ(manager.GetHostFd(0, 0), 51);
  EXPECT_EQ(manager.GetHostFdOffset(0, 0), 4096 + 16384);

  auto backend = std::make_shared<CapturingSliceKVBackend>();
  TF_ASSERT_OK_AND_ASSIGN(
      raiden::PjRtCopyFuture read_fut,
      manager.H2dReadFromBackend({backend}, {{.block_hash = "b5"}},
                                 /*staging_block_ids=*/{5},
                                 /*dst_block_ids=*/{5}));
  (void)read_fut.Await();

  const std::vector<backends::HostBufferDescriptor> slices =
      backend->captured_slices();
  ASSERT_EQ(slices.size(), 1);
  EXPECT_EQ(slices[0].fd, 51);
  EXPECT_EQ(slices[0].offset, 4096 + 16384 + 5 * 128);
  EXPECT_EQ(slices[0].size, 128);
}

class HostMemoryRecordingKVBackend : public CapturingSliceKVBackend {
 public:
  absl::Status OnHostMemoryInitialized(
      absl::Span<const backends::HostBufferDescriptor> shard_regions) override {
    regions_.assign(shard_regions.begin(), shard_regions.end());
    return absl::OkStatus();
  }

  const std::vector<backends::HostBufferDescriptor>& regions() const {
    return regions_;
  }

 private:
  std::vector<backends::HostBufferDescriptor> regions_;
};

TEST(KVCacheManagerTest, RegisterKVBackendsInvokesOnHostMemoryInitialized) {
  auto recording_backend = std::make_shared<HostMemoryRecordingKVBackend>();
  ABSL_ASSERT_OK(KVBackendFactory::Instance().RegisterBackend(
      "host_mem_recording_backend",
      [recording_backend](const BackendConfig& /*config*/)
          -> absl::StatusOr<std::shared_ptr<backends::KVBackend>> {
        return recording_backend;
      }));

  int region_idx = 0;
  HostBufferAllocator fake_shm_allocator = [&](size_t size_bytes,
                                               const xla::PjRtDevice* /*dev*/)
      -> absl::StatusOr<HostBufferAllocation> {
    auto buf = std::make_shared<std::vector<uint8_t>>(size_bytes, 0);
    HostBufferAllocation alloc;
    alloc.ptr = buf->data();
    alloc.size = size_bytes;
    alloc.fd = 90 + region_idx;
    alloc.fd_offset = 4096 * (region_idx + 1);
    alloc.owner = buf;
    ++region_idx;
    return alloc;
  };

  AllocatorTestKVCacheManager manager(
      /*num_layers=*/2, /*num_shards=*/1, /*slice_byte_size=*/128,
      /*host_blocks=*/2, fake_shm_allocator);

  BackendConfig cfg;
  cfg.type = "host_mem_recording_backend";
  cfg.parallelism.tp_rank = 0;
  cfg.parallelism.tp_size = 1;
  manager.RegisterKVBackends({cfg});

  ASSERT_EQ(recording_backend->regions().size(), 2);
  EXPECT_EQ(recording_backend->regions()[0].size, 256);
  EXPECT_EQ(recording_backend->regions()[0].fd, 90);
  EXPECT_EQ(recording_backend->regions()[0].offset, 4096);
  EXPECT_EQ(recording_backend->regions()[1].size, 256);
  EXPECT_EQ(recording_backend->regions()[1].fd, 91);
  EXPECT_EQ(recording_backend->regions()[1].offset, 8192);
}

TEST(KVCacheManagerTest,
     RegisterPoolsRejectsHostMirrorGrowthAfterBackendRegistration) {
  const std::string scratch_dir =
      absl::StrCat(testing::TempDir(), "/pool_mirror_after_backend_", getpid());
  std::filesystem::create_directories(scratch_dir);
  auto cleanup = absl::MakeCleanup([&] {
    std::error_code ec;
    std::filesystem::remove_all(scratch_dir, ec);
  });

  int alloc_calls = 0;
  HostBufferAllocator fake_shm_allocator = [&](size_t size_bytes,
                                               const xla::PjRtDevice* /*dev*/)
      -> absl::StatusOr<HostBufferAllocation> {
    auto buf = std::make_shared<std::vector<uint8_t>>(size_bytes, 0);
    HostBufferAllocation alloc;
    alloc.ptr = buf->data();
    alloc.size = size_bytes;
    alloc.fd = 60 + alloc_calls;
    alloc.fd_offset = 4096;
    alloc.owner = buf;
    ++alloc_calls;
    return alloc;
  };

  AllocatorTestKVCacheManager manager(
      /*num_layers=*/1, /*num_shards=*/1, /*slice_byte_size=*/128,
      /*host_blocks=*/2, fake_shm_allocator);
  const auto* fake_device = reinterpret_cast<const xla::PjRtDevice*>(0x5678);
  manager.SetDeviceAndPhysicalSize(/*layer_idx=*/0, fake_device, 8 * 128);
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> initial_buf,
                       manager.GetHostBuffer(0, 0));
  const uint8_t* initial_ptr = initial_buf.data();

  BackendConfig cfg;
  cfg.type = "posix";
  cfg.parallelism.tp_rank = 0;
  cfg.parallelism.tp_size = 1;
  cfg.SetProperty("root_dir", scratch_dir);
  cfg.SetProperty("model_name", "test_pool_mirror_guard");
  manager.RegisterKVBackends({cfg});

  // Pools that fit inside the already-registered 256 B host mirror succeed.
  ABSL_ASSERT_OK(manager.RegisterPools({DensePool("kind_a", 0, 0, 128, 2)}));
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> fit_buf,
                       manager.GetHostBuffer(0, 0));
  EXPECT_EQ(fit_buf.data(), initial_ptr);

  // Growing the mirror after OnHostMemoryInitialized ran is rejected so
  // backends never hold stale pointers or fds to freed host buffers.
  EXPECT_THAT(manager.RegisterPools({DensePool("kind_a", 0, 0, 128, 8)}),
              ::absl_testing::StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_EQ(alloc_calls, 1);
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> unchanged_buf,
                       manager.GetHostBuffer(0, 0));
  EXPECT_EQ(unchanged_buf.data(), initial_ptr);
  EXPECT_EQ(manager.GetHostFd(0, 0), 60);
}

// A worker whose host memory is not shared memory registers a storage plugin.
// The mock plugin rejects an arena without a file descriptor, so registration
// succeeds only because `PluginKVBackend` skips buffers with `fd < 0`.
TEST(KVCacheManagerTest, RegistersStoragePluginOnHostMemoryThatIsNotShared) {
  HostBufferAllocator heap_allocator = [](size_t size_bytes,
                                          const xla::PjRtDevice* /*dev*/)
      -> absl::StatusOr<HostBufferAllocation> {
    auto buf = std::make_shared<std::vector<uint8_t>>(size_bytes, 0);
    HostBufferAllocation alloc;
    alloc.ptr = buf->data();
    alloc.size = size_bytes;
    alloc.owner = buf;
    return alloc;
  };
  AllocatorTestKVCacheManager manager(
      /*num_layers=*/1, /*num_shards=*/1, /*slice_byte_size=*/128,
      /*host_blocks=*/2, heap_allocator);
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> host_buf,
                       manager.GetHostBuffer(0, 0));
  ASSERT_FALSE(host_buf.empty());
  ASSERT_EQ(manager.GetHostFd(0, 0), -1);

  BackendConfig cfg;
  cfg.type = "mock_plugin";
  cfg.dynamically_loaded_backend_path = backends::GetMockPluginSoPath();
  cfg.parallelism.tp_rank = 0;
  cfg.parallelism.tp_size = 1;
  manager.RegisterKVBackends({cfg});
  EXPECT_NE(manager.GetKVBackend("mock_plugin"), nullptr);
}

// Test fixture for `KVCacheManagerBase::CopyPackedDeviceBuffer`. Sets up an
// XLA CPU PJRT client with `kNumLayers` per-layer device buffers (8 blocks of
// 256 bytes each, filled with deterministic `(layer, block, offset)` bytes) and
// wraps the default host allocator in a call counter so tests can verify that
// `ShardBounceCache` reuses DMA bounce buffers across calls instead of
// reallocating every time.
struct FragmentationPjRtRig {
  static constexpr size_t kNumLayers = 3;
  static constexpr size_t kNumDeviceBlocks = 8;
  static constexpr size_t kNumHostBlocks = 8;
  static constexpr size_t kBlockBytes = 256;

  std::unique_ptr<xla::PjRtClient> client;
  std::vector<std::unique_ptr<xla::PjRtBuffer>> pjrt_buffers;
  std::vector<std::vector<raiden::RaidenBufferHandle>> layer_handles;
  std::unique_ptr<KVCacheManagerBase> manager;
  int bounce_alloc_calls = 0;

  static uint8_t ExpectedByte(size_t layer, size_t block, size_t offset) {
    return static_cast<uint8_t>((layer * 37 + block * 13 + offset) & 0xFF);
  }

  void Init() {
    TF_ASSERT_OK_AND_ASSIGN(client,
                         xla::GetXlaPjrtCpuClient(xla::CpuClientOptions()));
    TF_ASSERT_OK_AND_ASSIGN(
        xla::PjRtMemorySpace * memory_space,
        client->addressable_devices()[0]->default_memory_space());

    layer_handles.resize(kNumLayers);
    for (size_t layer = 0; layer < kNumLayers; ++layer) {
      std::vector<uint8_t> init_data(kNumDeviceBlocks * kBlockBytes, 0);
      for (size_t blk = 0; blk < kNumDeviceBlocks; ++blk) {
        for (size_t off = 0; off < kBlockBytes; ++off) {
          init_data[blk * kBlockBytes + off] = ExpectedByte(layer, blk, off);
        }
      }
      TF_ASSERT_OK_AND_ASSIGN(
          std::unique_ptr<xla::PjRtBuffer> buf,
          client->BufferFromHostBuffer(
              init_data.data(), xla::U8,
              {static_cast<int64_t>(kNumDeviceBlocks),
               static_cast<int64_t>(kBlockBytes)},
              /*byte_strides=*/std::nullopt,
              xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
              /*on_done_with_host_buffer=*/nullptr, memory_space,
              /*device_layout=*/nullptr));
      TF_ASSERT_OK_AND_ASSIGN(raiden::RaidenBufferHandle handle,
                           raiden::RaidenBufferHandle::Acquire(buf.get()));
      pjrt_buffers.push_back(std::move(buf));
      layer_handles[layer].push_back(std::move(handle));
    }

    auto default_alloc = MakeDefaultHostBufferAllocator();
    HostBufferAllocator counting_alloc =
        [this, default_alloc](size_t size_bytes, const xla::PjRtDevice* device)
        -> absl::StatusOr<HostBufferAllocation> {
      ++bounce_alloc_calls;
      return default_alloc(size_bytes, device);
    };

    manager = std::make_unique<KVCacheManagerBase>(
        layer_handles, /*local_port=*/std::nullopt,
        /*host_blocks_to_allocate=*/static_cast<int>(kNumHostBlocks),
        /*unsafe_skip_buffer_lock=*/true, /*parallelism=*/1,
        /*host_allocator=*/counting_alloc);
    // Reset counter after initial host mirror allocation so subsequent counts
    // reflect bounce-pool allocations only.
    bounce_alloc_calls = 0;
  }
};

// Verifies that `CopyPackedDeviceBuffer(..., device_to_host=true)` transfers
// only the `dst_host_slots.size()` live blocks from an over-provisioned
// power-of-two packed device buffer (`[4, kNumLayers, kBlockBytes]`, where slot
// 3 holds `0xEE` padding) in a single bulk D2H DMA and scatters every layer's
// slice into discontiguous Host DRAM slots `{6, 2, 4}`.
TEST(KVCacheManagerTest,
     D2hFromPackedDeviceBufferScattersAllLayersFromSingleBulkDma) {
  FragmentationPjRtRig rig;
  ASSERT_NO_FATAL_FAILURE(rig.Init());

  // Simulate a bucketed on-device HBM gather of non-contiguous blocks {0, 3, 6}
  // into a power-of-two bucket (4 blocks) in block-major order
  // [bucket_blocks][layer][block_bytes].
  const std::vector<size_t> gathered_blocks = {0, 3, 6};
  const size_t num_gathered = gathered_blocks.size();
  const size_t bucket_blocks = 4;
  std::vector<uint8_t> packed_host(
      bucket_blocks * FragmentationPjRtRig::kNumLayers *
          FragmentationPjRtRig::kBlockBytes,
      0xEE);
  for (size_t g = 0; g < num_gathered; ++g) {
    for (size_t l = 0; l < FragmentationPjRtRig::kNumLayers; ++l) {
      const size_t dst_idx = (g * FragmentationPjRtRig::kNumLayers + l) *
                             FragmentationPjRtRig::kBlockBytes;
      for (size_t off = 0; off < FragmentationPjRtRig::kBlockBytes; ++off) {
        packed_host[dst_idx + off] =
            FragmentationPjRtRig::ExpectedByte(l, gathered_blocks[g], off);
      }
    }
  }

  TF_ASSERT_OK_AND_ASSIGN(
      xla::PjRtMemorySpace * memory_space,
      rig.client->addressable_devices()[0]->default_memory_space());
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> packed_buf,
      rig.client->BufferFromHostBuffer(
          packed_host.data(), xla::U8,
          {static_cast<int64_t>(bucket_blocks),
           static_cast<int64_t>(FragmentationPjRtRig::kNumLayers),
           static_cast<int64_t>(FragmentationPjRtRig::kBlockBytes)},
          /*byte_strides=*/std::nullopt,
          xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*on_done_with_host_buffer=*/nullptr, memory_space,
          /*device_layout=*/nullptr));
  TF_ASSERT_OK_AND_ASSIGN(raiden::RaidenBufferHandle packed_handle,
                       raiden::RaidenBufferHandle::Acquire(packed_buf.get()));
  std::vector<raiden::RaidenBufferHandle> packed_shards;
  packed_shards.push_back(std::move(packed_handle));

  // Scatter into discontiguous host slots {6, 2, 4} from a single packed DMA.
  const std::vector<int64_t> dst_host_slots = {6, 2, 4};
  TF_ASSERT_OK_AND_ASSIGN(
      raiden::PjRtCopyFuture packed_d2h,
      rig.manager->CopyPackedDeviceBuffer(packed_shards, dst_host_slots,
                                          /*device_to_host=*/true));
  ABSL_ASSERT_OK(packed_d2h.Await());

  for (size_t l = 0; l < FragmentationPjRtRig::kNumLayers; ++l) {
    TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> host_span,
                         rig.manager->GetHostBuffer(l, 0));
    const uint8_t* host_ptr = host_span.data();
    ASSERT_NE(host_ptr, nullptr);
    for (size_t g = 0; g < num_gathered; ++g) {
      const size_t slot = static_cast<size_t>(dst_host_slots[g]);
      for (size_t off = 0; off < FragmentationPjRtRig::kBlockBytes; ++off) {
        EXPECT_EQ(host_ptr[slot * FragmentationPjRtRig::kBlockBytes + off],
                  FragmentationPjRtRig::ExpectedByte(l, gathered_blocks[g],
                                                     off));
      }
    }
  }
}

// Verifies H2D bulk DMA (`CopyPackedDeviceBuffer(..., device_to_host=false)`):
//   1. Scattered Host DRAM slots `{5, 1, 7}` across all `kNumLayers` are
//      gathered into contiguous `[block][layer]` order and written via a single
//      bulk H2D DMA into prefix `[0..3)` of an over-provisioned `[4, ...]`
//      device staging buffer without overwriting trailing slot 3 (`0xAA`).
//   2. `ShardBounceCache` returns the bounce buffer when the first H2D future
//      completes and reuses it on the second H2D call (`bounce_alloc_calls`
//      stays 1).
TEST(KVCacheManagerTest,
     H2dToPackedDeviceBufferGathersAllLayersIntoSingleBulkDma) {
  FragmentationPjRtRig rig;
  ASSERT_NO_FATAL_FAILURE(rig.Init());

  // Populate scattered host slots {5, 1, 7} across all layers.
  const std::vector<int64_t> src_host_slots = {5, 1, 7};
  const std::vector<size_t> expected_orig_blocks = {2, 6, 4};
  for (size_t l = 0; l < FragmentationPjRtRig::kNumLayers; ++l) {
    TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> host_span,
                         rig.manager->GetHostBuffer(l, 0));
    uint8_t* host_ptr = host_span.data();
    ASSERT_NE(host_ptr, nullptr);
    for (size_t g = 0; g < src_host_slots.size(); ++g) {
      const size_t slot = static_cast<size_t>(src_host_slots[g]);
      for (size_t off = 0; off < FragmentationPjRtRig::kBlockBytes; ++off) {
        host_ptr[slot * FragmentationPjRtRig::kBlockBytes + off] =
            FragmentationPjRtRig::ExpectedByte(l, expected_orig_blocks[g], off);
      }
    }
  }

  // Allocate an over-provisioned bucketed staging buffer [4, kNumLayers, B].
  const size_t bucket_blocks = 4;
  std::vector<uint8_t> zeros(
      bucket_blocks * FragmentationPjRtRig::kNumLayers *
          FragmentationPjRtRig::kBlockBytes,
      0xAA);
  TF_ASSERT_OK_AND_ASSIGN(
      xla::PjRtMemorySpace * memory_space,
      rig.client->addressable_devices()[0]->default_memory_space());
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> packed_buf,
      rig.client->BufferFromHostBuffer(
          zeros.data(), xla::U8,
          {static_cast<int64_t>(bucket_blocks),
           static_cast<int64_t>(FragmentationPjRtRig::kNumLayers),
           static_cast<int64_t>(FragmentationPjRtRig::kBlockBytes)},
          /*byte_strides=*/std::nullopt,
          xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*on_done_with_host_buffer=*/nullptr, memory_space,
          /*device_layout=*/nullptr));
  TF_ASSERT_OK_AND_ASSIGN(raiden::RaidenBufferHandle packed_handle,
                       raiden::RaidenBufferHandle::Acquire(packed_buf.get()));
  std::vector<raiden::RaidenBufferHandle> packed_shards;
  packed_shards.push_back(std::move(packed_handle));

  {
    TF_ASSERT_OK_AND_ASSIGN(
        raiden::PjRtCopyFuture packed_h2d,
        rig.manager->CopyPackedDeviceBuffer(packed_shards, src_host_slots,
                                            /*device_to_host=*/false));
    ABSL_ASSERT_OK(packed_h2d.Await());
  }
  const int allocs_after_first = rig.bounce_alloc_calls;
  EXPECT_EQ(allocs_after_first, 1);

  // Second call reuses the pooled bounce buffer with zero new allocations.
  {
    TF_ASSERT_OK_AND_ASSIGN(
        raiden::PjRtCopyFuture packed_h2d_second,
        rig.manager->CopyPackedDeviceBuffer(packed_shards, src_host_slots,
                                            /*device_to_host=*/false));
    ABSL_ASSERT_OK(packed_h2d_second.Await());
  }
  EXPECT_EQ(rig.bounce_alloc_calls, allocs_after_first);

  std::vector<uint8_t> readback(zeros.size(), 0);
  ABSL_ASSERT_OK(
      packed_buf->CopyRawToHost(readback.data(), 0, readback.size()).Await());
  for (size_t g = 0; g < src_host_slots.size(); ++g) {
    for (size_t l = 0; l < FragmentationPjRtRig::kNumLayers; ++l) {
      const size_t base = (g * FragmentationPjRtRig::kNumLayers + l) *
                          FragmentationPjRtRig::kBlockBytes;
      for (size_t off = 0; off < FragmentationPjRtRig::kBlockBytes; ++off) {
        EXPECT_EQ(readback[base + off],
                  FragmentationPjRtRig::ExpectedByte(l, expected_orig_blocks[g],
                                                     off));
      }
    }
  }
  // Trailing unused bucket slot 3 was not overwritten by the 3-block DMA.
  const size_t unused_base = 3 * FragmentationPjRtRig::kNumLayers *
                             FragmentationPjRtRig::kBlockBytes;
  EXPECT_EQ(readback[unused_base], 0xAA);
}

}  // namespace
}  // namespace kv_cache
}  // namespace tpu_raiden

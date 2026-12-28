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

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>  // NOLINT(build/c++11)
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <initializer_list>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <thread>  // NOLINT
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/log_severity.h"
#include "absl/base/thread_annotations.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/flat_hash_map.h"
#include "absl/flags/declare.h"
#include "absl/flags/flag.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/log/scoped_mock_log.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/mutex.h"
#include "absl/synchronization/notification.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "peregrine/src/api/v1/rate_limiter.h"
#include "xla/future.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/c/pjrt_c_api_raw_buffer_extension.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/plugin/xla_cpu/cpu_client_options.h"
#include "xla/pjrt/plugin/xla_cpu/xla_cpu_pjrt_client.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"
#include "tpu_sync/common/cancel_scope.h"
#include "tpu_sync/core/raiden_manager_base.h"
#include "tpu_sync/core/raiden_transfer_endpoint.h"
#include "tpu_sync/core/raw_transfer_core.h"
#include "tpu_sync/core/tpu_utils.h"
#include "tpu_sync/rpc/raiden_service.pb.h"
#include "tpu_sync/telemetry/metrics_api.h"
#include "tpu_sync/telemetry/metrics_backend.h"
#include "tpu_sync/transport/block_transport_delegate.h"
#include "tpu_sync/transport/transfer_session.h"
#include "tpu_sync/weight_sync/delta/segment_encoder.h"
#include "tpu_sync/weight_sync/delta/segment_format.h"
#include "tpu_sync/weight_sync/tiling_utils.h"
#include "tpu_sync/weight_sync/weight_synchronizer_base.h"
#include "tpu_sync/weight_sync/weight_version.h"

ABSL_DECLARE_FLAG(size_t, raiden_weight_sync_host_buffer_scratchpad_size);

namespace tpu_raiden {
namespace weight_sync {
namespace {

class WeightSynchronizerTest : public ::testing::Test {
 protected:
  void SetUp() override {
    absl::SetFlag(&FLAGS_raiden_weight_sync_host_buffer_scratchpad_size, 0);
    // Unified physical test parameters representing 64KB weight buffer E2E!
    num_layers_ = 1;
    num_shards_ = 1;
    slice_byte_size_ = 65536;  // 64KB
  }

  size_t num_layers_;
  size_t num_shards_;
  size_t slice_byte_size_;
  CancelScope never_cancelled_;
};

TEST_F(WeightSynchronizerTest, PushWeightsCorrectnessE2e) {
  // 1. Instantiate three independent CPU-only synchronizers locally E2E!
  // ws_source represents the active RL Trainer
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_source,
                          WeightSynchronizerBase::Create(
                              num_layers_, num_shards_, slice_byte_size_,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));

  // ws_dest1 and ws_dest2 represent inference server peers
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_dest1,
                          WeightSynchronizerBase::Create(
                              num_layers_, num_shards_, slice_byte_size_,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_dest2,
                          WeightSynchronizerBase::Create(
                              num_layers_, num_shards_, slice_byte_size_,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));

  ASSERT_TRUE(ws_source->local_port().has_value());
  ASSERT_TRUE(ws_dest1->local_port().has_value());
  ASSERT_TRUE(ws_dest2->local_port().has_value());

  std::string source_peer =
      "localhost:" + std::to_string(*ws_source->local_port());
  std::string dest1_peer =
      "localhost:" + std::to_string(*ws_dest1->local_port());
  std::string dest2_peer =
      "localhost:" + std::to_string(*ws_dest2->local_port());

  LOG(INFO) << "Launched C++ Weight Syncers: Source=" << source_peer
            << ", Dest1=" << dest1_peer << ", Dest2=" << dest2_peer;

  // 2. Populate the Trainer source buffer with distinct byte pattern (0xAB)
  // E2E!
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> src_host_buf,
                       ws_source->GetHostBuffer(0, 0));
  uint8_t* src_host_ptr = src_host_buf.data();
  std::memset(src_host_ptr, 0xAB, slice_byte_size_);

  // Populate inference servers with zeros baseline
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> dest1_host_buf,
                       ws_dest1->GetHostBuffer(0, 0));
  uint8_t* dest1_host_ptr = dest1_host_buf.data();
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> dest2_host_buf,
                       ws_dest2->GetHostBuffer(0, 0));
  uint8_t* dest2_host_ptr = dest2_host_buf.data();
  std::memset(dest1_host_ptr, 0x00, slice_byte_size_);
  std::memset(dest2_host_ptr, 0x00, slice_byte_size_);

  // Assert baseline state (zeros)
  EXPECT_EQ(dest1_host_ptr[0], 0x00);
  EXPECT_EQ(dest2_host_ptr[0], 0x00);

  // ==========================================================================
  // Test Scenario 1: Push weights from Trainer ws_source to both inference
  // peers!
  // ==========================================================================
  absl::Status push_status = ws_source->PushWeights({dest1_peer, dest2_peer});
  ASSERT_TRUE(push_status.ok()) << push_status.message();

  // Assert successful E2E network sockets streaming and exact byte parity!
  for (size_t i = 0; i < slice_byte_size_; ++i) {
    EXPECT_EQ(dest1_host_ptr[i], 0xAB) << "Mismatch at byte " << i;
    EXPECT_EQ(dest2_host_ptr[i], 0xAB) << "Mismatch at byte " << i;
  }
}

TEST_F(WeightSynchronizerTest, PushWeightsHeterogeneousCorrectness) {
  size_t num_layers = 2;
  size_t num_shards = 1;
  std::vector<size_t> slice_byte_sizes = {16384, 32768};

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_source,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_byte_sizes,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_dest,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_byte_sizes,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));

  ASSERT_TRUE(ws_source->local_port().has_value());
  ASSERT_TRUE(ws_dest->local_port().has_value());

  [[maybe_unused]] std::string source_peer =
      "localhost:" + std::to_string(*ws_source->local_port());
  std::string dest_peer = "localhost:" + std::to_string(*ws_dest->local_port());

  // Populate source layers
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> src_l0_buf,
                       ws_source->GetHostBuffer(0, 0));
  uint8_t* src_l0_ptr = src_l0_buf.data();
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> src_l1_buf,
                       ws_source->GetHostBuffer(1, 0));
  uint8_t* src_l1_ptr = src_l1_buf.data();
  std::memset(src_l0_ptr, 0xAA, slice_byte_sizes[0]);
  std::memset(src_l1_ptr, 0xBB, slice_byte_sizes[1]);

  // Populate dest layers with zeros
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> dest_l0_buf,
                       ws_dest->GetHostBuffer(0, 0));
  uint8_t* dest_l0_ptr = dest_l0_buf.data();
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> dest_l1_buf,
                       ws_dest->GetHostBuffer(1, 0));
  uint8_t* dest_l1_ptr = dest_l1_buf.data();
  std::memset(dest_l0_ptr, 0x00, slice_byte_sizes[0]);
  std::memset(dest_l1_ptr, 0x00, slice_byte_sizes[1]);

  absl::Status push_status = ws_source->PushWeights({dest_peer});
  ASSERT_TRUE(push_status.ok()) << push_status.message();

  for (size_t i = 0; i < slice_byte_sizes[0]; ++i) {
    EXPECT_EQ(dest_l0_ptr[i], 0xAA) << "Mismatch at layer 0 byte " << i;
  }
  for (size_t i = 0; i < slice_byte_sizes[1]; ++i) {
    EXPECT_EQ(dest_l1_ptr[i], 0xBB) << "Mismatch at layer 1 byte " << i;
  }
}

// A layer with no shards has no device buffer to size the host staging buffers
// from, so Create() must fail instead of indexing shard 0. The Torch facade
// passes `[[]]` through to this overload unchanged.
TEST_F(WeightSynchronizerTest, CreateRejectsLayerWithNoShards) {
  const std::vector<std::vector<raiden::RaidenBufferHandle>> layer_buffers(1);

  absl::StatusOr<std::unique_ptr<WeightSynchronizerBase>> ws =
      WeightSynchronizerBase::Create(layer_buffers);

  EXPECT_EQ(ws.status().code(), absl::StatusCode::kInvalidArgument);
}

TEST_F(WeightSynchronizerTest, CustomLayerNamesInitialization) {
  size_t num_layers = 2;
  size_t num_shards = 1;
  std::vector<size_t> slice_byte_sizes = {16384, 32768};
  std::vector<std::string> custom_names = {"my_layer_0", "my_layer_1"};

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_byte_sizes,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1,
                              /*parallelism=*/1, /*listener_port=*/std::nullopt,
                              /*bind_ip=*/std::nullopt, custom_names));

  EXPECT_EQ(ws->layer_names().size(), 2);
  EXPECT_EQ(ws->layer_names()[0], "my_layer_0");
  EXPECT_EQ(ws->layer_names()[1], "my_layer_1");
}

TEST_F(WeightSynchronizerTest, PushWeightsReshardedExactBoundary) {
  size_t num_layers = 1;
  size_t num_shards = 1;
  size_t slice_byte_size = 16384;

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_source,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_byte_size,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_dest,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_byte_size,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));

  ASSERT_TRUE(ws_source->local_port().has_value());
  ASSERT_TRUE(ws_dest->local_port().has_value());
  std::string dest_peer = "localhost:" + std::to_string(*ws_dest->local_port());

  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> src_host_buf,
                       ws_source->GetHostBuffer(0, 0));
  uint8_t* src_host_ptr = src_host_buf.data();
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> dest_host_buf,
                       ws_dest->GetHostBuffer(0, 0));
  uint8_t* dest_host_ptr = dest_host_buf.data();
  std::memset(src_host_ptr, 0xAB, slice_byte_size);
  std::memset(dest_host_ptr, 0x00, slice_byte_size);

  tpu_sync::rpc::StartTransferRequest request;
  request.set_skip_d2h(true);
  request.set_uuid(12345);

  auto* schedules = request.mutable_shard_push_schedules();
  auto* entry = (*schedules)[0].add_entries();
  entry->set_dst_peer(dest_peer);
  entry->set_dst_shard_idx(0);
  entry->set_src_offset_bytes(0);
  entry->set_dst_offset_bytes(0);
  entry->set_size_bytes(slice_byte_size);
  entry->set_count(1);
  entry->set_layer_idx(0);

  ASSERT_OK(ws_dest->RegisterExpectedChunks(request.uuid(), 1));
  absl::Status status = ws_source->PushWeightsResharded(request);
  EXPECT_TRUE(status.ok()) << status.message();
  ASSERT_OK(ws_dest->WaitForTransferCompletion(request.uuid()));

  for (size_t i = 0; i < slice_byte_size; ++i) {
    EXPECT_EQ(dest_host_ptr[i], 0xAB) << "Mismatch at byte " << i;
  }
}

TEST_F(WeightSynchronizerTest, PushWeightsReshardedMultiPeerBroadcast) {
  size_t num_layers = 1;
  size_t num_shards = 1;
  size_t slice_byte_size = 16384;

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_source,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_byte_size,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_dest1,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_byte_size,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_dest2,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_byte_size,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));

  ASSERT_TRUE(ws_source->local_port().has_value());
  ASSERT_TRUE(ws_dest1->local_port().has_value());
  ASSERT_TRUE(ws_dest2->local_port().has_value());
  std::string dest_peer1 =
      "localhost:" + std::to_string(*ws_dest1->local_port());
  std::string dest_peer2 =
      "localhost:" + std::to_string(*ws_dest2->local_port());

  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> src_host_buf,
                       ws_source->GetHostBuffer(0, 0));
  uint8_t* src_host_ptr = src_host_buf.data();
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> dest_host_buf1,
                       ws_dest1->GetHostBuffer(0, 0));
  uint8_t* dest_host_ptr1 = dest_host_buf1.data();
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> dest_host_buf2,
                       ws_dest2->GetHostBuffer(0, 0));
  uint8_t* dest_host_ptr2 = dest_host_buf2.data();
  std::memset(src_host_ptr, 0xCD, slice_byte_size);
  std::memset(dest_host_ptr1, 0x00, slice_byte_size);
  std::memset(dest_host_ptr2, 0x00, slice_byte_size);

  tpu_sync::rpc::StartTransferRequest request;
  request.set_skip_d2h(true);
  request.set_uuid(67890);

  auto* schedules = request.mutable_shard_push_schedules();
  auto* entry = (*schedules)[0].add_entries();
  entry->set_dst_peer(dest_peer1);
  entry->add_dst_peers(dest_peer1);
  entry->add_dst_peers(dest_peer2);
  entry->set_dst_shard_idx(0);
  entry->set_src_offset_bytes(0);
  entry->set_dst_offset_bytes(0);
  entry->set_size_bytes(slice_byte_size);
  entry->set_count(1);
  entry->set_layer_idx(0);

  ASSERT_OK(ws_dest1->RegisterExpectedChunks(request.uuid(), 1));
  ASSERT_OK(ws_dest2->RegisterExpectedChunks(request.uuid(), 1));
  absl::Status status = ws_source->PushWeightsResharded(request);
  EXPECT_TRUE(status.ok()) << status.message();
  ASSERT_OK(ws_dest1->WaitForTransferCompletion(request.uuid()));
  ASSERT_OK(ws_dest2->WaitForTransferCompletion(request.uuid()));

  for (size_t i = 0; i < slice_byte_size; ++i) {
    EXPECT_EQ(dest_host_ptr1[i], 0xCD) << "Mismatch dest1 at byte " << i;
    EXPECT_EQ(dest_host_ptr2[i], 0xCD) << "Mismatch dest2 at byte " << i;
  }
}

TEST_F(WeightSynchronizerTest, PushWeightsReshardedMultiPeerBroadcastStrided) {
  size_t num_layers = 1;
  size_t num_shards = 1;
  size_t slice_byte_size = 16384;

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_source,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_byte_size,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_dest1,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_byte_size,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_dest2,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_byte_size,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));

  ASSERT_TRUE(ws_source->local_port().has_value());
  ASSERT_TRUE(ws_dest1->local_port().has_value());
  ASSERT_TRUE(ws_dest2->local_port().has_value());
  std::string dest_peer1 =
      "localhost:" + std::to_string(*ws_dest1->local_port());
  std::string dest_peer2 =
      "localhost:" + std::to_string(*ws_dest2->local_port());

  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> src_host_buf,
                       ws_source->GetHostBuffer(0, 0));
  uint8_t* src_host_ptr = src_host_buf.data();
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> dest_host_buf1,
                       ws_dest1->GetHostBuffer(0, 0));
  uint8_t* dest_host_ptr1 = dest_host_buf1.data();
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> dest_host_buf2,
                       ws_dest2->GetHostBuffer(0, 0));
  uint8_t* dest_host_ptr2 = dest_host_buf2.data();
  std::memset(src_host_ptr, 0xEF, slice_byte_size);
  std::memset(dest_host_ptr1, 0x00, slice_byte_size);
  std::memset(dest_host_ptr2, 0x00, slice_byte_size);

  tpu_sync::rpc::StartTransferRequest request;
  request.set_skip_d2h(true);
  request.set_uuid(67891);

  auto* schedules = request.mutable_shard_push_schedules();
  auto* entry = (*schedules)[0].add_entries();
  entry->add_dst_peers(dest_peer1);
  entry->add_dst_peers(dest_peer2);
  entry->set_dst_shard_idx(0);
  entry->set_src_offset_bytes(0);
  entry->set_dst_offset_bytes(0);
  entry->set_size_bytes(256);
  entry->set_src_stride_bytes(512);
  entry->set_dst_stride_bytes(512);
  entry->set_count(10);
  entry->set_layer_idx(0);

  // Source-and-destination strided chunk now pushes as a single task (1 chunk)
  ASSERT_OK(ws_dest1->RegisterExpectedChunks(request.uuid(), 1));
  ASSERT_OK(ws_dest2->RegisterExpectedChunks(request.uuid(), 1));
  absl::Status status = ws_source->PushWeightsResharded(request);
  EXPECT_TRUE(status.ok()) << status.message();
  ASSERT_OK(ws_dest1->WaitForTransferCompletion(request.uuid()));
  ASSERT_OK(ws_dest2->WaitForTransferCompletion(request.uuid()));

  for (size_t c = 0; c < 10; ++c) {
    for (size_t b = 0; b < 256; ++b) {
      EXPECT_EQ(dest_host_ptr1[c * 512 + b], 0xEF);
      EXPECT_EQ(dest_host_ptr2[c * 512 + b], 0xEF);
    }
  }
}

TEST_F(WeightSynchronizerTest, PushWeightsResharded3DStridedSuccess) {
  size_t num_layers = 1;
  size_t num_shards = 1;
  // 3D strided layout: outer_counts = [2, 3], inner count = 4, size = 16
  constexpr size_t slice_byte_size = 8192;

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_source,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_byte_size,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_dest,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_byte_size,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));

  ASSERT_TRUE(ws_source->local_port().has_value());
  ASSERT_TRUE(ws_dest->local_port().has_value());
  std::string dest_peer = "localhost:" + std::to_string(*ws_dest->local_port());

  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> src_host_buf,
                       ws_source->GetHostBuffer(0, 0));
  uint8_t* src_host_ptr = src_host_buf.data();
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> dest_host_buf,
                       ws_dest->GetHostBuffer(0, 0));
  uint8_t* dest_host_ptr = dest_host_buf.data();
  std::memset(src_host_ptr, 0x00, slice_byte_size);
  std::memset(dest_host_ptr, 0x00, slice_byte_size);

  // Populate 3D strided source pattern
  for (size_t d0 = 0; d0 < 2; ++d0) {
    for (size_t d1 = 0; d1 < 3; ++d1) {
      for (size_t c = 0; c < 4; ++c) {
        uint8_t val = static_cast<uint8_t>(1 + d0 * 12 + d1 * 4 + c);
        size_t s_off = d0 * 1024 + d1 * 256 + c * 32;
        std::memset(src_host_ptr + s_off, val, 16);
      }
    }
  }

  tpu_sync::rpc::StartTransferRequest request;
  request.set_skip_d2h(true);
  request.set_uuid(67892);

  auto* schedules = request.mutable_shard_push_schedules();
  auto* entry = (*schedules)[0].add_entries();
  entry->add_dst_peers(dest_peer);
  entry->set_dst_shard_idx(0);
  entry->set_src_offset_bytes(0);
  entry->set_dst_offset_bytes(0);
  entry->set_size_bytes(16);
  entry->set_src_stride_bytes(32);
  entry->set_dst_stride_bytes(48);
  entry->set_count(4);
  entry->add_outer_counts(2);
  entry->add_outer_counts(3);
  entry->add_outer_src_strides_bytes(1024);
  entry->add_outer_src_strides_bytes(256);
  entry->add_outer_dst_strides_bytes(2048);
  entry->add_outer_dst_strides_bytes(512);
  entry->set_layer_idx(0);

  // 2 * 3 = 6 outer coordinates, each pushed as 1 strided BufferPushTask
  ASSERT_OK(ws_dest->RegisterExpectedChunks(request.uuid(), 6));
  absl::Status status = ws_source->PushWeightsResharded(request);
  EXPECT_TRUE(status.ok()) << status.message();
  ASSERT_OK(ws_dest->WaitForTransferCompletion(request.uuid()));

  for (size_t d0 = 0; d0 < 2; ++d0) {
    for (size_t d1 = 0; d1 < 3; ++d1) {
      for (size_t c = 0; c < 4; ++c) {
        uint8_t expected = static_cast<uint8_t>(1 + d0 * 12 + d1 * 4 + c);
        size_t d_off = d0 * 2048 + d1 * 512 + c * 48;
        for (size_t b = 0; b < 16; ++b) {
          EXPECT_EQ(dest_host_ptr[d_off + b], expected);
        }
      }
    }
  }
}

TEST_F(WeightSynchronizerTest, PushWeightsReshardedStridedSuccess) {
  size_t num_layers = 1;
  size_t num_shards = 1;
  constexpr size_t count = 1100;  // Exceeds IOV_MAX (1024)
  constexpr size_t slice_size = 32;
  constexpr size_t dst_stride = 128;
  constexpr size_t total_payload = count * slice_size;
  constexpr size_t dst_buffer_size = (count - 1) * dst_stride + slice_size;

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_source,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, total_payload,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_dest,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, dst_buffer_size,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));

  ASSERT_TRUE(ws_source->local_port().has_value());
  ASSERT_TRUE(ws_dest->local_port().has_value());
  std::string dest_peer = "localhost:" + std::to_string(*ws_dest->local_port());

  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> src_host_buf,
                       ws_source->GetHostBuffer(0, 0));
  uint8_t* src_host_ptr = src_host_buf.data();
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> dest_host_buf,
                       ws_dest->GetHostBuffer(0, 0));
  uint8_t* dest_host_ptr = dest_host_buf.data();

  for (size_t i = 0; i < total_payload; ++i) {
    src_host_ptr[i] = static_cast<uint8_t>((i * 7 + 1) & 0xFF);
  }
  std::memset(dest_host_ptr, 0x00, dst_buffer_size);

  tpu_sync::rpc::StartTransferRequest request;
  request.set_skip_d2h(true);
  request.set_uuid(54321);

  auto* schedules = request.mutable_shard_push_schedules();
  auto* entry = (*schedules)[0].add_entries();
  entry->set_dst_peer(dest_peer);
  entry->set_dst_shard_idx(0);
  entry->set_src_offset_bytes(0);
  entry->set_dst_offset_bytes(0);
  entry->set_size_bytes(slice_size);
  entry->set_src_stride_bytes(slice_size);
  entry->set_dst_stride_bytes(dst_stride);
  entry->set_count(count);
  entry->set_layer_idx(0);

  // Approach 1: 1 task is emitted for contiguous source to strided dest
  ASSERT_OK(ws_dest->RegisterExpectedChunks(request.uuid(), 1));
  absl::Status status = ws_source->PushWeightsResharded(request);
  EXPECT_TRUE(status.ok()) << status.message();
  ASSERT_OK(ws_dest->WaitForTransferCompletion(request.uuid()));

  // Verify strided destination contents and unwritten stride gaps
  for (size_t c = 0; c < count; ++c) {
    for (size_t b = 0; b < slice_size; ++b) {
      EXPECT_EQ(dest_host_ptr[c * dst_stride + b],
                src_host_ptr[c * slice_size + b])
          << "Mismatch at slice " << c << ", byte " << b;
    }
    if (c + 1 < count) {
      for (size_t g = slice_size; g < dst_stride; ++g) {
        EXPECT_EQ(dest_host_ptr[c * dst_stride + g], 0x00)
            << "Stride gap corrupted at slice " << c << ", byte " << g;
      }
    }
  }
}

TEST_F(WeightSynchronizerTest, PushWeightsReshardedZeroBytes) {
  size_t num_layers = 1;
  size_t num_shards = 1;
  size_t slice_byte_size = 16384;

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_source,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_byte_size,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_dest,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_byte_size,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));

  ASSERT_TRUE(ws_source->local_port().has_value());
  ASSERT_TRUE(ws_dest->local_port().has_value());
  std::string dest_peer = "localhost:" + std::to_string(*ws_dest->local_port());

  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> src_host_buf,
                       ws_source->GetHostBuffer(0, 0));
  uint8_t* src_host_ptr = src_host_buf.data();
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> dest_host_buf,
                       ws_dest->GetHostBuffer(0, 0));
  uint8_t* dest_host_ptr = dest_host_buf.data();
  std::memset(src_host_ptr, 0xAB, slice_byte_size);
  std::memset(dest_host_ptr, 0x00, slice_byte_size);

  tpu_sync::rpc::StartTransferRequest request;
  request.set_skip_d2h(true);
  request.set_uuid(12345);

  auto* schedules = request.mutable_shard_push_schedules();
  auto* entry = (*schedules)[0].add_entries();
  entry->set_dst_peer(dest_peer);
  entry->set_dst_shard_idx(0);
  entry->set_src_offset_bytes(0);
  entry->set_dst_offset_bytes(0);
  entry->set_size_bytes(0);  // 0 bytes request
  entry->set_count(1);
  entry->set_layer_idx(0);

  absl::Status status = ws_source->PushWeightsResharded(request);
  EXPECT_TRUE(status.ok()) << status.message();

  for (size_t i = 0; i < slice_byte_size; ++i) {
    EXPECT_EQ(dest_host_ptr[i], 0x00) << "Mismatch at byte " << i;
  }
}

TEST_F(WeightSynchronizerTest, PushWeightsReshardedOutOfBoundsError) {
  size_t num_layers = 1;
  size_t num_shards = 1;
  size_t slice_byte_size = 1024;

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_source,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_byte_size,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_dest,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_byte_size,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));

  ASSERT_TRUE(ws_source->local_port().has_value());
  ASSERT_TRUE(ws_dest->local_port().has_value());
  std::string dest_peer = "localhost:" + std::to_string(*ws_dest->local_port());

  tpu_sync::rpc::StartTransferRequest request;
  request.set_skip_d2h(true);
  request.set_uuid(12345);

  auto* schedules = request.mutable_shard_push_schedules();
  auto* entry = (*schedules)[0].add_entries();
  entry->set_dst_peer(dest_peer);
  entry->set_dst_shard_idx(0);
  entry->set_src_offset_bytes(500);
  entry->set_dst_offset_bytes(0);
  entry->set_size_bytes(600);  // 500 + 600 = 1100 > 1024
  entry->set_count(1);
  entry->set_layer_idx(0);

  absl::Status status = ws_source->PushWeightsResharded(request);
  EXPECT_FALSE(status.ok());
  EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
}

TEST_F(WeightSynchronizerTest,
       PushWeightsReshardedRejectsMalformedEntryArithmeticNamingTheEntry) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_source,
                       WeightSynchronizerBase::Create(
                           /*num_layers=*/1, /*num_shards=*/1,
                           /*slice_byte_size=*/4096, /*local_port=*/0));
  tpu_sync::rpc::StartTransferRequest request;
  request.set_skip_d2h(true);
  request.set_uuid(501);
  tpu_sync::rpc::ShardPushScheduleProto& schedule =
      (*request.mutable_shard_push_schedules())[0];
  for (int i = 0; i < 2; ++i) {
    tpu_sync::rpc::ShardPushEntryProto* entry = schedule.add_entries();
    entry->add_dst_peers("127.0.0.1:1");
    entry->set_size_bytes(8);
    entry->set_layer_idx(0);
  }
  tpu_sync::rpc::ShardPushEntryProto& malformed = *schedule.mutable_entries(1);

  // Unchecked, the source span (5 - 1) * 2^62 + 8 wraps to 8 bytes and passes
  // the host-buffer bounds check.
  malformed.set_count(5);
  malformed.set_src_stride_bytes(int64_t{1} << 62);
  EXPECT_THAT(ws_source->PushWeightsResharded(request),
              ::absl_testing::StatusIs(
                  absl::StatusCode::kInvalidArgument,
                  "BuildLayerPushTasks (uuid=501) shard 0 entry[1] inner "
                  "strided source span overflows (count=5, "
                  "src_stride_bytes=4611686018427387904, size_bytes=8)"));
}

TEST_F(WeightSynchronizerTest,
       PushWeightsReshardedUnmappedScheduleKeysMissingGlobalIndicesFails) {
  size_t num_layers = 1;
  size_t num_shards = 1;
  size_t slice_byte_size = 1024;

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_source,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_byte_size,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_dest,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_byte_size,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));

  ASSERT_TRUE(ws_source->local_port().has_value());
  ASSERT_TRUE(ws_dest->local_port().has_value());
  std::string dest_peer = "localhost:" + std::to_string(*ws_dest->local_port());

  tpu_sync::rpc::StartTransferRequest request;
  request.set_skip_d2h(true);
  request.set_uuid(12345);

  // Host only has num_shards = 1 (local shard 0). Schedules contain keys
  // {0, 1} broadcast from a 2-shard transfer. Key 1 is not among local shard
  // indices while global_shard_indices_ is empty.
  auto* schedules = request.mutable_shard_push_schedules();
  auto* entry0 = (*schedules)[0].add_entries();
  entry0->set_dst_peer(dest_peer);
  entry0->set_dst_shard_idx(0);
  entry0->set_src_offset_bytes(0);
  entry0->set_dst_offset_bytes(0);
  entry0->set_size_bytes(1024);
  entry0->set_count(1);
  entry0->set_layer_idx(0);

  auto* entry1 = (*schedules)[1].add_entries();
  entry1->set_dst_peer(dest_peer);
  entry1->set_dst_shard_idx(1);
  entry1->set_src_offset_bytes(0);
  entry1->set_dst_offset_bytes(0);
  entry1->set_size_bytes(1024);
  entry1->set_count(1);
  entry1->set_layer_idx(0);

  absl::Status status = ws_source->PushWeightsResharded(request);
  EXPECT_FALSE(status.ok());
  EXPECT_EQ(status.code(), absl::StatusCode::kFailedPrecondition);
  EXPECT_TRUE(
      absl::StrContains(status.message(), "global_shard_indices_ is empty"));
  EXPECT_TRUE(absl::StrContains(status.message(), "num_shards_=1"));
}

TEST_F(WeightSynchronizerTest, PushWeightsReshardedInvalidLayerIndexError) {
  size_t num_layers = 2;
  size_t num_shards = 1;
  size_t slice_byte_size = 1024;

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_source,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_byte_size,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_dest,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_byte_size,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));

  ASSERT_TRUE(ws_source->local_port().has_value());
  ASSERT_TRUE(ws_dest->local_port().has_value());
  std::string dest_peer = "localhost:" + std::to_string(*ws_dest->local_port());

  tpu_sync::rpc::StartTransferRequest request;
  request.set_skip_d2h(true);
  request.set_uuid(12345);

  auto* schedules = request.mutable_shard_push_schedules();
  auto* entry = (*schedules)[0].add_entries();
  entry->set_dst_peer(dest_peer);
  entry->set_dst_shard_idx(0);
  entry->set_src_offset_bytes(0);
  entry->set_dst_offset_bytes(0);
  entry->set_size_bytes(128);
  entry->set_count(1);
  entry->set_layer_idx(2);  // out of bounds (only 2 layers, indices 0 and 1)

  absl::Status status = ws_source->PushWeightsResharded(request);
  EXPECT_FALSE(status.ok());
  EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
}

TEST_F(WeightSynchronizerTest, PushWeightsReshardedEmptySchedule) {
  size_t num_layers = 1;
  size_t num_shards = 1;
  size_t slice_byte_size = 1024;

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_source,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_byte_size,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));

  tpu_sync::rpc::StartTransferRequest request;
  request.set_skip_d2h(true);
  request.set_uuid(12345);
  // No schedules added

  absl::Status status = ws_source->PushWeightsResharded(request);
  EXPECT_TRUE(status.ok()) << status.message();
}

TEST_F(WeightSynchronizerTest, PushWeightsReshardedFallbackByNameSuccess) {
  size_t num_layers = 2;
  size_t num_shards = 1;
  std::vector<size_t> slice_byte_sizes = {16384, 16384};
  std::vector<std::string> custom_names = {"layer_A", "layer_B"};

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_source,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_byte_sizes,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1,
                              /*parallelism=*/1, /*listener_port=*/std::nullopt,
                              /*bind_ip=*/std::nullopt, custom_names));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_dest,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_byte_sizes,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1,
                              /*parallelism=*/1, /*listener_port=*/std::nullopt,
                              /*bind_ip=*/std::nullopt, custom_names));

  ASSERT_TRUE(ws_source->local_port().has_value());
  ASSERT_TRUE(ws_dest->local_port().has_value());
  std::string dest_peer = "localhost:" + std::to_string(*ws_dest->local_port());

  // Populate source layer_B (index 1) with 0xAB
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> src_l1_buf,
                       ws_source->GetHostBuffer(1, 0));
  uint8_t* src_l1_ptr = src_l1_buf.data();
  std::memset(src_l1_ptr, 0xAB, slice_byte_sizes[1]);

  // Populate dest layer_B with zeros
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> dest_l1_buf,
                       ws_dest->GetHostBuffer(1, 0));
  uint8_t* dest_l1_ptr = dest_l1_buf.data();
  std::memset(dest_l1_ptr, 0x00, slice_byte_sizes[1]);

  tpu_sync::rpc::StartTransferRequest request;
  request.set_skip_d2h(true);
  request.set_uuid(12345);

  auto* src_unit = request.add_src_units();
  src_unit->set_data_name("layer_B");

  auto* schedules = request.mutable_shard_push_schedules();
  auto* entry = (*schedules)[0].add_entries();
  entry->set_dst_peer(dest_peer);
  entry->set_dst_shard_idx(0);
  entry->set_src_offset_bytes(0);
  entry->set_dst_offset_bytes(0);
  entry->set_size_bytes(slice_byte_sizes[1]);
  entry->set_count(1);
  // Do not set layer_idx (forces fallback)

  ASSERT_OK(ws_dest->RegisterExpectedChunks(request.uuid(), 1));
  absl::Status status = ws_source->PushWeightsResharded(request);
  EXPECT_TRUE(status.ok()) << status.message();
  ASSERT_OK(ws_dest->WaitForTransferCompletion(request.uuid()));

  for (size_t i = 0; i < slice_byte_sizes[1]; ++i) {
    EXPECT_EQ(dest_l1_ptr[i], 0xAB) << "Mismatch at byte " << i;
  }
}

TEST_F(WeightSynchronizerTest,
       PushWeightsReshardedFallbackByNameNotFoundError) {
  size_t num_layers = 2;
  size_t num_shards = 1;
  std::vector<size_t> slice_byte_sizes = {16384, 16384};
  std::vector<std::string> custom_names = {"layer_A", "layer_B"};

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_source,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_byte_sizes,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1,
                              /*parallelism=*/1, /*listener_port=*/std::nullopt,
                              /*bind_ip=*/std::nullopt, custom_names));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_dest,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_byte_sizes,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1,
                              /*parallelism=*/1, /*listener_port=*/std::nullopt,
                              /*bind_ip=*/std::nullopt, custom_names));

  ASSERT_TRUE(ws_source->local_port().has_value());
  ASSERT_TRUE(ws_dest->local_port().has_value());
  std::string dest_peer = "localhost:" + std::to_string(*ws_dest->local_port());

  tpu_sync::rpc::StartTransferRequest request;
  request.set_skip_d2h(true);
  request.set_uuid(12345);

  auto* src_unit = request.add_src_units();
  src_unit->set_data_name("unknown_layer");  // Not registered

  auto* schedules = request.mutable_shard_push_schedules();
  auto* entry = (*schedules)[0].add_entries();
  entry->set_dst_peer(dest_peer);
  entry->set_dst_shard_idx(0);
  entry->set_src_offset_bytes(0);
  entry->set_dst_offset_bytes(0);
  entry->set_size_bytes(1024);
  entry->set_count(1);
  // Do not set layer_idx

  absl::Status status = ws_source->PushWeightsResharded(request);
  EXPECT_FALSE(status.ok());
  EXPECT_EQ(status.code(), absl::StatusCode::kNotFound);
}

TEST_F(WeightSynchronizerTest, PushWeightsReshardedSkipD2h) {
  auto client_status_or = xla::GetXlaPjrtCpuClient(xla::CpuClientOptions());
  ASSERT_TRUE(client_status_or.ok()) << client_status_or.status().message();
  auto client = std::move(client_status_or.value());

  size_t slice_byte_size = 1024;

  std::vector<uint8_t> src_device_data(slice_byte_size, 0xDD);
  auto memory_space_status_or =
      client->addressable_devices()[0]->default_memory_space();
  ASSERT_TRUE(memory_space_status_or.ok())
      << memory_space_status_or.status().message();
  xla::PjRtMemorySpace* memory_space = memory_space_status_or.value();

  auto src_buffer_status_or = client->BufferFromHostBuffer(
      src_device_data.data(), xla::U8, {static_cast<int64_t>(slice_byte_size)},
      /*byte_strides=*/std::nullopt,
      xla::PjRtClient::HostBufferSemantics::kImmutableUntilTransferCompletes,
      /*on_done_with_host_buffer=*/nullptr, memory_space,
      /*device_layout=*/nullptr);
  ASSERT_TRUE(src_buffer_status_or.ok())
      << src_buffer_status_or.status().message();
  auto src_pjrt_buffer = std::move(src_buffer_status_or.value());

  std::vector<uint8_t> dest_device_data(slice_byte_size, 0x00);
  auto dest_buffer_status_or = client->BufferFromHostBuffer(
      dest_device_data.data(), xla::U8, {static_cast<int64_t>(slice_byte_size)},
      /*byte_strides=*/std::nullopt,
      xla::PjRtClient::HostBufferSemantics::kImmutableUntilTransferCompletes,
      /*on_done_with_host_buffer=*/nullptr, memory_space,
      /*device_layout=*/nullptr);
  ASSERT_TRUE(dest_buffer_status_or.ok())
      << dest_buffer_status_or.status().message();
  auto dest_pjrt_buffer = std::move(dest_buffer_status_or.value());

  auto src_handle_or =
      raiden::RaidenBufferHandle::Acquire(src_pjrt_buffer.get());
  ASSERT_TRUE(src_handle_or.ok()) << src_handle_or.status().message();
  std::vector<std::vector<raiden::RaidenBufferHandle>> src_buffers = {
      {src_handle_or.value()}};

  auto dest_handle_or =
      raiden::RaidenBufferHandle::Acquire(dest_pjrt_buffer.get());
  ASSERT_TRUE(dest_handle_or.ok()) << dest_handle_or.status().message();
  std::vector<std::vector<raiden::RaidenBufferHandle>> dest_buffers = {
      {dest_handle_or.value()}};

  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> ws_source,
      WeightSynchronizerBase::Create(src_buffers, /*local_port=*/0));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> ws_dest,
      WeightSynchronizerBase::Create(dest_buffers, /*local_port=*/0));

  ASSERT_TRUE(ws_source->local_port().has_value());
  ASSERT_TRUE(ws_dest->local_port().has_value());
  std::string dest_peer = "localhost:" + std::to_string(*ws_dest->local_port());

  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> src_host_buf,
                       ws_source->GetHostBuffer(0, 0));
  uint8_t* src_host_ptr = src_host_buf.data();
  std::memset(src_host_ptr, 0xAA, slice_byte_size);

  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> dest_host_buf,
                       ws_dest->GetHostBuffer(0, 0));
  uint8_t* dest_host_ptr = dest_host_buf.data();
  std::memset(dest_host_ptr, 0x00, slice_byte_size);

  tpu_sync::rpc::StartTransferRequest request;
  request.set_skip_d2h(true);
  request.set_uuid(12345);

  auto* schedules = request.mutable_shard_push_schedules();
  auto* entry = (*schedules)[0].add_entries();
  entry->set_dst_peer(dest_peer);
  entry->set_dst_shard_idx(0);
  entry->set_src_offset_bytes(0);
  entry->set_dst_offset_bytes(0);
  entry->set_size_bytes(slice_byte_size);
  entry->set_count(1);
  entry->set_layer_idx(0);

  ASSERT_OK(ws_dest->RegisterExpectedChunks(request.uuid(), 1));
  absl::Status status = ws_source->PushWeightsResharded(request);
  EXPECT_TRUE(status.ok()) << status.message();
  ASSERT_OK(ws_dest->WaitForTransferCompletion(request.uuid()));

  for (size_t i = 0; i < slice_byte_size; ++i) {
    EXPECT_EQ(dest_host_ptr[i], 0xAA) << "Mismatch at byte " << i;
  }

  std::memset(dest_host_ptr, 0x00, slice_byte_size);
  request.set_skip_d2h(false);
  request.set_uuid(12346);
  ASSERT_OK(ws_dest->RegisterExpectedChunks(request.uuid(), 1));
  status = ws_source->PushWeightsResharded(request);
  EXPECT_TRUE(status.ok()) << status.message();
  ASSERT_OK(ws_dest->WaitForTransferCompletion(request.uuid()));

  for (size_t i = 0; i < slice_byte_size; ++i) {
    EXPECT_EQ(dest_host_ptr[i], 0xDD) << "Mismatch at byte " << i;
  }
}

TEST_F(WeightSynchronizerTest, PushWeightsReshardedMultiLayerPipelineGrouped) {
  size_t num_layers = 4;
  size_t num_shards = 2;
  size_t slice_byte_size = 1024;

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_source,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_byte_size,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_dest,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_byte_size,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));

  ASSERT_TRUE(ws_source->local_port().has_value());
  ASSERT_TRUE(ws_dest->local_port().has_value());
  std::string dest_peer = "localhost:" + std::to_string(*ws_dest->local_port());

  for (size_t l = 0; l < num_layers; ++l) {
    for (size_t s = 0; s < num_shards; ++s) {
      TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> src_buf,
                           ws_source->GetHostBuffer(l, s));
      uint8_t* src_ptr = src_buf.data();
      TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> dst_buf,
                           ws_dest->GetHostBuffer(l, s));
      uint8_t* dst_ptr = dst_buf.data();
      std::memset(src_ptr, static_cast<int>(l * 16 + s + 1), slice_byte_size);
      std::memset(dst_ptr, 0x00, slice_byte_size);
    }
  }

  tpu_sync::rpc::StartTransferRequest request;
  request.set_skip_d2h(true);
  request.set_uuid(99901);

  auto* schedules = request.mutable_shard_push_schedules();
  for (size_t s = 0; s < num_shards; ++s) {
    for (size_t l = 0; l < num_layers; ++l) {
      auto* entry = (*schedules)[static_cast<int32_t>(s)].add_entries();
      entry->set_dst_peer(dest_peer);
      entry->set_dst_shard_idx(s);
      entry->set_src_offset_bytes(0);
      entry->set_dst_offset_bytes(0);
      entry->set_size_bytes(slice_byte_size);
      entry->set_count(1);
      entry->set_layer_idx(static_cast<int32_t>(l));
    }
  }

  // Test 1: Pipeline group size = 2 (2 layers per group)
  ws_source->SetPipelineGroupSize(2);
  EXPECT_EQ(ws_source->GetPipelineGroupSize(), 2);
  request.set_uuid(20001);
  ASSERT_OK(
      ws_dest->RegisterExpectedChunks(request.uuid(), num_layers * num_shards));
  absl::Status status = ws_source->PushWeightsResharded(request);
  EXPECT_TRUE(status.ok()) << status.message();
  ASSERT_OK(ws_dest->WaitForTransferCompletion(request.uuid()));

  for (size_t l = 0; l < num_layers; ++l) {
    for (size_t s = 0; s < num_shards; ++s) {
      TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> dst_buf,
                           ws_dest->GetHostBuffer(l, s));
      const uint8_t* dst_ptr = dst_buf.data();
      uint8_t expected_val = static_cast<uint8_t>(l * 16 + s + 1);
      for (size_t b = 0; b < slice_byte_size; ++b) {
        EXPECT_EQ(dst_ptr[b], expected_val)
            << "Mismatch at layer " << l << " shard " << s << " byte " << b;
      }
    }
  }

  // Test 2: Pipeline group size = 1 (layer-by-layer)
  for (size_t l = 0; l < num_layers; ++l) {
    for (size_t s = 0; s < num_shards; ++s) {
      TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> dst_buf,
                           ws_dest->GetHostBuffer(l, s));
      std::memset(dst_buf.data(), 0x00, slice_byte_size);
    }
  }
  ws_source->SetPipelineGroupSize(1);
  EXPECT_EQ(ws_source->GetPipelineGroupSize(), 1);
  request.set_uuid(20002);
  ASSERT_OK(
      ws_dest->RegisterExpectedChunks(request.uuid(), num_layers * num_shards));
  status = ws_source->PushWeightsResharded(request);
  EXPECT_TRUE(status.ok()) << status.message();
  ASSERT_OK(ws_dest->WaitForTransferCompletion(request.uuid()));

  for (size_t l = 0; l < num_layers; ++l) {
    for (size_t s = 0; s < num_shards; ++s) {
      TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> dst_buf,
                           ws_dest->GetHostBuffer(l, s));
      const uint8_t* dst_ptr = dst_buf.data();
      uint8_t expected_val = static_cast<uint8_t>(l * 16 + s + 1);
      for (size_t b = 0; b < slice_byte_size; ++b) {
        EXPECT_EQ(dst_ptr[b], expected_val)
            << "Mismatch at layer " << l << " shard " << s << " byte " << b;
      }
    }
  }

  // Test 3: Pipeline group size = 0 (all layers in 1 group)
  for (size_t l = 0; l < num_layers; ++l) {
    for (size_t s = 0; s < num_shards; ++s) {
      TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> dst_buf,
                           ws_dest->GetHostBuffer(l, s));
      std::memset(dst_buf.data(), 0x00, slice_byte_size);
    }
  }
  ws_source->SetPipelineGroupSize(0);
  EXPECT_EQ(ws_source->GetPipelineGroupSize(), 0);
  request.set_uuid(20003);
  ASSERT_OK(
      ws_dest->RegisterExpectedChunks(request.uuid(), num_layers * num_shards));
  status = ws_source->PushWeightsResharded(request);
  EXPECT_TRUE(status.ok()) << status.message();
  ASSERT_OK(ws_dest->WaitForTransferCompletion(request.uuid()));

  for (size_t l = 0; l < num_layers; ++l) {
    for (size_t s = 0; s < num_shards; ++s) {
      TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> dst_buf,
                           ws_dest->GetHostBuffer(l, s));
      const uint8_t* dst_ptr = dst_buf.data();
      uint8_t expected_val = static_cast<uint8_t>(l * 16 + s + 1);
      for (size_t b = 0; b < slice_byte_size; ++b) {
        EXPECT_EQ(dst_ptr[b], expected_val)
            << "Mismatch at layer " << l << " shard " << s << " byte " << b;
      }
    }
  }

  // Test 4: Pipeline group size configured via environment variable
  for (size_t l = 0; l < num_layers; ++l) {
    for (size_t s = 0; s < num_shards; ++s) {
      TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> dst_buf,
                           ws_dest->GetHostBuffer(l, s));
      std::memset(dst_buf.data(), 0x00, slice_byte_size);
    }
  }
  ws_source->SetPipelineGroupSize(std::nullopt);
  setenv("RAIDEN_WEIGHT_SYNC_PIPELINE_GROUP_SIZE", "3", 1);
  EXPECT_EQ(ws_source->GetPipelineGroupSize(), 3);
  request.set_uuid(20004);
  ASSERT_OK(
      ws_dest->RegisterExpectedChunks(request.uuid(), num_layers * num_shards));
  status = ws_source->PushWeightsResharded(request);
  EXPECT_TRUE(status.ok()) << status.message();
  ASSERT_OK(ws_dest->WaitForTransferCompletion(request.uuid()));
  unsetenv("RAIDEN_WEIGHT_SYNC_PIPELINE_GROUP_SIZE");

  for (size_t l = 0; l < num_layers; ++l) {
    for (size_t s = 0; s < num_shards; ++s) {
      TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> dst_buf,
                           ws_dest->GetHostBuffer(l, s));
      const uint8_t* dst_ptr = dst_buf.data();
      uint8_t expected_val = static_cast<uint8_t>(l * 16 + s + 1);
      for (size_t b = 0; b < slice_byte_size; ++b) {
        EXPECT_EQ(dst_ptr[b], expected_val)
            << "Mismatch at layer " << l << " shard " << s << " byte " << b;
      }
    }
  }
}

TEST_F(WeightSynchronizerTest, BindWeights) {
  auto client_status_or = xla::GetXlaPjrtCpuClient(xla::CpuClientOptions());
  ASSERT_TRUE(client_status_or.ok()) << client_status_or.status().message();
  auto client = std::move(client_status_or.value());

  size_t slice_byte_size = 1024;
  auto memory_space_status_or =
      client->addressable_devices()[0]->default_memory_space();
  ASSERT_TRUE(memory_space_status_or.ok())
      << memory_space_status_or.status().message();
  xla::PjRtMemorySpace* memory_space = memory_space_status_or.value();

  // 1. Create ALL buffers first to ensure they outlive the synchronizers
  std::vector<uint8_t> src_device_data(slice_byte_size, 0x11);
  auto src_buffer_status_or = client->BufferFromHostBuffer(
      src_device_data.data(), xla::U8, {static_cast<int64_t>(slice_byte_size)},
      /*byte_strides=*/std::nullopt,
      xla::PjRtClient::HostBufferSemantics::kImmutableUntilTransferCompletes,
      /*on_done_with_host_buffer=*/nullptr, memory_space,
      /*device_layout=*/nullptr);
  ASSERT_TRUE(src_buffer_status_or.ok())
      << src_buffer_status_or.status().message();
  auto src_pjrt_buffer = std::move(src_buffer_status_or.value());

  std::vector<uint8_t> dest_device_data(slice_byte_size, 0x00);
  auto dest_buffer_status_or = client->BufferFromHostBuffer(
      dest_device_data.data(), xla::U8, {static_cast<int64_t>(slice_byte_size)},
      /*byte_strides=*/std::nullopt,
      xla::PjRtClient::HostBufferSemantics::kImmutableUntilTransferCompletes,
      /*on_done_with_host_buffer=*/nullptr, memory_space,
      /*device_layout=*/nullptr);
  ASSERT_TRUE(dest_buffer_status_or.ok())
      << dest_buffer_status_or.status().message();
  auto dest_pjrt_buffer = std::move(dest_buffer_status_or.value());

  std::vector<uint8_t> new_src_device_data(slice_byte_size, 0x22);
  auto new_src_buffer_status_or = client->BufferFromHostBuffer(
      new_src_device_data.data(), xla::U8,
      {static_cast<int64_t>(slice_byte_size)},
      /*byte_strides=*/std::nullopt,
      xla::PjRtClient::HostBufferSemantics::kImmutableUntilTransferCompletes,
      /*on_done_with_host_buffer=*/nullptr, memory_space,
      /*device_layout=*/nullptr);
  ASSERT_TRUE(new_src_buffer_status_or.ok())
      << new_src_buffer_status_or.status().message();
  auto new_src_pjrt_buffer = std::move(new_src_buffer_status_or.value());

  std::vector<uint8_t> new_dest_device_data(slice_byte_size, 0x00);
  auto new_dest_buffer_status_or = client->BufferFromHostBuffer(
      new_dest_device_data.data(), xla::U8,
      {static_cast<int64_t>(slice_byte_size)},
      /*byte_strides=*/std::nullopt,
      xla::PjRtClient::HostBufferSemantics::kImmutableUntilTransferCompletes,
      /*on_done_with_host_buffer=*/nullptr, memory_space,
      /*device_layout=*/nullptr);
  ASSERT_TRUE(new_dest_buffer_status_or.ok())
      << new_dest_buffer_status_or.status().message();
  auto new_dest_pjrt_buffer = std::move(new_dest_buffer_status_or.value());

  // 2. Create handles
  auto src_handle_or =
      raiden::RaidenBufferHandle::Acquire(src_pjrt_buffer.get());
  ASSERT_TRUE(src_handle_or.ok()) << src_handle_or.status().message();
  std::vector<std::vector<raiden::RaidenBufferHandle>> src_buffers = {
      {src_handle_or.value()}};

  auto dest_handle_or =
      raiden::RaidenBufferHandle::Acquire(dest_pjrt_buffer.get());
  ASSERT_TRUE(dest_handle_or.ok()) << dest_handle_or.status().message();
  std::vector<std::vector<raiden::RaidenBufferHandle>> dest_buffers = {
      {dest_handle_or.value()}};

  auto new_src_handle_or =
      raiden::RaidenBufferHandle::Acquire(new_src_pjrt_buffer.get());
  ASSERT_TRUE(new_src_handle_or.ok()) << new_src_handle_or.status().message();
  std::vector<std::vector<raiden::RaidenBufferHandle>> new_src_buffers = {
      {new_src_handle_or.value()}};

  auto new_dest_handle_or =
      raiden::RaidenBufferHandle::Acquire(new_dest_pjrt_buffer.get());
  ASSERT_TRUE(new_dest_handle_or.ok()) << new_dest_handle_or.status().message();
  std::vector<std::vector<raiden::RaidenBufferHandle>> new_dest_buffers = {
      {new_dest_handle_or.value()}};

  // 3. Create synchronizers (declared after buffers, so destroyed before them)
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> ws_source,
      WeightSynchronizerBase::Create(src_buffers, /*local_port=*/0));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> ws_dest,
      WeightSynchronizerBase::Create(dest_buffers, /*local_port=*/0));

  ASSERT_TRUE(ws_source->local_port().has_value());
  ASSERT_TRUE(ws_dest->local_port().has_value());
  std::string dest_peer = "localhost:" + std::to_string(*ws_dest->local_port());

  // 4. Bind weights
  absl::Status status = ws_source->BindWeights(new_src_buffers);
  ASSERT_TRUE(status.ok()) << status.message();

  status = ws_dest->BindWeights(new_dest_buffers);
  ASSERT_TRUE(status.ok()) << status.message();

  // 5. Sync
  tpu_sync::rpc::StartTransferRequest request;
  request.set_skip_d2h(false);
  request.set_uuid(12345);

  auto* schedules = request.mutable_shard_push_schedules();
  auto* entry = (*schedules)[0].add_entries();
  entry->set_dst_peer(dest_peer);
  entry->set_dst_shard_idx(0);
  entry->set_src_offset_bytes(0);
  entry->set_dst_offset_bytes(0);
  entry->set_size_bytes(slice_byte_size);
  entry->set_count(1);
  entry->set_layer_idx(0);

  ASSERT_OK(ws_dest->RegisterExpectedChunks(request.uuid(), 1));
  status = ws_source->PushWeightsResharded(request);
  EXPECT_TRUE(status.ok()) << status.message();
  ASSERT_OK(ws_dest->WaitForTransferCompletion(request.uuid()));

  auto h2d_future_or = ws_dest->H2d();
  ASSERT_TRUE(h2d_future_or.ok()) << h2d_future_or.status().message();
  status = h2d_future_or.value().Await();
  EXPECT_TRUE(status.ok()) << status.message();

  // 6. Verify
  std::vector<uint8_t> new_dest_readback(slice_byte_size, 0);
  auto copy_status =
      new_dest_pjrt_buffer
          ->CopyRawToHost(new_dest_readback.data(), 0, slice_byte_size)
          .Await();
  ASSERT_TRUE(copy_status.ok()) << copy_status.message();
  for (size_t i = 0; i < slice_byte_size; ++i) {
    EXPECT_EQ(new_dest_readback[i], 0x22)
        << "Mismatch in new dest buffer at byte " << i;
  }

  std::vector<uint8_t> old_dest_readback(slice_byte_size, 0xFF);
  copy_status =
      dest_pjrt_buffer
          ->CopyRawToHost(old_dest_readback.data(), 0, slice_byte_size)
          .Await();
  ASSERT_TRUE(copy_status.ok()) << copy_status.message();
  for (size_t i = 0; i < slice_byte_size; ++i) {
    EXPECT_EQ(old_dest_readback[i], 0x00)
        << "Mismatch in old dest buffer at byte " << i;
  }
}

// CPU-only instances never bind device buffers and must keep their legacy
// no-op D2h/H2d behavior; UnbindWeights() must not be required to use them.
TEST_F(WeightSynchronizerTest, CpuOnlyInstanceD2hH2dRemainNoOp) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws,
                          WeightSynchronizerBase::Create(
                              num_layers_, num_shards_, slice_byte_size_,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));

  auto d2h_or = ws->D2h();
  ASSERT_TRUE(d2h_or.ok()) << d2h_or.status().message();
  EXPECT_OK(d2h_or.value().Await());

  auto h2d_or = ws->H2d();
  ASSERT_TRUE(h2d_or.ok()) << h2d_or.status().message();
  EXPECT_OK(h2d_or.value().Await());
}

TEST_F(WeightSynchronizerTest, UnbindWeightsFailsTransfersUntilRebound) {
  auto client_status_or = xla::GetXlaPjrtCpuClient(xla::CpuClientOptions());
  ASSERT_TRUE(client_status_or.ok()) << client_status_or.status().message();
  auto client = std::move(client_status_or.value());

  size_t slice_byte_size = 1024;
  auto memory_space_status_or =
      client->addressable_devices()[0]->default_memory_space();
  ASSERT_TRUE(memory_space_status_or.ok())
      << memory_space_status_or.status().message();
  xla::PjRtMemorySpace* memory_space = memory_space_status_or.value();

  auto make_buffer = [&](uint8_t fill) {
    std::vector<uint8_t> data(slice_byte_size, fill);
    auto buf_or = client->BufferFromHostBuffer(
        data.data(), xla::U8, {static_cast<int64_t>(slice_byte_size)},
        /*byte_strides=*/std::nullopt,
        xla::PjRtClient::HostBufferSemantics::kImmutableUntilTransferCompletes,
        /*on_done_with_host_buffer=*/nullptr, memory_space,
        /*device_layout=*/nullptr);
    EXPECT_TRUE(buf_or.ok()) << buf_or.status().message();
    return std::move(buf_or.value());
  };

  // Buffers are declared before synchronizers so they outlive them.
  auto src_pjrt_buffer = make_buffer(0x11);
  auto dest_pjrt_buffer = make_buffer(0x00);
  auto new_src_pjrt_buffer = make_buffer(0x33);
  auto new_dest_pjrt_buffer = make_buffer(0x00);

  auto acquire = [](xla::PjRtBuffer* buf) {
    auto h = raiden::RaidenBufferHandle::Acquire(buf);
    EXPECT_TRUE(h.ok()) << h.status().message();
    return std::vector<std::vector<raiden::RaidenBufferHandle>>{{h.value()}};
  };

  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> ws_source,
      WeightSynchronizerBase::Create(acquire(src_pjrt_buffer.get()),
                                     /*local_port=*/0));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> ws_dest,
      WeightSynchronizerBase::Create(acquire(dest_pjrt_buffer.get()),
                                     /*local_port=*/0));
  ASSERT_TRUE(ws_source->local_port().has_value());
  ASSERT_TRUE(ws_dest->local_port().has_value());
  std::string dest_peer = "localhost:" + std::to_string(*ws_dest->local_port());

  auto make_request = [&](uint64_t uuid) {
    tpu_sync::rpc::StartTransferRequest request;
    request.set_skip_d2h(false);
    request.set_uuid(uuid);
    auto* entry = (*request.mutable_shard_push_schedules())[0].add_entries();
    entry->set_dst_peer(dest_peer);
    entry->set_dst_shard_idx(0);
    entry->set_src_offset_bytes(0);
    entry->set_dst_offset_bytes(0);
    entry->set_size_bytes(slice_byte_size);
    entry->set_count(1);
    entry->set_layer_idx(0);
    return request;
  };

  // 1. Baseline transfer works while bound.
  {
    auto request = make_request(1);
    ASSERT_OK(ws_dest->RegisterExpectedChunks(request.uuid(), 1));
    ASSERT_OK(ws_source->PushWeightsResharded(request));
    ASSERT_OK(ws_dest->WaitForTransferCompletion(request.uuid()));
    auto h2d_or = ws_dest->H2d();
    ASSERT_TRUE(h2d_or.ok()) << h2d_or.status().message();
    ASSERT_OK(h2d_or.value().Await());
  }

  // 2. Unbind both sides (explicit API on source, empty-bind alias on dest).
  ws_source->UnbindWeights();
  ASSERT_OK(ws_dest->BindWeights({}));

  // 3. Direct device entry points must fail with FailedPrecondition.
  EXPECT_EQ(ws_source->D2h().status().code(),
            absl::StatusCode::kFailedPrecondition);
  EXPECT_EQ(ws_dest->H2d().status().code(),
            absl::StatusCode::kFailedPrecondition);

  // 4. Controller-driven push with skip_d2h=false must also fail rather than
  //    silently shipping stale host staging bytes.
  {
    auto request = make_request(2);
    absl::Status status = ws_source->PushWeightsResharded(request);
    EXPECT_EQ(status.code(), absl::StatusCode::kFailedPrecondition)
        << status.message();
  }

  // 5. Re-binding on the same instances fully recovers (no re-creation).
  ASSERT_OK(ws_source->BindWeights(acquire(new_src_pjrt_buffer.get())));
  ASSERT_OK(ws_dest->BindWeights(acquire(new_dest_pjrt_buffer.get())));
  {
    auto request = make_request(3);
    ASSERT_OK(ws_dest->RegisterExpectedChunks(request.uuid(), 1));
    ASSERT_OK(ws_source->PushWeightsResharded(request));
    ASSERT_OK(ws_dest->WaitForTransferCompletion(request.uuid()));
    auto h2d_or = ws_dest->H2d();
    ASSERT_TRUE(h2d_or.ok()) << h2d_or.status().message();
    ASSERT_OK(h2d_or.value().Await());
  }

  std::vector<uint8_t> readback(slice_byte_size, 0);
  ASSERT_OK(
      new_dest_pjrt_buffer->CopyRawToHost(readback.data(), 0, slice_byte_size)
          .Await());
  for (size_t i = 0; i < slice_byte_size; ++i) {
    EXPECT_EQ(readback[i], 0x33) << "Mismatch at byte " << i;
  }
}

TEST_F(WeightSynchronizerTest, TilingSkipScenarios) {
  auto client_status_or = xla::GetXlaPjrtCpuClient(xla::CpuClientOptions());
  ASSERT_TRUE(client_status_or.ok()) << client_status_or.status().message();
  auto client = std::move(client_status_or.value());

  auto memory_space_status_or =
      client->addressable_devices()[0]->default_memory_space();
  ASSERT_TRUE(memory_space_status_or.ok())
      << memory_space_status_or.status().message();
  xla::PjRtMemorySpace* memory_space = memory_space_status_or.value();

  struct TestCaseRunner {
    xla::PjRtClient* client;
    xla::PjRtMemorySpace* memory_space;

    struct WSWrapper {
      std::unique_ptr<xla::PjRtBuffer> pjrt_buffer;
      std::unique_ptr<WeightSynchronizerBase> ws;
    };

    WSWrapper CreateWS(xla::PrimitiveType type, absl::Span<const int64_t> dims,
                       const xla::Layout& layout,
                       std::vector<uint8_t>& placeholder) {
      xla::Shape default_shape = xla::ShapeUtil::MakeShape(type, dims);
      size_t byte_size = xla::ShapeUtil::ByteSizeOf(default_shape);
      placeholder.resize(byte_size, 0);

      auto buffer_status_or =
          client->BufferFromHostBuffer(placeholder.data(), type, dims,
                                       /*byte_strides=*/std::nullopt,
                                       xla::PjRtClient::HostBufferSemantics::
                                           kImmutableUntilTransferCompletes,
                                       /*on_done_with_host_buffer=*/nullptr,
                                       memory_space, /*device_layout=*/nullptr);
      EXPECT_TRUE(buffer_status_or.ok()) << buffer_status_or.status().message();
      auto pjrt_buffer = std::move(buffer_status_or.value());

      auto handle_or = raiden::RaidenBufferHandle::Acquire(pjrt_buffer.get());
      EXPECT_TRUE(handle_or.ok()) << handle_or.status().message();

      handle_or.value().shape = xla::ShapeUtil::MakeShapeWithDenseLayout(
          type, dims, layout.minor_to_major(), layout.tiles());

      std::vector<std::vector<raiden::RaidenBufferHandle>> buffers = {
          {handle_or.value()}};

      absl::StatusOr<std::unique_ptr<WeightSynchronizerBase>> ws =
          WeightSynchronizerBase::Create(buffers, /*local_port=*/0);
      EXPECT_TRUE(ws.ok()) << ws.status().message();
      return WSWrapper{std::move(pjrt_buffer), *std::move(ws)};
    }
  } runner{client.get(), memory_space};

  // Case 1: Tiled Layout, perfect division (no padding), identical layouts.
  {
    xla::Layout layout =
        xla::LayoutUtil::MakeLayout({1, 0}, {xla::Tile({4, 4})});
    std::vector<uint8_t> src_device_placeholder;
    auto src_ws = runner.CreateWS(xla::PrimitiveType::F32, {8, 8}, layout,
                                  src_device_placeholder);

    TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> src_host_buf,
                         src_ws.ws->GetHostBuffer(0, 0));
    float* src_host = reinterpret_cast<float*>(src_host_buf.data());
    for (int i = 0; i < 64; ++i) {
      src_host[i] = static_cast<float>(i);
    }

    // Test with skip = true
    tpu_sync::rpc::StartTransferRequest req_true;
    (*req_true.mutable_skip_tiling())[0] = true;
    src_ws.ws->StoreSkipTiling(123, req_true);
    absl::StatusOr<raiden::PjRtCopyFuture> h2d_fut = src_ws.ws->H2d(123);
    ASSERT_TRUE(h2d_fut.ok()) << h2d_fut.status().message();
    ASSERT_TRUE(h2d_fut.value().Await().ok());

    std::vector<float> dst_host_raw(64, 0.0f);
    auto src_handle_or =
        raiden::RaidenBufferHandle::Acquire(src_ws.pjrt_buffer.get());
    ASSERT_TRUE(src_handle_or.ok());
    auto raw_d2h_fut = src_handle_or.value().CopyRawDeviceToHost(
        dst_host_raw.data(), 0, 64 * sizeof(float));
    ASSERT_TRUE(raw_d2h_fut.Await().ok());

    // Verify that the data is NOT permuted on device (tiling was skipped)
    for (int i = 0; i < 64; ++i) {
      EXPECT_EQ(dst_host_raw[i], static_cast<float>(i))
          << "Mismatch at index " << i;
    }

    // Now test with skip = false (tiling should occur)
    tpu_sync::rpc::StartTransferRequest req_false;
    (*req_false.mutable_skip_tiling())[0] = false;
    src_ws.ws->StoreSkipTiling(456, req_false);
    h2d_fut = src_ws.ws->H2d(456);
    ASSERT_TRUE(h2d_fut.ok()) << h2d_fut.status().message();
    ASSERT_TRUE(h2d_fut.value().Await().ok());

    raw_d2h_fut = src_handle_or.value().CopyRawDeviceToHost(
        dst_host_raw.data(), 0, 64 * sizeof(float));
    ASSERT_TRUE(raw_d2h_fut.Await().ok());
    EXPECT_NE(dst_host_raw[4], 4.0f);
    EXPECT_EQ(dst_host_raw[16], 4.0f);
  }
}

TEST_F(WeightSynchronizerTest, TilingActiveByDefault) {
  auto client_status_or = xla::GetXlaPjrtCpuClient(xla::CpuClientOptions());
  ASSERT_TRUE(client_status_or.ok()) << client_status_or.status().message();
  auto client = std::move(client_status_or.value());

  auto memory_space_status_or =
      client->addressable_devices()[0]->default_memory_space();
  ASSERT_TRUE(memory_space_status_or.ok())
      << memory_space_status_or.status().message();
  xla::PjRtMemorySpace* memory_space = memory_space_status_or.value();

  struct TestCaseRunner {
    xla::PjRtClient* client;
    xla::PjRtMemorySpace* memory_space;

    struct WSWrapper {
      std::unique_ptr<xla::PjRtBuffer> pjrt_buffer;
      std::unique_ptr<WeightSynchronizerBase> ws;
    };

    WSWrapper CreateWS(xla::PrimitiveType type, absl::Span<const int64_t> dims,
                       const xla::Layout& layout,
                       std::vector<uint8_t>& placeholder) {
      xla::Shape default_shape = xla::ShapeUtil::MakeShape(type, dims);
      size_t byte_size = xla::ShapeUtil::ByteSizeOf(default_shape);
      placeholder.resize(byte_size, 0);

      auto buffer_status_or =
          client->BufferFromHostBuffer(placeholder.data(), type, dims,
                                       /*byte_strides=*/std::nullopt,
                                       xla::PjRtClient::HostBufferSemantics::
                                           kImmutableUntilTransferCompletes,
                                       /*on_done_with_host_buffer=*/nullptr,
                                       memory_space, /*device_layout=*/nullptr);
      EXPECT_TRUE(buffer_status_or.ok()) << buffer_status_or.status().message();
      auto pjrt_buffer = std::move(buffer_status_or.value());

      auto handle_or = raiden::RaidenBufferHandle::Acquire(pjrt_buffer.get());
      EXPECT_TRUE(handle_or.ok()) << handle_or.status().message();

      handle_or.value().shape = xla::ShapeUtil::MakeShapeWithDenseLayout(
          type, dims, layout.minor_to_major(), layout.tiles());

      std::vector<std::vector<raiden::RaidenBufferHandle>> buffers = {
          {handle_or.value()}};

      absl::StatusOr<std::unique_ptr<WeightSynchronizerBase>> ws =
          WeightSynchronizerBase::Create(buffers, /*local_port=*/0);
      EXPECT_TRUE(ws.ok()) << ws.status().message();
      return WSWrapper{std::move(pjrt_buffer), *std::move(ws)};
    }
  } runner{client.get(), memory_space};

  // Case: Tiled Layout, calling H2d() without arguments should run tiling by
  // default.
  {
    xla::Layout layout =
        xla::LayoutUtil::MakeLayout({1, 0}, {xla::Tile({4, 4})});
    std::vector<uint8_t> src_device_placeholder;
    auto src_ws = runner.CreateWS(xla::PrimitiveType::F32, {8, 8}, layout,
                                  src_device_placeholder);

    TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> src_host_buf,
                         src_ws.ws->GetHostBuffer(0, 0));
    float* src_host = reinterpret_cast<float*>(src_host_buf.data());
    for (int i = 0; i < 64; ++i) {
      src_host[i] = static_cast<float>(i);
    }

    // Call H2d without arguments -> should use tiling by default
    absl::StatusOr<raiden::PjRtCopyFuture> h2d_fut = src_ws.ws->H2d();
    ASSERT_TRUE(h2d_fut.ok()) << h2d_fut.status().message();
    ASSERT_TRUE(h2d_fut.value().Await().ok());

    std::vector<float> dst_host_raw(64, 0.0f);
    auto src_handle_or =
        raiden::RaidenBufferHandle::Acquire(src_ws.pjrt_buffer.get());
    ASSERT_TRUE(src_handle_or.ok());
    auto raw_d2h_fut = src_handle_or.value().CopyRawDeviceToHost(
        dst_host_raw.data(), 0, 64 * sizeof(float));
    ASSERT_TRUE(raw_d2h_fut.Await().ok());

    // Verify that the data IS permuted on device (tiling occurred)
    EXPECT_NE(dst_host_raw[4], 4.0f);
    EXPECT_EQ(dst_host_raw[16], 4.0f);
  }
}

TEST_F(WeightSynchronizerTest, H2dTilesAllShardsAndLayersConcurrently) {
  constexpr int kNumShards = 4;
  constexpr int kNumLayers = 3;
  constexpr int kRows = 8;
  constexpr int kCols = 8;
  constexpr int kElems = kRows * kCols;
  xla::CpuClientOptions options;
  options.cpu_device_count = kNumShards;
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> client,
                          xla::GetXlaPjrtCpuClient(options));
  ASSERT_GE(client->addressable_devices().size(), kNumShards);

  const xla::Layout layout =
      xla::LayoutUtil::MakeLayout({1, 0}, {xla::Tile({4, 4})});
  std::vector<float> placeholder(kElems, 0.0f);
  std::vector<std::vector<std::unique_ptr<xla::PjRtBuffer>>> pjrt_buffers(
      kNumLayers);
  std::vector<std::vector<raiden::RaidenBufferHandle>> layer_buffers(
      kNumLayers);
  for (int l = 0; l < kNumLayers; ++l) {
    for (int s = 0; s < kNumShards; ++s) {
      TF_ASSERT_OK_AND_ASSIGN(
          xla::PjRtMemorySpace * memory_space,
          client->addressable_devices()[s]->default_memory_space());
      TF_ASSERT_OK_AND_ASSIGN(
          std::unique_ptr<xla::PjRtBuffer> pjrt_buffer,
          client->BufferFromHostBuffer(
              placeholder.data(), xla::PrimitiveType::F32, {kRows, kCols},
              /*byte_strides=*/std::nullopt,
              xla::PjRtClient::HostBufferSemantics::
                  kImmutableUntilTransferCompletes,
              /*on_done_with_host_buffer=*/nullptr, memory_space,
              /*device_layout=*/nullptr));
      TF_ASSERT_OK_AND_ASSIGN(
          raiden::RaidenBufferHandle handle,
          raiden::RaidenBufferHandle::Acquire(pjrt_buffer.get()));
      handle.shape = xla::ShapeUtil::MakeShapeWithDenseLayout(
          xla::PrimitiveType::F32, {kRows, kCols}, layout.minor_to_major(),
          layout.tiles());
      layer_buffers[l].push_back(handle);
      pjrt_buffers[l].push_back(std::move(pjrt_buffer));
    }
  }
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> ws,
      WeightSynchronizerBase::Create(layer_buffers, /*local_port=*/0));

  auto value_at = [](int l, int s, int i) {
    return static_cast<float>(1000 * l + 100 * s + i);
  };
  for (int l = 0; l < kNumLayers; ++l) {
    for (int s = 0; s < kNumShards; ++s) {
      TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> host_buf,
                           ws->GetHostBuffer(l, s));
      float* host = reinterpret_cast<float*>(host_buf.data());
      for (int i = 0; i < kElems; ++i) host[i] = value_at(l, s, i);
    }
  }

  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture h2d_future, ws->H2d());
  ABSL_ASSERT_OK(h2d_future.Await());

  for (int l = 0; l < kNumLayers; ++l) {
    for (int s = 0; s < kNumShards; ++s) {
      TF_ASSERT_OK_AND_ASSIGN(
          raiden::RaidenBufferHandle handle,
          raiden::RaidenBufferHandle::Acquire(pjrt_buffers[l][s].get()));
      std::vector<float> device(kElems, -1.0f);
      ABSL_ASSERT_OK(
          handle.CopyRawDeviceToHost(device.data(), 0, kElems * sizeof(float))
              .Await());
      for (int r = 0; r < kRows; ++r) {
        for (int c = 0; c < kCols; ++c) {
          // Row-major 4x4 tiles: tiles are laid out row-major, as are the
          // elements within each tile.
          const int physical =
              ((r / 4) * (kCols / 4) + c / 4) * 16 + (r % 4) * 4 + c % 4;
          EXPECT_EQ(device[physical], value_at(l, s, r * kCols + c))
              << "layer " << l << " shard " << s << " r " << r << " c " << c;
        }
      }
    }
  }
}

TEST_F(WeightSynchronizerTest, LazyTiledBufferAllocationSavesMemory) {
  auto client_status_or = xla::GetXlaPjrtCpuClient(xla::CpuClientOptions());
  ASSERT_TRUE(client_status_or.ok()) << client_status_or.status().message();
  auto client = std::move(client_status_or.value());

  auto memory_space_status_or =
      client->addressable_devices()[0]->default_memory_space();
  ASSERT_TRUE(memory_space_status_or.ok())
      << memory_space_status_or.status().message();
  xla::PjRtMemorySpace* memory_space = memory_space_status_or.value();

  struct TestCaseRunner {
    xla::PjRtClient* client;
    xla::PjRtMemorySpace* memory_space;

    struct WSWrapper {
      std::unique_ptr<xla::PjRtBuffer> pjrt_buffer;
      std::unique_ptr<WeightSynchronizerBase> ws;
    };

    WSWrapper CreateWS(xla::PrimitiveType type, absl::Span<const int64_t> dims,
                       const xla::Layout& layout,
                       std::vector<uint8_t>& placeholder) {
      xla::Shape default_shape = xla::ShapeUtil::MakeShape(type, dims);
      size_t byte_size = xla::ShapeUtil::ByteSizeOf(default_shape);
      placeholder.resize(byte_size, 0);

      auto buffer_status_or =
          client->BufferFromHostBuffer(placeholder.data(), type, dims,
                                       /*byte_strides=*/std::nullopt,
                                       xla::PjRtClient::HostBufferSemantics::
                                           kImmutableUntilTransferCompletes,
                                       /*on_done_with_host_buffer=*/nullptr,
                                       memory_space, /*device_layout=*/nullptr);
      EXPECT_TRUE(buffer_status_or.ok()) << buffer_status_or.status().message();
      auto pjrt_buffer = std::move(buffer_status_or.value());

      auto handle_or = raiden::RaidenBufferHandle::Acquire(pjrt_buffer.get());
      EXPECT_TRUE(handle_or.ok()) << handle_or.status().message();

      handle_or.value().shape = xla::ShapeUtil::MakeShapeWithDenseLayout(
          type, dims, layout.minor_to_major(), layout.tiles());

      std::vector<std::vector<raiden::RaidenBufferHandle>> buffers = {
          {handle_or.value()}};

      absl::StatusOr<std::unique_ptr<WeightSynchronizerBase>> ws =
          WeightSynchronizerBase::Create(buffers, /*local_port=*/0);
      EXPECT_TRUE(ws.ok()) << ws.status().message();
      return WSWrapper{std::move(pjrt_buffer), *std::move(ws)};
    }
  } runner{client.get(), memory_space};

  xla::Layout layout = xla::LayoutUtil::MakeLayout({1, 0}, {xla::Tile({4, 4})});
  std::vector<uint8_t> src_device_placeholder;
  auto src_ws = runner.CreateWS(xla::PrimitiveType::F32, {8, 8}, layout,
                                src_device_placeholder);

  // 1. Verify tiled_ptr is NOT pre-allocated during initialization (lazy
  // allocation saves memory)
  EXPECT_EQ(src_ws.ws->GetTiledPointer(0, 0), nullptr);

  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> src_host_buf,
                       src_ws.ws->GetHostBuffer(0, 0));
  float* src_host = reinterpret_cast<float*>(src_host_buf.data());
  for (int i = 0; i < 64; ++i) {
    src_host[i] = static_cast<float>(i);
  }

  // 2. When skip_tiling is true, H2d executes without allocating tiled_ptr
  tpu_sync::rpc::StartTransferRequest req_true;
  (*req_true.mutable_skip_tiling())[0] = true;
  src_ws.ws->StoreSkipTiling(999, req_true);
  auto h2d_skip = src_ws.ws->H2d(999);
  ASSERT_TRUE(h2d_skip.ok());
  ASSERT_TRUE(h2d_skip.value().Await().ok());

  // tiled_ptr MUST remain nullptr when tiling is skipped (0 bytes wasted)
  EXPECT_EQ(src_ws.ws->GetTiledPointer(0, 0), nullptr);

  // 3. When skip_tiling is false, tiled_ptr is lazily allocated on demand
  // during H2d
  tpu_sync::rpc::StartTransferRequest req_false;
  (*req_false.mutable_skip_tiling())[0] = false;
  src_ws.ws->StoreSkipTiling(1000, req_false);
  auto h2d_tile = src_ws.ws->H2d(1000);
  ASSERT_TRUE(h2d_tile.ok());
  ASSERT_TRUE(h2d_tile.value().Await().ok());

  // Now tiled_ptr is non-null because tiling actually ran!
  EXPECT_NE(src_ws.ws->GetTiledPointer(0, 0), nullptr);

  // 4. Verify that layers on the same shard reuse the exact same shared
  // scratchpad pointer
  EXPECT_EQ(src_ws.ws->GetTiledPointer(0, 0), src_ws.ws->GetTiledPointer(1, 0));
}

TEST_F(WeightSynchronizerTest, OneDimensionalTiledTensorH2dAndD2hRoundtrip) {
  auto client_status_or = xla::GetXlaPjrtCpuClient(xla::CpuClientOptions());
  ASSERT_TRUE(client_status_or.ok()) << client_status_or.status().message();
  auto client = std::move(client_status_or.value());

  auto memory_space_status_or =
      client->addressable_devices()[0]->default_memory_space();
  ASSERT_TRUE(memory_space_status_or.ok())
      << memory_space_status_or.status().message();
  xla::PjRtMemorySpace* memory_space = memory_space_status_or.value();

  struct TestCaseRunner {
    xla::PjRtClient* client;
    xla::PjRtMemorySpace* memory_space;

    struct WSWrapper {
      std::unique_ptr<xla::PjRtBuffer> pjrt_buffer;
      std::unique_ptr<WeightSynchronizerBase> ws;
    };

    WSWrapper CreateWS(xla::PrimitiveType type, absl::Span<const int64_t> dims,
                       const xla::Layout& layout,
                       std::vector<uint8_t>& placeholder) {
      // Allocate device placeholder with full physical tiled size (1024
      // elements = 4096 bytes)
      placeholder.resize(1024 * sizeof(float), 0);

      auto buffer_status_or =
          client->BufferFromHostBuffer(placeholder.data(), type, {1024},
                                       /*byte_strides=*/std::nullopt,
                                       xla::PjRtClient::HostBufferSemantics::
                                           kImmutableUntilTransferCompletes,
                                       /*on_done_with_host_buffer=*/nullptr,
                                       memory_space, /*device_layout=*/nullptr);
      EXPECT_TRUE(buffer_status_or.ok()) << buffer_status_or.status().message();
      auto pjrt_buffer = std::move(buffer_status_or.value());

      auto handle_or = raiden::RaidenBufferHandle::Acquire(pjrt_buffer.get());
      EXPECT_TRUE(handle_or.ok()) << handle_or.status().message();

      // Logical shape is {64}, with physical tile {8, 128}
      handle_or.value().shape = xla::ShapeUtil::MakeShapeWithDenseLayout(
          type, dims, layout.minor_to_major(), layout.tiles());

      std::vector<std::vector<raiden::RaidenBufferHandle>> buffers = {
          {handle_or.value()}};

      absl::StatusOr<std::unique_ptr<WeightSynchronizerBase>> ws =
          WeightSynchronizerBase::Create(buffers, /*local_port=*/0);
      EXPECT_TRUE(ws.ok()) << ws.status().message();
      return WSWrapper{std::move(pjrt_buffer), *std::move(ws)};
    }
  } runner{client.get(), memory_space};

  // 1D tensor: shape {64}, F32, standard hardware 2D tile {8, 128}
  // Logical size = 64 * 4 = 256 bytes.
  // Physical tile size = 8 * 128 * 4 = 4096 bytes.
  xla::Layout layout = xla::LayoutUtil::MakeLayout({0}, {xla::Tile({8, 128})});
  std::vector<uint8_t> device_placeholder;
  auto ws_wrap = runner.CreateWS(xla::PrimitiveType::F32, {64}, layout,
                                 device_placeholder);

  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> host_buf,
                       ws_wrap.ws->GetHostBuffer(0, 0));
  float* host_ptr = reinterpret_cast<float*>(host_buf.data());
  for (int i = 0; i < 64; ++i) {
    host_ptr[i] = static_cast<float>(i + 1);
  }

  // 1. Run H2D (linear host buffer -> tiled device buffer)
  absl::StatusOr<raiden::PjRtCopyFuture> h2d_fut = ws_wrap.ws->H2d();
  ASSERT_TRUE(h2d_fut.ok()) << h2d_fut.status().message();
  ASSERT_TRUE(h2d_fut.value().Await().ok());

  // Inspect physical device buffer:
  // For shape {64} with tile {8, 128}, physical buffer has 1024 elements (4096
  // bytes). Element index 32 (value 33.0f) is placed at physical tile index 128
  // (byte offset 512).
  std::vector<float> dev_raw(1024, 0.0f);
  auto handle_or =
      raiden::RaidenBufferHandle::Acquire(ws_wrap.pjrt_buffer.get());
  ASSERT_TRUE(handle_or.ok());
  auto raw_fut = handle_or.value().CopyRawDeviceToHost(dev_raw.data(), 0,
                                                       1024 * sizeof(float));
  ASSERT_TRUE(raw_fut.Await().ok());
  // Verify element 32 (value 33.0f) is written to device memory:
  EXPECT_EQ(dev_raw[32], 33.0f);

  // 2. Zero out host memory to verify D2H roundtrip
  for (int i = 0; i < 64; ++i) {
    host_ptr[i] = 0.0f;
  }

  // 3. Run D2H (tiled device buffer -> linear host buffer)
  absl::StatusOr<raiden::PjRtCopyFuture> d2h_fut = ws_wrap.ws->D2h();
  ASSERT_TRUE(d2h_fut.ok()) << d2h_fut.status().message();
  ASSERT_TRUE(d2h_fut.value().Await().ok());

  // 4. Verify all 64 elements preserved exact numerical values after D2H
  // detiling
  for (int i = 0; i < 64; ++i) {
    EXPECT_EQ(host_ptr[i], static_cast<float>(i + 1))
        << "Numerical mismatch at index " << i << " after D2H detiling!";
  }
}

TEST_F(WeightSynchronizerTest, DeferredH2dTilesHostBufferOnDataReceived) {
  auto client_status_or = xla::GetXlaPjrtCpuClient(xla::CpuClientOptions());
  ASSERT_TRUE(client_status_or.ok()) << client_status_or.status().message();
  std::unique_ptr<xla::PjRtClient> client = *std::move(client_status_or);
  absl::StatusOr<xla::PjRtMemorySpace*> memory_space =
      client->addressable_devices()[0]->default_memory_space();
  ASSERT_TRUE(memory_space.ok()) << memory_space.status().message();

  std::vector<float> placeholder(64, 0.0f);
  absl::StatusOr<std::unique_ptr<xla::PjRtBuffer>> pjrt_buffer =
      client->BufferFromHostBuffer(
          placeholder.data(), xla::PrimitiveType::F32, {8, 8},
          /*byte_strides=*/std::nullopt,
          xla::PjRtClient::HostBufferSemantics::
              kImmutableUntilTransferCompletes,
          /*on_done_with_host_buffer=*/nullptr, *memory_space,
          /*device_layout=*/nullptr);
  ASSERT_TRUE(pjrt_buffer.ok()) << pjrt_buffer.status().message();
  absl::StatusOr<raiden::RaidenBufferHandle> handle =
      raiden::RaidenBufferHandle::Acquire(pjrt_buffer->get());
  ASSERT_TRUE(handle.ok()) << handle.status().message();
  handle->shape = xla::ShapeUtil::MakeShapeWithDenseLayout(
      xla::PrimitiveType::F32, {8, 8}, {1, 0}, {xla::Tile({4, 4})});
  std::vector<std::vector<raiden::RaidenBufferHandle>> buffers = {{*handle}};

  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> ws,
      WeightSynchronizerBase::Create(
          buffers, /*local_port=*/0, /*external_host_ptrs=*/std::nullopt,
          /*unsafe_skip_buffer_lock=*/false, /*parallelism=*/1,
          /*listener_port=*/std::nullopt, /*bind_ip=*/std::nullopt,
          /*layer_names=*/std::vector<std::string>{}, /*auto_h2d=*/false));

  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> host_buf, ws->GetHostBuffer(0, 0));
  float* host = reinterpret_cast<float*>(host_buf.data());
  for (int i = 0; i < 64; ++i) {
    host[i] = static_cast<float>(i);
  }

  // With auto_h2d=false, OnDataReceived of a leaf receiver tiles the host
  // buffer in place.
  constexpr uint64_t kUuid = 777;
  tpu_sync::rpc::StartTransferRequest req;
  req.set_host_tiling_mode(tpu_sync::rpc::HOST_TILING_MODE_ON_ARRIVAL);
  ws->StoreSkipTiling(kUuid, req);
  ASSERT_OK(ws->OnLayerDataReceived(/*layer_idx=*/0, kUuid));
  ASSERT_OK(ws->OnDataReceived(kUuid));
  EXPECT_EQ(host[4], 8.0f);
  EXPECT_EQ(host[16], 4.0f);

  // H2d then performs a raw copy of the already-tiled host buffer.
  absl::StatusOr<raiden::PjRtCopyFuture> h2d_fut = ws->H2d(kUuid);
  ASSERT_TRUE(h2d_fut.ok()) << h2d_fut.status().message();
  ASSERT_OK(h2d_fut->Await());

  std::vector<float> dev_raw(64, -1.0f);
  ASSERT_OK(handle->CopyRawDeviceToHost(dev_raw.data(), 0, 64 * sizeof(float))
                .Await());
  for (int i = 0; i < 64; ++i) {
    EXPECT_EQ(dev_raw[i], host[i]) << "Mismatch at index " << i;
  }
  EXPECT_EQ(dev_raw[16], 4.0f);
}

TEST_F(WeightSynchronizerTest, H2dTracksPerLayerHostLayout) {
  auto client_status_or = xla::GetXlaPjrtCpuClient(xla::CpuClientOptions());
  ASSERT_TRUE(client_status_or.ok()) << client_status_or.status().message();
  std::unique_ptr<xla::PjRtClient> client = *std::move(client_status_or);
  absl::StatusOr<xla::PjRtMemorySpace*> memory_space =
      client->addressable_devices()[0]->default_memory_space();
  ASSERT_TRUE(memory_space.ok()) << memory_space.status().message();

  std::vector<float> placeholder(64, 0.0f);
  absl::StatusOr<std::unique_ptr<xla::PjRtBuffer>> pjrt_buffer =
      client->BufferFromHostBuffer(
          placeholder.data(), xla::PrimitiveType::F32, {8, 8},
          /*byte_strides=*/std::nullopt,
          xla::PjRtClient::HostBufferSemantics::
              kImmutableUntilTransferCompletes,
          /*on_done_with_host_buffer=*/nullptr, *memory_space,
          /*device_layout=*/nullptr);
  ASSERT_TRUE(pjrt_buffer.ok()) << pjrt_buffer.status().message();
  absl::StatusOr<raiden::RaidenBufferHandle> handle =
      raiden::RaidenBufferHandle::Acquire(pjrt_buffer->get());
  ASSERT_TRUE(handle.ok()) << handle.status().message();
  handle->shape = xla::ShapeUtil::MakeShapeWithDenseLayout(
      xla::PrimitiveType::F32, {8, 8}, {1, 0}, {xla::Tile({4, 4})});
  std::vector<std::vector<raiden::RaidenBufferHandle>> buffers = {{*handle}};

  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> ws,
      WeightSynchronizerBase::Create(
          buffers, /*local_port=*/0, /*external_host_ptrs=*/std::nullopt,
          /*unsafe_skip_buffer_lock=*/false, /*parallelism=*/1,
          /*listener_port=*/std::nullopt, /*bind_ip=*/std::nullopt,
          /*layer_names=*/std::vector<std::string>{}, /*auto_h2d=*/false));

  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> host_buf, ws->GetHostBuffer(0, 0));
  float* host = reinterpret_cast<float*>(host_buf.data());
  for (int i = 0; i < 64; ++i) {
    host[i] = static_cast<float>(i);
  }

  auto copy_device_to_host = [&]() {
    std::vector<float> dev_raw(64, -1.0f);
    EXPECT_OK(handle->CopyRawDeviceToHost(dev_raw.data(), 0, 64 * sizeof(float))
                  .Await());
    return dev_raw;
  };
  auto h2d = [&]() {
    absl::StatusOr<raiden::PjRtCopyFuture> h2d_fut = ws->H2d();
    ASSERT_TRUE(h2d_fut.ok()) << h2d_fut.status().message();
    ASSERT_OK(h2d_fut->Await());
  };

  // Untracked logical data: H2d tiles into a scratchpad and leaves the host
  // buffer logical.
  h2d();
  EXPECT_EQ(host[4], 4.0f);
  EXPECT_EQ(host[16], 16.0f);
  std::vector<float> dev_raw = copy_device_to_host();
  EXPECT_EQ(dev_raw[4], 8.0f);
  EXPECT_EQ(dev_raw[16], 4.0f);

  // A tracked transfer to a leaf receiver tiles the host buffer in place, and
  // H2d copies it without tiling again.
  constexpr uint64_t kLeafUuid = 778;
  tpu_sync::rpc::StartTransferRequest leaf_req;
  leaf_req.set_host_tiling_mode(tpu_sync::rpc::HOST_TILING_MODE_ON_ARRIVAL);
  ws->StoreSkipTiling(kLeafUuid, leaf_req);
  ASSERT_OK(ws->OnLayerDataReceived(/*layer_idx=*/0, kLeafUuid));
  ASSERT_OK(ws->OnDataReceived(kLeafUuid));
  EXPECT_EQ(host[4], 8.0f);
  EXPECT_EQ(host[16], 4.0f);
  h2d();
  dev_raw = copy_device_to_host();
  EXPECT_EQ(dev_raw[4], 8.0f);
  EXPECT_EQ(dev_raw[16], 4.0f);

  // Arming a deferred receive marks the layer's host buffer untiled so that the
  // next H2D tiles the newly received logical data.
  for (int i = 0; i < 64; ++i) {
    host[i] = static_cast<float>(i + 100);
  }
  constexpr uint64_t kDeferredUuid = 780;
  tpu_sync::rpc::StartTransferRequest deferred_req;
  ws->StoreSkipTiling(kDeferredUuid, deferred_req);
  ASSERT_OK(ws->RegisterExpectedLayerChunks(kDeferredUuid, {{0, 1}}));
  ASSERT_OK(ws->OnLayerDataReceived(/*layer_idx=*/0, kDeferredUuid));
  ASSERT_OK(ws->OnDataReceived(kDeferredUuid));
  h2d();
  dev_raw = copy_device_to_host();
  EXPECT_EQ(dev_raw[4], 108.0f);
  EXPECT_EQ(dev_raw[16], 104.0f);

  // D2h writes logical-layout bytes back into the host buffer, so the next
  // H2d tiles again.
  ws->StoreSkipTiling(kLeafUuid, leaf_req);
  ASSERT_OK(ws->OnLayerDataReceived(/*layer_idx=*/0, kLeafUuid));
  ASSERT_OK(ws->OnDataReceived(kLeafUuid));
  absl::StatusOr<raiden::PjRtCopyFuture> d2h_fut = ws->D2h();
  ASSERT_TRUE(d2h_fut.ok()) << d2h_fut.status().message();
  ASSERT_OK(d2h_fut->Await());
  EXPECT_EQ(host[4], 104.0f);
  h2d();
  dev_raw = copy_device_to_host();
  EXPECT_EQ(dev_raw[4], 108.0f);
  EXPECT_EQ(dev_raw[16], 104.0f);
}

// A receiver armed with HOST_TILING_MODE_UNSPECIFIED (the default) or
// HOST_TILING_MODE_DEFERRED keeps its host buffers in logical layout and tiles
// into a scratchpad at H2D.
TEST_F(WeightSynchronizerTest, DeferredReceiverKeepsHostBufferLogical) {
  auto client_status_or = xla::GetXlaPjrtCpuClient(xla::CpuClientOptions());
  ASSERT_TRUE(client_status_or.ok()) << client_status_or.status().message();
  std::unique_ptr<xla::PjRtClient> client = *std::move(client_status_or);
  absl::StatusOr<xla::PjRtMemorySpace*> memory_space =
      client->addressable_devices()[0]->default_memory_space();
  ASSERT_TRUE(memory_space.ok()) << memory_space.status().message();

  for (bool auto_h2d : {false, true}) {
    SCOPED_TRACE(absl::StrCat("auto_h2d=", auto_h2d));
    std::vector<float> placeholder(64, 0.0f);
    absl::StatusOr<std::unique_ptr<xla::PjRtBuffer>> pjrt_buffer =
        client->BufferFromHostBuffer(
            placeholder.data(), xla::PrimitiveType::F32, {8, 8},
            /*byte_strides=*/std::nullopt,
            xla::PjRtClient::HostBufferSemantics::
                kImmutableUntilTransferCompletes,
            /*on_done_with_host_buffer=*/nullptr, *memory_space,
            /*device_layout=*/nullptr);
    ASSERT_TRUE(pjrt_buffer.ok()) << pjrt_buffer.status().message();
    absl::StatusOr<raiden::RaidenBufferHandle> handle =
        raiden::RaidenBufferHandle::Acquire(pjrt_buffer->get());
    ASSERT_TRUE(handle.ok()) << handle.status().message();
    handle->shape = xla::ShapeUtil::MakeShapeWithDenseLayout(
        xla::PrimitiveType::F32, {8, 8}, {1, 0}, {xla::Tile({4, 4})});
    std::vector<std::vector<raiden::RaidenBufferHandle>> buffers = {{*handle}};

    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<WeightSynchronizerBase> ws,
        WeightSynchronizerBase::Create(
            buffers, /*local_port=*/0, /*external_host_ptrs=*/std::nullopt,
            /*unsafe_skip_buffer_lock=*/false, /*parallelism=*/1,
            /*listener_port=*/std::nullopt, /*bind_ip=*/std::nullopt,
            /*layer_names=*/std::vector<std::string>{}, auto_h2d));

    TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> host_buf, ws->GetHostBuffer(0, 0));
    float* host = reinterpret_cast<float*>(host_buf.data());
    for (int i = 0; i < 64; ++i) {
      host[i] = static_cast<float>(i);
    }

    for (tpu_sync::rpc::HostTilingMode mode :
         {tpu_sync::rpc::HOST_TILING_MODE_UNSPECIFIED,
          tpu_sync::rpc::HOST_TILING_MODE_DEFERRED}) {
      constexpr uint64_t kUuid = 779;
      tpu_sync::rpc::StartTransferRequest req;
      req.set_host_tiling_mode(mode);
      ws->StoreSkipTiling(kUuid, req);
      ASSERT_OK(ws->OnLayerDataReceived(/*layer_idx=*/0, kUuid));
      ASSERT_OK(ws->OnDataReceived(kUuid));
      for (int i = 0; i < 64; ++i) {
        EXPECT_EQ(host[i], static_cast<float>(i)) << "Host mismatch at " << i;
      }

      if (!auto_h2d) {
        absl::StatusOr<raiden::PjRtCopyFuture> h2d_fut = ws->H2d(kUuid);
        ASSERT_TRUE(h2d_fut.ok()) << h2d_fut.status().message();
        ASSERT_OK(h2d_fut->Await());
        EXPECT_EQ(host[4], 4.0f);
      }
      std::vector<float> dev_raw(64, -1.0f);
      ASSERT_OK(
          handle->CopyRawDeviceToHost(dev_raw.data(), 0, 64 * sizeof(float))
              .Await());
      EXPECT_EQ(dev_raw[4], 8.0f);
      EXPECT_EQ(dev_raw[16], 4.0f);
    }
  }
}

// A block push whose streams carry shard subsets must not trigger the auto
// H2D (which copies every shard) until every shard of the uuid has landed.
TEST_F(WeightSynchronizerTest, AutoH2dWaitsForEveryShardOfBlockPush) {
  auto client_status_or = xla::GetXlaPjrtCpuClient(xla::CpuClientOptions());
  ASSERT_TRUE(client_status_or.ok()) << client_status_or.status().message();
  std::unique_ptr<xla::PjRtClient> client = *std::move(client_status_or);
  absl::StatusOr<xla::PjRtMemorySpace*> memory_space =
      client->addressable_devices()[0]->default_memory_space();
  ASSERT_TRUE(memory_space.ok()) << memory_space.status().message();

  constexpr int kShards = 2;
  std::vector<float> placeholder(64, 0.0f);
  std::vector<std::unique_ptr<xla::PjRtBuffer>> pjrt_buffers;
  std::vector<raiden::RaidenBufferHandle> shard_handles;
  for (int sh = 0; sh < kShards; ++sh) {
    absl::StatusOr<std::unique_ptr<xla::PjRtBuffer>> pjrt_buffer =
        client->BufferFromHostBuffer(
            placeholder.data(), xla::PrimitiveType::F32, {8, 8},
            /*byte_strides=*/std::nullopt,
            xla::PjRtClient::HostBufferSemantics::
                kImmutableUntilTransferCompletes,
            /*on_done_with_host_buffer=*/nullptr, *memory_space,
            /*device_layout=*/nullptr);
    ASSERT_TRUE(pjrt_buffer.ok()) << pjrt_buffer.status().message();
    absl::StatusOr<raiden::RaidenBufferHandle> handle =
        raiden::RaidenBufferHandle::Acquire(pjrt_buffer->get());
    ASSERT_TRUE(handle.ok()) << handle.status().message();
    handle->shape = xla::ShapeUtil::MakeShapeWithDenseLayout(
        xla::PrimitiveType::F32, {8, 8}, {1, 0}, {xla::Tile({4, 4})});
    pjrt_buffers.push_back(*std::move(pjrt_buffer));
    shard_handles.push_back(*handle);
  }
  std::vector<std::vector<raiden::RaidenBufferHandle>> buffers = {
      shard_handles};

  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> ws,
      WeightSynchronizerBase::Create(
          buffers, /*local_port=*/0, /*external_host_ptrs=*/std::nullopt,
          /*unsafe_skip_buffer_lock=*/false, /*parallelism=*/1,
          /*listener_port=*/std::nullopt, /*bind_ip=*/std::nullopt,
          /*layer_names=*/std::vector<std::string>{}, /*auto_h2d=*/true));
  for (int sh = 0; sh < kShards; ++sh) {
    TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> host_buf,
                         ws->GetHostBuffer(0, sh));
    float* host = reinterpret_cast<float*>(host_buf.data());
    for (int i = 0; i < 64; ++i) {
      host[i] = static_cast<float>(i);
    }
  }

  constexpr uint64_t kUuid = 781;
  auto device_value_at = [&](int sh, int idx) -> float {
    std::vector<float> dev_raw(64, -1.0f);
    absl::Status copied =
        shard_handles[sh]
            .CopyRawDeviceToHost(dev_raw.data(), 0, 64 * sizeof(float))
            .Await();
    EXPECT_OK(copied);
    return dev_raw[idx];
  };

  // Shard 0 alone: H2D is deferred, device still holds the placeholder.
  ASSERT_OK(
      ws->OnBlockShardsReceived(/*block_ids=*/{0}, /*shard_ids=*/{0}, kUuid));
  EXPECT_EQ(device_value_at(0, 4), 0.0f);
  EXPECT_EQ(device_value_at(1, 4), 0.0f);

  // Shard 1 completes the uuid: H2D runs for every shard.
  ASSERT_OK(
      ws->OnBlockShardsReceived(/*block_ids=*/{0}, /*shard_ids=*/{1}, kUuid));
  EXPECT_EQ(device_value_at(0, 4), 8.0f);
  EXPECT_EQ(device_value_at(1, 4), 8.0f);
}

TEST_F(WeightSynchronizerTest, DrainPendingH2dDrainsActivePendingFutures) {
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> ws,
      WeightSynchronizerBase::Create(
          /*num_layers=*/2, /*num_shards=*/1, slice_byte_size_,
          /*local_port=*/0, /*host_blocks_to_allocate=*/1,
          /*parallelism=*/2, /*listener_port=*/0, /*bind_ip=*/std::nullopt,
          /*layer_names=*/std::vector<std::string>{"layer_0", "layer_1"},
          /*auto_h2d=*/true));

  uint64_t uuid = 54321;
  EXPECT_TRUE(ws->OnLayerDataReceived(0, uuid).ok());
  EXPECT_TRUE(ws->OnLayerDataReceived(1, uuid).ok());

  // DrainPendingH2d should drain all scheduled futures and mark uuid completed
  ws->DrainPendingH2d();

  EXPECT_TRUE(ws->WaitForTransferCompletion(uuid).ok());
  ws->ForgetPushProgress(uuid);
}

TEST_F(WeightSynchronizerTest, OnDataReceivedWaitsForAllExpectedLayers) {
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> ws,
      WeightSynchronizerBase::Create(
          /*num_layers=*/3, /*num_shards=*/1, slice_byte_size_,
          /*local_port=*/0, /*host_blocks_to_allocate=*/1,
          /*parallelism=*/2, /*listener_port=*/0, /*bind_ip=*/std::nullopt,
          /*layer_names=*/
          std::vector<std::string>{"layer_0", "layer_1", "layer_2"},
          /*auto_h2d=*/true));

  const uint64_t uuid = 65432;
  // Layer 2 has a zero count and never fires OnLayerDataReceived.
  ASSERT_TRUE(
      ws->RegisterExpectedLayerChunks(uuid, {{0, 1}, {1, 1}, {2, 0}}).ok());
  ASSERT_TRUE(ws->OnLayerDataReceived(0, uuid).ok());

  absl::Notification data_received_done;
  absl::Status data_received_status;
  std::thread receiver([&] {
    data_received_status = ws->OnDataReceived(uuid);
    data_received_done.Notify();
  });

  // Layer 1's callback has not arrived yet, so OnDataReceived must block.
  EXPECT_FALSE(
      data_received_done.WaitForNotificationWithTimeout(absl::Seconds(1)));

  ASSERT_TRUE(ws->OnLayerDataReceived(1, uuid).ok());
  receiver.join();
  EXPECT_TRUE(data_received_done.HasBeenNotified());
  EXPECT_TRUE(data_received_status.ok()) << data_received_status;
  EXPECT_TRUE(ws->WaitForTransferCompletion(uuid).ok());
  ws->ForgetPushProgress(uuid);
}

// The transport acks the sender before running the receive callbacks, so a
// caller may start H2D before OnLayerDataReceived has run. H2d must wait for
// in-place tiling of every layer armed by RegisterExpectedLayerChunks, and
// fail if the receive is dropped before the layer arrives.
TEST_F(WeightSynchronizerTest, H2dWaitsForArmedInPlaceTiling) {
  auto client_status_or = xla::GetXlaPjrtCpuClient(xla::CpuClientOptions());
  ASSERT_TRUE(client_status_or.ok()) << client_status_or.status().message();
  std::unique_ptr<xla::PjRtClient> client = *std::move(client_status_or);
  absl::StatusOr<xla::PjRtMemorySpace*> memory_space =
      client->addressable_devices()[0]->default_memory_space();
  ASSERT_TRUE(memory_space.ok()) << memory_space.status().message();

  std::vector<float> placeholder(64, 0.0f);
  absl::StatusOr<std::unique_ptr<xla::PjRtBuffer>> pjrt_buffer =
      client->BufferFromHostBuffer(
          placeholder.data(), xla::PrimitiveType::F32, {8, 8},
          /*byte_strides=*/std::nullopt,
          xla::PjRtClient::HostBufferSemantics::
              kImmutableUntilTransferCompletes,
          /*on_done_with_host_buffer=*/nullptr, *memory_space,
          /*device_layout=*/nullptr);
  ASSERT_TRUE(pjrt_buffer.ok()) << pjrt_buffer.status().message();
  absl::StatusOr<raiden::RaidenBufferHandle> handle =
      raiden::RaidenBufferHandle::Acquire(pjrt_buffer->get());
  ASSERT_TRUE(handle.ok()) << handle.status().message();
  handle->shape = xla::ShapeUtil::MakeShapeWithDenseLayout(
      xla::PrimitiveType::F32, {8, 8}, {1, 0}, {xla::Tile({4, 4})});
  std::vector<std::vector<raiden::RaidenBufferHandle>> buffers = {{*handle}};

  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> ws,
      WeightSynchronizerBase::Create(
          buffers, /*local_port=*/0, /*external_host_ptrs=*/std::nullopt,
          /*unsafe_skip_buffer_lock=*/false, /*parallelism=*/1,
          /*listener_port=*/std::nullopt, /*bind_ip=*/std::nullopt,
          /*layer_names=*/std::vector<std::string>{}, /*auto_h2d=*/false));

  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> host_buf, ws->GetHostBuffer(0, 0));
  float* host = reinterpret_cast<float*>(host_buf.data());
  for (int i = 0; i < 64; ++i) {
    host[i] = static_cast<float>(i);
  }

  tpu_sync::rpc::StartTransferRequest req;
  req.set_host_tiling_mode(tpu_sync::rpc::HOST_TILING_MODE_ON_ARRIVAL);
  constexpr uint64_t kFirstUuid = 880;
  ws->StoreSkipTiling(kFirstUuid, req);
  ASSERT_OK(ws->RegisterExpectedLayerChunks(kFirstUuid, {{0, 1}}));

  // The data has landed (and been acked) but OnLayerDataReceived has not run
  // yet, so H2d must block.
  absl::Notification h2d_done;
  absl::Status h2d_status;
  std::thread h2d_caller([&] {
    absl::StatusOr<raiden::PjRtCopyFuture> h2d_fut = ws->H2d(kFirstUuid);
    h2d_status = h2d_fut.ok() ? h2d_fut->Await() : h2d_fut.status();
    h2d_done.Notify();
  });
  EXPECT_FALSE(h2d_done.WaitForNotificationWithTimeout(absl::Seconds(1)));

  EXPECT_OK(ws->OnLayerDataReceived(/*layer_idx=*/0, kFirstUuid));
  EXPECT_OK(ws->OnDataReceived(kFirstUuid));
  h2d_caller.join();
  ASSERT_OK(h2d_status);
  // Tiled exactly once.
  std::vector<float> dev_raw(64, -1.0f);
  ASSERT_OK(handle->CopyRawDeviceToHost(dev_raw.data(), 0, 64 * sizeof(float))
                .Await());
  EXPECT_EQ(dev_raw[4], 8.0f);
  EXPECT_EQ(dev_raw[16], 4.0f);

  // Arming the next receive invalidates the previous tiled state; dropping it
  // before the layer arrives fails a pending H2d instead of hanging.
  constexpr uint64_t kSecondUuid = 881;
  ws->StoreSkipTiling(kSecondUuid, req);
  ASSERT_OK(ws->RegisterExpectedLayerChunks(kSecondUuid, {{0, 1}}));
  ws->ForgetPushProgress(kSecondUuid);
  absl::StatusOr<raiden::PjRtCopyFuture> h2d_fut = ws->H2d(kSecondUuid);
  EXPECT_EQ(h2d_fut.status().code(), absl::StatusCode::kCancelled);
  ws->ForgetPushProgress(kFirstUuid);
}

// SHUTDOWN runs DrainPendingH2d() on every receiver. A receiver that was armed
// with an in-place tiling mode but whose data never arrived (sender died,
// partial transfer) must be released by the drain: H2d() fails instead of
// blocking on the layer's readiness signal and WaitForTransferCompletion(uuid)
// returns. Synthetic reproduction; no transport or controller involved.
TEST_F(WeightSynchronizerTest, DrainPendingH2dReleasesArmedLayers) {
  auto client_status_or = xla::GetXlaPjrtCpuClient(xla::CpuClientOptions());
  ASSERT_TRUE(client_status_or.ok()) << client_status_or.status().message();
  std::unique_ptr<xla::PjRtClient> client = *std::move(client_status_or);
  absl::StatusOr<xla::PjRtMemorySpace*> memory_space =
      client->addressable_devices()[0]->default_memory_space();
  ASSERT_TRUE(memory_space.ok()) << memory_space.status().message();

  for (bool auto_h2d : {true, false}) {
    SCOPED_TRACE(absl::StrCat("auto_h2d=", auto_h2d));
    std::vector<float> placeholder(64, 0.0f);
    absl::StatusOr<std::unique_ptr<xla::PjRtBuffer>> pjrt_buffer =
        client->BufferFromHostBuffer(
            placeholder.data(), xla::PrimitiveType::F32, {8, 8},
            /*byte_strides=*/std::nullopt,
            xla::PjRtClient::HostBufferSemantics::
                kImmutableUntilTransferCompletes,
            /*on_done_with_host_buffer=*/nullptr, *memory_space,
            /*device_layout=*/nullptr);
    ASSERT_TRUE(pjrt_buffer.ok()) << pjrt_buffer.status().message();
    absl::StatusOr<raiden::RaidenBufferHandle> handle =
        raiden::RaidenBufferHandle::Acquire(pjrt_buffer->get());
    ASSERT_TRUE(handle.ok()) << handle.status().message();
    handle->shape = xla::ShapeUtil::MakeShapeWithDenseLayout(
        xla::PrimitiveType::F32, {8, 8}, {1, 0}, {xla::Tile({4, 4})});
    std::vector<std::vector<raiden::RaidenBufferHandle>> buffers = {{*handle}};

    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<WeightSynchronizerBase> ws,
        WeightSynchronizerBase::Create(
            buffers, /*local_port=*/0, /*external_host_ptrs=*/std::nullopt,
            /*unsafe_skip_buffer_lock=*/false, /*parallelism=*/1,
            /*listener_port=*/std::nullopt, /*bind_ip=*/std::nullopt,
            /*layer_names=*/std::vector<std::string>{}, auto_h2d));

    // The controller arms the receiver (START_TRANSFER with is_sender=false),
    // but no chunk ever lands, so OnLayerDataReceived/OnDataReceived never run.
    constexpr uint64_t kUuid = 883;
    tpu_sync::rpc::StartTransferRequest req;
    req.set_host_tiling_mode(tpu_sync::rpc::HOST_TILING_MODE_ON_ARRIVAL);
    ws->StoreSkipTiling(kUuid, req);
    ASSERT_OK(ws->RegisterExpectedLayerChunks(kUuid, {{0, 1}}));

    // SHUTDOWN.
    ws->DrainPendingH2d();

    // What the benchmark client does next, each on its own thread so that a
    // hang shows up as a failure instead of wedging the test.
    absl::Notification wait_done;
    absl::Status wait_status;
    std::thread wait_caller([&] {
      wait_status = ws->WaitForTransferCompletion(kUuid);
      wait_done.Notify();
    });
    absl::Notification h2d_done;
    absl::Status h2d_status;
    std::thread h2d_caller([&] {
      absl::StatusOr<raiden::PjRtCopyFuture> h2d_fut = ws->H2d(kUuid);
      h2d_status = h2d_fut.ok() ? h2d_fut->Await() : h2d_fut.status();
      h2d_done.Notify();
    });

    const bool wait_returned =
        wait_done.WaitForNotificationWithTimeout(absl::Seconds(3));
    const bool h2d_returned =
        h2d_done.WaitForNotificationWithTimeout(absl::Seconds(3));
    EXPECT_TRUE(wait_returned)
        << "WaitForTransferCompletion(uuid) is still blocked 3s after "
           "DrainPendingH2d()";
    EXPECT_TRUE(h2d_returned)
        << "H2d() is still blocked on the armed layer 3s after "
           "DrainPendingH2d()";
    if (wait_returned) {
      EXPECT_OK(wait_status);
    }
    if (h2d_returned) {
      EXPECT_EQ(h2d_status.code(), absl::StatusCode::kCancelled) << h2d_status;
    }

    // Unblock whatever the drain left behind so the threads can be joined.
    if (!h2d_returned) {
      ws->ForgetPushProgress(kUuid);  // Cancels the armed signal.
    }
    h2d_caller.join();
    if (!wait_returned) {
      // Pretend the missing layer arrived after all.
      EXPECT_OK(ws->OnLayerDataReceived(/*layer_idx=*/0, kUuid));
      EXPECT_OK(ws->OnDataReceived(kUuid));
    }
    wait_caller.join();
    ws->ForgetPushProgress(kUuid);
  }
}

// A relay receiver gets bytes that the seed already tiled: it must neither
// tile them again on receive nor at H2D.
TEST_F(WeightSynchronizerTest, PreTiledReceiverCopiesHostBufferAsIs) {
  auto client_status_or = xla::GetXlaPjrtCpuClient(xla::CpuClientOptions());
  ASSERT_TRUE(client_status_or.ok()) << client_status_or.status().message();
  std::unique_ptr<xla::PjRtClient> client = *std::move(client_status_or);
  absl::StatusOr<xla::PjRtMemorySpace*> memory_space =
      client->addressable_devices()[0]->default_memory_space();
  ASSERT_TRUE(memory_space.ok()) << memory_space.status().message();

  for (bool auto_h2d : {false, true}) {
    SCOPED_TRACE(absl::StrCat("auto_h2d=", auto_h2d));
    std::vector<float> placeholder(64, 0.0f);
    absl::StatusOr<std::unique_ptr<xla::PjRtBuffer>> pjrt_buffer =
        client->BufferFromHostBuffer(
            placeholder.data(), xla::PrimitiveType::F32, {8, 8},
            /*byte_strides=*/std::nullopt,
            xla::PjRtClient::HostBufferSemantics::
                kImmutableUntilTransferCompletes,
            /*on_done_with_host_buffer=*/nullptr, *memory_space,
            /*device_layout=*/nullptr);
    ASSERT_TRUE(pjrt_buffer.ok()) << pjrt_buffer.status().message();
    absl::StatusOr<raiden::RaidenBufferHandle> handle =
        raiden::RaidenBufferHandle::Acquire(pjrt_buffer->get());
    ASSERT_TRUE(handle.ok()) << handle.status().message();
    handle->shape = xla::ShapeUtil::MakeShapeWithDenseLayout(
        xla::PrimitiveType::F32, {8, 8}, {1, 0}, {xla::Tile({4, 4})});
    std::vector<std::vector<raiden::RaidenBufferHandle>> buffers = {{*handle}};

    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<WeightSynchronizerBase> ws,
        WeightSynchronizerBase::Create(
            buffers, /*local_port=*/0, /*external_host_ptrs=*/std::nullopt,
            /*unsafe_skip_buffer_lock=*/false, /*parallelism=*/1,
            /*listener_port=*/std::nullopt, /*bind_ip=*/std::nullopt,
            /*layer_names=*/std::vector<std::string>{}, auto_h2d));

    // The bytes as relayed: already in device layout.
    TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> host_buf, ws->GetHostBuffer(0, 0));
    float* host = reinterpret_cast<float*>(host_buf.data());
    for (int i = 0; i < 64; ++i) {
      host[i] = static_cast<float>(i);
    }

    constexpr uint64_t kUuid = 882;
    tpu_sync::rpc::StartTransferRequest req;
    req.set_host_tiling_mode(tpu_sync::rpc::HOST_TILING_MODE_PRE_TILED);
    ws->StoreSkipTiling(kUuid, req);
    ASSERT_OK(ws->RegisterExpectedLayerChunks(kUuid, {{0, 1}}));
    ASSERT_OK(ws->OnLayerDataReceived(/*layer_idx=*/0, kUuid));
    ASSERT_OK(ws->OnDataReceived(kUuid));
    for (int i = 0; i < 64; ++i) {
      EXPECT_EQ(host[i], static_cast<float>(i)) << "Host mismatch at " << i;
    }

    if (!auto_h2d) {
      absl::StatusOr<raiden::PjRtCopyFuture> h2d_fut = ws->H2d(kUuid);
      ASSERT_TRUE(h2d_fut.ok()) << h2d_fut.status().message();
      ASSERT_OK(h2d_fut->Await());
    }
    std::vector<float> dev_raw(64, -1.0f);
    ASSERT_OK(handle->CopyRawDeviceToHost(dev_raw.data(), 0, 64 * sizeof(float))
                  .Await());
    for (int i = 0; i < 64; ++i) {
      EXPECT_EQ(dev_raw[i], static_cast<float>(i))
          << "Device mismatch at " << i;
    }
    ws->ForgetPushProgress(kUuid);
  }
}

// A tree broadcast re-arms each receiver with the same uuid before every
// pipeline stage. Re-arming must not discard the readiness of layers that have
// already arrived, or a later H2d would wait for them forever.
TEST_F(WeightSynchronizerTest, ReArmKeepsReceivedLayersReady) {
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> ws,
      WeightSynchronizerBase::Create(
          /*num_layers=*/2, /*num_shards=*/1, slice_byte_size_,
          /*local_port=*/0, /*host_blocks_to_allocate=*/1,
          /*parallelism=*/2, /*listener_port=*/0, /*bind_ip=*/std::nullopt,
          /*layer_names=*/std::vector<std::string>{"layer_0", "layer_1"},
          /*auto_h2d=*/false));

  constexpr uint64_t kUuid = 883;
  tpu_sync::rpc::StartTransferRequest req;
  req.set_host_tiling_mode(tpu_sync::rpc::HOST_TILING_MODE_ON_ARRIVAL);
  ws->StoreSkipTiling(kUuid, req);
  const absl::flat_hash_map<size_t, uint32_t> counts = {{0, 1}, {1, 1}};
  ASSERT_OK(ws->RegisterExpectedLayerChunks(kUuid, counts));
  ASSERT_OK(ws->OnLayerDataReceived(/*layer_idx=*/0, kUuid));
  // Second stage arm.
  ASSERT_OK(ws->RegisterExpectedLayerChunks(kUuid, counts));
  ASSERT_OK(ws->OnLayerDataReceived(/*layer_idx=*/1, kUuid));
  ASSERT_OK(ws->OnDataReceived(kUuid));

  absl::StatusOr<raiden::PjRtCopyFuture> h2d_fut = ws->H2d(kUuid);
  ASSERT_TRUE(h2d_fut.ok()) << h2d_fut.status().message();
  ASSERT_OK(h2d_fut->Await());
  ws->ForgetPushProgress(kUuid);
}

// A seed relays each received shard as is once it has been tiled in place:
// the whole device-size shard, whatever span the schedule entry names, and
// only after the layer's in-place tiling has finished.
TEST_F(WeightSynchronizerTest, PreTiledPushSendsWholeShardAfterTiling) {
  constexpr size_t kSliceBytes = 16384;
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_seed,
                          WeightSynchronizerBase::Create(
                              /*num_layers=*/1, /*num_shards=*/1, kSliceBytes,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_relay,
                          WeightSynchronizerBase::Create(
                              /*num_layers=*/1, /*num_shards=*/1, kSliceBytes,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));
  ASSERT_TRUE(ws_relay->local_port().has_value());
  const std::string relay_peer =
      absl::StrCat("localhost:", *ws_relay->local_port());

  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> seed_buf,
                       ws_seed->GetHostBuffer(0, 0));
  uint8_t* seed_host = seed_buf.data();
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> relay_buf,
                       ws_relay->GetHostBuffer(0, 0));
  uint8_t* relay_host = relay_buf.data();
  std::memset(seed_host, 0xAB, kSliceBytes);
  std::memset(relay_host, 0x00, kSliceBytes);

  constexpr uint64_t kUuid = 884;
  // The seed is still receiving (and tiling) layer 0 from the trainer.
  tpu_sync::rpc::StartTransferRequest recv_req;
  recv_req.set_host_tiling_mode(tpu_sync::rpc::HOST_TILING_MODE_ON_ARRIVAL);
  ws_seed->StoreSkipTiling(kUuid, recv_req);
  ASSERT_OK(ws_seed->RegisterExpectedLayerChunks(kUuid, {{0, 1}}));

  tpu_sync::rpc::StartTransferRequest push_req;
  push_req.set_is_sender(true);
  push_req.set_skip_d2h(true);
  push_req.set_uuid(kUuid);
  push_req.set_host_tiling_mode(tpu_sync::rpc::HOST_TILING_MODE_PRE_TILED);
  auto* entry = (*push_req.mutable_shard_push_schedules())[0].add_entries();
  entry->set_dst_peer(relay_peer);
  entry->set_dst_shard_idx(0);
  // A logical span shorter than the shard.
  entry->set_src_offset_bytes(64);
  entry->set_dst_offset_bytes(64);
  entry->set_size_bytes(128);
  entry->set_count(1);
  entry->set_layer_idx(0);

  ASSERT_OK(ws_relay->RegisterExpectedChunks(kUuid, 1));
  absl::Notification push_done;
  absl::Status push_status;
  std::thread pusher([&] {
    push_status = ws_seed->PushWeightsResharded(push_req);
    push_done.Notify();
  });
  EXPECT_FALSE(push_done.WaitForNotificationWithTimeout(absl::Seconds(1)));

  ASSERT_OK(ws_seed->OnLayerDataReceived(/*layer_idx=*/0, kUuid));
  pusher.join();
  ASSERT_OK(push_status);
  ASSERT_OK(ws_relay->WaitForTransferCompletion(kUuid));
  for (size_t i = 0; i < kSliceBytes; ++i) {
    ASSERT_EQ(relay_host[i], 0xAB) << "Mismatch at byte " << i;
  }
  ws_seed->ForgetPushProgress(kUuid);
  ws_relay->ForgetPushProgress(kUuid);
}

TEST_F(WeightSynchronizerTest, GetHostBufferNonContiguousGlobalShards) {
  const size_t num_layers = 2;
  const size_t num_shards = 4;
  const size_t slice_size = 1024;
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_size,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));

  // Assign distinct per-slot byte sizes so wrong-slot or wrong-layer
  // resolution fails on `.size()` as well as `.data()`.
  std::vector<const uint8_t*> slot_ptrs;
  std::vector<size_t> slot_sizes;
  for (size_t l = 0; l < num_layers; ++l) {
    for (size_t s = 0; s < num_shards; ++s) {
      TF_ASSERT_OK_AND_ASSIGN(
          absl::Span<const uint8_t> slot_buf,
          std::as_const(*ws).GetHostBufferWithLocalIndex(l, s).Await());
      slot_ptrs.push_back(slot_buf.data());
      slot_sizes.push_back((l * num_shards + s + 1) * 128);
    }
  }
  ws->SetExternalHostPointers(slot_ptrs, slot_sizes);

  // Configure non-contiguous global shards, e.g., NUMA node 0 managing shards
  // {0, 2, 4, 6}
  ws->SetGlobalShardIndices({0, 2, 4, 6});

  // Check that GetHostBuffer correctly maps global shard indices to internal
  // slots 0, 1, 2, 3
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> shard0_buf, ws->GetHostBuffer(0, 0));
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> shard2_buf, ws->GetHostBuffer(0, 2));
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> shard4_buf, ws->GetHostBuffer(0, 4));
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> shard6_buf, ws->GetHostBuffer(0, 6));
  uint8_t* ptr_shard0 = shard0_buf.data();
  uint8_t* ptr_shard2 = shard2_buf.data();
  uint8_t* ptr_shard4 = shard4_buf.data();
  uint8_t* ptr_shard6 = shard6_buf.data();

  const WeightSynchronizerBase* const_ws = ws.get();
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> local0,
                       const_ws->GetHostBufferWithLocalIndex(0, 0).Await());
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> local1,
                       const_ws->GetHostBufferWithLocalIndex(0, 1).Await());
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> local2,
                       const_ws->GetHostBufferWithLocalIndex(0, 2).Await());
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> local3,
                       const_ws->GetHostBufferWithLocalIndex(0, 3).Await());
  EXPECT_EQ(ptr_shard0, local0.data());
  EXPECT_EQ(ptr_shard2, local1.data());
  EXPECT_EQ(ptr_shard4, local2.data());
  EXPECT_EQ(ptr_shard6, local3.data());

  // Ensure all 4 resolved pointers are distinct
  EXPECT_NE(ptr_shard0, ptr_shard2);
  EXPECT_NE(ptr_shard0, ptr_shard4);
  EXPECT_NE(ptr_shard0, ptr_shard6);
  EXPECT_NE(ptr_shard2, ptr_shard4);
  EXPECT_NE(ptr_shard2, ptr_shard6);
  EXPECT_NE(ptr_shard4, ptr_shard6);

  // Check distinct per-slot sizes
  EXPECT_EQ(shard0_buf.size(), 128);
  EXPECT_EQ(shard2_buf.size(), 256);
  EXPECT_EQ(shard4_buf.size(), 384);
  EXPECT_EQ(shard6_buf.size(), 512);

  // Const overloads
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> const_shard0_buf,
                       const_ws->GetHostBuffer(0, 0));
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> const_shard2_buf,
                       const_ws->GetHostBuffer(0, 2));
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> const_shard4_buf,
                       const_ws->GetHostBuffer(0, 4));
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> const_shard6_buf,
                       const_ws->GetHostBuffer(0, 6));
  EXPECT_EQ(const_shard0_buf.data(), local0.data());
  EXPECT_EQ(const_shard2_buf.data(), local1.data());
  EXPECT_EQ(const_shard4_buf.data(), local2.data());
  EXPECT_EQ(const_shard6_buf.data(), local3.data());
  EXPECT_EQ(const_shard0_buf.size(), 128);
  EXPECT_EQ(const_shard2_buf.size(), 256);
  EXPECT_EQ(const_shard4_buf.size(), 384);
  EXPECT_EQ(const_shard6_buf.size(), 512);

  // Verify memory writes do not collide
  std::memset(ptr_shard0, 0x11, shard0_buf.size());
  std::memset(ptr_shard2, 0x22, shard2_buf.size());
  std::memset(ptr_shard4, 0x33, shard4_buf.size());
  std::memset(ptr_shard6, 0x44, shard6_buf.size());

  EXPECT_EQ(local0[0], 0x11);
  EXPECT_EQ(local1[0], 0x22);
  EXPECT_EQ(local2[0], 0x33);
  EXPECT_EQ(local3[0], 0x44);
}

TEST_F(WeightSynchronizerTest, GetHostBufferLocalAndGlobalIndices) {
  const size_t num_layers = 2;
  const size_t num_shards = 4;
  const size_t slice_size = 1024;
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_size,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));

  // Assign distinct per-slot byte sizes so wrong-slot or wrong-layer
  // resolution fails on `.size()` as well as `.data()`.
  std::vector<const uint8_t*> slot_ptrs;
  std::vector<size_t> slot_sizes;
  for (size_t l = 0; l < num_layers; ++l) {
    for (size_t s = 0; s < num_shards; ++s) {
      TF_ASSERT_OK_AND_ASSIGN(
          absl::Span<const uint8_t> slot_buf,
          std::as_const(*ws).GetHostBufferWithLocalIndex(l, s).Await());
      slot_ptrs.push_back(slot_buf.data());
      slot_sizes.push_back((l * num_shards + s + 1) * 128);
    }
  }
  ws->SetExternalHostPointers(slot_ptrs, slot_sizes);

  // Configure non-contiguous global shards, e.g., Host 1 managing global shards
  // {2, 3, 6, 7} with local slots {0, 1, 2, 3}.
  ws->SetGlobalShardIndices({2, 3, 6, 7});
  ws->SetLocalShardIndices({0, 1, 2, 3});

  // Local slot indices should map directly to internal slots 0, 1, 2, 3
  // without being falsely remapped by global shard indices {2, 3, 6, 7}.
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> slot0_buf, ws->GetHostBuffer(0, 0));
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> slot1_buf, ws->GetHostBuffer(0, 1));
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> slot2_buf, ws->GetHostBuffer(0, 2));
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> slot3_buf, ws->GetHostBuffer(0, 3));
  const WeightSynchronizerBase* const_ws = ws.get();
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> raw0,
                       const_ws->GetHostBufferWithLocalIndex(0, 0).Await());
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> raw1,
                       const_ws->GetHostBufferWithLocalIndex(0, 1).Await());
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> raw2,
                       const_ws->GetHostBufferWithLocalIndex(0, 2).Await());
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> raw3,
                       const_ws->GetHostBufferWithLocalIndex(0, 3).Await());
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> raw1_2,
                       const_ws->GetHostBufferWithLocalIndex(1, 2).Await());
  EXPECT_EQ(slot0_buf.data(), raw0.data());
  EXPECT_EQ(slot1_buf.data(), raw1.data());
  EXPECT_EQ(slot2_buf.data(), raw2.data());
  EXPECT_EQ(slot3_buf.data(), raw3.data());
  EXPECT_EQ(slot0_buf.size(), 128);
  EXPECT_EQ(slot1_buf.size(), 256);
  EXPECT_EQ(slot2_buf.size(), 384);
  EXPECT_EQ(slot3_buf.size(), 512);

  // Global shard indices not matching local slots (e.g. 6 and 7) should still
  // map to their corresponding internal slots (slots 2 and 3).
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> global6_buf,
                       ws->GetHostBuffer(0, 6));
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> global7_buf,
                       ws->GetHostBuffer(0, 7));
  EXPECT_EQ(global6_buf.data(), raw2.data());
  EXPECT_EQ(global7_buf.data(), raw3.data());
  EXPECT_EQ(global6_buf.size(), 384);
  EXPECT_EQ(global7_buf.size(), 512);

  // Const overloads
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> const_slot2_buf,
                       const_ws->GetHostBuffer(0, 2));
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> const_slot3_buf,
                       const_ws->GetHostBuffer(0, 3));
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> const_global6_buf,
                       const_ws->GetHostBuffer(1, 6));
  EXPECT_EQ(const_slot2_buf.data(), raw2.data());
  EXPECT_EQ(const_slot3_buf.data(), raw3.data());
  EXPECT_EQ(const_global6_buf.data(), raw1_2.data());
  EXPECT_EQ(const_slot2_buf.size(), 384);
  EXPECT_EQ(const_slot3_buf.size(), 512);
  EXPECT_EQ(const_global6_buf.size(), 896);
}

TEST_F(WeightSynchronizerTest, GetHostBufferMapsGlobalShardIndices) {
  const size_t num_layers = 2;
  const size_t num_shards = 4;
  const size_t slice_size = 1024;
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws,
                       WeightSynchronizerBase::Create(
                           num_layers, num_shards, slice_size,
                           /*local_port=*/0, /*host_blocks_to_allocate=*/1));
  std::vector<const uint8_t*> slot_ptrs;
  std::vector<size_t> slot_sizes;
  for (size_t l = 0; l < num_layers; ++l) {
    for (size_t s = 0; s < num_shards; ++s) {
      TF_ASSERT_OK_AND_ASSIGN(
          absl::Span<const uint8_t> slot_buf,
          std::as_const(*ws).GetHostBufferWithLocalIndex(l, s).Await());
      slot_ptrs.push_back(slot_buf.data());
      slot_sizes.push_back((l * num_shards + s + 1) * 128);
    }
  }
  ws->SetExternalHostPointers(slot_ptrs, slot_sizes);
  ws->SetGlobalShardIndices({0, 2, 4, 6});
  const WeightSynchronizerBase& const_ws = *ws;

  // Global shard 6 is local slot 3 (modulo 4 would give slot 2).
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> buffer, ws->GetHostBuffer(1, 6));
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> local_slot3,
                       const_ws.GetHostBufferWithLocalIndex(1, 3).Await());
  EXPECT_EQ(buffer.data(), local_slot3.data());
  EXPECT_EQ(buffer.size(), 1024);
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> const_buffer,
                       const_ws.GetHostBuffer(1, 2));
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> local_slot1,
                       const_ws.GetHostBufferWithLocalIndex(1, 1).Await());
  EXPECT_EQ(const_buffer.data(), local_slot1.data());
  EXPECT_EQ(const_buffer.size(), 768);
}

TEST_F(WeightSynchronizerTest, GetHostBufferMapsLocalShardIndices) {
  const size_t num_layers = 1;
  const size_t num_shards = 4;
  const size_t slice_size = 1024;
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws,
                       WeightSynchronizerBase::Create(
                           num_layers, num_shards, slice_size,
                           /*local_port=*/0, /*host_blocks_to_allocate=*/1));
  const WeightSynchronizerBase& const_ws = *ws;
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> local0,
                       const_ws.GetHostBufferWithLocalIndex(0, 0).Await());
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> local1,
                       const_ws.GetHostBufferWithLocalIndex(0, 1).Await());
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> local2,
                       const_ws.GetHostBufferWithLocalIndex(0, 2).Await());
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> local3,
                       const_ws.GetHostBufferWithLocalIndex(0, 3).Await());
  ws->SetExternalHostPointers(
      {local0.data(), local1.data(), local2.data(), local3.data()},
      {128, 256, 384, 512});
  ws->SetLocalShardIndices({3, 2, 1, 0});

  // Shard 3 is listed at local slot 0 (modulo 4 would give slot 3).
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> buffer, ws->GetHostBuffer(0, 3));
  EXPECT_EQ(buffer.data(), local0.data());
  EXPECT_EQ(buffer.size(), 128);
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> const_buffer,
                       const_ws.GetHostBuffer(0, 0));
  EXPECT_EQ(const_buffer.data(), local3.data());
  EXPECT_EQ(const_buffer.size(), 512);

  // GetHostBufferWithLocalIndex ignores
  // SetLocalShardIndices/SetGlobalShardIndices.
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> direct0,
                       const_ws.GetHostBufferWithLocalIndex(0, 0).Await());
  EXPECT_EQ(direct0.data(), local0.data());
  EXPECT_EQ(direct0.size(), 128);
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> direct3,
                       ws->GetHostBufferWithLocalIndex(0, 3).Await());
  EXPECT_EQ(direct3.data(), local3.data());
  EXPECT_EQ(direct3.size(), 512);
}

TEST_F(WeightSynchronizerTest, GetHostBufferLayerOutOfRange) {
  const size_t num_layers = 2;
  const size_t num_shards = 4;
  const size_t slice_size = 1024;
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws,
                       WeightSynchronizerBase::Create(
                           num_layers, num_shards, slice_size,
                           /*local_port=*/0, /*host_blocks_to_allocate=*/1));
  ws->SetGlobalShardIndices({0, 2, 4, 6});

  ABSL_EXPECT_OK(ws->GetHostBuffer(1, 6));
  EXPECT_THAT(ws->GetHostBuffer(2, 6),
              ::absl_testing::StatusIs(
                  absl::StatusCode::kOutOfRange,
                  ::testing::HasSubstr("layer_idx 2 out of range")));
}

TEST_F(WeightSynchronizerTest, GetHostBufferMissingBufferIsFailedPrecondition) {
  const size_t num_layers = 1;
  const size_t num_shards = 2;
  const size_t slice_size = 1024;
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws,
                       WeightSynchronizerBase::Create(
                           num_layers, num_shards, slice_size,
                           /*local_port=*/0, /*host_blocks_to_allocate=*/1));
  ws->SetGlobalShardIndices({4, 6});
  const WeightSynchronizerBase& const_ws = *ws;
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> local1,
                       const_ws.GetHostBufferWithLocalIndex(0, 1).Await());
  // Local slot 0 (global shard 4) loses its host buffer; slot 1 keeps its own.
  ws->SetExternalHostPointers({nullptr, local1.data()},
                              {slice_size, slice_size});

  ABSL_EXPECT_OK(ws->GetHostBuffer(0, 6));
  EXPECT_THAT(ws->GetHostBuffer(0, 4),
              ::absl_testing::StatusIs(
                  absl::StatusCode::kFailedPrecondition,
                  ::testing::HasSubstr("layer 0 shard 4 has no host buffer")));
  EXPECT_THAT(const_ws.GetHostBuffer(0, 4),
              ::absl_testing::StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(ws->GetHostBufferWithLocalIndex(0, 0).Await(),
              ::absl_testing::StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(const_ws.GetHostBufferWithLocalIndex(0, 0).Await(),
              ::absl_testing::StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(const_ws.GetHostBufferWithLocalIndex(0, 2).Await(),
              ::absl_testing::StatusIs(absl::StatusCode::kOutOfRange));
}

TEST_F(WeightSynchronizerTest,
       GetHostBufferGlobalShardIndexOutOfBoundsLocalSlot) {
  const size_t num_layers = 1;
  const size_t num_shards = 4;
  const size_t slice_size = 1024;
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws,
                       WeightSynchronizerBase::Create(
                           num_layers, num_shards, slice_size,
                           /*local_port=*/0, /*host_blocks_to_allocate=*/1));
  ws->SetGlobalShardIndices({0, 1, 2, 3, 4, 5, 6, 7});
  const WeightSynchronizerBase& const_ws = *ws;

  ABSL_EXPECT_OK(ws->GetHostBuffer(0, 3));
  EXPECT_THAT(ws->GetHostBuffer(0, 7),
              ::absl_testing::StatusIs(
                  absl::StatusCode::kOutOfRange,
                  ::testing::AllOf(::testing::HasSubstr("local slot 7"),
                                   ::testing::HasSubstr("4 local shards"))));
  EXPECT_THAT(const_ws.GetHostBuffer(0, 7),
              ::absl_testing::StatusIs(
                  absl::StatusCode::kOutOfRange,
                  ::testing::AllOf(::testing::HasSubstr("local slot 7"),
                                   ::testing::HasSubstr("4 local shards"))));
}

TEST_F(WeightSynchronizerTest,
       GetHostBufferLocalShardIndexOutOfBoundsLocalSlot) {
  const size_t num_layers = 1;
  const size_t num_shards = 4;
  const size_t slice_size = 1024;
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws,
                       WeightSynchronizerBase::Create(
                           num_layers, num_shards, slice_size,
                           /*local_port=*/0, /*host_blocks_to_allocate=*/1));
  ws->SetLocalShardIndices({0, 1, 2, 3, 4, 5, 6, 7});
  const WeightSynchronizerBase& const_ws = *ws;

  ABSL_EXPECT_OK(ws->GetHostBuffer(0, 3));
  EXPECT_THAT(ws->GetHostBuffer(0, 7),
              ::absl_testing::StatusIs(
                  absl::StatusCode::kOutOfRange,
                  ::testing::AllOf(::testing::HasSubstr("local slot 7"),
                                   ::testing::HasSubstr("4 local shards"))));
  EXPECT_THAT(const_ws.GetHostBuffer(0, 7),
              ::absl_testing::StatusIs(
                  absl::StatusCode::kOutOfRange,
                  ::testing::AllOf(::testing::HasSubstr("local slot 7"),
                                   ::testing::HasSubstr("4 local shards"))));
}

TEST_F(WeightSynchronizerTest,
       GetHostBufferEmptyLocalIndicesIdentityAndUnownedFailClosed) {
  const size_t num_layers = 1;
  const size_t num_shards = 2;
  const size_t slice_size = 1024;
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws,
                       WeightSynchronizerBase::Create(
                           num_layers, num_shards, slice_size,
                           /*local_port=*/0, /*host_blocks_to_allocate=*/1));
  const WeightSynchronizerBase& const_ws = *ws;
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> buf0,
                       const_ws.GetHostBufferWithLocalIndex(0, 0).Await());
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> buf1,
                       const_ws.GetHostBufferWithLocalIndex(0, 1).Await());
  const uint8_t* ptr0 = buf0.data();
  const uint8_t* ptr1 = buf1.data();
  ws->SetExternalHostPointers({ptr0, ptr1}, {128, 256});
  ws->SetGlobalShardIndices({4, 6});

  // Empty local_shard_indices_ preserves identity [0, 2) alongside {4, 6}.
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> local0, ws->GetHostBuffer(0, 0));
  EXPECT_EQ(local0.data(), ptr0);
  EXPECT_EQ(local0.size(), 128);
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> local1, ws->GetHostBuffer(0, 1));
  EXPECT_EQ(local1.data(), ptr1);
  EXPECT_EQ(local1.size(), 256);
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> global4, ws->GetHostBuffer(0, 4));
  EXPECT_EQ(global4.data(), ptr0);
  EXPECT_EQ(global4.size(), 128);
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> global6,
                       const_ws.GetHostBuffer(0, 6));
  EXPECT_EQ(global6.data(), ptr1);
  EXPECT_EQ(global6.size(), 256);

  // Unowned shards outside [0, 2) and {4, 6} fail closed instead of wrapping.
  for (size_t unowned : {size_t{2}, size_t{5}, size_t{1} << 32, SIZE_MAX}) {
    EXPECT_THAT(ws->GetHostBuffer(0, unowned),
                ::absl_testing::StatusIs(absl::StatusCode::kOutOfRange,
                                         ::testing::HasSubstr("not mapped")));
  }
}

TEST_F(WeightSynchronizerTest,
       GetHostBufferExplicitLocalIndicesFailClosedOnUnowned) {
  const size_t num_layers = 1;
  const size_t num_shards = 2;
  const size_t slice_size = 1024;
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws,
                       WeightSynchronizerBase::Create(
                           num_layers, num_shards, slice_size,
                           /*local_port=*/0, /*host_blocks_to_allocate=*/1));
  TF_ASSERT_OK_AND_ASSIGN(
      absl::Span<const uint8_t> buf0,
      std::as_const(*ws).GetHostBufferWithLocalIndex(0, 0).Await());
  TF_ASSERT_OK_AND_ASSIGN(
      absl::Span<const uint8_t> buf1,
      std::as_const(*ws).GetHostBufferWithLocalIndex(0, 1).Await());
  const uint8_t* ptr0 = buf0.data();
  const uint8_t* ptr1 = buf1.data();
  ws->SetExternalHostPointers({ptr0, ptr1}, {128, 256});
  ws->SetLocalShardIndices({2, 3});

  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> local2, ws->GetHostBuffer(0, 2));
  EXPECT_EQ(local2.data(), ptr0);
  EXPECT_EQ(local2.size(), 128);
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> local3, ws->GetHostBuffer(0, 3));
  EXPECT_EQ(local3.data(), ptr1);
  EXPECT_EQ(local3.size(), 256);

  for (size_t unowned : {size_t{0}, size_t{1}, size_t{5}}) {
    EXPECT_THAT(ws->GetHostBuffer(0, unowned),
                ::absl_testing::StatusIs(absl::StatusCode::kOutOfRange,
                                         ::testing::HasSubstr("not mapped")));
  }

  ws->SetGlobalShardIndices({4, 6});
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> global4, ws->GetHostBuffer(0, 4));
  EXPECT_EQ(global4.data(), ptr0);
  EXPECT_EQ(global4.size(), 128);
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> global6, ws->GetHostBuffer(0, 6));
  EXPECT_EQ(global6.data(), ptr1);
  EXPECT_EQ(global6.size(), 256);
  for (size_t unowned : {size_t{0}, size_t{1}, size_t{5}}) {
    EXPECT_THAT(ws->GetHostBuffer(0, unowned),
                ::absl_testing::StatusIs(absl::StatusCode::kOutOfRange,
                                         ::testing::HasSubstr("not mapped")));
  }
}

TEST_F(WeightSynchronizerTest,
       GetHostBufferRejectsNegativeAndTruncatedShardIndices) {
  const size_t num_layers = 1;
  const size_t num_shards = 2;
  const size_t slice_size = 1024;
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws,
                       WeightSynchronizerBase::Create(
                           num_layers, num_shards, slice_size,
                           /*local_port=*/0, /*host_blocks_to_allocate=*/1));
  TF_ASSERT_OK_AND_ASSIGN(
      absl::Span<const uint8_t> buf0,
      std::as_const(*ws).GetHostBufferWithLocalIndex(0, 0).Await());
  TF_ASSERT_OK_AND_ASSIGN(
      absl::Span<const uint8_t> buf1,
      std::as_const(*ws).GetHostBufferWithLocalIndex(0, 1).Await());
  const uint8_t* ptr0 = buf0.data();
  const uint8_t* ptr1 = buf1.data();
  ws->SetExternalHostPointers({ptr0, ptr1}, {128, 256});

  ws->SetLocalShardIndices({0, -1});
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> local0, ws->GetHostBuffer(0, 0));
  EXPECT_EQ(local0.data(), ptr0);
  EXPECT_EQ(local0.size(), 128);
  EXPECT_THAT(ws->GetHostBuffer(0, size_t{1} << 32),
              ::absl_testing::StatusIs(absl::StatusCode::kOutOfRange,
                                       ::testing::HasSubstr("not mapped")));
  EXPECT_THAT(ws->GetHostBuffer(0, SIZE_MAX),
              ::absl_testing::StatusIs(absl::StatusCode::kOutOfRange,
                                       ::testing::HasSubstr("not mapped")));

  ws->SetLocalShardIndices({});
  ws->SetGlobalShardIndices({0, -1});
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> global0, ws->GetHostBuffer(0, 0));
  EXPECT_EQ(global0.data(), ptr0);
  EXPECT_EQ(global0.size(), 128);
  EXPECT_THAT(ws->GetHostBuffer(0, size_t{1} << 32),
              ::absl_testing::StatusIs(absl::StatusCode::kOutOfRange,
                                       ::testing::HasSubstr("not mapped")));
  EXPECT_THAT(ws->GetHostBuffer(0, SIZE_MAX),
              ::absl_testing::StatusIs(absl::StatusCode::kOutOfRange,
                                       ::testing::HasSubstr("not mapped")));
}

TEST_F(WeightSynchronizerTest,
       PushWeightsReshardedGlobalShardIndicesPrioritized) {
  const size_t num_layers = 1;
  const size_t num_shards = 4;
  const size_t slice_byte_size = 256;

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_source,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_byte_size,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_dest,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_byte_size,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));

  ASSERT_TRUE(ws_source->local_port().has_value());
  ASSERT_TRUE(ws_dest->local_port().has_value());
  std::string dest_peer = "localhost:" + std::to_string(*ws_dest->local_port());

  // Global shards {2, 3, 6, 7} map to local slots {0, 1, 2, 3}.
  // Schedules are keyed by global shard indices.
  const std::vector<int64_t> global_shards = {2, 3, 6, 7};
  ws_source->SetGlobalShardIndices(global_shards);
  ws_source->SetLocalShardIndices({0, 1, 2, 3});
  ws_dest->SetGlobalShardIndices(global_shards);
  ws_dest->SetLocalShardIndices({0, 1, 2, 3});

  const uint8_t fill_bytes[4] = {0x11, 0x22, 0x33, 0x44};
  for (size_t s = 0; s < num_shards; ++s) {
    TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> src_buf,
                         ws_source->GetHostBuffer(0, s));
    uint8_t* src_ptr = src_buf.data();
    TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> dst_buf,
                         ws_dest->GetHostBuffer(0, s));
    uint8_t* dst_ptr = dst_buf.data();
    std::memset(src_ptr, fill_bytes[s], slice_byte_size);
    std::memset(dst_ptr, 0x00, slice_byte_size);
  }

  tpu_sync::rpc::StartTransferRequest request;
  request.set_skip_d2h(true);
  request.set_uuid(54321);

  auto* schedules = request.mutable_shard_push_schedules();
  for (size_t s = 0; s < num_shards; ++s) {
    auto* entry = (*schedules)[global_shards[s]].add_entries();
    entry->set_dst_peer(dest_peer);
    entry->set_dst_shard_idx(s);
    entry->set_src_offset_bytes(0);
    entry->set_dst_offset_bytes(0);
    entry->set_size_bytes(slice_byte_size);
    entry->set_count(1);
    entry->set_layer_idx(0);
  }

  ASSERT_OK(ws_dest->RegisterExpectedChunks(request.uuid(), num_shards));
  absl::Status status = ws_source->PushWeightsResharded(request);
  EXPECT_TRUE(status.ok()) << status.message();
  ASSERT_OK(ws_dest->WaitForTransferCompletion(request.uuid()));

  for (size_t s = 0; s < num_shards; ++s) {
    TF_ASSERT_OK_AND_ASSIGN(
        absl::Span<const uint8_t> dst_buf,
        std::as_const(*ws_dest).GetHostBufferWithLocalIndex(0, s).Await());
    ASSERT_EQ(dst_buf.size(), slice_byte_size);
    for (size_t b = 0; b < slice_byte_size; ++b) {
      EXPECT_EQ(dst_buf[b], fill_bytes[s])
          << "Mismatch at slot " << s << " byte " << b;
    }
  }
}

TEST_F(WeightSynchronizerTest, PushWeightsReshardedLocalShardIndicesFallback) {
  const size_t num_layers = 1;
  const size_t num_shards = 4;
  const size_t slice_byte_size = 256;

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_source,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_byte_size,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_dest,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_byte_size,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));

  ASSERT_TRUE(ws_source->local_port().has_value());
  ASSERT_TRUE(ws_dest->local_port().has_value());
  std::string dest_peer = "localhost:" + std::to_string(*ws_dest->local_port());

  // Global shard indices are unassigned (-1), so schedules match local_shard.
  ws_source->SetGlobalShardIndices({-1, -1, -1, -1});
  ws_source->SetLocalShardIndices({0, 1, 2, 3});
  ws_dest->SetGlobalShardIndices({-1, -1, -1, -1});
  ws_dest->SetLocalShardIndices({0, 1, 2, 3});

  const uint8_t fill_bytes[4] = {0x11, 0x22, 0x33, 0x44};
  for (size_t s = 0; s < num_shards; ++s) {
    TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> src_buf,
                         ws_source->GetHostBuffer(0, s));
    uint8_t* src_ptr = src_buf.data();
    TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> dst_buf,
                         ws_dest->GetHostBuffer(0, s));
    uint8_t* dst_ptr = dst_buf.data();
    std::memset(src_ptr, fill_bytes[s], slice_byte_size);
    std::memset(dst_ptr, 0x00, slice_byte_size);
  }

  tpu_sync::rpc::StartTransferRequest request;
  request.set_skip_d2h(true);
  request.set_uuid(54322);

  auto* schedules = request.mutable_shard_push_schedules();
  for (size_t s = 0; s < num_shards; ++s) {
    auto* entry = (*schedules)[s].add_entries();
    entry->set_dst_peer(dest_peer);
    entry->set_dst_shard_idx(s);
    entry->set_src_offset_bytes(0);
    entry->set_dst_offset_bytes(0);
    entry->set_size_bytes(slice_byte_size);
    entry->set_count(1);
    entry->set_layer_idx(0);
  }

  ASSERT_OK(ws_dest->RegisterExpectedChunks(request.uuid(), num_shards));
  absl::Status status = ws_source->PushWeightsResharded(request);
  EXPECT_TRUE(status.ok()) << status.message();
  ASSERT_OK(ws_dest->WaitForTransferCompletion(request.uuid()));

  for (size_t s = 0; s < num_shards; ++s) {
    TF_ASSERT_OK_AND_ASSIGN(
        absl::Span<const uint8_t> dst_buf,
        std::as_const(*ws_dest).GetHostBufferWithLocalIndex(0, s).Await());
    ASSERT_EQ(dst_buf.size(), slice_byte_size);
    for (size_t b = 0; b < slice_byte_size; ++b) {
      EXPECT_EQ(dst_buf[b], fill_bytes[s])
          << "Mismatch at slot " << s << " byte " << b;
    }
  }
}

TEST_F(WeightSynchronizerTest,
       PushWeightsReshardedLocalKeysWithoutExplicitLocalShardIndices) {
  // One shard per process with a non-zero global index and no explicit local
  // indices (empty local_shard_indices_ == identity). A schedule keyed by the
  // local index 0 must still be resolved rather than looked up by global key.
  const size_t num_layers = 1;
  const size_t num_shards = 1;
  const size_t slice_byte_size = 256;

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_source,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_byte_size,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_dest,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_byte_size,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));

  ASSERT_TRUE(ws_source->local_port().has_value());
  ASSERT_TRUE(ws_dest->local_port().has_value());
  std::string dest_peer = "localhost:" + std::to_string(*ws_dest->local_port());

  ws_source->SetGlobalShardIndices({3});
  ws_dest->SetGlobalShardIndices({3});

  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> src_buf,
                       ws_source->GetHostBuffer(0, 0));
  uint8_t* src_ptr = src_buf.data();
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> dst_buf,
                       ws_dest->GetHostBuffer(0, 0));
  uint8_t* dst_ptr = dst_buf.data();
  std::memset(src_ptr, 0x5A, slice_byte_size);
  std::memset(dst_ptr, 0x00, slice_byte_size);

  tpu_sync::rpc::StartTransferRequest request;
  request.set_skip_d2h(true);
  request.set_uuid(54324);
  auto* entry = (*request.mutable_shard_push_schedules())[0].add_entries();
  entry->set_dst_peer(dest_peer);
  entry->set_dst_shard_idx(0);
  entry->set_src_offset_bytes(0);
  entry->set_dst_offset_bytes(0);
  entry->set_size_bytes(slice_byte_size);
  entry->set_count(1);
  entry->set_layer_idx(0);

  ASSERT_OK(ws_dest->RegisterExpectedChunks(request.uuid(), 1));
  ASSERT_OK(ws_source->PushWeightsResharded(request));
  ASSERT_OK(ws_dest->WaitForTransferCompletion(request.uuid()));

  TF_ASSERT_OK_AND_ASSIGN(
      absl::Span<const uint8_t> out,
      std::as_const(*ws_dest).GetHostBufferWithLocalIndex(0, 0).Await());
  ASSERT_EQ(out.size(), slice_byte_size);
  for (size_t b = 0; b < slice_byte_size; ++b) {
    EXPECT_EQ(out[b], 0x5A) << "Mismatch at byte " << b;
  }
}

TEST_F(WeightSynchronizerTest,
       PushWeightsReshardedLocalShardIndicesNotShadowedByGlobalIndices) {
  const size_t num_layers = 1;
  const size_t num_shards = 4;
  const size_t slice_byte_size = 256;

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_source,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_byte_size,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_dest,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_byte_size,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));

  ASSERT_TRUE(ws_source->local_port().has_value());
  ASSERT_TRUE(ws_dest->local_port().has_value());
  std::string dest_peer = "localhost:" + std::to_string(*ws_dest->local_port());

  // Host 1 of a 2x4 mesh with 2x2 host subgrid: global_shards = {2, 3, 6, 7}
  // and local_shards = {0, 1, 2, 3}. Notice that global shards 2 and 3 overlap
  // with local shard indices 2 and 3.
  // When RaidenController sends a StartTransferRequest keyed by local_shard
  // {0, 1, 2, 3}, slot 0 (global 2) must execute schedule[0] and NOT
  // schedule[2].
  ws_source->SetGlobalShardIndices({2, 3, 6, 7});
  ws_source->SetLocalShardIndices({0, 1, 2, 3});
  ws_dest->SetGlobalShardIndices({0, 1, 2, 3});
  ws_dest->SetLocalShardIndices({0, 1, 2, 3});

  const uint8_t fill_bytes[4] = {0x11, 0x22, 0x33, 0x44};
  for (size_t s = 0; s < num_shards; ++s) {
    TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> src_buf,
                         ws_source->GetHostBufferWithLocalIndex(0, s).Await());
    TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> dst_buf,
                         ws_dest->GetHostBufferWithLocalIndex(0, s).Await());
    ASSERT_EQ(src_buf.size(), slice_byte_size);
    ASSERT_EQ(dst_buf.size(), slice_byte_size);
    std::memset(src_buf.data(), fill_bytes[s], slice_byte_size);
    std::memset(dst_buf.data(), 0x00, slice_byte_size);
  }

  tpu_sync::rpc::StartTransferRequest request;
  request.set_skip_d2h(true);
  request.set_uuid(54323);

  auto* schedules = request.mutable_shard_push_schedules();
  for (size_t s = 0; s < num_shards; ++s) {
    auto* entry = (*schedules)[s].add_entries();
    entry->set_dst_peer(dest_peer);
    entry->set_dst_shard_idx(s);
    entry->set_src_offset_bytes(0);
    entry->set_dst_offset_bytes(0);
    entry->set_size_bytes(slice_byte_size);
    entry->set_count(1);
    entry->set_layer_idx(0);
  }

  ASSERT_OK(ws_dest->RegisterExpectedChunks(request.uuid(), num_shards));
  absl::Status status = ws_source->PushWeightsResharded(request);
  EXPECT_TRUE(status.ok()) << status.message();
  ASSERT_OK(ws_dest->WaitForTransferCompletion(request.uuid()));

  for (size_t s = 0; s < num_shards; ++s) {
    TF_ASSERT_OK_AND_ASSIGN(
        absl::Span<const uint8_t> dst_buf,
        std::as_const(*ws_dest).GetHostBufferWithLocalIndex(0, s).Await());
    ASSERT_EQ(dst_buf.size(), slice_byte_size);
    for (size_t b = 0; b < slice_byte_size; ++b) {
      EXPECT_EQ(dst_buf[b], fill_bytes[s])
          << "Mismatch at slot " << s << " byte " << b;
    }
  }
}

TEST_F(WeightSynchronizerTest,
       PushWeightsReshardedMultiHostGlobalScheduleKeys) {
  const size_t num_layers = 1;
  const size_t num_shards = 4;
  const size_t slice_byte_size = 256;

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_source,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_byte_size,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_dest,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_byte_size,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));

  ASSERT_TRUE(ws_source->local_port().has_value());
  ASSERT_TRUE(ws_dest->local_port().has_value());
  std::string dest_peer = "localhost:" + std::to_string(*ws_dest->local_port());

  // Multi-host cluster: Source host is host 1 out of 2, owning global shards
  // {4, 5, 6, 7} with local shard slots {0, 1, 2, 3}.
  // Controller sends the cluster-wide schedule containing keys 0..7.
  ws_source->SetGlobalShardIndices({4, 5, 6, 7});
  ws_source->SetLocalShardIndices({0, 1, 2, 3});
  ws_dest->SetGlobalShardIndices({0, 1, 2, 3});
  ws_dest->SetLocalShardIndices({0, 1, 2, 3});

  const uint8_t fill_bytes[4] = {0xAA, 0xBB, 0xCC, 0xDD};
  for (size_t s = 0; s < num_shards; ++s) {
    TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> src_buf,
                         ws_source->GetHostBufferWithLocalIndex(0, s).Await());
    TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> dst_buf,
                         ws_dest->GetHostBufferWithLocalIndex(0, s).Await());
    ASSERT_EQ(src_buf.size(), slice_byte_size);
    ASSERT_EQ(dst_buf.size(), slice_byte_size);
    std::memset(src_buf.data(), fill_bytes[s], slice_byte_size);
    std::memset(dst_buf.data(), 0x00, slice_byte_size);
  }

  tpu_sync::rpc::StartTransferRequest request;
  request.set_skip_d2h(true);
  request.set_uuid(54324);

  auto* schedules = request.mutable_shard_push_schedules();
  // Populate schedules for all 8 cluster shards (0..7).
  // Global shards 0..3 belong to host 0; global shards 4..7 belong to host 1.
  for (size_t g = 0; g < 8; ++g) {
    auto* entry = (*schedules)[g].add_entries();
    entry->set_dst_peer(dest_peer);
    entry->set_dst_shard_idx(g % num_shards);
    entry->set_src_offset_bytes(0);
    entry->set_dst_offset_bytes(0);
    entry->set_size_bytes(slice_byte_size);
    entry->set_count(1);
    entry->set_layer_idx(0);
  }

  ASSERT_OK(ws_dest->RegisterExpectedChunks(request.uuid(), num_shards));
  absl::Status status = ws_source->PushWeightsResharded(request);
  EXPECT_TRUE(status.ok()) << status.message();
  ASSERT_OK(ws_dest->WaitForTransferCompletion(request.uuid()));

  for (size_t s = 0; s < num_shards; ++s) {
    TF_ASSERT_OK_AND_ASSIGN(
        absl::Span<const uint8_t> dst_buf,
        std::as_const(*ws_dest).GetHostBufferWithLocalIndex(0, s).Await());
    ASSERT_EQ(dst_buf.size(), slice_byte_size);
    for (size_t b = 0; b < slice_byte_size; ++b) {
      EXPECT_EQ(dst_buf[b], fill_bytes[s])
          << "Mismatch at slot " << s << " byte " << b;
    }
  }
}

TEST_F(WeightSynchronizerTest,
       PreSlicedWorkerScheduleWithDefaultZeroBasedIndicesAndMultiStepUuid) {
  const size_t num_layers = 1;
  const size_t num_shards = 4;
  const size_t slice_byte_size = 256;

  // Source host is Worker 1 (owning cluster shards 4..7), but initialized with
  // default 0-based local/global shard indices {0, 1, 2, 3} (e.g. PyTorch or
  // default JAX WeightSynchronizer).
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_source,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_byte_size,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_dest,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_byte_size,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));

  ASSERT_TRUE(ws_source->local_port().has_value());
  ASSERT_TRUE(ws_dest->local_port().has_value());
  std::string dest_peer = "localhost:" + std::to_string(*ws_dest->local_port());

  tpu_sync::rpc::StartTransferRequest request;
  request.set_skip_d2h(true);

  // Controller sends ONLY the pre-sliced schedule keys {4, 5, 6, 7} owned by
  // Worker 1.
  auto* schedules = request.mutable_shard_push_schedules();
  for (size_t s = 0; s < num_shards; ++s) {
    size_t sliced_key = 4 + s;
    auto* entry = (*schedules)[sliced_key].add_entries();
    entry->set_dst_peer(dest_peer);
    entry->set_dst_shard_idx(s);
    entry->set_src_offset_bytes(0);
    entry->set_dst_offset_bytes(0);
    entry->set_size_bytes(slice_byte_size);
    entry->set_count(1);
    entry->set_layer_idx(0);
  }

  // Execute two consecutive steady-state steps (uuid=60001, then uuid=60002)
  // to verify both pre-sliced key mapping and multi-step uuid synchronization.
  const uint8_t step_patterns[2][4] = {
      {0x11, 0x22, 0x33, 0x44},
      {0x55, 0x66, 0x77, 0x88},
  };
  const uint64_t step_uuids[2] = {60001, 60002};

  for (int step = 0; step < 2; ++step) {
    for (size_t s = 0; s < num_shards; ++s) {
      TF_ASSERT_OK_AND_ASSIGN(
          absl::Span<uint8_t> src_buf,
          ws_source->GetHostBufferWithLocalIndex(0, s).Await());
      TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> dst_buf,
                           ws_dest->GetHostBufferWithLocalIndex(0, s).Await());
      ASSERT_EQ(src_buf.size(), slice_byte_size);
      ASSERT_EQ(dst_buf.size(), slice_byte_size);
      std::memset(src_buf.data(), step_patterns[step][s], slice_byte_size);
      std::memset(dst_buf.data(), 0x00, slice_byte_size);
    }

    request.set_uuid(step_uuids[step]);
    ASSERT_OK(ws_dest->RegisterExpectedChunks(request.uuid(), num_shards));
    absl::Status status = ws_source->PushWeightsResharded(request);
    EXPECT_TRUE(status.ok()) << status.message();
    ASSERT_OK(ws_dest->WaitForTransferCompletion(request.uuid()));

    for (size_t s = 0; s < num_shards; ++s) {
      TF_ASSERT_OK_AND_ASSIGN(
          absl::Span<const uint8_t> dst_buf,
          std::as_const(*ws_dest).GetHostBufferWithLocalIndex(0, s).Await());
      ASSERT_EQ(dst_buf.size(), slice_byte_size);
      for (size_t b = 0; b < slice_byte_size; ++b) {
        EXPECT_EQ(dst_buf[b], step_patterns[step][s])
            << "Step " << step << " mismatch at slot " << s << " byte " << b;
      }
    }
  }
}

TEST_F(WeightSynchronizerTest, PushWeightsReshardedMetricsAccumulateAndReset) {
  size_t num_layers = 1;
  size_t num_shards = 1;
  size_t slice_byte_size = 4096;

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_source,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_byte_size,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_dest,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_byte_size,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));

  ASSERT_TRUE(ws_dest->local_port().has_value());
  std::string dest_peer = absl::StrCat("127.0.0.1:", *ws_dest->local_port());

  tpu_sync::rpc::StartTransferRequest request;
  request.set_skip_d2h(true);
  auto* schedules = request.mutable_shard_push_schedules();
  auto* entry = (*schedules)[0].add_entries();
  entry->set_dst_peer(dest_peer);
  entry->set_dst_shard_idx(0);
  entry->set_src_offset_bytes(0);
  entry->set_dst_offset_bytes(0);
  entry->set_size_bytes(slice_byte_size);
  entry->set_count(1);
  entry->set_layer_idx(0);

  // Initial metrics should be zero.
  WeightSyncMetrics m0 = ws_source->GetMetrics();
  EXPECT_EQ(m0.total_h2h_bytes, 0);
  EXPECT_DOUBLE_EQ(m0.total_h2h_time_ms, 0.0);
  EXPECT_EQ(m0.push_resharded_call_count, 0);

  // Step 1: execute first push.
  request.set_uuid(70001);
  ASSERT_OK(ws_dest->RegisterExpectedChunks(request.uuid(), 1));
  ASSERT_OK(ws_source->PushWeightsResharded(request));
  ASSERT_OK(ws_dest->WaitForTransferCompletion(request.uuid()));

  WeightSyncMetrics m1 = ws_source->GetMetrics();
  EXPECT_EQ(m1.total_h2h_bytes, slice_byte_size);
  EXPECT_GT(m1.total_h2h_time_ms, 0.0);
  EXPECT_EQ(m1.last_h2h_bytes, slice_byte_size);
  EXPECT_EQ(m1.push_resharded_call_count, 1);

  // Step 2: execute second push to verify accumulation.
  request.set_uuid(70002);
  ASSERT_OK(ws_dest->RegisterExpectedChunks(request.uuid(), 1));
  ASSERT_OK(ws_source->PushWeightsResharded(request));
  ASSERT_OK(ws_dest->WaitForTransferCompletion(request.uuid()));

  WeightSyncMetrics m2 = ws_source->GetMetrics();
  EXPECT_EQ(m2.total_h2h_bytes, 2 * slice_byte_size);
  EXPECT_GE(m2.total_h2h_time_ms, m1.total_h2h_time_ms);
  EXPECT_EQ(m2.last_h2h_bytes, slice_byte_size);
  EXPECT_EQ(m2.push_resharded_call_count, 2);

  // Step 3: verify reset.
  ws_source->ResetMetrics();
  WeightSyncMetrics m_reset = ws_source->GetMetrics();
  EXPECT_EQ(m_reset.total_h2h_bytes, 0);
  EXPECT_DOUBLE_EQ(m_reset.total_h2h_time_ms, 0.0);
  EXPECT_DOUBLE_EQ(m_reset.total_push_resharded_time_ms, 0.0);
  EXPECT_EQ(m_reset.push_resharded_call_count, 0);
}

TEST_F(WeightSynchronizerTest,
       PushWeightsReshardedConcurrentOverlappingPushesDoNotDoubleCountTime) {
  size_t num_layers = 1;
  size_t num_shards = 1;
  size_t slice_byte_size = 500000;  // 500 KB

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_source,
                          WeightSynchronizerBase::Create(
                              num_layers, num_shards, slice_byte_size,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));
  // One destination shard per push, so the concurrent pushes overlap in time
  // but never write the same destination bytes.
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_dest,
                          WeightSynchronizerBase::Create(
                              num_layers, /*num_shards=*/2, slice_byte_size,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));

  ASSERT_TRUE(ws_dest->local_port().has_value());
  std::string dest_peer = absl::StrCat("127.0.0.1:", *ws_dest->local_port());

  // Configure a simulated rate limiter of 10 MB/s (~50 ms per 500KB push)
  // to guarantee substantial concurrency overlap.
  auto egress_limiter =
      std::make_shared<peregrine::v1::TestOnlyRateLimiter>(10'000'000);
  ws_source->SetTestOnlyRateLimiters(egress_limiter, /*ingress=*/nullptr);

  auto make_request = [&](uint64_t uuid, int dst_shard_idx) {
    tpu_sync::rpc::StartTransferRequest req;
    req.set_skip_d2h(true);
    req.set_uuid(uuid);
    auto* schedules = req.mutable_shard_push_schedules();
    auto* entry = (*schedules)[0].add_entries();
    entry->set_dst_peer(dest_peer);
    entry->set_dst_shard_idx(dst_shard_idx);
    entry->set_src_offset_bytes(0);
    entry->set_dst_offset_bytes(0);
    entry->set_size_bytes(slice_byte_size);
    entry->set_count(1);
    entry->set_layer_idx(0);
    return req;
  };

  uint64_t uuid1 = 80001;
  uint64_t uuid2 = 80002;
  ASSERT_OK(ws_dest->RegisterExpectedChunks(uuid1, 1));
  ASSERT_OK(ws_dest->RegisterExpectedChunks(uuid2, 1));

  absl::Notification start_notification;
  double elapsed1_ms = 0.0;
  double elapsed2_ms = 0.0;

  auto fut1 = std::async(std::launch::async, [&]() -> absl::Status {
    start_notification.WaitForNotification();
    auto t0 = absl::Now();
    auto s = ws_source->PushWeightsResharded(
        make_request(uuid1, /*dst_shard_idx=*/0));
    elapsed1_ms = absl::ToDoubleMilliseconds(absl::Now() - t0);
    return s;
  });

  auto fut2 = std::async(std::launch::async, [&]() -> absl::Status {
    start_notification.WaitForNotification();
    auto t0 = absl::Now();
    auto s = ws_source->PushWeightsResharded(
        make_request(uuid2, /*dst_shard_idx=*/1));
    elapsed2_ms = absl::ToDoubleMilliseconds(absl::Now() - t0);
    return s;
  });

  start_notification.Notify();

  ASSERT_OK(fut1.get());
  ASSERT_OK(fut2.get());
  ASSERT_OK(ws_dest->WaitForTransferCompletion(uuid1));
  ASSERT_OK(ws_dest->WaitForTransferCompletion(uuid2));

  WeightSyncMetrics m = ws_source->GetMetrics();
  EXPECT_EQ(m.total_h2h_bytes, 2 * slice_byte_size);
  EXPECT_EQ(m.push_resharded_call_count, 2);
  EXPECT_GT(m.total_h2h_time_ms, 0.0);
  EXPECT_GT(elapsed1_ms, 0.0);
  EXPECT_GT(elapsed2_ms, 0.0);
  EXPECT_LT(m.total_h2h_time_ms, elapsed1_ms + elapsed2_ms);
}

TEST_F(WeightSynchronizerTest, TelemetryRecordsOccupancyAndPushMetrics) {
  ASSERT_OK(telemetry::RaidenMetricStore::GetGlobalMetricStore()
                .InitializeFromBackendNames({"buffered"}));

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_source,
                          WeightSynchronizerBase::Create(
                              num_layers_, num_shards_, slice_byte_size_,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_dest,
                          WeightSynchronizerBase::Create(
                              num_layers_, num_shards_, slice_byte_size_,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));

  // Buffer allocation gauge should be recorded
  auto samples = telemetry::RaidenMetricStore::GetGlobalMetricStore()
                     .GetAndResetMetricSamples();
  EXPECT_FALSE(
      samples[std::string("tpu_raiden_") +
              std::string(
                  telemetry::metric_names::kWeightSyncBufferAllocatedBytes)]
          .empty());
  EXPECT_GT(
      samples[std::string("tpu_raiden_") +
              std::string(
                  telemetry::metric_names::kWeightSyncBufferAllocatedBytes)]
          .back(),
      0.0);

  // Setup simple transfer
  std::string dest_peer = "localhost:" + std::to_string(*ws_dest->local_port());
  uint64_t uuid = 1234567;

  tpu_sync::rpc::StartTransferRequest request;
  request.set_skip_d2h(true);
  request.set_uuid(uuid);

  auto* schedules = request.mutable_shard_push_schedules();
  auto* entry = (*schedules)[0].add_entries();
  entry->set_dst_peer(dest_peer);
  entry->set_dst_shard_idx(0);
  entry->set_src_offset_bytes(0);
  entry->set_dst_offset_bytes(0);
  entry->set_size_bytes(slice_byte_size_);
  entry->set_count(1);
  entry->set_layer_idx(0);

  ASSERT_OK(ws_dest->RegisterExpectedChunks(uuid, 1));
  ASSERT_OK(ws_source->PushWeightsResharded(request));
  ASSERT_OK(ws_dest->WaitForTransferCompletion(uuid));

  samples = telemetry::RaidenMetricStore::GetGlobalMetricStore()
                .GetAndResetMetricSamples();
  EXPECT_FALSE(
      samples[std::string("tpu_raiden_") +
              std::string(telemetry::metric_names::kWeightSyncPushDurationMs)]
          .empty());
  EXPECT_FALSE(
      samples[std::string("tpu_raiden_") +
              std::string(telemetry::metric_names::kWeightSyncSentBytesTotal)]
          .empty());
  EXPECT_FALSE(
      samples[std::string("tpu_raiden_") +
              std::string(
                  telemetry::metric_names::kWeightSyncReceivedBytesTotal)]
          .empty());

  telemetry::RaidenMetricStore::GetGlobalMetricStore().SetBackends({});
}

TEST_F(WeightSynchronizerTest,
       PushWeightsReshardedConcurrentCoalescedD2hWaitsForLeaderCompletion) {
  auto client_status_or = xla::GetXlaPjrtCpuClient(xla::CpuClientOptions());
  ASSERT_OK(client_status_or.status());
  auto client = std::move(client_status_or.value());

  constexpr size_t kNumLayers = 8;
  constexpr size_t kSliceByteSize = 16384;
  auto memory_space_status_or =
      client->addressable_devices()[0]->default_memory_space();
  ASSERT_OK(memory_space_status_or.status());
  xla::PjRtMemorySpace* memory_space = memory_space_status_or.value();

  std::vector<std::vector<uint8_t>> src_device_data(
      kNumLayers, std::vector<uint8_t>(kSliceByteSize));
  std::vector<std::unique_ptr<xla::PjRtBuffer>> src_pjrt_buffers;
  std::vector<std::vector<raiden::RaidenBufferHandle>> src_buffers;
  for (size_t l = 0; l < kNumLayers; ++l) {
    std::memset(src_device_data[l].data(), static_cast<int>(0x30 + l),
                kSliceByteSize);
    auto buf_or = client->BufferFromHostBuffer(
        src_device_data[l].data(), xla::U8,
        {static_cast<int64_t>(kSliceByteSize)},
        /*byte_strides=*/std::nullopt,
        xla::PjRtClient::HostBufferSemantics::kImmutableUntilTransferCompletes,
        /*on_done_with_host_buffer=*/nullptr, memory_space,
        /*device_layout=*/nullptr);
    ASSERT_OK(buf_or.status());
    src_pjrt_buffers.push_back(std::move(buf_or.value()));
    auto handle_or =
        raiden::RaidenBufferHandle::Acquire(src_pjrt_buffers.back().get());
    ASSERT_OK(handle_or.status());
    src_buffers.push_back({handle_or.value()});
  }

  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> ws_source,
      WeightSynchronizerBase::Create(src_buffers, /*local_port=*/0));
  ws_source->SetPipelineGroupSize(1);

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_dest1,
                          WeightSynchronizerBase::Create(
                              kNumLayers, /*num_shards=*/1, kSliceByteSize,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws_dest2,
                          WeightSynchronizerBase::Create(
                              kNumLayers, /*num_shards=*/1, kSliceByteSize,
                              /*local_port=*/0, /*host_blocks_to_allocate=*/1));
  ASSERT_TRUE(ws_dest1->local_port().has_value());
  ASSERT_TRUE(ws_dest2->local_port().has_value());
  std::string dest1_peer = absl::StrCat("127.0.0.1:", *ws_dest1->local_port());
  std::string dest2_peer = absl::StrCat("127.0.0.1:", *ws_dest2->local_port());

  // Initialize source and destination host staging buffers with zeros so only
  // completed D2H copies can populate 0x30 + l.
  for (size_t l = 0; l < kNumLayers; ++l) {
    TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> src_buf,
                         ws_source->GetHostBuffer(l, 0));
    std::memset(src_buf.data(), 0x00, kSliceByteSize);
    TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> dst1_buf,
                         ws_dest1->GetHostBuffer(l, 0));
    std::memset(dst1_buf.data(), 0x00, kSliceByteSize);
    TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> dst2_buf,
                         ws_dest2->GetHostBuffer(l, 0));
    std::memset(dst2_buf.data(), 0x00, kSliceByteSize);
  }

  constexpr uint64_t kSharedUuid = 90001;
  auto make_request = [&](const std::string& peer) {
    tpu_sync::rpc::StartTransferRequest req;
    req.set_skip_d2h(false);
    req.set_uuid(kSharedUuid);
    auto* schedules = req.mutable_shard_push_schedules();
    for (size_t l = 0; l < kNumLayers; ++l) {
      auto* entry = (*schedules)[0].add_entries();
      entry->set_dst_peer(peer);
      entry->set_dst_shard_idx(0);
      entry->set_src_offset_bytes(0);
      entry->set_dst_offset_bytes(0);
      entry->set_size_bytes(kSliceByteSize);
      entry->set_count(1);
      entry->set_layer_idx(static_cast<int32_t>(l));
    }
    return req;
  };

  ASSERT_OK(ws_dest1->RegisterExpectedChunks(kSharedUuid, kNumLayers));
  ASSERT_OK(ws_dest2->RegisterExpectedChunks(kSharedUuid, kNumLayers));

  absl::Notification start;
  auto fut1 = std::async(std::launch::async, [&]() {
    start.WaitForNotification();
    return ws_source->PushWeightsResharded(make_request(dest1_peer));
  });
  auto fut2 = std::async(std::launch::async, [&]() {
    start.WaitForNotification();
    return ws_source->PushWeightsResharded(make_request(dest2_peer));
  });
  start.Notify();

  ASSERT_OK(fut1.get());
  ASSERT_OK(fut2.get());
  ASSERT_OK(ws_dest1->WaitForTransferCompletion(kSharedUuid));
  ASSERT_OK(ws_dest2->WaitForTransferCompletion(kSharedUuid));

  EXPECT_EQ(ws_source->GetMetrics().d2h_call_count, 1);
  for (size_t l = 0; l < kNumLayers; ++l) {
    const uint8_t expected = static_cast<uint8_t>(0x30 + l);
    TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> dst1_buf,
                         ws_dest1->GetHostBuffer(l, 0));
    const uint8_t* dst1_ptr = dst1_buf.data();
    TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> dst2_buf,
                         ws_dest2->GetHostBuffer(l, 0));
    const uint8_t* dst2_ptr = dst2_buf.data();
    for (size_t b = 0; b < kSliceByteSize; ++b) {
      EXPECT_EQ(dst1_ptr[b], expected) << "dest1 layer " << l << " byte " << b;
      EXPECT_EQ(dst2_ptr[b], expected) << "dest2 layer " << l << " byte " << b;
    }
  }
}

TEST_F(WeightSynchronizerTest,
       GetLocalEndpointsReturnsPerNumaDataNicEndpointsWithGlobalShardIndices) {
  // RaidenManagerBase binds wildcard [::] when local_ips_ has >1 entries, so
  // any IP strings in HostNicAddress are preserved in local_ips() without
  // per-IP bind.
  std::vector<HostNicAddress> nics = {
      {"eth0", "10.11.3.60", 0, NicClassification::kDataPlane},
      {"eth1", "10.35.3.60", 0, NicClassification::kControlPlane},
      {"eth2", "10.34.3.60", 1, NicClassification::kDataPlane},
  };
  std::vector<transport::ShardInfo> shards = {
      {/*local_index=*/0, /*global_index=*/8, /*numa_node=*/0},
      {/*local_index=*/1, /*global_index=*/9, /*numa_node=*/0},
      {/*local_index=*/2, /*global_index=*/10, /*numa_node=*/1},
      {/*local_index=*/3, /*global_index=*/11, /*numa_node=*/1},
  };

  TF_ASSERT_OK_AND_ASSIGN(
      auto ws,
      WeightSynchronizerBase::Create(
          /*num_layers=*/1, /*num_shards=*/4,
          std::vector<size_t>{slice_byte_size_}, /*local_port=*/0,
          /*host_blocks_to_allocate=*/1, /*parallelism=*/1,
          /*listener_port=*/std::nullopt, /*bind_ip=*/std::nullopt,
          /*layer_names=*/std::vector<std::string>{}, /*auto_h2d=*/false,
          /*numa_nodes=*/std::vector<int>{0, 1}, nics, shards));
  ws->SetGlobalShardIndices({8, 9, 10, 11});

  ASSERT_TRUE(ws->local_port().has_value());
  const int port = *ws->local_port();
  std::vector<RaidenTransferEndpoint> endpoints = ws->get_local_endpoints();
  ASSERT_EQ(endpoints.size(), 2u);
  EXPECT_EQ(endpoints[0].endpoint, absl::StrCat("10.11.3.60:", port));
  EXPECT_THAT(endpoints[0].shards, ::testing::ElementsAre(8, 9));
  EXPECT_EQ(endpoints[1].endpoint, absl::StrCat("10.34.3.60:", port));
  EXPECT_THAT(endpoints[1].shards, ::testing::ElementsAre(10, 11));
}

// One single-shard layer of a device-backed synchronizer. An empty `tiles`
// keeps the CPU buffer's default (untiled) layout; otherwise the handle is
// relabeled with a row-major tiled layout so that D2H detiles and H2D tiles on
// the host, as on TPU.
struct DeviceLayerSpec {
  xla::PrimitiveType type;
  std::vector<int64_t> dims;
  std::vector<xla::Tile> tiles;
};

// A synchronizer whose layers are backed by XLA:CPU device buffers. Members are
// destroyed bottom-up, so `ws` goes before the buffers and client it uses.
struct DeviceBackedSynchronizer {
  std::unique_ptr<xla::PjRtClient> client;
  std::vector<std::vector<uint8_t>> placeholders;
  std::vector<std::unique_ptr<xla::PjRtBuffer>> pjrt_buffers;
  std::unique_ptr<WeightSynchronizerBase> ws;
  // Sum of the on-device sizes of every layer, i.e. the bytes one full D2H or
  // H2D moves.
  size_t total_device_bytes = 0;
};

void CreateDeviceBackedSynchronizer(absl::Span<const DeviceLayerSpec> specs,
                                    bool auto_h2d,
                                    DeviceBackedSynchronizer* out) {
  TF_ASSERT_OK_AND_ASSIGN(out->client,
                          xla::GetXlaPjrtCpuClient(xla::CpuClientOptions()));
  TF_ASSERT_OK_AND_ASSIGN(
      xla::PjRtMemorySpace * memory_space,
      out->client->addressable_devices()[0]->default_memory_space());
  std::vector<std::vector<raiden::RaidenBufferHandle>> layer_buffers;
  for (const DeviceLayerSpec& spec : specs) {
    const xla::Shape shape = xla::ShapeUtil::MakeShape(spec.type, spec.dims);
    std::vector<uint8_t>& placeholder = out->placeholders.emplace_back(
        xla::ShapeUtil::ByteSizeOf(shape), uint8_t{0x5A});
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<xla::PjRtBuffer> buffer,
        out->client->BufferFromHostBuffer(
            placeholder.data(), spec.type, spec.dims,
            /*byte_strides=*/std::nullopt,
            xla::PjRtClient::HostBufferSemantics::
                kImmutableUntilTransferCompletes,
            /*on_done_with_host_buffer=*/nullptr, memory_space,
            /*device_layout=*/nullptr));
    TF_ASSERT_OK_AND_ASSIGN(raiden::RaidenBufferHandle handle,
                            raiden::RaidenBufferHandle::Acquire(buffer.get()));
    if (!spec.tiles.empty()) {
      std::vector<int64_t> minor_to_major(spec.dims.size());
      for (size_t i = 0; i < minor_to_major.size(); ++i) {
        minor_to_major[i] = static_cast<int64_t>(minor_to_major.size() - 1 - i);
      }
      handle.shape = xla::ShapeUtil::MakeShapeWithDenseLayout(
          spec.type, spec.dims, minor_to_major, spec.tiles);
    }
    out->total_device_bytes += handle.GetOnDeviceSizeInBytes();
    out->pjrt_buffers.push_back(std::move(buffer));
    layer_buffers.push_back({std::move(handle)});
  }
  TF_ASSERT_OK_AND_ASSIGN(
      out->ws,
      WeightSynchronizerBase::Create(
          layer_buffers, /*local_port=*/0, /*external_host_ptrs=*/std::nullopt,
          /*unsafe_skip_buffer_lock=*/false, /*parallelism=*/1,
          /*listener_port=*/std::nullopt, /*bind_ip=*/std::nullopt,
          /*layer_names=*/std::vector<std::string>{}, auto_h2d));
}

// A tiny untiled layer followed by a large tiled one. Layer 0 finishes its D2H
// almost immediately, while layer 1 must copy 16 MiB and then detile it on the
// host, so "time until layer 0 is on host" and "time until every layer is on
// host" are far apart.
std::vector<DeviceLayerSpec> SmallUntiledThenLargeTiledLayers() {
  return {
      {xla::U8, {4096}, {}},
      {xla::F32, {2048, 2048}, {xla::Tile({8, 128})}},
  };
}

// Host staging buffers carry extra scratchpad bytes beyond the device size.
// Byte metrics must count the bytes actually copied, not the staging capacity.
constexpr size_t kHostScratchpadBytes = 256 * 1024;

TEST_F(WeightSynchronizerTest, PushWeightsReshardedD2hMetricsCoverEveryLayer) {
  absl::SetFlag(&FLAGS_raiden_weight_sync_host_buffer_scratchpad_size,
                kHostScratchpadBytes);
  ASSERT_OK(telemetry::RaidenMetricStore::GetGlobalMetricStore()
                .InitializeFromBackendNames({"buffered"}));
  absl::Cleanup reset_backends = [] {
    telemetry::RaidenMetricStore::GetGlobalMetricStore().SetBackends({});
  };

  const std::vector<DeviceLayerSpec> specs = SmallUntiledThenLargeTiledLayers();
  DeviceBackedSynchronizer source;
  ASSERT_NO_FATAL_FAILURE(
      CreateDeviceBackedSynchronizer(specs, /*auto_h2d=*/false, &source));
  // The push D2Hs every layer in full; the wire only needs to carry a prefix of
  // each layer for this test.
  constexpr size_t kSentBytesPerLayer = 4096;
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> dest,
      WeightSynchronizerBase::Create(specs.size(), /*num_shards=*/1,
                                     kSentBytesPerLayer, /*local_port=*/0));
  ASSERT_TRUE(dest->local_port().has_value());
  const std::string dest_peer = absl::StrCat("127.0.0.1:", *dest->local_port());

  constexpr uint64_t kUuid = 91001;
  tpu_sync::rpc::StartTransferRequest request;
  request.set_skip_d2h(false);
  request.set_uuid(kUuid);
  auto& schedule = (*request.mutable_shard_push_schedules())[0];
  for (size_t l = 0; l < specs.size(); ++l) {
    auto* entry = schedule.add_entries();
    entry->set_dst_peer(dest_peer);
    entry->set_dst_shard_idx(0);
    entry->set_src_offset_bytes(0);
    entry->set_dst_offset_bytes(0);
    entry->set_size_bytes(kSentBytesPerLayer);
    entry->set_count(1);
    entry->set_layer_idx(static_cast<int32_t>(l));
  }
  ASSERT_OK(dest->RegisterExpectedChunks(kUuid, specs.size()));
  // Drop samples recorded by earlier tests.
  telemetry::RaidenMetricStore::GetGlobalMetricStore()
      .GetAndResetMetricSamples();

  ASSERT_OK(source.ws->PushWeightsResharded(request));
  ASSERT_OK(dest->WaitForTransferCompletion(kUuid));

  const WeightSyncMetrics m = source.ws->GetMetrics();
  // Layer 1 was detiled as part of its D2H, so the D2H of the whole push lasts
  // at least as long as that detile. A metric that stops at layer 0 is shorter.
  ASSERT_GT(m.last_detiling_time_ms, 0.0);
  EXPECT_GE(m.last_d2h_time_ms, m.last_detiling_time_ms);
  EXPECT_LE(m.last_d2h_time_ms, m.last_total_push_resharded_time_ms);
  EXPECT_DOUBLE_EQ(m.total_d2h_time_ms, m.last_d2h_time_ms);
  // Bytes are the device bytes copied, not the staging buffer capacity.
  EXPECT_EQ(m.last_d2h_bytes, source.total_device_bytes);
  EXPECT_EQ(m.total_d2h_bytes, source.total_device_bytes);
  EXPECT_EQ(m.d2h_call_count, 1);

  // The struct metric and the exported histogram describe the same interval.
  auto samples = telemetry::RaidenMetricStore::GetGlobalMetricStore()
                     .GetAndResetMetricSamples();
  const std::vector<double>& d2h_samples = samples[absl::StrCat(
      "tpu_raiden_", telemetry::metric_names::kWeightSyncD2hTransferTimeMs)];
  ASSERT_THAT(d2h_samples, ::testing::SizeIs(1));
  EXPECT_DOUBLE_EQ(m.last_d2h_time_ms, d2h_samples[0]);
}

TEST_F(WeightSynchronizerTest, ExplicitD2hRecordsMetrics) {
  absl::SetFlag(&FLAGS_raiden_weight_sync_host_buffer_scratchpad_size,
                kHostScratchpadBytes);
  DeviceBackedSynchronizer s;
  ASSERT_NO_FATAL_FAILURE(CreateDeviceBackedSynchronizer(
      SmallUntiledThenLargeTiledLayers(), /*auto_h2d=*/false, &s));

  const WeightSyncMetrics m0 = s.ws->GetMetrics();
  EXPECT_EQ(m0.d2h_call_count, 0);
  EXPECT_EQ(m0.last_d2h_bytes, 0);
  EXPECT_DOUBLE_EQ(m0.last_d2h_time_ms, 0.0);

  absl::Time start = absl::Now();
  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture d2h, s.ws->D2h());
  ASSERT_OK(d2h.Await());
  const double wall_ms = absl::ToDoubleMilliseconds(absl::Now() - start);

  // Read right after Await(): the metrics are recorded before the returned
  // future completes, so callers never observe stale values.
  const WeightSyncMetrics m1 = s.ws->GetMetrics();
  EXPECT_EQ(m1.d2h_call_count, 1);
  EXPECT_EQ(m1.last_d2h_bytes, s.total_device_bytes);
  EXPECT_EQ(m1.total_d2h_bytes, s.total_device_bytes);
  ASSERT_GT(m1.last_detiling_time_ms, 0.0);
  EXPECT_GE(m1.last_d2h_time_ms, m1.last_detiling_time_ms);
  EXPECT_LE(m1.last_d2h_time_ms, wall_ms);
  EXPECT_DOUBLE_EQ(m1.total_d2h_time_ms, m1.last_d2h_time_ms);

  TF_ASSERT_OK_AND_ASSIGN(d2h, s.ws->D2h());
  ASSERT_OK(d2h.Await());
  const WeightSyncMetrics m2 = s.ws->GetMetrics();
  EXPECT_EQ(m2.d2h_call_count, 2);
  EXPECT_EQ(m2.last_d2h_bytes, s.total_device_bytes);
  EXPECT_EQ(m2.total_d2h_bytes, 2 * s.total_device_bytes);
  EXPECT_DOUBLE_EQ(m2.total_d2h_time_ms,
                   m1.last_d2h_time_ms + m2.last_d2h_time_ms);
}

TEST_F(WeightSynchronizerTest, ExplicitH2dRecordsMetrics) {
  absl::SetFlag(&FLAGS_raiden_weight_sync_host_buffer_scratchpad_size,
                kHostScratchpadBytes);
  DeviceBackedSynchronizer s;
  ASSERT_NO_FATAL_FAILURE(CreateDeviceBackedSynchronizer(
      SmallUntiledThenLargeTiledLayers(), /*auto_h2d=*/false, &s));

  const WeightSyncMetrics m0 = s.ws->GetMetrics();
  EXPECT_EQ(m0.last_h2d_bytes, 0);
  EXPECT_DOUBLE_EQ(m0.last_h2d_time_ms, 0.0);

  absl::Time start = absl::Now();
  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture h2d, s.ws->H2d());
  ASSERT_OK(h2d.Await());
  const double wall_ms = absl::ToDoubleMilliseconds(absl::Now() - start);

  const WeightSyncMetrics m1 = s.ws->GetMetrics();
  EXPECT_EQ(m1.last_h2d_bytes, s.total_device_bytes);
  EXPECT_EQ(m1.total_h2d_bytes, s.total_device_bytes);
  // Layer 1 is tiled on the host inside H2d(), so its tiling is part of it.
  ASSERT_GT(m1.last_tiling_time_ms, 0.0);
  EXPECT_GE(m1.last_h2d_time_ms, m1.last_tiling_time_ms);
  EXPECT_LE(m1.last_h2d_time_ms, wall_ms);
  EXPECT_DOUBLE_EQ(m1.total_h2d_time_ms, m1.last_h2d_time_ms);

  TF_ASSERT_OK_AND_ASSIGN(h2d, s.ws->H2d());
  ASSERT_OK(h2d.Await());
  const WeightSyncMetrics m2 = s.ws->GetMetrics();
  EXPECT_EQ(m2.last_h2d_bytes, s.total_device_bytes);
  EXPECT_EQ(m2.total_h2d_bytes, 2 * s.total_device_bytes);
  EXPECT_DOUBLE_EQ(m2.total_h2d_time_ms,
                   m1.last_h2d_time_ms + m2.last_h2d_time_ms);

  s.ws->ResetMetrics();
  const WeightSyncMetrics m_reset = s.ws->GetMetrics();
  EXPECT_EQ(m_reset.last_h2d_bytes, 0);
  EXPECT_EQ(m_reset.total_h2d_bytes, 0);
  EXPECT_DOUBLE_EQ(m_reset.total_h2d_time_ms, 0.0);
}

TEST_F(WeightSynchronizerTest, AutoH2dOnDataReceivedRecordsH2dBytes) {
  absl::SetFlag(&FLAGS_raiden_weight_sync_host_buffer_scratchpad_size,
                kHostScratchpadBytes);
  DeviceBackedSynchronizer s;
  ASSERT_NO_FATAL_FAILURE(CreateDeviceBackedSynchronizer(
      SmallUntiledThenLargeTiledLayers(), /*auto_h2d=*/true, &s));

  constexpr uint64_t kUuid = 91002;
  ASSERT_OK(s.ws->OnLayerDataReceived(0, kUuid));
  ASSERT_OK(s.ws->OnLayerDataReceived(1, kUuid));
  ASSERT_OK(s.ws->OnDataReceived(kUuid));

  const WeightSyncMetrics m = s.ws->GetMetrics();
  EXPECT_EQ(m.last_h2d_bytes, s.total_device_bytes);
  EXPECT_EQ(m.total_h2d_bytes, s.total_device_bytes);
  EXPECT_GT(m.last_h2d_time_ms, 0.0);
  EXPECT_DOUBLE_EQ(m.total_h2d_time_ms, m.last_h2d_time_ms);
}

// Fake PJRT C-API raw buffer with in-memory bytes, optional lifetime token, and
// optional caller-controlled gates on CopyRawDeviceToHost and
// CopyRawHostToDevice.
class GatedRawBuffer {
 public:
  struct Gate {
    xla::Promise<> promise;
    std::shared_ptr<absl::Notification> started;
  };

  explicit GatedRawBuffer(std::vector<uint8_t> initial_bytes,
                          std::shared_ptr<int> lifetime_token = nullptr)
      : data_(std::move(initial_bytes)),
        lifetime_token_(std::move(lifetime_token)) {}

  static std::shared_ptr<GatedRawBuffer> Filled(
      size_t bytes, uint8_t val, std::shared_ptr<int> token = nullptr) {
    return std::make_shared<GatedRawBuffer>(std::vector<uint8_t>(bytes, val),
                                            std::move(token));
  }

  void Fill(uint8_t val) {
    absl::MutexLock lock(mu_);
    std::fill(data_.begin(), data_.end(), val);
  }

  Gate ArmGate() {
    auto [promise, future] = xla::MakePromise();
    auto started = std::make_shared<absl::Notification>();
    absl::MutexLock lock(mu_);
    next_d2h_gate_ = std::move(future);
    next_d2h_started_ = started;
    return {std::move(promise), std::move(started)};
  }

  // Gates the next CopyRawHostToDevice(): it runs `on_issue` (if set) on the
  // copying thread, notifies `started` and, like a DMA, reads its source only
  // once `promise` is set.
  Gate ArmH2dGate(std::function<void()> on_issue = nullptr) {
    auto [promise, future] = xla::MakePromise();
    auto started = std::make_shared<absl::Notification>();
    absl::MutexLock lock(mu_);
    next_h2d_gate_ = std::move(future);
    next_h2d_started_ = started;
    next_h2d_on_issue_ = std::move(on_issue);
    return {std::move(promise), std::move(started)};
  }

  std::vector<uint8_t> bytes() const {
    absl::MutexLock lock(mu_);
    return data_;
  }

  size_t d2h_call_count() const {
    absl::MutexLock lock(mu_);
    return d2h_calls_;
  }

  size_t GetOnDeviceSizeInBytes() const {
    absl::MutexLock lock(mu_);
    return data_.size();
  }

  xla::Future<> CopyRawHostToDevice(const void* src, int64_t offset,
                                    int64_t transfer_size) {
    xla::Future<> gate;
    std::shared_ptr<absl::Notification> started;
    std::function<void()> on_issue;
    {
      absl::MutexLock lock(mu_);
      if (offset < 0 || transfer_size < 0 ||
          static_cast<size_t>(offset + transfer_size) > data_.size()) {
        return xla::Future<>(absl::OutOfRangeError("H2D copy out of bounds"));
      }
      gate = std::move(next_h2d_gate_);
      next_h2d_gate_ = xla::Future<>();
      started = std::move(next_h2d_started_);
      next_h2d_started_.reset();
      on_issue = std::exchange(next_h2d_on_issue_, nullptr);
      if (!gate.IsValid()) {
        std::memcpy(data_.data() + offset, src,
                    static_cast<size_t>(transfer_size));
        return xla::Future<>(absl::OkStatus());
      }
    }
    if (on_issue != nullptr) on_issue();
    started->Notify();
    auto [promise, done] = xla::MakePromise();
    std::move(gate).OnReady(
        [this, src, offset, transfer_size,
         promise = std::move(promise)](absl::Status s) mutable {
          if (s.ok()) {
            absl::MutexLock lock(mu_);
            std::memcpy(data_.data() + offset, src,
                        static_cast<size_t>(transfer_size));
          }
          promise.Set(std::move(s));
        });
    return done;
  }

  xla::Future<> CopyRawDeviceToHost(void* dst, int64_t offset,
                                    int64_t transfer_size) {
    std::vector<uint8_t> snapshot;
    xla::Future<> gate;
    std::shared_ptr<absl::Notification> started;
    {
      absl::MutexLock lock(mu_);
      ++d2h_calls_;
      if (offset < 0 || transfer_size < 0 ||
          static_cast<size_t>(offset + transfer_size) > data_.size()) {
        return xla::Future<>(absl::OutOfRangeError("D2H copy out of bounds"));
      }
      snapshot.assign(data_.begin() + offset,
                      data_.begin() + offset + transfer_size);
      gate = std::move(next_d2h_gate_);
      next_d2h_gate_ = xla::Future<>();
      started = std::move(next_d2h_started_);
      next_d2h_started_.reset();
    }
    if (started != nullptr && !started->HasBeenNotified()) started->Notify();
    if (!gate.IsValid()) {
      std::memcpy(dst, snapshot.data(), snapshot.size());
      return xla::Future<>(absl::OkStatus());
    }
    auto [promise, done] = xla::MakePromise();
    std::move(gate).OnReady(
        [dst, snapshot = std::move(snapshot),
         promise = std::move(promise)](absl::Status s) mutable {
          if (s.ok()) std::memcpy(dst, snapshot.data(), snapshot.size());
          promise.Set(std::move(s));
        });
    return done;
  }

  static raiden::RaidenBufferHandle MakeHandle(
      const std::shared_ptr<GatedRawBuffer>& raw, const xla::Shape& shape) {
    static const PJRT_Api kApi = [] {
      PJRT_Api api{};
      api.struct_size = PJRT_Api_STRUCT_SIZE;
      api.PJRT_Error_Message = +[](PJRT_Error_Message_Args* a) {
        absl::string_view m =
            reinterpret_cast<const absl::Status*>(a->error)->message();
        a->message = m.data();
        a->message_size = m.size();
      };
      api.PJRT_Error_GetCode = +[](PJRT_Error_GetCode_Args* a) -> PJRT_Error* {
        int c = static_cast<int>(
            reinterpret_cast<const absl::Status*>(a->error)->code());
        std::memcpy(&a->code, &c, sizeof(a->code));
        return nullptr;
      };
      api.PJRT_Error_Destroy = +[](PJRT_Error_Destroy_Args* a) {
        delete reinterpret_cast<absl::Status*>(a->error);
      };
      api.PJRT_Error_ForEachPayload =
          +[](PJRT_Error_ForEachPayload_Args*) -> PJRT_Error* {
        return nullptr;
      };
      api.PJRT_Event_OnReady = +[](PJRT_Event_OnReady_Args* a) -> PJRT_Error* {
        // Move out onto the stack first: synchronous `cb` invokes
        // `PJRT_Event_Destroy(a->event)` before `OnReady` returns.
        xla::Future<> fut =
            std::move(*reinterpret_cast<xla::Future<>*>(a->event));
        std::move(fut).OnReady(
            [cb = a->callback, arg = a->user_arg](absl::Status s) {
              PJRT_Error* err =
                  s.ok() ? nullptr
                         : reinterpret_cast<PJRT_Error*>(new absl::Status(s));
              cb(err, arg);
            });
        return nullptr;
      };
      api.PJRT_Event_Destroy = +[](PJRT_Event_Destroy_Args* a) -> PJRT_Error* {
        delete reinterpret_cast<xla::Future<>*>(a->event);
        return nullptr;
      };
      return api;
    }();
    static const PJRT_RawBuffer_Extension kExt = [] {
      PJRT_RawBuffer_Extension ext{};
      ext.base.struct_size = PJRT_RawBuffer_Extension_STRUCT_SIZE;
      ext.base.type = PJRT_Extension_Type_RawBuffer;
      ext.PJRT_RawBuffer_Destroy =
          +[](PJRT_RawBuffer_Destroy_Args* a) -> PJRT_Error* {
        delete reinterpret_cast<std::shared_ptr<GatedRawBuffer>*>(a->buffer);
        return nullptr;
      };
      ext.PJRT_RawBuffer_GetOnDeviceSizeInBytes =
          +[](PJRT_RawBuffer_GetOnDeviceSizeInBytes_Args* a) -> PJRT_Error* {
        a->on_device_size_in_bytes =
            Unwrap(a->buffer)->GetOnDeviceSizeInBytes();
        return nullptr;
      };
      ext.PJRT_RawBuffer_CopyRawHostToDevice =
          +[](PJRT_RawBuffer_CopyRawHostToDevice_Args* a) -> PJRT_Error* {
        a->event = reinterpret_cast<PJRT_Event*>(
            new xla::Future<>(Unwrap(a->buffer)->CopyRawHostToDevice(
                a->src, a->offset, a->transfer_size)));
        return nullptr;
      };
      ext.PJRT_RawBuffer_CopyRawDeviceToHost =
          +[](PJRT_RawBuffer_CopyRawDeviceToHost_Args* a) -> PJRT_Error* {
        a->event = reinterpret_cast<PJRT_Event*>(
            new xla::Future<>(Unwrap(a->buffer)->CopyRawDeviceToHost(
                a->dst, a->offset, a->transfer_size)));
        return nullptr;
      };
      return ext;
    }();
    raiden::RaidenBufferHandle result;
    result.shape = shape;
    result.is_common_buffer = false;
    result.c_raw_buffer = reinterpret_cast<PJRT_RawBuffer*>(
        new std::shared_ptr<GatedRawBuffer>(raw));
    result.c_hold = std::make_shared<raiden::RawBufferHolder>(
        &kApi, &kExt, result.c_raw_buffer);
    return result;
  }

  static raiden::RaidenBufferHandle MakeU8Handle(
      const std::shared_ptr<GatedRawBuffer>& raw) {
    return MakeHandle(
        raw,
        xla::ShapeUtil::MakeShape(
            xla::U8, {static_cast<int64_t>(raw->GetOnDeviceSizeInBytes())}));
  }

 private:
  static const std::shared_ptr<GatedRawBuffer>& Unwrap(PJRT_RawBuffer* buf) {
    return *reinterpret_cast<std::shared_ptr<GatedRawBuffer>*>(buf);
  }

  mutable absl::Mutex mu_;
  std::vector<uint8_t> data_ ABSL_GUARDED_BY(mu_);
  xla::Future<> next_d2h_gate_ ABSL_GUARDED_BY(mu_);
  std::shared_ptr<absl::Notification> next_d2h_started_ ABSL_GUARDED_BY(mu_);
  xla::Future<> next_h2d_gate_ ABSL_GUARDED_BY(mu_);
  std::shared_ptr<absl::Notification> next_h2d_started_ ABSL_GUARDED_BY(mu_);
  std::function<void()> next_h2d_on_issue_ ABSL_GUARDED_BY(mu_);
  size_t d2h_calls_ ABSL_GUARDED_BY(mu_) = 0;
  std::shared_ptr<int> lifetime_token_;
};

class LayerNotifyingSynchronizer : public WeightSynchronizerBase {
 public:
  static absl::StatusOr<std::unique_ptr<LayerNotifyingSynchronizer>> CreateCpu(
      size_t num_layers, size_t slice_byte_size) {
    std::vector<size_t> sizes(num_layers, slice_byte_size);
    auto ws = absl::WrapUnique(new LayerNotifyingSynchronizer(sizes));
    ABSL_RETURN_IF_ERROR(ws->InitHostBuffers(sizes, std::nullopt));
    return ws;
  }

  absl::Status OnLayerDataReceived(size_t layer_idx, uint64_t uuid) override {
    absl::Status s =
        WeightSynchronizerBase::OnLayerDataReceived(layer_idx, uuid);
    if (layer_idx < layer_count_ && !received_[layer_idx].HasBeenNotified()) {
      received_[layer_idx].Notify();
    }
    return s;
  }

  absl::Notification& layer_received(size_t layer_idx) {
    return received_[layer_idx];
  }

 private:
  explicit LayerNotifyingSynchronizer(const std::vector<size_t>& sizes)
      : WeightSynchronizerBase(sizes.size(), 1, sizes, 0, 1, std::nullopt, {},
                               false),
        layer_count_(sizes.size()),
        received_(std::make_unique<absl::Notification[]>(sizes.size())) {}
  size_t layer_count_;
  std::unique_ptr<absl::Notification[]> received_;
};

tpu_sync::rpc::StartTransferRequest MakeSimplePushRequest(
    uint64_t uuid, bool skip_d2h, const WeightSynchronizerBase& dest,
    size_t num_layers, size_t layer_bytes,
    std::optional<bool> skip_tiling_all = std::nullopt) {
  const std::string peer = absl::StrCat("127.0.0.1:", *dest.local_port());
  tpu_sync::rpc::StartTransferRequest request;
  request.set_uuid(uuid);
  request.set_is_sender(true);
  request.set_skip_d2h(skip_d2h);
  auto& schedule = (*request.mutable_shard_push_schedules())[0];
  for (size_t l = 0; l < num_layers; ++l) {
    auto* entry = schedule.add_entries();
    entry->set_dst_peer(peer);
    entry->set_dst_shard_idx(0);
    entry->set_size_bytes(layer_bytes);
    entry->set_count(1);
    entry->set_layer_idx(static_cast<int32_t>(l));
    if (skip_tiling_all.has_value()) {
      (*request.mutable_skip_tiling())[static_cast<int32_t>(l)] =
          *skip_tiling_all;
    }
  }
  return request;
}

absl::StatusOr<std::unique_ptr<WeightSynchronizerBase>> CreateGatedSource(
    const std::vector<std::vector<raiden::RaidenBufferHandle>>& handles,
    std::vector<std::string> layer_names = {}, int parallelism = 1) {
  return WeightSynchronizerBase::Create(handles, 0, std::nullopt, false,
                                        parallelism, std::nullopt, std::nullopt,
                                        std::move(layer_names), false);
}

absl::StatusOr<std::unique_ptr<WeightSynchronizerBase>> CreateU8Source(
    absl::Span<const std::shared_ptr<GatedRawBuffer>> raws,
    std::vector<std::string> layer_names = {}, int parallelism = 1) {
  std::vector<std::vector<raiden::RaidenBufferHandle>> handles;
  for (const auto& r : raws)
    handles.push_back({GatedRawBuffer::MakeU8Handle(r)});
  return CreateGatedSource(handles, std::move(layer_names), parallelism);
}

void ExpectErr(const absl::Status& s, absl::StatusCode code,
               absl::Span<const absl::string_view> substrs) {
  EXPECT_EQ(s.code(), code) << s;
  for (absl::string_view sub : substrs) {
    EXPECT_TRUE(absl::StrContains(s.message(), sub)) << s;
  }
}

std::vector<uint8_t> ReadHostLayerBytes(const WeightSynchronizerBase& ws,
                                        size_t layer_idx, size_t bytes) {
  absl::StatusOr<absl::Span<const uint8_t>> buf =
      ws.GetHostBufferWithLocalIndex(layer_idx, 0).Await();
  EXPECT_TRUE(buf.ok()) << buf.status();
  if (!buf.ok()) return {};
  return std::vector<uint8_t>(buf->data(),
                              buf->data() + std::min(bytes, buf->size()));
}

std::future<absl::Status> PushAsync(WeightSynchronizerBase& ws,
                                    tpu_sync::rpc::StartTransferRequest req) {
  return std::async(std::launch::async, [&ws, req = std::move(req)]() {
    return ws.PushWeightsResharded(req);
  });
}

xla::Shape MakeTiledF32Shape() {
  return xla::ShapeUtil::MakeShapeWithDenseLayout(
      xla::F32, {16, 256}, /*minor_to_major=*/{1, 0}, {xla::Tile({8, 128})});
}

std::vector<uint8_t> MakeTiledPatternBytes(size_t bytes, uint8_t mul) {
  std::vector<uint8_t> out(bytes);
  for (size_t i = 0; i < bytes; ++i) {
    out[i] = static_cast<uint8_t>(((i ^ (i >> 8)) * mul + 11) & 0xFF);
  }
  return out;
}

TEST_F(WeightSynchronizerTest,
       ExplicitD2hSkipD2hPushStreamsPerLayerWithoutSendingUnstagedBytes) {
  constexpr size_t kNumLayers = 2;
  constexpr size_t kBytes = 4096;
  auto raw0 = GatedRawBuffer::Filled(kBytes, 0xA1);
  auto raw1 = GatedRawBuffer::Filled(kBytes, 0xB2);
  TF_ASSERT_OK_AND_ASSIGN(auto source,
                       CreateU8Source({raw0, raw1}, {"layer_0", "layer_1"}));
  TF_ASSERT_OK_AND_ASSIGN(
      auto dest, LayerNotifyingSynchronizer::CreateCpu(kNumLayers, kBytes));
  auto g0 = raw0->ArmGate();
  auto g1 = raw1->ArmGate();
  TF_ASSERT_OK_AND_ASSIGN(auto d2h_future, source->D2h());
  EXPECT_FALSE(d2h_future.IsReady());

  constexpr uint64_t kUuid = 92001;
  ABSL_ASSERT_OK(dest->RegisterExpectedLayerChunks(kUuid, {{0, 1}, {1, 1}}));
  ABSL_ASSERT_OK(dest->RegisterExpectedChunks(kUuid, 2));
  auto push_future = PushAsync(
      *source, MakeSimplePushRequest(kUuid, true, *dest, kNumLayers, kBytes));
  g0.started->WaitForNotification();
  g1.started->WaitForNotification();
  EXPECT_FALSE(dest->layer_received(0).HasBeenNotified());
  EXPECT_FALSE(dest->layer_received(1).HasBeenNotified());
  EXPECT_EQ(ReadHostLayerBytes(*dest, 0, kBytes),
            std::vector<uint8_t>(kBytes, 0));

  // Release layer 0 only: H2H streams layer 0 while layer 1's D2H stays gated.
  g0.promise.Set(absl::OkStatus());
  ASSERT_TRUE(dest->layer_received(0).WaitForNotificationWithTimeout(
      absl::Seconds(10)));
  EXPECT_FALSE(d2h_future.IsReady());
  EXPECT_FALSE(dest->layer_received(1).HasBeenNotified());
  EXPECT_EQ(ReadHostLayerBytes(*dest, 0, kBytes),
            std::vector<uint8_t>(kBytes, 0xA1));
  EXPECT_EQ(ReadHostLayerBytes(*dest, 1, kBytes),
            std::vector<uint8_t>(kBytes, 0));
  g1.promise.Set(absl::OkStatus());
  ABSL_ASSERT_OK(push_future.get());
  ABSL_ASSERT_OK(d2h_future.Await());
  ABSL_ASSERT_OK(dest->WaitForTransferCompletion(kUuid));
  EXPECT_EQ(ReadHostLayerBytes(*dest, 1, kBytes),
            std::vector<uint8_t>(kBytes, 0xB2));
}

TEST_F(WeightSynchronizerTest,
       ExplicitD2hErrorPropagatesToFuturePushWaitAndH2d) {
  constexpr size_t kNumLayers = 2;
  constexpr size_t kBytes = 2048;
  auto raw0 = GatedRawBuffer::Filled(kBytes, 0x33);
  auto raw1 = GatedRawBuffer::Filled(kBytes, 0x44);
  TF_ASSERT_OK_AND_ASSIGN(auto source, CreateU8Source({raw0, raw1}));
  TF_ASSERT_OK_AND_ASSIGN(
      auto dest, WeightSynchronizerBase::Create(kNumLayers, 1, kBytes, 0));
  auto g0 = raw0->ArmGate();
  auto g1 = raw1->ArmGate();
  TF_ASSERT_OK_AND_ASSIGN(auto d2h_future, source->D2h());
  g0.promise.Set(absl::OkStatus());
  constexpr absl::string_view kErr = "simulated_d2h_dma_failure_layer_1";
  g1.promise.Set(absl::UnavailableError(kErr));
  ExpectErr(d2h_future.Await(), absl::StatusCode::kUnavailable, {kErr});
  TF_ASSERT_OK_AND_ASSIGN(
      absl::Span<const uint8_t> buf0,
      std::as_const(*source).GetHostBufferWithLocalIndex(0, 0).Await());
  EXPECT_EQ(buf0.size(), kBytes);
  EXPECT_EQ(buf0.front(), 0x33);
  ExpectErr(
      std::as_const(*source).GetHostBufferWithLocalIndex(1, 0).Await().status(),
      absl::StatusCode::kUnavailable, {kErr});
  ExpectErr(source->GetHostBufferWithLocalIndex(1, 0).Await().status(),
            absl::StatusCode::kUnavailable, {kErr});
  ExpectErr(
      std::as_const(*source).GetHostBufferWithLocalIndex(2, 0).Await().status(),
      absl::StatusCode::kOutOfRange, {"layer_idx=2", "num_layers=2"});
  ExpectErr(source->H2d().status(), absl::StatusCode::kUnavailable, {kErr});
  ExpectErr(source->PushWeightsResharded(
                MakeSimplePushRequest(92002, true, *dest, kNumLayers, kBytes)),
            absl::StatusCode::kUnavailable, {kErr});

  // Positive recovery: a clean D2h() restores
  // GetHostBufferWithLocalIndex/H2d/push.
  TF_ASSERT_OK_AND_ASSIGN(auto recovery_d2h, source->D2h());
  ABSL_ASSERT_OK(recovery_d2h.Await());
  ABSL_EXPECT_OK(
      std::as_const(*source).GetHostBufferWithLocalIndex(1, 0).Await());
  TF_ASSERT_OK_AND_ASSIGN(auto recovery_h2d, source->H2d());
  ABSL_ASSERT_OK(recovery_h2d.Await());
  ABSL_ASSERT_OK(dest->RegisterExpectedChunks(92003, 2));
  ABSL_ASSERT_OK(source->PushWeightsResharded(
      MakeSimplePushRequest(92003, true, *dest, kNumLayers, kBytes)));
  ABSL_ASSERT_OK(dest->WaitForTransferCompletion(92003));
  EXPECT_EQ(ReadHostLayerBytes(*dest, 1, kBytes),
            std::vector<uint8_t>(kBytes, 0x44));
}

TEST_F(
    WeightSynchronizerTest,
    ExplicitD2hSkipTilingMismatchRestagesWhenBoundAndFailsLoudlyWhenUnbound) {
  const xla::Shape tiled_shape = MakeTiledF32Shape();
  const size_t kBytes = xla::ShapeUtil::ByteSizeOf(tiled_shape);
  ASSERT_EQ(kBytes, 16384u);
  const auto device_tiled_bytes = MakeTiledPatternBytes(kBytes, 37);
  auto raw = std::make_shared<GatedRawBuffer>(device_tiled_bytes);
  auto handle = GatedRawBuffer::MakeHandle(raw, tiled_shape);
  TF_ASSERT_OK_AND_ASSIGN(
      auto source, CreateGatedSource({{handle}}, {"transformer.layer_0.attn"}));
  TF_ASSERT_OK_AND_ASSIGN(auto dest,
                       WeightSynchronizerBase::Create(1, 1, kBytes, 0));
  TF_ASSERT_OK_AND_ASSIGN(auto d2h_bound, source->D2h());
  ABSL_ASSERT_OK(d2h_bound.Await());
  ASSERT_NE(ReadHostLayerBytes(*source, 0, kBytes), device_tiled_bytes);

  // Case 1: Bound weights re-stage automatically on skip_tiling=true plan.
  ABSL_ASSERT_OK(dest->RegisterExpectedChunks(92010, 1));
  ABSL_ASSERT_OK(source->PushWeightsResharded(
      MakeSimplePushRequest(92010, true, *dest, 1, kBytes, true)));
  ABSL_ASSERT_OK(dest->WaitForTransferCompletion(92010));
  EXPECT_EQ(ReadHostLayerBytes(*dest, 0, kBytes), device_tiled_bytes);

  // Case 2: Unbinding before a mismatched skip_tiling=true plan fails loudly.
  ABSL_ASSERT_OK(source->BindWeights({{handle}}));
  source->SetSkipTiling(false);
  TF_ASSERT_OK_AND_ASSIGN(auto d2h_unbound, source->D2h());
  ABSL_ASSERT_OK(d2h_unbound.Await());
  source->UnbindWeights();
  ExpectErr(source->PushWeightsResharded(
                MakeSimplePushRequest(92011, true, *dest, 1, kBytes, true)),
            absl::StatusCode::kFailedPrecondition,
            {"transformer.layer_0.attn", "uuid=92011", "skip_tiling=false",
             "skip_tiling=true", "skip_d2h=false"});
}

TEST_F(WeightSynchronizerTest,
       ExplicitD2hReleasesDeviceHoldsWhileFutureRemainsAlive) {
  // Case 1: Untiled U8[4096], normal verl order (await D2H -> UnbindWeights()).
  {
    auto token = std::make_shared<int>(7);
    std::weak_ptr<int> weak_token = token;
    auto raw = GatedRawBuffer::Filled(4096, 0x7E, std::move(token));
    TF_ASSERT_OK_AND_ASSIGN(auto source, CreateU8Source({raw}));
    auto gate = raw->ArmGate();
    raw.reset();
    ASSERT_FALSE(weak_token.expired());
    TF_ASSERT_OK_AND_ASSIGN(auto d2h_future, source->D2h());
    EXPECT_TRUE(d2h_future.holds.empty());
    EXPECT_EQ(d2h_future.keep_alive, nullptr);
    gate.started->WaitForNotification();
    gate.promise.Set(absl::OkStatus());
    ABSL_ASSERT_OK(d2h_future.Await());
    EXPECT_FALSE(weak_token.expired());
    source->UnbindWeights();
    EXPECT_TRUE(weak_token.expired());
    EXPECT_TRUE(d2h_future.IsReady());
  }
  // Case 2: Tiled F32[16,256] ({8,128} tile) with UnbindWeights() called while
  // D2H+detile is still gated: buffer stays pinned until completion, then
  // drops.
  {
    const xla::Shape tiled_shape = MakeTiledF32Shape();
    const size_t kBytes = xla::ShapeUtil::ByteSizeOf(tiled_shape);
    const auto tiled_bytes = MakeTiledPatternBytes(kBytes, 29);
    auto token = std::make_shared<int>(9);
    std::weak_ptr<int> weak_token = token;
    auto raw = std::make_shared<GatedRawBuffer>(tiled_bytes, std::move(token));
    TF_ASSERT_OK_AND_ASSIGN(
        auto source,
        CreateGatedSource({{GatedRawBuffer::MakeHandle(raw, tiled_shape)}}));
    auto gate = raw->ArmGate();
    raw.reset();
    TF_ASSERT_OK_AND_ASSIGN(auto tiled_fut, source->D2h());
    gate.started->WaitForNotification();
    source->UnbindWeights();
    EXPECT_FALSE(weak_token.expired());
    gate.promise.Set(absl::OkStatus());
    ABSL_ASSERT_OK(tiled_fut.Await());
    EXPECT_TRUE(weak_token.expired());
    EXPECT_TRUE(tiled_fut.IsReady());
    EXPECT_NE(ReadHostLayerBytes(*source, 0, kBytes), tiled_bytes);
  }
}

TEST_F(WeightSynchronizerTest,
       SecondD2hInPushD2hAndGetHostBufferWaitForInFlightExplicitD2h) {
  constexpr size_t kBytes = 4096;
  auto raw = GatedRawBuffer::Filled(kBytes, 0x11);
  TF_ASSERT_OK_AND_ASSIGN(auto source, CreateU8Source({raw}));
  TF_ASSERT_OK_AND_ASSIGN(auto dest,
                       WeightSynchronizerBase::Create(1, 1, kBytes, 0));
  // Part 1a: GetHostBufferWithLocalIndex() waits for an in-flight explicit
  // D2h() before resolving.
  auto g1 = raw->ArmGate();
  TF_ASSERT_OK_AND_ASSIGN(auto first_d2h, source->D2h());
  g1.started->WaitForNotification();
  EXPECT_EQ(raw->d2h_call_count(), 1u);
  xla::Future<absl::Span<const uint8_t>> host_buf_future =
      std::as_const(*source).GetHostBufferWithLocalIndex(0, 0);
  EXPECT_FALSE(host_buf_future.IsReady());
  g1.promise.Set(absl::OkStatus());
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> buf, host_buf_future.Await());
  EXPECT_EQ(buf[0], 0x11);
  ABSL_ASSERT_OK(first_d2h.Await());

  // Part 1b: A second explicit D2h() serializes behind the in-flight D2h().
  raw->Fill(0x22);
  auto g2 = raw->ArmGate();
  TF_ASSERT_OK_AND_ASSIGN(auto second_d2h, source->D2h());
  g2.started->WaitForNotification();
  EXPECT_EQ(raw->d2h_call_count(), 2u);
  raw->Fill(0x33);
  absl::Notification third_d2h_returned;
  auto third_d2h_done = std::async(std::launch::async, [&]() -> absl::Status {
    ABSL_ASSIGN_OR_RETURN(auto f3, source->D2h());
    third_d2h_returned.Notify();
    return f3.Await();
  });
  EXPECT_FALSE(third_d2h_returned.WaitForNotificationWithTimeout(
      absl::Milliseconds(50)));
  EXPECT_EQ(raw->d2h_call_count(), 2u);
  g2.promise.Set(absl::OkStatus());
  ABSL_ASSERT_OK(second_d2h.Await());
  ABSL_ASSERT_OK(third_d2h_done.get());
  EXPECT_EQ(raw->d2h_call_count(), 3u);
  TF_ASSERT_OK_AND_ASSIGN(
      absl::Span<const uint8_t> after_d2h,
      std::as_const(*source).GetHostBufferWithLocalIndex(0, 0).Await());
  EXPECT_EQ(after_d2h[0], 0x33);

  // Part 2: In-push D2H (skip_d2h=false) and unawaited D2h() + BindWeights()
  // serialize behind explicit D2h().
  auto g4 = raw->ArmGate();
  TF_ASSERT_OK_AND_ASSIGN(auto fourth_d2h, source->D2h());
  g4.started->WaitForNotification();
  EXPECT_EQ(raw->d2h_call_count(), 4u);
  raw->Fill(0x55);
  constexpr uint64_t kInPushUuid = 92020;
  ABSL_ASSERT_OK(dest->RegisterExpectedChunks(kInPushUuid, 1));
  auto in_push_req =
      MakeSimplePushRequest(kInPushUuid, false, *dest, 1, kBytes);
  absl::Notification in_push_finished;
  auto in_push_done = std::async(std::launch::async, [&]() {
    absl::Status s = source->PushWeightsResharded(in_push_req);
    in_push_finished.Notify();
    return s;
  });
  EXPECT_FALSE(
      in_push_finished.WaitForNotificationWithTimeout(absl::Milliseconds(50)));
  EXPECT_EQ(raw->d2h_call_count(), 4u);
  g4.promise.Set(absl::OkStatus());
  ABSL_ASSERT_OK(fourth_d2h.Await());
  ABSL_ASSERT_OK(in_push_done.get());
  ABSL_ASSERT_OK(dest->WaitForTransferCompletion(kInPushUuid));
  EXPECT_EQ(raw->d2h_call_count(), 5u);
  TF_ASSERT_OK_AND_ASSIGN(
      absl::Span<const uint8_t> after_push,
      std::as_const(*dest).GetHostBufferWithLocalIndex(0, 0).Await());
  EXPECT_EQ(after_push[0], 0x55);
  // Dropping the returned future without awaiting is still awaited by rebind.
  (void)source->D2h();
  ABSL_ASSERT_OK(source->BindWeights({{GatedRawBuffer::MakeU8Handle(raw)}}));
}

TEST_F(WeightSynchronizerTest, PreTiledRelayAndActivePushGuards) {
  constexpr size_t kNumLayers = 2;
  constexpr size_t kBytes = 4096;
  auto raw0 = GatedRawBuffer::Filled(kBytes, 0x11);
  auto raw1 = GatedRawBuffer::Filled(kBytes, 0x22);
  auto h0 = GatedRawBuffer::MakeU8Handle(raw0);
  auto h1 = GatedRawBuffer::MakeU8Handle(raw1);
  TF_ASSERT_OK_AND_ASSIGN(auto relay, CreateGatedSource({{h0}, {h1}}));
  TF_ASSERT_OK_AND_ASSIGN(
      auto dest, LayerNotifyingSynchronizer::CreateCpu(kNumLayers, kBytes));
  TF_ASSERT_OK_AND_ASSIGN(auto init_d2h, relay->D2h());
  ABSL_ASSERT_OK(init_d2h.Await());
  EXPECT_EQ(raw0->d2h_call_count(), 1u);

  // Arm `relay` as a PRE_TILED relay with planned skip_tiling=true: layer 0
  // exercises the PRE_TILED PushWeightsResharded gate directly; layer 1 parks
  // on tile_ready[1] so active_h2h_pushes=1 is deterministic.
  constexpr uint64_t kRelayUuid = 92500;
  ABSL_ASSERT_OK(
      dest->RegisterExpectedLayerChunks(kRelayUuid, {{0, 1}, {1, 1}}));
  ABSL_ASSERT_OK(dest->RegisterExpectedChunks(kRelayUuid, 2));
  auto relay_req =
      MakeSimplePushRequest(kRelayUuid, true, *dest, kNumLayers, kBytes, true);
  relay_req.set_host_tiling_mode(tpu_sync::rpc::HOST_TILING_MODE_PRE_TILED);
  auto recv_req = relay_req;
  recv_req.set_is_sender(false);
  relay->StoreSkipTiling(kRelayUuid, recv_req);
  relay->StoreSkipTiling(kRelayUuid, relay_req);
  ABSL_ASSERT_OK(relay->RegisterExpectedLayerChunks(kRelayUuid, {{1, 1}}));
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> relay_l0_buf,
                       relay->GetHostBuffer(0, 0));
  std::memset(relay_l0_buf.data(), 0xC1, kBytes);
  auto push_fut = PushAsync(*relay, relay_req);
  ASSERT_TRUE(dest->layer_received(0).WaitForNotificationWithTimeout(
      absl::Seconds(10)));
  EXPECT_EQ(raw0->d2h_call_count(), 1u);
  EXPECT_EQ(ReadHostLayerBytes(*dest, 0, kBytes),
            std::vector<uint8_t>(kBytes, 0xC1));
  ExpectErr(relay->D2h().status(), absl::StatusCode::kFailedPrecondition,
            {"active_h2h_pushes=1",
             "await the in-flight transfer before bind_weights()/d2h()"});
  ExpectErr(relay->BindWeights({{h0}, {h1}}),
            absl::StatusCode::kFailedPrecondition, {"active_h2h_pushes=1"});
  ABSL_EXPECT_OK(relay->BindWeights({}));
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> relay_l1_buf,
                       relay->GetHostBuffer(1, 0));
  std::memset(relay_l1_buf.data(), 0xD2, kBytes);
  ABSL_ASSERT_OK(relay->OnLayerDataReceived(1, kRelayUuid));
  ABSL_ASSERT_OK(relay->OnDataReceived(kRelayUuid));
  ABSL_ASSERT_OK(push_fut.get());
  ABSL_ASSERT_OK(dest->WaitForTransferCompletion(kRelayUuid));
  EXPECT_EQ(ReadHostLayerBytes(*dest, 1, kBytes),
            std::vector<uint8_t>(kBytes, 0xD2));

  ABSL_ASSERT_OK(relay->BindWeights({{h0}, {h1}}));
  relay->SetSkipTiling(false);
  TF_ASSERT_OK_AND_ASSIGN(auto post_d2h, relay->D2h());
  ABSL_ASSERT_OK(post_d2h.Await());
  ABSL_ASSERT_OK(relay->RegisterExpectedChunks(92501, 1));
  relay->UnbindWeights();
  ABSL_ASSERT_OK(dest->RegisterExpectedChunks(92502, 2));
  ABSL_ASSERT_OK(relay->PushWeightsResharded(
      MakeSimplePushRequest(92502, true, *dest, kNumLayers, kBytes, true)));
  ABSL_ASSERT_OK(dest->WaitForTransferCompletion(92502));
}

TEST_F(WeightSynchronizerTest,
       ConcurrentUnbindDuringSkipD2hPushIsDataRaceFree) {
  constexpr size_t kNumLayers = 2;
  constexpr size_t kBytes = 16384;
  auto raw0 = GatedRawBuffer::Filled(kBytes, 0x10);
  auto raw1 = GatedRawBuffer::Filled(kBytes, 0x20);
  auto h0 = GatedRawBuffer::MakeU8Handle(raw0);
  auto h1 = GatedRawBuffer::MakeU8Handle(raw1);
  TF_ASSERT_OK_AND_ASSIGN(auto source,
                       CreateGatedSource({{h0}, {h1}}, {}, /*parallelism=*/2));
  TF_ASSERT_OK_AND_ASSIGN(
      auto dest, WeightSynchronizerBase::Create(kNumLayers, 1, kBytes, 0));
  source->SetTestOnlyRateLimiters(
      std::make_shared<peregrine::v1::TestOnlyRateLimiter>(8 * 1024 * 1024),
      nullptr);

  for (int iter = 0; iter < 8; ++iter) {
    const uint8_t v0 = static_cast<uint8_t>(0x30 + iter);
    const uint8_t v1 = static_cast<uint8_t>(0x80 + iter);
    raw0->Fill(v0);
    raw1->Fill(v1);
    ABSL_ASSERT_OK(source->BindWeights({{h0}, {h1}}));

    const uint64_t uuid = 93000 + static_cast<uint64_t>(iter);
    ABSL_ASSERT_OK(dest->RegisterExpectedChunks(uuid, kNumLayers));
    TF_ASSERT_OK_AND_ASSIGN(auto d2h_fut, source->D2h());
    auto push_fut = PushAsync(
        *source, MakeSimplePushRequest(uuid, true, *dest, kNumLayers, kBytes));

    ABSL_ASSERT_OK(d2h_fut.Await());
    source->UnbindWeights();
    ABSL_ASSERT_OK(push_fut.get());
    ABSL_ASSERT_OK(dest->WaitForTransferCompletion(uuid));
    TF_ASSERT_OK_AND_ASSIGN(
        absl::Span<const uint8_t> dst0,
        std::as_const(*dest).GetHostBufferWithLocalIndex(0, 0).Await());
    TF_ASSERT_OK_AND_ASSIGN(
        absl::Span<const uint8_t> dst1,
        std::as_const(*dest).GetHostBufferWithLocalIndex(1, 0).Await());
    EXPECT_EQ(dst0[0], v0);
    EXPECT_EQ(dst1[0], v1);
  }
}

// ---------------------------------------------------------------------------
// Delta weight sync, receiving side.
// ---------------------------------------------------------------------------

// A receiver with two weight layers on the CPU PJRT client:
// - layer 0, delta-encoded: 1-byte elements, this device's slice
//   [4, 16, 32] of a tensor [8, 16, 32] that the sender splits into 2 x 4 x 1
//   shards of [4, 4, 32]; device layout (8,16)(4,1), so staging is tiled.
// - layer 1, not delta-encoded: F32 [8, 8], device layout (4,4).
// Layer 2 is the patch layer of layer 0: four segments, one per sender shard
// of the slice.
class DeltaReceiver {
 public:
  static constexpr size_t kWeightBytes = 4 * 16 * 32;
  static constexpr size_t kGlobalBytes = 8 * 16 * 32;
  static constexpr size_t kDenseFloats = 64;
  static constexpr uint32_t kCapacity = 64;
  static constexpr size_t kSegments = 4;
  static constexpr size_t kSourceElements = 4 * 4 * 32;
  static constexpr size_t kPatchLayer = 2;

  // Null on failure, which is reported as a test failure.
  static std::unique_ptr<DeltaReceiver> Create(xla::PjRtClient* client,
                                               bool auto_h2d) {
    auto receiver = absl::WrapUnique(new DeltaReceiver());
    absl::StatusOr<xla::PjRtMemorySpace*> memory_space =
        client->addressable_devices()[0]->default_memory_space();
    if (!memory_space.ok()) {
      ADD_FAILURE() << memory_space.status();
      return nullptr;
    }
    std::vector<int8_t> zero_weight(kWeightBytes, 0);
    std::vector<float> zero_dense(kDenseFloats, 0.0f);
    absl::StatusOr<std::unique_ptr<xla::PjRtBuffer>> weight_buffer =
        client->BufferFromHostBuffer(
            zero_weight.data(), xla::PrimitiveType::S8, {4, 16, 32},
            /*byte_strides=*/std::nullopt,
            xla::PjRtClient::HostBufferSemantics::
                kImmutableUntilTransferCompletes,
            /*on_done_with_host_buffer=*/nullptr, *memory_space,
            /*device_layout=*/nullptr);
    absl::StatusOr<std::unique_ptr<xla::PjRtBuffer>> dense_buffer =
        client->BufferFromHostBuffer(
            zero_dense.data(), xla::PrimitiveType::F32, {8, 8},
            /*byte_strides=*/std::nullopt,
            xla::PjRtClient::HostBufferSemantics::
                kImmutableUntilTransferCompletes,
            /*on_done_with_host_buffer=*/nullptr, *memory_space,
            /*device_layout=*/nullptr);
    if (!weight_buffer.ok() || !dense_buffer.ok()) {
      ADD_FAILURE() << weight_buffer.status() << " " << dense_buffer.status();
      return nullptr;
    }
    receiver->weight_buffer_ = *std::move(weight_buffer);
    receiver->dense_buffer_ = *std::move(dense_buffer);
    absl::StatusOr<raiden::RaidenBufferHandle> weight_handle =
        raiden::RaidenBufferHandle::Acquire(receiver->weight_buffer_.get());
    absl::StatusOr<raiden::RaidenBufferHandle> dense_handle =
        raiden::RaidenBufferHandle::Acquire(receiver->dense_buffer_.get());
    if (!weight_handle.ok() || !dense_handle.ok()) {
      ADD_FAILURE() << weight_handle.status() << " " << dense_handle.status();
      return nullptr;
    }
    weight_handle->shape = WeightShape();
    dense_handle->shape = xla::ShapeUtil::MakeShapeWithDenseLayout(
        xla::PrimitiveType::F32, {8, 8}, {1, 0}, {xla::Tile({4, 4})});
    receiver->weight_handle_ = *std::move(weight_handle);
    receiver->dense_handle_ = *std::move(dense_handle);

    absl::StatusOr<std::unique_ptr<WeightSynchronizerBase>> ws =
        WeightSynchronizerBase::CreateWithDelta(
            {{*receiver->weight_handle_}, {*receiver->dense_handle_}},
            Options(), /*local_port=*/0, /*unsafe_skip_buffer_lock=*/false,
            /*parallelism=*/4, /*listener_port=*/std::nullopt,
            /*bind_ip=*/std::nullopt,
            /*layer_names=*/std::vector<std::string>{}, auto_h2d);
    if (!ws.ok()) {
      ADD_FAILURE() << ws.status();
      return nullptr;
    }
    receiver->ws_ = *std::move(ws);
    return receiver;
  }

  static xla::Shape WeightShape() {
    return xla::ShapeUtil::MakeShapeWithDenseLayout(
        xla::PrimitiveType::S8, {4, 16, 32}, {2, 1, 0},
        {xla::Tile({8, 16}), xla::Tile({4, 1})});
  }

  static DeltaSyncOptions Options() {
    DeltaLayerOptions layer;
    layer.weight_layer_idx = 0;
    layer.patch_capacity = kCapacity;
    layer.global_dimensions = {8, 16, 32};
    layer.sender_shards_per_dimension = {2, 4, 1};
    layer.shard_boxes = {{.start = {4, 0, 0}, .size = {4, 16, 32}}};
    DeltaSyncOptions options;
    options.layers.push_back(std::move(layer));
    return options;
  }

  // This device's slice of `global`, a row-major [8, 16, 32] tensor.
  static std::vector<uint8_t> DeviceSlice(const std::vector<uint8_t>& global) {
    return std::vector<uint8_t>(global.begin() + kGlobalBytes / 2,
                                global.end());
  }

  // The bytes of sender shard `segment` (0..3) of this device's slice: rows
  // [4 * segment, 4 * segment + 4) of dimension 1.
  static std::vector<uint8_t> SenderShard(const std::vector<uint8_t>& global,
                                          size_t segment) {
    std::vector<uint8_t> bytes;
    bytes.reserve(kSourceElements);
    for (size_t a = 4; a < 8; ++a) {
      for (size_t b = 4 * segment; b < 4 * segment + 4; ++b) {
        for (size_t c = 0; c < 32; ++c) {
          bytes.push_back(global[(a * 16 + b) * 32 + c]);
        }
      }
    }
    return bytes;
  }

  // `logical` (this device's slice, row-major) in device layout.
  static std::vector<uint8_t> Tiled(const std::vector<uint8_t>& logical) {
    const xla::Shape shape = WeightShape();
    std::vector<uint8_t> tiled(kWeightBytes, 0);
    CHECK_OK(TileBuffer(logical.data(), tiled.data(), shape, shape.layout()));
    return tiled;
  }

  // Encodes the patches that turn `old_global` into `new_global`, as the
  // sender's four shards would, into the patch layer's staging.
  void WritePatches(const std::vector<uint8_t>& old_global,
                    const std::vector<uint8_t>& new_global,
                    std::optional<uint64_t> base_generation,
                    uint64_t new_generation) {
    absl::StatusOr<delta::SegmentLayout> layout = delta::SegmentLayout::Create(
        kSourceElements, /*element_size=*/1, kCapacity);
    ASSERT_OK(layout);
    absl::StatusOr<absl::Span<uint8_t>> patch_buffer =
        ws_->GetHostBuffer(kPatchLayer, 0);
    ASSERT_OK(patch_buffer);
    ASSERT_EQ(patch_buffer->size(),
              kSegments * layout->total_words() * sizeof(uint32_t));
    for (size_t j = 0; j < kSegments; ++j) {
      std::vector<uint8_t> staging = SenderShard(old_global, j);
      const std::vector<uint8_t> new_bytes = SenderShard(new_global, j);
      std::vector<uint32_t> segment(layout->total_words(), 0);
      ASSERT_OK(delta::EncodeSegment(*layout,
                                     {.base_generation = base_generation,
                                      .new_generation = new_generation},
                                     new_bytes, absl::MakeSpan(staging),
                                     absl::MakeSpan(segment)));
      std::memcpy(patch_buffer->data() +
                      j * layout->total_words() * sizeof(uint32_t),
                  segment.data(), segment.size() * sizeof(uint32_t));
    }
  }

  // The patch layer's staging as 32-bit words.
  absl::Span<uint32_t> PatchWords() {
    absl::StatusOr<absl::Span<uint8_t>> bytes =
        ws_->GetHostBuffer(kPatchLayer, 0);
    CHECK_OK(bytes);
    return absl::MakeSpan(reinterpret_cast<uint32_t*>(bytes->data()),
                          bytes->size() / sizeof(uint32_t));
  }

  // Delivers a FULL round `uuid`: both weight layers arrive in logical layout
  // and are handled in `tiling` mode. Returns OnDataReceived()'s status.
  absl::Status ReceiveFull(uint64_t uuid, const std::vector<uint8_t>& global,
                           const std::vector<float>& dense,
                           tpu_sync::rpc::HostTilingMode tiling) {
    const std::vector<uint8_t> slice = DeviceSlice(global);
    ABSL_ASSIGN_OR_RETURN(absl::Span<uint8_t> weight_buf,
                          ws_->GetHostBuffer(0, 0));
    ABSL_ASSIGN_OR_RETURN(absl::Span<uint8_t> dense_buf,
                          ws_->GetHostBuffer(1, 0));
    std::memcpy(weight_buf.data(), slice.data(), slice.size());
    std::memcpy(dense_buf.data(), dense.data(), dense.size() * sizeof(float));
    tpu_sync::rpc::StartTransferRequest request;
    request.set_host_tiling_mode(tiling);
    ws_->StoreSkipTiling(uuid, request);
    ABSL_RETURN_IF_ERROR(
        ws_->RegisterExpectedLayerChunks(uuid, {{0, 1}, {1, 1}}));
    ABSL_RETURN_IF_ERROR(ws_->OnLayerDataReceived(0, uuid));
    ABSL_RETURN_IF_ERROR(ws_->OnLayerDataReceived(1, uuid));
    return ws_->OnDataReceived(uuid);
  }

  // Delivers a DELTA round `uuid`: the patch layer, whose staging the caller
  // filled, and optionally layer 1 in full. Returns OnDataReceived()'s status.
  absl::Status ReceiveDelta(uint64_t uuid, const std::vector<float>* dense,
                            tpu_sync::rpc::HostTilingMode tiling) {
    absl::flat_hash_map<size_t, uint32_t> counts = {{kPatchLayer, 1}};
    if (dense != nullptr) {
      ABSL_ASSIGN_OR_RETURN(absl::Span<uint8_t> dense_buf,
                            ws_->GetHostBuffer(1, 0));
      std::memcpy(dense_buf.data(), dense->data(),
                  dense->size() * sizeof(float));
      counts[1] = 1;
    }
    tpu_sync::rpc::StartTransferRequest request;
    request.set_host_tiling_mode(tiling);
    ws_->StoreSkipTiling(uuid, request);
    ABSL_RETURN_IF_ERROR(ws_->RegisterExpectedLayerChunks(uuid, counts));
    ABSL_RETURN_IF_ERROR(ws_->OnLayerDataReceived(kPatchLayer, uuid));
    if (dense != nullptr) {
      ABSL_RETURN_IF_ERROR(ws_->OnLayerDataReceived(1, uuid));
    }
    return ws_->OnDataReceived(uuid);
  }

  std::vector<uint8_t> WeightStaging() {
    absl::StatusOr<absl::Span<uint8_t>> bytes = ws_->GetHostBuffer(0, 0);
    CHECK_OK(bytes);
    return std::vector<uint8_t>(bytes->begin(), bytes->begin() + kWeightBytes);
  }

  std::vector<uint8_t> WeightOnDevice() {
    std::vector<uint8_t> bytes(kWeightBytes, 0xEE);
    CHECK_OK(
        weight_handle_->CopyRawDeviceToHost(bytes.data(), 0, kWeightBytes)
            .Await());
    return bytes;
  }

  std::vector<float> DenseOnDevice() {
    std::vector<float> values(kDenseFloats, -1.0f);
    CHECK_OK(dense_handle_
                 ->CopyRawDeviceToHost(values.data(), 0,
                                       kDenseFloats * sizeof(float))
                 .Await());
    return values;
  }

  WeightSynchronizerBase& ws() { return *ws_; }
  const raiden::RaidenBufferHandle* weight_handle_for_test() const {
    return &*weight_handle_;
  }
  const raiden::RaidenBufferHandle* dense_handle_for_test() const {
    return &*dense_handle_;
  }

 private:
  DeltaReceiver() = default;

  std::unique_ptr<xla::PjRtBuffer> weight_buffer_;
  std::unique_ptr<xla::PjRtBuffer> dense_buffer_;
  std::optional<raiden::RaidenBufferHandle> weight_handle_;
  std::optional<raiden::RaidenBufferHandle> dense_handle_;
  std::unique_ptr<WeightSynchronizerBase> ws_;
};

// A [8, 16, 32] tensor of pseudo-random bytes.
std::vector<uint8_t> RandomGlobalWeights(uint32_t seed) {
  std::mt19937 generator(seed);
  std::vector<uint8_t> bytes(DeltaReceiver::kGlobalBytes);
  for (uint8_t& byte : bytes) {
    byte = static_cast<uint8_t>(generator());
  }
  return bytes;
}

// `weights` with `changes` bytes changed, spread over the whole tensor.
std::vector<uint8_t> ChangeWeights(std::vector<uint8_t> weights, size_t changes,
                                   uint32_t seed) {
  std::mt19937 generator(seed);
  for (size_t i = 0; i < changes; ++i) {
    weights[generator() % weights.size()] ^=
        static_cast<uint8_t>(1 + generator() % 255);
  }
  return weights;
}

// [8, 8] floats of the dense layer in logical order, and in the (4,4)-tiled
// order the device holds them in.
std::vector<float> DenseValues(float first) {
  std::vector<float> values(DeltaReceiver::kDenseFloats);
  std::iota(values.begin(), values.end(), first);
  return values;
}
std::vector<float> DenseTiled(const std::vector<float>& logical) {
  const xla::Shape shape = xla::ShapeUtil::MakeShapeWithDenseLayout(
      xla::PrimitiveType::F32, {8, 8}, {1, 0}, {xla::Tile({4, 4})});
  std::vector<float> tiled(logical.size());
  CHECK_OK(TileBuffer(reinterpret_cast<const uint8_t*>(logical.data()),
                      reinterpret_cast<uint8_t*>(tiled.data()), shape,
                      shape.layout()));
  return tiled;
}

std::unique_ptr<xla::PjRtClient> CpuClient() {
  absl::StatusOr<std::unique_ptr<xla::PjRtClient>> client =
      xla::GetXlaPjrtCpuClient(xla::CpuClientOptions());
  CHECK_OK(client);
  return *std::move(client);
}

constexpr tpu_sync::rpc::HostTilingMode kOnArrival =
    tpu_sync::rpc::HOST_TILING_MODE_ON_ARRIVAL;
constexpr tpu_sync::rpc::HostTilingMode kDeferred =
    tpu_sync::rpc::HOST_TILING_MODE_DEFERRED;

TEST_F(WeightSynchronizerTest, DeltaOffLeavesLayersAndRecordsUnchanged) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> ws,
                       WeightSynchronizerBase::Create(
                           /*num_layers=*/2, /*num_shards=*/1,
                           /*slice_byte_size=*/4096, /*local_port=*/0,
                           /*host_blocks_to_allocate=*/1));

  EXPECT_FALSE(ws->delta_enabled());
  EXPECT_EQ(ws->num_weight_layers(), 2);
  EXPECT_THAT(ws->delta_patch_layers(), ::testing::IsEmpty());
  ASSERT_OK(ws->RegisterExpectedLayerChunks(/*uuid=*/5, {{0, 1}, {1, 1}}));
  ASSERT_OK(ws->OnLayerDataReceived(0, /*uuid=*/5));
  ASSERT_OK(ws->OnLayerDataReceived(1, /*uuid=*/5));
  ASSERT_OK(ws->OnDataReceived(/*uuid=*/5));
  EXPECT_OK(ws->WaitForTransferCompletion(5));
  EXPECT_EQ(ws->StagingGeneration(0), 0);
}

TEST_F(WeightSynchronizerTest, DeltaCreateAppendsHostOnlyPatchLayer) {
  std::unique_ptr<xla::PjRtClient> client = CpuClient();
  std::unique_ptr<DeltaReceiver> receiver =
      DeltaReceiver::Create(client.get(), /*auto_h2d=*/true);
  ASSERT_NE(receiver, nullptr);
  WeightSynchronizerBase& ws = receiver->ws();

  EXPECT_TRUE(ws.delta_enabled());
  EXPECT_EQ(ws.num_weight_layers(), 2);
  EXPECT_EQ(ws.num_layers(), 3);
  const std::vector<DeltaPatchLayerInfo> patches = ws.delta_patch_layers();
  ASSERT_THAT(patches, ::testing::SizeIs(1));
  EXPECT_EQ(patches[0].patch_layer_idx, 2);
  EXPECT_EQ(patches[0].weight_layer_idx, 0);
  EXPECT_EQ(patches[0].patch_capacity, DeltaReceiver::kCapacity);
  // 16 header words, one directory word, and the entries.
  EXPECT_EQ(patches[0].segment_words, 16 + 1 + DeltaReceiver::kCapacity);
  EXPECT_THAT(patches[0].segments_per_shard, ::testing::ElementsAre(4));
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> patch_buffer,
                       ws.GetHostBuffer(DeltaReceiver::kPatchLayer, 0));
  EXPECT_EQ(patch_buffer.size(), 4 * patches[0].segment_words * 4);
  EXPECT_THAT(ws.layer_names(),
              ::testing::ElementsAre("weights_0", "weights_1",
                                     "delta_patch_0"));
}

TEST_F(WeightSynchronizerTest, DeltaCreateRejectsMalformedOptions) {
  std::unique_ptr<xla::PjRtClient> client = CpuClient();
  std::unique_ptr<DeltaReceiver> receiver =
      DeltaReceiver::Create(client.get(), /*auto_h2d=*/true);
  ASSERT_NE(receiver, nullptr);
  // Reuses the receiver's device buffers through fresh handles.
  auto create = [&](const DeltaSyncOptions& options) {
    return WeightSynchronizerBase::CreateWithDelta(
               {{*receiver->weight_handle_for_test()},
                {*receiver->dense_handle_for_test()}},
               options, /*local_port=*/0)
        .status();
  };
  DeltaSyncOptions zero_capacity = DeltaReceiver::Options();
  zero_capacity.layers[0].patch_capacity = 0;
  DeltaSyncOptions unknown_layer = DeltaReceiver::Options();
  unknown_layer.layers[0].weight_layer_idx = 2;
  DeltaSyncOptions repeated_layer = DeltaReceiver::Options();
  repeated_layer.layers.push_back(repeated_layer.layers[0]);
  DeltaSyncOptions four_byte_layer = DeltaReceiver::Options();
  four_byte_layer.layers[0].weight_layer_idx = 1;
  DeltaSyncOptions no_shard_box = DeltaReceiver::Options();
  no_shard_box.layers[0].shard_boxes.clear();
  DeltaSyncOptions wrong_box_size = DeltaReceiver::Options();
  wrong_box_size.layers[0].shard_boxes[0].size = {4, 8, 32};
  DeltaSyncOptions splits_sender_shard = DeltaReceiver::Options();
  splits_sender_shard.layers[0].sender_shards_per_dimension = {1, 4, 1};
  DeltaSyncOptions uneven_sender_shards = DeltaReceiver::Options();
  uneven_sender_shards.layers[0].sender_shards_per_dimension = {2, 3, 1};
  // Remainder shard [4, 9) lies outside this host's slice [0, 4), so all local
  // source boxes have size [4, 4, 32] even though global_dimensions[0] % 2 !=0.
  DeltaSyncOptions uneven_global_outside_slice = DeltaReceiver::Options();
  uneven_global_outside_slice.layers[0].global_dimensions = {9, 16, 32};
  uneven_global_outside_slice.layers[0].sender_shards_per_dimension = {2, 4, 1};
  uneven_global_outside_slice.layers[0].shard_boxes[0].start = {0, 0, 0};

  EXPECT_OK(create(DeltaReceiver::Options()));
  for (const DeltaSyncOptions& options :
       {zero_capacity, unknown_layer, repeated_layer, four_byte_layer,
        no_shard_box, wrong_box_size, splits_sender_shard, uneven_sender_shards,
        uneven_global_outside_slice}) {
    EXPECT_THAT(create(options),
                absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  }
  // Sub-byte element type (e.g. S4) is rejected without crashing.
  raiden::RaidenBufferHandle sub_byte_handle =
      *receiver->weight_handle_for_test();
  sub_byte_handle.shape = xla::ShapeUtil::MakeShapeWithDenseLayout(
      xla::PrimitiveType::S4, {4, 16, 32}, {2, 1, 0});
  EXPECT_THAT(WeightSynchronizerBase::CreateWithDelta(
                  {{sub_byte_handle}, {*receiver->dense_handle_for_test()}},
                  DeltaReceiver::Options(), /*local_port=*/0)
                  .status(),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  // More delta entries than weight layers is rejected upfront.
  DeltaSyncOptions too_many_layers = DeltaReceiver::Options();
  too_many_layers.layers.push_back(too_many_layers.layers[0]);
  too_many_layers.layers.push_back(too_many_layers.layers[0]);
  EXPECT_THAT(create(too_many_layers),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(WeightSynchronizerTest, PackedFp4DeltaSyncFullAndDeltaRounds) {
  std::unique_ptr<xla::PjRtClient> client = CpuClient();
  for (tpu_sync::rpc::HostTilingMode tiling : {kOnArrival, kDeferred}) {
    SCOPED_TRACE(absl::StrCat("tiling mode ", tiling));
    xla::Shape fp4_shape = xla::ShapeUtil::MakeShapeWithDenseLayout(
        xla::PrimitiveType::F4E2M1FN, {2, 13, 130}, {2, 1, 0},
        {xla::Tile({8, 128}), xla::Tile({8, 1})});
    fp4_shape.mutable_layout()->set_element_size_in_bits(4);
    TF_ASSERT_OK_AND_ASSIGN(const int64_t fp4_tiled_bytes,
                         GetTiledBufferBytes(fp4_shape));
    constexpr size_t kPairBytes = 2 * 13 * 65;

    std::vector<uint8_t> buf0_data(fp4_tiled_bytes, 0);
    TF_ASSERT_OK_AND_ASSIGN(
        xla::PjRtMemorySpace * memory_space,
        client->addressable_devices()[0]->default_memory_space());
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<xla::PjRtBuffer> fp4_buffer,
        client->BufferFromHostBuffer(
            buf0_data.data(), xla::PrimitiveType::U8, {fp4_tiled_bytes},
            /*byte_strides=*/std::nullopt,
            xla::PjRtClient::HostBufferSemantics::
                kImmutableUntilTransferCompletes,
            /*on_done_with_host_buffer=*/nullptr, memory_space,
            /*device_layout=*/nullptr));
    TF_ASSERT_OK_AND_ASSIGN(raiden::RaidenBufferHandle fp4_handle,
                         raiden::RaidenBufferHandle::Acquire(fp4_buffer.get()));
    fp4_handle.shape = fp4_shape;

    // Odd last dimension must be rejected.
    raiden::RaidenBufferHandle odd_handle = fp4_handle;
    odd_handle.shape.set_dimensions(2, 129);
    DeltaSyncOptions odd_opts;
    odd_opts.layers.push_back({
        .weight_layer_idx = 0,
        .patch_capacity = 32,
        .global_dimensions = {2, 13, 64},
        .sender_shards_per_dimension = {1, 1, 1},
        .shard_boxes = {{.start = {0, 0, 0}, .size = {2, 13, 64}}},
    });
    EXPECT_THAT(
        WeightSynchronizerBase::CreateWithDelta({{odd_handle}}, odd_opts,
                                                /*local_port=*/0)
            .status(),
        absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));

    DeltaSyncOptions options;
    options.layers.push_back({
        .weight_layer_idx = 0,
        .patch_capacity = 32,
        .global_dimensions = {2, 13, 65},
        .sender_shards_per_dimension = {2, 1, 1},
        .shard_boxes = {{.start = {0, 0, 0}, .size = {2, 13, 65}}},
    });
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<WeightSynchronizerBase> ws,
        WeightSynchronizerBase::CreateWithDelta(
            {{fp4_handle}}, options, /*local_port=*/0,
            /*unsafe_skip_buffer_lock=*/false, /*parallelism=*/2,
            /*listener_port=*/std::nullopt, /*bind_ip=*/std::nullopt,
            /*layer_names=*/std::vector<std::string>{}, /*auto_h2d=*/true));

    // Round 0: full transfer of packed [2, 13, 65] FP4 byte pairs.
    std::vector<uint8_t> old_bytes(kPairBytes);
    for (size_t i = 0; i < old_bytes.size(); ++i) {
      old_bytes[i] = static_cast<uint8_t>((i * 37 + 11) & 0xFF);
    }
    TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> weight_buf,
                         ws->GetHostBuffer(0, 0));
    std::memcpy(weight_buf.data(), old_bytes.data(), old_bytes.size());
    tpu_sync::rpc::StartTransferRequest full_req;
    full_req.set_host_tiling_mode(tiling);
    ws->StoreSkipTiling(100, full_req);
    ASSERT_OK(ws->RegisterExpectedLayerChunks(100, {{0, 1}}));
    ASSERT_OK(ws->OnLayerDataReceived(0, 100));
    ASSERT_OK(ws->OnDataReceived(100));
    EXPECT_EQ(ws->StagingGeneration(0), 100);

    // Round 1: delta patches across 2 sender shards.
    std::vector<uint8_t> new_bytes = old_bytes;
    for (size_t idx :
         {size_t{0}, size_t{1}, size_t{65}, size_t{65 * 13 + 7},
          kPairBytes - 1}) {
      new_bytes[idx] ^= 0xA5;
    }
    constexpr size_t kShardPairs = 13 * 65;
    TF_ASSERT_OK_AND_ASSIGN(
        const delta::SegmentLayout seg_layout,
        delta::SegmentLayout::Create(kShardPairs, /*element_size=*/1, 32));
    TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> patch_buf,
                         ws->GetHostBuffer(1, 0));
    for (size_t s = 0; s < 2; ++s) {
      std::vector<uint8_t> staging(old_bytes.begin() + s * kShardPairs,
                                   old_bytes.begin() + (s + 1) * kShardPairs);
      const std::vector<uint8_t> updated(
          new_bytes.begin() + s * kShardPairs,
          new_bytes.begin() + (s + 1) * kShardPairs);
      std::vector<uint32_t> seg(seg_layout.total_words(), 0);
      ASSERT_OK(delta::EncodeSegment(seg_layout,
                                     {.base_generation = 100,
                                      .new_generation = 101},
                                     updated, absl::MakeSpan(staging),
                                     absl::MakeSpan(seg)));
      std::memcpy(
          patch_buf.data() + s * seg_layout.total_words() * sizeof(uint32_t),
          seg.data(), seg.size() * sizeof(uint32_t));
    }
    tpu_sync::rpc::StartTransferRequest delta_req;
    delta_req.set_host_tiling_mode(tiling);
    ws->StoreSkipTiling(101, delta_req);
    ASSERT_OK(ws->RegisterExpectedLayerChunks(101, {{1, 1}}));
    ASSERT_OK(ws->OnLayerDataReceived(1, 101));
    ASSERT_OK(ws->OnDataReceived(101));
    EXPECT_EQ(ws->StagingGeneration(0), 101);

    std::vector<uint8_t> expected_tiled(fp4_tiled_bytes, 0);
    ASSERT_OK(TileBuffer(new_bytes.data(), expected_tiled.data(), fp4_shape,
                         fp4_shape.layout()));
    TF_ASSERT_OK_AND_ASSIGN(weight_buf, ws->GetHostBuffer(0, 0));
    if (tiling == kOnArrival) {
      EXPECT_EQ(std::vector<uint8_t>(weight_buf.begin(),
                                     weight_buf.begin() + fp4_tiled_bytes),
                expected_tiled);
    } else {
      EXPECT_EQ(
          std::vector<uint8_t>(weight_buf.begin(),
                               weight_buf.begin() + kPairBytes),
          new_bytes);
    }
  }
}

TEST_F(WeightSynchronizerTest, DeltaRoundPatchesStagingAndDevice) {
  std::unique_ptr<xla::PjRtClient> client = CpuClient();
  for (tpu_sync::rpc::HostTilingMode tiling : {kOnArrival, kDeferred}) {
    SCOPED_TRACE(absl::StrCat("tiling mode ", tiling));
    std::unique_ptr<DeltaReceiver> receiver =
        DeltaReceiver::Create(client.get(), /*auto_h2d=*/true);
    ASSERT_NE(receiver, nullptr);
    WeightSynchronizerBase& ws = receiver->ws();
    const std::vector<uint8_t> weights_1 = RandomGlobalWeights(1);
    const std::vector<uint8_t> weights_2 = ChangeWeights(weights_1, 100, 2);
    const std::vector<uint8_t> weights_3 = ChangeWeights(weights_2, 100, 3);
    const bool staging_tiled = tiling == kOnArrival;

    ASSERT_OK(receiver->ReceiveFull(/*uuid=*/10, weights_1, DenseValues(0),
                                    tiling));
    ASSERT_OK(ws.WaitForTransferCompletion(10));
    EXPECT_EQ(ws.StagingGeneration(0), 10);
    EXPECT_EQ(ws.StagingGeneration(1), 10);
    EXPECT_EQ(ws.StagingHoldsDeviceLayout(0), staging_tiled);
    ASSERT_EQ(receiver->WeightOnDevice(),
              DeltaReceiver::Tiled(DeltaReceiver::DeviceSlice(weights_1)));

    // Round 11 patches layer 0 and resends layer 1 in full.
    receiver->WritePatches(weights_1, weights_2, /*base_generation=*/10,
                           /*new_generation=*/11);
    const std::vector<float> dense_2 = DenseValues(1000);
    ASSERT_OK(receiver->ReceiveDelta(/*uuid=*/11, &dense_2, tiling));
    ASSERT_OK(ws.WaitForTransferCompletion(11));
    const std::vector<uint8_t> slice_2 = DeltaReceiver::DeviceSlice(weights_2);
    EXPECT_EQ(receiver->WeightOnDevice(), DeltaReceiver::Tiled(slice_2));
    EXPECT_EQ(receiver->WeightStaging(),
              staging_tiled ? DeltaReceiver::Tiled(slice_2) : slice_2);
    EXPECT_EQ(receiver->DenseOnDevice(), DenseTiled(dense_2));
    EXPECT_EQ(ws.StagingGeneration(0), 11);
    EXPECT_EQ(ws.StagingGeneration(1), 11);

    // Round 12 patches layer 0 only; layer 1 is not part of the round.
    receiver->WritePatches(weights_2, weights_3, /*base_generation=*/11,
                           /*new_generation=*/12);
    ASSERT_OK(receiver->ReceiveDelta(/*uuid=*/12, /*dense=*/nullptr, tiling));
    ASSERT_OK(ws.WaitForTransferCompletion(12));
    EXPECT_EQ(receiver->WeightOnDevice(),
              DeltaReceiver::Tiled(DeltaReceiver::DeviceSlice(weights_3)));
    EXPECT_EQ(receiver->DenseOnDevice(), DenseTiled(dense_2));
    EXPECT_EQ(ws.StagingGeneration(0), 12);
    EXPECT_EQ(ws.StagingGeneration(1), 11);
  }
}

TEST_F(WeightSynchronizerTest, DeltaRoundWithoutChangesKeepsWeights) {
  std::unique_ptr<xla::PjRtClient> client = CpuClient();
  std::unique_ptr<DeltaReceiver> receiver =
      DeltaReceiver::Create(client.get(), /*auto_h2d=*/true);
  ASSERT_NE(receiver, nullptr);
  const std::vector<uint8_t> weights = RandomGlobalWeights(1);
  ASSERT_OK(receiver->ReceiveFull(/*uuid=*/10, weights, DenseValues(0),
                                  kOnArrival));

  receiver->WritePatches(weights, weights, /*base_generation=*/10,
                         /*new_generation=*/11);
  ASSERT_OK(receiver->ReceiveDelta(/*uuid=*/11, /*dense=*/nullptr, kOnArrival));

  EXPECT_OK(receiver->ws().WaitForTransferCompletion(11));
  EXPECT_EQ(receiver->WeightOnDevice(),
            DeltaReceiver::Tiled(DeltaReceiver::DeviceSlice(weights)));
  EXPECT_EQ(receiver->ws().StagingGeneration(0), 11);
}

// What a rejected DELTA round must leave behind.
enum class BadPatch {
  kCorruptEntry,
  kCorruptMagic,
  kWrongBaseGeneration,
  kWrongNewGeneration,
  kOverflow,
  kNoBase,
  kNeverReceived,
};

class DeltaRejectedRoundTest
    : public WeightSynchronizerTest,
      public ::testing::WithParamInterface<BadPatch> {};

INSTANTIATE_TEST_SUITE_P(
    BadPatches, DeltaRejectedRoundTest,
    ::testing::Values(BadPatch::kCorruptEntry, BadPatch::kCorruptMagic,
                      BadPatch::kWrongBaseGeneration,
                      BadPatch::kWrongNewGeneration, BadPatch::kOverflow,
                      BadPatch::kNoBase, BadPatch::kNeverReceived));

TEST_P(DeltaRejectedRoundTest, LeavesStagingAndDeviceUntouchedAndFailsTheWait) {
  std::unique_ptr<xla::PjRtClient> client = CpuClient();
  std::unique_ptr<DeltaReceiver> receiver =
      DeltaReceiver::Create(client.get(), /*auto_h2d=*/true);
  ASSERT_NE(receiver, nullptr);
  WeightSynchronizerBase& ws = receiver->ws();
  const std::vector<uint8_t> weights_1 = RandomGlobalWeights(1);
  const std::vector<uint8_t> weights_2 = ChangeWeights(weights_1, 100, 2);
  const std::vector<float> dense_1 = DenseValues(0);
  const std::vector<float> dense_2 = DenseValues(1000);
  ASSERT_OK(receiver->ReceiveFull(/*uuid=*/10, weights_1, dense_1, kOnArrival));
  const std::vector<uint8_t> staging_before = receiver->WeightStaging();
  const std::vector<uint8_t> device_before = receiver->WeightOnDevice();
  const size_t segment_words = ws.delta_patch_layers()[0].segment_words;
  // The last segment, so that the three before it are valid.
  absl::Span<uint32_t> last_segment =
      receiver->PatchWords().subspan(3 * segment_words);

  absl::StatusCode expected_code = absl::StatusCode::kDataLoss;
  switch (GetParam()) {
    case BadPatch::kCorruptEntry:
      receiver->WritePatches(weights_1, weights_2, 10, 11);
      last_segment[16 + 1] ^= 0x100;  // The first entry, after the directory.
      break;
    case BadPatch::kCorruptMagic:
      receiver->WritePatches(weights_1, weights_2, 10, 11);
      last_segment[0] ^= 1;
      break;
    case BadPatch::kWrongBaseGeneration:
      receiver->WritePatches(weights_1, weights_2, /*base_generation=*/9, 11);
      expected_code = absl::StatusCode::kFailedPrecondition;
      break;
    case BadPatch::kWrongNewGeneration:
      receiver->WritePatches(weights_1, weights_2, 10, /*new_generation=*/12);
      expected_code = absl::StatusCode::kFailedPrecondition;
      break;
    case BadPatch::kOverflow:
      // More changes per sender shard than a segment holds.
      receiver->WritePatches(weights_1, ChangeWeights(weights_1, 2000, 2), 10,
                             11);
      expected_code = absl::StatusCode::kFailedPrecondition;
      break;
    case BadPatch::kNoBase:
      receiver->WritePatches(weights_1, weights_2,
                             /*base_generation=*/std::nullopt, 11);
      expected_code = absl::StatusCode::kFailedPrecondition;
      break;
    case BadPatch::kNeverReceived:
      // The patch staging still holds its initial zeros.
      break;
  }

  // The round also carries layer 1 in full.
  EXPECT_THAT(receiver->ReceiveDelta(/*uuid=*/11, &dense_2, kOnArrival),
              absl_testing::StatusIs(expected_code));

  EXPECT_THAT(ws.WaitForTransferCompletion(11),
              absl_testing::StatusIs(expected_code));
  EXPECT_THAT(ws.WaitForTransferCompletion(/*uuid=*/0),
              absl_testing::StatusIs(expected_code));
  EXPECT_EQ(receiver->WeightStaging(), staging_before);
  EXPECT_EQ(receiver->WeightOnDevice(), device_before);
  // With overlapped auto_h2d=true, dense layer 1 may copy to device on arrival
  // (same as a FULL round) before patch validation aborts the round, while the
  // patched weight layer's staging and device buffer remain untouched.
  EXPECT_THAT(receiver->DenseOnDevice(),
              ::testing::AnyOf(DenseTiled(dense_1), DenseTiled(dense_2)));
  // Layer 0 still holds generation 10; layer 1's staging was overwritten.
  EXPECT_EQ(ws.StagingGeneration(0), 10);
  EXPECT_EQ(ws.StagingGeneration(1), 0);

  // A correct patch against generation 10 still applies afterwards, and
  // clears the error returned by WaitForTransferCompletion(0) even if the
  // failed round 11 has not been forgotten yet.
  receiver->WritePatches(weights_1, weights_2, 10, 13);
  ASSERT_OK(receiver->ReceiveDelta(/*uuid=*/13, &dense_2, kOnArrival));
  EXPECT_OK(ws.WaitForTransferCompletion(13));
  EXPECT_OK(ws.WaitForTransferCompletion(/*uuid=*/0));
  EXPECT_THAT(ws.WaitForTransferCompletion(11),
              absl_testing::StatusIs(expected_code));
  ws.ForgetPushProgress(11);
  EXPECT_EQ(receiver->WeightOnDevice(),
            DeltaReceiver::Tiled(DeltaReceiver::DeviceSlice(weights_2)));
  EXPECT_EQ(receiver->DenseOnDevice(), DenseTiled(dense_2));
}

TEST_F(WeightSynchronizerTest, DeltaRoundAfterIncompleteFullRoundIsRejected) {
  std::unique_ptr<xla::PjRtClient> client = CpuClient();
  std::unique_ptr<DeltaReceiver> receiver =
      DeltaReceiver::Create(client.get(), /*auto_h2d=*/true);
  ASSERT_NE(receiver, nullptr);
  WeightSynchronizerBase& ws = receiver->ws();
  const std::vector<uint8_t> weights_1 = RandomGlobalWeights(1);
  const std::vector<uint8_t> weights_2 = ChangeWeights(weights_1, 100, 2);

  // A patch for a receiver that never completed a transfer.
  receiver->WritePatches(weights_1, weights_2, 10, 11);
  EXPECT_THAT(
      receiver->ReceiveDelta(/*uuid=*/11, nullptr, kOnArrival),
      absl_testing::StatusIs(absl::StatusCode::kFailedPrecondition,
                             ::testing::HasSubstr("no known generation")));

  // Round 10 completes, then round 20 starts but only arms: its layers never
  // arrive and the round is forgotten.
  ASSERT_OK(receiver->ReceiveFull(/*uuid=*/10, weights_1, DenseValues(0),
                                  kOnArrival));
  ASSERT_EQ(ws.StagingGeneration(0), 10);
  ASSERT_OK(ws.RegisterExpectedLayerChunks(/*uuid=*/20, {{0, 1}, {1, 1}}));
  EXPECT_EQ(ws.StagingGeneration(0), 0);
  ws.ForgetPushProgress(20);
  EXPECT_EQ(ws.StagingGeneration(0), 0);

  receiver->WritePatches(weights_1, weights_2, 10, 21);
  EXPECT_THAT(receiver->ReceiveDelta(/*uuid=*/21, nullptr, kOnArrival),
              absl_testing::StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(ws.WaitForTransferCompletion(21),
              absl_testing::StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_EQ(receiver->WeightOnDevice(),
            DeltaReceiver::Tiled(DeltaReceiver::DeviceSlice(weights_1)));
}

TEST_F(WeightSynchronizerTest, DeltaStagingRecordsFollowDrainAndD2h) {
  std::unique_ptr<xla::PjRtClient> client = CpuClient();
  std::unique_ptr<DeltaReceiver> receiver =
      DeltaReceiver::Create(client.get(), /*auto_h2d=*/true);
  ASSERT_NE(receiver, nullptr);
  WeightSynchronizerBase& ws = receiver->ws();
  const std::vector<uint8_t> weights_1 = RandomGlobalWeights(1);
  ASSERT_OK(receiver->ReceiveFull(/*uuid=*/10, weights_1, DenseValues(0),
                                  kOnArrival));
  ASSERT_EQ(ws.StagingGeneration(0), 10);
  ASSERT_TRUE(ws.StagingHoldsDeviceLayout(0));

  // Re-arming the uuid that already completed (a tree broadcast does this)
  // keeps the record.
  ASSERT_OK(ws.RegisterExpectedLayerChunks(/*uuid=*/10, {{0, 1}, {1, 1}}));
  EXPECT_EQ(ws.StagingGeneration(0), 10);
  ws.ForgetPushProgress(10);

  // A receive that is armed and then drained leaves no known generation.
  ASSERT_OK(ws.RegisterExpectedLayerChunks(/*uuid=*/20, {{0, 1}}));
  EXPECT_EQ(ws.StagingGeneration(0), 0);
  EXPECT_EQ(ws.StagingGeneration(1), 10);
  ws.DrainPendingH2d();
  EXPECT_EQ(ws.StagingGeneration(0), 0);

  // A complete FULL round restores it; a D2H then overwrites staging with
  // logical bytes of unknown generation.
  ASSERT_OK(receiver->ReceiveFull(/*uuid=*/30, weights_1, DenseValues(0),
                                  kOnArrival));
  ASSERT_EQ(ws.StagingGeneration(0), 30);
  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture d2h, ws.D2h());
  ASSERT_OK(d2h.Await());
  EXPECT_EQ(ws.StagingGeneration(0), 0);
  EXPECT_EQ(ws.StagingGeneration(1), 0);
  EXPECT_FALSE(ws.StagingHoldsDeviceLayout(0));
  EXPECT_EQ(receiver->WeightStaging(), DeltaReceiver::DeviceSlice(weights_1));
}

TEST_F(WeightSynchronizerTest,
       DrainedDeltaRoundFailsWaitForTransferCompletion) {
  std::unique_ptr<xla::PjRtClient> client = CpuClient();
  std::unique_ptr<DeltaReceiver> receiver =
      DeltaReceiver::Create(client.get(), /*auto_h2d=*/true);
  ASSERT_NE(receiver, nullptr);
  WeightSynchronizerBase& ws = receiver->ws();
  const std::vector<uint8_t> weights_1 = RandomGlobalWeights(1);
  ASSERT_OK(receiver->ReceiveFull(/*uuid=*/10, weights_1, DenseValues(0),
                                  kOnArrival));
  ASSERT_EQ(ws.StagingGeneration(0), 10);

  // Arm a DELTA round whose patch never completes, then drain it (as happens on
  // COMMAND_SHUTDOWN). Waiters must see CancelledError rather than OkStatus.
  ASSERT_OK(ws.RegisterExpectedLayerChunks(
      /*uuid=*/25, {{DeltaReceiver::kPatchLayer, 1}, {1, 1}}));
  ws.DrainPendingH2d();
  EXPECT_THAT(ws.WaitForTransferCompletion(25),
              absl_testing::StatusIs(absl::StatusCode::kCancelled));
  EXPECT_THAT(ws.WaitForTransferCompletion(/*uuid=*/0),
              absl_testing::StatusIs(absl::StatusCode::kCancelled));
  EXPECT_EQ(ws.StagingGeneration(0), 10);
  EXPECT_EQ(ws.StagingGeneration(1), 0);
  EXPECT_EQ(receiver->WeightOnDevice(),
            DeltaReceiver::Tiled(DeltaReceiver::DeviceSlice(weights_1)));

  // A subsequent FULL round clears the error for WaitForTransferCompletion(0).
  ASSERT_OK(receiver->ReceiveFull(/*uuid=*/30, weights_1, DenseValues(5),
                                  kOnArrival));
  EXPECT_OK(ws.WaitForTransferCompletion(30));
  EXPECT_OK(ws.WaitForTransferCompletion(/*uuid=*/0));
  EXPECT_THAT(ws.WaitForTransferCompletion(25),
              absl_testing::StatusIs(absl::StatusCode::kCancelled));
}

TEST_F(WeightSynchronizerTest, DeltaRoundWithExplicitH2dPatchesStagingFirst) {
  std::unique_ptr<xla::PjRtClient> client = CpuClient();
  std::unique_ptr<DeltaReceiver> receiver =
      DeltaReceiver::Create(client.get(), /*auto_h2d=*/false);
  ASSERT_NE(receiver, nullptr);
  WeightSynchronizerBase& ws = receiver->ws();
  const std::vector<uint8_t> weights_1 = RandomGlobalWeights(1);
  const std::vector<uint8_t> weights_2 = ChangeWeights(weights_1, 100, 2);
  ASSERT_OK(receiver->ReceiveFull(/*uuid=*/10, weights_1, DenseValues(0),
                                  kOnArrival));
  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture first_h2d, ws.H2d(10));
  ASSERT_OK(first_h2d.Await());
  ASSERT_EQ(receiver->WeightOnDevice(),
            DeltaReceiver::Tiled(DeltaReceiver::DeviceSlice(weights_1)));

  receiver->WritePatches(weights_1, weights_2, 10, 11);
  ASSERT_OK(receiver->ReceiveDelta(/*uuid=*/11, nullptr, kOnArrival));

  // Staging is patched and recorded; the device waits for the caller's H2d().
  const std::vector<uint8_t> tiled_2 =
      DeltaReceiver::Tiled(DeltaReceiver::DeviceSlice(weights_2));
  EXPECT_OK(ws.WaitForTransferCompletion(11));
  EXPECT_EQ(receiver->WeightStaging(), tiled_2);
  EXPECT_EQ(ws.StagingGeneration(0), 11);
  EXPECT_EQ(receiver->WeightOnDevice(),
            DeltaReceiver::Tiled(DeltaReceiver::DeviceSlice(weights_1)));
  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture second_h2d, ws.H2d(11));
  ASSERT_OK(second_h2d.Await());
  EXPECT_EQ(receiver->WeightOnDevice(), tiled_2);
}

TEST_F(WeightSynchronizerTest, DeltaRoundCarryingWeightAndItsPatchIsRejected) {
  std::unique_ptr<xla::PjRtClient> client = CpuClient();
  std::unique_ptr<DeltaReceiver> receiver =
      DeltaReceiver::Create(client.get(), /*auto_h2d=*/true);
  ASSERT_NE(receiver, nullptr);
  WeightSynchronizerBase& ws = receiver->ws();
  const std::vector<uint8_t> weights_1 = RandomGlobalWeights(1);
  ASSERT_OK(receiver->ReceiveFull(/*uuid=*/10, weights_1, DenseValues(0),
                                  kOnArrival));
  receiver->WritePatches(weights_1, weights_1, 10, 11);

  ASSERT_OK(ws.RegisterExpectedLayerChunks(
      /*uuid=*/11, {{0, 1}, {DeltaReceiver::kPatchLayer, 1}}));
  ASSERT_OK(ws.OnLayerDataReceived(0, /*uuid=*/11));
  ASSERT_OK(ws.OnLayerDataReceived(DeltaReceiver::kPatchLayer, /*uuid=*/11));

  EXPECT_THAT(ws.OnDataReceived(/*uuid=*/11),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));

  // Also rejected when weight and patch arrive via OnLayerDataReceived without
  // prior RegisterExpectedLayerChunks.
  ASSERT_OK(receiver->ReceiveFull(/*uuid=*/12, weights_1, DenseValues(0),
                                  kOnArrival));
  receiver->WritePatches(weights_1, weights_1, 12, 13);
  ASSERT_OK(ws.OnLayerDataReceived(0, /*uuid=*/13));
  ASSERT_OK(ws.OnLayerDataReceived(DeltaReceiver::kPatchLayer, /*uuid=*/13));
  EXPECT_THAT(ws.OnDataReceived(/*uuid=*/13),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(WeightSynchronizerTest, DeltaRoundWithH2dHooksIsRejected) {
  std::unique_ptr<xla::PjRtClient> client = CpuClient();
  std::unique_ptr<DeltaReceiver> receiver =
      DeltaReceiver::Create(client.get(), /*auto_h2d=*/false);
  ASSERT_NE(receiver, nullptr);
  WeightSynchronizerBase& ws = receiver->ws();
  const std::vector<uint8_t> weights_1 = RandomGlobalWeights(1);
  ASSERT_OK(receiver->ReceiveFull(/*uuid=*/10, weights_1, DenseValues(0),
                                  kOnArrival));
  ws.RegisterH2dStartHook([]() {});
  receiver->WritePatches(weights_1, weights_1, 10, 11);
  EXPECT_THAT(receiver->ReceiveDelta(/*uuid=*/11, nullptr, kOnArrival),
              absl_testing::StatusIs(absl::StatusCode::kUnimplemented));
  EXPECT_THAT(ws.WaitForTransferCompletion(11),
              absl_testing::StatusIs(absl::StatusCode::kUnimplemented));
  EXPECT_EQ(ws.StagingGeneration(0), 10);
}

// Defined below alongside WeightSynchronizerBaseTestPeer.
absl::Status WaitForPatchReadyForTest(WeightSynchronizerBase& ws,
                                      size_t weight_layer_idx);

TEST_F(WeightSynchronizerTest,
       DeltaAutoH2dOverlapsPatchApplyAndH2dAndRecordsMetrics) {
  std::unique_ptr<xla::PjRtClient> client = CpuClient();
  std::unique_ptr<DeltaReceiver> receiver =
      DeltaReceiver::Create(client.get(), /*auto_h2d=*/true);
  ASSERT_NE(receiver, nullptr);
  WeightSynchronizerBase& ws = receiver->ws();
  const std::vector<uint8_t> weights_1 = RandomGlobalWeights(1);
  const std::vector<uint8_t> weights_2 = ChangeWeights(weights_1, 100, 2);
  const std::vector<float> dense_1 = DenseValues(0);
  const std::vector<float> dense_2 = DenseValues(1000);

  // Round 10 FULL: delta metrics must be zeroed.
  ASSERT_OK(receiver->ReceiveFull(/*uuid=*/10, weights_1, dense_1, kOnArrival));
  {
    WeightSyncMetrics m = ws.GetMetrics();
    EXPECT_EQ(m.last_delta_applied_elements, 0);
    EXPECT_EQ(m.last_delta_validate_ms, 0.0);
    EXPECT_EQ(m.last_delta_apply_ms, 0.0);
    EXPECT_EQ(m.last_delta_h2d_ms, 0.0);
  }

  // Round 11 DELTA: arm both patch layer and dense layer 1, but deliver ONLY
  // the patch layer first. Under overlapped auto_h2d=true, patched layer 0
  // must validate, apply, and complete H2D before dense layer 1 even arrives.
  const std::vector<uint8_t> slice_1 = DeltaReceiver::DeviceSlice(weights_1);
  const std::vector<uint8_t> slice_2 = DeltaReceiver::DeviceSlice(weights_2);
  uint64_t expected_changed = 0;
  for (size_t i = 0; i < slice_1.size(); ++i) {
    if (slice_1[i] != slice_2[i]) ++expected_changed;
  }
  ASSERT_GT(expected_changed, 0);

  receiver->WritePatches(weights_1, weights_2, /*base_generation=*/10,
                         /*new_generation=*/11);
  tpu_sync::rpc::StartTransferRequest request;
  request.set_host_tiling_mode(kOnArrival);
  ws.StoreSkipTiling(/*uuid=*/11, request);
  ASSERT_OK(ws.RegisterExpectedLayerChunks(
      /*uuid=*/11, {{DeltaReceiver::kPatchLayer, 1}, {1, 1}}));
  ASSERT_OK(ws.OnLayerDataReceived(DeltaReceiver::kPatchLayer, /*uuid=*/11));

  // Wait on the per-layer patch-ready signal (set once H2D completes) rather
  // than polling CopyRawDeviceToHost concurrently with CopyRawHostToDevice.
  ASSERT_OK(WaitForPatchReadyForTest(ws, /*weight_layer_idx=*/0));
  const std::vector<uint8_t> tiled_2 = DeltaReceiver::Tiled(slice_2);
  EXPECT_EQ(receiver->WeightOnDevice(), tiled_2);
  // Generation was cleared before mutating staging and is not stamped until
  // OnDataReceived completes the whole round.
  EXPECT_EQ(ws.StagingGeneration(0), 0);
  EXPECT_EQ(receiver->DenseOnDevice(), DenseTiled(dense_1));

  // Now deliver dense layer 1 and finish round 11.
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> dense_buf, ws.GetHostBuffer(1, 0));
  std::memcpy(dense_buf.data(), dense_2.data(), dense_2.size() * sizeof(float));
  ASSERT_OK(ws.OnLayerDataReceived(1, /*uuid=*/11));
  ASSERT_OK(ws.OnDataReceived(/*uuid=*/11));
  ASSERT_OK(ws.WaitForTransferCompletion(11));
  EXPECT_EQ(ws.StagingGeneration(0), 11);
  EXPECT_EQ(ws.StagingGeneration(1), 11);
  EXPECT_EQ(receiver->DenseOnDevice(), DenseTiled(dense_2));
  {
    WeightSyncMetrics m = ws.GetMetrics();
    EXPECT_EQ(m.last_delta_applied_elements, expected_changed);
  }

  // Subsequent FULL round 12 must zero the delta metrics.
  ASSERT_OK(receiver->ReceiveFull(/*uuid=*/12, weights_2, dense_2, kOnArrival));
  {
    WeightSyncMetrics m = ws.GetMetrics();
    EXPECT_EQ(m.last_delta_applied_elements, 0);
    EXPECT_EQ(m.last_delta_validate_ms, 0.0);
    EXPECT_EQ(m.last_delta_apply_ms, 0.0);
    EXPECT_EQ(m.last_delta_h2d_ms, 0.0);
  }
}

TEST_F(WeightSynchronizerTest,
       DeltaAutoH2dMidRoundFailureDrainsAllFuturesAndPreservesGenerations) {
  std::unique_ptr<xla::PjRtClient> client = CpuClient();
  TF_ASSERT_OK_AND_ASSIGN(
      xla::PjRtMemorySpace * memory_space,
      client->addressable_devices()[0]->default_memory_space());
  std::vector<int8_t> zeros(DeltaReceiver::kWeightBytes, 0);
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> buf0,
      client->BufferFromHostBuffer(
          zeros.data(), xla::PrimitiveType::S8, {4, 16, 32}, std::nullopt,
          xla::PjRtClient::HostBufferSemantics::
              kImmutableUntilTransferCompletes,
          nullptr, memory_space, nullptr));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> buf1,
      client->BufferFromHostBuffer(
          zeros.data(), xla::PrimitiveType::S8, {4, 16, 32}, std::nullopt,
          xla::PjRtClient::HostBufferSemantics::
              kImmutableUntilTransferCompletes,
          nullptr, memory_space, nullptr));
  TF_ASSERT_OK_AND_ASSIGN(raiden::RaidenBufferHandle h0,
                       raiden::RaidenBufferHandle::Acquire(buf0.get()));
  TF_ASSERT_OK_AND_ASSIGN(raiden::RaidenBufferHandle h1,
                       raiden::RaidenBufferHandle::Acquire(buf1.get()));
  h0.shape = DeltaReceiver::WeightShape();
  h1.shape = DeltaReceiver::WeightShape();

  DeltaSyncOptions options = DeltaReceiver::Options();
  DeltaLayerOptions layer1_opt = options.layers[0];
  layer1_opt.weight_layer_idx = 1;
  options.layers.push_back(std::move(layer1_opt));

  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> ws,
      WeightSynchronizerBase::CreateWithDelta(
          {{h0}, {h1}}, options, /*local_port=*/0,
          /*unsafe_skip_buffer_lock=*/false, /*parallelism=*/4,
          /*listener_port=*/std::nullopt, /*bind_ip=*/std::nullopt,
          /*layer_names=*/std::vector<std::string>{}, /*auto_h2d=*/true));
  ASSERT_EQ(ws->num_weight_layers(), 2);
  ASSERT_EQ(ws->num_layers(), 4);  // patch layers 2 (->0) and 3 (->1)

  auto read_device = [](const raiden::RaidenBufferHandle& h) {
    std::vector<uint8_t> out(DeltaReceiver::kWeightBytes, 0xEE);
    CHECK_OK(
        h.CopyRawDeviceToHost(out.data(), 0, DeltaReceiver::kWeightBytes)
            .Await());
    return out;
  };
  auto write_patch_layer = [&](size_t patch_layer_idx,
                               const std::vector<uint8_t>& old_g,
                               const std::vector<uint8_t>& new_g,
                               uint64_t base_gen, uint64_t new_gen) {
    TF_ASSERT_OK_AND_ASSIGN(
        delta::SegmentLayout layout,
        delta::SegmentLayout::Create(DeltaReceiver::kSourceElements, 1,
                                     DeltaReceiver::kCapacity));
    TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> buf,
                         ws->GetHostBuffer(patch_layer_idx, 0));
    for (size_t j = 0; j < DeltaReceiver::kSegments; ++j) {
      std::vector<uint8_t> st = DeltaReceiver::SenderShard(old_g, j);
      std::vector<uint8_t> nw = DeltaReceiver::SenderShard(new_g, j);
      std::vector<uint32_t> seg(layout.total_words(), 0);
      ASSERT_OK(delta::EncodeSegment(
          layout, {.base_generation = base_gen, .new_generation = new_gen}, nw,
          absl::MakeSpan(st), absl::MakeSpan(seg)));
      std::memcpy(buf.data() + j * layout.total_words() * sizeof(uint32_t),
                  seg.data(), seg.size() * sizeof(uint32_t));
    }
  };

  const std::vector<uint8_t> w0_1 = RandomGlobalWeights(1);
  const std::vector<uint8_t> w1_1 = RandomGlobalWeights(10);
  const std::vector<uint8_t> w0_2 = ChangeWeights(w0_1, 80, 2);
  const std::vector<uint8_t> w1_2 = ChangeWeights(w1_1, 80, 20);

  // Round 10 FULL for both weight layers.
  {
    const std::vector<uint8_t> s0 = DeltaReceiver::DeviceSlice(w0_1);
    const std::vector<uint8_t> s1 = DeltaReceiver::DeviceSlice(w1_1);
    TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> b0, ws->GetHostBuffer(0, 0));
    TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> b1, ws->GetHostBuffer(1, 0));
    std::memcpy(b0.data(), s0.data(), s0.size());
    std::memcpy(b1.data(), s1.data(), s1.size());
    tpu_sync::rpc::StartTransferRequest req;
    req.set_host_tiling_mode(kOnArrival);
    ws->StoreSkipTiling(10, req);
    ASSERT_OK(ws->RegisterExpectedLayerChunks(10, {{0, 1}, {1, 1}}));
    ASSERT_OK(ws->OnLayerDataReceived(0, 10));
    ASSERT_OK(ws->OnLayerDataReceived(1, 10));
    ASSERT_OK(ws->OnDataReceived(10));
  }
  ASSERT_EQ(ws->StagingGeneration(0), 10);
  ASSERT_EQ(ws->StagingGeneration(1), 10);

  // Round 11 DELTA: patch layer 2 (weight 0) is valid; patch layer 3
  // (weight 1) has a corrupted entry. Deliver layer 2 first and wait for its
  // overlapped apply+H2D to finish, then deliver corrupt layer 3.
  write_patch_layer(2, w0_1, w0_2, 10, 11);
  write_patch_layer(3, w1_1, w1_2, 10, 11);
  {
    TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> p3, ws->GetHostBuffer(3, 0));
    reinterpret_cast<uint32_t*>(p3.data())[17] ^= 0x100;
  }
  tpu_sync::rpc::StartTransferRequest req11;
  req11.set_host_tiling_mode(kOnArrival);
  ws->StoreSkipTiling(11, req11);
  ASSERT_OK(ws->RegisterExpectedLayerChunks(11, {{2, 1}, {3, 1}}));
  ASSERT_OK(ws->OnLayerDataReceived(2, 11));

  ASSERT_OK(WaitForPatchReadyForTest(*ws, /*weight_layer_idx=*/0));
  const std::vector<uint8_t> tiled_w0_2 =
      DeltaReceiver::Tiled(DeltaReceiver::DeviceSlice(w0_2));
  EXPECT_EQ(read_device(h0), tiled_w0_2);

  ASSERT_OK(ws->OnLayerDataReceived(3, 11));
  EXPECT_THAT(ws->OnDataReceived(11),
              absl_testing::StatusIs(absl::StatusCode::kDataLoss));
  EXPECT_THAT(ws->WaitForTransferCompletion(11),
              absl_testing::StatusIs(absl::StatusCode::kDataLoss));
  // Layer 0 was mutated -> its generation MUST stay 0; layer 1 failed
  // validation before mutation -> its generation stays 10 and device untouched.
  EXPECT_EQ(ws->StagingGeneration(0), 0);
  EXPECT_EQ(ws->StagingGeneration(1), 10);
  EXPECT_EQ(read_device(h1),
            DeltaReceiver::Tiled(DeltaReceiver::DeviceSlice(w1_1)));

  // Recovery FULL round 12 succeeds cleanly after drained failure.
  {
    const std::vector<uint8_t> s0 = DeltaReceiver::DeviceSlice(w0_2);
    const std::vector<uint8_t> s1 = DeltaReceiver::DeviceSlice(w1_2);
    TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> b0, ws->GetHostBuffer(0, 0));
    TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> b1, ws->GetHostBuffer(1, 0));
    std::memcpy(b0.data(), s0.data(), s0.size());
    std::memcpy(b1.data(), s1.data(), s1.size());
    tpu_sync::rpc::StartTransferRequest req12;
    req12.set_host_tiling_mode(kOnArrival);
    ws->StoreSkipTiling(12, req12);
    ASSERT_OK(ws->RegisterExpectedLayerChunks(12, {{0, 1}, {1, 1}}));
    ASSERT_OK(ws->OnLayerDataReceived(0, 12));
    ASSERT_OK(ws->OnLayerDataReceived(1, 12));
    ASSERT_OK(ws->OnDataReceived(12));
  }
  EXPECT_EQ(ws->StagingGeneration(0), 12);
  EXPECT_EQ(ws->StagingGeneration(1), 12);
  EXPECT_EQ(read_device(h1),
            DeltaReceiver::Tiled(DeltaReceiver::DeviceSlice(w1_2)));
}

TEST_F(WeightSynchronizerTest,
       DeltaAutoH2dFalseRejectedRoundLeavesDeviceUntouchedAndRecordsMetrics) {
  std::unique_ptr<xla::PjRtClient> client = CpuClient();
  std::unique_ptr<DeltaReceiver> receiver =
      DeltaReceiver::Create(client.get(), /*auto_h2d=*/false);
  ASSERT_NE(receiver, nullptr);
  WeightSynchronizerBase& ws = receiver->ws();
  const std::vector<uint8_t> weights_1 = RandomGlobalWeights(1);
  const std::vector<uint8_t> weights_2 = ChangeWeights(weights_1, 100, 2);
  const std::vector<float> dense_1 = DenseValues(0);
  const std::vector<float> dense_2 = DenseValues(1000);

  ASSERT_OK(receiver->ReceiveFull(/*uuid=*/10, weights_1, dense_1, kOnArrival));
  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture h2d_10, ws.H2d(10));
  ASSERT_OK(h2d_10.Await());

  // Corrupt patch + dense_2 under auto_h2d=false: neither weight nor dense
  // reaches device.
  receiver->WritePatches(weights_1, weights_2, 10, 11);
  receiver->PatchWords()[17] ^= 0x100;
  EXPECT_THAT(receiver->ReceiveDelta(/*uuid=*/11, &dense_2, kOnArrival),
              absl_testing::StatusIs(absl::StatusCode::kDataLoss));
  EXPECT_EQ(receiver->WeightOnDevice(),
            DeltaReceiver::Tiled(DeltaReceiver::DeviceSlice(weights_1)));
  EXPECT_EQ(receiver->DenseOnDevice(), DenseTiled(dense_1));
  EXPECT_EQ(ws.StagingGeneration(0), 10);
  EXPECT_EQ(ws.StagingGeneration(1), 0);

  // Valid DELTA round 12: stays strictly host-only until explicit H2d(12),
  // and populates last_delta_* metrics with last_delta_h2d_ms == 0.0.
  receiver->WritePatches(weights_1, weights_2, 10, 12);
  ASSERT_OK(receiver->ReceiveDelta(/*uuid=*/12, &dense_2, kOnArrival));
  EXPECT_EQ(receiver->WeightOnDevice(),
            DeltaReceiver::Tiled(DeltaReceiver::DeviceSlice(weights_1)));
  EXPECT_EQ(receiver->DenseOnDevice(), DenseTiled(dense_1));
  {
    WeightSyncMetrics m = ws.GetMetrics();
    EXPECT_GT(m.last_delta_applied_elements, 0);
    EXPECT_EQ(m.last_delta_h2d_ms, 0.0);
  }
  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture h2d_12, ws.H2d(12));
  ASSERT_OK(h2d_12.Await());
  EXPECT_EQ(receiver->WeightOnDevice(),
            DeltaReceiver::Tiled(DeltaReceiver::DeviceSlice(weights_2)));
  EXPECT_EQ(receiver->DenseOnDevice(), DenseTiled(dense_2));

  // Subsequent FULL round 13 zeroes delta metrics.
  ASSERT_OK(receiver->ReceiveFull(/*uuid=*/13, weights_2, dense_2, kOnArrival));
  {
    WeightSyncMetrics m = ws.GetMetrics();
    EXPECT_EQ(m.last_delta_applied_elements, 0);
    EXPECT_EQ(m.last_delta_validate_ms, 0.0);
    EXPECT_EQ(m.last_delta_apply_ms, 0.0);
    EXPECT_EQ(m.last_delta_h2d_ms, 0.0);
  }
}

TEST_F(WeightSynchronizerTest,
       DeltaTrainerShortSendClampsWireBytesAndIgnoresStaleTailBytes) {
  std::unique_ptr<xla::PjRtClient> client = CpuClient();
  std::unique_ptr<DeltaReceiver> receiver =
      DeltaReceiver::Create(client.get(), /*auto_h2d=*/true);
  ASSERT_NE(receiver, nullptr);
  ASSERT_TRUE(receiver->ws().local_port().has_value());

  const std::vector<uint8_t> weights_1 = RandomGlobalWeights(1);
  // Sparse delta: only 12 changes across the whole global tensor.
  const std::vector<uint8_t> weights_2 = ChangeWeights(weights_1, 12, 2);
  ASSERT_OK(receiver->ReceiveFull(/*uuid=*/10, weights_1, DenseValues(0),
                                  kOnArrival));

  TF_ASSERT_OK_AND_ASSIGN(
      delta::SegmentLayout seg_layout,
      delta::SegmentLayout::Create(DeltaReceiver::kSourceElements,
                                   /*element_size=*/1,
                                   DeltaReceiver::kCapacity));
  const size_t seg_bytes = seg_layout.total_words() * sizeof(uint32_t);

  // Trainer-side sender with 4 shards, 3 layers: layers 0..1 (weights), layer
  // 2 (kPatchLayer, 1 segment per shard). Mark layer >= 2 as patch layers.
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> sender,
      WeightSynchronizerBase::Create(
          /*num_layers=*/DeltaReceiver::kPatchLayer + 1,
          /*num_shards=*/DeltaReceiver::kSegments,
          /*slice_byte_size=*/std::max(seg_bytes, size_t{4096}),
          /*local_port=*/0, /*host_blocks_to_allocate=*/1));
  sender->SetPatchLayers(/*first_patch_layer=*/DeltaReceiver::kPatchLayer);

  constexpr uint64_t kUuid = 11;
  size_t expected_active_bytes = 0;
  std::vector<size_t> seg_active_bytes(DeltaReceiver::kSegments, 0);
  for (size_t j = 0; j < DeltaReceiver::kSegments; ++j) {
    std::vector<uint8_t> st = DeltaReceiver::SenderShard(weights_1, j);
    std::vector<uint8_t> nw = DeltaReceiver::SenderShard(weights_2, j);
    std::vector<uint32_t> seg(seg_layout.total_words(), 0);
    ASSERT_OK(delta::EncodeSegment(
        seg_layout, {.base_generation = 10, .new_generation = kUuid}, nw,
        absl::MakeSpan(st), absl::MakeSpan(seg)));
    const size_t active_bytes =
        (delta::kSegmentHeaderWords + seg_layout.num_pages() +
         seg[delta::kHeaderWordEntryCount]) *
        sizeof(uint32_t);
    seg_active_bytes[j] = active_bytes;
    expected_active_bytes += active_bytes;
    TF_ASSERT_OK_AND_ASSIGN(
        absl::Span<uint8_t> src_buf,
        sender->GetHostBuffer(/*layer_idx=*/DeltaReceiver::kPatchLayer, j));
    std::memcpy(src_buf.data(), seg.data(), seg_bytes);
  }
  ASSERT_LT(expected_active_bytes, DeltaReceiver::kSegments * seg_bytes / 4);

  // Pre-fill receiver's patch buffer with 0xAA stale tail bytes so any read
  // past the active entries would corrupt validation or apply.
  TF_ASSERT_OK_AND_ASSIGN(
      absl::Span<uint8_t> dst_patch,
      receiver->ws().GetHostBuffer(DeltaReceiver::kPatchLayer, 0));
  std::memset(dst_patch.data(), 0xAA, dst_patch.size());

  tpu_sync::rpc::StartTransferRequest recv_req;
  recv_req.set_host_tiling_mode(kOnArrival);
  receiver->ws().StoreSkipTiling(kUuid, recv_req);
  ASSERT_OK(receiver->ws().RegisterExpectedLayerChunks(
      kUuid, {{DeltaReceiver::kPatchLayer, DeltaReceiver::kSegments}}));
  ASSERT_OK(
      receiver->ws().RegisterExpectedChunks(kUuid, DeltaReceiver::kSegments));

  tpu_sync::rpc::StartTransferRequest push_req;
  push_req.set_is_sender(true);
  push_req.set_skip_d2h(true);
  push_req.set_uuid(kUuid);
  for (size_t j = 0; j < DeltaReceiver::kSegments; ++j) {
    tpu_sync::rpc::ShardPushEntryProto* entry =
        (*push_req.mutable_shard_push_schedules())[j].add_entries();
    entry->set_dst_peer(
        absl::StrCat("localhost:", *receiver->ws().local_port()));
    entry->set_dst_shard_idx(0);
    entry->set_src_offset_bytes(0);
    entry->set_dst_offset_bytes(j * seg_bytes);
    entry->set_size_bytes(seg_bytes);
    entry->set_count(1);
    entry->set_layer_idx(DeltaReceiver::kPatchLayer);
  }
  ASSERT_OK(sender->PushWeightsResharded(push_req));

  EXPECT_EQ(sender->GetMetrics().last_h2h_bytes, expected_active_bytes);
  EXPECT_OK(receiver->ws().WaitForTransferCompletion(kUuid));
  EXPECT_EQ(receiver->WeightOnDevice(),
            DeltaReceiver::Tiled(DeltaReceiver::DeviceSlice(weights_2)));
  EXPECT_EQ(receiver->ws().StagingGeneration(0), kUuid);
  // Stale tail bytes after active entries were never overwritten on the wire.
  for (size_t j = 0; j < DeltaReceiver::kSegments; ++j) {
    EXPECT_EQ(dst_patch[j * seg_bytes + seg_active_bytes[j]], 0xAA);
  }

  // Wrong new_generation in header must fall back to full seg_bytes (no clamp).
  constexpr uint64_t kMismatchUuid = 12;
  receiver->ws().StoreSkipTiling(kMismatchUuid, recv_req);
  ASSERT_OK(receiver->ws().RegisterExpectedLayerChunks(
      kMismatchUuid, {{DeltaReceiver::kPatchLayer, DeltaReceiver::kSegments}}));
  ASSERT_OK(receiver->ws().RegisterExpectedChunks(kMismatchUuid,
                                                  DeltaReceiver::kSegments));
  push_req.set_uuid(kMismatchUuid);
  ASSERT_OK(sender->PushWeightsResharded(push_req));
  EXPECT_EQ(sender->GetMetrics().last_h2h_bytes,
            DeltaReceiver::kSegments * seg_bytes);
  EXPECT_THAT(receiver->ws().WaitForTransferCompletion(kMismatchUuid),
              absl_testing::StatusIs(absl::StatusCode::kFailedPrecondition));

  // Invalid segment status in header must also fall back to full seg_bytes.
  constexpr uint64_t kBadStatusUuid = 11;
  receiver->ws().ForgetPushProgress(kBadStatusUuid);
  TF_ASSERT_OK_AND_ASSIGN(
      absl::Span<uint8_t> src0,
      sender->GetHostBuffer(/*layer_idx=*/DeltaReceiver::kPatchLayer, 0));
  reinterpret_cast<uint32_t*>(src0.data())[delta::kHeaderWordStatus] = 99;
  receiver->ws().StoreSkipTiling(kBadStatusUuid, recv_req);
  ASSERT_OK(receiver->ws().RegisterExpectedLayerChunks(
      kBadStatusUuid,
      {{DeltaReceiver::kPatchLayer, DeltaReceiver::kSegments}}));
  ASSERT_OK(receiver->ws().RegisterExpectedChunks(kBadStatusUuid,
                                                  DeltaReceiver::kSegments));
  push_req.set_uuid(kBadStatusUuid);
  ASSERT_OK(sender->PushWeightsResharded(push_req));
  EXPECT_EQ(sender->GetMetrics().last_h2h_bytes,
            seg_bytes + (expected_active_bytes - seg_active_bytes[0]));
  EXPECT_THAT(receiver->ws().WaitForTransferCompletion(kBadStatusUuid),
              absl_testing::StatusIs(absl::StatusCode::kDataLoss));
}

TEST_F(WeightSynchronizerTest,
       DeltaRelayPreTiledSingleSegmentShortSendClampsWireBytes) {
  std::unique_ptr<xla::PjRtClient> client = CpuClient();
  // One sender shard per receiver device slice ({2, 1, 1} over [8, 16, 32]) so
  // the PRE_TILED relay buffer holds num_segs == 1 (non-strided clamping).
  constexpr size_t kSliceBytes = DeltaReceiver::kWeightBytes;
  constexpr uint32_t kCapacity = 64;
  constexpr size_t kPatchLayer = 1;
  struct SingleSegReceiver {
    std::unique_ptr<xla::PjRtBuffer> buf;
    std::optional<raiden::RaidenBufferHandle> handle;
    std::unique_ptr<WeightSynchronizerBase> ws;
  };
  auto make_receiver = [&]() -> SingleSegReceiver {
    SingleSegReceiver r;
    std::vector<int8_t> zeros(kSliceBytes, 0);
    absl::StatusOr<xla::PjRtMemorySpace*> memory_space =
        client->addressable_devices()[0]->default_memory_space();
    CHECK_OK(memory_space);
    absl::StatusOr<std::unique_ptr<xla::PjRtBuffer>> buf =
        client->BufferFromHostBuffer(
            zeros.data(), xla::PrimitiveType::S8, {4, 16, 32}, std::nullopt,
            xla::PjRtClient::HostBufferSemantics::
                kImmutableUntilTransferCompletes,
            nullptr, *memory_space, nullptr);
    CHECK_OK(buf);
    r.buf = *std::move(buf);
    absl::StatusOr<raiden::RaidenBufferHandle> handle =
        raiden::RaidenBufferHandle::Acquire(r.buf.get());
    CHECK_OK(handle);
    handle->shape = DeltaReceiver::WeightShape();
    r.handle = *std::move(handle);
    DeltaSyncOptions opts;
    opts.layers.push_back({
        .weight_layer_idx = 0,
        .patch_capacity = kCapacity,
        .global_dimensions = {8, 16, 32},
        .sender_shards_per_dimension = {2, 1, 1},
        .shard_boxes = {{.start = {4, 0, 0}, .size = {4, 16, 32}}},
    });
    absl::StatusOr<std::unique_ptr<WeightSynchronizerBase>> ws =
        WeightSynchronizerBase::CreateWithDelta(
            {{*r.handle}}, opts, /*local_port=*/0,
            /*unsafe_skip_buffer_lock=*/false, /*parallelism=*/2,
            /*listener_port=*/std::nullopt, /*bind_ip=*/std::nullopt,
            /*layer_names=*/{}, /*auto_h2d=*/true);
    CHECK_OK(ws);
    r.ws = *std::move(ws);
    return r;
  };
  SingleSegReceiver seed = make_receiver();
  SingleSegReceiver relay = make_receiver();
  ASSERT_TRUE(relay.ws->local_port().has_value());
  ASSERT_THAT(seed.ws->delta_patch_layers()[0].segments_per_shard,
              ::testing::ElementsAre(1));

  const std::vector<uint8_t> slice_1 =
      DeltaReceiver::DeviceSlice(RandomGlobalWeights(1));
  const std::vector<uint8_t> slice_2 =
      DeltaReceiver::DeviceSlice(ChangeWeights(RandomGlobalWeights(1), 12, 2));
  auto receive_full = [&](WeightSynchronizerBase& ws, uint64_t uuid) {
    TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> buf, ws.GetHostBuffer(0, 0));
    std::memcpy(buf.data(), slice_1.data(), slice_1.size());
    tpu_sync::rpc::StartTransferRequest req;
    req.set_host_tiling_mode(kOnArrival);
    ws.StoreSkipTiling(uuid, req);
    ASSERT_OK(ws.RegisterExpectedLayerChunks(uuid, {{0, 1}}));
    ASSERT_OK(ws.OnLayerDataReceived(0, uuid));
    ASSERT_OK(ws.OnDataReceived(uuid));
  };
  receive_full(*seed.ws, /*uuid=*/10);
  receive_full(*relay.ws, /*uuid=*/10);

  TF_ASSERT_OK_AND_ASSIGN(
      const delta::SegmentLayout seg_layout,
      delta::SegmentLayout::Create(kSliceBytes, /*element_size=*/1, kCapacity));
  const size_t seg_bytes = seg_layout.total_words() * sizeof(uint32_t);
  constexpr uint64_t kUuid = 11;

  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> relay_patch,
                       relay.ws->GetHostBuffer(kPatchLayer, 0));
  std::memset(relay_patch.data(), 0xBB, relay_patch.size());

  tpu_sync::rpc::StartTransferRequest relay_req;
  relay_req.set_host_tiling_mode(tpu_sync::rpc::HOST_TILING_MODE_PRE_TILED);
  relay.ws->StoreSkipTiling(kUuid, relay_req);
  ASSERT_OK(relay.ws->RegisterExpectedLayerChunks(kUuid, {{kPatchLayer, 1}}));
  ASSERT_OK(relay.ws->RegisterExpectedChunks(kUuid, 1));

  tpu_sync::rpc::StartTransferRequest seed_req;
  seed_req.set_host_tiling_mode(kOnArrival);
  seed.ws->StoreSkipTiling(kUuid, seed_req);
  ASSERT_OK(seed.ws->RegisterExpectedLayerChunks(kUuid, {{kPatchLayer, 1}}));

  tpu_sync::rpc::StartTransferRequest push_req;
  push_req.set_is_sender(true);
  push_req.set_skip_d2h(true);
  push_req.set_uuid(kUuid);
  push_req.set_host_tiling_mode(tpu_sync::rpc::HOST_TILING_MODE_PRE_TILED);
  tpu_sync::rpc::ShardPushEntryProto* entry =
      (*push_req.mutable_shard_push_schedules())[0].add_entries();
  entry->set_dst_peer(absl::StrCat("localhost:", *relay.ws->local_port()));
  entry->set_dst_shard_idx(0);
  entry->set_size_bytes(seg_bytes);
  entry->set_count(1);
  entry->set_layer_idx(kPatchLayer);

  absl::Status push_status;
  std::thread pusher(
      [&] { push_status = seed.ws->PushWeightsResharded(push_req); });
  absl::Cleanup join_pusher = [&] {
    if (pusher.joinable()) pusher.join();
  };

  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> seed_patch,
                       seed.ws->GetHostBuffer(kPatchLayer, 0));
  std::vector<uint8_t> staging = slice_1;
  absl::Span<uint32_t> dst_words(
      reinterpret_cast<uint32_t*>(seed_patch.data()), seg_layout.total_words());
  TF_ASSERT_OK_AND_ASSIGN(
      const delta::EncodeResult enc,
      delta::EncodeSegment(seg_layout,
                           {.base_generation = 10, .new_generation = kUuid},
                           slice_2, absl::MakeSpan(staging), dst_words));
  ASSERT_EQ(enc.status, delta::SegmentStatus::kOk);
  const size_t active_bytes = (delta::kSegmentHeaderWords +
                               seg_layout.num_pages() + enc.entry_count) *
                              sizeof(uint32_t);
  ASSERT_LT(active_bytes, seg_bytes / 2);

  ASSERT_OK(seed.ws->OnLayerDataReceived(kPatchLayer, kUuid));
  ASSERT_OK(seed.ws->OnDataReceived(kUuid));
  std::move(join_pusher).Invoke();
  ASSERT_OK(push_status);

  EXPECT_EQ(seed.ws->GetMetrics().last_h2h_bytes, active_bytes);
  EXPECT_OK(seed.ws->WaitForTransferCompletion(kUuid));
  EXPECT_OK(relay.ws->WaitForTransferCompletion(kUuid));
  EXPECT_EQ(relay.ws->StagingGeneration(0), kUuid);
  std::vector<uint8_t> relay_dev(kSliceBytes, 0xEE);
  ASSERT_OK(
      relay.handle->CopyRawDeviceToHost(relay_dev.data(), 0, kSliceBytes)
          .Await());
  EXPECT_EQ(relay_dev, DeltaReceiver::Tiled(slice_2));
  EXPECT_EQ(relay_patch[active_bytes], 0xBB);
  seed.ws->ForgetPushProgress(kUuid);
  relay.ws->ForgetPushProgress(kUuid);
}

TEST_F(WeightSynchronizerTest,
       DeltaUndeliveredPatchDoesNotBlockOrFailSubsequentFullH2d) {
  std::unique_ptr<xla::PjRtClient> client = CpuClient();
  for (bool forget_undelivered : {true, false}) {
    SCOPED_TRACE(absl::StrCat("forget_undelivered=", forget_undelivered));
    std::unique_ptr<DeltaReceiver> receiver =
        DeltaReceiver::Create(client.get(), /*auto_h2d=*/false);
    ASSERT_NE(receiver, nullptr);
    WeightSynchronizerBase& ws = receiver->ws();
    const std::vector<uint8_t> weights_1 = RandomGlobalWeights(1);
    const std::vector<uint8_t> weights_2 = ChangeWeights(weights_1, 40, 2);

    ASSERT_OK(receiver->ReceiveFull(/*uuid=*/10, weights_1, DenseValues(0),
                                    kOnArrival));
    // Arm a DELTA round in ON_ARRIVAL whose patch never arrives.
    tpu_sync::rpc::StartTransferRequest req;
    req.set_host_tiling_mode(kOnArrival);
    ws.StoreSkipTiling(/*uuid=*/11, req);
    ASSERT_OK(ws.RegisterExpectedLayerChunks(
        /*uuid=*/11, {{DeltaReceiver::kPatchLayer, 1}}));
    if (forget_undelivered) {
      ws.ForgetPushProgress(/*uuid=*/11);
    }

    // Recovery FULL round arms only weight layers; H2d() must neither hang on
    // the stale patch signal nor fail with CancelledError.
    ASSERT_OK(receiver->ReceiveFull(/*uuid=*/12, weights_2, DenseValues(5),
                                    kOnArrival));
    TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture h2d, ws.H2d(/*uuid=*/12));
    EXPECT_OK(h2d.Await());
    EXPECT_EQ(receiver->WeightOnDevice(),
              DeltaReceiver::Tiled(DeltaReceiver::DeviceSlice(weights_2)));
    EXPECT_EQ(receiver->DenseOnDevice(), DenseTiled(DenseValues(5)));
    if (!forget_undelivered) {
      ws.ForgetPushProgress(/*uuid=*/11);
    }
  }
}

TEST_F(WeightSynchronizerTest,
       DeltaExplicitH2dWaitsForPatchApplicationAndPropagatesError) {
  std::unique_ptr<xla::PjRtClient> client = CpuClient();
  for (tpu_sync::rpc::HostTilingMode tiling : {kOnArrival, kDeferred}) {
    SCOPED_TRACE(absl::StrCat("tiling=", tiling));
    std::unique_ptr<DeltaReceiver> receiver =
        DeltaReceiver::Create(client.get(), /*auto_h2d=*/false);
    ASSERT_NE(receiver, nullptr);
    WeightSynchronizerBase& ws = receiver->ws();
    const std::vector<uint8_t> weights_1 = RandomGlobalWeights(1);
    const std::vector<uint8_t> weights_2 = ChangeWeights(weights_1, 50, 2);

    ASSERT_OK(receiver->ReceiveFull(/*uuid=*/10, weights_1, DenseValues(0),
                                    tiling));
    TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture h2d_10, ws.H2d(/*uuid=*/10));
    ASSERT_OK(h2d_10.Await());

    // Arm round 11 and deliver OnLayerDataReceived (releasing patch tile_ready
    // immediately), but hold OnDataReceived until after H2d() is blocked.
    receiver->WritePatches(weights_1, weights_2, /*base_generation=*/10,
                           /*new_generation=*/11);
    tpu_sync::rpc::StartTransferRequest req;
    req.set_host_tiling_mode(tiling);
    ws.StoreSkipTiling(/*uuid=*/11, req);
    ASSERT_OK(ws.RegisterExpectedLayerChunks(
        /*uuid=*/11, {{DeltaReceiver::kPatchLayer, 1}}));
    ASSERT_OK(ws.OnLayerDataReceived(DeltaReceiver::kPatchLayer, /*uuid=*/11));

    absl::Notification h2d_started;
    absl::Notification h2d_finished;
    absl::Status h2d_status;
    std::thread h2d_thread([&] {
      h2d_started.Notify();
      absl::StatusOr<raiden::PjRtCopyFuture> f = ws.H2d(/*uuid=*/11);
      h2d_status = f.ok() ? f->Await() : f.status();
      h2d_finished.Notify();
    });
    absl::Cleanup join_h2d = [&] {
      if (!h2d_finished.HasBeenNotified()) ws.DrainPendingH2d();
      if (h2d_thread.joinable()) h2d_thread.join();
    };
    h2d_started.WaitForNotification();
    EXPECT_FALSE(h2d_finished.WaitForNotificationWithTimeout(
        absl::Milliseconds(30)));

    ASSERT_OK(ws.OnDataReceived(/*uuid=*/11));
    std::move(join_h2d).Invoke();
    ASSERT_OK(h2d_status);
    EXPECT_EQ(receiver->WeightOnDevice(),
              DeltaReceiver::Tiled(DeltaReceiver::DeviceSlice(weights_2)));

    // A rejected delta patch must propagate its error to H2d().
    receiver->WritePatches(weights_2, weights_1, /*base_generation=*/11,
                           /*new_generation=*/12);
    receiver->PatchWords()[17] ^= 0x100;
    EXPECT_THAT(receiver->ReceiveDelta(/*uuid=*/12, nullptr, tiling),
                absl_testing::StatusIs(absl::StatusCode::kDataLoss));
    EXPECT_THAT(ws.H2d(/*uuid=*/12).status(),
                absl_testing::StatusIs(absl::StatusCode::kDataLoss));
    EXPECT_EQ(receiver->WeightOnDevice(),
              DeltaReceiver::Tiled(DeltaReceiver::DeviceSlice(weights_2)));
  }
}

TEST_F(WeightSynchronizerTest, DeltaLegacyBlockPushClearsStagingGeneration) {
  std::unique_ptr<xla::PjRtClient> client = CpuClient();
  std::unique_ptr<DeltaReceiver> receiver =
      DeltaReceiver::Create(client.get(), /*auto_h2d=*/false);
  ASSERT_NE(receiver, nullptr);
  WeightSynchronizerBase& ws = receiver->ws();
  const std::vector<uint8_t> weights_1 = RandomGlobalWeights(1);
  ASSERT_OK(receiver->ReceiveFull(/*uuid=*/10, weights_1, DenseValues(0),
                                  kOnArrival));
  ASSERT_EQ(ws.StagingGeneration(0), 10);
  ASSERT_EQ(ws.StagingGeneration(1), 10);

  // Even with auto_h2d=false (early return), OnBlockShardsReceived invalidates
  // previously recorded weight-layer generations.
  ASSERT_OK(ws.OnBlockShardsReceived(/*block_ids=*/{0}, /*shard_ids=*/{0},
                                     /*uuid=*/11));
  EXPECT_EQ(ws.StagingGeneration(0), 0);
  EXPECT_EQ(ws.StagingGeneration(1), 0);
}

TEST_F(WeightSynchronizerTest, DeltaValidateHandlesBoundShapeWithoutLayout) {
  std::unique_ptr<xla::PjRtClient> client = CpuClient();
  std::unique_ptr<DeltaReceiver> receiver =
      DeltaReceiver::Create(client.get(), /*auto_h2d=*/false);
  ASSERT_NE(receiver, nullptr);
  WeightSynchronizerBase& ws = receiver->ws();
  const std::vector<uint8_t> weights_1 = RandomGlobalWeights(1);
  const std::vector<uint8_t> weights_2 = ChangeWeights(weights_1, 20, 2);

  // Rebind layer 0 with a layout-less shape; validation must not CHECK-fail.
  raiden::RaidenBufferHandle no_layout = *receiver->weight_handle_for_test();
  no_layout.shape.clear_layout();
  ASSERT_OK(ws.BindWeights({{no_layout}, {*receiver->dense_handle_for_test()}},
                           []() {}));
  ASSERT_OK(receiver->ReceiveFull(/*uuid=*/10, weights_1, DenseValues(0),
                                  kDeferred));
  receiver->WritePatches(weights_1, weights_2, /*base_generation=*/10,
                         /*new_generation=*/11);
  ASSERT_OK(receiver->ReceiveDelta(/*uuid=*/11, nullptr, kDeferred));
  EXPECT_EQ(receiver->WeightStaging(), DeltaReceiver::DeviceSlice(weights_2));
  EXPECT_EQ(ws.StagingGeneration(0), 11);
}

TEST_F(WeightSynchronizerTest,
       DeltaTwoByteBf16MultiPageOverlappedApplyZeroEntryAndRelayShortSend) {
  std::unique_ptr<xla::PjRtClient> client = CpuClient();
  // 2D BF16 tensor [512, 512] with TPU packed BF16 layout T(8,128)(2,1).
  // Split {2, 1} on sender -> 2 segments of [256, 512] = 131,072 elements =
  // 2 pages per segment (element_size = 2 -> 65,536 elements/page).
  constexpr int64_t kRows = 512;
  constexpr int64_t kCols = 512;
  constexpr size_t kElems = static_cast<size_t>(kRows) * kCols;
  constexpr size_t kSegments = 2;
  constexpr size_t kSourceElems = kElems / kSegments;
  constexpr uint32_t kCapacity = 256;
  constexpr size_t kWeightLayer = 0;
  constexpr size_t kPatchLayer = 1;

  const xla::Shape tiled_shape = xla::ShapeUtil::MakeShapeWithDenseLayout(
      xla::PrimitiveType::BF16, {kRows, kCols}, /*minor_to_major=*/{1, 0},
      {xla::Tile({8, 128}), xla::Tile({2, 1})});
  const size_t tiled_bytes =
      tpu_raiden::weight_sync::GetTiledBufferElements(tiled_shape) * 2;
  auto tile_bf16 = [&](const std::vector<uint8_t>& logical) {
    std::vector<uint8_t> out(tiled_bytes, 0);
    CHECK_OK(tpu_raiden::weight_sync::TileBuffer(
        logical.data(), out.data(), tiled_shape, tiled_shape.layout()));
    return out;
  };
  struct Bf16Receiver {
    std::unique_ptr<xla::PjRtBuffer> buf;
    std::optional<raiden::RaidenBufferHandle> handle;
    std::unique_ptr<WeightSynchronizerBase> ws;
  };
  auto make_receiver = [&]() -> Bf16Receiver {
    Bf16Receiver r;
    std::vector<uint8_t> zeros(kElems * 2, 0);
    absl::StatusOr<xla::PjRtMemorySpace*> memory_space =
        client->addressable_devices()[0]->default_memory_space();
    CHECK_OK(memory_space);
    absl::StatusOr<std::unique_ptr<xla::PjRtBuffer>> buf =
        client->BufferFromHostBuffer(
            zeros.data(), xla::PrimitiveType::BF16, {kRows, kCols},
            /*byte_strides=*/std::nullopt,
            xla::PjRtClient::HostBufferSemantics::
                kImmutableUntilTransferCompletes,
            nullptr, *memory_space,
            /*device_layout=*/nullptr);
    CHECK_OK(buf);
    r.buf = *std::move(buf);
    absl::StatusOr<raiden::RaidenBufferHandle> handle =
        raiden::RaidenBufferHandle::Acquire(r.buf.get());
    CHECK_OK(handle);
    handle->shape = tiled_shape;
    r.handle = *std::move(handle);
    DeltaSyncOptions opts;
    DeltaLayerOptions layer;
    layer.weight_layer_idx = kWeightLayer;
    layer.patch_capacity = kCapacity;
    layer.global_dimensions = {kRows, kCols};
    layer.sender_shards_per_dimension = {static_cast<int64_t>(kSegments), 1};
    layer.shard_boxes = {{.start = {0, 0}, .size = {kRows, kCols}}};
    opts.layers.push_back(std::move(layer));
    absl::StatusOr<std::unique_ptr<WeightSynchronizerBase>> ws =
        WeightSynchronizerBase::CreateWithDelta(
            {{*r.handle}}, opts, /*local_port=*/0,
            /*unsafe_skip_buffer_lock=*/false, /*parallelism=*/2,
            /*listener_port=*/std::nullopt, /*bind_ip=*/std::nullopt,
            /*layer_names=*/{}, /*auto_h2d=*/true);
    CHECK_OK(ws);
    r.ws = *std::move(ws);
    return r;
  };
  auto read_device_tiled = [&](Bf16Receiver& r) {
    std::vector<uint8_t> bytes(tiled_bytes, 0xEE);
    CHECK_OK(
        r.handle->CopyRawDeviceToHost(bytes.data(), 0, tiled_bytes).Await());
    return bytes;
  };

  Bf16Receiver seed = make_receiver();
  Bf16Receiver relay = make_receiver();
  WeightSynchronizerBase* seed_ws = seed.ws.get();
  WeightSynchronizerBase* relay_ws = relay.ws.get();
  ASSERT_TRUE(relay_ws->local_port().has_value());

  const std::vector<DeltaPatchLayerInfo> patches =
      seed_ws->delta_patch_layers();
  ASSERT_THAT(patches, ::testing::SizeIs(1));
  // 16 header + 2 page directory words + 256 capacity.
  EXPECT_EQ(patches[0].segment_words, 16 + 2 + kCapacity);
  const size_t seg_words = patches[0].segment_words;
  const size_t seg_bytes = seg_words * sizeof(uint32_t);
  const size_t patch_bytes = kSegments * seg_bytes;

  // Deterministic initial BF16 weights + sparse multi-page changes across both
  // segments (page 0 and page 1 of each segment).
  std::vector<uint8_t> w1(kElems * 2);
  for (size_t i = 0; i < w1.size(); ++i) {
    w1[i] = static_cast<uint8_t>((i * 37 + 13) & 0xFF);
  }
  std::vector<uint8_t> w2 = w1;
  auto flip_u16 = [&](size_t elem, uint16_t mask) {
    w2[elem * 2] ^= static_cast<uint8_t>(mask & 0xFF);
    w2[elem * 2 + 1] ^= static_cast<uint8_t>(mask >> 8);
  };
  // Segment 0 (elems [0, 131072)): page 0 + page 1.
  flip_u16(0, 0x0001);
  flip_u16(65535, 0x8000);
  flip_u16(65536, 0x1234);
  flip_u16(131071, 0xABCD);
  // Segment 1 (elems [131072, 262144)): page 0 + page 1.
  flip_u16(131072 + 10, 0x00FF);
  flip_u16(131072 + 65536 + 50, 0xFF00);

  // Round 10: FULL transfer establishes base generation 10 on seed and relay.
  auto send_full = [&](WeightSynchronizerBase& ws, uint64_t uuid,
                       const std::vector<uint8_t>& logical) {
    tpu_sync::rpc::StartTransferRequest req;
    req.set_host_tiling_mode(kOnArrival);
    ws.StoreSkipTiling(uuid, req);
    ASSERT_OK(ws.RegisterExpectedLayerChunks(uuid, {{kWeightLayer, 1}}));
    ASSERT_OK(ws.RegisterExpectedChunks(uuid, 1));
    TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> host_buf,
                         ws.GetHostBuffer(kWeightLayer, 0));
    std::memcpy(host_buf.data(), logical.data(), logical.size());
    ASSERT_OK(ws.OnLayerDataReceived(kWeightLayer, uuid));
    ASSERT_OK(ws.OnDataReceived(uuid));
    ASSERT_OK(ws.WaitForTransferCompletion(uuid));
  };
  send_full(*seed_ws, /*uuid=*/10, w1);
  send_full(*relay_ws, /*uuid=*/10, w1);

  TF_ASSERT_OK_AND_ASSIGN(const delta::SegmentLayout seg_layout,
                       delta::SegmentLayout::Create(
                           kSourceElems, /*element_size=*/2, kCapacity));
  ASSERT_EQ(seg_layout.num_pages(), 2);

  auto run_relay_delta_round = [&](uint64_t base_gen, uint64_t uuid,
                                   const std::vector<uint8_t>& prev_w,
                                   const std::vector<uint8_t>& next_w,
                                   size_t expected_applied) {
    TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> relay_patch,
                         relay_ws->GetHostBuffer(kPatchLayer, 0));
    std::memset(relay_patch.data(), 0xBB, relay_patch.size());

    tpu_sync::rpc::StartTransferRequest relay_req;
    relay_req.set_host_tiling_mode(tpu_sync::rpc::HOST_TILING_MODE_PRE_TILED);
    relay_ws->StoreSkipTiling(uuid, relay_req);
    ASSERT_OK(relay_ws->RegisterExpectedLayerChunks(uuid, {{kPatchLayer, 1}}));
    ASSERT_OK(relay_ws->RegisterExpectedChunks(uuid, 1));

    tpu_sync::rpc::StartTransferRequest seed_req;
    seed_req.set_host_tiling_mode(kOnArrival);
    seed_ws->StoreSkipTiling(uuid, seed_req);
    ASSERT_OK(seed_ws->RegisterExpectedLayerChunks(uuid, {{kPatchLayer, 1}}));

    tpu_sync::rpc::StartTransferRequest push_req;
    push_req.set_is_sender(true);
    push_req.set_skip_d2h(true);
    push_req.set_uuid(uuid);
    push_req.set_host_tiling_mode(tpu_sync::rpc::HOST_TILING_MODE_PRE_TILED);
    tpu_sync::rpc::ShardPushEntryProto* entry =
        (*push_req.mutable_shard_push_schedules())[0].add_entries();
    entry->set_dst_peer(absl::StrCat("localhost:", *relay_ws->local_port()));
    entry->set_dst_shard_idx(0);
    entry->set_src_offset_bytes(0);
    entry->set_dst_offset_bytes(0);
    entry->set_size_bytes(patch_bytes);
    entry->set_count(1);
    entry->set_layer_idx(kPatchLayer);

    absl::Status push_status;
    std::thread pusher(
        [&] { push_status = seed_ws->PushWeightsResharded(push_req); });
    absl::Cleanup join_pusher = [&] {
      if (pusher.joinable()) pusher.join();
    };

    TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> seed_patch,
                         seed_ws->GetHostBuffer(kPatchLayer, 0));
    size_t max_active_bytes = 0;
    for (size_t j = 0; j < kSegments; ++j) {
      std::vector<uint8_t> staging(prev_w.begin() + j * kSourceElems * 2,
                                   prev_w.begin() + (j + 1) * kSourceElems * 2);
      const absl::Span<const uint8_t> new_slice(
          next_w.data() + j * kSourceElems * 2, kSourceElems * 2);
      absl::Span<uint32_t> dst_words(
          reinterpret_cast<uint32_t*>(seed_patch.data() + j * seg_bytes),
          seg_words);
      TF_ASSERT_OK_AND_ASSIGN(
          const delta::EncodeResult enc,
          delta::EncodeSegment(
              seg_layout, {.base_generation = base_gen, .new_generation = uuid},
              new_slice, absl::MakeSpan(staging), dst_words));
      ASSERT_EQ(enc.status, delta::SegmentStatus::kOk);
      max_active_bytes = std::max<size_t>(
          max_active_bytes, (delta::kSegmentHeaderWords +
                             seg_layout.num_pages() + enc.entry_count) *
                                sizeof(uint32_t));
    }

    ASSERT_OK(seed_ws->OnLayerDataReceived(kPatchLayer, uuid));
    ASSERT_OK(seed_ws->OnDataReceived(uuid));
    std::move(join_pusher).Invoke();
    ASSERT_OK(push_status);

    EXPECT_EQ(seed_ws->GetMetrics().last_h2h_bytes,
              kSegments * max_active_bytes);
    EXPECT_OK(seed_ws->WaitForTransferCompletion(uuid));
    EXPECT_OK(relay_ws->WaitForTransferCompletion(uuid));
    EXPECT_EQ(seed_ws->GetMetrics().last_delta_applied_elements,
              expected_applied);
    EXPECT_EQ(relay_ws->GetMetrics().last_delta_applied_elements,
              expected_applied);
    EXPECT_EQ(seed_ws->StagingGeneration(kWeightLayer), uuid);
    EXPECT_EQ(relay_ws->StagingGeneration(kWeightLayer), uuid);
    const std::vector<uint8_t> expected_tiled = tile_bf16(next_w);
    EXPECT_EQ(read_device_tiled(seed), expected_tiled);
    EXPECT_EQ(read_device_tiled(relay), expected_tiled);
    for (size_t j = 0; j < kSegments; ++j) {
      EXPECT_EQ(relay_patch[j * seg_bytes + max_active_bytes], 0xBB);
    }
    seed_ws->ForgetPushProgress(uuid);
    relay_ws->ForgetPushProgress(uuid);
  };

  // Round 11: multi-page BF16 delta (6 changed elements across 2 segments / 4
  // pages); active wire bytes = 2 * (16 + 2 + 4) * 4 = 176 B vs 2,192 B full.
  run_relay_delta_round(/*base_gen=*/10, /*uuid=*/11, w1, w2,
                        /*expected_applied=*/6);

  // Round 12: 0-change frozen BF16 delta (entry_count == 0); active wire bytes
  // = 2 * (16 + 2 + 0) * 4 = 144 B (header + 2-word directory only).
  run_relay_delta_round(/*base_gen=*/11, /*uuid=*/12, w2, w2,
                        /*expected_applied=*/0);
}

}  // namespace

class WeightSynchronizerBaseTestPeer {
 public:
  using ReadPin = WeightSynchronizerBase::StagingReadPin;
  using H2dRoundTracker = WeightSynchronizerBase::H2dRoundTracker;
  using H2dRoundSnapshot = WeightSynchronizerBase::H2dRoundSnapshot;
  using LayerH2dSpan = WeightSynchronizerBase::LayerH2dSpan;

  static void SetMaxFinishedReceives(WeightSynchronizerBase& ws, size_t max) {
    DCHECK_GE(max, 1u) << "max_finished_receives must be at least 1";
    absl::MutexLock l(ws.receive_state_mu_);
    ws.max_finished_receives_ = max;
  }
  static bool IsActive(const WeightSynchronizerBase& ws, uint64_t id) {
    absl::MutexLock l(ws.receive_state_mu_);
    return ws.active_receive_uuid_ == id;
  }
  static bool HasLiveSession(const WeightSynchronizerBase& ws, uint64_t id) {
    absl::MutexLock l(ws.receive_state_mu_);
    return ws.live_receive_uuids_.contains(id);
  }
  static std::shared_ptr<TransferSession> AnySession(
      const WeightSynchronizerBase& ws, uint64_t id) {
    absl::MutexLock l(ws.receive_state_mu_);
    auto it = ws.receives_.find(id);
    return it != ws.receives_.end() ? it->second.session : nullptr;
  }
  static bool HasHostAllocator(const WeightSynchronizerBase& ws) {
    return ws.host_allocator_ != nullptr;
  }
  static bool HasSkipTiling(const WeightSynchronizerBase& ws, uint64_t id) {
    absl::MutexLock l(ws.skip_tiling_mu_);
    return ws.uuid_to_skip_tiling_.contains(id);
  }
  static std::optional<WeightVersion> StagedVersion(
      const WeightSynchronizerBase& ws) {
    absl::MutexLock l(ws.receive_state_mu_);
    return ws.staged_version_ != nullptr
               ? std::optional<WeightVersion>(ws.staged_version_->version)
               : std::nullopt;
  }
  static absl::StatusOr<WeightSynchronizerBase::StagingReadPin> AcquireReadPin(
      WeightSynchronizerBase& ws, const WeightVersion& version) {
    return WeightSynchronizerBase::StagingReadPin::Acquire(ws, version);
  }
  static void StageForTest(WeightSynchronizerBase& ws,
                           const WeightVersion& version) {
    absl::MutexLock l(ws.receive_state_mu_);
    DCHECK_EQ(ws.active_receive_uuid_, uint64_t{0});
    DCHECK_EQ(ws.active_read_pins_, 0);
    ws.staged_version_ =
        std::make_shared<const WeightSynchronizerBase::StagedVersion>(
            WeightSynchronizerBase::StagedVersion{.version = version});
  }
  static absl::StatusOr<WeightSynchronizerBase::StagingReadPin>
  StageAndPinForTest(WeightSynchronizerBase& ws,
                     const WeightVersion& version = WeightVersion::Default()) {
    StageForTest(ws, version);
    return WeightSynchronizerBase::StagingReadPin::Acquire(ws, version);
  }
  static absl::Status WaitForPatchReady(WeightSynchronizerBase& ws,
                                        size_t weight_layer_idx) {
    std::shared_ptr<WeightSynchronizerBase::LayerTileReady> ready;
    {
      absl::MutexLock l(ws.tile_ready_mu_);
      if (weight_layer_idx < ws.layer_patch_ready_.size()) {
        ready = ws.layer_patch_ready_[weight_layer_idx];
      }
    }
    if (ready == nullptr) {
      return absl::FailedPreconditionError("layer patch ready not armed");
    }
    return ready->Wait();
  }
  static absl::Status WaitForTileReady(WeightSynchronizerBase& ws,
                                       size_t layer_idx) {
    std::shared_ptr<WeightSynchronizerBase::LayerTileReady> ready;
    {
      absl::MutexLock l(ws.tile_ready_mu_);
      if (layer_idx < ws.layer_tile_ready_.size()) {
        ready = ws.layer_tile_ready_[layer_idx];
      }
    }
    if (ready == nullptr) {
      return absl::FailedPreconditionError("layer tile ready not armed");
    }
    return ready->Wait();
  }
  static bool IsTransferCompleted(const WeightSynchronizerBase& ws,
                                  uint64_t uuid) {
    absl::MutexLock l(ws.completed_transfers_mu_);
    return ws.completed_transfers_.contains(uuid);
  }
  static bool HasPendingH2dState(const WeightSynchronizerBase& ws,
                                 uint64_t uuid) {
    absl::MutexLock l(ws.pending_h2d_mu_);
    return ws.pending_h2d_states_.contains(uuid);
  }
};

namespace {
absl::Status WaitForPatchReadyForTest(WeightSynchronizerBase& ws,
                                      size_t weight_layer_idx) {
  return WeightSynchronizerBaseTestPeer::WaitForPatchReady(ws,
                                                           weight_layer_idx);
}
using ::absl::StatusCode;
using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::_;
using ::testing::AllOf;
using ::testing::Field;
using ::testing::HasSubstr;
using ::testing::Not;
using ::testing::Optional;
using Peer = WeightSynchronizerBaseTestPeer;

::testing::Matcher<VersionedReceiveAwaitResult> CommittedVersion(
    const WeightVersion& version) {
  return AllOf(
      Field("state", &VersionedReceiveAwaitResult::state,
            VersionedReceiveState::kCommitted),
      Field("version", &VersionedReceiveAwaitResult::version, version));
}

::testing::Matcher<VersionedReceiveAwaitResult> InProgress() {
  return Field("state", &VersionedReceiveAwaitResult::state,
               VersionedReceiveState::kInProgress);
}

MATCHER(RefusesPushes, "refuses pushes") {
  if (arg == nullptr) {
    *result_listener << "which is null";
    return false;
  }
  if (arg->TryBeginOp()) {
    arg->EndOp();
    *result_listener << "which accepted TryBeginOp()";
    return false;
  }
  return true;
}

MATCHER_P(SessionStatusIs, status_matcher, "") {
  if (arg == nullptr) {
    *result_listener << "which is null";
    return false;
  }
  return ::testing::ExplainMatchResult(status_matcher, arg->GetStatus(),
                                       result_listener);
}

MATCHER(SessionDone, "is done") {
  if (arg == nullptr) {
    *result_listener << "which is null";
    return false;
  }
  return arg->GetDoneFuture().IsReady();
}

MATCHER(SessionDraining, "is draining") {
  if (arg == nullptr) {
    *result_listener << "which is null";
    return false;
  }
  return arg->IsDraining();
}

template <typename Pred>
bool WaitUntil(Pred&& pred) {
  for (absl::Time end = absl::Now() + absl::Seconds(5); !pred();) {
    if (absl::Now() >= end) return false;
    absl::SleepFor(absl::Milliseconds(1));
  }
  return true;
}

tpu_sync::rpc::StartTransferRequest MakeRecvReq(
    int64_t uuid,
    std::initializer_list<std::pair<int32_t, int64_t>> chunks = {{0, 1}}) {
  tpu_sync::rpc::StartTransferRequest req;
  req.set_uuid(uuid);
  for (auto [l, c] : chunks)
    (*req.mutable_expected_layer_chunk_counts())[l] = c;
  return req;
}

constexpr absl::Duration kWait = absl::Seconds(5);
constexpr absl::Duration kShort = absl::Milliseconds(20);

std::future<absl::Status> PrepareAsync(
    WeightSynchronizerBase& ws, tpu_sync::rpc::StartTransferRequest req) {
  return std::async(std::launch::async, [&ws, req = std::move(req)] {
    return ws.PrepareVersionedReceive(req, {.drain_timeout = kWait});
  });
}

// Delivers one received chunk of `layer` (shard 0) to the session that
// `transport_delegate` returns for `uuid`, as RawBufferTransport does once the
// chunk's bytes are in host memory. Does not bracket the call with
// TryBeginOp()/EndOp(); tests that need an op in flight call TryBeginOp()
// themselves.
absl::Status DeliverChunk(
    const transport::BlockTransportDelegate& transport_delegate, uint64_t uuid,
    size_t layer) {
  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<TransferSession> session,
                        transport_delegate.GetSession(uuid));
  const int shard = 0;
  return session->OnDataReceived(layer, /*minor_dimension_indices=*/{},
                                 absl::MakeConstSpan(&shard, 1));
}

absl::Status H2dWithVersionAndWait(WeightSynchronizerBase& ws,
                                   const WeightVersion& version) {
  ABSL_ASSIGN_OR_RETURN(raiden::PjRtCopyFuture future,
                        ws.H2d(/*uuid=*/0, version));
  return future.Await();
}

TEST_F(WeightSynchronizerTest,
       VersionedReceivePrepareGetSessionAndDeliverChunks) {
  TF_ASSERT_OK_AND_ASSIGN(auto ws, LayerNotifyingSynchronizer::CreateCpu(2, 4096));
  TF_ASSERT_OK_AND_ASSIGN(auto pin, Peer::StageAndPinForTest(*ws));
  auto prep = PrepareAsync(*ws, MakeRecvReq(101, {{0, 1}, {1, 1}}));
  ASSERT_TRUE(WaitUntil([&] { return Peer::IsActive(*ws, 101); }));
  EXPECT_EQ(Peer::StagedVersion(*ws), std::nullopt);
  EXPECT_THAT(ws->GetSession(999999), StatusIs(StatusCode::kNotFound));
  TF_ASSERT_OK_AND_ASSIGN(auto pending, ws->GetSession(101));
  EXPECT_THAT(pending, AllOf(RefusesPushes(), Not(SessionDraining())));
  pin = {};
  ABSL_ASSERT_OK(prep.get());
  TF_ASSERT_OK_AND_ASSIGN(auto s, ws->GetSession(101));
  EXPECT_EQ(s, pending);
  ASSERT_TRUE(s->TryBeginOp());
  s->EndOp();
  EXPECT_FALSE(s->GetDoneFuture().IsReady());
  ABSL_ASSERT_OK(DeliverChunk(*ws, 101, 0));
  EXPECT_FALSE(s->GetDoneFuture().IsReady());
  ABSL_ASSERT_OK(DeliverChunk(*ws, 101, 1));
  EXPECT_TRUE(s->GetDoneFuture().IsReady());
  ABSL_EXPECT_OK(s->GetStatus());
}

TEST_F(WeightSynchronizerTest, VersionedReceiveInputValidationAndSpecMatching) {
  TF_ASSERT_OK_AND_ASSIGN(auto ws, LayerNotifyingSynchronizer::CreateCpu(2, 4096));
  auto bad_req = [&](const char* name, auto mutate) {
    auto r = MakeRecvReq(200);
    VersionedReceiveOptions o;
    mutate(r, o);
    EXPECT_THAT(ws->PrepareVersionedReceive(r, o),
                StatusIs(StatusCode::kInvalidArgument))
        << name;
  };
  auto bad_chunk = [&](const char* n, int l, int c) {
    bad_req(n, [l, c](auto& r, auto&) {
      (*r.mutable_expected_layer_chunk_counts())[l] = c;
    });
  };
  using Mode = tpu_sync::rpc::HostTilingMode;
  bad_req("zero_uuid", [](auto& r, auto&) { r.set_uuid(0); });
  bad_req("neg_uuid", [](auto& r, auto&) { r.set_uuid(-5); });
  bad_req("is_sender", [](auto& r, auto&) { r.set_is_sender(true); });
  bad_req("bad_tiling", [](auto& r, auto&) {
    r.set_host_tiling_mode(static_cast<Mode>(99));
  });
  bad_req("neg_skip",
          [](auto& r, auto&) { (*r.mutable_skip_tiling())[-1] = 1; });
  bad_req("oob_skip",
          [](auto& r, auto&) { (*r.mutable_skip_tiling())[2] = 1; });
  bad_chunk("neg_layer", -1, 1);
  bad_chunk("oob_zero", 999, 0);
  bad_chunk("neg_count", 0, -1);
  bad_req("neg_drain", [](auto&, auto& o) { o.drain_timeout = -kShort; });
  bad_req("neg_recv", [](auto&, auto& o) { o.receive_timeout = -kShort; });
  auto on_arrival = MakeRecvReq(200);
  on_arrival.set_host_tiling_mode(tpu_sync::rpc::HOST_TILING_MODE_ON_ARRIVAL);
  EXPECT_THAT(ws->PrepareVersionedReceive(on_arrival, {}),
              StatusIs(StatusCode::kUnimplemented, HasSubstr("ON_ARRIVAL")));

  TF_ASSERT_OK_AND_ASSIGN(auto v1, WeightVersion::FromBytes("v1", "version"));
  TF_ASSERT_OK_AND_ASSIGN(auto v2, WeightVersion::FromBytes("v2", "version"));
  auto base = MakeRecvReq(201, {{0, 2}});
  base.set_host_tiling_mode(tpu_sync::rpc::HOST_TILING_MODE_UNSPECIFIED);
  (*base.mutable_skip_tiling())[0] = true;
  ABSL_ASSERT_OK(ws->PrepareVersionedReceive(base, {.version = v1}));
  TF_ASSERT_OK_AND_ASSIGN(auto s, ws->GetSession(201));
  auto eq = base;
  eq.set_host_tiling_mode(tpu_sync::rpc::HOST_TILING_MODE_DEFERRED);
  (*eq.mutable_skip_tiling())[1] = false;
  (*eq.mutable_expected_layer_chunk_counts())[1] = 0;
  ABSL_EXPECT_OK(ws->PrepareVersionedReceive(eq, {.version = v1}));
  EXPECT_THAT(ws->GetSession(201), IsOkAndHolds(s));

  auto bad_join = [&](auto mutate, const char* sub) {
    auto r = base;
    VersionedReceiveOptions o{.version = v1};
    mutate(r, o);
    EXPECT_THAT(ws->PrepareVersionedReceive(r, o),
                StatusIs(StatusCode::kInvalidArgument, HasSubstr(sub)));
  };
  bad_join([&](auto&, auto& o) { o.version = v2; }, "version");
  bad_join(
      [](auto& r, auto&) {
        r.set_host_tiling_mode(tpu_sync::rpc::HOST_TILING_MODE_PRE_TILED);
      },
      "host_tiling_mode");
  bad_join([](auto& r, auto&) { (*r.mutable_skip_tiling())[0] = false; },
           "skip_tiling");
  bad_join(
      [](auto& r, auto&) { (*r.mutable_expected_layer_chunk_counts())[0] = 3; },
      "expected_layer_chunks");
  EXPECT_THAT(ws->GetSession(201), IsOkAndHolds(s));
}

TEST_F(WeightSynchronizerTest, VersionedReceiveConcurrentJoinersAndTimeout) {
  TF_ASSERT_OK_AND_ASSIGN(auto ws, LayerNotifyingSynchronizer::CreateCpu(1, 4096));
  TF_ASSERT_OK_AND_ASSIGN(auto v1, WeightVersion::FromBytes("v1", "version"));
  Peer::StageForTest(*ws, v1);
  TF_ASSERT_OK_AND_ASSIGN(auto pin1, Peer::AcquireReadPin(*ws, v1));
  TF_ASSERT_OK_AND_ASSIGN(auto pin2, Peer::AcquireReadPin(*ws, v1));
  EXPECT_EQ(pin1.staged().version, v1);
  auto req = MakeRecvReq(301);
  auto creator = PrepareAsync(*ws, req);
  ASSERT_TRUE(WaitUntil([&] { return Peer::IsActive(*ws, 301); }));
  EXPECT_EQ(Peer::StagedVersion(*ws), std::nullopt);
  EXPECT_THAT(ws->PrepareVersionedReceive(req, {.drain_timeout = kShort}),
              StatusIs(StatusCode::kDeadlineExceeded,
                       HasSubstr(absl::StrCat("active read pins: 2 of ", v1))));
  EXPECT_TRUE(Peer::IsActive(*ws, 301));
  auto joiner = PrepareAsync(*ws, req);
  // Releasing one of two pins keeps creator and joiner blocked.
  pin1 = {};
  EXPECT_EQ(creator.wait_for(std::chrono::milliseconds(15)),
            std::future_status::timeout);
  EXPECT_EQ(joiner.wait_for(std::chrono::milliseconds(15)),
            std::future_status::timeout);
  EXPECT_THAT(ws->PrepareVersionedReceive(req, {.drain_timeout = kShort}),
              StatusIs(StatusCode::kDeadlineExceeded,
                       HasSubstr(absl::StrCat("active read pins: 1 of ", v1))));
  pin2 = {};
  ASSERT_EQ(creator.wait_for(std::chrono::seconds(2)),
            std::future_status::ready);
  ASSERT_EQ(joiner.wait_for(std::chrono::seconds(2)),
            std::future_status::ready);
  ABSL_ASSERT_OK(creator.get());
  ABSL_ASSERT_OK(joiner.get());
  TF_ASSERT_OK_AND_ASSIGN(auto s, ws->GetSession(301));
  EXPECT_FALSE(s->GetDoneFuture().IsReady());
}

TEST_F(WeightSynchronizerTest,
       VersionedReceiveReplaceActiveDrainAndCreatorTimeout) {
  TF_ASSERT_OK_AND_ASSIGN(auto ws, LayerNotifyingSynchronizer::CreateCpu(1, 4096));
  ABSL_ASSERT_OK(ws->PrepareVersionedReceive(MakeRecvReq(401), {}));
  TF_ASSERT_OK_AND_ASSIGN(auto s1, ws->GetSession(401));
  ASSERT_TRUE(s1->TryBeginOp());
  auto prep2 = PrepareAsync(*ws, MakeRecvReq(402));
  ASSERT_TRUE(WaitUntil([&] { return s1->IsDraining(); }));
  EXPECT_THAT(
      ws->GetSession(401),
      IsOkAndHolds(AllOf(
          RefusesPushes(),
          SessionStatusIs(StatusIs(StatusCode::kAborted,
                                   HasSubstr("Replaced by newer receive"))))));
  EXPECT_THAT(ws->GetSession(402),
              IsOkAndHolds(AllOf(RefusesPushes(), Not(SessionDraining()))));
  EXPECT_EQ(prep2.wait_for(std::chrono::milliseconds(15)),
            std::future_status::timeout);
  s1->EndOp();
  ABSL_ASSERT_OK(prep2.get());
  EXPECT_FALSE(Peer::HasLiveSession(*ws, 401));
  TF_ASSERT_OK_AND_ASSIGN(auto s2, ws->GetSession(402));
  ASSERT_TRUE(s2->TryBeginOp());
  EXPECT_THAT(
      ws->PrepareVersionedReceive(MakeRecvReq(403), {.drain_timeout = kShort}),
      StatusIs(StatusCode::kDeadlineExceeded,
               HasSubstr("earlier sessions still running: [402]")));
  EXPECT_THAT(
      ws->GetSession(403),
      IsOkAndHolds(AllOf(RefusesPushes(),
                         SessionStatusIs(StatusIs(StatusCode::kDeadlineExceeded,
                                                  HasSubstr("timed out"))))));
  EXPECT_THAT(ws->PrepareVersionedReceive(MakeRecvReq(403), {}),
              StatusIs(StatusCode::kAborted));
  // Destroying the synchronizer before an earlier watched session drains must
  // remain safe when its GetDoneFuture().OnReady() callback fires later.
  ws.reset();
  s2->EndOp();
  EXPECT_TRUE(s2->GetDoneFuture().IsReady());
}

TEST_F(WeightSynchronizerTest,
       VersionedReceiveFailRefusalDetachAndReceiveTimeout) {
  TF_ASSERT_OK_AND_ASSIGN(auto ws, LayerNotifyingSynchronizer::CreateCpu(1, 4096));
  ws->FailVersionedReceive(999, absl::CancelledError("unknown"));  // No-op.
  auto req501 = MakeRecvReq(501);
  ABSL_ASSERT_OK(
      ws->PrepareVersionedReceive(req501, {.receive_timeout = kWait}));
  TF_ASSERT_OK_AND_ASSIGN(auto s501, ws->GetSession(501));
  EXPECT_LT(s501->deadline(), std::chrono::steady_clock::time_point::max());
  ws->StoreSkipTiling(501, req501);
  ASSERT_TRUE(Peer::HasSkipTiling(*ws, 501));
  ws->FailVersionedReceive(501, absl::DataLossError("boom"));
  EXPECT_THAT(ws->GetSession(501),
              IsOkAndHolds(AllOf(RefusesPushes(), SessionStatusIs(StatusIs(
                                                      StatusCode::kDataLoss,
                                                      HasSubstr("boom"))))));
  EXPECT_FALSE(Peer::HasLiveSession(*ws, 501));
  EXPECT_FALSE(Peer::HasSkipTiling(*ws, 501));
  ws->FailVersionedReceive(501, absl::InternalError("ignored"));  // No-op.
  EXPECT_THAT(ws->PrepareVersionedReceive(req501, {}),
              StatusIs(StatusCode::kAborted, HasSubstr("boom")));
  // Shorter receive_timeout caps drain_timeout while staging buffer is pinned.
  TF_ASSERT_OK_AND_ASSIGN(auto pin, Peer::StageAndPinForTest(*ws));
  EXPECT_THAT(
      ws->PrepareVersionedReceive(MakeRecvReq(502), {.receive_timeout = kShort,
                                                     .drain_timeout = kWait}),
      StatusIs(StatusCode::kDeadlineExceeded));
  pin = {};
  EXPECT_THAT(ws->PrepareVersionedReceive(MakeRecvReq(502), {}),
              StatusIs(StatusCode::kAborted));
}

TEST_F(WeightSynchronizerTest, VersionedReceiveExternalFailureAndEmptyChunks) {
  TF_ASSERT_OK_AND_ASSIGN(auto ws, LayerNotifyingSynchronizer::CreateCpu(2, 4096));
  auto req601 = MakeRecvReq(601);
  ABSL_ASSERT_OK(ws->PrepareVersionedReceive(req601, {}));
  TF_ASSERT_OK_AND_ASSIGN(auto s601, ws->GetSession(601));
  s601->Finish(absl::ResourceExhaustedError("peer reset"));
  EXPECT_THAT(
      ws->PrepareVersionedReceive(req601, {}),
      StatusIs(StatusCode::kResourceExhausted, HasSubstr("peer reset")));
  EXPECT_THAT(ws->GetSession(601),
              IsOkAndHolds(
                  AllOf(RefusesPushes(),
                        SessionStatusIs(StatusIs(StatusCode::kResourceExhausted,
                                                 HasSubstr("peer reset"))))));

  TF_ASSERT_OK_AND_ASSIGN(auto pin, Peer::StageAndPinForTest(*ws));
  auto prep602 = PrepareAsync(*ws, MakeRecvReq(602));
  ASSERT_TRUE(WaitUntil([&] { return Peer::IsActive(*ws, 602); }));
  auto s602 = Peer::AnySession(*ws, 602);
  ASSERT_NE(s602, nullptr);
  s602->Finish(absl::InternalError("transport died"));
  // External session failure wakes and fails prep602 even while pinned.
  ASSERT_EQ(prep602.wait_for(std::chrono::seconds(2)),
            std::future_status::ready);
  EXPECT_THAT(prep602.get(),
              StatusIs(StatusCode::kInternal, HasSubstr("transport died")));
  EXPECT_THAT(
      ws->GetSession(602),
      IsOkAndHolds(AllOf(RefusesPushes(), SessionStatusIs(StatusIs(
                                              StatusCode::kInternal,
                                              HasSubstr("transport died"))))));
  pin = {};

  ABSL_ASSERT_OK(ws->PrepareVersionedReceive(MakeRecvReq(603), {}));
  ABSL_EXPECT_OK(ws->GetSession(603));
  ws->FailVersionedReceive(603, absl::CancelledError("done"));

  ABSL_ASSERT_OK(ws->PrepareVersionedReceive(MakeRecvReq(604, {}), {}));
  TF_ASSERT_OK_AND_ASSIGN(auto s604, ws->GetSession(604));
  EXPECT_TRUE(s604->GetDoneFuture().IsReady());
  ABSL_EXPECT_OK(s604->GetStatus());
}

TEST_F(WeightSynchronizerTest,
       VersionedReceivePendingDrainWakesOnFailAndSupersede) {
  TF_ASSERT_OK_AND_ASSIGN(auto ws, LayerNotifyingSynchronizer::CreateCpu(1, 4096));
  TF_ASSERT_OK_AND_ASSIGN(auto pin, Peer::StageAndPinForTest(*ws));

  auto req1 = MakeRecvReq(651);
  auto creator1 = PrepareAsync(*ws, req1);
  ASSERT_TRUE(WaitUntil([&] { return Peer::IsActive(*ws, 651); }));
  auto joiner1 = PrepareAsync(*ws, req1);
  absl::SleepFor(absl::Milliseconds(15));
  ws->FailVersionedReceive(651, absl::CancelledError("aborted by caller"));
  ASSERT_EQ(creator1.wait_for(std::chrono::seconds(2)),
            std::future_status::ready);
  ASSERT_EQ(joiner1.wait_for(std::chrono::seconds(2)),
            std::future_status::ready);
  EXPECT_THAT(creator1.get(),
              StatusIs(StatusCode::kAborted, HasSubstr("aborted by caller")));
  EXPECT_THAT(joiner1.get(),
              StatusIs(StatusCode::kAborted, HasSubstr("aborted by caller")));
  EXPECT_FALSE(Peer::HasLiveSession(*ws, 651));

  auto prep2 = PrepareAsync(*ws, MakeRecvReq(652));
  ASSERT_TRUE(WaitUntil([&] { return Peer::IsActive(*ws, 652); }));
  auto prep3 = PrepareAsync(*ws, MakeRecvReq(653));
  ASSERT_EQ(prep2.wait_for(std::chrono::seconds(2)), std::future_status::ready);
  EXPECT_THAT(prep2.get(), StatusIs(StatusCode::kAborted,
                                    HasSubstr("Replaced by newer receive")));
  EXPECT_TRUE(Peer::IsActive(*ws, 653));
  EXPECT_EQ(prep3.wait_for(std::chrono::milliseconds(15)),
            std::future_status::timeout);
  pin = {};
  ASSERT_EQ(prep3.wait_for(std::chrono::seconds(2)), std::future_status::ready);
  ABSL_ASSERT_OK(prep3.get());
  EXPECT_FALSE(Peer::HasLiveSession(*ws, 652));
  ABSL_EXPECT_OK(ws->GetSession(653));
}

TEST_F(WeightSynchronizerTest,
       VersionedReceiveZeroDrainTimeoutAndReadPinErrors) {
  TF_ASSERT_OK_AND_ASSIGN(auto ws, LayerNotifyingSynchronizer::CreateCpu(1, 4096));
  TF_ASSERT_OK_AND_ASSIGN(auto v1, WeightVersion::FromBytes("v1", "version"));
  TF_ASSERT_OK_AND_ASSIGN(auto v2, WeightVersion::FromBytes("v2", "version"));

  EXPECT_THAT(
      Peer::AcquireReadPin(*ws, v1),
      StatusIs(StatusCode::kNotFound,
               HasSubstr(absl::StrCat("staged version ", v1,
                                      " is not held: staging buffer holds no "
                                      "version"))));

  // Zero drain_timeout succeeds on an unblocked buffer.
  ABSL_ASSERT_OK(ws->PrepareVersionedReceive(
      MakeRecvReq(661), {.drain_timeout = absl::ZeroDuration()}));
  ws->FailVersionedReceive(661, absl::CancelledError("stopped"));
  EXPECT_THAT(ws->PrepareVersionedReceive(
                  MakeRecvReq(661), {.drain_timeout = absl::ZeroDuration()}),
              StatusIs(StatusCode::kAborted, HasSubstr("stopped")));

  Peer::StageForTest(*ws, v1);
  EXPECT_THAT(Peer::AcquireReadPin(*ws, v2),
              StatusIs(StatusCode::kNotFound,
                       HasSubstr(absl::StrCat(
                           "staged version ", v2,
                           " is not held: staging buffer holds ", v1))));
  Peer::ReadPin assigned_pin;
  {
    TF_ASSERT_OK_AND_ASSIGN(auto pin, Peer::AcquireReadPin(*ws, v1));
    auto moved_pin = std::move(pin);
    assigned_pin = std::move(moved_pin);
  }  // Destroying both moved-from pins must not release the active read pin.
  EXPECT_EQ(assigned_pin.staged().version, v1);

  EXPECT_THAT(ws->PrepareVersionedReceive(
                  MakeRecvReq(662), {.drain_timeout = absl::ZeroDuration()}),
              StatusIs(StatusCode::kDeadlineExceeded,
                       HasSubstr(absl::StrCat("active read pins: 1 of ", v1))));
  EXPECT_EQ(Peer::StagedVersion(*ws), std::nullopt);
  EXPECT_THAT(Peer::AcquireReadPin(*ws, v1),
              StatusIs(StatusCode::kNotFound,
                       HasSubstr("staging buffer holds no version")));
  EXPECT_THAT(ws->PrepareVersionedReceive(
                  MakeRecvReq(662), {.drain_timeout = absl::ZeroDuration()}),
              StatusIs(StatusCode::kAborted));

  assigned_pin = {};
  assigned_pin = {};  // Idempotent.
  ABSL_ASSERT_OK(ws->PrepareVersionedReceive(
      MakeRecvReq(663), {.drain_timeout = absl::ZeroDuration()}));
}

TEST_F(WeightSynchronizerTest, VersionedReceiveCommitsAfterAllDataArrives) {
  TF_ASSERT_OK_AND_ASSIGN(auto ws, LayerNotifyingSynchronizer::CreateCpu(2, 4096));
  TF_ASSERT_OK_AND_ASSIGN(auto v1, WeightVersion::FromBytes("v1", "version"));
  auto req = MakeRecvReq(701, {{0, 1}, {1, 2}});
  ABSL_ASSERT_OK(ws->PrepareVersionedReceive(req, {.version = v1}));
  ABSL_ASSERT_OK(DeliverChunk(*ws, 701, 0));
  // Layer 1 expects two chunks.
  ABSL_ASSERT_OK(DeliverChunk(*ws, 701, 1));
  EXPECT_THAT(
      ws->AwaitVersionedReceive(701, absl::ZeroDuration(), never_cancelled_),
      IsOkAndHolds(
          AllOf(InProgress(),
                Field("version", &VersionedReceiveAwaitResult::version, v1))));
  ABSL_EXPECT_OK(ws->GetSession(701));
  EXPECT_TRUE(Peer::HasLiveSession(*ws, 701));
  ABSL_ASSERT_OK(DeliverChunk(*ws, 701, 1));
  EXPECT_THAT(ws->AwaitVersionedReceive(701, kWait, never_cancelled_),
              IsOkAndHolds(CommittedVersion(v1)));
  EXPECT_THAT(Peer::StagedVersion(*ws), Optional(v1));
  EXPECT_THAT(ws->GetSession(701),
              IsOkAndHolds(AllOf(RefusesPushes(), SessionDone(),
                                 SessionStatusIs(IsOk()))));
  EXPECT_FALSE(Peer::HasLiveSession(*ws, 701));
  EXPECT_THAT(
      ws->AwaitVersionedReceive(701, absl::ZeroDuration(), never_cancelled_),
      IsOkAndHolds(CommittedVersion(v1)));
  EXPECT_THAT(ws->PrepareVersionedReceive(req, {.version = v1}),
              StatusIs(StatusCode::kFailedPrecondition,
                       HasSubstr("already committed")));
}

TEST_F(WeightSynchronizerTest,
       VersionedReceiveAwaitReportsRunningReceiveAndBadArguments) {
  TF_ASSERT_OK_AND_ASSIGN(auto ws, LayerNotifyingSynchronizer::CreateCpu(1, 4096));
  ABSL_ASSERT_OK(ws->PrepareVersionedReceive(MakeRecvReq(711), {}));
  EXPECT_THAT(ws->AwaitVersionedReceive(711, kShort, never_cancelled_),
              IsOkAndHolds(InProgress()));
  ABSL_EXPECT_OK(ws->GetSession(711));
  EXPECT_THAT(
      ws->AwaitVersionedReceive(711, absl::ZeroDuration(), never_cancelled_),
      IsOkAndHolds(InProgress()));
  EXPECT_THAT(ws->AwaitVersionedReceive(719, kShort, never_cancelled_),
              StatusIs(StatusCode::kNotFound, HasSubstr("uuid=719")));
  EXPECT_THAT(
      ws->AwaitVersionedReceive(711, -kShort, never_cancelled_),
      StatusIs(StatusCode::kInvalidArgument,
               AllOf(HasSubstr("uuid=711"), HasSubstr("negative timeout"))));
  ABSL_EXPECT_OK(ws->GetSession(711));
}

TEST_F(WeightSynchronizerTest, VersionedReceiveTimesOutOnlyUnfinishedReceive) {
  TF_ASSERT_OK_AND_ASSIGN(auto ws, LayerNotifyingSynchronizer::CreateCpu(1, 4096));
  const WeightVersion v0;
  ABSL_ASSERT_OK(ws->PrepareVersionedReceive(
      MakeRecvReq(721), {.receive_timeout = absl::Milliseconds(200)}));
  TF_ASSERT_OK_AND_ASSIGN(auto s721, ws->GetSession(721));
  ASSERT_TRUE(WaitUntil(
      [&] { return std::chrono::steady_clock::now() > s721->deadline(); }));
  EXPECT_THAT(
      ws->AwaitVersionedReceive(721, absl::ZeroDuration(), never_cancelled_),
      StatusIs(
          StatusCode::kDeadlineExceeded,
          HasSubstr("uuid=721 timed out; AwaitVersionedReceive(uuid=721)")));
  EXPECT_EQ(Peer::StagedVersion(*ws), std::nullopt);
  EXPECT_THAT(
      ws->GetSession(721),
      IsOkAndHolds(AllOf(RefusesPushes(),
                         SessionStatusIs(StatusIs(StatusCode::kDeadlineExceeded,
                                                  HasSubstr("timed out"))))));
  EXPECT_THAT(ws->PrepareVersionedReceive(MakeRecvReq(721), {}),
              StatusIs(StatusCode::kAborted));

  ABSL_ASSERT_OK(ws->PrepareVersionedReceive(
      MakeRecvReq(722), {.receive_timeout = absl::Milliseconds(500)}));
  TF_ASSERT_OK_AND_ASSIGN(auto s, ws->GetSession(722));
  ABSL_ASSERT_OK(DeliverChunk(*ws, 722, 0));
  ASSERT_TRUE(WaitUntil(
      [&] { return std::chrono::steady_clock::now() > s->deadline(); }));
  EXPECT_THAT(
      ws->AwaitVersionedReceive(722, absl::ZeroDuration(), never_cancelled_),
      IsOkAndHolds(CommittedVersion(v0)));
  EXPECT_THAT(Peer::StagedVersion(*ws), Optional(v0));

  // A blocking await with a long timeout still wakes at the receive deadline.
  ABSL_ASSERT_OK(ws->PrepareVersionedReceive(
      MakeRecvReq(723), {.receive_timeout = absl::Milliseconds(100)}));
  auto blocking_await = std::async(std::launch::async, [&] {
    return ws->AwaitVersionedReceive(723, absl::Seconds(60), never_cancelled_);
  });
  ASSERT_EQ(blocking_await.wait_for(std::chrono::seconds(2)),
            std::future_status::ready);
  EXPECT_THAT(
      blocking_await.get(),
      StatusIs(
          StatusCode::kDeadlineExceeded,
          HasSubstr("uuid=723 timed out; AwaitVersionedReceive(uuid=723)")));
}

TEST_F(WeightSynchronizerTest,
       VersionedReceiveCommitsOnlyAfterHeldPushReturns) {
  TF_ASSERT_OK_AND_ASSIGN(auto ws, LayerNotifyingSynchronizer::CreateCpu(1, 4096));
  TF_ASSERT_OK_AND_ASSIGN(auto v1, WeightVersion::FromBytes("v1", "version"));
  ABSL_ASSERT_OK(ws->PrepareVersionedReceive(
      MakeRecvReq(731),
      {.version = v1, .receive_timeout = absl::Milliseconds(500)}));
  TF_ASSERT_OK_AND_ASSIGN(auto s, ws->GetSession(731));
  ASSERT_TRUE(s->TryBeginOp());
  ABSL_ASSERT_OK(DeliverChunk(*ws, 731, 0));
  EXPECT_TRUE(s->IsDraining());
  EXPECT_FALSE(s->GetDoneFuture().IsReady());
  ASSERT_TRUE(WaitUntil(
      [&] { return std::chrono::steady_clock::now() > s->deadline(); }));
  EXPECT_THAT(ws->AwaitVersionedReceive(731, kShort, never_cancelled_),
              IsOkAndHolds(InProgress()));
  EXPECT_EQ(Peer::StagedVersion(*ws), std::nullopt);
  s->EndOp();
  EXPECT_THAT(ws->AwaitVersionedReceive(731, kWait, never_cancelled_),
              IsOkAndHolds(CommittedVersion(v1)));
  EXPECT_THAT(Peer::StagedVersion(*ws), Optional(v1));
}

TEST_F(WeightSynchronizerTest, VersionedReceiveAwaitReturnsSessionError) {
  TF_ASSERT_OK_AND_ASSIGN(auto ws, LayerNotifyingSynchronizer::CreateCpu(1, 4096));
  ABSL_ASSERT_OK(ws->PrepareVersionedReceive(MakeRecvReq(741), {}));
  TF_ASSERT_OK_AND_ASSIGN(auto s, ws->GetSession(741));
  s->Finish(absl::DataLossError("bad"));
  EXPECT_THAT(ws->AwaitVersionedReceive(741, kWait, never_cancelled_),
              StatusIs(StatusCode::kDataLoss,
                       HasSubstr("bad; AwaitVersionedReceive(uuid=741)")));
  EXPECT_EQ(Peer::StagedVersion(*ws), std::nullopt);
  EXPECT_THAT(ws->GetSession(741),
              IsOkAndHolds(AllOf(RefusesPushes(),
                                 SessionStatusIs(StatusIs(StatusCode::kDataLoss,
                                                          HasSubstr("bad"))))));
}

TEST_F(WeightSynchronizerTest, VersionedReceiveAwaitLeavesPendingReceive) {
  TF_ASSERT_OK_AND_ASSIGN(auto ws, LayerNotifyingSynchronizer::CreateCpu(1, 4096));
  TF_ASSERT_OK_AND_ASSIGN(auto pin, Peer::StageAndPinForTest(*ws));
  auto prep = PrepareAsync(*ws, MakeRecvReq(751, {}));
  ASSERT_TRUE(WaitUntil([&] { return Peer::IsActive(*ws, 751); }));
  EXPECT_THAT(ws->AwaitVersionedReceive(751, kShort, never_cancelled_),
              IsOkAndHolds(InProgress()));
  pin = {};
  ABSL_ASSERT_OK(prep.get());
  EXPECT_THAT(ws->AwaitVersionedReceive(751, kWait, never_cancelled_),
              IsOkAndHolds(CommittedVersion(WeightVersion::Default())));
}

TEST_F(WeightSynchronizerTest,
       VersionedReceivePrepareAndFailCommitFinishedReceiveFirst) {
  TF_ASSERT_OK_AND_ASSIGN(auto ws, LayerNotifyingSynchronizer::CreateCpu(1, 4096));
  TF_ASSERT_OK_AND_ASSIGN(auto v1, WeightVersion::FromBytes("v1", "version"));
  TF_ASSERT_OK_AND_ASSIGN(auto v2, WeightVersion::FromBytes("v2", "version"));
  ABSL_ASSERT_OK(
      ws->PrepareVersionedReceive(MakeRecvReq(761), {.version = v1}));
  ABSL_ASSERT_OK(DeliverChunk(*ws, 761, 0));
  ABSL_ASSERT_OK(
      ws->PrepareVersionedReceive(MakeRecvReq(762), {.version = v2}));
  EXPECT_THAT(ws->AwaitVersionedReceive(761, kWait, never_cancelled_),
              IsOkAndHolds(CommittedVersion(v1)));
  // Receive 762's claim dropped the version that 761 staged.
  EXPECT_EQ(Peer::StagedVersion(*ws), std::nullopt);
  ABSL_ASSERT_OK(DeliverChunk(*ws, 762, 0));
  ws->FailVersionedReceive(762, absl::InternalError("too late"));
  EXPECT_THAT(ws->AwaitVersionedReceive(762, kWait, never_cancelled_),
              IsOkAndHolds(CommittedVersion(v2)));
  EXPECT_THAT(Peer::StagedVersion(*ws), Optional(v2));
}

TEST_F(WeightSynchronizerTest, VersionedReceiveForgetsOldestFinishedReceives) {
  TF_ASSERT_OK_AND_ASSIGN(auto ws, LayerNotifyingSynchronizer::CreateCpu(1, 4096));
  const WeightVersion v0;
  Peer::SetMaxFinishedReceives(*ws, 2);
  ABSL_ASSERT_OK(ws->PrepareVersionedReceive(MakeRecvReq(771, {}), {}));
  TF_ASSERT_OK_AND_ASSIGN(auto s771, ws->GetSession(771));
  std::weak_ptr<TransferSession> weak_771 = s771;
  s771.reset();
  ABSL_ASSERT_OK(ws->PrepareVersionedReceive(MakeRecvReq(772, {}), {}));
  EXPECT_FALSE(Peer::HasLiveSession(*ws, 771));
  EXPECT_FALSE(weak_771.expired());
  ABSL_ASSERT_OK(ws->PrepareVersionedReceive(MakeRecvReq(773, {}), {}));
  ABSL_ASSERT_OK(ws->PrepareVersionedReceive(MakeRecvReq(774, {}), {}));
  EXPECT_TRUE(weak_771.expired());
  EXPECT_THAT(ws->AwaitVersionedReceive(774, kWait, never_cancelled_),
              IsOkAndHolds(CommittedVersion(v0)));
  EXPECT_THAT(ws->AwaitVersionedReceive(771, kWait, never_cancelled_),
              StatusIs(StatusCode::kNotFound));
  EXPECT_THAT(ws->AwaitVersionedReceive(772, kWait, never_cancelled_),
              StatusIs(StatusCode::kNotFound));
  EXPECT_THAT(ws->AwaitVersionedReceive(773, kWait, never_cancelled_),
              IsOkAndHolds(CommittedVersion(v0)));
  EXPECT_FALSE(Peer::HasLiveSession(*ws, 773));
  EXPECT_THAT(ws->GetSession(771), StatusIs(StatusCode::kNotFound));
  EXPECT_THAT(ws->GetSession(773),
              IsOkAndHolds(AllOf(RefusesPushes(), SessionDone(),
                                 SessionStatusIs(IsOk()))));

  // A finished receive whose push is still held stops the trim.
  Peer::SetMaxFinishedReceives(*ws, 1);
  ABSL_ASSERT_OK(ws->PrepareVersionedReceive(MakeRecvReq(775), {}));
  TF_ASSERT_OK_AND_ASSIGN(auto s, ws->GetSession(775));
  ASSERT_TRUE(s->TryBeginOp());
  ws->FailVersionedReceive(775, absl::CancelledError("held"));
  EXPECT_THAT(
      ws->PrepareVersionedReceive(MakeRecvReq(776), {.drain_timeout = kShort}),
      StatusIs(StatusCode::kDeadlineExceeded, HasSubstr("775")));
  EXPECT_THAT(ws->AwaitVersionedReceive(775, kWait, never_cancelled_),
              StatusIs(StatusCode::kCancelled, HasSubstr("held")));
  EXPECT_THAT(ws->AwaitVersionedReceive(776, kWait, never_cancelled_),
              StatusIs(StatusCode::kDeadlineExceeded));
  s->EndOp();
  EXPECT_THAT(ws->AwaitVersionedReceive(776, kWait, never_cancelled_),
              StatusIs(StatusCode::kDeadlineExceeded));
  EXPECT_THAT(ws->AwaitVersionedReceive(775, kWait, never_cancelled_),
              StatusIs(StatusCode::kNotFound));
  EXPECT_THAT(ws->GetSession(775), StatusIs(StatusCode::kNotFound));
  EXPECT_THAT(
      ws->GetSession(776),
      IsOkAndHolds(AllOf(RefusesPushes(),
                         SessionStatusIs(StatusIs(StatusCode::kDeadlineExceeded,
                                                  HasSubstr("timed out"))))));
}

TEST_F(WeightSynchronizerTest,
       VersionedReceiveAwaitReturnsCancelledAndLeavesReceiveRunning) {
  TF_ASSERT_OK_AND_ASSIGN(auto ws, LayerNotifyingSynchronizer::CreateCpu(1, 4096));
  TF_ASSERT_OK_AND_ASSIGN(auto v1, WeightVersion::FromBytes("v1", "version"));
  ABSL_ASSERT_OK(
      ws->PrepareVersionedReceive(MakeRecvReq(781), {.version = v1}));

  CancelScope pre_cancelled;
  pre_cancelled.Cancel();
  EXPECT_THAT(ws->AwaitVersionedReceive(781, kWait, pre_cancelled),
              StatusIs(StatusCode::kCancelled, HasSubstr("uuid=781")));
  EXPECT_TRUE(Peer::HasLiveSession(*ws, 781));
  ABSL_EXPECT_OK(ws->GetSession(781));

  CancelScope scope;
  auto await_fut = std::async(std::launch::async, [&] {
    return ws->AwaitVersionedReceive(781, absl::Seconds(60), scope);
  });
  EXPECT_EQ(await_fut.wait_for(std::chrono::milliseconds(15)),
            std::future_status::timeout);
  scope.Cancel();
  ASSERT_EQ(await_fut.wait_for(std::chrono::seconds(1)),
            std::future_status::ready);
  EXPECT_THAT(await_fut.get(),
              StatusIs(StatusCode::kCancelled, HasSubstr("uuid=781")));
  EXPECT_TRUE(Peer::HasLiveSession(*ws, 781));
  ABSL_EXPECT_OK(ws->GetSession(781));

  // Blocking await wakes on commit without polling.
  auto commit_await = std::async(std::launch::async, [&] {
    return ws->AwaitVersionedReceive(781, absl::Seconds(60), never_cancelled_);
  });
  EXPECT_EQ(commit_await.wait_for(std::chrono::milliseconds(15)),
            std::future_status::timeout);
  ABSL_ASSERT_OK(DeliverChunk(*ws, 781, 0));
  ASSERT_EQ(commit_await.wait_for(std::chrono::seconds(2)),
            std::future_status::ready);
  EXPECT_THAT(commit_await.get(), IsOkAndHolds(CommittedVersion(v1)));
  EXPECT_THAT(
      ws->AwaitVersionedReceive(781, absl::ZeroDuration(), pre_cancelled),
      IsOkAndHolds(CommittedVersion(v1)));
}

TEST_F(WeightSynchronizerTest, VersionedReceiveReadPinsAndUnstageOnNewPrepare) {
  TF_ASSERT_OK_AND_ASSIGN(auto ws, LayerNotifyingSynchronizer::CreateCpu(1, 4096));
  TF_ASSERT_OK_AND_ASSIGN(auto v1, WeightVersion::FromBytes("v1", "version"));
  TF_ASSERT_OK_AND_ASSIGN(auto v2, WeightVersion::FromBytes("v2", "version"));

  EXPECT_THAT(Peer::AcquireReadPin(*ws, v1),
              StatusIs(StatusCode::kNotFound, HasSubstr("holds no version")));

  ABSL_ASSERT_OK(
      ws->PrepareVersionedReceive(MakeRecvReq(785), {.version = v1}));
  ABSL_ASSERT_OK(DeliverChunk(*ws, 785, 0));
  EXPECT_THAT(ws->AwaitVersionedReceive(785, kWait, never_cancelled_),
              IsOkAndHolds(CommittedVersion(v1)));

  TF_ASSERT_OK_AND_ASSIGN(auto pin1, Peer::AcquireReadPin(*ws, v1));
  TF_ASSERT_OK_AND_ASSIGN(auto pin2, Peer::AcquireReadPin(*ws, v1));
  EXPECT_EQ(pin1.staged().version, v1);
  EXPECT_EQ(pin2.staged().version, v1);
  EXPECT_THAT(
      Peer::AcquireReadPin(*ws, v2),
      StatusIs(StatusCode::kNotFound, HasSubstr(absl::StrCat("holds ", v1))));

  auto req2 = MakeRecvReq(786);
  auto prep2 = PrepareAsync(*ws, req2);
  ASSERT_TRUE(WaitUntil([&] { return Peer::IsActive(*ws, 786); }));
  EXPECT_EQ(Peer::StagedVersion(*ws), std::nullopt);
  EXPECT_THAT(Peer::AcquireReadPin(*ws, v1),
              StatusIs(StatusCode::kNotFound, HasSubstr("no version")));

  pin1 = {};
  pin1 = {};  // Idempotent.
  EXPECT_EQ(prep2.wait_for(std::chrono::milliseconds(15)),
            std::future_status::timeout);
  EXPECT_THAT(ws->PrepareVersionedReceive(req2, {.drain_timeout = kShort}),
              StatusIs(StatusCode::kDeadlineExceeded,
                       HasSubstr(absl::StrCat("active read pins: 1 of ", v1))));

  pin2 = {};
  ASSERT_EQ(prep2.wait_for(std::chrono::seconds(2)), std::future_status::ready);
  ABSL_ASSERT_OK(prep2.get());
  ABSL_EXPECT_OK(ws->GetSession(786));
}

TEST_F(WeightSynchronizerTest, ConstructorsEnableAcceptedReadStallTimeout) {
  ASSERT_EQ(WeightSynchronizerBase::kAcceptedReadStallTimeout,
            absl::Seconds(60));
  const std::string expected = absl::StrCat(
      "connections accepted from now on get a read-stall timeout of ",
      absl::FormatDuration(WeightSynchronizerBase::kAcceptedReadStallTimeout));
  {
    absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
    EXPECT_CALL(log, Log(absl::LogSeverity::kInfo, _, HasSubstr(expected)));
    log.StartCapturingLogs();
    TF_ASSERT_OK_AND_ASSIGN(auto host_ws, WeightSynchronizerBase::Create(
                                           /*num_layers=*/1, /*num_shards=*/1,
                                           /*slice_byte_size=*/4096,
                                           /*local_port=*/0));
  }
  {
    auto raw = GatedRawBuffer::Filled(4096, 0x00);
    absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
    EXPECT_CALL(log, Log(absl::LogSeverity::kInfo, _, HasSubstr(expected)));
    log.StartCapturingLogs();
    TF_ASSERT_OK_AND_ASSIGN(auto device_ws, CreateU8Source({raw}));
  }
}

TEST_F(WeightSynchronizerTest,
       VersionedReceiveRawPushCommitAndRefusesNonReadyPushes) {
  constexpr size_t kBytes = 16384;
  constexpr uint64_t kUuidCommit = 811;
  constexpr uint64_t kUuidPending = 812;
  constexpr uint64_t kUuidFailed = 813;
  TF_ASSERT_OK_AND_ASSIGN(auto receiver,
                       WeightSynchronizerBase::Create(1, 1, kBytes, 0));
  TF_ASSERT_OK_AND_ASSIGN(auto sender,
                       WeightSynchronizerBase::Create(1, 1, kBytes, 0));
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> sender_buf,
                       sender->GetHostBuffer(0, 0));
  TF_ASSERT_OK_AND_ASSIGN(auto v1, WeightVersion::FromBytes("v1", "version"));
  TF_ASSERT_OK_AND_ASSIGN(auto v2, WeightVersion::FromBytes("v2", "version"));
  TF_ASSERT_OK_AND_ASSIGN(auto v3, WeightVersion::FromBytes("v3", "version"));

  // Ready receive commits on real op-7 raw push.
  ABSL_ASSERT_OK(receiver->PrepareVersionedReceive(MakeRecvReq(kUuidCommit),
                                                   {.version = v1}));
  std::fill(sender_buf.begin(), sender_buf.end(), 0x11);
  ABSL_ASSERT_OK(sender->PushWeightsResharded(MakeSimplePushRequest(
      kUuidCommit, /*skip_d2h=*/true, *receiver, 1, kBytes)));
  EXPECT_THAT(
      receiver->AwaitVersionedReceive(kUuidCommit, kWait, never_cancelled_),
      IsOkAndHolds(CommittedVersion(v1)));
  EXPECT_EQ(ReadHostLayerBytes(*receiver, 0, kBytes),
            std::vector<uint8_t>(kBytes, 0x11));

  // Late raw push for committed receive is refused before writing payload.
  EXPECT_THAT(receiver->GetSession(kUuidCommit), IsOkAndHolds(RefusesPushes()));
  std::fill(sender_buf.begin(), sender_buf.end(), 0x22);
  {
    absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
    EXPECT_CALL(log,
                Log(absl::LogSeverity::kError, _,
                    HasSubstr(absl::StrCat(
                        "op-7 push of uuid=", kUuidCommit,
                        " refused: the session is not accepting pushes"))));
    log.StartCapturingLogs();
    EXPECT_THAT(sender->PushWeightsResharded(MakeSimplePushRequest(
                    kUuidCommit, /*skip_d2h=*/true, *receiver, 1, kBytes)),
                StatusIs(StatusCode::kInternal));
  }
  EXPECT_EQ(ReadHostLayerBytes(*receiver, 0, kBytes),
            std::vector<uint8_t>(kBytes, 0x11));

  // Early raw push for kPending receive (blocked on ReadPin) is refused without
  // writing payload; releasing the pin lets it become ready and commit cleanly.
  TF_ASSERT_OK_AND_ASSIGN(auto pin, Peer::AcquireReadPin(*receiver, v1));
  auto prep_pending = std::async(std::launch::async, [&] {
    return receiver->PrepareVersionedReceive(
        MakeRecvReq(kUuidPending), {.version = v2, .drain_timeout = kWait});
  });
  absl::Cleanup release_pin = [&] { pin = {}; };
  ASSERT_TRUE(
      WaitUntil([&] { return Peer::IsActive(*receiver, kUuidPending); }));
  EXPECT_THAT(receiver->GetSession(kUuidPending),
              IsOkAndHolds(RefusesPushes()));
  std::fill(sender_buf.begin(), sender_buf.end(), 0x33);
  {
    absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
    EXPECT_CALL(log,
                Log(absl::LogSeverity::kError, _,
                    HasSubstr(absl::StrCat(
                        "op-7 push of uuid=", kUuidPending,
                        " refused: the session is not accepting pushes"))));
    log.StartCapturingLogs();
    EXPECT_THAT(sender->PushWeightsResharded(MakeSimplePushRequest(
                    kUuidPending, /*skip_d2h=*/true, *receiver, 1, kBytes)),
                StatusIs(StatusCode::kInternal));
  }
  EXPECT_EQ(ReadHostLayerBytes(*receiver, 0, kBytes),
            std::vector<uint8_t>(kBytes, 0x11));
  std::move(release_pin).Invoke();
  ABSL_ASSERT_OK(prep_pending.get());
  ABSL_EXPECT_OK(receiver->GetSession(kUuidPending));
  ABSL_ASSERT_OK(sender->PushWeightsResharded(MakeSimplePushRequest(
      kUuidPending, /*skip_d2h=*/true, *receiver, 1, kBytes)));
  EXPECT_THAT(
      receiver->AwaitVersionedReceive(kUuidPending, kWait, never_cancelled_),
      IsOkAndHolds(CommittedVersion(v2)));
  EXPECT_EQ(ReadHostLayerBytes(*receiver, 0, kBytes),
            std::vector<uint8_t>(kBytes, 0x33));

  // Late raw push for kFailed receive is refused before writing payload.
  ABSL_ASSERT_OK(receiver->PrepareVersionedReceive(MakeRecvReq(kUuidFailed),
                                                   {.version = v3}));
  receiver->FailVersionedReceive(kUuidFailed, absl::CancelledError("aborted"));
  EXPECT_THAT(receiver->GetSession(kUuidFailed), IsOkAndHolds(RefusesPushes()));
  std::fill(sender_buf.begin(), sender_buf.end(), 0x44);
  {
    absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
    EXPECT_CALL(log,
                Log(absl::LogSeverity::kError, _,
                    HasSubstr(absl::StrCat(
                        "op-7 push of uuid=", kUuidFailed,
                        " refused: the session is not accepting pushes"))));
    log.StartCapturingLogs();
    EXPECT_THAT(sender->PushWeightsResharded(MakeSimplePushRequest(
                    kUuidFailed, /*skip_d2h=*/true, *receiver, 1, kBytes)),
                StatusIs(StatusCode::kInternal));
  }
  EXPECT_EQ(ReadHostLayerBytes(*receiver, 0, kBytes),
            std::vector<uint8_t>(kBytes, 0x33));
}

// Loopback TCP relay that forwards an exact prefix of one connection to a
// receiver and holds both sockets open until closed.
class StalledTcpRelay {
 public:
  static absl::StatusOr<StalledTcpRelay> Listen() {
    const int fd = socket(AF_INET, SOCK_STREAM, /*protocol=*/0);
    if (fd < 0) {
      return absl::InternalError(
          absl::StrCat("socket on 127.0.0.1: ", std::strerror(errno)));
    }
    sockaddr_in addr = LoopbackAddr(/*port=*/0);
    socklen_t len = sizeof(addr);
    if (bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
        listen(fd, /*backlog=*/1) != 0 ||
        getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len) != 0) {
      const int err = errno;
      close(fd);
      return absl::InternalError(
          absl::StrCat("listen on 127.0.0.1: ", std::strerror(err)));
    }
    return StalledTcpRelay(fd, ntohs(addr.sin_port));
  }

  ~StalledTcpRelay() { Close(); }
  StalledTcpRelay(StalledTcpRelay&& o) noexcept
      : listen_fd_(std::exchange(o.listen_fd_, -1)),
        from_sender_fd_(std::exchange(o.from_sender_fd_, -1)),
        to_receiver_fd_(std::exchange(o.to_receiver_fd_, -1)),
        port_(o.port_) {}
  StalledTcpRelay& operator=(StalledTcpRelay&&) = delete;

  int port() const { return port_; }

  // Accepts one sender connection, reads `bytes` from it first so no receiver
  // read-stall timer ticks while waiting on the sender, then connects to
  // 127.0.0.1:`dst_port` and writes those `bytes` before holding open.
  absl::Status AcceptAndForwardPrefix(int dst_port, size_t bytes) {
    if (!PollFor(listen_fd_, POLLIN)) {
      return absl::DeadlineExceededError(
          absl::StrCat("no connection on loopback port ", port_));
    }
    do {
      from_sender_fd_ = accept(listen_fd_, nullptr, nullptr);
    } while (from_sender_fd_ < 0 && errno == EINTR);
    if (from_sender_fd_ < 0) {
      return absl::InternalError(
          absl::StrCat("accept on port ", port_, ": ", std::strerror(errno)));
    }
    std::vector<uint8_t> buf(bytes);
    for (size_t got = 0; got < bytes;) {
      if (!PollFor(from_sender_fd_, POLLIN)) {
        return absl::DeadlineExceededError(
            absl::StrCat("sender sent ", got, " of ", bytes, " bytes"));
      }
      const ssize_t n = recv(from_sender_fd_, buf.data() + got, bytes - got, 0);
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0) {
        return absl::InternalError(
            absl::StrCat("recv after ", got, "/", bytes, ": ",
                         n == 0 ? "eof" : std::strerror(errno)));
      }
      got += static_cast<size_t>(n);
    }
    to_receiver_fd_ = socket(AF_INET, SOCK_STREAM, /*protocol=*/0);
    if (to_receiver_fd_ < 0) {
      return absl::InternalError(absl::StrCat("socket to 127.0.0.1:", dst_port,
                                              ": ", std::strerror(errno)));
    }
    const sockaddr_in dst = LoopbackAddr(dst_port);
    if (connect(to_receiver_fd_, reinterpret_cast<const sockaddr*>(&dst),
                sizeof(dst)) != 0) {
      return absl::InternalError(absl::StrCat("connect to 127.0.0.1:", dst_port,
                                              ": ", std::strerror(errno)));
    }
    for (size_t sent = 0; sent < bytes;) {
      const ssize_t n =
          send(to_receiver_fd_, buf.data() + sent, bytes - sent, MSG_NOSIGNAL);
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0) {
        return absl::InternalError(
            absl::StrCat("send after ", sent, "/", bytes, ": ",
                         n == 0 ? "sent nothing" : std::strerror(errno)));
      }
      sent += static_cast<size_t>(n);
    }
    return absl::OkStatus();
  }

  // Returns the first byte from the receiver within `kWait`, Unavailable if the
  // receiver closed or reset the connection without an ACK, or
  // DeadlineExceeded if nothing arrived.
  absl::StatusOr<uint8_t> ReadReceiverFirstByte() const {
    if (!PollFor(to_receiver_fd_, POLLIN)) {
      return absl::DeadlineExceededError("no response or close from receiver");
    }
    uint8_t byte = 0;
    ssize_t n = 0;
    do {
      n = recv(to_receiver_fd_, &byte, 1, 0);
    } while (n < 0 && errno == EINTR);
    if (n == 1) return byte;
    if (n == 0 || errno == ECONNRESET) {
      return absl::UnavailableError("receiver closed connection");
    }
    return absl::InternalError(absl::StrCat("recv: ", std::strerror(errno)));
  }

  void Close() {
    for (int* fd : {&from_sender_fd_, &to_receiver_fd_, &listen_fd_}) {
      if (*fd >= 0) close(std::exchange(*fd, -1));
    }
  }

 private:
  StalledTcpRelay(int listen_fd, int port)
      : listen_fd_(listen_fd), port_(port) {}

  static sockaddr_in LoopbackAddr(int port) {
    sockaddr_in addr = {};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(static_cast<uint16_t>(port));
    return addr;
  }

  static bool PollFor(int fd, int16_t events) {
    pollfd pfd = {.fd = fd, .events = events, .revents = 0};
    int ready = 0;
    do {
      ready = poll(&pfd, /*nfds=*/1,
                   static_cast<int>(absl::ToInt64Milliseconds(kWait)));
    } while (ready < 0 && errno == EINTR);
    return ready == 1;
  }

  int listen_fd_ = -1;
  int from_sender_fd_ = -1;
  int to_receiver_fd_ = -1;
  int port_ = 0;
};

// CPU receiver that counts host-buffer lookups so tests can observe when an
// op-7 push has been admitted into a session and is about to read payload.
class LookupCountingSynchronizer : public WeightSynchronizerBase {
 public:
  static absl::StatusOr<std::unique_ptr<LookupCountingSynchronizer>> CreateCpu(
      size_t slice_byte_size) {
    const std::vector<size_t> sizes = {slice_byte_size};
    auto ws = absl::WrapUnique(new LookupCountingSynchronizer(sizes));
    ABSL_RETURN_IF_ERROR(ws->InitHostBuffers(sizes, std::nullopt));
    return ws;
  }

  // Stops the transport before this object's vtable unwinds.
  ~LookupCountingSynchronizer() override { StopTransportServer(); }

  using WeightSynchronizerBase::GetHostBuffer;
  absl::StatusOr<absl::Span<const uint8_t>> GetHostBuffer(
      size_t layer_idx, size_t shard_idx) const override {
    {
      absl::MutexLock lock(lookups_mu_);
      ++lookups_;
    }
    return WeightSynchronizerBase::GetHostBuffer(layer_idx, shard_idx);
  }

  size_t lookups() const {
    absl::MutexLock lock(lookups_mu_);
    return lookups_;
  }

 private:
  explicit LookupCountingSynchronizer(const std::vector<size_t>& sizes)
      : WeightSynchronizerBase(sizes.size(), /*num_shards=*/1, sizes,
                               /*local_port=*/0, /*parallelism=*/1,
                               /*bind_ip=*/std::nullopt, /*layer_names=*/{},
                               /*auto_h2d=*/false) {}

  mutable absl::Mutex lookups_mu_;
  mutable size_t lookups_ ABSL_GUARDED_BY(lookups_mu_) = 0;
};

TEST_F(WeightSynchronizerTest,
       SupersedingReceiveCutsOffItsPredecessorsStalledRawPush) {
  constexpr size_t kBytes = 64 * 1024;
  constexpr size_t kForwardedBytes = kBytes / 2;
  constexpr uint64_t kUuidA = 801;
  constexpr uint64_t kUuidB = 802;
  constexpr uint8_t kPayloadA = 0xA5;
  constexpr uint8_t kPayloadB = 0xB6;
  constexpr absl::Duration kReceiveTimeout = absl::Minutes(1);
  // Well below the 30 s default drain_timeout that B would wait out otherwise.
  constexpr absl::Duration kPrepareBound = absl::Seconds(10);
  TF_ASSERT_OK_AND_ASSIGN(auto receiver,
                       LookupCountingSynchronizer::CreateCpu(kBytes));
  TF_ASSERT_OK_AND_ASSIGN(auto sender,
                       WeightSynchronizerBase::Create(1, 1, kBytes, 0));
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> sender_buffer,
                       sender->GetHostBuffer(0, 0));
  std::fill(sender_buffer.begin(), sender_buffer.end(), kPayloadA);
  TF_ASSERT_OK_AND_ASSIGN(auto version_a,
                       WeightVersion::FromBytes("vA", "version"));
  TF_ASSERT_OK_AND_ASSIGN(auto version_b,
                       WeightVersion::FromBytes("vB", "version"));

  ABSL_ASSERT_OK(receiver->PrepareVersionedReceive(
      MakeRecvReq(kUuidA),
      {.version = version_a, .receive_timeout = kReceiveTimeout}));
  TF_ASSERT_OK_AND_ASSIGN(auto session_a, receiver->GetSession(kUuidA));

  TF_ASSERT_OK_AND_ASSIGN(StalledTcpRelay relay, StalledTcpRelay::Listen());
  tpu_sync::rpc::StartTransferRequest push_a_req =
      MakeSimplePushRequest(kUuidA, /*skip_d2h=*/true, *receiver, 1, kBytes);
  (*push_a_req.mutable_shard_push_schedules())[0]
      .mutable_entries(0)
      ->set_dst_peer(absl::StrCat("127.0.0.1:", relay.port()));
  const size_t lookups_before = receiver->lookups();
  std::future<absl::Status> push_a = PushAsync(*sender, push_a_req);
  absl::Cleanup close_relay = [&] { relay.Close(); };
  ABSL_ASSERT_OK(
      relay.AcceptAndForwardPrefix(*receiver->local_port(), kForwardedBytes));
  ASSERT_TRUE(WaitUntil([&] { return receiver->lookups() > lookups_before; }));

  const absl::Time prepare_b_start = absl::Now();
  ABSL_ASSERT_OK(receiver->PrepareVersionedReceive(
      MakeRecvReq(kUuidB),
      {.version = version_b, .receive_timeout = kReceiveTimeout}));
  EXPECT_LT(absl::Now() - prepare_b_start, kPrepareBound);

  const std::string superseded =
      absl::StrCat("Replaced by newer receive uuid=", kUuidB);
  EXPECT_THAT(receiver->AwaitVersionedReceive(kUuidA, kWait, never_cancelled_),
              StatusIs(StatusCode::kAborted, HasSubstr(superseded)));
  ASSERT_THAT(relay.ReadReceiverFirstByte(),
              StatusIs(StatusCode::kUnavailable));
  ASSERT_TRUE(session_a->GetDoneFuture().IsReady());
  EXPECT_THAT(session_a->GetStatus(),
              StatusIs(StatusCode::kAborted, HasSubstr(superseded)));
  EXPECT_FALSE(Peer::HasLiveSession(*receiver, kUuidA));
  // The push was cut off before completing (either before the first recvmsg or
  // mid-payload), so the final byte of the staging buffer was never written.
  const std::vector<uint8_t> staged_a =
      ReadHostLayerBytes(*receiver, 0, kBytes);
  ASSERT_EQ(staged_a.size(), kBytes);
  EXPECT_EQ(staged_a.back(), 0);
  std::move(close_relay).Invoke();
  EXPECT_THAT(push_a.get(), StatusIs(StatusCode::kInternal));

  std::fill(sender_buffer.begin(), sender_buffer.end(), kPayloadB);
  ABSL_EXPECT_OK(sender->PushWeightsResharded(
      MakeSimplePushRequest(kUuidB, /*skip_d2h=*/true, *receiver, 1, kBytes)));
  EXPECT_THAT(receiver->AwaitVersionedReceive(kUuidB, kWait, never_cancelled_),
              IsOkAndHolds(CommittedVersion(version_b)));
  EXPECT_EQ(ReadHostLayerBytes(*receiver, 0, kBytes),
            std::vector<uint8_t>(kBytes, kPayloadB));
}

TEST_F(WeightSynchronizerTest,
       StalledRawPushHitsReadStallTimeoutAndFailsVersionedReceive) {
  constexpr size_t kBytes = 64 * 1024;
  constexpr size_t kForwardedBytes = kBytes / 2;
  constexpr uint64_t kUuidA = 821;
  constexpr uint8_t kPayloadA = 0xC7;
  constexpr absl::Duration kReadStallTimeout = absl::Milliseconds(150);
  // Generous receive timeout so only the read-stall timeout can fire.
  constexpr absl::Duration kReceiveTimeout = absl::Minutes(1);
  constexpr absl::Duration kAwaitBound = absl::Seconds(10);
  TF_ASSERT_OK_AND_ASSIGN(auto receiver,
                       LookupCountingSynchronizer::CreateCpu(kBytes));
  ABSL_ASSERT_OK(receiver->SetAcceptedReadStallTimeout(kReadStallTimeout));
  TF_ASSERT_OK_AND_ASSIGN(auto sender,
                       WeightSynchronizerBase::Create(1, 1, kBytes, 0));
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> sender_buffer,
                       sender->GetHostBuffer(0, 0));
  std::fill(sender_buffer.begin(), sender_buffer.end(), kPayloadA);
  TF_ASSERT_OK_AND_ASSIGN(auto version_a,
                       WeightVersion::FromBytes("vStall", "version"));

  ABSL_ASSERT_OK(receiver->PrepareVersionedReceive(
      MakeRecvReq(kUuidA),
      {.version = version_a, .receive_timeout = kReceiveTimeout}));
  TF_ASSERT_OK_AND_ASSIGN(auto session_a, receiver->GetSession(kUuidA));

  TF_ASSERT_OK_AND_ASSIGN(StalledTcpRelay relay, StalledTcpRelay::Listen());
  tpu_sync::rpc::StartTransferRequest push_a_req =
      MakeSimplePushRequest(kUuidA, /*skip_d2h=*/true, *receiver, 1, kBytes);
  (*push_a_req.mutable_shard_push_schedules())[0]
      .mutable_entries(0)
      ->set_dst_peer(absl::StrCat("127.0.0.1:", relay.port()));
  const size_t lookups_before = receiver->lookups();
  std::future<absl::Status> push_a = PushAsync(*sender, push_a_req);
  absl::Cleanup close_relay = [&] { relay.Close(); };
  ABSL_ASSERT_OK(
      relay.AcceptAndForwardPrefix(*receiver->local_port(), kForwardedBytes));
  ASSERT_TRUE(WaitUntil([&] { return receiver->lookups() > lookups_before; }));

  const absl::Time await_start = absl::Now();
  EXPECT_THAT(
      receiver->AwaitVersionedReceive(kUuidA, kAwaitBound, never_cancelled_),
      StatusIs(StatusCode::kDeadlineExceeded,
               AllOf(HasSubstr("read-stall timeout"),
                     HasSubstr("AwaitVersionedReceive"))));
  EXPECT_LT(absl::Now() - await_start, kAwaitBound);
  // Wait for the receiver connection to close before inspecting session_a->Done
  // and staged bytes so the connection thread has completed EndOp().
  ASSERT_THAT(relay.ReadReceiverFirstByte(),
              StatusIs(StatusCode::kUnavailable));
  ASSERT_TRUE(session_a->GetDoneFuture().IsReady());
  EXPECT_THAT(
      session_a->GetStatus(),
      StatusIs(StatusCode::kDeadlineExceeded, HasSubstr("read-stall timeout")));
  EXPECT_THAT(receiver->GetSession(kUuidA),
              IsOkAndHolds(AllOf(
                  RefusesPushes(),
                  SessionStatusIs(StatusIs(StatusCode::kDeadlineExceeded,
                                           HasSubstr("read-stall timeout"))))));
  const std::vector<uint8_t> staged_a =
      ReadHostLayerBytes(*receiver, 0, kBytes);
  ASSERT_EQ(staged_a.size(), kBytes);
  EXPECT_EQ(staged_a.front(), kPayloadA);
  EXPECT_EQ(staged_a.back(), 0);
  std::move(close_relay).Invoke();
  EXPECT_THAT(push_a.get(), StatusIs(StatusCode::kInternal));
}

TEST_F(WeightSynchronizerTest, H2dWithVersionCopiesCommittedVersionToDevice) {
  constexpr size_t kNumLayers = 2;
  constexpr size_t kBytes = 4096;
  constexpr uint64_t kUuid = 1201;
  auto raw0 = GatedRawBuffer::Filled(kBytes, 0x00);
  auto raw1 = GatedRawBuffer::Filled(kBytes, 0x00);
  TF_ASSERT_OK_AND_ASSIGN(auto receiver, CreateU8Source({raw0, raw1}));
  TF_ASSERT_OK_AND_ASSIGN(
      auto sender, WeightSynchronizerBase::Create(kNumLayers, 1, kBytes, 0));
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> src0, sender->GetHostBuffer(0, 0));
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> src1, sender->GetHostBuffer(1, 0));
  std::fill(src0.begin(), src0.end(), 0x5C);
  std::fill(src1.begin(), src1.end(), 0x6D);
  TF_ASSERT_OK_AND_ASSIGN(auto v1, WeightVersion::FromBytes("v1", "version"));
  TF_ASSERT_OK_AND_ASSIGN(auto v2, WeightVersion::FromBytes("v2", "version"));
  ABSL_ASSERT_OK(receiver->PrepareVersionedReceive(
      MakeRecvReq(kUuid, {{0, 1}, {1, 1}}), {.version = v1}));
  ABSL_ASSERT_OK(sender->PushWeightsResharded(MakeSimplePushRequest(
      kUuid, /*skip_d2h=*/true, *receiver, kNumLayers, kBytes)));
  ASSERT_THAT(receiver->AwaitVersionedReceive(kUuid, kWait, never_cancelled_),
              IsOkAndHolds(CommittedVersion(v1)));
  // The commit staged both layers in host memory and copied nothing to device.
  EXPECT_EQ(ReadHostLayerBytes(*receiver, 1, kBytes),
            std::vector<uint8_t>(kBytes, 0x6D));
  EXPECT_EQ(raw0->bytes(), std::vector<uint8_t>(kBytes, 0x00));
  EXPECT_EQ(raw1->bytes(), std::vector<uint8_t>(kBytes, 0x00));

  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture h2d_future,
                       receiver->H2d(/*uuid=*/0, v1));
  EXPECT_TRUE(h2d_future.IsReady());
  ABSL_ASSERT_OK(h2d_future.Await());
  EXPECT_EQ(raw0->bytes(), std::vector<uint8_t>(kBytes, 0x5C));
  EXPECT_EQ(raw1->bytes(), std::vector<uint8_t>(kBytes, 0x6D));
  const WeightSyncMetrics m = receiver->GetMetrics();
  EXPECT_EQ(m.last_h2d_bytes, kNumLayers * kBytes);
  EXPECT_EQ(m.total_h2d_bytes, kNumLayers * kBytes);
  EXPECT_GT(m.last_h2d_time_ms, 0.0);
  EXPECT_GT(m.last_h2d_active_ms, 0.0);
  EXPECT_GT(m.last_h2d_span_ms, 0.0);
  EXPECT_GT(m.last_h2d_work_ms, 0.0);
  EXPECT_GE(m.last_h2d_work_ms, m.last_h2d_active_ms);
  EXPECT_GE(m.last_h2d_span_ms, m.last_h2d_active_ms);
  EXPECT_DOUBLE_EQ(m.last_h2h_recv_span_ms, 0.0);
  EXPECT_THAT(H2dWithVersionAndWait(*receiver, v2),
              StatusIs(StatusCode::kNotFound,
                       AllOf(HasSubstr(absl::StrCat("H2d(version=", v2, ")")),
                             HasSubstr(absl::StrCat("holds ", v1)))));
}

TEST_F(WeightSynchronizerTest,
       H2dWithVersionTilesDeferredLayersAndCopiesPreTiledLayersAsIs) {
  const xla::Shape tiled_shape = MakeTiledF32Shape();
  const size_t kBytes = xla::ShapeUtil::ByteSizeOf(tiled_shape);
  // The source's devices hold tiled bytes; its D2h() stages them detiled.
  const std::vector<uint8_t> device_tiled0 = MakeTiledPatternBytes(kBytes, 37);
  const std::vector<uint8_t> device_tiled1 = MakeTiledPatternBytes(kBytes, 53);
  auto source_raw0 = std::make_shared<GatedRawBuffer>(device_tiled0);
  auto source_raw1 = std::make_shared<GatedRawBuffer>(device_tiled1);
  TF_ASSERT_OK_AND_ASSIGN(
      auto source,
      CreateGatedSource(
          {{GatedRawBuffer::MakeHandle(source_raw0, tiled_shape)},
           {GatedRawBuffer::MakeHandle(source_raw1, tiled_shape)}}));
  TF_ASSERT_OK_AND_ASSIGN(auto d2h, source->D2h());
  ABSL_ASSERT_OK(d2h.Await());
  const std::vector<uint8_t> logical0 = ReadHostLayerBytes(*source, 0, kBytes);
  const std::vector<uint8_t> logical1 = ReadHostLayerBytes(*source, 1, kBytes);
  ASSERT_NE(logical0, device_tiled0);
  ASSERT_NE(logical1, device_tiled1);
  auto raw0 = GatedRawBuffer::Filled(kBytes, 0x00);
  auto raw1 = GatedRawBuffer::Filled(kBytes, 0x00);
  TF_ASSERT_OK_AND_ASSIGN(
      auto receiver,
      CreateGatedSource({{GatedRawBuffer::MakeHandle(raw0, tiled_shape)},
                         {GatedRawBuffer::MakeHandle(raw1, tiled_shape)}}));
  // Receives the source's staged logical bytes as `version`, commits them, and
  // clears the receiver's devices.
  auto commit = [&](const tpu_sync::rpc::StartTransferRequest& recv_req,
                    const WeightVersion& version) {
    ABSL_ASSERT_OK(
        receiver->PrepareVersionedReceive(recv_req, {.version = version}));
    ABSL_ASSERT_OK(source->PushWeightsResharded(MakeSimplePushRequest(
        recv_req.uuid(), /*skip_d2h=*/true, *receiver, 2, kBytes)));
    ASSERT_THAT(receiver->AwaitVersionedReceive(recv_req.uuid(), kWait,
                                                never_cancelled_),
                IsOkAndHolds(CommittedVersion(version)));
    raw0->Fill(0x00);
    raw1->Fill(0x00);
  };

  // DEFERRED: the logical bytes are tiled back into the source's device bytes.
  TF_ASSERT_OK_AND_ASSIGN(auto deferred,
                       WeightVersion::FromBytes("deferred", "version"));
  ASSERT_NO_FATAL_FAILURE(
      commit(MakeRecvReq(1301, {{0, 1}, {1, 1}}), deferred));
  ABSL_ASSERT_OK(H2dWithVersionAndWait(*receiver, deferred));
  EXPECT_EQ(raw0->bytes(), device_tiled0);
  EXPECT_EQ(raw1->bytes(), device_tiled1);

  // PRE_TILED: the host bytes are copied as is.
  TF_ASSERT_OK_AND_ASSIGN(auto pre_tiled,
                       WeightVersion::FromBytes("pre_tiled", "version"));
  auto pre_tiled_req = MakeRecvReq(1302, {{0, 1}, {1, 1}});
  pre_tiled_req.set_host_tiling_mode(tpu_sync::rpc::HOST_TILING_MODE_PRE_TILED);
  ASSERT_NO_FATAL_FAILURE(commit(pre_tiled_req, pre_tiled));
  ABSL_ASSERT_OK(H2dWithVersionAndWait(*receiver, pre_tiled));
  EXPECT_EQ(raw0->bytes(), logical0);
  EXPECT_EQ(raw1->bytes(), logical1);

  // DEFERRED with skip_tiling for layer 1 only: layer 0 is tiled, and layer 1
  // is copied as is.
  TF_ASSERT_OK_AND_ASSIGN(auto skipped,
                       WeightVersion::FromBytes("skip_tiling", "version"));
  auto skipped_req = MakeRecvReq(1303, {{0, 1}, {1, 1}});
  (*skipped_req.mutable_skip_tiling())[1] = true;
  ASSERT_NO_FATAL_FAILURE(commit(skipped_req, skipped));
  ABSL_ASSERT_OK(H2dWithVersionAndWait(*receiver, skipped));
  EXPECT_EQ(raw0->bytes(), device_tiled0);
  EXPECT_EQ(raw1->bytes(), logical1);
}

TEST_F(WeightSynchronizerTest, H2dWithVersionHoldsReadPinUntilCopyFinishes) {
  constexpr size_t kBytes = 4096;
  constexpr uint64_t kUuid = 1401;
  auto raw = GatedRawBuffer::Filled(kBytes, 0x00);
  TF_ASSERT_OK_AND_ASSIGN(auto receiver, CreateU8Source({raw}));
  TF_ASSERT_OK_AND_ASSIGN(auto sender,
                       WeightSynchronizerBase::Create(1, 1, kBytes, 0));
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> sender_buf,
                       sender->GetHostBuffer(0, 0));
  std::fill(sender_buf.begin(), sender_buf.end(), 0x7A);
  TF_ASSERT_OK_AND_ASSIGN(auto v1, WeightVersion::FromBytes("v1", "version"));
  TF_ASSERT_OK_AND_ASSIGN(auto v2, WeightVersion::FromBytes("v2", "version"));
  ABSL_ASSERT_OK(
      receiver->PrepareVersionedReceive(MakeRecvReq(kUuid), {.version = v1}));
  ABSL_ASSERT_OK(sender->PushWeightsResharded(
      MakeSimplePushRequest(kUuid, /*skip_d2h=*/true, *receiver, 1, kBytes)));
  ASSERT_THAT(receiver->AwaitVersionedReceive(kUuid, kWait, never_cancelled_),
              IsOkAndHolds(CommittedVersion(v1)));

  auto gate = raw->ArmH2dGate();
  std::future<absl::Status> h2d = std::async(
      std::launch::async, [&] { return H2dWithVersionAndWait(*receiver, v1); });
  // Runs before `h2d` waits in its destructor: dropping an unset gate fails the
  // copy, so an early return cannot hang.
  absl::Cleanup drop_gate = [&gate] {
    xla::Promise<> drop(std::move(gate.promise));
  };
  ASSERT_TRUE(gate.started->WaitForNotificationWithTimeout(kWait));
  // The copy in flight pins v1, so a newer receive cannot claim host staging.
  EXPECT_THAT(receiver->PrepareVersionedReceive(
                  MakeRecvReq(1402), {.version = v2, .drain_timeout = kShort}),
              StatusIs(StatusCode::kDeadlineExceeded,
                       AllOf(HasSubstr("active read pins: 1"),
                             HasSubstr(absl::StrCat(" of ", v1)))));
  EXPECT_EQ(raw->bytes(), std::vector<uint8_t>(kBytes, 0x00));
  gate.promise.Set(absl::OkStatus());
  ABSL_EXPECT_OK(h2d.get());
  EXPECT_EQ(raw->bytes(), std::vector<uint8_t>(kBytes, 0x7A));
  // The copy released its pin; the timed-out prepare already unstaged v1.
  ABSL_EXPECT_OK(receiver->PrepareVersionedReceive(
      MakeRecvReq(1403), {.version = v2, .drain_timeout = kShort}));
  EXPECT_THAT(H2dWithVersionAndWait(*receiver, v1),
              StatusIs(StatusCode::kNotFound, HasSubstr("holds no version")));
}

TEST_F(WeightSynchronizerTest, H2dWithVersionReportsCopyFailureAndReleasesPin) {
  constexpr size_t kBytes = 4096;
  auto raw = GatedRawBuffer::Filled(kBytes, 0x00);
  TF_ASSERT_OK_AND_ASSIGN(auto receiver, CreateU8Source({raw}));
  TF_ASSERT_OK_AND_ASSIGN(auto v1, WeightVersion::FromBytes("v1", "version"));
  ABSL_ASSERT_OK(receiver->PrepareVersionedReceive(MakeRecvReq(1701, {}),
                                                   {.version = v1}));
  ASSERT_THAT(receiver->AwaitVersionedReceive(1701, kWait, never_cancelled_),
              IsOkAndHolds(CommittedVersion(v1)));
  ABSL_ASSERT_OK(H2dWithVersionAndWait(*receiver, v1));
  const WeightSyncMetrics before = receiver->GetMetrics();
  ASSERT_EQ(before.total_h2d_bytes, kBytes);

  auto gate = raw->ArmH2dGate();
  std::future<absl::Status> h2d = std::async(
      std::launch::async, [&] { return H2dWithVersionAndWait(*receiver, v1); });
  absl::Cleanup drop_gate = [&gate] {
    xla::Promise<> drop(std::move(gate.promise));
  };
  ASSERT_TRUE(gate.started->WaitForNotificationWithTimeout(kWait));
  gate.promise.Set(absl::InternalError("injected H2D failure"));
  EXPECT_THAT(
      h2d.get(),
      StatusIs(StatusCode::kInternal,
               AllOf(HasSubstr(absl::StrCat("H2d(version=", v1,
                                            ") of receive uuid=1701: ")),
                     HasSubstr("injected H2D failure"))));
  const WeightSyncMetrics after = receiver->GetMetrics();
  EXPECT_EQ(after.last_h2d_bytes, before.last_h2d_bytes);
  EXPECT_EQ(after.total_h2d_bytes, before.total_h2d_bytes);
  // The failed copy released its pin.
  ABSL_EXPECT_OK(receiver->PrepareVersionedReceive(MakeRecvReq(1702, {}),
                                                   {.drain_timeout = kShort}));
}

TEST_F(WeightSynchronizerTest,
       H2dWithVersionHoldsPinUntilStartedCopiesFinishWhenALayerFailsToStart) {
  constexpr size_t kBytes = 4096;
  auto raw0 = GatedRawBuffer::Filled(kBytes, 0x00);
  auto raw1 = GatedRawBuffer::Filled(kBytes, 0x00);
  TF_ASSERT_OK_AND_ASSIGN(auto receiver, CreateU8Source({raw0, raw1}));
  TF_ASSERT_OK_AND_ASSIGN(auto v1, WeightVersion::FromBytes("v1", "version"));
  ABSL_ASSERT_OK(receiver->PrepareVersionedReceive(MakeRecvReq(1801, {}),
                                                   {.version = v1}));
  ASSERT_THAT(receiver->AwaitVersionedReceive(1801, kWait, never_cancelled_),
              IsOkAndHolds(CommittedVersion(v1)));

  // Unbinding the weights while layer 0 copies makes layer 1 fail to start.
  auto gate = raw0->ArmH2dGate([&] { receiver->UnbindWeights(); });
  std::future<absl::Status> h2d = std::async(
      std::launch::async, [&] { return H2dWithVersionAndWait(*receiver, v1); });
  absl::Cleanup drop_gate = [&gate] {
    xla::Promise<> drop(std::move(gate.promise));
  };
  ASSERT_TRUE(gate.started->WaitForNotificationWithTimeout(kWait));
  // Layer 0's copy still reads host staging, so v1 stays pinned.
  EXPECT_THAT(receiver->PrepareVersionedReceive(MakeRecvReq(1802, {}),
                                                {.drain_timeout = kShort}),
              StatusIs(StatusCode::kDeadlineExceeded,
                       AllOf(HasSubstr("active read pins: 1"),
                             HasSubstr(absl::StrCat(" of ", v1)))));
  gate.promise.Set(absl::OkStatus());
  EXPECT_THAT(
      h2d.get(),
      StatusIs(StatusCode::kFailedPrecondition,
               AllOf(HasSubstr(absl::StrCat("H2d(version=", v1,
                                            ") of receive uuid=1801: ")),
                     HasSubstr("device weights are unbound"))));
  ABSL_EXPECT_OK(receiver->PrepareVersionedReceive(MakeRecvReq(1803, {}),
                                                   {.drain_timeout = kShort}));
}

TEST_F(WeightSynchronizerTest,
       H2dWithVersionRejectsUnstagedVersionsAndUnboundWeights) {
  auto raw = GatedRawBuffer::Filled(4096, 0x00);
  TF_ASSERT_OK_AND_ASSIGN(auto receiver, CreateU8Source({raw}));
  TF_ASSERT_OK_AND_ASSIGN(auto v1, WeightVersion::FromBytes("v1", "version"));
  TF_ASSERT_OK_AND_ASSIGN(auto v2, WeightVersion::FromBytes("v2", "version"));
  EXPECT_THAT(H2dWithVersionAndWait(*receiver, v1),
              StatusIs(StatusCode::kNotFound,
                       AllOf(HasSubstr(absl::StrCat("H2d(version=", v1, ")")),
                             HasSubstr("holds no version"))));

  // A pin leaked by a failed H2d() would time out the later prepare.
  ABSL_ASSERT_OK(receiver->PrepareVersionedReceive(
      MakeRecvReq(1501, {}), {.version = v1, .drain_timeout = kShort}));
  ASSERT_THAT(receiver->AwaitVersionedReceive(1501, kWait, never_cancelled_),
              IsOkAndHolds(CommittedVersion(v1)));
  ABSL_EXPECT_OK(H2dWithVersionAndWait(*receiver, v1));
  EXPECT_THAT(
      receiver->H2d(/*uuid=*/1, v1),
      StatusIs(StatusCode::kInvalidArgument,
               AllOf(HasSubstr("uuid=1"), HasSubstr(absl::StrCat(v1)))));
  receiver->UnbindWeights();
  EXPECT_THAT(
      H2dWithVersionAndWait(*receiver, v1),
      StatusIs(StatusCode::kFailedPrecondition,
               AllOf(HasSubstr(absl::StrCat("H2d(version=", v1,
                                            ") of receive uuid=1501: ")),
                     HasSubstr("device weights are unbound"))));
  // The failed H2d() released its pin.
  ABSL_EXPECT_OK(receiver->PrepareVersionedReceive(
      MakeRecvReq(1502, {}), {.version = v2, .drain_timeout = kShort}));

  // Without device buffers, H2d(0, version) only checks the version.
  TF_ASSERT_OK_AND_ASSIGN(auto cpu_only,
                       LayerNotifyingSynchronizer::CreateCpu(1, 4096));
  ABSL_ASSERT_OK(cpu_only->PrepareVersionedReceive(MakeRecvReq(1503, {}),
                                                   {.version = v1}));
  ASSERT_THAT(cpu_only->AwaitVersionedReceive(1503, kWait, never_cancelled_),
              IsOkAndHolds(CommittedVersion(v1)));
  ABSL_EXPECT_OK(H2dWithVersionAndWait(*cpu_only, v1));
  EXPECT_THAT(H2dWithVersionAndWait(*cpu_only, v2),
              StatusIs(StatusCode::kNotFound));
}

TEST_F(WeightSynchronizerTest,
       PrepareVersionedReceiveRejectsAutoH2dAndHookedEngines) {
  constexpr uint64_t kUuid = 1601;
  const tpu_sync::rpc::StartTransferRequest req = MakeRecvReq(kUuid);
  TF_ASSERT_OK_AND_ASSIGN(
      auto auto_h2d_engine,
      WeightSynchronizerBase::Create(
          /*num_layers=*/1, /*num_shards=*/1, /*slice_byte_size=*/4096,
          /*local_port=*/0, /*host_blocks_to_allocate=*/std::nullopt,
          /*parallelism=*/1, /*listener_port=*/std::nullopt,
          /*bind_ip=*/std::nullopt, /*layer_names=*/{}, /*auto_h2d=*/true));
  EXPECT_THAT(
      auto_h2d_engine->PrepareVersionedReceive(req, {}),
      StatusIs(StatusCode::kUnimplemented,
               AllOf(HasSubstr("uuid=1601"), HasSubstr("(engine has auto_h2d)"),
                     HasSubstr("H2d(version)"))));
  EXPECT_THAT(auto_h2d_engine->GetSession(kUuid),
              StatusIs(StatusCode::kNotFound));
  EXPECT_FALSE(Peer::IsActive(*auto_h2d_engine, kUuid));
  EXPECT_FALSE(Peer::HasLiveSession(*auto_h2d_engine, kUuid));
  EXPECT_EQ(Peer::AnySession(*auto_h2d_engine, kUuid), nullptr);
  // A malformed request still gets InvalidArgument first.
  EXPECT_THAT(auto_h2d_engine->PrepareVersionedReceive(MakeRecvReq(0), {}),
              StatusIs(StatusCode::kInvalidArgument));

  TF_ASSERT_OK_AND_ASSIGN(auto hooked_engine,
                       LayerNotifyingSynchronizer::CreateCpu(1, 4096));
  hooked_engine->RegisterH2dStartHook([] {});
  EXPECT_THAT(hooked_engine->PrepareVersionedReceive(req, {}),
              StatusIs(StatusCode::kUnimplemented,
                       AllOf(HasSubstr("(engine has H2D hooks)"),
                             HasSubstr("H2d(version)"))));
  EXPECT_THAT(hooked_engine->GetSession(kUuid),
              StatusIs(StatusCode::kNotFound));

  // The same request prepares on an engine without auto_h2d or hooks.
  TF_ASSERT_OK_AND_ASSIGN(auto plain_engine,
                       LayerNotifyingSynchronizer::CreateCpu(1, 4096));
  ABSL_EXPECT_OK(plain_engine->PrepareVersionedReceive(req, {}));
  ABSL_EXPECT_OK(plain_engine->GetSession(kUuid));
}

TEST_F(WeightSynchronizerTest, PrepareVersionedReceiveRejectsDeltaEngines) {
  std::unique_ptr<xla::PjRtClient> client = CpuClient();
  std::unique_ptr<DeltaReceiver> receiver =
      DeltaReceiver::Create(client.get(), /*auto_h2d=*/false);
  ASSERT_NE(receiver, nullptr);
  WeightSynchronizerBase& ws = receiver->ws();
  constexpr uint64_t kUuid = 1602;
  EXPECT_THAT(ws.PrepareVersionedReceive(MakeRecvReq(kUuid), {}),
              StatusIs(StatusCode::kUnimplemented,
                       AllOf(HasSubstr("uuid=1602"),
                             HasSubstr("delta weight sync"))));
  EXPECT_THAT(ws.GetSession(kUuid), StatusIs(StatusCode::kNotFound));
  EXPECT_FALSE(Peer::IsActive(ws, kUuid));
  EXPECT_FALSE(Peer::HasLiveSession(ws, kUuid));
  EXPECT_EQ(Peer::AnySession(ws, kUuid), nullptr);
  // A malformed request still gets InvalidArgument before the delta check.
  EXPECT_THAT(ws.PrepareVersionedReceive(MakeRecvReq(0), {}),
              StatusIs(StatusCode::kInvalidArgument));
}

TEST_F(WeightSynchronizerTest, H2dRoundTrackerOverlappingAndGappedWindows) {
  auto tracker = std::make_shared<Peer::H2dRoundTracker>();

  const Peer::H2dRoundSnapshot empty = tracker->Snapshot();
  EXPECT_DOUBLE_EQ(empty.active_ms, 0.0);
  EXPECT_DOUBLE_EQ(empty.span_ms, 0.0);
  EXPECT_DOUBLE_EQ(empty.work_ms, 0.0);

  // Destroying an unstarted span must not open or close an interval.
  {
    auto unstarted =
        std::make_shared<Peer::LayerH2dSpan>(tracker, /*num_shards=*/2);
    unstarted->OnShardDone();
  }
  const Peer::H2dRoundSnapshot after_unstarted = tracker->Snapshot();
  EXPECT_DOUBLE_EQ(after_unstarted.active_ms, 0.0);
  EXPECT_DOUBLE_EQ(after_unstarted.span_ms, 0.0);
  EXPECT_DOUBLE_EQ(after_unstarted.work_ms, 0.0);

  // Window 1: two overlapping 2-shard layers -> work > active (no double
  // counting concurrent layers in active).
  auto layer0 = std::make_shared<Peer::LayerH2dSpan>(tracker, /*num_shards=*/2);
  auto layer1 = std::make_shared<Peer::LayerH2dSpan>(tracker, /*num_shards=*/2);

  layer0->OnShardStart();
  absl::SleepFor(absl::Milliseconds(10));
  layer1->OnShardStart();
  layer0->OnShardStart();  // second shard of layer0 must not double-begin
  absl::SleepFor(absl::Milliseconds(15));
  layer0->OnShardDone();  // 1 shard still remaining -> layer0 stays active
  layer1->OnShardStart();
  absl::SleepFor(absl::Milliseconds(10));
  layer0->OnShardDone();  // layer0 ends (~35ms)
  absl::SleepFor(absl::Milliseconds(10));
  layer1->OnShardDone();
  layer1->OnShardDone();  // layer1 ends (~35ms); active window 1 ends (~45ms)

  const Peer::H2dRoundSnapshot mid = tracker->Snapshot();
  EXPECT_GT(mid.active_ms, 0.0);
  EXPECT_GT(mid.work_ms, mid.active_ms);
  EXPECT_GE(mid.span_ms, mid.active_ms);

  // Inter-stage idle gap while active_layers == 0 -> excluded from active,
  // included in span.
  absl::SleepFor(absl::Milliseconds(25));

  // Window 2: started 2-shard layer closed by destructor when a shard never
  // finishes (~10ms).
  {
    auto layer2 =
        std::make_shared<Peer::LayerH2dSpan>(tracker, /*num_shards=*/2);
    layer2->OnShardStart();
    absl::SleepFor(absl::Milliseconds(10));
  }

  const Peer::H2dRoundSnapshot snap = tracker->Snapshot();
  EXPECT_GT(snap.active_ms, mid.active_ms);
  EXPECT_GT(snap.work_ms, snap.active_ms);
  EXPECT_GT(snap.span_ms, snap.active_ms + 10.0);
}

TEST_F(WeightSynchronizerTest,
       ReceiverMetricsSymmetricFullDeltaAndResetAutoH2d) {
  constexpr size_t kDeltaElems = 65536;  // 64 KiB U8 layer 0
  constexpr size_t kDenseElems = 65536;  // 256 KiB F32 layer 1
  constexpr uint32_t kCapacity = 256;
  constexpr size_t kDeltaLayer = 0;
  constexpr size_t kDenseLayer = 1;
  constexpr size_t kPatchLayer = 2;

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> client,
                       xla::GetXlaPjrtCpuClient(xla::CpuClientOptions()));
  TF_ASSERT_OK_AND_ASSIGN(
      xla::PjRtMemorySpace * memory_space,
      client->addressable_devices()[0]->default_memory_space());

  std::vector<uint8_t> init_delta(kDeltaElems, 0x11);
  std::vector<float> init_dense(kDenseElems, 1.0f);
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> buf0,
      client->BufferFromHostBuffer(
          init_delta.data(), xla::U8, {static_cast<int64_t>(kDeltaElems)},
          /*byte_strides=*/std::nullopt,
          xla::PjRtClient::HostBufferSemantics::
              kImmutableUntilTransferCompletes,
          /*on_done_with_host_buffer=*/nullptr, memory_space,
          /*device_layout=*/nullptr));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> buf1,
      client->BufferFromHostBuffer(
          init_dense.data(), xla::F32, {static_cast<int64_t>(kDenseElems)},
          /*byte_strides=*/std::nullopt,
          xla::PjRtClient::HostBufferSemantics::
              kImmutableUntilTransferCompletes,
          /*on_done_with_host_buffer=*/nullptr, memory_space,
          /*device_layout=*/nullptr));
  TF_ASSERT_OK_AND_ASSIGN(raiden::RaidenBufferHandle h0,
                       raiden::RaidenBufferHandle::Acquire(buf0.get()));
  TF_ASSERT_OK_AND_ASSIGN(raiden::RaidenBufferHandle h1,
                       raiden::RaidenBufferHandle::Acquire(buf1.get()));

  DeltaLayerOptions delta_opt;
  delta_opt.weight_layer_idx = kDeltaLayer;
  delta_opt.patch_capacity = kCapacity;
  delta_opt.global_dimensions = {static_cast<int64_t>(kDeltaElems)};
  delta_opt.sender_shards_per_dimension = {1};
  delta_opt.shard_boxes = {{{0}, {static_cast<int64_t>(kDeltaElems)}}};
  DeltaSyncOptions delta_sync_opts;
  delta_sync_opts.layers = {delta_opt};

  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> dest,
      WeightSynchronizerBase::CreateWithDelta(
          {{h0}, {h1}}, delta_sync_opts, /*local_port=*/0,
          /*unsafe_skip_buffer_lock=*/false, /*parallelism=*/2,
          /*listener_port=*/std::nullopt, /*bind_ip=*/std::nullopt,
          /*layer_names=*/{}, /*auto_h2d=*/true));
  ASSERT_TRUE(dest->local_port().has_value());
  const std::string dest_peer = absl::StrCat("127.0.0.1:", *dest->local_port());

  const std::vector<DeltaPatchLayerInfo> patches = dest->delta_patch_layers();
  ASSERT_THAT(patches, testing::SizeIs(1));
  const size_t seg_words = patches[0].segment_words;
  const size_t patch_bytes = seg_words * sizeof(uint32_t);
  const size_t dense_bytes = kDenseElems * sizeof(float);

  // CPU-only sender with 3 layers matching dest's layer indices (0=delta
  // weight, 1=dense weight, 2=patch).
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> src,
      WeightSynchronizerBase::Create(
          /*num_layers=*/3, /*num_shards=*/1,
          std::vector<size_t>{kDeltaElems, dense_bytes, patch_bytes},
          /*local_port=*/0, /*host_blocks_to_allocate=*/1, /*parallelism=*/2));

  auto push_layers = [&](uint64_t uuid,
                         const std::vector<std::pair<size_t, size_t>>& layers)
      -> absl::Status {
    absl::flat_hash_map<size_t, uint32_t> expected_per_layer;
    tpu_sync::rpc::StartTransferRequest push_req;
    push_req.set_is_sender(true);
    push_req.set_skip_d2h(true);
    push_req.set_uuid(uuid);
    auto& schedule = (*push_req.mutable_shard_push_schedules())[0];
    for (const auto& [layer_idx, size_bytes] : layers) {
      expected_per_layer[layer_idx] = 1;
      auto* entry = schedule.add_entries();
      entry->set_dst_peer(dest_peer);
      entry->set_dst_shard_idx(0);
      entry->set_src_offset_bytes(0);
      entry->set_dst_offset_bytes(0);
      entry->set_size_bytes(size_bytes);
      entry->set_count(1);
      entry->set_layer_idx(static_cast<int32_t>(layer_idx));
    }
    ABSL_RETURN_IF_ERROR(
        dest->RegisterExpectedLayerChunks(uuid, expected_per_layer));
    ABSL_RETURN_IF_ERROR(dest->RegisterExpectedChunks(
        uuid, static_cast<uint32_t>(layers.size())));
    ABSL_RETURN_IF_ERROR(src->PushWeightsResharded(push_req));
    return dest->WaitForTransferCompletion(uuid);
  };

  // Round 1 (FULL): layers 0 and 1 over real RawBufferTransport.
  std::vector<uint8_t> w1(kDeltaElems, 0x22);
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> src_l0,
                       src->GetHostBuffer(kDeltaLayer, 0));
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> src_l1,
                       src->GetHostBuffer(kDenseLayer, 0));
  std::memcpy(src_l0.data(), w1.data(), w1.size());
  std::memset(src_l1.data(), 0x33, dense_bytes);

  ABSL_ASSERT_OK(push_layers(
      /*uuid=*/101, {{kDeltaLayer, kDeltaElems}, {kDenseLayer, dense_bytes}}));
  const WeightSyncMetrics m_full1 = dest->GetMetrics();
  EXPECT_GT(m_full1.last_h2h_recv_span_ms, 0.0);
  EXPECT_GT(m_full1.last_h2d_active_ms, 0.0);
  EXPECT_GT(m_full1.last_h2d_span_ms, 0.0);
  EXPECT_GT(m_full1.last_h2d_work_ms, 0.0);
  EXPECT_GE(m_full1.last_h2d_work_ms, m_full1.last_h2d_active_ms);
  EXPECT_GE(m_full1.last_h2d_span_ms, m_full1.last_h2d_active_ms);
  EXPECT_EQ(m_full1.last_delta_applied_elements, 0);
  EXPECT_DOUBLE_EQ(m_full1.last_delta_validate_ms, 0.0);
  EXPECT_DOUBLE_EQ(m_full1.last_delta_apply_ms, 0.0);
  EXPECT_DOUBLE_EQ(m_full1.last_delta_h2d_ms, 0.0);

  // Round 2 (DELTA): patch layer 2 (updating layer 0) + dense layer 1.
  std::vector<uint8_t> w2 = w1;
  for (size_t i = 0; i < 16; ++i) {
    w2[i * 1024] ^= 0x55;
  }
  TF_ASSERT_OK_AND_ASSIGN(
      const delta::SegmentLayout seg_layout,
      delta::SegmentLayout::Create(kDeltaElems, /*element_size=*/1, kCapacity));
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> src_patch,
                       src->GetHostBuffer(kPatchLayer, 0));
  std::vector<uint8_t> encoder_staging = w1;
  TF_ASSERT_OK_AND_ASSIGN(
      const delta::EncodeResult enc,
      delta::EncodeSegment(
          seg_layout, {.base_generation = 101, .new_generation = 102}, w2,
          absl::MakeSpan(encoder_staging),
          absl::Span<uint32_t>(reinterpret_cast<uint32_t*>(src_patch.data()),
                               seg_words)));
  ASSERT_EQ(enc.status, delta::SegmentStatus::kOk);
  ASSERT_EQ(enc.entry_count, 16);

  ABSL_ASSERT_OK(push_layers(
      /*uuid=*/102, {{kPatchLayer, patch_bytes}, {kDenseLayer, dense_bytes}}));
  const WeightSyncMetrics m_delta = dest->GetMetrics();
  EXPECT_GT(m_delta.last_h2h_recv_span_ms, 0.0);
  EXPECT_GT(m_delta.last_h2d_active_ms, 0.0);
  EXPECT_GT(m_delta.last_h2d_span_ms, 0.0);
  EXPECT_GT(m_delta.last_h2d_work_ms, 0.0);
  EXPECT_GE(m_delta.last_h2d_work_ms, m_delta.last_h2d_active_ms);
  EXPECT_GE(m_delta.last_h2d_span_ms, m_delta.last_h2d_active_ms);
  EXPECT_EQ(m_delta.last_delta_applied_elements, 16);

  // Round 3 (FULL after DELTA): delta_* must reset to 0, no stale bleed-over.
  ABSL_ASSERT_OK(push_layers(
      /*uuid=*/103, {{kDeltaLayer, kDeltaElems}, {kDenseLayer, dense_bytes}}));
  const WeightSyncMetrics m_full2 = dest->GetMetrics();
  EXPECT_GT(m_full2.last_h2h_recv_span_ms, 0.0);
  EXPECT_GT(m_full2.last_h2d_active_ms, 0.0);
  EXPECT_GT(m_full2.last_h2d_span_ms, 0.0);
  EXPECT_GT(m_full2.last_h2d_work_ms, 0.0);
  EXPECT_GE(m_full2.last_h2d_work_ms, m_full2.last_h2d_active_ms);
  EXPECT_GE(m_full2.last_h2d_span_ms, m_full2.last_h2d_active_ms);
  EXPECT_EQ(m_full2.last_delta_applied_elements, 0);
  EXPECT_DOUBLE_EQ(m_full2.last_delta_validate_ms, 0.0);
  EXPECT_DOUBLE_EQ(m_full2.last_delta_apply_ms, 0.0);
  EXPECT_DOUBLE_EQ(m_full2.last_delta_h2d_ms, 0.0);

  dest->ResetMetrics();
  const WeightSyncMetrics m_reset = dest->GetMetrics();
  EXPECT_DOUBLE_EQ(m_reset.last_h2h_recv_span_ms, 0.0);
  EXPECT_DOUBLE_EQ(m_reset.last_h2d_active_ms, 0.0);
  EXPECT_DOUBLE_EQ(m_reset.last_h2d_span_ms, 0.0);
  EXPECT_DOUBLE_EQ(m_reset.last_h2d_work_ms, 0.0);
}

TEST_F(WeightSynchronizerTest, ReceiverMetricsExplicitH2dAutoH2dFalse) {
  const std::vector<DeviceLayerSpec> specs = {
      {xla::U8, {65536}, {}},
      {xla::F32, {65536}, {}},
  };
  DeviceBackedSynchronizer dest;
  ASSERT_NO_FATAL_FAILURE(
      CreateDeviceBackedSynchronizer(specs, /*auto_h2d=*/false, &dest));
  ASSERT_TRUE(dest.ws->local_port().has_value());
  const std::string dest_peer =
      absl::StrCat("127.0.0.1:", *dest.ws->local_port());

  const size_t l0_bytes = 65536;
  const size_t l1_bytes = 65536 * sizeof(float);
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> src,
      WeightSynchronizerBase::Create(
          /*num_layers=*/2, /*num_shards=*/1,
          std::vector<size_t>{l0_bytes, l1_bytes}, /*local_port=*/0,
          /*host_blocks_to_allocate=*/1, /*parallelism=*/2));

  constexpr uint64_t kUuid = 201;
  tpu_sync::rpc::StartTransferRequest push_req;
  push_req.set_is_sender(true);
  push_req.set_skip_d2h(true);
  push_req.set_uuid(kUuid);
  auto& schedule = (*push_req.mutable_shard_push_schedules())[0];
  for (const auto& [layer_idx, bytes] :
       std::vector<std::pair<size_t, size_t>>{{0, l0_bytes}, {1, l1_bytes}}) {
    auto* entry = schedule.add_entries();
    entry->set_dst_peer(dest_peer);
    entry->set_dst_shard_idx(0);
    entry->set_src_offset_bytes(0);
    entry->set_dst_offset_bytes(0);
    entry->set_size_bytes(bytes);
    entry->set_count(1);
    entry->set_layer_idx(static_cast<int32_t>(layer_idx));
  }
  ABSL_ASSERT_OK(
      dest.ws->RegisterExpectedLayerChunks(kUuid, {{0, 1}, {1, 1}}));
  ABSL_ASSERT_OK(dest.ws->RegisterExpectedChunks(kUuid, 2));
  ABSL_ASSERT_OK(src->PushWeightsResharded(push_req));
  ABSL_ASSERT_OK(dest.ws->WaitForTransferCompletion(kUuid));

  // After network receive (before explicit H2d): H2H span is recorded; H2D
  // metrics remain 0 until explicit H2d() completes.
  const WeightSyncMetrics m_recv = dest.ws->GetMetrics();
  EXPECT_GT(m_recv.last_h2h_recv_span_ms, 0.0);
  EXPECT_DOUBLE_EQ(m_recv.last_h2d_active_ms, 0.0);
  EXPECT_DOUBLE_EQ(m_recv.last_h2d_span_ms, 0.0);
  EXPECT_DOUBLE_EQ(m_recv.last_h2d_work_ms, 0.0);

  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture h2d, dest.ws->H2d(kUuid));
  ABSL_ASSERT_OK(h2d.Await());

  const WeightSyncMetrics m_h2d = dest.ws->GetMetrics();
  EXPECT_DOUBLE_EQ(m_h2d.last_h2h_recv_span_ms, m_recv.last_h2h_recv_span_ms);
  EXPECT_GT(m_h2d.last_h2d_active_ms, 0.0);
  EXPECT_GT(m_h2d.last_h2d_span_ms, 0.0);
  EXPECT_GT(m_h2d.last_h2d_work_ms, 0.0);
  EXPECT_GE(m_h2d.last_h2d_work_ms, m_h2d.last_h2d_active_ms);
  EXPECT_GE(m_h2d.last_h2d_span_ms, m_h2d.last_h2d_active_ms);
}

TEST_F(WeightSynchronizerTest, ReceiverMetricsTransportSpanValidation) {
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> ws,
      WeightSynchronizerBase::Create(
          /*num_layers=*/2, /*num_shards=*/1, std::vector<size_t>{1024, 1024},
          /*local_port=*/0, /*host_blocks_to_allocate=*/1, /*parallelism=*/2));

  // Non-finite and negative transport spans are ignored -> 0.0.
  constexpr uint64_t kUuidInvalid = 301;
  ABSL_ASSERT_OK(
      ws->RegisterExpectedLayerChunksLocal(kUuidInvalid, {{0, 1}, {1, 1}}));
  ABSL_ASSERT_OK(ws->OnLayerDataReceived(0, kUuidInvalid));
  ABSL_ASSERT_OK(ws->OnLayerDataReceived(1, kUuidInvalid));
  ws->OnTransferReceiveSpanRecorded(kUuidInvalid, -5.0);
  ws->OnTransferReceiveSpanRecorded(
      kUuidInvalid, std::numeric_limits<double>::quiet_NaN());
  ws->OnTransferReceiveSpanRecorded(kUuidInvalid,
                                    std::numeric_limits<double>::infinity());
  ABSL_ASSERT_OK(ws->OnDataReceived(kUuidInvalid));
  EXPECT_DOUBLE_EQ(ws->GetMetrics().last_h2h_recv_span_ms, 0.0);

  // Valid non-negative finite transport span is reported.
  constexpr uint64_t kUuidValid = 302;
  ABSL_ASSERT_OK(
      ws->RegisterExpectedLayerChunksLocal(kUuidValid, {{0, 1}, {1, 1}}));
  ABSL_ASSERT_OK(ws->OnLayerDataReceived(0, kUuidValid));
  ABSL_ASSERT_OK(ws->OnLayerDataReceived(1, kUuidValid));
  ws->OnTransferReceiveSpanRecorded(kUuidValid, 42.5);
  ABSL_ASSERT_OK(ws->OnDataReceived(kUuidValid));
  EXPECT_DOUBLE_EQ(ws->GetMetrics().last_h2h_recv_span_ms, 42.5);

  // A subsequent transfer with no recorded transport span resets to 0.0.
  constexpr uint64_t kUuidUnset = 303;
  ABSL_ASSERT_OK(ws->RegisterExpectedLayerChunksLocal(kUuidUnset, {{0, 1}}));
  ABSL_ASSERT_OK(ws->OnLayerDataReceived(0, kUuidUnset));
  ABSL_ASSERT_OK(ws->OnDataReceived(kUuidUnset));
  EXPECT_DOUBLE_EQ(ws->GetMetrics().last_h2h_recv_span_ms, 0.0);
}

TEST_F(WeightSynchronizerTest, ReceiverMetricsDeltaAutoH2dFalse) {
  std::unique_ptr<xla::PjRtClient> client = CpuClient();
  std::unique_ptr<DeltaReceiver> receiver =
      DeltaReceiver::Create(client.get(), /*auto_h2d=*/false);
  ASSERT_NE(receiver, nullptr);
  WeightSynchronizerBase& ws = receiver->ws();

  const std::vector<uint8_t> g1(DeltaReceiver::kGlobalBytes, 0x11);
  const std::vector<float> dense(DeltaReceiver::kDenseFloats, 1.0f);
  ws.OnTransferReceiveSpanRecorded(/*uuid=*/401, 11.25);
  ABSL_ASSERT_OK(receiver->ReceiveFull(
      /*uuid=*/401, g1, dense, tpu_sync::rpc::HOST_TILING_MODE_DEFERRED));
  EXPECT_DOUBLE_EQ(ws.GetMetrics().last_h2h_recv_span_ms, 11.25);

  // Send a 1-entry DELTA patch for generation 402 with auto_h2d=false; H2H
  // span updates atomically with delta metrics while H2D metrics remain 0
  // until explicit H2d().
  std::vector<uint8_t> g2 = g1;
  g2[DeltaReceiver::kGlobalBytes / 2] ^= 0x01;
  ASSERT_NO_FATAL_FAILURE(receiver->WritePatches(g1, g2, 401, 402));
  ABSL_ASSERT_OK(ws.RegisterExpectedLayerChunksLocal(
      /*uuid=*/402, {{DeltaReceiver::kPatchLayer, 1}}));
  ABSL_ASSERT_OK(
      ws.OnLayerDataReceived(DeltaReceiver::kPatchLayer, /*uuid=*/402));
  ws.OnTransferReceiveSpanRecorded(/*uuid=*/402, 7.5);
  ABSL_ASSERT_OK(ws.OnDataReceived(/*uuid=*/402));

  const WeightSyncMetrics m_delta = ws.GetMetrics();
  EXPECT_DOUBLE_EQ(m_delta.last_h2h_recv_span_ms, 7.5);
  EXPECT_EQ(m_delta.last_delta_applied_elements, 1);
  EXPECT_DOUBLE_EQ(m_delta.last_delta_h2d_ms, 0.0);
  EXPECT_DOUBLE_EQ(m_delta.last_h2d_active_ms, 0.0);
  EXPECT_DOUBLE_EQ(m_delta.last_h2d_span_ms, 0.0);
  EXPECT_DOUBLE_EQ(m_delta.last_h2d_work_ms, 0.0);

  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture h2d, ws.H2d(/*uuid=*/402));
  ABSL_ASSERT_OK(h2d.Await());
  const WeightSyncMetrics m_after = ws.GetMetrics();
  EXPECT_DOUBLE_EQ(m_after.last_h2h_recv_span_ms, 7.5);
  EXPECT_GT(m_after.last_h2d_active_ms, 0.0);
  EXPECT_GT(m_after.last_h2d_span_ms, 0.0);
  EXPECT_GT(m_after.last_h2d_work_ms, 0.0);
  EXPECT_GE(m_after.last_h2d_work_ms, m_after.last_h2d_active_ms);
  EXPECT_GE(m_after.last_h2d_span_ms, m_after.last_h2d_active_ms);
}

struct TiledSingleLayerSync {
  static constexpr size_t kNumFloats = 64;  // 8x8 F32 with Tile({4, 4})
  static constexpr size_t kNumBytes = kNumFloats * sizeof(float);

  std::unique_ptr<xla::PjRtClient> client;
  std::unique_ptr<xla::PjRtBuffer> pjrt_buffer;
  raiden::RaidenBufferHandle handle;
  std::unique_ptr<WeightSynchronizerBase> ws;

  std::vector<float> ReadDeviceRaw() const {
    const size_t bytes = handle.GetOnDeviceSizeInBytes();
    std::vector<float> dev_raw(bytes / sizeof(float), -1.0f);
    ABSL_EXPECT_OK(
        handle.CopyRawDeviceToHost(dev_raw.data(), 0, bytes).Await());
    return dev_raw;
  }
};

absl::StatusOr<TiledSingleLayerSync> CreateTiledSingleLayerSync(
    std::vector<int64_t> dims = {8, 8},
    std::optional<std::vector<const uint8_t*>> external_host_ptrs =
        std::nullopt) {
  TiledSingleLayerSync out;
  ABSL_ASSIGN_OR_RETURN(out.client,
                        xla::GetXlaPjrtCpuClient(xla::CpuClientOptions()));
  ABSL_ASSIGN_OR_RETURN(
      xla::PjRtMemorySpace * memory_space,
      out.client->addressable_devices()[0]->default_memory_space());
  const xla::Shape shape =
      xla::ShapeUtil::MakeShape(xla::PrimitiveType::F32, dims);
  std::vector<float> zeros(xla::ShapeUtil::ElementsIn(shape), 0.0f);
  ABSL_ASSIGN_OR_RETURN(out.pjrt_buffer,
                        out.client->BufferFromHostBuffer(
                            zeros.data(), xla::PrimitiveType::F32, dims,
                            /*byte_strides=*/std::nullopt,
                            xla::PjRtClient::HostBufferSemantics::
                                kImmutableUntilTransferCompletes,
                            /*on_done_with_host_buffer=*/nullptr, memory_space,
                            /*device_layout=*/nullptr));
  ABSL_ASSIGN_OR_RETURN(
      out.handle, raiden::RaidenBufferHandle::Acquire(out.pjrt_buffer.get()));
  out.handle.shape = xla::ShapeUtil::MakeShapeWithDenseLayout(
      xla::PrimitiveType::F32, dims, {1, 0}, {xla::Tile({4, 4})});
  std::vector<std::vector<raiden::RaidenBufferHandle>> buffers = {{out.handle}};
  ABSL_ASSIGN_OR_RETURN(
      out.ws,
      WeightSynchronizerBase::Create(
          buffers, /*local_port=*/0, std::move(external_host_ptrs),
          /*unsafe_skip_buffer_lock=*/false, /*parallelism=*/1,
          /*listener_port=*/std::nullopt, /*bind_ip=*/std::nullopt,
          /*layer_names=*/std::vector<std::string>{}, /*auto_h2d=*/false));
  return out;
}

struct HookWindowSnapshot {
  float host_at_4_at_start = -1.0f;
  float host_at_16_at_start = -1.0f;
  float dev_at_4_at_start = -1.0f;
  float dev_at_16_at_start = -1.0f;
  size_t last_tiled_bytes_at_start = 0;
  size_t total_tiled_bytes_at_start = 0;
  absl::Status end_status = absl::InternalError("end hook not called");
  float dev_at_4_at_end = -1.0f;
  float dev_at_16_at_end = -1.0f;
  size_t last_tiled_bytes_at_end = 0;
  size_t total_tiled_bytes_at_end = 0;
};

void RegisterHookRecorder(const TiledSingleLayerSync& fixture,
                          const float* host,
                          std::vector<HookWindowSnapshot>& snapshots,
                          absl::Notification* start_hook_entered = nullptr) {
  fixture.ws->RegisterH2dStartHook([&, host, start_hook_entered]() {
    HookWindowSnapshot snap;
    snap.host_at_4_at_start = host[4];
    snap.host_at_16_at_start = host[16];
    const std::vector<float> dev = fixture.ReadDeviceRaw();
    snap.dev_at_4_at_start = dev[4];
    snap.dev_at_16_at_start = dev[16];
    const WeightSyncMetrics m = fixture.ws->GetMetrics();
    snap.last_tiled_bytes_at_start = m.last_tiled_bytes;
    snap.total_tiled_bytes_at_start = m.total_tiled_bytes;
    snapshots.push_back(std::move(snap));
    if (start_hook_entered != nullptr) {
      start_hook_entered->Notify();
    }
  });
  fixture.ws->RegisterH2dEndHook([&](const absl::Status& status) {
    ASSERT_FALSE(snapshots.empty());
    HookWindowSnapshot& snap = snapshots.back();
    snap.end_status = status;
    const std::vector<float> dev = fixture.ReadDeviceRaw();
    snap.dev_at_4_at_end = dev[4];
    snap.dev_at_16_at_end = dev[16];
    const WeightSyncMetrics m = fixture.ws->GetMetrics();
    snap.last_tiled_bytes_at_end = m.last_tiled_bytes;
    snap.total_tiled_bytes_at_end = m.total_tiled_bytes;
  });
}

void ExpectHookWindow(const HookWindowSnapshot& snap, float expected_tiled_4,
                      float expected_tiled_16, float expected_dev_start_4,
                      float expected_dev_start_16, size_t expected_last_bytes,
                      size_t expected_total_bytes) {
  EXPECT_EQ(snap.host_at_4_at_start, expected_tiled_4);
  EXPECT_EQ(snap.host_at_16_at_start, expected_tiled_16);
  EXPECT_EQ(snap.dev_at_4_at_start, expected_dev_start_4);
  EXPECT_EQ(snap.dev_at_16_at_start, expected_dev_start_16);
  EXPECT_EQ(snap.last_tiled_bytes_at_start, expected_last_bytes);
  EXPECT_EQ(snap.total_tiled_bytes_at_start, expected_total_bytes);
  ABSL_EXPECT_OK(snap.end_status);
  EXPECT_EQ(snap.dev_at_4_at_end, expected_tiled_4);
  EXPECT_EQ(snap.dev_at_16_at_end, expected_tiled_16);
  EXPECT_EQ(snap.last_tiled_bytes_at_end, expected_last_bytes);
  EXPECT_EQ(snap.total_tiled_bytes_at_end, expected_total_bytes);
}

void FillLogicalFloats(float* host, float base = 0.0f) {
  for (size_t i = 0; i < TiledSingleLayerSync::kNumFloats; ++i) {
    host[i] = base + static_cast<float>(i);
  }
}

absl::Status ArmLayer0(WeightSynchronizerBase& ws, uint64_t uuid,
                       tpu_sync::rpc::HostTilingMode mode) {
  tpu_sync::rpc::StartTransferRequest req;
  req.set_host_tiling_mode(mode);
  ws.StoreSkipTiling(uuid, req);
  return ws.RegisterExpectedLayerChunks(uuid, {{0, 1}});
}

void ExpectTwoTiledHookRounds(
    const std::vector<HookWindowSnapshot>& snapshots) {
  ASSERT_EQ(snapshots.size(), 2u);
  {
    SCOPED_TRACE("round 1");
    ExpectHookWindow(snapshots[0], /*expected_tiled_4=*/8.0f,
                     /*expected_tiled_16=*/4.0f, /*expected_dev_start_4=*/0.0f,
                     /*expected_dev_start_16=*/0.0f,
                     TiledSingleLayerSync::kNumBytes,
                     TiledSingleLayerSync::kNumBytes);
  }
  {
    SCOPED_TRACE("round 2");
    ExpectHookWindow(snapshots[1], /*expected_tiled_4=*/108.0f,
                     /*expected_tiled_16=*/104.0f,
                     /*expected_dev_start_4=*/8.0f,
                     /*expected_dev_start_16=*/4.0f,
                     TiledSingleLayerSync::kNumBytes,
                     2 * TiledSingleLayerSync::kNumBytes);
  }
}

TEST_F(WeightSynchronizerTest, HookedH2dOnArrivalTilesBeforeStartHook) {
  absl::Notification start_hook_entered;
  std::vector<HookWindowSnapshot> snapshots;
  TF_ASSERT_OK_AND_ASSIGN(TiledSingleLayerSync fixture,
                       CreateTiledSingleLayerSync());
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> host_buf,
                       fixture.ws->GetHostBuffer(0, 0));
  float* host = reinterpret_cast<float*>(host_buf.data());
  FillLogicalFloats(host);
  RegisterHookRecorder(fixture, host, snapshots, &start_hook_entered);

  constexpr uint64_t kUuid = 1001;
  ABSL_ASSERT_OK(ArmLayer0(*fixture.ws, kUuid,
                           tpu_sync::rpc::HOST_TILING_MODE_ON_ARRIVAL));

  // Start OnDataReceived before OnLayerDataReceived has run: hooks must not
  // fire until on-arrival tiling has completed.
  absl::Status on_data_status;
  std::thread recv_thread(
      [&]() { on_data_status = fixture.ws->OnDataReceived(kUuid); });
  absl::Cleanup join_recv = [&]() {
    if (recv_thread.joinable()) {
      fixture.ws->DrainPendingH2d();
      recv_thread.join();
    }
  };
  EXPECT_FALSE(start_hook_entered.WaitForNotificationWithTimeout(
      absl::Milliseconds(100)));

  ABSL_ASSERT_OK(fixture.ws->OnLayerDataReceived(/*layer_idx=*/0, kUuid));
  recv_thread.join();
  std::move(join_recv).Cancel();

  ABSL_ASSERT_OK(on_data_status);
  ABSL_ASSERT_OK(fixture.ws->WaitForTransferCompletion(kUuid));
  ASSERT_EQ(snapshots.size(), 1u);
  ExpectHookWindow(snapshots[0], /*expected_tiled_4=*/8.0f,
                   /*expected_tiled_16=*/4.0f, /*expected_dev_start_4=*/0.0f,
                   /*expected_dev_start_16=*/0.0f,
                   TiledSingleLayerSync::kNumBytes,
                   TiledSingleLayerSync::kNumBytes);
}

TEST_F(WeightSynchronizerTest, HookedH2dDeferredTilesBeforeStartHook) {
  std::vector<HookWindowSnapshot> snapshots;
  TF_ASSERT_OK_AND_ASSIGN(TiledSingleLayerSync fixture,
                       CreateTiledSingleLayerSync());
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> host_buf,
                       fixture.ws->GetHostBuffer(0, 0));
  float* host = reinterpret_cast<float*>(host_buf.data());
  FillLogicalFloats(host);
  RegisterHookRecorder(fixture, host, snapshots);

  constexpr uint64_t kUuid = 1002;
  ABSL_ASSERT_OK(
      ArmLayer0(*fixture.ws, kUuid, tpu_sync::rpc::HOST_TILING_MODE_DEFERRED));
  ABSL_ASSERT_OK(fixture.ws->OnLayerDataReceived(/*layer_idx=*/0, kUuid));
  ABSL_ASSERT_OK(fixture.ws->OnDataReceived(kUuid));
  ABSL_ASSERT_OK(fixture.ws->WaitForTransferCompletion(kUuid));

  ASSERT_EQ(snapshots.size(), 1u);
  ExpectHookWindow(snapshots[0], /*expected_tiled_4=*/8.0f,
                   /*expected_tiled_16=*/4.0f, /*expected_dev_start_4=*/0.0f,
                   /*expected_dev_start_16=*/0.0f,
                   TiledSingleLayerSync::kNumBytes,
                   TiledSingleLayerSync::kNumBytes);
}

TEST_F(WeightSynchronizerTest, HookedH2dPreTiledCopiesVerbatimWithoutRetiling) {
  std::vector<HookWindowSnapshot> snapshots;
  TF_ASSERT_OK_AND_ASSIGN(TiledSingleLayerSync fixture,
                       CreateTiledSingleLayerSync());
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> host_buf,
                       fixture.ws->GetHostBuffer(0, 0));
  std::vector<float> logical(TiledSingleLayerSync::kNumFloats);
  FillLogicalFloats(logical.data());
  ABSL_ASSERT_OK(tpu_raiden::weight_sync::TileBuffer(
      reinterpret_cast<const uint8_t*>(logical.data()), host_buf.data(),
      fixture.handle.shape, fixture.handle.shape.layout()));
  float* host = reinterpret_cast<float*>(host_buf.data());
  RegisterHookRecorder(fixture, host, snapshots);

  constexpr uint64_t kUuid = 1003;
  ABSL_ASSERT_OK(
      ArmLayer0(*fixture.ws, kUuid, tpu_sync::rpc::HOST_TILING_MODE_PRE_TILED));
  ABSL_ASSERT_OK(fixture.ws->OnLayerDataReceived(/*layer_idx=*/0, kUuid));
  ABSL_ASSERT_OK(fixture.ws->OnDataReceived(kUuid));
  ABSL_ASSERT_OK(fixture.ws->WaitForTransferCompletion(kUuid));

  ASSERT_EQ(snapshots.size(), 1u);
  ExpectHookWindow(snapshots[0], /*expected_tiled_4=*/8.0f,
                   /*expected_tiled_16=*/4.0f, /*expected_dev_start_4=*/0.0f,
                   /*expected_dev_start_16=*/0.0f,
                   /*expected_last_bytes=*/0u, /*expected_total_bytes=*/0u);
  EXPECT_EQ(fixture.ReadDeviceRaw(),
            std::vector<float>(host, host + TiledSingleLayerSync::kNumFloats));
}

TEST_F(WeightSynchronizerTest,
       HookedH2dOnBlockShardsReceivedRetilesConsecutiveRoundsBeforeStartHook) {
  std::vector<HookWindowSnapshot> snapshots;
  TF_ASSERT_OK_AND_ASSIGN(TiledSingleLayerSync fixture,
                       CreateTiledSingleLayerSync());
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> host_buf,
                       fixture.ws->GetHostBuffer(0, 0));
  float* host = reinterpret_cast<float*>(host_buf.data());
  RegisterHookRecorder(fixture, host, snapshots);

  FillLogicalFloats(host, /*base=*/0.0f);
  ABSL_ASSERT_OK(fixture.ws->OnBlockShardsReceived(
      /*block_ids=*/{0}, /*shard_ids=*/{0}, /*uuid=*/2001));

  FillLogicalFloats(host, /*base=*/100.0f);
  ABSL_ASSERT_OK(fixture.ws->OnBlockShardsReceived(
      /*block_ids=*/{0}, /*shard_ids=*/{0}, /*uuid=*/2002));

  ExpectTwoTiledHookRounds(snapshots);
}

TEST_F(WeightSynchronizerTest,
       HookedH2dRegisterExpectedChunksOnlyRetilesConsecutiveRounds) {
  std::vector<HookWindowSnapshot> snapshots;
  TF_ASSERT_OK_AND_ASSIGN(TiledSingleLayerSync fixture,
                       CreateTiledSingleLayerSync());
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> host_buf,
                       fixture.ws->GetHostBuffer(0, 0));
  float* host = reinterpret_cast<float*>(host_buf.data());
  RegisterHookRecorder(fixture, host, snapshots);

  FillLogicalFloats(host, /*base=*/0.0f);
  ABSL_ASSERT_OK(fixture.ws->RegisterExpectedChunks(/*uuid=*/2101, 1));
  ABSL_ASSERT_OK(fixture.ws->OnDataReceived(/*uuid=*/2101));
  ABSL_ASSERT_OK(fixture.ws->WaitForTransferCompletion(/*uuid=*/2101));

  FillLogicalFloats(host, /*base=*/100.0f);
  ABSL_ASSERT_OK(fixture.ws->RegisterExpectedChunks(/*uuid=*/2102, 1));
  ABSL_ASSERT_OK(fixture.ws->OnDataReceived(/*uuid=*/2102));
  ABSL_ASSERT_OK(fixture.ws->WaitForTransferCompletion(/*uuid=*/2102));

  ExpectTwoTiledHookRounds(snapshots);
}

TEST_F(WeightSynchronizerTest,
       HookedH2dFailureBeforeDeviceCopyDoesNotInvokeHooks) {
  int start_hook_calls = 0;
  int end_hook_calls = 0;
  TF_ASSERT_OK_AND_ASSIGN(TiledSingleLayerSync fixture,
                       CreateTiledSingleLayerSync());
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> host_buf,
                       fixture.ws->GetHostBuffer(0, 0));
  float* host = reinterpret_cast<float*>(host_buf.data());
  fixture.ws->RegisterH2dStartHook([&]() { ++start_hook_calls; });
  fixture.ws->RegisterH2dEndHook(
      [&](const absl::Status&) { ++end_hook_calls; });

  // (a1) DEFERRED mode with weights unbound before OnDataReceived: pre-hook
  // check fails with FailedPrecondition without invoking either hook.
  FillLogicalFloats(host);
  fixture.ws->UnbindWeights();
  ABSL_ASSERT_OK(ArmLayer0(*fixture.ws, /*uuid=*/3001,
                           tpu_sync::rpc::HOST_TILING_MODE_DEFERRED));
  ABSL_ASSERT_OK(fixture.ws->OnLayerDataReceived(/*layer_idx=*/0, 3001));
  EXPECT_THAT(fixture.ws->OnDataReceived(3001),
              StatusIs(StatusCode::kFailedPrecondition, HasSubstr("unbound")));
  EXPECT_EQ(start_hook_calls, 0);
  EXPECT_EQ(end_hook_calls, 0);
  EXPECT_FALSE(Peer::IsTransferCompleted(*fixture.ws, 3001));
  EXPECT_FALSE(Peer::HasPendingH2dState(*fixture.ws, 3001));

  // (a2) ON_ARRIVAL mode where tiling succeeded while bound, then weights were
  // unbound before OnDataReceived: pre-hook check fails without invoking hooks.
  ABSL_ASSERT_OK(fixture.ws->BindWeights({{fixture.handle}}));
  FillLogicalFloats(host);
  ABSL_ASSERT_OK(ArmLayer0(*fixture.ws, /*uuid=*/3002,
                           tpu_sync::rpc::HOST_TILING_MODE_ON_ARRIVAL));
  ABSL_ASSERT_OK(fixture.ws->OnLayerDataReceived(/*layer_idx=*/0, 3002));
  ABSL_ASSERT_OK(Peer::WaitForTileReady(*fixture.ws, /*layer_idx=*/0));
  fixture.ws->UnbindWeights();
  EXPECT_THAT(fixture.ws->OnDataReceived(3002),
              StatusIs(StatusCode::kFailedPrecondition, HasSubstr("unbound")));
  EXPECT_EQ(start_hook_calls, 0);
  EXPECT_EQ(end_hook_calls, 0);
  EXPECT_FALSE(Peer::IsTransferCompleted(*fixture.ws, 3002));
  EXPECT_FALSE(Peer::HasPendingH2dState(*fixture.ws, 3002));

  // (b) ON_ARRIVAL TileLayer failure (weights unbound while armed before
  // OnLayerDataReceived runs): OnDataReceived surfaces TileLayer's error before
  // HookedH2d is ever entered.
  ABSL_ASSERT_OK(fixture.ws->BindWeights({{fixture.handle}}));
  FillLogicalFloats(host);
  ABSL_ASSERT_OK(ArmLayer0(*fixture.ws, /*uuid=*/3003,
                           tpu_sync::rpc::HOST_TILING_MODE_ON_ARRIVAL));
  fixture.ws->UnbindWeights();
  ABSL_ASSERT_OK(fixture.ws->OnLayerDataReceived(/*layer_idx=*/0, 3003));
  EXPECT_THAT(
      fixture.ws->OnDataReceived(3003),
      StatusIs(StatusCode::kFailedPrecondition, HasSubstr("TileLayer")));
  EXPECT_EQ(start_hook_calls, 0);
  EXPECT_EQ(end_hook_calls, 0);
  EXPECT_FALSE(Peer::IsTransferCompleted(*fixture.ws, 3003));
  EXPECT_FALSE(Peer::HasPendingH2dState(*fixture.ws, 3003));

  // Positive check: once weights are rebound, the next transfer succeeds,
  // invokes both hooks, updates device weights, and records completion.
  ABSL_ASSERT_OK(fixture.ws->BindWeights({{fixture.handle}}));
  FillLogicalFloats(host);
  ABSL_ASSERT_OK(ArmLayer0(*fixture.ws, /*uuid=*/3004,
                           tpu_sync::rpc::HOST_TILING_MODE_ON_ARRIVAL));
  ABSL_ASSERT_OK(fixture.ws->OnLayerDataReceived(/*layer_idx=*/0, 3004));
  ABSL_ASSERT_OK(fixture.ws->OnDataReceived(3004));
  EXPECT_EQ(start_hook_calls, 1);
  EXPECT_EQ(end_hook_calls, 1);
  EXPECT_TRUE(Peer::IsTransferCompleted(*fixture.ws, 3004));
  ABSL_EXPECT_OK(fixture.ws->WaitForTransferCompletion(3004));
  const std::vector<float> dev = fixture.ReadDeviceRaw();
  EXPECT_EQ(dev[4], 8.0f);
  EXPECT_EQ(dev[16], 4.0f);
}

TEST_F(WeightSynchronizerTest,
       HookedH2dDeviceBufferResolverFailureDoesNotInvokeHooks) {
  int start_hook_calls = 0;
  int end_hook_calls = 0;
  bool fail_resolver = true;
  TF_ASSERT_OK_AND_ASSIGN(TiledSingleLayerSync fixture,
                       CreateTiledSingleLayerSync());
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> host_buf,
                       fixture.ws->GetHostBuffer(0, 0));
  float* host = reinterpret_cast<float*>(host_buf.data());
  fixture.ws->RegisterH2dStartHook([&]() { ++start_hook_calls; });
  fixture.ws->RegisterH2dEndHook(
      [&](const absl::Status&) { ++end_hook_calls; });
  fixture.ws->SetDeviceBufferResolver(
      [&]() -> absl::StatusOr<
                std::vector<std::vector<raiden::RaidenBufferHandle>>> {
        if (fail_resolver) {
          return absl::UnavailableError("simulated resolver failure");
        }
        return std::vector<std::vector<raiden::RaidenBufferHandle>>{
            {fixture.handle}};
      });

  auto run_deferred = [&](uint64_t uuid) -> absl::Status {
    FillLogicalFloats(host);
    ABSL_RETURN_IF_ERROR(
        ArmLayer0(*fixture.ws, uuid, tpu_sync::rpc::HOST_TILING_MODE_DEFERRED));
    ABSL_RETURN_IF_ERROR(
        fixture.ws->OnLayerDataReceived(/*layer_idx=*/0, uuid));
    return fixture.ws->OnDataReceived(uuid);
  };

  EXPECT_THAT(run_deferred(/*uuid=*/3101),
              StatusIs(StatusCode::kUnavailable,
                       HasSubstr("simulated resolver failure")));
  EXPECT_EQ(start_hook_calls, 0);
  EXPECT_EQ(end_hook_calls, 0);
  EXPECT_FALSE(Peer::IsTransferCompleted(*fixture.ws, 3101));
  EXPECT_FALSE(Peer::HasPendingH2dState(*fixture.ws, 3101));
  EXPECT_EQ(fixture.ReadDeviceRaw()[4], 0.0f);

  fail_resolver = false;
  ABSL_ASSERT_OK(run_deferred(/*uuid=*/3102));
  EXPECT_EQ(start_hook_calls, 1);
  EXPECT_EQ(end_hook_calls, 1);
  EXPECT_TRUE(Peer::IsTransferCompleted(*fixture.ws, 3102));
  const std::vector<float> dev = fixture.ReadDeviceRaw();
  EXPECT_EQ(dev[4], 8.0f);
  EXPECT_EQ(dev[16], 4.0f);
}

TEST_F(WeightSynchronizerTest, TileLayerRejectsTiledSizeExceedingHostBuffer) {
  int start_hook_calls = 0;
  int end_hook_calls = 0;
  // Logical 5x5 F32 = 100 bytes; Tile({4, 4}) pads to 8x8 F32 = 256 bytes,
  // exceeding the 100-byte host staging buffer (scratchpad flag is 0).
  TF_ASSERT_OK_AND_ASSIGN(TiledSingleLayerSync fixture,
                       CreateTiledSingleLayerSync({5, 5}));
  fixture.ws->RegisterH2dStartHook([&]() { ++start_hook_calls; });
  fixture.ws->RegisterH2dEndHook(
      [&](const absl::Status&) { ++end_hook_calls; });

  constexpr uint64_t kUuid = 4001;
  ABSL_ASSERT_OK(
      ArmLayer0(*fixture.ws, kUuid, tpu_sync::rpc::HOST_TILING_MODE_DEFERRED));
  ABSL_ASSERT_OK(fixture.ws->OnLayerDataReceived(/*layer_idx=*/0, kUuid));
  EXPECT_THAT(fixture.ws->OnDataReceived(kUuid),
              StatusIs(StatusCode::kInternal,
                       AllOf(HasSubstr("layer 0"), HasSubstr("shard 0"),
                             HasSubstr("256"), HasSubstr("100"))));
  EXPECT_EQ(start_hook_calls, 0);
  EXPECT_EQ(end_hook_calls, 0);
  EXPECT_FALSE(Peer::IsTransferCompleted(*fixture.ws, kUuid));
  EXPECT_EQ(fixture.ws->GetMetrics().total_tiled_bytes, 0u);

  EXPECT_THAT(fixture.ws->TileLayer(/*layer_idx=*/0),
              StatusIs(StatusCode::kInternal,
                       AllOf(HasSubstr("layer 0"), HasSubstr("shard 0"),
                             HasSubstr("256"), HasSubstr("100"))));
  EXPECT_EQ(fixture.ws->GetMetrics().total_tiled_bytes, 0u);
}

TEST_F(WeightSynchronizerTest, TileLayerAndH2dRejectNullHostBuffer) {
  int start_hook_calls = 0;
  int end_hook_calls = 0;
  TF_ASSERT_OK_AND_ASSIGN(
      TiledSingleLayerSync fixture,
      CreateTiledSingleLayerSync({8, 8}, std::vector<const uint8_t*>{nullptr}));
  fixture.ws->RegisterH2dStartHook([&]() { ++start_hook_calls; });
  fixture.ws->RegisterH2dEndHook(
      [&](const absl::Status&) { ++end_hook_calls; });

  constexpr uint64_t kUuid = 4002;
  ABSL_ASSERT_OK(
      ArmLayer0(*fixture.ws, kUuid, tpu_sync::rpc::HOST_TILING_MODE_DEFERRED));
  ABSL_ASSERT_OK(fixture.ws->OnLayerDataReceived(/*layer_idx=*/0, kUuid));
  EXPECT_THAT(fixture.ws->OnDataReceived(kUuid),
              StatusIs(StatusCode::kInternal,
                       AllOf(HasSubstr("layer 0"), HasSubstr("shard 0"),
                             HasSubstr("null"))));
  EXPECT_EQ(start_hook_calls, 0);
  EXPECT_EQ(end_hook_calls, 0);
  EXPECT_FALSE(Peer::IsTransferCompleted(*fixture.ws, kUuid));
  EXPECT_EQ(fixture.ws->GetMetrics().total_tiled_bytes, 0u);

  EXPECT_THAT(fixture.ws->TileLayer(/*layer_idx=*/0),
              StatusIs(StatusCode::kInternal,
                       AllOf(HasSubstr("layer 0"), HasSubstr("shard 0"),
                             HasSubstr("null"))));
  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture h2d_fut, fixture.ws->H2d());
  EXPECT_THAT(h2d_fut.Await(),
              StatusIs(StatusCode::kInternal,
                       AllOf(HasSubstr("layer 0"), HasSubstr("shard 0"),
                             HasSubstr("null"))));
  EXPECT_EQ(fixture.ws->GetMetrics().total_tiled_bytes, 0u);
}

TEST_F(WeightSynchronizerTest, DisableHostDmaMapEnvSkipsHostAllocatorCreation) {
  constexpr size_t kSliceBytes = 1024;
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> client,
                          xla::GetXlaPjrtCpuClient(xla::CpuClientOptions()));
  TF_ASSERT_OK_AND_ASSIGN(
      xla::PjRtMemorySpace * memory_space,
      client->addressable_devices()[0]->default_memory_space());

  std::vector<uint8_t> data(kSliceBytes, 0x22);
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> pjrt_buffer,
      client->BufferFromHostBuffer(
          data.data(), xla::U8, {static_cast<int64_t>(kSliceBytes)},
          /*byte_strides=*/std::nullopt,
          xla::PjRtClient::HostBufferSemantics::kImmutableUntilTransferCompletes,
          /*on_done_with_host_buffer=*/nullptr, memory_space,
          /*device_layout=*/nullptr));
  TF_ASSERT_OK_AND_ASSIGN(raiden::RaidenBufferHandle handle,
                          raiden::RaidenBufferHandle::Acquire(pjrt_buffer.get()));
  std::vector<std::vector<raiden::RaidenBufferHandle>> layer_buffers = {{handle}};

  struct ScopedEnv {
    const char* name;
    std::optional<std::string> prev;
    ScopedEnv(const char* env_name, const char* value) : name(env_name) {
      if (const char* cur = std::getenv(name); cur != nullptr) prev = cur;
      if (value != nullptr) {
        setenv(name, value, /*overwrite=*/1);
      } else {
        unsetenv(name);
      }
    }
    ~ScopedEnv() {
      if (prev.has_value()) {
        setenv(name, prev->c_str(), /*overwrite=*/1);
      } else {
        unsetenv(name);
      }
    }
  };

  {
    ScopedEnv env_guard("TPU_RAIDEN_DISABLE_HOST_DMA_MAP", nullptr);
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<WeightSynchronizerBase> ws,
        WeightSynchronizerBase::Create(layer_buffers, /*local_port=*/0));
    EXPECT_TRUE(Peer::HasHostAllocator(*ws));
  }

  {
    ScopedEnv env_guard("TPU_RAIDEN_DISABLE_HOST_DMA_MAP", "1");
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<WeightSynchronizerBase> ws,
        WeightSynchronizerBase::Create(layer_buffers, /*local_port=*/0));
    EXPECT_FALSE(Peer::HasHostAllocator(*ws));

    ws->UnbindWeights();
    ABSL_ASSERT_OK(ws->BindWeights(layer_buffers));
    EXPECT_FALSE(Peer::HasHostAllocator(*ws));

    TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture h2d_future, ws->H2d());
    ABSL_ASSERT_OK(h2d_future.Await());
  }
}
}  // namespace
}  // namespace weight_sync
}  // namespace tpu_raiden

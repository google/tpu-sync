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

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/flags/declare.h"
#include "absl/flags/flag.h"
#include "absl/flags/reflection.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xla/literal.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/plugin/xla_cpu/cpu_client_options.h"
#include "xla/pjrt/plugin/xla_cpu/xla_cpu_pjrt_client.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/xla_data.pb.h"
#include "tpu_sync/core/raw_transfer_core.h"
#include "tpu_sync/frameworks/jax/weight_synchronizer.h"
#include "tpu_sync/weight_sync/weight_synchronizer_base.h"

ABSL_DECLARE_FLAG(size_t, raiden_weight_sync_host_buffer_scratchpad_size);

namespace tpu_raiden {
namespace jax {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::Each;
using ::testing::HasSubstr;
using ::testing::SizeIs;

TEST(WeightSynchronizerTest,
     GetHostBufferWithLocalIndexReportsMissingBufferAndBadIndices) {
  absl::FlagSaver flag_saver;
  // With no scratchpad, a zero-byte layer gets no host buffer (null pointer).
  absl::SetFlag(&FLAGS_raiden_weight_sync_host_buffer_scratchpad_size, 0);
  constexpr size_t kNumLayers = 2;
  constexpr size_t kSliceByteSize = 1024;
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizer> ws,
      WeightSynchronizer::test_only_create_cpu_instance(
          kNumLayers, /*num_shards=*/1,
          std::vector<size_t>{kSliceByteSize, /*no host buffer=*/0}));

  EXPECT_THAT(ws->GetHostBufferWithLocalIndex(/*layer_idx=*/0,
                                              /*local_shard_idx=*/0)
                  .Await(),
              IsOkAndHolds(SizeIs(kSliceByteSize)));
  EXPECT_THAT(ws->GetHostBufferWithLocalIndex(/*layer_idx=*/1,
                                              /*local_shard_idx=*/0)
                  .Await(),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(ws->GetHostBufferWithLocalIndex(/*layer_idx=*/kNumLayers,
                                              /*local_shard_idx=*/0)
                  .Await(),
              StatusIs(absl::StatusCode::kOutOfRange));
  EXPECT_THAT(ws->GetHostBufferWithLocalIndex(/*layer_idx=*/0,
                                              /*local_shard_idx=*/1)
                  .Await(),
              StatusIs(absl::StatusCode::kOutOfRange));
}

TEST(WeightSynchronizerTest,
     DeltaRebindChecksWeightLayerCountAndPreservesPatchLayers) {
  xla::CpuClientOptions options;
  options.cpu_device_count = 1;
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> client,
                       xla::GetXlaPjrtCpuClient(options));
  TF_ASSERT_OK_AND_ASSIGN(
      xla::PjRtMemorySpace * memory_space,
      client->addressable_devices()[0]->default_memory_space());

  struct LayerBufferSet {
    std::vector<std::unique_ptr<xla::PjRtBuffer>> owners;
    std::vector<std::vector<raiden::RaidenBufferHandle>> handles;
  };
  auto make_buffers = [&](int8_t weight_val,
                          float dense_val) -> absl::StatusOr<LayerBufferSet> {
    std::vector<int8_t> w_data(4 * 8, weight_val);
    std::vector<float> d_data(4 * 4, dense_val);
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<xla::PjRtBuffer> w_buf,
        client->BufferFromHostBuffer(
            w_data.data(), xla::PrimitiveType::S8, {4, 8},
            /*byte_strides=*/std::nullopt,
            xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
            /*on_done_with_host_buffer=*/nullptr, memory_space,
            /*device_layout=*/nullptr));
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<xla::PjRtBuffer> d_buf,
        client->BufferFromHostBuffer(
            d_data.data(), xla::PrimitiveType::F32, {4, 4},
            /*byte_strides=*/std::nullopt,
            xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
            /*on_done_with_host_buffer=*/nullptr, memory_space,
            /*device_layout=*/nullptr));
    ABSL_ASSIGN_OR_RETURN(raiden::RaidenBufferHandle w_handle,
                          raiden::RaidenBufferHandle::Acquire(w_buf.get()));
    ABSL_ASSIGN_OR_RETURN(raiden::RaidenBufferHandle d_handle,
                          raiden::RaidenBufferHandle::Acquire(d_buf.get()));
    w_handle.shape =
        xla::ShapeUtil::MakeShapeWithDescendingLayout(xla::S8, {4, 8});
    d_handle.shape =
        xla::ShapeUtil::MakeShapeWithDescendingLayout(xla::F32, {4, 4});
    LayerBufferSet result;
    result.owners.push_back(std::move(w_buf));
    result.owners.push_back(std::move(d_buf));
    result.handles = {{std::move(w_handle)}, {std::move(d_handle)}};
    return result;
  };

  TF_ASSERT_OK_AND_ASSIGN(LayerBufferSet initial,
                       make_buffers(/*weight_val=*/1, /*dense_val=*/2.0f));
  weight_sync::DeltaSyncOptions delta;
  delta.layers.push_back({
      .weight_layer_idx = 0,
      .patch_capacity = 16,
      .global_dimensions = {4, 8},
      .sender_shards_per_dimension = {2, 2},
      .shard_boxes = {{.start = {0, 0}, .size = {4, 8}}},
  });
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizer> ws,
      WeightSynchronizer::CreateFromLayerBuffers(
          initial.handles, delta, /*local_port=*/0, /*parallelism=*/1,
          /*unsafe_skip_buffer_lock=*/true));

  EXPECT_EQ(ws->num_weight_layers(), 2);
  EXPECT_EQ(ws->num_layers(), 3);
  EXPECT_EQ(ws->StagingGeneration(/*layer_idx=*/0), 0);
  ASSERT_THAT(ws->delta_patch_layers(), SizeIs(1));
  EXPECT_EQ(ws->delta_patch_layers()[0].patch_layer_idx, 2);
  EXPECT_EQ(ws->delta_patch_layers()[0].weight_layer_idx, 0);

  // Stage non-zero values into host buffers to verify H2d after rebind.
  TF_ASSERT_OK_AND_ASSIGN(
      absl::Span<uint8_t> w_host,
      ws->GetHostBufferWithLocalIndex(/*layer_idx=*/0, /*local_shard_idx=*/0)
          .Await());
  TF_ASSERT_OK_AND_ASSIGN(
      absl::Span<uint8_t> d_host,
      ws->GetHostBufferWithLocalIndex(/*layer_idx=*/1, /*local_shard_idx=*/0)
          .Await());
  std::memset(w_host.data(), 9, 4 * 8);
  const float staged_dense = 7.5f;
  for (size_t i = 0; i < 4 * 4; ++i) {
    std::memcpy(d_host.data() + i * sizeof(float), &staged_dense,
                sizeof(float));
  }

  TF_ASSERT_OK_AND_ASSIGN(LayerBufferSet rebound,
                       make_buffers(/*weight_val=*/0, /*dense_val=*/0.0f));

  // Passing empty buffers, num_layers() (3, including host-only patch layer),
  // or a shard-count mismatch on a non-zero layer must be rejected.
  EXPECT_THAT(ws->BindLayerBuffers({}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  std::vector<std::vector<raiden::RaidenBufferHandle>> too_many =
      rebound.handles;
  too_many.push_back(rebound.handles[0]);
  EXPECT_THAT(ws->BindLayerBuffers(too_many),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("expected 2, got 3")));
  std::vector<std::vector<raiden::RaidenBufferHandle>> ragged = rebound.handles;
  ragged[1].clear();
  EXPECT_THAT(ws->BindLayerBuffers(ragged),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("layer 1: expected 1, got 0")));

  // Rebinding with num_weight_layers() (2) succeeds and preserves patch layers.
  ABSL_EXPECT_OK(ws->BindLayerBuffers(rebound.handles));
  ASSERT_THAT(ws->delta_patch_layers(), SizeIs(1));
  EXPECT_EQ(ws->delta_patch_layers()[0].patch_layer_idx, 2);
  EXPECT_EQ(ws->num_weight_layers(), 2);
  EXPECT_EQ(ws->num_layers(), 3);

  // H2d copies staged weights into the newly rebound buffers.
  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture h2d_future, ws->H2d(/*uuid=*/42));
  ABSL_EXPECT_OK(h2d_future.Await());

  // Release synchronizer holds before destroying or reading PjRtBuffers on CPU.
  ws.reset();

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> w_lit,
                       rebound.owners[0]->ToLiteralSync());
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> d_lit,
                       rebound.owners[1]->ToLiteralSync());
  EXPECT_THAT(w_lit->data<int8_t>(), Each(int8_t{9}));
  EXPECT_THAT(d_lit->data<float>(), Each(7.5f));
}

TEST(WeightSynchronizerTest, UnbindWeightsFailsTransfersUntilRebound) {
  xla::CpuClientOptions options;
  options.cpu_device_count = 1;
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> client,
                       xla::GetXlaPjrtCpuClient(options));
  TF_ASSERT_OK_AND_ASSIGN(
      xla::PjRtMemorySpace * memory_space,
      client->addressable_devices()[0]->default_memory_space());

  struct SingleLayer {
    std::unique_ptr<xla::PjRtBuffer> owner;
    std::vector<std::vector<raiden::RaidenBufferHandle>> handles;
  };
  auto make_layer = [&](float fill_val) -> absl::StatusOr<SingleLayer> {
    std::vector<float> data(4 * 4, fill_val);
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<xla::PjRtBuffer> buf,
        client->BufferFromHostBuffer(
            data.data(), xla::PrimitiveType::F32, {4, 4},
            /*byte_strides=*/std::nullopt,
            xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
            /*on_done_with_host_buffer=*/nullptr, memory_space,
            /*device_layout=*/nullptr));
    ABSL_ASSIGN_OR_RETURN(raiden::RaidenBufferHandle handle,
                          raiden::RaidenBufferHandle::Acquire(buf.get()));
    handle.shape =
        xla::ShapeUtil::MakeShapeWithDescendingLayout(xla::F32, {4, 4});
    SingleLayer result;
    result.owner = std::move(buf);
    result.handles = {{std::move(handle)}};
    return result;
  };

  TF_ASSERT_OK_AND_ASSIGN(SingleLayer initial, make_layer(3.0f));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizer> ws,
      WeightSynchronizer::CreateFromLayerBuffers(
          initial.handles, /*delta=*/{}, /*local_port=*/0, /*parallelism=*/1,
          /*unsafe_skip_buffer_lock=*/true));

  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture d2h_future, ws->D2h(/*uuid=*/1));
  ABSL_ASSERT_OK(d2h_future.Await());

  // Unbinding twice is idempotent, preserves host staging, and blocks device
  // transfers until weights are rebound.
  ws->UnbindWeights();
  ws->UnbindWeights();

  TF_ASSERT_OK_AND_ASSIGN(
      absl::Span<uint8_t> host_buf,
      ws->GetHostBufferWithLocalIndex(/*layer_idx=*/0, /*local_shard_idx=*/0)
          .Await());
  float staged_val = 0.0f;
  std::memcpy(&staged_val, host_buf.data(), sizeof(float));
  EXPECT_EQ(staged_val, 3.0f);

  EXPECT_THAT(ws->D2h(/*uuid=*/2),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(ws->H2d(/*uuid=*/2),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  // Rebinding re-arms device transfers on the new buffers without modifying the
  // previously bound buffers.
  TF_ASSERT_OK_AND_ASSIGN(SingleLayer rebound, make_layer(0.0f));
  ABSL_ASSERT_OK(ws->BindLayerBuffers(rebound.handles));
  TF_ASSERT_OK_AND_ASSIGN(raiden::PjRtCopyFuture h2d_future, ws->H2d(/*uuid=*/3));
  ABSL_ASSERT_OK(h2d_future.Await());

  ws->UnbindWeights();
  ws.reset();

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> rebound_lit,
                       rebound.owner->ToLiteralSync());
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> initial_lit,
                       initial.owner->ToLiteralSync());
  EXPECT_THAT(rebound_lit->data<float>(), Each(3.0f));
  EXPECT_THAT(initial_lit->data<float>(), Each(3.0f));
}

}  // namespace
}  // namespace jax
}  // namespace tpu_raiden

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

#include "tpu_sync/weight_sync/pjrt_host_staging_store.h"

#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "xla/layout.h"
#include "xla/literal.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/plugin/xla_cpu/cpu_client_options.h"
#include "xla/pjrt/plugin/xla_cpu/xla_cpu_pjrt_client.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/statusor.h"  // IWYU pragma: keep
#include "xla/xla_data.pb.h"
#include "tpu_sync/common/control_pipe/control_pipe_client.h"
#include "tpu_sync/common/control_pipe/control_pipe_types.h"
#include "tpu_sync/core/raw_transfer_core.h"
#include "tpu_sync/proto/transfer_plan.pb.h"
#include "tpu_sync/proto/weight_transfer_service.pb.h"
#include "tpu_sync/weight_sync/tiling_utils.h"
#include "tpu_sync/weight_sync/weight_transfer_engine.h"
#include "tpu_sync/weight_sync/weight_transfer_rpc_traits.h"

namespace tpu_raiden::weight_sync {
namespace {

using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

absl::StatusOr<std::unique_ptr<xla::PjRtClient>> CreateCpuClient(
    int cpu_device_count) {
  xla::CpuClientOptions options;
  options.cpu_device_count = cpu_device_count;
  return xla::GetXlaPjrtCpuClient(options);
}

absl::StatusOr<std::unique_ptr<xla::PjRtBuffer>> MakeFloatBuffer(
    xla::PjRtClient& client, xla::PjRtDevice* device,
    absl::Span<const int64_t> dims, absl::Span<const float> values) {
  xla::Shape shape = xla::ShapeUtil::MakeShape(xla::F32, dims);
  xla::Literal literal(shape);
  if (!values.empty()) {
    std::memcpy(literal.untyped_data(), values.data(),
                values.size() * sizeof(float));
  }
  ABSL_ASSIGN_OR_RETURN(xla::PjRtMemorySpace * memory_space,
                        device->default_memory_space());
  return client.BufferFromHostLiteral(literal, memory_space);
}

absl::StatusOr<std::vector<float>> ReadFloatBuffer(xla::PjRtBuffer& buf) {
  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<xla::Literal> literal,
                        buf.ToLiteral().Await());
  const absl::Span<const float> span = literal->data<float>();
  return std::vector<float>(span.begin(), span.end());
}

TEST(PjRtHostStagingStoreTest,
     EndToEndStageAndInstallFromRawPjRtBuffersWithoutCallbacks) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> client,
                       CreateCpuClient(/*cpu_device_count=*/2));
  absl::Span<xla::PjRtDevice* const> devices = client->addressable_devices();
  ASSERT_EQ(devices.size(), 2u);

  // Two tensors, each with 2 local shards (2x4 float32 and 4x4 float32).
  std::vector<float> t0_s0(8), t0_s1(8), t1_s0(16), t1_s1(16);
  std::iota(t0_s0.begin(), t0_s0.end(), 10.0f);
  std::iota(t0_s1.begin(), t0_s1.end(), 20.0f);
  std::iota(t1_s0.begin(), t1_s0.end(), 100.0f);
  std::iota(t1_s1.begin(), t1_s1.end(), 200.0f);

  std::vector<std::unique_ptr<xla::PjRtBuffer>> src_owned;
  TF_ASSERT_OK_AND_ASSIGN(src_owned.emplace_back(),
                       MakeFloatBuffer(*client, devices[0], {2, 4}, t0_s0));
  TF_ASSERT_OK_AND_ASSIGN(src_owned.emplace_back(),
                       MakeFloatBuffer(*client, devices[1], {2, 4}, t0_s1));
  TF_ASSERT_OK_AND_ASSIGN(src_owned.emplace_back(),
                       MakeFloatBuffer(*client, devices[0], {4, 4}, t1_s0));
  TF_ASSERT_OK_AND_ASSIGN(src_owned.emplace_back(),
                       MakeFloatBuffer(*client, devices[1], {4, 4}, t1_s1));

  std::vector<float> zeros8(8, 0.0f), zeros16(16, 0.0f);
  std::vector<std::unique_ptr<xla::PjRtBuffer>> dst_owned;
  TF_ASSERT_OK_AND_ASSIGN(dst_owned.emplace_back(),
                       MakeFloatBuffer(*client, devices[0], {2, 4}, zeros8));
  TF_ASSERT_OK_AND_ASSIGN(dst_owned.emplace_back(),
                       MakeFloatBuffer(*client, devices[1], {2, 4}, zeros8));
  TF_ASSERT_OK_AND_ASSIGN(dst_owned.emplace_back(),
                       MakeFloatBuffer(*client, devices[0], {4, 4}, zeros16));
  TF_ASSERT_OK_AND_ASSIGN(dst_owned.emplace_back(),
                       MakeFloatBuffer(*client, devices[1], {4, 4}, zeros16));

  std::vector<std::vector<xla::PjRtBuffer*>> src_ptrs = {
      {src_owned[0].get(), src_owned[1].get()},
      {src_owned[2].get(), src_owned[3].get()},
  };
  std::vector<std::vector<xla::PjRtBuffer*>> dst_ptrs = {
      {dst_owned[0].get(), dst_owned[1].get()},
      {dst_owned[2].get(), dst_owned[3].get()},
  };

  TF_ASSERT_OK_AND_ASSIGN(DeviceWeightBuffers template_bufs,
                       DeviceWeightBuffers::FromPjRtBuffers(src_ptrs));
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<PjRtHostStagingStore> staging,
                       PjRtHostStagingStore::Create(template_bufs));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferEngine> engine,
      WeightTransferEngine::Create(staging, WeightTransferEngine::Options{}));
  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts ports, engine->Start());

  // Staging without bound weights fails loudly.
  EXPECT_THAT(engine->StageWeights(/*uuid=*/1),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("No weights bound")));

  // Bind source weights, stage directly via engine->StageWeights(uuid), unbind,
  // and verify unbound install fails loudly before binding destination buffers.
  std::atomic<bool> src_owner_destroyed{false};
  std::shared_ptr<const void> src_owner(
      new int(0), [&src_owner_destroyed](const void* p) {
        delete static_cast<const int*>(p);
        src_owner_destroyed.store(true, std::memory_order_release);
      });
  TF_ASSERT_OK_AND_ASSIGN(
      DeviceWeightBuffers stage_bufs,
      DeviceWeightBuffers::FromPjRtBuffers(src_ptrs, src_owner));
  src_owner.reset();
  ABSL_ASSERT_OK(staging->BindWeights(std::move(stage_bufs)));
  ABSL_ASSERT_OK(engine->StageWeights(/*uuid=*/1));
  staging->UnbindWeights();
  EXPECT_TRUE(src_owner_destroyed.load(std::memory_order_acquire));

  EXPECT_THAT(engine->InstallWeights(1),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("No weights bound")));

  // Bind destination buffers with an owner sentinel to verify deterministic
  // release on Shutdown().
  std::atomic<bool> dst_owner_destroyed{false};
  std::shared_ptr<const void> dst_owner(
      new int(0), [&dst_owner_destroyed](const void* p) {
        delete static_cast<const int*>(p);
        dst_owner_destroyed.store(true, std::memory_order_release);
      });
  TF_ASSERT_OK_AND_ASSIGN(
      DeviceWeightBuffers bind_bufs,
      DeviceWeightBuffers::FromPjRtBuffers(dst_ptrs, dst_owner));
  dst_owner.reset();
  ABSL_ASSERT_OK(staging->BindWeights(std::move(bind_bufs)));
  EXPECT_FALSE(dst_owner_destroyed.load(std::memory_order_acquire));

  // Trigger install via control-plane InstallWeightsRequest RPC (no Python, no
  // callbacks).
  ControlPipeConfig ctrl_cfg;
  ctrl_cfg.backend_type = ControlPipeBackendType::kGrpc;
  ctrl_cfg.allow_legacy_framing = false;
  std::unique_ptr<ControlPipeClient> ctrl_client =
      CreateControlPipeClient(ctrl_cfg);
  ::tpu_sync::proto::InstallWeightsRequest req;
  req.set_uuid(1);
  ABSL_ASSERT_OK(
      ctrl_client->Call(absl::StrCat("127.0.0.1:", ports.control_port), req));

  TF_ASSERT_OK_AND_ASSIGN(std::vector<float> got_t0_s0,
                       ReadFloatBuffer(*dst_owned[0]));
  TF_ASSERT_OK_AND_ASSIGN(std::vector<float> got_t0_s1,
                       ReadFloatBuffer(*dst_owned[1]));
  TF_ASSERT_OK_AND_ASSIGN(std::vector<float> got_t1_s0,
                       ReadFloatBuffer(*dst_owned[2]));
  TF_ASSERT_OK_AND_ASSIGN(std::vector<float> got_t1_s1,
                       ReadFloatBuffer(*dst_owned[3]));
  EXPECT_EQ(got_t0_s0, t0_s0);
  EXPECT_EQ(got_t0_s1, t0_s1);
  EXPECT_EQ(got_t1_s0, t1_s0);
  EXPECT_EQ(got_t1_s1, t1_s1);

  // Local C++ InstallWeights(uuid) also succeeds directly.
  ABSL_ASSERT_OK(engine->InstallWeights(1));

  // Shutdown releases bound owner and rejects subsequent bind/stage calls.
  engine->Shutdown();
  EXPECT_TRUE(dst_owner_destroyed.load(std::memory_order_acquire));

  TF_ASSERT_OK_AND_ASSIGN(DeviceWeightBuffers late_bufs,
                       DeviceWeightBuffers::FromPjRtBuffers(dst_ptrs));
  EXPECT_THAT(
      staging->BindWeights(std::move(late_bufs)),
      StatusIs(absl::StatusCode::kFailedPrecondition, HasSubstr("shut down")));
  EXPECT_THAT(
      engine->StageWeights(/*uuid=*/2),
      StatusIs(absl::StatusCode::kFailedPrecondition, HasSubstr("shut down")));
}

TEST(PjRtHostStagingStoreTest,
     InvalidBindArgumentsPreservePreviouslyStagedEpoch) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> client,
                       CreateCpuClient(/*cpu_device_count=*/1));
  xla::PjRtDevice* device = client->addressable_devices()[0];

  std::vector<float> v1 = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<float> wrong_size = {9.0f, 8.0f};
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtBuffer> b1,
                       MakeFloatBuffer(*client, device, {4}, v1));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtBuffer> b_wrong,
                       MakeFloatBuffer(*client, device, {2}, wrong_size));

  std::vector<std::vector<xla::PjRtBuffer*>> good_ptrs = {{b1.get()}};
  std::vector<std::vector<xla::PjRtBuffer*>> bad_ptrs = {{b_wrong.get()}};

  TF_ASSERT_OK_AND_ASSIGN(DeviceWeightBuffers tmpl,
                       DeviceWeightBuffers::FromPjRtBuffers(good_ptrs));
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<PjRtHostStagingStore> staging,
                       PjRtHostStagingStore::Create(tmpl));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightTransferEngine> engine,
                       WeightTransferEngine::Create(staging));

  TF_ASSERT_OK_AND_ASSIGN(DeviceWeightBuffers stage1,
                       DeviceWeightBuffers::FromPjRtBuffers(good_ptrs));
  ABSL_ASSERT_OK(staging->BindWeights(std::move(stage1)));
  ABSL_ASSERT_OK(engine->StageWeights(/*uuid=*/1));
  EXPECT_EQ(staging->uuid(), 1u);

  // Mismatched shard byte size fails before staging, preserving epoch 1.
  TF_ASSERT_OK_AND_ASSIGN(DeviceWeightBuffers stage_bad,
                       DeviceWeightBuffers::FromPjRtBuffers(bad_ptrs));
  EXPECT_THAT(staging->BindWeights(std::move(stage_bad)),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("does not match host staging slot size")));
  EXPECT_EQ(staging->uuid(), 1u);

  // Unbinding makes StageWeights fail with FailedPrecondition.
  staging->UnbindWeights();
  EXPECT_THAT(engine->StageWeights(/*uuid=*/2),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("No weights bound")));

  engine->Shutdown();
}

TEST(PjRtHostStagingStoreTest,
     FromHostTransferPlanFiltersReplicasAndSupportsPrimarySlotFanout) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> client,
                       CreateCpuClient(/*cpu_device_count=*/2));
  absl::Span<xla::PjRtDevice* const> devices = client->addressable_devices();

  // Replicated tensor: slot 0 holds expected values, slot 1 holds sentinel
  // values that should NOT be read when send plan selects only slot 0.
  std::vector<float> primary_vals = {11.0f, 12.0f, 13.0f, 14.0f};
  std::vector<float> unused_vals = {99.0f, 99.0f, 99.0f, 99.0f};
  std::vector<float> zeros(4, 0.0f);

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtBuffer> src0,
                       MakeFloatBuffer(*client, devices[0], {4}, primary_vals));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtBuffer> src1,
                       MakeFloatBuffer(*client, devices[1], {4}, unused_vals));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtBuffer> dst0,
                       MakeFloatBuffer(*client, devices[0], {4}, zeros));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtBuffer> dst1,
                       MakeFloatBuffer(*client, devices[1], {4}, zeros));

  ::tpu_sync::proto::HostTransferPlan send_plan;
  send_plan.set_role(::tpu_sync::proto::PLAN_ROLE_SEND);
  send_plan.set_host_id(0);
  {
    auto* t = send_plan.add_tensors();
    t->set_tensor_index(0);
    t->set_staging_format(::tpu_sync::proto::STAGING_FORMAT_ROW_MAJOR_LOGICAL);
    auto* op = t->add_ops();
    op->set_src_host(0);
    op->set_src_local_shard_idx(0);
  }
  ::tpu_sync::proto::HostTransferPlan recv_plan;
  recv_plan.set_role(::tpu_sync::proto::PLAN_ROLE_RECV);
  recv_plan.set_host_id(0);
  {
    auto* t = recv_plan.add_tensors();
    t->set_tensor_index(0);
    t->set_staging_format(::tpu_sync::proto::STAGING_FORMAT_ROW_MAJOR_LOGICAL);
    auto* op = t->add_ops();
    op->set_src_host(0);
    op->set_src_local_shard_idx(0);
    auto* dst = op->add_dst_targets();
    dst->set_host(0);
    dst->add_local_shard_indices(0);
    dst->add_local_shard_indices(1);
  }

  TF_ASSERT_OK_AND_ASSIGN(DeviceTransferOptions send_opts,
                       DeviceTransferOptions::FromHostTransferPlan(
                           send_plan, /*num_tensors=*/1));
  TF_ASSERT_OK_AND_ASSIGN(DeviceTransferOptions recv_opts,
                       DeviceTransferOptions::FromHostTransferPlan(
                           recv_plan, /*num_tensors=*/1));

  std::vector<std::vector<xla::PjRtBuffer*>> src_ptrs = {
      {src0.get(), src1.get()}};
  std::vector<std::vector<xla::PjRtBuffer*>> dst_ptrs = {
      {dst0.get(), dst1.get()}};

  TF_ASSERT_OK_AND_ASSIGN(DeviceWeightBuffers tmpl,
                       DeviceWeightBuffers::FromPjRtBuffers(src_ptrs));
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<PjRtHostStagingStore> staging,
                       PjRtHostStagingStore::Create(tmpl));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightTransferEngine> engine,
                       WeightTransferEngine::Create(staging));
  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts ports, engine->Start());
  EXPECT_GT(ports.control_port, 0);

  // Only slot 0 is staged (slot 1 stays zeroed in HostStagingStore).
  TF_ASSERT_OK_AND_ASSIGN(DeviceWeightBuffers stage_bufs,
                       DeviceWeightBuffers::FromPjRtBuffers(src_ptrs));
  ABSL_ASSERT_OK(staging->BindWeights(std::move(stage_bufs), send_opts));
  ABSL_ASSERT_OK(engine->StageWeights(/*uuid=*/5));
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> staged_slot1,
                       staging->GetBuffer(0, 1));
  for (uint8_t byte : staged_slot1) {
    EXPECT_EQ(byte, 0);
  }

  // Bind with recv_opts: both dst slot 0 and dst slot 1 read from primary
  // staging slot 0 and receive primary_vals!
  TF_ASSERT_OK_AND_ASSIGN(DeviceWeightBuffers bind_bufs,
                       DeviceWeightBuffers::FromPjRtBuffers(dst_ptrs));
  ABSL_ASSERT_OK(staging->BindWeights(std::move(bind_bufs), recv_opts));
  ABSL_ASSERT_OK(engine->InstallWeights(5));

  TF_ASSERT_OK_AND_ASSIGN(std::vector<float> got0, ReadFloatBuffer(*dst0));
  TF_ASSERT_OK_AND_ASSIGN(std::vector<float> got1, ReadFloatBuffer(*dst1));
  EXPECT_EQ(got0, primary_vals);
  EXPECT_EQ(got1, primary_vals);

  engine->Shutdown();
}

TEST(PjRtHostStagingStoreTest, TiledDetileTileAndPassThroughRoundTrip) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> client,
                       CreateCpuClient(/*cpu_device_count=*/1));
  xla::PjRtDevice* device = client->addressable_devices()[0];

  // Unpadded 8x8 f32 with 4x4 tile (logical_bytes == tiled_bytes == 256).
  std::vector<float> logical(64);
  std::iota(logical.begin(), logical.end(), 1.0f);
  xla::Shape tiled_shape = xla::ShapeUtil::MakeShapeWithDenseLayout(
      xla::F32, {8, 8}, /*minor_to_major=*/{1, 0},
      /*tiles=*/{xla::Tile({4, 4})});
  std::vector<float> tiled_bytes(64, 0.0f);
  ABSL_ASSERT_OK(TileBuffer(reinterpret_cast<const uint8_t*>(logical.data()),
                            reinterpret_cast<uint8_t*>(tiled_bytes.data()),
                            tiled_shape, tiled_shape.layout()));

  // Store the pre-tiled bytes inside CPU PjRtBuffers and override handle.shape
  // to |tiled_shape| (matching source_stager_test / dest_loader_test).
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtBuffer> src_buf,
                       MakeFloatBuffer(*client, device, {8, 8}, tiled_bytes));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> dst_buf,
      MakeFloatBuffer(*client, device, {8, 8}, std::vector<float>(64, 0.0f)));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> dst_buf2,
      MakeFloatBuffer(*client, device, {8, 8}, std::vector<float>(64, 0.0f)));

  auto make_tiled_handle =
      [&](xla::PjRtBuffer* buf) -> absl::StatusOr<raiden::RaidenBufferHandle> {
    ABSL_ASSIGN_OR_RETURN(raiden::RaidenBufferHandle h,
                          raiden::RaidenBufferHandle::Acquire(buf));
    h.shape = tiled_shape;
    return h;
  };

  DeviceWeightBuffers tmpl;
  TF_ASSERT_OK_AND_ASSIGN(raiden::RaidenBufferHandle tmpl_h,
                       make_tiled_handle(src_buf.get()));
  tmpl.shards = {{std::move(tmpl_h)}};
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<PjRtHostStagingStore> staging,
                       PjRtHostStagingStore::Create(tmpl));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightTransferEngine> engine,
                       WeightTransferEngine::Create(staging));
  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts ports, engine->Start());
  EXPECT_GT(ports.control_port, 0);

  // 1. Default ROW_MAJOR_LOGICAL: detiles on D2H (host staging holds logical
  //    row-major bytes) and re-tiles on H2D.
  {
    DeviceWeightBuffers stage_bufs;
    TF_ASSERT_OK_AND_ASSIGN(raiden::RaidenBufferHandle sh,
                         make_tiled_handle(src_buf.get()));
    stage_bufs.shards = {{std::move(sh)}};
    ABSL_ASSERT_OK(staging->BindWeights(std::move(stage_bufs)));
    ABSL_ASSERT_OK(engine->StageWeights(/*uuid=*/1));

    TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> staged,
                         staging->GetBuffer(0, 0));
    std::vector<float> staged_floats(64);
    std::memcpy(staged_floats.data(), staged.data(), staged.size());
    EXPECT_EQ(staged_floats, logical);

    DeviceWeightBuffers bind_bufs;
    TF_ASSERT_OK_AND_ASSIGN(raiden::RaidenBufferHandle dh,
                         make_tiled_handle(dst_buf.get()));
    bind_bufs.shards = {{std::move(dh)}};
    ABSL_ASSERT_OK(staging->BindWeights(std::move(bind_bufs)));
    ABSL_ASSERT_OK(engine->InstallWeights(1));

    TF_ASSERT_OK_AND_ASSIGN(std::vector<float> dst_vals,
                         ReadFloatBuffer(*dst_buf));
    EXPECT_EQ(dst_vals, tiled_bytes);
  }

  // 2. STAGING_FORMAT_DEVICE_TILED: bypasses DetileBuffer/TileBuffer so host
  //    staging carries raw physical tiled bytes directly.
  {
    DeviceTransferOptions tiled_opts;
    tiled_opts.staging_formats = {
        ::tpu_sync::proto::STAGING_FORMAT_DEVICE_TILED};

    DeviceWeightBuffers stage_bufs;
    TF_ASSERT_OK_AND_ASSIGN(raiden::RaidenBufferHandle sh,
                         make_tiled_handle(src_buf.get()));
    stage_bufs.shards = {{std::move(sh)}};
    ABSL_ASSERT_OK(staging->BindWeights(std::move(stage_bufs), tiled_opts));
    ABSL_ASSERT_OK(engine->StageWeights(/*uuid=*/2));

    TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> staged,
                         staging->GetBuffer(0, 0));
    std::vector<float> staged_floats(64);
    std::memcpy(staged_floats.data(), staged.data(), staged.size());
    EXPECT_EQ(staged_floats, tiled_bytes);

    DeviceWeightBuffers bind_bufs;
    TF_ASSERT_OK_AND_ASSIGN(raiden::RaidenBufferHandle dh,
                         make_tiled_handle(dst_buf2.get()));
    bind_bufs.shards = {{std::move(dh)}};
    ABSL_ASSERT_OK(staging->BindWeights(std::move(bind_bufs), tiled_opts));
    ABSL_ASSERT_OK(engine->InstallWeights(2));

    TF_ASSERT_OK_AND_ASSIGN(std::vector<float> dst_vals,
                         ReadFloatBuffer(*dst_buf2));
    EXPECT_EQ(dst_vals, tiled_bytes);
  }

  engine->Shutdown();
}

TEST(PjRtHostStagingStoreTest, EmptyHostTransferPlanSelectsZeroShards) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> client,
                       CreateCpuClient(/*cpu_device_count=*/1));
  xla::PjRtDevice* device = client->addressable_devices()[0];

  std::vector<float> src_vals = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<float> dst_vals = {7.0f, 8.0f, 9.0f, 10.0f};
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtBuffer> src_buf,
                       MakeFloatBuffer(*client, device, {4}, src_vals));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtBuffer> dst_buf,
                       MakeFloatBuffer(*client, device, {4}, dst_vals));

  std::vector<std::vector<xla::PjRtBuffer*>> src_ptrs = {{src_buf.get()}};
  std::vector<std::vector<xla::PjRtBuffer*>> dst_ptrs = {{dst_buf.get()}};

  TF_ASSERT_OK_AND_ASSIGN(DeviceWeightBuffers tmpl,
                       DeviceWeightBuffers::FromPjRtBuffers(src_ptrs));
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<PjRtHostStagingStore> staging,
                       PjRtHostStagingStore::Create(tmpl));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightTransferEngine> engine,
                       WeightTransferEngine::Create(staging));
  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts ports, engine->Start());
  EXPECT_GT(ports.control_port, 0);

  // Plan with ops only for another host produces an explicit empty selection
  // rather than falling back to all local shards.
  ::tpu_sync::proto::HostTransferPlan empty_send_plan;
  empty_send_plan.set_role(::tpu_sync::proto::PLAN_ROLE_SEND);
  empty_send_plan.set_host_id(0);
  {
    auto* t = empty_send_plan.add_tensors();
    t->set_tensor_index(0);
    auto* op = t->add_ops();
    op->set_src_host(1);
    op->set_src_local_shard_idx(0);
  }
  TF_ASSERT_OK_AND_ASSIGN(DeviceTransferOptions empty_send_opts,
                       DeviceTransferOptions::FromHostTransferPlan(
                           empty_send_plan, /*num_tensors=*/1));
  ASSERT_TRUE(empty_send_opts.selected_shards.has_value());
  EXPECT_TRUE(empty_send_opts.selected_shards->empty());

  TF_ASSERT_OK_AND_ASSIGN(DeviceWeightBuffers stage_bufs,
                       DeviceWeightBuffers::FromPjRtBuffers(src_ptrs));
  ABSL_ASSERT_OK(staging->BindWeights(std::move(stage_bufs), empty_send_opts));
  ABSL_ASSERT_OK(engine->StageWeights(/*uuid=*/1));
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> staged,
                       staging->GetBuffer(0, 0));
  for (uint8_t byte : staged) {
    EXPECT_EQ(byte, 0);
  }

  ::tpu_sync::proto::HostTransferPlan empty_recv_plan;
  empty_recv_plan.set_role(::tpu_sync::proto::PLAN_ROLE_RECV);
  empty_recv_plan.set_host_id(0);
  TF_ASSERT_OK_AND_ASSIGN(DeviceTransferOptions empty_recv_opts,
                       DeviceTransferOptions::FromHostTransferPlan(
                           empty_recv_plan, /*num_tensors=*/1));
  ASSERT_TRUE(empty_recv_opts.selected_shards.has_value());
  EXPECT_TRUE(empty_recv_opts.selected_shards->empty());

  TF_ASSERT_OK_AND_ASSIGN(DeviceWeightBuffers install_bufs,
                       DeviceWeightBuffers::FromPjRtBuffers(dst_ptrs));
  ABSL_ASSERT_OK(
      staging->BindWeights(std::move(install_bufs), empty_recv_opts));
  ABSL_ASSERT_OK(engine->InstallWeights(/*uuid=*/1));
  TF_ASSERT_OK_AND_ASSIGN(std::vector<float> got_dst, ReadFloatBuffer(*dst_buf));
  EXPECT_EQ(got_dst, dst_vals);

  engine->Shutdown();
}

TEST(PjRtHostStagingStoreTest,
     RejectsOverflowingTiledShapeAndMismatchedZeroByteSlot) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> client,
                       CreateCpuClient(/*cpu_device_count=*/1));
  xla::PjRtDevice* device = client->addressable_devices()[0];

  std::vector<float> v4 = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<float> v0;
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtBuffer> b4,
                       MakeFloatBuffer(*client, device, {4}, v4));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtBuffer> b0,
                       MakeFloatBuffer(*client, device, {0}, v0));

  // Tensor 0 has a 16-byte slot; tensor 1 has a 0-byte slot.
  std::vector<std::vector<xla::PjRtBuffer*>> tmpl_ptrs = {{b4.get()},
                                                          {b0.get()}};
  TF_ASSERT_OK_AND_ASSIGN(DeviceWeightBuffers tmpl,
                       DeviceWeightBuffers::FromPjRtBuffers(tmpl_ptrs));
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<PjRtHostStagingStore> staging,
                       PjRtHostStagingStore::Create(tmpl));

  // Explicit selection pointing a non-zero device shard at a 0-byte template
  // slot must fail with InvalidArgumentError instead of being silently skipped.
  {
    DeviceTransferOptions opts;
    opts.selected_shards = {DeviceTransferOptions::SelectedShard{
        .tensor_index = 1, .device_slot = 0, .staging_slot = 0}};
    TF_ASSERT_OK_AND_ASSIGN(
        DeviceWeightBuffers mismatch_bufs,
        DeviceWeightBuffers::FromPjRtBuffers({{b4.get()}, {b4.get()}}));
    EXPECT_THAT(staging->BindWeights(std::move(mismatch_bufs), opts),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("does not match host staging slot size")));
  }

  // A valid 0-byte shard explicitly selected for a 0-byte template slot is
  // accepted.
  {
    DeviceTransferOptions opts;
    opts.selected_shards = {DeviceTransferOptions::SelectedShard{
        .tensor_index = 1, .device_slot = 0, .staging_slot = 0}};
    TF_ASSERT_OK_AND_ASSIGN(DeviceWeightBuffers zero_bufs,
                         DeviceWeightBuffers::FromPjRtBuffers(tmpl_ptrs));
    ABSL_ASSERT_OK(staging->BindWeights(std::move(zero_bufs), opts));
  }

  // Tiled shape whose padded byte size overflows int64 is rejected cleanly with
  // OutOfRangeError before any signed-overflow multiplication.
  {
    DeviceWeightBuffers overflow_bufs;
    TF_ASSERT_OK_AND_ASSIGN(raiden::RaidenBufferHandle h0,
                         raiden::RaidenBufferHandle::Acquire(b4.get()));
    h0.shape = xla::ShapeUtil::MakeShapeWithDenseLayout(
        xla::F32, {2, 2}, /*minor_to_major=*/{1, 0},
        /*tiles=*/{xla::Tile({1LL << 31, 1LL << 31})});
    TF_ASSERT_OK_AND_ASSIGN(raiden::RaidenBufferHandle h1,
                         raiden::RaidenBufferHandle::Acquire(b0.get()));
    overflow_bufs.shards = {{std::move(h0)}, {std::move(h1)}};
    EXPECT_THAT(
        staging->BindWeights(std::move(overflow_bufs)),
        StatusIs(absl::StatusCode::kOutOfRange, HasSubstr("overflows int64")));
  }
}

TEST(PjRtHostStagingStoreTest,
     FromHostTransferPlanRejectsNegativeHostIdAndDuplicateTensorIndex) {
  {
    ::tpu_sync::proto::HostTransferPlan plan;
    plan.set_role(::tpu_sync::proto::PLAN_ROLE_SEND);
    plan.set_host_id(-1);
    EXPECT_THAT(
        DeviceTransferOptions::FromHostTransferPlan(plan, /*num_tensors=*/1),
        StatusIs(absl::StatusCode::kInvalidArgument,
                 HasSubstr("negative host_id")));
  }
  {
    ::tpu_sync::proto::HostTransferPlan plan;
    plan.set_role(::tpu_sync::proto::PLAN_ROLE_RECV);
    plan.set_host_id(0);
    plan.add_tensors()->set_tensor_index(0);
    plan.add_tensors()->set_tensor_index(0);
    EXPECT_THAT(
        DeviceTransferOptions::FromHostTransferPlan(plan, /*num_tensors=*/2),
        StatusIs(absl::StatusCode::kInvalidArgument,
                 HasSubstr("duplicate tensor_index")));
  }
}

}  // namespace
}  // namespace tpu_raiden::weight_sync

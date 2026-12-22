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

#include "tpu_sync/weight_sync/weight_receive_session.h"

#include <chrono>  // NOLINT(build/c++11)
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xla/tsl/concurrency/future.h"
#include "xla/tsl/platform/statusor.h"  // IWYU pragma: keep
#include "tpu_sync/common/control_pipe/control_dispatcher.h"
#include "tpu_sync/common/control_pipe/control_pipe.h"
#include "tpu_sync/common/control_pipe/control_pipe_server.h"
#include "tpu_sync/common/control_pipe/control_pipe_types.h"
#include "tpu_sync/proto/transfer_plan.pb.h"
#include "tpu_sync/proto/weight_transfer_service.pb.h"
#include "tpu_sync/rpc/raiden_service.pb.h"
#include "tpu_sync/transport/transfer_session.h"
#include "tpu_sync/weight_sync/lib/grpc_transport_client.h"
#include "tpu_sync/weight_sync/lib/grpc_transport_service.h"
#include "tpu_sync/weight_sync/lib/grpc_transport_types.h"
#include "tpu_sync/weight_sync/weight_bundle_registry.h"
#include "tpu_sync/weight_sync/weight_transfer_rpc_traits.h"

namespace tpu_raiden::weight_sync {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::Gt;
using ::testing::HasSubstr;
using ::testing::UnorderedElementsAre;

using BufferShardKey = std::pair<uint64_t, uint32_t>;

class FakeReceiveTransportDelegate final : public GrpcTransportDelegate {
 public:
  void AddHostBuffer(uint64_t buffer_id, uint32_t shard_id, size_t size_bytes,
                     uint8_t fill = 0) {
    absl::MutexLock lock(mu_);
    buffers_[BufferShardKey{buffer_id, shard_id}] =
        std::vector<uint8_t>(size_bytes, fill);
  }

  std::vector<uint8_t> ReadHostBuffer(uint64_t buffer_id,
                                      uint32_t shard_id) const {
    absl::MutexLock lock(mu_);
    auto it = buffers_.find(BufferShardKey{buffer_id, shard_id});
    if (it == buffers_.end()) {
      return {};
    }
    return it->second;
  }

  void RegisterPushReceiveSession(
      uint64_t uuid, std::shared_ptr<::tpu_raiden::TransferSession> session) {
    absl::MutexLock lock(mu_);
    push_receive_sessions_[uuid] = std::move(session);
  }

  absl::StatusOr<absl::Span<uint8_t>> GetHostBuffer(
      uint64_t buffer_id, uint32_t shard_id) override {
    absl::MutexLock lock(mu_);
    auto it = buffers_.find(BufferShardKey{buffer_id, shard_id});
    if (it == buffers_.end()) {
      return absl::NotFoundError(absl::StrCat(
          "No host buffer for buffer_id=", buffer_id, ", shard_id=", shard_id));
    }
    return absl::MakeSpan(it->second);
  }

  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> GetSession(
      uint64_t uuid) const override {
    absl::MutexLock lock(mu_);
    auto it = push_receive_sessions_.find(uuid);
    if (it == push_receive_sessions_.end()) {
      return absl::NotFoundError(
          absl::StrCat("No PushReceiveSession for uuid=", uuid));
    }
    return it->second;
  }

  absl::Status OnPushChunks(uint64_t uuid, uint64_t buffer_id,
                            uint32_t shard_id,
                            uint64_t chunk_batch_id) override {
    ABSL_ASSIGN_OR_RETURN(
        std::shared_ptr<::tpu_raiden::TransferSession> session,
        GetSession(uuid));
    const int shard = static_cast<int>(shard_id);
    return session->OnDataReceived(static_cast<size_t>(buffer_id), {},
                                   absl::MakeConstSpan(&shard, 1));
  }

  absl::StatusOr<PullChunksResponse> OnPullChunks(
      const PullChunksRequest& /*request*/) override {
    return absl::UnimplementedError("Pull not used");
  }

 private:
  mutable absl::Mutex mu_;
  absl::flat_hash_map<BufferShardKey, std::vector<uint8_t>> buffers_
      ABSL_GUARDED_BY(mu_);
  absl::flat_hash_map<uint64_t, std::shared_ptr<::tpu_raiden::TransferSession>>
      push_receive_sessions_ ABSL_GUARDED_BY(mu_);
};

TEST(WeightReceiveSessionTest, PushReceiveSessionReceivesWholeModelFromSpec) {
  FakeReceiveTransportDelegate delegate;
  delegate.AddHostBuffer(/*buffer_id=*/0, /*shard_id=*/0, /*size_bytes=*/8, 0);
  delegate.AddHostBuffer(/*buffer_id=*/1, /*shard_id=*/1, /*size_bytes=*/6, 0);

  absl::Mutex cb_mu;
  std::vector<uint64_t> completed_layers;

  ::tpu_sync::rpc::StartTransferRequest spec;
  spec.set_uuid(1001);
  (*spec.mutable_expected_layer_chunk_counts())[0] = 2;
  (*spec.mutable_expected_layer_chunk_counts())[1] = 1;

  WeightReceiveSessionOptions options;
  options.on_layer_received = [&](uint64_t layer_idx) {
    absl::MutexLock lock(cb_mu);
    completed_layers.push_back(layer_idx);
    return absl::OkStatus();
  };

  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> session,
      WeightReceiveSession::CreatePushReceiveSession(spec, std::move(options)));
  delegate.RegisterPushReceiveSession(/*uuid=*/1001, session);

  GrpcTransportServer server(&delegate);
  ASSERT_THAT(server.Start(0), IsOkAndHolds(Gt(0)));
  GrpcTransportClient client;

  ASSERT_THAT(session->Start(), IsOk());

  const std::vector<uint8_t> part0 = {1, 2, 3, 4};
  const std::vector<uint8_t> part1 = {5, 6, 7, 8};
  const std::vector<uint8_t> g0 = {10, 20};
  const std::vector<uint8_t> g1 = {30, 40, 50};

  PushChunksRequest req0;
  req0.uuid = 1001;
  req0.buffer_id = 0;
  req0.shard_id = 0;
  req0.chunk_batch_id = 0;
  req0.chunks.push_back(ScatterChunkSpec{.payload = absl::MakeConstSpan(part0),
                                         .byte_offset = 0});
  ASSERT_THAT(client.PushChunks(server.address(), req0), IsOk());

  PushChunksRequest req1;
  req1.uuid = 1001;
  req1.buffer_id = 0;
  req1.shard_id = 0;
  req1.chunk_batch_id = 1;
  req1.chunks.push_back(ScatterChunkSpec{.payload = absl::MakeConstSpan(part1),
                                         .byte_offset = 4});
  ASSERT_THAT(client.PushChunks(server.address(), req1), IsOk());

  PushChunksRequest req2;
  req2.uuid = 1001;
  req2.buffer_id = 1;
  req2.shard_id = 1;
  req2.chunk_batch_id = 0;
  req2.chunks.push_back(GatherChunkSpec{
      .payloads = {absl::MakeConstSpan(g0), absl::MakeConstSpan(g1)},
      .byte_offset = 1});
  ASSERT_THAT(client.PushChunks(server.address(), req2), IsOk());

  EXPECT_THAT(session->GetDoneFuture().Await(), IsOk());
  EXPECT_TRUE(session->GetDoneFuture().IsReady());
  EXPECT_THAT(delegate.ReadHostBuffer(0, 0),
              ElementsAre(1, 2, 3, 4, 5, 6, 7, 8));
  EXPECT_THAT(delegate.ReadHostBuffer(1, 1),
              ElementsAre(0, 10, 20, 30, 40, 50));
  {
    absl::MutexLock lock(cb_mu);
    EXPECT_THAT(completed_layers, UnorderedElementsAre(0, 1));
  }

  server.Stop();
}

TEST(WeightReceiveSessionTest,
     PushReceiveSessionRejectsInvalidStartTransferRequest) {
  // Negative uuid is rejected.
  ::tpu_sync::rpc::StartTransferRequest bad_uuid_req;
  bad_uuid_req.set_uuid(-1);
  EXPECT_THAT(WeightReceiveSession::CreatePushReceiveSession(bad_uuid_req),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Negative buffer_id is rejected.
  ::tpu_sync::rpc::StartTransferRequest bad_buf_req;
  bad_buf_req.set_uuid(10);
  (*bad_buf_req.mutable_expected_layer_chunk_counts())[-1] = 1;
  EXPECT_THAT(WeightReceiveSession::CreatePushReceiveSession(bad_buf_req),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Negative expected count is rejected.
  ::tpu_sync::rpc::StartTransferRequest bad_count_req;
  bad_count_req.set_uuid(10);
  (*bad_count_req.mutable_expected_layer_chunk_counts())[0] = -1;
  EXPECT_THAT(WeightReceiveSession::CreatePushReceiveSession(bad_count_req),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Zero expected count is ignored (completes immediately on Start).
  ::tpu_sync::rpc::StartTransferRequest zero_count_req;
  zero_count_req.set_uuid(10);
  (*zero_count_req.mutable_expected_layer_chunk_counts())[0] = 0;
  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> zero_session,
      WeightReceiveSession::CreatePushReceiveSession(zero_count_req));
  ASSERT_THAT(zero_session->Start(), IsOk());
  EXPECT_TRUE(zero_session->GetDoneFuture().IsReady());
  EXPECT_THAT(zero_session->GetDoneFuture().Await(), IsOk());
}

TEST(WeightReceiveSessionTest, PushReceiveSessionAdmitsOnlyAfterStart) {
  ::tpu_sync::rpc::StartTransferRequest spec;
  spec.set_uuid(7008);
  (*spec.mutable_expected_layer_chunk_counts())[0] = 1;

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<::tpu_raiden::TransferSession> session,
                       WeightReceiveSession::CreatePushReceiveSession(spec));

  EXPECT_FALSE(session->TryBeginOp());
  EXPECT_THAT(
      session->OnDataReceived(0, {}, {}),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               AllOf(HasSubstr("uuid=7008"), HasSubstr("is not started"))));
  EXPECT_FALSE(session->IsDraining());
  EXPECT_FALSE(session->GetDoneFuture().IsReady());

  ABSL_ASSERT_OK(session->Start());
  ASSERT_TRUE(session->TryBeginOp());
  session->EndOp();
  EXPECT_THAT(session->Start(),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       AllOf(HasSubstr("WeightReceiveSession(uuid=7008)"),
                             HasSubstr("::Start() already called"))));

  ABSL_EXPECT_OK(session->OnDataReceived(0, {}, {}));
  EXPECT_TRUE(session->GetDoneFuture().IsReady());
  EXPECT_FALSE(session->TryBeginOp());
  EXPECT_THAT(session->OnDataReceived(0, {}, {}),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       AllOf(HasSubstr("uuid=7008"),
                             HasSubstr("is draining or done"))));
}

TEST(WeightReceiveSessionTest, PushReceiveStartFailsWhenFinishedBeforeStart) {
  ::tpu_sync::rpc::StartTransferRequest spec;
  spec.set_uuid(7009);
  (*spec.mutable_expected_layer_chunk_counts())[0] = 1;

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<::tpu_raiden::TransferSession> session,
                       WeightReceiveSession::CreatePushReceiveSession(spec));

  session->Finish(absl::AbortedError("aborted before start"));
  EXPECT_TRUE(session->GetDoneFuture().IsReady());
  EXPECT_FALSE(session->TryBeginOp());
  EXPECT_THAT(
      session->OnDataReceived(0, {}, {}),
      StatusIs(absl::StatusCode::kAborted, HasSubstr("aborted before start")));
  EXPECT_THAT(session->Start(),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       AllOf(HasSubstr("WeightReceiveSession(uuid=7009)"),
                             HasSubstr("is already draining or done"))));
}

TEST(WeightReceiveSessionTest, PushReceiveDrainAndStickyFailureSemantics) {
  ::tpu_sync::rpc::StartTransferRequest spec;
  spec.set_uuid(7007);
  (*spec.mutable_expected_layer_chunk_counts())[0] = 1;

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<::tpu_raiden::TransferSession> session,
                       WeightReceiveSession::CreatePushReceiveSession(spec));
  ASSERT_THAT(session->Start(), IsOk());

  EXPECT_THAT(session->Start(),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  // Block reports (non-empty minor_dimension_indices) must complete no unit.
  const int minor_idx = 0;
  EXPECT_THAT(
      session->OnDataReceived(0, absl::MakeConstSpan(&minor_idx, 1), {}),
      IsOk());
  EXPECT_FALSE(session->GetDoneFuture().IsReady());
  EXPECT_THAT(session->OnDataReceived(99, {}, {}),
              StatusIs(absl::StatusCode::kInvalidArgument));

  ASSERT_TRUE(session->TryBeginOp());
  session->Finish(absl::CancelledError("first failure"));
  EXPECT_TRUE(session->IsDraining());
  EXPECT_FALSE(session->GetDoneFuture().IsReady());
  EXPECT_FALSE(session->TryBeginOp());

  session->Finish(absl::OkStatus());
  session->Finish(absl::InternalError("second failure"));
  EXPECT_THAT(session->GetStatus(), StatusIs(absl::StatusCode::kCancelled));
  // OnDataReceived on a draining/cancelled session is rejected without firing
  // callbacks.
  EXPECT_THAT(session->OnDataReceived(0, {}, {}),
              StatusIs(absl::StatusCode::kCancelled));

  session->EndOp();
  EXPECT_TRUE(session->GetDoneFuture().IsReady());
  EXPECT_THAT(session->GetDoneFuture().Await(),
              StatusIs(absl::StatusCode::kCancelled));
}

TEST(WeightReceiveSessionTest, EmptySpecsCompleteImmediatelyOnStart) {
  ::tpu_sync::proto::HostTransferPlan empty_plan;
  empty_plan.set_role(::tpu_sync::proto::PLAN_ROLE_RECV);
  empty_plan.set_host_id(0);
  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> host_push_recv,
      WeightReceiveSession::CreatePushReceiveSession(
          /*uuid=*/1, empty_plan, /*bundle_ids=*/{},
          [](uint64_t, uint32_t) -> absl::StatusOr<absl::Span<uint8_t>> {
            return absl::NotFoundError("unused");
          }));
  EXPECT_FALSE(host_push_recv->TryBeginOp());
  ASSERT_THAT(host_push_recv->Start(), IsOk());
  EXPECT_FALSE(host_push_recv->TryBeginOp());
  EXPECT_TRUE(host_push_recv->GetDoneFuture().IsReady());
  EXPECT_THAT(host_push_recv->GetDoneFuture().Await(), IsOk());

  ::tpu_sync::rpc::StartTransferRequest spec;
  spec.set_uuid(2);
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<::tpu_raiden::TransferSession> push_recv,
                       WeightReceiveSession::CreatePushReceiveSession(spec));
  EXPECT_FALSE(push_recv->TryBeginOp());
  ASSERT_THAT(push_recv->Start(), IsOk());
  EXPECT_FALSE(push_recv->TryBeginOp());
  EXPECT_TRUE(push_recv->GetDoneFuture().IsReady());
  EXPECT_THAT(push_recv->GetDoneFuture().Await(), IsOk());
}

TEST(WeightReceiveSessionTest, TransferSessionInterfaceContracts) {
  auto past = std::chrono::steady_clock::now() - std::chrono::seconds(1);
  ::tpu_sync::rpc::StartTransferRequest spec;
  spec.set_uuid(11);
  (*spec.mutable_expected_layer_chunk_counts())[0] = 1;

  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> recv,
      WeightReceiveSession::CreatePushReceiveSession(
          spec, WeightReceiveSessionOptions{.deadline = past}));
  ::tpu_raiden::TransferSession* recv_iface = recv.get();
  EXPECT_EQ(recv_iface->plan(), std::nullopt);
  EXPECT_EQ(recv_iface->deadline(), past);
  EXPECT_THAT(recv_iface->ResolveStagingSlot(0),
              StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(recv_iface->GetDataReadyFuture(0).Await(), IsOk());
  ASSERT_THAT(recv_iface->Start(), IsOk());
  EXPECT_THAT(recv_iface->OnDataReceived(0, {}, {}),
              StatusIs(absl::StatusCode::kDeadlineExceeded));
  EXPECT_THAT(recv_iface->GetDoneFuture().Await(),
              StatusIs(absl::StatusCode::kDeadlineExceeded));
}

TEST(WeightReceiveSessionTest, PushReceiveRejectsTotalExpectedOverflow) {
  ::tpu_sync::rpc::StartTransferRequest spec;
  spec.set_uuid(12);
  (*spec.mutable_expected_layer_chunk_counts())[0] =
      std::numeric_limits<int64_t>::max();
  (*spec.mutable_expected_layer_chunk_counts())[1] =
      std::numeric_limits<int64_t>::max();
  (*spec.mutable_expected_layer_chunk_counts())[2] =
      std::numeric_limits<int64_t>::max();

  EXPECT_THAT(WeightReceiveSession::CreatePushReceiveSession(spec),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(WeightReceiveSessionTest,
     GetDoneFutureSupportsOnReadyAndWaitsForInFlightDrain) {
  ::tpu_sync::rpc::StartTransferRequest spec;
  spec.set_uuid(13);
  (*spec.mutable_expected_layer_chunk_counts())[0] = 1;

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<::tpu_raiden::TransferSession> session,
                       WeightReceiveSession::CreatePushReceiveSession(spec));
  ASSERT_THAT(session->Start(), IsOk());
  ASSERT_TRUE(session->TryBeginOp());

  tsl::Future<> done = session->GetDoneFuture();
  EXPECT_FALSE(done.IsReady());
  bool pre_called = false;
  absl::Status pre_status;
  done.OnReady([&](absl::Status status) {
    pre_called = true;
    pre_status = std::move(status);
  });

  // Finish while an op is in flight must not resolve the future until EndOp.
  session->Finish(absl::AbortedError("drain_test"));
  EXPECT_TRUE(session->IsDraining());
  EXPECT_FALSE(done.IsReady());
  EXPECT_FALSE(pre_called);

  session->EndOp();
  EXPECT_TRUE(done.IsReady());
  EXPECT_TRUE(pre_called);
  EXPECT_THAT(pre_status, StatusIs(absl::StatusCode::kAborted));
  EXPECT_THAT(session->GetStatus(), StatusIs(absl::StatusCode::kAborted));
  EXPECT_THAT(done.Await(), StatusIs(absl::StatusCode::kAborted));
}

TEST(WeightReceiveSessionTest,
     PushReceiveSessionHandlesInterleavedMultipleBundles) {
  FakeReceiveTransportDelegate delegate;
  delegate.AddHostBuffer(/*buffer_id=*/0, /*shard_id=*/0, /*size_bytes=*/8, 0);
  delegate.AddHostBuffer(/*buffer_id=*/1, /*shard_id=*/0, /*size_bytes=*/2, 0);
  delegate.AddHostBuffer(/*buffer_id=*/2, /*shard_id=*/0, /*size_bytes=*/3, 0);

  // Bundle 10 has tensor 0 (2 batches from src_host 0 and 1); Bundle 20 has
  // tensors 1 and 2 (1 batch each).
  ::tpu_sync::proto::HostTransferPlan plan;
  plan.set_role(::tpu_sync::proto::PLAN_ROLE_RECV);
  plan.set_host_id(0);
  {
    auto* t0 = plan.add_tensors();
    t0->set_tensor_index(0);
    t0->set_staging_format(::tpu_sync::proto::STAGING_FORMAT_ROW_MAJOR_LOGICAL);
    for (int src_host : {0, 1}) {
      auto* op = t0->add_ops();
      op->set_src_host(src_host);
      op->set_src_local_shard_idx(0);
      auto* dt = op->add_dst_targets();
      dt->set_host(0);
      dt->add_local_shard_indices(0);
      op->mutable_desc()->set_run_bytes(4);
    }
  }
  for (const auto& [tensor_idx, size] :
       std::vector<std::pair<int32_t, uint64_t>>{{1, 2}, {2, 3}}) {
    auto* t = plan.add_tensors();
    t->set_tensor_index(tensor_idx);
    t->set_staging_format(::tpu_sync::proto::STAGING_FORMAT_ROW_MAJOR_LOGICAL);
    auto* op = t->add_ops();
    op->set_src_host(0);
    op->set_src_local_shard_idx(0);
    auto* dt = op->add_dst_targets();
    dt->set_host(0);
    dt->add_local_shard_indices(0);
    op->mutable_desc()->set_run_bytes(size);
  }
  auto* b10 = plan.add_bundles();
  b10->set_bundle_id(10);
  b10->add_tensor_indices(0);
  auto* b20 = plan.add_bundles();
  b20->set_bundle_id(20);
  b20->add_tensor_indices(1);
  b20->add_tensor_indices(2);

  absl::Mutex mu;
  std::vector<uint64_t> completed_buffers;
  WeightReceiveSessionOptions options;
  options.on_layer_received = [&](uint64_t buffer_id) {
    absl::MutexLock lock(mu);
    completed_buffers.push_back(buffer_id);
    return absl::OkStatus();
  };

  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> session,
      WeightReceiveSession::CreatePushReceiveSession(
          /*uuid=*/4600, plan, /*bundle_ids=*/{},
          [&](uint64_t b, uint32_t s) { return delegate.GetHostBuffer(b, s); },
          std::move(options)));
  delegate.RegisterPushReceiveSession(/*uuid=*/4600, session);

  GrpcTransportServer data_server(&delegate);
  ASSERT_THAT(data_server.Start(0), IsOkAndHolds(Gt(0)));
  GrpcTransportClient data_client;

  ASSERT_THAT(session->Start(), IsOk());
  EXPECT_FALSE(session->GetDoneFuture().IsReady());

  const std::vector<uint8_t> l0_p0 = {1, 2, 3, 4};
  const std::vector<uint8_t> l0_p1 = {5, 6, 7, 8};
  const std::vector<uint8_t> l1_p0 = {9, 10};
  const std::vector<uint8_t> l2_p0 = {11, 12, 13};

  // Interleave chunks from bundle 10 and bundle 20.
  ASSERT_THAT(
      data_client.PushChunks(
          data_server.address(),
          PushChunksRequest{
              .uuid = 4600,
              .buffer_id = 0,
              .shard_id = 0,
              .chunk_batch_id = 0,
              .chunks = {ScatterChunkSpec{.payload = absl::MakeConstSpan(l0_p0),
                                          .byte_offset = 0}},
          }),
      IsOk());
  ASSERT_THAT(
      data_client.PushChunks(
          data_server.address(),
          PushChunksRequest{
              .uuid = 4600,
              .buffer_id = 1,
              .shard_id = 0,
              .chunk_batch_id = 0,
              .chunks = {ScatterChunkSpec{.payload = absl::MakeConstSpan(l1_p0),
                                          .byte_offset = 0}},
          }),
      IsOk());
  EXPECT_FALSE(session->GetDoneFuture().IsReady());

  // Completing bundle 10 leaves the session open while bundle 20 is incomplete.
  ASSERT_THAT(
      data_client.PushChunks(
          data_server.address(),
          PushChunksRequest{
              .uuid = 4600,
              .buffer_id = 0,
              .shard_id = 0,
              .chunk_batch_id = 1,
              .chunks = {ScatterChunkSpec{.payload = absl::MakeConstSpan(l0_p1),
                                          .byte_offset = 4}},
          }),
      IsOk());
  EXPECT_FALSE(session->GetDoneFuture().IsReady());

  // Completing bundle 20 completes the session.
  ASSERT_THAT(
      data_client.PushChunks(
          data_server.address(),
          PushChunksRequest{
              .uuid = 4600,
              .buffer_id = 2,
              .shard_id = 0,
              .chunk_batch_id = 0,
              .chunks = {ScatterChunkSpec{.payload = absl::MakeConstSpan(l2_p0),
                                          .byte_offset = 0}},
          }),
      IsOk());

  EXPECT_THAT(session->GetDoneFuture().Await(), IsOk());
  EXPECT_THAT(delegate.ReadHostBuffer(0, 0),
              ElementsAre(1, 2, 3, 4, 5, 6, 7, 8));
  EXPECT_THAT(delegate.ReadHostBuffer(1, 0), ElementsAre(9, 10));
  EXPECT_THAT(delegate.ReadHostBuffer(2, 0), ElementsAre(11, 12, 13));
  {
    absl::MutexLock lock(mu);
    EXPECT_THAT(completed_buffers, ElementsAre(1, 0, 2));
  }

  data_server.Stop();
}

TEST(WeightReceiveSessionTest,
     MultiBundleFailureAndCancellationPropagateToDoneFuture) {
  ::tpu_sync::proto::HostTransferPlan plan;
  plan.set_role(::tpu_sync::proto::PLAN_ROLE_RECV);
  plan.set_host_id(0);
  for (const auto& [bundle_id, tensor_idx] :
       std::vector<std::pair<uint64_t, int32_t>>{{10, 0}, {20, 1}}) {
    auto* t = plan.add_tensors();
    t->set_tensor_index(tensor_idx);
    t->set_staging_format(::tpu_sync::proto::STAGING_FORMAT_ROW_MAJOR_LOGICAL);
    auto* op = t->add_ops();
    op->set_src_host(0);
    op->set_src_local_shard_idx(0);
    auto* dt = op->add_dst_targets();
    dt->set_host(0);
    dt->add_local_shard_indices(0);
    op->mutable_desc()->set_run_bytes(4);
    auto* b = plan.add_bundles();
    b->set_bundle_id(bundle_id);
    b->add_tensor_indices(tensor_idx);
  }
  auto unused_provider = [](uint64_t,
                            uint32_t) -> absl::StatusOr<absl::Span<uint8_t>> {
    return absl::NotFoundError("unused");
  };

  // 1. Completing bundle 10 then cancelling waits for in-flight drain before
  // resolving GetDoneFuture().
  {
    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<::tpu_raiden::TransferSession> session,
        WeightReceiveSession::CreatePushReceiveSession(
            /*uuid=*/4701, plan, /*bundle_ids=*/{}, unused_provider));
    ASSERT_THAT(session->Start(), IsOk());

    ASSERT_THAT(session->OnDataReceived(0, {}, {}), IsOk());
    EXPECT_FALSE(session->GetDoneFuture().IsReady());

    ASSERT_TRUE(session->TryBeginOp());
    session->Finish(absl::CancelledError("aborted"));
    EXPECT_FALSE(session->GetDoneFuture().IsReady());

    session->EndOp();
    EXPECT_TRUE(session->GetDoneFuture().IsReady());
    EXPECT_THAT(session->GetDoneFuture().Await(),
                StatusIs(absl::StatusCode::kCancelled));
  }

  // 2. on_layer_received error on bundle 10 fails the multi-bundle session.
  {
    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<::tpu_raiden::TransferSession> session,
        WeightReceiveSession::CreatePushReceiveSession(
            /*uuid=*/4703, plan, /*bundle_ids=*/{}, unused_provider,
            WeightReceiveSessionOptions{.on_layer_received = [](uint64_t) {
              return absl::InternalError("h2d failed");
            }}));
    ASSERT_THAT(session->Start(), IsOk());
    EXPECT_THAT(session->OnDataReceived(0, {}, {}),
                StatusIs(absl::StatusCode::kInternal));
    EXPECT_THAT(session->GetDoneFuture().Await(),
                StatusIs(absl::StatusCode::kInternal));
  }

  // 3. Early Finish(OkStatus()) before all bundles complete commits OkStatus
  // to both GetDoneFuture() and GetStatus(), ignoring the re-entrant bundle
  // abort notification from JoinFutures.
  {
    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<::tpu_raiden::TransferSession> session,
        WeightReceiveSession::CreatePushReceiveSession(
            /*uuid=*/4704, plan, /*bundle_ids=*/{}, unused_provider));
    ASSERT_THAT(session->Start(), IsOk());

    session->Finish(absl::OkStatus());
    EXPECT_TRUE(session->GetDoneFuture().IsReady());
    EXPECT_THAT(session->GetDoneFuture().Await(), IsOk());
    EXPECT_THAT(session->GetStatus(), IsOk());

    // Subsequent Finish calls after terminal settlement do not mutate status_.
    session->Finish(absl::CancelledError("late cancel"));
    EXPECT_THAT(session->GetStatus(), IsOk());
  }
}

TEST(WeightReceiveSessionTest,
     HostPlanPushReceiveCountsDistinctHostSlotBatchesAndBundles) {
  ::tpu_sync::proto::HostTransferPlan plan;
  plan.set_role(::tpu_sync::proto::PLAN_ROLE_RECV);
  plan.set_host_id(1);

  // Tensor 0: 2 ops from (src_host=0, dst_slot=0) coalesce to 1 batch +
  // 1 op from (src_host=1, dst_slot=0) = 2 batches (replicated across
  // dst slots [0, 2] -> wire delivery on slots[0]=0).
  {
    auto* t = plan.add_tensors();
    t->set_tensor_index(0);
    t->set_staging_format(::tpu_sync::proto::STAGING_FORMAT_ROW_MAJOR_LOGICAL);
    for (int src_slot = 0; src_slot < 2; ++src_slot) {
      auto* op = t->add_ops();
      op->set_src_host(0);
      op->set_src_local_shard_idx(src_slot);
      auto* dt = op->add_dst_targets();
      dt->set_host(1);
      dt->add_local_shard_indices(0);
      dt->add_local_shard_indices(2);
      op->mutable_desc()->set_run_bytes(4);
    }
    auto* op2 = t->add_ops();
    op2->set_src_host(1);
    op2->set_src_local_shard_idx(0);
    auto* dt2 = op2->add_dst_targets();
    dt2->set_host(1);
    dt2->add_local_shard_indices(0);
    dt2->add_local_shard_indices(2);
    op2->mutable_desc()->set_run_bytes(4);
  }
  // Tensor 1 (in bundle 20): 1 batch from (src_host=0, dst_slot=1).
  {
    auto* t = plan.add_tensors();
    t->set_tensor_index(1);
    t->set_staging_format(::tpu_sync::proto::STAGING_FORMAT_ROW_MAJOR_LOGICAL);
    auto* op = t->add_ops();
    op->set_src_host(0);
    op->set_src_local_shard_idx(0);
    auto* dt = op->add_dst_targets();
    dt->set_host(1);
    dt->add_local_shard_indices(1);
    op->mutable_desc()->set_run_bytes(4);
  }
  auto* b10 = plan.add_bundles();
  b10->set_bundle_id(10);
  b10->add_tensor_indices(0);
  auto* b20 = plan.add_bundles();
  b20->set_bundle_id(20);
  b20->add_tensor_indices(1);

  // Select only bundle 10 (Tensor 0, expecting 2 batches). Verify that local
  // replica fanout copies slot 0 -> slot 2 BEFORE on_layer_received fires.
  std::vector<uint8_t> t0_slot0 = {11, 22, 33, 44};
  std::vector<uint8_t> t0_slot2(4, 0);
  std::vector<uint8_t> t1_slot1(4, 0);
  auto host_buffers =
      [&](uint64_t buffer_id,
          uint32_t shard_id) -> absl::StatusOr<absl::Span<uint8_t>> {
    if (buffer_id == 0 && shard_id == 0) return absl::MakeSpan(t0_slot0);
    if (buffer_id == 0 && shard_id == 2) return absl::MakeSpan(t0_slot2);
    if (buffer_id == 1 && shard_id == 1) return absl::MakeSpan(t1_slot1);
    return absl::NotFoundError("unknown host buffer");
  };

  absl::Mutex cb_mu;
  std::vector<uint64_t> completed;
  std::vector<uint8_t> slot2_seen_in_callback;
  const std::vector<uint64_t> only_b10 = {10};
  auto session = WeightReceiveSession::CreatePushReceiveSession(
      /*uuid=*/4900, plan, only_b10, host_buffers,
      WeightReceiveSessionOptions{
          .on_layer_received =
              [&](uint64_t layer_idx) {
                absl::MutexLock lock(cb_mu);
                completed.push_back(layer_idx);
                if (layer_idx == 0) {
                  slot2_seen_in_callback = t0_slot2;
                }
                return absl::OkStatus();
              },
      });
  ASSERT_THAT(session, IsOk());
  ASSERT_THAT((*session)->Start(), IsOk());

  // Unselected Tensor 1 is rejected; Tensor 0 completes after 2 batches and
  // fans out slot 0 -> slot 2 before invoking on_layer_received.
  const int shard0 = 0;
  EXPECT_THAT((*session)->OnDataReceived(1, {}, absl::MakeConstSpan(&shard0, 1)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  ASSERT_THAT((*session)->OnDataReceived(0, {}, absl::MakeConstSpan(&shard0, 1)),
              IsOk());
  EXPECT_FALSE((*session)->GetDoneFuture().IsReady());
  EXPECT_THAT(t0_slot2, ElementsAre(0, 0, 0, 0));
  ASSERT_THAT((*session)->OnDataReceived(0, {}, absl::MakeConstSpan(&shard0, 1)),
              IsOk());
  EXPECT_THAT((*session)->GetDoneFuture().Await(), IsOk());
  {
    absl::MutexLock lock(cb_mu);
    EXPECT_THAT(completed, ElementsAre(0));
    EXPECT_THAT(slot2_seen_in_callback, ElementsAre(11, 22, 33, 44));
  }
  EXPECT_THAT(t0_slot2, ElementsAre(11, 22, 33, 44));

  // Empty 0-piece RECV plan completes immediately on Start().
  ::tpu_sync::proto::HostTransferPlan empty_plan;
  empty_plan.set_role(::tpu_sync::proto::PLAN_ROLE_RECV);
  empty_plan.set_host_id(1);
  auto empty_session = WeightReceiveSession::CreatePushReceiveSession(
      /*uuid=*/4901, empty_plan, /*bundle_ids=*/{}, host_buffers);
  ASSERT_THAT(empty_session, IsOk());
  ASSERT_THAT((*empty_session)->Start(), IsOk());
  EXPECT_THAT((*empty_session)->GetDoneFuture().Await(), IsOk());

  // Validation errors: null provider, wrong role, unknown bundle_id, empty
  // bundle, non-partitioning bundles, invalid/non-ascending/inconsistent
  // local_shard_indices, overlapping replica groups, and size mismatch.
  EXPECT_THAT(WeightReceiveSession::CreatePushReceiveSession(
                  4902, plan, {}, /*host_buffer_provider=*/nullptr),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("HostBufferProvider")));

  ::tpu_sync::proto::HostTransferPlan send_role_plan = plan;
  send_role_plan.set_role(::tpu_sync::proto::PLAN_ROLE_SEND);
  EXPECT_THAT(WeightReceiveSession::CreatePushReceiveSession(
                  4902, send_role_plan, {}, host_buffers),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("PLAN_ROLE_RECV")));
  const std::vector<uint64_t> bad_bundle = {999};
  EXPECT_THAT(WeightReceiveSession::CreatePushReceiveSession(
                  4903, plan, bad_bundle, host_buffers),
              StatusIs(absl::StatusCode::kNotFound));

  ::tpu_sync::proto::HostTransferPlan empty_bundle_plan = plan;
  empty_bundle_plan.add_bundles()->set_bundle_id(30);
  EXPECT_THAT(WeightReceiveSession::CreatePushReceiveSession(
                  4904, empty_bundle_plan, {}, host_buffers),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("non-empty tensor_indices")));

  ::tpu_sync::proto::HostTransferPlan partial_bundle_plan = plan;
  partial_bundle_plan.mutable_bundles()->RemoveLast();  // Drops tensor 1.
  EXPECT_THAT(WeightReceiveSession::CreatePushReceiveSession(
                  4905, partial_bundle_plan, {}, host_buffers),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("partition all tensors")));

  ::tpu_sync::proto::HostTransferPlan bad_order_plan = plan;
  bad_order_plan.mutable_tensors(0)
      ->mutable_ops(0)
      ->mutable_dst_targets(0)
      ->set_local_shard_indices(1, 0);  // Duplicate [0, 0] is not ascending.
  EXPECT_THAT(WeightReceiveSession::CreatePushReceiveSession(
                  4906, bad_order_plan, {}, host_buffers),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("strictly ascending")));

  ::tpu_sync::proto::HostTransferPlan inconsistent_group_plan = plan;
  inconsistent_group_plan.mutable_tensors(0)
      ->mutable_ops(1)
      ->mutable_dst_targets(0)
      ->set_local_shard_indices(1, 3);  // Op 0 has [0, 2], op 1 has [0, 3].
  EXPECT_THAT(WeightReceiveSession::CreatePushReceiveSession(
                  4907, inconsistent_group_plan, {}, host_buffers),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("inconsistent local_shard_indices")));

  ::tpu_sync::proto::HostTransferPlan overlap_group_plan = plan;
  {
    auto* op = overlap_group_plan.mutable_tensors(0)->add_ops();
    op->set_src_host(2);
    op->set_src_local_shard_idx(0);
    auto* dt = op->add_dst_targets();
    dt->set_host(1);
    dt->add_local_shard_indices(2);  // Already secondary in [0, 2].
    op->mutable_desc()->set_run_bytes(4);
  }
  EXPECT_THAT(WeightReceiveSession::CreatePushReceiveSession(
                  4908, overlap_group_plan, {}, host_buffers),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("multiple replica groups")));

  std::vector<uint8_t> wrong_size_slot2(2, 0);
  EXPECT_THAT(
      WeightReceiveSession::CreatePushReceiveSession(
          4909, plan, only_b10,
          [&](uint64_t buffer_id,
              uint32_t shard_id) -> absl::StatusOr<absl::Span<uint8_t>> {
            if (buffer_id == 0 && shard_id == 0) return absl::MakeSpan(t0_slot0);
            if (buffer_id == 0 && shard_id == 2) {
              return absl::MakeSpan(wrong_size_slot2);
            }
            return absl::NotFoundError("unknown");
          }),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("buffer size mismatch")));
}

class FakePullSourceDelegate final : public GrpcTransportDelegate {
 public:
  using BatchKey = std::tuple<uint64_t, uint64_t, uint32_t, uint64_t>;

  struct ChunkEntry {
    std::vector<uint8_t> data;
    uint64_t byte_offset = 0;
  };

  void AddBatch(uint64_t uuid, uint64_t buffer_id, uint32_t shard_id,
                uint64_t chunk_batch_id, std::vector<ChunkEntry> chunks) {
    absl::MutexLock lock(mu_);
    batches_[BatchKey{uuid, buffer_id, shard_id, chunk_batch_id}] =
        std::move(chunks);
  }

  std::vector<PullChunksRequest> recorded_requests() const {
    absl::MutexLock lock(mu_);
    return recorded_requests_;
  }

  absl::StatusOr<absl::Span<uint8_t>> GetHostBuffer(
      uint64_t /*buffer_id*/, uint32_t /*shard_id*/) override {
    return absl::UnimplementedError("Push not used");
  }

  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> GetSession(
      uint64_t /*uuid*/) const override {
    return absl::NotFoundError("No active session");
  }

  absl::Status OnPushChunks(uint64_t /*uuid*/, uint64_t /*buffer_id*/,
                            uint32_t /*shard_id*/,
                            uint64_t /*chunk_batch_id*/) override {
    return absl::UnimplementedError("Push not used");
  }

  absl::StatusOr<PullChunksResponse> OnPullChunks(
      const PullChunksRequest& request) override {
    absl::MutexLock lock(mu_);
    recorded_requests_.push_back(request);
    auto it = batches_.find(BatchKey{request.uuid, request.buffer_id,
                                     request.shard_id, request.chunk_batch_id});
    if (it == batches_.end()) {
      return absl::NotFoundError(absl::StrCat(
          "No batch for uuid=", request.uuid, ", buffer_id=", request.buffer_id,
          ", shard_id=", request.shard_id,
          ", chunk_batch_id=", request.chunk_batch_id));
    }
    PullChunksResponse resp;
    resp.chunks.reserve(it->second.size());
    for (const ChunkEntry& entry : it->second) {
      resp.chunks.push_back(ScatterChunkSpec{
          .payload = absl::MakeConstSpan(entry.data),
          .byte_offset = entry.byte_offset,
      });
    }
    return resp;
  }

 private:
  mutable absl::Mutex mu_;
  absl::flat_hash_map<BatchKey, std::vector<ChunkEntry>> batches_
      ABSL_GUARDED_BY(mu_);
  std::vector<PullChunksRequest> recorded_requests_ ABSL_GUARDED_BY(mu_);
};

TEST(WeightReceiveSessionTest,
     PullReceiveSessionPullsMultiHostBatchesWithPeerCachingAndLocalFanout) {
  constexpr uint64_t kUuid = 5001;
  constexpr int32_t kDstHost = 2;

  // Source host 0 and source host 1 gRPC data servers.
  FakePullSourceDelegate src0_delegate;
  src0_delegate.AddBatch(kUuid, /*buffer_id=*/0, /*shard_id=*/0,
                         /*chunk_batch_id=*/kDstHost,
                         {{.data = {1, 2, 3, 4}, .byte_offset = 0}});
  src0_delegate.AddBatch(kUuid, /*buffer_id=*/1, /*shard_id=*/0,
                         /*chunk_batch_id=*/kDstHost,
                         {{.data = {10, 20}, .byte_offset = 0},
                          {.data = {30, 40}, .byte_offset = 2}});
  src0_delegate.AddBatch(kUuid, /*buffer_id=*/2, /*shard_id=*/0,
                         /*chunk_batch_id=*/kDstHost,
                         {{.data = {99, 98}, .byte_offset = 0}});
  GrpcTransportServer src0_server(&src0_delegate);
  ASSERT_THAT(src0_server.Start(0), IsOkAndHolds(Gt(0)));

  FakePullSourceDelegate src1_delegate;
  src1_delegate.AddBatch(kUuid, /*buffer_id=*/0, /*shard_id=*/0,
                         /*chunk_batch_id=*/kDstHost,
                         {{.data = {5, 6, 7, 8}, .byte_offset = 4}});
  GrpcTransportServer src1_server(&src1_delegate);
  ASSERT_THAT(src1_server.Start(0), IsOkAndHolds(Gt(0)));

  // Two separate ControlPipe bundle controllers (one per source-host shard set)
  // so neither WeightBundleRegistry nor GetAvailablePeersRequest carries
  // src_host.
  WeightBundleRegistry registry0;
  ASSERT_THAT(registry0.PublishBundles(kUuid, {10, 20}, src0_server.address()),
              IsOk());
  WeightBundleRegistry registry1;
  ASSERT_THAT(registry1.PublishBundles(kUuid, {10}, src1_server.address()),
              IsOk());

  absl::Mutex rpc_mu;
  absl::flat_hash_map<std::pair<int, uint64_t>, int> peer_rpc_counts;

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<ControlPipe> ctrl0_pipe,
                       CreateGrpcControlPipe());
  ctrl0_pipe->server()
      ->dispatcher()
      .RegisterHandler<::tpu_sync::proto::GetAvailablePeersRequest>(
          [&](const ControlContext&,
              const ::tpu_sync::proto::GetAvailablePeersRequest& req)
              -> absl::StatusOr<::tpu_sync::proto::GetAvailablePeersResponse> {
            {
              absl::MutexLock lock(rpc_mu);
              ++peer_rpc_counts[{0, req.bundle_id()}];
            }
            ABSL_ASSIGN_OR_RETURN(
                std::vector<std::string> peers,
                registry0.GetAvailablePeers(req.uuid(), req.bundle_id()));
            ::tpu_sync::proto::GetAvailablePeersResponse resp;
            for (const std::string& peer : peers) {
              resp.add_peer_endpoints(peer);
            }
            return resp;
          });
  TF_ASSERT_OK_AND_ASSIGN(int ctrl0_port, ctrl0_pipe->server()->Start(0));
  const std::string ctrl0_addr = absl::StrCat("127.0.0.1:", ctrl0_port);

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<ControlPipe> ctrl1_pipe,
                       CreateGrpcControlPipe());
  ctrl1_pipe->server()
      ->dispatcher()
      .RegisterHandler<::tpu_sync::proto::GetAvailablePeersRequest>(
          [&](const ControlContext&,
              const ::tpu_sync::proto::GetAvailablePeersRequest& req)
              -> absl::StatusOr<::tpu_sync::proto::GetAvailablePeersResponse> {
            {
              absl::MutexLock lock(rpc_mu);
              ++peer_rpc_counts[{1, req.bundle_id()}];
            }
            ABSL_ASSIGN_OR_RETURN(
                std::vector<std::string> peers,
                registry1.GetAvailablePeers(req.uuid(), req.bundle_id()));
            ::tpu_sync::proto::GetAvailablePeersResponse resp;
            for (const std::string& peer : peers) {
              resp.add_peer_endpoints(peer);
            }
            return resp;
          });
  TF_ASSERT_OK_AND_ASSIGN(int ctrl1_port, ctrl1_pipe->server()->Start(0));
  const std::string ctrl1_addr = absl::StrCat("127.0.0.1:", ctrl1_port);

  // Plan:
  // - bundle 10: tensor 0 (from src_host=0 AND src_host=1 -> primary slot 0,
  //   local fanout to secondary slot 2), tensor 1 (from src_host=0 -> slot 0).
  // - bundle 20: tensor 2 (from src_host=0 -> slot 0).
  ::tpu_sync::proto::HostTransferPlan plan;
  plan.set_role(::tpu_sync::proto::PLAN_ROLE_RECV);
  plan.set_host_id(kDstHost);
  {
    auto* t0 = plan.add_tensors();
    t0->set_tensor_index(0);
    auto* op0 = t0->add_ops();
    op0->set_src_host(0);
    op0->set_src_local_shard_idx(0);
    auto* dt0 = op0->add_dst_targets();
    dt0->set_host(kDstHost);
    dt0->add_local_shard_indices(0);
    dt0->add_local_shard_indices(2);
    op0->mutable_desc()->set_run_bytes(4);

    auto* op1 = t0->add_ops();
    op1->set_src_host(1);
    op1->set_src_local_shard_idx(0);
    auto* dt1 = op1->add_dst_targets();
    dt1->set_host(kDstHost);
    dt1->add_local_shard_indices(0);
    dt1->add_local_shard_indices(2);
    op1->mutable_desc()->set_dst_byte_offset(4);
    op1->mutable_desc()->set_run_bytes(4);
  }
  {
    auto* t1 = plan.add_tensors();
    t1->set_tensor_index(1);
    auto* op = t1->add_ops();
    op->set_src_host(0);
    op->set_src_local_shard_idx(0);
    auto* dt = op->add_dst_targets();
    dt->set_host(kDstHost);
    dt->add_local_shard_indices(0);
    op->mutable_desc()->set_run_bytes(4);
  }
  {
    auto* t2 = plan.add_tensors();
    t2->set_tensor_index(2);
    auto* op = t2->add_ops();
    op->set_src_host(0);
    op->set_src_local_shard_idx(0);
    auto* dt = op->add_dst_targets();
    dt->set_host(kDstHost);
    dt->add_local_shard_indices(0);
    op->mutable_desc()->set_run_bytes(2);
  }
  {
    auto* b10 = plan.add_bundles();
    b10->set_bundle_id(10);
    b10->add_tensor_indices(0);
    b10->add_tensor_indices(1);
    auto* b20 = plan.add_bundles();
    b20->set_bundle_id(20);
    b20->add_tensor_indices(2);
  }

  std::vector<uint8_t> t0_slot0(8, 0);
  std::vector<uint8_t> t0_slot2(8, 0);
  std::vector<uint8_t> t1_slot0(4, 0);
  std::vector<uint8_t> t2_slot0(2, 0);
  auto host_buffers =
      [&](uint64_t buffer_id,
          uint32_t shard_id) -> absl::StatusOr<absl::Span<uint8_t>> {
    if (buffer_id == 0 && shard_id == 0) return absl::MakeSpan(t0_slot0);
    if (buffer_id == 0 && shard_id == 2) return absl::MakeSpan(t0_slot2);
    if (buffer_id == 1 && shard_id == 0) return absl::MakeSpan(t1_slot0);
    if (buffer_id == 2 && shard_id == 0) return absl::MakeSpan(t2_slot0);
    return absl::NotFoundError("unknown buffer/shard");
  };

  absl::Mutex cb_mu;
  std::vector<uint64_t> completed_tensors;
  std::vector<uint8_t> slot2_seen_in_callback;

  GrpcTransportClient client;
  WeightReceiveSessionOptions options;
  options.control_pipe = ctrl0_pipe.get();
  // Bundle 20 uses the bundle_controllers fallback; bundle 10 overrides per
  // (bundle_id, src_host) via src_host_bundle_controllers.
  options.bundle_controllers = {{20, ctrl0_addr}};
  options.src_host_bundle_controllers = {{{10, 0}, ctrl0_addr},
                                         {{10, 1}, ctrl1_addr}};
  options.max_concurrency = 4;
  options.on_layer_received = [&](uint64_t tensor_idx) {
    absl::MutexLock lock(cb_mu);
    completed_tensors.push_back(tensor_idx);
    if (tensor_idx == 0) {
      slot2_seen_in_callback = t0_slot2;
    }
    return absl::OkStatus();
  };

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<::tpu_raiden::TransferSession> session,
                       WeightReceiveSession::CreatePullReceiveSession(
                           &client, kUuid, plan, /*bundle_ids=*/{},
                           host_buffers, std::move(options)));
  EXPECT_FALSE(session->TryBeginOp());
  ASSERT_THAT(session->Start(), IsOk());
  EXPECT_THAT(session->GetDoneFuture().Await(), IsOk());

  // Verify delivered data and primary -> secondary local fanout before
  // on_layer_received ran.
  EXPECT_THAT(t0_slot0, ElementsAre(1, 2, 3, 4, 5, 6, 7, 8));
  EXPECT_THAT(t0_slot2, ElementsAre(1, 2, 3, 4, 5, 6, 7, 8));
  EXPECT_THAT(t1_slot0, ElementsAre(10, 20, 30, 40));
  EXPECT_THAT(t2_slot0, ElementsAre(99, 98));
  {
    absl::MutexLock lock(cb_mu);
    EXPECT_THAT(completed_tensors, UnorderedElementsAre(0, 1, 2));
    EXPECT_THAT(slot2_seen_in_callback, ElementsAre(1, 2, 3, 4, 5, 6, 7, 8));
  }

  // Single-flight peer cache: bundle 10 had 2 tasks routed to ctrl0 (tensor 0
  // and tensor 1), yet GetAvailablePeers is invoked only once per
  // (controller, bundle_id).
  {
    absl::MutexLock lock(rpc_mu);
    EXPECT_EQ(peer_rpc_counts.at({0, 10}), 1);
    EXPECT_EQ(peer_rpc_counts.at({1, 10}), 1);
    EXPECT_EQ(peer_rpc_counts.at({0, 20}), 1);
    EXPECT_EQ(peer_rpc_counts.size(), 3);
  }

  // Verify chunk_batch_id == kDstHost was sent on every PullChunksRequest.
  const std::vector<PullChunksRequest> src0_reqs =
      src0_delegate.recorded_requests();
  EXPECT_EQ(src0_reqs.size(), 3);
  for (const PullChunksRequest& req : src0_reqs) {
    EXPECT_EQ(req.uuid, kUuid);
    EXPECT_EQ(req.chunk_batch_id, static_cast<uint64_t>(kDstHost));
  }
  const std::vector<PullChunksRequest> src1_reqs =
      src1_delegate.recorded_requests();
  ASSERT_EQ(src1_reqs.size(), 1);
  EXPECT_EQ(src1_reqs[0].uuid, kUuid);
  EXPECT_EQ(src1_reqs[0].buffer_id, 0);
  EXPECT_EQ(src1_reqs[0].shard_id, 0);
  EXPECT_EQ(src1_reqs[0].chunk_batch_id, static_cast<uint64_t>(kDstHost));

  ctrl0_pipe->server()->Stop();
  ctrl1_pipe->server()->Stop();
  src0_server.Stop();
  src1_server.Stop();
}

TEST(WeightReceiveSessionTest,
     PullReceiveSessionRetriesNotFoundUntilBundlePublished) {
  constexpr uint64_t kUuid = 5002;
  constexpr int32_t kDstHost = 1;

  FakePullSourceDelegate src_delegate;
  src_delegate.AddBatch(kUuid, /*buffer_id=*/0, /*shard_id=*/0,
                        /*chunk_batch_id=*/kDstHost,
                        {{.data = {42, 43, 44, 45}, .byte_offset = 0}});
  GrpcTransportServer src_server(&src_delegate);
  ASSERT_THAT(src_server.Start(0), IsOkAndHolds(Gt(0)));

  WeightBundleRegistry registry;
  absl::Mutex rpc_mu;
  int peer_rpc_calls = 0;

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<ControlPipe> control_pipe,
                       CreateGrpcControlPipe());
  control_pipe->server()
      ->dispatcher()
      .RegisterHandler<::tpu_sync::proto::GetAvailablePeersRequest>(
          [&](const ControlContext&,
              const ::tpu_sync::proto::GetAvailablePeersRequest& req)
              -> absl::StatusOr<::tpu_sync::proto::GetAvailablePeersResponse> {
            {
              absl::MutexLock lock(rpc_mu);
              ++peer_rpc_calls;
            }
            ABSL_ASSIGN_OR_RETURN(
                std::vector<std::string> peers,
                registry.GetAvailablePeers(req.uuid(), req.bundle_id()));
            ::tpu_sync::proto::GetAvailablePeersResponse resp;
            for (const std::string& peer : peers) {
              resp.add_peer_endpoints(peer);
            }
            return resp;
          });
  TF_ASSERT_OK_AND_ASSIGN(int control_port, control_pipe->server()->Start(0));
  const std::string controller_addr = absl::StrCat("127.0.0.1:", control_port);

  ::tpu_sync::proto::HostTransferPlan plan;
  plan.set_role(::tpu_sync::proto::PLAN_ROLE_RECV);
  plan.set_host_id(kDstHost);
  auto* t0 = plan.add_tensors();
  t0->set_tensor_index(0);
  auto* op = t0->add_ops();
  op->set_src_host(0);
  op->set_src_local_shard_idx(0);
  auto* dt = op->add_dst_targets();
  dt->set_host(kDstHost);
  dt->add_local_shard_indices(0);
  op->mutable_desc()->set_run_bytes(4);

  std::vector<uint8_t> dst_buf(4, 0);
  GrpcTransportClient client;
  WeightReceiveSessionOptions options;
  options.control_pipe = control_pipe.get();
  options.bundle_controllers = {{0, controller_addr}};
  options.deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(10);

  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> session,
      WeightReceiveSession::CreatePullReceiveSession(
          &client, kUuid, plan, /*bundle_ids=*/{},
          [&](uint64_t, uint32_t) -> absl::StatusOr<absl::Span<uint8_t>> {
            return absl::MakeSpan(dst_buf);
          },
          std::move(options)));
  ASSERT_THAT(session->Start(), IsOk());

  // Wait for at least one NotFound retry before publishing the bundle.
  {
    absl::MutexLock lock(rpc_mu);
    auto has_retried = [&]() ABSL_EXCLUSIVE_LOCKS_REQUIRED(rpc_mu) {
      return peer_rpc_calls >= 2;
    };
    ASSERT_TRUE(rpc_mu.AwaitWithTimeout(absl::Condition(&has_retried),
                                        absl::Seconds(5)));
  }
  EXPECT_FALSE(session->GetDoneFuture().IsReady());

  ASSERT_THAT(registry.PublishBundles(kUuid, {0}, src_server.address()),
              IsOk());
  EXPECT_THAT(session->GetDoneFuture().Await(), IsOk());
  EXPECT_THAT(dst_buf, ElementsAre(42, 43, 44, 45));

  control_pipe->server()->Stop();
  src_server.Stop();
}

TEST(WeightReceiveSessionTest, PullReceiveSessionValidationAndEmptyPlan) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<ControlPipe> control_pipe,
                       CreateGrpcControlPipe());
  control_pipe->server()
      ->dispatcher()
      .RegisterHandler<::tpu_sync::proto::GetAvailablePeersRequest>(
          [](const ControlContext&,
             const ::tpu_sync::proto::GetAvailablePeersRequest&)
              -> absl::StatusOr<::tpu_sync::proto::GetAvailablePeersResponse> {
            return absl::NotFoundError("not published");
          });
  TF_ASSERT_OK_AND_ASSIGN(int control_port, control_pipe->server()->Start(0));
  const std::string controller_addr = absl::StrCat("127.0.0.1:", control_port);

  ::tpu_sync::proto::HostTransferPlan plan;
  plan.set_role(::tpu_sync::proto::PLAN_ROLE_RECV);
  plan.set_host_id(0);
  auto* t0 = plan.add_tensors();
  t0->set_tensor_index(0);
  auto* op = t0->add_ops();
  op->set_src_host(0);
  op->set_src_local_shard_idx(0);
  auto* dt = op->add_dst_targets();
  dt->set_host(0);
  dt->add_local_shard_indices(0);
  op->mutable_desc()->set_run_bytes(4);
  auto* b10 = plan.add_bundles();
  b10->set_bundle_id(10);
  b10->add_tensor_indices(0);

  std::vector<uint8_t> dst_buf(4, 0);
  auto host_buffers = [&](uint64_t,
                          uint32_t) -> absl::StatusOr<absl::Span<uint8_t>> {
    return absl::MakeSpan(dst_buf);
  };
  GrpcTransportClient client;

  auto make_options = [&]() {
    WeightReceiveSessionOptions opts;
    opts.control_pipe = control_pipe.get();
    opts.bundle_controllers = {{10, controller_addr}};
    return opts;
  };

  // Empty 0-piece RECV plan completes immediately on Start().
  ::tpu_sync::proto::HostTransferPlan empty_plan;
  empty_plan.set_role(::tpu_sync::proto::PLAN_ROLE_RECV);
  empty_plan.set_host_id(0);
  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> empty_session,
      WeightReceiveSession::CreatePullReceiveSession(
          &client, /*uuid=*/5010, empty_plan, /*bundle_ids=*/{}, host_buffers,
          make_options()));
  ASSERT_THAT(empty_session->Start(), IsOk());
  EXPECT_THAT(empty_session->GetDoneFuture().Await(), IsOk());

  // Validation errors.
  EXPECT_THAT(
      WeightReceiveSession::CreatePullReceiveSession(
          /*client=*/nullptr, 5011, plan, {}, host_buffers, make_options()),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("GrpcTransportClient")));
  EXPECT_THAT(
      WeightReceiveSession::CreatePullReceiveSession(
          &client, /*uuid=*/0, plan, {}, host_buffers, make_options()),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("positive uuid")));
  {
    WeightReceiveSessionOptions opts = make_options();
    opts.control_pipe = nullptr;
    EXPECT_THAT(
        WeightReceiveSession::CreatePullReceiveSession(
            &client, 5011, plan, {}, host_buffers, std::move(opts)),
        StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("ControlPipe")));
  }
  {
    WeightReceiveSessionOptions opts = make_options();
    opts.bundle_controllers.clear();
    EXPECT_THAT(WeightReceiveSession::CreatePullReceiveSession(
                    &client, 5011, plan, {}, host_buffers, std::move(opts)),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("bundle_controllers")));
  }
  {
    WeightReceiveSessionOptions opts = make_options();
    opts.bundle_controllers = {{10, ""}};
    EXPECT_THAT(
        WeightReceiveSession::CreatePullReceiveSession(
            &client, 5011, plan, {}, host_buffers, std::move(opts)),
        StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("non-empty")));
  }
  {
    WeightReceiveSessionOptions opts = make_options();
    opts.bundle_controllers = {{99, controller_addr}};
    EXPECT_THAT(WeightReceiveSession::CreatePullReceiveSession(
                    &client, 5011, plan, {}, host_buffers, std::move(opts)),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("bundle_id=10")));
  }
  {
    WeightReceiveSessionOptions opts = make_options();
    opts.src_host_bundle_controllers = {{{10, -1}, controller_addr}};
    EXPECT_THAT(WeightReceiveSession::CreatePullReceiveSession(
                    &client, 5011, plan, {}, host_buffers, std::move(opts)),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("non-negative")));
  }
  {
    WeightReceiveSessionOptions opts = make_options();
    opts.src_host_bundle_controllers = {{{10, 0}, ""}};
    EXPECT_THAT(
        WeightReceiveSession::CreatePullReceiveSession(
            &client, 5011, plan, {}, host_buffers, std::move(opts)),
        StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("non-empty")));
  }
  {
    WeightReceiveSessionOptions opts = make_options();
    opts.max_concurrency = -1;
    EXPECT_THAT(WeightReceiveSession::CreatePullReceiveSession(
                    &client, 5011, plan, {}, host_buffers, std::move(opts)),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("max_concurrency")));
  }

  // Deadline exceeded while retrying NotFound during peer discovery.
  {
    WeightReceiveSessionOptions opts = make_options();
    opts.deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<::tpu_raiden::TransferSession> timeout_session,
        WeightReceiveSession::CreatePullReceiveSession(
            &client, 5012, plan, {}, host_buffers, std::move(opts)));
    ASSERT_THAT(timeout_session->Start(), IsOk());
    EXPECT_THAT(timeout_session->GetDoneFuture().Await(),
                StatusIs(absl::StatusCode::kDeadlineExceeded,
                         HasSubstr("PullReceiveSession")));
  }

  control_pipe->server()->Stop();
}

TEST(WeightReceiveSessionTest,
     PullReceiveSessionFailureDoesNotDuplicateInFlightPeerDiscovery) {
  constexpr uint64_t kUuid = 5020;

  absl::Mutex rpc_mu;
  int peer_rpc_calls = 0;

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<ControlPipe> control_pipe,
                       CreateGrpcControlPipe());
  control_pipe->server()
      ->dispatcher()
      .RegisterHandler<::tpu_sync::proto::GetAvailablePeersRequest>(
          [&](const ControlContext&,
              const ::tpu_sync::proto::GetAvailablePeersRequest&)
              -> absl::StatusOr<::tpu_sync::proto::GetAvailablePeersResponse> {
            absl::MutexLock lock(rpc_mu);
            ++peer_rpc_calls;
            // Hold briefly so sibling worker threads block on peer_inflight_.
            auto never = []() { return false; };
            rpc_mu.AwaitWithTimeout(absl::Condition(&never),
                                    absl::Milliseconds(30));
            return absl::PermissionDeniedError("denied");
          });
  TF_ASSERT_OK_AND_ASSIGN(int control_port, control_pipe->server()->Start(0));
  const std::string controller_addr = absl::StrCat("127.0.0.1:", control_port);

  // 4 tensors in the same bundle with concurrency 4 so 3 workers wait on the
  // single in-flight GetAvailablePeers RPC.
  ::tpu_sync::proto::HostTransferPlan plan;
  plan.set_role(::tpu_sync::proto::PLAN_ROLE_RECV);
  plan.set_host_id(0);
  auto* b10 = plan.add_bundles();
  b10->set_bundle_id(10);
  for (int t = 0; t < 4; ++t) {
    auto* tensor = plan.add_tensors();
    tensor->set_tensor_index(t);
    auto* op = tensor->add_ops();
    op->set_src_host(0);
    op->set_src_local_shard_idx(0);
    auto* dt = op->add_dst_targets();
    dt->set_host(0);
    dt->add_local_shard_indices(0);
    op->mutable_desc()->set_run_bytes(4);
    b10->add_tensor_indices(t);
  }

  std::vector<uint8_t> dst_buf(4, 0);
  GrpcTransportClient client;
  WeightReceiveSessionOptions options;
  options.control_pipe = control_pipe.get();
  options.bundle_controllers = {{10, controller_addr}};
  options.max_concurrency = 4;

  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> session,
      WeightReceiveSession::CreatePullReceiveSession(
          &client, kUuid, plan, /*bundle_ids=*/{},
          [&](uint64_t, uint32_t) -> absl::StatusOr<absl::Span<uint8_t>> {
            return absl::MakeSpan(dst_buf);
          },
          std::move(options)));
  ASSERT_THAT(session->Start(), IsOk());
  EXPECT_THAT(
      session->GetDoneFuture().Await(),
      StatusIs(absl::StatusCode::kPermissionDenied, HasSubstr("denied")));

  {
    absl::MutexLock lock(rpc_mu);
    EXPECT_EQ(peer_rpc_calls, 1);
  }

  control_pipe->server()->Stop();
}

}  // namespace
}  // namespace tpu_raiden::weight_sync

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

#include "tpu_sync/weight_sync/weight_grpc_transport_delegate.h"

#include <chrono>  // NOLINT(build/c++11)
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "xla/tsl/platform/statusor.h"  // IWYU pragma: keep
#include "tpu_sync/proto/transfer_plan.pb.h"
#include "tpu_sync/proto/weight_transfer_service.pb.h"
#include "tpu_sync/transport/transfer_session.h"
#include "tpu_sync/weight_sync/lib/grpc_transport_client.h"
#include "tpu_sync/weight_sync/lib/grpc_transport_service.h"
#include "tpu_sync/weight_sync/lib/grpc_transport_types.h"
#include "tpu_sync/weight_sync/weight_receive_session.h"
#include "tpu_sync/weight_sync/weight_send_session.h"

namespace tpu_raiden::weight_sync {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::Gt;
using ::testing::UnorderedElementsAre;

using BufferShardKey = std::pair<uint64_t, uint32_t>;

::tpu_sync::proto::JobEntityProto MakeSingleHostJob(
    const std::string& job_id, const std::string& data_endpoint) {
  ::tpu_sync::proto::JobEntityProto job;
  job.set_job_id(job_id);
  auto* worker = job.add_workers();
  auto* device = worker->add_devices();
  device->set_device_id(0);
  device->add_data_endpoints(data_endpoint);
  return job;
}

::tpu_sync::proto::HostTransferPlan MakeSingleTensorPlan(
    ::tpu_sync::proto::PlanRole role, int64_t size_bytes) {
  ::tpu_sync::proto::HostTransferPlan plan;
  plan.set_role(role);
  plan.set_host_id(0);
  auto* tensor = plan.add_tensors();
  tensor->set_tensor_index(0);
  tensor->set_staging_format(
      ::tpu_sync::proto::STAGING_FORMAT_ROW_MAJOR_LOGICAL);
  auto* op = tensor->add_ops();
  op->set_src_host(0);
  op->set_src_local_shard_idx(0);
  auto* target = op->add_dst_targets();
  target->set_host(0);
  target->add_local_shard_indices(0);
  op->mutable_desc()->set_src_byte_offset(0);
  op->mutable_desc()->set_dst_byte_offset(0);
  op->mutable_desc()->set_run_bytes(size_bytes);
  return plan;
}

::tpu_sync::proto::HostTransferPlan MakeTwoLayerPlan(
    ::tpu_sync::proto::PlanRole role) {
  ::tpu_sync::proto::HostTransferPlan plan;
  plan.set_role(role);
  plan.set_host_id(0);
  {
    auto* tensor = plan.add_tensors();
    tensor->set_tensor_index(0);
    tensor->set_staging_format(
        ::tpu_sync::proto::STAGING_FORMAT_ROW_MAJOR_LOGICAL);
    {
      auto* op = tensor->add_ops();
      op->set_src_host(0);
      op->set_src_local_shard_idx(0);
      auto* target = op->add_dst_targets();
      target->set_host(0);
      target->add_local_shard_indices(0);
      op->mutable_desc()->set_src_byte_offset(0);
      op->mutable_desc()->set_dst_byte_offset(0);
      op->mutable_desc()->set_run_bytes(4);
    }
    {
      auto* op = tensor->add_ops();
      op->set_src_host(0);
      op->set_src_local_shard_idx(1);
      auto* target = op->add_dst_targets();
      target->set_host(0);
      target->add_local_shard_indices(0);
      op->mutable_desc()->set_src_byte_offset(0);
      op->mutable_desc()->set_dst_byte_offset(4);
      op->mutable_desc()->set_run_bytes(4);
    }
  }
  {
    auto* tensor = plan.add_tensors();
    tensor->set_tensor_index(1);
    tensor->set_staging_format(
        ::tpu_sync::proto::STAGING_FORMAT_ROW_MAJOR_LOGICAL);
    auto* op = tensor->add_ops();
    op->set_src_host(0);
    op->set_src_local_shard_idx(0);
    auto* target = op->add_dst_targets();
    target->set_host(0);
    target->add_local_shard_indices(0);
    op->mutable_desc()->set_src_byte_offset(0);
    op->mutable_desc()->set_dst_byte_offset(1);
    op->mutable_desc()->set_run_bytes(4);
  }
  return plan;
}

TEST(WeightGrpcTransportDelegateTest, PushEndToEndWithServerAndSessions) {
  absl::Mutex buf_mu;
  absl::flat_hash_map<BufferShardKey, std::vector<uint8_t>> dst_buffers;
  dst_buffers[BufferShardKey{0, 0}] = std::vector<uint8_t>(8, 0);
  dst_buffers[BufferShardKey{1, 0}] = std::vector<uint8_t>(6, 0);

  auto dst_provider =
      [&](uint64_t buffer_id,
          uint32_t shard_id) -> absl::StatusOr<absl::Span<uint8_t>> {
    absl::MutexLock lock(buf_mu);
    auto it = dst_buffers.find(BufferShardKey{buffer_id, shard_id});
    if (it == dst_buffers.end()) {
      return absl::NotFoundError(
          absl::StrCat("Missing buffer ", buffer_id, " shard ", shard_id));
    }
    return absl::MakeSpan(it->second);
  };
  WeightGrpcTransportDelegate delegate(dst_provider);

  GrpcTransportServer server(&delegate);
  ASSERT_THAT(server.Start(0), IsOkAndHolds(Gt(0)));
  GrpcTransportClient client;

  absl::Mutex cb_mu;
  std::vector<uint64_t> completed_layers;

  WeightReceiveSessionOptions recv_options;
  recv_options.on_layer_received = [&](uint64_t layer_idx) {
    absl::MutexLock lock(cb_mu);
    completed_layers.push_back(layer_idx);
    return absl::OkStatus();
  };
  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> recv_session,
      WeightReceiveSession::CreatePushReceiveSession(
          /*uuid=*/101, MakeTwoLayerPlan(::tpu_sync::proto::PLAN_ROLE_RECV),
          /*bundle_ids=*/{}, dst_provider, std::move(recv_options)));

  ABSL_ASSERT_OK(delegate.RegisterSession(101, recv_session));
  ABSL_ASSERT_OK(recv_session->Start());

  const std::vector<uint8_t> src_l0_s0 = {1, 2, 3, 4};
  const std::vector<uint8_t> src_l0_s1 = {5, 6, 7, 8};
  const std::vector<uint8_t> src_l1_s0 = {10, 20, 30, 40};

  auto src_provider =
      [&](uint64_t buffer_id,
          uint32_t shard_id) -> absl::StatusOr<absl::Span<const uint8_t>> {
    if (buffer_id == 0 && shard_id == 0) return absl::MakeConstSpan(src_l0_s0);
    if (buffer_id == 0 && shard_id == 1) return absl::MakeConstSpan(src_l0_s1);
    if (buffer_id == 1 && shard_id == 0) return absl::MakeConstSpan(src_l1_s0);
    return absl::NotFoundError("Unknown source buffer");
  };

  auto send_plan = std::make_shared<::tpu_sync::proto::HostTransferPlan>(
      MakeTwoLayerPlan(::tpu_sync::proto::PLAN_ROLE_SEND));
  const std::vector<::tpu_sync::proto::JobEntityProto> dst_jobs = {
      MakeSingleHostJob("sampler-0", server.address()),
  };
  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> send_session,
      WeightSendSession::CreatePushSendSession(
          &client, /*uuid=*/101, send_plan, /*bundle_ids=*/{}, dst_jobs,
          src_provider, WeightSendSessionOptions{.max_concurrency = 2}));

  ABSL_ASSERT_OK(send_session->Start());
  ABSL_EXPECT_OK(send_session->GetDoneFuture().Await());
  ABSL_EXPECT_OK(recv_session->GetDoneFuture().Await());

  EXPECT_THAT((dst_buffers[BufferShardKey{0, 0}]),
              ElementsAre(1, 2, 3, 4, 5, 6, 7, 8));
  EXPECT_THAT((dst_buffers[BufferShardKey{1, 0}]),
              ElementsAre(0, 10, 20, 30, 40, 0));
  {
    absl::MutexLock lock(cb_mu);
    EXPECT_THAT(completed_layers, UnorderedElementsAre(0, 1));
  }

  ABSL_EXPECT_OK(delegate.UnregisterSession(101));
  EXPECT_THAT(delegate.UnregisterSession(101),
              StatusIs(absl::StatusCode::kNotFound));
  server.Stop();
}

class FakePullSendSession : public WeightSendSession {
 public:
  FakePullSendSession(uint64_t uuid, std::shared_ptr<std::vector<uint8_t>> src)
      : WeightSendSession(uuid, std::chrono::steady_clock::time_point::max(),
                          src),
        src_(std::move(src)) {}

  absl::Status Start() override { return MarkStarted(); }

  absl::StatusOr<PullChunksResponse> OnPullChunks(
      const PullChunksRequest& request) override {
    if (request.uuid != uuid_) {
      return absl::InvalidArgumentError("uuid mismatch");
    }
    PullChunksResponse resp;
    resp.chunks.push_back(ScatterChunkSpec{
        .payload = absl::MakeConstSpan(*src_),
        .byte_offset = 0,
    });
    resp.owner = src_;
    return resp;
  }

 private:
  std::shared_ptr<std::vector<uint8_t>> src_;
};

TEST(WeightGrpcTransportDelegateTest, PullEndToEndWithServerAndSessions) {
  WeightGrpcTransportDelegate delegate(
      [](uint64_t, uint32_t) -> absl::StatusOr<absl::Span<uint8_t>> {
        return absl::NotFoundError("unused");
      });

  GrpcTransportServer server(&delegate);
  ASSERT_THAT(server.Start(0), IsOkAndHolds(Gt(0)));
  GrpcTransportClient client;

  auto src = std::make_shared<std::vector<uint8_t>>(
      std::vector<uint8_t>{11, 22, 33, 44});
  auto send_session = std::make_shared<FakePullSendSession>(/*uuid=*/202, src);

  ABSL_ASSERT_OK(delegate.RegisterSession(202, send_session));
  ABSL_ASSERT_OK(send_session->Start());

  std::vector<uint8_t> dst(4, 0);
  ABSL_EXPECT_OK(client.PullChunks(server.address(),
                                   PullChunksRequest{
                                       .uuid = 202,
                                       .buffer_id = 0,
                                       .shard_id = 0,
                                   },
                                   absl::MakeSpan(dst)));
  EXPECT_THAT(dst, ElementsAre(11, 22, 33, 44));

  send_session->Finish(absl::OkStatus());
  ABSL_EXPECT_OK(delegate.UnregisterSession(202));
  EXPECT_THAT(delegate.GetSession(202), StatusIs(absl::StatusCode::kNotFound));
  server.Stop();
}

TEST(WeightGrpcTransportDelegateTest, RegistrationAndErrorHandling) {
  WeightGrpcTransportDelegate empty_provider_delegate(nullptr);
  EXPECT_THAT(empty_provider_delegate.GetHostBuffer(0, 0),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(empty_provider_delegate.GetSession(1),
              StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(empty_provider_delegate.OnPushChunks(1, 0, 0, 0),
              StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(empty_provider_delegate.OnPushChunks(/*uuid=*/0, 0, 0, 0),
              StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(empty_provider_delegate.UnregisterSession(1),
              StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(
      empty_provider_delegate.OnPullChunks(PullChunksRequest{.uuid = 1}),
      StatusIs(absl::StatusCode::kNotFound));

  std::vector<uint8_t> dst_buf(4, 0xEE);
  auto dst_provider = [&](uint64_t,
                          uint32_t) -> absl::StatusOr<absl::Span<uint8_t>> {
    return absl::MakeSpan(dst_buf);
  };
  WeightGrpcTransportDelegate delegate(dst_provider);

  // Invalid registration rejected.
  EXPECT_THAT(delegate.RegisterSession(1, nullptr),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Duplicate uuid registration returns kAlreadyExists; OnPullChunks against a
  // receive session returns kFailedPrecondition.
  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> fail_session,
      WeightReceiveSession::CreatePushReceiveSession(
          /*uuid=*/303,
          MakeSingleTensorPlan(::tpu_sync::proto::PLAN_ROLE_RECV, 4),
          /*bundle_ids=*/{}, dst_provider));

  ABSL_ASSERT_OK(delegate.RegisterSession(303, fail_session));
  ABSL_ASSERT_OK(fail_session->Start());
  EXPECT_THAT(delegate.RegisterSession(303, fail_session),
              StatusIs(absl::StatusCode::kAlreadyExists));
  EXPECT_THAT(delegate.OnPullChunks(PullChunksRequest{.uuid = 303}),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  // Through GrpcTransportServer, OnDataReceived failure settles the session via
  // Finish(status) + EndOp(), and subsequent pushes are rejected before writing
  // to host memory.
  GrpcTransportServer server(&delegate);
  ASSERT_THAT(server.Start(0), IsOkAndHolds(Gt(0)));
  GrpcTransportClient client;

  const std::vector<uint8_t> payload = {1, 2, 3, 4};
  EXPECT_THAT(client.PushChunks(server.address(),
                                PushChunksRequest{
                                    .uuid = 303,
                                    .buffer_id = 99,
                                    .shard_id = 0,
                                    .chunks = {ScatterChunkSpec{
                                        .payload = payload, .byte_offset = 0}},
                                }),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_TRUE(fail_session->GetDoneFuture().IsReady());
  EXPECT_THAT(fail_session->GetStatus(),
              StatusIs(absl::StatusCode::kInvalidArgument));

  dst_buf.assign(4, 0xDD);
  EXPECT_THAT(client.PushChunks(server.address(),
                                PushChunksRequest{
                                    .uuid = 303,
                                    .buffer_id = 0,
                                    .shard_id = 0,
                                    .chunks = {ScatterChunkSpec{
                                        .payload = payload, .byte_offset = 0}},
                                }),
              StatusIs(absl::StatusCode::kCancelled));
  EXPECT_THAT(dst_buf, ElementsAre(0xDD, 0xDD, 0xDD, 0xDD));

  ABSL_EXPECT_OK(delegate.UnregisterSession(303));
  EXPECT_THAT(delegate.UnregisterSession(303),
              StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(delegate.GetSession(303), StatusIs(absl::StatusCode::kNotFound));
  server.Stop();
}

TEST(WeightGrpcTransportDelegateTest,
     OnPushChunksReturnsCancelledWhenSessionCancelledMidCallback) {
  std::vector<uint8_t> dst_buf(4, 0);
  auto dst_provider = [&](uint64_t,
                          uint32_t) -> absl::StatusOr<absl::Span<uint8_t>> {
    return absl::MakeSpan(dst_buf);
  };

  std::shared_ptr<::tpu_raiden::TransferSession> session;
  WeightReceiveSessionOptions options;
  options.on_layer_received = [&](uint64_t) {
    session->Finish(absl::DeadlineExceededError("timed out"));
    return absl::OkStatus();
  };
  TF_ASSERT_OK_AND_ASSIGN(
      session, WeightReceiveSession::CreatePushReceiveSession(
                   /*uuid=*/404,
                   MakeSingleTensorPlan(::tpu_sync::proto::PLAN_ROLE_RECV, 4),
                   /*bundle_ids=*/{}, dst_provider, std::move(options)));

  WeightGrpcTransportDelegate delegate(dst_provider);
  ABSL_ASSERT_OK(delegate.RegisterSession(404, session));
  ABSL_ASSERT_OK(session->Start());

  GrpcTransportServer server(&delegate);
  ASSERT_THAT(server.Start(0), IsOkAndHolds(Gt(0)));
  GrpcTransportClient client;
  const std::vector<uint8_t> payload = {5, 6, 7, 8};

  EXPECT_THAT(client.PushChunks(server.address(),
                                PushChunksRequest{
                                    .uuid = 404,
                                    .buffer_id = 0,
                                    .shard_id = 0,
                                    .chunks = {ScatterChunkSpec{
                                        .payload = payload, .byte_offset = 0}},
                                }),
              StatusIs(absl::StatusCode::kCancelled));
  EXPECT_TRUE(session->GetDoneFuture().IsReady());
  EXPECT_THAT(session->GetStatus(),
              StatusIs(absl::StatusCode::kDeadlineExceeded));
  server.Stop();
}

}  // namespace
}  // namespace tpu_raiden::weight_sync

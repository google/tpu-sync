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

#include "tpu_sync/weight_sync/weight_send_session.h"

#include <chrono>  // NOLINT(build/c++11)
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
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
#include "absl/synchronization/notification.h"
#include "absl/types/span.h"
#include "xla/tsl/concurrency/future.h"
#include "xla/tsl/platform/statusor.h"  // IWYU pragma: keep
#include "tpu_sync/common/control_pipe/control_dispatcher.h"
#include "tpu_sync/common/control_pipe/control_pipe.h"
#include "tpu_sync/common/control_pipe/control_pipe_server.h"
#include "tpu_sync/common/control_pipe/control_pipe_types.h"
#include "tpu_sync/proto/transfer_plan.pb.h"
#include "tpu_sync/proto/weight_transfer_service.pb.h"
#include "tpu_sync/transport/transfer_session.h"
#include "tpu_sync/weight_sync/lib/grpc_transport_client.h"
#include "tpu_sync/weight_sync/lib/grpc_transport_service.h"
#include "tpu_sync/weight_sync/lib/grpc_transport_types.h"
#include "tpu_sync/weight_sync/weight_bundle_registry.h"
#include "tpu_sync/weight_sync/weight_receive_session.h"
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

std::vector<::tpu_sync::proto::JobEntityProto> MakeDstJobs(
    const std::string& peer_addr, int num_devices = 1) {
  std::vector<::tpu_sync::proto::JobEntityProto> dst_jobs(1);
  dst_jobs[0].set_job_id("sampler-0");
  auto* worker = dst_jobs[0].add_workers();
  for (int d = 0; d < num_devices; ++d) {
    auto* dev = worker->add_devices();
    dev->set_device_id(d);
    dev->add_data_endpoints(peer_addr);
  }
  return dst_jobs;
}

std::shared_ptr<::tpu_sync::proto::HostTransferPlan> MakeSingleTensorPlan(
    ::tpu_sync::proto::PlanRole role, uint64_t tensor_index = 0,
    uint64_t run_bytes = 4, std::optional<uint64_t> bundle_id = std::nullopt) {
  auto plan = std::make_shared<::tpu_sync::proto::HostTransferPlan>();
  plan->set_role(role);
  plan->set_host_id(0);
  auto* t = plan->add_tensors();
  t->set_tensor_index(static_cast<int32_t>(tensor_index));
  t->set_staging_format(::tpu_sync::proto::STAGING_FORMAT_ROW_MAJOR_LOGICAL);
  auto* op = t->add_ops();
  op->set_src_host(0);
  op->set_src_local_shard_idx(0);
  auto* dt = op->add_dst_targets();
  dt->set_host(0);
  dt->add_local_shard_indices(0);
  op->mutable_desc()->set_src_byte_offset(0);
  op->mutable_desc()->set_dst_byte_offset(0);
  op->mutable_desc()->set_run_bytes(run_bytes);
  if (bundle_id.has_value()) {
    auto* b = plan->add_bundles();
    b->set_bundle_id(*bundle_id);
    b->add_tensor_indices(static_cast<int32_t>(tensor_index));
  }
  return plan;
}

class TestSendTransportRouter final : public GrpcTransportDelegate {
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

  void RegisterSession(uint64_t uuid,
                       std::shared_ptr<::tpu_raiden::TransferSession> session) {
    absl::MutexLock lock(mu_);
    sessions_[uuid] = std::move(session);
  }

  void RegisterPushReceiveSession(
      uint64_t uuid, std::shared_ptr<::tpu_raiden::TransferSession> session) {
    RegisterSession(uuid, std::move(session));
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
    auto it = sessions_.find(uuid);
    if (it == sessions_.end()) {
      return absl::NotFoundError(absl::StrCat("No session for uuid=", uuid));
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
      const PullChunksRequest& request) override {
    ABSL_ASSIGN_OR_RETURN(
        std::shared_ptr<::tpu_raiden::TransferSession> session,
        GetSession(request.uuid));
    auto send_session = std::dynamic_pointer_cast<WeightSendSession>(session);
    if (send_session == nullptr) {
      return absl::FailedPreconditionError(absl::StrCat(
          "Session for uuid=", request.uuid, " is not a WeightSendSession"));
    }
    return send_session->OnPullChunks(request);
  }

 private:
  mutable absl::Mutex mu_;
  absl::flat_hash_map<BufferShardKey, std::vector<uint8_t>> buffers_
      ABSL_GUARDED_BY(mu_);
  absl::flat_hash_map<uint64_t, std::shared_ptr<::tpu_raiden::TransferSession>>
      sessions_ ABSL_GUARDED_BY(mu_);
};

TEST(WeightSendSessionTest, PushSendAndPushReceiveWholeModelEndToEnd) {
  TestSendTransportRouter router;
  // Tensor 0 dst_shard 0 receives 2 contiguous ops (from src_shard 0 and 1).
  router.AddHostBuffer(/*buffer_id=*/0, /*shard_id=*/0, /*size_bytes=*/8, 0);
  // Tensor 1 dst_shard 0 receives a strided gather (src_stride=4,
  // dst_stride=2).
  router.AddHostBuffer(/*buffer_id=*/1, /*shard_id=*/0, /*size_bytes=*/6, 0);

  auto build_plan = [](::tpu_sync::proto::PlanRole role) {
    auto plan = std::make_shared<::tpu_sync::proto::HostTransferPlan>();
    plan->set_role(role);
    plan->set_host_id(0);
    {
      auto* t = plan->add_tensors();
      t->set_tensor_index(0);
      t->set_staging_format(
          ::tpu_sync::proto::STAGING_FORMAT_ROW_MAJOR_LOGICAL);
      auto* op0 = t->add_ops();
      op0->set_src_host(0);
      op0->set_src_local_shard_idx(0);
      auto* dt0 = op0->add_dst_targets();
      dt0->set_host(0);
      dt0->add_local_shard_indices(0);
      op0->mutable_desc()->set_src_byte_offset(0);
      op0->mutable_desc()->set_dst_byte_offset(0);
      op0->mutable_desc()->set_run_bytes(4);

      auto* op1 = t->add_ops();
      op1->set_src_host(0);
      op1->set_src_local_shard_idx(1);
      auto* dt1 = op1->add_dst_targets();
      dt1->set_host(0);
      dt1->add_local_shard_indices(0);
      op1->mutable_desc()->set_src_byte_offset(0);
      op1->mutable_desc()->set_dst_byte_offset(4);
      op1->mutable_desc()->set_run_bytes(4);
    }
    {
      auto* t = plan->add_tensors();
      t->set_tensor_index(1);
      t->set_staging_format(
          ::tpu_sync::proto::STAGING_FORMAT_ROW_MAJOR_LOGICAL);
      auto* op = t->add_ops();
      op->set_src_host(0);
      op->set_src_local_shard_idx(0);
      auto* dt = op->add_dst_targets();
      dt->set_host(0);
      dt->add_local_shard_indices(0);
      op->mutable_desc()->set_src_byte_offset(0);
      op->mutable_desc()->set_dst_byte_offset(1);
      op->mutable_desc()->set_run_bytes(2);
      auto* loop = op->mutable_desc()->add_loops();
      loop->set_count(2);
      loop->set_src_stride_bytes(4);
      loop->set_dst_stride_bytes(2);
    }
    return plan;
  };

  auto send_plan = build_plan(::tpu_sync::proto::PLAN_ROLE_SEND);
  auto recv_plan = build_plan(::tpu_sync::proto::PLAN_ROLE_RECV);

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
          /*uuid=*/1001, *recv_plan, /*bundle_ids=*/{},
          [&](uint64_t b, uint32_t s) { return router.GetHostBuffer(b, s); },
          std::move(recv_options)));
  router.RegisterPushReceiveSession(/*uuid=*/1001, recv_session);

  GrpcTransportServer server(&router);
  ASSERT_THAT(server.Start(0), IsOkAndHolds(Gt(0)));
  GrpcTransportClient client;

  ASSERT_THAT(recv_session->Start(), IsOk());

  // Source host buffers for 2 tensors.
  const std::vector<uint8_t> src_l0_s0 = {1, 2, 3, 4};
  const std::vector<uint8_t> src_l0_s1 = {5, 6, 7, 8};
  // Strided source: pick [10, 20] at offset 0 and [30, 40] at offset 4.
  const std::vector<uint8_t> src_l1_s0 = {10, 20, 99, 99, 30, 40, 99, 99};

  auto src_provider =
      [&](uint64_t buffer_id,
          uint32_t shard_id) -> absl::StatusOr<absl::Span<const uint8_t>> {
    if (buffer_id == 0 && shard_id == 0) {
      return absl::MakeConstSpan(src_l0_s0);
    }
    if (buffer_id == 0 && shard_id == 1) {
      return absl::MakeConstSpan(src_l0_s1);
    }
    if (buffer_id == 1 && shard_id == 0) {
      return absl::MakeConstSpan(src_l1_s0);
    }
    return absl::NotFoundError("Unknown source buffer");
  };

  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> send_session,
      WeightSendSession::CreatePushSendSession(
          &client, /*uuid=*/1001, send_plan, /*bundle_ids=*/{},
          MakeDstJobs(server.address()), src_provider,
          WeightSendSessionOptions{.max_concurrency = 2}));

  ASSERT_THAT(send_session->Start(), IsOk());
  EXPECT_THAT(send_session->GetDoneFuture().Await(), IsOk());
  EXPECT_THAT(recv_session->GetDoneFuture().Await(), IsOk());
  EXPECT_TRUE(send_session->GetDoneFuture().IsReady());
  EXPECT_TRUE(recv_session->GetDoneFuture().IsReady());

  EXPECT_THAT(router.ReadHostBuffer(0, 0), ElementsAre(1, 2, 3, 4, 5, 6, 7, 8));
  EXPECT_THAT(router.ReadHostBuffer(1, 0), ElementsAre(0, 10, 20, 30, 40, 0));
  {
    absl::MutexLock lock(cb_mu);
    EXPECT_THAT(completed_layers, UnorderedElementsAre(0, 1));
  }

  server.Stop();
}

TEST(WeightSendSessionTest, RejectsNegativeParallelismAndExcessiveExpansion) {
  GrpcTransportClient client;
  const std::vector<uint8_t> src(4, 1);
  auto provider = [&](uint64_t, uint32_t) { return absl::MakeConstSpan(src); };

  auto empty_plan = std::make_shared<::tpu_sync::proto::HostTransferPlan>();
  empty_plan->set_role(::tpu_sync::proto::PLAN_ROLE_SEND);
  empty_plan->set_host_id(0);
  EXPECT_THAT(WeightSendSession::CreatePushSendSession(
                  &client, /*uuid=*/7001, empty_plan, /*bundle_ids=*/{},
                  /*dst_jobs=*/{}, provider,
                  WeightSendSessionOptions{.max_concurrency = -1}),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Zero-stride outer expansion exceeding kMaxChunkItemsPerSession is rejected.
  auto huge_plan = MakeSingleTensorPlan(::tpu_sync::proto::PLAN_ROLE_SEND,
                                        /*tensor_index=*/0, /*run_bytes=*/2);
  auto* desc = huge_plan->mutable_tensors(0)->mutable_ops(0)->mutable_desc();
  for (int i = 0; i < 2; ++i) {
    auto* loop = desc->add_loops();
    loop->set_count(2000);
    loop->set_src_stride_bytes(0);
    loop->set_dst_stride_bytes(0);
  }
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<::tpu_raiden::TransferSession> push_send,
                       WeightSendSession::CreatePushSendSession(
                           &client, /*uuid=*/7002, huge_plan, /*bundle_ids=*/{},
                           MakeDstJobs("127.0.0.1:1"), provider));
  ASSERT_THAT(push_send->Start(), IsOk());
  EXPECT_THAT(push_send->GetDoneFuture().Await(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("chunk expansion exceeds limit")));
}

TEST(WeightSendSessionTest, EmptySpecsCompleteImmediatelyOnStart) {
  GrpcTransportClient client;
  auto unused_provider =
      [](uint64_t, uint32_t) -> absl::StatusOr<absl::Span<const uint8_t>> {
    return absl::NotFoundError("unused");
  };

  auto empty_plan = std::make_shared<::tpu_sync::proto::HostTransferPlan>();
  empty_plan->set_role(::tpu_sync::proto::PLAN_ROLE_SEND);
  empty_plan->set_host_id(0);
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<::tpu_raiden::TransferSession> push_send,
                       WeightSendSession::CreatePushSendSession(
                           &client, /*uuid=*/3, empty_plan, /*bundle_ids=*/{},
                           /*dst_jobs=*/{}, unused_provider));
  ASSERT_THAT(push_send->Start(), IsOk());
  EXPECT_TRUE(push_send->GetDoneFuture().IsReady());
  EXPECT_THAT(push_send->GetDoneFuture().Await(), IsOk());
}

TEST(WeightSendSessionTest, TransferSessionInterfaceContracts) {
  GrpcTransportClient client;
  auto past = std::chrono::steady_clock::now() - std::chrono::seconds(1);
  auto empty_plan = std::make_shared<::tpu_sync::proto::HostTransferPlan>();
  empty_plan->set_role(::tpu_sync::proto::PLAN_ROLE_SEND);
  empty_plan->set_host_id(0);

  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> send,
      WeightSendSession::CreatePushSendSession(
          &client, /*uuid=*/10, empty_plan, /*bundle_ids=*/{}, /*dst_jobs=*/{},
          [](uint64_t, uint32_t) -> absl::StatusOr<absl::Span<const uint8_t>> {
            return absl::NotFoundError("unused");
          },
          WeightSendSessionOptions{.deadline = past}));
  ::tpu_raiden::TransferSession* send_iface = send.get();
  EXPECT_EQ(send_iface->plan(), std::nullopt);
  EXPECT_EQ(send_iface->deadline(), past);
  EXPECT_FALSE(send_iface->TryBeginOp());
  EXPECT_THAT(send_iface->ResolveStagingSlot(0),
              StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(send_iface->OnDataReceived(0, {}, {}),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(send_iface->GetDataReadyFuture(0).Await(), IsOk());
}

TEST(WeightSendSessionTest, PushSendWaitsForDataReadyFutureBeforeSending) {
  TestSendTransportRouter router;
  router.AddHostBuffer(/*buffer_id=*/0, /*shard_id=*/0, /*size_bytes=*/4, 0);

  GrpcTransportServer server(&router);
  ASSERT_THAT(server.Start(0), IsOkAndHolds(Gt(0)));
  GrpcTransportClient client;

  auto send_plan = MakeSingleTensorPlan(::tpu_sync::proto::PLAN_ROLE_SEND);
  auto recv_plan = MakeSingleTensorPlan(::tpu_sync::proto::PLAN_ROLE_RECV);

  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> recv_session,
      WeightReceiveSession::CreatePushReceiveSession(
          /*uuid=*/8001, *recv_plan, /*bundle_ids=*/{},
          [&](uint64_t b, uint32_t s) { return router.GetHostBuffer(b, s); }));
  router.RegisterSession(8001, recv_session);
  ASSERT_THAT(recv_session->Start(), IsOk());

  std::vector<uint8_t> src(4, 0);
  auto [promise, future] = tsl::MakePromise<>();

  WeightSendSessionOptions options;
  options.data_ready_future_provider = [f = future](size_t) { return f; };

  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> send_session,
      WeightSendSession::CreatePushSendSession(
          &client, /*uuid=*/8001, send_plan, /*bundle_ids=*/{},
          MakeDstJobs(server.address()),
          [&](uint64_t, uint32_t) { return absl::MakeConstSpan(src); },
          std::move(options)));

  EXPECT_FALSE(send_session->GetDataReadyFuture(0).IsReady());
  ASSERT_THAT(send_session->Start(), IsOk());
  EXPECT_FALSE(send_session->GetDoneFuture().IsReady());

  // Populate host memory (simulating async D2H) and resolve the ready future.
  src = {9, 8, 7, 6};
  promise.Set(absl::OkStatus());

  EXPECT_THAT(send_session->GetDoneFuture().Await(), IsOk());
  EXPECT_THAT(recv_session->GetDoneFuture().Await(), IsOk());
  EXPECT_THAT(router.ReadHostBuffer(0, 0), ElementsAre(9, 8, 7, 6));
  server.Stop();
}

TEST(WeightSendSessionTest, PushSendFailsOnDataReadyError) {
  GrpcTransportClient client;
  const std::vector<uint8_t> src(4, 1);
  auto send_plan = MakeSingleTensorPlan(::tpu_sync::proto::PLAN_ROLE_SEND);

  auto [promise, future] = tsl::MakePromise<>();
  WeightSendSessionOptions options;
  options.data_ready_future_provider = [f = future](size_t) { return f; };
  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> send,
      WeightSendSession::CreatePushSendSession(
          &client, /*uuid=*/8002, send_plan, /*bundle_ids=*/{},
          MakeDstJobs("127.0.0.1:1"),
          [&](uint64_t, uint32_t) { return absl::MakeConstSpan(src); },
          std::move(options)));
  ASSERT_THAT(send->Start(), IsOk());
  promise.Set(absl::InternalError("d2h failed"));
  EXPECT_THAT(send->GetDoneFuture().Await(),
              StatusIs(absl::StatusCode::kInternal));
}

TEST(WeightSendSessionTest, DataReadyGuardsInvalidFutureAndUnknownBuf) {
  GrpcTransportClient client;
  const std::vector<uint8_t> src = {1, 2, 3, 4};
  auto send_plan = MakeSingleTensorPlan(::tpu_sync::proto::PLAN_ROLE_SEND);

  // Invalid tsl::Future<> returned by provider produces kInternal instead of
  // crashing.
  WeightSendSessionOptions opts;
  opts.data_ready_future_provider = [](size_t) { return tsl::Future<>(); };
  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> send,
      WeightSendSession::CreatePushSendSession(
          &client, /*uuid=*/8007, send_plan, /*bundle_ids=*/{},
          MakeDstJobs("127.0.0.1:1"),
          [&](uint64_t, uint32_t) { return absl::MakeConstSpan(src); },
          std::move(opts)));
  EXPECT_THAT(send->GetDataReadyFuture(0).Await(),
              StatusIs(absl::StatusCode::kInternal));
}

TEST(WeightSendSessionTest, GetDoneFutureSupportsOnReadyBeforeAndAfterSettle) {
  GrpcTransportClient client;
  const std::vector<uint8_t> src = {1, 2, 3, 4};
  auto send_plan = MakeSingleTensorPlan(::tpu_sync::proto::PLAN_ROLE_SEND);
  auto [ready_promise, ready_future] = tsl::MakePromise<>();
  WeightSendSessionOptions opts;
  opts.data_ready_future_provider = [f = ready_future](size_t) { return f; };
  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> session,
      WeightSendSession::CreatePushSendSession(
          &client, /*uuid=*/8008, send_plan, /*bundle_ids=*/{},
          MakeDstJobs("127.0.0.1:1"),
          [&](uint64_t, uint32_t) { return absl::MakeConstSpan(src); },
          std::move(opts)));
  ASSERT_THAT(session->Start(), IsOk());

  tsl::Future<> done = session->GetDoneFuture();
  EXPECT_FALSE(done.IsReady());
  absl::Notification pre_called;
  absl::Status pre_status;
  done.OnReady([&](absl::Status status) {
    pre_status = std::move(status);
    pre_called.Notify();
  });
  EXPECT_FALSE(pre_called.HasBeenNotified());

  session->Finish(absl::CancelledError("aborted"));
  ready_promise.Set(absl::CancelledError("aborted"));
  EXPECT_THAT(done.Await(), StatusIs(absl::StatusCode::kCancelled));
  pre_called.WaitForNotification();
  EXPECT_TRUE(done.IsReady());
  EXPECT_TRUE(session->GetDoneFuture().IsReady());
  EXPECT_THAT(pre_status, StatusIs(absl::StatusCode::kCancelled));
  EXPECT_THAT(session->GetStatus(), StatusIs(absl::StatusCode::kCancelled));

  bool post_called = false;
  absl::Status post_status;
  session->GetDoneFuture().OnReady([&](absl::Status status) {
    post_called = true;
    post_status = std::move(status);
  });
  EXPECT_TRUE(post_called);
  EXPECT_THAT(post_status, StatusIs(absl::StatusCode::kCancelled));
}

TEST(WeightSendSessionTest,
     MultiBundleValidationRejectsEmptyDuplicateMismatchedAndOverlapping) {
  GrpcTransportClient client;
  const std::vector<uint8_t> src(4, 1);
  auto provider = [&](uint64_t, uint32_t) { return absl::MakeConstSpan(src); };
  const auto dst_jobs = MakeDstJobs("127.0.0.1:1");

  // Null host_plan is rejected.
  EXPECT_THAT(WeightSendSession::CreatePushSendSession(&client, /*uuid=*/9001,
                                                       /*host_plan=*/nullptr,
                                                       {}, dst_jobs, provider),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Wrong role (PLAN_ROLE_RECV) is rejected.
  {
    auto recv_role = MakeSingleTensorPlan(::tpu_sync::proto::PLAN_ROLE_RECV);
    EXPECT_THAT(WeightSendSession::CreatePushSendSession(
                    &client, /*uuid=*/9001, recv_role, {}, dst_jobs, provider),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Duplicate bundle_id is rejected.
  {
    auto plan = MakeSingleTensorPlan(::tpu_sync::proto::PLAN_ROLE_SEND,
                                     /*tensor_index=*/0, /*run_bytes=*/4,
                                     /*bundle_id=*/7);
    auto* t1 = plan->add_tensors();
    t1->set_tensor_index(1);
    t1->set_staging_format(::tpu_sync::proto::STAGING_FORMAT_ROW_MAJOR_LOGICAL);
    auto* dup_b = plan->add_bundles();
    dup_b->set_bundle_id(7);
    dup_b->add_tensor_indices(1);
    EXPECT_THAT(WeightSendSession::CreatePushSendSession(
                    &client, /*uuid=*/9001, plan, {}, dst_jobs, provider),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Overlapping tensor_index across bundles is rejected.
  {
    auto plan = MakeSingleTensorPlan(::tpu_sync::proto::PLAN_ROLE_SEND,
                                     /*tensor_index=*/0, /*run_bytes=*/4,
                                     /*bundle_id=*/0);
    auto* b1 = plan->add_bundles();
    b1->set_bundle_id(1);
    b1->add_tensor_indices(0);
    EXPECT_THAT(WeightSendSession::CreatePushSendSession(
                    &client, /*uuid=*/9001, plan, {}, dst_jobs, provider),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Unknown requested bundle_id is rejected.
  {
    auto plan = MakeSingleTensorPlan(::tpu_sync::proto::PLAN_ROLE_SEND,
                                     /*tensor_index=*/0, /*run_bytes=*/4,
                                     /*bundle_id=*/10);
    const std::vector<uint64_t> bad_bundle = {999};
    EXPECT_THAT(
        WeightSendSession::CreatePushSendSession(
            &client, /*uuid=*/9001, plan, bad_bundle, dst_jobs, provider),
        StatusIs(absl::StatusCode::kNotFound));
  }
}

TEST(WeightSendSessionTest, PushSendAndPushReceiveMultipleBundlesEndToEnd) {
  TestSendTransportRouter router;
  router.AddHostBuffer(/*buffer_id=*/0, /*shard_id=*/0, /*size_bytes=*/8, 0);
  router.AddHostBuffer(/*buffer_id=*/1, /*shard_id=*/0, /*size_bytes=*/2, 0);
  router.AddHostBuffer(/*buffer_id=*/2, /*shard_id=*/0, /*size_bytes=*/3, 0);

  GrpcTransportServer server(&router);
  ASSERT_THAT(server.Start(0), IsOkAndHolds(Gt(0)));
  GrpcTransportClient client;

  // Bundle 10 (tensors 0 & 1) and Bundle 20 (tensor 2).
  auto build_plan = [](::tpu_sync::proto::PlanRole role) {
    auto plan = std::make_shared<::tpu_sync::proto::HostTransferPlan>();
    plan->set_role(role);
    plan->set_host_id(0);
    {
      auto* t = plan->add_tensors();
      t->set_tensor_index(0);
      t->set_staging_format(
          ::tpu_sync::proto::STAGING_FORMAT_ROW_MAJOR_LOGICAL);
      auto* op0 = t->add_ops();
      op0->set_src_host(0);
      op0->set_src_local_shard_idx(0);
      auto* dt0 = op0->add_dst_targets();
      dt0->set_host(0);
      dt0->add_local_shard_indices(0);
      op0->mutable_desc()->set_run_bytes(4);

      auto* op1 = t->add_ops();
      op1->set_src_host(0);
      op1->set_src_local_shard_idx(1);
      auto* dt1 = op1->add_dst_targets();
      dt1->set_host(0);
      dt1->add_local_shard_indices(0);
      op1->mutable_desc()->set_dst_byte_offset(4);
      op1->mutable_desc()->set_run_bytes(4);
    }
    {
      auto* t = plan->add_tensors();
      t->set_tensor_index(1);
      t->set_staging_format(
          ::tpu_sync::proto::STAGING_FORMAT_ROW_MAJOR_LOGICAL);
      auto* op = t->add_ops();
      op->set_src_host(0);
      op->set_src_local_shard_idx(0);
      auto* dt = op->add_dst_targets();
      dt->set_host(0);
      dt->add_local_shard_indices(0);
      op->mutable_desc()->set_run_bytes(2);
    }
    {
      auto* t = plan->add_tensors();
      t->set_tensor_index(2);
      t->set_staging_format(
          ::tpu_sync::proto::STAGING_FORMAT_ROW_MAJOR_LOGICAL);
      auto* op = t->add_ops();
      op->set_src_host(0);
      op->set_src_local_shard_idx(0);
      auto* dt = op->add_dst_targets();
      dt->set_host(0);
      dt->add_local_shard_indices(0);
      op->mutable_desc()->set_run_bytes(3);
    }
    auto* b10 = plan->add_bundles();
    b10->set_bundle_id(10);
    b10->add_tensor_indices(0);
    b10->add_tensor_indices(1);
    auto* b20 = plan->add_bundles();
    b20->set_bundle_id(20);
    b20->add_tensor_indices(2);
    return plan;
  };

  auto send_plan = build_plan(::tpu_sync::proto::PLAN_ROLE_SEND);
  auto recv_plan = build_plan(::tpu_sync::proto::PLAN_ROLE_RECV);

  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> recv_session,
      WeightReceiveSession::CreatePushReceiveSession(
          /*uuid=*/9100, *recv_plan, /*bundle_ids=*/{},
          [&](uint64_t b, uint32_t s) { return router.GetHostBuffer(b, s); }));
  router.RegisterSession(/*uuid=*/9100, recv_session);
  ASSERT_THAT(recv_session->Start(), IsOk());

  const std::vector<uint8_t> src_b0_s0 = {1, 2, 3, 4};
  const std::vector<uint8_t> src_b0_s1 = {5, 6, 7, 8};
  const std::vector<uint8_t> src_b1_s0 = {9, 10};
  const std::vector<uint8_t> src_b2_s0 = {11, 12, 13};

  auto src_provider =
      [&](uint64_t buffer_id,
          uint32_t shard_id) -> absl::StatusOr<absl::Span<const uint8_t>> {
    if (buffer_id == 0 && shard_id == 0) return absl::MakeConstSpan(src_b0_s0);
    if (buffer_id == 0 && shard_id == 1) return absl::MakeConstSpan(src_b0_s1);
    if (buffer_id == 1 && shard_id == 0) return absl::MakeConstSpan(src_b1_s0);
    if (buffer_id == 2 && shard_id == 0) return absl::MakeConstSpan(src_b2_s0);
    return absl::NotFoundError("Unknown source buffer");
  };

  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> send_session,
      WeightSendSession::CreatePushSendSession(
          &client, /*uuid=*/9100, send_plan, /*bundle_ids=*/{},
          MakeDstJobs(server.address()), src_provider,
          WeightSendSessionOptions{.max_concurrency = 3}));

  ASSERT_THAT(send_session->Start(), IsOk());
  EXPECT_THAT(send_session->GetDoneFuture().Await(), IsOk());
  EXPECT_THAT(recv_session->GetDoneFuture().Await(), IsOk());

  EXPECT_THAT(router.ReadHostBuffer(0, 0), ElementsAre(1, 2, 3, 4, 5, 6, 7, 8));
  EXPECT_THAT(router.ReadHostBuffer(1, 0), ElementsAre(9, 10));
  EXPECT_THAT(router.ReadHostBuffer(2, 0), ElementsAre(11, 12, 13));
  server.Stop();
}

TEST(WeightSendSessionTest,
     HostPlanPushSendStreamsNDLoopsFanoutAndMultiNicStriping) {
  // Two sampler replicas, each with dst_host 0. Replica 0 exposes two NIC
  // endpoints (two GrpcTransportServers sharing one host buffer router) to
  // exercise multi-NIC round-robin striping; Replica 1 exposes one endpoint.
  TestSendTransportRouter replica0_router;
  TestSendTransportRouter replica1_router;
  for (TestSendTransportRouter* router : {&replica0_router, &replica1_router}) {
    // Tensor 0: 2 src_slots coalesced into 1 batch on dst_slot 0 (8 bytes),
    // locally fanned out to replicated secondary slot 1.
    router->AddHostBuffer(/*buffer_id=*/0, /*shard_id=*/0, /*size_bytes=*/8, 0);
    router->AddHostBuffer(/*buffer_id=*/0, /*shard_id=*/1, /*size_bytes=*/8, 0);
    // Tensor 1: gather (src_stride=4, dst_stride=2, count=3 -> 6 bytes).
    router->AddHostBuffer(/*buffer_id=*/1, /*shard_id=*/0, /*size_bytes=*/6, 0);
    // Tensor 2: strided scatter (src_stride=2, dst_stride=4, count=3 -> 12 B).
    router->AddHostBuffer(/*buffer_id=*/2, /*shard_id=*/0, /*size_bytes=*/12,
                          0);
    // Tensor 3: 3D general 2-sided strided + coalesced inner contiguous loop:
    // outer [2, src=16, dst=16], middle [2, src=6, dst=8], inner [2, 2, 2]
    // with run_bytes=2 -> coalesces inner to eff_run=4, 2x2=4 strided writes.
    router->AddHostBuffer(/*buffer_id=*/3, /*shard_id=*/0, /*size_bytes=*/32,
                          0);
  }

  auto build_plan = [](::tpu_sync::proto::PlanRole role) {
    auto plan = std::make_shared<::tpu_sync::proto::HostTransferPlan>();
    plan->set_role(role);
    plan->set_host_id(0);

    // Tensor 0: 2 copy ops from src_slot 0 and src_slot 1 -> dst_slot 0 (slots
    // [0, 1] replicated locally; wire delivery goes to slots[0] == 0).
    {
      auto* t = plan->add_tensors();
      t->set_tensor_index(0);
      t->set_staging_format(
          ::tpu_sync::proto::STAGING_FORMAT_ROW_MAJOR_LOGICAL);
      auto* op0 = t->add_ops();
      op0->set_src_host(0);
      op0->set_src_local_shard_idx(0);
      auto* dt0 = op0->add_dst_targets();
      dt0->set_host(0);
      dt0->add_local_shard_indices(0);
      dt0->add_local_shard_indices(1);
      op0->mutable_desc()->set_src_byte_offset(0);
      op0->mutable_desc()->set_dst_byte_offset(0);
      op0->mutable_desc()->set_run_bytes(4);

      auto* op1 = t->add_ops();
      op1->set_src_host(0);
      op1->set_src_local_shard_idx(1);
      auto* dt1 = op1->add_dst_targets();
      dt1->set_host(0);
      dt1->add_local_shard_indices(0);
      dt1->add_local_shard_indices(1);
      op1->mutable_desc()->set_src_byte_offset(0);
      op1->mutable_desc()->set_dst_byte_offset(4);
      op1->mutable_desc()->set_run_bytes(4);
    }

    // Tensor 1: gather (count=3, src_stride=4, dst_stride=2, run_bytes=2).
    {
      auto* t = plan->add_tensors();
      t->set_tensor_index(1);
      t->set_staging_format(
          ::tpu_sync::proto::STAGING_FORMAT_ROW_MAJOR_LOGICAL);
      auto* op = t->add_ops();
      op->set_src_host(0);
      op->set_src_local_shard_idx(0);
      auto* dt = op->add_dst_targets();
      dt->set_host(0);
      dt->add_local_shard_indices(0);
      op->mutable_desc()->set_src_byte_offset(1);
      op->mutable_desc()->set_dst_byte_offset(0);
      op->mutable_desc()->set_run_bytes(2);
      auto* l = op->mutable_desc()->add_loops();
      l->set_count(3);
      l->set_src_stride_bytes(4);
      l->set_dst_stride_bytes(2);
    }

    // Tensor 2: scatter (count=3, src_stride=2, dst_stride=4, run_bytes=2).
    {
      auto* t = plan->add_tensors();
      t->set_tensor_index(2);
      t->set_staging_format(
          ::tpu_sync::proto::STAGING_FORMAT_ROW_MAJOR_LOGICAL);
      auto* op = t->add_ops();
      op->set_src_host(0);
      op->set_src_local_shard_idx(0);
      auto* dt = op->add_dst_targets();
      dt->set_host(0);
      dt->add_local_shard_indices(0);
      op->mutable_desc()->set_src_byte_offset(0);
      op->mutable_desc()->set_dst_byte_offset(1);
      op->mutable_desc()->set_run_bytes(2);
      auto* l = op->mutable_desc()->add_loops();
      l->set_count(3);
      l->set_src_stride_bytes(2);
      l->set_dst_stride_bytes(4);
    }

    // Tensor 3: 3D loop (outer [2, 16, 16], mid [2, 6, 8], inner [2, 2, 2]).
    {
      auto* t = plan->add_tensors();
      t->set_tensor_index(3);
      t->set_staging_format(
          ::tpu_sync::proto::STAGING_FORMAT_ROW_MAJOR_LOGICAL);
      auto* op = t->add_ops();
      op->set_src_host(0);
      op->set_src_local_shard_idx(0);
      auto* dt = op->add_dst_targets();
      dt->set_host(0);
      dt->add_local_shard_indices(0);
      auto* d = op->mutable_desc();
      d->set_src_byte_offset(0);
      d->set_dst_byte_offset(0);
      d->set_run_bytes(2);
      auto* l0 = d->add_loops();
      l0->set_count(2);
      l0->set_src_stride_bytes(16);
      l0->set_dst_stride_bytes(16);
      auto* l1 = d->add_loops();
      l1->set_count(2);
      l1->set_src_stride_bytes(6);
      l1->set_dst_stride_bytes(8);
      auto* l2 = d->add_loops();
      l2->set_count(2);
      l2->set_src_stride_bytes(2);
      l2->set_dst_stride_bytes(2);
    }
    return plan;
  };

  auto send_plan = build_plan(::tpu_sync::proto::PLAN_ROLE_SEND);
  auto recv_plan = build_plan(::tpu_sync::proto::PLAN_ROLE_RECV);

  constexpr uint64_t kUuid = 9300;
  auto recv0 = WeightReceiveSession::CreatePushReceiveSession(
      kUuid, *recv_plan, /*bundle_ids=*/{},
      [&](uint64_t b, uint32_t s) {
        return replica0_router.GetHostBuffer(b, s);
      });
  auto recv1 = WeightReceiveSession::CreatePushReceiveSession(
      kUuid, *recv_plan, /*bundle_ids=*/{},
      [&](uint64_t b, uint32_t s) {
        return replica1_router.GetHostBuffer(b, s);
      });
  ASSERT_THAT(recv0, IsOk());
  ASSERT_THAT(recv1, IsOk());
  replica0_router.RegisterPushReceiveSession(kUuid, *recv0);
  replica1_router.RegisterPushReceiveSession(kUuid, *recv1);

  GrpcTransportServer replica0_nic0(&replica0_router);
  GrpcTransportServer replica0_nic1(&replica0_router);
  GrpcTransportServer replica1_nic0(&replica1_router);
  ASSERT_THAT(replica0_nic0.Start(0), IsOkAndHolds(Gt(0)));
  ASSERT_THAT(replica0_nic1.Start(0), IsOkAndHolds(Gt(0)));
  ASSERT_THAT(replica1_nic0.Start(0), IsOkAndHolds(Gt(0)));

  ASSERT_THAT((*recv0)->Start(), IsOk());
  ASSERT_THAT((*recv1)->Start(), IsOk());

  const std::vector<uint8_t> t0_s0 = {1, 2, 3, 4};
  const std::vector<uint8_t> t0_s1 = {5, 6, 7, 8};
  const std::vector<uint8_t> t1_s0 = {0, 10, 11, 0, 0, 20, 21, 0, 0, 30, 31, 0};
  const std::vector<uint8_t> t2_s0 = {41, 42, 43, 44, 45, 46};
  std::vector<uint8_t> t3_s0(32, 0);
  for (size_t i = 0; i < t3_s0.size(); ++i) {
    t3_s0[i] = static_cast<uint8_t>(100 + i);
  }

  std::vector<::tpu_sync::proto::JobEntityProto> dst_jobs(2);
  dst_jobs[0].set_job_id("sampler-0");
  auto* r0_d0 = dst_jobs[0].add_workers()->add_devices();
  r0_d0->set_device_id(0);
  r0_d0->add_data_endpoints(replica0_nic0.address());
  r0_d0->add_data_endpoints(replica0_nic1.address());
  dst_jobs[1].set_job_id("sampler-1");
  auto* r1_d0 = dst_jobs[1].add_workers()->add_devices();
  r1_d0->set_device_id(0);
  r1_d0->add_data_endpoints(replica1_nic0.address());

  GrpcTransportClient client;
  auto send_session = WeightSendSession::CreatePushSendSession(
      &client, kUuid, send_plan, /*bundle_ids=*/{}, dst_jobs,
      [&](uint64_t buffer_id,
          uint32_t shard_id) -> absl::StatusOr<absl::Span<const uint8_t>> {
        if (buffer_id == 0 && shard_id == 0) return absl::MakeConstSpan(t0_s0);
        if (buffer_id == 0 && shard_id == 1) return absl::MakeConstSpan(t0_s1);
        if (buffer_id == 1 && shard_id == 0) return absl::MakeConstSpan(t1_s0);
        if (buffer_id == 2 && shard_id == 0) return absl::MakeConstSpan(t2_s0);
        if (buffer_id == 3 && shard_id == 0) return absl::MakeConstSpan(t3_s0);
        return absl::NotFoundError("unknown source buffer");
      },
      WeightSendSessionOptions{.max_concurrency = 4});
  ASSERT_THAT(send_session, IsOk());
  ASSERT_THAT((*send_session)->Start(), IsOk());

  EXPECT_THAT((*send_session)->GetDoneFuture().Await(), IsOk());
  EXPECT_THAT((*recv0)->GetDoneFuture().Await(), IsOk());
  EXPECT_THAT((*recv1)->GetDoneFuture().Await(), IsOk());

  // Both NIC channels of replica 0 were exercised by multi-NIC striping.
  const size_t expected_channels =
      static_cast<size_t>(GrpcTransportClientConfig{}.num_channels_per_peer);
  EXPECT_EQ(client.CachedChannelCount(replica0_nic0.address()),
            expected_channels);
  EXPECT_EQ(client.CachedChannelCount(replica0_nic1.address()),
            expected_channels);

  for (const TestSendTransportRouter* router :
       {&replica0_router, &replica1_router}) {
    EXPECT_THAT(router->ReadHostBuffer(0, 0),
                ElementsAre(1, 2, 3, 4, 5, 6, 7, 8));
    EXPECT_THAT(router->ReadHostBuffer(0, 1),
                ElementsAre(1, 2, 3, 4, 5, 6, 7, 8));
    EXPECT_THAT(router->ReadHostBuffer(1, 0),
                ElementsAre(10, 11, 20, 21, 30, 31));
    EXPECT_THAT(router->ReadHostBuffer(2, 0),
                ElementsAre(0, 41, 42, 0, 0, 43, 44, 0, 0, 45, 46, 0));
    std::vector<uint8_t> expected_t3(32, 0);
    for (int o = 0; o < 2; ++o) {
      for (int m = 0; m < 2; ++m) {
        for (int k = 0; k < 4; ++k) {
          expected_t3[o * 16 + m * 8 + k] = t3_s0[o * 16 + m * 6 + k];
        }
      }
    }
    EXPECT_EQ(router->ReadHostBuffer(3, 0), expected_t3);
  }

  replica0_nic0.Stop();
  replica0_nic1.Stop();
  replica1_nic0.Stop();
}

TEST(WeightSendSessionTest,
     HostPlanPushSendReadyOrderPipeliningAndValidationErrors) {
  TestSendTransportRouter router;
  router.AddHostBuffer(/*buffer_id=*/0, /*shard_id=*/0, /*size_bytes=*/4, 0);
  router.AddHostBuffer(/*buffer_id=*/1, /*shard_id=*/0, /*size_bytes=*/4, 0);

  auto make_two_tensor_plan = [](::tpu_sync::proto::PlanRole role) {
    auto plan = std::make_shared<::tpu_sync::proto::HostTransferPlan>();
    plan->set_role(role);
    plan->set_host_id(0);
    for (int t_idx = 0; t_idx < 2; ++t_idx) {
      auto* t = plan->add_tensors();
      t->set_tensor_index(t_idx);
      t->set_staging_format(
          ::tpu_sync::proto::STAGING_FORMAT_ROW_MAJOR_LOGICAL);
      auto* op = t->add_ops();
      op->set_src_host(0);
      op->set_src_local_shard_idx(0);
      auto* dt = op->add_dst_targets();
      dt->set_host(0);
      dt->add_local_shard_indices(0);
      op->mutable_desc()->set_run_bytes(4);
    }
    auto* b10 = plan->add_bundles();
    b10->set_bundle_id(10);
    b10->add_tensor_indices(0);
    auto* b20 = plan->add_bundles();
    b20->set_bundle_id(20);
    b20->add_tensor_indices(1);
    return plan;
  };

  auto send_plan = make_two_tensor_plan(::tpu_sync::proto::PLAN_ROLE_SEND);
  auto recv_plan = make_two_tensor_plan(::tpu_sync::proto::PLAN_ROLE_RECV);

  constexpr uint64_t kUuid = 9301;
  absl::Mutex cb_mu;
  std::vector<uint64_t> recv_order;
  auto [t1_recvd_promise, t1_recvd_future] = tsl::MakePromise<>();
  auto recv_session = WeightReceiveSession::CreatePushReceiveSession(
      kUuid, *recv_plan, /*bundle_ids=*/{},
      [&](uint64_t b, uint32_t s) { return router.GetHostBuffer(b, s); },
      WeightReceiveSessionOptions{
          .on_layer_received =
              [&](uint64_t layer_idx) {
                absl::MutexLock lock(cb_mu);
                recv_order.push_back(layer_idx);
                if (layer_idx == 1 && t1_recvd_promise) {
                  t1_recvd_promise.Set(absl::OkStatus());
                }
                return absl::OkStatus();
              },
      });
  ASSERT_THAT(recv_session, IsOk());
  router.RegisterPushReceiveSession(kUuid, *recv_session);

  GrpcTransportServer server(&router);
  ASSERT_THAT(server.Start(0), IsOkAndHolds(Gt(0)));
  ASSERT_THAT((*recv_session)->Start(), IsOk());

  // Tensor 1 becomes ready before Tensor 0; ready-order dispatch sends Tensor 1
  // immediately without head-of-line blocking on Tensor 0.
  auto [p0, f0] = tsl::MakePromise<>();
  auto [p1, f1] = tsl::MakePromise<>();
  const std::vector<uint8_t> src0 = {1, 2, 3, 4};
  const std::vector<uint8_t> src1 = {5, 6, 7, 8};

  std::vector<::tpu_sync::proto::JobEntityProto> dst_jobs(1);
  dst_jobs[0].set_job_id("sampler-0");
  auto* d0 = dst_jobs[0].add_workers()->add_devices();
  d0->set_device_id(0);
  d0->add_data_endpoints(server.address());

  GrpcTransportClient client;
  auto send_session = WeightSendSession::CreatePushSendSession(
      &client, kUuid, send_plan, /*bundle_ids=*/{}, dst_jobs,
      [&](uint64_t buffer_id,
          uint32_t) -> absl::StatusOr<absl::Span<const uint8_t>> {
        return buffer_id == 0 ? absl::MakeConstSpan(src0)
                              : absl::MakeConstSpan(src1);
      },
      WeightSendSessionOptions{
          .data_ready_future_provider =
              [f0 = f0, f1 = f1](size_t layer_idx) {
                return layer_idx == 0 ? f0 : f1;
              },
          .max_concurrency = 1,
      });
  ASSERT_THAT(send_session, IsOk());
  ASSERT_THAT((*send_session)->Start(), IsOk());

  p1.Set(absl::OkStatus());
  ASSERT_THAT(t1_recvd_future.Await(), IsOk());
  p0.Set(absl::OkStatus());

  EXPECT_THAT((*send_session)->GetDoneFuture().Await(), IsOk());
  EXPECT_THAT((*recv_session)->GetDoneFuture().Await(), IsOk());
  {
    absl::MutexLock lock(cb_mu);
    EXPECT_THAT(recv_order, ElementsAre(1, 0));
  }

  // OOB CopyDescriptor fails asynchronously in WorkerLoop without crashing.
  {
    auto oob_plan = std::make_shared<::tpu_sync::proto::HostTransferPlan>();
    oob_plan->set_role(::tpu_sync::proto::PLAN_ROLE_SEND);
    oob_plan->set_host_id(0);
    auto* op = oob_plan->add_tensors()->add_ops();
    op->set_src_host(0);
    op->set_src_local_shard_idx(0);
    auto* dt = op->add_dst_targets();
    dt->set_host(0);
    dt->add_local_shard_indices(0);
    op->mutable_desc()->set_src_byte_offset(2);
    op->mutable_desc()->set_run_bytes(4);  // Exceeds 4-byte src0.

    auto oob_session = WeightSendSession::CreatePushSendSession(
        &client, kUuid + 1, oob_plan, /*bundle_ids=*/{}, dst_jobs,
        [&](uint64_t, uint32_t) { return absl::MakeConstSpan(src0); });
    ASSERT_THAT(oob_session, IsOk());
    ASSERT_THAT((*oob_session)->Start(), IsOk());
    EXPECT_THAT((*oob_session)->GetDoneFuture().Await(),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("exceeds host buffer size")));
  }

  // CopyOps with src_host != host_id are dropped cleanly (no transfer needed).
  {
    auto remote_only_plan =
        std::make_shared<::tpu_sync::proto::HostTransferPlan>();
    remote_only_plan->set_role(::tpu_sync::proto::PLAN_ROLE_SEND);
    remote_only_plan->set_host_id(0);
    auto* op = remote_only_plan->add_tensors()->add_ops();
    op->set_src_host(1);  // Belongs to another source host; must be dropped.
    op->set_src_local_shard_idx(99);
    auto* dt = op->add_dst_targets();
    dt->set_host(0);
    dt->add_local_shard_indices(0);
    op->mutable_desc()->set_run_bytes(4);

    auto dropped_session = WeightSendSession::CreatePushSendSession(
        &client, kUuid + 2, remote_only_plan, /*bundle_ids=*/{}, /*dst_jobs=*/{},
        [&](uint64_t, uint32_t) {
          return absl::FailedPreconditionError("must not read remote shard");
        });
    ASSERT_THAT(dropped_session, IsOk());
    ASSERT_THAT((*dropped_session)->Start(), IsOk());
    EXPECT_THAT((*dropped_session)->GetDoneFuture().Await(), IsOk());
  }

  // Missing dst_host worker in dst_jobs fails synchronously on create.
  {
    auto plan_dst1 = std::make_shared<::tpu_sync::proto::HostTransferPlan>();
    plan_dst1->set_role(::tpu_sync::proto::PLAN_ROLE_SEND);
    plan_dst1->set_host_id(0);
    auto* op = plan_dst1->add_tensors()->add_ops();
    op->set_src_host(0);
    op->set_src_local_shard_idx(0);
    auto* dt = op->add_dst_targets();
    dt->set_host(1);  // dst_jobs[0] only has 1 worker (host 0).
    dt->add_local_shard_indices(0);
    op->mutable_desc()->set_run_bytes(4);
    EXPECT_THAT(
        WeightSendSession::CreatePushSendSession(
            &client, kUuid + 3, plan_dst1, /*bundle_ids=*/{}, dst_jobs,
            [&](uint64_t, uint32_t) { return absl::MakeConstSpan(src0); }),
        StatusIs(absl::StatusCode::kInvalidArgument,
                 HasSubstr("missing worker for dst_host=1")));
  }

  // Excessive chunk expansion (including zero-stride loops) is rejected before
  // allocating or looping (general, gather, and outer-loop scatter cases).
  struct LoopSpec {
    int64_t count;
    int64_t src_stride;
    int64_t dst_stride;
  };
  auto expect_expansion_rejected = [&](uint64_t test_uuid,
                                       const std::vector<LoopSpec>& loops) {
    auto huge_plan = std::make_shared<::tpu_sync::proto::HostTransferPlan>();
    huge_plan->set_role(::tpu_sync::proto::PLAN_ROLE_SEND);
    huge_plan->set_host_id(0);
    auto* op = huge_plan->add_tensors()->add_ops();
    op->set_src_host(0);
    op->set_src_local_shard_idx(0);
    auto* dt = op->add_dst_targets();
    dt->set_host(0);
    dt->add_local_shard_indices(0);
    op->mutable_desc()->set_run_bytes(2);
    for (const LoopSpec& spec : loops) {
      auto* l = op->mutable_desc()->add_loops();
      l->set_count(spec.count);
      l->set_src_stride_bytes(spec.src_stride);
      l->set_dst_stride_bytes(spec.dst_stride);
    }
    auto huge_session = WeightSendSession::CreatePushSendSession(
        &client, test_uuid, huge_plan, /*bundle_ids=*/{}, dst_jobs,
        [&](uint64_t, uint32_t) { return absl::MakeConstSpan(src0); });
    ASSERT_THAT(huge_session, IsOk());
    ASSERT_THAT((*huge_session)->Start(), IsOk());
    EXPECT_THAT((*huge_session)->GetDoneFuture().Await(),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("chunk expansion exceeds limit")));
  };
  // General zero-stride inner loop exceeding 1M chunks.
  expect_expansion_rejected(kUuid + 4, {{2'000'000, 0, 0}});
  // Gather loop (dst_stride == run_bytes == 2) exceeding 1M items (1 + 1M).
  expect_expansion_rejected(kUuid + 5, {{1'000'000, 0, 2}});
  // Outer zero-stride loop exceeding 1M scatter chunks.
  expect_expansion_rejected(kUuid + 6, {{1'000'001, 0, 0}, {2, 2, 4}});

  // Non-empty HostTransferPlan.bundles must have non-empty tensor_indices and
  // form an exact partition of host_plan.tensors().
  {
    auto empty_bundle_plan =
        std::make_shared<::tpu_sync::proto::HostTransferPlan>(*send_plan);
    auto* empty_b = empty_bundle_plan->add_bundles();
    empty_b->set_bundle_id(30);
    EXPECT_THAT(
        WeightSendSession::CreatePushSendSession(
            &client, kUuid + 7, empty_bundle_plan, /*bundle_ids=*/{}, dst_jobs,
            [&](uint64_t, uint32_t) { return absl::MakeConstSpan(src0); }),
        StatusIs(absl::StatusCode::kInvalidArgument,
                 HasSubstr("non-empty tensor_indices")));

    auto partial_bundle_plan =
        std::make_shared<::tpu_sync::proto::HostTransferPlan>(*send_plan);
    partial_bundle_plan->mutable_bundles()->RemoveLast();  // Drops tensor 1.
    EXPECT_THAT(
        WeightSendSession::CreatePushSendSession(
            &client, kUuid + 8, partial_bundle_plan, /*bundle_ids=*/{},
            dst_jobs,
            [&](uint64_t, uint32_t) { return absl::MakeConstSpan(src0); }),
        StatusIs(absl::StatusCode::kInvalidArgument,
                 HasSubstr("partition all tensors")));
  }

  server.Stop();
}

TEST(WeightSendSessionTest,
     PullSendSessionPublishesAndServesMultiReplicaPairedPullReceive) {
  constexpr uint64_t kUuid = 6001;
  constexpr int32_t kSrcHost = 1;
  constexpr int32_t kDstHost = 2;

  WeightBundleRegistry registry;
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<ControlPipe> control_pipe,
                       CreateGrpcControlPipe());
  control_pipe->server()
      ->dispatcher()
      .RegisterHandler<::tpu_sync::proto::PublishBundlesRequest>(
          [&](const ControlContext&,
              const ::tpu_sync::proto::PublishBundlesRequest& req)
              -> absl::StatusOr<::tpu_sync::proto::PublishBundlesResponse> {
            ABSL_RETURN_IF_ERROR(registry.PublishBundles(
                req.uuid(), req.bundle_ids(), req.peer_endpoint()));
            return ::tpu_sync::proto::PublishBundlesResponse{};
          });
  control_pipe->server()
      ->dispatcher()
      .RegisterHandler<::tpu_sync::proto::GetAvailablePeersRequest>(
          [&](const ControlContext&,
              const ::tpu_sync::proto::GetAvailablePeersRequest& req)
              -> absl::StatusOr<::tpu_sync::proto::GetAvailablePeersResponse> {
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

  TestSendTransportRouter src_router;
  GrpcTransportServer src_server(&src_router);
  ASSERT_THAT(src_server.Start(0), IsOkAndHolds(Gt(0)));

  // Source tensor 0: 8 bytes laid out as 2 rows of 4 bytes; strided gather
  // takes bytes [0,1] and [4,5] -> dst [0..3].
  // Also include a remote op (src_host=0) that PullSendSession must drop.
  std::vector<uint8_t> src_t0 = {10, 11, 99, 99, 20, 21, 99, 99};
  auto send_plan = std::make_shared<::tpu_sync::proto::HostTransferPlan>();
  send_plan->set_role(::tpu_sync::proto::PLAN_ROLE_SEND);
  send_plan->set_host_id(kSrcHost);
  {
    auto* t0 = send_plan->add_tensors();
    t0->set_tensor_index(0);
    auto* local_op = t0->add_ops();
    local_op->set_src_host(kSrcHost);
    local_op->set_src_local_shard_idx(0);
    auto* dt = local_op->add_dst_targets();
    dt->set_host(kDstHost);
    dt->add_local_shard_indices(0);
    dt->add_local_shard_indices(1);
    auto* desc = local_op->mutable_desc();
    desc->set_src_byte_offset(0);
    desc->set_dst_byte_offset(0);
    desc->set_run_bytes(2);
    auto* loop = desc->add_loops();
    loop->set_count(2);
    loop->set_src_stride_bytes(4);
    loop->set_dst_stride_bytes(2);

    auto* remote_op = t0->add_ops();
    remote_op->set_src_host(0);  // Must be ignored by src_host=1.
    remote_op->set_src_local_shard_idx(99);
    auto* rdt = remote_op->add_dst_targets();
    rdt->set_host(kDstHost);
    rdt->add_local_shard_indices(0);
    remote_op->mutable_desc()->set_run_bytes(4);
  }
  {
    auto* b10 = send_plan->add_bundles();
    b10->set_bundle_id(10);
    b10->add_tensor_indices(0);
  }

  auto [ready_promise, ready_future] = tsl::MakePromise<>();
  WeightSendSessionOptions send_opts;
  send_opts.expected_pull_count = 2;  // Two destination replicas.
  send_opts.control_pipe = control_pipe.get();
  send_opts.bundle_controllers = {{10, controller_addr}};
  send_opts.publish_peer_endpoint = src_server.address();
  send_opts.data_ready_future_provider =
      [ready_future = ready_future](size_t /*major_dim*/) {
        return ready_future;
      };

  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> send_session,
      WeightSendSession::CreatePullSendSession(
          kUuid, send_plan, /*bundle_ids=*/{},
          [&](uint64_t buffer_id,
              uint32_t shard_id) -> absl::StatusOr<absl::Span<const uint8_t>> {
            if (buffer_id == 0 && shard_id == 0) {
              return absl::MakeConstSpan(src_t0);
            }
            return absl::FailedPreconditionError("unexpected buffer lookup");
          },
          std::move(send_opts)));
  src_router.RegisterSession(kUuid, send_session);
  ASSERT_THAT(send_session->Start(), IsOk());

  // Verify PublishBundlesRequest registered bundle 10.
  EXPECT_THAT(registry.GetAvailablePeers(kUuid, /*bundle_id=*/10),
              IsOkAndHolds(ElementsAre(src_server.address())));

  // Build matching RECV plan for kDstHost.
  ::tpu_sync::proto::HostTransferPlan recv_plan;
  recv_plan.set_role(::tpu_sync::proto::PLAN_ROLE_RECV);
  recv_plan.set_host_id(kDstHost);
  {
    auto* t0 = recv_plan.add_tensors();
    t0->set_tensor_index(0);
    auto* op = t0->add_ops();
    op->set_src_host(kSrcHost);
    op->set_src_local_shard_idx(0);
    auto* dt = op->add_dst_targets();
    dt->set_host(kDstHost);
    dt->add_local_shard_indices(0);
    dt->add_local_shard_indices(1);
    op->mutable_desc()->set_run_bytes(4);
  }
  {
    auto* b10 = recv_plan.add_bundles();
    b10->set_bundle_id(10);
    b10->add_tensor_indices(0);
  }

  // Replica 0 pulls while D2H is still pending; resolving ready_promise
  // unblocks it, but PullSendSession remains active until replica 1 pulls.
  GrpcTransportClient client;
  std::vector<uint8_t> r0_slot0(4, 0);
  std::vector<uint8_t> r0_slot1(4, 0);
  WeightReceiveSessionOptions recv0_opts;
  recv0_opts.control_pipe = control_pipe.get();
  recv0_opts.bundle_controllers = {{10, controller_addr}};
  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> recv0,
      WeightReceiveSession::CreatePullReceiveSession(
          &client, kUuid, recv_plan, /*bundle_ids=*/{},
          [&](uint64_t buffer_id,
              uint32_t shard_id) -> absl::StatusOr<absl::Span<uint8_t>> {
            if (buffer_id == 0 && shard_id == 0)
              return absl::MakeSpan(r0_slot0);
            if (buffer_id == 0 && shard_id == 1)
              return absl::MakeSpan(r0_slot1);
            return absl::NotFoundError("unknown");
          },
          std::move(recv0_opts)));
  ASSERT_THAT(recv0->Start(), IsOk());

  // Release D2H readiness; replica 0 completes while send_session still waits
  // for replica 1.
  ready_promise.Set(absl::OkStatus());
  EXPECT_THAT(recv0->GetDoneFuture().Await(), IsOk());
  EXPECT_THAT(r0_slot0, ElementsAre(10, 11, 20, 21));
  EXPECT_THAT(r0_slot1, ElementsAre(10, 11, 20, 21));
  EXPECT_FALSE(send_session->GetDoneFuture().IsReady());

  // Replica 1 pulls and completes PullSendSession.
  std::vector<uint8_t> r1_slot0(4, 0);
  std::vector<uint8_t> r1_slot1(4, 0);
  WeightReceiveSessionOptions recv1_opts;
  recv1_opts.control_pipe = control_pipe.get();
  recv1_opts.bundle_controllers = {{10, controller_addr}};
  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> recv1,
      WeightReceiveSession::CreatePullReceiveSession(
          &client, kUuid, recv_plan, /*bundle_ids=*/{},
          [&](uint64_t buffer_id,
              uint32_t shard_id) -> absl::StatusOr<absl::Span<uint8_t>> {
            if (buffer_id == 0 && shard_id == 0)
              return absl::MakeSpan(r1_slot0);
            if (buffer_id == 0 && shard_id == 1)
              return absl::MakeSpan(r1_slot1);
            return absl::NotFoundError("unknown");
          },
          std::move(recv1_opts)));
  ASSERT_THAT(recv1->Start(), IsOk());
  EXPECT_THAT(recv1->GetDoneFuture().Await(), IsOk());
  EXPECT_THAT(r1_slot0, ElementsAre(10, 11, 20, 21));
  EXPECT_THAT(r1_slot1, ElementsAre(10, 11, 20, 21));
  EXPECT_THAT(send_session->GetDoneFuture().Await(), IsOk());

  control_pipe->server()->Stop();
  src_server.Stop();
}

TEST(WeightSendSessionTest, PullSendSessionValidationAndEdgeCases) {
  std::vector<uint8_t> src0 = {1, 2, 3, 4};
  auto provider = [&](uint64_t,
                      uint32_t) -> absl::StatusOr<absl::Span<const uint8_t>> {
    return absl::MakeConstSpan(src0);
  };
  auto plan = MakeSingleTensorPlan(::tpu_sync::proto::PLAN_ROLE_SEND,
                                   /*tensor_index=*/0, /*run_bytes=*/4,
                                   /*bundle_id=*/10);

  EXPECT_THAT(
      WeightSendSession::CreatePullSendSession(
          /*uuid=*/0, plan, {}, provider),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("positive uuid")));
  EXPECT_THAT(WeightSendSession::CreatePullSendSession(
                  6100, plan, {}, /*host_buffer_provider=*/nullptr),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("ConstHostBufferProvider")));
  EXPECT_THAT(WeightSendSession::CreatePullSendSession(
                  6100, /*host_plan=*/nullptr, {}, provider),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("HostTransferPlan")));

  auto recv_role = MakeSingleTensorPlan(::tpu_sync::proto::PLAN_ROLE_RECV);
  EXPECT_THAT(
      WeightSendSession::CreatePullSendSession(6100, recv_role, {}, provider),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("PLAN_ROLE_SEND")));

  {
    WeightSendSessionOptions opts;
    opts.bundle_controllers = {{10, "127.0.0.1:1234"}};
    opts.publish_peer_endpoint = "127.0.0.1:5678";
    EXPECT_THAT(WeightSendSession::CreatePullSendSession(
                    6100, plan, {}, provider, std::move(opts)),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("control_pipe")));
  }
  {
    TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<ControlPipe> control_pipe,
                         CreateGrpcControlPipe());
    WeightSendSessionOptions opts;
    opts.control_pipe = control_pipe.get();
    opts.bundle_controllers = {{10, "127.0.0.1:1234"}};
    EXPECT_THAT(WeightSendSession::CreatePullSendSession(
                    6100, plan, {}, provider, std::move(opts)),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("publish_peer_endpoint")));

    WeightSendSessionOptions missing_bundle_opts;
    missing_bundle_opts.control_pipe = control_pipe.get();
    missing_bundle_opts.bundle_controllers = {{99, "127.0.0.1:1234"}};
    missing_bundle_opts.publish_peer_endpoint = "127.0.0.1:5678";
    EXPECT_THAT(WeightSendSession::CreatePullSendSession(
                    6100, plan, {}, provider, std::move(missing_bundle_opts)),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("bundle_id=10")));
  }

  // Unknown buffer_id returns NotFound without invoking
  // data_ready_future_provider.
  bool provider_called_for_unknown = false;
  WeightSendSessionOptions opts;
  opts.data_ready_future_provider = [&](size_t major_dim) {
    if (major_dim != 0) {
      provider_called_for_unknown = true;
    }
    return tsl::Future<>(absl::OkStatus());
  };
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<::tpu_raiden::TransferSession> session,
                       WeightSendSession::CreatePullSendSession(
                           6101, plan, {}, provider, std::move(opts)));
  ASSERT_THAT(session->Start(), IsOk());
  auto pull_session = std::dynamic_pointer_cast<WeightSendSession>(session);
  ASSERT_NE(pull_session, nullptr);
  EXPECT_THAT(
      pull_session->OnPullChunks(PullChunksRequest{
          .uuid = 6101, .buffer_id = 999, .shard_id = 0, .chunk_batch_id = 0}),
      StatusIs(absl::StatusCode::kNotFound));
  EXPECT_FALSE(provider_called_for_unknown);
  session->Finish(absl::OkStatus());
  EXPECT_THAT(session->GetDoneFuture().Await(), IsOk());

  // Empty / remote-only plan completes immediately on Start().
  auto remote_only_plan =
      std::make_shared<::tpu_sync::proto::HostTransferPlan>();
  remote_only_plan->set_role(::tpu_sync::proto::PLAN_ROLE_SEND);
  remote_only_plan->set_host_id(0);
  auto* op = remote_only_plan->add_tensors()->add_ops();
  op->set_src_host(1);
  op->set_src_local_shard_idx(0);
  auto* dt = op->add_dst_targets();
  dt->set_host(0);
  dt->add_local_shard_indices(0);
  op->mutable_desc()->set_run_bytes(4);
  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> empty_session,
      WeightSendSession::CreatePullSendSession(
          6102, remote_only_plan, {}, [](uint64_t, uint32_t) {
            return absl::FailedPreconditionError("must not read remote shard");
          }));
  ASSERT_THAT(empty_session->Start(), IsOk());
  EXPECT_THAT(empty_session->GetDoneFuture().Await(), IsOk());

  // Destroying an unfinished PullSendSession resolves GetDoneFuture() with
  // CancelledError rather than leaving the promise unset.
  tsl::Future<> abandoned_done;
  {
    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<::tpu_raiden::TransferSession> abandoned_session,
        WeightSendSession::CreatePullSendSession(6103, plan, {}, provider));
    ASSERT_THAT(abandoned_session->Start(), IsOk());
    abandoned_done = abandoned_session->GetDoneFuture();
    EXPECT_FALSE(abandoned_done.IsReady());
  }
  EXPECT_THAT(abandoned_done.Await(),
              StatusIs(absl::StatusCode::kCancelled,
                       HasSubstr("PullSendSession destroyed")));
}

}  // namespace
}  // namespace tpu_raiden::weight_sync

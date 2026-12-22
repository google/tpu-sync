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

#include "tpu_sync/weight_sync/weight_transfer_session_manager.h"

#include <chrono>  // NOLINT(build/c++11)
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/notification.h"
#include "absl/types/span.h"
#include "xla/tsl/concurrency/future.h"
#include "xla/tsl/platform/statusor.h"  // IWYU pragma: keep
#include "tpu_sync/proto/transfer_plan.pb.h"
#include "tpu_sync/proto/weight_transfer_service.pb.h"
#include "tpu_sync/transport/transfer_session.h"
#include "tpu_sync/weight_sync/lib/grpc_transport_client.h"
#include "tpu_sync/weight_sync/lib/grpc_transport_service.h"
#include "tpu_sync/weight_sync/weight_grpc_transport_delegate.h"

namespace tpu_raiden::weight_sync {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::Gt;
using ::testing::NotNull;

std::shared_ptr<const ::tpu_sync::proto::HostTransferPlan> MakeEmptyHostPlan(
    ::tpu_sync::proto::PlanRole role) {
  auto plan = std::make_shared<::tpu_sync::proto::HostTransferPlan>();
  plan->set_role(role);
  plan->set_host_id(0);
  return plan;
}

std::shared_ptr<const ::tpu_sync::proto::HostTransferPlan>
MakeSingleTensorHostPlan(::tpu_sync::proto::PlanRole role,
                         int64_t size_bytes = 4) {
  auto plan = std::make_shared<::tpu_sync::proto::HostTransferPlan>();
  plan->set_role(role);
  plan->set_host_id(0);
  auto* tensor = plan->add_tensors();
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

std::vector<::tpu_sync::proto::JobEntityProto> MakeSingleDstJob(
    const std::string& job_id, const std::string& data_endpoint) {
  ::tpu_sync::proto::JobEntityProto job;
  job.set_job_id(job_id);
  auto* device = job.add_workers()->add_devices();
  device->set_device_id(0);
  device->add_data_endpoints(data_endpoint);
  return {std::move(job)};
}

TEST(WeightTransferSessionManagerTest,
     EnforcesSingleTransferAndSingleReceiveWhileAllowingSameTransferSends) {
  std::vector<uint8_t> staging(8, 0);
  auto provider = [&](uint64_t,
                      uint32_t) -> absl::StatusOr<absl::Span<uint8_t>> {
    return absl::MakeSpan(staging);
  };

  GrpcTransportClient client;
  WeightGrpcTransportDelegate delegate(provider);
  WeightTransferSessionManager manager(&client, &delegate, provider,
                                       /*control_pipe=*/nullptr);

  EXPECT_THAT(manager.GetSession(1), StatusIs(absl::StatusCode::kNotFound));

  auto recv_plan =
      MakeSingleTensorHostPlan(::tpu_sync::proto::PLAN_ROLE_RECV, 4);
  auto empty_send_plan = MakeEmptyHostPlan(::tpu_sync::proto::PLAN_ROLE_SEND);

  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> recv1,
      manager.CreateSession(/*session_id=*/1,
                            WeightTransferSessionType::kPushReceive,
                            /*uuid=*/100, recv_plan, /*bundle_ids=*/{},
                            /*dst_jobs=*/{}));
  ASSERT_THAT(recv1, NotNull());
  EXPECT_THAT(manager.GetSession(1), IsOkAndHolds(recv1));
  EXPECT_THAT(delegate.GetSession(100), IsOkAndHolds(recv1));
  EXPECT_FALSE(recv1->TryBeginOp());

  // Second receive (same uuid or different uuid) fails with FailedPrecondition.
  EXPECT_THAT(manager.CreateSession(/*session_id=*/2,
                                    WeightTransferSessionType::kPushReceive,
                                    /*uuid=*/100, recv_plan, /*bundle_ids=*/{},
                                    /*dst_jobs=*/{}),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(manager.CreateSession(/*session_id=*/3,
                                    WeightTransferSessionType::kPushReceive,
                                    /*uuid=*/101, recv_plan, /*bundle_ids=*/{},
                                    /*dst_jobs=*/{}),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  // Send session for a different transfer uuid is also rejected.
  EXPECT_THAT(manager.CreateSession(/*session_id=*/4,
                                    WeightTransferSessionType::kPushSend,
                                    /*uuid=*/101, empty_send_plan,
                                    /*bundle_ids=*/{}, /*dst_jobs=*/{}),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  // Multiple concurrent send sessions for the SAME transfer uuid=100 succeed
  // alongside the active receive session (for weight relay).
  ABSL_ASSERT_OK(manager.CreateSession(/*session_id=*/10,
                                       WeightTransferSessionType::kPushSend,
                                       /*uuid=*/100, empty_send_plan,
                                       /*bundle_ids=*/{}, /*dst_jobs=*/{}));
  ABSL_ASSERT_OK(manager.CreateSession(/*session_id=*/11,
                                       WeightTransferSessionType::kPushSend,
                                       /*uuid=*/100, empty_send_plan,
                                       /*bundle_ids=*/{}, /*dst_jobs=*/{}));
  ABSL_ASSERT_OK(manager.GetSession(10));
  ABSL_ASSERT_OK(manager.GetSession(11));

  // Duplicate active session_id fails with AlreadyExistsError.
  EXPECT_THAT(manager.CreateSession(/*session_id=*/10,
                                    WeightTransferSessionType::kPushSend,
                                    /*uuid=*/100, empty_send_plan,
                                    /*bundle_ids=*/{}, /*dst_jobs=*/{}),
              StatusIs(absl::StatusCode::kAlreadyExists));

  // Even after recv1 settles, GetSession reports NotFound and a different
  // transfer uuid is still rejected while send sessions for uuid=100 exist.
  ABSL_ASSERT_OK(recv1->Start());
  ABSL_ASSERT_OK(recv1->OnDataReceived(0, {}, {}));
  ABSL_EXPECT_OK(recv1->GetDoneFuture().Await());
  EXPECT_THAT(manager.GetSession(1), StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(manager.CreateSession(/*session_id=*/6,
                                    WeightTransferSessionType::kPushReceive,
                                    /*uuid=*/101, recv_plan, /*bundle_ids=*/{},
                                    /*dst_jobs=*/{}),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  // A new receive for the same transfer uuid=100 lazily evicts settled recv1
  // (even reusing session_id=1).
  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> recv2,
      manager.CreateSession(/*session_id=*/1,
                            WeightTransferSessionType::kPushReceive,
                            /*uuid=*/100, recv_plan, /*bundle_ids=*/{},
                            /*dst_jobs=*/{}));
  ASSERT_THAT(recv2, NotNull());
  EXPECT_THAT(manager.GetSession(1), IsOkAndHolds(recv2));
  EXPECT_THAT(delegate.GetSession(100), IsOkAndHolds(recv2));
  EXPECT_NE(recv2, recv1);
}

TEST(WeightTransferSessionManagerTest,
     AllowsNextTransferAfterAllSessionsSettle) {
  std::vector<uint8_t> staging(8, 0);
  auto provider = [&](uint64_t,
                      uint32_t) -> absl::StatusOr<absl::Span<uint8_t>> {
    return absl::MakeSpan(staging);
  };

  GrpcTransportClient client;
  WeightGrpcTransportDelegate delegate(provider);
  WeightTransferSessionManager manager(&client, &delegate, provider,
                                       /*control_pipe=*/nullptr);

  auto recv_plan =
      MakeSingleTensorHostPlan(::tpu_sync::proto::PLAN_ROLE_RECV, 4);
  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> recv1,
      manager.CreateSession(/*session_id=*/20,
                            WeightTransferSessionType::kPushReceive,
                            /*uuid=*/102, recv_plan, /*bundle_ids=*/{},
                            /*dst_jobs=*/{}));
  ASSERT_THAT(recv1, NotNull());
  EXPECT_THAT(manager.GetSession(20), IsOkAndHolds(recv1));
  EXPECT_THAT(delegate.GetSession(102), IsOkAndHolds(recv1));

  // Different transfer uuid is rejected while uuid=102 is active.
  EXPECT_THAT(manager.CreateSession(/*session_id=*/22,
                                    WeightTransferSessionType::kPushReceive,
                                    /*uuid=*/103, recv_plan,
                                    /*bundle_ids=*/{}, /*dst_jobs=*/{}),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  // Once all sessions of uuid=102 settle, uuid=103 lazily evicts and succeeds.
  recv1->Finish(absl::OkStatus());
  ABSL_EXPECT_OK(recv1->GetDoneFuture().Await());
  EXPECT_THAT(manager.GetSession(20), StatusIs(absl::StatusCode::kNotFound));
  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> recv2,
      manager.CreateSession(/*session_id=*/22,
                            WeightTransferSessionType::kPushReceive,
                            /*uuid=*/103, recv_plan, /*bundle_ids=*/{},
                            /*dst_jobs=*/{}));
  EXPECT_THAT(delegate.GetSession(102), StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(manager.GetSession(22), IsOkAndHolds(recv2));
  EXPECT_THAT(delegate.GetSession(103), IsOkAndHolds(recv2));
}

TEST(WeightTransferSessionManagerTest,
     DeleteSessionCancelsDrainsAndUnregisters) {
  std::vector<uint8_t> staging(4, 0);
  auto provider = [&](uint64_t,
                      uint32_t) -> absl::StatusOr<absl::Span<uint8_t>> {
    return absl::MakeSpan(staging);
  };

  GrpcTransportClient client;
  WeightGrpcTransportDelegate delegate(provider);
  WeightTransferSessionManager manager(&client, &delegate, provider,
                                       /*control_pipe=*/nullptr);

  EXPECT_THAT(manager.DeleteSession(999, absl::CancelledError("not found")),
              StatusIs(absl::StatusCode::kNotFound));

  auto recv_plan =
      MakeSingleTensorHostPlan(::tpu_sync::proto::PLAN_ROLE_RECV, 4);
  auto empty_send_plan = MakeEmptyHostPlan(::tpu_sync::proto::PLAN_ROLE_SEND);

  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> recv,
      manager.CreateSession(/*session_id=*/1,
                            WeightTransferSessionType::kPushReceive,
                            /*uuid=*/200, recv_plan, /*bundle_ids=*/{},
                            /*dst_jobs=*/{}));
  EXPECT_THAT(manager.GetSession(1), IsOkAndHolds(recv));
  ABSL_ASSERT_OK(recv->Start());

  // Hold an in-flight operation so DeleteSession must wait for drain.
  ASSERT_TRUE(recv->TryBeginOp());

  absl::Notification delete_done;
  absl::Status delete_status;
  std::thread deleter([&]() {
    delete_status =
        manager.DeleteSession(1, absl::AbortedError("manual delete"));
    delete_done.Notify();
  });

  while (!recv->IsDraining()) {
    std::this_thread::yield();
  }
  EXPECT_FALSE(delete_done.HasBeenNotified());
  EXPECT_FALSE(recv->GetDoneFuture().IsReady());

  // While receive is draining, creating another receive (or another transfer)
  // is rejected, while creating a send for the SAME transfer uuid=200 succeeds.
  EXPECT_THAT(manager.CreateSession(/*session_id=*/2,
                                    WeightTransferSessionType::kPushReceive,
                                    /*uuid=*/201, recv_plan, /*bundle_ids=*/{},
                                    /*dst_jobs=*/{}),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> send,
      manager.CreateSession(/*session_id=*/3,
                            WeightTransferSessionType::kPushSend, /*uuid=*/200,
                            empty_send_plan, /*bundle_ids=*/{},
                            /*dst_jobs=*/{}));
  EXPECT_THAT(manager.GetSession(3), IsOkAndHolds(send));

  // Ending the in-flight op lets DeleteSession finish draining recv.
  recv->EndOp();
  deleter.join();

  ABSL_EXPECT_OK(delete_status);
  EXPECT_THAT(recv->GetDoneFuture().Await(),
              StatusIs(absl::StatusCode::kAborted));
  EXPECT_THAT(manager.GetSession(1), StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(delegate.GetSession(200), StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(manager.DeleteSession(1, absl::CancelledError("already deleted")),
              StatusIs(absl::StatusCode::kNotFound));

  // Transfer uuid=201 is still rejected until the remaining send session of
  // transfer uuid=200 is also deleted.
  EXPECT_THAT(manager.CreateSession(/*session_id=*/2,
                                    WeightTransferSessionType::kPushReceive,
                                    /*uuid=*/201, recv_plan, /*bundle_ids=*/{},
                                    /*dst_jobs=*/{}),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  ABSL_EXPECT_OK(manager.DeleteSession(3, absl::AbortedError("delete send")));
  EXPECT_THAT(send->GetDoneFuture().Await(),
              StatusIs(absl::StatusCode::kAborted));
  EXPECT_THAT(manager.GetSession(3), StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(manager.DeleteSession(3, absl::CancelledError("already deleted")),
              StatusIs(absl::StatusCode::kNotFound));

  // Next transfer uuid=201 now succeeds.
  ABSL_ASSERT_OK(manager.CreateSession(/*session_id=*/2,
                                       WeightTransferSessionType::kPushReceive,
                                       /*uuid=*/201, recv_plan,
                                       /*bundle_ids=*/{}, /*dst_jobs=*/{}));
  ABSL_ASSERT_OK(manager.GetSession(2));
}

TEST(WeightTransferSessionManagerTest, EndToEndWeightRelayPush) {
  auto src_buf =
      std::make_shared<std::vector<uint8_t>>(std::vector<uint8_t>{1, 2, 3, 4});
  std::vector<uint8_t> relay_buf(4, 0);
  std::vector<uint8_t> dst1_buf(4, 0);
  std::vector<uint8_t> dst2_buf(4, 0);

  auto make_provider = [](std::vector<uint8_t>* buf) {
    return [buf](uint64_t, uint32_t) -> absl::StatusOr<absl::Span<uint8_t>> {
      return absl::MakeSpan(*buf);
    };
  };

  WeightGrpcTransportDelegate src_delegate(make_provider(src_buf.get()));
  WeightGrpcTransportDelegate relay_delegate(make_provider(&relay_buf));
  WeightGrpcTransportDelegate dst1_delegate(make_provider(&dst1_buf));
  WeightGrpcTransportDelegate dst2_delegate(make_provider(&dst2_buf));
  GrpcTransportServer src_server(&src_delegate);
  GrpcTransportServer relay_server(&relay_delegate);
  GrpcTransportServer dst1_server(&dst1_delegate);
  GrpcTransportServer dst2_server(&dst2_delegate);
  ASSERT_THAT(src_server.Start(0), IsOkAndHolds(Gt(0)));
  ASSERT_THAT(relay_server.Start(0), IsOkAndHolds(Gt(0)));
  ASSERT_THAT(dst1_server.Start(0), IsOkAndHolds(Gt(0)));
  ASSERT_THAT(dst2_server.Start(0), IsOkAndHolds(Gt(0)));

  GrpcTransportClient client;
  WeightTransferSessionManager src_mgr(&client, &src_delegate,
                                       make_provider(src_buf.get()),
                                       /*control_pipe=*/nullptr);
  WeightTransferSessionManager relay_mgr(&client, &relay_delegate,
                                         make_provider(&relay_buf),
                                         /*control_pipe=*/nullptr);
  WeightTransferSessionManager dst1_mgr(&client, &dst1_delegate,
                                        make_provider(&dst1_buf),
                                        /*control_pipe=*/nullptr);
  WeightTransferSessionManager dst2_mgr(&client, &dst2_delegate,
                                        make_provider(&dst2_buf),
                                        /*control_pipe=*/nullptr);

  auto send_plan =
      MakeSingleTensorHostPlan(::tpu_sync::proto::PLAN_ROLE_SEND, 4);
  auto recv_plan =
      MakeSingleTensorHostPlan(::tpu_sync::proto::PLAN_ROLE_RECV, 4);

  // 1. Push relay (single transfer uuid=301 across all hops: 1 receive + 2
  // concurrent sends on relay_mgr gated on layer-0 arrival).
  auto [layer0_promise, layer0_future] = tsl::MakePromise<>();
  auto shared_layer0_promise =
      std::make_shared<tsl::Promise<>>(std::move(layer0_promise));

  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> relay_recv,
      relay_mgr.CreateSession(
          /*session_id=*/1, WeightTransferSessionType::kPushReceive,
          /*uuid=*/301, recv_plan, /*bundle_ids=*/{}, /*dst_jobs=*/{},
          WeightTransferSessionOptions{
              .on_layer_received = [shared_layer0_promise](uint64_t) {
                shared_layer0_promise->Set(absl::OkStatus());
                return absl::OkStatus();
              }}));
  ABSL_ASSERT_OK(relay_recv->Start());

  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> dst1_recv,
      dst1_mgr.CreateSession(/*session_id=*/1,
                             WeightTransferSessionType::kPushReceive,
                             /*uuid=*/301, recv_plan, /*bundle_ids=*/{},
                             /*dst_jobs=*/{}));
  ABSL_ASSERT_OK(dst1_recv->Start());

  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> dst2_recv,
      dst2_mgr.CreateSession(/*session_id=*/1,
                             WeightTransferSessionType::kPushReceive,
                             /*uuid=*/301, recv_plan, /*bundle_ids=*/{},
                             /*dst_jobs=*/{}));
  ABSL_ASSERT_OK(dst2_recv->Start());

  auto ready_provider = [f = layer0_future](size_t) { return f; };
  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> relay_send1,
      relay_mgr.CreateSession(
          /*session_id=*/2, WeightTransferSessionType::kPushSend, /*uuid=*/301,
          send_plan, /*bundle_ids=*/{},
          MakeSingleDstJob("dst1", dst1_server.address()),
          WeightTransferSessionOptions{.data_ready_future_provider =
                                           ready_provider}));
  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> relay_send2,
      relay_mgr.CreateSession(
          /*session_id=*/3, WeightTransferSessionType::kPushSend, /*uuid=*/301,
          send_plan, /*bundle_ids=*/{},
          MakeSingleDstJob("dst2", dst2_server.address()),
          WeightTransferSessionOptions{.data_ready_future_provider =
                                           ready_provider}));
  ABSL_ASSERT_OK(relay_send1->Start());
  ABSL_ASSERT_OK(relay_send2->Start());

  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> src_send,
      src_mgr.CreateSession(
          /*session_id=*/1, WeightTransferSessionType::kPushSend, /*uuid=*/301,
          send_plan, /*bundle_ids=*/{},
          MakeSingleDstJob("relay", relay_server.address()),
          WeightTransferSessionOptions{.host_buffer_owner = src_buf}));
  ABSL_ASSERT_OK(src_send->Start());

  ABSL_EXPECT_OK(src_send->GetDoneFuture().Await());
  ABSL_EXPECT_OK(relay_recv->GetDoneFuture().Await());
  ABSL_EXPECT_OK(relay_send1->GetDoneFuture().Await());
  ABSL_EXPECT_OK(relay_send2->GetDoneFuture().Await());
  ABSL_EXPECT_OK(dst1_recv->GetDoneFuture().Await());
  ABSL_EXPECT_OK(dst2_recv->GetDoneFuture().Await());
  EXPECT_THAT(dst1_buf, ElementsAre(1, 2, 3, 4));
  EXPECT_THAT(dst2_buf, ElementsAre(1, 2, 3, 4));

  // 2. Subsequent push relay immediately afterward (transfer uuid=401 lazily
  // evicts prior settled transfer uuid=301).
  *src_buf = {9, 8, 7, 6};
  relay_buf.assign(4, 0);
  dst1_buf.assign(4, 0);

  auto [layer0_promise2, layer0_future2] = tsl::MakePromise<>();
  auto shared_layer0_promise2 =
      std::make_shared<tsl::Promise<>>(std::move(layer0_promise2));

  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> relay_recv2,
      relay_mgr.CreateSession(
          /*session_id=*/4, WeightTransferSessionType::kPushReceive,
          /*uuid=*/401, recv_plan, /*bundle_ids=*/{}, /*dst_jobs=*/{},
          WeightTransferSessionOptions{
              .on_layer_received = [shared_layer0_promise2](uint64_t) {
                shared_layer0_promise2->Set(absl::OkStatus());
                return absl::OkStatus();
              }}));
  ABSL_ASSERT_OK(relay_recv2->Start());
  // Prior settled push receive (uuid=301) was lazily unregistered.
  EXPECT_THAT(relay_delegate.GetSession(301),
              StatusIs(absl::StatusCode::kNotFound));

  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> dst1_recv2,
      dst1_mgr.CreateSession(/*session_id=*/2,
                             WeightTransferSessionType::kPushReceive,
                             /*uuid=*/401, recv_plan, /*bundle_ids=*/{},
                             /*dst_jobs=*/{}));
  ABSL_ASSERT_OK(dst1_recv2->Start());

  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> relay_send3,
      relay_mgr.CreateSession(
          /*session_id=*/5, WeightTransferSessionType::kPushSend, /*uuid=*/401,
          send_plan, /*bundle_ids=*/{},
          MakeSingleDstJob("dst1", dst1_server.address()),
          WeightTransferSessionOptions{
              .data_ready_future_provider = [f = layer0_future2](size_t) {
                return f;
              }}));
  ABSL_ASSERT_OK(relay_send3->Start());

  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> src_send2,
      src_mgr.CreateSession(
          /*session_id=*/2, WeightTransferSessionType::kPushSend, /*uuid=*/401,
          send_plan, /*bundle_ids=*/{},
          MakeSingleDstJob("relay", relay_server.address()),
          WeightTransferSessionOptions{.host_buffer_owner = src_buf}));
  ABSL_ASSERT_OK(src_send2->Start());

  ABSL_EXPECT_OK(src_send2->GetDoneFuture().Await());
  ABSL_EXPECT_OK(relay_recv2->GetDoneFuture().Await());
  ABSL_EXPECT_OK(relay_send3->GetDoneFuture().Await());
  ABSL_EXPECT_OK(dst1_recv2->GetDoneFuture().Await());
  EXPECT_THAT(dst1_buf, ElementsAre(9, 8, 7, 6));

  src_server.Stop();
  relay_server.Stop();
  dst1_server.Stop();
  dst2_server.Stop();
}

TEST(WeightTransferSessionManagerTest,
     ValidationAndFactoryFailuresDoNotLeakSlotsAndWorkWithoutDelegate) {
  std::vector<uint8_t> buf(4, 0);
  auto provider = [&](uint64_t,
                      uint32_t) -> absl::StatusOr<absl::Span<uint8_t>> {
    return absl::MakeSpan(buf);
  };

  GrpcTransportClient client;
  WeightTransferSessionManager manager(&client, /*delegate=*/nullptr, provider,
                                       /*control_pipe=*/nullptr);

  auto recv_plan =
      MakeSingleTensorHostPlan(::tpu_sync::proto::PLAN_ROLE_RECV, 4);
  auto send_plan =
      MakeSingleTensorHostPlan(::tpu_sync::proto::PLAN_ROLE_SEND, 4);

  // Pull receive without control_pipe and pull send with bundle_controllers
  // but without control_pipe fail validation without leaking session slots.
  EXPECT_THAT(manager.CreateSession(
                  /*session_id=*/1, WeightTransferSessionType::kPullReceive,
                  /*uuid=*/401, recv_plan, /*bundle_ids=*/{},
                  /*dst_jobs=*/{}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(manager.CreateSession(
                  /*session_id=*/1, WeightTransferSessionType::kPullSend,
                  /*uuid=*/401, send_plan, /*bundle_ids=*/{}, /*dst_jobs=*/{},
                  WeightTransferSessionOptions{
                      .bundle_controllers = {{0, "127.0.0.1:9000"}},
                      .publish_peer_endpoint = "127.0.0.1:9001",
                  }),
              StatusIs(absl::StatusCode::kInvalidArgument));
  // Mismatched role for pull send rejected.
  EXPECT_THAT(manager.CreateSession(
                  /*session_id=*/1, WeightTransferSessionType::kPullSend,
                  /*uuid=*/401, recv_plan, /*bundle_ids=*/{},
                  /*dst_jobs=*/{}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  // Null HostTransferPlan rejected.
  EXPECT_THAT(manager.CreateSession(/*session_id=*/1,
                                    WeightTransferSessionType::kPushReceive,
                                    /*uuid=*/401, /*host_plan=*/nullptr,
                                    /*bundle_ids=*/{}, /*dst_jobs=*/{}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  // Zero uuid rejected.
  EXPECT_THAT(manager.CreateSession(
                  /*session_id=*/1, WeightTransferSessionType::kPushSend,
                  /*uuid=*/0, send_plan, /*bundle_ids=*/{}, /*dst_jobs=*/{}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  // Mismatched plan role rejected.
  EXPECT_THAT(manager.CreateSession(/*session_id=*/1,
                                    WeightTransferSessionType::kPushReceive,
                                    /*uuid=*/401, send_plan, /*bundle_ids=*/{},
                                    /*dst_jobs=*/{}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  // Non-empty push send without dst_jobs rejected.
  EXPECT_THAT(manager.CreateSession(
                  /*session_id=*/1, WeightTransferSessionType::kPushSend,
                  /*uuid=*/401, send_plan, /*bundle_ids=*/{}, /*dst_jobs=*/{}),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Subsequent valid creation succeeds without delegate.
  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> session,
      manager.CreateSession(/*session_id=*/1,
                            WeightTransferSessionType::kPushReceive,
                            /*uuid=*/401, recv_plan, /*bundle_ids=*/{},
                            /*dst_jobs=*/{}));
  ASSERT_THAT(session, NotNull());
  EXPECT_THAT(manager.GetSession(1), IsOkAndHolds(session));
  ABSL_ASSERT_OK(session->Start());
  ABSL_EXPECT_OK(manager.DeleteSession(1, absl::CancelledError("cleanup")));
  EXPECT_THAT(manager.GetSession(1), StatusIs(absl::StatusCode::kNotFound));
}

TEST(WeightTransferSessionManagerTest,
     DestructorCancelsDrainsAndUnregistersAllSessions) {
  std::vector<uint8_t> buf(4, 0);
  auto provider = [&](uint64_t,
                      uint32_t) -> absl::StatusOr<absl::Span<uint8_t>> {
    return absl::MakeSpan(buf);
  };
  WeightGrpcTransportDelegate delegate(provider);

  std::shared_ptr<::tpu_raiden::TransferSession> recv_session;
  std::shared_ptr<::tpu_raiden::TransferSession> send_session1;
  std::shared_ptr<::tpu_raiden::TransferSession> send_session2;
  {
    GrpcTransportClient client;
    WeightTransferSessionManager manager(&client, &delegate, provider,
                                         /*control_pipe=*/nullptr);

    auto recv_plan =
        MakeSingleTensorHostPlan(::tpu_sync::proto::PLAN_ROLE_RECV, 4);
    auto empty_send_plan = MakeEmptyHostPlan(::tpu_sync::proto::PLAN_ROLE_SEND);

    TF_ASSERT_OK_AND_ASSIGN(
        recv_session,
        manager.CreateSession(/*session_id=*/1,
                              WeightTransferSessionType::kPushReceive,
                              /*uuid=*/501, recv_plan, /*bundle_ids=*/{},
                              /*dst_jobs=*/{}));
    ASSERT_THAT(delegate.GetSession(501), IsOkAndHolds(recv_session));

    TF_ASSERT_OK_AND_ASSIGN(
        send_session1,
        manager.CreateSession(/*session_id=*/2,
                              WeightTransferSessionType::kPushSend,
                              /*uuid=*/501, empty_send_plan, /*bundle_ids=*/{},
                              /*dst_jobs=*/{}));
    TF_ASSERT_OK_AND_ASSIGN(
        send_session2,
        manager.CreateSession(/*session_id=*/3,
                              WeightTransferSessionType::kPushSend,
                              /*uuid=*/501, empty_send_plan, /*bundle_ids=*/{},
                              /*dst_jobs=*/{}));
  }

  for (const auto& s : {recv_session, send_session1, send_session2}) {
    EXPECT_TRUE(s->GetDoneFuture().IsReady());
    EXPECT_THAT(s->GetDoneFuture().Await(),
                StatusIs(absl::StatusCode::kCancelled));
  }
  EXPECT_THAT(delegate.GetSession(501), StatusIs(absl::StatusCode::kNotFound));
}

TEST(WeightTransferSessionManagerTest, ExpiresTimedOutPassiveSessionsOnCreate) {
  std::vector<uint8_t> buf(4, 0);
  auto provider = [&](uint64_t,
                      uint32_t) -> absl::StatusOr<absl::Span<uint8_t>> {
    return absl::MakeSpan(buf);
  };
  GrpcTransportClient client;
  WeightGrpcTransportDelegate delegate(provider);
  WeightTransferSessionManager manager(&client, &delegate, provider,
                                       /*control_pipe=*/nullptr);

  auto recv_plan =
      MakeSingleTensorHostPlan(::tpu_sync::proto::PLAN_ROLE_RECV, 4);
  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> expired,
      manager.CreateSession(
          /*session_id=*/1, WeightTransferSessionType::kPushReceive,
          /*uuid=*/601, recv_plan, /*bundle_ids=*/{}, /*dst_jobs=*/{},
          WeightTransferSessionOptions{
              .deadline =
                  std::chrono::steady_clock::now() - std::chrono::seconds(1),
          }));

  // Creating a session for a new transfer expires and evicts the past-deadline
  // passive session instead of staying wedged.
  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> next,
      manager.CreateSession(/*session_id=*/2,
                            WeightTransferSessionType::kPushReceive,
                            /*uuid=*/602, recv_plan, /*bundle_ids=*/{},
                            /*dst_jobs=*/{}));

  EXPECT_TRUE(expired->GetDoneFuture().IsReady());
  EXPECT_THAT(expired->GetDoneFuture().Await(),
              StatusIs(absl::StatusCode::kDeadlineExceeded));
  EXPECT_THAT(delegate.GetSession(601), StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(delegate.GetSession(602), IsOkAndHolds(next));
}

TEST(WeightTransferSessionManagerTest,
     EvictionDestroysSettledSessionsOutsideManagerMutex) {
  std::vector<uint8_t> buf(4, 0);
  auto provider = [&](uint64_t,
                      uint32_t) -> absl::StatusOr<absl::Span<uint8_t>> {
    return absl::MakeSpan(buf);
  };
  GrpcTransportClient client;
  WeightTransferSessionManager manager(&client, /*delegate=*/nullptr, provider,
                                       /*control_pipe=*/nullptr);

  auto empty_send_plan = MakeEmptyHostPlan(::tpu_sync::proto::PLAN_ROLE_SEND);

  bool deleter_ran = false;
  absl::Status reentrant_status = absl::InternalError("not invoked");
  std::shared_ptr<const void> owner(&buf, [&](const void*) {
    deleter_ran = true;
    reentrant_status =
        manager
            .CreateSession(/*session_id=*/99,
                           WeightTransferSessionType::kPushSend, /*uuid=*/702,
                           empty_send_plan, /*bundle_ids=*/{}, /*dst_jobs=*/{})
            .status();
  });

  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> first,
      manager.CreateSession(
          /*session_id=*/1, WeightTransferSessionType::kPushSend, /*uuid=*/701,
          empty_send_plan, /*bundle_ids=*/{}, /*dst_jobs=*/{},
          WeightTransferSessionOptions{.host_buffer_owner = std::move(owner)}));
  first->Finish(absl::OkStatus());
  ABSL_EXPECT_OK(first->GetDoneFuture().Await());
  first.reset();  // Manager now holds the sole reference.

  // Evicting |first| during CreateSession must destroy it after releasing mu_,
  // so re-entering manager.CreateSession() from its destructor does not
  // deadlock.
  EXPECT_THAT(manager.CreateSession(/*session_id=*/2,
                                    WeightTransferSessionType::kPushSend,
                                    /*uuid=*/702, empty_send_plan,
                                    /*bundle_ids=*/{}, /*dst_jobs=*/{}),
              IsOkAndHolds(NotNull()));
  EXPECT_TRUE(deleter_ran);
  ABSL_EXPECT_OK(reentrant_status);
}

TEST(WeightTransferSessionManagerTest,
     HasActiveSessionAndGetTransferDoneFutureJoinAndArchive) {
  std::vector<uint8_t> buf(4, 0);
  auto provider = [&](uint64_t,
                      uint32_t) -> absl::StatusOr<absl::Span<uint8_t>> {
    return absl::MakeSpan(buf);
  };
  GrpcTransportClient client;
  WeightTransferSessionManager manager(&client, /*delegate=*/nullptr, provider,
                                       /*control_pipe=*/nullptr);

  EXPECT_FALSE(manager.HasActiveSession());
  tsl::Future<> unknown = manager.GetTransferDoneFuture(999);
  EXPECT_TRUE(unknown.IsReady());
  EXPECT_THAT(unknown.Await(), StatusIs(absl::StatusCode::kNotFound));

  auto recv_plan =
      MakeSingleTensorHostPlan(::tpu_sync::proto::PLAN_ROLE_RECV, 4);
  auto empty_send_plan = MakeEmptyHostPlan(::tpu_sync::proto::PLAN_ROLE_SEND);

  // Multiple concurrent sessions for uuid=801: GetTransferDoneFuture waits for
  // all of them and returns the first error once all settle.
  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> recv,
      manager.CreateSession(/*session_id=*/1,
                            WeightTransferSessionType::kPushReceive,
                            /*uuid=*/801, recv_plan, /*bundle_ids=*/{},
                            /*dst_jobs=*/{}));
  EXPECT_TRUE(manager.HasActiveSession());
  EXPECT_FALSE(manager.HasActiveSession(/*exclude_session_id=*/1));

  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> send1,
      manager.CreateSession(/*session_id=*/2,
                            WeightTransferSessionType::kPushSend, /*uuid=*/801,
                            empty_send_plan, /*bundle_ids=*/{},
                            /*dst_jobs=*/{}));
  EXPECT_TRUE(manager.HasActiveSession(/*exclude_session_id=*/1));

  // Rolling back a failed sibling via DeleteSession must not poison uuid=801.
  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> rolled_back,
      manager.CreateSession(/*session_id=*/3,
                            WeightTransferSessionType::kPushSend, /*uuid=*/801,
                            empty_send_plan, /*bundle_ids=*/{},
                            /*dst_jobs=*/{}));
  (void)rolled_back;
  ABSL_ASSERT_OK(
      manager.DeleteSession(/*session_id=*/3,
                            absl::FailedPreconditionError("rollback")));

  tsl::Future<> joined = manager.GetTransferDoneFuture(801);
  EXPECT_FALSE(joined.IsReady());

  // Fail recv while send1 is still active; joined must wait for send1 to settle
  // before resolving with recv's error.
  recv->Finish(absl::DataLossError("recv failed"));
  EXPECT_FALSE(joined.IsReady());

  // Starting another sibling session for uuid=801 GCs the failed recv session
  // while preserving its error for GetTransferDoneFuture(801).
  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> send2,
      manager.CreateSession(/*session_id=*/4,
                            WeightTransferSessionType::kPushSend, /*uuid=*/801,
                            empty_send_plan, /*bundle_ids=*/{},
                            /*dst_jobs=*/{}));
  tsl::Future<> joined_after_gc = manager.GetTransferDoneFuture(801);
  EXPECT_FALSE(joined_after_gc.IsReady());

  send1->Finish(absl::OkStatus());
  EXPECT_TRUE(joined.IsReady());
  EXPECT_THAT(joined.Await(), StatusIs(absl::StatusCode::kDataLoss));
  EXPECT_FALSE(joined_after_gc.IsReady());

  send2->Finish(absl::OkStatus());
  EXPECT_TRUE(joined_after_gc.IsReady());
  EXPECT_THAT(joined_after_gc.Await(), StatusIs(absl::StatusCode::kDataLoss));
  EXPECT_FALSE(manager.HasActiveSession());

  // Settled uuid=801 remains queryable before GC and after uuid=802 triggers
  // GC.
  EXPECT_THAT(manager.GetTransferDoneFuture(801).Await(),
              StatusIs(absl::StatusCode::kDataLoss));

  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<::tpu_raiden::TransferSession> next,
      manager.CreateSession(/*session_id=*/5,
                            WeightTransferSessionType::kPushSend, /*uuid=*/802,
                            empty_send_plan, /*bundle_ids=*/{},
                            /*dst_jobs=*/{}));
  tsl::Future<> archived_801 = manager.GetTransferDoneFuture(801);
  EXPECT_TRUE(archived_801.IsReady());
  EXPECT_THAT(archived_801.Await(), StatusIs(absl::StatusCode::kDataLoss));

  // Complete > 256 subsequent transfers to verify bounded FIFO eviction while
  // the current active transfer remains queryable.
  next->Finish(absl::OkStatus());
  for (uint64_t u = 803; u < 803 + 260; ++u) {
    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<::tpu_raiden::TransferSession> s,
        manager.CreateSession(/*session_id=*/u,
                              WeightTransferSessionType::kPushSend, /*uuid=*/u,
                              empty_send_plan, /*bundle_ids=*/{},
                              /*dst_jobs=*/{}));
    if (u < 803 + 259) {
      s->Finish(absl::OkStatus());
    }
  }
  EXPECT_THAT(manager.GetTransferDoneFuture(801).Await(),
              StatusIs(absl::StatusCode::kNotFound));
  ABSL_EXPECT_OK(manager.GetTransferDoneFuture(803 + 258).Await());
  EXPECT_FALSE(manager.GetTransferDoneFuture(803 + 259).IsReady());
}

}  // namespace
}  // namespace tpu_raiden::weight_sync

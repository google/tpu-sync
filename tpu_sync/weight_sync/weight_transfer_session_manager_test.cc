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
#include "absl/strings/str_cat.h"
#include "absl/synchronization/mutex.h"
#include "absl/synchronization/notification.h"
#include "absl/types/span.h"
#include "xla/tsl/concurrency/future.h"
#include "tpu_sync/common/control_pipe/control_dispatcher.h"
#include "tpu_sync/common/control_pipe/control_pipe.h"
#include "tpu_sync/common/control_pipe/control_pipe_types.h"
#include "tpu_sync/proto/weight_transfer_service.pb.h"
#include "tpu_sync/rpc/raiden_service.pb.h"
#include "tpu_sync/transport/transfer_session.h"
#include "tpu_sync/weight_sync/lib/grpc_transport_client.h"
#include "tpu_sync/weight_sync/lib/grpc_transport_service.h"
#include "tpu_sync/weight_sync/weight_grpc_transport_delegate.h"
#include "tpu_sync/weight_sync/weight_transfer_rpc_traits.h"
#include "tpu_sync/weight_sync/weight_transfer_spec.h"

namespace tpu_raiden::weight_sync {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::Gt;
using ::testing::NotNull;
using ::testing::UnorderedElementsAre;

std::vector<WeightTransferSpec> MakeSingleBundleSpecs(
    ::tpu_sync::rpc::StartTransferRequest request, uint64_t bundle_id = 0) {
  std::vector<WeightTransferSpec> specs;
  specs.push_back(WeightTransferSpec{.bundle_id = bundle_id,
                                     .request = std::move(request)});
  return specs;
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

  ::tpu_sync::rpc::StartTransferRequest recv_req;
  recv_req.set_uuid(100);
  (*recv_req.mutable_expected_layer_chunk_counts())[0] = 1;

  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> recv1 =
      manager.CreateSession(/*session_id=*/1,
                            WeightTransferSessionType::kPushReceive,
                            MakeSingleBundleSpecs(recv_req));
  ABSL_ASSERT_OK(recv1);
  ASSERT_THAT(*recv1, NotNull());
  EXPECT_THAT(manager.GetSession(1), IsOkAndHolds(*recv1));
  EXPECT_THAT(delegate.GetSession(100), IsOkAndHolds(*recv1));
  EXPECT_FALSE((*recv1)->TryBeginOp());

  // Second receive (same uuid or different uuid) fails with FailedPrecondition.
  EXPECT_THAT(manager.CreateSession(/*session_id=*/2,
                                    WeightTransferSessionType::kPushReceive,
                                    MakeSingleBundleSpecs(recv_req)),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  ::tpu_sync::rpc::StartTransferRequest other_req;
  other_req.set_uuid(101);
  (*other_req.mutable_expected_layer_chunk_counts())[0] = 1;
  std::vector<WeightTransferSpec> other_specs =
      MakeSingleBundleSpecs(other_req);
  EXPECT_THAT(manager.CreateSession(/*session_id=*/3,
                                    WeightTransferSessionType::kPushReceive,
                                    other_specs),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  // Send session for a different transfer uuid is also rejected.
  other_req.set_is_sender(true);
  EXPECT_THAT(manager.CreateSession(/*session_id=*/4,
                                    WeightTransferSessionType::kPushSend,
                                    MakeSingleBundleSpecs(other_req)),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  EXPECT_THAT(manager.CreateSession(/*session_id=*/5,
                                    WeightTransferSessionType::kPullReceive,
                                    other_specs),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  // Multiple concurrent send sessions for the SAME transfer uuid=100 succeed
  // alongside the active receive session (for weight relay).
  ::tpu_sync::rpc::StartTransferRequest push_send_req;
  push_send_req.set_uuid(100);
  push_send_req.set_is_sender(true);
  ABSL_ASSERT_OK(manager.CreateSession(/*session_id=*/10,
                                       WeightTransferSessionType::kPushSend,
                                       MakeSingleBundleSpecs(push_send_req)));
  ABSL_ASSERT_OK(manager.CreateSession(/*session_id=*/11,
                                       WeightTransferSessionType::kPushSend,
                                       MakeSingleBundleSpecs(push_send_req)));
  ABSL_ASSERT_OK(manager.GetSession(10));
  ABSL_ASSERT_OK(manager.GetSession(11));

  // Duplicate active session_id fails with AlreadyExistsError.
  EXPECT_THAT(manager.CreateSession(/*session_id=*/10,
                                    WeightTransferSessionType::kPushSend,
                                    MakeSingleBundleSpecs(push_send_req)),
              StatusIs(absl::StatusCode::kAlreadyExists));

  // Even after recv1 settles, GetSession reports NotFound and a different
  // transfer uuid is still rejected while send sessions for uuid=100 exist.
  ABSL_ASSERT_OK((*recv1)->Start());
  ABSL_ASSERT_OK((*recv1)->OnDataReceived(0, {}, {}));
  ABSL_EXPECT_OK((*recv1)->GetDoneFuture().Await());
  EXPECT_THAT(manager.GetSession(1), StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(manager.CreateSession(/*session_id=*/6,
                                    WeightTransferSessionType::kPushReceive,
                                    other_specs),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  // A new receive for the same transfer uuid=100 lazily evicts settled recv1
  // (even reusing session_id=1).
  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> recv2 =
      manager.CreateSession(/*session_id=*/1,
                            WeightTransferSessionType::kPushReceive,
                            MakeSingleBundleSpecs(recv_req));
  ABSL_ASSERT_OK(recv2);
  ASSERT_THAT(*recv2, NotNull());
  EXPECT_THAT(manager.GetSession(1), IsOkAndHolds(*recv2));
  EXPECT_THAT(delegate.GetSession(100), IsOkAndHolds(*recv2));
  EXPECT_NE(*recv2, *recv1);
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

  ::tpu_sync::rpc::StartTransferRequest pull_send_req1;
  pull_send_req1.set_uuid(102);
  pull_send_req1.set_is_sender(true);
  {
    auto* entry =
        (*pull_send_req1.mutable_shard_push_schedules())[0].add_entries();
    entry->set_layer_idx(0);
    entry->set_dst_shard_idx(0);
    entry->set_size_bytes(4);
  }
  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> pull_send =
      manager.CreateSession(/*session_id=*/20,
                            WeightTransferSessionType::kPullSend,
                            MakeSingleBundleSpecs(pull_send_req1));
  ABSL_ASSERT_OK(pull_send);
  ASSERT_THAT(*pull_send, NotNull());
  EXPECT_THAT(manager.GetSession(20), IsOkAndHolds(*pull_send));
  EXPECT_THAT(delegate.GetSession(102), IsOkAndHolds(*pull_send));

  // Duplicate passive pull-send for same uuid fails delegate registration.
  EXPECT_THAT(manager.CreateSession(/*session_id=*/21,
                                    WeightTransferSessionType::kPullSend,
                                    MakeSingleBundleSpecs(pull_send_req1)),
              StatusIs(absl::StatusCode::kAlreadyExists));

  // Different transfer uuid is rejected while uuid=102 is active.
  ::tpu_sync::rpc::StartTransferRequest pull_send_req2 = pull_send_req1;
  pull_send_req2.set_uuid(103);
  EXPECT_THAT(manager.CreateSession(/*session_id=*/22,
                                    WeightTransferSessionType::kPullSend,
                                    MakeSingleBundleSpecs(pull_send_req2)),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  // Once all sessions of uuid=102 settle, uuid=103 lazily evicts and succeeds.
  (*pull_send)->Finish(absl::OkStatus());
  ABSL_EXPECT_OK((*pull_send)->GetDoneFuture().Await());
  EXPECT_THAT(manager.GetSession(20), StatusIs(absl::StatusCode::kNotFound));
  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> pull_send2 =
      manager.CreateSession(/*session_id=*/22,
                            WeightTransferSessionType::kPullSend,
                            MakeSingleBundleSpecs(pull_send_req2));
  ABSL_ASSERT_OK(pull_send2);
  EXPECT_THAT(delegate.GetSession(102), StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(manager.GetSession(22), IsOkAndHolds(*pull_send2));
  EXPECT_THAT(delegate.GetSession(103), IsOkAndHolds(*pull_send2));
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

  ::tpu_sync::rpc::StartTransferRequest recv_req;
  recv_req.set_uuid(200);
  (*recv_req.mutable_expected_layer_chunk_counts())[0] = 1;
  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> recv =
      manager.CreateSession(/*session_id=*/1,
                            WeightTransferSessionType::kPushReceive,
                            MakeSingleBundleSpecs(recv_req));
  ABSL_ASSERT_OK(recv);
  EXPECT_THAT(manager.GetSession(1), IsOkAndHolds(*recv));
  ABSL_ASSERT_OK((*recv)->Start());

  // Hold an in-flight operation so DeleteSession must wait for drain.
  ASSERT_TRUE((*recv)->TryBeginOp());

  absl::Notification delete_done;
  absl::Status delete_status;
  std::thread deleter([&]() {
    delete_status =
        manager.DeleteSession(1, absl::AbortedError("manual delete"));
    delete_done.Notify();
  });

  while (!(*recv)->IsDraining()) {
    std::this_thread::yield();
  }
  EXPECT_FALSE(delete_done.HasBeenNotified());
  EXPECT_FALSE((*recv)->GetDoneFuture().IsReady());

  // While receive is draining, creating another receive (or another transfer)
  // is rejected, while creating a send for the SAME transfer uuid=200 succeeds.
  ::tpu_sync::rpc::StartTransferRequest next_req;
  next_req.set_uuid(201);
  (*next_req.mutable_expected_layer_chunk_counts())[0] = 1;
  EXPECT_THAT(manager.CreateSession(/*session_id=*/2,
                                    WeightTransferSessionType::kPushReceive,
                                    MakeSingleBundleSpecs(next_req)),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  ::tpu_sync::rpc::StartTransferRequest send_req;
  send_req.set_uuid(200);
  send_req.set_is_sender(true);
  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> send =
      manager.CreateSession(/*session_id=*/3,
                            WeightTransferSessionType::kPushSend,
                            MakeSingleBundleSpecs(send_req));
  ABSL_ASSERT_OK(send);
  EXPECT_THAT(manager.GetSession(3), IsOkAndHolds(*send));

  // Ending the in-flight op lets DeleteSession finish draining recv.
  (*recv)->EndOp();
  deleter.join();

  ABSL_EXPECT_OK(delete_status);
  EXPECT_THAT((*recv)->GetDoneFuture().Await(),
              StatusIs(absl::StatusCode::kAborted));
  EXPECT_THAT(manager.GetSession(1), StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(delegate.GetSession(200), StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(manager.DeleteSession(1, absl::CancelledError("already deleted")),
              StatusIs(absl::StatusCode::kNotFound));

  // Transfer uuid=201 is still rejected until the remaining send session of
  // transfer uuid=200 is also deleted.
  EXPECT_THAT(manager.CreateSession(/*session_id=*/2,
                                    WeightTransferSessionType::kPushReceive,
                                    MakeSingleBundleSpecs(next_req)),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  ABSL_EXPECT_OK(manager.DeleteSession(3, absl::AbortedError("delete send")));
  EXPECT_THAT((*send)->GetDoneFuture().Await(),
              StatusIs(absl::StatusCode::kAborted));
  EXPECT_THAT(manager.GetSession(3), StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(manager.DeleteSession(3, absl::CancelledError("already deleted")),
              StatusIs(absl::StatusCode::kNotFound));

  // Next transfer uuid=201 now succeeds.
  ABSL_ASSERT_OK(manager.CreateSession(/*session_id=*/2,
                                       WeightTransferSessionType::kPushReceive,
                                       MakeSingleBundleSpecs(next_req)));
  ABSL_ASSERT_OK(manager.GetSession(2));
}

TEST(WeightTransferSessionManagerTest, EndToEndWeightRelayPushAndPull) {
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

  absl::Mutex pub_mu;
  std::vector<std::string> published_endpoints;

  GrpcTransportClient client;
  absl::StatusOr<std::unique_ptr<ControlPipe>> relay_control_pipe =
      CreateGrpcControlPipe();
  ABSL_ASSERT_OK(relay_control_pipe);
  (*relay_control_pipe)
      ->server()
      ->dispatcher()
      .RegisterHandler<::tpu_sync::proto::GetAvailablePeersRequest>(
          [peer_addr = src_server.address()](
              const ControlContext& /*ctx*/,
              const ::tpu_sync::proto::GetAvailablePeersRequest& /*req*/)
              -> absl::StatusOr<::tpu_sync::proto::GetAvailablePeersResponse> {
            ::tpu_sync::proto::GetAvailablePeersResponse resp;
            resp.add_peer_endpoints(peer_addr);
            return resp;
          });
  (*relay_control_pipe)
      ->server()
      ->dispatcher()
      .RegisterHandler<::tpu_sync::proto::PublishBundlesRequest>(
          [&pub_mu, &published_endpoints](
              const ControlContext& /*ctx*/,
              const ::tpu_sync::proto::PublishBundlesRequest& req)
              -> absl::StatusOr<::tpu_sync::proto::PublishBundlesResponse> {
            absl::MutexLock lock(pub_mu);
            published_endpoints.push_back(req.peer_endpoint());
            return ::tpu_sync::proto::PublishBundlesResponse{};
          });
  absl::StatusOr<int> relay_ctrl_port =
      (*relay_control_pipe)->server()->Start(0);
  ASSERT_THAT(relay_ctrl_port, IsOkAndHolds(Gt(0)));
  const std::string src_controller_addr =
      absl::StrCat("127.0.0.1:", *relay_ctrl_port);

  absl::StatusOr<std::unique_ptr<ControlPipe>> dst1_control_pipe =
      CreateGrpcControlPipe();
  ABSL_ASSERT_OK(dst1_control_pipe);
  (*dst1_control_pipe)
      ->server()
      ->dispatcher()
      .RegisterHandler<::tpu_sync::proto::GetAvailablePeersRequest>(
          [peer_addr = relay_server.address()](
              const ControlContext& /*ctx*/,
              const ::tpu_sync::proto::GetAvailablePeersRequest& /*req*/)
              -> absl::StatusOr<::tpu_sync::proto::GetAvailablePeersResponse> {
            ::tpu_sync::proto::GetAvailablePeersResponse resp;
            resp.add_peer_endpoints(peer_addr);
            return resp;
          });
  (*dst1_control_pipe)
      ->server()
      ->dispatcher()
      .RegisterHandler<::tpu_sync::proto::PublishBundlesRequest>(
          [&pub_mu, &published_endpoints](
              const ControlContext& /*ctx*/,
              const ::tpu_sync::proto::PublishBundlesRequest& req)
              -> absl::StatusOr<::tpu_sync::proto::PublishBundlesResponse> {
            absl::MutexLock lock(pub_mu);
            published_endpoints.push_back(req.peer_endpoint());
            return ::tpu_sync::proto::PublishBundlesResponse{};
          });
  absl::StatusOr<int> dst1_ctrl_port = (*dst1_control_pipe)->server()->Start(0);
  ASSERT_THAT(dst1_ctrl_port, IsOkAndHolds(Gt(0)));
  const std::string relay_controller_addr =
      absl::StrCat("127.0.0.1:", *dst1_ctrl_port);

  WeightTransferSessionManager src_mgr(&client, &src_delegate,
                                       make_provider(src_buf.get()),
                                       /*control_pipe=*/nullptr);
  WeightTransferSessionManager relay_mgr(&client, &relay_delegate,
                                         make_provider(&relay_buf),
                                         relay_control_pipe->get());
  WeightTransferSessionManager dst1_mgr(&client, &dst1_delegate,
                                        make_provider(&dst1_buf),
                                        dst1_control_pipe->get());
  WeightTransferSessionManager dst2_mgr(&client, &dst2_delegate,
                                        make_provider(&dst2_buf),
                                        /*control_pipe=*/nullptr);

  // 1. Push relay (single transfer uuid=301 across all hops: 1 receive + 2
  // concurrent sends on relay_mgr gated on layer-0 arrival).
  auto [layer0_promise, layer0_future] = tsl::MakePromise<>();
  auto shared_layer0_promise =
      std::make_shared<tsl::Promise<>>(std::move(layer0_promise));
  ::tpu_sync::rpc::StartTransferRequest push_recv_req;
  push_recv_req.set_uuid(301);
  (*push_recv_req.mutable_expected_layer_chunk_counts())[0] = 1;

  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> relay_recv =
      relay_mgr.CreateSession(
          /*session_id=*/1, WeightTransferSessionType::kPushReceive,
          MakeSingleBundleSpecs(push_recv_req),
          WeightTransferSessionOptions{
              .on_layer_received = [shared_layer0_promise](uint64_t) {
                shared_layer0_promise->Set(absl::OkStatus());
                return absl::OkStatus();
              }});
  ABSL_ASSERT_OK(relay_recv);
  ABSL_ASSERT_OK((*relay_recv)->Start());

  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> dst1_recv =
      dst1_mgr.CreateSession(/*session_id=*/1,
                             WeightTransferSessionType::kPushReceive,
                             MakeSingleBundleSpecs(push_recv_req));
  ABSL_ASSERT_OK(dst1_recv);
  ABSL_ASSERT_OK((*dst1_recv)->Start());

  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> dst2_recv =
      dst2_mgr.CreateSession(/*session_id=*/1,
                             WeightTransferSessionType::kPushReceive,
                             MakeSingleBundleSpecs(push_recv_req));
  ABSL_ASSERT_OK(dst2_recv);
  ABSL_ASSERT_OK((*dst2_recv)->Start());

  auto make_push_send_req = [](int64_t uuid, const std::string& dst_addr) {
    ::tpu_sync::rpc::StartTransferRequest req;
    req.set_uuid(uuid);
    req.set_is_sender(true);
    auto* entry = (*req.mutable_shard_push_schedules())[0].add_entries();
    entry->add_dst_peers(dst_addr);
    entry->set_layer_idx(0);
    entry->set_dst_shard_idx(0);
    entry->set_src_offset_bytes(0);
    entry->set_dst_offset_bytes(0);
    entry->set_size_bytes(4);
    return req;
  };

  auto ready_provider = [f = layer0_future](size_t) { return f; };
  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> relay_send1 =
      relay_mgr.CreateSession(
          /*session_id=*/2, WeightTransferSessionType::kPushSend,
          MakeSingleBundleSpecs(make_push_send_req(301, dst1_server.address())),
          WeightTransferSessionOptions{.data_ready_future_provider =
                                           ready_provider});
  ABSL_ASSERT_OK(relay_send1);

  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> relay_send2 =
      relay_mgr.CreateSession(
          /*session_id=*/3, WeightTransferSessionType::kPushSend,
          MakeSingleBundleSpecs(make_push_send_req(301, dst2_server.address())),
          WeightTransferSessionOptions{.data_ready_future_provider =
                                           ready_provider});
  ABSL_ASSERT_OK(relay_send2);
  ABSL_ASSERT_OK((*relay_send1)->Start());
  ABSL_ASSERT_OK((*relay_send2)->Start());

  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> src_send =
      src_mgr.CreateSession(
          /*session_id=*/1, WeightTransferSessionType::kPushSend,
          MakeSingleBundleSpecs(
              make_push_send_req(301, relay_server.address())),
          WeightTransferSessionOptions{.host_buffer_owner = src_buf});
  ABSL_ASSERT_OK(src_send);
  ABSL_ASSERT_OK((*src_send)->Start());

  ABSL_EXPECT_OK((*src_send)->GetDoneFuture().Await());
  ABSL_EXPECT_OK((*relay_recv)->GetDoneFuture().Await());
  ABSL_EXPECT_OK((*relay_send1)->GetDoneFuture().Await());
  ABSL_EXPECT_OK((*relay_send2)->GetDoneFuture().Await());
  ABSL_EXPECT_OK((*dst1_recv)->GetDoneFuture().Await());
  ABSL_EXPECT_OK((*dst2_recv)->GetDoneFuture().Await());
  EXPECT_THAT(dst1_buf, ElementsAre(1, 2, 3, 4));
  EXPECT_THAT(dst2_buf, ElementsAre(1, 2, 3, 4));

  // 2. Pull relay immediately afterward (transfer uuid=401 on relay node:
  // kPullReceive + kPullSend active concurrently, lazily evicting prior
  // settled transfer uuid=301).
  *src_buf = {9, 8, 7, 6};
  relay_buf.assign(4, 0);
  dst1_buf.assign(4, 0);

  auto [pull_layer0_promise, pull_layer0_future] = tsl::MakePromise<>();
  auto shared_pull_layer0_promise =
      std::make_shared<tsl::Promise<>>(std::move(pull_layer0_promise));
  ::tpu_sync::rpc::StartTransferRequest pull_send_req;
  pull_send_req.set_uuid(401);
  pull_send_req.set_is_sender(true);
  {
    auto* entry =
        (*pull_send_req.mutable_shard_push_schedules())[0].add_entries();
    entry->set_layer_idx(0);
    entry->set_dst_shard_idx(0);
    entry->set_src_offset_bytes(0);
    entry->set_dst_offset_bytes(0);
    entry->set_size_bytes(4);
  }
  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> src_pull_send =
      src_mgr.CreateSession(/*session_id=*/2,
                            WeightTransferSessionType::kPullSend,
                            MakeSingleBundleSpecs(pull_send_req));
  ABSL_ASSERT_OK(src_pull_send);
  ABSL_ASSERT_OK((*src_pull_send)->Start());

  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>>
      relay_pull_send = relay_mgr.CreateSession(
          /*session_id=*/4, WeightTransferSessionType::kPullSend,
          MakeSingleBundleSpecs(pull_send_req),
          WeightTransferSessionOptions{
              .data_ready_future_provider = [f = pull_layer0_future](size_t) {
                return f;
              }});
  ABSL_ASSERT_OK(relay_pull_send);
  ABSL_ASSERT_OK((*relay_pull_send)->Start());
  // Prior settled push receive (uuid=301) was lazily unregistered.
  EXPECT_THAT(relay_delegate.GetSession(301),
              StatusIs(absl::StatusCode::kNotFound));

  ::tpu_sync::rpc::StartTransferRequest relay_pull_recv_req = pull_send_req;
  relay_pull_recv_req.set_is_sender(false);
  (*relay_pull_recv_req.mutable_shard_push_schedules())[0]
      .mutable_entries(0)
      ->add_dst_peers(src_server.address());
  std::vector<WeightTransferSpec> relay_pull_specs =
      MakeSingleBundleSpecs(relay_pull_recv_req);
  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>>
      relay_pull_recv = relay_mgr.CreateSession(
          /*session_id=*/5, WeightTransferSessionType::kPullReceive,
          relay_pull_specs,
          WeightTransferSessionOptions{
              .on_layer_received = [shared_pull_layer0_promise](uint64_t) {
                shared_pull_layer0_promise->Set(absl::OkStatus());
                return absl::OkStatus();
              },
              .bundle_controllers = {{0, src_controller_addr}},
              .publish_peer_endpoint = relay_server.address(),
          });
  ABSL_ASSERT_OK(relay_pull_recv);
  ABSL_ASSERT_OK((*relay_pull_recv)->Start());

  ::tpu_sync::rpc::StartTransferRequest dst1_pull_recv_req = pull_send_req;
  dst1_pull_recv_req.set_is_sender(false);
  (*dst1_pull_recv_req.mutable_shard_push_schedules())[0]
      .mutable_entries(0)
      ->add_dst_peers(relay_server.address());
  std::vector<WeightTransferSpec> dst1_pull_specs =
      MakeSingleBundleSpecs(dst1_pull_recv_req);
  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>>
      dst1_pull_recv = dst1_mgr.CreateSession(
          /*session_id=*/2, WeightTransferSessionType::kPullReceive,
          dst1_pull_specs,
          WeightTransferSessionOptions{
              .bundle_controllers = {{0, relay_controller_addr}},
              .publish_peer_endpoint = dst1_server.address(),
          });
  ABSL_ASSERT_OK(dst1_pull_recv);
  ABSL_ASSERT_OK((*dst1_pull_recv)->Start());

  ABSL_EXPECT_OK((*dst1_pull_recv)->GetDoneFuture().Await());
  ABSL_EXPECT_OK((*relay_pull_recv)->GetDoneFuture().Await());
  ABSL_EXPECT_OK((*relay_pull_send)->GetDoneFuture().Await());
  ABSL_EXPECT_OK((*src_pull_send)->GetDoneFuture().Await());
  EXPECT_THAT(dst1_buf, ElementsAre(9, 8, 7, 6));
  {
    absl::MutexLock lock(pub_mu);
    EXPECT_THAT(
        published_endpoints,
        UnorderedElementsAre(relay_server.address(), dst1_server.address()));
  }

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

  ::tpu_sync::rpc::StartTransferRequest req;
  req.set_uuid(401);
  std::vector<WeightTransferSpec> specs = MakeSingleBundleSpecs(req);

  EXPECT_THAT(
      manager.CreateSession(/*session_id=*/1,
                            WeightTransferSessionType::kPullReceive, specs,
                            WeightTransferSessionOptions{
                                .bundle_controllers = {{0, "127.0.0.1:9999"}},
                                .publish_peer_endpoint = "127.0.0.1:19030",
                            }),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      manager.CreateSession(/*session_id=*/1,
                            WeightTransferSessionType::kPushReceive, {}),
      StatusIs(absl::StatusCode::kInvalidArgument));
  ::tpu_sync::rpc::StartTransferRequest mismatched_req;
  mismatched_req.set_uuid(402);
  std::vector<WeightTransferSpec> mismatched_specs = {
      WeightTransferSpec{.bundle_id = 0, .request = req},
      WeightTransferSpec{.bundle_id = 1, .request = mismatched_req},
  };
  EXPECT_THAT(manager.CreateSession(/*session_id=*/1,
                                    WeightTransferSessionType::kPushSend,
                                    mismatched_specs),
              StatusIs(absl::StatusCode::kInvalidArgument));
  std::vector<WeightTransferSpec> duplicate_bundle_specs = {
      WeightTransferSpec{.bundle_id = 0, .request = req},
      WeightTransferSpec{.bundle_id = 0, .request = req},
  };
  EXPECT_THAT(manager.CreateSession(/*session_id=*/1,
                                    WeightTransferSessionType::kPushSend,
                                    duplicate_bundle_specs),
              StatusIs(absl::StatusCode::kInvalidArgument));
  ::tpu_sync::rpc::StartTransferRequest zero_req;
  zero_req.set_uuid(0);
  EXPECT_THAT(manager.CreateSession(/*session_id=*/1,
                                    WeightTransferSessionType::kPushSend,
                                    MakeSingleBundleSpecs(zero_req)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  ::tpu_sync::rpc::StartTransferRequest neg_req;
  neg_req.set_uuid(-1);
  EXPECT_THAT(manager.CreateSession(/*session_id=*/1,
                                    WeightTransferSessionType::kPushSend,
                                    MakeSingleBundleSpecs(neg_req)),
              StatusIs(absl::StatusCode::kInvalidArgument));

  ::tpu_sync::rpc::StartTransferRequest bad_parallelism_req = req;
  bad_parallelism_req.set_parallelism(-1);
  EXPECT_THAT(manager.CreateSession(/*session_id=*/1,
                                    WeightTransferSessionType::kPullReceive,
                                    MakeSingleBundleSpecs(bad_parallelism_req)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  bad_parallelism_req.set_parallelism(65);
  EXPECT_THAT(manager.CreateSession(/*session_id=*/1,
                                    WeightTransferSessionType::kPullReceive,
                                    MakeSingleBundleSpecs(bad_parallelism_req)),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Subsequent valid creation succeeds without delegate.
  (*req.mutable_expected_layer_chunk_counts())[0] = 1;
  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> session =
      manager.CreateSession(/*session_id=*/1,
                            WeightTransferSessionType::kPushReceive,
                            MakeSingleBundleSpecs(req));
  ABSL_ASSERT_OK(session);
  ASSERT_THAT(*session, NotNull());
  EXPECT_THAT(manager.GetSession(1), IsOkAndHolds(*session));
  ABSL_ASSERT_OK((*session)->Start());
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

    ::tpu_sync::rpc::StartTransferRequest recv_req;
    recv_req.set_uuid(501);
    (*recv_req.mutable_expected_layer_chunk_counts())[0] = 1;
    absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> r =
        manager.CreateSession(/*session_id=*/1,
                              WeightTransferSessionType::kPushReceive,
                              MakeSingleBundleSpecs(recv_req));
    ABSL_ASSERT_OK(r);
    recv_session = *std::move(r);
    ASSERT_THAT(delegate.GetSession(501), IsOkAndHolds(recv_session));

    ::tpu_sync::rpc::StartTransferRequest send_req;
    send_req.set_uuid(501);
    send_req.set_is_sender(true);

    absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> s1 =
        manager.CreateSession(/*session_id=*/2,
                              WeightTransferSessionType::kPushSend,
                              MakeSingleBundleSpecs(send_req));
    ABSL_ASSERT_OK(s1);
    send_session1 = *std::move(s1);

    absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> s2 =
        manager.CreateSession(/*session_id=*/3,
                              WeightTransferSessionType::kPushSend,
                              MakeSingleBundleSpecs(send_req));
    ABSL_ASSERT_OK(s2);
    send_session2 = *std::move(s2);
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

  ::tpu_sync::rpc::StartTransferRequest expired_req;
  expired_req.set_uuid(601);
  (*expired_req.mutable_expected_layer_chunk_counts())[0] = 1;
  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> expired =
      manager.CreateSession(
          /*session_id=*/1, WeightTransferSessionType::kPushReceive,
          MakeSingleBundleSpecs(expired_req),
          WeightTransferSessionOptions{
              .deadline =
                  std::chrono::steady_clock::now() - std::chrono::seconds(1),
          });
  ABSL_ASSERT_OK(expired);

  // Creating a session for a new transfer expires and evicts the past-deadline
  // passive session instead of staying wedged.
  ::tpu_sync::rpc::StartTransferRequest next_req;
  next_req.set_uuid(602);
  (*next_req.mutable_expected_layer_chunk_counts())[0] = 1;
  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> next =
      manager.CreateSession(/*session_id=*/2,
                            WeightTransferSessionType::kPushReceive,
                            MakeSingleBundleSpecs(next_req));
  ABSL_ASSERT_OK(next);

  EXPECT_TRUE((*expired)->GetDoneFuture().IsReady());
  EXPECT_THAT((*expired)->GetDoneFuture().Await(),
              StatusIs(absl::StatusCode::kDeadlineExceeded));
  EXPECT_THAT(delegate.GetSession(601), StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(delegate.GetSession(602), IsOkAndHolds(*next));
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

  ::tpu_sync::rpc::StartTransferRequest req1;
  req1.set_uuid(701);
  req1.set_is_sender(true);
  ::tpu_sync::rpc::StartTransferRequest req2;
  req2.set_uuid(702);
  req2.set_is_sender(true);

  bool deleter_ran = false;
  absl::Status reentrant_status = absl::InternalError("not invoked");
  std::shared_ptr<const void> owner(&buf, [&](const void*) {
    deleter_ran = true;
    reentrant_status = manager
                           .CreateSession(/*session_id=*/99,
                                          WeightTransferSessionType::kPushSend,
                                          MakeSingleBundleSpecs(req2))
                           .status();
  });

  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> first =
      manager.CreateSession(
          /*session_id=*/1, WeightTransferSessionType::kPushSend,
          MakeSingleBundleSpecs(req1),
          WeightTransferSessionOptions{.host_buffer_owner = std::move(owner)});
  ABSL_ASSERT_OK(first);
  (*first)->Finish(absl::OkStatus());
  ABSL_EXPECT_OK((*first)->GetDoneFuture().Await());
  first->reset();  // Manager now holds the sole reference.

  // Evicting |first| during CreateSession must destroy it after releasing mu_,
  // so re-entering manager.CreateSession() from its destructor does not
  // deadlock.
  EXPECT_THAT(manager.CreateSession(/*session_id=*/2,
                                    WeightTransferSessionType::kPushSend,
                                    MakeSingleBundleSpecs(req2)),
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

  // Multiple concurrent sessions for uuid=801: GetTransferDoneFuture waits for
  // all of them and returns the first error once all settle.
  ::tpu_sync::rpc::StartTransferRequest recv_req;
  recv_req.set_uuid(801);
  (*recv_req.mutable_expected_layer_chunk_counts())[0] = 1;
  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> recv =
      manager.CreateSession(/*session_id=*/1,
                            WeightTransferSessionType::kPushReceive,
                            MakeSingleBundleSpecs(recv_req));
  ABSL_ASSERT_OK(recv);
  EXPECT_TRUE(manager.HasActiveSession());
  EXPECT_FALSE(manager.HasActiveSession(/*exclude_session_id=*/1));

  ::tpu_sync::rpc::StartTransferRequest send_req;
  send_req.set_uuid(801);
  send_req.set_is_sender(true);
  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> send1 =
      manager.CreateSession(/*session_id=*/2,
                            WeightTransferSessionType::kPushSend,
                            MakeSingleBundleSpecs(send_req));
  ABSL_ASSERT_OK(send1);
  EXPECT_TRUE(manager.HasActiveSession(/*exclude_session_id=*/1));

  // Rolling back a failed sibling via DeleteSession must not poison uuid=801.
  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> rolled_back =
      manager.CreateSession(/*session_id=*/3,
                            WeightTransferSessionType::kPushSend,
                            MakeSingleBundleSpecs(send_req));
  ABSL_ASSERT_OK(rolled_back);
  ABSL_ASSERT_OK(
      manager.DeleteSession(/*session_id=*/3,
                            absl::FailedPreconditionError("rollback")));

  tsl::Future<> joined = manager.GetTransferDoneFuture(801);
  EXPECT_FALSE(joined.IsReady());

  // Fail recv while send1 is still active; joined must wait for send1 to settle
  // before resolving with recv's error.
  (*recv)->Finish(absl::DataLossError("recv failed"));
  EXPECT_FALSE(joined.IsReady());

  // Starting another sibling session for uuid=801 GCs the failed recv session
  // while preserving its error for GetTransferDoneFuture(801).
  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> send2 =
      manager.CreateSession(/*session_id=*/4,
                            WeightTransferSessionType::kPushSend,
                            MakeSingleBundleSpecs(send_req));
  ABSL_ASSERT_OK(send2);
  tsl::Future<> joined_after_gc = manager.GetTransferDoneFuture(801);
  EXPECT_FALSE(joined_after_gc.IsReady());

  (*send1)->Finish(absl::OkStatus());
  EXPECT_TRUE(joined.IsReady());
  EXPECT_THAT(joined.Await(), StatusIs(absl::StatusCode::kDataLoss));
  EXPECT_FALSE(joined_after_gc.IsReady());

  (*send2)->Finish(absl::OkStatus());
  EXPECT_TRUE(joined_after_gc.IsReady());
  EXPECT_THAT(joined_after_gc.Await(), StatusIs(absl::StatusCode::kDataLoss));
  EXPECT_FALSE(manager.HasActiveSession());

  // Settled uuid=801 remains queryable before GC and after uuid=802 triggers
  // GC.
  EXPECT_THAT(manager.GetTransferDoneFuture(801).Await(),
              StatusIs(absl::StatusCode::kDataLoss));

  ::tpu_sync::rpc::StartTransferRequest next_req;
  next_req.set_uuid(802);
  next_req.set_is_sender(true);
  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> next =
      manager.CreateSession(/*session_id=*/5,
                            WeightTransferSessionType::kPushSend,
                            MakeSingleBundleSpecs(next_req));
  ABSL_ASSERT_OK(next);
  tsl::Future<> archived_801 = manager.GetTransferDoneFuture(801);
  EXPECT_TRUE(archived_801.IsReady());
  EXPECT_THAT(archived_801.Await(), StatusIs(absl::StatusCode::kDataLoss));

  // Complete > 256 subsequent transfers to verify bounded FIFO eviction while
  // the current active transfer remains queryable.
  (*next)->Finish(absl::OkStatus());
  for (uint64_t u = 803; u < 803 + 260; ++u) {
    ::tpu_sync::rpc::StartTransferRequest req;
    req.set_uuid(static_cast<int64_t>(u));
    req.set_is_sender(true);
    absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> s =
        manager.CreateSession(/*session_id=*/u,
                              WeightTransferSessionType::kPushSend,
                              MakeSingleBundleSpecs(req));
    ABSL_ASSERT_OK(s);
    if (u < 803 + 259) {
      (*s)->Finish(absl::OkStatus());
    }
  }
  EXPECT_THAT(manager.GetTransferDoneFuture(801).Await(),
              StatusIs(absl::StatusCode::kNotFound));
  ABSL_EXPECT_OK(manager.GetTransferDoneFuture(803 + 258).Await());
  EXPECT_FALSE(manager.GetTransferDoneFuture(803 + 259).IsReady());
}

}  // namespace
}  // namespace tpu_raiden::weight_sync

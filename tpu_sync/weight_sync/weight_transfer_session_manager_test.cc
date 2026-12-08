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
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xla/tsl/concurrency/future.h"
#include "tpu_sync/rpc/raiden_service.pb.h"
#include "tpu_sync/transport/transfer_session.h"
#include "tpu_sync/weight_sync/lib/grpc_transport_client.h"
#include "tpu_sync/weight_sync/weight_grpc_transport_delegate.h"
#include "tpu_sync/weight_sync/weight_transfer_controller_client.h"
#include "tpu_sync/weight_sync/weight_transfer_spec.h"

namespace tpu_raiden::weight_sync {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::NotNull;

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
  WeightTransferSessionManager manager(&client, &delegate, provider);

  ::tpu_sync::rpc::StartTransferRequest recv_req;
  recv_req.set_uuid(100);
  (*recv_req.mutable_expected_layer_chunk_counts())[0] = 1;

  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> recv1 =
      manager.CreateSession(/*session_id=*/1,
                            WeightTransferSessionType::kPushReceive,
                            MakeSingleBundleSpecs(recv_req));
  ABSL_ASSERT_OK(recv1);
  ASSERT_THAT(*recv1, NotNull());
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

  absl::StatusOr<std::unique_ptr<WeightTransferControllerClient>> controller =
      CreateStaticPeerControllerClient(/*uuid=*/101, other_specs);
  ABSL_ASSERT_OK(controller);
  EXPECT_THAT(
      manager.CreateSession(
          /*session_id=*/5, WeightTransferSessionType::kPullReceive,
          other_specs,
          WeightTransferSessionOptions{.controller_client = controller->get()}),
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

  // Duplicate active session_id fails with AlreadyExistsError.
  EXPECT_THAT(manager.CreateSession(/*session_id=*/10,
                                    WeightTransferSessionType::kPushSend,
                                    MakeSingleBundleSpecs(push_send_req)),
              StatusIs(absl::StatusCode::kAlreadyExists));

  // Even after recv1 settles, another transfer uuid is still rejected while
  // send sessions for transfer uuid=100 are active.
  ABSL_ASSERT_OK((*recv1)->Start());
  ABSL_ASSERT_OK((*recv1)->OnDataReceived(0, {}, {}));
  ABSL_EXPECT_OK((*recv1)->GetDoneFuture().Await());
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
  WeightTransferSessionManager manager(&client, &delegate, provider);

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
  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> pull_send2 =
      manager.CreateSession(/*session_id=*/22,
                            WeightTransferSessionType::kPullSend,
                            MakeSingleBundleSpecs(pull_send_req2));
  ABSL_ASSERT_OK(pull_send2);
  EXPECT_THAT(delegate.GetSession(102), StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(delegate.GetSession(103), IsOkAndHolds(*pull_send2));
}

TEST(WeightTransferSessionManagerTest,
     ValidationAndFactoryFailuresDoNotLeakSlotsAndWorkWithoutDelegate) {
  std::vector<uint8_t> buf(4, 0);
  auto provider = [&](uint64_t,
                      uint32_t) -> absl::StatusOr<absl::Span<uint8_t>> {
    return absl::MakeSpan(buf);
  };

  GrpcTransportClient client;
  WeightTransferSessionManager manager(&client, /*delegate=*/nullptr, provider);

  ::tpu_sync::rpc::StartTransferRequest req;
  req.set_uuid(401);
  std::vector<WeightTransferSpec> specs = MakeSingleBundleSpecs(req);

  EXPECT_THAT(
      manager.CreateSession(/*session_id=*/1,
                            WeightTransferSessionType::kPullReceive, specs),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      manager.CreateSession(/*session_id=*/1,
                            WeightTransferSessionType::kPushReceive, {}),
      StatusIs(absl::StatusCode::kInvalidArgument));
  std::vector<WeightTransferSpec> two_specs = {
      WeightTransferSpec{.bundle_id = 0, .request = req},
      WeightTransferSpec{.bundle_id = 1, .request = req},
  };
  EXPECT_THAT(
      manager.CreateSession(/*session_id=*/1,
                            WeightTransferSessionType::kPushSend, two_specs),
      StatusIs(absl::StatusCode::kUnimplemented));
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

  absl::StatusOr<std::unique_ptr<WeightTransferControllerClient>> controller =
      CreateStaticPeerControllerClient(/*uuid=*/401, specs);
  ABSL_ASSERT_OK(controller);
  ::tpu_sync::rpc::StartTransferRequest bad_parallelism_req = req;
  bad_parallelism_req.set_parallelism(-1);
  EXPECT_THAT(
      manager.CreateSession(
          /*session_id=*/1, WeightTransferSessionType::kPullReceive,
          MakeSingleBundleSpecs(bad_parallelism_req),
          WeightTransferSessionOptions{.controller_client = controller->get()}),
      StatusIs(absl::StatusCode::kInvalidArgument));
  bad_parallelism_req.set_parallelism(65);
  EXPECT_THAT(
      manager.CreateSession(
          /*session_id=*/1, WeightTransferSessionType::kPullReceive,
          MakeSingleBundleSpecs(bad_parallelism_req),
          WeightTransferSessionOptions{.controller_client = controller->get()}),
      StatusIs(absl::StatusCode::kInvalidArgument));

  // Subsequent valid creation succeeds without delegate.
  (*req.mutable_expected_layer_chunk_counts())[0] = 1;
  EXPECT_THAT(manager.CreateSession(/*session_id=*/1,
                                    WeightTransferSessionType::kPushReceive,
                                    MakeSingleBundleSpecs(req)),
              IsOkAndHolds(NotNull()));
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
  {
    GrpcTransportClient client;
    WeightTransferSessionManager manager(&client, &delegate, provider);

    ::tpu_sync::rpc::StartTransferRequest recv_req;
    recv_req.set_uuid(501);
    (*recv_req.mutable_expected_layer_chunk_counts())[0] = 1;
    absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> r =
        manager.CreateSession(/*session_id=*/1,
                              WeightTransferSessionType::kPushReceive,
                              MakeSingleBundleSpecs(recv_req));
    ABSL_ASSERT_OK(r);
    recv_session = *std::move(r);

    ::tpu_sync::rpc::StartTransferRequest send_req;
    send_req.set_uuid(501);
    send_req.set_is_sender(true);
    EXPECT_THAT(manager.CreateSession(/*session_id=*/2,
                                      WeightTransferSessionType::kPushSend,
                                      MakeSingleBundleSpecs(send_req)),
                IsOkAndHolds(NotNull()));
  }

  EXPECT_TRUE(recv_session->GetDoneFuture().IsReady());
  EXPECT_THAT(recv_session->GetDoneFuture().Await(),
              StatusIs(absl::StatusCode::kCancelled));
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
  WeightTransferSessionManager manager(&client, &delegate, provider);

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
  WeightTransferSessionManager manager(&client, /*delegate=*/nullptr, provider);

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

}  // namespace
}  // namespace tpu_raiden::weight_sync

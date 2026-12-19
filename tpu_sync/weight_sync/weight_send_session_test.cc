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
#include <thread>  // NOLINT(build/c++11)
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
#include "absl/types/span.h"
#include "xla/tsl/concurrency/future.h"
#include "tpu_sync/common/control_pipe/control_dispatcher.h"
#include "tpu_sync/common/control_pipe/control_pipe.h"
#include "tpu_sync/common/control_pipe/control_pipe_types.h"
#include "tpu_sync/proto/transfer_plan.pb.h"
#include "tpu_sync/proto/weight_transfer_service.pb.h"
#include "tpu_sync/rpc/raiden_service.pb.h"
#include "tpu_sync/transport/transfer_session.h"
#include "tpu_sync/weight_sync/lib/grpc_transport_client.h"
#include "tpu_sync/weight_sync/lib/grpc_transport_service.h"
#include "tpu_sync/weight_sync/lib/grpc_transport_types.h"
#include "tpu_sync/weight_sync/weight_receive_session.h"
#include "tpu_sync/weight_sync/weight_transfer_rpc_traits.h"
#include "tpu_sync/weight_sync/weight_transfer_spec.h"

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

struct TestPeerController {
  std::unique_ptr<ControlPipe> pipe;
  std::string address;
};

absl::StatusOr<TestPeerController> StartPeerController(
    const std::string& peer_addr) {
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<ControlPipe> pipe,
                        CreateGrpcControlPipe());
  pipe->server()
      ->dispatcher()
      .RegisterHandler<::tpu_sync::proto::GetAvailablePeersRequest>(
          [peer_addr](
              const ControlContext& /*ctx*/,
              const ::tpu_sync::proto::GetAvailablePeersRequest& /*req*/)
              -> absl::StatusOr<::tpu_sync::proto::GetAvailablePeersResponse> {
            ::tpu_sync::proto::GetAvailablePeersResponse resp;
            resp.add_peer_endpoints(peer_addr);
            return resp;
          });
  pipe->server()
      ->dispatcher()
      .RegisterHandler<::tpu_sync::proto::PublishBundlesRequest>(
          [](const ControlContext& /*ctx*/,
             const ::tpu_sync::proto::PublishBundlesRequest& /*req*/)
              -> absl::StatusOr<::tpu_sync::proto::PublishBundlesResponse> {
            return ::tpu_sync::proto::PublishBundlesResponse{};
          });
  ABSL_ASSIGN_OR_RETURN(const int port, pipe->server()->Start(0));
  return TestPeerController{
      .pipe = std::move(pipe),
      .address = absl::StrCat("127.0.0.1:", port),
  };
}

std::vector<WeightTransferSpec> MakeSingleBundleSpecs(
    ::tpu_sync::rpc::StartTransferRequest request) {
  std::vector<WeightTransferSpec> specs;
  specs.push_back(
      WeightTransferSpec{.bundle_id = 0, .request = std::move(request)});
  return specs;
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
  // Layer 0 dst_shard 0 receives 2 contiguous batches (from src_shard 0 and 1).
  router.AddHostBuffer(/*buffer_id=*/0, /*shard_id=*/0, /*size_bytes=*/8, 0);
  // Layer 1 dst_shard 0 receives a strided gather (src_stride=4, dst_stride=2).
  router.AddHostBuffer(/*buffer_id=*/1, /*shard_id=*/0, /*size_bytes=*/6, 0);

  absl::Mutex cb_mu;
  std::vector<uint64_t> completed_layers;

  ::tpu_sync::rpc::StartTransferRequest recv_spec;
  recv_spec.set_uuid(1001);
  (*recv_spec.mutable_expected_layer_chunk_counts())[0] = 2;
  (*recv_spec.mutable_expected_layer_chunk_counts())[1] = 1;

  WeightReceiveSessionOptions recv_options;
  recv_options.on_layer_received = [&](uint64_t layer_idx) {
    absl::MutexLock lock(cb_mu);
    completed_layers.push_back(layer_idx);
    return absl::OkStatus();
  };
  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>>
      recv_session_or = WeightReceiveSession::CreatePushReceiveSession(
          MakeSingleBundleSpecs(std::move(recv_spec)), std::move(recv_options));
  ASSERT_THAT(recv_session_or, IsOk());
  std::shared_ptr<::tpu_raiden::TransferSession> recv_session =
      *std::move(recv_session_or);
  router.RegisterPushReceiveSession(/*uuid=*/1001, recv_session);

  GrpcTransportServer server(&router);
  ASSERT_THAT(server.Start(0), IsOkAndHolds(Gt(0)));
  GrpcTransportClient client;

  ASSERT_THAT(recv_session->Start(), IsOk());

  // Source host buffers for 2 layers.
  const std::vector<uint8_t> src_l0_s0 = {1, 2, 3, 4};
  const std::vector<uint8_t> src_l0_s1 = {5, 6, 7, 8};
  // Strided source: pick [10, 20] at offset 0 and [30, 40] at offset 4.
  const std::vector<uint8_t> src_l1_s0 = {10, 20, 99, 99, 30, 40, 99, 99};

  ::tpu_sync::rpc::StartTransferRequest send_spec;
  send_spec.set_uuid(1001);
  send_spec.set_is_sender(true);
  send_spec.set_parallelism(2);
  {
    auto* entry = (*send_spec.mutable_shard_push_schedules())[0].add_entries();
    entry->add_dst_peers(server.address());
    entry->set_layer_idx(0);
    entry->set_dst_shard_idx(0);
    entry->set_src_offset_bytes(0);
    entry->set_dst_offset_bytes(0);
    entry->set_size_bytes(4);
  }
  {
    auto* entry = (*send_spec.mutable_shard_push_schedules())[1].add_entries();
    entry->add_dst_peers(server.address());
    entry->set_layer_idx(0);
    entry->set_dst_shard_idx(0);
    entry->set_src_offset_bytes(0);
    entry->set_dst_offset_bytes(4);
    entry->set_size_bytes(4);
  }
  {
    auto* entry = (*send_spec.mutable_shard_push_schedules())[0].add_entries();
    entry->add_dst_peers(server.address());
    entry->set_layer_idx(1);
    entry->set_dst_shard_idx(0);
    entry->set_src_offset_bytes(0);
    entry->set_dst_offset_bytes(1);
    entry->set_size_bytes(2);
    entry->set_count(2);
    entry->set_src_stride_bytes(4);
    entry->set_dst_stride_bytes(2);
  }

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

  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>>
      send_session_or = WeightSendSession::CreatePushSendSession(
          &client, MakeSingleBundleSpecs(send_spec), src_provider);
  ASSERT_THAT(send_session_or, IsOk());
  std::shared_ptr<::tpu_raiden::TransferSession> send_session =
      *std::move(send_session_or);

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

TEST(WeightSendSessionTest, PullSendAndPullReceiveWholeModelEndToEnd) {
  TestSendTransportRouter router;

  auto src_l0_s0 = std::make_shared<std::vector<uint8_t>>(
      std::vector<uint8_t>{11, 22, 33, 44});
  auto src_l0_s1 = std::make_shared<std::vector<uint8_t>>(
      std::vector<uint8_t>{55, 66, 77, 88});
  // Contiguous source, strided destination (scatter).
  auto src_l1_s0 =
      std::make_shared<std::vector<uint8_t>>(std::vector<uint8_t>{1, 2, 3, 4});

  ::tpu_sync::rpc::StartTransferRequest send_spec;
  send_spec.set_uuid(2002);
  send_spec.set_is_sender(true);
  {
    auto* entry = (*send_spec.mutable_shard_push_schedules())[0].add_entries();
    entry->set_layer_idx(0);
    entry->set_dst_shard_idx(0);
    entry->set_src_offset_bytes(0);
    entry->set_dst_offset_bytes(0);
    entry->set_size_bytes(4);
  }
  {
    auto* entry = (*send_spec.mutable_shard_push_schedules())[1].add_entries();
    entry->set_layer_idx(0);
    entry->set_dst_shard_idx(0);
    entry->set_src_offset_bytes(0);
    entry->set_dst_offset_bytes(4);
    entry->set_size_bytes(4);
  }
  {
    auto* entry = (*send_spec.mutable_shard_push_schedules())[0].add_entries();
    entry->set_layer_idx(1);
    entry->set_dst_shard_idx(0);
    entry->set_src_offset_bytes(0);
    entry->set_dst_offset_bytes(0);
    entry->set_size_bytes(2);
    entry->set_count(2);
    entry->set_src_stride_bytes(2);
    entry->set_dst_stride_bytes(4);
  }

  auto src_provider =
      [&](uint64_t buffer_id,
          uint32_t shard_id) -> absl::StatusOr<absl::Span<const uint8_t>> {
    if (buffer_id == 0 && shard_id == 0) {
      return absl::MakeConstSpan(*src_l0_s0);
    }
    if (buffer_id == 0 && shard_id == 1) {
      return absl::MakeConstSpan(*src_l0_s1);
    }
    if (buffer_id == 1 && shard_id == 0) {
      return absl::MakeConstSpan(*src_l1_s0);
    }
    return absl::NotFoundError("Unknown source buffer");
  };

  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>>
      send_session_or = WeightSendSession::CreatePullSendSession(
          MakeSingleBundleSpecs(send_spec), src_provider);
  ASSERT_THAT(send_session_or, IsOk());
  std::shared_ptr<::tpu_raiden::TransferSession> send_session =
      *std::move(send_session_or);
  router.RegisterSession(/*uuid=*/2002, send_session);

  GrpcTransportServer server(&router);
  ASSERT_THAT(server.Start(0), IsOkAndHolds(Gt(0)));
  GrpcTransportClient client;

  ASSERT_THAT(send_session->Start(), IsOk());

  // Build receiver pull spec pointing to server.address().
  ::tpu_sync::rpc::StartTransferRequest recv_spec = send_spec;
  recv_spec.set_is_sender(false);
  recv_spec.set_parallelism(2);
  for (auto& [src_shard, schedule] :
       *recv_spec.mutable_shard_push_schedules()) {
    for (auto& entry : *schedule.mutable_entries()) {
      entry.add_dst_peers(server.address());
    }
  }

  std::vector<uint8_t> dst_l0_s0(8, 0);
  std::vector<uint8_t> dst_l1_s0(6, 0);
  auto dst_provider =
      [&](uint64_t buffer_id,
          uint32_t shard_id) -> absl::StatusOr<absl::Span<uint8_t>> {
    if (buffer_id == 0 && shard_id == 0) {
      return absl::MakeSpan(dst_l0_s0);
    }
    if (buffer_id == 1 && shard_id == 0) {
      return absl::MakeSpan(dst_l1_s0);
    }
    return absl::NotFoundError("Unknown dst buffer");
  };

  std::vector<WeightTransferSpec> recv_specs =
      MakeSingleBundleSpecs(std::move(recv_spec));
  absl::StatusOr<TestPeerController> controller =
      StartPeerController(server.address());
  ASSERT_THAT(controller, IsOk());
  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>>
      recv_session_or = WeightReceiveSession::CreatePullReceiveSession(
          &client, recv_specs, dst_provider,
          WeightReceiveSessionOptions{
              .control_pipe = controller->pipe.get(),
              .bundle_controllers = {{0, controller->address}},
              .publish_peer_endpoint = "127.0.0.1:19010",
          });
  ASSERT_THAT(recv_session_or, IsOk());
  std::shared_ptr<::tpu_raiden::TransferSession> recv_session =
      *std::move(recv_session_or);

  ASSERT_THAT(recv_session->Start(), IsOk());
  EXPECT_THAT(recv_session->GetDoneFuture().Await(), IsOk());
  EXPECT_THAT(send_session->GetDoneFuture().Await(), IsOk());
  EXPECT_THAT(dst_l0_s0, ElementsAre(11, 22, 33, 44, 55, 66, 77, 88));
  EXPECT_THAT(dst_l1_s0, ElementsAre(1, 2, 0, 0, 3, 4));

  server.Stop();
}

TEST(WeightSendSessionTest, PullSendFanoutServesMultipleReceivers) {
  TestSendTransportRouter router;
  auto src = std::make_shared<std::vector<uint8_t>>(
      std::vector<uint8_t>{42, 43, 44, 45});

  ::tpu_sync::rpc::StartTransferRequest send_spec;
  send_spec.set_uuid(3003);
  send_spec.set_is_sender(true);
  {
    auto* entry = (*send_spec.mutable_shard_push_schedules())[0].add_entries();
    entry->add_dst_peers("receiver_a");
    entry->add_dst_peers("receiver_b");
    entry->set_layer_idx(0);
    entry->set_dst_shard_idx(0);
    entry->set_src_offset_bytes(0);
    entry->set_dst_offset_bytes(0);
    entry->set_size_bytes(4);
  }

  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>>
      send_session_or = WeightSendSession::CreatePullSendSession(
          MakeSingleBundleSpecs(send_spec),
          [&](uint64_t, uint32_t) { return absl::MakeConstSpan(*src); },
          WeightSendSessionOptions{.host_buffer_owner = src});
  ASSERT_THAT(send_session_or, IsOk());
  std::shared_ptr<::tpu_raiden::TransferSession> send_session =
      *std::move(send_session_or);
  router.RegisterSession(/*uuid=*/3003, send_session);

  GrpcTransportServer server(&router);
  ASSERT_THAT(server.Start(0), IsOkAndHolds(Gt(0)));
  GrpcTransportClient client;

  ASSERT_THAT(send_session->Start(), IsOk());

  std::vector<uint8_t> dst_a(4, 0);
  std::vector<uint8_t> dst_b(4, 0);

  absl::StatusOr<TestPeerController> controller =
      StartPeerController(server.address());
  ASSERT_THAT(controller, IsOk());
  auto make_recv = [&](absl::Span<uint8_t> dst)
      -> absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> {
    ::tpu_sync::rpc::StartTransferRequest recv_spec;
    recv_spec.set_uuid(3003);
    auto* entry = (*recv_spec.mutable_shard_push_schedules())[0].add_entries();
    entry->add_dst_peers(server.address());
    entry->set_layer_idx(0);
    entry->set_dst_shard_idx(0);
    std::vector<WeightTransferSpec> recv_specs =
        MakeSingleBundleSpecs(std::move(recv_spec));
    return WeightReceiveSession::CreatePullReceiveSession(
        &client, recv_specs, [dst](uint64_t, uint32_t) { return dst; },
        WeightReceiveSessionOptions{
            .control_pipe = controller->pipe.get(),
            .bundle_controllers = {{0, controller->address}},
            .publish_peer_endpoint = "127.0.0.1:19011",
        });
  };

  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> recv_a_or =
      make_recv(absl::MakeSpan(dst_a));
  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> recv_b_or =
      make_recv(absl::MakeSpan(dst_b));
  ASSERT_THAT(recv_a_or, IsOk());
  ASSERT_THAT(recv_b_or, IsOk());
  std::shared_ptr<::tpu_raiden::TransferSession> recv_a = *std::move(recv_a_or);
  std::shared_ptr<::tpu_raiden::TransferSession> recv_b = *std::move(recv_b_or);

  ASSERT_THAT(recv_a->Start(), IsOk());
  ASSERT_THAT(recv_b->Start(), IsOk());

  EXPECT_THAT(recv_a->GetDoneFuture().Await(), IsOk());
  EXPECT_THAT(recv_b->GetDoneFuture().Await(), IsOk());
  EXPECT_THAT(send_session->GetDoneFuture().Await(), IsOk());
  EXPECT_THAT(dst_a, ElementsAre(42, 43, 44, 45));
  EXPECT_THAT(dst_b, ElementsAre(42, 43, 44, 45));

  server.Stop();
}

TEST(WeightSendSessionTest, PullSendWaitsForResponseOwnerReleaseToDrain) {
  TestSendTransportRouter router;
  auto src = std::make_shared<std::vector<uint8_t>>(4, 9);
  ::tpu_sync::rpc::StartTransferRequest spec;
  spec.set_uuid(6006);
  auto* entry = (*spec.mutable_shard_push_schedules())[0].add_entries();
  entry->set_layer_idx(1);
  entry->set_dst_shard_idx(0);
  entry->set_src_offset_bytes(0);
  entry->set_dst_offset_bytes(0);
  entry->set_size_bytes(4);

  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> send_or =
      WeightSendSession::CreatePullSendSession(
          MakeSingleBundleSpecs(spec),
          [&](uint64_t, uint32_t) { return absl::MakeConstSpan(*src); },
          WeightSendSessionOptions{.host_buffer_owner = src});
  ASSERT_THAT(send_or, IsOk());
  std::shared_ptr<::tpu_raiden::TransferSession> send_session =
      *std::move(send_or);
  router.RegisterSession(/*uuid=*/6006, send_session);
  ASSERT_THAT(send_session->Start(), IsOk());

  PullChunksRequest req{
      .uuid = 6006, .buffer_id = 1, .shard_id = 0, .chunk_batch_id = 0};
  absl::StatusOr<PullChunksResponse> resp_or = router.OnPullChunks(req);
  ASSERT_THAT(resp_or, IsOk());

  EXPECT_TRUE(send_session->IsDraining());
  EXPECT_FALSE(send_session->GetDoneFuture().IsReady());

  // External EndOp() must be a no-op and not prematurely drain internal leases.
  send_session->EndOp();
  EXPECT_FALSE(send_session->GetDoneFuture().IsReady());

  resp_or->owner.reset();
  EXPECT_TRUE(send_session->GetDoneFuture().IsReady());
  EXPECT_THAT(send_session->GetDoneFuture().Await(), IsOk());
}

TEST(WeightSendSessionTest, PullSendStartSucceedsAfterEarlyPullCompletion) {
  TestSendTransportRouter router;
  auto src = std::make_shared<std::vector<uint8_t>>(4, 9);
  ::tpu_sync::rpc::StartTransferRequest spec;
  spec.set_uuid(6007);
  auto* entry = (*spec.mutable_shard_push_schedules())[0].add_entries();
  entry->set_layer_idx(0);
  entry->set_dst_shard_idx(0);
  entry->set_src_offset_bytes(0);
  entry->set_dst_offset_bytes(0);
  entry->set_size_bytes(4);

  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> send_or =
      WeightSendSession::CreatePullSendSession(
          MakeSingleBundleSpecs(spec),
          [&](uint64_t, uint32_t) { return absl::MakeConstSpan(*src); },
          WeightSendSessionOptions{.host_buffer_owner = src});
  ASSERT_THAT(send_or, IsOk());
  std::shared_ptr<::tpu_raiden::TransferSession> send_session =
      *std::move(send_or);
  router.RegisterSession(/*uuid=*/6007, send_session);

  // Pull arrives and completes before Start() is called.
  PullChunksRequest req{
      .uuid = 6007, .buffer_id = 0, .shard_id = 0, .chunk_batch_id = 0};
  absl::StatusOr<PullChunksResponse> resp_or = router.OnPullChunks(req);
  ASSERT_THAT(resp_or, IsOk());
  resp_or->owner.reset();
  EXPECT_TRUE(send_session->GetDoneFuture().IsReady());

  // Start() succeeds once, and rejects a duplicate call.
  EXPECT_THAT(send_session->Start(), IsOk());
  EXPECT_THAT(send_session->Start(),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST(WeightSendSessionTest, RejectsNegativeParallelismAndExcessiveExpansion) {
  GrpcTransportClient client;
  const std::vector<uint8_t> src(4, 1);
  auto provider = [&](uint64_t, uint32_t) { return absl::MakeConstSpan(src); };

  ::tpu_sync::rpc::StartTransferRequest neg_spec;
  neg_spec.set_uuid(7001);
  neg_spec.set_parallelism(-1);
  EXPECT_THAT(WeightSendSession::CreatePushSendSession(
                  &client, MakeSingleBundleSpecs(neg_spec), provider),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Zero-stride outer expansion exceeding kMaxChunkItemsPerSession is rejected.
  ::tpu_sync::rpc::StartTransferRequest huge_spec;
  huge_spec.set_uuid(7002);
  auto* entry = (*huge_spec.mutable_shard_push_schedules())[0].add_entries();
  entry->add_dst_peers("127.0.0.1:1234");
  entry->set_layer_idx(0);
  entry->set_dst_shard_idx(0);
  entry->set_src_offset_bytes(0);
  entry->set_dst_offset_bytes(0);
  entry->set_size_bytes(0);
  entry->add_outer_counts(2000);
  entry->add_outer_counts(2000);
  entry->add_outer_src_strides_bytes(0);
  entry->add_outer_src_strides_bytes(0);
  entry->add_outer_dst_strides_bytes(0);
  entry->add_outer_dst_strides_bytes(0);
  EXPECT_THAT(WeightSendSession::CreatePushSendSession(
                  &client, MakeSingleBundleSpecs(huge_spec), provider),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(WeightSendSession::CreatePullSendSession(
                  MakeSingleBundleSpecs(huge_spec), provider),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(WeightSendSessionTest, EmptySpecsCompleteImmediatelyOnStart) {
  GrpcTransportClient client;
  auto unused_provider =
      [](uint64_t, uint32_t) -> absl::StatusOr<absl::Span<const uint8_t>> {
    return absl::NotFoundError("unused");
  };

  ::tpu_sync::rpc::StartTransferRequest spec;
  spec.set_uuid(3);
  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> push_send_or =
      WeightSendSession::CreatePushSendSession(
          &client, MakeSingleBundleSpecs(spec), unused_provider);
  ASSERT_THAT(push_send_or, IsOk());
  ASSERT_THAT((*push_send_or)->Start(), IsOk());
  EXPECT_TRUE((*push_send_or)->GetDoneFuture().IsReady());
  EXPECT_THAT((*push_send_or)->GetDoneFuture().Await(), IsOk());

  spec.set_uuid(4);
  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> pull_send_or =
      WeightSendSession::CreatePullSendSession(MakeSingleBundleSpecs(spec),
                                               unused_provider);
  ASSERT_THAT(pull_send_or, IsOk());
  ASSERT_THAT((*pull_send_or)->Start(), IsOk());
  EXPECT_TRUE((*pull_send_or)->GetDoneFuture().IsReady());
  EXPECT_THAT((*pull_send_or)->GetDoneFuture().Await(), IsOk());
}

TEST(WeightSendSessionTest, TransferSessionInterfaceContracts) {
  GrpcTransportClient client;
  auto past = std::chrono::steady_clock::now() - std::chrono::seconds(1);
  ::tpu_sync::rpc::StartTransferRequest spec;
  spec.set_uuid(10);

  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> send_or =
      WeightSendSession::CreatePushSendSession(
          &client, MakeSingleBundleSpecs(spec),
          [](uint64_t, uint32_t) -> absl::StatusOr<absl::Span<const uint8_t>> {
            return absl::NotFoundError("unused");
          },
          WeightSendSessionOptions{.deadline = past});
  ASSERT_THAT(send_or, IsOk());
  ::tpu_raiden::TransferSession* send_iface = send_or->get();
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

  ::tpu_sync::rpc::StartTransferRequest recv_spec;
  recv_spec.set_uuid(8001);
  (*recv_spec.mutable_expected_layer_chunk_counts())[0] = 1;
  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> recv_or =
      WeightReceiveSession::CreatePushReceiveSession(
          MakeSingleBundleSpecs(std::move(recv_spec)));
  ASSERT_THAT(recv_or, IsOk());
  std::shared_ptr<::tpu_raiden::TransferSession> recv_session =
      *std::move(recv_or);
  router.RegisterSession(8001, recv_session);
  ASSERT_THAT(recv_session->Start(), IsOk());

  std::vector<uint8_t> src(4, 0);
  auto [promise, future] = tsl::MakePromise<>();

  ::tpu_sync::rpc::StartTransferRequest send_spec;
  send_spec.set_uuid(8001);
  send_spec.set_is_sender(true);
  {
    auto* entry = (*send_spec.mutable_shard_push_schedules())[0].add_entries();
    entry->add_dst_peers(server.address());
    entry->set_layer_idx(0);
    entry->set_dst_shard_idx(0);
    entry->set_src_offset_bytes(0);
    entry->set_dst_offset_bytes(0);
    entry->set_size_bytes(4);
  }

  WeightSendSessionOptions options;
  options.data_ready_future_provider = [f = future](size_t) { return f; };

  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> send_or =
      WeightSendSession::CreatePushSendSession(
          &client, MakeSingleBundleSpecs(send_spec),
          [&](uint64_t, uint32_t) { return absl::MakeConstSpan(src); },
          std::move(options));
  ASSERT_THAT(send_or, IsOk());
  std::shared_ptr<::tpu_raiden::TransferSession> send_session =
      *std::move(send_or);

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
  ::tpu_sync::rpc::StartTransferRequest spec;
  spec.set_uuid(8002);
  {
    auto* entry = (*spec.mutable_shard_push_schedules())[0].add_entries();
    entry->add_dst_peers("127.0.0.1:1");
    entry->set_layer_idx(0);
    entry->set_dst_shard_idx(0);
    entry->set_src_offset_bytes(0);
    entry->set_dst_offset_bytes(0);
    entry->set_size_bytes(4);
  }

  auto [promise, future] = tsl::MakePromise<>();
  WeightSendSessionOptions options;
  options.data_ready_future_provider = [f = future](size_t) { return f; };
  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> send_or =
      WeightSendSession::CreatePushSendSession(
          &client, MakeSingleBundleSpecs(spec),
          [&](uint64_t, uint32_t) { return absl::MakeConstSpan(src); },
          std::move(options));
  ASSERT_THAT(send_or, IsOk());
  ASSERT_THAT((*send_or)->Start(), IsOk());
  promise.Set(absl::InternalError("d2h failed"));
  EXPECT_THAT((*send_or)->GetDoneFuture().Await(),
              StatusIs(absl::StatusCode::kInternal));
}

TEST(WeightSendSessionTest, PullSendWaitsForDataReadyFutureBeforeServing) {
  TestSendTransportRouter router;
  auto src = std::make_shared<std::vector<uint8_t>>(4, 0);
  auto [promise, future] = tsl::MakePromise<>();

  ::tpu_sync::rpc::StartTransferRequest send_spec;
  send_spec.set_uuid(8003);
  send_spec.set_is_sender(true);
  {
    auto* entry = (*send_spec.mutable_shard_push_schedules())[0].add_entries();
    entry->set_layer_idx(0);
    entry->set_dst_shard_idx(0);
    entry->set_src_offset_bytes(0);
    entry->set_dst_offset_bytes(0);
    entry->set_size_bytes(4);
  }

  WeightSendSessionOptions options;
  options.host_buffer_owner = src;
  options.data_ready_future_provider = [f = future](size_t) { return f; };

  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> send_or =
      WeightSendSession::CreatePullSendSession(
          MakeSingleBundleSpecs(send_spec),
          [&](uint64_t, uint32_t) { return absl::MakeConstSpan(*src); },
          std::move(options));
  ASSERT_THAT(send_or, IsOk());
  std::shared_ptr<::tpu_raiden::TransferSession> send_session =
      *std::move(send_or);
  router.RegisterSession(8003, send_session);

  GrpcTransportServer server(&router);
  ASSERT_THAT(server.Start(0), IsOkAndHolds(Gt(0)));
  GrpcTransportClient client;
  ASSERT_THAT(send_session->Start(), IsOk());

  std::vector<uint8_t> dst(4, 0);
  ::tpu_sync::rpc::StartTransferRequest recv_spec = send_spec;
  recv_spec.set_is_sender(false);
  (*recv_spec.mutable_shard_push_schedules())[0]
      .mutable_entries(0)
      ->add_dst_peers(server.address());

  std::vector<WeightTransferSpec> recv_specs =
      MakeSingleBundleSpecs(std::move(recv_spec));
  absl::StatusOr<TestPeerController> controller =
      StartPeerController(server.address());
  ASSERT_THAT(controller, IsOk());
  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> recv_or =
      WeightReceiveSession::CreatePullReceiveSession(
          &client, recv_specs,
          [&](uint64_t, uint32_t) { return absl::MakeSpan(dst); },
          WeightReceiveSessionOptions{
              .control_pipe = controller->pipe.get(),
              .bundle_controllers = {{0, controller->address}},
              .publish_peer_endpoint = "127.0.0.1:19010",
          });
  ASSERT_THAT(recv_or, IsOk());
  std::shared_ptr<::tpu_raiden::TransferSession> recv_session =
      *std::move(recv_or);

  ASSERT_THAT(recv_session->Start(), IsOk());
  EXPECT_FALSE(recv_session->GetDoneFuture().IsReady());

  // Populate host memory and resolve D2H future; pull completes with new bytes.
  *src = {12, 34, 56, 78};
  promise.Set(absl::OkStatus());

  EXPECT_THAT(recv_session->GetDoneFuture().Await(), IsOk());
  EXPECT_THAT(send_session->GetDoneFuture().Await(), IsOk());
  EXPECT_THAT(dst, ElementsAre(12, 34, 56, 78));
  server.Stop();
}

TEST(WeightSendSessionTest, PullSendFailsOnDataReadyError) {
  TestSendTransportRouter router;
  auto src = std::make_shared<std::vector<uint8_t>>(4, 1);

  ::tpu_sync::rpc::StartTransferRequest spec;
  spec.set_uuid(8004);
  {
    auto* entry = (*spec.mutable_shard_push_schedules())[0].add_entries();
    entry->set_layer_idx(0);
    entry->set_dst_shard_idx(0);
    entry->set_src_offset_bytes(0);
    entry->set_dst_offset_bytes(0);
    entry->set_size_bytes(4);
  }

  auto [promise, future] = tsl::MakePromise<>();
  WeightSendSessionOptions options;
  options.host_buffer_owner = src;
  options.data_ready_future_provider = [f = future](size_t) { return f; };
  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> send_or =
      WeightSendSession::CreatePullSendSession(
          MakeSingleBundleSpecs(spec),
          [&](uint64_t, uint32_t) { return absl::MakeConstSpan(*src); },
          std::move(options));
  ASSERT_THAT(send_or, IsOk());
  router.RegisterSession(8004, *send_or);
  ASSERT_THAT((*send_or)->Start(), IsOk());

  // D2H failure propagates asynchronously through PullChunksReactor OnReady().
  GrpcTransportServer server(&router);
  ASSERT_THAT(server.Start(0), IsOkAndHolds(Gt(0)));
  GrpcTransportClient client;

  std::vector<uint8_t> dst(4, 0);
  ::tpu_sync::rpc::StartTransferRequest recv_spec = spec;
  recv_spec.set_is_sender(false);
  (*recv_spec.mutable_shard_push_schedules())[0]
      .mutable_entries(0)
      ->add_dst_peers(server.address());
  std::vector<WeightTransferSpec> recv_specs =
      MakeSingleBundleSpecs(std::move(recv_spec));
  absl::StatusOr<TestPeerController> controller =
      StartPeerController(server.address());
  ASSERT_THAT(controller, IsOk());
  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> recv_or =
      WeightReceiveSession::CreatePullReceiveSession(
          &client, recv_specs,
          [&](uint64_t, uint32_t) { return absl::MakeSpan(dst); },
          WeightReceiveSessionOptions{
              .control_pipe = controller->pipe.get(),
              .bundle_controllers = {{0, controller->address}},
              .publish_peer_endpoint = "127.0.0.1:19010",
          });
  ASSERT_THAT(recv_or, IsOk());
  ASSERT_THAT((*recv_or)->Start(), IsOk());

  promise.Set(absl::InternalError("d2h failed"));
  EXPECT_THAT((*recv_or)->GetDoneFuture().Await(),
              StatusIs(absl::StatusCode::kInternal));
  EXPECT_THAT((*send_or)->GetDoneFuture().Await(),
              StatusIs(absl::StatusCode::kInternal));
  server.Stop();
}

TEST(WeightSendSessionTest, DataReadyGuardsInvalidFutureAndUnknownBuf) {
  GrpcTransportClient client;
  const std::vector<uint8_t> src = {1, 2, 3, 4};

  ::tpu_sync::rpc::StartTransferRequest spec;
  spec.set_uuid(8007);
  {
    auto* entry = (*spec.mutable_shard_push_schedules())[0].add_entries();
    entry->add_dst_peers("127.0.0.1:1");
    entry->set_layer_idx(0);
    entry->set_dst_shard_idx(0);
    entry->set_src_offset_bytes(0);
    entry->set_dst_offset_bytes(0);
    entry->set_size_bytes(4);
  }

  // Invalid tsl::Future<> returned by provider produces kInternal instead of
  // crashing.
  {
    WeightSendSessionOptions opts;
    opts.data_ready_future_provider = [](size_t) { return tsl::Future<>(); };
    absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> send_or =
        WeightSendSession::CreatePushSendSession(
            &client, MakeSingleBundleSpecs(spec),
            [&](uint64_t, uint32_t) { return absl::MakeConstSpan(src); },
            std::move(opts));
    ASSERT_THAT(send_or, IsOk());
    EXPECT_THAT((*send_or)->GetDataReadyFuture(0).Await(),
                StatusIs(absl::StatusCode::kInternal));
  }

  // PullSendSession ignores unknown buffer_id in GetDataReadyFuture so a bogus
  // pull returns kNotFound without invoking the provider or aborting the
  // session.
  {
    TestSendTransportRouter router;
    bool provider_called_for_unknown = false;
    WeightSendSessionOptions opts;
    opts.data_ready_future_provider = [&](size_t layer) {
      if (layer != 0) {
        provider_called_for_unknown = true;
        return tsl::Future<>(absl::InternalError("unexpected layer"));
      }
      return tsl::Future<>(absl::OkStatus());
    };
    absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> send_or =
        WeightSendSession::CreatePullSendSession(
            MakeSingleBundleSpecs(spec),
            [&](uint64_t, uint32_t) { return absl::MakeConstSpan(src); },
            std::move(opts));
    ASSERT_THAT(send_or, IsOk());
    router.RegisterSession(8007, *send_or);
    ASSERT_THAT((*send_or)->Start(), IsOk());

    GrpcTransportServer server(&router);
    ASSERT_THAT(server.Start(0), IsOkAndHolds(Gt(0)));
    std::vector<uint8_t> dst(4, 0);
    EXPECT_THAT(client.PullChunks(server.address(),
                                  PullChunksRequest{.uuid = 8007,
                                                    .buffer_id = 999,
                                                    .shard_id = 0,
                                                    .chunk_batch_id = 0},
                                  absl::MakeSpan(dst)),
                StatusIs(absl::StatusCode::kNotFound));
    EXPECT_FALSE(provider_called_for_unknown);
    EXPECT_FALSE((*send_or)->GetDoneFuture().IsReady());

    // Valid pull still succeeds.
    EXPECT_THAT(client.PullChunks(server.address(),
                                  PullChunksRequest{.uuid = 8007,
                                                    .buffer_id = 0,
                                                    .shard_id = 0,
                                                    .chunk_batch_id = 0},
                                  absl::MakeSpan(dst)),
                IsOk());
    EXPECT_THAT((*send_or)->GetDoneFuture().Await(), IsOk());
    EXPECT_THAT(dst, ElementsAre(1, 2, 3, 4));
    server.Stop();
  }

  // Direct OnPullChunks awaits a pending valid future before serving.
  {
    TestSendTransportRouter router;
    auto [promise, future] = tsl::MakePromise<>();
    WeightSendSessionOptions opts;
    opts.data_ready_future_provider = [f = future](size_t) { return f; };
    absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> send_or =
        WeightSendSession::CreatePullSendSession(
            MakeSingleBundleSpecs(spec),
            [&](uint64_t, uint32_t) { return absl::MakeConstSpan(src); },
            std::move(opts));
    ASSERT_THAT(send_or, IsOk());
    router.RegisterSession(8007, *send_or);
    ASSERT_THAT((*send_or)->Start(), IsOk());

    PullChunksRequest req{
        .uuid = 8007, .buffer_id = 0, .shard_id = 0, .chunk_batch_id = 0};
    absl::StatusOr<PullChunksResponse> resp;
    std::thread pull_thread([&]() { resp = router.OnPullChunks(req); });
    promise.Set(absl::OkStatus());
    pull_thread.join();

    ASSERT_THAT(resp, IsOk());
    resp->owner.reset();
    EXPECT_THAT((*send_or)->GetDoneFuture().Await(), IsOk());
  }
}

TEST(WeightSendSessionTest, GetDoneFutureSupportsOnReadyBeforeAndAfterSettle) {
  const std::vector<uint8_t> src = {1, 2, 3, 4};
  ::tpu_sync::rpc::StartTransferRequest spec;
  spec.set_uuid(8008);
  {
    auto* entry = (*spec.mutable_shard_push_schedules())[0].add_entries();
    entry->add_dst_peers("127.0.0.1:1");
    entry->set_layer_idx(0);
    entry->set_dst_shard_idx(0);
    entry->set_src_offset_bytes(0);
    entry->set_dst_offset_bytes(0);
    entry->set_size_bytes(4);
  }
  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> send_or =
      WeightSendSession::CreatePullSendSession(
          MakeSingleBundleSpecs(spec),
          [&](uint64_t, uint32_t) { return absl::MakeConstSpan(src); });
  ASSERT_THAT(send_or, IsOk());
  std::shared_ptr<::tpu_raiden::TransferSession> session = *std::move(send_or);
  ASSERT_THAT(session->Start(), IsOk());

  tsl::Future<> done = session->GetDoneFuture();
  EXPECT_FALSE(done.IsReady());
  bool pre_called = false;
  absl::Status pre_status;
  done.OnReady([&](absl::Status status) {
    pre_called = true;
    pre_status = std::move(status);
  });
  EXPECT_FALSE(pre_called);

  session->Finish(absl::CancelledError("aborted"));
  EXPECT_TRUE(done.IsReady());
  EXPECT_TRUE(session->GetDoneFuture().IsReady());
  EXPECT_TRUE(pre_called);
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

  // Empty specs vector is rejected.
  EXPECT_THAT(WeightSendSession::CreatePushSendSession(&client, {}, provider),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(WeightSendSession::CreatePullSendSession({}, provider),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Duplicate bundle_id is rejected.
  {
    ::tpu_sync::rpc::StartTransferRequest req;
    req.set_uuid(9001);
    std::vector<WeightTransferSpec> specs = {
        WeightTransferSpec{.bundle_id = 7, .request = req},
        WeightTransferSpec{.bundle_id = 7, .request = req},
    };
    EXPECT_THAT(
        WeightSendSession::CreatePushSendSession(&client, specs, provider),
        StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_THAT(WeightSendSession::CreatePullSendSession(specs, provider),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Mismatched uuid across bundles is rejected.
  {
    ::tpu_sync::rpc::StartTransferRequest req0;
    req0.set_uuid(9001);
    ::tpu_sync::rpc::StartTransferRequest req1;
    req1.set_uuid(9002);
    std::vector<WeightTransferSpec> specs = {
        WeightTransferSpec{.bundle_id = 0, .request = req0},
        WeightTransferSpec{.bundle_id = 1, .request = req1},
    };
    EXPECT_THAT(
        WeightSendSession::CreatePushSendSession(&client, specs, provider),
        StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_THAT(WeightSendSession::CreatePullSendSession(specs, provider),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Overlapping buffer_id across bundles is rejected.
  {
    ::tpu_sync::rpc::StartTransferRequest req0;
    req0.set_uuid(9001);
    auto* entry0 = (*req0.mutable_shard_push_schedules())[0].add_entries();
    entry0->add_dst_peers("127.0.0.1:1");
    entry0->set_layer_idx(0);
    entry0->set_dst_shard_idx(0);
    entry0->set_size_bytes(4);

    ::tpu_sync::rpc::StartTransferRequest req1;
    req1.set_uuid(9001);
    auto* entry1 = (*req1.mutable_shard_push_schedules())[1].add_entries();
    entry1->add_dst_peers("127.0.0.1:1");
    entry1->set_layer_idx(0);
    entry1->set_dst_shard_idx(0);
    entry1->set_size_bytes(4);

    std::vector<WeightTransferSpec> specs = {
        WeightTransferSpec{.bundle_id = 0, .request = req0},
        WeightTransferSpec{.bundle_id = 1, .request = req1},
    };
    EXPECT_THAT(
        WeightSendSession::CreatePushSendSession(&client, specs, provider),
        StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_THAT(WeightSendSession::CreatePullSendSession(specs, provider),
                StatusIs(absl::StatusCode::kInvalidArgument));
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

  // Receiver expects Bundle 10 (buffers 0 & 1), Bundle 20 (buffer 2), and an
  // empty Bundle 30.
  ::tpu_sync::rpc::StartTransferRequest recv_b10;
  recv_b10.set_uuid(9100);
  (*recv_b10.mutable_expected_layer_chunk_counts())[0] = 2;
  (*recv_b10.mutable_expected_layer_chunk_counts())[1] = 1;
  ::tpu_sync::rpc::StartTransferRequest recv_b20;
  recv_b20.set_uuid(9100);
  (*recv_b20.mutable_expected_layer_chunk_counts())[2] = 1;
  ::tpu_sync::rpc::StartTransferRequest recv_b30;
  recv_b30.set_uuid(9100);

  std::vector<WeightTransferSpec> recv_specs = {
      WeightTransferSpec{.bundle_id = 10, .request = std::move(recv_b10)},
      WeightTransferSpec{.bundle_id = 20, .request = std::move(recv_b20)},
      WeightTransferSpec{.bundle_id = 30, .request = std::move(recv_b30)},
  };
  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> recv_session =
      WeightReceiveSession::CreatePushReceiveSession(recv_specs);
  ASSERT_THAT(recv_session, IsOk());
  router.RegisterSession(/*uuid=*/9100, *recv_session);
  ASSERT_THAT((*recv_session)->Start(), IsOk());

  const std::vector<uint8_t> src_b0_s0 = {1, 2, 3, 4};
  const std::vector<uint8_t> src_b0_s1 = {5, 6, 7, 8};
  const std::vector<uint8_t> src_b1_s0 = {9, 10};
  const std::vector<uint8_t> src_b2_s0 = {11, 12, 13};

  ::tpu_sync::rpc::StartTransferRequest send_b10;
  send_b10.set_uuid(9100);
  send_b10.set_is_sender(true);
  send_b10.set_parallelism(2);
  {
    auto* entry = (*send_b10.mutable_shard_push_schedules())[0].add_entries();
    entry->add_dst_peers(server.address());
    entry->set_layer_idx(0);
    entry->set_dst_shard_idx(0);
    entry->set_src_offset_bytes(0);
    entry->set_dst_offset_bytes(0);
    entry->set_size_bytes(4);
  }
  {
    auto* entry = (*send_b10.mutable_shard_push_schedules())[1].add_entries();
    entry->add_dst_peers(server.address());
    entry->set_layer_idx(0);
    entry->set_dst_shard_idx(0);
    entry->set_src_offset_bytes(0);
    entry->set_dst_offset_bytes(4);
    entry->set_size_bytes(4);
  }
  {
    auto* entry = (*send_b10.mutable_shard_push_schedules())[0].add_entries();
    entry->add_dst_peers(server.address());
    entry->set_layer_idx(1);
    entry->set_dst_shard_idx(0);
    entry->set_src_offset_bytes(0);
    entry->set_dst_offset_bytes(0);
    entry->set_size_bytes(2);
  }

  ::tpu_sync::rpc::StartTransferRequest send_b20;
  send_b20.set_uuid(9100);
  send_b20.set_is_sender(true);
  send_b20.set_parallelism(3);
  {
    auto* entry = (*send_b20.mutable_shard_push_schedules())[0].add_entries();
    entry->add_dst_peers(server.address());
    entry->set_layer_idx(2);
    entry->set_dst_shard_idx(0);
    entry->set_src_offset_bytes(0);
    entry->set_dst_offset_bytes(0);
    entry->set_size_bytes(3);
  }

  ::tpu_sync::rpc::StartTransferRequest send_b30;
  send_b30.set_uuid(9100);
  send_b30.set_is_sender(true);

  std::vector<WeightTransferSpec> send_specs = {
      WeightTransferSpec{.bundle_id = 10, .request = std::move(send_b10)},
      WeightTransferSpec{.bundle_id = 20, .request = std::move(send_b20)},
      WeightTransferSpec{.bundle_id = 30, .request = std::move(send_b30)},
  };

  auto src_provider =
      [&](uint64_t buffer_id,
          uint32_t shard_id) -> absl::StatusOr<absl::Span<const uint8_t>> {
    if (buffer_id == 0 && shard_id == 0) return absl::MakeConstSpan(src_b0_s0);
    if (buffer_id == 0 && shard_id == 1) return absl::MakeConstSpan(src_b0_s1);
    if (buffer_id == 1 && shard_id == 0) return absl::MakeConstSpan(src_b1_s0);
    if (buffer_id == 2 && shard_id == 0) return absl::MakeConstSpan(src_b2_s0);
    return absl::NotFoundError("Unknown source buffer");
  };

  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> send_session =
      WeightSendSession::CreatePushSendSession(&client, send_specs,
                                               src_provider);
  ASSERT_THAT(send_session, IsOk());

  ASSERT_THAT((*send_session)->Start(), IsOk());
  EXPECT_THAT((*send_session)->GetDoneFuture().Await(), IsOk());
  EXPECT_THAT((*recv_session)->GetDoneFuture().Await(), IsOk());

  EXPECT_THAT(router.ReadHostBuffer(0, 0), ElementsAre(1, 2, 3, 4, 5, 6, 7, 8));
  EXPECT_THAT(router.ReadHostBuffer(1, 0), ElementsAre(9, 10));
  EXPECT_THAT(router.ReadHostBuffer(2, 0), ElementsAre(11, 12, 13));
  server.Stop();
}

TEST(WeightSendSessionTest, PullSendAndPullReceiveMultipleBundlesEndToEnd) {
  TestSendTransportRouter router;
  auto src_b0_s0 =
      std::make_shared<std::vector<uint8_t>>(std::vector<uint8_t>{1, 2, 3, 4});
  auto src_b0_s1 =
      std::make_shared<std::vector<uint8_t>>(std::vector<uint8_t>{5, 6, 7, 8});
  auto src_b1_s0 =
      std::make_shared<std::vector<uint8_t>>(std::vector<uint8_t>{9, 10});
  auto src_b2_s0 =
      std::make_shared<std::vector<uint8_t>>(std::vector<uint8_t>{11, 12, 13});

  ::tpu_sync::rpc::StartTransferRequest send_b10;
  send_b10.set_uuid(9200);
  send_b10.set_is_sender(true);
  {
    auto* entry = (*send_b10.mutable_shard_push_schedules())[0].add_entries();
    entry->set_layer_idx(0);
    entry->set_dst_shard_idx(0);
    entry->set_src_offset_bytes(0);
    entry->set_dst_offset_bytes(0);
    entry->set_size_bytes(4);
  }
  {
    auto* entry = (*send_b10.mutable_shard_push_schedules())[1].add_entries();
    entry->set_layer_idx(0);
    entry->set_dst_shard_idx(0);
    entry->set_src_offset_bytes(0);
    entry->set_dst_offset_bytes(4);
    entry->set_size_bytes(4);
  }
  {
    auto* entry = (*send_b10.mutable_shard_push_schedules())[0].add_entries();
    entry->set_layer_idx(1);
    entry->set_dst_shard_idx(0);
    entry->set_src_offset_bytes(0);
    entry->set_dst_offset_bytes(0);
    entry->set_size_bytes(2);
  }

  ::tpu_sync::rpc::StartTransferRequest send_b20;
  send_b20.set_uuid(9200);
  send_b20.set_is_sender(true);
  {
    auto* entry = (*send_b20.mutable_shard_push_schedules())[0].add_entries();
    entry->set_layer_idx(2);
    entry->set_dst_shard_idx(0);
    entry->set_src_offset_bytes(0);
    entry->set_dst_offset_bytes(0);
    entry->set_size_bytes(3);
  }

  ::tpu_sync::rpc::StartTransferRequest send_b30;
  send_b30.set_uuid(9200);
  send_b30.set_is_sender(true);

  std::vector<WeightTransferSpec> send_specs = {
      WeightTransferSpec{.bundle_id = 10, .request = send_b10},
      WeightTransferSpec{.bundle_id = 20, .request = send_b20},
      WeightTransferSpec{.bundle_id = 30, .request = send_b30},
  };

  auto src_provider =
      [&](uint64_t buffer_id,
          uint32_t shard_id) -> absl::StatusOr<absl::Span<const uint8_t>> {
    if (buffer_id == 0 && shard_id == 0) return absl::MakeConstSpan(*src_b0_s0);
    if (buffer_id == 0 && shard_id == 1) return absl::MakeConstSpan(*src_b0_s1);
    if (buffer_id == 1 && shard_id == 0) return absl::MakeConstSpan(*src_b1_s0);
    if (buffer_id == 2 && shard_id == 0) return absl::MakeConstSpan(*src_b2_s0);
    return absl::NotFoundError("Unknown source buffer");
  };

  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> send_session =
      WeightSendSession::CreatePullSendSession(send_specs, src_provider);
  ASSERT_THAT(send_session, IsOk());
  router.RegisterSession(/*uuid=*/9200, *send_session);

  GrpcTransportServer server(&router);
  ASSERT_THAT(server.Start(0), IsOkAndHolds(Gt(0)));
  GrpcTransportClient client;
  ASSERT_THAT((*send_session)->Start(), IsOk());

  absl::StatusOr<TestPeerController> controller =
      StartPeerController(server.address());
  ASSERT_THAT(controller, IsOk());

  send_b10.set_is_sender(false);
  send_b10.set_parallelism(2);
  send_b20.set_is_sender(false);
  send_b30.set_is_sender(false);
  std::vector<WeightTransferSpec> recv_specs = {
      WeightTransferSpec{.bundle_id = 10, .request = std::move(send_b10)},
      WeightTransferSpec{.bundle_id = 20, .request = std::move(send_b20)},
      WeightTransferSpec{.bundle_id = 30, .request = std::move(send_b30)},
  };

  std::vector<uint8_t> dst_b0(8, 0);
  std::vector<uint8_t> dst_b1(2, 0);
  std::vector<uint8_t> dst_b2(3, 0);
  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> recv_session =
      WeightReceiveSession::CreatePullReceiveSession(
          &client, recv_specs,
          [&](uint64_t buffer_id,
              uint32_t) -> absl::StatusOr<absl::Span<uint8_t>> {
            if (buffer_id == 0) return absl::MakeSpan(dst_b0);
            if (buffer_id == 1) return absl::MakeSpan(dst_b1);
            if (buffer_id == 2) return absl::MakeSpan(dst_b2);
            return absl::NotFoundError("Unknown dst buffer");
          },
          WeightReceiveSessionOptions{
              .control_pipe = controller->pipe.get(),
              .bundle_controllers = {
                  {10, controller->address},
                  {20, controller->address},
                  {30, controller->address},
              },
              .publish_peer_endpoint = "127.0.0.1:19010",
          });
  ASSERT_THAT(recv_session, IsOk());

  ASSERT_THAT((*recv_session)->Start(), IsOk());
  EXPECT_THAT((*recv_session)->GetDoneFuture().Await(), IsOk());
  EXPECT_THAT((*send_session)->GetDoneFuture().Await(), IsOk());

  EXPECT_THAT(dst_b0, ElementsAre(1, 2, 3, 4, 5, 6, 7, 8));
  EXPECT_THAT(dst_b1, ElementsAre(9, 10));
  EXPECT_THAT(dst_b2, ElementsAre(11, 12, 13));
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
     PullSendStartPublishesBundlesToDistributedControllersAndValidatesOptions) {
  constexpr uint64_t kUuid = 9400;
  std::vector<uint8_t> buf0 = {1, 2, 3, 4};
  std::vector<uint8_t> buf1 = {5, 6, 7, 8};
  std::vector<uint8_t> buf2 = {9, 10, 11, 12};
  auto buffer_provider = [&](uint64_t buffer_id, uint32_t shard_id)
      -> absl::StatusOr<absl::Span<const uint8_t>> {
    if (shard_id != 0) return absl::NotFoundError("unexpected shard");
    if (buffer_id == 0) return absl::MakeConstSpan(buf0);
    if (buffer_id == 1) return absl::MakeConstSpan(buf1);
    if (buffer_id == 2) return absl::MakeConstSpan(buf2);
    return absl::NotFoundError("unexpected buffer");
  };

  auto make_spec = [&](uint64_t bundle_id, int layer_idx) {
    ::tpu_sync::rpc::StartTransferRequest req;
    req.set_uuid(kUuid);
    auto* entry = (*req.mutable_shard_push_schedules())[0].add_entries();
    entry->set_layer_idx(layer_idx);
    entry->set_dst_shard_idx(0);
    entry->set_src_offset_bytes(0);
    entry->set_dst_offset_bytes(0);
    entry->set_size_bytes(4);
    return WeightTransferSpec{.bundle_id = bundle_id,
                              .request = std::move(req)};
  };
  const std::vector<WeightTransferSpec> specs = {
      make_spec(10, 0),
      make_spec(11, 1),
      make_spec(20, 2),
  };

  struct RecordedPublish {
    uint64_t uuid = 0;
    std::vector<uint64_t> bundle_ids;
    std::string peer_endpoint;
  };
  absl::Mutex mu;
  std::vector<RecordedPublish> ctrl0_publishes;
  std::vector<RecordedPublish> ctrl1_publishes;
  bool fail_ctrl1 = false;

  auto start_controller =
      [&](std::vector<RecordedPublish>* recorded,
          bool* fail_flag) -> absl::StatusOr<TestPeerController> {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<ControlPipe> pipe,
                          CreateGrpcControlPipe());
    pipe->server()
        ->dispatcher()
        .RegisterHandler<::tpu_sync::proto::PublishBundlesRequest>(
            [&mu, recorded, fail_flag](
                const ControlContext& /*ctx*/,
                const ::tpu_sync::proto::PublishBundlesRequest& req)
                -> absl::StatusOr<::tpu_sync::proto::PublishBundlesResponse> {
              absl::MutexLock lock(mu);
              if (fail_flag != nullptr && *fail_flag) {
                return absl::UnavailableError("controller unavailable");
              }
              recorded->push_back(RecordedPublish{
                  .uuid = req.uuid(),
                  .bundle_ids = std::vector<uint64_t>(req.bundle_ids().begin(),
                                                      req.bundle_ids().end()),
                  .peer_endpoint = req.peer_endpoint(),
              });
              return ::tpu_sync::proto::PublishBundlesResponse{};
            });
    ABSL_ASSIGN_OR_RETURN(int port, pipe->server()->Start(0));
    return TestPeerController{
        .pipe = std::move(pipe),
        .address = absl::StrCat("127.0.0.1:", port),
    };
  };

  auto ctrl0 = start_controller(&ctrl0_publishes, /*fail_flag=*/nullptr);
  auto ctrl1 = start_controller(&ctrl1_publishes, &fail_ctrl1);
  ASSERT_THAT(ctrl0, IsOk());
  ASSERT_THAT(ctrl1, IsOk());

  // Validation: null control_pipe, empty publish_peer_endpoint, and missing
  // bundle mapping are all rejected at session creation.
  EXPECT_THAT(
      WeightSendSession::CreatePullSendSession(
          specs, buffer_provider,
          WeightSendSessionOptions{
              .bundle_controllers = {{10, ctrl0->address},
                                     {11, ctrl0->address},
                                     {20, ctrl1->address}},
              .publish_peer_endpoint = "127.0.0.1:9000",
          }),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("control_pipe")));
  EXPECT_THAT(
      WeightSendSession::CreatePullSendSession(
          specs, buffer_provider,
          WeightSendSessionOptions{
              .control_pipe = ctrl0->pipe.get(),
              .bundle_controllers = {{10, ctrl0->address},
                                     {11, ctrl0->address},
                                     {20, ctrl1->address}},
          }),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("publish_peer_endpoint")));
  EXPECT_THAT(
      WeightSendSession::CreatePullSendSession(
          specs, buffer_provider,
          WeightSendSessionOptions{
              .control_pipe = ctrl0->pipe.get(),
              .bundle_controllers = {{10, ctrl0->address},
                                     {11, ctrl0->address}},
              .publish_peer_endpoint = "127.0.0.1:9000",
          }),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("bundle_id=20")));

  // Creation alone must not publish; Start() sends batched PublishBundles RPCs
  // to each bundle's assigned controller.
  auto session = WeightSendSession::CreatePullSendSession(
      specs, buffer_provider,
      WeightSendSessionOptions{
          .control_pipe = ctrl0->pipe.get(),
          .bundle_controllers = {{10, ctrl0->address},
                                 {11, ctrl0->address},
                                 {20, ctrl1->address}},
          .publish_peer_endpoint = "127.0.0.1:9000",
      });
  ASSERT_THAT(session, IsOk());
  {
    absl::MutexLock lock(mu);
    EXPECT_TRUE(ctrl0_publishes.empty());
    EXPECT_TRUE(ctrl1_publishes.empty());
  }

  ASSERT_THAT((*session)->Start(), IsOk());
  {
    absl::MutexLock lock(mu);
    ASSERT_EQ(ctrl0_publishes.size(), 1u);
    EXPECT_EQ(ctrl0_publishes[0].uuid, kUuid);
    EXPECT_THAT(ctrl0_publishes[0].bundle_ids, ElementsAre(10, 11));
    EXPECT_EQ(ctrl0_publishes[0].peer_endpoint, "127.0.0.1:9000");

    ASSERT_EQ(ctrl1_publishes.size(), 1u);
    EXPECT_EQ(ctrl1_publishes[0].uuid, kUuid);
    EXPECT_THAT(ctrl1_publishes[0].bundle_ids, ElementsAre(20));
    EXPECT_EQ(ctrl1_publishes[0].peer_endpoint, "127.0.0.1:9000");
  }
  (*session)->Finish(absl::OkStatus());

  // Publish failure in Start() surfaces the error and settles the session.
  {
    absl::MutexLock lock(mu);
    fail_ctrl1 = true;
  }
  auto failing_session = WeightSendSession::CreatePullSendSession(
      specs, buffer_provider,
      WeightSendSessionOptions{
          .control_pipe = ctrl0->pipe.get(),
          .bundle_controllers = {{10, ctrl0->address},
                                 {11, ctrl0->address},
                                 {20, ctrl1->address}},
          .publish_peer_endpoint = "127.0.0.1:9000",
      });
  ASSERT_THAT(failing_session, IsOk());
  EXPECT_THAT((*failing_session)->Start(),
              StatusIs(absl::StatusCode::kUnavailable));
  EXPECT_THAT((*failing_session)->GetDoneFuture().Await(),
              StatusIs(absl::StatusCode::kUnavailable));

  // Expired publish_deadline fails Start() with DeadlineExceeded even when
  // session deadline is infinite.
  auto expired_publish = WeightSendSession::CreatePullSendSession(
      specs, buffer_provider,
      WeightSendSessionOptions{
          .control_pipe = ctrl0->pipe.get(),
          .bundle_controllers = {{10, ctrl0->address},
                                 {11, ctrl0->address},
                                 {20, ctrl1->address}},
          .publish_peer_endpoint = "127.0.0.1:9000",
          .publish_deadline =
              std::chrono::steady_clock::now() - std::chrono::seconds(1),
      });
  ASSERT_THAT(expired_publish, IsOk());
  EXPECT_THAT((*expired_publish)->Start(),
              StatusIs(absl::StatusCode::kDeadlineExceeded));
  EXPECT_THAT((*expired_publish)->GetDoneFuture().Await(),
              StatusIs(absl::StatusCode::kDeadlineExceeded));

  ctrl1->pipe->server()->Stop();
  ctrl0->pipe->server()->Stop();
}

}  // namespace
}  // namespace tpu_raiden::weight_sync

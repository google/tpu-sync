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
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/thread_annotations.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/optional.h"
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
#include "tpu_sync/weight_sync/lib/grpc_transport_types.h"
#include "tpu_sync/weight_sync/weight_transfer_rpc_traits.h"
#include "tpu_sync/weight_sync/weight_transfer_spec.h"

namespace tpu_raiden::weight_sync {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::Gt;
using ::testing::HasSubstr;
using ::testing::UnorderedElementsAre;

struct TestPeerController {
  std::unique_ptr<ControlPipe> pipe;
  std::string address;
};

absl::StatusOr<TestPeerController> StartPeerController(
    std::vector<std::string> peers) {
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<ControlPipe> pipe,
                        CreateGrpcControlPipe());
  pipe->server()
      ->dispatcher()
      .RegisterHandler<::tpu_sync::proto::GetAvailablePeersRequest>(
          [peers = std::move(peers)](
              const ControlContext& /*ctx*/,
              const ::tpu_sync::proto::GetAvailablePeersRequest& /*req*/)
              -> absl::StatusOr<::tpu_sync::proto::GetAvailablePeersResponse> {
            ::tpu_sync::proto::GetAvailablePeersResponse resp;
            for (const std::string& peer : peers) {
              resp.add_peer_endpoints(peer);
            }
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

using BufferShardKey = std::pair<uint64_t, uint32_t>;
using PullKey = std::tuple<uint64_t, uint64_t, uint32_t, uint64_t>;

std::vector<WeightTransferSpec> MakeSingleBundleSpecs(
    ::tpu_sync::rpc::StartTransferRequest request, uint64_t bundle_id = 0) {
  std::vector<WeightTransferSpec> specs;
  specs.push_back(WeightTransferSpec{.bundle_id = bundle_id,
                                     .request = std::move(request)});
  return specs;
}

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

  void SetPullResponse(uint64_t uuid, uint64_t buffer_id, uint32_t shard_id,
                       uint64_t chunk_batch_id,
                       absl::StatusOr<PullChunksResponse> response) {
    absl::MutexLock lock(mu_);
    pull_responses_[std::make_tuple(uuid, buffer_id, shard_id,
                                    chunk_batch_id)] = std::move(response);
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
      const PullChunksRequest& request) override {
    absl::MutexLock lock(mu_);
    auto it = pull_responses_.find(
        std::make_tuple(request.uuid, request.buffer_id, request.shard_id,
                        request.chunk_batch_id));
    if (it == pull_responses_.end()) {
      return absl::NotFoundError("Pull response not configured");
    }
    return it->second;
  }

 private:
  mutable absl::Mutex mu_;
  absl::flat_hash_map<BufferShardKey, std::vector<uint8_t>> buffers_
      ABSL_GUARDED_BY(mu_);
  absl::flat_hash_map<uint64_t, std::shared_ptr<::tpu_raiden::TransferSession>>
      push_receive_sessions_ ABSL_GUARDED_BY(mu_);
  absl::flat_hash_map<PullKey, absl::StatusOr<PullChunksResponse>>
      pull_responses_ ABSL_GUARDED_BY(mu_);
};

TEST(WeightReceiveSessionTest, PullReceiveSessionPullsWholeModelFromSpec) {
  FakeReceiveTransportDelegate delegate;
  auto src_l0_s0 = std::make_shared<std::vector<uint8_t>>(
      std::vector<uint8_t>{11, 22, 33, 44});
  auto src_l0_s1 = std::make_shared<std::vector<uint8_t>>(
      std::vector<uint8_t>{55, 66, 77, 88});
  auto src_l1_s0 =
      std::make_shared<std::vector<uint8_t>>(std::vector<uint8_t>{99, 100});

  // Layer 0 receives two chunk batches (src_shard 0 and 1) into dst_shard 0;
  // Layer 1 receives one chunk batch (src_shard 0) into dst_shard 1.
  delegate.SetPullResponse(
      2002, /*buffer_id=*/0, /*shard_id=*/0, /*chunk_batch_id=*/0,
      PullChunksResponse{
          .chunks = {ScatterChunkSpec{
              .payload = absl::MakeConstSpan(*src_l0_s0), .byte_offset = 0}},
          .owner = src_l0_s0});
  delegate.SetPullResponse(
      2002, /*buffer_id=*/0, /*shard_id=*/0, /*chunk_batch_id=*/1,
      PullChunksResponse{
          .chunks = {ScatterChunkSpec{
              .payload = absl::MakeConstSpan(*src_l0_s1), .byte_offset = 4}},
          .owner = src_l0_s1});
  delegate.SetPullResponse(
      2002, /*buffer_id=*/1, /*shard_id=*/1, /*chunk_batch_id=*/0,
      PullChunksResponse{
          .chunks = {GatherChunkSpec{
              .payloads = {absl::MakeConstSpan(*src_l1_s0)}, .byte_offset = 2}},
          .owner = src_l1_s0});

  GrpcTransportServer server(&delegate);
  ASSERT_THAT(server.Start(0), IsOkAndHolds(Gt(0)));
  GrpcTransportClient client;

  std::vector<uint8_t> dst_l0_shard0(8, 0);
  std::vector<uint8_t> dst_l1_shard1(4, 0);

  ::tpu_sync::rpc::StartTransferRequest spec;
  spec.set_uuid(2002);
  spec.set_parallelism(2);
  {
    auto* entry = (*spec.mutable_shard_push_schedules())[0].add_entries();
    entry->add_dst_peers(server.address());
    entry->set_layer_idx(0);
    entry->set_dst_shard_idx(0);
  }
  {
    auto* entry = (*spec.mutable_shard_push_schedules())[1].add_entries();
    entry->add_dst_peers(server.address());
    entry->set_layer_idx(0);
    entry->set_dst_shard_idx(0);
  }
  {
    auto* entry = (*spec.mutable_shard_push_schedules())[0].add_entries();
    entry->add_dst_peers(server.address());
    entry->set_layer_idx(1);
    entry->set_dst_shard_idx(1);
  }

  std::vector<WeightTransferSpec> specs =
      MakeSingleBundleSpecs(std::move(spec), /*bundle_id=*/0);
  absl::StatusOr<TestPeerController> controller =
      StartPeerController({server.address()});
  ASSERT_THAT(controller, IsOk());

  absl::Mutex cb_mu;
  std::vector<uint64_t> completed_layers;
  WeightReceiveSessionOptions options;
  options.on_layer_received = [&](uint64_t layer_idx) {
    absl::MutexLock lock(cb_mu);
    completed_layers.push_back(layer_idx);
    return absl::OkStatus();
  };
  options.control_pipe = controller->pipe.get();
  options.controller_address = controller->address;
  options.publish_peer_endpoint = "127.0.0.1:19001";

  auto buffer_provider =
      [&](uint64_t buffer_id,
          uint32_t shard_id) -> absl::StatusOr<absl::Span<uint8_t>> {
    if (buffer_id == 0 && shard_id == 0) {
      return absl::MakeSpan(dst_l0_shard0);
    }
    if (buffer_id == 1 && shard_id == 1) {
      return absl::MakeSpan(dst_l1_shard1);
    }
    return absl::NotFoundError("Unknown buffer");
  };

  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> session_or =
      WeightReceiveSession::CreatePullReceiveSession(
          &client, specs, buffer_provider, std::move(options));
  ASSERT_THAT(session_or, IsOk());
  std::shared_ptr<::tpu_raiden::TransferSession> session =
      *std::move(session_or);

  ASSERT_THAT(session->Start(), IsOk());
  EXPECT_THAT(session->GetDoneFuture().Await(), IsOk());
  EXPECT_TRUE(session->GetDoneFuture().IsReady());

  EXPECT_THAT(dst_l0_shard0, ElementsAre(11, 22, 33, 44, 55, 66, 77, 88));
  EXPECT_THAT(dst_l1_shard1, ElementsAre(0, 0, 99, 100));
  {
    absl::MutexLock lock(cb_mu);
    EXPECT_THAT(completed_layers, UnorderedElementsAre(0, 1));
  }

  server.Stop();
}

TEST(WeightReceiveSessionTest, PullReceiveSessionPropagatesServerError) {
  FakeReceiveTransportDelegate delegate;
  delegate.SetPullResponse(2003, 0, 0, 0,
                           absl::InternalError("upstream failure"));

  GrpcTransportServer server(&delegate);
  ASSERT_THAT(server.Start(0), IsOkAndHolds(Gt(0)));
  GrpcTransportClient client;

  std::vector<uint8_t> dst(4, 0);
  ::tpu_sync::rpc::StartTransferRequest spec;
  spec.set_uuid(2003);
  auto* entry = (*spec.mutable_shard_push_schedules())[0].add_entries();
  entry->add_dst_peers(server.address());
  entry->set_layer_idx(0);
  entry->set_dst_shard_idx(0);

  std::vector<WeightTransferSpec> specs =
      MakeSingleBundleSpecs(std::move(spec));
  absl::StatusOr<TestPeerController> controller =
      StartPeerController({server.address()});
  ASSERT_THAT(controller, IsOk());

  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> session_or =
      WeightReceiveSession::CreatePullReceiveSession(
          &client, specs,
          [&](uint64_t, uint32_t) { return absl::MakeSpan(dst); },
          WeightReceiveSessionOptions{
              .control_pipe = controller->pipe.get(),
              .controller_address = controller->address,
              .publish_peer_endpoint = "127.0.0.1:19002",
          });
  ASSERT_THAT(session_or, IsOk());
  std::shared_ptr<::tpu_raiden::TransferSession> session =
      *std::move(session_or);

  ASSERT_THAT(session->Start(), IsOk());
  EXPECT_THAT(session->GetDoneFuture().Await(),
              StatusIs(absl::StatusCode::kInternal));

  server.Stop();
}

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

  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> session_or =
      WeightReceiveSession::CreatePushReceiveSession(
          MakeSingleBundleSpecs(std::move(spec)), std::move(options));
  ASSERT_THAT(session_or, IsOk());
  std::shared_ptr<::tpu_raiden::TransferSession> session =
      *std::move(session_or);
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

TEST(WeightReceiveSessionTest, PullReceiveSessionUsesFirstPeerForBundle) {
  FakeReceiveTransportDelegate delegate;
  auto src_l0_s0 =
      std::make_shared<std::vector<uint8_t>>(std::vector<uint8_t>{1, 2, 3, 4});
  auto src_l0_s1 =
      std::make_shared<std::vector<uint8_t>>(std::vector<uint8_t>{5, 6, 7, 8});

  delegate.SetPullResponse(
      3001, /*buffer_id=*/0, /*shard_id=*/0, /*chunk_batch_id=*/0,
      PullChunksResponse{
          .chunks = {ScatterChunkSpec{
              .payload = absl::MakeConstSpan(*src_l0_s0), .byte_offset = 0}},
          .owner = src_l0_s0});
  delegate.SetPullResponse(
      3001, /*buffer_id=*/0, /*shard_id=*/0, /*chunk_batch_id=*/1,
      PullChunksResponse{
          .chunks = {ScatterChunkSpec{
              .payload = absl::MakeConstSpan(*src_l0_s1), .byte_offset = 4}},
          .owner = src_l0_s1});

  GrpcTransportServer server(&delegate);
  ASSERT_THAT(server.Start(0), IsOkAndHolds(Gt(0)));
  GrpcTransportClient client;

  // First peer is used; backup peer is never contacted.
  ::tpu_sync::rpc::StartTransferRequest bundle_10;
  bundle_10.set_uuid(3001);
  bundle_10.set_parallelism(4);
  {
    auto* entry = (*bundle_10.mutable_shard_push_schedules())[0].add_entries();
    entry->add_dst_peers(server.address());
    entry->add_dst_peers("127.0.0.1:1");
    entry->set_layer_idx(0);
    entry->set_dst_shard_idx(0);
  }
  {
    auto* entry = (*bundle_10.mutable_shard_push_schedules())[1].add_entries();
    entry->add_dst_peers(server.address());
    entry->set_layer_idx(0);
    entry->set_dst_shard_idx(0);
  }

  std::vector<WeightTransferSpec> specs =
      MakeSingleBundleSpecs(std::move(bundle_10), /*bundle_id=*/10);
  absl::StatusOr<TestPeerController> controller =
      StartPeerController({server.address(), "127.0.0.1:1"});
  ASSERT_THAT(controller, IsOk());

  std::vector<uint8_t> dst_l0(8, 0);
  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> session =
      WeightReceiveSession::CreatePullReceiveSession(
          &client, specs,
          [&](uint64_t, uint32_t) { return absl::MakeSpan(dst_l0); },
          WeightReceiveSessionOptions{
              .control_pipe = controller->pipe.get(),
              .controller_address = controller->address,
              .publish_peer_endpoint = "127.0.0.1:19002",
          });
  ASSERT_THAT(session, IsOk());

  ASSERT_THAT((*session)->Start(), IsOk());
  EXPECT_THAT((*session)->GetDoneFuture().Await(), IsOk());
  EXPECT_THAT(dst_l0, ElementsAre(1, 2, 3, 4, 5, 6, 7, 8));

  server.Stop();
}

TEST(WeightReceiveSessionTest,
     PullReceiveSessionControlPipeDynamicPeerDiscovery) {
  FakeReceiveTransportDelegate delegate;
  auto src =
      std::make_shared<std::vector<uint8_t>>(std::vector<uint8_t>{7, 8, 9, 10});
  delegate.SetPullResponse(
      3100, /*buffer_id=*/0, /*shard_id=*/0, /*chunk_batch_id=*/0,
      PullChunksResponse{
          .chunks = {ScatterChunkSpec{.payload = absl::MakeConstSpan(*src),
                                      .byte_offset = 0}},
          .owner = src});

  GrpcTransportServer data_server(&delegate);
  ASSERT_THAT(data_server.Start(0), IsOkAndHolds(Gt(0)));
  GrpcTransportClient data_client;

  absl::StatusOr<std::unique_ptr<ControlPipe>> control_pipe =
      CreateGrpcControlPipe();
  ASSERT_THAT(control_pipe, IsOk());
  (*control_pipe)
      ->server()
      ->dispatcher()
      .RegisterHandler<::tpu_sync::proto::GetAvailablePeersRequest>(
          [peer_addr = data_server.address()](
              const ControlContext& /*ctx*/,
              const ::tpu_sync::proto::GetAvailablePeersRequest& req)
              -> absl::StatusOr<::tpu_sync::proto::GetAvailablePeersResponse> {
            if (req.uuid() != 3100 || req.bundle_id() != 7) {
              return absl::NotFoundError("bundle not ready");
            }
            ::tpu_sync::proto::GetAvailablePeersResponse resp;
            resp.add_peer_endpoints(peer_addr);
            return resp;
          });
  (*control_pipe)
      ->server()
      ->dispatcher()
      .RegisterHandler<::tpu_sync::proto::PublishBundlesRequest>(
          [](const ControlContext& /*ctx*/,
             const ::tpu_sync::proto::PublishBundlesRequest& /*req*/)
              -> absl::StatusOr<::tpu_sync::proto::PublishBundlesResponse> {
            return ::tpu_sync::proto::PublishBundlesResponse{};
          });
  absl::StatusOr<int> control_port = (*control_pipe)->server()->Start(0);
  ASSERT_THAT(control_port, IsOkAndHolds(Gt(0)));
  const std::string controller_addr = absl::StrCat("127.0.0.1:", *control_port);

  // Spec has no static peers; peer is resolved dynamically via ControlPipe.
  ::tpu_sync::rpc::StartTransferRequest spec;
  spec.set_uuid(3100);
  auto* entry = (*spec.mutable_shard_push_schedules())[0].add_entries();
  entry->set_layer_idx(0);
  entry->set_dst_shard_idx(0);

  std::vector<uint8_t> dst(4, 0);
  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> session =
      WeightReceiveSession::CreatePullReceiveSession(
          &data_client, MakeSingleBundleSpecs(spec, /*bundle_id=*/7),
          [&](uint64_t, uint32_t) { return absl::MakeSpan(dst); },
          WeightReceiveSessionOptions{
              .control_pipe = control_pipe->get(),
              .controller_address = controller_addr,
              .publish_peer_endpoint = "127.0.0.1:19003",
          });
  ASSERT_THAT(session, IsOk());
  ASSERT_THAT((*session)->Start(), IsOk());
  EXPECT_THAT((*session)->GetDoneFuture().Await(), IsOk());
  EXPECT_THAT(dst, ElementsAre(7, 8, 9, 10));

  // Controller error (unknown bundle_id) propagates to session completion.
  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> missing =
      WeightReceiveSession::CreatePullReceiveSession(
          &data_client, MakeSingleBundleSpecs(spec, /*bundle_id=*/99),
          [&](uint64_t, uint32_t) { return absl::MakeSpan(dst); },
          WeightReceiveSessionOptions{
              .control_pipe = control_pipe->get(),
              .controller_address = controller_addr,
              .publish_peer_endpoint = "127.0.0.1:19003",
          });
  ASSERT_THAT(missing, IsOk());
  ASSERT_THAT((*missing)->Start(), IsOk());
  EXPECT_THAT((*missing)->GetDoneFuture().Await(),
              StatusIs(absl::StatusCode::kNotFound));

  (*control_pipe)->server()->Stop();
  data_server.Stop();
}

TEST(WeightReceiveSessionTest,
     PullReceiveSessionControllerErrorsAndValidation) {
  GrpcTransportClient client;
  std::vector<uint8_t> dst(4, 0);
  auto provider = [&](uint64_t, uint32_t) { return absl::MakeSpan(dst); };
  absl::StatusOr<std::unique_ptr<ControlPipe>> control_pipe =
      CreateGrpcControlPipe();
  ASSERT_THAT(control_pipe, IsOk());
  const WeightReceiveSessionOptions valid_control_options{
      .control_pipe = control_pipe->get(),
      .controller_address = "127.0.0.1:9999",
      .publish_peer_endpoint = "127.0.0.1:19004",
  };

  // Missing control_pipe is rejected.
  {
    std::vector<WeightTransferSpec> specs;
    EXPECT_THAT(WeightReceiveSession::CreatePullReceiveSession(
                    &client, specs, provider,
                    WeightReceiveSessionOptions{
                        .controller_address = "127.0.0.1:9999",
                        .publish_peer_endpoint = "127.0.0.1:19004",
                    }),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Empty controller_address is rejected.
  {
    std::vector<WeightTransferSpec> specs;
    EXPECT_THAT(WeightReceiveSession::CreatePullReceiveSession(
                    &client, specs, provider,
                    WeightReceiveSessionOptions{
                        .control_pipe = control_pipe->get(),
                        .publish_peer_endpoint = "127.0.0.1:19004",
                    }),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Empty publish_peer_endpoint is rejected.
  {
    ::tpu_sync::rpc::StartTransferRequest req;
    req.set_uuid(10);
    EXPECT_THAT(WeightReceiveSession::CreatePullReceiveSession(
                    &client, MakeSingleBundleSpecs(std::move(req)), provider,
                    WeightReceiveSessionOptions{
                        .control_pipe = control_pipe->get(),
                        .controller_address = "127.0.0.1:9999",
                    }),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Empty specs vector is rejected.
  {
    std::vector<WeightTransferSpec> specs;
    EXPECT_THAT(WeightReceiveSession::CreatePullReceiveSession(
                    &client, specs, provider, valid_control_options),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Duplicate bundle_id is rejected.
  {
    ::tpu_sync::rpc::StartTransferRequest req;
    req.set_uuid(10);
    std::vector<WeightTransferSpec> specs = {
        WeightTransferSpec{.bundle_id = 5, .request = req},
        WeightTransferSpec{.bundle_id = 5, .request = req},
    };
    EXPECT_THAT(WeightReceiveSession::CreatePullReceiveSession(
                    &client, specs, provider, valid_control_options),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Mismatched uuid across bundles is rejected.
  {
    ::tpu_sync::rpc::StartTransferRequest req0;
    req0.set_uuid(10);
    ::tpu_sync::rpc::StartTransferRequest req1;
    req1.set_uuid(11);
    std::vector<WeightTransferSpec> specs = {
        WeightTransferSpec{.bundle_id = 0, .request = req0},
        WeightTransferSpec{.bundle_id = 1, .request = req1},
    };
    EXPECT_THAT(WeightReceiveSession::CreatePullReceiveSession(
                    &client, specs, provider, valid_control_options),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Overlapping buffer_id across bundles is rejected.
  {
    ::tpu_sync::rpc::StartTransferRequest req0;
    req0.set_uuid(10);
    auto* entry0 = (*req0.mutable_shard_push_schedules())[0].add_entries();
    entry0->set_layer_idx(0);
    entry0->set_dst_shard_idx(0);
    ::tpu_sync::rpc::StartTransferRequest req1;
    req1.set_uuid(10);
    auto* entry1 = (*req1.mutable_shard_push_schedules())[1].add_entries();
    entry1->set_layer_idx(0);
    entry1->set_dst_shard_idx(0);
    std::vector<WeightTransferSpec> specs = {
        WeightTransferSpec{.bundle_id = 0, .request = req0},
        WeightTransferSpec{.bundle_id = 1, .request = req1},
    };
    EXPECT_THAT(WeightReceiveSession::CreatePullReceiveSession(
                    &client, specs, provider, valid_control_options),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Negative uuid is rejected.
  {
    ::tpu_sync::rpc::StartTransferRequest bundle_spec;
    bundle_spec.set_uuid(-1);
    EXPECT_THAT(WeightReceiveSession::CreatePullReceiveSession(
                    &client, MakeSingleBundleSpecs(std::move(bundle_spec)),
                    provider, valid_control_options),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST(WeightReceiveSessionTest,
     PushReceiveSessionRejectsInvalidSpecsAndCrossBundleConflicts) {
  // Empty specs vector is rejected.
  EXPECT_THAT(WeightReceiveSession::CreatePushReceiveSession({}),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Negative uuid is rejected.
  ::tpu_sync::rpc::StartTransferRequest bad_uuid_req;
  bad_uuid_req.set_uuid(-1);
  EXPECT_THAT(WeightReceiveSession::CreatePushReceiveSession(
                  MakeSingleBundleSpecs(std::move(bad_uuid_req))),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Duplicate bundle_id is rejected.
  {
    ::tpu_sync::rpc::StartTransferRequest req;
    req.set_uuid(10);
    std::vector<WeightTransferSpec> specs = {
        WeightTransferSpec{.bundle_id = 3, .request = req},
        WeightTransferSpec{.bundle_id = 3, .request = req},
    };
    EXPECT_THAT(WeightReceiveSession::CreatePushReceiveSession(specs),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Mismatched uuid across bundles is rejected.
  {
    ::tpu_sync::rpc::StartTransferRequest req0;
    req0.set_uuid(10);
    ::tpu_sync::rpc::StartTransferRequest req1;
    req1.set_uuid(11);
    std::vector<WeightTransferSpec> specs = {
        WeightTransferSpec{.bundle_id = 0, .request = req0},
        WeightTransferSpec{.bundle_id = 1, .request = req1},
    };
    EXPECT_THAT(WeightReceiveSession::CreatePushReceiveSession(specs),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Overlapping buffer_id across bundles is rejected.
  {
    ::tpu_sync::rpc::StartTransferRequest req0;
    req0.set_uuid(10);
    (*req0.mutable_expected_layer_chunk_counts())[2] = 1;
    ::tpu_sync::rpc::StartTransferRequest req1;
    req1.set_uuid(10);
    (*req1.mutable_expected_layer_chunk_counts())[2] = 1;
    std::vector<WeightTransferSpec> specs = {
        WeightTransferSpec{.bundle_id = 0, .request = req0},
        WeightTransferSpec{.bundle_id = 1, .request = req1},
    };
    EXPECT_THAT(WeightReceiveSession::CreatePushReceiveSession(specs),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST(WeightReceiveSessionTest, PushReceiveSessionAdmitsOnlyAfterStart) {
  ::tpu_sync::rpc::StartTransferRequest spec;
  spec.set_uuid(7008);
  (*spec.mutable_expected_layer_chunk_counts())[0] = 1;

  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> created =
      WeightReceiveSession::CreatePushReceiveSession(
          MakeSingleBundleSpecs(std::move(spec)));
  ABSL_ASSERT_OK(created);
  std::shared_ptr<::tpu_raiden::TransferSession> session = *std::move(created);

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

  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> created =
      WeightReceiveSession::CreatePushReceiveSession(
          MakeSingleBundleSpecs(std::move(spec)));
  ABSL_ASSERT_OK(created);
  std::shared_ptr<::tpu_raiden::TransferSession> session = *std::move(created);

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

  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> recv_or =
      WeightReceiveSession::CreatePushReceiveSession(
          MakeSingleBundleSpecs(std::move(spec)));
  ASSERT_THAT(recv_or, IsOk());
  std::shared_ptr<::tpu_raiden::TransferSession> session = *std::move(recv_or);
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
  GrpcTransportClient client;
  ::tpu_sync::rpc::StartTransferRequest spec;
  spec.set_uuid(1);
  std::vector<WeightTransferSpec> pull_specs = MakeSingleBundleSpecs(spec);
  absl::StatusOr<std::unique_ptr<ControlPipe>> control_pipe =
      CreateGrpcControlPipe();
  ASSERT_THAT(control_pipe, IsOk());

  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> pull_recv_or =
      WeightReceiveSession::CreatePullReceiveSession(
          &client, pull_specs,
          [](uint64_t, uint32_t) -> absl::StatusOr<absl::Span<uint8_t>> {
            return absl::NotFoundError("unused");
          },
          WeightReceiveSessionOptions{
              .control_pipe = control_pipe->get(),
              .controller_address = "127.0.0.1:9999",
              .publish_peer_endpoint = "127.0.0.1:19005",
          });
  ASSERT_THAT(pull_recv_or, IsOk());
  ASSERT_THAT((*pull_recv_or)->Start(), IsOk());
  EXPECT_TRUE((*pull_recv_or)->GetDoneFuture().IsReady());
  EXPECT_THAT((*pull_recv_or)->GetDoneFuture().Await(), IsOk());

  spec.set_uuid(2);
  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> push_recv_or =
      WeightReceiveSession::CreatePushReceiveSession(
          MakeSingleBundleSpecs(std::move(spec)));
  ASSERT_THAT(push_recv_or, IsOk());
  EXPECT_FALSE((*push_recv_or)->TryBeginOp());
  ASSERT_THAT((*push_recv_or)->Start(), IsOk());
  EXPECT_FALSE((*push_recv_or)->TryBeginOp());
  EXPECT_TRUE((*push_recv_or)->GetDoneFuture().IsReady());
  EXPECT_THAT((*push_recv_or)->GetDoneFuture().Await(), IsOk());
}

TEST(WeightReceiveSessionTest, TransferSessionInterfaceContracts) {
  auto past = std::chrono::steady_clock::now() - std::chrono::seconds(1);
  ::tpu_sync::rpc::StartTransferRequest spec;
  spec.set_uuid(11);
  (*spec.mutable_expected_layer_chunk_counts())[0] = 1;

  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> recv_or =
      WeightReceiveSession::CreatePushReceiveSession(
          MakeSingleBundleSpecs(std::move(spec)),
          WeightReceiveSessionOptions{.deadline = past});
  ASSERT_THAT(recv_or, IsOk());
  ::tpu_raiden::TransferSession* recv_iface = recv_or->get();
  EXPECT_EQ(recv_iface->plan(), absl::nullopt);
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

  EXPECT_THAT(WeightReceiveSession::CreatePushReceiveSession(
                  MakeSingleBundleSpecs(std::move(spec))),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(WeightReceiveSessionTest,
     GetDoneFutureSupportsOnReadyAndWaitsForInFlightDrain) {
  ::tpu_sync::rpc::StartTransferRequest spec;
  spec.set_uuid(13);
  (*spec.mutable_expected_layer_chunk_counts())[0] = 1;

  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> recv_or =
      WeightReceiveSession::CreatePushReceiveSession(
          MakeSingleBundleSpecs(std::move(spec)));
  ASSERT_THAT(recv_or, IsOk());
  std::shared_ptr<::tpu_raiden::TransferSession> session = *std::move(recv_or);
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
     PullReceiveSessionHandlesMultipleBundlesWithIndependentPeers) {
  FakeReceiveTransportDelegate delegate_a;
  FakeReceiveTransportDelegate delegate_b;
  auto src_l0_s0 =
      std::make_shared<std::vector<uint8_t>>(std::vector<uint8_t>{1, 2, 3, 4});
  auto src_l0_s1 =
      std::make_shared<std::vector<uint8_t>>(std::vector<uint8_t>{5, 6, 7, 8});
  auto src_l1_s0 =
      std::make_shared<std::vector<uint8_t>>(std::vector<uint8_t>{9, 10});
  auto src_l2_s0 =
      std::make_shared<std::vector<uint8_t>>(std::vector<uint8_t>{11, 12, 13});

  // Bundle 10 (buffers 0 and 1) is served only by server_a.
  delegate_a.SetPullResponse(
      4500, /*buffer_id=*/0, /*shard_id=*/0, /*chunk_batch_id=*/0,
      PullChunksResponse{
          .chunks = {ScatterChunkSpec{
              .payload = absl::MakeConstSpan(*src_l0_s0), .byte_offset = 0}},
          .owner = src_l0_s0});
  delegate_a.SetPullResponse(
      4500, /*buffer_id=*/0, /*shard_id=*/0, /*chunk_batch_id=*/1,
      PullChunksResponse{
          .chunks = {ScatterChunkSpec{
              .payload = absl::MakeConstSpan(*src_l0_s1), .byte_offset = 4}},
          .owner = src_l0_s1});
  delegate_a.SetPullResponse(
      4500, /*buffer_id=*/1, /*shard_id=*/0, /*chunk_batch_id=*/0,
      PullChunksResponse{
          .chunks = {ScatterChunkSpec{
              .payload = absl::MakeConstSpan(*src_l1_s0), .byte_offset = 0}},
          .owner = src_l1_s0});

  // Bundle 20 (buffer 2) is served only by server_b.
  delegate_b.SetPullResponse(
      4500, /*buffer_id=*/2, /*shard_id=*/0, /*chunk_batch_id=*/0,
      PullChunksResponse{
          .chunks = {ScatterChunkSpec{
              .payload = absl::MakeConstSpan(*src_l2_s0), .byte_offset = 0}},
          .owner = src_l2_s0});

  GrpcTransportServer server_a(&delegate_a);
  GrpcTransportServer server_b(&delegate_b);
  ASSERT_THAT(server_a.Start(0), IsOkAndHolds(Gt(0)));
  ASSERT_THAT(server_b.Start(0), IsOkAndHolds(Gt(0)));
  GrpcTransportClient data_client;

  absl::StatusOr<std::unique_ptr<ControlPipe>> control_pipe =
      CreateGrpcControlPipe();
  ASSERT_THAT(control_pipe, IsOk());
  (*control_pipe)
      ->server()
      ->dispatcher()
      .RegisterHandler<::tpu_sync::proto::GetAvailablePeersRequest>(
          [addr_a = server_a.address(), addr_b = server_b.address()](
              const ControlContext& /*ctx*/,
              const ::tpu_sync::proto::GetAvailablePeersRequest& req)
              -> absl::StatusOr<::tpu_sync::proto::GetAvailablePeersResponse> {
            ::tpu_sync::proto::GetAvailablePeersResponse resp;
            if (req.uuid() == 4500 && req.bundle_id() == 10) {
              resp.add_peer_endpoints(addr_a);
              return resp;
            }
            if (req.uuid() == 4500 && req.bundle_id() == 20) {
              resp.add_peer_endpoints(addr_b);
              return resp;
            }
            return absl::NotFoundError("unknown bundle");
          });
  (*control_pipe)
      ->server()
      ->dispatcher()
      .RegisterHandler<::tpu_sync::proto::PublishBundlesRequest>(
          [](const ControlContext& /*ctx*/,
             const ::tpu_sync::proto::PublishBundlesRequest& /*req*/)
              -> absl::StatusOr<::tpu_sync::proto::PublishBundlesResponse> {
            return ::tpu_sync::proto::PublishBundlesResponse{};
          });
  absl::StatusOr<int> control_port = (*control_pipe)->server()->Start(0);
  ASSERT_THAT(control_port, IsOkAndHolds(Gt(0)));
  const std::string controller_addr = absl::StrCat("127.0.0.1:", *control_port);

  ::tpu_sync::rpc::StartTransferRequest spec_b10;
  spec_b10.set_uuid(4500);
  spec_b10.set_parallelism(2);
  {
    auto* entry = (*spec_b10.mutable_shard_push_schedules())[0].add_entries();
    entry->set_layer_idx(0);
    entry->set_dst_shard_idx(0);
  }
  {
    auto* entry = (*spec_b10.mutable_shard_push_schedules())[1].add_entries();
    entry->set_layer_idx(0);
    entry->set_dst_shard_idx(0);
  }
  {
    auto* entry = (*spec_b10.mutable_shard_push_schedules())[0].add_entries();
    entry->set_layer_idx(1);
    entry->set_dst_shard_idx(0);
  }

  ::tpu_sync::rpc::StartTransferRequest spec_b20;
  spec_b20.set_uuid(4500);
  spec_b20.set_parallelism(3);
  {
    auto* entry = (*spec_b20.mutable_shard_push_schedules())[0].add_entries();
    entry->set_layer_idx(2);
    entry->set_dst_shard_idx(0);
  }

  ::tpu_sync::rpc::StartTransferRequest spec_b30;
  spec_b30.set_uuid(4500);

  std::vector<WeightTransferSpec> specs = {
      WeightTransferSpec{.bundle_id = 10, .request = std::move(spec_b10)},
      WeightTransferSpec{.bundle_id = 20, .request = std::move(spec_b20)},
      WeightTransferSpec{.bundle_id = 30, .request = std::move(spec_b30)},
  };

  absl::Mutex mu;
  std::vector<uint64_t> received_buffers;

  std::vector<uint8_t> dst_b0(8, 0);
  std::vector<uint8_t> dst_b1(2, 0);
  std::vector<uint8_t> dst_b2(3, 0);
  WeightReceiveSessionOptions options;
  options.on_layer_received = [&](uint64_t buffer_id) {
    absl::MutexLock lock(mu);
    received_buffers.push_back(buffer_id);
    return absl::OkStatus();
  };
  options.control_pipe = control_pipe->get();
  options.controller_address = controller_addr;
  options.publish_peer_endpoint = "127.0.0.1:19006";

  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> session =
      WeightReceiveSession::CreatePullReceiveSession(
          &data_client, specs,
          [&](uint64_t buffer_id,
              uint32_t) -> absl::StatusOr<absl::Span<uint8_t>> {
            if (buffer_id == 0) return absl::MakeSpan(dst_b0);
            if (buffer_id == 1) return absl::MakeSpan(dst_b1);
            if (buffer_id == 2) return absl::MakeSpan(dst_b2);
            return absl::NotFoundError("unknown buffer");
          },
          std::move(options));
  ASSERT_THAT(session, IsOk());

  ASSERT_THAT((*session)->Start(), IsOk());
  EXPECT_THAT((*session)->GetDoneFuture().Await(), IsOk());

  EXPECT_THAT(dst_b0, ElementsAre(1, 2, 3, 4, 5, 6, 7, 8));
  EXPECT_THAT(dst_b1, ElementsAre(9, 10));
  EXPECT_THAT(dst_b2, ElementsAre(11, 12, 13));
  {
    absl::MutexLock lock(mu);
    EXPECT_THAT(received_buffers, UnorderedElementsAre(0, 1, 2));
  }

  (*control_pipe)->server()->Stop();
  server_a.Stop();
  server_b.Stop();
}

TEST(WeightReceiveSessionTest,
     PushReceiveSessionHandlesInterleavedMultipleBundles) {
  FakeReceiveTransportDelegate delegate;
  delegate.AddHostBuffer(/*buffer_id=*/0, /*shard_id=*/0, /*size_bytes=*/8, 0);
  delegate.AddHostBuffer(/*buffer_id=*/1, /*shard_id=*/0, /*size_bytes=*/2, 0);
  delegate.AddHostBuffer(/*buffer_id=*/2, /*shard_id=*/0, /*size_bytes=*/3, 0);

  // Bundle 10 has buffer 0 (2 chunks); Bundle 20 has buffers 1 and 2 (1 chunk
  // each); Bundle 30 is empty (0 chunks) and does not block completion.
  ::tpu_sync::rpc::StartTransferRequest spec_b10;
  spec_b10.set_uuid(4600);
  (*spec_b10.mutable_expected_layer_chunk_counts())[0] = 2;

  ::tpu_sync::rpc::StartTransferRequest spec_b20;
  spec_b20.set_uuid(4600);
  (*spec_b20.mutable_expected_layer_chunk_counts())[1] = 1;
  (*spec_b20.mutable_expected_layer_chunk_counts())[2] = 1;

  ::tpu_sync::rpc::StartTransferRequest spec_b30;
  spec_b30.set_uuid(4600);

  std::vector<WeightTransferSpec> specs = {
      WeightTransferSpec{.bundle_id = 10, .request = std::move(spec_b10)},
      WeightTransferSpec{.bundle_id = 20, .request = std::move(spec_b20)},
      WeightTransferSpec{.bundle_id = 30, .request = std::move(spec_b30)},
  };

  absl::Mutex mu;
  std::vector<uint64_t> completed_buffers;
  WeightReceiveSessionOptions options;
  options.on_layer_received = [&](uint64_t buffer_id) {
    absl::MutexLock lock(mu);
    completed_buffers.push_back(buffer_id);
    return absl::OkStatus();
  };

  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> session =
      WeightReceiveSession::CreatePushReceiveSession(specs, std::move(options));
  ASSERT_THAT(session, IsOk());
  delegate.RegisterPushReceiveSession(/*uuid=*/4600, *session);

  GrpcTransportServer data_server(&delegate);
  ASSERT_THAT(data_server.Start(0), IsOkAndHolds(Gt(0)));
  GrpcTransportClient data_client;

  ASSERT_THAT((*session)->Start(), IsOk());
  EXPECT_FALSE((*session)->GetDoneFuture().IsReady());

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
  EXPECT_FALSE((*session)->GetDoneFuture().IsReady());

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
  EXPECT_FALSE((*session)->GetDoneFuture().IsReady());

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

  EXPECT_THAT((*session)->GetDoneFuture().Await(), IsOk());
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
  auto make_two_bundle_specs = [](int64_t uuid) {
    ::tpu_sync::rpc::StartTransferRequest spec_b10;
    spec_b10.set_uuid(uuid);
    (*spec_b10.mutable_expected_layer_chunk_counts())[0] = 1;
    ::tpu_sync::rpc::StartTransferRequest spec_b20;
    spec_b20.set_uuid(uuid);
    (*spec_b20.mutable_expected_layer_chunk_counts())[1] = 1;
    return std::vector<WeightTransferSpec>{
        WeightTransferSpec{.bundle_id = 10, .request = std::move(spec_b10)},
        WeightTransferSpec{.bundle_id = 20, .request = std::move(spec_b20)},
    };
  };

  // 1. Completing bundle 10 then cancelling waits for in-flight drain before
  // resolving GetDoneFuture().
  {
    absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> session =
        WeightReceiveSession::CreatePushReceiveSession(
            make_two_bundle_specs(4701));
    ASSERT_THAT(session, IsOk());
    ASSERT_THAT((*session)->Start(), IsOk());

    ASSERT_THAT((*session)->OnDataReceived(0, {}, {}), IsOk());
    EXPECT_FALSE((*session)->GetDoneFuture().IsReady());

    ASSERT_TRUE((*session)->TryBeginOp());
    (*session)->Finish(absl::CancelledError("aborted"));
    EXPECT_FALSE((*session)->GetDoneFuture().IsReady());

    (*session)->EndOp();
    EXPECT_TRUE((*session)->GetDoneFuture().IsReady());
    EXPECT_THAT((*session)->GetDoneFuture().Await(),
                StatusIs(absl::StatusCode::kCancelled));
  }

  // 2. on_layer_received error on bundle 10 fails the multi-bundle session.
  {
    absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> session =
        WeightReceiveSession::CreatePushReceiveSession(
            make_two_bundle_specs(4703),
            WeightReceiveSessionOptions{.on_layer_received = [](uint64_t) {
              return absl::InternalError("h2d failed");
            }});
    ASSERT_THAT(session, IsOk());
    ASSERT_THAT((*session)->Start(), IsOk());
    EXPECT_THAT((*session)->OnDataReceived(0, {}, {}),
                StatusIs(absl::StatusCode::kInternal));
    EXPECT_THAT((*session)->GetDoneFuture().Await(),
                StatusIs(absl::StatusCode::kInternal));
  }

  // 3. Early Finish(OkStatus()) before all bundles complete commits OkStatus
  // to both GetDoneFuture() and GetStatus(), ignoring the re-entrant bundle
  // abort notification from JoinFutures.
  {
    absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> session =
        WeightReceiveSession::CreatePushReceiveSession(
            make_two_bundle_specs(4704));
    ASSERT_THAT(session, IsOk());
    ASSERT_THAT((*session)->Start(), IsOk());

    (*session)->Finish(absl::OkStatus());
    EXPECT_TRUE((*session)->GetDoneFuture().IsReady());
    EXPECT_THAT((*session)->GetDoneFuture().Await(), IsOk());
    EXPECT_THAT((*session)->GetStatus(), IsOk());

    // Subsequent Finish calls after terminal settlement do not mutate status_.
    (*session)->Finish(absl::CancelledError("late cancel"));
    EXPECT_THAT((*session)->GetStatus(), IsOk());
  }
}

TEST(WeightReceiveSessionTest,
     PullReceiveSessionPublishesBundlesIndependentlyAsTheyComplete) {
  FakeReceiveTransportDelegate delegate;
  auto src_b0 =
      std::make_shared<std::vector<uint8_t>>(std::vector<uint8_t>{1, 2, 3, 4});
  auto src_b1 =
      std::make_shared<std::vector<uint8_t>>(std::vector<uint8_t>{5, 6});
  auto src_b2 =
      std::make_shared<std::vector<uint8_t>>(std::vector<uint8_t>{7, 8, 9});
  delegate.SetPullResponse(
      4800, /*buffer_id=*/0, /*shard_id=*/0, /*chunk_batch_id=*/0,
      PullChunksResponse{
          .chunks = {ScatterChunkSpec{.payload = absl::MakeConstSpan(*src_b0),
                                      .byte_offset = 0}},
          .owner = src_b0});
  delegate.SetPullResponse(
      4800, /*buffer_id=*/1, /*shard_id=*/0, /*chunk_batch_id=*/0,
      PullChunksResponse{
          .chunks = {ScatterChunkSpec{.payload = absl::MakeConstSpan(*src_b1),
                                      .byte_offset = 0}},
          .owner = src_b1});
  delegate.SetPullResponse(
      4800, /*buffer_id=*/2, /*shard_id=*/0, /*chunk_batch_id=*/0,
      PullChunksResponse{
          .chunks = {ScatterChunkSpec{.payload = absl::MakeConstSpan(*src_b2),
                                      .byte_offset = 0}},
          .owner = src_b2});

  GrpcTransportServer data_server(&delegate);
  ASSERT_THAT(data_server.Start(0), IsOkAndHolds(Gt(0)));
  GrpcTransportClient data_client;

  auto [bundle10_published_promise, bundle10_published_future] =
      tsl::MakePromise<>();
  absl::Mutex pub_mu;
  std::vector<::tpu_sync::proto::PublishBundlesRequest> published_requests;

  absl::StatusOr<std::unique_ptr<ControlPipe>> control_pipe =
      CreateGrpcControlPipe();
  ASSERT_THAT(control_pipe, IsOk());
  (*control_pipe)
      ->server()
      ->dispatcher()
      .RegisterHandler<::tpu_sync::proto::GetAvailablePeersRequest>(
          [peer_addr = data_server.address(), gate = bundle10_published_future](
              const ControlContext& /*ctx*/,
              const ::tpu_sync::proto::GetAvailablePeersRequest& req)
              -> absl::StatusOr<::tpu_sync::proto::GetAvailablePeersResponse> {
            // Gate bundle 20 on bundle 10's publish to prove bundle 10 is
            // published immediately upon completion before bundle 20 finishes.
            if (req.bundle_id() == 20) {
              ABSL_RETURN_IF_ERROR(gate.Await());
            }
            ::tpu_sync::proto::GetAvailablePeersResponse resp;
            resp.add_peer_endpoints(peer_addr);
            return resp;
          });
  (*control_pipe)
      ->server()
      ->dispatcher()
      .RegisterHandler<::tpu_sync::proto::PublishBundlesRequest>(
          [&pub_mu, &published_requests,
           b10_promise = std::make_shared<tsl::Promise<>>(
               std::move(bundle10_published_promise))](
              const ControlContext& /*ctx*/,
              const ::tpu_sync::proto::PublishBundlesRequest& req)
              -> absl::StatusOr<::tpu_sync::proto::PublishBundlesResponse> {
            {
              absl::MutexLock lock(pub_mu);
              published_requests.push_back(req);
            }
            if (req.bundle_ids_size() == 1 && req.bundle_ids(0) == 10 &&
                *b10_promise) {
              b10_promise->Set(absl::OkStatus());
            }
            return ::tpu_sync::proto::PublishBundlesResponse{};
          });
  absl::StatusOr<int> control_port = (*control_pipe)->server()->Start(0);
  ASSERT_THAT(control_port, IsOkAndHolds(Gt(0)));
  const std::string controller_addr = absl::StrCat("127.0.0.1:", *control_port);

  ::tpu_sync::rpc::StartTransferRequest spec_b10;
  spec_b10.set_uuid(4800);
  spec_b10.set_parallelism(2);
  {
    auto* entry = (*spec_b10.mutable_shard_push_schedules())[0].add_entries();
    entry->set_layer_idx(0);
    entry->set_dst_shard_idx(0);
  }
  {
    auto* entry = (*spec_b10.mutable_shard_push_schedules())[0].add_entries();
    entry->set_layer_idx(1);
    entry->set_dst_shard_idx(0);
  }

  ::tpu_sync::rpc::StartTransferRequest spec_b20;
  spec_b20.set_uuid(4800);
  {
    auto* entry = (*spec_b20.mutable_shard_push_schedules())[0].add_entries();
    entry->set_layer_idx(2);
    entry->set_dst_shard_idx(0);
  }

  ::tpu_sync::rpc::StartTransferRequest spec_b30;
  spec_b30.set_uuid(4800);

  std::vector<WeightTransferSpec> specs = {
      WeightTransferSpec{.bundle_id = 10, .request = std::move(spec_b10)},
      WeightTransferSpec{.bundle_id = 20, .request = std::move(spec_b20)},
      WeightTransferSpec{.bundle_id = 30, .request = std::move(spec_b30)},
  };

  std::vector<uint8_t> dst_b0(4, 0);
  std::vector<uint8_t> dst_b1(2, 0);
  std::vector<uint8_t> dst_b2(3, 0);
  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> session =
      WeightReceiveSession::CreatePullReceiveSession(
          &data_client, specs,
          [&](uint64_t buffer_id,
              uint32_t) -> absl::StatusOr<absl::Span<uint8_t>> {
            if (buffer_id == 0) return absl::MakeSpan(dst_b0);
            if (buffer_id == 1) return absl::MakeSpan(dst_b1);
            if (buffer_id == 2) return absl::MakeSpan(dst_b2);
            return absl::NotFoundError("unknown buffer");
          },
          WeightReceiveSessionOptions{
              .control_pipe = control_pipe->get(),
              .controller_address = controller_addr,
              .publish_peer_endpoint = "127.0.0.1:19100",
          });
  ASSERT_THAT(session, IsOk());
  ASSERT_THAT((*session)->Start(), IsOk());
  EXPECT_THAT((*session)->GetDoneFuture().Await(), IsOk());

  {
    absl::MutexLock lock(pub_mu);
    ASSERT_EQ(published_requests.size(), 2);
    EXPECT_EQ(published_requests[0].uuid(), 4800);
    EXPECT_THAT(published_requests[0].bundle_ids(), ElementsAre(10));
    EXPECT_EQ(published_requests[0].peer_endpoint(), "127.0.0.1:19100");
    EXPECT_EQ(published_requests[1].uuid(), 4800);
    EXPECT_THAT(published_requests[1].bundle_ids(), ElementsAre(20));
    EXPECT_EQ(published_requests[1].peer_endpoint(), "127.0.0.1:19100");
  }

  (*control_pipe)->server()->Stop();
  data_server.Stop();
}

TEST(WeightReceiveSessionTest,
     PullReceiveSessionPublishFailureIsBestEffortAndAbortedBundleNotPublished) {
  FakeReceiveTransportDelegate delegate;
  auto src =
      std::make_shared<std::vector<uint8_t>>(std::vector<uint8_t>{10, 20, 30});
  delegate.SetPullResponse(
      4801, /*buffer_id=*/0, /*shard_id=*/0, /*chunk_batch_id=*/0,
      PullChunksResponse{
          .chunks = {ScatterChunkSpec{.payload = absl::MakeConstSpan(*src),
                                      .byte_offset = 0}},
          .owner = src});
  delegate.SetPullResponse(
      4802, /*buffer_id=*/0, /*shard_id=*/0, /*chunk_batch_id=*/0,
      PullChunksResponse{
          .chunks = {ScatterChunkSpec{.payload = absl::MakeConstSpan(*src),
                                      .byte_offset = 0}},
          .owner = src});

  GrpcTransportServer data_server(&delegate);
  ASSERT_THAT(data_server.Start(0), IsOkAndHolds(Gt(0)));
  GrpcTransportClient data_client;

  absl::Mutex pub_mu;
  int publish_calls = 0;

  absl::StatusOr<std::unique_ptr<ControlPipe>> control_pipe =
      CreateGrpcControlPipe();
  ASSERT_THAT(control_pipe, IsOk());
  (*control_pipe)
      ->server()
      ->dispatcher()
      .RegisterHandler<::tpu_sync::proto::GetAvailablePeersRequest>(
          [peer_addr = data_server.address()](
              const ControlContext& /*ctx*/,
              const ::tpu_sync::proto::GetAvailablePeersRequest& /*req*/)
              -> absl::StatusOr<::tpu_sync::proto::GetAvailablePeersResponse> {
            ::tpu_sync::proto::GetAvailablePeersResponse resp;
            resp.add_peer_endpoints(peer_addr);
            return resp;
          });
  (*control_pipe)
      ->server()
      ->dispatcher()
      .RegisterHandler<::tpu_sync::proto::PublishBundlesRequest>(
          [&pub_mu, &publish_calls](
              const ControlContext& /*ctx*/,
              const ::tpu_sync::proto::PublishBundlesRequest& /*req*/)
              -> absl::StatusOr<::tpu_sync::proto::PublishBundlesResponse> {
            absl::MutexLock lock(pub_mu);
            ++publish_calls;
            return absl::UnavailableError("controller temporarily down");
          });
  absl::StatusOr<int> control_port = (*control_pipe)->server()->Start(0);
  ASSERT_THAT(control_port, IsOkAndHolds(Gt(0)));
  const std::string controller_addr = absl::StrCat("127.0.0.1:", *control_port);

  // 1. Publish RPC failure is best-effort: session still succeeds.
  {
    ::tpu_sync::rpc::StartTransferRequest spec;
    spec.set_uuid(4801);
    auto* entry = (*spec.mutable_shard_push_schedules())[0].add_entries();
    entry->set_layer_idx(0);
    entry->set_dst_shard_idx(0);

    std::vector<uint8_t> dst(3, 0);
    absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> session =
        WeightReceiveSession::CreatePullReceiveSession(
            &data_client,
            MakeSingleBundleSpecs(std::move(spec), /*bundle_id=*/5),
            [&](uint64_t, uint32_t) { return absl::MakeSpan(dst); },
            WeightReceiveSessionOptions{
                .control_pipe = control_pipe->get(),
                .controller_address = controller_addr,
                .publish_peer_endpoint = "127.0.0.1:19101",
            });
    ASSERT_THAT(session, IsOk());
    ASSERT_THAT((*session)->Start(), IsOk());
    EXPECT_THAT((*session)->GetDoneFuture().Await(), IsOk());
    EXPECT_THAT((*session)->GetStatus(), IsOk());
    EXPECT_THAT(dst, ElementsAre(10, 20, 30));
    absl::MutexLock lock(pub_mu);
    EXPECT_EQ(publish_calls, 1);
  }

  // 2. When on_layer_received fails, the bundle does not complete and is not
  // published.
  {
    ::tpu_sync::rpc::StartTransferRequest spec;
    spec.set_uuid(4802);
    auto* entry = (*spec.mutable_shard_push_schedules())[0].add_entries();
    entry->set_layer_idx(0);
    entry->set_dst_shard_idx(0);

    std::vector<uint8_t> dst(3, 0);
    absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> session =
        WeightReceiveSession::CreatePullReceiveSession(
            &data_client,
            MakeSingleBundleSpecs(std::move(spec), /*bundle_id=*/6),
            [&](uint64_t, uint32_t) { return absl::MakeSpan(dst); },
            WeightReceiveSessionOptions{
                .on_layer_received = [](uint64_t) {
                  return absl::InternalError("h2d failed");
                },
                .control_pipe = control_pipe->get(),
                .controller_address = controller_addr,
                .publish_peer_endpoint = "127.0.0.1:19102",
            });
    ASSERT_THAT(session, IsOk());
    ASSERT_THAT((*session)->Start(), IsOk());
    EXPECT_THAT((*session)->GetDoneFuture().Await(),
                StatusIs(absl::StatusCode::kInternal));
    absl::MutexLock lock(pub_mu);
    EXPECT_EQ(publish_calls, 1);
  }

  (*control_pipe)->server()->Stop();
  data_server.Stop();
}

}  // namespace
}  // namespace tpu_raiden::weight_sync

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

#include <atomic>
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
  options.bundle_controllers = {{0, controller->address}};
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
              .bundle_controllers = {{0, controller->address}},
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
              .bundle_controllers = {{10, controller->address}},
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
  std::atomic<int> missing_queries{0};
  (*control_pipe)
      ->server()
      ->dispatcher()
      .RegisterHandler<::tpu_sync::proto::GetAvailablePeersRequest>(
          [peer_addr = data_server.address(), &missing_queries](
              const ControlContext& /*ctx*/,
              const ::tpu_sync::proto::GetAvailablePeersRequest& req)
              -> absl::StatusOr<::tpu_sync::proto::GetAvailablePeersResponse> {
            if (req.bundle_id() == 98) {
              return absl::PermissionDeniedError("forbidden bundle");
            }
            if (req.uuid() != 3100 || req.bundle_id() != 7) {
              if (req.bundle_id() == 99) {
                missing_queries.fetch_add(1);
              }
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
              .bundle_controllers = {{7, controller_addr}},
              .publish_peer_endpoint = "127.0.0.1:19003",
          });
  ASSERT_THAT(session, IsOk());
  ASSERT_THAT((*session)->Start(), IsOk());
  EXPECT_THAT((*session)->GetDoneFuture().Await(), IsOk());
  EXPECT_THAT(dst, ElementsAre(7, 8, 9, 10));

  // Non-retryable controller error propagates immediately.
  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> forbidden =
      WeightReceiveSession::CreatePullReceiveSession(
          &data_client, MakeSingleBundleSpecs(spec, /*bundle_id=*/98),
          [&](uint64_t, uint32_t) { return absl::MakeSpan(dst); },
          WeightReceiveSessionOptions{
              .control_pipe = control_pipe->get(),
              .bundle_controllers = {{98, controller_addr}},
              .publish_peer_endpoint = "127.0.0.1:19003",
          });
  ASSERT_THAT(forbidden, IsOk());
  ASSERT_THAT((*forbidden)->Start(), IsOk());
  EXPECT_THAT((*forbidden)->GetDoneFuture().Await(),
              StatusIs(absl::StatusCode::kPermissionDenied));

  // Persistent NotFound retries until deadline expires.
  absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> missing =
      WeightReceiveSession::CreatePullReceiveSession(
          &data_client, MakeSingleBundleSpecs(spec, /*bundle_id=*/99),
          [&](uint64_t, uint32_t) { return absl::MakeSpan(dst); },
          WeightReceiveSessionOptions{
              .deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(500),
              .control_pipe = control_pipe->get(),
              .bundle_controllers = {{99, controller_addr}},
              .publish_peer_endpoint = "127.0.0.1:19003",
          });
  ASSERT_THAT(missing, IsOk());
  ASSERT_THAT((*missing)->Start(), IsOk());
  EXPECT_THAT((*missing)->GetDoneFuture().Await(),
              StatusIs(absl::StatusCode::kDeadlineExceeded,
                       HasSubstr("bundle not ready")));
  EXPECT_GE(missing_queries.load(), 1);

  (*control_pipe)->server()->Stop();
  data_server.Stop();
}

TEST(WeightReceiveSessionTest,
     PullReceiveSessionRetriesGetAvailablePeersUntilPublishedAndStopsOnCancel) {
  FakeReceiveTransportDelegate delegate;
  auto src =
      std::make_shared<std::vector<uint8_t>>(std::vector<uint8_t>{11, 12, 13, 14});
  delegate.SetPullResponse(
      3150, /*buffer_id=*/0, /*shard_id=*/0, /*chunk_batch_id=*/0,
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

  std::atomic<int> query_count{0};
  absl::Mutex cancel_mu;
  bool cancel_queried = false;
  (*control_pipe)
      ->server()
      ->dispatcher()
      .RegisterHandler<::tpu_sync::proto::GetAvailablePeersRequest>(
          [peer_addr = data_server.address(), &query_count, &cancel_mu,
           &cancel_queried](
              const ControlContext& /*ctx*/,
              const ::tpu_sync::proto::GetAvailablePeersRequest& req)
              -> absl::StatusOr<::tpu_sync::proto::GetAvailablePeersResponse> {
            if (req.bundle_id() == 88) {
              {
                absl::MutexLock lock(cancel_mu);
                cancel_queried = true;
              }
              return absl::NotFoundError("never published");
            }
            const int attempt = query_count.fetch_add(1) + 1;
            if (attempt == 1) {
              return absl::NotFoundError("seed not published yet");
            }
            if (attempt == 2) {
              return ::tpu_sync::proto::GetAvailablePeersResponse{};
            }
            if (attempt == 3) {
              return absl::UnavailableError("controller temporarily busy");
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

  ::tpu_sync::rpc::StartTransferRequest spec;
  spec.set_uuid(3150);
  auto* entry = (*spec.mutable_shard_push_schedules())[0].add_entries();
  entry->set_layer_idx(0);
  entry->set_dst_shard_idx(0);

  // Retries through NotFound, empty response, and Unavailable until a peer is
  // published.
  std::vector<uint8_t> dst(4, 0);
  auto session = WeightReceiveSession::CreatePullReceiveSession(
      &data_client, MakeSingleBundleSpecs(spec, /*bundle_id=*/7),
      [&](uint64_t, uint32_t) { return absl::MakeSpan(dst); },
      WeightReceiveSessionOptions{
          .deadline =
              std::chrono::steady_clock::now() + std::chrono::seconds(5),
          .control_pipe = control_pipe->get(),
          .bundle_controllers = {{7, controller_addr}},
          .publish_peer_endpoint = "127.0.0.1:19011",
      });
  ASSERT_THAT(session, IsOk());
  ASSERT_THAT((*session)->Start(), IsOk());
  EXPECT_THAT((*session)->GetDoneFuture().Await(), IsOk());
  EXPECT_THAT(dst, ElementsAre(11, 12, 13, 14));
  EXPECT_GE(query_count.load(), 4);

  // Finish() wakes a worker sleeping in retry backoff immediately.
  auto cancelled = WeightReceiveSession::CreatePullReceiveSession(
      &data_client, MakeSingleBundleSpecs(spec, /*bundle_id=*/88),
      [&](uint64_t, uint32_t) { return absl::MakeSpan(dst); },
      WeightReceiveSessionOptions{
          .control_pipe = control_pipe->get(),
          .bundle_controllers = {{88, controller_addr}},
          .publish_peer_endpoint = "127.0.0.1:19011",
      });
  ASSERT_THAT(cancelled, IsOk());
  ASSERT_THAT((*cancelled)->Start(), IsOk());
  {
    absl::MutexLock lock(cancel_mu);
    cancel_mu.Await(absl::Condition(&cancel_queried));
  }
  (*cancelled)->Finish(absl::CancelledError("shutdown"));
  EXPECT_THAT((*cancelled)->GetDoneFuture().Await(),
              StatusIs(absl::StatusCode::kCancelled));

  (*control_pipe)->server()->Stop();
  data_server.Stop();
}

TEST(WeightReceiveSessionTest, PullReceiveSessionDistributedBundleControllers) {
  // Two data servers: server_a holds bundles 10 and 30; server_b holds bundle
  // 20. Two control servers: ctrl_a serves bundles 10 and 30 (shared), ctrl_b
  // serves bundle 20.
  FakeReceiveTransportDelegate delegate_a;
  auto src_b10 =
      std::make_shared<std::vector<uint8_t>>(std::vector<uint8_t>{1, 2, 3, 4});
  auto src_b30 = std::make_shared<std::vector<uint8_t>>(
      std::vector<uint8_t>{9, 10, 11, 12});
  delegate_a.SetPullResponse(
      3200, /*buffer_id=*/0, /*shard_id=*/0, /*chunk_batch_id=*/0,
      PullChunksResponse{
          .chunks = {ScatterChunkSpec{.payload = absl::MakeConstSpan(*src_b10),
                                      .byte_offset = 0}},
          .owner = src_b10});
  delegate_a.SetPullResponse(
      3200, /*buffer_id=*/2, /*shard_id=*/0, /*chunk_batch_id=*/0,
      PullChunksResponse{
          .chunks = {ScatterChunkSpec{.payload = absl::MakeConstSpan(*src_b30),
                                      .byte_offset = 0}},
          .owner = src_b30});

  FakeReceiveTransportDelegate delegate_b;
  auto src_b20 =
      std::make_shared<std::vector<uint8_t>>(std::vector<uint8_t>{5, 6, 7, 8});
  delegate_b.SetPullResponse(
      3200, /*buffer_id=*/1, /*shard_id=*/0, /*chunk_batch_id=*/0,
      PullChunksResponse{
          .chunks = {ScatterChunkSpec{.payload = absl::MakeConstSpan(*src_b20),
                                      .byte_offset = 0}},
          .owner = src_b20});

  GrpcTransportServer data_server_a(&delegate_a);
  GrpcTransportServer data_server_b(&delegate_b);
  ASSERT_THAT(data_server_a.Start(0), IsOkAndHolds(Gt(0)));
  ASSERT_THAT(data_server_b.Start(0), IsOkAndHolds(Gt(0)));
  GrpcTransportClient data_client;

  struct RecordingController {
    std::unique_ptr<ControlPipe> pipe;
    std::string address;
    absl::Mutex mu;
    std::vector<uint64_t> queried_bundles;
    std::vector<uint64_t> published_bundles;
  };

  auto start_controller =
      [](absl::flat_hash_map<uint64_t, std::string> peer_by_bundle)
      -> absl::StatusOr<std::unique_ptr<RecordingController>> {
    auto ctrl = std::make_unique<RecordingController>();
    ABSL_ASSIGN_OR_RETURN(ctrl->pipe, CreateGrpcControlPipe());
    RecordingController* raw = ctrl.get();
    ctrl->pipe->server()
        ->dispatcher()
        .RegisterHandler<::tpu_sync::proto::GetAvailablePeersRequest>(
            [raw, peer_by_bundle = std::move(peer_by_bundle)](
                const ControlContext& /*ctx*/,
                const ::tpu_sync::proto::GetAvailablePeersRequest& req)
                -> absl::StatusOr<
                    ::tpu_sync::proto::GetAvailablePeersResponse> {
              {
                absl::MutexLock lock(raw->mu);
                raw->queried_bundles.push_back(req.bundle_id());
              }
              auto it = peer_by_bundle.find(req.bundle_id());
              if (it == peer_by_bundle.end()) {
                return absl::NotFoundError("unexpected bundle_id");
              }
              ::tpu_sync::proto::GetAvailablePeersResponse resp;
              resp.add_peer_endpoints(it->second);
              return resp;
            });
    ctrl->pipe->server()
        ->dispatcher()
        .RegisterHandler<::tpu_sync::proto::PublishBundlesRequest>(
            [raw](const ControlContext& /*ctx*/,
                  const ::tpu_sync::proto::PublishBundlesRequest& req)
                -> absl::StatusOr<::tpu_sync::proto::PublishBundlesResponse> {
              absl::MutexLock lock(raw->mu);
              for (uint64_t bundle_id : req.bundle_ids()) {
                raw->published_bundles.push_back(bundle_id);
              }
              return ::tpu_sync::proto::PublishBundlesResponse{};
            });
    ABSL_ASSIGN_OR_RETURN(int port, ctrl->pipe->server()->Start(0));
    ctrl->address = absl::StrCat("127.0.0.1:", port);
    return ctrl;
  };

  absl::StatusOr<std::unique_ptr<RecordingController>> ctrl_a =
      start_controller(
          {{10, data_server_a.address()}, {30, data_server_a.address()}});
  ASSERT_THAT(ctrl_a, IsOk());
  absl::StatusOr<std::unique_ptr<RecordingController>> ctrl_b =
      start_controller({{20, data_server_b.address()}});
  ASSERT_THAT(ctrl_b, IsOk());

  auto make_bundle_spec = [](uint64_t bundle_id, int layer_idx) {
    ::tpu_sync::rpc::StartTransferRequest req;
    req.set_uuid(3200);
    auto* entry = (*req.mutable_shard_push_schedules())[0].add_entries();
    entry->set_layer_idx(layer_idx);
    entry->set_dst_shard_idx(0);
    return WeightTransferSpec{.bundle_id = bundle_id,
                              .request = std::move(req)};
  };
  const std::vector<WeightTransferSpec> specs = {
      make_bundle_spec(/*bundle_id=*/10, /*layer_idx=*/0),
      make_bundle_spec(/*bundle_id=*/20, /*layer_idx=*/1),
      make_bundle_spec(/*bundle_id=*/30, /*layer_idx=*/2),
  };

  // Bundles 10 and 30 share ctrl_a; bundle 20 uses ctrl_b.
  {
    std::vector<std::vector<uint8_t>> dst(3, std::vector<uint8_t>(4, 0));
    absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>> session =
        WeightReceiveSession::CreatePullReceiveSession(
            &data_client, specs,
            [&](uint64_t buf_id, uint32_t) {
              return absl::MakeSpan(dst[buf_id]);
            },
            WeightReceiveSessionOptions{
                .control_pipe = (*ctrl_a)->pipe.get(),
                .bundle_controllers = {
                    {10, (*ctrl_a)->address},
                    {20, (*ctrl_b)->address},
                    {30, (*ctrl_a)->address},
                },
                .publish_peer_endpoint = "127.0.0.1:19010",
            });
    ASSERT_THAT(session, IsOk());
    ASSERT_THAT((*session)->Start(), IsOk());
    EXPECT_THAT((*session)->GetDoneFuture().Await(), IsOk());
    EXPECT_THAT(dst[0], ElementsAre(1, 2, 3, 4));
    EXPECT_THAT(dst[1], ElementsAre(5, 6, 7, 8));
    EXPECT_THAT(dst[2], ElementsAre(9, 10, 11, 12));

    {
      absl::MutexLock lock_a((*ctrl_a)->mu);
      EXPECT_THAT((*ctrl_a)->queried_bundles, UnorderedElementsAre(10, 30));
      EXPECT_THAT((*ctrl_a)->published_bundles, UnorderedElementsAre(10, 30));
    }
    {
      absl::MutexLock lock_b((*ctrl_b)->mu);
      EXPECT_THAT((*ctrl_b)->queried_bundles, UnorderedElementsAre(20));
      EXPECT_THAT((*ctrl_b)->published_bundles, UnorderedElementsAre(20));
    }
  }

  (*ctrl_b)->pipe->server()->Stop();
  (*ctrl_a)->pipe->server()->Stop();
  data_server_b.Stop();
  data_server_a.Stop();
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
      .bundle_controllers = {
          {0, "127.0.0.1:9999"},
          {1, "127.0.0.1:9999"},
          {5, "127.0.0.1:9999"},
      },
      .publish_peer_endpoint = "127.0.0.1:19004",
  };

  // Missing control_pipe is rejected.
  {
    std::vector<WeightTransferSpec> specs;
    EXPECT_THAT(WeightReceiveSession::CreatePullReceiveSession(
                    &client, specs, provider,
                    WeightReceiveSessionOptions{
                        .bundle_controllers = {{0, "127.0.0.1:9999"}},
                        .publish_peer_endpoint = "127.0.0.1:19004",
                    }),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Empty bundle_controllers is rejected.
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

  // Empty endpoint in bundle_controllers is rejected.
  {
    ::tpu_sync::rpc::StartTransferRequest req;
    req.set_uuid(10);
    EXPECT_THAT(WeightReceiveSession::CreatePullReceiveSession(
                    &client, MakeSingleBundleSpecs(std::move(req), 1), provider,
                    WeightReceiveSessionOptions{
                        .control_pipe = control_pipe->get(),
                        .bundle_controllers = {{1, ""}},
                        .publish_peer_endpoint = "127.0.0.1:19004",
                    }),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Missing bundle_controllers entry is rejected.
  {
    ::tpu_sync::rpc::StartTransferRequest req;
    req.set_uuid(10);
    EXPECT_THAT(WeightReceiveSession::CreatePullReceiveSession(
                    &client, MakeSingleBundleSpecs(std::move(req), 2), provider,
                    WeightReceiveSessionOptions{
                        .control_pipe = control_pipe->get(),
                        .bundle_controllers = {{1, "127.0.0.1:9999"}},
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
                        .bundle_controllers = {{0, "127.0.0.1:9999"}},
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
              .bundle_controllers = {{0, "127.0.0.1:9999"}},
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
  options.bundle_controllers = {
      {10, controller_addr},
      {20, controller_addr},
      {30, controller_addr},
  };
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
              .bundle_controllers = {
                  {10, controller_addr},
                  {20, controller_addr},
                  {30, controller_addr},
              },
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
                .bundle_controllers = {{5, controller_addr}},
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
                .bundle_controllers = {{6, controller_addr}},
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

}  // namespace
}  // namespace tpu_raiden::weight_sync

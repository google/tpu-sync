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

#include "tpu_sync/transport/block_transport.h"

#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>  // NOLINT
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>  // NOLINT
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/thread_annotations.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/flat_hash_map.h"
#include "absl/flags/flag.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/synchronization/notification.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/optional.h"
#include "absl/types/span.h"
#include "grpcpp/channel.h"
#include "grpcpp/create_channel.h"
#include "grpcpp/security/credentials.h"
#include "grpcpp/server.h"
#include "grpcpp/server_builder.h"
#include "grpcpp/support/channel_arguments.h"
#include "peregrine/src/api/v1/conn_util.h"
#include "peregrine/src/api/v1/psp/psp.h"
#include "peregrine/src/api/v1/socket_util.h"
#include "xla/tsl/concurrency/future.h"
#include "tpu_sync/telemetry/metrics_api.h"
#include "tpu_sync/telemetry/metrics_backend.h"
#include "tpu_sync/telemetry/prometheus_exporter.h"
#include "tpu_sync/transport/block_transport_delegate.h"
#include "tpu_sync/transport/block_transport_session.h"
#include "tpu_sync/transport/buffer_push_task.h"
#include "tpu_sync/transport/lib/adapter/transport_adapter.h"
#include "tpu_sync/transport/lib/chunk.h"
#include "tpu_sync/transport/lib/chunk_serializer.h"
#include "tpu_sync/transport/lib/psp/psp_syscall_mock.h"  // NOLINT
#include "tpu_sync/transport/peer_endpoint.h"
#include "tpu_sync/transport/transfer_session.h"

namespace tpu_raiden {
namespace transport {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::peregrine::v1::ConnectToPeer;
using ::peregrine::v1::IsPspSupported;
using ::peregrine::v1::ReadExact;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::HasSubstr;
using ::testing::Not;
using ::testing::Pointwise;
using ::testing::ThrowsMessage;

constexpr absl::Duration kMetricPollingTimeout = absl::Seconds(5);
constexpr absl::Duration kMetricPollingInterval = absl::Milliseconds(10);

// Polls the global metric store periodically at `kMetricPollingInterval` until
// `expected_metric` is contained in the text snapshot or `timeout` expires.
//
// Returns the metric text snapshot immediately when `expected_metric` is found,
// or returns the latest snapshot observed upon timeout so that downstream
// `EXPECT_THAT(..., HasSubstr(...))` matchers can display informative failure
// diffs.
std::string WaitForMetricSnapshot(
    absl::string_view expected_metric,
    absl::Duration timeout = kMetricPollingTimeout) {
  const absl::Time deadline = absl::Now() + timeout;
  std::string snapshot;
  while (absl::Now() < deadline) {
    snapshot =
        telemetry::RaidenMetricStore::GetGlobalMetricStore().GetTextSnapshot();
    if (absl::StrContains(snapshot, expected_metric)) {
      return snapshot;
    }
    absl::SleepFor(kMetricPollingInterval);
  }
  return snapshot;
}

struct ScopedPrometheusBackend {
  ScopedPrometheusBackend() {
    auto exporter = std::make_unique<telemetry::PrometheusExporter>();
    std::vector<std::unique_ptr<telemetry::MetricsBackend>> backends;
    backends.push_back(std::move(exporter));
    telemetry::RaidenMetricStore::GetGlobalMetricStore().SetBackends(
        std::move(backends));
  }

  ~ScopedPrometheusBackend() {
    telemetry::RaidenMetricStore::GetGlobalMetricStore().SetBackends({});
  }
};

class StubReceiveSession : public TransferSession {
 public:
  StubReceiveSession() { InitDoneFuture(); }
  explicit StubReceiveSession(std::function<void()> on_data_received)
      : on_data_received_(std::move(on_data_received)) {
    InitDoneFuture();
  }

  absl::Status Start() override { return absl::OkStatus(); }
  absl::optional<std::shared_ptr<const TransferPlan>> plan() const override {
    return std::nullopt;
  }
  std::chrono::steady_clock::time_point deadline() const override {
    return std::chrono::steady_clock::time_point::max();
  }
  void Finish(const absl::Status& status) override {
    tsl::Promise<> promise_to_set;
    absl::Status terminal_status;
    {
      absl::MutexLock lock(mu_);
      if (!status.ok() && status_.ok()) {
        status_ = status;
      }
      draining_ = true;
      if (in_flight_ == 0 && done_promise_) {
        promise_to_set = std::move(done_promise_);
        terminal_status = status_;
      }
    }
    if (promise_to_set) {
      promise_to_set.Set(std::move(terminal_status));
    }
  }
  bool TryBeginOp() override {
    absl::MutexLock lock(mu_);
    if (draining_) return false;
    ++in_flight_;
    return true;
  }
  void EndOp() override {
    tsl::Promise<> promise_to_set;
    absl::Status terminal_status;
    {
      absl::MutexLock lock(mu_);
      --in_flight_;
      if (draining_ && in_flight_ == 0 && done_promise_) {
        promise_to_set = std::move(done_promise_);
        terminal_status = status_;
      }
    }
    if (promise_to_set) {
      promise_to_set.Set(std::move(terminal_status));
    }
  }
  absl::Status GetStatus() const override {
    absl::MutexLock lock(mu_);
    return status_;
  }
  tsl::Future<> GetDoneFuture() const override { return done_future_; }
  bool IsDraining() const override {
    absl::MutexLock lock(mu_);
    return draining_;
  }
  absl::StatusOr<size_t> ResolveStagingSlot(size_t unit) override {
    return size_t{0};
  }
  absl::Status OnDataReceived(size_t major_dimension_idx,
                              absl::Span<const int> minor_dimension_indices,
                              absl::Span<const int> shard_ids) override {
    if (on_data_received_) {
      on_data_received_();
    }
    return absl::OkStatus();
  }
  tsl::Future<> GetDataReadyFuture(size_t major_dimension_idx) override {
    return tsl::Future<>(absl::OkStatus());
  }
  int in_flight() const {
    absl::MutexLock lock(mu_);
    return in_flight_;
  }

 private:
  void InitDoneFuture() {
    absl::MutexLock lock(mu_);
    auto [promise, future] = tsl::MakePromise<>();
    done_promise_ = std::move(promise);
    done_future_ = std::move(future);
  }

  std::function<void()> on_data_received_;
  mutable absl::Mutex mu_;
  int in_flight_ ABSL_GUARDED_BY(mu_) = 0;
  bool draining_ ABSL_GUARDED_BY(mu_) = false;
  absl::Status status_ ABSL_GUARDED_BY(mu_);
  tsl::Promise<> done_promise_ ABSL_GUARDED_BY(mu_);
  tsl::Future<> done_future_;
};

class MockDelegate : public BlockTransportDelegate {
 public:
  MockDelegate(size_t slice_size, int max_blocks = 1, size_t num_layers = 1,
               size_t num_shards = 1)
      : slice_size_(slice_size),
        max_blocks_(max_blocks),
        num_layers_(num_layers),
        num_shards_(num_shards) {
    buffers_.resize(num_layers_ * num_shards_);
    for (auto& buffer : buffers_) {
      buffer.resize(slice_size_ * max_blocks_, 0);
    }
  }

  absl::StatusOr<std::vector<int>> AllocateBlocks(size_t num_blocks,
                                                  uint64_t uuid = 0) override {
    std::vector<int> ids;
    for (size_t i = 0; i < num_blocks; ++i) {
      ids.push_back(i % max_blocks_);
    }
    return ids;
  }

  absl::Status OnDataReceived(uint64_t uuid = 0) override {
    on_data_received_called_ = true;
    return absl::OkStatus();
  }

  absl::Status OnSingleBlockReceived(int block_id, size_t size_bytes) override {
    on_single_block_received_called_ = true;
    received_block_id_ = block_id;
    received_size_bytes_ = size_bytes;
    return OnDataReceived();
  }

  absl::Status OnLayerReceived(size_t layer_idx, uint64_t uuid) override {
    (void)layer_idx;
    (void)uuid;
    ++layer_completion_count_;
    return absl::OkStatus();
  }

  absl::StatusOr<std::optional<PoolPushProgressSpec>> GetPoolPushProgressSpec(
      size_t pool_idx, uint64_t uuid) const override {
    if (!pool_progress_uuid_.has_value() || *pool_progress_uuid_ != uuid) {
      return std::nullopt;
    }
    if (std::find(transfer_pool_indices_.begin(), transfer_pool_indices_.end(),
                  pool_idx) == transfer_pool_indices_.end()) {
      return absl::InvalidArgumentError("pool is outside transfer set");
    }
    return PoolPushProgressSpec{
        .expected_pushes = expected_pushes_per_pool_,
        .expected_pools = transfer_pool_indices_.size(),
    };
  }

  void SetPoolPushProgress(uint64_t uuid, size_t expected_pushes_per_pool,
                           std::vector<size_t> transfer_pool_indices) {
    pool_progress_uuid_ = uuid;
    expected_pushes_per_pool_ = expected_pushes_per_pool;
    transfer_pool_indices_ = std::move(transfer_pool_indices);
  }

  std::vector<BlockChunk> GetBlockChunks(size_t layer_idx, size_t shard_idx,
                                         absl::Span<const int64_t> block_ids,
                                         size_t total_bytes, uint64_t uuid,
                                         int64_t sender_node_id = -1,
                                         absl::string_view peer = "",
                                         int64_t src_block_id = -1,
                                         int64_t dst_block_id = -1) override {
    if (!block_ids.empty()) {
      absl::MutexLock lock(wait_events_mu_);
      wait_events_.push_back(std::make_tuple(layer_idx, shard_idx,
                                             static_cast<int>(block_ids[0])));
    }
    return BlockTransportDelegate::GetBlockChunks(
        layer_idx, shard_idx, block_ids, total_bytes, uuid, sender_node_id,
        peer, src_block_id, dst_block_id);
  }

  void SetPeerChannel(absl::string_view peer,
                      std::shared_ptr<grpc::Channel> channel) {
    absl::MutexLock lock(peer_channels_mu_);
    peer_channels_[std::string(peer)] = std::move(channel);
  }

  std::shared_ptr<grpc::Channel> GetPeregrineChannel(
      absl::string_view peer) override {
    absl::MutexLock lock(peer_channels_mu_);
    auto it = peer_channels_.find(peer);
    if (it != peer_channels_.end()) {
      return it->second;
    }
    return default_channel_;
  }

  bool on_data_received_called() const { return on_data_received_called_; }
  void reset_data_received() { on_data_received_called_ = false; }

  bool on_single_block_received_called() const {
    return on_single_block_received_called_;
  }
  int received_block_id() const { return received_block_id_; }
  size_t received_size_bytes() const { return received_size_bytes_; }

  void reset_single_block_received() {
    on_single_block_received_called_ = false;
    received_block_id_ = -1;
    received_size_bytes_ = 0;
  }

  using BlockTransportDelegate::GetHostBuffer;

  absl::StatusOr<absl::Span<const uint8_t>> GetHostBuffer(
      size_t layer_idx, size_t shard_idx) const override {
    if (layer_idx >= num_layers_ || shard_idx >= num_shards_) {
      return absl::OutOfRangeError(absl::StrCat(
          "layer_idx ", layer_idx, " shard_idx ", shard_idx,
          " out of range: ", num_layers_, " layers, ", num_shards_, " shards"));
    }
    const std::vector<uint8_t>& buf =
        buffers_[BufferIndex(layer_idx, shard_idx)];
    if (buf.data() == nullptr) {
      return absl::FailedPreconditionError(absl::StrCat(
          "layer ", layer_idx, " shard ", shard_idx, " has no host buffer"));
    }
    return absl::Span<const uint8_t>(buf);
  }

  int layer_completion_count() const { return layer_completion_count_.load(); }
  int pool_completion_count() const { return pool_completion_count_.load(); }

  int GetRemoteReadBlockId(int base_remote_id, int chunk_k) override {
    return base_remote_id + chunk_k;
  }

  absl::StatusOr<std::shared_ptr<TransferSession>> GetSession(
      uint64_t uuid) const override {
    absl::MutexLock lock(sessions_mu_);
    auto it = sessions_.find(uuid);
    if (it != sessions_.end()) {
      return it->second;
    }
    return default_session_;
  }

  void RegisterSession(uint64_t uuid,
                       std::shared_ptr<TransferSession> session) {
    absl::MutexLock lock(sessions_mu_);
    sessions_[uuid] = std::move(session);
  }

  size_t num_layers() const override { return num_layers_; }
  size_t num_shards() const override { return num_shards_; }
  size_t slice_byte_size() const override { return slice_size_; }
  size_t shard_factor() const override { return 1; }

  uint8_t* data(size_t layer_idx = 0, size_t shard_idx = 0) {
    return buffers_[BufferIndex(layer_idx, shard_idx)].data();
  }
  uint8_t* block_data(int block_id, size_t layer_idx = 0,
                      size_t shard_idx = 0) {
    return data(layer_idx, shard_idx) + block_id * slice_size_;
  }
  std::vector<std::tuple<size_t, size_t, int>> wait_events() {
    absl::MutexLock lock(wait_events_mu_);
    return wait_events_;
  }

 private:
  size_t BufferIndex(size_t layer_idx, size_t shard_idx) const {
    return layer_idx * num_shards_ + shard_idx;
  }

  size_t slice_size_;
  int max_blocks_;
  size_t num_layers_;
  size_t num_shards_;
  std::vector<std::vector<uint8_t>> buffers_;
  bool on_data_received_called_ = false;
  bool on_single_block_received_called_ = false;
  int received_block_id_ = -1;
  size_t received_size_bytes_ = 0;
  std::optional<uint64_t> pool_progress_uuid_;
  size_t expected_pushes_per_pool_ = 0;
  std::vector<size_t> transfer_pool_indices_;
  std::atomic<int> layer_completion_count_{0};
  std::atomic<int> pool_completion_count_{0};
  absl::Mutex wait_events_mu_;
  std::vector<std::tuple<size_t, size_t, int>> wait_events_;
  mutable absl::Mutex sessions_mu_;
  std::shared_ptr<TransferSession> default_session_ =
      std::make_shared<StubReceiveSession>(
          [this]() { ++pool_completion_count_; });
  absl::flat_hash_map<uint64_t, std::shared_ptr<TransferSession>> sessions_
      ABSL_GUARDED_BY(sessions_mu_);
  mutable absl::Mutex peer_channels_mu_;
  std::shared_ptr<grpc::Channel> default_channel_
      ABSL_GUARDED_BY(peer_channels_mu_);
  absl::flat_hash_map<std::string, std::shared_ptr<grpc::Channel>>
      peer_channels_ ABSL_GUARDED_BY(peer_channels_mu_);
};

class SamePeerFanoutDelegate : public MockDelegate {
 public:
  SamePeerFanoutDelegate() : MockDelegate(/*slice_size=*/256) {}

  std::vector<BlockChunk> GetBlockChunks(size_t layer_idx, size_t shard_idx,
                                         absl::Span<const int64_t> block_ids,
                                         size_t total_bytes, uint64_t uuid,
                                         int64_t sender_node_id = -1,
                                         absl::string_view peer = "",
                                         int64_t src_block_id = -1,
                                         int64_t dst_block_id = -1) override {
    (void)layer_idx;
    (void)shard_idx;
    (void)block_ids;
    (void)total_bytes;
    (void)uuid;
    (void)sender_node_id;
    (void)peer;
    (void)src_block_id;
    if (dst_block_id < 0 || dst_block_id >= 4) {
      return {};
    }
    return {{.ptr = data() + dst_block_id * 64, .size = 64}};
  }
};

// Sender delegate with a fixed node id, so a receiver can tell two senders
// of the same uuid apart.
class NodeDelegate : public MockDelegate {
 public:
  NodeDelegate(int64_t node_id, size_t slice_size, int max_blocks,
               size_t num_layers)
      : MockDelegate(slice_size, max_blocks, num_layers), node_id_(node_id) {}

  int64_t node_id() const override { return node_id_; }

 private:
  int64_t node_id_;
};

// Receiver delegate whose plan for `uuid` declares how many senders assemble
// each block array.
class MultiSenderReceiverDelegate : public MockDelegate {
 public:
  using MockDelegate::MockDelegate;

  void ExpectSenders(uint64_t uuid, size_t senders) {
    expected_uuid_ = uuid;
    expected_senders_ = senders;
  }

  std::optional<size_t> ExpectedPushSenders(uint64_t uuid) const override {
    if (!expected_uuid_.has_value() || *expected_uuid_ != uuid) {
      return std::nullopt;
    }
    return expected_senders_;
  }

 private:
  std::optional<uint64_t> expected_uuid_;
  size_t expected_senders_ = 0;
};

class PlanRequiringDelegate : public MockDelegate {
 public:
  using MockDelegate::MockDelegate;

  bool AcceptsPlanlessExplicitPush(uint64_t uuid) const override {
    return false;
  }
};

class BlockTransportTest : public ::testing::TestWithParam<bool> {
 protected:
  void SetUp() override {
    if (GetParam() && !IsPspSupported()) {
      GTEST_SKIP() << "PSP-TCP is unimplemented.";
    }
    absl::SetFlag(&FLAGS_peregrine_enable_psp_tcp, GetParam());
  }

  void TearDown() override {
    for (auto& server : servers_) {
      if (server) {
        server->Shutdown();
      }
    }
    servers_.clear();
  }

  std::shared_ptr<grpc::Channel> StartControlServer(
      BlockTransport* transport) {
    grpc::ServerBuilder builder;
    builder.RegisterService(transport->peregrine_control_service());
    std::unique_ptr<grpc::Server> server = builder.BuildAndStart();
    std::shared_ptr<grpc::Channel> channel =
        server->InProcessChannel(grpc::ChannelArguments());
    servers_.push_back(std::move(server));
    return channel;
  }

  void BindControlChannels(BlockTransport* transport1, MockDelegate* delegate1,
                           BlockTransport* transport2,
                           MockDelegate* delegate2) {
    auto ch1 = StartControlServer(transport1);
    auto ch2 = StartControlServer(transport2);
    delegate1->SetPeerChannel(
        absl::StrCat("localhost:", transport2->local_port()), ch2);
    delegate2->SetPeerChannel(
        absl::StrCat("localhost:", transport1->local_port()), ch1);
  }

 private:
  std::vector<std::unique_ptr<grpc::Server>> servers_;
};

TEST_P(BlockTransportTest, PoolModeReceiverRejectsPlanlessExplicitPush) {
  size_t size = 1024;
  MockDelegate sender_delegate(size);
  PlanRequiringDelegate receiver_delegate(size);
  std::memset(sender_delegate.data(), 0xAB, size);
  std::memset(receiver_delegate.data(), 0x00, size);

  BlockTransport sender(&sender_delegate, 0);
  BlockTransport receiver(&receiver_delegate, 0);
  BindControlChannels(&sender, &sender_delegate, &receiver, &receiver_delegate);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  // Explicit destination (op=6) without a registered plan: the pool-mode
  // receiver drops the push before any payload byte lands in its mirror.
  auto rejected =
      sender
          .AsyncPush({absl::StrCat("localhost:", receiver.local_port())},
                     /*src_block_ids=*/{0}, /*dst_block_ids=*/{0},
                     /*parallelism=*/1, MajorOrder::kLayerMajor, /*uuid=*/77,
                     /*layer_idx=*/-1)
          .Await();
  EXPECT_FALSE(rejected.ok());
  EXPECT_EQ(receiver_delegate.data()[0], 0x00);

  // The plan-less legacy contract (receiver-allocated destinations) is
  // untouched.
  auto legacy =
      sender
          .AsyncPush({absl::StrCat("localhost:", receiver.local_port())},
                     /*src_block_ids=*/{0}, /*dst_block_ids=*/{},
                     /*parallelism=*/1, MajorOrder::kLayerMajor, /*uuid=*/0,
                     /*layer_idx=*/-1)
          .Await();
  ASSERT_TRUE(legacy.ok()) << legacy.status().message();
  EXPECT_EQ(receiver_delegate.data()[0], 0xAB);
}

TEST_P(BlockTransportTest, PushAndPullCorrectness) {
  size_t size = 1024;
  MockDelegate delegate1(size);
  MockDelegate delegate2(size);

  // Populate source with custom pattern
  std::memset(delegate1.data(), 0xAB, size);
  std::memset(delegate2.data(), 0x00, size);

  BlockTransport transport1(&delegate1, 0);
  BlockTransport transport2(&delegate2, 0);
  BindControlChannels(&transport1, &delegate1, &transport2, &delegate2);

  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  // Push block 0 from transport1 to transport2
  auto push_res =
      transport1
          .AsyncPush({absl::StrCat("localhost:", transport2.local_port())},
                     /*src_block_ids=*/{0}, /*dst_block_ids=*/{},
                     /*parallelism=*/1, MajorOrder::kLayerMajor, /*uuid=*/0,
                     /*layer_idx=*/-1)
          .Await();
  ASSERT_TRUE(push_res.ok()) << push_res.status().message();

  // Verify push parity
  EXPECT_EQ(delegate2.data()[0], 0xAB);
  EXPECT_EQ(delegate2.data()[size - 1], 0xAB);

  // Reset dest to 0
  std::memset(delegate2.data(), 0x00, size);

  // Pull block 0 from transport1 using transport2
  auto pull_res =
      transport2.SyncPull({absl::StrCat("localhost:", transport1.local_port())},
                          /*src_block_ids=*/{0},
                          /*local_block_ids=*/{}, /*explicit_dst_ptrs=*/{},
                          /*parallelism=*/1, MajorOrder::kLayerMajor,
                          /*on_block_received=*/{}, /*uuid=*/0);
  ASSERT_TRUE(pull_res.ok()) << pull_res.status().message();

  // Verify pull parity
  EXPECT_EQ(delegate2.data()[0], 0xAB);
  EXPECT_EQ(delegate2.data()[size - 1], 0xAB);
}

TEST_P(BlockTransportTest, CloseIdleConnectionsDropsPooledPushSockets) {
  size_t size = 1024;
  MockDelegate delegate1(size);
  MockDelegate delegate2(size);
  std::memset(delegate1.data(), 0xCD, size);
  std::memset(delegate2.data(), 0x00, size);

  BlockTransport transport1(&delegate1, 0);
  BlockTransport transport2(&delegate2, 0);
  BindControlChannels(&transport1, &delegate1, &transport2, &delegate2);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  const std::string peer = absl::StrCat("localhost:", transport2.local_port());
  EXPECT_EQ(transport1.IdleConnectionCount(peer), 0u);

  // A completed push leaves its stream's socket idle in the pool.
  auto push_res = transport1
                      .AsyncPush({peer}, /*src_block_ids=*/{0},
                                 /*dst_block_ids=*/{}, /*parallelism=*/1,
                                 MajorOrder::kLayerMajor, /*uuid=*/31,
                                 /*layer_idx=*/-1)
                      .Await();
  ASSERT_TRUE(push_res.ok()) << push_res.status().message();
  EXPECT_EQ(delegate2.data()[0], 0xCD);
  EXPECT_EQ(transport1.IdleConnectionCount(peer), 1u);

  // Releasing the peer closes it; nothing is left for a later borrow.
  EXPECT_EQ(transport1.CloseIdleConnections(peer), 1u);
  EXPECT_EQ(transport1.IdleConnectionCount(peer), 0u);
  EXPECT_EQ(transport1.CloseIdleConnections(peer), 0u);

  // The next push dials afresh and still lands.
  std::memset(delegate2.data(), 0x00, size);
  push_res = transport1
                 .AsyncPush({peer}, /*src_block_ids=*/{0},
                            /*dst_block_ids=*/{}, /*parallelism=*/1,
                            MajorOrder::kLayerMajor, /*uuid=*/32,
                            /*layer_idx=*/-1)
                 .Await();
  ASSERT_TRUE(push_res.ok()) << push_res.status().message();
  EXPECT_EQ(delegate2.data()[0], 0xCD);
  EXPECT_EQ(delegate2.data()[size - 1], 0xCD);
  EXPECT_EQ(transport1.IdleConnectionCount(peer), 1u);
}

// Resolves chunks inside the block array named by `layer_idx`, so a test can
// tell which of the receiver's arrays a push landed in.
class LayerRoutedDelegate : public MockDelegate {
 public:
  using MockDelegate::MockDelegate;

  std::vector<BlockChunk> GetBlockChunks(size_t layer_idx, size_t shard_idx,
                                         absl::Span<const int64_t> block_ids,
                                         size_t total_bytes, uint64_t uuid,
                                         int64_t sender_node_id = -1,
                                         absl::string_view peer = "",
                                         int64_t src_block_id = -1,
                                         int64_t dst_block_id = -1) override {
    (void)total_bytes;
    (void)uuid;
    (void)sender_node_id;
    (void)peer;
    (void)src_block_id;
    // A sender names the block by `dst_block_id`; a receiver passes it in
    // `block_ids`.
    const int64_t block = dst_block_id >= 0
                              ? dst_block_id
                              : (block_ids.empty() ? -1 : block_ids[0]);
    if (block < 0 || block >= 4) {
      return {};
    }
    return {{.ptr = data(layer_idx, shard_idx) + block * 64, .size = 64}};
  }
};

TEST_P(BlockTransportTest, PushNamesTheReceiversArrayByWireLayerIndex) {
  const size_t size = 1024;
  // The sender holds one block array; the receiver holds two.
  LayerRoutedDelegate sender_delegate(size, /*max_blocks=*/4,
                                      /*num_layers=*/1);
  LayerRoutedDelegate receiver_delegate(size, /*max_blocks=*/4,
                                        /*num_layers=*/2);
  std::memset(sender_delegate.data(0), 0xAB, size);
  std::memset(receiver_delegate.data(0), 0x00, size);
  std::memset(receiver_delegate.data(1), 0x00, size);

  BlockTransport sender(&sender_delegate, 0);
  BlockTransport receiver(&receiver_delegate, 0);
  BindControlChannels(&sender, &sender_delegate, &receiver, &receiver_delegate);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  // Chunks come from the sender's array 0; the wire names the receiver's
  // array 1.
  absl::StatusOr<std::vector<int>> pushed =
      sender
          .AsyncPush({absl::StrCat("localhost:", receiver.local_port())},
                     /*src_block_ids=*/{0}, /*dst_block_ids=*/{0},
                     /*parallelism=*/1, MajorOrder::kLayerMajor, /*uuid=*/0,
                     /*layer_idx=*/0, /*wire_layer_idx=*/1)
          .Await();
  ASSERT_TRUE(pushed.ok()) << pushed.status().message();

  EXPECT_EQ(receiver_delegate.data(1)[0], 0xAB);
  EXPECT_EQ(receiver_delegate.data(1)[63], 0xAB);
  EXPECT_EQ(receiver_delegate.data(0)[0], 0x00);
}

// Delegate whose blocks resolve to two non-adjacent 32-byte chunks (bytes
// [0,32) and [64,96) of a 128-byte block), on both the sender and the receiver.
// Block 3's second chunk runs past the end of the array (a bad delegate).
class SplitChunkDelegate : public MockDelegate {
 public:
  SplitChunkDelegate() : MockDelegate(/*slice_size=*/128, /*max_blocks=*/4) {}

  std::vector<BlockChunk> GetBlockChunks(size_t layer_idx, size_t shard_idx,
                                         absl::Span<const int64_t> block_ids,
                                         size_t, uint64_t, int64_t,
                                         absl::string_view, int64_t,
                                         int64_t dst_block_id) override {
    const int64_t block = dst_block_id >= 0 ? dst_block_id : block_ids[0];
    if (block < 0 || block >= 4) return {};
    uint8_t* base = data(layer_idx, shard_idx) + block * 128;
    const uint32_t second = block == 3 ? 96 : 32;
    return {{.ptr = base, .size = 32}, {.ptr = base + 64, .size = second}};
  }
};

// Receiver delegate recording every OnBlockShardsReceived report as
// (block_ids, shard_ids).
class BlockShardsReceivedRecordingDelegate : public MockDelegate {
 public:
  using Report = std::pair<std::vector<int>, std::vector<int>>;
  using MockDelegate::MockDelegate;

  absl::Status OnBlockShardsReceived(const std::vector<int>& block_ids,
                                     absl::Span<const int> shard_ids,
                                     uint64_t uuid) override {
    absl::MutexLock lock(mu_);
    reports_.emplace_back(block_ids,
                          std::vector<int>(shard_ids.begin(), shard_ids.end()));
    return absl::OkStatus();
  }

  std::vector<Report> reports() const {
    absl::MutexLock lock(mu_);
    return reports_;
  }

 private:
  mutable absl::Mutex mu_;
  std::vector<Report> reports_ ABSL_GUARDED_BY(mu_);
};

TEST_P(BlockTransportTest, PushReportsEveryShardPerStream) {
  constexpr size_t kSlice = 256;
  constexpr int kBlocks = 4;
  constexpr size_t kShards = 4;
  MockDelegate sender_delegate(kSlice, kBlocks, /*num_layers=*/1, kShards);
  BlockShardsReceivedRecordingDelegate receiver_delegate(
      kSlice, kBlocks, /*num_layers=*/1, kShards);

  BlockTransport sender(&sender_delegate, 0);
  BlockTransport receiver(&receiver_delegate, 0);
  BindControlChannels(&sender, &sender_delegate, &receiver, &receiver_delegate);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  // Two streams, each owning half of the block range; each reports its blocks
  // with every shard.
  absl::StatusOr<std::vector<int>> pushed =
      sender
          .AsyncPush({absl::StrCat("localhost:", receiver.local_port())},
                     /*src_block_ids=*/{0, 1}, /*dst_block_ids=*/{2, 3},
                     /*parallelism=*/2, MajorOrder::kLayerMajor, /*uuid=*/7,
                     /*layer_idx=*/-1)
          .Await();
  ASSERT_TRUE(pushed.ok()) << pushed.status().message();

  EXPECT_THAT(receiver_delegate.reports(),
              ::testing::UnorderedElementsAre(
                  ::testing::Pair(::testing::ElementsAre(2),
                                  ::testing::ElementsAre(0, 1, 2, 3)),
                  ::testing::Pair(::testing::ElementsAre(3),
                                  ::testing::ElementsAre(0, 1, 2, 3))));
}

// Sender delegate whose shards are spread over NUMA nodes {0, 0, 1, 1}, so a
// push is split into two shard groups with their own streams.
class TwoNumaSenderDelegate : public MockDelegate {
 public:
  using MockDelegate::MockDelegate;

  absl::Span<const ShardInfo> shards() const override { return shards_; }

 private:
  const std::vector<ShardInfo> shards_ = {
      {.local_index = 0, .numa_node = 0},
      {.local_index = 1, .numa_node = 0},
      {.local_index = 2, .numa_node = 1},
      {.local_index = 3, .numa_node = 1},
  };
};

TEST_P(BlockTransportTest, PushSplitBySourceNumaDeliversEachShardGroup) {
  constexpr size_t kSlice = 256;
  constexpr int kBlocks = 4;
  constexpr size_t kShards = 4;
  TwoNumaSenderDelegate sender_delegate(kSlice, kBlocks, /*num_layers=*/1,
                                        kShards);
  BlockShardsReceivedRecordingDelegate receiver_delegate(
      kSlice, kBlocks, /*num_layers=*/1, kShards);
  for (size_t sh = 0; sh < kShards; ++sh) {
    for (int b = 0; b < kBlocks; ++b) {
      std::memset(sender_delegate.block_data(b, 0, sh),
                  static_cast<int>(0x10 * sh + b), kSlice);
    }
  }

  // The sender's shards span NUMA nodes 0 and 1, so the transport creates a
  // pinned send adapter per node and splits the push into two shard groups.
  BlockTransport sender(&sender_delegate, 0, /*local_ips=*/{"127.0.0.1"},
                        /*parallelism=*/2);
  BlockTransport receiver(&receiver_delegate, 0);
  BindControlChannels(&sender, &sender_delegate, &receiver, &receiver_delegate);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  // 2 shard groups x parallelism 2 = 4 streams, each reporting its block
  // slice with only its group's shards.
  absl::StatusOr<std::vector<int>> pushed =
      sender
          .AsyncPush({absl::StrCat("localhost:", receiver.local_port())},
                     /*src_block_ids=*/{0, 1}, /*dst_block_ids=*/{2, 3},
                     /*parallelism=*/2, MajorOrder::kLayerMajor, /*uuid=*/8,
                     /*layer_idx=*/-1)
          .Await();
  ASSERT_TRUE(pushed.ok()) << pushed.status().message();
  EXPECT_THAT(*pushed, ::testing::ElementsAre(2, 3));

  EXPECT_THAT(receiver_delegate.reports(),
              ::testing::UnorderedElementsAre(
                  ::testing::Pair(::testing::ElementsAre(2),
                                  ::testing::ElementsAre(0, 1)),
                  ::testing::Pair(::testing::ElementsAre(3),
                                  ::testing::ElementsAre(0, 1)),
                  ::testing::Pair(::testing::ElementsAre(2),
                                  ::testing::ElementsAre(2, 3)),
                  ::testing::Pair(::testing::ElementsAre(3),
                                  ::testing::ElementsAre(2, 3))));

  for (size_t sh = 0; sh < kShards; ++sh) {
    for (int b = 0; b < 2; ++b) {
      const uint8_t* dst = receiver_delegate.block_data(b + 2, 0, sh);
      EXPECT_EQ(dst[0], static_cast<uint8_t>(0x10 * sh + b)) << sh << "/" << b;
      EXPECT_EQ(dst[kSlice - 1], static_cast<uint8_t>(0x10 * sh + b))
          << sh << "/" << b;
    }
  }
}

TEST_P(BlockTransportTest,
       BlockMajorPushSplitBySourceNumaDeliversAllShardsAndReportsOnce) {
  constexpr size_t kSlice = 256;
  constexpr int kBlocks = 5;
  constexpr size_t kLayers = 4;
  constexpr size_t kShards = 4;
  TwoNumaSenderDelegate sender_delegate(kSlice, kBlocks, kLayers, kShards);
  BlockShardsReceivedRecordingDelegate receiver_delegate(kSlice, kBlocks,
                                                         kLayers, kShards);
  for (size_t l = 0; l < kLayers; ++l) {
    for (size_t sh = 0; sh < kShards; ++sh) {
      for (int b = 0; b < kBlocks; ++b) {
        std::memset(sender_delegate.block_data(b, l, sh),
                    static_cast<int>(0x20 * l + 0x04 * sh + b), kSlice);
        std::memset(receiver_delegate.block_data(b, l, sh), 0, kSlice);
      }
    }
  }

  BlockTransport sender(&sender_delegate, 0, /*local_ips=*/{"127.0.0.1"},
                        /*parallelism=*/2);
  BlockTransport receiver(&receiver_delegate, 0);
  BindControlChannels(&sender, &sender_delegate, &receiver, &receiver_delegate);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  // 2 NUMA shard groups x parallelism 2 = 4 streams carrying dst_block_id=3
  // across layer subset {0, 2, 3}. OnBlockShardsReceived must fire once after
  // all 4 streams have landed.
  const absl::StatusOr<std::vector<int>> pushed =
      sender
          .AsyncPush({absl::StrCat("localhost:", receiver.local_port())},
                     /*src_block_id=*/1, /*dst_block_id=*/3,
                     /*layer_ids=*/{0, 2, 3}, /*parallelism=*/2, /*uuid=*/9)
          .Await();
  ASSERT_THAT(pushed, IsOkAndHolds(ElementsAre(0, 2, 3)));

  EXPECT_THAT(
      receiver_delegate.reports(),
      ::testing::ElementsAre(::testing::Pair(
          ::testing::ElementsAre(3), ::testing::ElementsAre(0, 1, 2, 3))));

  for (size_t l = 0; l < kLayers; ++l) {
    for (size_t sh = 0; sh < kShards; ++sh) {
      for (int b = 0; b < kBlocks; ++b) {
        const bool should_be_written = (b == 3) && (l == 0 || l == 2 || l == 3);
        const uint8_t expected =
            should_be_written ? static_cast<uint8_t>(0x20 * l + 0x04 * sh + 1)
                              : 0;
        const uint8_t* dst = receiver_delegate.block_data(b, l, sh);
        EXPECT_EQ(dst[0], expected) << l << "/" << sh << "/" << b;
        EXPECT_EQ(dst[kSlice - 1], expected) << l << "/" << sh << "/" << b;
      }
    }
  }
}

TEST_P(BlockTransportTest, PushWithoutDestinationIdsIsNotSplitByNuma) {
  constexpr size_t kSlice = 256;
  constexpr int kBlocks = 4;
  constexpr size_t kShards = 4;
  TwoNumaSenderDelegate sender_delegate(kSlice, kBlocks, /*num_layers=*/1,
                                        kShards);
  BlockShardsReceivedRecordingDelegate receiver_delegate(
      kSlice, kBlocks, /*num_layers=*/1, kShards);

  BlockTransport sender(&sender_delegate, 0);
  BlockTransport receiver(&receiver_delegate, 0);
  BindControlChannels(&sender, &sender_delegate, &receiver, &receiver_delegate);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  // Op 1 (receiver allocates): the receiver cannot pair shard subsets across
  // streams, so the push falls back to the legacy every-shard layout.
  absl::StatusOr<std::vector<int>> pushed =
      sender
          .AsyncPush({absl::StrCat("localhost:", receiver.local_port())},
                     /*src_block_ids=*/{0, 1}, /*dst_block_ids=*/{},
                     /*parallelism=*/1, MajorOrder::kLayerMajor, /*uuid=*/9,
                     /*layer_idx=*/-1)
          .Await();
  ASSERT_TRUE(pushed.ok()) << pushed.status().message();
  ASSERT_EQ(pushed->size(), 2);

  EXPECT_THAT(receiver_delegate.reports(),
              ::testing::ElementsAre(
                  ::testing::Pair(::testing::ElementsAreArray(*pushed),
                                  ::testing::ElementsAre(0, 1, 2, 3))));
}

TEST_P(BlockTransportTest, PushSplitBySourceNumaCompletesPlanDeclaredPool) {
  constexpr size_t kSlice = 256;
  constexpr int kBlocks = 4;
  constexpr size_t kShards = 4;
  constexpr uint64_t kUuid = 10;
  TwoNumaSenderDelegate sender_delegate(kSlice, kBlocks, /*num_layers=*/1,
                                        kShards);
  MockDelegate receiver_delegate(kSlice, kBlocks, /*num_layers=*/1, kShards);
  // The plan counts pushes of `parallelism` streams: one sender, P=2.
  receiver_delegate.SetPoolPushProgress(kUuid, /*expected_pushes_per_pool=*/2,
                                        /*transfer_pool_indices=*/{0});

  BlockTransport sender(&sender_delegate, 0, /*local_ips=*/{"127.0.0.1"},
                        /*parallelism=*/2);
  BlockTransport receiver(&receiver_delegate, 0);
  BindControlChannels(&sender, &sender_delegate, &receiver, &receiver_delegate);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  // The sender splits into 2 shard groups x 2 streams; the receiver must
  // fold the 4 streams back into the plan's 2 pushes and complete the pool
  // exactly once, after every stream landed.
  absl::StatusOr<std::vector<int>> pushed =
      sender
          .AsyncPush({absl::StrCat("localhost:", receiver.local_port())},
                     /*src_block_ids=*/{0, 1}, /*dst_block_ids=*/{2, 3},
                     /*parallelism=*/2, MajorOrder::kLayerMajor, kUuid,
                     /*layer_idx=*/0)
          .Await();
  ASSERT_TRUE(pushed.ok()) << pushed.status().message();
  EXPECT_EQ(receiver_delegate.pool_completion_count(), 1);
}

TEST_P(BlockTransportTest, PullNonContiguous) {
  size_t size = 1024;
  // Delegate 1 has 3 blocks capacity
  MockDelegate delegate1(size, 3);
  // Delegate 2 has 2 blocks capacity (we want to pull 2 blocks)
  MockDelegate delegate2(size, 2);

  // Populate source blocks with different patterns
  std::memset(delegate1.block_data(0), 0xAA, size);
  std::memset(delegate1.block_data(1), 0xBB, size);
  std::memset(delegate1.block_data(2), 0xCC, size);

  std::memset(delegate2.block_data(0), 0x00, size);
  std::memset(delegate2.block_data(1), 0x00, size);

  BlockTransport transport1(&delegate1, 0);
  BlockTransport transport2(&delegate2, 0);
  BindControlChannels(&transport1, &delegate1, &transport2, &delegate2);

  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  // Pull block 0 and 2 (non-contiguous) from transport1 using transport2
  // We expect they will be written to local block 0 and 1 respectively.
  auto pull_res = transport2.SyncPull(
      {absl::StrCat("localhost:", transport1.local_port())},
      /*src_block_ids=*/{0, 2},
      /*local_block_ids=*/{}, /*explicit_dst_ptrs=*/{}, /*parallelism=*/1,
      MajorOrder::kLayerMajor, /*on_block_received=*/{}, /*uuid=*/0);
  ASSERT_TRUE(pull_res.ok()) << pull_res.status().message();

  // Verify pull parity
  // Local Block 0 should have 0xAA (from remote Block 0)
  EXPECT_EQ(delegate2.block_data(0)[0], 0xAA);
  EXPECT_EQ(delegate2.block_data(0)[size - 1], 0xAA);

  // Local Block 1 should have 0xCC (from remote Block 2)
  EXPECT_EQ(delegate2.block_data(1)[0], 0xCC);
  EXPECT_EQ(delegate2.block_data(1)[size - 1], 0xCC);
}

TEST_P(BlockTransportTest,
       PullExplicitDestPtrsMultiLayerUnevenParallelism) {
  constexpr size_t kSliceSize = 16;
  constexpr int kNumBlocks = 3;
  constexpr size_t kNumLayers = 2;
  MockDelegate source(kSliceSize, kNumBlocks, kNumLayers);
  MockDelegate receiver(kSliceSize, kNumBlocks, kNumLayers);

  for (size_t layer = 0; layer < kNumLayers; ++layer) {
    for (int block = 0; block < kNumBlocks; ++block) {
      std::memset(source.block_data(block, layer),
                  static_cast<int>(0x10 + layer * 0x10 + block), kSliceSize);
    }
  }

  std::vector<uint8_t> layer0(kSliceSize * kNumBlocks, 0);
  std::vector<uint8_t> layer1(kSliceSize * kNumBlocks, 0);
  std::vector<uint8_t*> explicit_dst_ptrs = {layer0.data(), layer1.data()};

  BlockTransport source_transport(&source, 0);
  BlockTransport receiver_transport(&receiver, 0);
  BindControlChannels(&source_transport, &source, &receiver_transport,
                      &receiver);

  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  auto pull_res = receiver_transport.SyncPull(
      {absl::StrCat("localhost:", source_transport.local_port())}, {0, 1, 2},
      /*local_block_ids=*/{0, 1, 2}, explicit_dst_ptrs, /*parallelism=*/2,
      MajorOrder::kLayerMajor,
      /*on_block_received=*/{}, /*uuid=*/0);
  ASSERT_TRUE(pull_res.ok()) << pull_res.status().message();
  EXPECT_EQ(*pull_res, std::vector<int>({0, 1, 2}));

  for (int block = 0; block < kNumBlocks; ++block) {
    EXPECT_EQ(layer0[block * kSliceSize], 0x10 + block);
    EXPECT_EQ(layer0[(block + 1) * kSliceSize - 1], 0x10 + block);
    EXPECT_EQ(layer1[block * kSliceSize], 0x20 + block);
    EXPECT_EQ(layer1[(block + 1) * kSliceSize - 1], 0x20 + block);
  }
}

TEST_P(BlockTransportTest, PullRejectsOutOfBoundsRemoteBlock) {
  constexpr size_t kSliceSize = 16;
  constexpr int kNumBlocks = 1;
  MockDelegate source(kSliceSize, kNumBlocks);
  MockDelegate receiver(kSliceSize, kNumBlocks);

  BlockTransport source_transport(&source, 0);
  BlockTransport receiver_transport(&receiver, 0);
  BindControlChannels(&source_transport, &source, &receiver_transport,
                      &receiver);

  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  auto pull_res = receiver_transport.SyncPull(
      {absl::StrCat("localhost:", source_transport.local_port())},
      /*src_block_ids=*/{1},
      /*local_block_ids=*/{0}, /*explicit_dst_ptrs=*/{},
      /*parallelism=*/1, MajorOrder::kLayerMajor,
      /*on_block_received=*/{}, /*uuid=*/0);
  EXPECT_FALSE(pull_res.ok());
}

TEST_P(BlockTransportTest, PullSupportsBlockMajorOrder) {
  constexpr size_t kSliceSize = 16;
  constexpr int kNumBlocks = 2;
  constexpr size_t kNumLayers = 2;
  MockDelegate source(kSliceSize, kNumBlocks, kNumLayers);
  MockDelegate receiver(kSliceSize, kNumBlocks, kNumLayers);

  for (size_t layer = 0; layer < kNumLayers; ++layer) {
    for (int block = 0; block < kNumBlocks; ++block) {
      std::memset(source.block_data(block, layer),
                  static_cast<int>(0x10 + layer * 0x10 + block), kSliceSize);
    }
  }

  BlockTransport source_transport(&source, 0);
  BlockTransport receiver_transport(&receiver, 0);
  BindControlChannels(&source_transport, &source, &receiver_transport,
                      &receiver);

  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  auto pull_res = receiver_transport.SyncPull(
      {absl::StrCat("localhost:", source_transport.local_port())},
      /*src_block_ids=*/{0, 1},
      /*local_block_ids=*/{0, 1}, /*explicit_dst_ptrs=*/{},
      /*parallelism=*/1, MajorOrder::kBlockMajor,
      /*on_block_received=*/{}, /*uuid=*/0);
  ASSERT_TRUE(pull_res.ok()) << pull_res.status().message();

  for (int block = 0; block < kNumBlocks; ++block) {
    EXPECT_EQ(receiver.block_data(block, 0)[0], 0x10 + block);
    EXPECT_EQ(receiver.block_data(block, 1)[0], 0x20 + block);
  }

  EXPECT_EQ(source.wait_events(),
            (std::vector<std::tuple<size_t, size_t, int>>{
                std::make_tuple(0, 0, 0),
                std::make_tuple(1, 0, 0),
                std::make_tuple(0, 0, 1),
                std::make_tuple(1, 0, 1),
            }));
}

TEST_P(BlockTransportTest, SamePeerFanoutFiltersEachDestinationStream) {
  SamePeerFanoutDelegate sender;
  MockDelegate receiver(/*slice_size=*/64, /*max_blocks=*/4);
  for (int page = 0; page < 4; ++page) {
    std::memset(sender.data() + page * 64, 0x31 + page, 64);
  }

  BlockTransport sender_transport(&sender, 0);
  BlockTransport receiver_transport(&receiver, 0);
  BindControlChannels(&sender_transport, &sender, &receiver_transport,
                      &receiver);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  auto result =
      sender_transport
          .AsyncPush(
              {absl::StrCat("localhost:", receiver_transport.local_port())},
              /*src_block_ids=*/{0, 0, 0, 0},
              /*dst_block_ids=*/{0, 1, 2, 3}, /*parallelism=*/4,
              MajorOrder::kLayerMajor, /*uuid=*/901, /*layer_idx=*/0)
          .Await();

  ASSERT_TRUE(result.ok()) << result.status();
  ASSERT_EQ(*result, std::vector<int>({0, 1, 2, 3}));
  for (int page = 0; page < 4; ++page) {
    EXPECT_TRUE(
        std::all_of(receiver.block_data(page), receiver.block_data(page) + 64,
                    [page](uint8_t byte) { return byte == 0x31 + page; }));
  }
}

TEST_P(BlockTransportTest, LayerCompletesOnlyAfterEveryDeclaredSender) {
  constexpr uint64_t kUuid = 905;
  constexpr size_t kSliceSize = 32;
  constexpr size_t kNumLayers = 2;
  NodeDelegate sender_a(/*node_id=*/0, kSliceSize, /*max_blocks=*/1,
                        kNumLayers);
  NodeDelegate sender_b(/*node_id=*/1, kSliceSize, /*max_blocks=*/1,
                        kNumLayers);
  MultiSenderReceiverDelegate receiver(kSliceSize, /*max_blocks=*/1,
                                       kNumLayers);
  receiver.ExpectSenders(kUuid, /*senders=*/2);

  BlockTransport a_transport(&sender_a, 0);
  BlockTransport b_transport(&sender_b, 0);
  BlockTransport receiver_transport(&receiver, 0);
  const std::string peer =
      absl::StrCat("localhost:", receiver_transport.local_port());
  auto ch_recv = StartControlServer(&receiver_transport);
  sender_a.SetPeerChannel(peer, ch_recv);
  sender_b.SetPeerChannel(peer, ch_recv);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  auto push_layer = [&](BlockTransport& transport, int layer_idx) {
    return transport
        .AsyncPush({peer}, /*src_block_ids=*/{0},
                   /*dst_block_ids=*/{0}, /*parallelism=*/1,
                   MajorOrder::kLayerMajor, kUuid, layer_idx)
        .Await();
  };

  // One sender's full push of a layer must not complete it.
  ASSERT_TRUE(push_layer(a_transport, 0).ok());
  EXPECT_EQ(receiver.layer_completion_count(), 0);
  ASSERT_TRUE(push_layer(b_transport, 0).ok());
  EXPECT_EQ(receiver.layer_completion_count(), 1);

  // Arrival order across senders does not matter.
  ASSERT_TRUE(push_layer(b_transport, 1).ok());
  EXPECT_EQ(receiver.layer_completion_count(), 1);
  ASSERT_TRUE(push_layer(a_transport, 1).ok());
  EXPECT_EQ(receiver.layer_completion_count(), 2);

  // Every layer completed, so the uuid's progress retired and can be reused.
  ASSERT_TRUE(push_layer(a_transport, 0).ok());
  EXPECT_EQ(receiver.layer_completion_count(), 2);
  ASSERT_TRUE(push_layer(b_transport, 0).ok());
  EXPECT_EQ(receiver.layer_completion_count(), 3);
}

TEST_P(BlockTransportTest, DeclaredSendersEachCompleteTheirOwnParallelism) {
  constexpr uint64_t kUuid = 906;
  constexpr size_t kSliceSize = 32;
  NodeDelegate sender_a(/*node_id=*/0, kSliceSize, /*max_blocks=*/2,
                        /*num_layers=*/1);
  NodeDelegate sender_b(/*node_id=*/1, kSliceSize, /*max_blocks=*/2,
                        /*num_layers=*/1);
  MultiSenderReceiverDelegate receiver(kSliceSize, /*max_blocks=*/2,
                                       /*num_layers=*/1);
  receiver.ExpectSenders(kUuid, /*senders=*/2);

  BlockTransport a_transport(&sender_a, 0);
  BlockTransport b_transport(&sender_b, 0);
  BlockTransport receiver_transport(&receiver, 0);
  const std::string peer =
      absl::StrCat("localhost:", receiver_transport.local_port());
  auto ch_recv = StartControlServer(&receiver_transport);
  sender_a.SetPeerChannel(peer, ch_recv);
  sender_b.SetPeerChannel(peer, ch_recv);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  // Sender A splits its two blocks over two streams; sender B uses one.
  ASSERT_TRUE(a_transport
                  .AsyncPush({peer}, /*src_block_ids=*/{0, 1},
                             /*dst_block_ids=*/{0, 1}, /*parallelism=*/2,
                             MajorOrder::kLayerMajor, kUuid, /*layer_idx=*/0)
                  .Await()
                  .ok());
  EXPECT_EQ(receiver.layer_completion_count(), 0);
  ASSERT_TRUE(b_transport
                  .AsyncPush({peer}, /*src_block_ids=*/{0, 1},
                             /*dst_block_ids=*/{0, 1}, /*parallelism=*/1,
                             MajorOrder::kLayerMajor, kUuid, /*layer_idx=*/0)
                  .Await()
                  .ok());
  EXPECT_EQ(receiver.layer_completion_count(), 1);
}

TEST_P(BlockTransportTest, SenderOverDeliveryIsRejected) {
  constexpr uint64_t kUuid = 908;
  constexpr size_t kSliceSize = 32;
  constexpr size_t kNumLayers = 2;
  NodeDelegate sender_a(/*node_id=*/0, kSliceSize, /*max_blocks=*/1,
                        kNumLayers);
  NodeDelegate sender_b(/*node_id=*/1, kSliceSize, /*max_blocks=*/1,
                        kNumLayers);
  MultiSenderReceiverDelegate receiver(kSliceSize, /*max_blocks=*/1,
                                       kNumLayers);
  receiver.ExpectSenders(kUuid, /*senders=*/2);

  BlockTransport a_transport(&sender_a, 0);
  BlockTransport b_transport(&sender_b, 0);
  BlockTransport receiver_transport(&receiver, 0);
  const std::string peer =
      absl::StrCat("localhost:", receiver_transport.local_port());
  auto ch_recv = StartControlServer(&receiver_transport);
  sender_a.SetPeerChannel(peer, ch_recv);
  sender_b.SetPeerChannel(peer, ch_recv);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  auto push_layer = [&](BlockTransport& transport, int layer_idx) {
    return transport
        .AsyncPush({peer}, /*src_block_ids=*/{0},
                   /*dst_block_ids=*/{0}, /*parallelism=*/1,
                   MajorOrder::kLayerMajor, kUuid, layer_idx)
        .Await();
  };

  ASSERT_TRUE(push_layer(a_transport, 0).ok());
  ASSERT_TRUE(push_layer(b_transport, 0).ok());
  EXPECT_EQ(receiver.layer_completion_count(), 1);

  // Layer 1 is still open, so the uuid's progress is live: a second stream
  // from sender A for layer 0 exceeds the one stream it declared.
  EXPECT_FALSE(push_layer(a_transport, 0).ok());
  EXPECT_EQ(receiver.layer_completion_count(), 1);
}

TEST_P(BlockTransportTest, SenderChangingDeclaredStreamCountIsRejected) {
  constexpr uint64_t kUuid = 909;
  constexpr size_t kSliceSize = 32;
  NodeDelegate sender_a(/*node_id=*/0, kSliceSize, /*max_blocks=*/2,
                        /*num_layers=*/1);
  MultiSenderReceiverDelegate receiver(kSliceSize, /*max_blocks=*/2,
                                       /*num_layers=*/1);
  receiver.ExpectSenders(kUuid, /*senders=*/2);

  BlockTransport a_transport(&sender_a, 0);
  BlockTransport receiver_transport(&receiver, 0);
  const std::string peer =
      absl::StrCat("localhost:", receiver_transport.local_port());
  auto ch_recv = StartControlServer(&receiver_transport);
  sender_a.SetPeerChannel(peer, ch_recv);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  // Sender A declares one stream for the array ...
  ASSERT_TRUE(a_transport
                  .AsyncPush({peer}, /*src_block_ids=*/{0},
                             /*dst_block_ids=*/{0}, /*parallelism=*/1,
                             MajorOrder::kLayerMajor, kUuid, /*layer_idx=*/0)
                  .Await()
                  .ok());
  EXPECT_EQ(receiver.layer_completion_count(), 0);
  // ... and then pushes the same array again declaring two.
  EXPECT_FALSE(a_transport
                   .AsyncPush({peer}, /*src_block_ids=*/{0, 1},
                              /*dst_block_ids=*/{0, 1}, /*parallelism=*/2,
                              MajorOrder::kLayerMajor, kUuid, /*layer_idx=*/0)
                   .Await()
                   .ok());
  EXPECT_EQ(receiver.layer_completion_count(), 0);
}

TEST_P(BlockTransportTest, UndeclaredUuidKeepsHeaderDeclaredCompletion) {
  constexpr uint64_t kUuid = 907;
  constexpr size_t kSliceSize = 32;
  NodeDelegate sender_a(/*node_id=*/0, kSliceSize, /*max_blocks=*/1,
                        /*num_layers=*/1);
  NodeDelegate sender_b(/*node_id=*/1, kSliceSize, /*max_blocks=*/1,
                        /*num_layers=*/1);
  MultiSenderReceiverDelegate receiver(kSliceSize, /*max_blocks=*/1,
                                       /*num_layers=*/1);
  receiver.ExpectSenders(/*uuid=*/kUuid + 1, /*senders=*/2);

  BlockTransport a_transport(&sender_a, 0);
  BlockTransport b_transport(&sender_b, 0);
  BlockTransport receiver_transport(&receiver, 0);
  const std::string peer =
      absl::StrCat("localhost:", receiver_transport.local_port());
  auto ch_recv = StartControlServer(&receiver_transport);
  sender_a.SetPeerChannel(peer, ch_recv);
  sender_b.SetPeerChannel(peer, ch_recv);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  auto push = [&](BlockTransport& transport) {
    return transport
        .AsyncPush({peer}, /*src_block_ids=*/{0},
                   /*dst_block_ids=*/{0}, /*parallelism=*/1,
                   MajorOrder::kLayerMajor, kUuid,
                   /*layer_idx=*/0)
        .Await();
  };

  // Without a declared sender count each push completes the layer by itself.
  ASSERT_TRUE(push(a_transport).ok());
  EXPECT_EQ(receiver.layer_completion_count(), 1);
  ASSERT_TRUE(push(b_transport).ok());
  EXPECT_EQ(receiver.layer_completion_count(), 2);
}

TEST_P(BlockTransportTest, ForgetPushProgressAllowsUuidReuse) {
  constexpr uint64_t kUuid = 902;
  MockDelegate sender(/*slice_size=*/32, /*max_blocks=*/1,
                      /*num_layers=*/2);
  MockDelegate receiver(/*slice_size=*/32, /*max_blocks=*/1,
                        /*num_layers=*/2);
  BlockTransport sender_transport(&sender, 0);
  BlockTransport receiver_transport(&receiver, 0);
  BindControlChannels(&sender_transport, &sender, &receiver_transport,
                      &receiver);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  auto push_layer = [&](int layer_idx) {
    return sender_transport
        .AsyncPush(
            {absl::StrCat("localhost:", receiver_transport.local_port())},
            /*src_block_ids=*/{0}, /*dst_block_ids=*/{0},
            /*parallelism=*/1, MajorOrder::kLayerMajor, kUuid, layer_idx)
        .Await();
  };

  ASSERT_TRUE(push_layer(0).ok());
  EXPECT_EQ(receiver.layer_completion_count(), 1);
  receiver_transport.ForgetPushProgress(kUuid);
  ASSERT_TRUE(push_layer(0).ok());
  EXPECT_EQ(receiver.layer_completion_count(), 2);

  // Finishing every layer retires progress automatically, so the same UUID
  // starts clean even without an explicit ForgetPushProgress call.
  ASSERT_TRUE(push_layer(1).ok());
  EXPECT_EQ(receiver.layer_completion_count(), 3);
  ASSERT_TRUE(push_layer(0).ok());
  EXPECT_EQ(receiver.layer_completion_count(), 4);
}

TEST_P(BlockTransportTest,
       PoolProgressWaitsForEveryStreamOfEveryDeclaredPoolAndRetires) {
  constexpr uint64_t kUuid = 903;
  MockDelegate sender(/*slice_size=*/32, /*max_blocks=*/1,
                      /*num_layers=*/2);
  MockDelegate receiver(/*slice_size=*/32, /*max_blocks=*/1,
                        /*num_layers=*/2);
  receiver.SetPoolPushProgress(kUuid, /*expected_pushes_per_pool=*/2,
                               /*transfer_pool_indices=*/{0, 1});
  BlockTransport sender_transport(&sender, 0);
  BlockTransport receiver_transport(&receiver, 0);
  BindControlChannels(&sender_transport, &sender, &receiver_transport,
                      &receiver);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  auto push_pool = [&](int pool_idx) {
    return sender_transport
        .AsyncPush(
            {absl::StrCat("localhost:", receiver_transport.local_port())},
            /*src_block_ids=*/{0}, /*dst_block_ids=*/{0},
            /*parallelism=*/1, MajorOrder::kLayerMajor, kUuid, pool_idx)
        .Await();
  };

  ASSERT_TRUE(push_pool(0).ok());
  ASSERT_TRUE(push_pool(1).ok());
  EXPECT_EQ(receiver.pool_completion_count(), 0);
  EXPECT_EQ(receiver.layer_completion_count(), 0);

  ASSERT_TRUE(push_pool(0).ok());
  EXPECT_EQ(receiver.pool_completion_count(), 1);
  ASSERT_TRUE(push_pool(1).ok());
  EXPECT_EQ(receiver.pool_completion_count(), 2);

  // Completing the final declared pool retires all progress for the uuid. The
  // same UUID starts a fresh generation without an explicit Forget call.
  ASSERT_TRUE(push_pool(0).ok());
  EXPECT_EQ(receiver.pool_completion_count(), 2);
  ASSERT_TRUE(push_pool(0).ok());
  EXPECT_EQ(receiver.pool_completion_count(), 3);
}

TEST_P(BlockTransportTest, ForgetPushProgressResetsPartialPoolGeneration) {
  constexpr uint64_t kUuid = 904;
  MockDelegate sender(/*slice_size=*/32);
  MockDelegate receiver(/*slice_size=*/32);
  receiver.SetPoolPushProgress(kUuid, /*expected_pushes_per_pool=*/2,
                               /*transfer_pool_indices=*/{0});
  BlockTransport sender_transport(&sender, 0);
  BlockTransport receiver_transport(&receiver, 0);
  BindControlChannels(&sender_transport, &sender, &receiver_transport,
                      &receiver);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  auto push_once = [&]() {
    return sender_transport
        .AsyncPush(
            {absl::StrCat("localhost:", receiver_transport.local_port())},
            /*src_block_ids=*/{0}, /*dst_block_ids=*/{0},
            /*parallelism=*/1, MajorOrder::kLayerMajor, kUuid, /*layer_idx=*/0)
        .Await();
  };

  ASSERT_TRUE(push_once().ok());
  EXPECT_EQ(receiver.pool_completion_count(), 0);
  receiver_transport.ForgetPushProgress(kUuid);
  ASSERT_TRUE(push_once().ok());
  EXPECT_EQ(receiver.pool_completion_count(), 0);
  ASSERT_TRUE(push_once().ok());
  EXPECT_EQ(receiver.pool_completion_count(), 1);
}

// TODO(yongx): re-enable this test.
#if 0
class MockBlockTransport : public BlockTransport {
 public:
  struct CallRecord {
    std::string peer;
    std::string local_ip;
  };

  MockBlockTransport(BlockTransportDelegate* delegate, int local_port,
                     const std::vector<std::string>& local_ips)
      : BlockTransport(delegate, local_port, local_ips) {}

  absl::StatusOr<int> BorrowConnection(absl::string_view peer,
                                       absl::string_view local_ip) override {
    absl::MutexLock lock(mock_mu_);
    acquire_calls_.push_back({std::string(peer), std::string(local_ip)});
    return absl::InternalError("mock_connection_halt");
  }

  std::vector<CallRecord> acquire_calls() {
    absl::MutexLock lock(mock_mu_);
    return acquire_calls_;
  }

 private:
  absl::Mutex mock_mu_;
  std::vector<CallRecord> acquire_calls_ ABSL_GUARDED_BY(mock_mu_);
};

TEST_P(BlockTransportTest, RoundRobinDistribution) {
  constexpr size_t kSliceSize = 16;
  MockDelegate delegate(kSliceSize);

  std::vector<std::string> local_ips = {"10.0.0.1", "10.0.0.2"};
  std::vector<PeerEndpoint> peers = {"10.0.0.3:1234", "10.0.0.4:1234",
                                     "10.0.0.5:1234"};

  MockBlockTransport transport(&delegate, 0, local_ips);

  std::vector<int> src_blocks = {0, 1, 2, 3, 4, 5};
  auto res = transport.AsyncPush(peers, src_blocks, /*dst_block_ids=*/{},
                                /*parallelism=*/6, MajorOrder::kLayerMajor,
                                /*uuid=*/0, /*layer_idx=*/-1).Await();

  EXPECT_FALSE(res.ok());
  EXPECT_EQ(res.status().message(), "mock_connection_halt");

  auto calls = transport.acquire_calls();
  ASSERT_EQ(calls.size(), 6);

  std::vector<MockBlockTransport::CallRecord> expected = {
      {"10.0.0.3:1234", "10.0.0.1"}, {"10.0.0.4:1234", "10.0.0.2"},
      {"10.0.0.5:1234", "10.0.0.1"}, {"10.0.0.3:1234", "10.0.0.2"},
      {"10.0.0.4:1234", "10.0.0.1"}, {"10.0.0.5:1234", "10.0.0.2"}};

  auto compare = [](const MockBlockTransport::CallRecord& a,
                    const MockBlockTransport::CallRecord& b) {
    if (a.peer != b.peer) return a.peer < b.peer;
    return a.local_ip < b.local_ip;
  };

  std::sort(calls.begin(), calls.end(), compare);
  std::sort(expected.begin(), expected.end(), compare);

  for (size_t i = 0; i < 6; ++i) {
    EXPECT_EQ(calls[i].peer, expected[i].peer);
    EXPECT_EQ(calls[i].local_ip, expected[i].local_ip);
  }
}
#endif

TEST_P(BlockTransportTest, SentBytesTelemetryIncrementedOnPushAndPull) {
  ScopedPrometheusBackend scoped_telemetry;

  constexpr size_t kSize = 1024;
  MockDelegate delegate1(kSize);
  MockDelegate delegate2(kSize);

  std::memset(delegate1.data(), 0xAB, kSize);
  std::memset(delegate2.data(), 0x00, kSize);

  BlockTransport transport1(&delegate1, 0);
  BlockTransport transport2(&delegate2, 0);
  BindControlChannels(&transport1, &delegate1, &transport2, &delegate2);

  auto push_res =
      transport1
          .AsyncPush({absl::StrCat("localhost:", transport2.local_port())},
                     /*src_block_ids=*/{0}, /*dst_block_ids=*/{},
                     /*parallelism=*/1, MajorOrder::kLayerMajor, /*uuid=*/0,
                     /*layer_idx=*/-1)
          .Await();
  ABSL_ASSERT_OK(push_res);

  constexpr absl::string_view kExpectedPushMetric =
      "tpu_raiden_sent_bytes_total{direction=\"push\",dst_ip=\"unknown\","
      "src_ip=\"unknown\"} 1024";
  const std::string snapshot1 = WaitForMetricSnapshot(kExpectedPushMetric);
  EXPECT_THAT(snapshot1, HasSubstr(kExpectedPushMetric));

  TF_ASSERT_OK_AND_ASSIGN(
      auto pull_res,
      transport2.SyncPull({absl::StrCat("localhost:", transport1.local_port())},
                          /*src_block_ids=*/{0},
                          /*local_block_ids=*/{}, /*explicit_dst_ptrs=*/{},
                          /*parallelism=*/1, MajorOrder::kLayerMajor,
                          /*on_block_received=*/{}, /*uuid=*/0));

  constexpr absl::string_view kExpectedPullResponsePrefix =
      "tpu_raiden_sent_bytes_total{direction=\"pull_response\",";
  const std::string snapshot2 =
      WaitForMetricSnapshot(kExpectedPullResponsePrefix);
  EXPECT_THAT(
      snapshot2,
      AnyOf(HasSubstr("tpu_raiden_sent_bytes_total{direction=\"pull_response\","
                      "dst_ip=\"::1\",src_ip=\"unknown\"} 1024"),
            HasSubstr("tpu_raiden_sent_bytes_total{direction=\"pull_response\","
                      "dst_ip=\"127.0.0.1\",src_ip=\"unknown\"} 1024")));
}

TEST_P(BlockTransportTest, ReceivedBytesTelemetryIncrementedOnPushAndPull) {
  ScopedPrometheusBackend scoped_telemetry;

  constexpr size_t kSize = 1024;
  MockDelegate delegate1(kSize);
  MockDelegate delegate2(kSize);

  std::memset(delegate1.data(), 0xAB, kSize);
  std::memset(delegate2.data(), 0x00, kSize);

  BlockTransport transport1(&delegate1, 0);
  BlockTransport transport2(&delegate2, 0);
  BindControlChannels(&transport1, &delegate1, &transport2, &delegate2);

  auto push_res =
      transport1
          .AsyncPush({absl::StrCat("localhost:", transport2.local_port())},
                     /*src_block_ids=*/{0}, /*dst_block_ids=*/{},
                     /*parallelism=*/1, MajorOrder::kLayerMajor, /*uuid=*/0,
                     /*layer_idx=*/-1)
          .Await();
  ABSL_ASSERT_OK(push_res);

  constexpr absl::string_view kExpectedPushMetric =
      "tpu_raiden_received_bytes_total{direction=\"push\"} 1024";
  const std::string snapshot1 = WaitForMetricSnapshot(kExpectedPushMetric);
  EXPECT_THAT(snapshot1, HasSubstr(kExpectedPushMetric));
  EXPECT_THAT(snapshot1, Not(HasSubstr("direction=\"pull_response\"")));

  auto pull_res =
      transport2.SyncPull({absl::StrCat("localhost:", transport1.local_port())},
                          /*src_block_ids=*/{0},
                          /*local_block_ids=*/{}, /*explicit_dst_ptrs=*/{},
                          /*parallelism=*/1, MajorOrder::kLayerMajor,
                          /*on_block_received=*/{}, /*uuid=*/0);
  ABSL_ASSERT_OK(pull_res);

  constexpr absl::string_view kExpectedPullResponseMetric =
      "tpu_raiden_received_bytes_total{direction=\"pull_response\"} 1024";
  const std::string snapshot2 =
      WaitForMetricSnapshot(kExpectedPullResponseMetric);
  EXPECT_THAT(
      snapshot2,
      HasSubstr("tpu_raiden_received_bytes_total{direction=\"push\"} 1024"));
  EXPECT_THAT(snapshot2, HasSubstr(kExpectedPullResponseMetric));
}

TEST_P(BlockTransportTest, TransferFailuresTelemetryPushValidationFailures) {
  ScopedPrometheusBackend scoped_telemetry;

  constexpr size_t kSize = 1024;
  MockDelegate delegate(kSize);
  BlockTransport transport(&delegate, 0);

  // 1. Empty block list (memory error)
  absl::StatusOr<std::vector<int>> res1 =
      transport
          .AsyncPush({"localhost:1234"}, /*src_block_ids=*/{},
                     /*dst_block_ids=*/{},
                     /*parallelism=*/1, MajorOrder::kLayerMajor, /*uuid=*/0,
                     /*layer_idx=*/-1)
          .Await();
  EXPECT_THAT(res1, StatusIs(absl::StatusCode::kInvalidArgument));

  constexpr absl::string_view kExpectedError1 =
      "tpu_raiden_transfer_failures_total{direction=\"push\","
      "error_code=\"INVALID_ARGUMENT\"} 1";
  EXPECT_THAT(WaitForMetricSnapshot(kExpectedError1),
              HasSubstr(kExpectedError1));

  // 2. Empty peers list (memory error)
  absl::StatusOr<std::vector<int>> res2 =
      transport
          .AsyncPush(
              /*peers=*/{}, /*src_block_ids=*/{0}, /*dst_block_ids=*/{},
              /*parallelism=*/1, MajorOrder::kLayerMajor, /*uuid=*/0,
              /*layer_idx=*/-1)
          .Await();
  EXPECT_THAT(res2, StatusIs(absl::StatusCode::kInvalidArgument));

  constexpr absl::string_view kExpectedError2 =
      "tpu_raiden_transfer_failures_total{direction=\"push\","
      "error_code=\"INVALID_ARGUMENT\"} 2";
  EXPECT_THAT(WaitForMetricSnapshot(kExpectedError2),
              HasSubstr(kExpectedError2));

  // 3. Invalid parallelism (P <= 0)
  absl::StatusOr<std::vector<int>> res3 =
      transport
          .AsyncPush({"localhost:1234"}, /*src_block_ids=*/{0},
                     /*dst_block_ids=*/{},
                     /*parallelism=*/0, MajorOrder::kLayerMajor, /*uuid=*/0,
                     /*layer_idx=*/-1)
          .Await();
  EXPECT_THAT(res3, StatusIs(absl::StatusCode::kInvalidArgument));

  constexpr absl::string_view kExpectedError3 =
      "tpu_raiden_transfer_failures_total{direction=\"push\","
      "error_code=\"INVALID_ARGUMENT\"} 3";
  EXPECT_THAT(WaitForMetricSnapshot(kExpectedError3),
              HasSubstr(kExpectedError3));
}

TEST_P(BlockTransportTest, TransferFailuresTelemetryPushTransferFailure) {
  ScopedPrometheusBackend scoped_telemetry;

  constexpr size_t kSize = 1024;
  MockDelegate delegate(kSize);
  delegate.SetPeerChannel(
      "localhost:1",
      grpc::CreateChannel("localhost:1", grpc::InsecureChannelCredentials()));
  BlockTransport transport(&delegate, 0);

  absl::StatusOr<std::vector<int>> res =
      transport
          .AsyncPush({"localhost:1"}, /*src_block_ids=*/{0},
                     /*dst_block_ids=*/{},
                     /*parallelism=*/1, MajorOrder::kLayerMajor, /*uuid=*/0,
                     /*layer_idx=*/-1)
          .Await();
  EXPECT_THAT(res, StatusIs(absl::StatusCode::kUnavailable));

  constexpr absl::string_view kExpectedError =
      "tpu_raiden_transfer_failures_total{direction=\"push\","
      "error_code=\"UNAVAILABLE\"} 1";
  EXPECT_THAT(WaitForMetricSnapshot(kExpectedError), HasSubstr(kExpectedError));
}

TEST_P(BlockTransportTest,
       TransferFailuresTelemetryPushBufferAndPushBuffers) {
  ScopedPrometheusBackend scoped_telemetry;

  constexpr size_t kSize = 1024;
  MockDelegate delegate(kSize);
  delegate.SetPeerChannel(
      "localhost:1",
      grpc::CreateChannel("localhost:1", grpc::InsecureChannelCredentials()));
  BlockTransport transport(&delegate, 0);

  // PushBuffer failure to non-existent peer
  uint8_t dummy_data[64] = {0};
  absl::Status status1 = transport.PushBuffer(
      "localhost:1", /*buffer_id=*/0, /*dst_shard_idx=*/0,
      /*dst_offset_bytes=*/0, dummy_data, sizeof(dummy_data));
  EXPECT_THAT(status1, StatusIs(absl::StatusCode::kUnavailable));

  constexpr absl::string_view kExpectedError1 =
      "tpu_raiden_weight_sync_transfer_failures_total{direction=\"push\","
      "error_code=\"UNAVAILABLE\"} 1";
  EXPECT_THAT(WaitForMetricSnapshot(kExpectedError1),
              HasSubstr(kExpectedError1));

  // PushBuffers failure with unreachable peer
  BufferPushTask task = {
      .peer = "localhost:1",
      .buffer_id = 0,
      .dst_shard_idx = 0,
      .dst_offset_bytes = 0,
      .data_ptr = dummy_data,
      .size_bytes = sizeof(dummy_data),
  };
  absl::Status status2 = transport.PushBuffers({task}, /*parallelism=*/1, 0);
  EXPECT_THAT(status2, StatusIs(absl::StatusCode::kUnavailable));

  constexpr absl::string_view kExpectedError2 =
      "tpu_raiden_weight_sync_transfer_failures_total{direction=\"push\","
      "error_code=\"UNAVAILABLE\"} 2";
  EXPECT_THAT(WaitForMetricSnapshot(kExpectedError2),
              HasSubstr(kExpectedError2));
}

TEST_P(BlockTransportTest, TransferFailuresTelemetryPullValidationFailures) {
  ScopedPrometheusBackend scoped_telemetry;

  constexpr size_t kSize = 1024;
  MockDelegate delegate(kSize);
  BlockTransport transport(&delegate, 0);

  // 1. Empty block list
  absl::StatusOr<std::vector<int>> res1 = transport.SyncPull(
      {"localhost:1234"}, /*src_block_ids=*/{},
      /*local_block_ids=*/{}, /*explicit_dst_ptrs=*/{}, /*parallelism=*/1,
      MajorOrder::kLayerMajor, /*on_block_received=*/{}, /*uuid=*/0);
  EXPECT_THAT(res1, StatusIs(absl::StatusCode::kInvalidArgument));

  constexpr absl::string_view kExpectedError1 =
      "tpu_raiden_transfer_failures_total{direction=\"pull\","
      "error_code=\"INVALID_ARGUMENT\"} 1";
  EXPECT_THAT(WaitForMetricSnapshot(kExpectedError1),
              HasSubstr(kExpectedError1));

  // 2. Empty peers
  absl::StatusOr<std::vector<int>> res2 = transport.SyncPull(
      /*peers=*/{}, /*src_block_ids=*/{0},
      /*local_block_ids=*/{}, /*explicit_dst_ptrs=*/{}, /*parallelism=*/1,
      MajorOrder::kLayerMajor, /*on_block_received=*/{}, /*uuid=*/0);
  EXPECT_THAT(res2, StatusIs(absl::StatusCode::kInvalidArgument));

  constexpr absl::string_view kExpectedError2 =
      "tpu_raiden_transfer_failures_total{direction=\"pull\","
      "error_code=\"INVALID_ARGUMENT\"} 2";
  EXPECT_THAT(WaitForMetricSnapshot(kExpectedError2),
              HasSubstr(kExpectedError2));

  // 3. Invalid parallelism (P <= 0)
  absl::StatusOr<std::vector<int>> res3 = transport.SyncPull(
      {"localhost:1234"}, /*src_block_ids=*/{0},
      /*local_block_ids=*/{}, /*explicit_dst_ptrs=*/{}, /*parallelism=*/0,
      MajorOrder::kLayerMajor, /*on_block_received=*/{}, /*uuid=*/0);
  EXPECT_THAT(res3, StatusIs(absl::StatusCode::kInvalidArgument));

  constexpr absl::string_view kExpectedError3 =
      "tpu_raiden_transfer_failures_total{direction=\"pull\","
      "error_code=\"INVALID_ARGUMENT\"} 3";
  EXPECT_THAT(WaitForMetricSnapshot(kExpectedError3),
              HasSubstr(kExpectedError3));

  // 4. explicit_dst_ptrs size mismatch
  uint8_t dummy_dst[16] = {0};
  absl::StatusOr<std::vector<int>> res4 = transport.SyncPull(
      {"localhost:1234"}, /*src_block_ids=*/{0},
      /*local_block_ids=*/{}, /*explicit_dst_ptrs=*/{dummy_dst, dummy_dst},
      /*parallelism=*/1, MajorOrder::kLayerMajor, /*on_block_received=*/{},
      /*uuid=*/0);
  EXPECT_THAT(res4, StatusIs(absl::StatusCode::kInvalidArgument));

  constexpr absl::string_view kExpectedError4 =
      "tpu_raiden_transfer_failures_total{direction=\"pull\","
      "error_code=\"INVALID_ARGUMENT\"} 4";
  EXPECT_THAT(WaitForMetricSnapshot(kExpectedError4),
              HasSubstr(kExpectedError4));

  // 5. local_block_ids size mismatch
  absl::StatusOr<std::vector<int>> res5 = transport.SyncPull(
      {"localhost:1234"}, /*src_block_ids=*/{0},
      /*local_block_ids=*/{0, 1}, /*explicit_dst_ptrs=*/{},
      /*parallelism=*/1, MajorOrder::kLayerMajor, /*on_block_received=*/{},
      /*uuid=*/0);
  EXPECT_THAT(res5, StatusIs(absl::StatusCode::kInvalidArgument));

  constexpr absl::string_view kExpectedError5 =
      "tpu_raiden_transfer_failures_total{direction=\"pull\","
      "error_code=\"INVALID_ARGUMENT\"} 5";
  EXPECT_THAT(WaitForMetricSnapshot(kExpectedError5),
              HasSubstr(kExpectedError5));
}

TEST_P(BlockTransportTest, TransferFailuresTelemetryPullTransferFailure) {
  ScopedPrometheusBackend scoped_telemetry;

  constexpr size_t kSliceSize = 16;
  constexpr int kNumBlocks = 1;
  MockDelegate source(kSliceSize, kNumBlocks);
  MockDelegate receiver(kSliceSize, kNumBlocks);

  BlockTransport source_transport(&source, 0);
  BlockTransport receiver_transport(&receiver, 0);
  BindControlChannels(&source_transport, &source, &receiver_transport,
                      &receiver);

  absl::StatusOr<std::vector<int>> pull_res = receiver_transport.SyncPull(
      {absl::StrCat("localhost:", source_transport.local_port())},
      /*src_block_ids=*/{1},
      /*local_block_ids=*/{0}, /*explicit_dst_ptrs=*/{},
      /*parallelism=*/1, MajorOrder::kLayerMajor,
      /*on_block_received=*/{}, /*uuid=*/0);
  EXPECT_FALSE(pull_res.ok());

  constexpr absl::string_view kExpectedError =
      "tpu_raiden_transfer_failures_total{direction=\"pull\",";
  EXPECT_THAT(WaitForMetricSnapshot(kExpectedError), HasSubstr(kExpectedError));
}

TEST_P(BlockTransportTest, NoTransferFailuresTelemetryOnSuccess) {
  ScopedPrometheusBackend scoped_telemetry;

  constexpr size_t kSize = 1024;
  MockDelegate delegate1(kSize);
  MockDelegate delegate2(kSize);

  std::memset(delegate1.data(), 0xAB, kSize);
  std::memset(delegate2.data(), 0x00, kSize);

  BlockTransport transport1(&delegate1, 0);
  BlockTransport transport2(&delegate2, 0);
  BindControlChannels(&transport1, &delegate1, &transport2, &delegate2);

  ABSL_ASSERT_OK(
      transport1
          .AsyncPush({absl::StrCat("localhost:", transport2.local_port())},
                     /*src_block_ids=*/{0},
                     /*dst_block_ids=*/{},
                     /*parallelism=*/1, MajorOrder::kLayerMajor,
                     /*uuid=*/0, /*layer_idx=*/-1)
          .Await());

  ABSL_ASSERT_OK(
      transport2.SyncPull({absl::StrCat("localhost:", transport1.local_port())},
                          /*src_block_ids=*/{0},
                          /*local_block_ids=*/{},
                          /*explicit_dst_ptrs=*/{},
                          /*parallelism=*/1, MajorOrder::kLayerMajor,
                          /*on_block_received=*/{}, /*uuid=*/0));

  constexpr absl::string_view kNotExpectedError =
      "tpu_raiden_transfer_failures_total{";
  EXPECT_THAT(WaitForMetricSnapshot(kNotExpectedError),
              Not(HasSubstr(kNotExpectedError)));
}

TEST_P(BlockTransportTest, MultiShardPushBlockMajor) {
  constexpr size_t kBlockSize = 256;
  constexpr int kNumBlocks = 3;
  constexpr size_t kNumLayers = 2;
  constexpr size_t kNumShards = 2;

  MockDelegate sender_delegate(kBlockSize, kNumBlocks, kNumLayers, kNumShards);
  MockDelegate receiver_delegate(kBlockSize, kNumBlocks, kNumLayers,
                                 kNumShards);

  for (size_t l = 0; l < kNumLayers; ++l) {
    for (size_t sh = 0; sh < kNumShards; ++sh) {
      for (int b = 0; b < kNumBlocks; ++b) {
        std::memset(sender_delegate.block_data(b, l, sh),
                    static_cast<int>(0x10 + l * 0x20 + sh * 0x08 + b),
                    kBlockSize);
        std::memset(receiver_delegate.block_data(b, l, sh), 0, kBlockSize);
      }
    }
  }

  BlockTransport sender(&sender_delegate, 0);
  BlockTransport receiver(&receiver_delegate, 0);
  BindControlChannels(&sender, &sender_delegate, &receiver,
                      &receiver_delegate);

  const std::string peer = absl::StrCat("localhost:", receiver.local_port());
  for (int b = 0; b < kNumBlocks; ++b) {
    ABSL_ASSERT_OK(sender
                       .AsyncPush({peer}, /*src_block_id=*/b,
                                  /*dst_block_id=*/b, /*layer_ids=*/{0, 1},
                                  /*parallelism=*/1, /*uuid=*/0)
                       .Await());
  }

  for (size_t l = 0; l < kNumLayers; ++l) {
    for (size_t sh = 0; sh < kNumShards; ++sh) {
      for (int b = 0; b < kNumBlocks; ++b) {
        int expected = static_cast<int>(0x10 + l * 0x20 + sh * 0x08 + b);
        EXPECT_EQ(receiver_delegate.block_data(b, l, sh)[0], expected);
        EXPECT_EQ(receiver_delegate.block_data(b, l, sh)[kBlockSize - 1],
                  expected);
      }
    }
  }
}

TEST_P(BlockTransportTest, MultiShardPushBlockMajorMoreLayersThanBlocks) {
  constexpr size_t kBlockSize = 256;
  constexpr int kNumBlocks = 2;
  constexpr size_t kNumLayers = 4;
  constexpr size_t kNumShards = 2;

  MockDelegate sender_delegate(kBlockSize, kNumBlocks, kNumLayers, kNumShards);
  MockDelegate receiver_delegate(kBlockSize, kNumBlocks, kNumLayers,
                                 kNumShards);

  for (size_t l = 0; l < kNumLayers; ++l) {
    for (size_t sh = 0; sh < kNumShards; ++sh) {
      for (int b = 0; b < kNumBlocks; ++b) {
        std::memset(sender_delegate.block_data(b, l, sh),
                    static_cast<int>(0x10 + l * 0x20 + sh * 0x08 + b),
                    kBlockSize);
        std::memset(receiver_delegate.block_data(b, l, sh), 0, kBlockSize);
      }
    }
  }

  BlockTransport sender(&sender_delegate, 0);
  BlockTransport receiver(&receiver_delegate, 0);
  BindControlChannels(&sender, &sender_delegate, &receiver, &receiver_delegate);

  const std::string peer = absl::StrCat("localhost:", receiver.local_port());
  for (int b = 0; b < kNumBlocks; ++b) {
    ABSL_ASSERT_OK(sender
                       .AsyncPush({peer}, /*src_block_id=*/b,
                                  /*dst_block_id=*/b,
                                  /*layer_ids=*/{0, 1, 2, 3},
                                  /*parallelism=*/2, /*uuid=*/0)
                       .Await());
  }

  for (size_t l = 0; l < kNumLayers; ++l) {
    for (size_t sh = 0; sh < kNumShards; ++sh) {
      for (int b = 0; b < kNumBlocks; ++b) {
        int expected = static_cast<int>(0x10 + l * 0x20 + sh * 0x08 + b);
        EXPECT_EQ(receiver_delegate.block_data(b, l, sh)[0], expected);
        EXPECT_EQ(receiver_delegate.block_data(b, l, sh)[kBlockSize - 1],
                  expected);
      }
    }
  }
}

TEST_P(BlockTransportTest, BlockMajorAsyncPushSubsetOfArraysAndRemappedBlock) {
  constexpr size_t kBlockSize = 256;
  constexpr int kNumBlocks = 5;
  constexpr size_t kNumLayers = 4;
  constexpr size_t kNumShards = 2;

  MockDelegate sender_delegate(kBlockSize, kNumBlocks, kNumLayers, kNumShards);
  MockDelegate receiver_delegate(kBlockSize, kNumBlocks, kNumLayers,
                                 kNumShards);

  for (size_t l = 0; l < kNumLayers; ++l) {
    for (size_t sh = 0; sh < kNumShards; ++sh) {
      for (int b = 0; b < kNumBlocks; ++b) {
        std::memset(sender_delegate.block_data(b, l, sh),
                    static_cast<int>(0x10 + l * 0x20 + sh * 0x08 + b),
                    kBlockSize);
        std::memset(receiver_delegate.block_data(b, l, sh), 0, kBlockSize);
      }
    }
  }

  BlockTransport sender(&sender_delegate, 0);
  BlockTransport receiver(&receiver_delegate, 0);
  BindControlChannels(&sender, &sender_delegate, &receiver, &receiver_delegate);

  // dst_block_id (4) >= kNumLayers (4) and != src_block_id (1), transferring
  // only arrays {1, 3} split across 2 streams.
  const absl::StatusOr<std::vector<int>> pushed =
      sender
          .AsyncPush({absl::StrCat("localhost:", receiver.local_port())},
                     /*src_block_id=*/1, /*dst_block_id=*/4,
                     /*layer_ids=*/{1, 3}, /*parallelism=*/2, /*uuid=*/0)
          .Await();
  ASSERT_THAT(pushed, IsOkAndHolds(ElementsAre(1, 3)));

  for (size_t l = 0; l < kNumLayers; ++l) {
    for (size_t sh = 0; sh < kNumShards; ++sh) {
      for (int b = 0; b < kNumBlocks; ++b) {
        const bool should_be_written = (b == 4) && (l == 1 || l == 3);
        const int expected =
            should_be_written
                ? static_cast<int>(0x10 + l * 0x20 + sh * 0x08 + 1)
                : 0;
        EXPECT_EQ(receiver_delegate.block_data(b, l, sh)[0], expected);
        EXPECT_EQ(receiver_delegate.block_data(b, l, sh)[kBlockSize - 1],
                  expected);
      }
    }
  }
}

TEST_P(BlockTransportTest, BlockMajorAsyncPushValidationErrors) {
  MockDelegate sender_delegate(256, /*max_blocks=*/3, /*num_layers=*/2,
                               /*num_shards=*/1);
  MockDelegate receiver_delegate(256, /*max_blocks=*/3, /*num_layers=*/2,
                                 /*num_shards=*/1);
  BlockTransport sender(&sender_delegate, 0);
  BlockTransport receiver(&receiver_delegate, 0);
  BindControlChannels(&sender, &sender_delegate, &receiver, &receiver_delegate);
  const std::string peer = absl::StrCat("localhost:", receiver.local_port());

  EXPECT_THAT(sender
                  .AsyncPush({peer}, /*src_block_id=*/-1, /*dst_block_id=*/0,
                             /*layer_ids=*/{0})
                  .Await(),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(sender
                  .AsyncPush({peer}, /*src_block_id=*/0, /*dst_block_id=*/-1,
                             /*layer_ids=*/{0})
                  .Await(),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(sender
                  .AsyncPush({peer}, /*src_block_id=*/0, /*dst_block_id=*/0,
                             /*layer_ids=*/{})
                  .Await(),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(sender
                  .AsyncPush({peer}, /*src_block_id=*/0, /*dst_block_id=*/0,
                             /*layer_ids=*/{2})
                  .Await(),
              StatusIs(absl::StatusCode::kOutOfRange));
  EXPECT_THAT(sender
                  .AsyncPush({peer}, /*src_block_ids=*/{0},
                             /*dst_block_ids=*/{0}, /*parallelism=*/1,
                             MajorOrder::kBlockMajor)
                  .Await(),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_P(BlockTransportTest,
       PeregrineBlockMajorAsyncPushSubsetOfLayersAndRemappedBlock) {
  auto cleanup =
      absl::MakeCleanup([] { unsetenv("TPU_RAIDEN_ENABLE_PEREGRINE"); });
  setenv("TPU_RAIDEN_ENABLE_PEREGRINE", "6", 1);

  constexpr size_t kBlockSize = 256;
  constexpr int kNumBlocks = 5;
  constexpr size_t kNumLayers = 4;
  constexpr size_t kNumShards = 2;

  MockDelegate sender_delegate(kBlockSize, kNumBlocks, kNumLayers, kNumShards);
  MockDelegate receiver_delegate(kBlockSize, kNumBlocks, kNumLayers,
                                 kNumShards);

  for (size_t l = 0; l < kNumLayers; ++l) {
    for (size_t sh = 0; sh < kNumShards; ++sh) {
      for (int b = 0; b < kNumBlocks; ++b) {
        std::memset(sender_delegate.block_data(b, l, sh),
                    static_cast<int>(0x10 + l * 0x20 + sh * 0x08 + b),
                    kBlockSize);
        std::memset(receiver_delegate.block_data(b, l, sh), 0, kBlockSize);
      }
    }
  }

  BlockTransport sender(&sender_delegate, 0, {"127.0.0.1"}, /*parallelism=*/2,
                        /*socket_only_transport=*/false,
                        MajorOrder::kBlockMajor);
  BlockTransport receiver(&receiver_delegate, 0, {"127.0.0.1"},
                          /*parallelism=*/2, /*socket_only_transport=*/false,
                          MajorOrder::kBlockMajor);
  BindControlChannels(&sender, &sender_delegate, &receiver, &receiver_delegate);
  ASSERT_GT(receiver.peregrine_local_port(), 0);

  const PeerEndpoint peer{
      absl::StrCat("127.0.0.1:", receiver.local_port()),
      absl::StrCat("127.0.0.1:", receiver.peregrine_local_port()),
  };
  const absl::StatusOr<std::vector<int>> pushed =
      sender
          .AsyncPush({peer}, /*src_block_id=*/1, /*dst_block_id=*/4,
                     /*layer_ids=*/{1, 3}, /*parallelism=*/2, /*uuid=*/0)
          .Await();
  ASSERT_THAT(pushed, IsOkAndHolds(ElementsAre(1, 3)));

  // Calling the layer-major overload on a kBlockMajor Peregrine transport is
  // rejected because PostMetadataV1 relies on out-of-band major_order config.
  EXPECT_THAT(sender
                  .AsyncPush({peer}, /*src_block_ids=*/{0},
                             /*dst_block_ids=*/{0}, /*parallelism=*/1,
                             MajorOrder::kLayerMajor, /*uuid=*/0,
                             /*layer_idx=*/0)
                  .Await(),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  for (size_t l = 0; l < kNumLayers; ++l) {
    for (size_t sh = 0; sh < kNumShards; ++sh) {
      for (int b = 0; b < kNumBlocks; ++b) {
        const bool should_be_written = (b == 4) && (l == 1 || l == 3);
        const int expected =
            should_be_written
                ? static_cast<int>(0x10 + l * 0x20 + sh * 0x08 + 1)
                : 0;
        EXPECT_EQ(receiver_delegate.block_data(b, l, sh)[0], expected);
        EXPECT_EQ(receiver_delegate.block_data(b, l, sh)[kBlockSize - 1],
                  expected);
      }
    }
  }
}

TEST_P(BlockTransportTest, MultiShardPushLayerMajor) {
  constexpr size_t kBlockSize = 256;
  constexpr int kNumBlocks = 3;
  constexpr size_t kNumLayers = 2;
  constexpr size_t kNumShards = 2;

  MockDelegate sender_delegate(kBlockSize, kNumBlocks, kNumLayers, kNumShards);
  MockDelegate receiver_delegate(kBlockSize, kNumBlocks, kNumLayers,
                                 kNumShards);

  for (size_t l = 0; l < kNumLayers; ++l) {
    for (size_t sh = 0; sh < kNumShards; ++sh) {
      for (int b = 0; b < kNumBlocks; ++b) {
        std::memset(sender_delegate.block_data(b, l, sh),
                    static_cast<int>(0x10 + l * 0x20 + sh * 0x08 + b),
                    kBlockSize);
        std::memset(receiver_delegate.block_data(b, l, sh), 0, kBlockSize);
      }
    }
  }

  BlockTransport sender(&sender_delegate, 0);
  BlockTransport receiver(&receiver_delegate, 0);
  BindControlChannels(&sender, &sender_delegate, &receiver,
                      &receiver_delegate);

  ABSL_ASSERT_OK(
      sender
          .AsyncPush({absl::StrCat("localhost:", receiver.local_port())},
                     /*src_block_ids=*/{0, 1, 2}, /*dst_block_ids=*/{0, 1, 2},
                     /*parallelism=*/1, MajorOrder::kLayerMajor, /*uuid=*/0,
                     /*layer_idx=*/-1)
          .Await());

  for (size_t l = 0; l < kNumLayers; ++l) {
    for (size_t sh = 0; sh < kNumShards; ++sh) {
      for (int b = 0; b < kNumBlocks; ++b) {
        int expected = static_cast<int>(0x10 + l * 0x20 + sh * 0x08 + b);
        EXPECT_EQ(receiver_delegate.block_data(b, l, sh)[0], expected);
        EXPECT_EQ(receiver_delegate.block_data(b, l, sh)[kBlockSize - 1],
                  expected);
      }
    }
  }
}

TEST_P(BlockTransportTest, MultiShardPullBlockMajor) {
  constexpr size_t kBlockSize = 256;
  constexpr int kNumBlocks = 3;
  constexpr size_t kNumLayers = 2;
  constexpr size_t kNumShards = 2;

  MockDelegate sender_delegate(kBlockSize, kNumBlocks, kNumLayers, kNumShards);
  MockDelegate receiver_delegate(kBlockSize, kNumBlocks, kNumLayers,
                                 kNumShards);

  for (size_t l = 0; l < kNumLayers; ++l) {
    for (size_t sh = 0; sh < kNumShards; ++sh) {
      for (int b = 0; b < kNumBlocks; ++b) {
        std::memset(sender_delegate.block_data(b, l, sh),
                    static_cast<int>(0x10 + l * 0x20 + sh * 0x08 + b),
                    kBlockSize);
        std::memset(receiver_delegate.block_data(b, l, sh), 0, kBlockSize);
      }
    }
  }

  BlockTransport sender(&sender_delegate, 0);
  BlockTransport receiver(&receiver_delegate, 0);
  BindControlChannels(&sender, &sender_delegate, &receiver,
                      &receiver_delegate);

  ABSL_ASSERT_OK(receiver.SyncPull(
      {absl::StrCat("localhost:", sender.local_port())},
      /*src_block_ids=*/{0, 1, 2}, /*local_block_ids=*/{0, 1, 2},
      /*explicit_dst_ptrs=*/{}, /*parallelism=*/1, MajorOrder::kBlockMajor,
      /*on_block_received=*/{}, /*uuid=*/0));

  for (size_t l = 0; l < kNumLayers; ++l) {
    for (size_t sh = 0; sh < kNumShards; ++sh) {
      for (int b = 0; b < kNumBlocks; ++b) {
        int expected = static_cast<int>(0x10 + l * 0x20 + sh * 0x08 + b);
        EXPECT_EQ(receiver_delegate.block_data(b, l, sh)[0], expected);
        EXPECT_EQ(receiver_delegate.block_data(b, l, sh)[kBlockSize - 1],
                  expected);
      }
    }
  }
}

TEST_P(BlockTransportTest, MultiShardPullLayerMajor) {
  constexpr size_t kBlockSize = 256;
  constexpr int kNumBlocks = 3;
  constexpr size_t kNumLayers = 2;
  constexpr size_t kNumShards = 2;

  MockDelegate sender_delegate(kBlockSize, kNumBlocks, kNumLayers, kNumShards);
  MockDelegate receiver_delegate(kBlockSize, kNumBlocks, kNumLayers,
                                 kNumShards);

  for (size_t l = 0; l < kNumLayers; ++l) {
    for (size_t sh = 0; sh < kNumShards; ++sh) {
      for (int b = 0; b < kNumBlocks; ++b) {
        std::memset(sender_delegate.block_data(b, l, sh),
                    static_cast<int>(0x10 + l * 0x20 + sh * 0x08 + b),
                    kBlockSize);
        std::memset(receiver_delegate.block_data(b, l, sh), 0, kBlockSize);
      }
    }
  }

  BlockTransport sender(&sender_delegate, 0);
  BlockTransport receiver(&receiver_delegate, 0);
  BindControlChannels(&sender, &sender_delegate, &receiver,
                      &receiver_delegate);

  ABSL_ASSERT_OK(receiver.SyncPull(
      {absl::StrCat("localhost:", sender.local_port())},
      /*src_block_ids=*/{0, 1, 2}, /*local_block_ids=*/{0, 1, 2},
      /*explicit_dst_ptrs=*/{}, /*parallelism=*/1, MajorOrder::kLayerMajor,
      /*on_block_received=*/{}, /*uuid=*/0));

  for (size_t l = 0; l < kNumLayers; ++l) {
    for (size_t sh = 0; sh < kNumShards; ++sh) {
      for (int b = 0; b < kNumBlocks; ++b) {
        int expected = static_cast<int>(0x10 + l * 0x20 + sh * 0x08 + b);
        EXPECT_EQ(receiver_delegate.block_data(b, l, sh)[0], expected);
        EXPECT_EQ(receiver_delegate.block_data(b, l, sh)[kBlockSize - 1],
                  expected);
      }
    }
  }
}

TEST_P(BlockTransportTest, PushBufferCorrectness) {
  constexpr size_t size = 64 * 1024;
  MockDelegate src(size);
  MockDelegate dst(size);

  BlockTransport src_transport(&src, 0);
  BlockTransport dst_transport(&dst, 0);
  BindControlChannels(&src_transport, &src, &dst_transport, &dst);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  constexpr size_t kLen = 62 * 1024;
  constexpr size_t kDstOffset = 512;
  std::vector<uint8_t> push_payload(kLen);
  for (size_t i = 0; i < kLen; ++i) {
    push_payload[i] = static_cast<uint8_t>((i % 255) + 1);
  }
  const std::string dst_addr =
      absl::StrCat("localhost:", dst_transport.local_port());
  const auto push_res = src_transport.PushBuffer(
      dst_addr, /*buffer_id=*/0, /*dst_shard_idx=*/0,
      /*dst_offset_bytes=*/kDstOffset, push_payload.data(), push_payload.size(),
      /*uuid=*/0);
  ABSL_EXPECT_OK(push_res) << push_res.message();

  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> dst_host, dst.GetHostBuffer(0, 0));
  const uint8_t* dst_buf = dst_host.data();
  EXPECT_THAT(absl::MakeConstSpan(dst_buf, kDstOffset), Each(Eq(0)));
  EXPECT_THAT(absl::MakeConstSpan(dst_buf + kDstOffset, kLen),
              Pointwise(Eq(), absl::MakeConstSpan(push_payload)));
  EXPECT_THAT(absl::MakeConstSpan(dst_buf + kDstOffset + kLen,
                                  size - kDstOffset - kLen),
              Each(Eq(0)));
}

TEST_P(BlockTransportTest, PullBufferCorrectness) {
  constexpr size_t size = 64 * 1024;
  MockDelegate src(size);
  MockDelegate dst(size);

  constexpr size_t kLen = 62 * 1024;
  constexpr size_t kSrcOffset = 256;
  constexpr size_t kDstOffset = 512;
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> src_host, src.GetHostBuffer(0, 0));
  uint8_t* src_buf = src_host.data();
  for (size_t i = 0; i < size; ++i) {
    src_buf[i] = static_cast<uint8_t>((i % 255) + 1);
  }

  BlockTransport src_transport(&src, 0);
  BlockTransport dst_transport(&dst, 0);
  BindControlChannels(&src_transport, &src, &dst_transport, &dst);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  const std::string src_addr =
      absl::StrCat("localhost:", src_transport.local_port());
  const absl::Status pull_res = dst_transport.PullBuffer(
      src_addr, /*buffer_id=*/0, /*src_shard_idx=*/0,
      /*src_offset_bytes=*/kSrcOffset, /*dst_shard_idx=*/0,
      /*dst_offset_bytes=*/kDstOffset, kLen);
  ABSL_EXPECT_OK(pull_res) << pull_res.message();

  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> dst_host, dst.GetHostBuffer(0, 0));
  const uint8_t* dst_buf = dst_host.data();
  EXPECT_THAT(absl::MakeConstSpan(dst_buf, kDstOffset), Each(Eq(0)));
  EXPECT_THAT(absl::MakeConstSpan(dst_buf + kDstOffset, kLen),
              Pointwise(Eq(), absl::MakeConstSpan(src_buf + kSrcOffset, kLen)));
  EXPECT_THAT(absl::MakeConstSpan(dst_buf + kDstOffset + kLen,
                                  size - kDstOffset - kLen),
              Each(Eq(0)));
}

TEST_P(BlockTransportTest, PullBufferZeroBytesIsNoop) {
  constexpr size_t size = 4 * 1024;
  MockDelegate dst(size);
  BlockTransport dst_transport(&dst, 0);

  // No slices are issued, so even an unreachable peer succeeds.
  ABSL_EXPECT_OK(dst_transport.PullBuffer(
      "localhost:1", /*buffer_id=*/0, /*src_shard_idx=*/0,
      /*src_offset_bytes=*/0, /*dst_shard_idx=*/0, /*dst_offset_bytes=*/0,
      /*size_bytes=*/0));
}

TEST_P(BlockTransportTest, PullBufferRejectsInvalidArguments) {
  constexpr size_t size = 4 * 1024;
  MockDelegate dst(size);
  BlockTransport dst_transport(&dst, 0);

  EXPECT_THAT(dst_transport.PullBuffer(
                  /*peer=*/"", /*buffer_id=*/0, /*src_shard_idx=*/0,
                  /*src_offset_bytes=*/0, /*dst_shard_idx=*/0,
                  /*dst_offset_bytes=*/0, /*size_bytes=*/16),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(dst_transport.PullBuffer(
                  "localhost:1", /*buffer_id=*/0, /*src_shard_idx=*/0,
                  /*src_offset_bytes=*/0, /*dst_shard_idx=*/0,
                  /*dst_offset_bytes=*/size - 8, /*size_bytes=*/16),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_P(BlockTransportTest, PollEINTRIsBenign) {
  // Set up src/dst buffers.
  constexpr size_t size = 4096;
  MockDelegate src(size);
  MockDelegate dst(size);

  // Create two transports.
  BlockTransport src_transport(&src, 0);
  BlockTransport dst_transport(&dst, 0);
  BindControlChannels(&src_transport, &src, &dst_transport, &dst);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  // Register a dummy signal handler.
  signal(SIGUSR1, [](int) {});
  // Send a signal to the process to interrupt some poll() calls with EINTR.
  kill(getpid(), SIGUSR1);

  // Perform a push to verify the connection worker didn't die.
  const std::string dst_addr =
      absl::StrCat("localhost:", dst_transport.local_port());
  const std::vector<uint8_t> push_payload(1024, 0xAB);
  constexpr size_t kDstOffset = 512;
  const auto push_res = src_transport.PushBuffer(
      dst_addr, /*buffer_id=*/0, /*dst_shard_idx=*/0,
      /*dst_offset_bytes=*/kDstOffset, push_payload.data(), push_payload.size(),
      /*uuid=*/0);
  ABSL_EXPECT_OK(push_res) << push_res.message();
}

TEST(DecodeReadTimeoutTest, TimeoutConfigFromEnv) {
  auto cleanup = absl::MakeCleanup([] {
    unsetenv("TPU_RAIDEN_DECODE_HANDSHAKE_READ_TIMEOUT_S");
    unsetenv("TPU_RAIDEN_DECODE_PAYLOAD_READ_TIMEOUT_S");
    unsetenv("TPU_RAIDEN_DECODE_ACK_WRITE_TIMEOUT_S");
    unsetenv("TPU_RAIDEN_DECODE_PAYLOAD_WRITE_TIMEOUT_S");
  });
  MockDelegate delegate(/*slice_size=*/64);

  unsetenv("TPU_RAIDEN_DECODE_HANDSHAKE_READ_TIMEOUT_S");
  unsetenv("TPU_RAIDEN_DECODE_PAYLOAD_READ_TIMEOUT_S");
  unsetenv("TPU_RAIDEN_DECODE_ACK_WRITE_TIMEOUT_S");
  unsetenv("TPU_RAIDEN_DECODE_PAYLOAD_WRITE_TIMEOUT_S");
  {
    BlockTransport transport(&delegate, /*local_port=*/0);
    EXPECT_EQ(transport.handshake_read_timeout_ms(), -1);
    EXPECT_EQ(transport.payload_read_timeout_ms(), -1);
    EXPECT_EQ(transport.ack_write_timeout_ms(), -1);
    EXPECT_EQ(transport.payload_write_timeout_ms(), -1);
  }

  setenv("TPU_RAIDEN_DECODE_HANDSHAKE_READ_TIMEOUT_S", "1.5", 1);
  setenv("TPU_RAIDEN_DECODE_PAYLOAD_READ_TIMEOUT_S", "12.5", 1);
  setenv("TPU_RAIDEN_DECODE_ACK_WRITE_TIMEOUT_S", "9", 1);
  setenv("TPU_RAIDEN_DECODE_PAYLOAD_WRITE_TIMEOUT_S", "6.5", 1);
  {
    BlockTransport transport(&delegate, /*local_port=*/0);
    EXPECT_EQ(transport.handshake_read_timeout_ms(), 1500);
    EXPECT_EQ(transport.payload_read_timeout_ms(), 12500);
    EXPECT_EQ(transport.ack_write_timeout_ms(), 9000);
    EXPECT_EQ(transport.payload_write_timeout_ms(), 6500);
  }

  setenv("TPU_RAIDEN_DECODE_HANDSHAKE_READ_TIMEOUT_S", "-3", 1);
  setenv("TPU_RAIDEN_DECODE_PAYLOAD_READ_TIMEOUT_S", "invalid", 1);
  setenv("TPU_RAIDEN_DECODE_ACK_WRITE_TIMEOUT_S", "0", 1);
  setenv("TPU_RAIDEN_DECODE_PAYLOAD_WRITE_TIMEOUT_S", "0", 1);
  {
    BlockTransport transport(&delegate, /*local_port=*/0);
    EXPECT_EQ(transport.handshake_read_timeout_ms(), -1);
    EXPECT_EQ(transport.payload_read_timeout_ms(), -1);
    EXPECT_EQ(transport.ack_write_timeout_ms(), -1);
    EXPECT_EQ(transport.payload_write_timeout_ms(), -1);
  }

  setenv("TPU_RAIDEN_DECODE_ACK_WRITE_TIMEOUT_S", "-5", 1);
  setenv("TPU_RAIDEN_DECODE_PAYLOAD_WRITE_TIMEOUT_S", "-2", 1);
  {
    BlockTransport transport(&delegate, /*local_port=*/0);
    EXPECT_EQ(transport.ack_write_timeout_ms(), -1);
    EXPECT_EQ(transport.payload_write_timeout_ms(), -1);
  }

  setenv("TPU_RAIDEN_DECODE_ACK_WRITE_TIMEOUT_S", "abc", 1);
  setenv("TPU_RAIDEN_DECODE_PAYLOAD_WRITE_TIMEOUT_S", "bad", 1);
  {
    BlockTransport transport(&delegate, /*local_port=*/0);
    EXPECT_EQ(transport.ack_write_timeout_ms(), -1);
    EXPECT_EQ(transport.payload_write_timeout_ms(), -1);
  }
}

TEST(DecodeReadTimeoutTest, ExplicitPushBlockIdsReadTimesOut) {
  auto cleanup = absl::MakeCleanup(
      [] { unsetenv("TPU_RAIDEN_DECODE_HANDSHAKE_READ_TIMEOUT_S"); });
  setenv("TPU_RAIDEN_DECODE_HANDSHAKE_READ_TIMEOUT_S", "0.1", 1);

  MockDelegate delegate(/*slice_size=*/64, /*max_blocks=*/2);
  auto session = std::make_shared<StubReceiveSession>();
  delegate.RegisterSession(77, session);
  BlockTransport receiver(&delegate, /*local_port=*/0);

  TF_ASSERT_OK_AND_ASSIGN(
      int fd, ConnectToPeer(absl::StrCat("127.0.0.1:", receiver.local_port())));
  auto close_fd = absl::MakeCleanup([fd] { close(fd); });

  // Send an Op 6 header for 2 blocks, then stall before sending block IDs.
  lib::ChunkHeader header = {};
  header.version = 1;
  header.op = 6;
  header.flags = static_cast<uint8_t>(MajorOrder::kLayerMajor);
  header.reserved = 1;
  header.local_id = 0;
  header.count_or_size = 2;
  header.uuid = 77;
  const auto s_header = lib::SerializeChunkHeader(header);
  ASSERT_EQ(::send(fd, s_header.data(), s_header.size(), MSG_NOSIGNAL),
            static_cast<ssize_t>(s_header.size()));

  uint8_t ack = 0;
  EXPECT_THAT(ReadExact(fd, &ack, 1, /*timeout_ms=*/2000),
              StatusIs(absl::StatusCode::kInternal, HasSubstr("eof")));
  EXPECT_TRUE(session->GetDoneFuture().IsReady());
  EXPECT_FALSE(session->GetStatus().ok());
}

TEST(DecodeReadTimeoutTest, PayloadReadTimesOut) {
  auto cleanup = absl::MakeCleanup([] {
    unsetenv("TPU_RAIDEN_DECODE_HANDSHAKE_READ_TIMEOUT_S");
    unsetenv("TPU_RAIDEN_DECODE_PAYLOAD_READ_TIMEOUT_S");
  });
  setenv("TPU_RAIDEN_DECODE_HANDSHAKE_READ_TIMEOUT_S", "1.0", 1);
  setenv("TPU_RAIDEN_DECODE_PAYLOAD_READ_TIMEOUT_S", "0.1", 1);

  MockDelegate delegate(/*slice_size=*/64, /*max_blocks=*/2);
  auto session = std::make_shared<StubReceiveSession>();
  delegate.RegisterSession(88, session);
  BlockTransport receiver(&delegate, /*local_port=*/0);

  TF_ASSERT_OK_AND_ASSIGN(
      int fd, ConnectToPeer(absl::StrCat("127.0.0.1:", receiver.local_port())));
  auto close_fd = absl::MakeCleanup([fd] { close(fd); });

  // Complete the Op 6 handshake for 1 block, then stall mid-payload.
  lib::ChunkHeader header = {};
  header.version = 1;
  header.op = 6;
  header.flags = static_cast<uint8_t>(MajorOrder::kLayerMajor);
  header.reserved = 1;
  header.local_id = 0;
  header.count_or_size = 1;
  header.uuid = 88;
  const auto s_header = lib::SerializeChunkHeader(header);
  ASSERT_EQ(::send(fd, s_header.data(), s_header.size(), MSG_NOSIGNAL),
            static_cast<ssize_t>(s_header.size()));

  const int bid = 0;
  const auto s_ids = lib::SerializeBlockIds(absl::MakeConstSpan(&bid, 1));
  ASSERT_EQ(::send(fd, s_ids.data(), s_ids.size(), MSG_NOSIGNAL),
            static_cast<ssize_t>(s_ids.size()));
  ASSERT_EQ(::send(fd, s_ids.data(), s_ids.size(), MSG_NOSIGNAL),
            static_cast<ssize_t>(s_ids.size()));

  uint8_t handshake_ack = 0;
  ABSL_ASSERT_OK(ReadExact(fd, &handshake_ack, 1, /*timeout_ms=*/2000));
  EXPECT_EQ(handshake_ack, 1);

  // Send the 4-byte chunk size (64 bytes) and only 16 bytes of payload, then
  // stall.
  const auto s_size = lib::SerializeChunkSize(64);
  ASSERT_EQ(::send(fd, s_size.data(), s_size.size(), MSG_NOSIGNAL),
            static_cast<ssize_t>(s_size.size()));
  const std::vector<uint8_t> partial_payload(16, 0x5A);
  ASSERT_EQ(
      ::send(fd, partial_payload.data(), partial_payload.size(), MSG_NOSIGNAL),
      16);

  uint8_t final_ack = 0;
  EXPECT_THAT(ReadExact(fd, &final_ack, 1, /*timeout_ms=*/2000),
              StatusIs(absl::StatusCode::kInternal, HasSubstr("eof")));
  EXPECT_EQ(delegate.layer_completion_count(), 0);
  EXPECT_TRUE(session->GetDoneFuture().IsReady());
  EXPECT_FALSE(session->GetStatus().ok());
}

TEST(DecodeReadTimeoutTest, HandshakeAckWriteTimesOutAndReleasesLease) {
  auto cleanup = absl::MakeCleanup(
      [] { unsetenv("TPU_RAIDEN_DECODE_ACK_WRITE_TIMEOUT_S"); });
  setenv("TPU_RAIDEN_DECODE_ACK_WRITE_TIMEOUT_S", "0.1", 1);

  MockDelegate delegate(/*slice_size=*/1, /*max_blocks=*/1);
  BlockTransport receiver(&delegate, /*local_port=*/0);

  TF_ASSERT_OK_AND_ASSIGN(
      int fd, ConnectToPeer(absl::StrCat("127.0.0.1:", receiver.local_port())));
  auto close_fd = absl::MakeCleanup([fd] { close(fd); });

  int rcvbuf = 4096;
  ASSERT_EQ(setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof(rcvbuf)), 0);

  auto session = std::make_shared<StubReceiveSession>();
  delegate.RegisterSession(99, session);

  // Send an Op 1 header requesting 8M block IDs (32 MiB serialized response)
  // and do not drain `fd`, forcing the receiver's block-ID write to stall and
  // time out.
  lib::ChunkHeader header = {};
  header.version = 1;
  header.op = 1;
  header.flags = static_cast<uint8_t>(MajorOrder::kLayerMajor);
  header.reserved = 1;
  header.local_id = 0;
  header.count_or_size = 8 * 1024 * 1024;
  header.uuid = 99;
  const auto s_header = lib::SerializeChunkHeader(header);
  ASSERT_EQ(::send(fd, s_header.data(), s_header.size(), MSG_NOSIGNAL),
            static_cast<ssize_t>(s_header.size()));

  auto done = std::make_shared<absl::Notification>();
  session->GetDoneFuture().OnReady([done](absl::Status) { done->Notify(); });
  EXPECT_TRUE(done->WaitForNotificationWithTimeout(absl::Seconds(2)));
  EXPECT_TRUE(session->GetDoneFuture().IsReady());
  EXPECT_FALSE(session->GetStatus().ok());
}

// Connects to `receiver` and sends an untagged op-5 request for 64 bytes of
// layer 0, shard 0 and only the first 16 of them, then nothing. Returns the
// connected socket, which the caller closes.
absl::StatusOr<int> SendStalledRawPush(const BlockTransport& receiver) {
  ABSL_ASSIGN_OR_RETURN(
      const int fd,
      ConnectToPeer(absl::StrCat("127.0.0.1:", receiver.local_port())));
  lib::ChunkHeader header = {};
  header.version = 1;
  header.op = lib::kOpBufferPush;
  header.count_or_size = 64;
  const auto s_header = lib::SerializeChunkHeader(header);
  const std::vector<uint8_t> partial_payload(16, 0x5A);
  if (::send(fd, s_header.data(), s_header.size(), MSG_NOSIGNAL) !=
          static_cast<ssize_t>(s_header.size()) ||
      ::send(fd, partial_payload.data(), partial_payload.size(),
             MSG_NOSIGNAL) != static_cast<ssize_t>(partial_payload.size())) {
    close(fd);
    return absl::InternalError("sending the stalled op-5 push failed");
  }
  return fd;
}

TEST(BlockTransportAcceptedConnectionTest, ForwardsReadStallTimeout) {
  MockDelegate delegate(/*slice_size=*/64);
  BlockTransport receiver(&delegate, /*local_port=*/0);
  EXPECT_THAT(
      receiver.SetAcceptedReadStallTimeout(absl::Milliseconds(-1)),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("got -1ms")));
  ABSL_ASSERT_OK(receiver.SetAcceptedReadStallTimeout(absl::Milliseconds(200)));

  TF_ASSERT_OK_AND_ASSIGN(const int fd, SendStalledRawPush(receiver));
  auto close_fd = absl::MakeCleanup([fd] { close(fd); });

  // The receiver closes the connection instead of waiting for the rest.
  uint8_t ack = 0;
  EXPECT_THAT(ReadExact(fd, &ack, 1, /*timeout_ms=*/30000),
              StatusIs(absl::StatusCode::kInternal, Not(HasSubstr("timeout"))));
}

TEST(BlockTransportSendSessionTest, PushBuffersStopsForADrainingSendSession) {
  constexpr size_t kSize = 64;
  MockDelegate sender_delegate(kSize);
  MockDelegate receiver_delegate(kSize);
  BlockTransport sender(&sender_delegate, /*local_port=*/0);
  BlockTransport receiver(&receiver_delegate, /*local_port=*/0);
  const std::string receiver_addr =
      absl::StrCat("127.0.0.1:", receiver.local_port());
  const std::vector<uint8_t> payload(kSize, 0x5A);
  const std::vector<BufferPushTask> tasks = {{.peer = receiver_addr,
                                              .data_ptr = payload.data(),
                                              .size_bytes = payload.size()}};
  // The transport only reads a send session's state, so a finished stub
  // session stands for a send session whose driver stopped it.
  StubReceiveSession stopped_session;
  stopped_session.Finish(absl::AbortedError("superseded"));

  EXPECT_THAT(sender.PushBuffers(tasks, /*parallelism=*/1, /*uuid=*/0,
                                 &stopped_session),
              StatusIs(absl::StatusCode::kCancelled, HasSubstr("superseded")));
  EXPECT_THAT(absl::MakeConstSpan(receiver_delegate.data(), kSize),
              Each(Eq(0)));
  EXPECT_EQ(sender.IdleConnectionCount(receiver_addr), 0);

  // Without a session, the same push lands and pools its connection.
  ABSL_EXPECT_OK(sender.PushBuffers(tasks, /*parallelism=*/1, /*uuid=*/0));
  EXPECT_THAT(absl::MakeConstSpan(receiver_delegate.data(), kSize),
              Each(Eq(0x5A)));
  EXPECT_EQ(sender.IdleConnectionCount(receiver_addr), 1);
}

TEST(TransportBackendTest, ConfigFromEnv) {
  auto cleanup =
      absl::MakeCleanup([] { unsetenv("TPU_RAIDEN_ENABLE_PEREGRINE"); });
  MockDelegate delegate(/*slice_size=*/64);
  // (op 1, op 6, op 2) backends a BlockTransport picks up for `value`.
  const auto backends_for = [&](const char* value) {
    if (value == nullptr) {
      unsetenv("TPU_RAIDEN_ENABLE_PEREGRINE");
    } else {
      setenv("TPU_RAIDEN_ENABLE_PEREGRINE", value, 1);
    }
    BlockTransport transport(&delegate, /*local_port=*/0);
    const BlockTransport::Config& config = transport.config();
    return std::make_tuple(
        config.backend_for(lib::TransferOp::kBlockPush),
        config.backend_for(lib::TransferOp::kBlockPushExplicit),
        config.backend_for(lib::TransferOp::kBlockPull));
  };
  constexpr TransportBackend kS = TransportBackend::kSocket;
  constexpr TransportBackend kP = TransportBackend::kPeregrine;
  const auto all = [](TransportBackend b) { return std::make_tuple(b, b, b); };

  // Unset, empty, "false" or "0": everything stays on socket.
  EXPECT_EQ(backends_for(nullptr), all(kS));
  EXPECT_EQ(backends_for(""), all(kS));
  for (const char* off : {"0", "false", "FALSE"}) {
    EXPECT_EQ(backends_for(off), all(kS)) << off;
  }
  // "true" / "all": every block op on Peregrine.
  for (const char* on : {"true", "all", "TRUE"}) {
    EXPECT_EQ(backends_for(on), all(kP)) << on;
  }
  // A list of wire op numbers enables Peregrine for just those ops; "1" is op
  // 1, not "enabled".
  EXPECT_EQ(backends_for("1"), std::make_tuple(kP, kS, kS));
  EXPECT_EQ(backends_for("6"), std::make_tuple(kS, kP, kS));
  EXPECT_EQ(backends_for("2"), std::make_tuple(kS, kS, kP));
  EXPECT_EQ(backends_for("1,6"), std::make_tuple(kP, kP, kS));
  EXPECT_EQ(backends_for("1,2,6"), all(kP));
  EXPECT_EQ(backends_for(" 2 , 1 "), std::make_tuple(kP, kS, kP));
  // Unknown entries are ignored; valid entries beside them still apply.
  EXPECT_EQ(backends_for("rdma"), all(kS));
  EXPECT_EQ(backends_for("yes"), all(kS));
  EXPECT_EQ(backends_for("peregrine"), all(kS));
  EXPECT_EQ(backends_for("3"), all(kS));
  EXPECT_EQ(backends_for("6,bogus"), std::make_tuple(kS, kP, kS));
  EXPECT_EQ(backends_for("6=peregrine"), all(kS));
}

TEST(TransportBackendTest, SocketBackendStartsNoPeregrineTransport) {
  auto cleanup =
      absl::MakeCleanup([] { unsetenv("TPU_RAIDEN_ENABLE_PEREGRINE"); });
  unsetenv("TPU_RAIDEN_ENABLE_PEREGRINE");
  MockDelegate delegate(/*slice_size=*/64);
  BlockTransport transport(&delegate, /*local_port=*/0);
  EXPECT_FALSE(transport.config().uses_peregrine());
}

TEST(TransportBackendTest, PeregrineStartFailureThrows) {
  auto cleanup =
      absl::MakeCleanup([] { unsetenv("TPU_RAIDEN_ENABLE_PEREGRINE"); });
  setenv("TPU_RAIDEN_ENABLE_PEREGRINE", "6", 1);
  MockDelegate delegate(/*slice_size=*/64);
  // Control: with the same env, the Peregrine transport starts on a local
  // address, so the failure below is caused by the address and not the env.
  {
    BlockTransport transport(&delegate, /*local_port=*/0,
                             /*local_ips=*/{"127.0.0.1"});
    EXPECT_GT(transport.peregrine_local_port(), 0);
  }
  // The socket listener binds the wildcard address, so only the Peregrine
  // transport fails on this non-local (TEST-NET-1) address. The message check
  // tells that failure apart from a failed socket listener, which throws the
  // same exception type.
  EXPECT_THAT(
      [&delegate] {
        BlockTransport(&delegate, /*local_port=*/0,
                       /*local_ips=*/{"192.0.2.1"});
      },
      ThrowsMessage<std::runtime_error>(
          HasSubstr("Peregrine transport failed to start")));
}

TEST(TransportBackendTest, SocketOnlyTransportIgnoresEnv) {
  auto cleanup =
      absl::MakeCleanup([] { unsetenv("TPU_RAIDEN_ENABLE_PEREGRINE"); });
  setenv("TPU_RAIDEN_ENABLE_PEREGRINE", "all", 1);
  MockDelegate delegate(/*slice_size=*/64);
  BlockTransport transport(&delegate, /*local_port=*/0, /*local_ips=*/{},
                           /*parallelism=*/1, /*socket_only_transport=*/true);
  EXPECT_FALSE(transport.config().uses_peregrine());
}

TEST(TransportBackendTest, PeregrineReceiverAllocatedPushIsUnimplemented) {
  // Only op 1 (receiver-allocated push) is on Peregrine; the adapter rejects
  // it before contacting the peer, so the peer address is never used.
  auto cleanup =
      absl::MakeCleanup([] { unsetenv("TPU_RAIDEN_ENABLE_PEREGRINE"); });
  setenv("TPU_RAIDEN_ENABLE_PEREGRINE", "1", 1);
  MockDelegate delegate(/*slice_size=*/64);
  BlockTransport sender(&delegate, 0);

  EXPECT_THAT(sender
                  .AsyncPush({PeerEndpoint{"127.0.0.1:1", "127.0.0.1:2"}},
                             /*src_block_ids=*/{0},
                             /*dst_block_ids=*/{})
                  .Await(),
              StatusIs(absl::StatusCode::kUnimplemented));
}

TEST_P(BlockTransportTest, MixedBackendsRouteIndependently) {
  constexpr size_t kSize = 1024;
  // Op 6 on Peregrine; op 1 and op 2 stay on the socket path.
  auto cleanup =
      absl::MakeCleanup([] { unsetenv("TPU_RAIDEN_ENABLE_PEREGRINE"); });
  setenv("TPU_RAIDEN_ENABLE_PEREGRINE", "6", 1);
  MockDelegate source_delegate(kSize);
  MockDelegate puller_delegate(kSize);
  std::memset(source_delegate.data(), 0xAB, kSize);
  std::memset(puller_delegate.data(), 0x00, kSize);

  BlockTransport source(&source_delegate, 0);
  BlockTransport puller(&puller_delegate, 0);
  BindControlChannels(&source, &source_delegate, &puller, &puller_delegate);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  ASSERT_TRUE(puller.config().uses_peregrine());

  // The pull stays on the socket path and addresses the raw transport port
  // even though explicit pushes on the same transport are configured for
  // Peregrine.
  const absl::StatusOr<std::vector<int>> pulled =
      puller.SyncPull({absl::StrCat("localhost:", source.local_port())},
                      /*src_block_ids=*/{0});
  ABSL_ASSERT_OK(pulled);
  EXPECT_EQ(puller_delegate.data()[0], 0xAB);
  EXPECT_EQ(puller_delegate.data()[kSize - 1], 0xAB);

  // So does a receiver-allocated push (op 1): same AsyncPush entry point as
  // op 6, different op, different backend.
  std::memset(puller_delegate.data(), 0x00, kSize);
  const absl::StatusOr<std::vector<int>> pushed =
      source
          .AsyncPush({absl::StrCat("localhost:", puller.local_port())},
                     /*src_block_ids=*/{0}, /*dst_block_ids=*/{})
          .Await();
  ABSL_ASSERT_OK(pushed);
  EXPECT_EQ(puller_delegate.data()[0], 0xAB);
  EXPECT_EQ(puller_delegate.data()[kSize - 1], 0xAB);
}

TEST_P(BlockTransportTest,
       PullFallsBackToSocketWhenPeerHasNoPeregrineEndpoint) {
  constexpr size_t kSize = 1024;
  auto cleanup =
      absl::MakeCleanup([] { unsetenv("TPU_RAIDEN_ENABLE_PEREGRINE"); });
  setenv("TPU_RAIDEN_ENABLE_PEREGRINE", "2", 1);
  MockDelegate source_delegate(kSize);
  MockDelegate puller_delegate(kSize);
  std::memset(source_delegate.data(), 0xAB, kSize);
  // The source has Peregrine off, so it advertises no Peregrine endpoint.
  BlockTransport source(&source_delegate, 0, /*local_ips=*/{},
                        /*parallelism=*/1, /*socket_only_transport=*/true);
  BlockTransport puller(&puller_delegate, 0);
  BindControlChannels(&source, &source_delegate, &puller, &puller_delegate);
  ASSERT_TRUE(puller.config().uses_peregrine());
  ASSERT_EQ(source.peregrine_local_port(), 0);

  ABSL_ASSERT_OK(
      puller.SyncPull({absl::StrCat("localhost:", source.local_port())},
                      /*src_block_ids=*/{0}));
  EXPECT_EQ(puller_delegate.data()[0], 0xAB);
  EXPECT_EQ(puller_delegate.data()[kSize - 1], 0xAB);
}

INSTANTIATE_TEST_SUITE_P(
    PspAndPlainTcp, BlockTransportTest, ::testing::Bool(),
    [](const ::testing::TestParamInfo<bool>& info) {
      return info.param ? "PSP" : "PlainTcp";
    });

// Polls until `delegate` reports at least `count` completed layers; the
// receiver's completion callback runs on a Peregrine thread and is not
// ordered against the sender's acknowledgement.
bool WaitForLayerCompletions(const MockDelegate& delegate, int count) {
  const absl::Time deadline = absl::Now() + absl::Seconds(10);
  while (delegate.layer_completion_count() < count && absl::Now() < deadline) {
    absl::SleepFor(absl::Milliseconds(10));
  }
  return delegate.layer_completion_count() >= count;
}

TEST(TransportBackendTest, ExplicitPushOverPeregrineIsReceiverResolved) {
  constexpr size_t kSize = 256;
  constexpr size_t kLayers = 2;
  constexpr size_t kShards = 2;
  constexpr int kBlocks = 2;
  auto cleanup =
      absl::MakeCleanup([] { unsetenv("TPU_RAIDEN_ENABLE_PEREGRINE"); });
  setenv("TPU_RAIDEN_ENABLE_PEREGRINE", "6", 1);
  MockDelegate sender_delegate(kSize, kBlocks, kLayers, kShards);
  MockDelegate receiver_delegate(kSize, kBlocks, kLayers, kShards);
  // A distinct byte per (layer, shard, block) on the sender; receiver zeroed.
  for (size_t layer = 0; layer < kLayers; ++layer) {
    for (size_t shard = 0; shard < kShards; ++shard) {
      for (int block = 0; block < kBlocks; ++block) {
        std::memset(sender_delegate.block_data(block, layer, shard),
                    0x10 * (layer + 1) + 0x4 * shard + block + 1, kSize);
      }
    }
  }

  BlockTransport sender(&sender_delegate, 0);
  BlockTransport receiver(&receiver_delegate, 0);
  // The Peregrine control endpoint is its own kernel-assigned port.
  ASSERT_GT(receiver.peregrine_local_port(), 0);
  ASSERT_NE(receiver.peregrine_local_port(), receiver.local_port());
  const std::string peer_data_ep =
      absl::StrCat("127.0.0.1:", receiver.local_port());
  const std::vector<PeerEndpoint> peers = {
      {peer_data_ep,
       absl::StrCat("127.0.0.1:", receiver.peregrine_local_port())}};

  // Layer 1 only: sender block 0 -> receiver block 1 and 1 -> 0, both shards.
  // The sender posts no destination addresses; the receiver resolves each
  // request from its metadata.
  ABSL_ASSERT_OK(sender
                     .AsyncPush(peers, /*src_block_ids=*/{0, 1},
                                /*dst_block_ids=*/{1, 0}, /*parallelism=*/1,
                                MajorOrder::kLayerMajor, /*uuid=*/501,
                                /*layer_idx=*/1)
                     .Await());
  ASSERT_TRUE(WaitForLayerCompletions(receiver_delegate, 1));
  EXPECT_EQ(receiver_delegate.layer_completion_count(), 1);
  for (size_t shard = 0; shard < kShards; ++shard) {
    EXPECT_EQ(
        std::memcmp(receiver_delegate.block_data(1, /*layer_idx=*/1, shard),
                    sender_delegate.block_data(0, 1, shard), kSize),
        0)
        << "shard " << shard;
    EXPECT_EQ(
        std::memcmp(receiver_delegate.block_data(0, /*layer_idx=*/1, shard),
                    sender_delegate.block_data(1, 1, shard), kSize),
        0)
        << "shard " << shard;
    // Layer 0 is untouched by a layer-1 push.
    EXPECT_EQ(receiver_delegate.block_data(0, /*layer_idx=*/0, shard)[0], 0);
    EXPECT_EQ(receiver_delegate.block_data(1, /*layer_idx=*/0, shard)[0], 0);
  }

  // A second transfer completes layer 0 the same way.
  ABSL_ASSERT_OK(sender
                     .AsyncPush(peers, /*src_block_ids=*/{0, 1},
                                /*dst_block_ids=*/{1, 0}, /*parallelism=*/1,
                                MajorOrder::kLayerMajor, /*uuid=*/502,
                                /*layer_idx=*/0)
                     .Await());
  ASSERT_TRUE(WaitForLayerCompletions(receiver_delegate, 2));
  EXPECT_EQ(receiver_delegate.layer_completion_count(), 2);
  for (size_t shard = 0; shard < kShards; ++shard) {
    EXPECT_EQ(
        std::memcmp(receiver_delegate.block_data(1, /*layer_idx=*/0, shard),
                    sender_delegate.block_data(0, 0, shard), kSize),
        0)
        << "shard " << shard;
    EXPECT_EQ(
        std::memcmp(receiver_delegate.block_data(0, /*layer_idx=*/0, shard),
                    sender_delegate.block_data(1, 0, shard), kSize),
        0)
        << "shard " << shard;
  }
}

TEST(TransportBackendTest, PushOverPeregrineExportsTransportMetrics) {
  constexpr size_t kSize = 256;
  auto cleanup =
      absl::MakeCleanup([] { unsetenv("TPU_RAIDEN_ENABLE_PEREGRINE"); });
  setenv("TPU_RAIDEN_ENABLE_PEREGRINE", "6", 1);
  ScopedPrometheusBackend scoped_telemetry;
  MockDelegate sender_delegate(kSize, /*max_blocks=*/2, /*num_layers=*/1,
                               /*num_shards=*/1);
  MockDelegate receiver_delegate(kSize, /*max_blocks=*/2, /*num_layers=*/1,
                                 /*num_shards=*/1);

  BlockTransport sender(&sender_delegate, 0);
  BlockTransport receiver(&receiver_delegate, 0);
  const std::vector<PeerEndpoint> peers = {
      {absl::StrCat("127.0.0.1:", receiver.local_port()),
       absl::StrCat("127.0.0.1:", receiver.peregrine_local_port())}};

  ABSL_ASSERT_OK(sender
                     .AsyncPush(peers, /*src_block_ids=*/{0, 1},
                                /*dst_block_ids=*/{1, 0}, /*parallelism=*/1,
                                MajorOrder::kLayerMajor, /*uuid=*/503,
                                /*layer_idx=*/0)
                     .Await());
  ASSERT_TRUE(WaitForLayerCompletions(receiver_delegate, 1));

  // Two 256-byte blocks of one layer and one shard.
  constexpr absl::string_view kExpectedBytesMetric =
      "tpu_raiden_peregrine_bytes_total{direction=\"write\"} 512";
  EXPECT_THAT(WaitForMetricSnapshot(kExpectedBytesMetric),
              HasSubstr(kExpectedBytesMetric));
}

TEST(TransportBackendTest, AllLayerPushOverPeregrineWithUuidZero) {
  constexpr size_t kSize = 128;
  constexpr size_t kLayers = 3;
  constexpr size_t kShards = 2;
  constexpr int kBlocks = 2;
  auto cleanup =
      absl::MakeCleanup([] { unsetenv("TPU_RAIDEN_ENABLE_PEREGRINE"); });
  setenv("TPU_RAIDEN_ENABLE_PEREGRINE", "6", 1);
  MockDelegate sender_delegate(kSize, kBlocks, kLayers, kShards);
  MockDelegate receiver_delegate(kSize, kBlocks, kLayers, kShards);
  for (size_t layer = 0; layer < kLayers; ++layer) {
    for (size_t shard = 0; shard < kShards; ++shard) {
      for (int block = 0; block < kBlocks; ++block) {
        std::memset(sender_delegate.block_data(block, layer, shard),
                    0x10 * (layer + 1) + 0x4 * shard + block + 1, kSize);
      }
    }
  }
  BlockTransport sender(&sender_delegate, 0);
  BlockTransport receiver(&receiver_delegate, 0);
  ASSERT_GT(receiver.peregrine_local_port(), 0);
  const std::string peer_data_ep =
      absl::StrCat("127.0.0.1:", receiver.local_port());

  // uuid 0 is the staging-push shape (no transfer session); every layer is
  // one Post, joined into a single result.
  EXPECT_THAT(
      sender
          .AsyncPush(
              {PeerEndpoint{
                  peer_data_ep,
                  absl::StrCat("127.0.0.1:", receiver.peregrine_local_port())}},
              /*src_block_ids=*/{0, 1}, /*dst_block_ids=*/{1, 0},
              /*parallelism=*/1, MajorOrder::kLayerMajor, /*uuid=*/0,
              /*layer_idx=*/-1)
          .Await(),
      IsOkAndHolds(ElementsAre(1, 0)));
  ASSERT_TRUE(WaitForLayerCompletions(receiver_delegate, kLayers));
  EXPECT_EQ(receiver_delegate.layer_completion_count(), kLayers);
  for (size_t layer = 0; layer < kLayers; ++layer) {
    for (size_t shard = 0; shard < kShards; ++shard) {
      EXPECT_EQ(std::memcmp(receiver_delegate.block_data(1, layer, shard),
                            sender_delegate.block_data(0, layer, shard), kSize),
                0)
          << "layer " << layer << " shard " << shard;
      EXPECT_EQ(std::memcmp(receiver_delegate.block_data(0, layer, shard),
                            sender_delegate.block_data(1, layer, shard), kSize),
                0)
          << "layer " << layer << " shard " << shard;
    }
  }
}

TEST(TransportBackendTest,
     PushFallsBackToSocketWhenPeerHasNoPeregrineEndpoint) {
  constexpr size_t kSize = 64;
  auto cleanup =
      absl::MakeCleanup([] { unsetenv("TPU_RAIDEN_ENABLE_PEREGRINE"); });
  setenv("TPU_RAIDEN_ENABLE_PEREGRINE", "6", 1);
  MockDelegate sender_delegate(kSize);
  MockDelegate receiver_delegate(kSize);
  std::memset(sender_delegate.data(), 0xAB, kSize);
  BlockTransport sender(&sender_delegate, 0);
  BlockTransport receiver(&receiver_delegate, 0);
  const std::string peer_data_ep =
      absl::StrCat("127.0.0.1:", receiver.local_port());

  EXPECT_THAT(sender
                  .AsyncPush({peer_data_ep}, /*src_block_ids=*/{0},
                             /*dst_block_ids=*/{0})
                  .Await(),
              IsOkAndHolds(ElementsAre(0)));
  EXPECT_EQ(receiver_delegate.data()[0], 0xAB);
  EXPECT_EQ(receiver_delegate.data()[kSize - 1], 0xAB);
  // The fallback push left its socket in the pool.
  EXPECT_GT(sender.IdleConnectionCount(peer_data_ep), 0u);

  // Positive control: with the Peregrine endpoint the same push goes over
  // Peregrine and opens no socket to the data port.
  std::memset(sender_delegate.data(), 0xCD, kSize);
  sender.CloseIdleConnections(peer_data_ep);
  EXPECT_THAT(
      sender
          .AsyncPush(
              {PeerEndpoint{
                  peer_data_ep,
                  absl::StrCat("127.0.0.1:", receiver.peregrine_local_port())}},
              /*src_block_ids=*/{0},
              /*dst_block_ids=*/{0})
          .Await(),
      IsOkAndHolds(ElementsAre(0)));
  EXPECT_EQ(receiver_delegate.data()[0], 0xCD);
  EXPECT_EQ(receiver_delegate.data()[kSize - 1], 0xCD);
  EXPECT_EQ(sender.IdleConnectionCount(peer_data_ep), 0u);
}

TEST(TransportBackendTest,
     PushFallsBackToSocketWhenAnyPeerHasNoPeregrineEndpoint) {
  constexpr size_t kSize = 64;
  auto cleanup =
      absl::MakeCleanup([] { unsetenv("TPU_RAIDEN_ENABLE_PEREGRINE"); });
  setenv("TPU_RAIDEN_ENABLE_PEREGRINE", "6", 1);
  MockDelegate sender_delegate(kSize);
  MockDelegate receiver_delegate(kSize);
  std::memset(sender_delegate.data(), 0xAB, kSize);
  BlockTransport sender(&sender_delegate, 0);
  BlockTransport receiver(&receiver_delegate, 0);
  const std::string peer_data_ep =
      absl::StrCat("127.0.0.1:", receiver.local_port());

  // Only the first peer advertises Peregrine, so the whole push uses the
  // socket backend and leaves its socket in the pool.
  EXPECT_THAT(
      sender
          .AsyncPush(
              {PeerEndpoint{
                   peer_data_ep,
                   absl::StrCat("127.0.0.1:", receiver.peregrine_local_port())},
               PeerEndpoint{peer_data_ep}},
              /*src_block_ids=*/{0},
              /*dst_block_ids=*/{0})
          .Await(),
      IsOkAndHolds(ElementsAre(0)));
  EXPECT_EQ(receiver_delegate.data()[0], 0xAB);
  EXPECT_EQ(receiver_delegate.data()[kSize - 1], 0xAB);
  EXPECT_GT(sender.IdleConnectionCount(peer_data_ep), 0u);
}

TEST(TransportBackendTest, PeregrinePushWithEmptyPeerListIsInvalidArgument) {
  auto cleanup =
      absl::MakeCleanup([] { unsetenv("TPU_RAIDEN_ENABLE_PEREGRINE"); });
  setenv("TPU_RAIDEN_ENABLE_PEREGRINE", "6", 1);
  MockDelegate delegate(/*slice_size=*/64);
  BlockTransport sender(&delegate, 0);

  EXPECT_THAT(sender
                  .AsyncPush(/*peers=*/{}, /*src_block_ids=*/{0},
                             /*dst_block_ids=*/{0})
                  .Await(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Peer list cannot be empty")));
}

TEST(PeregrineRecvCompleteTest, SplitPostsFromOneSenderCompleteLayerOnce) {
  MultiSenderReceiverDelegate delegate(/*slice_size=*/64, /*max_blocks=*/1,
                                       /*num_layers=*/1, /*num_shards=*/4);
  delegate.ExpectSenders(/*uuid=*/7, /*senders=*/1);
  BlockTransport transport(&delegate, 0);

  // Sender 3 split its push by source NUMA node: shards {0,1}, then {2,3}.
  ABSL_EXPECT_OK(transport.OnRecvComplete(
      lib::PostMetadata{.uuid = 7,
                        .remote_id = 3,
                        .local_id = 0,
                        .shard_mask = 0b0011,
                        .op = lib::TransferOp::kBlockPushExplicit},
      /*requests=*/{}));
  EXPECT_EQ(delegate.layer_completion_count(), 0);

  ABSL_EXPECT_OK(transport.OnRecvComplete(
      lib::PostMetadata{.uuid = 7,
                        .remote_id = 3,
                        .local_id = 0,
                        .shard_mask = 0b1100,
                        .op = lib::TransferOp::kBlockPushExplicit},
      /*requests=*/{}));
  EXPECT_EQ(delegate.layer_completion_count(), 1);
}

TEST(PeregrineRecvCompleteTest, LayerCompletesOnlyAfterEveryDeclaredSender) {
  MultiSenderReceiverDelegate delegate(/*slice_size=*/64, /*max_blocks=*/1,
                                       /*num_layers=*/1, /*num_shards=*/2);
  delegate.ExpectSenders(/*uuid=*/8, /*senders=*/2);
  BlockTransport transport(&delegate, 0);

  ABSL_EXPECT_OK(transport.OnRecvComplete(
      lib::PostMetadata{.uuid = 8,
                        .remote_id = 1,
                        .local_id = 0,
                        .op = lib::TransferOp::kBlockPushExplicit},
      /*requests=*/{}));
  EXPECT_EQ(delegate.layer_completion_count(), 0);

  ABSL_EXPECT_OK(transport.OnRecvComplete(
      lib::PostMetadata{.uuid = 8,
                        .remote_id = 2,
                        .local_id = 0,
                        .op = lib::TransferOp::kBlockPushExplicit},
      /*requests=*/{}));
  EXPECT_EQ(delegate.layer_completion_count(), 1);
}

TEST(PeregrineRecvCompleteTest, DuplicatePushFromSameSenderIsRejected) {
  MultiSenderReceiverDelegate delegate(/*slice_size=*/64, /*max_blocks=*/1,
                                       /*num_layers=*/1, /*num_shards=*/2);
  delegate.ExpectSenders(/*uuid=*/9, /*senders=*/2);
  BlockTransport transport(&delegate, 0);
  const lib::PostMetadata post{.uuid = 9,
                               .remote_id = 1,
                               .local_id = 0,
                               .op = lib::TransferOp::kBlockPushExplicit};

  ABSL_EXPECT_OK(transport.OnRecvComplete(post, /*requests=*/{}));
  // The same sender's push lands again: it must not stand in for the second
  // declared sender.
  EXPECT_THAT(transport.OnRecvComplete(post, /*requests=*/{}),
              StatusIs(absl::StatusCode::kAlreadyExists));
  EXPECT_EQ(delegate.layer_completion_count(), 0);
}

TEST(PeregrineRecvCompleteTest, MoreSendersThanDeclaredIsRejected) {
  // Two layers so that completing layer 0 does not retire the uuid.
  MultiSenderReceiverDelegate delegate(/*slice_size=*/64, /*max_blocks=*/1,
                                       /*num_layers=*/2, /*num_shards=*/1);
  delegate.ExpectSenders(/*uuid=*/10, /*senders=*/1);
  BlockTransport transport(&delegate, 0);

  ABSL_EXPECT_OK(transport.OnRecvComplete(
      lib::PostMetadata{.uuid = 10,
                        .remote_id = 1,
                        .local_id = 0,
                        .op = lib::TransferOp::kBlockPushExplicit},
      /*requests=*/{}));
  EXPECT_EQ(delegate.layer_completion_count(), 1);

  EXPECT_THAT(transport.OnRecvComplete(
                  lib::PostMetadata{.uuid = 10,
                                    .remote_id = 2,
                                    .local_id = 0,
                                    .op = lib::TransferOp::kBlockPushExplicit},
                  /*requests=*/{}),
              StatusIs(absl::StatusCode::kAlreadyExists));
  EXPECT_EQ(delegate.layer_completion_count(), 1);
}

TEST(PeregrineRecvCompleteTest, PlanlessSplitPostsCompleteLayerOnce) {
  // No receive plan: a single sender is expected.
  MockDelegate delegate(/*slice_size=*/64, /*max_blocks=*/1, /*num_layers=*/1,
                        /*num_shards=*/2);
  BlockTransport transport(&delegate, 0);

  ABSL_EXPECT_OK(transport.OnRecvComplete(
      lib::PostMetadata{.uuid = 0,
                        .remote_id = 5,
                        .local_id = 0,
                        .shard_mask = 0b01,
                        .op = lib::TransferOp::kBlockPushExplicit},
      /*requests=*/{}));
  EXPECT_EQ(delegate.layer_completion_count(), 0);

  ABSL_EXPECT_OK(transport.OnRecvComplete(
      lib::PostMetadata{.uuid = 0,
                        .remote_id = 5,
                        .local_id = 0,
                        .shard_mask = 0b10,
                        .op = lib::TransferOp::kBlockPushExplicit},
      /*requests=*/{}));
  EXPECT_EQ(delegate.layer_completion_count(), 1);
}

TEST(PeregrineRecvCompleteTest, PlanDeclaredSplitPostsCountAsOnePush) {
  MockDelegate delegate(/*slice_size=*/64, /*max_blocks=*/1, /*num_layers=*/1,
                        /*num_shards=*/2);
  delegate.SetPoolPushProgress(/*uuid=*/11, /*expected_pushes_per_pool=*/1,
                               /*transfer_pool_indices=*/{0});
  BlockTransport transport(&delegate, 0);

  ABSL_EXPECT_OK(transport.OnRecvComplete(
      lib::PostMetadata{.uuid = 11,
                        .remote_id = 4,
                        .local_id = 0,
                        .shard_mask = 0b01,
                        .op = lib::TransferOp::kBlockPushExplicit},
      /*requests=*/{}));
  EXPECT_EQ(delegate.pool_completion_count(), 0);

  ABSL_EXPECT_OK(transport.OnRecvComplete(
      lib::PostMetadata{.uuid = 11,
                        .remote_id = 4,
                        .local_id = 0,
                        .shard_mask = 0b10,
                        .op = lib::TransferOp::kBlockPushExplicit},
      /*requests=*/{}));
  EXPECT_EQ(delegate.pool_completion_count(), 1);
}

TEST(PeregrineRecvCompleteTest, ShardOutOfRangeIsRejected) {
  MockDelegate delegate(/*slice_size=*/64, /*max_blocks=*/1, /*num_layers=*/1,
                        /*num_shards=*/2);
  BlockTransport transport(&delegate, 0);

  EXPECT_THAT(transport.OnRecvComplete(
                  lib::PostMetadata{.uuid = 0,
                                    .remote_id = 1,
                                    .local_id = 0,
                                    .shard_mask = 0b100,
                                    .op = lib::TransferOp::kBlockPushExplicit},
                  /*requests=*/{}),
              StatusIs(absl::StatusCode::kOutOfRange));
  EXPECT_EQ(delegate.layer_completion_count(), 0);
}

TEST(PeregrineRecvCompleteTest, AllLayerPushIsRejected) {
  MockDelegate delegate(/*slice_size=*/64, /*max_blocks=*/1, /*num_layers=*/1,
                        /*num_shards=*/2);
  BlockTransport transport(&delegate, 0);

  // 0xFFFF'FFFF is the sender's wire encoding of "every layer".
  EXPECT_THAT(transport.OnRecvComplete(
                  lib::PostMetadata{.uuid = 0,
                                    .remote_id = 1,
                                    .local_id = 0xFFFF'FFFF,
                                    .op = lib::TransferOp::kBlockPushExplicit},
                  /*requests=*/{}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_EQ(delegate.layer_completion_count(), 0);
}

TEST(PeregrineRecvCompleteTest, PerRequestMetadataIsAcceptedAtCompletion) {
  // Peregrine hands the Post's request list to the completion callback; it
  // was consumed by ResolveRecvBuffer and completion is accounted per Post.
  MockDelegate delegate(/*slice_size=*/64, /*max_blocks=*/1, /*num_layers=*/1,
                        /*num_shards=*/2);
  BlockTransport transport(&delegate, 0);
  const std::vector<lib::RequestMetadata> requests = {{.shard = 0}};

  ABSL_EXPECT_OK(transport.OnRecvComplete(
      lib::PostMetadata{.uuid = 0,
                        .remote_id = 1,
                        .local_id = 0,
                        .op = lib::TransferOp::kBlockPushExplicit},
      requests));
  EXPECT_EQ(delegate.layer_completion_count(), 1);
}

// A send session admits no incoming push: TryBeginOp() refuses it, so the
// push is rejected before any byte is written or any layer completes.
TEST(PeregrineRecvCompleteTest, RejectsSenderSession) {
  class StubSendSession : public TransferSession {
   public:
    StubSendSession() {
      auto [promise, future] = tsl::MakePromise<>();
      done_promise_ = std::move(promise);
      done_future_ = std::move(future);
    }
    absl::Status Start() override { return absl::OkStatus(); }
    absl::optional<std::shared_ptr<const TransferPlan>> plan() const override {
      return std::nullopt;
    }
    std::chrono::steady_clock::time_point deadline() const override {
      return std::chrono::steady_clock::time_point::max();
    }
    void Finish(const absl::Status& status) override {}
    absl::Status GetStatus() const override { return absl::OkStatus(); }
    tsl::Future<> GetDoneFuture() const override { return done_future_; }
    bool IsDraining() const override { return false; }
    bool TryBeginOp() override { return false; }
    void EndOp() override {
      ADD_FAILURE() << "EndOp should not be called on sender session";
    }
    absl::StatusOr<size_t> ResolveStagingSlot(size_t unit) override {
      ADD_FAILURE() << "ResolveStagingSlot should not be called";
      return absl::UnimplementedError("unused");
    }
    absl::Status OnDataReceived(size_t major_dim_idx,
                                absl::Span<const int> minor_dimension_indices,
                                absl::Span<const int> shard_ids) override {
      ADD_FAILURE() << "OnDataReceived should not be called on sender session";
      return absl::FailedPreconditionError(
          "send session does not receive data");
    }
    tsl::Future<> GetDataReadyFuture(size_t major_dim_idx) override {
      return tsl::Future<>(absl::OkStatus());
    }

   private:
    tsl::Promise<> done_promise_;
    tsl::Future<> done_future_;
  };

  MockDelegate delegate(/*slice_size=*/64, /*max_blocks=*/1, /*num_layers=*/1,
                        /*num_shards=*/2);
  auto send_session = std::make_shared<StubSendSession>();
  delegate.RegisterSession(77, send_session);
  BlockTransport transport(&delegate, 0);

  EXPECT_THAT(transport.OnRecvComplete(
                  lib::PostMetadata{.uuid = 77,
                                    .remote_id = 1,
                                    .local_id = 0,
                                    .op = lib::TransferOp::kBlockPushExplicit},
                  /*requests=*/{}),
              StatusIs(absl::StatusCode::kCancelled));
  EXPECT_EQ(delegate.layer_completion_count(), 0);
}

std::pair<uint8_t*, size_t> SpanPtrAndSize(absl::Span<uint8_t> span) {
  return {span.data(), span.size()};
}
constexpr std::pair<uint8_t*, size_t> kNullSpan{nullptr, 0};

TEST(PeregrineResolveRecvBufferTest, ResolvesBlockChunk) {
  MockDelegate delegate(/*slice_size=*/64, /*max_blocks=*/4, /*num_layers=*/2,
                        /*num_shards=*/2);
  BlockTransport transport(&delegate, 0);
  const lib::PostMetadata post{.uuid = 11,
                               .remote_id = 1,
                               .local_id = 1,
                               .op = lib::TransferOp::kBlockPushExplicit};
  // The default delegate resolves one chunk per block.
  EXPECT_EQ(
      SpanPtrAndSize(transport.ResolveRecvBuffer(post, {.shard = 1,
                                                        .block_id = 2,
                                                        .src_block_id = -1,
                                                        .chunk_idx = 0,
                                                        .len = 64})),
      std::make_pair(delegate.block_data(2, /*layer_idx=*/1, /*shard_idx=*/1),
                     size_t{64}));
  EXPECT_EQ(
      SpanPtrAndSize(transport.ResolveRecvBuffer(post, {.shard = 0,
                                                        .block_id = 3,
                                                        .src_block_id = 7,
                                                        .chunk_idx = 0,
                                                        .len = 64})),
      std::make_pair(delegate.block_data(3, /*layer_idx=*/1, /*shard_idx=*/0),
                     size_t{64}));
}

TEST(PeregrineResolveRecvBufferTest, ResolvesChunksOfSplitBlock) {
  // SplitChunkDelegate resolves a 128-byte block to two 32-byte chunks at
  // offsets 0 and 64, and nothing for a block past its 4 blocks.
  SplitChunkDelegate delegate;
  BlockTransport transport(&delegate, 0);
  const lib::PostMetadata post{.uuid = 11,
                               .remote_id = 1,
                               .local_id = 0,
                               .op = lib::TransferOp::kBlockPushExplicit};
  uint8_t* base = delegate.data() + 2 * 128;
  EXPECT_EQ(SpanPtrAndSize(transport.ResolveRecvBuffer(
                post, {.shard = 0, .block_id = 2, .chunk_idx = 0, .len = 32})),
            std::make_pair(base, size_t{32}));
  EXPECT_EQ(SpanPtrAndSize(transport.ResolveRecvBuffer(
                post, {.shard = 0, .block_id = 2, .chunk_idx = 1, .len = 32})),
            std::make_pair(base + 64, size_t{32}));
  // Past the chunk list; longer than the chunk; block with no chunks.
  EXPECT_EQ(SpanPtrAndSize(transport.ResolveRecvBuffer(
                post, {.shard = 0, .block_id = 2, .chunk_idx = 2, .len = 32})),
            kNullSpan);
  EXPECT_EQ(SpanPtrAndSize(transport.ResolveRecvBuffer(
                post, {.shard = 0, .block_id = 2, .chunk_idx = 1, .len = 33})),
            kNullSpan);
  EXPECT_EQ(SpanPtrAndSize(transport.ResolveRecvBuffer(
                post, {.shard = 0, .block_id = 4, .chunk_idx = 0, .len = 32})),
            kNullSpan);
  // A chunk list that runs past the array fails ValidateChunks.
  EXPECT_EQ(SpanPtrAndSize(transport.ResolveRecvBuffer(
                post, {.shard = 0, .block_id = 3, .chunk_idx = 0, .len = 32})),
            kNullSpan);
}

TEST(PeregrineResolveRecvBufferTest, RejectsOutOfRangeRequests) {
  const lib::PostMetadata post{.uuid = 11,
                               .remote_id = 1,
                               .local_id = 0,
                               .op = lib::TransferOp::kBlockPushExplicit};
  // A refusal fails the uuid's transfer session, so each probe is isolated.
  auto resolve = [](const lib::PostMetadata& p,
                    const lib::RequestMetadata& req) {
    MockDelegate delegate(/*slice_size=*/64, /*max_blocks=*/4,
                          /*num_layers=*/2, /*num_shards=*/2);
    BlockTransport transport(&delegate, 0);
    return SpanPtrAndSize(transport.ResolveRecvBuffer(p, req));
  };
  EXPECT_NE(resolve(post, {.shard = 0, .block_id = 0, .len = 64}), kNullSpan);

  // Block array (from the Post) out of range, including the all-layer
  // sentinel.
  EXPECT_EQ(
      resolve(lib::PostMetadata{.uuid = 11,
                                .remote_id = 1,
                                .local_id = 2,
                                .op = lib::TransferOp::kBlockPushExplicit},
              {.shard = 0, .block_id = 0, .len = 64}),
      kNullSpan);
  EXPECT_EQ(
      resolve(lib::PostMetadata{.uuid = 11,
                                .remote_id = 1,
                                .local_id = 0xFFFF'FFFF,
                                .op = lib::TransferOp::kBlockPushExplicit},
              {.shard = 0, .block_id = 0, .len = 64}),
      kNullSpan);
  // The sentinel is refused even when it would expand to exactly one array.
  MockDelegate one_array(/*slice_size=*/64, /*max_blocks=*/4, /*num_layers=*/1,
                         /*num_shards=*/2);
  BlockTransport one_array_transport(&one_array, 0);
  EXPECT_EQ(SpanPtrAndSize(one_array_transport.ResolveRecvBuffer(
                lib::PostMetadata{.uuid = 11,
                                  .remote_id = 1,
                                  .local_id = 0xFFFF'FFFF,
                                  .op = lib::TransferOp::kBlockPushExplicit},
                {.shard = 0, .block_id = 0, .len = 64})),
            kNullSpan);
  EXPECT_NE(SpanPtrAndSize(one_array_transport.ResolveRecvBuffer(
                lib::PostMetadata{.uuid = 11,
                                  .remote_id = 1,
                                  .local_id = 0,
                                  .op = lib::TransferOp::kBlockPushExplicit},
                {.shard = 0, .block_id = 0, .len = 64})),
            kNullSpan);
  // Shard mask addressing a shard the receiver does not have; a request
  // whose shard is outside its Post's mask (mask 0 is every shard).
  EXPECT_EQ(
      resolve(lib::PostMetadata{.uuid = 11,
                                .remote_id = 1,
                                .local_id = 0,
                                .shard_mask = 4,
                                .op = lib::TransferOp::kBlockPushExplicit},
              {.shard = 0, .block_id = 0, .len = 64}),
      kNullSpan);
  const lib::PostMetadata shard0_only{
      .uuid = 11,
      .remote_id = 1,
      .local_id = 0,
      .shard_mask = 1,
      .op = lib::TransferOp::kBlockPushExplicit};
  EXPECT_NE(resolve(shard0_only, {.shard = 0, .block_id = 0, .len = 64}),
            kNullSpan);
  EXPECT_EQ(resolve(shard0_only, {.shard = 1, .block_id = 0, .len = 64}),
            kNullSpan);
}

TEST(PeregrineResolveRecvBufferTest, AppliesIncomingPushAdmissionChecks) {
  // Same gates as the socket receive path, before any byte lands.
  // Pool-mode worker: a push whose uuid has no registered plan is refused.
  PlanRequiringDelegate pool_mode(/*slice_size=*/64, /*max_blocks=*/4);
  BlockTransport pool_transport(&pool_mode, 0);
  EXPECT_EQ(SpanPtrAndSize(pool_transport.ResolveRecvBuffer(
                lib::PostMetadata{.uuid = 11,
                                  .remote_id = 1,
                                  .local_id = 0,
                                  .op = lib::TransferOp::kBlockPushExplicit},
                {.shard = 0, .block_id = 0, .len = 64})),
            kNullSpan);

  // Plan-keyed uuid: only the pools in the plan's transfer set are writable.
  MockDelegate delegate(/*slice_size=*/64, /*max_blocks=*/4, /*num_layers=*/2);
  delegate.SetPoolPushProgress(/*uuid=*/12, /*expected_pushes_per_pool=*/1,
                               /*transfer_pool_indices=*/{1});
  BlockTransport transport(&delegate, 0);
  EXPECT_EQ(
      SpanPtrAndSize(transport.ResolveRecvBuffer(
          lib::PostMetadata{.uuid = 12,
                            .remote_id = 1,
                            .local_id = 1,
                            .op = lib::TransferOp::kBlockPushExplicit},
          {.shard = 0, .block_id = 0, .len = 64})),
      std::make_pair(delegate.block_data(0, /*layer_idx=*/1), size_t{64}));
  EXPECT_EQ(SpanPtrAndSize(transport.ResolveRecvBuffer(
                lib::PostMetadata{.uuid = 12,
                                  .remote_id = 1,
                                  .local_id = 0,
                                  .op = lib::TransferOp::kBlockPushExplicit},
                {.shard = 0, .block_id = 0, .len = 64})),
            kNullSpan);
}

// The transfer session's in-flight op is held from a Post's first resolved
// request until the Post completes.
TEST(PeregrineResolveRecvBufferLeaseTest, HeldFromFirstRequestToCompletion) {
  MockDelegate delegate(/*slice_size=*/64, /*max_blocks=*/4, /*num_layers=*/3,
                        /*num_shards=*/2);
  auto session = std::make_shared<StubReceiveSession>();
  delegate.RegisterSession(31, session);
  BlockTransport transport(&delegate, 0);
  const lib::PostMetadata post{.uuid = 31,
                               .remote_id = 1,
                               .local_id = 0,
                               .op = lib::TransferOp::kBlockPushExplicit};

  EXPECT_NE(SpanPtrAndSize(transport.ResolveRecvBuffer(
                post, {.shard = 0, .block_id = 0, .chunk_idx = 0, .len = 64})),
            kNullSpan);
  EXPECT_EQ(session->in_flight(), 1);
  // Further requests of the same Post reuse the op.
  EXPECT_NE(SpanPtrAndSize(transport.ResolveRecvBuffer(
                post, {.shard = 1, .block_id = 2, .chunk_idx = 0, .len = 64})),
            kNullSpan);
  EXPECT_EQ(session->in_flight(), 1);
  // A different Post of the same uuid (the other layer) takes its own op.
  const lib::PostMetadata other{.uuid = 31,
                                .remote_id = 1,
                                .local_id = 1,
                                .op = lib::TransferOp::kBlockPushExplicit};
  EXPECT_NE(SpanPtrAndSize(transport.ResolveRecvBuffer(
                other, {.shard = 0, .block_id = 1, .chunk_idx = 0, .len = 64})),
            kNullSpan);
  EXPECT_EQ(session->in_flight(), 2);

  // Completion releases exactly that Post's op (once per Post, not per
  // request) and does not take another.
  ABSL_EXPECT_OK(transport.OnRecvComplete(post, /*requests=*/{}));
  EXPECT_EQ(session->in_flight(), 1);
  ABSL_EXPECT_OK(session->GetStatus());
  // A completion that cannot be accounted (here: a second sender on a layer
  // that expects one) still releases the Post's op, with the error.
  ABSL_EXPECT_OK(transport.OnRecvComplete(
      lib::PostMetadata{.uuid = 31,
                        .remote_id = 2,
                        .local_id = 1,
                        .op = lib::TransferOp::kBlockPushExplicit},
      /*requests=*/{}));
  EXPECT_EQ(session->in_flight(), 1);
  EXPECT_THAT(transport.OnRecvComplete(other, /*requests=*/{}),
              StatusIs(absl::StatusCode::kAlreadyExists));
  EXPECT_EQ(session->in_flight(), 0);
  EXPECT_FALSE(session->GetStatus().ok());
}

TEST(PeregrineResolveRecvBufferLeaseTest, ConcurrentRequestsAdmitOnce) {
  // Concurrent requests of one Post admit it exactly once.
  MockDelegate delegate(/*slice_size=*/64, /*max_blocks=*/4, /*num_layers=*/1,
                        /*num_shards=*/4);
  auto session = std::make_shared<StubReceiveSession>();
  delegate.RegisterSession(36, session);
  BlockTransport transport(&delegate, 0);
  const lib::PostMetadata post{.uuid = 36,
                               .remote_id = 1,
                               .local_id = 0,
                               .op = lib::TransferOp::kBlockPushExplicit};

  constexpr int kThreads = 16;
  std::vector<std::thread> threads;
  std::vector<absl::Span<uint8_t>> bufs(kThreads);
  absl::Notification go;
  for (int i = 0; i < kThreads; ++i) {
    threads.emplace_back([&, i]() {
      go.WaitForNotification();
      bufs[i] = transport.ResolveRecvBuffer(
          post, {.shard = static_cast<uint32_t>(i % 4),
                 .block_id = i % 4,
                 .chunk_idx = 0,
                 .len = 64});
    });
  }
  go.Notify();
  for (std::thread& t : threads) t.join();

  for (int i = 0; i < kThreads; ++i) {
    EXPECT_EQ(SpanPtrAndSize(bufs[i]),
              std::make_pair(delegate.block_data(i % 4, /*layer_idx=*/0,
                                                 /*shard_idx=*/i % 4),
                             size_t{64}))
        << "request " << i;
  }
  EXPECT_EQ(session->in_flight(), 1);
  ABSL_EXPECT_OK(transport.OnRecvComplete(post, /*requests=*/{}));
  EXPECT_EQ(session->in_flight(), 0);
}

TEST(PeregrineResolveRecvBufferLeaseTest, ReleasedWhenARequestIsRefused) {
  MockDelegate delegate(64, 4, 1, 1);
  auto session = std::make_shared<StubReceiveSession>();
  delegate.RegisterSession(32, session);
  BlockTransport transport(&delegate, 0);
  const lib::PostMetadata post{.uuid = 32,
                               .remote_id = 1,
                               .local_id = 0,
                               .op = lib::TransferOp::kBlockPushExplicit};

  EXPECT_NE(SpanPtrAndSize(transport.ResolveRecvBuffer(
                post, {.shard = 0, .block_id = 0, .chunk_idx = 0, .len = 64})),
            kNullSpan);
  EXPECT_EQ(session->in_flight(), 1);
  // A bad request of an admitted Post: Peregrine drops the whole Post and
  // will never complete it, so the op is released now and the session fails.
  EXPECT_EQ(SpanPtrAndSize(transport.ResolveRecvBuffer(
                post, {.shard = 0, .block_id = 9, .chunk_idx = 0, .len = 64})),
            kNullSpan);
  EXPECT_EQ(session->in_flight(), 0);
  EXPECT_FALSE(session->GetStatus().ok());
  // Later requests of the refused Post re-run the gates, which the failed
  // transfer session refuses; a completion of it is not counted as a landing.
  EXPECT_EQ(SpanPtrAndSize(transport.ResolveRecvBuffer(
                post, {.shard = 0, .block_id = 0, .chunk_idx = 0, .len = 64})),
            kNullSpan);
  EXPECT_EQ(session->in_flight(), 0);
  EXPECT_THAT(transport.OnRecvComplete(post, {}),
              StatusIs(absl::StatusCode::kCancelled));
  EXPECT_EQ(session->in_flight(), 0);

  // uuid 0 has no transfer session to fail: a refused Post must not poison
  // the next push of the same layer.
  const lib::PostMetadata legacy{.uuid = 0,
                                 .remote_id = 1,
                                 .local_id = 0,
                                 .op = lib::TransferOp::kBlockPushExplicit};
  EXPECT_EQ(
      SpanPtrAndSize(transport.ResolveRecvBuffer(
          legacy, {.shard = 0, .block_id = 9, .chunk_idx = 0, .len = 64})),
      kNullSpan);
  EXPECT_NE(
      SpanPtrAndSize(transport.ResolveRecvBuffer(
          legacy, {.shard = 0, .block_id = 0, .chunk_idx = 0, .len = 64})),
      kNullSpan);

  // Mid-Post transport failure reported through OnRecvComplete releases the
  // held op and fails the transfer session.
  auto dropped_session = std::make_shared<StubReceiveSession>();
  delegate.RegisterSession(37, dropped_session);
  const lib::PostMetadata dropped{.uuid = 37,
                                  .remote_id = 1,
                                  .local_id = 0,
                                  .op = lib::TransferOp::kBlockPushExplicit};
  EXPECT_NE(
      SpanPtrAndSize(transport.ResolveRecvBuffer(
          dropped, {.shard = 0, .block_id = 0, .chunk_idx = 0, .len = 64})),
      kNullSpan);
  EXPECT_EQ(dropped_session->in_flight(), 1);
  EXPECT_THAT(transport.OnRecvComplete(
                  dropped, /*requests=*/{},
                  absl::UnavailableError("sender dropped mid-post")),
              StatusIs(absl::StatusCode::kUnavailable));
  EXPECT_EQ(dropped_session->in_flight(), 0);
  EXPECT_THAT(dropped_session->GetStatus(),
              StatusIs(absl::StatusCode::kUnavailable));
}

TEST(PeregrineResolveRecvBufferLeaseTest, NotTakenWhenSessionIsDraining) {
  MockDelegate delegate(64, 4, 1, 1);
  auto session = std::make_shared<StubReceiveSession>();
  session->Finish(absl::CancelledError("draining"));
  delegate.RegisterSession(33, session);
  BlockTransport transport(&delegate, 0);
  EXPECT_EQ(SpanPtrAndSize(transport.ResolveRecvBuffer(
                {.uuid = 33,
                 .remote_id = 1,
                 .local_id = 0,
                 .op = lib::TransferOp::kBlockPushExplicit},
                {.shard = 0, .block_id = 0, .chunk_idx = 0, .len = 64})),
            kNullSpan);
  EXPECT_EQ(session->in_flight(), 0);
}

TEST(PeregrineResolveRecvBufferLeaseTest, ReleasedByForgetPushProgress) {
  MockDelegate delegate(64, 4, 1, 1);
  auto session = std::make_shared<StubReceiveSession>();
  delegate.RegisterSession(34, session);
  BlockTransport transport(&delegate, 0);
  EXPECT_NE(SpanPtrAndSize(transport.ResolveRecvBuffer(
                {.uuid = 34,
                 .remote_id = 1,
                 .local_id = 0,
                 .op = lib::TransferOp::kBlockPushExplicit},
                {.shard = 0, .block_id = 0, .chunk_idx = 0, .len = 64})),
            kNullSpan);
  EXPECT_EQ(session->in_flight(), 1);
  // The transfer is torn down (failure / timeout) with the Post in flight.
  transport.ForgetPushProgress(34);
  EXPECT_EQ(session->in_flight(), 0);
  EXPECT_FALSE(session->GetStatus().ok());

  // A new transfer reuses the uuid. Late traffic of the old one is handled as
  // a fresh Post against the new transfer and leaves it balanced.
  auto reused = std::make_shared<StubReceiveSession>();
  delegate.RegisterSession(34, reused);
  ABSL_EXPECT_OK(
      transport.OnRecvComplete({.uuid = 34,
                                .remote_id = 1,
                                .local_id = 0,
                                .op = lib::TransferOp::kBlockPushExplicit},
                               /*requests=*/{}));
  EXPECT_EQ(reused->in_flight(), 0);
  ABSL_EXPECT_OK(reused->GetStatus());
}

TEST(PeregrineResolveRecvBufferLeaseTest,
     CompletionWithoutResolutionBracketsItself) {
  // A Post whose addresses the sender supplied never calls the resolver; its
  // completion takes and releases the op around the accounting, as before.
  MockDelegate delegate(64, 4, 1, 1);
  auto session = std::make_shared<StubReceiveSession>();
  delegate.RegisterSession(35, session);
  BlockTransport transport(&delegate, 0);
  ABSL_EXPECT_OK(
      transport.OnRecvComplete({.uuid = 35,
                                .remote_id = 1,
                                .local_id = 0,
                                .op = lib::TransferOp::kBlockPushExplicit},
                               /*requests=*/{}));
  EXPECT_EQ(session->in_flight(), 0);
  ABSL_EXPECT_OK(session->GetStatus());

  // A push session that completes while another Post it admitted is still in
  // flight keeps that Post's op until the Post completes.
  auto other = std::make_shared<StubReceiveSession>();
  delegate.RegisterSession(36, other);
  const lib::PostMetadata admitted{.uuid = 36,
                                   .remote_id = 1,
                                   .local_id = 0,
                                   .op = lib::TransferOp::kBlockPushExplicit};
  EXPECT_NE(
      SpanPtrAndSize(transport.ResolveRecvBuffer(
          admitted, {.shard = 0, .block_id = 0, .chunk_idx = 0, .len = 64})),
      kNullSpan);
  ABSL_EXPECT_OK(
      transport.OnRecvComplete({.uuid = 36,
                                .remote_id = 2,
                                .local_id = 0,
                                .op = lib::TransferOp::kBlockPushExplicit},
                               /*requests=*/{}));
  EXPECT_EQ(other->in_flight(), 1);
  EXPECT_THAT(transport.OnRecvComplete(admitted, /*requests=*/{}),
              StatusIs(absl::StatusCode::kAlreadyExists));
  EXPECT_EQ(other->in_flight(), 0);
}

TEST(PeregrineRecvOpDispatchTest, ResolverRejectsOpsOtherThanExplicitPush) {
  MockDelegate delegate(/*slice_size=*/64, /*max_blocks=*/4, /*num_layers=*/2,
                        /*num_shards=*/2);
  auto session = std::make_shared<StubReceiveSession>();
  delegate.RegisterSession(41, session);
  BlockTransport transport(&delegate, 0);
  const lib::RequestMetadata req{
      .shard = 1, .block_id = 2, .chunk_idx = 0, .len = 64};

  for (const lib::TransferOp op :
       {lib::TransferOp::kBlockPull, lib::TransferOp::kBlockPush,
        static_cast<lib::TransferOp>(0), static_cast<lib::TransferOp>(0x7F)}) {
    EXPECT_EQ(SpanPtrAndSize(transport.ResolveRecvBuffer(
                  {.uuid = 41, .remote_id = 1, .local_id = 1, .op = op}, req)),
              kNullSpan)
        << "op=" << static_cast<int>(op);
    EXPECT_EQ(session->in_flight(), 0) << "op=" << static_cast<int>(op);
  }

  // The same request as an explicit push resolves and admits the Post.
  EXPECT_EQ(
      SpanPtrAndSize(transport.ResolveRecvBuffer(
          {.uuid = 41,
           .remote_id = 1,
           .local_id = 1,
           .op = lib::TransferOp::kBlockPushExplicit},
          req)),
      std::make_pair(delegate.block_data(2, /*layer_idx=*/1, /*shard_idx=*/1),
                     size_t{64}));
  EXPECT_EQ(session->in_flight(), 1);
}

TEST(PeregrineRecvOpDispatchTest, CompletionRejectsOpsOtherThanExplicitPush) {
  MultiSenderReceiverDelegate delegate(/*slice_size=*/64, /*max_blocks=*/1,
                                       /*num_layers=*/1, /*num_shards=*/2);
  delegate.ExpectSenders(/*uuid=*/42, /*senders=*/1);
  BlockTransport transport(&delegate, 0);

  for (const lib::TransferOp op :
       {lib::TransferOp::kBlockPull, lib::TransferOp::kBlockPush,
        static_cast<lib::TransferOp>(0), static_cast<lib::TransferOp>(0x7F)}) {
    EXPECT_THAT(transport.OnRecvComplete(
                    {.uuid = 42, .remote_id = 1, .local_id = 0, .op = op},
                    /*requests=*/{}),
                StatusIs(absl::StatusCode::kUnimplemented,
                         HasSubstr(absl::StrCat("op=", static_cast<int>(op),
                                                " (uuid=42"))));
    EXPECT_EQ(delegate.layer_completion_count(), 0)
        << "op=" << static_cast<int>(op);
  }

  // The rejected Posts were not counted as sender 1's push.
  ABSL_EXPECT_OK(
      transport.OnRecvComplete({.uuid = 42,
                                .remote_id = 1,
                                .local_id = 0,
                                .op = lib::TransferOp::kBlockPushExplicit},
                               /*requests=*/{}));
  EXPECT_EQ(delegate.layer_completion_count(), 1);
}

}  // namespace
}  // namespace transport
}  // namespace tpu_raiden

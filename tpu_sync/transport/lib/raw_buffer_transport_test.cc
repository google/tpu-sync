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

#include "tpu_sync/transport/lib/raw_buffer_transport.h"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>  // NOLINT
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <thread>  // NOLINT
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/log_severity.h"
#include "absl/base/thread_annotations.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/flat_hash_map.h"
#include "absl/flags/flag.h"
#include "absl/flags/reflection.h"
#include "absl/log/check.h"
#include "absl/log/scoped_mock_log.h"
#include "absl/random/random.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/synchronization/notification.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "grpcpp/channel.h"
#include "grpcpp/server.h"
#include "grpcpp/server_builder.h"
#include "grpcpp/support/channel_arguments.h"
#include "peregrine/src/api/v1/conn_util.h"
#include "peregrine/src/api/v1/psp/psp.h"
#include "peregrine/src/api/v1/rate_limiter.h"
#include "peregrine/src/api/v1/socket_util.h"
#include "xla/tsl/concurrency/future.h"
#include "tpu_sync/fault_injection/fault_injector.h"
#include "tpu_sync/fault_injection/hooks.h"
#include "tpu_sync/telemetry/metrics_api.h"
#include "tpu_sync/telemetry/metrics_backend.h"
#include "tpu_sync/transport/buffer_push_task.h"
#include "tpu_sync/transport/lib/chunk.h"
#include "tpu_sync/transport/lib/chunk_serializer.h"
#include "tpu_sync/transport/lib/psp/peregrine_control_service.h"
#include "tpu_sync/transport/lib/psp/psp_syscall_mock.h"  // NOLINT
#include "tpu_sync/transport/lib/raw_buffer_transport_delegate.h"
#include "tpu_sync/transport/transfer_session.h"

namespace tpu_raiden::transport::lib {
namespace {

using ::peregrine::v1::ConnectToPeer;
using ::peregrine::v1::IsPspSupported;
using ::peregrine::v1::ReadExact;
using ::peregrine::v1::WriteExact;

class ScopedEnvVar {
 public:
  ScopedEnvVar(const char* name, const char* value) : name_(name) {
    const char* old = std::getenv(name);
    if (old != nullptr) {
      old_value_ = old;
    }
    if (value != nullptr) {
      setenv(name, value, 1);
    } else {
      unsetenv(name);
    }
  }

  ~ScopedEnvVar() {
    if (old_value_.has_value()) {
      setenv(name_.c_str(), old_value_->c_str(), 1);
    } else {
      unsetenv(name_.c_str());
    }
  }

  ScopedEnvVar(const ScopedEnvVar&) = delete;
  ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;

 private:
  std::string name_;
  std::optional<std::string> old_value_;
};

bool AllZero(absl::Span<const uint8_t> data) {
  for (uint8_t b : data) {
    if (b != 0) return false;
  }
  return true;
}

void RandomNonZero(absl::Span<uint8_t> data) {
  thread_local absl::BitGen bitgen;
  for (uint8_t& b : data) {
    b = absl::Uniform<uint8_t>(absl::IntervalClosedClosed, bitgen, 0x01, 0xff);
  }
}

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::_;
using ::testing::AllOf;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::Eq;
using ::testing::FieldsAre;
using ::testing::Ge;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Ne;
using ::testing::Not;
using ::testing::Pointwise;
using ::testing::SizeIs;
using ::testing::UnorderedElementsAre;
using ::testing::UnorderedElementsAreArray;

constexpr int kLocalPort = 0;
constexpr size_t kBufferId = 0;
constexpr size_t kSrcShardIdx = 0;
constexpr size_t kDstShardIdx = 0;

// Generous upper bound for the receiver worker thread to run the delegate
// notifications, which happen after the batch is acknowledged on the wire.
constexpr absl::Duration kNotificationTimeout = absl::Seconds(30);

// Settling time used by negative assertions ("no further notification fires").
constexpr absl::Duration kQuiesceDelay = absl::Milliseconds(200);

// Read-stall timeout that tests give receivers
// (RawBufferTransport::SetAcceptedReadStallTimeout()).
constexpr absl::Duration kReadStallTimeout = absl::Milliseconds(200);

// How long a hand-rolled sender waits for an ACK: far longer than
// kReadStallTimeout, so a receiver that closes the connection does it first.
constexpr absl::Duration kAckTimeout = absl::Seconds(30);

std::string GetIpPort(const RawBufferTransport& transport) {
  return "localhost:" + std::to_string(transport.local_port());
}

class RawMockDelegate : public RawBufferTransportDelegate {
 public:
  explicit RawMockDelegate(size_t buffer_size) : buffer_(buffer_size, 0) {
    DCHECK(AllZero(buffer_));
  }

  using RawBufferTransportDelegate::GetHostBuffer;

  absl::StatusOr<absl::Span<const uint8_t>> GetHostBuffer(
      size_t buffer_id, size_t shard_idx) const override {
    if (buffer_.data() == nullptr) {
      return absl::FailedPreconditionError(absl::StrCat("buffer_id ", buffer_id,
                                                        " shard ", shard_idx,
                                                        " has no host buffer"));
    }
    return absl::Span<const uint8_t>(buffer_);
  }

  struct ReceiveEvent {
    enum class Kind { kSpan, kData };
    Kind kind;
    uint64_t uuid = 0;
    std::optional<double> span_ms;
  };

  void OnTransferReceiveSpanRecorded(uint64_t uuid,
                                     double recv_span_ms) override {
    absl::MutexLock lock(mu_);
    receive_events_.push_back(
        {ReceiveEvent::Kind::kSpan, uuid, recv_span_ms});
  }

  absl::Status OnDataReceived(uint64_t uuid = 0) override {
    std::function<void(uint64_t)> cb;
    {
      absl::MutexLock lock(mu_);
      on_data_received_called_ = true;
      ++data_event_count_;
      receive_events_.push_back(
          {ReceiveEvent::Kind::kData, uuid, std::nullopt});
      cb = on_data_received_callback_;
    }
    if (cb) {
      cb(uuid);
    }
    return absl::OkStatus();
  }

  void SetOnDataReceivedCallback(std::function<void(uint64_t)> cb) {
    absl::MutexLock lock(mu_);
    on_data_received_callback_ = std::move(cb);
  }

  absl::Status OnLayerDataReceived(size_t layer_idx,
                                   uint64_t uuid = 0) override {
    absl::MutexLock lock(mu_);
    layer_triggers_.push_back(layer_idx);
    return absl::OkStatus();
  }

  void SetPeerChannel(absl::string_view peer,
                      std::shared_ptr<grpc::Channel> channel) {
    absl::MutexLock lock(mu_);
    peer_channels_[std::string(peer)] = std::move(channel);
  }

  std::shared_ptr<grpc::Channel> GetPeregrineChannel(
      absl::string_view peer) override {
    absl::MutexLock lock(mu_);
    auto it = peer_channels_.find(peer);
    if (it != peer_channels_.end()) {
      return it->second;
    }
    return default_channel_;
  }

  uint8_t* data() { return buffer_.data(); }
  absl::Span<uint8_t> DataSpan() { return absl::MakeSpan(buffer_); }
  absl::Span<const uint8_t> DataSpan(size_t offset, size_t length) {
    return absl::MakeConstSpan(buffer_.data() + offset, length);
  }

  bool on_data_received() const {
    absl::MutexLock lock(mu_);
    return on_data_received_called_;
  }

  // Layer indices passed to `OnLayerDataReceived()`, in notification order.
  std::vector<size_t> layer_triggers() const {
    absl::MutexLock lock(mu_);
    return layer_triggers_;
  }

  // Waits until at least `count` layer notifications have been observed.
  // Returns false on timeout.
  bool WaitForLayerTriggers(size_t count, absl::Duration timeout) const {
    const auto reached = [this, count]() ABSL_SHARED_LOCKS_REQUIRED(mu_) {
      return layer_triggers_.size() >= count;
    };
    absl::MutexLock lock(mu_);
    return mu_.AwaitWithTimeout(absl::Condition(&reached), timeout);
  }

  // Waits until `OnDataReceived()` has been called. Returns false on timeout.
  bool WaitForDataReceived(absl::Duration timeout) const {
    const auto received = [this]() ABSL_SHARED_LOCKS_REQUIRED(mu_) {
      return on_data_received_called_;
    };
    absl::MutexLock lock(mu_);
    return mu_.AwaitWithTimeout(absl::Condition(&received), timeout);
  }

  bool WaitForDataEventCount(size_t count, absl::Duration timeout) const {
    const auto reached = [this, count]() ABSL_SHARED_LOCKS_REQUIRED(mu_) {
      return data_event_count_ >= count;
    };
    absl::MutexLock lock(mu_);
    return mu_.AwaitWithTimeout(absl::Condition(&reached), timeout);
  }

  std::vector<ReceiveEvent> receive_events() const {
    absl::MutexLock lock(mu_);
    return receive_events_;
  }

  void ClearReceiveEvents() {
    absl::MutexLock lock(mu_);
    receive_events_.clear();
    data_event_count_ = 0;
  }

 private:
  std::vector<uint8_t> buffer_;
  mutable absl::Mutex mu_;
  bool on_data_received_called_ ABSL_GUARDED_BY(mu_) = false;
  size_t data_event_count_ ABSL_GUARDED_BY(mu_) = 0;
  std::vector<ReceiveEvent> receive_events_ ABSL_GUARDED_BY(mu_);
  std::function<void(uint64_t)> on_data_received_callback_ ABSL_GUARDED_BY(mu_);
  std::vector<size_t> layer_triggers_ ABSL_GUARDED_BY(mu_);
  std::shared_ptr<grpc::Channel> default_channel_ ABSL_GUARDED_BY(mu_);
  absl::flat_hash_map<std::string, std::shared_ptr<grpc::Channel>>
      peer_channels_ ABSL_GUARDED_BY(mu_);
};

// Builds one single-byte push task per entry of `layer_ids`, sending
// `payload[i]` to destination offset `i` so that chunks of different layers do
// not overlap in the (shared) mock destination buffer.
std::vector<BufferPushTask> MakeSingleBytePushTasks(
    absl::string_view dst_addr, absl::Span<const size_t> layer_ids,
    const std::vector<uint8_t>& payload) {
  CHECK_EQ(layer_ids.size(), payload.size());
  std::vector<BufferPushTask> tasks;
  tasks.reserve(layer_ids.size());
  for (size_t i = 0; i < layer_ids.size(); ++i) {
    tasks.push_back({
        .peer = std::string(dst_addr),
        .buffer_id = layer_ids[i],
        .dst_shard_idx = kDstShardIdx,
        .dst_offset_bytes = i,
        .data_ptr = &payload[i],
        .size_bytes = 1,
    });
  }
  return tasks;
}

class RawBufferTransportTest : public ::testing::TestWithParam<bool> {
 protected:
  void SetUp() override {
    if (GetParam() && !IsPspSupported()) {
      GTEST_SKIP() << "PSP-TCP is unimplemented.";
    }
    absl::SetFlag(&FLAGS_peregrine_enable_psp_tcp, GetParam());
  }

  void TearDown() override {
    for (auto& entry : servers_) {
      if (entry.server) {
        entry.server->Shutdown();
      }
    }
    servers_.clear();
  }

  std::shared_ptr<grpc::Channel> StartControlServer(
      RawBufferTransport* transport) {
    auto service =
        std::make_unique<PeregrineControlServiceImpl>(transport);
    grpc::ServerBuilder builder;
    builder.RegisterService(service.get());
    std::unique_ptr<grpc::Server> server = builder.BuildAndStart();
    std::shared_ptr<grpc::Channel> channel =
        server->InProcessChannel(grpc::ChannelArguments());
    servers_.push_back({std::move(service), std::move(server), channel});
    return channel;
  }

  void BindControlChannels(RawBufferTransport* transport1,
                           RawMockDelegate* delegate1,
                           RawBufferTransport* transport2,
                           RawMockDelegate* delegate2) {
    auto ch1 = StartControlServer(transport1);
    auto ch2 = StartControlServer(transport2);
    delegate1->SetPeerChannel(GetIpPort(*transport2), ch2);
    delegate2->SetPeerChannel(GetIpPort(*transport1), ch1);
  }

 private:
  struct ServerEntry {
    std::unique_ptr<PeregrineControlServiceImpl> service;
    std::unique_ptr<grpc::Server> server;
    std::shared_ptr<grpc::Channel> channel;
  };
  std::vector<ServerEntry> servers_;
};

TEST_P(RawBufferTransportTest, PullBufferCorrectness) {
  // Set up src/dst buffers.
  constexpr size_t size = 64 * 1024;
  RawMockDelegate src(size);
  RawMockDelegate dst(size);
  RandomNonZero(src.DataSpan());

  // Pre-condition: all the dst bytes are not equal to the src.
  ASSERT_THAT(dst.DataSpan(), Pointwise(Ne(), src.DataSpan()));

  // Create two transports.
  RawBufferTransport src_transport(&src, kLocalPort);
  RawBufferTransport dst_transport(&dst, kLocalPort);
  BindControlChannels(&src_transport, &src, &dst_transport, &dst);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  // Pull a buffer segment from src to dst.
  const std::string src_addr = GetIpPort(src_transport);
  constexpr size_t kLen = 62 * 1024;
  constexpr size_t kSrcOffset = 512;
  constexpr size_t kDstOffset = 1024;
  const auto pull_res =
      dst_transport.PullBuffer(src_addr, kBufferId, kSrcShardIdx, kSrcOffset,
                               kDstShardIdx, kDstOffset, kLen);
  ASSERT_OK(pull_res) << pull_res.message();

  // Post-condition: only the copied dst bytes are equal to the src.
  EXPECT_THAT(dst.DataSpan(0, kDstOffset), Each(Eq(0)));
  EXPECT_THAT(dst.DataSpan(kDstOffset, kLen),
              Pointwise(Eq(), src.DataSpan(kSrcOffset, kLen)));
  EXPECT_THAT(dst.DataSpan(kDstOffset + kLen, size - kDstOffset - kLen),
              Each(Eq(0)));
}

TEST_P(RawBufferTransportTest, PushBuffersCorrectness) {
  // Set up src/dst buffers.
  constexpr size_t size = 128 * 1024;
  RawMockDelegate src(size);
  RawMockDelegate dst1(size);
  RawMockDelegate dst2(size);

  // Create transports.
  RawBufferTransport src_transport(&src, kLocalPort);
  RawBufferTransport dst_transport1(&dst1, kLocalPort);
  RawBufferTransport dst_transport2(&dst2, kLocalPort);
  auto ch1 = StartControlServer(&dst_transport1);
  auto ch2 = StartControlServer(&dst_transport2);
  const std::string dst1_addr = GetIpPort(dst_transport1);
  const std::string dst2_addr = GetIpPort(dst_transport2);
  src.SetPeerChannel(dst1_addr, ch1);
  src.SetPeerChannel(dst2_addr, ch2);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  // Prepare multiple payloads.
  std::vector<uint8_t> payload1(1024);
  std::vector<uint8_t> payload2(2048);
  std::vector<uint8_t> payload3(4096);
  std::vector<uint8_t> payload4(8192);
  RandomNonZero(absl::MakeSpan(payload1));
  RandomNonZero(absl::MakeSpan(payload2));
  RandomNonZero(absl::MakeSpan(payload3));
  RandomNonZero(absl::MakeSpan(payload4));

  uint64_t uuid = 12345;
  // dst1 expects 2 chunks, dst2 expects 2 chunks.
  ASSERT_OK(dst_transport1.RegisterExpectedChunks(uuid, 2));
  ASSERT_OK(dst_transport2.RegisterExpectedChunks(uuid, 2));

  // Interleave tasks between dst1 and dst2 to test sorting.
  std::vector<BufferPushTask> tasks = {
      {.peer = dst1_addr,
       .buffer_id = kBufferId,
       .dst_shard_idx = kDstShardIdx,
       .dst_offset_bytes = 0,
       .data_ptr = payload1.data(),
       .size_bytes = payload1.size()},
      {.peer = dst2_addr,
       .buffer_id = kBufferId,
       .dst_shard_idx = kDstShardIdx,
       .dst_offset_bytes = 0,
       .data_ptr = payload2.data(),
       .size_bytes = payload2.size()},
      {.peer = dst1_addr,
       .buffer_id = kBufferId,
       .dst_shard_idx = kDstShardIdx,
       .dst_offset_bytes = 4096,
       .data_ptr = payload3.data(),
       .size_bytes = payload3.size()},
      {.peer = dst2_addr,
       .buffer_id = kBufferId,
       .dst_shard_idx = kDstShardIdx,
       .dst_offset_bytes = 8192,
       .data_ptr = payload4.data(),
       .size_bytes = payload4.size()},
  };

  const auto push_res =
      src_transport.PushBuffers(tasks, /*parallelism=*/2, uuid);
  EXPECT_OK(push_res) << push_res.message();

  // Post-condition: check payloads at correct offsets for dst1.
  EXPECT_THAT(dst1.DataSpan(0, payload1.size()),
              Pointwise(Eq(), absl::MakeConstSpan(payload1)));
  EXPECT_THAT(dst1.DataSpan(4096, payload3.size()),
              Pointwise(Eq(), absl::MakeConstSpan(payload3)));
  EXPECT_TRUE(dst1.WaitForDataReceived(kNotificationTimeout));

  // Post-condition: check payloads at correct offsets for dst2.
  EXPECT_THAT(dst2.DataSpan(0, payload2.size()),
              Pointwise(Eq(), absl::MakeConstSpan(payload2)));
  EXPECT_THAT(dst2.DataSpan(8192, payload4.size()),
              Pointwise(Eq(), absl::MakeConstSpan(payload4)));
  EXPECT_TRUE(dst2.WaitForDataReceived(kNotificationTimeout));
}

TEST_P(RawBufferTransportTest, PushBuffersPreservesFirstSeenPeerOrder) {
  constexpr size_t size = 16 * 1024;
  RawMockDelegate src(size);
  RawMockDelegate dst1(size);
  RawMockDelegate dst2(size);

  RawBufferTransport src_transport(&src, kLocalPort);
  RawBufferTransport dst_transport1(&dst1, kLocalPort);
  RawBufferTransport dst_transport2(&dst2, kLocalPort);
  auto ch1 = StartControlServer(&dst_transport1);
  auto ch2 = StartControlServer(&dst_transport2);
  const std::string dst1_addr = GetIpPort(dst_transport1);
  const std::string dst2_addr = GetIpPort(dst_transport2);
  src.SetPeerChannel(dst1_addr, ch1);
  src.SetPeerChannel(dst2_addr, ch2);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  std::vector<uint8_t> payload1(1024);
  std::vector<uint8_t> payload2(1024);
  RandomNonZero(absl::MakeSpan(payload1));
  RandomNonZero(absl::MakeSpan(payload2));

  // Determine which peer address is lexicographically larger.
  // We place the lexicographically LARGER peer first in `tasks`.
  // Alphabetical sorting would schedule the smaller peer first.
  // First-seen ordering must schedule the larger peer first.
  const bool dst1_is_larger = dst1_addr > dst2_addr;
  const std::string& first_peer = dst1_is_larger ? dst1_addr : dst2_addr;
  const std::string& second_peer = dst1_is_larger ? dst2_addr : dst1_addr;
  RawMockDelegate& first_delegate = dst1_is_larger ? dst1 : dst2;
  RawMockDelegate& second_delegate = dst1_is_larger ? dst2 : dst1;
  RawBufferTransport& first_transport =
      dst1_is_larger ? dst_transport1 : dst_transport2;
  RawBufferTransport& second_transport =
      dst1_is_larger ? dst_transport2 : dst_transport1;

  constexpr uint64_t uuid = 998877;
  ASSERT_OK(first_transport.RegisterExpectedChunks(uuid, 2));
  ASSERT_OK(second_transport.RegisterExpectedChunks(uuid, 2));

  absl::Mutex log_mu;
  std::vector<std::string> received_order;
  first_delegate.SetOnDataReceivedCallback([&](uint64_t) {
    absl::MutexLock lock(log_mu);
    received_order.push_back(first_peer);
  });
  second_delegate.SetOnDataReceivedCallback([&](uint64_t) {
    absl::MutexLock lock(log_mu);
    received_order.push_back(second_peer);
  });

  // Interleave tasks starting with `first_peer`.
  std::vector<BufferPushTask> tasks = {
      {.peer = first_peer,
       .buffer_id = kBufferId,
       .dst_shard_idx = kDstShardIdx,
       .dst_offset_bytes = 0,
       .data_ptr = payload1.data(),
       .size_bytes = payload1.size()},
      {.peer = second_peer,
       .buffer_id = kBufferId,
       .dst_shard_idx = kDstShardIdx,
       .dst_offset_bytes = 0,
       .data_ptr = payload2.data(),
       .size_bytes = payload2.size()},
      {.peer = first_peer,
       .buffer_id = kBufferId,
       .dst_shard_idx = kDstShardIdx,
       .dst_offset_bytes = 2048,
       .data_ptr = payload1.data(),
       .size_bytes = payload1.size()},
      {.peer = second_peer,
       .buffer_id = kBufferId,
       .dst_shard_idx = kDstShardIdx,
       .dst_offset_bytes = 2048,
       .data_ptr = payload2.data(),
       .size_bytes = payload2.size()},
  };

  const auto push_res =
      src_transport.PushBuffers(tasks, /*parallelism=*/1, uuid);
  ASSERT_OK(push_res) << push_res.message();

  ASSERT_TRUE(first_delegate.WaitForDataReceived(kNotificationTimeout));
  ASSERT_TRUE(second_delegate.WaitForDataReceived(kNotificationTimeout));

  // Verify that `first_peer` (lexicographically greater) received its batch
  // and triggered OnDataReceived before `second_peer`.
  {
    absl::MutexLock lock(log_mu);
    EXPECT_THAT(received_order, ElementsAre(first_peer, second_peer));
  }
}

TEST_P(RawBufferTransportTest, RejectsOutOfBounds) {
  // Set up src/dst buffers.
  constexpr size_t size = 1024;
  RawMockDelegate src(size);
  RawMockDelegate dst(size);

  // Create two transports.
  RawBufferTransport src_transport(&src, 0);
  RawBufferTransport dst_transport(&dst, 0);
  BindControlChannels(&src_transport, &src, &dst_transport, &dst);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  // Pulling an out-of-bounds buffer segment from src to dst should fail.
  const std::string src_addr = GetIpPort(src_transport);
  constexpr size_t kSrcOffset = 0;
  constexpr size_t kDstOffset = size / 2;
  constexpr size_t kLen = size / 2 + 1;
  static_assert(kDstOffset + kLen > size);
  const auto pull_res =
      dst_transport.PullBuffer(src_addr, kBufferId, kSrcShardIdx, kSrcOffset,
                               kDstShardIdx, kDstOffset, kLen);
  EXPECT_FALSE(pull_res.ok()) << pull_res.message();
}

TEST_P(RawBufferTransportTest, RejectsWrappingAndOutOfBoundsPushAndPull) {
  // Set up src/dst buffers.
  constexpr size_t size = 1024;
  RawMockDelegate src(size);
  RawMockDelegate dst(size);

  // Create two transports.
  RawBufferTransport src_transport(&src, 0);
  RawBufferTransport dst_transport(&dst, 0);
  BindControlChannels(&src_transport, &src, &dst_transport, &dst);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  const std::string dst_addr = GetIpPort(dst_transport);
  const std::string src_addr = GetIpPort(src_transport);

  // Test wrapping offset:
  // 0xFFFFF000 (about 4 GiB, 8 KiB size): wraps around 32 bits if checked
  // with 32-bit addition (0xFFFFF000 + 0x2000 = 0x1000 <= host_size).
  constexpr uint32_t wrap_offset = 0xFFFFF000;
  constexpr uint32_t kWrapSize = 0x2000;

  // 1. Verify push with wrapping offset + size is rejected on the wire.
  {
    auto client_fd_or = ConnectToPeer(dst_addr);
    ASSERT_OK(client_fd_or);
    const int client_fd = *client_fd_or;

    ChunkHeader header = {};
    header.version = 1;
    header.op = kOpBufferPush;
    header.buffer_id = 0;
    header.remote_id = wrap_offset;
    header.local_id = 0;
    header.count_or_size = kWrapSize;
    header.uuid = 42;

    const auto s_header = SerializeChunkHeader(header);
    ASSERT_OK(WriteExact(client_fd, s_header.data(), s_header.size()));

    // Server should reject destination out of bounds and close socket without
    // reading/writing payload or sending ACK=1.
    uint8_t ack = 0;
    const auto read_res = ReadExact(client_fd, &ack, 1);
    EXPECT_FALSE(read_res.ok());
    close(client_fd);
  }

  // 2. Verify pull with wrapping offset + size is rejected on the wire.
  {
    auto client_fd_or = ConnectToPeer(src_addr);
    ASSERT_OK(client_fd_or);
    const int client_fd = *client_fd_or;

    ChunkHeader header = {};
    header.version = 1;
    header.op = kOpBufferPull;
    header.buffer_id = 0;
    header.remote_id = wrap_offset;
    header.local_id = 0;
    header.count_or_size = kWrapSize;
    header.uuid = 43;

    const auto s_header = SerializeChunkHeader(header);
    ASSERT_OK(WriteExact(client_fd, s_header.data(), s_header.size()));

    // Server should reject source out of bounds and close socket without
    // sending data.
    std::vector<uint8_t> dummy(kWrapSize);
    const auto read_res = ReadExact(client_fd, dummy.data(), dummy.size());
    EXPECT_FALSE(read_res.ok());
    close(client_fd);
  }

  // 3. Verify PullBuffer with wrapping destination offset is rejected.
  const auto pull_res = dst_transport.PullBuffer(
      src_addr, kBufferId, kSrcShardIdx, /*src_offset_bytes=*/0, kDstShardIdx,
      /*dst_offset_bytes=*/wrap_offset, /*size_bytes=*/kWrapSize);
  EXPECT_FALSE(pull_res.ok());
  EXPECT_THAT(pull_res.message(), ::testing::HasSubstr("out of bounds"));
}

TEST_P(RawBufferTransportTest, PushBuffersCoalescedCorrectness) {
  // Set up src/dst buffers.
  constexpr size_t size = 128 * 1024;
  RawMockDelegate src(size);
  RawMockDelegate dst1(size);
  RawMockDelegate dst2(size);

  // Create transports. Pass 4096 to enable coalescing for the sender.
  RawBufferTransport src_transport(&src, kLocalPort, /*local_ips=*/{},
                                    /*custom_request_handler=*/nullptr,
                                    /*coalesce_window_bytes=*/4096);
  RawBufferTransport dst_transport1(&dst1, kLocalPort);
  RawBufferTransport dst_transport2(&dst2, kLocalPort);
  auto ch1 = StartControlServer(&dst_transport1);
  auto ch2 = StartControlServer(&dst_transport2);
  const std::string dst1_addr = GetIpPort(dst_transport1);
  const std::string dst2_addr = GetIpPort(dst_transport2);
  src.SetPeerChannel(dst1_addr, ch1);
  src.SetPeerChannel(dst2_addr, ch2);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  // Prepare multiple payloads.
  std::vector<uint8_t> payload1(1024);
  std::vector<uint8_t> payload2(2048);
  std::vector<uint8_t> payload3(4096);
  std::vector<uint8_t> payload4(8192);
  RandomNonZero(absl::MakeSpan(payload1));
  RandomNonZero(absl::MakeSpan(payload2));
  RandomNonZero(absl::MakeSpan(payload3));
  RandomNonZero(absl::MakeSpan(payload4));

  uint64_t uuid = 12345;
  // dst1 expects 2 chunks, dst2 expects 2 chunks.
  ASSERT_OK(dst_transport1.RegisterExpectedChunks(uuid, 2));
  ASSERT_OK(dst_transport2.RegisterExpectedChunks(uuid, 2));

  // Interleave tasks between dst1 and dst2 to test sorting.
  std::vector<BufferPushTask> tasks = {
      {.peer = dst1_addr,
       .buffer_id = kBufferId,
       .dst_shard_idx = kDstShardIdx,
       .dst_offset_bytes = 0,
       .data_ptr = payload1.data(),
       .size_bytes = payload1.size()},
      {.peer = dst2_addr,
       .buffer_id = kBufferId,
       .dst_shard_idx = kDstShardIdx,
       .dst_offset_bytes = 0,
       .data_ptr = payload2.data(),
       .size_bytes = payload2.size()},
      {.peer = dst1_addr,
       .buffer_id = kBufferId,
       .dst_shard_idx = kDstShardIdx,
       .dst_offset_bytes = 4096,
       .data_ptr = payload3.data(),
       .size_bytes = payload3.size()},
      {.peer = dst2_addr,
       .buffer_id = kBufferId,
       .dst_shard_idx = kDstShardIdx,
       .dst_offset_bytes = 8192,
       .data_ptr = payload4.data(),
       .size_bytes = payload4.size()},
  };

  const auto push_res =
      src_transport.PushBuffers(tasks, /*parallelism=*/2, uuid);
  EXPECT_OK(push_res) << push_res.message();

  // Post-condition: check payloads at correct offsets for dst1.
  EXPECT_THAT(dst1.DataSpan(0, payload1.size()),
              Pointwise(Eq(), absl::MakeConstSpan(payload1)));
  EXPECT_THAT(dst1.DataSpan(4096, payload3.size()),
              Pointwise(Eq(), absl::MakeConstSpan(payload3)));
  EXPECT_TRUE(dst1.WaitForDataReceived(kNotificationTimeout));

  // Post-condition: check payloads at correct offsets for dst2.
  EXPECT_THAT(dst2.DataSpan(0, payload2.size()),
              Pointwise(Eq(), absl::MakeConstSpan(payload2)));
  EXPECT_THAT(dst2.DataSpan(8192, payload4.size()),
              Pointwise(Eq(), absl::MakeConstSpan(payload4)));
  EXPECT_TRUE(dst2.WaitForDataReceived(kNotificationTimeout));
}

TEST_P(RawBufferTransportTest, PushBuffersLargeBatchCorrectness) {
  constexpr size_t num_tasks = 1025;  // IOV_MAX (1024) + 1
  constexpr size_t buffer_size = num_tasks;

  RawMockDelegate src(buffer_size);
  RawMockDelegate dst(buffer_size);

  // Create transports. Coalescing is disabled by default (0).
  RawBufferTransport src_transport(&src, kLocalPort);
  RawBufferTransport dst_transport(&dst, kLocalPort);
  BindControlChannels(&src_transport, &src, &dst_transport, &dst);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  const std::string dst_addr = GetIpPort(dst_transport);

  std::vector<uint8_t> payload(num_tasks);
  RandomNonZero(absl::MakeSpan(payload));

  uint64_t uuid = 99999;
  ASSERT_OK(dst_transport.RegisterExpectedChunks(uuid, num_tasks));

  std::vector<BufferPushTask> tasks;
  tasks.reserve(num_tasks);
  for (size_t i = 0; i < num_tasks; ++i) {
    tasks.push_back({
        .peer = dst_addr,
        .buffer_id = kBufferId,
        .dst_shard_idx = kDstShardIdx,
        .dst_offset_bytes = i,
        .data_ptr = &payload[i],
        .size_bytes = 1,
    });
  }

  const auto push_res =
      src_transport.PushBuffers(tasks, /*parallelism=*/1, uuid);
  EXPECT_OK(push_res) << push_res.message();

  // Verify all bytes were received.
  EXPECT_THAT(dst.DataSpan(0, num_tasks),
              Pointwise(Eq(), absl::MakeConstSpan(payload)));
  EXPECT_TRUE(dst.WaitForDataReceived(kNotificationTimeout));
}

TEST_P(RawBufferTransportTest,
       PushBuffersTriggersOnDataReceivedWhenChunksExceedOrEqualExpected) {
  constexpr size_t num_tasks = 4;
  constexpr size_t buffer_size = num_tasks;

  RawMockDelegate src(buffer_size);
  RawMockDelegate dst(buffer_size);

  RawBufferTransport src_transport(&src, kLocalPort);
  RawBufferTransport dst_transport(&dst, kLocalPort);
  BindControlChannels(&src_transport, &src, &dst_transport, &dst);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  const std::string dst_addr = GetIpPort(dst_transport);

  std::vector<uint8_t> payload(num_tasks);
  RandomNonZero(absl::MakeSpan(payload));

  uint64_t uuid = 12345;
  // Register 3 expected chunks, but push 4 chunks (completed >= expected).
  ASSERT_OK(dst_transport.RegisterExpectedChunks(uuid, 3));

  std::vector<BufferPushTask> tasks;
  tasks.reserve(num_tasks);
  for (size_t i = 0; i < num_tasks; ++i) {
    tasks.push_back({
        .peer = dst_addr,
        .buffer_id = kBufferId,
        .dst_shard_idx = kDstShardIdx,
        .dst_offset_bytes = i,
        .data_ptr = &payload[i],
        .size_bytes = 1,
    });
  }

  const auto push_res =
      src_transport.PushBuffers(tasks, /*parallelism=*/1, uuid);
  EXPECT_OK(push_res) << push_res.message();

  EXPECT_THAT(dst.DataSpan(0, num_tasks),
              Pointwise(Eq(), absl::MakeConstSpan(payload)));
  EXPECT_TRUE(dst.WaitForDataReceived(kNotificationTimeout));
}

TEST_P(RawBufferTransportTest, PushBuffersStridedCorrectness) {
  constexpr size_t slice_size = 128;
  constexpr size_t count = 1050;  // Exceeds IOV_MAX (1024)
  constexpr size_t dst_stride = 512;
  constexpr size_t total_payload_bytes = count * slice_size;
  constexpr size_t dst_buffer_size = (count - 1) * dst_stride + slice_size;

  RawMockDelegate src(total_payload_bytes);
  RawMockDelegate dst(dst_buffer_size);

  RawBufferTransport src_transport(&src, kLocalPort);
  RawBufferTransport dst_transport(&dst, kLocalPort);
  BindControlChannels(&src_transport, &src, &dst_transport, &dst);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  const std::string dst_addr = GetIpPort(dst_transport);

  std::vector<uint8_t> payload(total_payload_bytes);
  RandomNonZero(absl::MakeSpan(payload));

  uint64_t uuid = 88888;
  ASSERT_OK(dst_transport.RegisterExpectedChunks(uuid, 1));

  std::vector<BufferPushTask> tasks = {
      BufferPushTask{
          .peer = dst_addr,
          .buffer_id = kBufferId,
          .dst_shard_idx = kDstShardIdx,
          .dst_offset_bytes = 0,
          .data_ptr = payload.data(),
          .size_bytes = slice_size,
          .dst_stride_bytes = dst_stride,
          .count = count,
      },
  };

  const auto push_res =
      src_transport.PushBuffers(tasks, /*parallelism=*/1, uuid);
  EXPECT_OK(push_res) << push_res.message();

  for (size_t c = 0; c < count; ++c) {
    EXPECT_THAT(dst.DataSpan(c * dst_stride, slice_size),
                Pointwise(Eq(), absl::MakeConstSpan(payload).subspan(
                                    c * slice_size, slice_size)))
        << "Mismatch at slice " << c;
  }
  EXPECT_TRUE(dst.WaitForDataReceived(kNotificationTimeout));
}

TEST(BufferPushTaskTest, DefaultInitializers) {
  BufferPushTask task;
  EXPECT_EQ(task.peer, "");
  EXPECT_EQ(task.buffer_id, 0);
  EXPECT_EQ(task.dst_shard_idx, 0);
  EXPECT_EQ(task.dst_offset_bytes, 0);
  EXPECT_EQ(task.data_ptr, nullptr);
  EXPECT_EQ(task.size_bytes, 0);
  EXPECT_EQ(task.dst_stride_bytes, 0);
  EXPECT_EQ(task.count, 1);
  EXPECT_EQ(task.src_stride_bytes, 0);
}

// Delegate without host memory.
class NoHostBufferDelegate : public RawBufferTransportDelegate {
 public:
  using RawBufferTransportDelegate::GetHostBuffer;

  absl::StatusOr<absl::Span<const uint8_t>> GetHostBuffer(
      size_t buffer_id, size_t shard_idx) const override {
    return absl::FailedPreconditionError(absl::StrCat(
        "buffer_id ", buffer_id, " shard ", shard_idx, " has no host buffer"));
  }
};

// The receiver logs the status of a rejected peer request before it closes the
// connection, so the log carries the InvalidArgument and its cause.
TEST(RawBufferTransportNoHostBufferTest, PeerPullIsInvalidArgumentWithCause) {
  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(log, Log(absl::LogSeverity::kError, ::testing::_,
                       ::testing::HasSubstr(
                           "ProcessPeerRequest failed: INVALID_ARGUMENT: "
                           "Source out of bounds: buffer_id 3 shard 1 has no "
                           "host buffer")));
  log.StartCapturingLogs();
  NoHostBufferDelegate src;
  RawBufferTransport src_transport(&src, kLocalPort);
  TF_ASSERT_OK_AND_ASSIGN(const int client_fd,
                       ConnectToPeer(GetIpPort(src_transport)));
  ChunkHeader header = {};
  header.version = 1;
  header.op = kOpBufferPull;
  header.buffer_id = 3;
  header.local_id = 1;
  header.count_or_size = 16;
  const auto s_header = SerializeChunkHeader(header);
  ASSERT_OK(WriteExact(client_fd, s_header.data(), s_header.size()));

  // The receiver closes the connection without sending data.
  std::vector<uint8_t> data(16);
  EXPECT_FALSE(ReadExact(client_fd, data.data(), data.size()).ok());
  close(client_fd);
}

TEST(RawBufferTransportNoHostBufferTest, PeerPushIsInvalidArgumentWithCause) {
  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(log, Log(absl::LogSeverity::kError, ::testing::_,
                       ::testing::HasSubstr(
                           "ProcessPeerRequest failed: INVALID_ARGUMENT: "
                           "Destination out of bounds: buffer_id 3 shard 1 "
                           "has no host buffer")));
  log.StartCapturingLogs();
  NoHostBufferDelegate dst;
  RawBufferTransport dst_transport(&dst, kLocalPort);
  TF_ASSERT_OK_AND_ASSIGN(const int client_fd,
                       ConnectToPeer(GetIpPort(dst_transport)));
  ChunkHeader header = {};
  header.version = 1;
  header.op = kOpBufferPush;
  header.buffer_id = 3;
  header.local_id = 1;
  header.count_or_size = 16;
  const auto s_header = SerializeChunkHeader(header);
  ASSERT_OK(WriteExact(client_fd, s_header.data(), s_header.size()));

  // The receiver closes the connection without sending ACK=1.
  uint8_t ack = 0;
  EXPECT_FALSE(ReadExact(client_fd, &ack, 1).ok());
  close(client_fd);
}

TEST(RawBufferTransportNoHostBufferTest,
     PeerBatchedPushIsInvalidArgumentWithCause) {
  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(log, Log(absl::LogSeverity::kError, ::testing::_,
                       ::testing::HasSubstr(
                           "ProcessPeerRequest failed: INVALID_ARGUMENT: "
                           "Destination host pointer is null in batched push: "
                           "buffer_id 3 shard 1 has no host buffer")));
  log.StartCapturingLogs();
  NoHostBufferDelegate dst;
  RawBufferTransport dst_transport(&dst, kLocalPort);
  TF_ASSERT_OK_AND_ASSIGN(const int client_fd,
                       ConnectToPeer(GetIpPort(dst_transport)));
  constexpr uint16_t kVersion = 1;
  ChunkHeader header = {};
  header.version = kVersion;
  header.op = kOpBufferPushBatched;
  header.metadata_size = GetChunkMetadataSize(kVersion);
  header.count_or_size = 1;
  const auto s_header = SerializeChunkHeader(header);
  const auto s_meta = SerializeChunkMetadata({.layer_idx = 3,
                                              .dst_shard_idx = 1,
                                              .dst_offset_bytes = 0,
                                              .size_bytes = 16},
                                             kVersion);
  ASSERT_OK(WriteExact(client_fd, s_header.data(), s_header.size()));
  ASSERT_OK(WriteExact(client_fd, s_meta.data(), s_meta.size()));

  // The receiver closes the connection without sending ACK=1.
  uint8_t ack = 0;
  EXPECT_FALSE(ReadExact(client_fd, &ack, 1).ok());
  close(client_fd);
}

TEST(RawBufferTransportNoHostBufferTest, PullBufferIsInvalidArgumentWithCause) {
  RawMockDelegate src(/*buffer_size=*/64);
  NoHostBufferDelegate dst;
  RawBufferTransport src_transport(&src, kLocalPort);
  RawBufferTransport dst_transport(&dst, kLocalPort);

  EXPECT_THAT(
      dst_transport.PullBuffer(GetIpPort(src_transport), /*buffer_id=*/3,
                               kSrcShardIdx, /*src_offset_bytes=*/0,
                               /*dst_shard_idx=*/1, /*dst_offset_bytes=*/0,
                               /*size_bytes=*/16),
      ::absl_testing::StatusIs(
          absl::StatusCode::kInvalidArgument,
          ::testing::HasSubstr("Destination host pointer is null: buffer_id 3 "
                               "shard 1 has no host buffer")));
}

TEST(RawBufferTransportNoHostBufferTest,
     ZeroBytePullBufferIsInvalidArgumentWithCause) {
  RawMockDelegate src(/*buffer_size=*/64);
  NoHostBufferDelegate dst;
  RawBufferTransport src_transport(&src, kLocalPort);
  RawBufferTransport dst_transport(&dst, kLocalPort);

  EXPECT_THAT(
      dst_transport.PullBuffer(GetIpPort(src_transport), /*buffer_id=*/3,
                               kSrcShardIdx, /*src_offset_bytes=*/0,
                               /*dst_shard_idx=*/1, /*dst_offset_bytes=*/0,
                               /*size_bytes=*/0),
      ::absl_testing::StatusIs(
          absl::StatusCode::kInvalidArgument,
          ::testing::HasSubstr("Destination host pointer is null: buffer_id 3 "
                               "shard 1 has no host buffer")));
}

TEST_P(RawBufferTransportTest,
       PushBuffersSourceStridedToContiguousCorrectness) {
  constexpr size_t slice_size = 128;
  constexpr size_t count = 1050;  // Exceeds IOV_MAX (1024)
  constexpr size_t src_stride = 512;
  constexpr size_t src_buffer_size = (count - 1) * src_stride + slice_size;
  constexpr size_t dst_buffer_size = count * slice_size;

  RawMockDelegate src(src_buffer_size);
  RawMockDelegate dst(dst_buffer_size);

  RawBufferTransport src_transport(&src, kLocalPort);
  RawBufferTransport dst_transport(&dst, kLocalPort);
  BindControlChannels(&src_transport, &src, &dst_transport, &dst);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  const std::string dst_addr = GetIpPort(dst_transport);

  std::vector<uint8_t> src_payload(src_buffer_size, 0x00);
  for (size_t c = 0; c < count; ++c) {
    RandomNonZero(
        absl::MakeSpan(src_payload).subspan(c * src_stride, slice_size));
  }

  uint64_t uuid = 88889;
  // Sent as a single ChunkMetadata (1 expected chunk) despite strided source.
  ASSERT_OK(dst_transport.RegisterExpectedChunks(uuid, 1));

  std::vector<BufferPushTask> tasks = {
      BufferPushTask{
          .peer = dst_addr,
          .buffer_id = kBufferId,
          .dst_shard_idx = kDstShardIdx,
          .dst_offset_bytes = 0,
          .data_ptr = src_payload.data(),
          .size_bytes = slice_size,
          .dst_stride_bytes = slice_size,
          .count = count,
          .src_stride_bytes = src_stride,
      },
  };

  const auto push_res =
      src_transport.PushBuffers(tasks, /*parallelism=*/1, uuid);
  EXPECT_OK(push_res) << push_res.message();

  for (size_t c = 0; c < count; ++c) {
    EXPECT_THAT(dst.DataSpan(c * slice_size, slice_size),
                Pointwise(Eq(), absl::MakeConstSpan(src_payload)
                                    .subspan(c * src_stride, slice_size)))
        << "Mismatch at slice " << c;
  }
  EXPECT_TRUE(dst.WaitForDataReceived(kNotificationTimeout));
}

TEST_P(RawBufferTransportTest, PushBuffersBothSourceAndDestStridedCorrectness) {
  constexpr size_t slice_size = 64;
  constexpr size_t count = 32;
  constexpr size_t src_stride = 256;
  constexpr size_t dst_stride = 192;
  constexpr size_t src_buffer_size = (count - 1) * src_stride + slice_size;
  constexpr size_t dst_buffer_size = (count - 1) * dst_stride + slice_size;

  for (size_t coalesce_window : {size_t{0}, size_t{4096}}) {
    RawMockDelegate src(src_buffer_size);
    RawMockDelegate dst(dst_buffer_size);

    RawBufferTransport src_transport(&src, kLocalPort, /*local_ips=*/{},
                                     /*custom_request_handler=*/nullptr,
                                     coalesce_window);
    RawBufferTransport dst_transport(&dst, kLocalPort);
    BindControlChannels(&src_transport, &src, &dst_transport, &dst);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));

    const std::string dst_addr = GetIpPort(dst_transport);

    std::vector<uint8_t> src_payload(src_buffer_size, 0x11);
    for (size_t c = 0; c < count; ++c) {
      RandomNonZero(
          absl::MakeSpan(src_payload).subspan(c * src_stride, slice_size));
    }

    uint64_t uuid = 88890 + coalesce_window;
    ASSERT_OK(dst_transport.RegisterExpectedChunks(uuid, 1));

    std::vector<BufferPushTask> tasks = {
        BufferPushTask{
            .peer = dst_addr,
            .buffer_id = kBufferId,
            .dst_shard_idx = kDstShardIdx,
            .dst_offset_bytes = 0,
            .data_ptr = src_payload.data(),
            .size_bytes = slice_size,
            .dst_stride_bytes = dst_stride,
            .count = count,
            .src_stride_bytes = src_stride,
        },
    };

    const auto push_res =
        src_transport.PushBuffers(tasks, /*parallelism=*/1, uuid);
    EXPECT_OK(push_res) << push_res.message();

    for (size_t c = 0; c < count; ++c) {
      EXPECT_THAT(dst.DataSpan(c * dst_stride, slice_size),
                  Pointwise(Eq(), absl::MakeConstSpan(src_payload)
                                      .subspan(c * src_stride, slice_size)))
          << "Mismatch at slice " << c
          << " (coalesce_window=" << coalesce_window << ")";
    }
    EXPECT_TRUE(dst.WaitForDataReceived(kNotificationTimeout));
  }
}

TEST_P(RawBufferTransportTest,
       PushBuffersRejectsOverlappingSourceStridedRequest) {
  constexpr size_t slice_size = 128;
  constexpr size_t count = 2;
  constexpr size_t src_stride = 64;  // Overlapping: src_stride < slice_size

  RawMockDelegate src(1024);
  RawMockDelegate dst(1024);

  RawBufferTransport src_transport(&src, kLocalPort);
  RawBufferTransport dst_transport(&dst, kLocalPort);
  BindControlChannels(&src_transport, &src, &dst_transport, &dst);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  const std::string dst_addr = GetIpPort(dst_transport);
  std::vector<uint8_t> payload(1024);

  std::vector<BufferPushTask> tasks = {
      BufferPushTask{
          .peer = dst_addr,
          .buffer_id = kBufferId,
          .dst_shard_idx = kDstShardIdx,
          .dst_offset_bytes = 0,
          .data_ptr = payload.data(),
          .size_bytes = slice_size,
          .dst_stride_bytes = slice_size,
          .count = count,
          .src_stride_bytes = src_stride,
      },
  };

  EXPECT_THAT(
      src_transport.PushBuffers(tasks, /*parallelism=*/1, /*uuid=*/77778),
      ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_P(RawBufferTransportTest, ProcessSocketBufferPushRejectsStridedRequest) {
  RawMockDelegate src(1024);
  RawMockDelegate dst(1024);

  RawBufferTransport src_transport(&src, kLocalPort);
  RawBufferTransport dst_transport(&dst, kLocalPort);
  BindControlChannels(&src_transport, &src, &dst_transport, &dst);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  const std::string dst_addr = GetIpPort(dst_transport);

  std::vector<uint8_t> payload(256);
  TF_ASSERT_OK_AND_ASSIGN(
      BufferRequest req,
      BuildBufferRequest(kBufferId, kDstShardIdx, /*offset_bytes=*/0,
                         payload.data(), /*size_bytes=*/128, /*uuid=*/1234,
                         kOpBufferPush, /*dst_stride_bytes=*/512,
                         /*stride_count=*/2));

  EXPECT_THAT(src_transport.ProcessSocketBufferPush(dst_addr, req),
              ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_P(RawBufferTransportTest, PushBuffersRejectsOverlappingStridedRequest) {
  constexpr size_t slice_size = 128;
  constexpr size_t count = 2;
  constexpr size_t dst_stride = 64;  // Overlapping: dst_stride < slice_size
  constexpr size_t total_payload_bytes = count * slice_size;
  constexpr size_t dst_buffer_size = 1024;

  RawMockDelegate src(total_payload_bytes);
  RawMockDelegate dst(dst_buffer_size);

  RawBufferTransport src_transport(&src, kLocalPort);
  RawBufferTransport dst_transport(&dst, kLocalPort);
  BindControlChannels(&src_transport, &src, &dst_transport, &dst);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  const std::string dst_addr = GetIpPort(dst_transport);
  std::vector<uint8_t> payload(total_payload_bytes);

  uint64_t uuid = 77777;
  ASSERT_OK(dst_transport.RegisterExpectedChunks(uuid, 1));

  std::vector<BufferPushTask> tasks = {
      BufferPushTask{
          .peer = dst_addr,
          .buffer_id = kBufferId,
          .dst_shard_idx = kDstShardIdx,
          .dst_offset_bytes = 0,
          .data_ptr = payload.data(),
          .size_bytes = slice_size,
          .dst_stride_bytes = dst_stride,
          .count = count,
      },
  };

  const auto push_res =
      src_transport.PushBuffers(tasks, /*parallelism=*/1, uuid);
  EXPECT_FALSE(push_res.ok());
}

TEST_P(RawBufferTransportTest, RegisterExpectedChunksZeroCountOk) {
  RawMockDelegate dst(1024);
  RawBufferTransport dst_transport(&dst, kLocalPort);
  EXPECT_OK(dst_transport.RegisterExpectedChunks(999, 0));
}

TEST_P(RawBufferTransportTest, MultiLayerBatchAccountsChunksPerLayer) {
  // 3 chunks for layer 0, 2 chunks for layer 1 and a single layer-2 chunk, all
  // in one batch. Layer 2's expectation is registered up-front, so its
  // notification proves the whole batch has already been accounted for.
  const std::vector<size_t> layer_ids = {0, 0, 0, 1, 1, 2};
  const size_t num_chunks = layer_ids.size();

  RawMockDelegate src(num_chunks);
  RawMockDelegate dst(num_chunks);
  RawBufferTransport src_transport(&src, kLocalPort);
  RawBufferTransport dst_transport(&dst, kLocalPort);
  BindControlChannels(&src_transport, &src, &dst_transport, &dst);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  const std::string dst_addr = GetIpPort(dst_transport);
  std::vector<uint8_t> payload(num_chunks);
  RandomNonZero(absl::MakeSpan(payload));

  constexpr uint64_t kUuid = 4242;
  ASSERT_OK(dst_transport.RegisterExpectedLayerChunks(kUuid, {{2, 1}}));

  const auto push_res = src_transport.PushBuffers(
      MakeSingleBytePushTasks(dst_addr, layer_ids, payload),
      /*parallelism=*/1, kUuid);
  ASSERT_OK(push_res) << push_res.message();

  ASSERT_TRUE(dst.WaitForLayerTriggers(1, kNotificationTimeout));
  ASSERT_THAT(dst.layer_triggers(), ElementsAre(2));

  // Upper bound: expecting one chunk more than actually arrived must not
  // trigger, i.e. the accounted counts are at most 3 and 2.
  ASSERT_OK(dst_transport.RegisterExpectedLayerChunks(
      kUuid, {{0, 4}, {1, 3}, {2, 1}}));
  absl::SleepFor(kQuiesceDelay);
  EXPECT_THAT(dst.layer_triggers(), ElementsAre(2));

  // Lower bound: expecting exactly as many chunks as arrived must trigger both
  // layers, i.e. the accounted counts are at least 3 and 2. Combined with the
  // upper bound this pins them to exactly 3 and 2.
  ASSERT_OK(dst_transport.RegisterExpectedLayerChunks(
      kUuid, {{0, 3}, {1, 2}, {2, 1}}));
  absl::SleepFor(kQuiesceDelay);
  // Layer 2 must not fire a second time.
  EXPECT_THAT(dst.layer_triggers(), UnorderedElementsAre(0, 1, 2));
  EXPECT_THAT(dst.DataSpan(0, num_chunks),
              Pointwise(Eq(), absl::MakeConstSpan(payload)));
}

TEST_P(RawBufferTransportTest, InterleavedLayerChunksInBatch) {
  // Alternating layer ids defeat any "same layer as the previous chunk" fast
  // path: every single element is a miss.
  constexpr uint32_t kChunksPerLayer = 8;
  std::vector<size_t> layer_ids;
  layer_ids.reserve(2 * kChunksPerLayer);
  for (size_t i = 0; i < 2 * kChunksPerLayer; ++i) {
    layer_ids.push_back(i % 2);
  }
  const size_t num_chunks = layer_ids.size();

  RawMockDelegate src(num_chunks);
  RawMockDelegate dst(num_chunks);
  RawBufferTransport src_transport(&src, kLocalPort);
  RawBufferTransport dst_transport(&dst, kLocalPort);
  BindControlChannels(&src_transport, &src, &dst_transport, &dst);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  const std::string dst_addr = GetIpPort(dst_transport);
  std::vector<uint8_t> payload(num_chunks);
  RandomNonZero(absl::MakeSpan(payload));

  constexpr uint64_t kUuid = 777;
  // Layer 1 expects one chunk more than will ever arrive, so it must not fire
  // while layer 0, expecting exactly what arrives, must.
  ASSERT_OK(dst_transport.RegisterExpectedLayerChunks(
      kUuid, {{0, kChunksPerLayer}, {1, kChunksPerLayer + 1}}));

  const auto push_res = src_transport.PushBuffers(
      MakeSingleBytePushTasks(dst_addr, layer_ids, payload),
      /*parallelism=*/1, kUuid);
  ASSERT_OK(push_res) << push_res.message();

  // Both layers are accounted for under the same lock hold, so once layer 0
  // has fired the verdict on layer 1 is final.
  ASSERT_TRUE(dst.WaitForLayerTriggers(1, kNotificationTimeout));
  absl::SleepFor(kQuiesceDelay);
  EXPECT_THAT(dst.layer_triggers(), ElementsAre(0));

  // Lowering layer 1's expectation to what actually arrived must trigger it,
  // pinning its accounted count to exactly `kChunksPerLayer`.
  ASSERT_OK(dst_transport.RegisterExpectedLayerChunks(
      kUuid, {{0, kChunksPerLayer}, {1, kChunksPerLayer}}));
  absl::SleepFor(kQuiesceDelay);
  EXPECT_THAT(dst.layer_triggers(), UnorderedElementsAre(0, 1));
  EXPECT_THAT(dst.DataSpan(0, num_chunks),
              Pointwise(Eq(), absl::MakeConstSpan(payload)));
}

TEST_P(RawBufferTransportTest,
       LayerTriggerFiresExactlyOnceWhenBatchOvershoots) {
  // The layer expects 3 chunks but 10 arrive within the same batch.
  constexpr size_t kNumChunks = 10;
  const std::vector<size_t> layer_ids(kNumChunks, 0);

  RawMockDelegate src(kNumChunks);
  RawMockDelegate dst(kNumChunks);
  RawBufferTransport src_transport(&src, kLocalPort);
  RawBufferTransport dst_transport(&dst, kLocalPort);
  BindControlChannels(&src_transport, &src, &dst_transport, &dst);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  const std::string dst_addr = GetIpPort(dst_transport);
  std::vector<uint8_t> payload(kNumChunks);
  RandomNonZero(absl::MakeSpan(payload));

  constexpr uint64_t kUuid = 31337;
  ASSERT_OK(dst_transport.RegisterExpectedLayerChunks(kUuid, {{0, 3}}));

  const auto push_res = src_transport.PushBuffers(
      MakeSingleBytePushTasks(dst_addr, layer_ids, payload),
      /*parallelism=*/1, kUuid);
  ASSERT_OK(push_res) << push_res.message();

  ASSERT_TRUE(dst.WaitForLayerTriggers(1, kNotificationTimeout));
  absl::SleepFor(kQuiesceDelay);
  EXPECT_THAT(dst.layer_triggers(), ElementsAre(0));
  EXPECT_THAT(dst.DataSpan(0, kNumChunks),
              Pointwise(Eq(), absl::MakeConstSpan(payload)));
}

TEST_P(RawBufferTransportTest, MultiLayerBatchSpanningIovMax) {
  // 1200 chunks are split by the sender into two batches (IOV_MAX = 1024, then
  // 176). The layout is chosen so that both batches span both layers:
  //   batch 1 = 700 x layer 0 + 324 x layer 1
  //   batch 2 =  76 x layer 1 + 100 x layer 0
  // Layer 0 therefore crosses its threshold in batch 1 and still receives 100
  // more chunks in batch 2, which must not produce a second notification.
  // Layer 1 only crosses in batch 2.
  constexpr uint32_t kLayer0Expected = 600;
  constexpr uint32_t kLayer1Expected = 400;
  constexpr size_t kNumChunks = 1200;
  static_assert(kNumChunks > static_cast<size_t>(IOV_MAX));

  std::vector<size_t> layer_ids;
  layer_ids.reserve(kNumChunks);
  for (size_t i = 0; i < kNumChunks; ++i) {
    layer_ids.push_back((i < 700 || i >= 1100) ? 0 : 1);
  }

  RawMockDelegate src(kNumChunks);
  RawMockDelegate dst(kNumChunks);
  RawBufferTransport src_transport(&src, kLocalPort);
  RawBufferTransport dst_transport(&dst, kLocalPort);
  BindControlChannels(&src_transport, &src, &dst_transport, &dst);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  const std::string dst_addr = GetIpPort(dst_transport);
  std::vector<uint8_t> payload(kNumChunks);
  RandomNonZero(absl::MakeSpan(payload));

  constexpr uint64_t kUuid = 5150;
  ASSERT_OK(dst_transport.RegisterExpectedLayerChunks(
      kUuid, {{0, kLayer0Expected}, {1, kLayer1Expected}}));

  const auto push_res = src_transport.PushBuffers(
      MakeSingleBytePushTasks(dst_addr, layer_ids, payload),
      /*parallelism=*/1, kUuid);
  ASSERT_OK(push_res) << push_res.message();

  ASSERT_TRUE(dst.WaitForLayerTriggers(2, kNotificationTimeout));
  absl::SleepFor(kQuiesceDelay);
  // Layer 0 fires in batch 1 and layer 1 in batch 2, each exactly once.
  EXPECT_THAT(dst.layer_triggers(), ElementsAre(0, 1));
  EXPECT_THAT(dst.DataSpan(0, kNumChunks),
              Pointwise(Eq(), absl::MakeConstSpan(payload)));
}

TEST_P(RawBufferTransportTest,
       LayerTriggerWhenExpectedRegisteredAfterChunksArrive) {
  // Layers 0 and 1 carry the payload; layer 2 is a barrier chunk whose
  // expectation is registered up-front. Once its notification fires, the whole
  // batch (and therefore layers 0 and 1) has been accounted for, so the
  // expectations below are guaranteed to be registered after arrival.
  const std::vector<size_t> layer_ids = {0, 0, 0, 1, 1, 1, 2};
  const size_t num_chunks = layer_ids.size();

  RawMockDelegate src(num_chunks);
  RawMockDelegate dst(num_chunks);
  RawBufferTransport src_transport(&src, kLocalPort);
  RawBufferTransport dst_transport(&dst, kLocalPort);
  BindControlChannels(&src_transport, &src, &dst_transport, &dst);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  const std::string dst_addr = GetIpPort(dst_transport);
  std::vector<uint8_t> payload(num_chunks);
  RandomNonZero(absl::MakeSpan(payload));

  constexpr uint64_t kUuid = 2024;
  ASSERT_OK(dst_transport.RegisterExpectedLayerChunks(kUuid, {{2, 1}}));

  const auto push_res = src_transport.PushBuffers(
      MakeSingleBytePushTasks(dst_addr, layer_ids, payload),
      /*parallelism=*/1, kUuid);
  ASSERT_OK(push_res) << push_res.message();

  ASSERT_TRUE(dst.WaitForLayerTriggers(1, kNotificationTimeout));
  EXPECT_THAT(dst.layer_triggers(), ElementsAre(2));

  // Registering the expectations now must retroactively trigger layers 0 and 1
  // while leaving the already-triggered layer 2 alone.
  ASSERT_OK(dst_transport.RegisterExpectedLayerChunks(
      kUuid, {{0, 3}, {1, 3}, {2, 1}}));
  absl::SleepFor(kQuiesceDelay);
  EXPECT_THAT(dst.layer_triggers(), UnorderedElementsAre(0, 1, 2));
  EXPECT_THAT(dst.DataSpan(0, num_chunks),
              Pointwise(Eq(), absl::MakeConstSpan(payload)));
}

TEST_P(RawBufferTransportTest, PerLayerAccountingMatchesNaiveComputation) {
  constexpr size_t kNumChunks = 256;
  // Deliberately larger than the inline capacity of the receiver's per-batch
  // layer histogram, so its heap-allocating path is exercised too.
  constexpr size_t kNumLayers = 6;

  // Deterministic pseudo-random layer assignment.
  std::mt19937 gen(20240607);
  std::uniform_int_distribution<size_t> layer_dist(0, kNumLayers - 1);
  std::vector<size_t> layer_ids;
  layer_ids.reserve(kNumChunks);
  for (size_t i = 0; i < kNumChunks; ++i) {
    layer_ids.push_back(layer_dist(gen));
  }

  // Reference per-layer chunk counts, computed with a naive loop.
  absl::flat_hash_map<size_t, uint32_t> reference_counts;
  for (const size_t layer_idx : layer_ids) {
    ++reference_counts[layer_idx];
  }
  ASSERT_EQ(reference_counts.size(), kNumLayers);

  // Even layers expect exactly the reference count, so they must trigger. Odd
  // layers expect one chunk more than will ever arrive, so they must not.
  // Together this pins the accounted count of every layer exactly.
  absl::flat_hash_map<size_t, uint32_t> expected_layer_chunks;
  std::vector<size_t> expected_triggers;
  for (const auto& [layer_idx, count] : reference_counts) {
    if (layer_idx % 2 == 0) {
      expected_layer_chunks[layer_idx] = count;
      expected_triggers.push_back(layer_idx);
    } else {
      expected_layer_chunks[layer_idx] = count + 1;
    }
  }

  RawMockDelegate src(kNumChunks);
  RawMockDelegate dst(kNumChunks);
  RawBufferTransport src_transport(&src, kLocalPort);
  RawBufferTransport dst_transport(&dst, kLocalPort);
  BindControlChannels(&src_transport, &src, &dst_transport, &dst);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  const std::string dst_addr = GetIpPort(dst_transport);
  std::vector<uint8_t> payload(kNumChunks);
  RandomNonZero(absl::MakeSpan(payload));

  constexpr uint64_t kUuid = 8675309;
  ASSERT_OK(
      dst_transport.RegisterExpectedLayerChunks(kUuid, expected_layer_chunks));
  // The whole-transfer notification runs after all layer notifications of the
  // batch, so it is a reliable barrier for the negative assertions below.
  ASSERT_OK(dst_transport.RegisterExpectedChunks(kUuid, kNumChunks));

  const auto push_res = src_transport.PushBuffers(
      MakeSingleBytePushTasks(dst_addr, layer_ids, payload),
      /*parallelism=*/1, kUuid);
  ASSERT_OK(push_res) << push_res.message();

  ASSERT_TRUE(dst.WaitForDataReceived(kNotificationTimeout));
  EXPECT_THAT(dst.layer_triggers(),
              UnorderedElementsAreArray(expected_triggers));
  EXPECT_THAT(dst.DataSpan(0, kNumChunks),
              Pointwise(Eq(), absl::MakeConstSpan(payload)));
}

TEST_P(RawBufferTransportTest, ConcurrentBatchesTriggerEachLayerExactlyOnce) {
  // `parallelism = 4` splits the tasks for the single destination into four
  // batches that are pushed concurrently, so four receiver worker threads
  // contend on `raw_progress_mu_` for the same uuid. Layer ids are interleaved
  // so every batch spans every layer.
  constexpr size_t kNumLayers = 5;
  constexpr uint32_t kChunksPerLayer = 40;
  constexpr size_t kNumChunks = kNumLayers * kChunksPerLayer;

  std::vector<size_t> layer_ids;
  layer_ids.reserve(kNumChunks);
  for (size_t i = 0; i < kNumChunks; ++i) {
    layer_ids.push_back(i % kNumLayers);
  }

  absl::flat_hash_map<size_t, uint32_t> expected_layer_chunks;
  std::vector<size_t> expected_triggers;
  for (size_t layer_idx = 0; layer_idx < kNumLayers; ++layer_idx) {
    expected_layer_chunks[layer_idx] = kChunksPerLayer;
    expected_triggers.push_back(layer_idx);
  }

  RawMockDelegate src(kNumChunks);
  RawMockDelegate dst(kNumChunks);
  RawBufferTransport src_transport(&src, kLocalPort);
  RawBufferTransport dst_transport(&dst, kLocalPort);
  BindControlChannels(&src_transport, &src, &dst_transport, &dst);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  const std::string dst_addr = GetIpPort(dst_transport);
  std::vector<uint8_t> payload(kNumChunks);
  RandomNonZero(absl::MakeSpan(payload));

  constexpr uint64_t kUuid = 606060;
  ASSERT_OK(
      dst_transport.RegisterExpectedLayerChunks(kUuid, expected_layer_chunks));

  const auto push_res = src_transport.PushBuffers(
      MakeSingleBytePushTasks(dst_addr, layer_ids, payload),
      /*parallelism=*/4, kUuid);
  ASSERT_OK(push_res) << push_res.message();

  ASSERT_TRUE(dst.WaitForLayerTriggers(kNumLayers, kNotificationTimeout));
  absl::SleepFor(kQuiesceDelay);
  // No layer may be notified twice, whichever thread wins the races.
  EXPECT_THAT(dst.layer_triggers(),
              UnorderedElementsAreArray(expected_triggers));
  EXPECT_THAT(dst.DataSpan(0, kNumChunks),
              Pointwise(Eq(), absl::MakeConstSpan(payload)));
}

TEST_P(RawBufferTransportTest, TelemetryRecordsSentReceivedAndP2pMetrics) {
  ASSERT_OK(telemetry::RaidenMetricStore::GetGlobalMetricStore()
                .InitializeFromBackendNames({"buffered"}));

  constexpr size_t kNumChunks = 10;
  RawMockDelegate src(kNumChunks);
  RawMockDelegate dst(kNumChunks);
  RawBufferTransport src_transport(&src, kLocalPort);
  RawBufferTransport dst_transport(&dst, kLocalPort);
  BindControlChannels(&src_transport, &src, &dst_transport, &dst);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  const std::string dst_addr = GetIpPort(dst_transport);
  std::vector<uint8_t> payload(kNumChunks);
  RandomNonZero(absl::MakeSpan(payload));
  std::vector<size_t> layer_ids(kNumChunks, 0);

  constexpr uint64_t kUuid = 777888;
  ASSERT_OK(dst_transport.RegisterExpectedChunks(kUuid, kNumChunks));

  const auto push_res = src_transport.PushBuffers(
      MakeSingleBytePushTasks(dst_addr, layer_ids, payload),
      /*parallelism=*/1, kUuid);
  ASSERT_OK(push_res) << push_res.message();

  ASSERT_TRUE(dst.WaitForDataReceived(kNotificationTimeout));

  auto samples = telemetry::RaidenMetricStore::GetGlobalMetricStore()
                     .GetAndResetMetricSamples();
  EXPECT_FALSE(
      samples[std::string("tpu_raiden_") +
              std::string(telemetry::metric_names::kWeightSyncSentBytesTotal)]
          .empty());
  EXPECT_FALSE(
      samples[std::string("tpu_raiden_") +
              std::string(
                  telemetry::metric_names::kWeightSyncReceivedBytesTotal)]
          .empty());

  telemetry::RaidenMetricStore::GetGlobalMetricStore().SetBackends({});
}

TEST_P(RawBufferTransportTest, SendJitterInjection) {
  GetFaultInjector().Reset();
  auto cleanup = absl::MakeCleanup([] { GetFaultInjector().Reset(); });

  FaultInjectionRule rule;
  rule.hook = std::string(hooks::kRawBufferTransportSendJitter);
  rule.action = FaultInjectionType::kDelay;
  rule.probability = 1.0;
  rule.min_delay_ms = 50;
  rule.max_delay_ms = 50;
  ASSERT_OK(GetFaultInjector().Install({rule}));

  constexpr size_t size = 1024;
  RawMockDelegate src(size);
  RawMockDelegate dst(size);
  RawBufferTransport src_transport(&src, kLocalPort);
  RawBufferTransport dst_transport(&dst, kLocalPort);
  BindControlChannels(&src_transport, &src, &dst_transport, &dst);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  const std::string dst_addr = GetIpPort(dst_transport);
  std::vector<uint8_t> payload(size);
  RandomNonZero(absl::MakeSpan(payload));

  constexpr uint64_t kUuid = 12345;
  ASSERT_OK(dst_transport.RegisterExpectedChunks(kUuid, 1));

  std::vector<BufferPushTask> tasks = {{
      .peer = dst_addr,
      .buffer_id = kBufferId,
      .dst_shard_idx = kDstShardIdx,
      .dst_offset_bytes = 0,
      .data_ptr = payload.data(),
      .size_bytes = payload.size(),
  }};

  const absl::Time start_time = absl::Now();
  const auto push_res =
      src_transport.PushBuffers(tasks, /*parallelism=*/1, kUuid);
  ASSERT_OK(push_res);
  const absl::Duration elapsed = absl::Now() - start_time;

  EXPECT_GE(elapsed, absl::Milliseconds(45));
  EXPECT_GE(
      GetFaultInjector().GetHitCount(hooks::kRawBufferTransportSendJitter), 1);
  ASSERT_TRUE(dst.WaitForDataReceived(kNotificationTimeout));
  EXPECT_THAT(dst.DataSpan(0, payload.size()),
              Pointwise(Eq(), absl::MakeConstSpan(payload)));
}

TEST_P(RawBufferTransportTest, HighConcurrencyColdConnectNoBacklogStall) {
  ScopedEnvVar env_backlog("TPU_RAIDEN_TCP_LISTEN_BACKLOG", "2048");
  ScopedEnvVar env_reserve("TPU_RAIDEN_TCP_ACCEPT_BATCH_RESERVE", "64");

  constexpr size_t kChunkSize = 64;
  constexpr int kNumSenders = 32;
  constexpr int kParallelism = 16;
  constexpr size_t kTotalChunks = kNumSenders * kParallelism;  // 512
  constexpr size_t kTotalBytes = kTotalChunks * kChunkSize;

  RawMockDelegate dst(kTotalBytes);
  RawBufferTransport dst_transport(&dst, kLocalPort);
  const std::string dst_addr = GetIpPort(dst_transport);

  std::shared_ptr<grpc::Channel> dst_control_channel;
  if (GetParam()) {
    dst_control_channel = StartControlServer(&dst_transport);
  }

  std::vector<std::unique_ptr<RawMockDelegate>> src_delegates;
  src_delegates.reserve(kNumSenders);
  std::vector<std::unique_ptr<RawBufferTransport>> src_transports;
  src_transports.reserve(kNumSenders);
  std::vector<std::vector<uint8_t>> sender_payloads(
      kNumSenders, std::vector<uint8_t>(kParallelism * kChunkSize));

  for (int s = 0; s < kNumSenders; ++s) {
    for (size_t i = 0; i < kParallelism * kChunkSize; ++i) {
      sender_payloads[s][i] =
          static_cast<uint8_t>((s * kParallelism * kChunkSize + i) % 251 + 1);
    }
    src_delegates.push_back(
        std::make_unique<RawMockDelegate>(kParallelism * kChunkSize));
    src_transports.push_back(std::make_unique<RawBufferTransport>(
        src_delegates.back().get(), kLocalPort));
    if (GetParam()) {
      src_delegates.back()->SetPeerChannel(dst_addr, dst_control_channel);
    }
  }

  constexpr uint64_t kUuid = 77777;
  ABSL_ASSERT_OK(dst_transport.RegisterExpectedChunks(kUuid, kTotalChunks));

  std::vector<std::vector<BufferPushTask>> all_tasks(kNumSenders);
  for (int s = 0; s < kNumSenders; ++s) {
    all_tasks[s].reserve(kParallelism);
    for (int t = 0; t < kParallelism; ++t) {
      all_tasks[s].push_back({
          .peer = dst_addr,
          .buffer_id = kBufferId,
          .dst_shard_idx = kDstShardIdx,
          .dst_offset_bytes =
              static_cast<size_t>((s * kParallelism + t) * kChunkSize),
          .data_ptr = sender_payloads[s].data() + t * kChunkSize,
          .size_bytes = kChunkSize,
      });
    }
  }

  absl::Notification start_notification;
  std::vector<absl::Status> sender_statuses(kNumSenders);
  std::vector<absl::Duration> sender_latencies(kNumSenders);
  std::vector<std::thread> sender_threads;
  sender_threads.reserve(kNumSenders);

  for (int s = 0; s < kNumSenders; ++s) {
    sender_threads.emplace_back([&, s] {
      start_notification.WaitForNotification();
      const absl::Time t0 = absl::Now();
      sender_statuses[s] = src_transports[s]->PushBuffers(
          all_tasks[s], /*parallelism=*/kParallelism, kUuid);
      sender_latencies[s] = absl::Now() - t0;
    });
  }

  start_notification.Notify();
  for (auto& t : sender_threads) {
    t.join();
  }

  for (int s = 0; s < kNumSenders; ++s) {
    ABSL_EXPECT_OK(sender_statuses[s]);
  }
  EXPECT_TRUE(dst.WaitForDataReceived(kNotificationTimeout));

  for (int s = 0; s < kNumSenders; ++s) {
    for (int t = 0; t < kParallelism; ++t) {
      const size_t offset = (s * kParallelism + t) * kChunkSize;
      EXPECT_THAT(
          dst.DataSpan(offset, kChunkSize),
          Pointwise(Eq(), absl::MakeConstSpan(
                              sender_payloads[s].data() + t * kChunkSize,
                              kChunkSize)));
    }
  }

  absl::Duration max_latency = absl::ZeroDuration();
  for (int s = 0; s < kNumSenders; ++s) {
    max_latency = std::max(max_latency, sender_latencies[s]);
  }
  EXPECT_LT(max_latency, absl::Milliseconds(500));
}

// Holds every op-7 sender between its request and its payload for `delay`
// (the send-jitter fault), until GetFaultInjector().Reset().
absl::Status InstallSendJitter(absl::Duration delay) {
  FaultInjectionRule rule;
  rule.hook = std::string(hooks::kRawBufferTransportSendJitter);
  rule.action = FaultInjectionType::kDelay;
  rule.probability = 1.0;
  rule.min_delay_ms = static_cast<uint32_t>(absl::ToInt64Milliseconds(delay));
  rule.max_delay_ms = rule.min_delay_ms;
  return GetFaultInjector().Install({rule});
}

TEST_P(RawBufferTransportTest, PushHeldPastReadStallTimeoutCompletesByDefault) {
  GetFaultInjector().Reset();
  const absl::Cleanup reset_faults = [] { GetFaultInjector().Reset(); };
  ABSL_ASSERT_OK(InstallSendJitter(2 * kReadStallTimeout));
  constexpr size_t kSize = 1024;
  RawMockDelegate src(kSize);
  RawMockDelegate dst(kSize);
  RandomNonZero(src.DataSpan());
  RawBufferTransport src_transport(&src, kLocalPort);
  RawBufferTransport dst_transport(&dst, kLocalPort);
  BindControlChannels(&src_transport, &src, &dst_transport, &dst);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  constexpr uint64_t kUuid = 12345;
  ABSL_ASSERT_OK(dst_transport.RegisterExpectedChunks(kUuid, 1));
  const std::vector<BufferPushTask> tasks = {{
      .peer = GetIpPort(dst_transport),
      .data_ptr = src.data(),
      .size_bytes = kSize,
  }};

  ABSL_EXPECT_OK(src_transport.PushBuffers(tasks, /*parallelism=*/1, kUuid));

  EXPECT_TRUE(dst.WaitForDataReceived(kNotificationTimeout));
  EXPECT_THAT(dst.DataSpan(), Pointwise(Eq(), src.DataSpan()));
}

TEST_P(RawBufferTransportTest, ReadStallTimeoutFailsPushHeldPastIt) {
  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(log,
              Log(absl::LogSeverity::kError, _,
                  HasSubstr("ProcessPeerRequest failed: DEADLINE_EXCEEDED: "
                            "read failed after ")));
  log.StartCapturingLogs();
  GetFaultInjector().Reset();
  const absl::Cleanup reset_faults = [] { GetFaultInjector().Reset(); };
  ABSL_ASSERT_OK(InstallSendJitter(5 * kReadStallTimeout));
  constexpr size_t kSize = 1024;
  RawMockDelegate src(kSize);
  RawMockDelegate dst(kSize);
  RandomNonZero(src.DataSpan());
  RawBufferTransport src_transport(&src, kLocalPort);
  RawBufferTransport dst_transport(&dst, kLocalPort);
  ABSL_ASSERT_OK(dst_transport.SetAcceptedReadStallTimeout(kReadStallTimeout));
  BindControlChannels(&src_transport, &src, &dst_transport, &dst);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  constexpr uint64_t kUuid = 12345;
  ABSL_ASSERT_OK(dst_transport.RegisterExpectedChunks(kUuid, 1));
  const std::vector<BufferPushTask> tasks = {{
      .peer = GetIpPort(dst_transport),
      .data_ptr = src.data(),
      .size_bytes = kSize,
  }};

  EXPECT_THAT(src_transport.PushBuffers(tasks, /*parallelism=*/1, kUuid),
              StatusIs(absl::StatusCode::kInternal));

  EXPECT_FALSE(dst.WaitForDataReceived(kQuiesceDelay));
  EXPECT_THAT(dst.DataSpan(), Each(Eq(0)));
}

TEST_P(RawBufferTransportTest, RecordsTransferReceiveSpanBeforeOnDataReceived) {
  constexpr size_t kChunkBytes = 256;
  // 10240 B/s enforces a deterministic ~25 ms ingress sleep per 256-byte push.
  constexpr uint64_t kIngressBytesPerSec = kChunkBytes * 40;
  constexpr double kMinExpectedSpanMs = 15.0;

  RawMockDelegate src(kChunkBytes);
  std::fill(src.DataSpan().begin(), src.DataSpan().end(), 0x5A);
  RawMockDelegate dst(kChunkBytes);
  RawBufferTransport src_transport(&src, kLocalPort);
  auto dst_transport = std::make_unique<RawBufferTransport>(&dst, kLocalPort);
  BindControlChannels(&src_transport, &src, dst_transport.get(), &dst);
  auto ingress_limiter =
      std::make_shared<peregrine::v1::TestOnlyRateLimiter>(kIngressBytesPerSec);
  dst_transport->SetTestOnlyRateLimiters(/*egress=*/nullptr, ingress_limiter);
  const std::string dst_addr = GetIpPort(*dst_transport);

  auto expect_span_then_data = [&](uint64_t expected_uuid) {
    const std::vector<RawMockDelegate::ReceiveEvent> events =
        dst.receive_events();
    ASSERT_THAT(events, SizeIs(2));
    EXPECT_EQ(events[0].kind, RawMockDelegate::ReceiveEvent::Kind::kSpan);
    EXPECT_EQ(events[0].uuid, expected_uuid);
    ASSERT_TRUE(events[0].span_ms.has_value());
    EXPECT_GE(*events[0].span_ms, kMinExpectedSpanMs);
    EXPECT_EQ(events[1].kind, RawMockDelegate::ReceiveEvent::Kind::kData);
    EXPECT_EQ(events[1].uuid, expected_uuid);
  };

  // 1. op-5 single push (single layer).
  constexpr uint64_t kOp5Uuid = 5001;
  ABSL_ASSERT_OK(dst_transport->RegisterExpectedChunks(kOp5Uuid, 1));
  TF_ASSERT_OK_AND_ASSIGN(
      BufferRequest op5_req,
      BuildBufferRequest(kBufferId, kDstShardIdx, /*offset_bytes=*/0,
                         src.data(), kChunkBytes, kOp5Uuid, kOpBufferPush));
  ABSL_ASSERT_OK(src_transport.ProcessSocketBufferPush(dst_addr, op5_req));
  ASSERT_TRUE(dst.WaitForDataEventCount(1, kNotificationTimeout));
  expect_span_then_data(kOp5Uuid);

  // 2. op-7 single-layer batched push.
  dst.ClearReceiveEvents();
  constexpr uint64_t kOp7Uuid = 5002;
  ABSL_ASSERT_OK(dst_transport->RegisterExpectedChunks(kOp7Uuid, 1));
  const std::vector<BufferPushTask> op7_tasks = {{
      .peer = dst_addr,
      .buffer_id = kBufferId,
      .dst_shard_idx = kDstShardIdx,
      .data_ptr = src.data(),
      .size_bytes = kChunkBytes,
  }};
  ABSL_ASSERT_OK(
      src_transport.PushBuffers(op7_tasks, /*parallelism=*/1, kOp7Uuid));
  ASSERT_TRUE(dst.WaitForDataEventCount(1, kNotificationTimeout));
  expect_span_then_data(kOp7Uuid);

  // 3. Late-armed RegisterExpectedChunks (push completes before arming).
  // Wait for the per-layer callback so `raw_progress_` is committed before
  // RegisterExpectedChunks() runs synchronously on this thread.
  dst.ClearReceiveEvents();
  constexpr uint64_t kLateUuid = 5003;
  ABSL_ASSERT_OK(
      dst_transport->RegisterExpectedLayerChunks(kLateUuid, {{kBufferId, 1}}));
  ABSL_ASSERT_OK(
      src_transport.PushBuffers(op7_tasks, /*parallelism=*/1, kLateUuid));
  ASSERT_TRUE(dst.WaitForLayerTriggers(1, kNotificationTimeout));
  EXPECT_THAT(dst.receive_events(), IsEmpty());
  ABSL_ASSERT_OK(dst_transport->RegisterExpectedChunks(kLateUuid, 1));
  expect_span_then_data(kLateUuid);

  // 4. uuid == 0 emits neither span nor data completion events.
  dst.ClearReceiveEvents();
  TF_ASSERT_OK_AND_ASSIGN(
      BufferRequest zero_op5_req,
      BuildBufferRequest(kBufferId, kDstShardIdx, /*offset_bytes=*/0,
                         src.data(), kChunkBytes, /*uuid=*/0, kOpBufferPush));
  ABSL_ASSERT_OK(src_transport.ProcessSocketBufferPush(dst_addr, zero_op5_req));
  ABSL_ASSERT_OK(
      src_transport.PushBuffers(op7_tasks, /*parallelism=*/1, /*uuid=*/0));
  dst_transport.reset();
  EXPECT_THAT(dst.receive_events(), IsEmpty());
}

INSTANTIATE_TEST_SUITE_P(
    PspAndPlainTcp, RawBufferTransportTest, ::testing::Bool(),
    [](const ::testing::TestParamInfo<bool>& info) {
      return info.param ? "PSP" : "PlainTcp";
    });

TEST(RawBufferTransportEnvTest, ValidEnvOverrides) {
  ScopedEnvVar env_backlog("TPU_RAIDEN_TCP_LISTEN_BACKLOG", "1024");
  ScopedEnvVar env_reserve("TPU_RAIDEN_TCP_ACCEPT_BATCH_RESERVE", "32");

  RawMockDelegate delegate(1024);
  RawBufferTransport transport(&delegate, /*local_port=*/0);
  EXPECT_GT(transport.local_port(), 0);
}

TEST(RawBufferTransportEnvTest, NonPositiveOrInvalidEnvUsesDefault) {
  for (const char* invalid_val : {"0", "-5", "not_an_int"}) {
    ScopedEnvVar env_backlog("TPU_RAIDEN_TCP_LISTEN_BACKLOG", invalid_val);
    ScopedEnvVar env_reserve("TPU_RAIDEN_TCP_ACCEPT_BATCH_RESERVE",
                             invalid_val);

    RawMockDelegate delegate(1024);
    RawBufferTransport transport(&delegate, /*local_port=*/0);
    EXPECT_GT(transport.local_port(), 0);
  }
}

TEST(RawBufferTransportEnvTest, PinRecvThreadToNicNumaDoesNotAffectTransfer) {
  // Loopback connections resolve to no host NIC, so the worker takes the
  // "unresolved, not pinned" branch. This covers the switch parsing and the
  // per-connection lookup without depending on the host's NUMA topology.
  ScopedEnvVar env_pin("TPU_RAIDEN_PIN_RECV_THREAD_TO_NIC_NUMA", "1");

  constexpr size_t kSize = 4096;
  RawMockDelegate src(kSize);
  RawMockDelegate dst(kSize);
  RandomNonZero(src.DataSpan());
  RawBufferTransport src_transport(&src, kLocalPort);
  RawBufferTransport dst_transport(&dst, kLocalPort);

  ASSERT_OK(src_transport.ProcessSocketBufferPush(
      GetIpPort(dst_transport),
      *BuildBufferRequest(kBufferId, kDstShardIdx, /*offset_bytes=*/0,
                          src.data(), kSize, /*uuid=*/0, kOpBufferPush)));
  EXPECT_THAT(dst.DataSpan(), Pointwise(Eq(), src.DataSpan()));
}

// Peer address of the connected socket `fd`, as reported by getpeername().
std::string GetPeerIp(int fd) {
  struct sockaddr_storage addr;
  socklen_t addr_len = sizeof(addr);
  if (getpeername(fd, reinterpret_cast<struct sockaddr*>(&addr), &addr_len) !=
      0) {
    return "";
  }
  char ip_str[INET6_ADDRSTRLEN] = {0};
  if (addr.ss_family == AF_INET) {
    auto* sin = reinterpret_cast<struct sockaddr_in*>(&addr);
    inet_ntop(AF_INET, &sin->sin_addr, ip_str, sizeof(ip_str));
  } else if (addr.ss_family == AF_INET6) {
    auto* sin6 = reinterpret_cast<struct sockaddr_in6*>(&addr);
    inet_ntop(AF_INET6, &sin6->sin6_addr, ip_str, sizeof(ip_str));
  }
  return std::string(ip_str);
}

// Minimal IPv4 loopback server speaking the kOpBufferPush, kOpBufferPushBatched
// and kOpBufferPull wire protocols, recording the address each accepted
// connection arrived from. A server-side RawBufferTransport cannot observe
// this: its `custom_request_handler` (the only hook that sees the accepted fd)
// is never reached for these opcodes. The client under test still runs the
// real PushBuffers / ProcessSocketBufferPush / PullBuffer path.
class PeerIpRecordingServer {
 public:
  explicit PeerIpRecordingServer(std::vector<uint8_t> pull_payload)
      : pull_payload_(std::move(pull_payload)) {
    listen_fd_ = socket(AF_INET, SOCK_STREAM, 0);
    CHECK_GE(listen_fd_, 0);
    struct sockaddr_in sa = {};
    sa.sin_family = AF_INET;
    sa.sin_port = 0;
    CHECK_EQ(inet_pton(AF_INET, "127.0.0.1", &sa.sin_addr), 1);
    CHECK_EQ(
        bind(listen_fd_, reinterpret_cast<struct sockaddr*>(&sa), sizeof(sa)),
        0);
    CHECK_EQ(listen(listen_fd_, 16), 0);
    socklen_t len = sizeof(sa);
    CHECK_EQ(
        getsockname(listen_fd_, reinterpret_cast<struct sockaddr*>(&sa), &len),
        0);
    port_ = ntohs(sa.sin_port);
    thread_ = std::thread(&PeerIpRecordingServer::Serve, this);
  }

  ~PeerIpRecordingServer() {
    shutdown(listen_fd_, SHUT_RDWR);
    thread_.join();
    {
      absl::MutexLock lock(mu_);
      for (const int fd : client_fds_) {
        shutdown(fd, SHUT_RDWR);
      }
    }
    for (std::thread& t : client_threads_) {
      if (t.joinable()) t.join();
    }
    close(listen_fd_);
  }

  std::string address() const { return absl::StrCat("127.0.0.1:", port_); }

  std::vector<std::string> peer_ips() const {
    absl::MutexLock lock(mu_);
    return peer_ips_;
  }

  std::vector<uint8_t> received() const {
    absl::MutexLock lock(mu_);
    return received_;
  }

 private:
  void Serve() {
    while (true) {
      const int fd = accept(listen_fd_, nullptr, nullptr);
      if (fd < 0) return;
      {
        absl::MutexLock lock(mu_);
        peer_ips_.push_back(GetPeerIp(fd));
        client_fds_.push_back(fd);
      }
      client_threads_.emplace_back([this, fd]() {
        // Serve requests until the client closes the (pooled) connection.
        while (ServeOneRequest(fd).ok()) {
        }
        close(fd);
      });
    }
  }

  absl::Status ServeOneRequest(int fd) {
    char header_buf[kChunkHeaderSize];
    ABSL_RETURN_IF_ERROR(ReadExact(fd, header_buf, sizeof(header_buf)));
    ABSL_ASSIGN_OR_RETURN(const ChunkHeader header,
                          DeserializeChunkHeader(header_buf));
    switch (header.op) {
      case kOpBufferPush:
        return ReadPayloadAndAck(fd, header.count_or_size);
      case kOpBufferPushBatched: {
        std::vector<char> metadata(header.count_or_size * header.metadata_size);
        ABSL_RETURN_IF_ERROR(ReadExact(fd, metadata.data(), metadata.size()));
        size_t total_bytes = 0;
        for (uint32_t i = 0; i < header.count_or_size; ++i) {
          ABSL_ASSIGN_OR_RETURN(
              const ChunkMetadata meta,
              DeserializeChunkMetadata(
                  absl::MakeConstSpan(
                      metadata.data() + i * header.metadata_size,
                      header.metadata_size),
                  header.version));
          total_bytes += static_cast<size_t>(meta.size_bytes) * meta.count;
        }
        return ReadPayloadAndAck(fd, total_bytes);
      }
      case kOpBufferPull:
        CHECK_LE(header.count_or_size, pull_payload_.size());
        return WriteExact(fd, pull_payload_.data(), header.count_or_size);
      default:
        return absl::UnimplementedError(
            absl::StrCat("unexpected op ", header.op));
    }
  }

  absl::Status ReadPayloadAndAck(int fd, size_t size_bytes) {
    std::vector<uint8_t> payload(size_bytes);
    ABSL_RETURN_IF_ERROR(ReadExact(fd, payload.data(), payload.size()));
    {
      absl::MutexLock lock(mu_);
      received_.insert(received_.end(), payload.begin(), payload.end());
    }
    const uint8_t ack = 1;
    return WriteExact(fd, &ack, 1);
  }

  const std::vector<uint8_t> pull_payload_;
  int listen_fd_ = -1;
  int port_ = 0;
  std::thread thread_;
  std::vector<std::thread> client_threads_;
  mutable absl::Mutex mu_;
  std::vector<int> client_fds_ ABSL_GUARDED_BY(mu_);
  std::vector<std::string> peer_ips_ ABSL_GUARDED_BY(mu_);
  std::vector<uint8_t> received_ ABSL_GUARDED_BY(mu_);
};

std::vector<BufferPushTask> MakeSinglePushTask(absl::string_view peer,
                                               const std::vector<uint8_t>& p) {
  return {{.peer = std::string(peer),
           .buffer_id = kBufferId,
           .dst_shard_idx = kDstShardIdx,
           .dst_offset_bytes = 0,
           .data_ptr = p.data(),
           .size_bytes = p.size()}};
}

TEST(RawBufferTransportSourceBindTest,
     OutboundConnectionsDoNotBindWhenSourceBindDisabled) {
  ScopedEnvVar env(/*name=*/"TPU_RAIDEN_ENABLE_SOURCE_IP_BIND",
                   /*value=*/nullptr);
  PeerIpRecordingServer server(/*pull_payload=*/{});

  // Before SourceIpForPeer, the client bound every outbound connection to
  // local_ips[0] regardless of the opt-in, so the server would have observed
  // 127.0.0.2 here.
  RawMockDelegate client_delegate(16);
  RawBufferTransport client(&client_delegate, kLocalPort,
                            /*local_ips=*/{"127.0.0.2"});
  const std::vector<uint8_t> payload = {1, 2, 3, 4};

  ASSERT_OK(client.PushBuffers(MakeSinglePushTask(server.address(), payload),
                               /*parallelism=*/1, /*uuid=*/0));

  EXPECT_THAT(server.received(), ElementsAre(1, 2, 3, 4));
  EXPECT_THAT(server.peer_ips(),
              ElementsAre(::testing::HasSubstr("127.0.0.1")));
}

TEST(RawBufferTransportSourceBindTest,
     OutboundConnectionsBindFirstLocalIpThatRoutesToPeer) {
  ScopedEnvVar env(/*name=*/"TPU_RAIDEN_ENABLE_SOURCE_IP_BIND", /*value=*/"1");
  PeerIpRecordingServer server(/*pull_payload=*/{});

  // 192.0.2.1 (TEST-NET-1) is not a local address, so the old local_ips[0]
  // choice would have been unbindable; 127.0.0.5 routes to the loopback peer.
  RawMockDelegate client_delegate(16);
  RawBufferTransport client(&client_delegate, kLocalPort,
                            /*local_ips=*/{"192.0.2.1", "127.0.0.5"});
  EXPECT_EQ(client.bound_ip(), "192.0.2.1");
  const std::vector<uint8_t> payload = {5, 6, 7, 8};

  ASSERT_OK(client.PushBuffers(MakeSinglePushTask(server.address(), payload),
                               /*parallelism=*/1, /*uuid=*/0));

  EXPECT_THAT(server.received(), ElementsAre(5, 6, 7, 8));
  EXPECT_THAT(server.peer_ips(),
              ElementsAre(::testing::HasSubstr("127.0.0.5")));
}

TEST(RawBufferTransportSourceBindTest,
     OutboundConnectionsFallBackToKernelWhenNoLocalIpRoutesToPeer) {
  ScopedEnvVar env(/*name=*/"TPU_RAIDEN_ENABLE_SOURCE_IP_BIND", /*value=*/"1");
  PeerIpRecordingServer server(/*pull_payload=*/{});

  RawMockDelegate client_delegate(16);
  RawBufferTransport client(&client_delegate, kLocalPort,
                            /*local_ips=*/{"192.0.2.1"});
  const std::vector<uint8_t> payload = {9, 10, 11, 12};

  ASSERT_OK(client.ProcessSocketBufferPush(
      server.address(),
      *BuildBufferRequest(kBufferId, kDstShardIdx, /*offset_bytes=*/0,
                          payload.data(), payload.size(), /*uuid=*/0,
                          kOpBufferPush)));

  EXPECT_THAT(server.received(), ElementsAre(9, 10, 11, 12));
  EXPECT_THAT(server.peer_ips(),
              ElementsAre(::testing::HasSubstr("127.0.0.1")));
}

TEST(RawBufferTransportSourceBindTest, PullBindsFirstLocalIpThatRoutesToPeer) {
  ScopedEnvVar env(/*name=*/"TPU_RAIDEN_ENABLE_SOURCE_IP_BIND", /*value=*/"1");
  PeerIpRecordingServer server(/*pull_payload=*/{13, 14, 15, 16});

  RawMockDelegate client_delegate(4);
  RawBufferTransport client(&client_delegate, kLocalPort,
                            /*local_ips=*/{"192.0.2.1", "127.0.0.5"});

  ASSERT_OK(client.PullBuffer(server.address(), kBufferId, kSrcShardIdx,
                              /*src_offset_bytes=*/0, kDstShardIdx,
                              /*dst_offset_bytes=*/0, /*size_bytes=*/4));

  EXPECT_THAT(client_delegate.DataSpan(), ElementsAre(13, 14, 15, 16));
  EXPECT_THAT(server.peer_ips(),
              ElementsAre(::testing::HasSubstr("127.0.0.5")));
}

TEST(RawBufferTransportSourceBindTest,
     OutboundConnectionsRoundRobinAcrossAllRoutableLocalIps) {
  ScopedEnvVar env(/*name=*/"TPU_RAIDEN_ENABLE_SOURCE_IP_BIND", /*value=*/"1");
  PeerIpRecordingServer server(/*pull_payload=*/{});

  RawMockDelegate client_delegate(16);
  RawBufferTransport client(
      &client_delegate, kLocalPort,
      /*local_ips=*/{"192.0.2.1", "127.0.0.5", "127.0.0.6"});
  const std::vector<uint8_t> first_payload = {1, 2, 3, 4};
  const std::vector<uint8_t> second_payload = {5, 6, 7, 8};

  ASSERT_OK(
      client.PushBuffers(MakeSinglePushTask(server.address(), first_payload),
                         /*parallelism=*/1, /*uuid=*/0));
  ASSERT_OK(
      client.PushBuffers(MakeSinglePushTask(server.address(), second_payload),
                         /*parallelism=*/1, /*uuid=*/1));

  EXPECT_THAT(server.peer_ips(), ::testing::UnorderedElementsAre(
                                     ::testing::HasSubstr("127.0.0.5"),
                                     ::testing::HasSubstr("127.0.0.6")));
}

// Destination delegate whose only host buffer is a `span_size`-byte window in
// the middle of a larger allocation. The window and the guard bands on both
// sides of it start filled with 0xAB, so a test can tell whether a push wrote
// outside the window it was given.
class GuardedSpanDelegate : public RawBufferTransportDelegate {
 public:
  explicit GuardedSpanDelegate(size_t span_size)
      : span_size_(span_size), backing_(span_size + 2 * kGuardSize, 0xAB) {}

  using RawBufferTransportDelegate::GetHostBuffer;

  absl::StatusOr<absl::Span<const uint8_t>> GetHostBuffer(
      size_t /*buffer_id*/, size_t /*shard_idx*/) const override {
    return absl::Span<const uint8_t>(backing_.data() + kGuardSize, span_size_);
  }

  absl::Span<const uint8_t> AllBytes() const { return backing_; }

  absl::Span<const uint8_t> PrefixGuard() const {
    return absl::MakeConstSpan(backing_.data(), kGuardSize);
  }

  absl::Span<const uint8_t> SpanData() const {
    return absl::MakeConstSpan(backing_.data() + kGuardSize, span_size_);
  }

  absl::Span<const uint8_t> SuffixGuard() const {
    return absl::MakeConstSpan(backing_.data() + kGuardSize + span_size_,
                               kGuardSize);
  }

 private:
  // Each guard band is as large as the largest out-of-bounds write the tests
  // below can provoke (one extra 64-byte slice past the end), so a bounds
  // regression fails the guard checks instead of corrupting the heap.
  static constexpr size_t kGuardSize = 64;

  const size_t span_size_;
  std::vector<uint8_t> backing_;
};

// Minimal delegate that advertises a synthetic large span length backed by a
// single byte, for testing upfront total_bytes overflow rejection without
// allocating gigabytes (the advertised length is never dereferenced).
class SyntheticLargeSpanDelegate : public RawBufferTransportDelegate {
 public:
  explicit SyntheticLargeSpanDelegate(size_t advertised_size)
      : advertised_size_(advertised_size) {}

  using RawBufferTransportDelegate::GetHostBuffer;

  absl::StatusOr<absl::Span<const uint8_t>> GetHostBuffer(
      size_t /*buffer_id*/, size_t /*shard_idx*/) const override {
    return absl::Span<const uint8_t>(&backing_, advertised_size_);
  }

  uint8_t byte() const { return backing_; }

 private:
  uint8_t backing_ = 0xAB;
  const size_t advertised_size_;
};

::testing::Matcher<const std::string&> PeerInvalidArg(
    absl::string_view detail) {
  return HasSubstr(
      absl::StrCat("ProcessPeerRequest failed: INVALID_ARGUMENT: ", detail));
}

::testing::Matcher<const std::string&> PeerOob(absl::string_view kind,
                                               absl::string_view detail,
                                               int item = 0) {
  return PeerInvalidArg(absl::StrCat("Destination out of bounds in ", kind,
                                     " push: item ", item,
                                     " (layer 0, shard 0) ", detail));
}

auto PeerClosed() {
  return StatusIs(absl::StatusCode::kInternal, Not(HasSubstr("timeout")));
}

auto PeerEof() {
  return StatusIs(absl::StatusCode::kInternal, HasSubstr("eof"));
}

absl::Status PushOne(RawBufferTransport& src, BufferPushTask task) {
  return src.PushBuffers({std::move(task)}, /*parallelism=*/1, /*uuid=*/0);
}

// Serializes the header and V2 metadata items of an op-7
// (kOpBufferPushBatched) request, without payload, as a peer sends them.
std::vector<char> SerializeOp7V2Request(uint64_t uuid,
                                        absl::Span<const ChunkMetadata> items) {
  ChunkHeader header = {};
  header.version = 2;
  header.op = kOpBufferPushBatched;
  header.metadata_size = kMetadataV2Size;
  header.count_or_size = static_cast<uint32_t>(items.size());
  header.uuid = uuid;
  const auto s_header = SerializeChunkHeader(header);
  std::vector<char> req(s_header.begin(), s_header.end());
  for (const ChunkMetadata& item : items) {
    const auto s_meta = SerializeChunkMetadata(item, /*ver=*/2);
    req.insert(req.end(), s_meta.begin(), s_meta.end());
  }
  return req;
}

absl::StatusOr<uint8_t> SendRawOp7V2AndReadAck(
    absl::string_view dst_addr, absl::Span<const ChunkMetadata> items,
    absl::Span<const uint8_t> payload = {}, uint64_t uuid = 0) {
  ABSL_ASSIGN_OR_RETURN(const int fd, ConnectToPeer(dst_addr));
  const absl::Cleanup close_fd = [fd] { close(fd); };
  const std::vector<char> req = SerializeOp7V2Request(uuid, items);
  ABSL_RETURN_IF_ERROR(WriteExact(fd, req.data(), req.size()));
  if (!payload.empty()) {
    ABSL_RETURN_IF_ERROR(WriteExact(fd, payload.data(), payload.size()));
  }
  uint8_t ack = 0;
  ABSL_RETURN_IF_ERROR(ReadExact(fd, &ack, 1, /*timeout_ms=*/5000));
  return ack;
}

TEST(RawBufferTransportBatchedPushBoundsTest,
     RejectsContiguousOutOfBoundsWithoutOverwritingGuardBand) {
  constexpr uint64_t kWrapSliceBytes =
      (std::numeric_limits<uint64_t>::max() / 2) + 1;
  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(log, Log(absl::LogSeverity::kError, _,
                       PeerOob("batched",
                               "count 2 * size_bytes 64 exceeds host buffer "
                               "size 64")));
  EXPECT_CALL(log,
              Log(absl::LogSeverity::kError, _,
                  PeerOob("batched",
                          absl::StrCat("count 2 * size_bytes ", kWrapSliceBytes,
                                       " exceeds host buffer size 64"))));
  log.StartCapturingLogs();

  GuardedSpanDelegate dst(/*span_size=*/64);
  RawBufferTransport dst_transport(&dst, kLocalPort);
  RawMockDelegate src_delegate(1);
  RawBufferTransport src_transport(&src_delegate, kLocalPort);
  const std::string dst_addr = GetIpPort(dst_transport);

  std::vector<uint8_t> payload(128, 0xCD);
  EXPECT_THAT(PushOne(src_transport, {.peer = dst_addr,
                                      .data_ptr = payload.data(),
                                      .size_bytes = 64,
                                      .dst_stride_bytes = 64,
                                      .count = 2,
                                      .src_stride_bytes = 64}),
              PeerClosed());
  // count=2 * ((UINT64_MAX / 2) + 1) wraps modulo 2^64 to 0 if unchecked.
  EXPECT_THAT(
      SendRawOp7V2AndReadAck(
          dst_addr, {ChunkMetadata{.size_bytes = kWrapSliceBytes, .count = 2}}),
      PeerEof());
  EXPECT_THAT(dst.AllBytes(), Each(Eq(0xAB)));

  // Positive pair: count=1 fits exactly inside the 64-byte host span.
  ABSL_EXPECT_OK(PushOne(src_transport, {.peer = dst_addr,
                                         .data_ptr = payload.data(),
                                         .size_bytes = 64,
                                         .dst_stride_bytes = 64,
                                         .count = 1,
                                         .src_stride_bytes = 64}));
  EXPECT_THAT(dst.PrefixGuard(), Each(Eq(0xAB)));
  EXPECT_THAT(dst.SpanData(), Each(Eq(0xCD)));
  EXPECT_THAT(dst.SuffixGuard(), Each(Eq(0xAB)));
}

TEST(RawBufferTransportBatchedPushBoundsTest,
     RejectsStridedWrapUnderflowWithoutOverwritingPrefixGuard) {
  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(
      log,
      Log(absl::LogSeverity::kError, _,
          PeerOob("strided",
                  absl::StrCat("count 2 with stride ", SIZE_MAX - 7,
                               " and size_bytes 8 exceeds host buffer size "
                               "64"))));
  EXPECT_CALL(log, Log(absl::LogSeverity::kError, _,
                       PeerOob("strided",
                               "count 2 with stride 64 and size_bytes 8 "
                               "exceeds host buffer size 64")));
  EXPECT_CALL(log, Log(absl::LogSeverity::kError, _,
                       PeerOob("strided",
                               "size_bytes 65 exceeds host buffer size 64")));
  log.StartCapturingLogs();

  GuardedSpanDelegate dst(/*span_size=*/64);
  RawBufferTransport dst_transport(&dst, kLocalPort);
  RawMockDelegate src_delegate(1);
  RawBufferTransport src_transport(&src_delegate, kLocalPort);
  const std::string dst_addr = GetIpPort(dst_transport);

  std::vector<uint8_t> payload(16, 0xCD);
  // dst_stride = SIZE_MAX - 7 wraps (count - 1) * dst_stride + size_bytes to 0,
  // writing segment 1 at base - 8 if unchecked.
  EXPECT_THAT(PushOne(src_transport, {.peer = dst_addr,
                                      .data_ptr = payload.data(),
                                      .size_bytes = 8,
                                      .dst_stride_bytes = SIZE_MAX - 7,
                                      .count = 2,
                                      .src_stride_bytes = 8}),
              PeerClosed());
  // Non-wrapping strided span that exceeds host_size (64 + 8 = 72 > 64).
  EXPECT_THAT(PushOne(src_transport, {.peer = dst_addr,
                                      .data_ptr = payload.data(),
                                      .size_bytes = 8,
                                      .dst_stride_bytes = 64,
                                      .count = 2,
                                      .src_stride_bytes = 8}),
              PeerClosed());
  // Single strided slice larger than host_size (size_bytes=65 > 64).
  std::vector<uint8_t> oversized_payload(130, 0xCD);
  EXPECT_THAT(PushOne(src_transport, {.peer = dst_addr,
                                      .data_ptr = oversized_payload.data(),
                                      .size_bytes = 65,
                                      .dst_stride_bytes = 128,
                                      .count = 2,
                                      .src_stride_bytes = 65}),
              PeerClosed());
  EXPECT_THAT(dst.AllBytes(), Each(Eq(0xAB)));

  // Positive pair: valid strided push writes [0, 8) and [16, 24) only.
  ABSL_EXPECT_OK(PushOne(src_transport, {.peer = dst_addr,
                                         .data_ptr = payload.data(),
                                         .size_bytes = 8,
                                         .dst_stride_bytes = 16,
                                         .count = 2,
                                         .src_stride_bytes = 8}));
  EXPECT_THAT(dst.PrefixGuard(), Each(Eq(0xAB)));
  EXPECT_THAT(dst.SuffixGuard(), Each(Eq(0xAB)));
  const absl::Span<const uint8_t> span = dst.SpanData();
  EXPECT_THAT(span.subspan(0, 8), Each(Eq(0xCD)));
  EXPECT_THAT(span.subspan(8, 8), Each(Eq(0xAB)));
  EXPECT_THAT(span.subspan(16, 8), Each(Eq(0xCD)));
  EXPECT_THAT(span.subspan(24), Each(Eq(0xAB)));
}

TEST(RawBufferTransportBatchedPushBoundsTest,
     RejectsNonZeroOffsetBoundsAndWraparound) {
  constexpr uint64_t kContigWrapOffset =
      std::numeric_limits<uint64_t>::max() - 7;
  constexpr uint64_t kStridedWrapOffset =
      std::numeric_limits<uint64_t>::max() - 15;
  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(log, Log(absl::LogSeverity::kError, _,
                       PeerOob("batched",
                               "offset 32 + bytes 40 exceeds host buffer size "
                               "64")));
  EXPECT_CALL(
      log,
      Log(absl::LogSeverity::kError, _,
          PeerOob("batched",
                  absl::StrCat("offset ", kContigWrapOffset,
                               " + bytes 16 exceeds host buffer size 64"))));
  EXPECT_CALL(log, Log(absl::LogSeverity::kError, _,
                       PeerOob("strided",
                               "offset 48 + span 24 exceeds host buffer size "
                               "64")));
  EXPECT_CALL(
      log,
      Log(absl::LogSeverity::kError, _,
          PeerOob("strided",
                  absl::StrCat("offset ", kStridedWrapOffset,
                               " + span 24 exceeds host buffer size 64"))));
  log.StartCapturingLogs();

  GuardedSpanDelegate dst(/*span_size=*/64);
  RawBufferTransport dst_transport(&dst, kLocalPort);
  RawMockDelegate src_delegate(1);
  RawBufferTransport src_transport(&src_delegate, kLocalPort);
  const std::string dst_addr = GetIpPort(dst_transport);

  std::vector<uint8_t> payload_cd(40, 0xCD);
  std::vector<uint8_t> payload_ce(16, 0xCE);
  // Contiguous OOB (32 + 40 > 64) and uint64 wraparound ((UINT64_MAX-7)+16).
  EXPECT_THAT(PushOne(src_transport, {.peer = dst_addr,
                                      .dst_offset_bytes = 32,
                                      .data_ptr = payload_cd.data(),
                                      .size_bytes = 40}),
              PeerClosed());
  EXPECT_THAT(PushOne(src_transport, {.peer = dst_addr,
                                      .dst_offset_bytes = kContigWrapOffset,
                                      .data_ptr = payload_cd.data(),
                                      .size_bytes = 16}),
              PeerClosed());
  // Strided OOB (48 + 24 > 64) and uint64 wraparound ((UINT64_MAX-15)+24).
  EXPECT_THAT(PushOne(src_transport, {.peer = dst_addr,
                                      .dst_offset_bytes = 48,
                                      .data_ptr = payload_ce.data(),
                                      .size_bytes = 8,
                                      .dst_stride_bytes = 16,
                                      .count = 2,
                                      .src_stride_bytes = 8}),
              PeerClosed());
  EXPECT_THAT(PushOne(src_transport, {.peer = dst_addr,
                                      .dst_offset_bytes = kStridedWrapOffset,
                                      .data_ptr = payload_ce.data(),
                                      .size_bytes = 8,
                                      .dst_stride_bytes = 16,
                                      .count = 2,
                                      .src_stride_bytes = 8}),
              PeerClosed());
  EXPECT_THAT(dst.AllBytes(), Each(Eq(0xAB)));

  // Positive pair: valid non-zero-offset contiguous and strided pushes.
  ABSL_EXPECT_OK(
      src_transport.PushBuffers({BufferPushTask{.peer = dst_addr,
                                                .dst_offset_bytes = 8,
                                                .data_ptr = payload_cd.data(),
                                                .size_bytes = 16},
                                 BufferPushTask{.peer = dst_addr,
                                                .dst_offset_bytes = 32,
                                                .data_ptr = payload_ce.data(),
                                                .size_bytes = 8,
                                                .dst_stride_bytes = 16,
                                                .count = 2,
                                                .src_stride_bytes = 8}},
                                /*parallelism=*/1, /*uuid=*/0));
  EXPECT_THAT(dst.PrefixGuard(), Each(Eq(0xAB)));
  EXPECT_THAT(dst.SuffixGuard(), Each(Eq(0xAB)));
  const absl::Span<const uint8_t> span = dst.SpanData();
  EXPECT_THAT(span.subspan(0, 8), Each(Eq(0xAB)));
  EXPECT_THAT(span.subspan(8, 16), Each(Eq(0xCD)));
  EXPECT_THAT(span.subspan(24, 8), Each(Eq(0xAB)));
  EXPECT_THAT(span.subspan(32, 8), Each(Eq(0xCE)));
  EXPECT_THAT(span.subspan(40, 8), Each(Eq(0xAB)));
  EXPECT_THAT(span.subspan(48, 8), Each(Eq(0xCE)));
  EXPECT_THAT(span.subspan(56), Each(Eq(0xAB)));
}

TEST(RawBufferTransportBatchedPushBoundsTest,
     RejectsMultiItemBatchAtomicallyBeforeWritingEarlierItems) {
  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(log, Log(absl::LogSeverity::kError, _,
                       PeerOob("batched",
                               "offset 56 + bytes 16 exceeds host buffer size "
                               "64",
                               /*item=*/1)));
  log.StartCapturingLogs();

  GuardedSpanDelegate dst(/*span_size=*/64);
  RawBufferTransport dst_transport(&dst, kLocalPort);
  RawMockDelegate src_delegate(1);
  RawBufferTransport src_transport(&src_delegate, kLocalPort);
  const std::string dst_addr = GetIpPort(dst_transport);

  std::vector<uint8_t> payload_cd(16, 0xCD);
  std::vector<uint8_t> payload_ce(16, 0xCE);
  // Item 0 is in-bounds, item 1 is OOB; upfront validation rejects before I/O.
  EXPECT_THAT(
      src_transport.PushBuffers({BufferPushTask{.peer = dst_addr,
                                                .dst_offset_bytes = 0,
                                                .data_ptr = payload_cd.data(),
                                                .size_bytes = 16},
                                 BufferPushTask{.peer = dst_addr,
                                                .dst_offset_bytes = 56,
                                                .data_ptr = payload_ce.data(),
                                                .size_bytes = 16}},
                                /*parallelism=*/1, /*uuid=*/0),
      PeerClosed());
  EXPECT_THAT(dst.AllBytes(), Each(Eq(0xAB)));

  // Positive pair: both items in-bounds write cleanly.
  ABSL_EXPECT_OK(
      src_transport.PushBuffers({BufferPushTask{.peer = dst_addr,
                                                .dst_offset_bytes = 0,
                                                .data_ptr = payload_cd.data(),
                                                .size_bytes = 16},
                                 BufferPushTask{.peer = dst_addr,
                                                .dst_offset_bytes = 48,
                                                .data_ptr = payload_ce.data(),
                                                .size_bytes = 16}},
                                /*parallelism=*/1, /*uuid=*/0));
  EXPECT_THAT(dst.PrefixGuard(), Each(Eq(0xAB)));
  EXPECT_THAT(dst.SuffixGuard(), Each(Eq(0xAB)));
  const absl::Span<const uint8_t> span = dst.SpanData();
  EXPECT_THAT(span.subspan(0, 16), Each(Eq(0xCD)));
  EXPECT_THAT(span.subspan(16, 32), Each(Eq(0xAB)));
  EXPECT_THAT(span.subspan(48, 16), Each(Eq(0xCE)));
}

TEST(RawBufferTransportBatchedPushBoundsTest,
     RejectsHugeStridedCountWithoutOomAndSkipsZeroByteSegments) {
  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(
      log,
      Log(absl::LogSeverity::kError, _,
          PeerOob("strided",
                  absl::StrCat("count ", UINT32_MAX,
                               " with stride 2 and size_bytes 1 exceeds host "
                               "buffer size 64"))));
  EXPECT_CALL(
      log,
      Log(absl::LogSeverity::kError, _,
          PeerOob("strided",
                  absl::StrCat("count ", UINT32_MAX,
                               " with stride 2 and size_bytes 0 exceeds host "
                               "buffer size 64"))));
  log.StartCapturingLogs();

  GuardedSpanDelegate dst(/*span_size=*/64);
  RawBufferTransport dst_transport(&dst, kLocalPort);
  const std::string dst_addr = GetIpPort(dst_transport);

  // Non-zero and zero-byte slices with huge strided counts must be refused
  // cleanly without reserving gigabytes of iovecs or looping UINT32_MAX times.
  EXPECT_THAT(
      SendRawOp7V2AndReadAck(dst_addr, {ChunkMetadata{.size_bytes = 1,
                                                      .dst_stride_bytes = 2,
                                                      .count = UINT32_MAX}}),
      PeerEof());
  EXPECT_THAT(
      SendRawOp7V2AndReadAck(dst_addr, {ChunkMetadata{.size_bytes = 0,
                                                      .dst_stride_bytes = 2,
                                                      .count = UINT32_MAX}}),
      PeerEof());

  // Valid zero-byte contiguous and in-bounds strided items succeed immediately
  // without touching the buffer.
  EXPECT_THAT(
      SendRawOp7V2AndReadAck(dst_addr, {ChunkMetadata{.size_bytes = 0,
                                                      .dst_stride_bytes = 0,
                                                      .count = UINT32_MAX}}),
      IsOkAndHolds(uint8_t{1}));
  EXPECT_THAT(
      SendRawOp7V2AndReadAck(
          dst_addr,
          {ChunkMetadata{.size_bytes = 0, .dst_stride_bytes = 1, .count = 65}}),
      IsOkAndHolds(uint8_t{1}));
  EXPECT_THAT(dst.AllBytes(), Each(Eq(0xAB)));

  // Mixed batch with total_bytes > 0 exercises the streaming loop's
  // `meta.size_bytes == 0` skip alongside a live payload item.
  const std::vector<uint8_t> payload(16, 0xCD);
  EXPECT_THAT(
      SendRawOp7V2AndReadAck(
          dst_addr,
          {ChunkMetadata{.size_bytes = 0, .dst_stride_bytes = 1, .count = 65},
           ChunkMetadata{.dst_offset_bytes = 8, .size_bytes = 16, .count = 1}},
          payload),
      IsOkAndHolds(uint8_t{1}));
  EXPECT_THAT(dst.PrefixGuard(), Each(Eq(0xAB)));
  EXPECT_THAT(dst.SuffixGuard(), Each(Eq(0xAB)));
  const absl::Span<const uint8_t> span = dst.SpanData();
  EXPECT_THAT(span.subspan(0, 8), Each(Eq(0xAB)));
  EXPECT_THAT(span.subspan(8, 16), Each(Eq(0xCD)));
  EXPECT_THAT(span.subspan(24), Each(Eq(0xAB)));
}

TEST(RawBufferTransportBatchedPushBoundsTest, HandlesEmptyHostSpanBounds) {
  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(log, Log(absl::LogSeverity::kError, _,
                       PeerOob("batched",
                               "count 1 * size_bytes 1 exceeds host buffer "
                               "size 0")));
  EXPECT_CALL(
      log,
      Log(absl::LogSeverity::kError, _,
          PeerOob("batched", "offset 1 + bytes 0 exceeds host buffer size 0")));
  EXPECT_CALL(log, Log(absl::LogSeverity::kError, _,
                       PeerOob("strided",
                               "count 2 with stride 1 and size_bytes 0 exceeds "
                               "host buffer size 0")));
  log.StartCapturingLogs();

  GuardedSpanDelegate dst(/*span_size=*/0);
  RawBufferTransport dst_transport(&dst, kLocalPort);
  const std::string dst_addr = GetIpPort(dst_transport);

  EXPECT_THAT(SendRawOp7V2AndReadAck(
                  dst_addr, {ChunkMetadata{.size_bytes = 1, .count = 1}}),
              PeerEof());
  EXPECT_THAT(
      SendRawOp7V2AndReadAck(
          dst_addr,
          {ChunkMetadata{.dst_offset_bytes = 1, .size_bytes = 0, .count = 1}}),
      PeerEof());
  EXPECT_THAT(
      SendRawOp7V2AndReadAck(
          dst_addr,
          {ChunkMetadata{.size_bytes = 0, .dst_stride_bytes = 1, .count = 2}}),
      PeerEof());

  // Positive pair: zero-byte write at offset 0 succeeds on an empty host span.
  EXPECT_THAT(
      SendRawOp7V2AndReadAck(
          dst_addr,
          {ChunkMetadata{.dst_offset_bytes = 0, .size_bytes = 0, .count = 1}}),
      IsOkAndHolds(uint8_t{1}));
  EXPECT_THAT(dst.AllBytes(), Each(Eq(0xAB)));
  EXPECT_TRUE(dst.SpanData().empty());
}

TEST(RawBufferTransportBatchedPushBoundsTest,
     RejectsTotalBytesOverflowPastSsizeMax) {
  constexpr uint64_t kMaxTotalBytes =
      static_cast<uint64_t>(std::numeric_limits<ssize_t>::max());
  constexpr uint64_t kItemBytes = (kMaxTotalBytes / 2) + 1;

  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(
      log, Log(absl::LogSeverity::kError, _,
               PeerInvalidArg(absl::StrCat(
                   "Total batched push bytes overflow at item 1 (layer 0, "
                   "shard 0): total_bytes ",
                   kItemBytes, " + item_bytes ", kItemBytes, " exceeds limit ",
                   kMaxTotalBytes))));
  log.StartCapturingLogs();

  SyntheticLargeSpanDelegate dst(static_cast<size_t>(kItemBytes));
  RawBufferTransport dst_transport(&dst, kLocalPort);
  const std::string dst_addr = GetIpPort(dst_transport);

  const ChunkMetadata half_plus_one = {.size_bytes = kItemBytes, .count = 1};
  EXPECT_THAT(SendRawOp7V2AndReadAck(dst_addr, {half_plus_one, half_plus_one}),
              PeerEof());
  EXPECT_EQ(dst.byte(), 0xAB);

  // Positive pair: a 1-byte write into the real backing byte succeeds.
  const std::vector<uint8_t> one_byte = {0xCD};
  EXPECT_THAT(
      SendRawOp7V2AndReadAck(
          dst_addr, {ChunkMetadata{.size_bytes = 1, .count = 1}}, one_byte),
      IsOkAndHolds(uint8_t{1}));
  EXPECT_EQ(dst.byte(), 0xCD);
}

TEST(RawBufferTransportBatchedPushBoundsTest,
     StreamsLargeStridedBatchPast65536Segments) {
  constexpr uint32_t kCount = 70000;
  constexpr size_t kSliceBytes = 2;
  constexpr size_t kDstStride = 4;
  constexpr size_t kHostSpan = kCount * kDstStride;

  GuardedSpanDelegate dst(kHostSpan);
  RawBufferTransport dst_transport(&dst, kLocalPort);
  RawMockDelegate src_delegate(1);
  RawBufferTransport src_transport(&src_delegate, kLocalPort);
  const std::string dst_addr = GetIpPort(dst_transport);

  std::vector<uint8_t> payload(kCount * kSliceBytes);
  for (size_t i = 0; i < payload.size(); ++i) {
    payload[i] = static_cast<uint8_t>((i * 11 + 5) & 0xFF);
  }
  ABSL_ASSERT_OK(PushOne(src_transport, {.peer = dst_addr,
                                         .data_ptr = payload.data(),
                                         .size_bytes = kSliceBytes,
                                         .dst_stride_bytes = kDstStride,
                                         .count = kCount,
                                         .src_stride_bytes = kSliceBytes}));

  EXPECT_THAT(dst.PrefixGuard(), Each(Eq(0xAB)));
  EXPECT_THAT(dst.SuffixGuard(), Each(Eq(0xAB)));
  const absl::Span<const uint8_t> span = dst.SpanData();
  for (size_t c = 0; c < kCount; ++c) {
    ASSERT_EQ(span[c * kDstStride], payload[c * kSliceBytes])
        << "mismatch at segment " << c << " byte 0";
    ASSERT_EQ(span[c * kDstStride + 1], payload[c * kSliceBytes + 1])
        << "mismatch at segment " << c << " byte 1";
    ASSERT_EQ(span[c * kDstStride + 2], 0xAB)
        << "gap clobbered at segment " << c << " byte 2";
    ASSERT_EQ(span[c * kDstStride + 3], 0xAB)
        << "gap clobbered at segment " << c << " byte 3";
  }
}

// One TransferSession::OnDataReceived() call: unit, minor dimension indices
// and shard ids.
using DataReport = std::tuple<size_t, std::vector<int>, std::vector<int>>;

// Receive session for versioned pushes, modeled on StubTransferSession in
// weight_sync/lib/grpc_transport_test.cc. Admits pushes while accepting and
// keeps the first error passed to Finish(). Its deadline() is fixed at
// construction; all other state is behind `mu_`.
class FakePushSession final : public TransferSession {
 public:
  // What the transport did to this session.
  struct Record {
    int begin_calls = 0;  // TryBeginOp() calls, admitted or not.
    int end_calls = 0;
    int finish_calls = 0;        // Finish() calls, the test's own included.
    bool unmatched_end = false;  // An EndOp() that no TryBeginOp() admitted.
    std::vector<DataReport> reports;
  };

  explicit FakePushSession(bool accepting = true,
                           std::chrono::steady_clock::time_point deadline =
                               std::chrono::steady_clock::time_point::max())
      : accepting_(accepting), deadline_(deadline) {
    auto [promise, future] = tsl::MakePromise<>();
    done_promise_ = std::move(promise);
    done_future_ = std::move(future);
  }

  // OnDataReceived() returns `status`, as for excess data.
  void SetDataError(absl::Status status) {
    absl::MutexLock lock(mu_);
    data_error_ = std::move(status);
  }
  // OnDataReceived() fails the session itself with `status` and returns OK,
  // as when a receive fails on its own while a push is in flight.
  void SetSelfFailure(absl::Status status) {
    absl::MutexLock lock(mu_);
    self_failure_ = std::move(status);
  }
  Record record() const {
    absl::MutexLock lock(mu_);
    return record_;
  }

  absl::Status Start() override { return absl::OkStatus(); }
  void Finish(const absl::Status& status = absl::OkStatus()) override {
    tsl::Promise<> promise_to_set;
    absl::Status terminal_status;
    {
      absl::MutexLock lock(mu_);
      ++record_.finish_calls;
      FinishLocked(status, &promise_to_set, &terminal_status);
    }
    if (promise_to_set) {
      promise_to_set.Set(std::move(terminal_status));
    }
  }
  bool TryBeginOp() override {
    absl::MutexLock lock(mu_);
    ++record_.begin_calls;
    if (!accepting_ || draining_) return false;
    ++in_flight_;
    return true;
  }
  void EndOp() override {
    tsl::Promise<> promise_to_set;
    absl::Status terminal_status;
    {
      absl::MutexLock lock(mu_);
      ++record_.end_calls;
      if (in_flight_ == 0) {
        record_.unmatched_end = true;
        return;
      }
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
    return absl::NotFoundError(absl::StrCat("unit ", unit, " has no slot"));
  }
  absl::Status OnDataReceived(size_t unit, absl::Span<const int> minor,
                              absl::Span<const int> shards) override {
    tsl::Promise<> promise_to_set;
    absl::Status terminal_status;
    absl::Status result;
    {
      absl::MutexLock lock(mu_);
      record_.reports.emplace_back(
          unit, std::vector<int>(minor.begin(), minor.end()),
          std::vector<int>(shards.begin(), shards.end()));
      if (!self_failure_.ok()) {
        FinishLocked(self_failure_, &promise_to_set, &terminal_status);
      }
      result = data_error_;
    }
    if (promise_to_set) {
      promise_to_set.Set(std::move(terminal_status));
    }
    return result;
  }
  tsl::Future<> GetDataReadyFuture(size_t unit) override {
    return tsl::Future<>(absl::OkStatus());
  }
  std::optional<std::shared_ptr<const TransferPlan>> plan() const override {
    return std::nullopt;
  }
  std::chrono::steady_clock::time_point deadline() const override {
    return deadline_;
  }

 private:
  void FinishLocked(const absl::Status& status, tsl::Promise<>* promise_to_set,
                    absl::Status* terminal_status)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    status_.Update(status);
    draining_ = true;
    if (in_flight_ == 0 && done_promise_) {
      *promise_to_set = std::move(done_promise_);
      *terminal_status = status_;
    }
  }

  mutable absl::Mutex mu_;
  const bool accepting_;
  const std::chrono::steady_clock::time_point deadline_;
  Record record_ ABSL_GUARDED_BY(mu_);
  int in_flight_ ABSL_GUARDED_BY(mu_) = 0;
  bool draining_ ABSL_GUARDED_BY(mu_) = false;
  absl::Status status_ ABSL_GUARDED_BY(mu_);
  absl::Status data_error_ ABSL_GUARDED_BY(mu_);
  absl::Status self_failure_ ABSL_GUARDED_BY(mu_);
  tsl::Promise<> done_promise_ ABSL_GUARDED_BY(mu_);
  tsl::Future<> done_future_;
};

// Layers SessionDelegate serves; GetHostBuffer() of any other is OutOfRange.
constexpr size_t kSessionDelegateLayers = 2;

// RawMockDelegate whose GetSession() returns the session added for a uuid,
// else `lookup_result` (NotFound unless set).
class SessionDelegate : public RawMockDelegate {
 public:
  using RawMockDelegate::GetHostBuffer;
  using RawMockDelegate::RawMockDelegate;

  void AddSession(uint64_t uuid, std::shared_ptr<TransferSession> session) {
    absl::MutexLock lock(hooks_mu_);
    sessions_[uuid] = std::move(session);
  }
  void SetLookupResult(
      absl::StatusOr<std::shared_ptr<TransferSession>> result) {
    absl::MutexLock lock(hooks_mu_);
    lookup_result_ = std::move(result);
  }
  int get_session_calls() const {
    absl::MutexLock lock(hooks_mu_);
    return get_session_calls_;
  }
  // Runs `hook` at the start of every GetHostBuffer() call, without holding a
  // lock. A push looks up its host buffers after its session, if any, admitted
  // it and before it reads its payload.
  void SetHostBufferHook(std::function<void()> hook) {
    absl::MutexLock lock(hooks_mu_);
    host_buffer_hook_ = std::move(hook);
  }
  // Waits until GetHostBuffer() has been called `count` times. Returns false
  // on timeout.
  bool WaitForHostBufferLookups(int count, absl::Duration timeout) const {
    const auto reached = [this, count]() ABSL_SHARED_LOCKS_REQUIRED(hooks_mu_) {
      return host_buffer_lookups_ >= count;
    };
    absl::MutexLock lock(hooks_mu_);
    return hooks_mu_.AwaitWithTimeout(absl::Condition(&reached), timeout);
  }

  absl::StatusOr<absl::Span<const uint8_t>> GetHostBuffer(
      size_t buffer_id, size_t shard_idx) const override {
    std::function<void()> host_buffer_hook;
    {
      absl::MutexLock lock(hooks_mu_);
      ++host_buffer_lookups_;
      host_buffer_hook = host_buffer_hook_;
    }
    if (host_buffer_hook) host_buffer_hook();
    if (buffer_id >= kSessionDelegateLayers) {
      return absl::OutOfRangeError(
          absl::StrCat("layer ", buffer_id, " is out of range"));
    }
    return RawMockDelegate::GetHostBuffer(buffer_id, shard_idx);
  }
  absl::StatusOr<std::shared_ptr<TransferSession>> GetSession(
      uint64_t uuid) const override {
    absl::MutexLock lock(hooks_mu_);
    ++get_session_calls_;
    const auto it = sessions_.find(uuid);
    if (it != sessions_.end()) return it->second;
    return lookup_result_;
  }

 private:
  mutable absl::Mutex hooks_mu_;
  absl::flat_hash_map<uint64_t, std::shared_ptr<TransferSession>> sessions_
      ABSL_GUARDED_BY(hooks_mu_);
  absl::StatusOr<std::shared_ptr<TransferSession>> lookup_result_
      ABSL_GUARDED_BY(hooks_mu_) = absl::NotFoundError("no session");
  mutable int get_session_calls_ ABSL_GUARDED_BY(hooks_mu_) = 0;
  std::function<void()> host_buffer_hook_ ABSL_GUARDED_BY(hooks_mu_);
  mutable int host_buffer_lookups_ ABSL_GUARDED_BY(hooks_mu_) = 0;
};

// Payload of the one-item pushes below; it fills a SessionDelegate buffer.
constexpr size_t kPushBytes = 16;
// A uuid that a test gives a session, and one that it does not.
constexpr uint64_t kSessionUuid = 81;
constexpr uint64_t kOtherUuid = 82;

std::vector<uint8_t> RandomNonZeroBytes(size_t size) {
  std::vector<uint8_t> bytes(size);
  RandomNonZero(absl::MakeSpan(bytes));
  return bytes;
}

// Serializes the header of an op-5 (kOpBufferPush) request that writes
// `size_bytes` to offset 0 of layer 0, shard 0, without payload.
std::vector<char> SerializeOp5Request(uint64_t uuid, uint32_t size_bytes) {
  ChunkHeader header = {};
  header.version = 1;
  header.op = kOpBufferPush;
  header.count_or_size = size_bytes;
  header.uuid = uuid;
  const auto s_header = SerializeChunkHeader(header);
  return std::vector<char>(s_header.begin(), s_header.end());
}

// Pushes `payload` to offset 0 of layer 0, shard 0 as op 5 or as a one-item
// op-7 batch and returns the ACK. With `partial`, sends only the first half of
// the payload and then shuts down the write side, so the receiver's payload
// read fails at EOF instead of waiting for the rest.
absl::StatusOr<uint8_t> SendRawPush(uint8_t op, absl::string_view dst_addr,
                                    uint64_t uuid,
                                    absl::Span<const uint8_t> payload,
                                    bool partial = false) {
  const uint32_t size = static_cast<uint32_t>(payload.size());
  const std::vector<char> req =
      op == kOpBufferPush
          ? SerializeOp5Request(uuid, size)
          : SerializeOp7V2Request(uuid, {ChunkMetadata{.size_bytes = size}});
  ABSL_ASSIGN_OR_RETURN(const int fd, ConnectToPeer(dst_addr));
  const absl::Cleanup close_fd = [fd] { close(fd); };
  ABSL_RETURN_IF_ERROR(WriteExact(fd, req.data(), req.size()));
  ABSL_RETURN_IF_ERROR(WriteExact(
      fd, payload.data(), partial ? payload.size() / 2 : payload.size()));
  if (partial && shutdown(fd, SHUT_WR) != 0) {
    return absl::InternalError(
        absl::StrCat("shutdown: ", std::strerror(errno)));
  }
  uint8_t ack = 0;
  ABSL_RETURN_IF_ERROR(ReadExact(fd, &ack, 1, /*timeout_ms=*/5000));
  return ack;
}

TEST(RawBufferTransportSessionPushTest,
     VersionedPushReportsEachItemOnceAndSkipsLegacyProgress) {
  SessionDelegate dst(kPushBytes);
  auto session = std::make_shared<FakePushSession>();
  dst.AddSession(kSessionUuid, session);
  auto dst_transport = std::make_unique<RawBufferTransport>(&dst, kLocalPort);
  const std::string dst_addr = GetIpPort(*dst_transport);
  const std::vector<uint8_t> payload = RandomNonZeroBytes(8);

  // Items for layers {0, 0, 1}; the last one carries no bytes.
  EXPECT_THAT(
      SendRawOp7V2AndReadAck(
          dst_addr,
          {ChunkMetadata{.dst_shard_idx = 0, .size_bytes = 4},
           ChunkMetadata{
               .dst_shard_idx = 1, .dst_offset_bytes = 4, .size_bytes = 4},
           ChunkMetadata{.layer_idx = 1, .dst_shard_idx = 2}},
          payload, kSessionUuid),
      IsOkAndHolds(1));
  // The push ended before its ACK went out.
  EXPECT_EQ(session->record().end_calls, 1);
  EXPECT_THAT(session->record().reports,
              ElementsAre(FieldsAre(0, IsEmpty(), ElementsAre(0)),
                          FieldsAre(0, IsEmpty(), ElementsAre(1)),
                          FieldsAre(1, IsEmpty(), ElementsAre(2))));
  EXPECT_THAT(dst.DataSpan(0, payload.size()), ElementsAreArray(payload));

  // Legacy progress did not count the versioned items, so registering what
  // arrived fires nothing, while a legacy push to another uuid still counts.
  ABSL_ASSERT_OK(dst_transport->RegisterExpectedLayerChunks(kSessionUuid,
                                                            {{0, 2}, {1, 1}}));
  ABSL_ASSERT_OK(dst_transport->RegisterExpectedChunks(kSessionUuid, 3));
  ABSL_ASSERT_OK(
      dst_transport->RegisterExpectedLayerChunks(kOtherUuid, {{1, 1}}));
  EXPECT_THAT(SendRawOp7V2AndReadAck(dst_addr, {ChunkMetadata{.layer_idx = 1}},
                                     {}, kOtherUuid),
              IsOkAndHolds(1));
  ASSERT_TRUE(dst.WaitForLayerTriggers(1, kNotificationTimeout));

  // The destructor joins the connection workers: nothing ran after the ACKs.
  dst_transport.reset();
  EXPECT_THAT(dst.layer_triggers(), ElementsAre(1));
  EXPECT_FALSE(dst.on_data_received());
  const FakePushSession::Record record = session->record();
  EXPECT_EQ(record.begin_calls, 1);
  EXPECT_EQ(record.end_calls, 1);
  EXPECT_FALSE(record.unmatched_end);
  EXPECT_THAT(record.reports, SizeIs(3));
  ABSL_EXPECT_OK(session->GetStatus());
}

TEST(RawBufferTransportSessionPushTest, Op5PushForSessionUuidIsRefused) {
  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(
      log,
      Log(absl::LogSeverity::kError, _,
          HasSubstr(absl::StrCat("FAILED_PRECONDITION: op-5 push of uuid=",
                                 kSessionUuid, " refused: a session holds"))));
  log.StartCapturingLogs();
  SessionDelegate dst(kPushBytes);
  auto session = std::make_shared<FakePushSession>();
  dst.AddSession(kSessionUuid, session);
  auto dst_transport = std::make_unique<RawBufferTransport>(&dst, kLocalPort);
  const std::vector<uint8_t> payload = RandomNonZeroBytes(kPushBytes);

  EXPECT_THAT(SendRawPush(kOpBufferPush, GetIpPort(*dst_transport),
                          kSessionUuid, payload),
              PeerClosed());
  EXPECT_THAT(dst.DataSpan(), Each(Eq(0)));
  EXPECT_EQ(session->record().begin_calls, 0);
  // Op 7 carries the same push into the session.
  EXPECT_THAT(SendRawPush(kOpBufferPushBatched, GetIpPort(*dst_transport),
                          kSessionUuid, payload),
              IsOkAndHolds(1));
  EXPECT_THAT(dst.DataSpan(), ElementsAreArray(payload));

  dst_transport.reset();
  EXPECT_EQ(session->record().begin_calls, 1);
  EXPECT_EQ(session->record().end_calls, 1);
  EXPECT_FALSE(session->record().unmatched_end);
}

TEST(RawBufferTransportSessionPushTest, PushThatSessionRefusesGetsNoEndOp) {
  SessionDelegate dst(kPushBytes);
  auto session = std::make_shared<FakePushSession>(/*accepting=*/false);
  dst.AddSession(kSessionUuid, session);
  auto dst_transport = std::make_unique<RawBufferTransport>(&dst, kLocalPort);

  EXPECT_THAT(SendRawPush(kOpBufferPushBatched, GetIpPort(*dst_transport),
                          kSessionUuid, RandomNonZeroBytes(kPushBytes)),
              PeerClosed());

  dst_transport.reset();
  EXPECT_THAT(dst.DataSpan(), Each(Eq(0)));
  const FakePushSession::Record record = session->record();
  EXPECT_EQ(record.begin_calls, 1);
  EXPECT_EQ(record.end_calls, 0);
  EXPECT_FALSE(record.unmatched_end);
  EXPECT_THAT(record.reports, IsEmpty());
}

TEST(RawBufferTransportSessionPushTest,
     FailedPayloadReadFailsSessionWithReadError) {
  SessionDelegate dst(kPushBytes);
  auto session = std::make_shared<FakePushSession>();
  dst.AddSession(kSessionUuid, session);
  auto dst_transport = std::make_unique<RawBufferTransport>(&dst, kLocalPort);

  EXPECT_THAT(SendRawPush(kOpBufferPushBatched, GetIpPort(*dst_transport),
                          kSessionUuid, RandomNonZeroBytes(kPushBytes),
                          /*partial=*/true),
              PeerClosed());

  dst_transport.reset();
  EXPECT_THAT(session->GetStatus(), PeerEof());
  const FakePushSession::Record record = session->record();
  EXPECT_EQ(record.begin_calls, 1);
  EXPECT_EQ(record.end_calls, 1);
  EXPECT_FALSE(record.unmatched_end);
  EXPECT_THAT(record.reports, IsEmpty());
}

TEST(RawBufferTransportSessionPushTest,
     FailedItemCheckFailsSessionWithThatCheckError) {
  SessionDelegate dst(kPushBytes);
  auto out_of_bounds = std::make_shared<FakePushSession>();
  auto unknown_layer = std::make_shared<FakePushSession>();
  dst.AddSession(kSessionUuid, out_of_bounds);
  dst.AddSession(kOtherUuid, unknown_layer);
  auto dst_transport = std::make_unique<RawBufferTransport>(&dst, kLocalPort);
  const std::string dst_addr = GetIpPort(*dst_transport);
  const std::vector<uint8_t> payload = RandomNonZeroBytes(kPushBytes);

  EXPECT_THAT(SendRawOp7V2AndReadAck(dst_addr,
                                     {ChunkMetadata{.dst_offset_bytes = 1,
                                                    .size_bytes = kPushBytes}},
                                     payload, kSessionUuid),
              PeerClosed());
  EXPECT_THAT(
      SendRawOp7V2AndReadAck(dst_addr,
                             {ChunkMetadata{.layer_idx = kSessionDelegateLayers,
                                            .size_bytes = kPushBytes}},
                             payload, kOtherUuid),
      PeerClosed());

  dst_transport.reset();
  EXPECT_THAT(dst.DataSpan(), Each(Eq(0)));
  EXPECT_THAT(out_of_bounds->GetStatus(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Destination out of bounds in batched push: "
                                 "item 0 (layer 0, shard 0) offset 1")));
  EXPECT_THAT(
      unknown_layer->GetStatus(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               AllOf(HasSubstr("Destination host pointer is null in batched "
                               "push:"),
                     HasSubstr("layer 2 is out of range"))));
  for (const auto& session : {out_of_bounds, unknown_layer}) {
    EXPECT_EQ(session->record().begin_calls, 1);
    EXPECT_EQ(session->record().end_calls, 1);
    EXPECT_FALSE(session->record().unmatched_end);
  }
}

TEST(RawBufferTransportSessionPushTest, ReportErrorFailsSessionWithoutAck) {
  SessionDelegate dst(kPushBytes);
  auto session = std::make_shared<FakePushSession>();
  session->SetDataError(
      absl::FailedPreconditionError("Excess data for layer_idx=0"));
  dst.AddSession(kSessionUuid, session);
  auto dst_transport = std::make_unique<RawBufferTransport>(&dst, kLocalPort);

  EXPECT_THAT(
      SendRawOp7V2AndReadAck(GetIpPort(*dst_transport),
                             {ChunkMetadata{}, ChunkMetadata{.layer_idx = 1}},
                             /*payload=*/{}, kSessionUuid),
      PeerClosed());

  dst_transport.reset();
  EXPECT_THAT(session->GetStatus(),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       "Excess data for layer_idx=0"));
  const FakePushSession::Record record = session->record();
  // Reporting stopped at the first error.
  EXPECT_THAT(record.reports, SizeIs(1));
  EXPECT_EQ(record.begin_calls, 1);
  EXPECT_EQ(record.end_calls, 1);
  EXPECT_FALSE(record.unmatched_end);
}

TEST(RawBufferTransportSessionPushTest, SessionFailedDuringPushGetsNoAck) {
  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(log, Log(absl::LogSeverity::kError, _,
                       HasSubstr(absl::StrCat(
                           "CANCELLED: op-7 push of uuid=", kSessionUuid,
                           " ended in a failed session: receive replaced"))));
  log.StartCapturingLogs();
  SessionDelegate dst(kPushBytes);
  auto session = std::make_shared<FakePushSession>();
  session->SetSelfFailure(absl::AbortedError("receive replaced"));
  dst.AddSession(kSessionUuid, session);
  auto dst_transport = std::make_unique<RawBufferTransport>(&dst, kLocalPort);

  EXPECT_THAT(
      SendRawOp7V2AndReadAck(GetIpPort(*dst_transport), {ChunkMetadata{}},
                             /*payload=*/{}, kSessionUuid),
      PeerClosed());

  dst_transport.reset();
  EXPECT_THAT(session->GetStatus(),
              StatusIs(absl::StatusCode::kAborted, "receive replaced"));
  EXPECT_EQ(session->record().begin_calls, 1);
  EXPECT_EQ(session->record().end_calls, 1);
  EXPECT_FALSE(session->record().unmatched_end);
}

// Lookup refusals and legacy pushes, run as op 5 and as op 7.
class RawBufferTransportSessionLookupTest
    : public ::testing::TestWithParam<uint8_t> {
 protected:
  absl::StatusOr<uint8_t> Push(uint64_t uuid, bool partial = false) {
    return SendRawPush(GetParam(), dst_addr_, uuid, payload_, partial);
  }

  const std::vector<uint8_t> payload_ = RandomNonZeroBytes(kPushBytes);
  SessionDelegate dst_{kPushBytes};
  std::unique_ptr<RawBufferTransport> dst_transport_ =
      std::make_unique<RawBufferTransport>(&dst_, kLocalPort);
  const std::string dst_addr_ = GetIpPort(*dst_transport_);
};

TEST_P(RawBufferTransportSessionLookupTest, LookupErrorRefusesPush) {
  dst_.SetLookupResult(absl::FailedPreconditionError("receive not ready"));

  EXPECT_THAT(Push(kOtherUuid), PeerClosed());

  dst_transport_.reset();
  EXPECT_THAT(dst_.DataSpan(), Each(Eq(0)));
  EXPECT_EQ(dst_.get_session_calls(), 1);
}

TEST_P(RawBufferTransportSessionLookupTest,
       OkWithoutSessionRefusesWithInternal) {
  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(
      log, Log(absl::LogSeverity::kError, _,
               HasSubstr(absl::StrCat("INTERNAL: GetSession(uuid=", kOtherUuid,
                                      ") returned OK without a session"))));
  log.StartCapturingLogs();
  dst_.SetLookupResult(std::shared_ptr<TransferSession>());

  EXPECT_THAT(Push(kOtherUuid), PeerClosed());

  dst_transport_.reset();
  EXPECT_THAT(dst_.DataSpan(), Each(Eq(0)));
}

TEST_P(RawBufferTransportSessionLookupTest, UnknownUuidTakesLegacyPath) {
  ABSL_ASSERT_OK(dst_transport_->RegisterExpectedChunks(kOtherUuid, 1));

  EXPECT_THAT(Push(kOtherUuid), IsOkAndHolds(1));
  ASSERT_TRUE(dst_.WaitForDataReceived(kNotificationTimeout));

  dst_transport_.reset();
  EXPECT_EQ(dst_.get_session_calls(), 1);
  EXPECT_THAT(dst_.DataSpan(), ElementsAreArray(payload_));
}

TEST_P(RawBufferTransportSessionLookupTest, UntaggedPushSkipsSessionLookup) {
  EXPECT_THAT(Push(/*uuid=*/0), IsOkAndHolds(1));

  dst_transport_.reset();
  EXPECT_EQ(dst_.get_session_calls(), 0);
  EXPECT_THAT(dst_.DataSpan(), ElementsAreArray(payload_));
}

INSTANTIATE_TEST_SUITE_P(Ops, RawBufferTransportSessionLookupTest,
                         ::testing::Values(kOpBufferPush, kOpBufferPushBatched),
                         [](const ::testing::TestParamInfo<uint8_t>& info) {
                           return absl::StrCat("Op",
                                               static_cast<int>(info.param));
                         });

// Connects to `dst_addr` and sends, in one write, the request of a one-item
// op-5 or op-7 push of `payload_size` bytes to offset 0 of layer 0, shard 0,
// tagged `uuid`, followed by `payload_prefix`. Returns the connected socket,
// which the caller closes.
absl::StatusOr<int> SendPushPrefix(uint8_t op, absl::string_view dst_addr,
                                   uint64_t uuid, uint32_t payload_size,
                                   absl::Span<const uint8_t> payload_prefix) {
  std::vector<char> bytes =
      op == kOpBufferPush
          ? SerializeOp5Request(uuid, payload_size)
          : SerializeOp7V2Request(uuid,
                                  {ChunkMetadata{.size_bytes = payload_size}});
  bytes.insert(bytes.end(), payload_prefix.begin(), payload_prefix.end());
  ABSL_ASSIGN_OR_RETURN(const int fd, ConnectToPeer(dst_addr));
  absl::Cleanup close_fd = [fd] { close(fd); };
  ABSL_RETURN_IF_ERROR(WriteExact(fd, bytes.data(), bytes.size()));
  std::move(close_fd).Cancel();
  return fd;
}

// Reads the one-byte ACK of a push from `fd`, waiting at most `timeout`.
absl::StatusOr<uint8_t> ReadAck(int fd, absl::Duration timeout) {
  uint8_t ack = 0;
  ABSL_RETURN_IF_ERROR(ReadExact(
      fd, &ack, 1, static_cast<int>(absl::ToInt64Milliseconds(timeout))));
  return ack;
}

// Custom op that ReportReceiveTimeout() answers.
constexpr uint8_t kReportReceiveTimeoutOp = 200;

// Custom request handler that answers kReportReceiveTimeoutOp with the
// receive timeout (SO_RCVTIMEO) of the accepted socket, in microseconds.
absl::Status ReportReceiveTimeout(int client_fd, const ChunkHeader& header) {
  if (header.op != kReportReceiveTimeoutOp) {
    return absl::UnimplementedError(absl::StrCat("op ", header.op));
  }
  timeval tv = {};
  socklen_t len = sizeof(tv);
  if (getsockopt(client_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, &len) != 0) {
    return absl::InternalError(
        absl::StrCat("getsockopt SO_RCVTIMEO: ", std::strerror(errno)));
  }
  const int64_t timeout_us =
      absl::ToInt64Microseconds(absl::DurationFromTimeval(tv));
  return WriteExact(client_fd, &timeout_us, sizeof(timeout_us));
}

// Receive timeout of the receiver's end of connection `fd`, from
// ReportReceiveTimeout().
absl::StatusOr<absl::Duration> QueryReceiveTimeout(int fd) {
  ChunkHeader header = {};
  header.version = 1;
  header.op = kReportReceiveTimeoutOp;
  const auto s_header = SerializeChunkHeader(header);
  ABSL_RETURN_IF_ERROR(WriteExact(fd, s_header.data(), s_header.size()));
  int64_t timeout_us = 0;
  ABSL_RETURN_IF_ERROR(
      ReadExact(fd, &timeout_us, sizeof(timeout_us),
                static_cast<int>(absl::ToInt64Milliseconds(kAckTimeout))));
  return absl::Microseconds(timeout_us);
}

TEST(RawBufferTransportReadStallTest, RejectsNegativeAndInfiniteTimeouts) {
  RawMockDelegate dst(kPushBytes);
  RawBufferTransport dst_transport(&dst, kLocalPort);

  EXPECT_THAT(
      dst_transport.SetAcceptedReadStallTimeout(absl::Milliseconds(-1)),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("got -1ms")));
  EXPECT_THAT(
      dst_transport.SetAcceptedReadStallTimeout(-absl::InfiniteDuration()),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("got -inf")));
  EXPECT_THAT(
      dst_transport.SetAcceptedReadStallTimeout(absl::InfiniteDuration()),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("got inf")));
  ABSL_EXPECT_OK(dst_transport.SetAcceptedReadStallTimeout(kReadStallTimeout));
  ABSL_EXPECT_OK(
      dst_transport.SetAcceptedReadStallTimeout(absl::ZeroDuration()));
}

TEST(RawBufferTransportReadStallTest,
     OnlyConnectionsAcceptedAfterTheCallGetAReceiveTimeout) {
  RawMockDelegate dst(kPushBytes);
  RawBufferTransport dst_transport(&dst, kLocalPort, /*local_ips=*/{},
                                   ReportReceiveTimeout);
  const std::string dst_addr = GetIpPort(dst_transport);
  TF_ASSERT_OK_AND_ASSIGN(const int earlier_fd, ConnectToPeer(dst_addr));
  const absl::Cleanup close_earlier_fd = [earlier_fd] { close(earlier_fd); };
  // The answer also shows that the receiver accepted this connection.
  EXPECT_THAT(QueryReceiveTimeout(earlier_fd),
              IsOkAndHolds(absl::ZeroDuration()));

  ABSL_ASSERT_OK(dst_transport.SetAcceptedReadStallTimeout(kReadStallTimeout));

  TF_ASSERT_OK_AND_ASSIGN(const int later_fd, ConnectToPeer(dst_addr));
  const absl::Cleanup close_later_fd = [later_fd] { close(later_fd); };
  EXPECT_THAT(QueryReceiveTimeout(later_fd),
              IsOkAndHolds(Ge(kReadStallTimeout)));
  EXPECT_THAT(QueryReceiveTimeout(earlier_fd),
              IsOkAndHolds(absl::ZeroDuration()));
}

TEST(RawBufferTransportReadStallTest,
     StalledVersionedPushFailsItsSessionWithDeadlineExceeded) {
  SessionDelegate dst(kPushBytes);
  auto session = std::make_shared<FakePushSession>();
  dst.AddSession(kSessionUuid, session);
  auto dst_transport = std::make_unique<RawBufferTransport>(&dst, kLocalPort);
  ABSL_ASSERT_OK(dst_transport->SetAcceptedReadStallTimeout(kReadStallTimeout));
  const std::vector<uint8_t> payload = RandomNonZeroBytes(kPushBytes);
  const absl::Time start = absl::Now();

  // The sender stops after half the payload and keeps the connection open.
  TF_ASSERT_OK_AND_ASSIGN(
      const int fd,
      SendPushPrefix(kOpBufferPushBatched, GetIpPort(*dst_transport),
                     kSessionUuid, kPushBytes,
                     absl::MakeConstSpan(payload).first(kPushBytes / 2)));
  const absl::Cleanup close_fd = [fd] { close(fd); };

  EXPECT_THAT(ReadAck(fd, kAckTimeout), PeerClosed());
  EXPECT_GE(absl::Now() - start, kReadStallTimeout);
  dst_transport.reset();
  EXPECT_THAT(session->GetStatus(),
              StatusIs(absl::StatusCode::kDeadlineExceeded,
                       HasSubstr("read-stall timeout of 200ms")));
  const FakePushSession::Record record = session->record();
  EXPECT_EQ(record.begin_calls, 1);
  EXPECT_EQ(record.end_calls, 1);
  EXPECT_FALSE(record.unmatched_end);
  EXPECT_THAT(record.reports, IsEmpty());
}

TEST(RawBufferTransportReadStallTest, StalledHeaderClosesTheConnection) {
  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(log,
              Log(absl::LogSeverity::kError, _,
                  HasSubstr("ProcessPeerRequest failed: DEADLINE_EXCEEDED")));
  log.StartCapturingLogs();
  RawMockDelegate dst(kPushBytes);
  RawBufferTransport dst_transport(&dst, kLocalPort);
  ABSL_ASSERT_OK(dst_transport.SetAcceptedReadStallTimeout(kReadStallTimeout));
  const std::vector<char> request = SerializeOp5Request(/*uuid=*/0, kPushBytes);
  TF_ASSERT_OK_AND_ASSIGN(const int fd, ConnectToPeer(GetIpPort(dst_transport)));
  const absl::Cleanup close_fd = [fd] { close(fd); };

  // Half of the request header, then nothing.
  ABSL_ASSERT_OK(WriteExact(fd, request.data(), request.size() / 2));

  EXPECT_THAT(ReadAck(fd, kAckTimeout), PeerClosed());
}

TEST(RawBufferTransportReadStallTest, StalledItemListClosesTheConnection) {
  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(log,
              Log(absl::LogSeverity::kError, _,
                  HasSubstr("ProcessPeerRequest failed: DEADLINE_EXCEEDED")));
  log.StartCapturingLogs();
  RawMockDelegate dst(kPushBytes);
  RawBufferTransport dst_transport(&dst, kLocalPort);
  ABSL_ASSERT_OK(dst_transport.SetAcceptedReadStallTimeout(kReadStallTimeout));
  const std::vector<char> request = SerializeOp7V2Request(
      /*uuid=*/0, {ChunkMetadata{.size_bytes = kPushBytes / 2},
                   ChunkMetadata{.dst_offset_bytes = kPushBytes / 2,
                                 .size_bytes = kPushBytes / 2}});
  TF_ASSERT_OK_AND_ASSIGN(const int fd, ConnectToPeer(GetIpPort(dst_transport)));
  const absl::Cleanup close_fd = [fd] { close(fd); };

  // The request header and the first of its two items, then nothing.
  ABSL_ASSERT_OK(
      WriteExact(fd, request.data(), request.size() - kMetadataV2Size));

  EXPECT_THAT(ReadAck(fd, kAckTimeout), PeerClosed());
}

TEST(RawBufferTransportReadStallTest, IdleConnectionOutlivesTheTimeout) {
  RawMockDelegate dst(kPushBytes);
  RawBufferTransport dst_transport(&dst, kLocalPort);
  ABSL_ASSERT_OK(dst_transport.SetAcceptedReadStallTimeout(kReadStallTimeout));
  const std::vector<uint8_t> payload = RandomNonZeroBytes(kPushBytes);
  TF_ASSERT_OK_AND_ASSIGN(const int fd, ConnectToPeer(GetIpPort(dst_transport)));
  const absl::Cleanup close_fd = [fd] { close(fd); };

  absl::SleepFor(3 * kReadStallTimeout);
  const std::vector<char> request = SerializeOp5Request(/*uuid=*/0, kPushBytes);
  ABSL_ASSERT_OK(WriteExact(fd, request.data(), request.size()));
  ABSL_ASSERT_OK(WriteExact(fd, payload.data(), payload.size()));

  EXPECT_THAT(ReadAck(fd, kAckTimeout), IsOkAndHolds(1));
  EXPECT_THAT(dst.DataSpan(), ElementsAreArray(payload));
}

TEST(RawBufferTransportReadStallTest,
     SenderPausingLessThanTheTimeoutBetweenPartsCompletes) {
  // The pauses add up to more than the timeout, but none comes near it.
  constexpr absl::Duration kTimeout = absl::Seconds(2);
  constexpr absl::Duration kPause = absl::Milliseconds(250);
  constexpr size_t kParts = 9;
  constexpr size_t kPartBytes = 4;
  RawMockDelegate dst(kParts * kPartBytes);
  RawBufferTransport dst_transport(&dst, kLocalPort);
  ABSL_ASSERT_OK(dst_transport.SetAcceptedReadStallTimeout(kTimeout));
  const std::vector<uint8_t> payload = RandomNonZeroBytes(kParts * kPartBytes);
  TF_ASSERT_OK_AND_ASSIGN(
      const int fd,
      SendPushPrefix(kOpBufferPush, GetIpPort(dst_transport), /*uuid=*/0,
                     kParts * kPartBytes, /*payload_prefix=*/{}));
  const absl::Cleanup close_fd = [fd] { close(fd); };

  for (size_t part = 0; part < kParts; ++part) {
    absl::SleepFor(kPause);
    ABSL_ASSERT_OK(WriteExact(fd, &payload[part * kPartBytes], kPartBytes));
  }

  EXPECT_THAT(ReadAck(fd, kAckTimeout), IsOkAndHolds(1));
  EXPECT_THAT(dst.DataSpan(), ElementsAreArray(payload));
}

// Legacy pushes (no session holds their uuid), run as op 5 and as op 7.
class RawBufferTransportLegacyPushTest
    : public ::testing::TestWithParam<uint8_t> {
 protected:
  const std::vector<uint8_t> payload_ = RandomNonZeroBytes(kPushBytes);
  SessionDelegate dst_{kPushBytes};
  std::unique_ptr<RawBufferTransport> dst_transport_ =
      std::make_unique<RawBufferTransport>(&dst_, kLocalPort);
  const std::string dst_addr_ = GetIpPort(*dst_transport_);
};

TEST_P(RawBufferTransportLegacyPushTest,
       StallPastReadStallTimeoutGetsNoAckAndCountsNoProgress) {
  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(log,
              Log(absl::LogSeverity::kError, _,
                  HasSubstr("ProcessPeerRequest failed: DEADLINE_EXCEEDED")));
  log.StartCapturingLogs();
  ABSL_ASSERT_OK(
      dst_transport_->SetAcceptedReadStallTimeout(kReadStallTimeout));
  // The two complete pushes below reach this count without the stalled one.
  ABSL_ASSERT_OK(dst_transport_->RegisterExpectedChunks(kOtherUuid, 2));
  TF_ASSERT_OK_AND_ASSIGN(
      const int fd,
      SendPushPrefix(GetParam(), dst_addr_, kOtherUuid, kPushBytes,
                     absl::MakeConstSpan(payload_).first(kPushBytes / 2)));
  const absl::Cleanup close_fd = [fd] { close(fd); };

  EXPECT_THAT(ReadAck(fd, kAckTimeout), PeerClosed());
  EXPECT_THAT(SendRawPush(GetParam(), dst_addr_, kOtherUuid, payload_),
              IsOkAndHolds(1));
  EXPECT_FALSE(dst_.WaitForDataReceived(kQuiesceDelay));
  EXPECT_THAT(SendRawPush(GetParam(), dst_addr_, kOtherUuid, payload_),
              IsOkAndHolds(1));
  EXPECT_TRUE(dst_.WaitForDataReceived(kNotificationTimeout));
  dst_transport_.reset();
}

INSTANTIATE_TEST_SUITE_P(Ops, RawBufferTransportLegacyPushTest,
                         ::testing::Values(kOpBufferPush, kOpBufferPushBatched),
                         [](const ::testing::TestParamInfo<uint8_t>& info) {
                           return absl::StrCat("Op",
                                               static_cast<int>(info.param));
                         });

// Send session that a test drives: its deadline is fixed at construction, and
// Finish() makes it draining, keeping the first error it is given. Counts
// Finish() calls, so that a test can tell the transport made none.
class FakeSendSession final : public TransferSession {
 public:
  explicit FakeSendSession(std::chrono::steady_clock::time_point deadline =
                               std::chrono::steady_clock::time_point::max())
      : deadline_(deadline) {
    auto [promise, future] = tsl::MakePromise<>();
    done_promise_ = std::move(promise);
    done_future_ = std::move(future);
  }

  int finish_calls() const {
    absl::MutexLock lock(mu_);
    return finish_calls_;
  }

  absl::Status Start() override { return absl::OkStatus(); }
  void Finish(const absl::Status& status) override {
    tsl::Promise<> promise_to_set;
    absl::Status terminal_status;
    {
      absl::MutexLock lock(mu_);
      ++finish_calls_;
      status_.Update(status);
      if (!draining_) {
        draining_ = true;
        promise_to_set = std::move(done_promise_);
        terminal_status = status_;
      }
    }
    if (promise_to_set) {
      promise_to_set.Set(std::move(terminal_status));
    }
  }
  // Send sessions admit no incoming pushes.
  bool TryBeginOp() override { return false; }
  void EndOp() override {}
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
    return absl::NotFoundError(absl::StrCat("unit ", unit, " has no slot"));
  }
  absl::Status OnDataReceived(size_t unit, absl::Span<const int> minor,
                              absl::Span<const int> shards) override {
    return absl::FailedPreconditionError("send sessions receive no data");
  }
  tsl::Future<> GetDataReadyFuture(size_t unit) override {
    return tsl::Future<>(absl::OkStatus());
  }
  std::optional<std::shared_ptr<const TransferPlan>> plan() const override {
    return std::nullopt;
  }
  std::chrono::steady_clock::time_point deadline() const override {
    return deadline_;
  }

 private:
  const std::chrono::steady_clock::time_point deadline_;
  mutable absl::Mutex mu_;
  int finish_calls_ ABSL_GUARDED_BY(mu_) = 0;
  bool draining_ ABSL_GUARDED_BY(mu_) = false;
  absl::Status status_ ABSL_GUARDED_BY(mu_);
  tsl::Promise<> done_promise_ ABSL_GUARDED_BY(mu_);
  tsl::Future<> done_future_;
};

// The steady-clock time `timeout` from now, as a session deadline().
std::chrono::steady_clock::time_point DeadlineIn(absl::Duration timeout) {
  return std::chrono::steady_clock::now() + absl::ToChronoNanoseconds(timeout);
}

// Send-session deadline of pushes whose receiver holds them: long enough for
// a push to reach its receiver, short enough to keep the tests fast.
constexpr absl::Duration kSendDeadline = absl::Milliseconds(300);

// Generous bound on how long a push takes to stop once its send or receive
// session is draining: one poll tick plus scheduling, even under sanitizers,
// and far below how long held receivers (kNotificationTimeout) and hand-rolled
// senders (kAckTimeout) wait at most.
constexpr absl::Duration kPromptStop = absl::Seconds(5);

// Makes `receiver` hold every push before reading its payload, so that it
// sends no ACK, until `release` is notified (at most kNotificationTimeout).
void HoldPushesUntil(SessionDelegate& receiver,
                     const absl::Notification& release) {
  receiver.SetHostBufferHook([&release] {
    release.WaitForNotificationWithTimeout(kNotificationTimeout);
  });
}

// Notifies `notification` unless that already happened.
void NotifyOnce(absl::Notification& notification) {
  if (!notification.HasBeenNotified()) notification.Notify();
}

// Pushes bounded by a send session (RawBufferTransport::PushBuffers()).
class RawBufferTransportSendSessionTest : public RawBufferTransportTest {};

TEST_P(RawBufferTransportSendSessionTest,
       PushWithoutSessionWaitsForAHeldReceiver) {
  absl::Notification release_receiver;
  SessionDelegate dst(kPushBytes);
  HoldPushesUntil(dst, release_receiver);
  RawMockDelegate src(kPushBytes);
  RandomNonZero(src.DataSpan());
  RawBufferTransport src_transport(&src, kLocalPort);
  RawBufferTransport dst_transport(&dst, kLocalPort);
  // Releases held pushes before the receiver's transport joins its workers.
  const absl::Cleanup release = [&release_receiver] {
    NotifyOnce(release_receiver);
  };
  BindControlChannels(&src_transport, &src, &dst_transport, &dst);
  const std::string dst_addr = GetIpPort(dst_transport);
  const std::vector<BufferPushTask> tasks = {
      {.peer = dst_addr, .data_ptr = src.data(), .size_bytes = kPushBytes}};
  absl::Notification push_returned;
  absl::Status push_status;
  std::thread sender([&] {
    push_status =
        src_transport.PushBuffers(tasks, /*parallelism=*/1, kOtherUuid);
    push_returned.Notify();
  });

  // Held for longer than the send-session deadline below, the push waits on.
  EXPECT_TRUE(dst.WaitForHostBufferLookups(1, kNotificationTimeout));
  EXPECT_FALSE(push_returned.WaitForNotificationWithTimeout(2 * kSendDeadline));
  NotifyOnce(release_receiver);
  sender.join();

  ABSL_EXPECT_OK(push_status);
  EXPECT_THAT(dst.DataSpan(), Pointwise(Eq(), src.DataSpan()));
  EXPECT_EQ(src_transport.IdleConnectionCount(dst_addr), 1);
}

TEST_P(RawBufferTransportSendSessionTest,
       PushStopsAtItsSessionDeadlineWithoutPoolingItsConnection) {
  absl::Notification release_receiver;
  // The stopped push targets the first kPushBytes, the follow-up push below
  // the second.
  SessionDelegate dst(2 * kPushBytes);
  HoldPushesUntil(dst, release_receiver);
  RawMockDelegate src(kPushBytes);
  RandomNonZero(src.DataSpan());
  RawBufferTransport src_transport(&src, kLocalPort);
  RawBufferTransport dst_transport(&dst, kLocalPort);
  const absl::Cleanup release = [&release_receiver] {
    NotifyOnce(release_receiver);
  };
  BindControlChannels(&src_transport, &src, &dst_transport, &dst);
  const std::string dst_addr = GetIpPort(dst_transport);
  const std::vector<BufferPushTask> tasks = {
      {.peer = dst_addr, .data_ptr = src.data(), .size_bytes = kPushBytes}};
  const std::chrono::steady_clock::time_point start =
      std::chrono::steady_clock::now();
  FakeSendSession session(start + absl::ToChronoNanoseconds(kSendDeadline));

  EXPECT_THAT(
      src_transport.PushBuffers(tasks, /*parallelism=*/1, kOtherUuid, &session),
      StatusIs(absl::StatusCode::kDeadlineExceeded,
               HasSubstr(absl::StrCat("op-7 push of uuid=", kOtherUuid, " to ",
                                      dst_addr, " stopped "))));
  const absl::Duration elapsed =
      absl::FromChrono(std::chrono::steady_clock::now() - start);
  EXPECT_GE(elapsed, kSendDeadline);
  EXPECT_LT(elapsed, kNotificationTimeout);
  EXPECT_EQ(src_transport.IdleConnectionCount(dst_addr), 0);
  EXPECT_EQ(session.finish_calls(), 0);

  // Once the receiver ACKs again, a push pools its connection. The released
  // stopped push may still write its queued payload to the first region, so
  // this push writes the second.
  NotifyOnce(release_receiver);
  const std::vector<BufferPushTask> follow_up_tasks = {
      {.peer = dst_addr,
       .dst_offset_bytes = kPushBytes,
       .data_ptr = src.data(),
       .size_bytes = kPushBytes}};
  ABSL_EXPECT_OK(src_transport.PushBuffers(follow_up_tasks, /*parallelism=*/1,
                                           kOtherUuid));
  EXPECT_THAT(dst.DataSpan(kPushBytes, kPushBytes),
              Pointwise(Eq(), src.DataSpan()));
  EXPECT_EQ(src_transport.IdleConnectionCount(dst_addr), 1);
}

TEST_P(RawBufferTransportSendSessionTest,
       DrainingSessionStopsPushPromptlyWithoutPoolingItsConnections) {
  absl::Notification release_receiver;
  // The stopped pushes target the first 2 * kPushBytes, the follow-up pushes
  // below the next.
  SessionDelegate dst(4 * kPushBytes);
  HoldPushesUntil(dst, release_receiver);
  RawMockDelegate src(2 * kPushBytes);
  RandomNonZero(src.DataSpan());
  RawBufferTransport src_transport(&src, kLocalPort);
  RawBufferTransport dst_transport(&dst, kLocalPort);
  const absl::Cleanup release = [&release_receiver] {
    NotifyOnce(release_receiver);
  };
  BindControlChannels(&src_transport, &src, &dst_transport, &dst);
  const std::string dst_addr = GetIpPort(dst_transport);
  // Two one-item batches, sent in parallel on two connections.
  const std::vector<BufferPushTask> tasks = {
      {.peer = dst_addr, .data_ptr = src.data(), .size_bytes = kPushBytes},
      {.peer = dst_addr,
       .dst_offset_bytes = kPushBytes,
       .data_ptr = src.data() + kPushBytes,
       .size_bytes = kPushBytes}};
  FakeSendSession session;
  absl::Status push_status;
  std::chrono::steady_clock::time_point push_end;
  std::thread sender([&] {
    push_status = src_transport.PushBuffers(tasks, /*parallelism=*/2,
                                            kOtherUuid, &session);
    push_end = std::chrono::steady_clock::now();
  });
  // Both batches are in flight: the receiver holds them.
  EXPECT_TRUE(dst.WaitForHostBufferLookups(2, kNotificationTimeout));

  const std::chrono::steady_clock::time_point stop =
      std::chrono::steady_clock::now();
  session.Finish(absl::AbortedError("superseded by a newer push"));
  sender.join();

  EXPECT_THAT(push_status, StatusIs(absl::StatusCode::kCancelled,
                                    HasSubstr("superseded by a newer push")));
  EXPECT_LT(absl::FromChrono(push_end - stop), kPromptStop);
  EXPECT_EQ(src_transport.IdleConnectionCount(dst_addr), 0);
  // The push left the session's own outcome alone.
  EXPECT_EQ(session.finish_calls(), 1);
  EXPECT_THAT(session.GetStatus(), StatusIs(absl::StatusCode::kAborted,
                                            "superseded by a newer push"));

  // Once the receiver ACKs again, pushes pool their connections. The released
  // stopped pushes may still write their queued payloads to the first two
  // regions, so these pushes write the next two.
  NotifyOnce(release_receiver);
  const std::vector<BufferPushTask> follow_up_tasks = {
      {.peer = dst_addr,
       .dst_offset_bytes = 2 * kPushBytes,
       .data_ptr = src.data(),
       .size_bytes = kPushBytes},
      {.peer = dst_addr,
       .dst_offset_bytes = 3 * kPushBytes,
       .data_ptr = src.data() + kPushBytes,
       .size_bytes = kPushBytes}};
  ABSL_EXPECT_OK(src_transport.PushBuffers(follow_up_tasks, /*parallelism=*/2,
                                           kOtherUuid));
  EXPECT_THAT(dst.DataSpan(2 * kPushBytes, 2 * kPushBytes),
              Pointwise(Eq(), src.DataSpan()));
  EXPECT_GE(src_transport.IdleConnectionCount(dst_addr), 1);
}

TEST_P(RawBufferTransportSendSessionTest,
       PushWithinItsSessionDeadlinePoolsItsConnection) {
  // Items taken from every other block of the source, so that a batch has
  // several iovecs, and together larger than typical socket buffers, so that
  // its sends fill them and resume mid-item.
  constexpr size_t kItemBytes = size_t{1} << 20;
  constexpr size_t kItems = 8;
  constexpr size_t kBatchBytes = kItems * kItemBytes;
  RawMockDelegate src(2 * kBatchBytes);
  // The plain sender's push lands in the first half, the coalescing sender's
  // in the second.
  RawMockDelegate dst(2 * kBatchBytes);
  RandomNonZero(src.DataSpan());
  RawBufferTransport plain_sender(&src, kLocalPort);
  RawBufferTransport coalescing_sender(&src, kLocalPort, /*local_ips=*/{},
                                       /*custom_request_handler=*/nullptr,
                                       /*coalesce_window_bytes=*/kBatchBytes);
  RawBufferTransport dst_transport(&dst, kLocalPort);
  const std::string dst_addr = GetIpPort(dst_transport);
  src.SetPeerChannel(dst_addr, StartControlServer(&dst_transport));
  const auto items_to = [&](size_t dst_base) {
    std::vector<BufferPushTask> tasks;
    for (size_t i = 0; i < kItems; ++i) {
      tasks.push_back({.peer = dst_addr,
                       .dst_offset_bytes = dst_base + i * kItemBytes,
                       .data_ptr = src.data() + 2 * i * kItemBytes,
                       .size_bytes = kItemBytes});
    }
    return tasks;
  };
  FakeSendSession session(DeadlineIn(kNotificationTimeout));

  ABSL_EXPECT_OK(plain_sender.PushBuffers(items_to(/*dst_base=*/0),
                                          /*parallelism=*/1, kOtherUuid,
                                          &session));
  ABSL_EXPECT_OK(coalescing_sender.PushBuffers(items_to(kBatchBytes),
                                               /*parallelism=*/1, kOtherUuid,
                                               &session));

  for (size_t i = 0; i < kItems; ++i) {
    const absl::Span<const uint8_t> item =
        src.DataSpan(2 * i * kItemBytes, kItemBytes);
    EXPECT_EQ(dst.DataSpan(i * kItemBytes, kItemBytes), item)
        << "plain item " << i;
    EXPECT_EQ(dst.DataSpan(kBatchBytes + i * kItemBytes, kItemBytes), item)
        << "coalesced item " << i;
  }
  EXPECT_EQ(plain_sender.IdleConnectionCount(dst_addr), 1);
  EXPECT_EQ(coalescing_sender.IdleConnectionCount(dst_addr), 1);
  EXPECT_EQ(session.finish_calls(), 0);
}

TEST_P(RawBufferTransportSendSessionTest,
       ReceiverClosingBeforeTheDeadlineKeepsItsError) {
  GetFaultInjector().Reset();
  const absl::Cleanup reset_faults = [] { GetFaultInjector().Reset(); };
  // The sender pauses between its request and its payload for longer than the
  // receiver's read-stall timeout, which closes the connection.
  ABSL_ASSERT_OK(InstallSendJitter(5 * kReadStallTimeout));
  RawMockDelegate src(kPushBytes);
  RawMockDelegate dst(kPushBytes);
  RandomNonZero(src.DataSpan());
  RawBufferTransport src_transport(&src, kLocalPort);
  RawBufferTransport dst_transport(&dst, kLocalPort);
  ABSL_ASSERT_OK(dst_transport.SetAcceptedReadStallTimeout(kReadStallTimeout));
  BindControlChannels(&src_transport, &src, &dst_transport, &dst);
  const std::string dst_addr = GetIpPort(dst_transport);
  const std::vector<BufferPushTask> tasks = {
      {.peer = dst_addr, .data_ptr = src.data(), .size_bytes = kPushBytes}};
  FakeSendSession session(DeadlineIn(kNotificationTimeout));

  EXPECT_THAT(
      src_transport.PushBuffers(tasks, /*parallelism=*/1, kOtherUuid, &session),
      PeerClosed());
  EXPECT_EQ(src_transport.IdleConnectionCount(dst_addr), 0);
  EXPECT_THAT(dst.DataSpan(), Each(Eq(0)));
  EXPECT_EQ(session.finish_calls(), 0);
}

INSTANTIATE_TEST_SUITE_P(PspAndPlainTcp, RawBufferTransportSendSessionTest,
                         ::testing::Bool(),
                         [](const ::testing::TestParamInfo<bool>& info) {
                           return info.param ? "PSP" : "PlainTcp";
                         });

TEST(RawBufferTransportStoppedSendSessionTest, DrainingSessionSendsNothing) {
  PeerIpRecordingServer server(/*pull_payload=*/{});
  RawMockDelegate client_delegate(kPushBytes);
  RawBufferTransport client(&client_delegate, kLocalPort);
  const std::vector<uint8_t> stopped_payload = {1, 2, 3, 4};
  const std::vector<uint8_t> live_payload = {5, 6, 7, 8};
  FakeSendSession stopped_session;
  stopped_session.Finish(absl::CancelledError("listener shutting down"));
  FakeSendSession live_session;

  EXPECT_THAT(
      client.PushBuffers(MakeSinglePushTask(server.address(), stopped_payload),
                         /*parallelism=*/1, kOtherUuid, &stopped_session),
      StatusIs(absl::StatusCode::kCancelled,
               AllOf(HasSubstr("is draining"),
                     HasSubstr("listener shutting down"))));
  ABSL_EXPECT_OK(
      client.PushBuffers(MakeSinglePushTask(server.address(), live_payload),
                         /*parallelism=*/1, kOtherUuid, &live_session));

  // The server accepted only the live push's connection, and only its bytes.
  EXPECT_THAT(server.peer_ips(), SizeIs(1));
  EXPECT_THAT(server.received(), ElementsAreArray(live_payload));
}

TEST(RawBufferTransportStoppedSendSessionTest,
     SessionPastItsDeadlineSendsNothing) {
  PeerIpRecordingServer server(/*pull_payload=*/{});
  RawMockDelegate client_delegate(kPushBytes);
  RawBufferTransport client(&client_delegate, kLocalPort);
  const std::vector<uint8_t> expired_payload = {1, 2, 3, 4};
  const std::vector<uint8_t> live_payload = {5, 6, 7, 8};
  FakeSendSession expired_session(DeadlineIn(-absl::Seconds(1)));
  FakeSendSession live_session(DeadlineIn(kNotificationTimeout));

  EXPECT_THAT(
      client.PushBuffers(MakeSinglePushTask(server.address(), expired_payload),
                         /*parallelism=*/1, kOtherUuid, &expired_session),
      StatusIs(absl::StatusCode::kDeadlineExceeded,
               HasSubstr("past its session's deadline")));
  ABSL_EXPECT_OK(
      client.PushBuffers(MakeSinglePushTask(server.address(), live_payload),
                         /*parallelism=*/1, kOtherUuid, &live_session));

  // The server accepted only the live push's connection, and only its bytes.
  EXPECT_THAT(server.peer_ips(), SizeIs(1));
  EXPECT_THAT(server.received(), ElementsAreArray(live_payload));
  EXPECT_EQ(expired_session.finish_calls(), 0);
}

// RawMockDelegate that, whenever a transport requiring PSP-TCP asks it for a
// peer's control channel while borrowing a connection, finishes `session`
// first and then returns no channel, so that the connect fails.
class FinishSessionWhileConnectingDelegate : public RawMockDelegate {
 public:
  explicit FinishSessionWhileConnectingDelegate(FakeSendSession& session)
      : RawMockDelegate(kPushBytes), session_(session) {}

  std::shared_ptr<grpc::Channel> GetPeregrineChannel(
      absl::string_view peer) override {
    session_.Finish(absl::AbortedError("superseded while connecting"));
    return nullptr;
  }

 private:
  FakeSendSession& session_;
};

TEST(RawBufferTransportStoppedSendSessionTest,
     SessionStoppedWhileConnectingDecidesTheError) {
  // A transport that requires PSP-TCP asks its delegate for the peer's control
  // channel whenever it borrows a connection.
  absl::FlagSaver flag_saver;
  absl::SetFlag(&FLAGS_peregrine_enable_psp_tcp, true);
  FakeSendSession session;
  FinishSessionWhileConnectingDelegate client_delegate(session);
  RawBufferTransport client(&client_delegate, kLocalPort);
  const std::vector<uint8_t> payload = {1, 2, 3, 4};
  const std::vector<BufferPushTask> tasks =
      MakeSinglePushTask("127.0.0.1:1", payload);

  EXPECT_THAT(
      client.PushBuffers(tasks, /*parallelism=*/1, kOtherUuid, &session),
      StatusIs(absl::StatusCode::kCancelled,
               AllOf(HasSubstr("superseded while connecting"),
                     HasSubstr("gRPC channel is required"))));
  // Without the session, the same push fails with the connect's own error.
  EXPECT_THAT(client.PushBuffers(tasks, /*parallelism=*/1, kOtherUuid),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("gRPC channel is required")));
}

// SO_RCVBUF and SO_SNDBUF that the tests below give the two ends of a
// connection; the kernel doubles them, so a few times this many bytes fill
// the connection.
constexpr int kSmallSocketBufferBytes = 4096;

// The items of the pushes below: more than 1 MiB together, of a size that
// partial sends seldom end on.
constexpr size_t kBlockedPushItems = 8;
constexpr size_t kBlockedPushItemBytes = 131101;
// The header and item list that precede such a push's payload.
constexpr size_t kBlockedPushRequestBytes =
    kChunkHeaderSize + kBlockedPushItems * kMetadataV1Size;

// How a slow receiver reads: kSlowReadBytes at a time, pausing kSlowReadPause
// after each read.
constexpr size_t kSlowReadBytes = 4096;
constexpr absl::Duration kSlowReadPause = absl::Milliseconds(1);

// Loopback receiver of op-7 pushes whose connections have a small receive
// buffer: SO_RCVBUF is set on its listening socket before listen(), so every
// accepted socket starts with it. It accepts every connection. Without
// `read_pause` it never reads from them; with one, it reads each push
// kSlowReadBytes at a time, pausing `read_pause` after each read, records the
// push's payload and ACKs it.
class SmallBufferReceiver {
 public:
  explicit SmallBufferReceiver(std::optional<absl::Duration> read_pause)
      : read_pause_(read_pause) {
    listen_fd_ = socket(AF_INET, SOCK_STREAM, 0);
    CHECK_GE(listen_fd_, 0);
    const int rcvbuf = kSmallSocketBufferBytes;
    CHECK_EQ(
        setsockopt(listen_fd_, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof(rcvbuf)),
        0);
    struct sockaddr_in sa = {};
    sa.sin_family = AF_INET;
    CHECK_EQ(inet_pton(AF_INET, "127.0.0.1", &sa.sin_addr), 1);
    CHECK_EQ(
        bind(listen_fd_, reinterpret_cast<struct sockaddr*>(&sa), sizeof(sa)),
        0);
    CHECK_EQ(listen(listen_fd_, 16), 0);
    socklen_t len = sizeof(sa);
    CHECK_EQ(
        getsockname(listen_fd_, reinterpret_cast<struct sockaddr*>(&sa), &len),
        0);
    port_ = ntohs(sa.sin_port);
    accept_thread_ = std::thread(&SmallBufferReceiver::AcceptLoop, this);
  }

  ~SmallBufferReceiver() {
    shutdown(listen_fd_, SHUT_RDWR);
    accept_thread_.join();
    std::vector<std::thread> readers;
    {
      absl::MutexLock lock(mu_);
      readers = std::move(readers_);
      for (const int fd : fds_) shutdown(fd, SHUT_RDWR);
    }
    for (std::thread& reader : readers) reader.join();
    absl::MutexLock lock(mu_);
    for (const int fd : fds_) close(fd);
    close(listen_fd_);
  }

  std::string address() const { return absl::StrCat("127.0.0.1:", port_); }

  // Waits until more than `bytes` have arrived on the accepted connections
  // and wait unread. Returns false on timeout.
  bool WaitForUnreadBytesAbove(size_t bytes, absl::Duration timeout) const {
    const absl::Time deadline = absl::Now() + timeout;
    while (UnreadBytes() <= bytes) {
      if (absl::Now() >= deadline) return false;
      absl::SleepFor(absl::Milliseconds(1));
    }
    return true;
  }

  // The payloads of the pushes it read and ACKed, in arrival order.
  std::vector<uint8_t> received() const {
    absl::MutexLock lock(mu_);
    return received_;
  }

 private:
  size_t UnreadBytes() const {
    absl::MutexLock lock(mu_);
    size_t unread = 0;
    for (const int fd : fds_) {
      int queued = 0;
      CHECK_EQ(ioctl(fd, FIONREAD, &queued), 0);
      unread += static_cast<size_t>(queued);
    }
    return unread;
  }

  void AcceptLoop() {
    while (true) {
      const int fd = accept(listen_fd_, nullptr, nullptr);
      if (fd < 0) return;
      absl::MutexLock lock(mu_);
      fds_.push_back(fd);
      if (read_pause_.has_value()) {
        readers_.emplace_back([this, fd] {
          while (ServeOnePush(fd).ok()) {
          }
        });
      }
    }
  }

  // Reads exactly `len` bytes into `buf`, kSlowReadBytes at a time, pausing
  // `read_pause_` after each read.
  absl::Status ReadSlowly(int fd, void* buf, size_t len) {
    uint8_t* const bytes = static_cast<uint8_t*>(buf);
    for (size_t done = 0; done < len;) {
      const size_t piece = std::min(kSlowReadBytes, len - done);
      ABSL_RETURN_IF_ERROR(ReadExact(fd, bytes + done, piece));
      done += piece;
      absl::SleepFor(*read_pause_);
    }
    return absl::OkStatus();
  }

  // Reads one op-7 push slowly, records its payload and ACKs it.
  absl::Status ServeOnePush(int fd) {
    char header_buf[kChunkHeaderSize];
    ABSL_RETURN_IF_ERROR(ReadSlowly(fd, header_buf, sizeof(header_buf)));
    ABSL_ASSIGN_OR_RETURN(const ChunkHeader header,
                          DeserializeChunkHeader(header_buf));
    if (header.op != kOpBufferPushBatched) {
      return absl::UnimplementedError(
          absl::StrCat("unexpected op ", header.op));
    }
    std::vector<char> metadata(header.count_or_size * header.metadata_size);
    ABSL_RETURN_IF_ERROR(ReadSlowly(fd, metadata.data(), metadata.size()));
    size_t payload_bytes = 0;
    for (uint32_t i = 0; i < header.count_or_size; ++i) {
      ABSL_ASSIGN_OR_RETURN(
          const ChunkMetadata meta,
          DeserializeChunkMetadata(
              absl::MakeConstSpan(metadata.data() + i * header.metadata_size,
                                  header.metadata_size),
              header.version));
      payload_bytes += static_cast<size_t>(meta.size_bytes) * meta.count;
    }
    std::vector<uint8_t> payload(payload_bytes);
    ABSL_RETURN_IF_ERROR(ReadSlowly(fd, payload.data(), payload.size()));
    {
      absl::MutexLock lock(mu_);
      received_.insert(received_.end(), payload.begin(), payload.end());
    }
    const uint8_t ack = 1;
    return WriteExact(fd, &ack, 1);
  }

  const std::optional<absl::Duration> read_pause_;
  int listen_fd_ = -1;
  int port_ = 0;
  std::thread accept_thread_;
  mutable absl::Mutex mu_;
  std::vector<int> fds_ ABSL_GUARDED_BY(mu_);
  std::vector<std::thread> readers_ ABSL_GUARDED_BY(mu_);
  std::vector<uint8_t> received_ ABSL_GUARDED_BY(mu_);
};

// Pools in `sender` a connection to `peer` with a small send buffer
// (kSmallSocketBufferBytes), which `sender`'s next push to `peer` borrows.
absl::Status PoolSmallSendBufferConnection(RawBufferTransport& sender,
                                           absl::string_view peer) {
  ABSL_ASSIGN_OR_RETURN(const int fd, sender.BorrowConnection(peer));
  const int sndbuf = kSmallSocketBufferBytes;
  if (setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &sndbuf, sizeof(sndbuf)) != 0) {
    const int last_errno = errno;
    sender.ReturnConnection(/*ok_to_pool=*/false, fd, peer);
    return absl::ErrnoToStatus(last_errno, "setsockopt SO_SNDBUF");
  }
  sender.ReturnConnection(/*ok_to_pool=*/true, fd, peer);
  return absl::OkStatus();
}

// A push of kBlockedPushItems items of kBlockedPushItemBytes each to `peer`,
// taken from every other block of `src`, so that its batch sends that many
// iovecs.
std::vector<BufferPushTask> BlockedPushTasks(RawMockDelegate& src,
                                             absl::string_view peer) {
  std::vector<BufferPushTask> tasks;
  for (size_t i = 0; i < kBlockedPushItems; ++i) {
    tasks.push_back({.peer = std::string(peer),
                     .dst_offset_bytes = i * kBlockedPushItemBytes,
                     .data_ptr = src.data() + 2 * i * kBlockedPushItemBytes,
                     .size_bytes = kBlockedPushItemBytes});
  }
  return tasks;
}

TEST(RawBufferTransportBlockedSendTest,
     SendWaitingForRoomStopsAtTheSessionDeadlineWithoutPoolingItsConnection) {
  SmallBufferReceiver receiver(/*read_pause=*/std::nullopt);
  RawMockDelegate src(2 * kBlockedPushItems * kBlockedPushItemBytes);
  RandomNonZero(src.DataSpan());
  RawBufferTransport src_transport(&src, kLocalPort);
  ABSL_ASSERT_OK(
      PoolSmallSendBufferConnection(src_transport, receiver.address()));
  ASSERT_EQ(src_transport.IdleConnectionCount(receiver.address()), 1);
  const std::chrono::steady_clock::time_point start =
      std::chrono::steady_clock::now();
  FakeSendSession session(start + absl::ToChronoNanoseconds(kSendDeadline));

  EXPECT_THAT(
      src_transport.PushBuffers(BlockedPushTasks(src, receiver.address()),
                                /*parallelism=*/1, kOtherUuid, &session),
      StatusIs(absl::StatusCode::kDeadlineExceeded,
               HasSubstr("past its session's deadline")));
  const absl::Duration elapsed =
      absl::FromChrono(std::chrono::steady_clock::now() - start);
  EXPECT_GE(elapsed, kSendDeadline);
  EXPECT_LT(elapsed, kNotificationTimeout);
  // Some of the payload arrived and the rest could not: the push was waiting
  // for room in its socket when the deadline passed.
  EXPECT_TRUE(receiver.WaitForUnreadBytesAbove(kBlockedPushRequestBytes,
                                               kNotificationTimeout));
  EXPECT_EQ(src_transport.IdleConnectionCount(receiver.address()), 0);
  EXPECT_EQ(session.finish_calls(), 0);
}

TEST(RawBufferTransportBlockedSendTest,
     SendWaitingForRoomStopsPromptlyOnceTheSessionDrains) {
  SmallBufferReceiver receiver(/*read_pause=*/std::nullopt);
  RawMockDelegate src(2 * kBlockedPushItems * kBlockedPushItemBytes);
  RandomNonZero(src.DataSpan());
  RawBufferTransport src_transport(&src, kLocalPort);
  ABSL_ASSERT_OK(
      PoolSmallSendBufferConnection(src_transport, receiver.address()));
  ASSERT_EQ(src_transport.IdleConnectionCount(receiver.address()), 1);
  const std::vector<BufferPushTask> tasks =
      BlockedPushTasks(src, receiver.address());
  // The deadline ends the push only if it misses that its session drains.
  FakeSendSession session(DeadlineIn(kNotificationTimeout));
  absl::Status push_status;
  std::chrono::steady_clock::time_point push_end;
  std::thread sender([&] {
    push_status = src_transport.PushBuffers(tasks, /*parallelism=*/1,
                                            kOtherUuid, &session);
    push_end = std::chrono::steady_clock::now();
  });
  // Some of the payload arrived and the rest cannot: the push waits for room
  // in its socket.
  EXPECT_TRUE(receiver.WaitForUnreadBytesAbove(kBlockedPushRequestBytes,
                                               kNotificationTimeout));

  const std::chrono::steady_clock::time_point stop =
      std::chrono::steady_clock::now();
  session.Finish(absl::AbortedError("superseded by a newer push"));
  sender.join();

  EXPECT_THAT(push_status, StatusIs(absl::StatusCode::kCancelled,
                                    HasSubstr("superseded by a newer push")));
  EXPECT_LT(absl::FromChrono(push_end - stop), kPromptStop);
  EXPECT_EQ(src_transport.IdleConnectionCount(receiver.address()), 0);
}

TEST(RawBufferTransportBlockedSendTest,
     SendResumesMidIovecWhenASlowReceiverMakesRoom) {
  SmallBufferReceiver receiver(kSlowReadPause);
  RawMockDelegate src(2 * kBlockedPushItems * kBlockedPushItemBytes);
  RandomNonZero(src.DataSpan());
  RawBufferTransport src_transport(&src, kLocalPort);
  ABSL_ASSERT_OK(
      PoolSmallSendBufferConnection(src_transport, receiver.address()));
  const std::vector<BufferPushTask> tasks =
      BlockedPushTasks(src, receiver.address());
  std::vector<uint8_t> expected_payload;
  for (const BufferPushTask& task : tasks) {
    expected_payload.insert(expected_payload.end(), task.data_ptr,
                            task.data_ptr + task.size_bytes);
  }
  FakeSendSession session(DeadlineIn(kNotificationTimeout));

  ABSL_EXPECT_OK(src_transport.PushBuffers(tasks, /*parallelism=*/1, kOtherUuid,
                                           &session));

  EXPECT_EQ(receiver.received(), expected_payload);
  EXPECT_EQ(src_transport.IdleConnectionCount(receiver.address()), 1);
  EXPECT_EQ(session.finish_calls(), 0);
}

// Borrows a connection to `dst_addr` from `sender`'s pool, a PSP connection
// when the sender requires PSP, and sends `request` and then `payload_prefix`
// on it in one write. Returns the connected socket, which the caller closes;
// it never returns to the pool.
absl::StatusOr<int> SendOnBorrowedConnection(
    RawBufferTransport& sender, absl::string_view dst_addr,
    absl::Span<const char> request, absl::Span<const uint8_t> payload_prefix) {
  std::vector<char> bytes(request.begin(), request.end());
  bytes.insert(bytes.end(), payload_prefix.begin(), payload_prefix.end());
  ABSL_ASSIGN_OR_RETURN(const int fd, sender.BorrowConnection(dst_addr));
  absl::Cleanup close_fd = [fd] { close(fd); };
  ABSL_RETURN_IF_ERROR(WriteExact(fd, bytes.data(), bytes.size()));
  std::move(close_fd).Cancel();
  return fd;
}

// Receive-session deadline of pushes whose sender stalls: long enough for the
// push to be admitted and start reading its payload, short enough to keep the
// tests fast.
constexpr absl::Duration kReceiveDeadline = absl::Milliseconds(300);

// Versioned pushes whose receive session bounds their payload read, written by
// hand on connections that a sender transport dials, so that they also run
// over PSP.
class RawBufferTransportReceiveSessionTest : public RawBufferTransportTest {};

TEST_P(RawBufferTransportReceiveSessionTest,
       DrainingSessionStopsItsPushMidPayloadPromptly) {
  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(log,
              Log(absl::LogSeverity::kError, _,
                  HasSubstr(absl::StrCat(
                      "ProcessPeerRequest failed: CANCELLED: op-7 push of "
                      "uuid=",
                      kSessionUuid, " stopped: its session is draining"))));
  log.StartCapturingLogs();
  SessionDelegate dst(kPushBytes);
  auto session = std::make_shared<FakePushSession>();
  dst.AddSession(kSessionUuid, session);
  RawMockDelegate src(kPushBytes);
  RawBufferTransport src_transport(&src, kLocalPort);
  auto dst_transport = std::make_unique<RawBufferTransport>(&dst, kLocalPort);
  BindControlChannels(&src_transport, &src, dst_transport.get(), &dst);
  const std::vector<uint8_t> payload = RandomNonZeroBytes(kPushBytes);
  // The sender stops after half the payload and keeps the connection open.
  TF_ASSERT_OK_AND_ASSIGN(
      const int fd,
      SendOnBorrowedConnection(
          src_transport, GetIpPort(*dst_transport),
          SerializeOp7V2Request(kSessionUuid,
                                {ChunkMetadata{.size_bytes = kPushBytes}}),
          absl::MakeConstSpan(payload).first(kPushBytes / 2)));
  const absl::Cleanup close_fd = [fd] { close(fd); };
  // The session admitted the push, which waits for the rest of its payload.
  ASSERT_TRUE(dst.WaitForHostBufferLookups(1, kNotificationTimeout));

  // A newer receive supersedes this one: its manager finishes the session.
  const absl::Time stop = absl::Now();
  session->Finish(absl::AbortedError("superseded by a newer receive"));

  EXPECT_THAT(ReadAck(fd, kAckTimeout), PeerClosed());
  EXPECT_LT(absl::Now() - stop, kPromptStop);
  dst_transport.reset();
  // Only the manager finished the session: it keeps its own status.
  EXPECT_THAT(session->GetStatus(), StatusIs(absl::StatusCode::kAborted,
                                             "superseded by a newer receive"));
  const FakePushSession::Record record = session->record();
  EXPECT_EQ(record.finish_calls, 1);
  EXPECT_EQ(record.begin_calls, 1);
  EXPECT_EQ(record.end_calls, 1);
  EXPECT_FALSE(record.unmatched_end);
  EXPECT_THAT(record.reports, IsEmpty());
}

TEST_P(RawBufferTransportReceiveSessionTest,
       PushStoppedAfterItsSessionFinishedOkFailsTheSession) {
  SessionDelegate dst(kPushBytes);
  auto session = std::make_shared<FakePushSession>();
  dst.AddSession(kSessionUuid, session);
  RawMockDelegate src(kPushBytes);
  RawBufferTransport src_transport(&src, kLocalPort);
  auto dst_transport = std::make_unique<RawBufferTransport>(&dst, kLocalPort);
  BindControlChannels(&src_transport, &src, dst_transport.get(), &dst);
  const std::vector<uint8_t> payload = RandomNonZeroBytes(kPushBytes);
  // A push the receive does not need: its sender stops after half the payload
  // and keeps the connection open.
  TF_ASSERT_OK_AND_ASSIGN(
      const int fd,
      SendOnBorrowedConnection(
          src_transport, GetIpPort(*dst_transport),
          SerializeOp7V2Request(kSessionUuid,
                                {ChunkMetadata{.size_bytes = kPushBytes}}),
          absl::MakeConstSpan(payload).first(kPushBytes / 2)));
  const absl::Cleanup close_fd = [fd] { close(fd); };
  ASSERT_TRUE(dst.WaitForHostBufferLookups(1, kNotificationTimeout));

  // Every item the receive expects has landed: the session finishes OK.
  session->Finish(absl::OkStatus());

  EXPECT_THAT(ReadAck(fd, kAckTimeout), PeerClosed());
  dst_transport.reset();
  // The push failed after the receive completed, so the session takes the
  // push's error and the receive cannot commit.
  EXPECT_THAT(
      session->GetStatus(),
      StatusIs(absl::StatusCode::kCancelled,
               HasSubstr(absl::StrCat("op-7 push of uuid=", kSessionUuid,
                                      " stopped: its session is draining "
                                      "with status OK"))));
  const FakePushSession::Record record = session->record();
  EXPECT_EQ(record.finish_calls, 2);
  EXPECT_EQ(record.begin_calls, 1);
  EXPECT_EQ(record.end_calls, 1);
  EXPECT_FALSE(record.unmatched_end);
  EXPECT_THAT(record.reports, IsEmpty());
}

TEST_P(RawBufferTransportReceiveSessionTest,
       SessionDrainedBeforeThePayloadReadGetsNoPayloadByte) {
  SessionDelegate dst(kPushBytes);
  auto session = std::make_shared<FakePushSession>();
  dst.AddSession(kSessionUuid, session);
  FakePushSession* const session_ptr = session.get();
  // A newer receive supersedes this one once the session admitted the push,
  // before the push reads its payload.
  dst.SetHostBufferHook([session_ptr] {
    session_ptr->Finish(absl::AbortedError("superseded by a newer receive"));
  });
  RawMockDelegate src(kPushBytes);
  RawBufferTransport src_transport(&src, kLocalPort);
  auto dst_transport = std::make_unique<RawBufferTransport>(&dst, kLocalPort);
  BindControlChannels(&src_transport, &src, dst_transport.get(), &dst);

  // The request and its whole payload in one write, so the payload is queued
  // by the time the push would read it.
  TF_ASSERT_OK_AND_ASSIGN(
      const int fd,
      SendOnBorrowedConnection(
          src_transport, GetIpPort(*dst_transport),
          SerializeOp7V2Request(kSessionUuid,
                                {ChunkMetadata{.size_bytes = kPushBytes}}),
          RandomNonZeroBytes(kPushBytes)));
  const absl::Cleanup close_fd = [fd] { close(fd); };

  EXPECT_THAT(ReadAck(fd, kAckTimeout), PeerClosed());
  dst_transport.reset();
  EXPECT_THAT(dst.DataSpan(), Each(Eq(0)));
  EXPECT_THAT(session->GetStatus(), StatusIs(absl::StatusCode::kAborted,
                                             "superseded by a newer receive"));
  const FakePushSession::Record record = session->record();
  EXPECT_EQ(record.finish_calls, 1);
  EXPECT_EQ(record.begin_calls, 1);
  EXPECT_EQ(record.end_calls, 1);
  EXPECT_FALSE(record.unmatched_end);
  EXPECT_THAT(record.reports, IsEmpty());
}

TEST_P(RawBufferTransportReceiveSessionTest,
       PassedSessionDeadlineStopsItsPushMidPayloadAndFailsTheSession) {
  SessionDelegate dst(kPushBytes);
  RawMockDelegate src(kPushBytes);
  RawBufferTransport src_transport(&src, kLocalPort);
  auto dst_transport = std::make_unique<RawBufferTransport>(&dst, kLocalPort);
  BindControlChannels(&src_transport, &src, dst_transport.get(), &dst);
  const std::vector<uint8_t> payload = RandomNonZeroBytes(kPushBytes);
  const std::chrono::steady_clock::time_point start =
      std::chrono::steady_clock::now();
  auto session = std::make_shared<FakePushSession>(
      /*accepting=*/true, start + absl::ToChronoNanoseconds(kReceiveDeadline));
  dst.AddSession(kSessionUuid, session);

  // The sender stops after half the payload and keeps the connection open.
  TF_ASSERT_OK_AND_ASSIGN(
      const int fd,
      SendOnBorrowedConnection(
          src_transport, GetIpPort(*dst_transport),
          SerializeOp7V2Request(kSessionUuid,
                                {ChunkMetadata{.size_bytes = kPushBytes}}),
          absl::MakeConstSpan(payload).first(kPushBytes / 2)));
  const absl::Cleanup close_fd = [fd] { close(fd); };

  EXPECT_THAT(ReadAck(fd, kAckTimeout), PeerClosed());
  const absl::Duration elapsed =
      absl::FromChrono(std::chrono::steady_clock::now() - start);
  EXPECT_GE(elapsed, kReceiveDeadline);
  EXPECT_LT(elapsed, kNotificationTimeout);
  dst_transport.reset();
  EXPECT_THAT(session->GetStatus(),
              StatusIs(absl::StatusCode::kDeadlineExceeded,
                       AllOf(HasSubstr(absl::StrCat("op-7 push of uuid=",
                                                    kSessionUuid, " stopped ")),
                             HasSubstr("past its session's deadline"))));
  const FakePushSession::Record record = session->record();
  EXPECT_EQ(record.finish_calls, 1);
  EXPECT_EQ(record.begin_calls, 1);
  EXPECT_EQ(record.end_calls, 1);
  EXPECT_FALSE(record.unmatched_end);
  EXPECT_THAT(record.reports, IsEmpty());
}

TEST_P(RawBufferTransportReceiveSessionTest,
       LiveSessionWithoutADeadlineLetsASlowSenderFinish) {
  // Each pause spans several of the receiver's poll ticks.
  constexpr absl::Duration kPause = absl::Milliseconds(100);
  constexpr size_t kParts = 4;
  constexpr size_t kPartBytes = kPushBytes / kParts;
  SessionDelegate dst(kPushBytes);
  auto session = std::make_shared<FakePushSession>();
  dst.AddSession(kSessionUuid, session);
  RawMockDelegate src(kPushBytes);
  RawBufferTransport src_transport(&src, kLocalPort);
  auto dst_transport = std::make_unique<RawBufferTransport>(&dst, kLocalPort);
  BindControlChannels(&src_transport, &src, dst_transport.get(), &dst);
  const std::vector<uint8_t> payload = RandomNonZeroBytes(kPushBytes);
  TF_ASSERT_OK_AND_ASSIGN(
      const int fd,
      SendOnBorrowedConnection(
          src_transport, GetIpPort(*dst_transport),
          SerializeOp7V2Request(kSessionUuid,
                                {ChunkMetadata{.size_bytes = kPushBytes}}),
          /*payload_prefix=*/{}));
  const absl::Cleanup close_fd = [fd] { close(fd); };

  for (size_t part = 0; part < kParts; ++part) {
    absl::SleepFor(kPause);
    ABSL_ASSERT_OK(WriteExact(fd, &payload[part * kPartBytes], kPartBytes));
  }

  EXPECT_THAT(ReadAck(fd, kAckTimeout), IsOkAndHolds(1));
  dst_transport.reset();
  EXPECT_THAT(dst.DataSpan(), ElementsAreArray(payload));
  ABSL_EXPECT_OK(session->GetStatus());
  const FakePushSession::Record record = session->record();
  EXPECT_EQ(record.finish_calls, 0);
  EXPECT_EQ(record.begin_calls, 1);
  EXPECT_EQ(record.end_calls, 1);
  EXPECT_THAT(record.reports, SizeIs(1));
}

TEST_P(RawBufferTransportReceiveSessionTest,
       ReadStallTimeoutStopsAStalledVersionedPushBeforeItsSessionDeadline) {
  SessionDelegate dst(kPushBytes);
  auto session = std::make_shared<FakePushSession>(
      /*accepting=*/true, DeadlineIn(kNotificationTimeout));
  dst.AddSession(kSessionUuid, session);
  RawMockDelegate src(kPushBytes);
  RawBufferTransport src_transport(&src, kLocalPort);
  auto dst_transport = std::make_unique<RawBufferTransport>(&dst, kLocalPort);
  ABSL_ASSERT_OK(dst_transport->SetAcceptedReadStallTimeout(kReadStallTimeout));
  BindControlChannels(&src_transport, &src, dst_transport.get(), &dst);
  const std::vector<uint8_t> payload = RandomNonZeroBytes(kPushBytes);
  const absl::Time start = absl::Now();

  // The sender stops after half the payload and keeps the connection open.
  TF_ASSERT_OK_AND_ASSIGN(
      const int fd,
      SendOnBorrowedConnection(
          src_transport, GetIpPort(*dst_transport),
          SerializeOp7V2Request(kSessionUuid,
                                {ChunkMetadata{.size_bytes = kPushBytes}}),
          absl::MakeConstSpan(payload).first(kPushBytes / 2)));
  const absl::Cleanup close_fd = [fd] { close(fd); };

  EXPECT_THAT(ReadAck(fd, kAckTimeout), PeerClosed());
  const absl::Duration elapsed = absl::Now() - start;
  EXPECT_GE(elapsed, kReadStallTimeout);
  EXPECT_LT(elapsed, kNotificationTimeout);
  dst_transport.reset();
  EXPECT_THAT(
      session->GetStatus(),
      StatusIs(absl::StatusCode::kDeadlineExceeded,
               AllOf(HasSubstr(absl::StrCat("op-7 push of uuid=", kSessionUuid,
                                            ": received nothing")),
                     HasSubstr("read-stall timeout of 200ms"))));
  const FakePushSession::Record record = session->record();
  EXPECT_EQ(record.finish_calls, 1);
  EXPECT_EQ(record.begin_calls, 1);
  EXPECT_EQ(record.end_calls, 1);
  EXPECT_FALSE(record.unmatched_end);
  EXPECT_THAT(record.reports, IsEmpty());
}

TEST_P(RawBufferTransportReceiveSessionTest,
       ReadStallTimeoutOfAVersionedPushCountsFromItsLastBytes) {
  // The pauses add up to more than the timeout, but none comes near it.
  constexpr absl::Duration kTimeout = absl::Seconds(2);
  constexpr absl::Duration kPause = absl::Milliseconds(250);
  constexpr size_t kParts = 9;
  constexpr size_t kPartBytes = 4;
  constexpr size_t kPayloadBytes = kParts * kPartBytes;
  SessionDelegate dst(kPayloadBytes);
  auto session = std::make_shared<FakePushSession>();
  dst.AddSession(kSessionUuid, session);
  RawMockDelegate src(kPayloadBytes);
  RawBufferTransport src_transport(&src, kLocalPort);
  auto dst_transport = std::make_unique<RawBufferTransport>(&dst, kLocalPort);
  ABSL_ASSERT_OK(dst_transport->SetAcceptedReadStallTimeout(kTimeout));
  BindControlChannels(&src_transport, &src, dst_transport.get(), &dst);
  const std::vector<uint8_t> payload = RandomNonZeroBytes(kPayloadBytes);
  TF_ASSERT_OK_AND_ASSIGN(
      const int fd,
      SendOnBorrowedConnection(
          src_transport, GetIpPort(*dst_transport),
          SerializeOp7V2Request(kSessionUuid,
                                {ChunkMetadata{.size_bytes = kPayloadBytes}}),
          /*payload_prefix=*/{}));
  const absl::Cleanup close_fd = [fd] { close(fd); };

  for (size_t part = 0; part < kParts; ++part) {
    absl::SleepFor(kPause);
    ABSL_ASSERT_OK(WriteExact(fd, &payload[part * kPartBytes], kPartBytes));
  }

  EXPECT_THAT(ReadAck(fd, kAckTimeout), IsOkAndHolds(1));
  dst_transport.reset();
  EXPECT_THAT(dst.DataSpan(), ElementsAreArray(payload));
  ABSL_EXPECT_OK(session->GetStatus());
  const FakePushSession::Record record = session->record();
  EXPECT_EQ(record.finish_calls, 0);
  EXPECT_EQ(record.end_calls, 1);
  EXPECT_THAT(record.reports, SizeIs(1));
}

TEST_P(RawBufferTransportReceiveSessionTest,
       DrainingSessionLeavesALegacyPushToTheSameReceiverReading) {
  SessionDelegate dst(2 * kPushBytes);
  auto session = std::make_shared<FakePushSession>();
  dst.AddSession(kSessionUuid, session);
  RawMockDelegate src(kPushBytes);
  RawBufferTransport src_transport(&src, kLocalPort);
  auto dst_transport = std::make_unique<RawBufferTransport>(&dst, kLocalPort);
  BindControlChannels(&src_transport, &src, dst_transport.get(), &dst);
  const std::string dst_addr = GetIpPort(*dst_transport);
  // No session holds kOtherUuid: its push takes the legacy path, whose
  // progress counting fires OnDataReceived() once it lands.
  ABSL_ASSERT_OK(dst_transport->RegisterExpectedChunks(kOtherUuid, 1));
  const std::vector<uint8_t> versioned_payload = RandomNonZeroBytes(kPushBytes);
  const std::vector<uint8_t> legacy_payload = RandomNonZeroBytes(kPushBytes);
  // Both senders stop after half their payload and keep their connections
  // open. The legacy push fills the second half of the receiver's buffer.
  TF_ASSERT_OK_AND_ASSIGN(
      const int versioned_fd,
      SendOnBorrowedConnection(
          src_transport, dst_addr,
          SerializeOp7V2Request(kSessionUuid,
                                {ChunkMetadata{.size_bytes = kPushBytes}}),
          absl::MakeConstSpan(versioned_payload).first(kPushBytes / 2)));
  const absl::Cleanup close_versioned_fd = [versioned_fd] {
    close(versioned_fd);
  };
  TF_ASSERT_OK_AND_ASSIGN(
      const int legacy_fd,
      SendOnBorrowedConnection(
          src_transport, dst_addr,
          SerializeOp7V2Request(kOtherUuid,
                                {ChunkMetadata{.dst_offset_bytes = kPushBytes,
                                               .size_bytes = kPushBytes}}),
          absl::MakeConstSpan(legacy_payload).first(kPushBytes / 2)));
  const absl::Cleanup close_legacy_fd = [legacy_fd] { close(legacy_fd); };
  // Both pushes wait for the rest of their payload.
  ASSERT_TRUE(dst.WaitForHostBufferLookups(2, kNotificationTimeout));

  session->Finish(absl::AbortedError("superseded by a newer receive"));

  // The session's push stops; the legacy push still takes the rest.
  EXPECT_THAT(ReadAck(versioned_fd, kAckTimeout), PeerClosed());
  ABSL_ASSERT_OK(WriteExact(legacy_fd, legacy_payload.data() + kPushBytes / 2,
                            kPushBytes / 2));
  EXPECT_THAT(ReadAck(legacy_fd, kAckTimeout), IsOkAndHolds(1));
  EXPECT_TRUE(dst.WaitForDataReceived(kNotificationTimeout));
  dst_transport.reset();
  EXPECT_THAT(dst.DataSpan(kPushBytes, kPushBytes),
              ElementsAreArray(legacy_payload));
  const FakePushSession::Record record = session->record();
  EXPECT_EQ(record.begin_calls, 1);
  EXPECT_EQ(record.end_calls, 1);
  EXPECT_THAT(record.reports, IsEmpty());
}

INSTANTIATE_TEST_SUITE_P(PspAndPlainTcp, RawBufferTransportReceiveSessionTest,
                         ::testing::Bool(),
                         [](const ::testing::TestParamInfo<bool>& info) {
                           return info.param ? "PSP" : "PlainTcp";
                         });

}  // namespace
}  // namespace tpu_raiden::transport::lib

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

#include "tpu_sync/weight_sync/weight_synchronizer_listener.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <future>  // NOLINT(build/c++11)
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/thread_annotations.h"
#include "absl/cleanup/cleanup.h"
#include "absl/flags/flag.h"
#include "absl/flags/reflection.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "grpcpp/channel.h"
#include "grpcpp/client_context.h"
#include "grpcpp/support/status.h"
#include "peregrine/src/api/v1/psp/psp.h"
#include "peregrine/src/internal/control/message.pb.h"
#include "peregrine/src/internal/control/message_internal.pb.h"
#include "peregrine/src/internal/control/service.grpc.pb.h"
#include "tpu_sync/common/control_pipe/control_pipe_client.h"
#include "tpu_sync/common/control_pipe/control_pipe_types.h"
#include "tpu_sync/common/control_pipe/grpc_control_pipe.h"
#include "tpu_sync/rpc/raiden_service.pb.h"
#include "tpu_sync/rpc/weight_transfer_worker_service.pb.h"
#include "tpu_sync/weight_sync/weight_synchronizer_base.h"
#include "tpu_sync/weight_sync/weight_version.h"

namespace tpu_raiden {
namespace weight_sync {

// Gives the tests access to WeightSynchronizerBase's private endpoint
// recording.
class WeightSynchronizerBaseTestPeer {
 public:
  static absl::Status RecordPeerControlEndpoints(
      WeightSynchronizerBase& engine, const std::vector<std::string>& peers,
      const tpu_sync::rpc::StartTransferRequest& request) {
    return engine.RecordPeerControlEndpoints(peers, request);
  }
};

// Gives tests deterministic visibility into HandleAwaitWeightReceive().
class WeightSynchronizerListenerTestPeer {
 public:
  static size_t AwaitLoopEntries(const WeightSynchronizerListener& listener) {
    absl::MutexLock lock(listener.await_mu_);
    return listener.await_loop_entries_;
  }
  static bool WaitForAwaitEntries(const WeightSynchronizerListener& listener,
                                  size_t min_entries, absl::Duration timeout) {
    absl::MutexLock lock(listener.await_mu_);
    auto reached = [&]() ABSL_EXCLUSIVE_LOCKS_REQUIRED(listener.await_mu_) {
      return listener.await_loop_entries_ >= min_entries;
    };
    return listener.await_mu_.AwaitWithTimeout(absl::Condition(&reached),
                                               timeout);
  }
  static bool WaitForInFlightAwait(const WeightSynchronizerListener& listener,
                                   absl::Duration timeout) {
    absl::MutexLock lock(listener.await_mu_);
    auto active = [&]() ABSL_EXCLUSIVE_LOCKS_REQUIRED(listener.await_mu_) {
      return listener.in_flight_awaits_ > 0;
    };
    return listener.await_mu_.AwaitWithTimeout(absl::Condition(&active),
                                               timeout);
  }
  static bool WaitForNoInFlightAwaits(
      const WeightSynchronizerListener& listener, absl::Duration timeout) {
    absl::MutexLock lock(listener.await_mu_);
    auto idle = [&]() ABSL_EXCLUSIVE_LOCKS_REQUIRED(listener.await_mu_) {
      return listener.in_flight_awaits_ == 0;
    };
    return listener.await_mu_.AwaitWithTimeout(absl::Condition(&idle), timeout);
  }
  static absl::StatusOr<::tpu_sync::rpc::AwaitWeightReceiveResponse>
  HandleAwait(WeightSynchronizerListener& listener, const ControlContext& ctx,
              const ::tpu_sync::rpc::AwaitWeightReceiveRequest& req) {
    return listener.HandleAwaitWeightReceive(ctx, req);
  }
};
using ListenerPeer = WeightSynchronizerListenerTestPeer;

using ::peregrine::internal::control::PeregrineService;
using ::peregrine::internal::proto::PspToken;
using ::peregrine::internal::proto::ReqMsg;
using ::peregrine::internal::proto::RespMsg;
using ::testing::AllOf;
using ::testing::HasSubstr;
using ::testing::Not;
using ::testing::Pair;
using ::testing::UnorderedElementsAre;
using ::testing::status::IsOkAndHolds;
using ::testing::status::StatusIs;
using ::tpu_sync::rpc::AwaitWeightReceiveRequest;
using ::tpu_sync::rpc::AwaitWeightReceiveResponse;
using ::tpu_sync::rpc::Chunks;
using ::tpu_sync::rpc::ControlRequest;
using ::tpu_sync::rpc::ControlResponse;
using ::tpu_sync::rpc::DirectPush;
using ::tpu_sync::rpc::PrepareWeightReceiveRequest;
using ::tpu_sync::rpc::PrepareWeightReceiveResponse;
using ::tpu_sync::rpc::PushDestination;
using ::tpu_sync::rpc::ShardPushEntryProto;
using ::tpu_sync::rpc::ShardPushScheduleProto;
using ::tpu_sync::rpc::StartTransferRequest;
using ::tpu_sync::rpc::StartWeightPushRequest;
using ::tpu_sync::rpc::StartWeightPushResponse;

namespace {

// Data-plane peers and listener endpoints for tests that record key-exchange
// channels without using them: creating a gRPC channel does not connect.
constexpr char kPeerA[] = "10.0.0.1:7000";
constexpr char kPeerB[] = "10.0.0.2:7000";
constexpr char kPeerC[] = "10.0.0.3:7000";
constexpr char kPeerD[] = "10.0.0.4:7000";
constexpr char kEndpoint1[] = "10.0.1.1:9000";
constexpr char kEndpoint2[] = "10.0.1.2:9000";

class ScopedEnvVar {
 public:
  ScopedEnvVar(const char* name, std::optional<const char*> value)
      : name_(name) {
    if (const char* old = std::getenv(name_)) {
      previous_ = std::string(old);
    }
    if (value.has_value()) {
      setenv(name_, *value, /*overwrite=*/1);
    } else {
      unsetenv(name_);
    }
  }

  ~ScopedEnvVar() {
    if (previous_.has_value()) {
      setenv(name_, previous_->c_str(), /*overwrite=*/1);
    } else {
      unsetenv(name_);
    }
  }

 private:
  const char* name_;
  std::optional<std::string> previous_;
};

int ConnectToListenerPort(int port) {
  int sock = socket(AF_INET6, SOCK_STREAM, 0);
  if (sock < 0) {
    return -1;
  }

  struct sockaddr_in6 addr;
  std::memset(&addr, 0, sizeof(addr));
  addr.sin6_family = AF_INET6;
  addr.sin6_port = htons(port);
  addr.sin6_addr = in6addr_loopback;

  if (connect(sock, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) <
      0) {
    close(sock);
    return -1;
  }
  return sock;
}

TEST(WeightSynchronizerListenerTest, DefaultBackendIsGrpc) {
  ScopedEnvVar backend_env("TPU_RAIDEN_CONTROL_PLANE_BACKEND", std::nullopt);
  ScopedEnvVar grpc_flag("TPU_RAIDEN_USE_GRPC_CONTROL_PLANE", std::nullopt);

  EXPECT_EQ(WeightSynchronizerListener::ResolveBackendType(),
            ControlPipeBackendType::kGrpc);

  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> engine_ptr,
      WeightSynchronizerBase::Create(
          /*num_layers=*/1, /*num_shards=*/1, /*slice_byte_size=*/128,
          /*local_port=*/0, /*host_blocks_to_allocate=*/std::nullopt,
          /*parallelism=*/1, /*listener_port=*/std::nullopt));
  WeightSynchronizerListener listener(engine_ptr.get(), /*listener_port=*/0);
  EXPECT_EQ(listener.backend_type(), ControlPipeBackendType::kGrpc);
  EXPECT_GT(listener.listener_port(), 0);
  EXPECT_TRUE(listener.is_active());
}

TEST(WeightSynchronizerListenerTest, ResolveBackendTypeHonorsEnvVars) {
  {
    ScopedEnvVar backend_env("TPU_RAIDEN_CONTROL_PLANE_BACKEND", "grpc");
    ScopedEnvVar grpc_flag("TPU_RAIDEN_USE_GRPC_CONTROL_PLANE", "0");
    EXPECT_EQ(WeightSynchronizerListener::ResolveBackendType(),
              ControlPipeBackendType::kGrpc);
  }
  {
    ScopedEnvVar backend_env("TPU_RAIDEN_CONTROL_PLANE_BACKEND", "tcp");
    ScopedEnvVar grpc_flag("TPU_RAIDEN_USE_GRPC_CONTROL_PLANE", "1");
    EXPECT_EQ(WeightSynchronizerListener::ResolveBackendType(),
              ControlPipeBackendType::kTcp);
  }
  {
    ScopedEnvVar backend_env("TPU_RAIDEN_CONTROL_PLANE_BACKEND", "unknown");
    ScopedEnvVar grpc_flag("TPU_RAIDEN_USE_GRPC_CONTROL_PLANE", "0");
    EXPECT_EQ(WeightSynchronizerListener::ResolveBackendType(),
              ControlPipeBackendType::kGrpc);
  }
  {
    ScopedEnvVar backend_env("TPU_RAIDEN_CONTROL_PLANE_BACKEND", std::nullopt);
    ScopedEnvVar grpc_flag("TPU_RAIDEN_USE_GRPC_CONTROL_PLANE", "1");
    EXPECT_EQ(WeightSynchronizerListener::ResolveBackendType(),
              ControlPipeBackendType::kGrpc);
  }
  {
    ScopedEnvVar backend_env("TPU_RAIDEN_CONTROL_PLANE_BACKEND", std::nullopt);
    ScopedEnvVar grpc_flag("TPU_RAIDEN_USE_GRPC_CONTROL_PLANE", "0");
    EXPECT_EQ(WeightSynchronizerListener::ResolveBackendType(),
              ControlPipeBackendType::kTcp);
  }
}

TEST(WeightSynchronizerListenerTest, PushWeightsCommandGrpcSuccess) {
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> engine_ptr,
      WeightSynchronizerBase::Create(
          /*num_layers=*/1, /*num_shards=*/1, /*slice_byte_size=*/128,
          /*local_port=*/0, /*host_blocks_to_allocate=*/std::nullopt,
          /*parallelism=*/1, /*listener_port=*/std::nullopt));
  WeightSynchronizerBase& engine = *engine_ptr;

  WeightSynchronizerListener listener(&engine, /*listener_port=*/0);
  ASSERT_GT(listener.listener_port(), 0);
  EXPECT_TRUE(listener.is_active());
  EXPECT_EQ(listener.backend_type(), ControlPipeBackendType::kGrpc);

  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> dst_engine_ptr,
      WeightSynchronizerBase::Create(
          /*num_layers=*/1, /*num_shards=*/1, /*slice_byte_size=*/128,
          /*local_port=*/0, /*host_blocks_to_allocate=*/1,
          /*parallelism=*/1, /*listener_port=*/std::nullopt));
  WeightSynchronizerBase& dst_engine = *dst_engine_ptr;
  ASSERT_TRUE(dst_engine.local_port().has_value());

  ControlPipeConfig cfg;
  cfg.backend_type = ControlPipeBackendType::kGrpc;
  std::unique_ptr<ControlPipeClient> client = CreateControlPipeClient(cfg);
  const std::string endpoint =
      absl::StrCat("127.0.0.1:", listener.listener_port());

  ControlRequest req;
  req.set_command(ControlRequest::COMMAND_START_TRANSFER);
  req.add_peers("127.0.0.1:" + std::to_string(*dst_engine.local_port()));

  TF_ASSERT_OK_AND_ASSIGN(ControlResponse resp,
                       (client->Call<ControlRequest, ControlResponse>(
                           endpoint, req, absl::Seconds(10))));
  EXPECT_TRUE(resp.success()) << resp.message();
}

TEST(WeightSynchronizerListenerTest, ShutdownCommandGrpcStopsService) {
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> engine_ptr,
      WeightSynchronizerBase::Create(
          /*num_layers=*/1, /*num_shards=*/1, /*slice_byte_size=*/128,
          /*local_port=*/0, /*host_blocks_to_allocate=*/std::nullopt,
          /*parallelism=*/1, /*listener_port=*/std::nullopt));
  WeightSynchronizerBase& engine = *engine_ptr;

  WeightSynchronizerListener listener(&engine, /*listener_port=*/0);
  EXPECT_TRUE(listener.is_active());
  EXPECT_EQ(listener.backend_type(), ControlPipeBackendType::kGrpc);

  ControlPipeConfig cfg;
  cfg.backend_type = ControlPipeBackendType::kGrpc;
  std::unique_ptr<ControlPipeClient> client = CreateControlPipeClient(cfg);
  const std::string endpoint =
      absl::StrCat("127.0.0.1:", listener.listener_port());

  ControlRequest req;
  req.set_command(ControlRequest::COMMAND_SHUTDOWN);

  TF_ASSERT_OK_AND_ASSIGN(ControlResponse resp,
                       (client->Call<ControlRequest, ControlResponse>(
                           endpoint, req, absl::Seconds(10))));
  EXPECT_TRUE(resp.success());
  EXPECT_FALSE(listener.is_active());

  listener.Shutdown();
  EXPECT_FALSE((client->Call<ControlRequest, ControlResponse>(endpoint, req,
                                                              absl::Seconds(5)))
                   .ok());
}

TEST(WeightSynchronizerListenerTest, PushWeightsCommandTcpLegacySuccess) {
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> engine_ptr,
      WeightSynchronizerBase::Create(
          /*num_layers=*/1, /*num_shards=*/1, /*slice_byte_size=*/128,
          /*local_port=*/0, /*host_blocks_to_allocate=*/std::nullopt,
          /*parallelism=*/1, /*listener_port=*/std::nullopt));
  WeightSynchronizerBase& engine = *engine_ptr;

  WeightSynchronizerListener listener(&engine, /*listener_port=*/0,
                                      ControlPipeBackendType::kTcp);
  ASSERT_GT(listener.listener_port(), 0);
  EXPECT_TRUE(listener.is_active());
  EXPECT_EQ(listener.backend_type(), ControlPipeBackendType::kTcp);

  int sock = ConnectToListenerPort(listener.listener_port());
  ASSERT_GE(sock, 0);

  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> dst_engine_ptr,
      WeightSynchronizerBase::Create(
          /*num_layers=*/1, /*num_shards=*/1, /*slice_byte_size=*/128,
          /*local_port=*/0, /*host_blocks_to_allocate=*/1,
          /*parallelism=*/1, /*listener_port=*/std::nullopt));
  WeightSynchronizerBase& dst_engine = *dst_engine_ptr;
  ASSERT_TRUE(dst_engine.local_port().has_value());

  ControlRequest req;
  req.set_command(ControlRequest::COMMAND_START_TRANSFER);
  req.add_peers("127.0.0.1:" + std::to_string(*dst_engine.local_port()));

  std::string payload;
  ASSERT_TRUE(req.SerializeToString(&payload));
  uint32_t req_len = htonl(payload.size());

  EXPECT_EQ(write(sock, &req_len, sizeof(req_len)), sizeof(req_len));
  EXPECT_EQ(write(sock, payload.data(), payload.size()), payload.size());

  // Read response
  uint32_t resp_len_net = 0;
  ASSERT_EQ(read(sock, &resp_len_net, sizeof(resp_len_net)),
            sizeof(resp_len_net));
  uint32_t resp_len = ntohl(resp_len_net);

  std::string resp_bytes(resp_len, '\0');
  ASSERT_EQ(read(sock, resp_bytes.data(), resp_len), resp_len);

  ControlResponse resp;
  ASSERT_TRUE(resp.ParseFromString(resp_bytes));
  EXPECT_TRUE(resp.success());

  close(sock);
}

TEST(WeightSynchronizerListenerTest, ShutdownCommandTcpLegacyStopsService) {
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> engine_ptr,
      WeightSynchronizerBase::Create(
          /*num_layers=*/1, /*num_shards=*/1, /*slice_byte_size=*/128,
          /*local_port=*/0, /*host_blocks_to_allocate=*/std::nullopt,
          /*parallelism=*/1, /*listener_port=*/std::nullopt));
  WeightSynchronizerBase& engine = *engine_ptr;

  WeightSynchronizerListener listener(&engine, /*listener_port=*/0,
                                      ControlPipeBackendType::kTcp);
  EXPECT_TRUE(listener.is_active());
  EXPECT_EQ(listener.backend_type(), ControlPipeBackendType::kTcp);

  int sock = ConnectToListenerPort(listener.listener_port());
  ASSERT_GE(sock, 0);

  ControlRequest req;
  req.set_command(ControlRequest::COMMAND_SHUTDOWN);

  std::string payload;
  ASSERT_TRUE(req.SerializeToString(&payload));
  uint32_t req_len = htonl(payload.size());

  EXPECT_EQ(write(sock, &req_len, sizeof(req_len)), sizeof(req_len));
  EXPECT_EQ(write(sock, payload.data(), payload.size()), payload.size());

  // Read response
  uint32_t resp_len_net = 0;
  ASSERT_EQ(read(sock, &resp_len_net, sizeof(resp_len_net)),
            sizeof(resp_len_net));
  uint32_t resp_len = ntohl(resp_len_net);

  std::string resp_bytes(resp_len, '\0');
  ASSERT_EQ(read(sock, resp_bytes.data(), resp_len), resp_len);

  ControlResponse resp;
  ASSERT_TRUE(resp.ParseFromString(resp_bytes));
  EXPECT_TRUE(resp.success());

  close(sock);
  EXPECT_FALSE(listener.is_active());
  int probe = ConnectToListenerPort(listener.listener_port());
  EXPECT_GE(probe, 0);
  if (probe >= 0) {
    close(probe);
  }
  listener.Shutdown();
  EXPECT_LT(ConnectToListenerPort(listener.listener_port()), 0);
}

TEST(WeightSynchronizerListenerTest, StartTransferRejectedAfterShutdown) {
  for (ControlPipeBackendType backend :
       {ControlPipeBackendType::kGrpc, ControlPipeBackendType::kTcp}) {
    SCOPED_TRACE(ControlPipeBackendTypeName(backend));
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<WeightSynchronizerBase> engine_ptr,
        WeightSynchronizerBase::Create(
            /*num_layers=*/1, /*num_shards=*/1, /*slice_byte_size=*/128,
            /*local_port=*/0, /*host_blocks_to_allocate=*/std::nullopt,
            /*parallelism=*/1, /*listener_port=*/std::nullopt));
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<WeightSynchronizerBase> dst_engine_ptr,
        WeightSynchronizerBase::Create(
            /*num_layers=*/1, /*num_shards=*/1, /*slice_byte_size=*/128,
            /*local_port=*/0, /*host_blocks_to_allocate=*/1,
            /*parallelism=*/1, /*listener_port=*/std::nullopt));
    ASSERT_TRUE(dst_engine_ptr->local_port().has_value());

    WeightSynchronizerListener listener(engine_ptr.get(), /*listener_port=*/0,
                                        backend);
    ASSERT_GT(listener.listener_port(), 0);
    EXPECT_TRUE(listener.is_active());

    ControlPipeConfig cfg;
    cfg.backend_type = backend;
    std::unique_ptr<ControlPipeClient> client = CreateControlPipeClient(cfg);
    const std::string endpoint =
        absl::StrCat("127.0.0.1:", listener.listener_port());

    ControlRequest transfer_req;
    transfer_req.set_command(ControlRequest::COMMAND_START_TRANSFER);
    transfer_req.mutable_start_transfer_request()->set_is_sender(true);
    transfer_req.add_peers(
        absl::StrCat("127.0.0.1:", *dst_engine_ptr->local_port()));

    TF_ASSERT_OK_AND_ASSIGN(ControlResponse pre_resp,
                         (client->Call<ControlRequest, ControlResponse>(
                             endpoint, transfer_req, absl::Seconds(10))));
    EXPECT_TRUE(pre_resp.success()) << pre_resp.message();

    ControlRequest shutdown_req;
    shutdown_req.set_command(ControlRequest::COMMAND_SHUTDOWN);
    TF_ASSERT_OK_AND_ASSIGN(ControlResponse shutdown_resp,
                         (client->Call<ControlRequest, ControlResponse>(
                             endpoint, shutdown_req, absl::Seconds(10))));
    EXPECT_TRUE(shutdown_resp.success()) << shutdown_resp.message();
    EXPECT_FALSE(listener.is_active());

    // The server keeps accepting connections until Shutdown() / destruction,
    // but new START_TRANSFER requests are rejected once stopping begins.
    TF_ASSERT_OK_AND_ASSIGN(ControlResponse post_resp,
                         (client->Call<ControlRequest, ControlResponse>(
                             endpoint, transfer_req, absl::Seconds(10))));
    EXPECT_FALSE(post_resp.success());
    EXPECT_EQ(post_resp.message(), "WeightSynchronizerListener is stopping");
  }
}

TEST(WeightSynchronizerListenerTest, PushWeightsReshardedSuccess) {
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> src_engine_ptr,
      WeightSynchronizerBase::Create(
          /*num_layers=*/1, /*num_shards=*/4, /*slice_byte_size=*/16,
          /*local_port=*/0, /*host_blocks_to_allocate=*/std::nullopt,
          /*parallelism=*/1, /*listener_port=*/std::nullopt));
  WeightSynchronizerBase& src_engine = *src_engine_ptr;

  WeightSynchronizerListener listener(&src_engine,
                                      /*listener_port=*/0);
  ASSERT_GT(listener.listener_port(), 0);

  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> dst_engine_ptr,
      WeightSynchronizerBase::Create(
          /*num_layers=*/1, /*num_shards=*/4, /*slice_byte_size=*/16,
          /*local_port=*/0, /*host_blocks_to_allocate=*/1,
          /*parallelism=*/1, /*listener_port=*/0));
  WeightSynchronizerBase& dst_engine = *dst_engine_ptr;
  ASSERT_TRUE(dst_engine.local_port().has_value());
  ASSERT_TRUE(dst_engine.listener_port().has_value());
  std::string dst_peer =
      "127.0.0.1:" + std::to_string(*dst_engine.local_port());

  // Populate source buffers
  std::vector<std::vector<uint8_t>> src_data = {
      {0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27},
      {4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31},
      {32, 33, 34, 35, 40, 41, 42, 43, 48, 49, 50, 51, 56, 57, 58, 59},
      {36, 37, 38, 39, 44, 45, 46, 47, 52, 53, 54, 55, 60, 61, 62, 63},
  };

  for (size_t i = 0; i < 4; ++i) {
    TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> src_buf,
                         src_engine.GetHostBuffer(0, i));
    std::memcpy(src_buf.data(), src_data[i].data(), 16);
  }

  uint64_t test_uuid = 98765;

  ControlPipeConfig cfg;
  cfg.backend_type = listener.backend_type();
  std::unique_ptr<ControlPipeClient> client = CreateControlPipeClient(cfg);
  // Send START_TRANSFER (Receiver) payload to target peer to register expected
  // chunks before initiating sender's resharded push transfer.
  ControlRequest dst_req;
  dst_req.set_command(ControlRequest::COMMAND_START_TRANSFER);
  StartTransferRequest* dst_start_req =
      dst_req.mutable_start_transfer_request();
  dst_start_req->set_is_sender(false);
  dst_start_req->set_uuid(test_uuid);
  dst_start_req->set_expected_block_count(8);
  (*dst_start_req->mutable_expected_layer_chunk_counts())[0] = 8;

  TF_ASSERT_OK_AND_ASSIGN(
      ControlResponse dst_resp,
      (client->Call<ControlRequest, ControlResponse>(
          absl::StrCat("127.0.0.1:", *dst_engine.listener_port()), dst_req,
          absl::Seconds(10))));
  EXPECT_TRUE(dst_resp.success()) << dst_resp.message();
  ControlRequest req;
  req.set_command(ControlRequest::COMMAND_START_TRANSFER);

  StartTransferRequest* start_req = req.mutable_start_transfer_request();
  start_req->set_is_sender(true);
  start_req->set_uuid(test_uuid);

  // Construct precise resharding push schedules for S0 and S2 pushing to D0
  auto& push_schedules = *start_req->mutable_shard_push_schedules();

  // S0 -> D0
  ShardPushScheduleProto s0_sched;
  for (int r = 0; r < 4; ++r) {
    ShardPushEntryProto* e = s0_sched.add_entries();
    e->set_dst_peer(dst_peer);
    e->set_dst_shard_idx(0);
    e->set_src_offset_bytes(r * 4);
    e->set_dst_offset_bytes(r * 2);
    e->set_size_bytes(2);
    e->set_layer_idx(0);
  }
  push_schedules[0] = s0_sched;

  // S2 -> D0
  ShardPushScheduleProto s2_sched;
  for (int r = 0; r < 4; ++r) {
    ShardPushEntryProto* e = s2_sched.add_entries();
    e->set_dst_peer(dst_peer);
    e->set_dst_shard_idx(0);
    e->set_src_offset_bytes(r * 4);
    e->set_dst_offset_bytes(8 + r * 2);
    e->set_size_bytes(2);
    e->set_layer_idx(0);
  }
  push_schedules[2] = s2_sched;

  TF_ASSERT_OK_AND_ASSIGN(ControlResponse src_resp,
                       (client->Call<ControlRequest, ControlResponse>(
                           absl::StrCat("127.0.0.1:", listener.listener_port()),
                           req, absl::Seconds(10))));
  EXPECT_TRUE(src_resp.success()) << src_resp.message();

  // Verify Destination Shard 0 final host memory!
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> dst_buf,
                       dst_engine.GetHostBuffer(0, 0));
  const uint8_t* dst_ptr = dst_buf.data();

  std::vector<uint8_t> expected_d0 = {0,  1,  8,  9,  16, 17, 24, 25,
                                      32, 33, 40, 41, 48, 49, 56, 57};
  for (size_t k = 0; k < 16; ++k) {
    EXPECT_EQ(dst_ptr[k], expected_d0[k]) << "Mismatch at byte " << k;
  }
}

TEST(WeightSynchronizerListenerTest,
     ExecuteControlRequestBroadcastRoundDestinationsLogging) {
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> engine_ptr,
      WeightSynchronizerBase::Create(
          /*num_layers=*/1, /*num_shards=*/1, /*slice_byte_size=*/128,
          /*local_port=*/0, /*host_blocks_to_allocate=*/std::nullopt,
          /*parallelism=*/1, /*listener_port=*/std::nullopt));
  WeightSynchronizerBase& engine = *engine_ptr;

  ControlRequest req;
  req.set_command(ControlRequest::COMMAND_START_TRANSFER);

  StartTransferRequest* start_req = req.mutable_start_transfer_request();
  start_req->set_is_sender(false);
  start_req->set_req_id("test_bcast_dest_req");
  start_req->set_uuid(8888);
  start_req->set_broadcast_round(0);
  start_req->set_expected_block_count(1);
  (*start_req->mutable_expected_layer_chunk_counts())[0] = 1;

  auto* src_unit = start_req->add_src_units();
  src_unit->set_job_name("trainer");
  src_unit->set_job_replica_id("0");
  src_unit->set_data_name("weights_0");

  // Round 0: single destination unit with 1 peer.
  auto* rd0 = start_req->add_broadcast_round_destinations();
  rd0->set_round_idx(0);
  rd0->add_dst_units("sampler:0");
  rd0->add_dst_peers("10.0.0.1:8000");

  // Round 1: multi-host unit with 1 unit and 2 peers (verifying refined
  // formatting).
  auto* rd1 = start_req->add_broadcast_round_destinations();
  rd1->set_round_idx(1);
  rd1->add_dst_units("sampler:1");
  rd1->add_dst_peers("10.0.0.2:8000");
  rd1->add_dst_peers("10.0.0.3:8000");

  // Round 2: 1-to-1 paired units and peers.
  auto* rd2 = start_req->add_broadcast_round_destinations();
  rd2->set_round_idx(2);
  rd2->add_dst_units("sampler:2");
  rd2->add_dst_units("sampler:3");
  rd2->add_dst_peers("10.0.0.4:8000");
  rd2->add_dst_peers("10.0.0.5:8000");

  ControlResponse resp;
  WeightSynchronizerListener::ExecuteControlRequest(&engine, req, &resp,
                                                    []() {});

  EXPECT_TRUE(resp.success());
  EXPECT_EQ(resp.message(), "SUCCESS");
  EXPECT_EQ(start_req->broadcast_round(), 0);
  EXPECT_EQ(start_req->broadcast_round_destinations_size(), 3);
}

TEST(WeightSynchronizerListenerTest,
     ReceiverStartTransferRejectsMissingLayerChunkCounts) {
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> engine_ptr,
      WeightSynchronizerBase::Create(
          /*num_layers=*/2, /*num_shards=*/1, /*slice_byte_size=*/128,
          /*local_port=*/0, /*host_blocks_to_allocate=*/std::nullopt,
          /*parallelism=*/1, /*listener_port=*/std::nullopt));
  WeightSynchronizerBase& engine = *engine_ptr;

  ControlRequest req;
  req.set_command(ControlRequest::COMMAND_START_TRANSFER);
  StartTransferRequest* start_req = req.mutable_start_transfer_request();
  start_req->set_is_sender(false);
  start_req->set_uuid(7777);
  start_req->set_expected_block_count(3);

  ControlResponse resp;
  WeightSynchronizerListener::ExecuteControlRequest(&engine, req, &resp,
                                                    []() {});
  EXPECT_FALSE(resp.success());
  EXPECT_THAT(resp.message(), HasSubstr("expected_layer_chunk_counts"));
}

TEST(WeightSynchronizerListenerTest,
     ReceiverStartTransferRejectsLayerChunkCountsNotSummingToTotal) {
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> engine_ptr,
      WeightSynchronizerBase::Create(
          /*num_layers=*/2, /*num_shards=*/1, /*slice_byte_size=*/128,
          /*local_port=*/0, /*host_blocks_to_allocate=*/std::nullopt,
          /*parallelism=*/1, /*listener_port=*/std::nullopt));
  WeightSynchronizerBase& engine = *engine_ptr;

  ControlRequest req;
  req.set_command(ControlRequest::COMMAND_START_TRANSFER);
  StartTransferRequest* start_req = req.mutable_start_transfer_request();
  start_req->set_is_sender(false);
  start_req->set_uuid(7778);
  start_req->set_expected_block_count(3);
  (*start_req->mutable_expected_layer_chunk_counts())[0] = 1;
  (*start_req->mutable_expected_layer_chunk_counts())[1] = 1;

  ControlResponse resp;
  WeightSynchronizerListener::ExecuteControlRequest(&engine, req, &resp,
                                                    []() {});
  EXPECT_FALSE(resp.success());
  EXPECT_THAT(resp.message(), HasSubstr("summing to 2"));
}

TEST(WeightSynchronizerListenerTest,
     ReceiverStartTransferRejectsInvalidLayerChunkCountEntries) {
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> engine,
      WeightSynchronizerBase::Create(
          /*num_layers=*/2, /*num_shards=*/1, /*slice_byte_size=*/128,
          /*local_port=*/0, /*host_blocks_to_allocate=*/std::nullopt,
          /*parallelism=*/1, /*listener_port=*/std::nullopt));
  // Arms transfer `uuid` for 2 chunks with `layer_counts`.
  auto arm = [&engine](
                 int64_t uuid,
                 const std::vector<std::pair<int32_t, int64_t>>& layer_counts) {
    ControlRequest req;
    req.set_command(ControlRequest::COMMAND_START_TRANSFER);
    StartTransferRequest* start_req = req.mutable_start_transfer_request();
    start_req->set_is_sender(false);
    start_req->set_uuid(uuid);
    start_req->set_expected_block_count(2);
    for (const auto& [layer_idx, count] : layer_counts) {
      (*start_req->mutable_expected_layer_chunk_counts())[layer_idx] = count;
    }
    ControlResponse resp;
    WeightSynchronizerListener::ExecuteControlRequest(engine.get(), req, &resp,
                                                      []() {});
    return resp;
  };

  // Each of these sums to 2 but has an invalid entry.
  ControlResponse negative_count = arm(7780, {{0, 3}, {1, -1}});
  EXPECT_FALSE(negative_count.success());
  EXPECT_THAT(negative_count.message(), HasSubstr("maps layer 1 to -1 chunks"));
  ControlResponse unknown_layer = arm(7781, {{0, 1}, {2, 1}});
  EXPECT_FALSE(unknown_layer.success());
  EXPECT_THAT(unknown_layer.message(), HasSubstr("maps layer 2 to 1 chunks"));
  ControlResponse negative_layer = arm(7782, {{-1, 1}, {0, 1}});
  EXPECT_FALSE(negative_layer.success());
  EXPECT_THAT(negative_layer.message(), HasSubstr("maps layer -1 to 1 chunks"));

  // A layer without chunks is valid.
  ControlResponse empty_layer = arm(7783, {{0, 2}, {1, 0}});
  EXPECT_TRUE(empty_layer.success()) << empty_layer.message();
}

// The tests of rendezvous weight pushes (weight_transfer_worker_service.proto)
// below push a 1-layer model from a source with two 8-byte shards to a
// destination with one 16-byte shard, sending each request to a worker's
// listener over the control pipe.
constexpr size_t kSrcShardBytes = 8;
constexpr int64_t kPushUuid = 4242;
constexpr char kSender[] = "trainer/0";

// A CPU-only synchronizer of the model without a listener of its own.
absl::StatusOr<std::unique_ptr<WeightSynchronizerBase>> CreateShardedCpuEngine(
    size_t num_shards, size_t shard_bytes) {
  return WeightSynchronizerBase::Create(
      /*num_layers=*/1, num_shards, shard_bytes, /*local_port=*/0,
      /*host_blocks_to_allocate=*/std::nullopt, /*parallelism=*/1,
      /*listener_port=*/std::nullopt);
}

// Adds `sender` to the expected senders of `req`, and its `num_chunks` chunks
// of layer 0 to `req.chunks`.
void AddSender(PrepareWeightReceiveRequest& req, const std::string& sender,
               int64_t num_chunks) {
  req.add_expected_senders(sender);
  Chunks* chunks = req.add_chunks();
  chunks->set_sender(sender);
  (*chunks->mutable_layer_chunk_counts())[0] = num_chunks;
}

// Phase 1 of push `uuid` on a destination that receives `num_chunks` chunks,
// all from kSender.
PrepareWeightReceiveRequest MakePrepareRequest(int64_t uuid,
                                               int64_t num_chunks) {
  PrepareWeightReceiveRequest req;
  req.set_uuid(uuid);
  req.mutable_version()->set_tag("v7");
  AddSender(req, kSender, num_chunks);
  return req;
}

// Phase 2 of push `uuid` on the source: sends source shards 0 and 1, one chunk
// each, to the second and first half of the shard of the destination whose
// data endpoint is `dst_peer`.
StartWeightPushRequest MakeSwapPushRequest(int64_t uuid,
                                           const std::string& dst_peer) {
  StartWeightPushRequest req;
  req.set_uuid(uuid);
  for (int shard = 0; shard < 2; ++shard) {
    ShardPushEntryProto* entry =
        (*req.mutable_coordinated()->mutable_shard_push_schedules())[shard]
            .add_entries();
    entry->add_dst_peers(dst_peer);
    entry->set_dst_shard_idx(0);
    entry->set_src_offset_bytes(0);
    entry->set_dst_offset_bytes((1 - shard) * kSrcShardBytes);
    entry->set_size_bytes(kSrcShardBytes);
    entry->set_layer_idx(0);
  }
  return req;
}

// Push `uuid` of version "v7" in mode `direct` from kSender to two
// destinations, by a schedule of source shard 0 and by identity of receiver
// shard 0. Valid, so the listener answers it with the stub of mode `direct`.
StartWeightPushRequest MakeDirectPushRequest(int64_t uuid) {
  StartWeightPushRequest req;
  req.set_uuid(uuid);
  req.mutable_version()->set_tag("v7");
  DirectPush& direct = *req.mutable_direct();
  direct.set_sender(kSender);
  for (const char* endpoint : {kEndpoint1, kEndpoint2}) {
    PushDestination& destination = *direct.add_destinations();
    destination.set_listener_endpoint(endpoint);
    destination.add_expected_senders(kSender);
  }
  ShardPushEntryProto& entry = *(*direct.mutable_destinations(0)
                                      ->mutable_schedules()
                                      ->mutable_shard_push_schedules())[0]
                                    .add_entries();
  entry.set_size_bytes(kSrcShardBytes);
  entry.set_layer_idx(0);
  direct.mutable_destinations(1)->mutable_identity()->add_global_shards(0);
  return req;
}

// Sends `req` to `listener` over a control pipe of the listener's backend.
template <typename Response, typename Request>
absl::StatusOr<Response> CallListenerResponse(
    const WeightSynchronizerListener& listener, const Request& req) {
  ControlPipeConfig cfg;
  cfg.backend_type = listener.backend_type();
  return CreateControlPipeClient(cfg)->Call<Request, Response>(
      absl::StrCat("127.0.0.1:", listener.listener_port()), req,
      absl::Seconds(10));
}

template <typename Response, typename Request>
absl::Status CallListener(const WeightSynchronizerListener& listener,
                          const Request& req) {
  return CallListenerResponse<Response>(listener, req).status();
}

absl::StatusOr<PrepareWeightReceiveResponse> SendPrepareResponse(
    const WeightSynchronizerListener& listener,
    const PrepareWeightReceiveRequest& req) {
  return CallListenerResponse<PrepareWeightReceiveResponse>(listener, req);
}

absl::Status SendPrepare(const WeightSynchronizerListener& listener,
                         const PrepareWeightReceiveRequest& req) {
  return SendPrepareResponse(listener, req).status();
}

absl::Status SendStartPush(const WeightSynchronizerListener& listener,
                           const StartWeightPushRequest& req) {
  return CallListener<StartWeightPushResponse>(listener, req);
}

// A valid await of push `uuid` of version "v7" that waits at most a second.
AwaitWeightReceiveRequest MakeAwaitRequest(int64_t uuid) {
  AwaitWeightReceiveRequest req;
  req.set_uuid(uuid);
  req.mutable_version()->set_tag("v7");
  req.set_timeout_ms(1000);
  return req;
}

absl::StatusOr<AwaitWeightReceiveResponse> SendAwaitResponse(
    const WeightSynchronizerListener& listener,
    const AwaitWeightReceiveRequest& req) {
  return CallListenerResponse<AwaitWeightReceiveResponse>(listener, req);
}

absl::Status SendAwait(const WeightSynchronizerListener& listener,
                       const AwaitWeightReceiveRequest& req) {
  return SendAwaitResponse(listener, req).status();
}

// Sets byte `i` of source shard `s` to `s * kSrcShardBytes + i`.
absl::Status FillSourceShards(WeightSynchronizerBase& src) {
  for (size_t s = 0; s < 2; ++s) {
    ABSL_ASSIGN_OR_RETURN(absl::Span<uint8_t> shard, src.GetHostBuffer(0, s));
    for (size_t i = 0; i < kSrcShardBytes; ++i) {
      shard[i] = static_cast<uint8_t>(s * kSrcShardBytes + i);
    }
  }
  return absl::OkStatus();
}

absl::StatusOr<std::vector<uint8_t>> DestinationBytes(
    WeightSynchronizerBase& dst) {
  ABSL_ASSIGN_OR_RETURN(absl::Span<const uint8_t> shard,
                        dst.GetHostBuffer(0, 0));
  shard = shard.subspan(0, 2 * kSrcShardBytes);
  return std::vector<uint8_t>(shard.begin(), shard.end());
}

TEST(WeightSynchronizerListenerTest, RendezvousPushDeliversReshardedSlices) {
  for (ControlPipeBackendType backend :
       {ControlPipeBackendType::kGrpc, ControlPipeBackendType::kTcp}) {
    SCOPED_TRACE(ControlPipeBackendTypeName(backend));
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<WeightSynchronizerBase> src,
        CreateShardedCpuEngine(/*num_shards=*/2, kSrcShardBytes));
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<WeightSynchronizerBase> dst,
        CreateShardedCpuEngine(/*num_shards=*/1, 2 * kSrcShardBytes));
    ASSERT_TRUE(dst->local_port().has_value());
    ABSL_ASSERT_OK(FillSourceShards(*src));
    WeightSynchronizerListener src_listener(src.get(), /*listener_port=*/0,
                                            backend);
    WeightSynchronizerListener dst_listener(dst.get(), /*listener_port=*/0,
                                            backend);

    PrepareWeightReceiveRequest prepare =
        MakePrepareRequest(kPushUuid, /*num_chunks=*/2);
    prepare.set_target_incarnation_id(dst->incarnation_id());
    TF_ASSERT_OK_AND_ASSIGN(PrepareWeightReceiveResponse prep_resp,
                         SendPrepareResponse(dst_listener, prepare));
    EXPECT_EQ(prep_resp.incarnation_id(), dst->incarnation_id());
    StartWeightPushRequest push = MakeSwapPushRequest(
        kPushUuid, absl::StrCat("127.0.0.1:", *dst->local_port()));
    push.set_target_incarnation_id(src->incarnation_id());
    ABSL_ASSERT_OK(SendStartPush(src_listener, push));

    // Commits once both chunks registered in phase 1 have arrived.
    TF_ASSERT_OK_AND_ASSIGN(
        AwaitWeightReceiveResponse await_resp,
        SendAwaitResponse(dst_listener, MakeAwaitRequest(kPushUuid)));
    EXPECT_EQ(await_resp.state(), AwaitWeightReceiveResponse::STATE_COMMITTED);
    EXPECT_EQ(await_resp.committed_version().tag(), "v7");
    EXPECT_THAT(DestinationBytes(*dst),
                IsOkAndHolds(std::vector<uint8_t>(
                    {8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7})));
  }
}

TEST(WeightSynchronizerListenerTest,
     PrepareWeightReceiveRejectsOtherIncarnations) {
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> dst,
      CreateShardedCpuEngine(/*num_shards=*/1, 2 * kSrcShardBytes));
  ASSERT_GT(dst->incarnation_id(), 0);
  WeightSynchronizerListener listener(dst.get(), /*listener_port=*/0);

  // For example, meant for the worker that this one replaced.
  PrepareWeightReceiveRequest stale = MakePrepareRequest(kPushUuid, 2);
  stale.set_target_incarnation_id(dst->incarnation_id() - 1);
  EXPECT_THAT(SendPrepare(listener, stale),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("incarnation_id")));

  PrepareWeightReceiveRequest current = MakePrepareRequest(kPushUuid + 1, 2);
  current.set_target_incarnation_id(dst->incarnation_id());
  ABSL_EXPECT_OK(SendPrepare(listener, current));

  // 0 skips the check.
  PrepareWeightReceiveRequest unchecked = MakePrepareRequest(kPushUuid + 2, 2);
  ABSL_EXPECT_OK(SendPrepare(listener, unchecked));
}

TEST(WeightSynchronizerListenerTest,
     StartWeightPushRejectsOtherIncarnationsBeforeSending) {
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> src,
      CreateShardedCpuEngine(/*num_shards=*/2, kSrcShardBytes));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> dst,
      CreateShardedCpuEngine(/*num_shards=*/1, 2 * kSrcShardBytes));
  ASSERT_TRUE(dst->local_port().has_value());
  ABSL_ASSERT_OK(FillSourceShards(*src));
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> dst_shard, dst->GetHostBuffer(0, 0));
  std::fill(dst_shard.begin(), dst_shard.end(), 0);
  WeightSynchronizerListener src_listener(src.get(), /*listener_port=*/0);
  WeightSynchronizerListener dst_listener(dst.get(), /*listener_port=*/0);
  ABSL_ASSERT_OK(SendPrepare(dst_listener,
                             MakePrepareRequest(kPushUuid, /*num_chunks=*/2)));
  StartWeightPushRequest push = MakeSwapPushRequest(
      kPushUuid, absl::StrCat("127.0.0.1:", *dst->local_port()));

  push.set_target_incarnation_id(src->incarnation_id() - 1);
  EXPECT_THAT(SendStartPush(src_listener, push),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("incarnation_id")));
  EXPECT_THAT(DestinationBytes(*dst),
              IsOkAndHolds(std::vector<uint8_t>(2 * kSrcShardBytes, 0)));

  // 0 skips the check.
  push.set_target_incarnation_id(0);
  ABSL_ASSERT_OK(SendStartPush(src_listener, push));
  TF_ASSERT_OK_AND_ASSIGN(
      AwaitWeightReceiveResponse await_resp,
      SendAwaitResponse(dst_listener, MakeAwaitRequest(kPushUuid)));
  EXPECT_EQ(await_resp.state(), AwaitWeightReceiveResponse::STATE_COMMITTED);
  EXPECT_THAT(DestinationBytes(*dst),
              IsOkAndHolds(std::vector<uint8_t>(
                  {8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7})));
}

TEST(WeightSynchronizerListenerTest, RendezvousRequestsRejectInvalidFields) {
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> engine,
      CreateShardedCpuEngine(/*num_shards=*/2, kSrcShardBytes));
  WeightSynchronizerListener listener(engine.get(), /*listener_port=*/0);

  EXPECT_THAT(
      SendPrepare(listener, MakePrepareRequest(/*uuid=*/0, /*num_chunks=*/2)),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("positive uuid")));
  // A negative count, which the other sender's counts would hide in the sum.
  PrepareWeightReceiveRequest negative = MakePrepareRequest(kPushUuid, 3);
  AddSender(negative, "trainer/1", -1);
  EXPECT_THAT(SendPrepare(listener, negative),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       AllOf(HasSubstr("'trainer/1'"),
                             HasSubstr("maps layer 0 to -1 chunks"))));
  PrepareWeightReceiveRequest unknown_layer = MakePrepareRequest(kPushUuid, 2);
  unknown_layer.mutable_chunks(0)->clear_layer_chunk_counts();
  (*unknown_layer.mutable_chunks(0)->mutable_layer_chunk_counts())[1] = 2;
  EXPECT_THAT(SendPrepare(listener, unknown_layer),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("maps layer 1 to 2 chunks")));

  // Rejected before anything is sent to the destination.
  const std::string dst_peer = "127.0.0.1:1";
  EXPECT_THAT(
      SendStartPush(listener, MakeSwapPushRequest(/*uuid=*/0, dst_peer)),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("positive uuid")));
  StartWeightPushRequest no_layer = MakeSwapPushRequest(kPushUuid, dst_peer);
  (*no_layer.mutable_coordinated()->mutable_shard_push_schedules())[1]
      .mutable_entries(0)
      ->clear_layer_idx();
  EXPECT_THAT(
      SendStartPush(listener, no_layer),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("layer_idx")));
}

TEST(WeightSynchronizerListenerTest,
     PrepareWeightReceiveTakesDefaultAndValidVersions) {
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> engine,
      CreateShardedCpuEngine(/*num_shards=*/1, 2 * kSrcShardBytes));
  WeightSynchronizerListener listener(engine.get(), /*listener_port=*/0);

  PrepareWeightReceiveRequest overlong = MakePrepareRequest(kPushUuid, 2);
  overlong.mutable_version()->set_tag(
      std::string(kMaxWeightVersionBytes + 1, 'x'));
  EXPECT_THAT(SendPrepare(listener, overlong),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("version has 257 bytes, more than "
                                 "kMaxWeightVersionBytes=256")));

  // Unset version (default version 0) and 0..256 byte tags are all valid.
  PrepareWeightReceiveRequest unset_version =
      MakePrepareRequest(kPushUuid + 1, 2);
  unset_version.clear_version();
  ABSL_EXPECT_OK(SendPrepare(listener, unset_version));

  for (size_t size : {size_t{0}, size_t{1}, kMaxWeightVersionBytes}) {
    PrepareWeightReceiveRequest valid =
        MakePrepareRequest(kPushUuid + 2 + static_cast<int64_t>(size), 2);
    valid.mutable_version()->set_tag(std::string(size, 'x'));
    ABSL_EXPECT_OK(SendPrepare(listener, valid)) << size << " bytes";
  }
}

TEST(WeightSynchronizerListenerTest,
     PrepareWeightReceiveRejectsInvalidSendersAndChunks) {
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> engine,
      CreateShardedCpuEngine(/*num_shards=*/1, 2 * kSrcShardBytes));
  WeightSynchronizerListener listener(engine.get(), /*listener_port=*/0);
  constexpr int64_t kMaxCount = std::numeric_limits<uint32_t>::max();

  PrepareWeightReceiveRequest no_senders = MakePrepareRequest(kPushUuid, 2);
  no_senders.clear_expected_senders();
  no_senders.clear_chunks();
  EXPECT_THAT(SendPrepare(listener, no_senders),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("(uuid=4242) expects no senders")));
  PrepareWeightReceiveRequest no_chunks = MakePrepareRequest(kPushUuid, 2);
  no_chunks.clear_chunks();
  EXPECT_THAT(SendPrepare(listener, no_chunks),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("(uuid=4242) carries no chunks")));
  PrepareWeightReceiveRequest empty_id = MakePrepareRequest(kPushUuid, 2);
  AddSender(empty_id, "", 1);
  EXPECT_THAT(SendPrepare(listener, empty_id),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("expects a sender with an empty id")));
  PrepareWeightReceiveRequest repeated = MakePrepareRequest(kPushUuid, 2);
  AddSender(repeated, kSender, 1);
  EXPECT_THAT(SendPrepare(listener, repeated),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("expects sender 'trainer/0' twice")));
  // A reserved id as an expected sender and as the sender of chunks.
  PrepareWeightReceiveRequest reserved = MakePrepareRequest(kPushUuid, 2);
  AddSender(reserved, "raiden/pull", 1);
  EXPECT_THAT(SendPrepare(listener, reserved),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("names sender 'raiden/pull'; ids starting "
                                 "with raiden/ are reserved")));
  PrepareWeightReceiveRequest reserved_chunks =
      MakePrepareRequest(kPushUuid, 2);
  reserved_chunks.mutable_chunks(0)->set_sender("raiden/pull");
  EXPECT_THAT(SendPrepare(listener, reserved_chunks),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("names sender 'raiden/pull'")));
  PrepareWeightReceiveRequest unexpected = MakePrepareRequest(kPushUuid, 2);
  unexpected.mutable_chunks(0)->set_sender("trainer/9");
  EXPECT_THAT(SendPrepare(listener, unexpected),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("sender 'trainer/9', which is not in "
                                 "expected_senders")));
  PrepareWeightReceiveRequest twice = MakePrepareRequest(kPushUuid, 2);
  twice.add_chunks()->set_sender(kSender);
  EXPECT_THAT(SendPrepare(listener, twice),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("chunks of sender 'trainer/0' twice")));
  PrepareWeightReceiveRequest empty_counts = MakePrepareRequest(kPushUuid, 2);
  empty_counts.mutable_chunks(0)->clear_layer_chunk_counts();
  EXPECT_THAT(SendPrepare(listener, empty_counts),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("sender 'trainer/0' sends no chunks")));
  EXPECT_THAT(SendPrepare(listener, MakePrepareRequest(kPushUuid, 0)),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("sender 'trainer/0' sends no chunks")));
  EXPECT_THAT(
      SendPrepare(listener, MakePrepareRequest(kPushUuid, kMaxCount + 1)),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("maps layer 0 to 4294967296 chunks")));
  PrepareWeightReceiveRequest overflowing =
      MakePrepareRequest(kPushUuid, kMaxCount);
  AddSender(overflowing, "trainer/1", kMaxCount);
  EXPECT_THAT(SendPrepare(listener, overflowing),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("sender 'trainer/1' maps layer 0 to "
                                 "4294967295 chunks; the summed counts "
                                 "exceed 4294967295 chunks")));

  ABSL_EXPECT_OK(SendPrepare(listener, MakePrepareRequest(kPushUuid, 2)));
}

TEST(WeightSynchronizerListenerTest,
     PrepareWeightReceiveRejectsUnimplementedFields) {
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> engine,
      CreateShardedCpuEngine(/*num_shards=*/1, 2 * kSrcShardBytes));
  WeightSynchronizerListener listener(engine.get(), /*listener_port=*/0);

  PrepareWeightReceiveRequest on_arrival = MakePrepareRequest(kPushUuid, 2);
  on_arrival.set_host_tiling_mode(tpu_sync::rpc::HOST_TILING_MODE_ON_ARRIVAL);
  EXPECT_THAT(
      SendPrepare(listener, on_arrival),
      StatusIs(absl::StatusCode::kUnimplemented, HasSubstr("ON_ARRIVAL")));
  PrepareWeightReceiveRequest reported = MakePrepareRequest(kPushUuid, 2);
  reported.mutable_report_to()->set_endpoint("coordinator:1234");
  reported.mutable_report_to()->set_receiver("receiver/0");
  EXPECT_THAT(SendPrepare(listener, reported),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("sets report_to; reporting a receive's "
                                 "outcome is not implemented yet")));
  PrepareWeightReceiveRequest partial = MakePrepareRequest(kPushUuid, 1);
  partial.add_expected_senders("trainer/1");
  EXPECT_THAT(SendPrepare(listener, partial),
              StatusIs(absl::StatusCode::kUnimplemented,
                       AllOf(HasSubstr("trainer/1"),
                             HasSubstr("not implemented yet"))));

  // With the second sender's chunks, the prepare is accepted.
  PrepareWeightReceiveRequest complete = MakePrepareRequest(kPushUuid, 1);
  AddSender(complete, "trainer/1", 1);
  ABSL_EXPECT_OK(SendPrepare(listener, complete));
}

TEST(WeightSynchronizerListenerTest,
     PrepareWeightReceiveValidatesBeforeItsStubs) {
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> engine,
      CreateShardedCpuEngine(/*num_shards=*/1, 2 * kSrcShardBytes));
  WeightSynchronizerListener listener(engine.get(), /*listener_port=*/0);
  constexpr int64_t kMaxCount = std::numeric_limits<uint32_t>::max();
  constexpr int64_t kHourMs = 60 * 60 * 1000;

  // Each request also sets an unimplemented field.
  PrepareWeightReceiveRequest partial =
      MakePrepareRequest(kPushUuid, kMaxCount);
  AddSender(partial, "trainer/1", kMaxCount);
  partial.add_expected_senders("trainer/2");
  EXPECT_THAT(SendPrepare(listener, partial),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("exceed 4294967295 chunks")));
  PrepareWeightReceiveRequest deadline = MakePrepareRequest(kPushUuid, 2);
  deadline.set_receive_timeout_ms(1000);
  deadline.mutable_chunks(0)->set_sender("trainer/9");
  EXPECT_THAT(SendPrepare(listener, deadline),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("'trainer/9', which is not in")));
  // Out-of-range deadlines are invalid, not merely unimplemented.
  deadline = MakePrepareRequest(kPushUuid, 2);
  deadline.set_receive_timeout_ms(-1);
  EXPECT_THAT(SendPrepare(listener, deadline),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("(uuid=4242) receive_timeout_ms must be in "
                                 "[0, 1h]; got -1")));
  deadline.set_receive_timeout_ms(kHourMs + 1);
  EXPECT_THAT(SendPrepare(listener, deadline),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("(uuid=4242) receive_timeout_ms must be in "
                                 "[0, 1h]; got 3600001")));
  // An incomplete report_to is invalid, not merely unimplemented.
  PrepareWeightReceiveRequest no_endpoint = MakePrepareRequest(kPushUuid, 2);
  no_endpoint.set_receive_timeout_ms(1000);
  no_endpoint.mutable_report_to()->set_receiver("receiver/0");
  EXPECT_THAT(SendPrepare(listener, no_endpoint),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("sets report_to with an empty endpoint or "
                                 "receiver")));
  PrepareWeightReceiveRequest no_receiver = MakePrepareRequest(kPushUuid, 2);
  no_receiver.set_receive_timeout_ms(1000);
  no_receiver.mutable_report_to()->set_endpoint("coordinator:1234");
  EXPECT_THAT(SendPrepare(listener, no_receiver),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("sets report_to with an empty endpoint or "
                                 "receiver")));
  // At the upper bound (1h), receive_timeout_ms is accepted.
  deadline.set_receive_timeout_ms(kHourMs);
  ABSL_EXPECT_OK(SendPrepare(listener, deadline));
}

TEST(WeightSynchronizerListenerTest,
     PrepareWeightReceiveExpectsEverySendersChunksSummedPerLayer) {
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> src,
      WeightSynchronizerBase::Create(
          /*num_layers=*/2, /*num_shards=*/1, kSrcShardBytes,
          /*local_port=*/0, /*host_blocks_to_allocate=*/std::nullopt,
          /*parallelism=*/1, /*listener_port=*/std::nullopt));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> dst,
      WeightSynchronizerBase::Create(
          /*num_layers=*/2, /*num_shards=*/1, kSrcShardBytes,
          /*local_port=*/0, /*host_blocks_to_allocate=*/std::nullopt,
          /*parallelism=*/1, /*listener_port=*/std::nullopt));
  ASSERT_TRUE(dst->local_port().has_value());
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> src_l0, src->GetHostBuffer(0, 0));
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> src_l1, src->GetHostBuffer(1, 0));
  std::fill(src_l0.begin(), src_l0.end(), 0xA1);
  std::fill(src_l1.begin(), src_l1.end(), 0xB2);
  WeightSynchronizerListener src_listener(src.get(), /*listener_port=*/0);
  WeightSynchronizerListener dst_listener(dst.get(), /*listener_port=*/0);

  // Two senders: trainer/0 sends (layer 0: 1, layer 1: 2), trainer/1 sends
  // (layer 0: 3) => 4 layer-0 chunks + 2 layer-1 chunks = 6 chunks total.
  PrepareWeightReceiveRequest req = MakePrepareRequest(kPushUuid, 1);
  (*req.mutable_chunks(0)->mutable_layer_chunk_counts())[1] = 2;
  AddSender(req, "trainer/1", 3);
  req.set_host_tiling_mode(tpu_sync::rpc::HOST_TILING_MODE_PRE_TILED);
  (*req.mutable_skip_tiling())[0] = true;

  ABSL_ASSERT_OK(SendPrepare(dst_listener, req));
  // Duplicate prepare with matching settings is idempotent.
  ABSL_EXPECT_OK(SendPrepare(dst_listener, req));
  // Conflicting tiling settings for the same active uuid are rejected.
  PrepareWeightReceiveRequest bad_skip = req;
  (*bad_skip.mutable_skip_tiling())[0] = false;
  EXPECT_THAT(
      SendPrepare(dst_listener, bad_skip),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("skip_tiling")));
  PrepareWeightReceiveRequest bad_mode = req;
  bad_mode.set_host_tiling_mode(tpu_sync::rpc::HOST_TILING_MODE_DEFERRED);
  EXPECT_THAT(SendPrepare(dst_listener, bad_mode),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("host_tiling_mode")));

  const std::string dst_peer = absl::StrCat("127.0.0.1:", *dst->local_port());
  auto add_chunk = [&](StartWeightPushRequest& push, int layer_idx,
                       size_t offset, size_t size) {
    ShardPushEntryProto* e =
        (*push.mutable_coordinated()->mutable_shard_push_schedules())[0]
            .add_entries();
    e->add_dst_peers(dst_peer);
    e->set_dst_shard_idx(0);
    e->set_src_offset_bytes(offset);
    e->set_dst_offset_bytes(offset);
    e->set_size_bytes(size);
    e->set_layer_idx(layer_idx);
  };

  // Deliver 5 of 6 chunks (all 4 of layer 0, 1 of 2 for layer 1): stays
  // pending.
  StartWeightPushRequest push1;
  push1.set_uuid(kPushUuid);
  push1.set_skip_d2h(true);
  for (size_t i = 0; i < 4; ++i) add_chunk(push1, /*layer_idx=*/0, i * 2, 2);
  add_chunk(push1, /*layer_idx=*/1, /*offset=*/0, /*size=*/4);
  ABSL_ASSERT_OK(SendStartPush(src_listener, push1));

  AwaitWeightReceiveRequest short_await = MakeAwaitRequest(kPushUuid);
  short_await.set_timeout_ms(50);
  TF_ASSERT_OK_AND_ASSIGN(AwaitWeightReceiveResponse pending_resp,
                       SendAwaitResponse(dst_listener, short_await));
  EXPECT_EQ(pending_resp.state(), AwaitWeightReceiveResponse::STATE_PENDING);
  EXPECT_FALSE(pending_resp.has_committed_version());

  // Deliver the 6th chunk (second half of layer 1): receive commits.
  StartWeightPushRequest push2;
  push2.set_uuid(kPushUuid);
  push2.set_skip_d2h(true);
  add_chunk(push2, /*layer_idx=*/1, /*offset=*/4, /*size=*/4);
  ABSL_ASSERT_OK(SendStartPush(src_listener, push2));

  TF_ASSERT_OK_AND_ASSIGN(
      AwaitWeightReceiveResponse committed_resp,
      SendAwaitResponse(dst_listener, MakeAwaitRequest(kPushUuid)));
  EXPECT_EQ(committed_resp.state(),
            AwaitWeightReceiveResponse::STATE_COMMITTED);
  EXPECT_EQ(committed_resp.committed_version().tag(), "v7");
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> dst_l0,
                       dst->GetHostBuffer(0, 0));
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> dst_l1,
                       dst->GetHostBuffer(1, 0));
  EXPECT_EQ(
      std::vector<uint8_t>(dst_l0.begin(), dst_l0.begin() + kSrcShardBytes),
      std::vector<uint8_t>(kSrcShardBytes, 0xA1));
  EXPECT_EQ(
      std::vector<uint8_t>(dst_l1.begin(), dst_l1.begin() + kSrcShardBytes),
      std::vector<uint8_t>(kSrcShardBytes, 0xB2));
}

TEST(WeightSynchronizerListenerTest, RendezvousRequestsRejectedAfterShutdown) {
  for (ControlPipeBackendType backend :
       {ControlPipeBackendType::kGrpc, ControlPipeBackendType::kTcp}) {
    SCOPED_TRACE(ControlPipeBackendTypeName(backend));
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<WeightSynchronizerBase> engine,
        CreateShardedCpuEngine(/*num_shards=*/2, kSrcShardBytes));
    WeightSynchronizerListener listener(engine.get(), /*listener_port=*/0,
                                        backend);
    ControlRequest shutdown_req;
    shutdown_req.set_command(ControlRequest::COMMAND_SHUTDOWN);
    ControlPipeConfig cfg;
    cfg.backend_type = backend;
    TF_ASSERT_OK_AND_ASSIGN(
        ControlResponse shutdown_resp,
        (CreateControlPipeClient(cfg)->Call<ControlRequest, ControlResponse>(
            absl::StrCat("127.0.0.1:", listener.listener_port()), shutdown_req,
            absl::Seconds(10))));
    ASSERT_TRUE(shutdown_resp.success()) << shutdown_resp.message();

    EXPECT_THAT(
        SendPrepare(listener, MakePrepareRequest(kPushUuid, /*num_chunks=*/2)),
        StatusIs(absl::StatusCode::kUnavailable,
                 "WeightSynchronizerListener is stopping"));
    EXPECT_THAT(
        SendStartPush(listener, MakeSwapPushRequest(kPushUuid, "127.0.0.1:1")),
        StatusIs(absl::StatusCode::kUnavailable,
                 "WeightSynchronizerListener is stopping"));
    EXPECT_THAT(SendAwait(listener, MakeAwaitRequest(kPushUuid)),
                StatusIs(absl::StatusCode::kUnavailable,
                         "WeightSynchronizerListener is stopping"));
  }
}

// Captures the request that StartWeightPush hands to PushWeightsResharded()
// instead of pushing it.
class PushCapturingEngine : public WeightSynchronizerBase {
 public:
  PushCapturingEngine()
      : WeightSynchronizerBase(/*num_layers=*/1, /*num_shards=*/2,
                               /*slice_byte_sizes=*/{kSrcShardBytes},
                               /*local_port=*/0, /*parallelism=*/1,
                               /*bind_ip=*/std::nullopt, /*layer_names=*/{},
                               /*auto_h2d=*/false) {}

  absl::Status Init() {
    return InitHostBuffers({kSrcShardBytes}, /*listener_port=*/std::nullopt);
  }

  absl::Status PushWeightsResharded(
      const StartTransferRequest& request) override {
    absl::MutexLock lock(mu_);
    pushed_ = request;
    return absl::OkStatus();
  }

  StartTransferRequest pushed() const {
    absl::MutexLock lock(mu_);
    return pushed_;
  }

 private:
  mutable absl::Mutex mu_;
  StartTransferRequest pushed_ ABSL_GUARDED_BY(mu_);
};

TEST(WeightSynchronizerListenerTest, StartWeightPushForwardsItsFieldsToPush) {
  PushCapturingEngine engine;
  ABSL_ASSERT_OK(engine.Init());
  WeightSynchronizerListener listener(&engine, /*listener_port=*/0);
  StartWeightPushRequest req = MakeSwapPushRequest(kPushUuid, kPeerA);
  req.set_skip_d2h(true);
  req.set_host_tiling_mode(tpu_sync::rpc::HOST_TILING_MODE_PRE_TILED);
  (*req.mutable_skip_tiling())[0] = true;
  req.set_parallelism(3);
  req.set_req_id("push-7");
  (*req.mutable_coordinated()->mutable_peer_control_endpoints())[kPeerA] =
      kEndpoint1;

  ABSL_ASSERT_OK(SendStartPush(listener, req));
  const StartTransferRequest pushed = engine.pushed();
  EXPECT_TRUE(pushed.is_sender());
  EXPECT_EQ(pushed.uuid(), kPushUuid);
  EXPECT_EQ(pushed.shard_push_schedules().size(), 2);
  EXPECT_TRUE(pushed.skip_d2h());
  EXPECT_EQ(pushed.host_tiling_mode(),
            tpu_sync::rpc::HOST_TILING_MODE_PRE_TILED);
  EXPECT_THAT(pushed.skip_tiling(), UnorderedElementsAre(Pair(0, true)));
  EXPECT_EQ(pushed.parallelism(), 3);
  EXPECT_EQ(pushed.req_id(), "push-7");
  EXPECT_THAT(pushed.peer_control_endpoints(),
              UnorderedElementsAre(Pair(kPeerA, kEndpoint1)));
}

TEST(WeightSynchronizerListenerTest,
     StartWeightPushHandlesModesVersionAndTimeout) {
  PushCapturingEngine engine;
  ABSL_ASSERT_OK(engine.Init());
  WeightSynchronizerListener listener(&engine, /*listener_port=*/0);

  StartWeightPushRequest no_mode = MakeSwapPushRequest(kPushUuid, kPeerA);
  no_mode.clear_mode();
  EXPECT_THAT(
      SendStartPush(listener, no_mode),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("no mode")));
  // Direct mode accepts default (unset) and explicit versions before its stub.
  StartWeightPushRequest direct = MakeDirectPushRequest(kPushUuid);
  direct.clear_version();
  EXPECT_THAT(
      SendStartPush(listener, direct),
      StatusIs(absl::StatusCode::kUnimplemented,
               HasSubstr("(uuid=4242) sets mode direct; direct pushes are not "
                         "implemented yet")));
  direct.mutable_version()->set_tag("v7");
  EXPECT_THAT(
      SendStartPush(listener, direct),
      StatusIs(absl::StatusCode::kUnimplemented,
               HasSubstr("(uuid=4242) sets mode direct; direct pushes are not "
                         "implemented yet")));
  StartWeightPushRequest overlong = MakeSwapPushRequest(kPushUuid, kPeerA);
  overlong.mutable_version()->set_tag(
      std::string(kMaxWeightVersionBytes + 1, 'x'));
  EXPECT_THAT(SendStartPush(listener, overlong),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("version has 257 bytes, more than "
                                 "kMaxWeightVersionBytes=256")));
  EXPECT_EQ(engine.pushed().uuid(), 0);

  // Coordinated pushes accept default version 0 and ignore valid version and
  // timeout_ms for now, forwarding straight to PushWeightsResharded().
  StartWeightPushRequest versioned_and_bounded =
      MakeSwapPushRequest(kPushUuid, kPeerA);
  versioned_and_bounded.mutable_version()->set_tag("v7");
  versioned_and_bounded.set_timeout_ms(1000);
  ABSL_ASSERT_OK(SendStartPush(listener, versioned_and_bounded));
  EXPECT_EQ(engine.pushed().uuid(), kPushUuid);

  ABSL_ASSERT_OK(
      SendStartPush(listener, MakeSwapPushRequest(kPushUuid + 1, kPeerA)));
  EXPECT_EQ(engine.pushed().uuid(), kPushUuid + 1);
}

TEST(WeightSynchronizerListenerTest, StartWeightPushValidatesBeforeItsStubs) {
  PushCapturingEngine engine;
  ABSL_ASSERT_OK(engine.Init());
  WeightSynchronizerListener listener(&engine, /*listener_port=*/0);
  constexpr int64_t kHourMs = 60 * 60 * 1000;

  StartWeightPushRequest direct = MakeDirectPushRequest(kPushUuid);
  direct.set_target_incarnation_id(engine.incarnation_id() + 1);
  EXPECT_THAT(SendStartPush(listener, direct),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("targets incarnation_id")));
  StartWeightPushRequest versioned = MakeSwapPushRequest(kPushUuid, kPeerA);
  versioned.mutable_version()->set_tag("v7");
  (*versioned.mutable_coordinated()->mutable_shard_push_schedules())[1]
      .mutable_entries(0)
      ->clear_layer_idx();
  EXPECT_THAT(
      SendStartPush(listener, versioned),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("layer_idx")));
  // Out-of-range timeouts are invalid.
  StartWeightPushRequest bounded = MakeSwapPushRequest(kPushUuid, kPeerA);
  bounded.mutable_version()->set_tag("v7");
  bounded.set_timeout_ms(-1);
  EXPECT_THAT(SendStartPush(listener, bounded),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("(uuid=4242) timeout_ms must be in [0, 1h]; "
                                 "got -1")));
  bounded.set_timeout_ms(kHourMs + 1);
  EXPECT_THAT(SendStartPush(listener, bounded),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("(uuid=4242) timeout_ms must be in [0, 1h]; "
                                 "got 3600001")));
  // An overlong version is rejected even when timeout_ms is at its upper bound.
  bounded.set_timeout_ms(kHourMs);
  bounded.mutable_version()->set_tag(
      std::string(kMaxWeightVersionBytes + 1, 'x'));
  EXPECT_THAT(SendStartPush(listener, bounded),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("kMaxWeightVersionBytes=256")));
  // Out-of-range direct push receive deadlines are invalid before mode direct's
  // stub.
  StartWeightPushRequest direct_deadline = MakeDirectPushRequest(kPushUuid);
  direct_deadline.mutable_direct()->set_receive_timeout_ms(-1);
  EXPECT_THAT(
      SendStartPush(listener, direct_deadline),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("(uuid=4242) direct.receive_timeout_ms must be in "
                         "[0, 1h]; got -1")));
  direct_deadline.mutable_direct()->set_receive_timeout_ms(kHourMs + 1);
  EXPECT_THAT(
      SendStartPush(listener, direct_deadline),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("(uuid=4242) direct.receive_timeout_ms must be "
                         "in [0, 1h]; got 3600001")));
  direct_deadline.mutable_direct()->set_receive_timeout_ms(kHourMs);
  EXPECT_THAT(SendStartPush(listener, direct_deadline),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("sets mode direct; direct pushes are not "
                                 "implemented yet")));
  EXPECT_EQ(engine.pushed().uuid(), 0);

  // At the upper bound (1h), a coordinated push succeeds (timeout_ms ignored).
  bounded.clear_version();
  ABSL_ASSERT_OK(SendStartPush(listener, bounded));
  EXPECT_EQ(engine.pushed().uuid(), kPushUuid);
}

TEST(WeightSynchronizerListenerTest,
     StartWeightPushValidatesDirectPushesBeforeTheirStub) {
  PushCapturingEngine engine;
  ABSL_ASSERT_OK(engine.Init());
  WeightSynchronizerListener listener(&engine, /*listener_port=*/0);

  // A valid direct push reaches the stub of mode `direct`. Each request below
  // breaks one rule of it and gets InvalidArgument instead, so every check
  // runs before the stub.
  EXPECT_THAT(SendStartPush(listener, MakeDirectPushRequest(kPushUuid)),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("(uuid=4242) sets mode direct; direct pushes "
                                 "are not implemented yet")));
  StartWeightPushRequest no_sender = MakeDirectPushRequest(kPushUuid);
  no_sender.mutable_direct()->clear_sender();
  EXPECT_THAT(SendStartPush(listener, no_sender),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("(uuid=4242) sets no direct.sender")));
  StartWeightPushRequest reserved = MakeDirectPushRequest(kPushUuid);
  reserved.mutable_direct()->set_sender("raiden/pull");
  EXPECT_THAT(SendStartPush(listener, reserved),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("sets direct.sender 'raiden/pull'; ids "
                                 "starting with raiden/ are reserved")));
  StartWeightPushRequest no_destinations = MakeDirectPushRequest(kPushUuid);
  no_destinations.mutable_direct()->clear_destinations();
  EXPECT_THAT(SendStartPush(listener, no_destinations),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("sets no direct.destinations")));
  StartWeightPushRequest no_endpoint = MakeDirectPushRequest(kPushUuid);
  no_endpoint.mutable_direct()
      ->mutable_destinations(1)
      ->clear_listener_endpoint();
  EXPECT_THAT(
      SendStartPush(listener, no_endpoint),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("sets no direct.destinations[1].listener_endpoint")));
  StartWeightPushRequest no_plan = MakeDirectPushRequest(kPushUuid);
  no_plan.mutable_direct()->mutable_destinations(1)->clear_plan();
  EXPECT_THAT(SendStartPush(listener, no_plan),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("sets no direct.destinations[1].plan")));
  StartWeightPushRequest unexpected = MakeDirectPushRequest(kPushUuid);
  unexpected.mutable_direct()->mutable_destinations(1)->set_expected_senders(
      0, "trainer/1");
  EXPECT_THAT(SendStartPush(listener, unexpected),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("sets direct.destinations[1].expected_senders "
                                 "to [trainer/1], which lacks "
                                 "direct.sender 'trainer/0'")));
  // The receive deadline must be at least the push deadline.
  StartWeightPushRequest deadlines = MakeDirectPushRequest(kPushUuid);
  deadlines.set_timeout_ms(1000);
  deadlines.mutable_direct()->set_receive_timeout_ms(999);
  EXPECT_THAT(SendStartPush(listener, deadlines),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("sets direct.receive_timeout_ms=999, less "
                                 "than timeout_ms=1000")));
  deadlines.mutable_direct()->set_receive_timeout_ms(1000);
  EXPECT_THAT(SendStartPush(listener, deadlines),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("sets mode direct; direct pushes are not "
                                 "implemented yet")));
  EXPECT_EQ(engine.pushed().uuid(), 0);
}

TEST(WeightSynchronizerListenerTest,
     StartWeightPushNamesDestinationsWithoutPeerControlEndpoints) {
  absl::FlagSaver flag_saver;
  absl::SetFlag(&FLAGS_peregrine_enable_psp_tcp, true);
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> src,
      CreateShardedCpuEngine(/*num_shards=*/2, kSrcShardBytes));
  ASSERT_TRUE(src->psp_tcp_required());
  // A TCP listener cannot serve PeregrineService, which PSP-TCP requires.
  WeightSynchronizerListener listener(src.get(), /*listener_port=*/0,
                                      ControlPipeBackendType::kGrpc);
  StartWeightPushRequest push = MakeSwapPushRequest(kPushUuid, kPeerA);
  (*push.mutable_coordinated()->mutable_shard_push_schedules())[1]
      .mutable_entries(0)
      ->set_dst_peers(0, kPeerB);
  (*push.mutable_coordinated()->mutable_peer_control_endpoints())[kPeerA] =
      kEndpoint1;

  // Fails before anything is sent, naming only the destination without an
  // endpoint.
  EXPECT_THAT(SendStartPush(listener, push),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       AllOf(HasSubstr("peer_control_endpoints"),
                             HasSubstr(kPeerB), Not(HasSubstr(kPeerA)))));
}

TEST(WeightSynchronizerListenerTest, PrepareWeightReceiveReturnsIncarnationId) {
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> engine,
      CreateShardedCpuEngine(/*num_shards=*/1, 2 * kSrcShardBytes));
  WeightSynchronizerListener listener(engine.get(), /*listener_port=*/0);

  TF_ASSERT_OK_AND_ASSIGN(
      PrepareWeightReceiveResponse resp,
      SendPrepareResponse(listener,
                          MakePrepareRequest(kPushUuid, /*num_chunks=*/2)));
  EXPECT_GT(resp.incarnation_id(), 0);
  EXPECT_EQ(resp.incarnation_id(), engine->incarnation_id());
  EXPECT_TRUE(resp.data_endpoints().empty());
  EXPECT_TRUE(resp.shards().empty());
}

TEST(WeightSynchronizerListenerTest,
     AwaitWeightReceiveChecksIncarnationAndUnknownUuid) {
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> engine,
      CreateShardedCpuEngine(/*num_shards=*/1, 2 * kSrcShardBytes));
  WeightSynchronizerListener listener(engine.get(), /*listener_port=*/0);

  AwaitWeightReceiveRequest req = MakeAwaitRequest(kPushUuid);
  EXPECT_THAT(SendAwait(listener, req),
              StatusIs(absl::StatusCode::kNotFound, HasSubstr("uuid=4242")));
  req.set_target_incarnation_id(engine->incarnation_id() + 1);
  EXPECT_THAT(SendAwait(listener, req),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("AwaitWeightReceive (uuid=4242) targets "
                                 "incarnation_id=")));
  req.set_target_incarnation_id(engine->incarnation_id());
  EXPECT_THAT(SendAwait(listener, req),
              StatusIs(absl::StatusCode::kNotFound, HasSubstr("uuid=4242")));
}

TEST(WeightSynchronizerListenerTest, AwaitWeightReceiveValidatesInputs) {
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> engine,
      CreateShardedCpuEngine(/*num_shards=*/1, 2 * kSrcShardBytes));
  WeightSynchronizerListener listener(engine.get(), /*listener_port=*/0);
  constexpr int64_t kHourMs = 60 * 60 * 1000;

  EXPECT_THAT(SendAwait(listener, MakeAwaitRequest(/*uuid=*/0)),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("AwaitWeightReceive requires a positive "
                                 "uuid; got 0")));
  AwaitWeightReceiveRequest req = MakeAwaitRequest(kPushUuid);
  // Unset version maps to default version 0 and reaches AwaitVersionedReceive.
  req.clear_version();
  EXPECT_THAT(SendAwait(listener, req),
              StatusIs(absl::StatusCode::kNotFound, HasSubstr("uuid=4242")));
  req.mutable_version()->set_tag(std::string(kMaxWeightVersionBytes + 1, 'x'));
  EXPECT_THAT(SendAwait(listener, req),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("version has 257 bytes, more than "
                                 "kMaxWeightVersionBytes=256")));
  req.mutable_version()->set_tag(std::string(kMaxWeightVersionBytes, 'x'));
  req.set_timeout_ms(0);
  EXPECT_THAT(SendAwait(listener, req),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("(uuid=4242) timeout_ms must be in (0, 1h]; "
                                 "got 0")));
  req.set_timeout_ms(-1);
  EXPECT_THAT(SendAwait(listener, req),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("(uuid=4242) timeout_ms must be in (0, 1h]; "
                                 "got -1")));
  req.set_timeout_ms(kHourMs + 1);
  EXPECT_THAT(SendAwait(listener, req),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("(uuid=4242) timeout_ms must be in (0, 1h]; "
                                 "got 3600001")));
  // At the bounds (a 256-byte version, 1 h), validation passes and reaches
  // AwaitVersionedReceive (NotFound for an unknown uuid).
  req.set_timeout_ms(kHourMs);
  EXPECT_THAT(SendAwait(listener, req),
              StatusIs(absl::StatusCode::kNotFound, HasSubstr("uuid=4242")));
  // The incarnation is checked before uuid, version and timeout_ms.
  AwaitWeightReceiveRequest wrong_incarnation;
  wrong_incarnation.set_target_incarnation_id(engine->incarnation_id() + 1);
  EXPECT_THAT(SendAwait(listener, wrong_incarnation),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("targets incarnation_id")));
}

TEST(WeightSynchronizerListenerTest,
     AwaitWeightReceiveReportsPendingThenCommittedAndRejectsWrongVersion) {
  for (ControlPipeBackendType backend :
       {ControlPipeBackendType::kGrpc, ControlPipeBackendType::kTcp}) {
    SCOPED_TRACE(ControlPipeBackendTypeName(backend));
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<WeightSynchronizerBase> src,
        CreateShardedCpuEngine(/*num_shards=*/2, kSrcShardBytes));
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<WeightSynchronizerBase> dst,
        CreateShardedCpuEngine(/*num_shards=*/1, 2 * kSrcShardBytes));
    ASSERT_TRUE(dst->local_port().has_value());
    ABSL_ASSERT_OK(FillSourceShards(*src));
    WeightSynchronizerListener src_listener(src.get(), /*listener_port=*/0,
                                            backend);
    WeightSynchronizerListener dst_listener(dst.get(), /*listener_port=*/0,
                                            backend);
    const std::string dst_peer = absl::StrCat("127.0.0.1:", *dst->local_port());

    const PrepareWeightReceiveRequest prep_v7 =
        MakePrepareRequest(kPushUuid, /*num_chunks=*/2);
    ABSL_ASSERT_OK(SendPrepare(dst_listener, prep_v7));

    AwaitWeightReceiveRequest short_await = MakeAwaitRequest(kPushUuid);
    short_await.set_timeout_ms(50);
    TF_ASSERT_OK_AND_ASSIGN(AwaitWeightReceiveResponse pending,
                         SendAwaitResponse(dst_listener, short_await));
    EXPECT_EQ(pending.state(), AwaitWeightReceiveResponse::STATE_PENDING);
    EXPECT_FALSE(pending.has_committed_version());

    AwaitWeightReceiveRequest wrong_ver = MakeAwaitRequest(kPushUuid);
    wrong_ver.mutable_version()->set_tag("v8");
    EXPECT_THAT(
        SendAwait(dst_listener, wrong_ver),
        StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("version")));

    ABSL_ASSERT_OK(
        SendStartPush(src_listener, MakeSwapPushRequest(kPushUuid, dst_peer)));
    TF_ASSERT_OK_AND_ASSIGN(
        AwaitWeightReceiveResponse committed,
        SendAwaitResponse(dst_listener, MakeAwaitRequest(kPushUuid)));
    EXPECT_EQ(committed.state(), AwaitWeightReceiveResponse::STATE_COMMITTED);
    EXPECT_TRUE(committed.has_committed_version());
    EXPECT_EQ(committed.committed_version().tag(), "v7");

    EXPECT_THAT(SendPrepare(dst_listener, prep_v7),
                StatusIs(absl::StatusCode::kFailedPrecondition,
                         HasSubstr("already committed")));

    // Default (unset) version commits with an empty tag.
    constexpr int64_t kDefaultUuid = kPushUuid + 1;
    PrepareWeightReceiveRequest prep_default =
        MakePrepareRequest(kDefaultUuid, /*num_chunks=*/2);
    prep_default.clear_version();
    ABSL_ASSERT_OK(SendPrepare(dst_listener, prep_default));
    ABSL_ASSERT_OK(SendStartPush(src_listener,
                                 MakeSwapPushRequest(kDefaultUuid, dst_peer)));
    AwaitWeightReceiveRequest await_default = MakeAwaitRequest(kDefaultUuid);
    await_default.clear_version();
    TF_ASSERT_OK_AND_ASSIGN(AwaitWeightReceiveResponse default_committed,
                         SendAwaitResponse(dst_listener, await_default));
    EXPECT_EQ(default_committed.state(),
              AwaitWeightReceiveResponse::STATE_COMMITTED);
    EXPECT_TRUE(default_committed.has_committed_version());
    EXPECT_TRUE(default_committed.committed_version().tag().empty());
  }
}

TEST(WeightSynchronizerListenerTest,
     PrepareWeightReceiveTimeoutAndSupersedePropagateToAwait) {
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> src,
      CreateShardedCpuEngine(/*num_shards=*/2, kSrcShardBytes));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> dst,
      CreateShardedCpuEngine(/*num_shards=*/1, 2 * kSrcShardBytes));
  ASSERT_TRUE(dst->local_port().has_value());
  ABSL_ASSERT_OK(FillSourceShards(*src));
  // Pin gRPC explicitly: Case 3 exercises ControlContext::deadline propagation,
  // which TcpControlPipeServer does not populate.
  WeightSynchronizerListener src_listener(src.get(), /*listener_port=*/0,
                                          ControlPipeBackendType::kGrpc);
  WeightSynchronizerListener dst_listener(dst.get(), /*listener_port=*/0,
                                          ControlPipeBackendType::kGrpc);
  const std::string dst_peer = absl::StrCat("127.0.0.1:", *dst->local_port());
  const std::string dst_endpoint =
      absl::StrCat("127.0.0.1:", dst_listener.listener_port());
  ControlPipeConfig client_cfg;
  client_cfg.backend_type = ControlPipeBackendType::kGrpc;
  std::unique_ptr<ControlPipeClient> dst_client =
      CreateControlPipeClient(client_cfg);
  auto prepare_dst = [&](const PrepareWeightReceiveRequest& req) {
    return dst_client
        ->Call<PrepareWeightReceiveRequest, PrepareWeightReceiveResponse>(
            dst_endpoint, req, absl::Seconds(10))
        .status();
  };
  auto await_dst = [&](const AwaitWeightReceiveRequest& req,
                       absl::Duration rpc_timeout = absl::Seconds(20)) {
    return dst_client
        ->Call<AwaitWeightReceiveRequest, AwaitWeightReceiveResponse>(
            dst_endpoint, req, rpc_timeout);
  };

  // Case 1: receive_timeout_ms expires without a push -> DeadlineExceeded.
  PrepareWeightReceiveRequest timed =
      MakePrepareRequest(kPushUuid, /*num_chunks=*/2);
  timed.set_receive_timeout_ms(50);
  ABSL_ASSERT_OK(prepare_dst(timed));
  AwaitWeightReceiveRequest await_timed = MakeAwaitRequest(kPushUuid);
  await_timed.set_timeout_ms(10000);
  const absl::Time timeout_start = absl::Now();
  EXPECT_THAT(
      await_dst(await_timed),
      StatusIs(absl::StatusCode::kDeadlineExceeded, HasSubstr("timed out")));
  EXPECT_LT(absl::Now() - timeout_start, absl::Seconds(5));

  // Case 2: newer prepare supersedes older receive -> Aborted for A, pending
  // then committed for B.
  constexpr int64_t kUuidA = kPushUuid + 1;
  constexpr int64_t kUuidB = kPushUuid + 2;
  PrepareWeightReceiveRequest prep_a =
      MakePrepareRequest(kUuidA, /*num_chunks=*/2);
  prep_a.mutable_version()->set_tag("vA");
  PrepareWeightReceiveRequest prep_b =
      MakePrepareRequest(kUuidB, /*num_chunks=*/2);
  prep_b.mutable_version()->set_tag("vB");
  ABSL_ASSERT_OK(prepare_dst(prep_a));
  ABSL_ASSERT_OK(prepare_dst(prep_b));

  AwaitWeightReceiveRequest await_a = MakeAwaitRequest(kUuidA);
  await_a.mutable_version()->set_tag("vA");
  EXPECT_THAT(await_dst(await_a),
              StatusIs(absl::StatusCode::kAborted,
                       HasSubstr("Replaced by newer receive")));

  AwaitWeightReceiveRequest await_b = MakeAwaitRequest(kUuidB);
  await_b.mutable_version()->set_tag("vB");
  await_b.set_timeout_ms(50);
  TF_ASSERT_OK_AND_ASSIGN(AwaitWeightReceiveResponse b_pending,
                       await_dst(await_b));
  EXPECT_EQ(b_pending.state(), AwaitWeightReceiveResponse::STATE_PENDING);
  ABSL_ASSERT_OK(
      SendStartPush(src_listener, MakeSwapPushRequest(kUuidB, dst_peer)));
  await_b.set_timeout_ms(1000);
  TF_ASSERT_OK_AND_ASSIGN(AwaitWeightReceiveResponse b_committed,
                       await_dst(await_b));
  EXPECT_EQ(b_committed.state(), AwaitWeightReceiveResponse::STATE_COMMITTED);
  EXPECT_EQ(b_committed.committed_version().tag(), "vB");

  // Case 3: RPC deadline shorter than req.timeout_ms unblocks the server
  // handler on ctx.deadline while the listener remains active.
  constexpr int64_t kUuidC = kPushUuid + 3;
  ABSL_ASSERT_OK(prepare_dst(MakePrepareRequest(kUuidC, /*num_chunks=*/2)));
  AwaitWeightReceiveRequest await_c = MakeAwaitRequest(kUuidC);
  await_c.set_timeout_ms(60000);
  const size_t entries_before = ListenerPeer::AwaitLoopEntries(dst_listener);
  const absl::Time rpc_start = absl::Now();
  EXPECT_THAT(await_dst(await_c, /*rpc_timeout=*/absl::Milliseconds(200)),
              StatusIs(absl::StatusCode::kDeadlineExceeded));
  EXPECT_LT(absl::Now() - rpc_start, absl::Seconds(5));
  ASSERT_TRUE(dst_listener.is_active());
  ASSERT_TRUE(ListenerPeer::WaitForAwaitEntries(
      dst_listener, entries_before + 1, absl::Seconds(5)));
  ASSERT_TRUE(
      ListenerPeer::WaitForNoInFlightAwaits(dst_listener, absl::Seconds(5)));

  ControlContext short_ctx;
  short_ctx.backend_type = ControlPipeBackendType::kGrpc;
  short_ctx.deadline = absl::Now() + absl::Milliseconds(50);
  EXPECT_THAT(
      ListenerPeer::HandleAwait(dst_listener, short_ctx, await_c),
      StatusIs(absl::StatusCode::kDeadlineExceeded,
               HasSubstr("RPC deadline exceeded while waiting for commit")));
}

TEST(WeightSynchronizerListenerTest,
     ShutdownUnblocksInFlightAwaitWeightReceive) {
  for (ControlPipeBackendType backend :
       {ControlPipeBackendType::kGrpc, ControlPipeBackendType::kTcp}) {
    SCOPED_TRACE(ControlPipeBackendTypeName(backend));
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<WeightSynchronizerBase> engine,
        CreateShardedCpuEngine(/*num_shards=*/1, 2 * kSrcShardBytes));
    WeightSynchronizerListener listener(engine.get(), /*listener_port=*/0,
                                        backend);
    ControlPipeConfig cfg;
    cfg.backend_type = backend;
    std::unique_ptr<ControlPipeClient> client = CreateControlPipeClient(cfg);
    const std::string endpoint =
        absl::StrCat("127.0.0.1:", listener.listener_port());

    // Prepare over the same client first so the channel/connection is ready
    // before launching the long-poll AwaitWeightReceive.
    ABSL_ASSERT_OK(
        (client
             ->Call<PrepareWeightReceiveRequest, PrepareWeightReceiveResponse>(
                 endpoint, MakePrepareRequest(kPushUuid, /*num_chunks=*/2),
                 absl::Seconds(10))
             .status()));

    AwaitWeightReceiveRequest req = MakeAwaitRequest(kPushUuid);
    req.set_timeout_ms(60000);
    std::future<absl::StatusOr<AwaitWeightReceiveResponse>> await_future =
        std::async(std::launch::async, [&] {
          return client
              ->Call<AwaitWeightReceiveRequest, AwaitWeightReceiveResponse>(
                  endpoint, req, absl::Seconds(30));
        });
    absl::Cleanup stop_listener = [&] { listener.Shutdown(); };

    ASSERT_TRUE(
        ListenerPeer::WaitForInFlightAwait(listener, absl::Seconds(10)));
    const absl::Time shutdown_start = absl::Now();
    std::move(stop_listener).Invoke();
    EXPECT_LT(absl::Now() - shutdown_start, absl::Seconds(5));
    EXPECT_THAT(await_future.get(),
                StatusIs(absl::StatusCode::kUnavailable,
                         "WeightSynchronizerListener is stopping"));
    EXPECT_LT(absl::Now() - shutdown_start, absl::Seconds(5));
  }
}

ControlPipeConfig GrpcClientConfig() {
  ControlPipeConfig cfg;
  cfg.backend_type = ControlPipeBackendType::kGrpc;
  return cfg;
}

// Sends |request| to PeregrineService over |channel|.
grpc::Status CallPeregrine(const std::shared_ptr<grpc::Channel>& channel,
                           const ReqMsg& request) {
  std::unique_ptr<PeregrineService::Stub> stub =
      PeregrineService::NewStub(channel);
  grpc::ClientContext ctx;
  RespMsg response;
  return stub->ProcessUnary(&ctx, request, &response);
}

// A PSP-TCP request without a token. The transport's PeregrineService rejects
// it during validation, before it reaches the transport.
ReqMsg PspTcpRequestWithoutToken() {
  ReqMsg request;
  request.mutable_psp_tcp_req();
  return request;
}

// A PSP-TCP request that passes every validation of the transport's
// PeregrineService, so it is handed to the transport.
ReqMsg ValidPspTcpRequest() {
  ReqMsg request;
  PspToken* psp = request.mutable_psp_tcp_req()->mutable_psp();
  psp->set_spi(7);
  psp->set_gen(1);
  psp->set_key(std::string(16, 'k'));
  request.mutable_psp_tcp_req()->mutable_peer_target()->set_ip_port(
      "127.0.0.1:56789");
  return request;
}

TEST(WeightSynchronizerListenerTest,
     GrpcListenerServesControlRequestAndPeregrineOnOneChannel) {
  ASSERT_FALSE(absl::GetFlag(FLAGS_peregrine_enable_psp_tcp));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> engine_ptr,
      WeightSynchronizerBase::Create(
          /*num_layers=*/1, /*num_shards=*/1, /*slice_byte_size=*/128,
          /*local_port=*/0, /*host_blocks_to_allocate=*/std::nullopt,
          /*parallelism=*/1, /*listener_port=*/std::nullopt));
  EXPECT_FALSE(engine_ptr->psp_tcp_required());
  WeightSynchronizerListener listener(engine_ptr.get(), /*listener_port=*/0);
  ASSERT_EQ(listener.backend_type(), ControlPipeBackendType::kGrpc);
  const std::string endpoint =
      absl::StrCat("127.0.0.1:", listener.listener_port());

  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> dst_engine_ptr,
      WeightSynchronizerBase::Create(
          /*num_layers=*/1, /*num_shards=*/1, /*slice_byte_size=*/128,
          /*local_port=*/0, /*host_blocks_to_allocate=*/1,
          /*parallelism=*/1, /*listener_port=*/std::nullopt));
  ASSERT_TRUE(dst_engine_ptr->local_port().has_value());

  GrpcControlPipeClient client(GrpcClientConfig());
  ControlRequest req;
  req.set_command(ControlRequest::COMMAND_START_TRANSFER);
  req.add_peers(absl::StrCat("127.0.0.1:", *dst_engine_ptr->local_port()));
  TF_ASSERT_OK_AND_ASSIGN(ControlResponse resp,
                       (client.Call<ControlRequest, ControlResponse>(
                           endpoint, req, absl::Seconds(10))));
  EXPECT_TRUE(resp.success()) << resp.message();

  // The channel the control request just used.
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<grpc::Channel> channel,
                       client.GetOrCreateChannel(endpoint));
  EXPECT_EQ(client.TEST_CachedStubCount(), 1);

  // Answered by the transport's service: its own validation message.
  grpc::Status no_token_status =
      CallPeregrine(channel, PspTcpRequestWithoutToken());
  EXPECT_EQ(no_token_status.error_code(), grpc::StatusCode::INVALID_ARGUMENT);
  EXPECT_THAT(no_token_status.error_message(),
              HasSubstr("psp token must be present"));

  // A valid request goes through the service into this engine's transport,
  // which refuses it because PSP-TCP is off. Only the transport produces this
  // message.
  grpc::Status valid_status = CallPeregrine(channel, ValidPspTcpRequest());
  EXPECT_EQ(valid_status.error_code(), grpc::StatusCode::INVALID_ARGUMENT);
  EXPECT_THAT(valid_status.error_message(),
              HasSubstr("PSP is not enabled in transport"));
  EXPECT_EQ(client.TEST_CachedStubCount(), 1);
}

TEST(WeightSynchronizerListenerTest,
     GrpcListenerServesPeregrineWhenPspTcpRequired) {
  absl::SetFlag(&FLAGS_peregrine_enable_psp_tcp, true);
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> engine_ptr,
      WeightSynchronizerBase::Create(
          /*num_layers=*/1, /*num_shards=*/1, /*slice_byte_size=*/128,
          /*local_port=*/0, /*host_blocks_to_allocate=*/std::nullopt,
          /*parallelism=*/1, /*listener_port=*/std::nullopt));
  ASSERT_TRUE(engine_ptr->psp_tcp_required());
  WeightSynchronizerListener listener(engine_ptr.get(), /*listener_port=*/0);
  ASSERT_EQ(listener.backend_type(), ControlPipeBackendType::kGrpc);

  GrpcControlPipeClient client(GrpcClientConfig());
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<grpc::Channel> channel,
                       client.GetOrCreateChannel(absl::StrCat(
                           "127.0.0.1:", listener.listener_port())));

  // The service's own validation answers; an unserved service would return
  // UNIMPLEMENTED. No key exchange is attempted here.
  grpc::Status status = CallPeregrine(channel, PspTcpRequestWithoutToken());
  EXPECT_EQ(status.error_code(), grpc::StatusCode::INVALID_ARGUMENT);
  EXPECT_THAT(status.error_message(), HasSubstr("psp token must be present"));
}

// Builds a PSP-TCP engine and a TCP-backend listener on it.
void ConstructTcpListenerWithPspTcpRequired() {
  absl::SetFlag(&FLAGS_peregrine_enable_psp_tcp, true);
  absl::StatusOr<std::unique_ptr<WeightSynchronizerBase>> engine =
      WeightSynchronizerBase::Create(
          /*num_layers=*/1, /*num_shards=*/1, /*slice_byte_size=*/128,
          /*local_port=*/0, /*host_blocks_to_allocate=*/std::nullopt,
          /*parallelism=*/1, /*listener_port=*/std::nullopt);
  // Exit cleanly if the engine cannot be built, so that only the listener's
  // own check can satisfy the death expectation.
  if (!engine.ok()) {
    return;
  }
  WeightSynchronizerListener listener(engine->get(), /*listener_port=*/0,
                                      ControlPipeBackendType::kTcp);
}

// The flag-off counterpart is PushWeightsCommandTcpLegacySuccess: a TCP
// listener starts without the service when PSP-TCP is not required.
TEST(WeightSynchronizerListenerDeathTest, TcpListenerDiesWhenPspTcpRequired) {
  EXPECT_DEATH(ConstructTcpListenerWithPspTcpRequired(),
               "PSP-TCP is required but the listener backend 'tcp' cannot "
               "serve PeregrineService");
}

// The assertions below show that the teardown sequence ran: shutdown command,
// then engine destruction with a listener that served PeregrineService. They
// do not show the lifetime property itself (no handler runs against a
// destroyed transport); that is checked only when this test runs under ASan
// and TSan.
TEST(WeightSynchronizerListenerTest,
     EngineOwnedListenerTearsDownAfterShutdownCommand) {
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightSynchronizerBase> engine,
      WeightSynchronizerBase::Create(
          /*num_layers=*/1, /*num_shards=*/1, /*slice_byte_size=*/128,
          /*local_port=*/0, /*host_blocks_to_allocate=*/std::nullopt,
          /*parallelism=*/1, /*listener_port=*/0));
  ASSERT_TRUE(engine->listener_port().has_value());
  ASSERT_TRUE(engine->is_listener_active());
  const std::string endpoint =
      absl::StrCat("127.0.0.1:", *engine->listener_port());

  GrpcControlPipeClient client(GrpcClientConfig());
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<grpc::Channel> channel,
                       client.GetOrCreateChannel(endpoint));

  // The engine-owned listener serves the transport's PeregrineService.
  grpc::Status served_status =
      CallPeregrine(channel, PspTcpRequestWithoutToken());
  EXPECT_EQ(served_status.error_code(), grpc::StatusCode::INVALID_ARGUMENT);
  EXPECT_THAT(served_status.error_message(),
              HasSubstr("psp token must be present"));

  ControlRequest shutdown_req;
  shutdown_req.set_command(ControlRequest::COMMAND_SHUTDOWN);
  TF_ASSERT_OK_AND_ASSIGN(ControlResponse shutdown_resp,
                       (client.Call<ControlRequest, ControlResponse>(
                           endpoint, shutdown_req, absl::Seconds(10))));
  EXPECT_TRUE(shutdown_resp.success()) << shutdown_resp.message();
  EXPECT_FALSE(engine->is_listener_active());

  engine.reset();

  // Nothing answers on the old channel once the engine is gone.
  grpc::Status after_status =
      CallPeregrine(channel, PspTcpRequestWithoutToken());
  EXPECT_EQ(after_status.error_code(), grpc::StatusCode::UNAVAILABLE)
      << after_status.error_message();
}

// Creates a CPU-only engine with one layer and one shard, and with its own
// listener when |listener_port| is set. Reads --peregrine_enable_psp_tcp.
absl::StatusOr<std::unique_ptr<WeightSynchronizerBase>> CreateCpuEngine(
    std::optional<int> listener_port = std::nullopt) {
  return WeightSynchronizerBase::Create(
      /*num_layers=*/1, /*num_shards=*/1, /*slice_byte_size=*/128,
      /*local_port=*/0, /*host_blocks_to_allocate=*/std::nullopt,
      /*parallelism=*/1, listener_port);
}

// Adds an entry pushing two bytes of layer 0 to shard 0's schedule in
// |request| and returns it for the caller to set its peers.
ShardPushEntryProto* AddPushEntry(StartTransferRequest& request) {
  ShardPushEntryProto* entry =
      (*request.mutable_shard_push_schedules())[0].add_entries();
  entry->set_layer_idx(0);
  entry->set_size_bytes(2);
  return entry;
}

TEST(WeightSynchronizerPspPeerChannelTest,
     RecordsNothingWhenPspTcpNotRequired) {
  ASSERT_FALSE(absl::GetFlag(FLAGS_peregrine_enable_psp_tcp));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> engine,
                       CreateCpuEngine());
  ASSERT_FALSE(engine->psp_tcp_required());
  StartTransferRequest request;
  (*request.mutable_peer_control_endpoints())[kPeerA] = kEndpoint1;

  ABSL_EXPECT_OK(WeightSynchronizerBaseTestPeer::RecordPeerControlEndpoints(
      *engine, {kPeerA}, request));
  EXPECT_EQ(engine->GetPeregrineChannel(kPeerA), nullptr);
  // A peer without an entry is not an error either.
  ABSL_EXPECT_OK(WeightSynchronizerBaseTestPeer::RecordPeerControlEndpoints(
      *engine, {kPeerB}, request));
}

TEST(WeightSynchronizerPspPeerChannelTest, ReturnsChannelForRecordedPeer) {
  absl::SetFlag(&FLAGS_peregrine_enable_psp_tcp, true);
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> engine,
                       CreateCpuEngine());
  ASSERT_TRUE(engine->psp_tcp_required());
  StartTransferRequest request;
  (*request.mutable_peer_control_endpoints())[kPeerA] = kEndpoint1;

  EXPECT_EQ(engine->GetPeregrineChannel(kPeerA), nullptr);
  ASSERT_OK(WeightSynchronizerBaseTestPeer::RecordPeerControlEndpoints(
      *engine, {kPeerA}, request));
  EXPECT_NE(engine->GetPeregrineChannel(kPeerA), nullptr);
}

TEST(WeightSynchronizerPspPeerChannelTest, SharesChannelPerEndpoint) {
  absl::SetFlag(&FLAGS_peregrine_enable_psp_tcp, true);
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> engine,
                       CreateCpuEngine());
  StartTransferRequest request;
  (*request.mutable_peer_control_endpoints())[kPeerA] = kEndpoint1;
  (*request.mutable_peer_control_endpoints())[kPeerB] = kEndpoint1;
  (*request.mutable_peer_control_endpoints())[kPeerC] = kEndpoint2;

  ASSERT_OK(WeightSynchronizerBaseTestPeer::RecordPeerControlEndpoints(
      *engine, {kPeerA, kPeerB, kPeerC}, request));
  std::shared_ptr<grpc::Channel> channel_a =
      engine->GetPeregrineChannel(kPeerA);
  ASSERT_NE(channel_a, nullptr);
  EXPECT_EQ(engine->GetPeregrineChannel(kPeerB), channel_a);
  EXPECT_NE(engine->GetPeregrineChannel(kPeerC), nullptr);
  EXPECT_NE(engine->GetPeregrineChannel(kPeerC), channel_a);
}

TEST(WeightSynchronizerPspPeerChannelTest, NamesEveryPeerMissingFromRequest) {
  absl::SetFlag(&FLAGS_peregrine_enable_psp_tcp, true);
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> engine,
                       CreateCpuEngine());
  StartTransferRequest request;
  (*request.mutable_peer_control_endpoints())[kPeerA] = kEndpoint1;

  EXPECT_THAT(
      WeightSynchronizerBaseTestPeer::RecordPeerControlEndpoints(
          *engine, {kPeerA, kPeerB, kPeerC}, request),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               AllOf(HasSubstr("peer_control_endpoints"), HasSubstr(kPeerB),
                     HasSubstr(kPeerC), Not(HasSubstr(kPeerA)))));
  // Nothing was recorded, not even for the peer that has an entry.
  EXPECT_EQ(engine->GetPeregrineChannel(kPeerA), nullptr);
}

TEST(WeightSynchronizerPspPeerChannelTest, RejectsEmptyEndpoint) {
  absl::SetFlag(&FLAGS_peregrine_enable_psp_tcp, true);
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> engine,
                       CreateCpuEngine());
  StartTransferRequest request;
  (*request.mutable_peer_control_endpoints())[kPeerA] = kEndpoint1;
  (*request.mutable_peer_control_endpoints())[kPeerB] = "";

  EXPECT_THAT(WeightSynchronizerBaseTestPeer::RecordPeerControlEndpoints(
                  *engine, {kPeerA, kPeerB}, request),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       AllOf(HasSubstr(kPeerB), Not(HasSubstr(kPeerA)))));
  EXPECT_EQ(engine->GetPeregrineChannel(kPeerA), nullptr);
}

TEST(WeightSynchronizerPspPeerChannelTest, DoesNotTrustEarlierRequests) {
  absl::SetFlag(&FLAGS_peregrine_enable_psp_tcp, true);
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> engine,
                       CreateCpuEngine());
  StartTransferRequest earlier_request;
  (*earlier_request.mutable_peer_control_endpoints())[kPeerA] = kEndpoint1;
  ASSERT_OK(WeightSynchronizerBaseTestPeer::RecordPeerControlEndpoints(
      *engine, {kPeerA}, earlier_request));
  ASSERT_NE(engine->GetPeregrineChannel(kPeerA), nullptr);

  // The peer is recorded right now, but this request does not map it.
  EXPECT_THAT(
      WeightSynchronizerBaseTestPeer::RecordPeerControlEndpoints(
          *engine, {kPeerA}, StartTransferRequest()),
      StatusIs(absl::StatusCode::kFailedPrecondition, HasSubstr(kPeerA)));
}

TEST(WeightSynchronizerPspPeerChannelTest, LaterRequestReplacesEndpoint) {
  absl::SetFlag(&FLAGS_peregrine_enable_psp_tcp, true);
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> engine,
                       CreateCpuEngine());
  StartTransferRequest earlier_request;
  (*earlier_request.mutable_peer_control_endpoints())[kPeerA] = kEndpoint1;
  StartTransferRequest later_request;
  (*later_request.mutable_peer_control_endpoints())[kPeerA] = kEndpoint2;

  ASSERT_OK(WeightSynchronizerBaseTestPeer::RecordPeerControlEndpoints(
      *engine, {kPeerA}, earlier_request));
  std::shared_ptr<grpc::Channel> earlier_channel =
      engine->GetPeregrineChannel(kPeerA);
  ASSERT_NE(earlier_channel, nullptr);
  ASSERT_OK(WeightSynchronizerBaseTestPeer::RecordPeerControlEndpoints(
      *engine, {kPeerA}, later_request));
  std::shared_ptr<grpc::Channel> later_channel =
      engine->GetPeregrineChannel(kPeerA);
  ASSERT_NE(later_channel, nullptr);
  EXPECT_NE(later_channel, earlier_channel);
}

TEST(WeightSynchronizerPspPeerChannelTest,
     PushWeightsReshardedNamesUnmappedPeersOfItsEntries) {
  absl::SetFlag(&FLAGS_peregrine_enable_psp_tcp, true);
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> engine,
                       CreateCpuEngine());
  StartTransferRequest request;
  request.set_is_sender(true);
  AddPushEntry(request)->add_dst_peers(kPeerA);
  AddPushEntry(request)->set_dst_peer(kPeerB);
  // The engine pushes this entry to dst_peers only, so its dst_peer needs no
  // endpoint.
  ShardPushEntryProto* both_fields_entry = AddPushEntry(request);
  both_fields_entry->add_dst_peers(kPeerC);
  both_fields_entry->set_dst_peer(kPeerD);

  // Every unmapped peer is named, so a peer that is not named is not demanded.
  EXPECT_THAT(engine->PushWeightsResharded(request),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       AllOf(HasSubstr("peer_control_endpoints"),
                             HasSubstr(kPeerA), HasSubstr(kPeerB),
                             HasSubstr(kPeerC), Not(HasSubstr(kPeerD)))));

  (*request.mutable_peer_control_endpoints())[kPeerC] = kEndpoint1;
  EXPECT_THAT(engine->PushWeightsResharded(request),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       AllOf(HasSubstr(kPeerA), HasSubstr(kPeerB),
                             Not(HasSubstr(kPeerC)), Not(HasSubstr(kPeerD)))));
  EXPECT_EQ(engine->GetPeregrineChannel(kPeerC), nullptr);
}

TEST(WeightSynchronizerPspPeerChannelTest,
     ListenerFailsPlanlessSenderRequestNamingUnmappedPeer) {
  absl::SetFlag(&FLAGS_peregrine_enable_psp_tcp, true);
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> engine,
                       CreateCpuEngine(/*listener_port=*/0));
  ASSERT_TRUE(engine->listener_port().has_value());
  ControlRequest req;
  req.set_command(ControlRequest::COMMAND_START_TRANSFER);
  req.add_peers(kPeerA);
  req.add_peers(kPeerB);
  StartTransferRequest* start_req = req.mutable_start_transfer_request();
  start_req->set_is_sender(true);
  (*start_req->mutable_peer_control_endpoints())[kPeerA] = kEndpoint1;

  GrpcControlPipeClient client(GrpcClientConfig());
  TF_ASSERT_OK_AND_ASSIGN(ControlResponse resp,
                       (client.Call<ControlRequest, ControlResponse>(
                           absl::StrCat("127.0.0.1:", *engine->listener_port()),
                           req, absl::Seconds(10))));
  EXPECT_FALSE(resp.success());
  EXPECT_THAT(resp.message(), AllOf(HasSubstr("peer_control_endpoints"),
                                    HasSubstr(kPeerB), Not(HasSubstr(kPeerA))));
}

TEST(WeightSynchronizerPspPeerChannelTest,
     ListenerFailsPlannedSenderRequestNamingUnmappedPeer) {
  absl::SetFlag(&FLAGS_peregrine_enable_psp_tcp, true);
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> engine,
                       CreateCpuEngine(/*listener_port=*/0));
  ASSERT_TRUE(engine->listener_port().has_value());
  ControlRequest req;
  req.set_command(ControlRequest::COMMAND_START_TRANSFER);
  StartTransferRequest* start_req = req.mutable_start_transfer_request();
  start_req->set_is_sender(true);
  AddPushEntry(*start_req)->add_dst_peers(kPeerA);
  AddPushEntry(*start_req)->add_dst_peers(kPeerB);
  (*start_req->mutable_peer_control_endpoints())[kPeerA] = kEndpoint1;

  GrpcControlPipeClient client(GrpcClientConfig());
  TF_ASSERT_OK_AND_ASSIGN(ControlResponse resp,
                       (client.Call<ControlRequest, ControlResponse>(
                           absl::StrCat("127.0.0.1:", *engine->listener_port()),
                           req, absl::Seconds(10))));
  EXPECT_FALSE(resp.success());
  EXPECT_THAT(resp.message(), AllOf(HasSubstr("peer_control_endpoints"),
                                    HasSubstr(kPeerB), Not(HasSubstr(kPeerA))));
}

TEST(WeightSynchronizerPspPeerChannelTest,
     RecordedChannelReachesPeerPeregrineService) {
  absl::SetFlag(&FLAGS_peregrine_enable_psp_tcp, true);
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> receiver,
                       CreateCpuEngine(/*listener_port=*/0));
  ASSERT_TRUE(receiver->local_port().has_value());
  ASSERT_TRUE(receiver->listener_port().has_value());
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightSynchronizerBase> sender,
                       CreateCpuEngine());
  const std::string receiver_data_endpoint =
      absl::StrCat("127.0.0.1:", *receiver->local_port());
  StartTransferRequest request;
  (*request.mutable_peer_control_endpoints())[receiver_data_endpoint] =
      absl::StrCat("127.0.0.1:", *receiver->listener_port());

  ASSERT_OK(WeightSynchronizerBaseTestPeer::RecordPeerControlEndpoints(
      *sender, {receiver_data_endpoint}, request));
  // What the sender's transport gets when it connects to the receiver.
  std::shared_ptr<grpc::Channel> channel =
      sender->GetPeregrineChannel(receiver_data_endpoint);
  ASSERT_NE(channel, nullptr);

  // Answered by the PeregrineService the receiver's listener registered: its
  // own validation message. No key exchange is attempted.
  grpc::Status status = CallPeregrine(channel, PspTcpRequestWithoutToken());
  EXPECT_EQ(status.error_code(), grpc::StatusCode::INVALID_ARGUMENT);
  EXPECT_THAT(status.error_message(), HasSubstr("psp token must be present"));
}

}  // namespace
}  // namespace weight_sync
}  // namespace tpu_raiden

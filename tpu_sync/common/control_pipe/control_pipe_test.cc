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

#include "tpu_sync/common/control_pipe/control_pipe.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <type_traits>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/cleanup/cleanup.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/notification.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "grpcpp/channel.h"
#include "grpcpp/client_context.h"
#include "grpcpp/create_channel.h"
#include "grpcpp/security/credentials.h"
#include "grpcpp/security/server_credentials.h"
#include "grpcpp/server_context.h"
#include "grpcpp/support/status.h"
#include "peregrine/src/internal/control/message.pb.h"
#include "peregrine/src/internal/control/service.grpc.pb.h"
#include "xla/tsl/platform/statusor.h"
#include "tpu_sync/common/control_pipe/control_dispatcher.h"
#include "tpu_sync/common/control_pipe/control_pipe_client.h"
#include "tpu_sync/common/control_pipe/control_pipe_server.h"
#include "tpu_sync/common/control_pipe/control_pipe_types.h"
#include "tpu_sync/common/control_pipe/grpc_control_pipe.h"
#include "tpu_sync/platform/grpc_credential_factory.h"
#include "tpu_sync/proto/control_pipe.grpc.pb.h"
#include "tpu_sync/proto/control_pipe.pb.h"
#include "tpu_sync/proto/kv_cache_control_plane_service.grpc.pb.h"
#include "tpu_sync/proto/kv_cache_control_plane_service.pb.h"
#include "tpu_sync/rpc/raiden_service.pb.h"

namespace tpu_raiden {

template <>
struct ControlRpcTraits<::tpu_raiden::control_plane::proto::PullStreamRequest> {
  using Response = ::tpu_raiden::control_plane::proto::PullStreamResponse;
};

namespace {

using ::peregrine::internal::control::PeregrineService;
using ::peregrine::internal::proto::ReqMsg;
using ::peregrine::internal::proto::RespMsg;
using ::tpu_raiden::control_plane::proto::AckRequest;
using ::tpu_raiden::control_plane::proto::AckResponse;
using ::tpu_raiden::control_plane::proto::KVCacheControlPlaneService;
using ::tpu_raiden::control_plane::proto::PullStreamRequest;
using ::tpu_raiden::control_plane::proto::PullStreamResponse;

bool ReadAll(int fd, void* buf, size_t len) {
  char* p = static_cast<char*>(buf);
  size_t total = 0;
  while (total < len) {
    ssize_t n = recv(fd, p + total, len - total, 0);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) return false;
    total += static_cast<size_t>(n);
  }
  return true;
}

bool WriteAll(int fd, const void* buf, size_t len) {
  const char* p = static_cast<const char*>(buf);
  size_t total = 0;
  while (total < len) {
    ssize_t n = send(fd, p + total, len - total, 0);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) return false;
    total += static_cast<size_t>(n);
  }
  return true;
}

absl::StatusOr<::tpu_sync::rpc::ControlResponse> SendLegacyTcpControlRequest(
    int port, const ::tpu_sync::rpc::ControlRequest& req) {
  int fd = socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return absl::InternalError("socket failed");
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  if (connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
    close(fd);
    return absl::UnavailableError("connect failed");
  }
  std::string payload = req.SerializeAsString();
  uint32_t net_len = htonl(static_cast<uint32_t>(payload.size()));
  if (!WriteAll(fd, &net_len, sizeof(net_len)) ||
      !WriteAll(fd, payload.data(), payload.size())) {
    close(fd);
    return absl::UnavailableError("write failed");
  }
  uint32_t resp_net_len = 0;
  if (!ReadAll(fd, &resp_net_len, sizeof(resp_net_len))) {
    close(fd);
    return absl::UnavailableError("read length failed");
  }
  uint32_t resp_len = ntohl(resp_net_len);
  std::string resp_bytes(resp_len, '\0');
  if (resp_len > 0 && !ReadAll(fd, resp_bytes.data(), resp_len)) {
    close(fd);
    return absl::UnavailableError("read payload failed");
  }
  close(fd);
  ::tpu_sync::rpc::ControlResponse resp;
  if (!resp.ParseFromString(resp_bytes)) {
    return absl::InternalError("parse response failed");
  }
  return resp;
}

class LegacyTcpWeightSyncServer {
 public:
  LegacyTcpWeightSyncServer() {
    listen_fd_ = socket(AF_INET, SOCK_STREAM, 0);
    int opt = 1;
    setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
    socklen_t len = sizeof(addr);
    getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&addr), &len);
    port_ = ntohs(addr.sin_port);
    listen(listen_fd_, 16);
    thread_ = std::thread([this]() { ServeLoop(); });
  }

  ~LegacyTcpWeightSyncServer() { Stop(); }

  int port() const { return port_; }

  void Stop() {
    if (!stopped_.exchange(true)) {
      shutdown(listen_fd_, SHUT_RDWR);
      close(listen_fd_);
      if (thread_.joinable()) thread_.join();
    }
  }

 private:
  void ServeLoop() {
    while (!stopped_.load()) {
      sockaddr_in client_addr{};
      socklen_t client_len = sizeof(client_addr);
      int client_fd = accept(
          listen_fd_, reinterpret_cast<sockaddr*>(&client_addr), &client_len);
      if (client_fd < 0) {
        if (errno == EINTR && !stopped_.load()) continue;
        break;
      }
      uint32_t net_len = 0;
      if (ReadAll(client_fd, &net_len, sizeof(net_len))) {
        uint32_t msg_len = ntohl(net_len);
        // Reject CPIP magic header to prove strict legacy-only framing.
        if (std::memcmp(&net_len, "CPIP", 4) != 0 && msg_len <= 1024 * 1024) {
          std::string buf(msg_len, '\0');
          if (ReadAll(client_fd, buf.data(), msg_len)) {
            ::tpu_sync::rpc::ControlRequest req;
            if (req.ParseFromString(buf)) {
              ::tpu_sync::rpc::ControlResponse resp;
              resp.set_success(true);
              resp.set_message("old_tcp_server_ok");
              std::string out = resp.SerializeAsString();
              uint32_t out_net_len = htonl(static_cast<uint32_t>(out.size()));
              WriteAll(client_fd, &out_net_len, sizeof(out_net_len));
              WriteAll(client_fd, out.data(), out.size());
            }
          }
        }
      }
      close(client_fd);
    }
  }

  int listen_fd_ = -1;
  int port_ = 0;
  std::atomic<bool> stopped_{false};
  std::thread thread_;
};

class ControlPipeBackendTest
    : public ::testing::TestWithParam<ControlPipeBackendType> {};

TEST_P(ControlPipeBackendTest, CallAndOneWayRoundtrip) {
  ControlPipeConfig cfg;
  cfg.backend_type = GetParam();

  std::unique_ptr<ControlPipeServer> server = CreateControlPipeServer(cfg);
  ASSERT_NE(server, nullptr);
  EXPECT_EQ(server->backend_type(), GetParam());

  server->dispatcher().RegisterHandler<PullStreamRequest, PullStreamResponse>(
      [](const ControlContext& ctx,
         const PullStreamRequest& req) -> absl::StatusOr<PullStreamResponse> {
        PullStreamResponse resp;
        resp.set_status(0);
        resp.set_num_layers(48);
        resp.set_data_port(req.consumer_data_port() + 10);
        return resp;
      });

  std::atomic<uint64_t> last_ack{0};
  server->dispatcher().RegisterOneWayHandler<AckRequest>(
      [&last_ack](const ControlContext& ctx, const AckRequest& req) {
        last_ack.store(req.uuid());
        return absl::OkStatus();
      });

  TF_ASSERT_OK_AND_ASSIGN(int port, server->Start(0));
  std::string endpoint = absl::StrCat("127.0.0.1:", port);

  std::unique_ptr<ControlPipeClient> client = CreateControlPipeClient(cfg);
  ASSERT_NE(client, nullptr);
  EXPECT_EQ(client->backend_type(), GetParam());

  PullStreamRequest pull_req;
  pull_req.set_uuid(555);
  pull_req.set_consumer_data_port(9000);

  TF_ASSERT_OK_AND_ASSIGN(PullStreamResponse pull_resp,
                          (client->Call<PullStreamRequest, PullStreamResponse>(
                              endpoint, pull_req)));
  EXPECT_EQ(pull_resp.num_layers(), 48);
  EXPECT_EQ(pull_resp.data_port(), 9010);

  AckRequest ack_req;
  ack_req.set_uuid(9999);
  absl::Status ack_status = client->SendOneWay(endpoint, ack_req);
  EXPECT_TRUE(ack_status.ok()) << ack_status;
  EXPECT_EQ(last_ack.load(), 9999);

  server->Stop();
}

TEST_P(ControlPipeBackendTest, RemoteErrorStatusPropagation) {
  ControlPipeConfig cfg;
  cfg.backend_type = GetParam();

  std::unique_ptr<ControlPipeServer> server = CreateControlPipeServer(cfg);
  server->dispatcher().RegisterHandler<PullStreamRequest, PullStreamResponse>(
      [](const ControlContext& ctx,
         const PullStreamRequest& req) -> absl::StatusOr<PullStreamResponse> {
        return absl::InvalidArgumentError("invalid block index");
      });

  TF_ASSERT_OK_AND_ASSIGN(int port, server->Start(0));
  std::string endpoint = absl::StrCat("127.0.0.1:", port);

  std::unique_ptr<ControlPipeClient> client = CreateControlPipeClient(cfg);
  PullStreamRequest req;
  req.set_uuid(1);
  absl::StatusOr<PullStreamResponse> resp =
      client->Call<PullStreamRequest, PullStreamResponse>(endpoint, req);
  EXPECT_FALSE(resp.ok());
  EXPECT_EQ(resp.status().code(), absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(resp.status().message(), "invalid block index");

  server->Stop();
}

INSTANTIATE_TEST_SUITE_P(
    AllBackends, ControlPipeBackendTest,
    ::testing::Values(ControlPipeBackendType::kTcp,
                      ControlPipeBackendType::kGrpc,
                      ControlPipeBackendType::kZmq),
    [](const ::testing::TestParamInfo<ControlPipeBackendType>& info) {
      return std::string(ControlPipeBackendTypeName(info.param));
    });

TEST(GrpcMultiServiceAdapterTest, ServesLegacyKVCacheAndWeightSyncGrpcClients) {
  ControlPipeConfig cfg;
  cfg.backend_type = ControlPipeBackendType::kGrpc;

  std::unique_ptr<ControlPipeServer> server = CreateControlPipeServer(cfg);
  server->dispatcher().RegisterHandler<PullStreamRequest, PullStreamResponse>(
      [](const ControlContext& ctx,
         const PullStreamRequest& req) -> absl::StatusOr<PullStreamResponse> {
        PullStreamResponse resp;
        resp.set_status(0);
        resp.set_num_layers(64);
        resp.set_data_port(1234);
        return resp;
      });
  server->dispatcher().RegisterOneWayHandler<AckRequest>(
      [](const ControlContext& ctx, const AckRequest& req) {
        return absl::OkStatus();
      });

  TF_ASSERT_OK_AND_ASSIGN(int port, server->Start(0));
  std::string endpoint = absl::StrCat("127.0.0.1:", port);

  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<grpc::ChannelCredentials> creds,
      CreateGrpcCredentialFactory()->CreateClientCredentials());
  auto channel = grpc::CreateChannel(endpoint, std::move(creds));

  // 1. Call via legacy KVCacheControlPlaneService::Stub
  auto kv_stub = KVCacheControlPlaneService::NewStub(channel);
  {
    grpc::ClientContext ctx;
    PullStreamRequest req;
    req.set_uuid(77);
    PullStreamResponse resp;
    grpc::Status status = kv_stub->PullStream(&ctx, req, &resp);
    ASSERT_TRUE(status.ok()) << status.error_message();
    EXPECT_EQ(resp.status(), 0);
    EXPECT_EQ(resp.num_layers(), 64);
    EXPECT_EQ(resp.data_port(), 1234);
  }
  {
    grpc::ClientContext ctx;
    AckRequest req;
    req.set_uuid(77);
    AckResponse resp;
    grpc::Status status = kv_stub->Ack(&ctx, req, &resp);
    ASSERT_TRUE(status.ok()) << status.error_message();
    EXPECT_EQ(resp.status(), 0);
  }

  // 2. Call bidirectional ControlStream on ControlPipeService::Stub
  auto pipe_stub = control_pipe::proto::ControlPipeService::NewStub(channel);
  {
    grpc::ClientContext ctx;
    auto stream = pipe_stub->ControlStream(&ctx);
    AckRequest ack;
    ack.set_uuid(4242);
    control_pipe::proto::ControlEnvelope env;
    env.set_message_type(AckRequest::descriptor()->full_name());
    env.set_request_id(99);
    ASSERT_TRUE(ack.SerializeToString(env.mutable_payload()));

    ASSERT_TRUE(stream->Write(env));
    control_pipe::proto::ControlResponseEnvelope resp_env;
    ASSERT_TRUE(stream->Read(&resp_env));
    EXPECT_EQ(resp_env.request_id(), 99);
    EXPECT_EQ(resp_env.status_code(), 0);
    stream->WritesDone();
    grpc::Status finish_status = stream->Finish();
    EXPECT_TRUE(finish_status.ok());
  }

  server->Stop();
}

TEST(WeightSyncFourWayInteropTest, TcpFourWayClientServerMatrix) {
  LegacyTcpWeightSyncServer old_server;
  std::string old_endpoint = absl::StrCat("127.0.0.1:", old_server.port());

  ControlPipeConfig new_cfg;
  new_cfg.backend_type = ControlPipeBackendType::kTcp;
  new_cfg.allow_legacy_framing = true;
  std::unique_ptr<ControlPipeServer> new_server =
      CreateControlPipeServer(new_cfg);
  new_server->dispatcher()
      .RegisterHandler<::tpu_sync::rpc::ControlRequest,
                       ::tpu_sync::rpc::ControlResponse>(
          [](const ControlContext& ctx,
             const ::tpu_sync::rpc::ControlRequest& req)
              -> absl::StatusOr<::tpu_sync::rpc::ControlResponse> {
            ::tpu_sync::rpc::ControlResponse resp;
            resp.set_success(true);
            resp.set_message("new_tcp_server_ok");
            return resp;
          });
  TF_ASSERT_OK_AND_ASSIGN(int new_port, new_server->Start(0));
  std::string new_endpoint = absl::StrCat("127.0.0.1:", new_port);

  std::unique_ptr<ControlPipeClient> new_client =
      CreateControlPipeClient(new_cfg);

  ::tpu_sync::rpc::ControlRequest req;
  req.set_command(::tpu_sync::rpc::ControlRequest::COMMAND_START_TRANSFER);

  // 1. Old Client -> Old Server
  TF_ASSERT_OK_AND_ASSIGN(::tpu_sync::rpc::ControlResponse resp_old_old,
                          SendLegacyTcpControlRequest(old_server.port(), req));
  EXPECT_TRUE(resp_old_old.success());
  EXPECT_EQ(resp_old_old.message(), "old_tcp_server_ok");

  // 2. Old Client -> New Server
  TF_ASSERT_OK_AND_ASSIGN(::tpu_sync::rpc::ControlResponse resp_old_new,
                          SendLegacyTcpControlRequest(new_port, req));
  EXPECT_TRUE(resp_old_new.success());
  EXPECT_EQ(resp_old_new.message(), "new_tcp_server_ok");

  // 3. New Client -> Old Server
  TF_ASSERT_OK_AND_ASSIGN(
      ::tpu_sync::rpc::ControlResponse resp_new_old,
      (new_client->Call<::tpu_sync::rpc::ControlRequest,
                        ::tpu_sync::rpc::ControlResponse>(old_endpoint, req)));
  EXPECT_TRUE(resp_new_old.success());
  EXPECT_EQ(resp_new_old.message(), "old_tcp_server_ok");

  // 4. New Client -> New Server
  TF_ASSERT_OK_AND_ASSIGN(
      ::tpu_sync::rpc::ControlResponse resp_new_new,
      (new_client->Call<::tpu_sync::rpc::ControlRequest,
                        ::tpu_sync::rpc::ControlResponse>(new_endpoint, req)));
  EXPECT_TRUE(resp_new_new.success());
  EXPECT_EQ(resp_new_new.message(), "new_tcp_server_ok");

  new_server->Stop();
  old_server.Stop();
}

TEST(GrpcControlPipeClientTest, OnlyFailuresBeforeConnectingAreMarkedNotSent) {
  ControlPipeConfig cfg;
  cfg.backend_type = ControlPipeBackendType::kGrpc;
  GrpcControlPipeClient client(cfg);
  PullStreamRequest req;

  // Bound but not listening: the channel never connects, nothing was sent.
  int bound_fd = socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  ASSERT_EQ(bind(bound_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)),
            0);
  socklen_t len = sizeof(addr);
  getsockname(bound_fd, reinterpret_cast<sockaddr*>(&addr), &len);
  auto refused = client.Call<PullStreamRequest, PullStreamResponse>(
      absl::StrCat("127.0.0.1:", ntohs(addr.sin_port)), req, absl::Seconds(5));
  close(bound_fd);
  ASSERT_TRUE(absl::IsUnavailable(refused.status())) << refused.status();
  EXPECT_TRUE(IsControlPipeNotSent(refused.status()));

  std::atomic<bool> block{false};
  std::unique_ptr<ControlPipeServer> server = CreateControlPipeServer(cfg);
  server->dispatcher().RegisterHandler<PullStreamRequest, PullStreamResponse>(
      [&block](const ControlContext&,
               const PullStreamRequest&) -> absl::StatusOr<PullStreamResponse> {
        for (int i = 0; i < 1000 && block.load(); ++i) {
          absl::SleepFor(absl::Milliseconds(10));
        }
        return PullStreamResponse();
      });
  TF_ASSERT_OK_AND_ASSIGN(int port, server->Start(0));
  const std::string endpoint = absl::StrCat("127.0.0.1:", port);
  ASSERT_TRUE((client.Call<PullStreamRequest, PullStreamResponse>(
                   endpoint, req, absl::Seconds(5)))
                  .ok());

  // Delivered to a connected peer, then failed: never marked not sent.
  block = true;
  auto timed_out = client.Call<PullStreamRequest, PullStreamResponse>(
      endpoint, req, absl::Milliseconds(300));
  block = false;
  ASSERT_TRUE(absl::IsDeadlineExceeded(timed_out.status()))
      << timed_out.status();
  EXPECT_FALSE(IsControlPipeNotSent(timed_out.status()));

  // The peer goes away: the cached channel cannot reconnect, so later
  // requests are not sent. One may race the disconnect and count as sent.
  server->Stop();
  bool saw_not_sent = false;
  for (int i = 0; i < 50 && !saw_not_sent; ++i) {
    auto after_stop = client.Call<PullStreamRequest, PullStreamResponse>(
        endpoint, req, absl::Seconds(5));
    ASSERT_FALSE(after_stop.ok());
    saw_not_sent = absl::IsUnavailable(after_stop.status()) &&
                   IsControlPipeNotSent(after_stop.status());
    if (!saw_not_sent) absl::SleepFor(absl::Milliseconds(100));
  }
  EXPECT_TRUE(saw_not_sent);
}

TEST(GrpcControlPipeClientLruTest,
     EvictsLeastRecentlyUsedStubWhenCapacityExceeded) {
  ControlPipeConfig server_cfg;
  server_cfg.backend_type = ControlPipeBackendType::kGrpc;

  std::unique_ptr<ControlPipeServer> server1 =
      CreateControlPipeServer(server_cfg);
  std::unique_ptr<ControlPipeServer> server2 =
      CreateControlPipeServer(server_cfg);
  std::unique_ptr<ControlPipeServer> server3 =
      CreateControlPipeServer(server_cfg);

  for (ControlPipeServer* srv : {server1.get(), server2.get(), server3.get()}) {
    srv->dispatcher().RegisterOneWayHandler<AckRequest>(
        [](const ControlContext& ctx, const AckRequest& req) {
          return absl::OkStatus();
        });
  }

  TF_ASSERT_OK_AND_ASSIGN(int port1, server1->Start(0));
  TF_ASSERT_OK_AND_ASSIGN(int port2, server2->Start(0));
  TF_ASSERT_OK_AND_ASSIGN(int port3, server3->Start(0));

  std::string ep1 = absl::StrCat("127.0.0.1:", port1);
  std::string ep2 = absl::StrCat("127.0.0.1:", port2);
  std::string ep3 = absl::StrCat("127.0.0.1:", port3);

  ControlPipeConfig client_cfg;
  client_cfg.backend_type = ControlPipeBackendType::kGrpc;
  client_cfg.max_cached_grpc_stubs = 2;
  GrpcControlPipeClient client(client_cfg);
  EXPECT_EQ(client.TEST_CachedStubCount(), 0u);

  AckRequest ack_req;
  ack_req.set_uuid(1);

  // 1. Send request to ep1, then ep2 -> both cached.
  ASSERT_TRUE(client.SendOneWay(ep1, ack_req).ok());
  EXPECT_EQ(client.TEST_CachedStubCount(), 1u);
  EXPECT_TRUE(client.TEST_HasCachedStub(ep1));

  ASSERT_TRUE(client.SendOneWay(ep2, ack_req).ok());
  EXPECT_EQ(client.TEST_CachedStubCount(), 2u);
  EXPECT_TRUE(client.TEST_HasCachedStub(ep1));
  EXPECT_TRUE(client.TEST_HasCachedStub(ep2));

  // 2. Access ep1 again (promotes ep1 to MRU, making ep2 LRU).
  ASSERT_TRUE(client.SendOneWay(ep1, ack_req).ok());
  EXPECT_EQ(client.TEST_CachedStubCount(), 2u);

  // 3. Send request to ep3 -> ep2 is evicted, ep1 and ep3 remain cached.
  ASSERT_TRUE(client.SendOneWay(ep3, ack_req).ok());
  EXPECT_EQ(client.TEST_CachedStubCount(), 2u);
  EXPECT_FALSE(client.TEST_HasCachedStub(ep2));
  EXPECT_TRUE(client.TEST_HasCachedStub(ep1));
  EXPECT_TRUE(client.TEST_HasCachedStub(ep3));

  server1->Stop();
  server2->Stop();
  server3->Stop();
}

TEST(GrpcControlPipeClientLruTest, ZeroCapacityBypassesCache) {
  ControlPipeConfig server_cfg;
  server_cfg.backend_type = ControlPipeBackendType::kGrpc;
  std::unique_ptr<ControlPipeServer> server =
      CreateControlPipeServer(server_cfg);
  server->dispatcher().RegisterOneWayHandler<AckRequest>(
      [](const ControlContext& ctx, const AckRequest& req) {
        return absl::OkStatus();
      });
  TF_ASSERT_OK_AND_ASSIGN(int port, server->Start(0));
  std::string ep = absl::StrCat("127.0.0.1:", port);

  ControlPipeConfig client_cfg;
  client_cfg.backend_type = ControlPipeBackendType::kGrpc;
  client_cfg.max_cached_grpc_stubs = 0;
  GrpcControlPipeClient client(client_cfg);

  AckRequest ack_req;
  ack_req.set_uuid(100);
  ASSERT_TRUE(client.SendOneWay(ep, ack_req).ok());
  EXPECT_EQ(client.TEST_CachedStubCount(), 0u);
  EXPECT_FALSE(client.TEST_HasCachedStub(ep));

  server->Stop();
}

TEST(GrpcControlPipeKeepaliveTest,
     IdleKeepalivePingsDoNotTriggerTooManyPingsGoaway) {
  ControlPipeConfig server_cfg;
  server_cfg.backend_type = ControlPipeBackendType::kGrpc;
  server_cfg.grpc_keepalive_time_ms = 20;
  server_cfg.grpc_keepalive_timeout_ms = 5000;
  server_cfg.grpc_min_recv_ping_interval_without_data_ms = 10;

  std::unique_ptr<ControlPipeServer> server =
      CreateControlPipeServer(server_cfg);
  server->dispatcher().RegisterHandler<PullStreamRequest, PullStreamResponse>(
      [](const ControlContext& ctx,
         const PullStreamRequest& req) -> absl::StatusOr<PullStreamResponse> {
        if (req.uuid() == 2) {
          // Hold the RPC in flight across several 20 ms keepalive intervals so
          // any GOAWAY ENHANCE_YOUR_CALM ("too_many_pings") aborts this call
          // with UNAVAILABLE.
          absl::SleepFor(absl::Milliseconds(100));
        }
        PullStreamResponse resp;
        resp.set_status(0);
        resp.set_num_layers(static_cast<int32_t>(req.uuid()));
        return resp;
      });
  TF_ASSERT_OK_AND_ASSIGN(int port, server->Start(0));
  std::string ep = absl::StrCat("127.0.0.1:", port);

  ControlPipeConfig client_cfg;
  client_cfg.backend_type = ControlPipeBackendType::kGrpc;
  client_cfg.grpc_keepalive_time_ms = 20;
  client_cfg.grpc_keepalive_timeout_ms = 5000;
  GrpcControlPipeClient client(client_cfg);

  // Establish the HTTP/2 connection and warm the cached stub.
  PullStreamRequest req1;
  req1.set_uuid(1);
  TF_ASSERT_OK_AND_ASSIGN(
      PullStreamResponse resp1,
      (client.Call<PullStreamRequest, PullStreamResponse>(ep, req1)));
  EXPECT_EQ(resp1.num_layers(), 1);

  // Remain idle for >6 ping intervals (>2 default ping strikes) without active
  // calls, then issue an in-flight RPC that spans multiple additional pings.
  absl::SleepFor(absl::Milliseconds(150));

  PullStreamRequest req2;
  req2.set_uuid(2);
  TF_ASSERT_OK_AND_ASSIGN(
      PullStreamResponse resp2,
      (client.Call<PullStreamRequest, PullStreamResponse>(ep, req2)));
  EXPECT_EQ(resp2.num_layers(), 2);

  server->Stop();
}

// Counts credential requests and optionally injects errors; otherwise delegates
// to the platform factory from `CreateGrpcCredentialFactory()`.
class FakeCredentialFactory final : public GrpcCredentialFactory {
 public:
  FakeCredentialFactory(absl::Status server_error, absl::Status client_error)
      : server_error_(std::move(server_error)),
        client_error_(std::move(client_error)) {}

  absl::StatusOr<std::shared_ptr<grpc::ServerCredentials>>
  CreateServerCredentials() override {
    ++server_calls_;
    if (!server_error_.ok()) {
      return server_error_;
    }
    return delegate_->CreateServerCredentials();
  }

  absl::StatusOr<std::shared_ptr<grpc::ChannelCredentials>>
  CreateClientCredentials() override {
    ++client_calls_;
    if (!client_error_.ok()) {
      return client_error_;
    }
    return delegate_->CreateClientCredentials();
  }

  int server_calls() const { return server_calls_.load(); }
  int client_calls() const { return client_calls_.load(); }

 private:
  std::shared_ptr<GrpcCredentialFactory> delegate_ =
      CreateGrpcCredentialFactory();
  absl::Status server_error_;
  absl::Status client_error_;
  std::atomic<int> server_calls_{0};
  std::atomic<int> client_calls_{0};
};

TEST(ControlPipeTest, GrpcGetOrCreateChannelCachesChannelPerEndpoint) {
  ControlPipeConfig cfg;
  cfg.backend_type = ControlPipeBackendType::kGrpc;

  GrpcControlPipeServer server(cfg);
  server.dispatcher().RegisterHandler<PullStreamRequest, PullStreamResponse>(
      [](const ControlContext& ctx,
         const PullStreamRequest& req) -> absl::StatusOr<PullStreamResponse> {
        PullStreamResponse resp;
        resp.set_status(0);
        resp.set_num_layers(static_cast<int32_t>(req.uuid()));
        return resp;
      });
  TF_ASSERT_OK_AND_ASSIGN(int port, server.Start(0));

  std::string endpoint_v4 = absl::StrCat("127.0.0.1:", port);
  std::string endpoint_host = absl::StrCat("localhost:", port);

  GrpcControlPipeClient client(cfg);
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<grpc::Channel> ch1,
                       client.GetOrCreateChannel(endpoint_v4));
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<grpc::Channel> ch2,
                       client.GetOrCreateChannel(endpoint_v4));
  EXPECT_NE(ch1, nullptr);
  EXPECT_EQ(ch1, ch2);
  EXPECT_EQ(client.TEST_CachedStubCount(), 1);
  EXPECT_TRUE(client.TEST_HasCachedStub(endpoint_v4));

  auto kv_stub = KVCacheControlPlaneService::NewStub(ch1);
  grpc::ClientContext ctx;
  PullStreamRequest req;
  req.set_uuid(17);
  PullStreamResponse resp;
  grpc::Status rpc_status = kv_stub->PullStream(&ctx, req, &resp);
  ASSERT_TRUE(rpc_status.ok()) << rpc_status.error_message();
  EXPECT_EQ(resp.num_layers(), 17);

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<grpc::Channel> ch3,
                       client.GetOrCreateChannel(endpoint_host));
  EXPECT_NE(ch3, nullptr);
  EXPECT_NE(ch1, ch3);
  EXPECT_EQ(client.TEST_CachedStubCount(), 2);

  server.Stop();
}

TEST(ControlPipeTest, GrpcCustomCredentialFactoryEndToEnd) {
  ControlPipeConfig cfg;
  cfg.backend_type = ControlPipeBackendType::kGrpc;

  auto factory = std::make_shared<FakeCredentialFactory>(absl::OkStatus(),
                                                         absl::OkStatus());
  GrpcControlPipeServer server(cfg, factory);
  server.dispatcher().RegisterHandler<PullStreamRequest, PullStreamResponse>(
      [](const ControlContext& ctx,
         const PullStreamRequest& req) -> absl::StatusOr<PullStreamResponse> {
        PullStreamResponse resp;
        resp.set_status(0);
        resp.set_num_layers(static_cast<int32_t>(req.uuid() + 10));
        return resp;
      });

  TF_ASSERT_OK_AND_ASSIGN(int port, server.Start(0));
  EXPECT_EQ(factory->server_calls(), 1);
  EXPECT_EQ(factory->client_calls(), 0);

  std::string endpoint = absl::StrCat("127.0.0.1:", port);
  GrpcControlPipeClient client(cfg, factory);

  PullStreamRequest req;
  req.set_uuid(5);
  TF_ASSERT_OK_AND_ASSIGN(
      PullStreamResponse resp1,
      (client.Call<PullStreamRequest, PullStreamResponse>(endpoint, req)));
  EXPECT_EQ(resp1.num_layers(), 15);
  EXPECT_EQ(factory->client_calls(), 1);

  // Subsequent calls reuse the cached channel/stub without re-invoking the
  // credential factory.
  TF_ASSERT_OK_AND_ASSIGN(
      PullStreamResponse resp2,
      (client.Call<PullStreamRequest, PullStreamResponse>(endpoint, req)));
  EXPECT_EQ(resp2.num_layers(), 15);
  EXPECT_EQ(factory->client_calls(), 1);

  server.Stop();
}

TEST(ControlPipeTest, GrpcCustomCredentialFactoryPropagatesErrors) {
  ControlPipeConfig cfg;
  cfg.backend_type = ControlPipeBackendType::kGrpc;

  auto server_fail_factory = std::make_shared<FakeCredentialFactory>(
      absl::PermissionDeniedError("server creds denied"), absl::OkStatus());
  GrpcControlPipeServer server(cfg, server_fail_factory);
  EXPECT_THAT(
      server.Start(0),
      ::absl_testing::StatusIs(absl::StatusCode::kPermissionDenied,
                               ::testing::HasSubstr("server creds denied")));
  EXPECT_EQ(server_fail_factory->server_calls(), 1);

  auto client_fail_factory = std::make_shared<FakeCredentialFactory>(
      absl::OkStatus(), absl::PermissionDeniedError("client creds denied"));
  GrpcControlPipeClient client(cfg, client_fail_factory);
  EXPECT_THAT(
      client.GetOrCreateChannel("127.0.0.1:1"),
      ::absl_testing::StatusIs(absl::StatusCode::kPermissionDenied,
                               ::testing::HasSubstr("client creds denied")));
  EXPECT_EQ(client.TEST_CachedStubCount(), 0);

  PullStreamRequest req;
  req.set_uuid(1);
  EXPECT_THAT(
      (client.Call<PullStreamRequest, PullStreamResponse>("127.0.0.1:1", req)),
      ::absl_testing::StatusIs(absl::StatusCode::kPermissionDenied,
                               ::testing::HasSubstr("client creds denied")));
  EXPECT_EQ(client.TEST_CachedStubCount(), 0);
  EXPECT_EQ(client_fail_factory->client_calls(), 2);
}

TEST(ControlPipeTest, GrpcStopWaitsForInFlightHandler) {
  ControlPipeConfig cfg;
  cfg.backend_type = ControlPipeBackendType::kGrpc;
  GrpcControlPipeServer server(cfg);

  absl::Notification handler_entered;
  absl::Notification release_handler;
  absl::Notification stop_returned;
  server.dispatcher().RegisterHandler<PullStreamRequest, PullStreamResponse>(
      [&handler_entered, &release_handler](
          const ControlContext& /*ctx*/,
          const PullStreamRequest& req) -> absl::StatusOr<PullStreamResponse> {
        handler_entered.Notify();
        release_handler.WaitForNotification();
        PullStreamResponse resp;
        resp.set_status(0);
        resp.set_num_layers(static_cast<int32_t>(req.uuid()));
        return resp;
      });

  TF_ASSERT_OK_AND_ASSIGN(int port, server.Start(0));
  std::string endpoint = absl::StrCat("127.0.0.1:", port);

  GrpcControlPipeClient client(cfg);
  absl::StatusOr<PullStreamResponse> client_resp;
  std::jthread client_thread;
  std::jthread stopper_thread;
  auto release_guard = absl::MakeCleanup([&release_handler]() {
    if (!release_handler.HasBeenNotified()) {
      release_handler.Notify();
    }
  });

  client_thread = std::jthread([&]() {
    PullStreamRequest req;
    req.set_uuid(123);
    client_resp = client.Call<PullStreamRequest, PullStreamResponse>(
        endpoint, req, absl::Seconds(30));
  });

  ASSERT_TRUE(
      handler_entered.WaitForNotificationWithTimeout(absl::Seconds(10)));

  stopper_thread = std::jthread([&]() {
    server.Stop();
    stop_returned.Notify();
  });

  // GrpcControlPipeServer::Stop() sets a 2s grpc::Server::Shutdown deadline.
  // Waiting 3s exceeds that deadline while the synchronous handler is still
  // blocked, proving Stop() waits in Server::Wait() until the handler exits.
  EXPECT_FALSE(stop_returned.WaitForNotificationWithTimeout(absl::Seconds(3)));

  release_handler.Notify();
  ASSERT_TRUE(stop_returned.WaitForNotificationWithTimeout(absl::Seconds(10)));
  stopper_thread.join();
  client_thread.join();
  // Exceeding grpc::Server::Shutdown's 2s deadline invokes
  // Server::CancelAllCalls(), disconnecting the transport with
  // UNAVAILABLE: Cancelling all calls.
  EXPECT_THAT(client_resp, ::absl_testing::StatusIs(
                               absl::StatusCode::kUnavailable,
                               ::testing::HasSubstr("Cancelling all calls")));

  PullStreamRequest after_req;
  after_req.set_uuid(124);
  absl::StatusOr<PullStreamResponse> after_resp =
      client.Call<PullStreamRequest, PullStreamResponse>(endpoint, after_req,
                                                         absl::Seconds(5));
  EXPECT_THAT(after_resp,
              ::absl_testing::StatusIs(absl::StatusCode::kUnavailable));

  // ControlPipeServer::Stop() is safe to call multiple times.
  server.Stop();
}

TEST(ControlPipeTest, GrpcStopCompletesInFlightHandlerWithinGracePeriod) {
  ControlPipeConfig cfg;
  cfg.backend_type = ControlPipeBackendType::kGrpc;
  GrpcControlPipeServer server(cfg);

  absl::Notification handler_entered;
  absl::Notification release_handler;
  absl::Notification stop_returned;
  server.dispatcher().RegisterHandler<PullStreamRequest, PullStreamResponse>(
      [&handler_entered, &release_handler](
          const ControlContext& /*ctx*/,
          const PullStreamRequest& req) -> absl::StatusOr<PullStreamResponse> {
        handler_entered.Notify();
        release_handler.WaitForNotification();
        PullStreamResponse resp;
        resp.set_status(0);
        resp.set_num_layers(static_cast<int32_t>(req.uuid() + 1));
        return resp;
      });

  TF_ASSERT_OK_AND_ASSIGN(int port, server.Start(0));
  std::string endpoint = absl::StrCat("127.0.0.1:", port);

  GrpcControlPipeClient client(cfg);
  absl::StatusOr<PullStreamResponse> client_resp;
  std::jthread client_thread;
  std::jthread stopper_thread;
  auto release_guard = absl::MakeCleanup([&release_handler]() {
    if (!release_handler.HasBeenNotified()) {
      release_handler.Notify();
    }
  });

  client_thread = std::jthread([&]() {
    PullStreamRequest req;
    req.set_uuid(41);
    client_resp = client.Call<PullStreamRequest, PullStreamResponse>(
        endpoint, req, absl::Seconds(30));
  });

  ASSERT_TRUE(
      handler_entered.WaitForNotificationWithTimeout(absl::Seconds(10)));

  stopper_thread = std::jthread([&]() {
    server.Stop();
    stop_returned.Notify();
  });

  // Well inside the 2s Shutdown deadline: Stop() must still wait for the
  // in-flight handler before returning.
  EXPECT_FALSE(
      stop_returned.WaitForNotificationWithTimeout(absl::Milliseconds(250)));

  release_handler.Notify();
  ASSERT_TRUE(stop_returned.WaitForNotificationWithTimeout(absl::Seconds(10)));
  stopper_thread.join();
  client_thread.join();

  TF_ASSERT_OK_AND_ASSIGN(PullStreamResponse resp, client_resp);
  EXPECT_EQ(resp.status(), 0);
  EXPECT_EQ(resp.num_layers(), 42);
}

// Stands in for the transport-owned PeregrineService: counts the calls it
// receives and answers OK.
class FakePeregrineService final : public PeregrineService::Service {
 public:
  grpc::Status ProcessUnary(grpc::ServerContext* /*context*/,
                            const ReqMsg* /*request*/,
                            RespMsg* /*response*/) override {
    calls_.fetch_add(1);
    return grpc::Status::OK;
  }

  int calls() const { return calls_.load(); }

 private:
  std::atomic<int> calls_{0};
};

void RegisterPullStreamEchoHandler(ControlPipeServer& server) {
  server.dispatcher().RegisterHandler<PullStreamRequest, PullStreamResponse>(
      [](const ControlContext& /*ctx*/,
         const PullStreamRequest& req) -> absl::StatusOr<PullStreamResponse> {
        PullStreamResponse resp;
        resp.set_status(0);
        resp.set_num_layers(static_cast<int32_t>(req.uuid()));
        return resp;
      });
}

TEST(ControlPipeTest, GrpcRegisteredServiceSharesPortAndChannel) {
  ControlPipeConfig cfg;
  cfg.backend_type = ControlPipeBackendType::kGrpc;

  // Declared before the server: a registered service must outlive Stop().
  FakePeregrineService peregrine_service;
  GrpcControlPipeServer server(cfg);
  RegisterPullStreamEchoHandler(server);
  ABSL_ASSERT_OK(server.RegisterGrpcService(&peregrine_service));
  TF_ASSERT_OK_AND_ASSIGN(int port, server.Start(0));

  GrpcControlPipeClient client(cfg);
  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<grpc::Channel> channel,
      client.GetOrCreateChannel(absl::StrCat("127.0.0.1:", port)));

  // A built-in, dispatcher-backed service answers on the channel...
  std::unique_ptr<KVCacheControlPlaneService::Stub> kv_stub =
      KVCacheControlPlaneService::NewStub(channel);
  grpc::ClientContext pull_ctx;
  PullStreamRequest pull_req;
  pull_req.set_uuid(23);
  PullStreamResponse pull_resp;
  grpc::Status pull_status =
      kv_stub->PullStream(&pull_ctx, pull_req, &pull_resp);
  ASSERT_TRUE(pull_status.ok()) << pull_status.error_message();
  EXPECT_EQ(pull_resp.num_layers(), 23);

  // ...and so does the registered service, on the very same channel.
  std::unique_ptr<PeregrineService::Stub> peregrine_stub =
      PeregrineService::NewStub(channel);
  grpc::ClientContext peregrine_ctx;
  RespMsg peregrine_resp;
  grpc::Status peregrine_status =
      peregrine_stub->ProcessUnary(&peregrine_ctx, ReqMsg(), &peregrine_resp);
  EXPECT_TRUE(peregrine_status.ok()) << peregrine_status.error_message();
  EXPECT_EQ(peregrine_service.calls(), 1);
  EXPECT_EQ(client.TEST_CachedStubCount(), 1);

  server.Stop();
}

TEST(ControlPipeTest, GrpcUnregisteredServiceIsUnimplemented) {
  ControlPipeConfig cfg;
  cfg.backend_type = ControlPipeBackendType::kGrpc;

  GrpcControlPipeServer server(cfg);
  RegisterPullStreamEchoHandler(server);
  TF_ASSERT_OK_AND_ASSIGN(int port, server.Start(0));

  GrpcControlPipeClient client(cfg);
  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<grpc::Channel> channel,
      client.GetOrCreateChannel(absl::StrCat("127.0.0.1:", port)));

  // The server is reachable on this channel...
  std::unique_ptr<KVCacheControlPlaneService::Stub> kv_stub =
      KVCacheControlPlaneService::NewStub(channel);
  grpc::ClientContext pull_ctx;
  PullStreamResponse pull_resp;
  grpc::Status pull_status =
      kv_stub->PullStream(&pull_ctx, PullStreamRequest(), &pull_resp);
  ASSERT_TRUE(pull_status.ok()) << pull_status.error_message();

  // ...but a service nobody registered is not served.
  std::unique_ptr<PeregrineService::Stub> peregrine_stub =
      PeregrineService::NewStub(channel);
  grpc::ClientContext peregrine_ctx;
  RespMsg peregrine_resp;
  grpc::Status peregrine_status =
      peregrine_stub->ProcessUnary(&peregrine_ctx, ReqMsg(), &peregrine_resp);
  EXPECT_EQ(peregrine_status.error_code(), grpc::StatusCode::UNIMPLEMENTED)
      << peregrine_status.error_message();

  server.Stop();
}

TEST(ControlPipeTest, GrpcRegisterGrpcServiceRejectsNull) {
  ControlPipeConfig cfg;
  cfg.backend_type = ControlPipeBackendType::kGrpc;
  GrpcControlPipeServer server(cfg);

  EXPECT_THAT(
      server.RegisterGrpcService(nullptr),
      ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                               ::testing::HasSubstr("service is null")));
}

TEST(ControlPipeTest, GrpcRegisterGrpcServiceAfterStartFails) {
  ControlPipeConfig cfg;
  cfg.backend_type = ControlPipeBackendType::kGrpc;
  FakePeregrineService peregrine_service;
  GrpcControlPipeServer server(cfg);
  TF_ASSERT_OK_AND_ASSIGN(int port, server.Start(0));

  EXPECT_THAT(server.RegisterGrpcService(&peregrine_service),
              ::absl_testing::StatusIs(
                  absl::StatusCode::kFailedPrecondition,
                  ::testing::AllOf(::testing::HasSubstr("after Start()"),
                                   ::testing::HasSubstr(absl::StrCat(port)))));

  server.Stop();
}

TEST(ControlPipeTest, GrpcRegisterGrpcServiceTwiceFails) {
  ControlPipeConfig cfg;
  cfg.backend_type = ControlPipeBackendType::kGrpc;
  FakePeregrineService peregrine_service;
  GrpcControlPipeServer server(cfg);

  ABSL_EXPECT_OK(server.RegisterGrpcService(&peregrine_service));
  EXPECT_THAT(
      server.RegisterGrpcService(&peregrine_service),
      ::absl_testing::StatusIs(absl::StatusCode::kAlreadyExists,
                               ::testing::HasSubstr("already registered")));
}

class NonGrpcControlPipeServerTest
    : public ::testing::TestWithParam<ControlPipeBackendType> {};

TEST_P(NonGrpcControlPipeServerTest, RejectsGrpcService) {
  ControlPipeConfig cfg;
  cfg.backend_type = GetParam();
  FakePeregrineService peregrine_service;
  std::unique_ptr<ControlPipeServer> server = CreateControlPipeServer(cfg);
  ASSERT_NE(server, nullptr);
  ASSERT_EQ(server->backend_type(), GetParam());

  EXPECT_THAT(server->RegisterGrpcService(&peregrine_service),
              ::absl_testing::StatusIs(
                  absl::StatusCode::kUnimplemented,
                  ::testing::HasSubstr(absl::StrCat(
                      "'", ControlPipeBackendTypeName(GetParam()), "'"))));
}

INSTANTIATE_TEST_SUITE_P(
    NonGrpcBackends, NonGrpcControlPipeServerTest,
    ::testing::Values(ControlPipeBackendType::kTcp,
                      ControlPipeBackendType::kZmq),
    [](const ::testing::TestParamInfo<ControlPipeBackendType>& info) {
      return std::string(ControlPipeBackendTypeName(info.param));
    });

TEST(ControlPipeTest, ControlPipeCreateValidatesArguments) {
  ControlPipeConfig grpc_cfg;
  grpc_cfg.backend_type = ControlPipeBackendType::kGrpc;
  ControlPipeConfig tcp_cfg;
  tcp_cfg.backend_type = ControlPipeBackendType::kTcp;

  EXPECT_THAT(ControlPipe::Create(/*client=*/nullptr,
                                  CreateControlPipeServer(grpc_cfg)),
              ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ControlPipe::Create(CreateControlPipeClient(grpc_cfg),
                                  /*server=*/nullptr),
              ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ControlPipe::Create(CreateControlPipeClient(tcp_cfg),
                                  CreateControlPipeServer(grpc_cfg)),
              ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                       ::testing::HasSubstr("does not match")));
}

TEST(ControlPipeTest, CreateGrpcControlPipeValidatesConfig) {
  {
    ControlPipeConfig bad_zero;
    bad_zero.max_frame_bytes = 0;
    EXPECT_THAT(
        CreateGrpcControlPipe(bad_zero),
        ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                 ::testing::HasSubstr("max_frame_bytes")));
  }
  {
    ControlPipeConfig bad_large;
    bad_large.max_frame_bytes =
        static_cast<size_t>(std::numeric_limits<int>::max()) + 1;
    EXPECT_THAT(
        CreateGrpcControlPipe(bad_large),
        ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                 ::testing::HasSubstr("max_frame_bytes")));
  }

  // Default ControlPipeConfig{} has backend_type=kTcp; CreateGrpcControlPipe
  // forces kGrpc.
  absl::StatusOr<std::unique_ptr<ControlPipe>> pipe = CreateGrpcControlPipe();
  ABSL_ASSERT_OK(pipe);
  ASSERT_NE((*pipe)->client(), nullptr);
  ASSERT_NE((*pipe)->server(), nullptr);
  EXPECT_EQ((*pipe)->client()->backend_type(), ControlPipeBackendType::kGrpc);
  EXPECT_EQ((*pipe)->server()->backend_type(), ControlPipeBackendType::kGrpc);
}

TEST(ControlPipeTest, CreateGrpcControlPipeRoundTripAndTwoPhaseTeardown) {
  std::shared_ptr<GrpcCredentialFactory> creds = CreateGrpcCredentialFactory();
  std::atomic<uint64_t> last_ack_on_b{0};
  FakePeregrineService peregrine_service;
  absl::StatusOr<std::unique_ptr<ControlPipe>> pipe_a =
      CreateGrpcControlPipe(ControlPipeConfig{}, creds);
  ABSL_ASSERT_OK(pipe_a);
  absl::StatusOr<std::unique_ptr<ControlPipe>> pipe_b =
      CreateGrpcControlPipe(ControlPipeConfig{}, creds);
  ABSL_ASSERT_OK(pipe_b);

  (*pipe_a)
      ->server()
      ->dispatcher()
      .RegisterHandler<PullStreamRequest, PullStreamResponse>(
          [](const ControlContext& /*ctx*/, const PullStreamRequest& req)
              -> absl::StatusOr<PullStreamResponse> {
            PullStreamResponse resp;
            resp.set_status(0);
            resp.set_data_port(req.consumer_data_port() + 1);
            return resp;
          });
  (*pipe_b)
      ->server()
      ->dispatcher()
      .RegisterHandler<PullStreamRequest, PullStreamResponse>(
          [](const ControlContext& /*ctx*/, const PullStreamRequest& req)
              -> absl::StatusOr<PullStreamResponse> {
            PullStreamResponse resp;
            resp.set_status(0);
            resp.set_data_port(req.consumer_data_port() + 2);
            return resp;
          });
  (*pipe_b)->server()->dispatcher().RegisterOneWayHandler<AckRequest>(
      [&last_ack_on_b](const ControlContext& /*ctx*/, const AckRequest& req) {
        last_ack_on_b.store(req.uuid());
        return absl::OkStatus();
      });

  ABSL_ASSERT_OK((*pipe_b)->server()->RegisterGrpcService(&peregrine_service));

  absl::StatusOr<int> port_a = (*pipe_a)->server()->Start(/*requested_port=*/0);
  ABSL_ASSERT_OK(port_a);
  EXPECT_EQ((*pipe_a)->server()->bound_port(), *port_a);

  absl::StatusOr<int> port_b = (*pipe_b)->server()->Start(/*requested_port=*/0);
  ABSL_ASSERT_OK(port_b);
  EXPECT_EQ((*pipe_b)->server()->bound_port(), *port_b);

  const std::string addr_a = absl::StrCat("127.0.0.1:", *port_a);
  const std::string addr_b = absl::StrCat("127.0.0.1:", *port_b);

  PullStreamRequest req;
  req.set_uuid(100);
  req.set_consumer_data_port(9000);
  absl::StatusOr<PullStreamResponse> resp_from_b =
      (*pipe_a)->client()->Call<PullStreamRequest, PullStreamResponse>(addr_b,
                                                                       req);
  ABSL_ASSERT_OK(resp_from_b);
  EXPECT_EQ(resp_from_b->data_port(), 9002);

  absl::StatusOr<PullStreamResponse> resp_from_a =
      (*pipe_b)->client()->Call<PullStreamRequest, PullStreamResponse>(addr_a,
                                                                       req);
  ABSL_ASSERT_OK(resp_from_a);
  EXPECT_EQ(resp_from_a->data_port(), 9001);

  AckRequest ack_req;
  ack_req.set_uuid(4242);
  ABSL_EXPECT_OK((*pipe_a)->client()->SendOneWay(addr_b, ack_req));
  EXPECT_EQ(last_ack_on_b.load(), 4242);

  // Two-phase teardown: stopping pipe_a's inbound server keeps its outbound
  // client alive to call pipe_b.
  (*pipe_a)->server()->Stop();
  req.set_consumer_data_port(9100);
  absl::StatusOr<PullStreamResponse> resp_after_stop =
      (*pipe_a)->client()->Call<PullStreamRequest, PullStreamResponse>(addr_b,
                                                                       req);
  ABSL_ASSERT_OK(resp_after_stop);
  EXPECT_EQ(resp_after_stop->data_port(), 9102);

  (*pipe_b)->server()->Stop();
}

TEST(ControlPipeTest, RpcTraitsDeduceResponseTypeForCallAndRegisterHandler) {
  absl::StatusOr<std::unique_ptr<ControlPipe>> pipe = CreateGrpcControlPipe();
  ABSL_ASSERT_OK(pipe);

  (*pipe)->server()->dispatcher().RegisterHandler<PullStreamRequest>(
      [](const ControlContext& /*ctx*/,
         const PullStreamRequest& req) -> absl::StatusOr<PullStreamResponse> {
        PullStreamResponse resp;
        resp.set_status(0);
        resp.set_data_port(req.consumer_data_port() + 7);
        return resp;
      });

  absl::StatusOr<int> port = (*pipe)->server()->Start(/*requested_port=*/0);
  ABSL_ASSERT_OK(port);

  PullStreamRequest req;
  req.set_uuid(123);
  req.set_consumer_data_port(8000);
  auto resp = (*pipe)->client()->Call(absl::StrCat("127.0.0.1:", *port), req);
  static_assert(
      std::is_same_v<decltype(resp), absl::StatusOr<PullStreamResponse>>);
  ABSL_ASSERT_OK(resp);
  EXPECT_EQ(resp->data_port(), 8007);

  (*pipe)->server()->Stop();
}

}  // namespace
}  // namespace tpu_raiden

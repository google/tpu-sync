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

#include "tpu_sync/weight_sync/weight_transfer_engine.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "tpu_sync/common/control_pipe/control_pipe_client.h"
#include "tpu_sync/common/control_pipe/control_pipe_types.h"
#include "tpu_sync/proto/weight_transfer_service.pb.h"
#include "tpu_sync/weight_sync/weight_transfer_controller_client.h"

namespace tpu_raiden::weight_sync {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::Gt;
using ::testing::HasSubstr;
using ::testing::UnorderedElementsAre;

ControlPipeConfig MakeControlConfig(ControlPipeBackendType backend) {
  ControlPipeConfig config;
  config.backend_type = backend;
  config.allow_legacy_framing = false;
  return config;
}

std::string LocalAddress(int port) { return absl::StrCat("127.0.0.1:", port); }

class FakeControllerClient final : public WeightTransferControllerClient {
 public:
  absl::StatusOr<std::vector<std::string>> GetAvailablePeers(
      uint64_t uuid, uint64_t bundle_id) override {
    return absl::NotFoundError("not found");
  }
};

TEST(WeightTransferEngineTest, CreateValidatesArguments) {
  EXPECT_THAT(WeightTransferEngine::Create(nullptr),
              StatusIs(absl::StatusCode::kInvalidArgument));

  std::vector<uint8_t> buf(4, 0);
  auto provider = [&](uint64_t,
                      uint32_t) -> absl::StatusOr<absl::Span<uint8_t>> {
    return absl::MakeSpan(buf);
  };
  EXPECT_THAT(
      WeightTransferEngine::Create(
          provider, WeightTransferEngine::Options{.data_port = -1}),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("data_port")));
  EXPECT_THAT(
      WeightTransferEngine::Create(
          provider, WeightTransferEngine::Options{.data_port = 65536}),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("data_port")));
  EXPECT_THAT(
      WeightTransferEngine::Create(
          provider, WeightTransferEngine::Options{.control_port = -1}),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("control_port")));
  EXPECT_THAT(
      WeightTransferEngine::Create(
          provider, WeightTransferEngine::Options{.control_port = 65536}),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("control_port")));
}

TEST(WeightTransferEngineTest, LifecycleStartAndShutdown) {
  std::vector<uint8_t> buf(8, 0);
  auto provider = [&](uint64_t,
                      uint32_t) -> absl::StatusOr<absl::Span<uint8_t>> {
    return absl::MakeSpan(buf);
  };

  absl::StatusOr<std::unique_ptr<WeightTransferEngine>> engine =
      WeightTransferEngine::Create(
          provider,
          WeightTransferEngine::Options{
              .controller_client = std::make_shared<FakeControllerClient>(),
          });
  ASSERT_THAT(engine, IsOk());

  absl::StatusOr<WeightTransferEngine::BoundPorts> ports = (*engine)->Start();
  ASSERT_THAT(ports, IsOk());
  EXPECT_THAT(ports->data_port, Gt(0));
  EXPECT_THAT(ports->control_port, Gt(0));

  // Default control server uses gRPC.
  std::unique_ptr<ControlPipeClient> client =
      CreateControlPipeClient(MakeControlConfig(ControlPipeBackendType::kGrpc));
  ::tpu_sync::proto::StartWeightTransferRequest req;
  req.set_uuid(1);
  EXPECT_THAT((client->Call<::tpu_sync::proto::StartWeightTransferRequest,
                            ::tpu_sync::proto::StartWeightTransferResponse>(
                  LocalAddress(ports->control_port), req)),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Double Start() fails.
  EXPECT_THAT((*engine)->Start(),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  // Shutdown is idempotent and prevents restart.
  (*engine)->Shutdown();
  (*engine)->Shutdown();
  EXPECT_THAT((*engine)->Start(),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST(WeightTransferEngineTest, DisableControlServerStartsDataPlaneOnly) {
  std::vector<uint8_t> buf(8, 0);
  auto provider = [&](uint64_t,
                      uint32_t) -> absl::StatusOr<absl::Span<uint8_t>> {
    return absl::MakeSpan(buf);
  };

  absl::StatusOr<std::unique_ptr<WeightTransferEngine>> engine =
      WeightTransferEngine::Create(
          provider,
          WeightTransferEngine::Options{.enable_control_server = false});
  ASSERT_THAT(engine, IsOk());

  absl::StatusOr<WeightTransferEngine::BoundPorts> ports = (*engine)->Start();
  ASSERT_THAT(ports, IsOk());
  EXPECT_THAT(ports->data_port, Gt(0));
  EXPECT_EQ(ports->control_port, 0);

  (*engine)->Shutdown();
}

TEST(WeightTransferEngineTest, DestructorShutsDownStartedAndUnstartedEngines) {
  std::vector<uint8_t> buf(8, 0);
  auto provider = [&](uint64_t,
                      uint32_t) -> absl::StatusOr<absl::Span<uint8_t>> {
    return absl::MakeSpan(buf);
  };

  {
    absl::StatusOr<std::unique_ptr<WeightTransferEngine>> unstarted =
        WeightTransferEngine::Create(provider);
    ASSERT_THAT(unstarted, IsOk());
  }
  {
    absl::StatusOr<std::unique_ptr<WeightTransferEngine>> started =
        WeightTransferEngine::Create(provider);
    ASSERT_THAT(started, IsOk());
    ASSERT_THAT((*started)->Start(), IsOk());
  }
}

class WeightTransferEngineControlPipeTest
    : public ::testing::TestWithParam<ControlPipeBackendType> {};

TEST_P(WeightTransferEngineControlPipeTest,
       PublishBundlesAndGetAvailablePeers) {
  std::vector<uint8_t> buf(8, 0);
  auto provider = [&](uint64_t,
                      uint32_t) -> absl::StatusOr<absl::Span<uint8_t>> {
    return absl::MakeSpan(buf);
  };
  ControlPipeConfig config = MakeControlConfig(GetParam());
  absl::StatusOr<std::unique_ptr<WeightTransferEngine>> engine =
      WeightTransferEngine::Create(provider, WeightTransferEngine::Options{
                                                 .control_pipe_config = config,
                                                 .enable_bundle_registry = true,
                                             });
  ASSERT_THAT(engine, IsOk());
  absl::StatusOr<WeightTransferEngine::BoundPorts> ports = (*engine)->Start();
  ASSERT_THAT(ports, IsOk());
  ASSERT_THAT(ports->control_port, Gt(0));
  const std::string control_addr = LocalAddress(ports->control_port);
  std::unique_ptr<ControlPipeClient> client = CreateControlPipeClient(config);

  {
    ::tpu_sync::proto::PublishBundlesRequest req;
    req.set_uuid(10);
    req.add_bundle_ids(0);
    req.add_bundle_ids(1);
    req.set_peer_endpoint("trainer-0:8000");
    EXPECT_THAT((client->Call<::tpu_sync::proto::PublishBundlesRequest,
                              ::tpu_sync::proto::PublishBundlesResponse>(
                    control_addr, req)),
                IsOk());
  }
  {
    ::tpu_sync::proto::PublishBundlesRequest req;
    req.set_uuid(10);
    req.add_bundle_ids(0);
    req.set_peer_endpoint("sampler-1:8000");
    EXPECT_THAT((client->Call<::tpu_sync::proto::PublishBundlesRequest,
                              ::tpu_sync::proto::PublishBundlesResponse>(
                    control_addr, req)),
                IsOk());
  }

  {
    ::tpu_sync::proto::GetAvailablePeersRequest req;
    req.set_uuid(10);
    req.set_bundle_id(0);
    absl::StatusOr<::tpu_sync::proto::GetAvailablePeersResponse> resp =
        client->Call<::tpu_sync::proto::GetAvailablePeersRequest,
                     ::tpu_sync::proto::GetAvailablePeersResponse>(control_addr,
                                                                   req);
    ASSERT_THAT(resp, IsOk());
    EXPECT_THAT(resp->peer_endpoints(),
                UnorderedElementsAre("trainer-0:8000", "sampler-1:8000"));
  }

  // Missing bundle returns NOT_FOUND.
  {
    ::tpu_sync::proto::GetAvailablePeersRequest req;
    req.set_uuid(10);
    req.set_bundle_id(99);
    EXPECT_THAT((client->Call<::tpu_sync::proto::GetAvailablePeersRequest,
                              ::tpu_sync::proto::GetAvailablePeersResponse>(
                    control_addr, req)),
                StatusIs(absl::StatusCode::kNotFound));
  }

  // Empty peer_endpoint returns INVALID_ARGUMENT.
  {
    ::tpu_sync::proto::PublishBundlesRequest req;
    req.set_uuid(10);
    req.add_bundle_ids(0);
    EXPECT_THAT((client->Call<::tpu_sync::proto::PublishBundlesRequest,
                              ::tpu_sync::proto::PublishBundlesResponse>(
                    control_addr, req)),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Oversized peer_endpoint or excessive bundle_ids count returns
  // INVALID_ARGUMENT.
  {
    ::tpu_sync::proto::PublishBundlesRequest req;
    req.set_uuid(10);
    req.add_bundle_ids(0);
    req.set_peer_endpoint(std::string(1025, 'a'));
    EXPECT_THAT((client->Call<::tpu_sync::proto::PublishBundlesRequest,
                              ::tpu_sync::proto::PublishBundlesResponse>(
                    control_addr, req)),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    ::tpu_sync::proto::PublishBundlesRequest req;
    req.set_uuid(10);
    req.set_peer_endpoint("trainer-0:8000");
    for (uint64_t i = 0; i < 65537; ++i) {
      req.add_bundle_ids(i);
    }
    EXPECT_THAT((client->Call<::tpu_sync::proto::PublishBundlesRequest,
                              ::tpu_sync::proto::PublishBundlesResponse>(
                    control_addr, req)),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Conflicting active uuid returns FAILED_PRECONDITION.
  {
    ::tpu_sync::proto::PublishBundlesRequest req;
    req.set_uuid(11);
    req.add_bundle_ids(0);
    req.set_peer_endpoint("trainer-1:8000");
    EXPECT_THAT((client->Call<::tpu_sync::proto::PublishBundlesRequest,
                              ::tpu_sync::proto::PublishBundlesResponse>(
                    control_addr, req)),
                StatusIs(absl::StatusCode::kFailedPrecondition));
  }

  (*engine)->Shutdown();
}

TEST_P(WeightTransferEngineControlPipeTest,
       RegistryRpcsFailWhenRegistryDisabled) {
  std::vector<uint8_t> buf(8, 0);
  auto provider = [&](uint64_t,
                      uint32_t) -> absl::StatusOr<absl::Span<uint8_t>> {
    return absl::MakeSpan(buf);
  };
  ControlPipeConfig config = MakeControlConfig(GetParam());
  absl::StatusOr<std::unique_ptr<WeightTransferEngine>> engine =
      WeightTransferEngine::Create(
          provider,
          WeightTransferEngine::Options{.control_pipe_config = config});
  ASSERT_THAT(engine, IsOk());
  absl::StatusOr<WeightTransferEngine::BoundPorts> ports = (*engine)->Start();
  ASSERT_THAT(ports, IsOk());
  const std::string control_addr = LocalAddress(ports->control_port);
  std::unique_ptr<ControlPipeClient> client = CreateControlPipeClient(config);

  {
    ::tpu_sync::proto::PublishBundlesRequest req;
    req.set_uuid(1);
    req.add_bundle_ids(0);
    req.set_peer_endpoint("trainer-0:8000");
    EXPECT_THAT((client->Call<::tpu_sync::proto::PublishBundlesRequest,
                              ::tpu_sync::proto::PublishBundlesResponse>(
                    control_addr, req)),
                StatusIs(absl::StatusCode::kFailedPrecondition));
  }
  {
    ::tpu_sync::proto::GetAvailablePeersRequest req;
    req.set_uuid(1);
    req.set_bundle_id(0);
    EXPECT_THAT((client->Call<::tpu_sync::proto::GetAvailablePeersRequest,
                              ::tpu_sync::proto::GetAvailablePeersResponse>(
                    control_addr, req)),
                StatusIs(absl::StatusCode::kFailedPrecondition));
  }

  (*engine)->Shutdown();
}

TEST_P(WeightTransferEngineControlPipeTest,
       StartTransferValidatesAndReturnsUnimplemented) {
  std::vector<uint8_t> buf(8, 0);
  auto provider = [&](uint64_t,
                      uint32_t) -> absl::StatusOr<absl::Span<uint8_t>> {
    return absl::MakeSpan(buf);
  };
  ControlPipeConfig config = MakeControlConfig(GetParam());
  absl::StatusOr<std::unique_ptr<WeightTransferEngine>> engine =
      WeightTransferEngine::Create(
          provider,
          WeightTransferEngine::Options{.control_pipe_config = config});
  ASSERT_THAT(engine, IsOk());
  absl::StatusOr<WeightTransferEngine::BoundPorts> ports = (*engine)->Start();
  ASSERT_THAT(ports, IsOk());
  const std::string control_addr = LocalAddress(ports->control_port);
  std::unique_ptr<ControlPipeClient> client = CreateControlPipeClient(config);

  {
    ::tpu_sync::proto::StartWeightTransferRequest req;
    req.set_uuid(1);
    EXPECT_THAT((client->Call<::tpu_sync::proto::StartWeightTransferRequest,
                              ::tpu_sync::proto::StartWeightTransferResponse>(
                    control_addr, req)),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    ::tpu_sync::proto::StartWeightTransferRequest req;
    req.set_uuid(1);
    req.set_mode(static_cast<::tpu_sync::proto::WeightTransferMode>(99));
    EXPECT_THAT((client->Call<::tpu_sync::proto::StartWeightTransferRequest,
                              ::tpu_sync::proto::StartWeightTransferResponse>(
                    control_addr, req)),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    ::tpu_sync::proto::StartWeightTransferRequest req;
    req.set_uuid(1);
    req.set_mode(::tpu_sync::proto::WEIGHT_TRANSFER_MODE_PULL_RECEIVE);
    req.set_controller_address(std::string(1025, 'a'));
    EXPECT_THAT((client->Call<::tpu_sync::proto::StartWeightTransferRequest,
                              ::tpu_sync::proto::StartWeightTransferResponse>(
                    control_addr, req)),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    ::tpu_sync::proto::StartWeightTransferRequest req;
    req.set_uuid(1);
    req.set_mode(::tpu_sync::proto::WEIGHT_TRANSFER_MODE_PULL_RECEIVE);
    req.set_timeout_ms(-5);
    EXPECT_THAT((client->Call<::tpu_sync::proto::StartWeightTransferRequest,
                              ::tpu_sync::proto::StartWeightTransferResponse>(
                    control_addr, req)),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    ::tpu_sync::proto::StartWeightTransferRequest req;
    req.set_uuid(1);
    req.set_plan_id(42);
    req.set_mode(::tpu_sync::proto::WEIGHT_TRANSFER_MODE_PULL_RECEIVE);
    EXPECT_THAT((client->Call<::tpu_sync::proto::StartWeightTransferRequest,
                              ::tpu_sync::proto::StartWeightTransferResponse>(
                    control_addr, req)),
                StatusIs(absl::StatusCode::kUnimplemented));
  }

  (*engine)->Shutdown();
}

INSTANTIATE_TEST_SUITE_P(
    Backends, WeightTransferEngineControlPipeTest,
    ::testing::Values(ControlPipeBackendType::kGrpc,
                      ControlPipeBackendType::kTcp),
    [](const ::testing::TestParamInfo<ControlPipeBackendType>& info) {
      return std::string(ControlPipeBackendTypeName(info.param));
    });

}  // namespace
}  // namespace tpu_raiden::weight_sync

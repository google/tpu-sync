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

#include "tpu_sync/weight_sync/weight_transfer_manager.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xla/tsl/concurrency/future.h"
#include "xla/tsl/platform/statusor.h"  // IWYU pragma: keep
#include "tpu_sync/common/control_pipe/control_dispatcher.h"
#include "tpu_sync/common/control_pipe/control_pipe_client.h"
#include "tpu_sync/common/control_pipe/control_pipe_server.h"
#include "tpu_sync/common/control_pipe/control_pipe_types.h"
#include "tpu_sync/proto/transfer_plan.pb.h"
#include "tpu_sync/proto/weight_transfer_service.pb.h"
#include "tpu_sync/rpc/raiden_service.pb.h"
#include "tpu_sync/weight_sync/host_staging_store.h"
#include "tpu_sync/weight_sync/job_entity.h"
#include "tpu_sync/weight_sync/transfer_plan_cache.h"
#include "tpu_sync/weight_sync/weight_transfer_engine.h"
#include "tpu_sync/weight_sync/weight_transfer_rpc_traits.h"
#include "tpu_sync/weight_sync/weight_transfer_spec.h"

namespace tpu_raiden::weight_sync {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::Gt;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::UnorderedElementsAre;

class TimedBarrier {
 public:
  explicit TimedBarrier(int expected) : expected_(expected) {}

  bool ArriveAndWait(absl::Duration timeout) {
    absl::MutexLock lock(mu_);
    ++arrived_;
    return mu_.AwaitWithTimeout(
        absl::Condition(
            +[](TimedBarrier* b) { return b->arrived_ >= b->expected_; }, this),
        timeout);
  }

 private:
  const int expected_;
  absl::Mutex mu_;
  int arrived_ = 0;
};

class MockWorkerServer {
 public:
  using Handler = std::function<absl::Status(
      const ::tpu_sync::proto::StartWeightTransferRequest&)>;
  using InstallHandler = std::function<absl::Status(
      const ::tpu_sync::proto::InstallWeightsRequest&)>;

  static absl::StatusOr<std::unique_ptr<MockWorkerServer>> Create(
      const ControlPipeConfig& config, Handler handler,
      InstallHandler install_handler = nullptr) {
    std::unique_ptr<ControlPipeServer> server = CreateControlPipeServer(config);
    auto mock = std::unique_ptr<MockWorkerServer>(new MockWorkerServer(
        std::move(server), std::move(handler), std::move(install_handler)));
    MockWorkerServer* raw = mock.get();
    mock->server_->dispatcher()
        .RegisterHandler<::tpu_sync::proto::StartWeightTransferRequest>(
            [raw](const ControlContext& /*ctx*/,
                  const ::tpu_sync::proto::StartWeightTransferRequest& req)
                -> absl::StatusOr<
                    ::tpu_sync::proto::StartWeightTransferResponse> {
              {
                absl::MutexLock lock(raw->mu_);
                raw->requests_.push_back(req);
              }
              if (raw->handler_ != nullptr) {
                absl::Status status = raw->handler_(req);
                if (!status.ok()) {
                  return status;
                }
              }
              return ::tpu_sync::proto::StartWeightTransferResponse{};
            });
    mock->server_->dispatcher()
        .RegisterHandler<::tpu_sync::proto::InstallWeightsRequest>(
            [raw](const ControlContext& /*ctx*/,
                  const ::tpu_sync::proto::InstallWeightsRequest& req)
                -> absl::StatusOr<::tpu_sync::proto::InstallWeightsResponse> {
              {
                absl::MutexLock lock(raw->mu_);
                raw->install_requests_.push_back(req);
              }
              if (raw->install_handler_ != nullptr) {
                absl::Status status = raw->install_handler_(req);
                if (!status.ok()) {
                  return status;
                }
              }
              return ::tpu_sync::proto::InstallWeightsResponse{};
            });
    absl::StatusOr<int> port = mock->server_->Start(0);
    if (!port.ok()) {
      return port.status();
    }
    mock->endpoint_ = absl::StrCat("127.0.0.1:", *port);
    return mock;
  }

  static absl::StatusOr<std::unique_ptr<MockWorkerServer>> CreateForInstall(
      const ControlPipeConfig& config, InstallHandler install_handler) {
    return Create(config, /*handler=*/nullptr, std::move(install_handler));
  }

  ~MockWorkerServer() {
    if (server_ != nullptr) {
      server_->Stop();
    }
  }

  const std::string& endpoint() const { return endpoint_; }

  std::vector<::tpu_sync::proto::StartWeightTransferRequest> requests() const {
    absl::MutexLock lock(mu_);
    return requests_;
  }

  std::vector<::tpu_sync::proto::InstallWeightsRequest> install_requests()
      const {
    absl::MutexLock lock(mu_);
    return install_requests_;
  }

 private:
  MockWorkerServer(std::unique_ptr<ControlPipeServer> server, Handler handler,
                   InstallHandler install_handler)
      : server_(std::move(server)),
        handler_(std::move(handler)),
        install_handler_(std::move(install_handler)) {}

  std::unique_ptr<ControlPipeServer> server_;
  Handler handler_;
  InstallHandler install_handler_;
  std::string endpoint_;
  mutable absl::Mutex mu_;
  std::vector<::tpu_sync::proto::StartWeightTransferRequest> requests_;
  std::vector<::tpu_sync::proto::InstallWeightsRequest> install_requests_;
};

ControlPipeConfig MakeControlConfig(ControlPipeBackendType backend) {
  ControlPipeConfig config;
  config.backend_type = backend;
  config.allow_legacy_framing = false;
  return config;
}

std::string LocalAddress(int port) { return absl::StrCat("127.0.0.1:", port); }

std::shared_ptr<const CompiledTransferPlan> MakeTestPlan(uint64_t plan_id) {
  auto plan = std::make_shared<CompiledTransferPlan>();
  plan->plan_id = plan_id;
  plan->bundle_specs.push_back(WeightTransferSpec{.bundle_id = 0});
  return plan;
}

std::shared_ptr<const CompiledTransferPlan> MakeTwoLayerPushReceivePlan(
    uint64_t plan_id) {
  ::tpu_sync::rpc::StartTransferRequest req;
  (*req.mutable_expected_layer_chunk_counts())[0] = 2;
  (*req.mutable_expected_layer_chunk_counts())[1] = 1;
  auto plan = std::make_shared<CompiledTransferPlan>();
  plan->plan_id = plan_id;
  plan->bundle_specs.push_back(
      WeightTransferSpec{.bundle_id = 0, .request = std::move(req)});
  return plan;
}

std::shared_ptr<const CompiledTransferPlan> MakeTwoLayerPushSendPlan(
    uint64_t plan_id, const std::string& receiver_data_addr) {
  ::tpu_sync::rpc::StartTransferRequest req;
  req.set_is_sender(true);
  req.set_parallelism(2);
  {
    auto* entry = (*req.mutable_shard_push_schedules())[0].add_entries();
    entry->add_dst_peers(receiver_data_addr);
    entry->set_layer_idx(0);
    entry->set_dst_shard_idx(0);
    entry->set_src_offset_bytes(0);
    entry->set_dst_offset_bytes(0);
    entry->set_size_bytes(4);
  }
  {
    auto* entry = (*req.mutable_shard_push_schedules())[1].add_entries();
    entry->add_dst_peers(receiver_data_addr);
    entry->set_layer_idx(0);
    entry->set_dst_shard_idx(0);
    entry->set_src_offset_bytes(0);
    entry->set_dst_offset_bytes(4);
    entry->set_size_bytes(4);
  }
  {
    auto* entry = (*req.mutable_shard_push_schedules())[0].add_entries();
    entry->add_dst_peers(receiver_data_addr);
    entry->set_layer_idx(1);
    entry->set_dst_shard_idx(0);
    entry->set_src_offset_bytes(0);
    entry->set_dst_offset_bytes(1);
    entry->set_size_bytes(4);
  }
  auto plan = std::make_shared<CompiledTransferPlan>();
  plan->plan_id = plan_id;
  plan->bundle_specs.push_back(
      WeightTransferSpec{.bundle_id = 0, .request = std::move(req)});
  return plan;
}

void CopyIntoBuffer(HostStagingStore& store, uint64_t buffer_id,
                    uint32_t shard_id, absl::Span<const uint8_t> bytes) {
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> dst,
                       store.GetMutableBuffer(buffer_id, shard_id));
  ASSERT_GE(dst.size(), bytes.size());
  std::copy(bytes.begin(), bytes.end(), dst.begin());
}

TEST(WeightTransferManagerTest, CreateValidatesArguments) {
  EXPECT_THAT(
      WeightTransferManager::Create(
          WeightTransferManager::Options{.control_host = ""}),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("control_host")));
  EXPECT_THAT(
      WeightTransferManager::Create(
          WeightTransferManager::Options{.control_host = "bad host"}),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("control_host")));
  EXPECT_THAT(
      WeightTransferManager::Create(WeightTransferManager::Options{
          .control_host = std::string(1001, 'a')}),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("control_host")));
  EXPECT_THAT(
      WeightTransferManager::Create(
          WeightTransferManager::Options{.control_port = -1}),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("control_port")));
  EXPECT_THAT(
      WeightTransferManager::Create(
          WeightTransferManager::Options{.control_port = 65536}),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("control_port")));

  ControlPipeConfig invalid_grpc_config =
      MakeControlConfig(ControlPipeBackendType::kGrpc);
  invalid_grpc_config.max_frame_bytes = 0;
  EXPECT_THAT(WeightTransferManager::Create(WeightTransferManager::Options{
                  .control_pipe_config = invalid_grpc_config,
              }),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("max_frame_bytes")));
}

TEST(WeightTransferManagerTest, ControllerAddressFormatsCustomAndIpv6Hosts) {
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferManager> custom_manager,
      WeightTransferManager::Create(
          WeightTransferManager::Options{.control_host = "10.0.0.5"}));
  EXPECT_THAT(custom_manager->controller_address(), IsEmpty());
  TF_ASSERT_OK_AND_ASSIGN(int custom_port, custom_manager->Start());
  EXPECT_EQ(custom_manager->controller_address(),
            absl::StrCat("10.0.0.5:", custom_port));
  custom_manager->Shutdown();
  EXPECT_THAT(custom_manager->controller_address(), IsEmpty());

  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferManager> ipv6_manager,
      WeightTransferManager::Create(
          WeightTransferManager::Options{.control_host = "::1"}));
  TF_ASSERT_OK_AND_ASSIGN(int ipv6_port, ipv6_manager->Start());
  EXPECT_EQ(ipv6_manager->controller_address(),
            absl::StrCat("[::1]:", ipv6_port));
  ipv6_manager->Shutdown();
}

TEST(WeightTransferManagerTest, LifecycleAndValidation) {
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferManager> manager,
      WeightTransferManager::Create(WeightTransferManager::Options{}));
  EXPECT_THAT(manager->controller_address(), IsEmpty());

  TF_ASSERT_OK_AND_ASSIGN(
      JobEntity src_job,
      JobEntity::Create("trainer-0",
                        {JobEntity::Worker{
                            .control_endpoint = "127.0.0.1:1",
                            .devices = {JobEntity::Device{
                                .device_id = 0,
                                .data_endpoints = {"127.0.0.1:1001"},
                            }},
                        }}));
  TF_ASSERT_OK_AND_ASSIGN(
      JobEntity dst_job,
      JobEntity::Create("sampler-0",
                        {JobEntity::Worker{
                            .control_endpoint = "127.0.0.1:2",
                            .devices = {JobEntity::Device{
                                .device_id = 0,
                                .data_endpoints = {"127.0.0.1:2001"},
                            }},
                        }}));

  // StartTransfer and InstallWeights require Start() first.
  EXPECT_THAT(manager
                  ->StartTransfer(src_job, {dst_job}, /*uuid=*/10,
                                  /*plan_id=*/1, absl::Seconds(1))
                  .Await(),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(
      manager->InstallWeights({dst_job}, /*uuid=*/10, absl::Seconds(1)).Await(),
      StatusIs(absl::StatusCode::kFailedPrecondition));

  // Plan validation before Start().
  EXPECT_THAT(manager->RegisterTransferPlan(/*plan_id=*/1, nullptr),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      manager->RegisterTransferPlan(/*plan_id=*/1, MakeTestPlan(2)),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("mismatch")));
  ABSL_ASSERT_OK(manager->RegisterTransferPlan(/*plan_id=*/1, MakeTestPlan(1)));
  EXPECT_THAT(manager->RegisterTransferPlan(/*plan_id=*/1, MakeTestPlan(1)),
              StatusIs(absl::StatusCode::kAlreadyExists));

  TF_ASSERT_OK_AND_ASSIGN(int port, manager->Start());
  EXPECT_THAT(port, Gt(0));
  EXPECT_EQ(manager->controller_address(), LocalAddress(port));
  EXPECT_THAT(manager->Start(),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  // StartTransfer argument validation.
  EXPECT_THAT(
      manager
          ->StartTransfer(src_job, /*dsts=*/{}, /*uuid=*/10,
                          /*plan_id=*/1, absl::Seconds(1))
          .Await(),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("destination")));
  EXPECT_THAT(manager
                  ->StartTransfer(src_job, {dst_job}, /*uuid=*/0,
                                  /*plan_id=*/1, absl::Seconds(1))
                  .Await(),
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("uuid")));
  EXPECT_THAT(
      manager
          ->StartTransfer(
              src_job, {dst_job},
              static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1,
              /*plan_id=*/1, absl::Seconds(1))
          .Await(),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("uuid")));
  EXPECT_THAT(
      manager
          ->StartTransfer(src_job, {dst_job}, /*uuid=*/10,
                          /*plan_id=*/1, absl::Seconds(-1))
          .Await(),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("timeout")));
  EXPECT_THAT(
      manager
          ->StartTransfer(src_job, {dst_job}, /*uuid=*/10,
                          /*plan_id=*/1, absl::InfiniteDuration())
          .Await(),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("timeout")));

  // InstallWeights argument validation.
  EXPECT_THAT(
      manager->InstallWeights(/*dsts=*/{}, /*uuid=*/10, absl::Seconds(1))
          .Await(),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("destination")));
  EXPECT_THAT(
      manager->InstallWeights({dst_job}, /*uuid=*/0, absl::Seconds(1)).Await(),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("uuid")));
  EXPECT_THAT(
      manager
          ->InstallWeights(
              {dst_job},
              static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1,
              absl::Seconds(1))
          .Await(),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("uuid")));
  EXPECT_THAT(
      manager->InstallWeights({dst_job}, /*uuid=*/10, absl::Seconds(-1))
          .Await(),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("timeout")));
  EXPECT_THAT(
      manager->InstallWeights({dst_job}, /*uuid=*/10, absl::InfiniteDuration())
          .Await(),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("timeout")));

  // WaitTransfer remains an unimplemented stub.
  EXPECT_THAT(manager->WaitTransfer({dst_job}, /*uuid=*/10, absl::Seconds(1)),
              StatusIs(absl::StatusCode::kUnimplemented));

  // Shutdown is idempotent and rejects subsequent operations.
  manager->Shutdown();
  manager->Shutdown();
  EXPECT_THAT(manager->controller_address(), IsEmpty());
  EXPECT_THAT(manager->Start(),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(manager->RegisterTransferPlan(/*plan_id=*/2, MakeTestPlan(2)),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(manager
                  ->StartTransfer(src_job, {dst_job}, /*uuid=*/10,
                                  /*plan_id=*/1, absl::Seconds(1))
                  .Await(),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(
      manager->InstallWeights({dst_job}, /*uuid=*/10, absl::Seconds(1)).Await(),
      StatusIs(absl::StatusCode::kFailedPrecondition));
}

class WeightTransferManagerControlPipeTest
    : public ::testing::TestWithParam<ControlPipeBackendType> {};

TEST_P(WeightTransferManagerControlPipeTest,
       DrivesWorkersAndServesPlansAndRegistry) {
  const ControlPipeConfig ctrl_config = MakeControlConfig(GetParam());
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferManager> orchestrator,
      WeightTransferManager::Create(
          WeightTransferManager::Options{.control_pipe_config = ctrl_config}));
  TF_ASSERT_OK_AND_ASSIGN(int orch_port, orchestrator->Start());
  const std::string orch_ctrl = LocalAddress(orch_port);

  // Worker-only RPCs are not registered on the orchestrator.
  std::unique_ptr<ControlPipeClient> client =
      CreateControlPipeClient(ctrl_config);
  {
    ::tpu_sync::proto::StartWeightTransferRequest req;
    req.set_uuid(1);
    req.set_plan_id(1);
    req.mutable_push_receive();
    EXPECT_THAT(client->Call(orch_ctrl, req),
                StatusIs(absl::StatusCode::kUnimplemented));
  }
  {
    ::tpu_sync::proto::WaitWeightTransferRequest req;
    req.set_uuid(1);
    EXPECT_THAT(client->Call(orch_ctrl, req),
                StatusIs(absl::StatusCode::kUnimplemented));
  }
  {
    ::tpu_sync::proto::InstallWeightsRequest req;
    req.set_uuid(1);
    EXPECT_THAT(client->Call(orch_ctrl, req),
                StatusIs(absl::StatusCode::kUnimplemented));
  }

  // Bundle registry RPCs are served by the orchestrator.
  {
    ::tpu_sync::proto::PublishBundlesRequest pub_req;
    pub_req.set_uuid(700);
    pub_req.add_bundle_ids(0);
    pub_req.set_peer_endpoint("trainer-0:9000");
    ABSL_ASSERT_OK(client->Call(orch_ctrl, pub_req));

    ::tpu_sync::proto::GetAvailablePeersRequest peers_req;
    peers_req.set_uuid(700);
    peers_req.set_bundle_id(0);
    TF_ASSERT_OK_AND_ASSIGN(::tpu_sync::proto::GetAvailablePeersResponse resp,
                         client->Call(orch_ctrl, peers_req));
    EXPECT_THAT(resp.peer_endpoints(), UnorderedElementsAre("trainer-0:9000"));
  }

  // Unknown plan_id returns NOT_FOUND.
  {
    ::tpu_sync::proto::FetchTransferPlanRequest fetch_req;
    fetch_req.set_plan_id(999);
    EXPECT_THAT(client->Call(orch_ctrl, fetch_req),
                StatusIs(absl::StatusCode::kNotFound));
  }

  // Spin up sender and receiver worker engines using orchestrator as their
  // transfer_plan_holder.
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> recv_store,
                       HostStagingStore::CreateAllocated({8, 6}, 1));
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> send_store,
                       HostStagingStore::CreateAllocated({4, 4}, 2));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightTransferEngine> receiver,
                       WeightTransferEngine::Create(
                           recv_store, WeightTransferEngine::Options{
                                           .control_pipe_config = ctrl_config,
                                           .transfer_plan_holder = orch_ctrl,
                                       }));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightTransferEngine> sender,
                       WeightTransferEngine::Create(
                           send_store, WeightTransferEngine::Options{
                                           .control_pipe_config = ctrl_config,
                                           .transfer_plan_holder = orch_ctrl,
                                       }));
  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts recv_ports,
                       receiver->Start());
  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts send_ports,
                       sender->Start());
  const std::string recv_ctrl = LocalAddress(recv_ports.control_port);
  const std::string send_ctrl = LocalAddress(send_ports.control_port);

  // Register plans on manager; workers fetch them via FetchTransferPlan.
  constexpr uint64_t kRecvPlanId = 80;
  constexpr uint64_t kSendPlanId = 81;
  constexpr uint64_t kUuid = 701;
  ABSL_ASSERT_OK(orchestrator->RegisterTransferPlan(
      kRecvPlanId, MakeTwoLayerPushReceivePlan(kRecvPlanId)));
  ABSL_ASSERT_OK(orchestrator->RegisterTransferPlan(
      kSendPlanId, MakeTwoLayerPushSendPlan(
                       kSendPlanId, LocalAddress(recv_ports.data_port))));

  CopyIntoBuffer(*send_store, 0, 0, std::vector<uint8_t>{1, 2, 3, 4});
  CopyIntoBuffer(*send_store, 0, 1, std::vector<uint8_t>{5, 6, 7, 8});
  CopyIntoBuffer(*send_store, 1, 0, std::vector<uint8_t>{10, 20, 30, 40});
  ABSL_ASSERT_OK(send_store->MarkReady());

  ::tpu_sync::proto::StartWeightTransferRequest recv_req;
  recv_req.set_uuid(kUuid);
  recv_req.set_plan_id(kRecvPlanId);
  recv_req.mutable_push_receive();
  recv_req.set_timeout_ms(10000);
  ABSL_ASSERT_OK(client->Call(recv_ctrl, recv_req));

  ::tpu_sync::proto::StartWeightTransferRequest send_req;
  send_req.set_uuid(kUuid);
  send_req.set_plan_id(kSendPlanId);
  send_req.mutable_push_send();
  send_req.set_timeout_ms(10000);
  ABSL_ASSERT_OK(client->Call(send_ctrl, send_req));

  ::tpu_sync::proto::WaitWeightTransferRequest wait_req;
  wait_req.set_uuid(kUuid);
  wait_req.set_timeout_ms(10000);
  ABSL_ASSERT_OK(client->Call(send_ctrl, wait_req));
  ABSL_ASSERT_OK(client->Call(recv_ctrl, wait_req));

  EXPECT_THAT(recv_store->GetBuffer(0, 0),
              IsOkAndHolds(ElementsAre(1, 2, 3, 4, 5, 6, 7, 8)));
  EXPECT_THAT(recv_store->GetBuffer(1, 0),
              IsOkAndHolds(ElementsAre(0, 10, 20, 30, 40, 0)));

  sender->Shutdown();
  receiver->Shutdown();
  orchestrator->Shutdown();
}

TEST_P(WeightTransferManagerControlPipeTest,
       StartTransferDispatchesPullSendAndPullReceiveInParallel) {
  const ControlPipeConfig ctrl_config = MakeControlConfig(GetParam());
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferManager> manager,
      WeightTransferManager::Create(
          WeightTransferManager::Options{.control_pipe_config = ctrl_config}));
  TF_ASSERT_OK_AND_ASSIGN(int port, manager->Start());
  const std::string expected_ctrl = LocalAddress(port);
  ASSERT_EQ(manager->controller_address(), expected_ctrl);

  // All 2 source workers and 3 destination workers must enter their handlers
  // concurrently so source dispatch does not block destination dispatch.
  TimedBarrier all_workers_barrier(5);
  auto worker_handler =
      [&](const ::tpu_sync::proto::StartWeightTransferRequest& /*req*/)
      -> absl::Status {
    if (!all_workers_barrier.ArriveAndWait(absl::Seconds(5))) {
      return absl::DeadlineExceededError(
          "Source and destination workers were not dispatched concurrently");
    }
    return absl::OkStatus();
  };

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<MockWorkerServer> src_w0,
                       MockWorkerServer::Create(ctrl_config, worker_handler));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<MockWorkerServer> src_w1,
                       MockWorkerServer::Create(ctrl_config, worker_handler));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<MockWorkerServer> dst0_w0,
                       MockWorkerServer::Create(ctrl_config, worker_handler));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<MockWorkerServer> dst0_w1,
                       MockWorkerServer::Create(ctrl_config, worker_handler));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<MockWorkerServer> dst1_w0,
                       MockWorkerServer::Create(ctrl_config, worker_handler));

  TF_ASSERT_OK_AND_ASSIGN(
      JobEntity src_job,
      JobEntity::Create(
          "trainer-0",
          {
              JobEntity::Worker{.control_endpoint = src_w0->endpoint()},
              JobEntity::Worker{.control_endpoint = src_w1->endpoint()},
          }));
  TF_ASSERT_OK_AND_ASSIGN(
      JobEntity dst_job_0,
      JobEntity::Create(
          "sampler-0",
          {
              JobEntity::Worker{.control_endpoint = dst0_w0->endpoint()},
              JobEntity::Worker{.control_endpoint = dst0_w1->endpoint()},
          }));
  TF_ASSERT_OK_AND_ASSIGN(
      JobEntity dst_job_1,
      JobEntity::Create(
          "sampler-1",
          {JobEntity::Worker{.control_endpoint = dst1_w0->endpoint()}}));

  constexpr uint64_t kUuid = 42;
  constexpr uint64_t kPlanId = 99;
  tsl::Future<void> future = manager->StartTransfer(
      src_job, {dst_job_0, dst_job_1}, kUuid, kPlanId, absl::Seconds(10));
  ABSL_ASSERT_OK(future.Await());

  for (const MockWorkerServer* src_worker : {src_w0.get(), src_w1.get()}) {
    const auto reqs = src_worker->requests();
    ASSERT_EQ(reqs.size(), 1);
    EXPECT_EQ(reqs[0].uuid(), kUuid);
    EXPECT_EQ(reqs[0].plan_id(), kPlanId);
    ASSERT_TRUE(reqs[0].has_pull_send());
    EXPECT_EQ(reqs[0].pull_send().controller_address(), expected_ctrl);
    EXPECT_GT(reqs[0].timeout_ms(), 0);
  }
  for (const MockWorkerServer* dst_worker :
       {dst0_w0.get(), dst0_w1.get(), dst1_w0.get()}) {
    const auto reqs = dst_worker->requests();
    ASSERT_EQ(reqs.size(), 1);
    EXPECT_EQ(reqs[0].uuid(), kUuid);
    EXPECT_EQ(reqs[0].plan_id(), kPlanId);
    ASSERT_TRUE(reqs[0].has_pull_receive());
    EXPECT_EQ(reqs[0].pull_receive().controller_address(), expected_ctrl);
    EXPECT_GT(reqs[0].timeout_ms(), 0);
  }

  manager->Shutdown();
}

TEST_P(WeightTransferManagerControlPipeTest,
       StartTransferPropagatesSourceFailure) {
  const ControlPipeConfig ctrl_config = MakeControlConfig(GetParam());
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferManager> manager,
      WeightTransferManager::Create(
          WeightTransferManager::Options{.control_pipe_config = ctrl_config}));
  TF_ASSERT_OK_AND_ASSIGN(int port, manager->Start());
  EXPECT_THAT(port, Gt(0));

  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<MockWorkerServer> src_ok,
      MockWorkerServer::Create(
          ctrl_config,
          [](const ::tpu_sync::proto::StartWeightTransferRequest&) {
            return absl::OkStatus();
          }));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<MockWorkerServer> src_fail,
      MockWorkerServer::Create(
          ctrl_config,
          [](const ::tpu_sync::proto::StartWeightTransferRequest&) {
            return absl::InternalError("source worker failed");
          }));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<MockWorkerServer> dst_worker,
      MockWorkerServer::Create(
          ctrl_config,
          [](const ::tpu_sync::proto::StartWeightTransferRequest&) {
            return absl::OkStatus();
          }));

  TF_ASSERT_OK_AND_ASSIGN(
      JobEntity src_job,
      JobEntity::Create(
          "trainer-0",
          {
              JobEntity::Worker{.control_endpoint = src_ok->endpoint()},
              JobEntity::Worker{.control_endpoint = src_fail->endpoint()},
          }));
  TF_ASSERT_OK_AND_ASSIGN(
      JobEntity dst_job,
      JobEntity::Create(
          "sampler-0",
          {JobEntity::Worker{.control_endpoint = dst_worker->endpoint()}}));

  EXPECT_THAT(
      manager
          ->StartTransfer(src_job, {dst_job}, /*uuid=*/7,
                          /*plan_id=*/3, absl::Seconds(5))
          .Await(),
      StatusIs(absl::StatusCode::kInternal, HasSubstr(src_fail->endpoint())));
  EXPECT_EQ(dst_worker->requests().size(), 1);

  manager->Shutdown();
}

TEST_P(WeightTransferManagerControlPipeTest,
       StartTransferPropagatesDestinationFailure) {
  const ControlPipeConfig ctrl_config = MakeControlConfig(GetParam());
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferManager> manager,
      WeightTransferManager::Create(
          WeightTransferManager::Options{.control_pipe_config = ctrl_config}));
  TF_ASSERT_OK_AND_ASSIGN(int port, manager->Start());
  EXPECT_THAT(port, Gt(0));

  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<MockWorkerServer> src_worker,
      MockWorkerServer::Create(
          ctrl_config,
          [](const ::tpu_sync::proto::StartWeightTransferRequest&) {
            return absl::OkStatus();
          }));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<MockWorkerServer> dst_ok,
      MockWorkerServer::Create(
          ctrl_config,
          [](const ::tpu_sync::proto::StartWeightTransferRequest&) {
            return absl::OkStatus();
          }));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<MockWorkerServer> dst_fail,
      MockWorkerServer::Create(
          ctrl_config,
          [](const ::tpu_sync::proto::StartWeightTransferRequest&) {
            return absl::UnavailableError("receiver busy");
          }));

  TF_ASSERT_OK_AND_ASSIGN(
      JobEntity src_job,
      JobEntity::Create(
          "trainer-0",
          {JobEntity::Worker{.control_endpoint = src_worker->endpoint()}}));
  TF_ASSERT_OK_AND_ASSIGN(
      JobEntity dst_job,
      JobEntity::Create(
          "sampler-0",
          {
              JobEntity::Worker{.control_endpoint = dst_ok->endpoint()},
              JobEntity::Worker{.control_endpoint = dst_fail->endpoint()},
          }));

  EXPECT_THAT(manager
                  ->StartTransfer(src_job, {dst_job}, /*uuid=*/8,
                                  /*plan_id=*/4, absl::ZeroDuration())
                  .Await(),
              StatusIs(absl::StatusCode::kUnavailable,
                       HasSubstr(dst_fail->endpoint())));
  ASSERT_EQ(src_worker->requests().size(), 1);
  EXPECT_EQ(src_worker->requests()[0].timeout_ms(), 0);

  manager->Shutdown();
}

TEST_P(WeightTransferManagerControlPipeTest,
       InstallWeightsDispatchesInParallel) {
  const ControlPipeConfig ctrl_config = MakeControlConfig(GetParam());
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferManager> manager,
      WeightTransferManager::Create(
          WeightTransferManager::Options{.control_pipe_config = ctrl_config}));
  TF_ASSERT_OK_AND_ASSIGN(int port, manager->Start());
  EXPECT_THAT(port, Gt(0));

  TimedBarrier all_workers_barrier(3);
  auto install_handler =
      [&](const ::tpu_sync::proto::InstallWeightsRequest& /*req*/)
      -> absl::Status {
    if (!all_workers_barrier.ArriveAndWait(absl::Seconds(5))) {
      return absl::DeadlineExceededError(
          "Destination workers were not dispatched concurrently");
    }
    return absl::OkStatus();
  };

  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<MockWorkerServer> dst0_w0,
      MockWorkerServer::CreateForInstall(ctrl_config, install_handler));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<MockWorkerServer> dst0_w1,
      MockWorkerServer::CreateForInstall(ctrl_config, install_handler));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<MockWorkerServer> dst1_w0,
      MockWorkerServer::CreateForInstall(ctrl_config, install_handler));

  TF_ASSERT_OK_AND_ASSIGN(
      JobEntity dst_job_0,
      JobEntity::Create(
          "sampler-0",
          {
              JobEntity::Worker{.control_endpoint = dst0_w0->endpoint()},
              JobEntity::Worker{.control_endpoint = dst0_w1->endpoint()},
          }));
  TF_ASSERT_OK_AND_ASSIGN(
      JobEntity dst_job_1,
      JobEntity::Create(
          "sampler-1",
          {JobEntity::Worker{.control_endpoint = dst1_w0->endpoint()}}));

  constexpr uint64_t kUuid = 55;
  tsl::Future<void> future =
      manager->InstallWeights({dst_job_0, dst_job_1}, kUuid, absl::Seconds(10));
  ABSL_ASSERT_OK(future.Await());

  for (const MockWorkerServer* dst_worker :
       {dst0_w0.get(), dst0_w1.get(), dst1_w0.get()}) {
    const auto reqs = dst_worker->install_requests();
    ASSERT_EQ(reqs.size(), 1);
    EXPECT_EQ(reqs[0].uuid(), kUuid);
    EXPECT_GT(reqs[0].timeout_ms(), 0);
  }

  manager->Shutdown();
}

TEST_P(WeightTransferManagerControlPipeTest,
       InstallWeightsPropagatesDestinationFailure) {
  const ControlPipeConfig ctrl_config = MakeControlConfig(GetParam());
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferManager> manager,
      WeightTransferManager::Create(
          WeightTransferManager::Options{.control_pipe_config = ctrl_config}));
  TF_ASSERT_OK_AND_ASSIGN(int port, manager->Start());
  EXPECT_THAT(port, Gt(0));

  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<MockWorkerServer> dst_ok,
      MockWorkerServer::CreateForInstall(
          ctrl_config, [](const ::tpu_sync::proto::InstallWeightsRequest&) {
            return absl::OkStatus();
          }));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<MockWorkerServer> dst_fail,
      MockWorkerServer::CreateForInstall(
          ctrl_config, [](const ::tpu_sync::proto::InstallWeightsRequest&) {
            return absl::FailedPreconditionError("no staged weights");
          }));

  TF_ASSERT_OK_AND_ASSIGN(
      JobEntity dst_job,
      JobEntity::Create(
          "sampler-0",
          {
              JobEntity::Worker{.control_endpoint = dst_ok->endpoint()},
              JobEntity::Worker{.control_endpoint = dst_fail->endpoint()},
          }));

  constexpr uint64_t kUuid = 56;
  EXPECT_THAT(
      manager->InstallWeights({dst_job}, kUuid, absl::ZeroDuration()).Await(),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               HasSubstr(dst_fail->endpoint())));
  ASSERT_EQ(dst_ok->install_requests().size(), 1);
  EXPECT_EQ(dst_ok->install_requests()[0].uuid(), kUuid);
  EXPECT_EQ(dst_ok->install_requests()[0].timeout_ms(), 0);

  manager->Shutdown();
}

::tpu_sync::proto::HostTransferPlan MakeV2ManagerPlan(
    ::tpu_sync::proto::PlanRole role, int32_t host_id, int32_t tensor_index,
    int32_t dst_host = 0, int32_t dst_slot = 0) {
  ::tpu_sync::proto::HostTransferPlan plan;
  plan.set_role(role);
  plan.set_host_id(host_id);
  ::tpu_sync::proto::TensorTransferPlan* t = plan.add_tensors();
  t->set_tensor_index(tensor_index);
  t->set_staging_format(::tpu_sync::proto::STAGING_FORMAT_ROW_MAJOR_LOGICAL);
  ::tpu_sync::proto::CopyOp* op = t->add_ops();
  op->set_src_host(role == ::tpu_sync::proto::PLAN_ROLE_SEND ? host_id : 0);
  op->set_src_local_shard_idx(0);
  ::tpu_sync::proto::DstTarget* target = op->add_dst_targets();
  target->set_host(role == ::tpu_sync::proto::PLAN_ROLE_RECV ? host_id
                                                             : dst_host);
  target->add_local_shard_indices(dst_slot);
  op->mutable_desc()->set_run_bytes(64);
  return plan;
}

TEST_P(WeightTransferManagerControlPipeTest,
       ServesV2HostPlansByPlanIdAndDrivesWorkerFetch) {
  const ControlPipeConfig ctrl_config = MakeControlConfig(GetParam());
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferManager> orchestrator,
      WeightTransferManager::Create(
          WeightTransferManager::Options{.control_pipe_config = ctrl_config}));

  // Register SEND host 0, SEND host 1, and RECV host 0 under distinct
  // plan_ids.
  constexpr uint64_t kSendHost0PlanId = 500;
  constexpr uint64_t kSendHost1PlanId = 501;
  constexpr uint64_t kRecvHost0PlanId = 502;
  ABSL_ASSERT_OK(orchestrator->RegisterHostTransferPlan(
      kSendHost0PlanId, MakeV2ManagerPlan(::tpu_sync::proto::PLAN_ROLE_SEND, 0,
                                          /*tensor_index=*/0, /*dst_host=*/0,
                                          /*dst_slot=*/0)));
  ABSL_ASSERT_OK(orchestrator->RegisterHostTransferPlan(
      kSendHost1PlanId, MakeV2ManagerPlan(::tpu_sync::proto::PLAN_ROLE_SEND, 1,
                                          /*tensor_index=*/20, /*dst_host=*/1,
                                          /*dst_slot=*/1)));
  ABSL_ASSERT_OK(orchestrator->RegisterHostTransferPlan(
      kRecvHost0PlanId, MakeV2ManagerPlan(::tpu_sync::proto::PLAN_ROLE_RECV, 0,
                                          /*tensor_index=*/0)));
  EXPECT_THAT(
      orchestrator->RegisterHostTransferPlan(
          kSendHost0PlanId,
          MakeV2ManagerPlan(::tpu_sync::proto::PLAN_ROLE_SEND, 0, 0)),
      StatusIs(absl::StatusCode::kAlreadyExists));

  TF_ASSERT_OK_AND_ASSIGN(int orch_port, orchestrator->Start());
  const std::string orch_ctrl = LocalAddress(orch_port);
  std::unique_ptr<ControlPipeClient> client =
      CreateControlPipeClient(ctrl_config);

  // Verify FetchTransferPlan delivers exact per-host HostTransferPlan by
  // plan_id over both gRPC and TCP control pipes.
  auto fetch = [&](uint64_t plan_id) {
    ::tpu_sync::proto::FetchTransferPlanRequest req;
    req.set_plan_id(plan_id);
    return client->Call(orch_ctrl, req);
  };

  {
    TF_ASSERT_OK_AND_ASSIGN(::tpu_sync::proto::FetchTransferPlanResponse resp,
                         fetch(kSendHost0PlanId));
    EXPECT_EQ(resp.plan_id(), kSendHost0PlanId);
    EXPECT_TRUE(resp.bundle_specs().empty());
    ASSERT_TRUE(resp.has_host_plan());
    EXPECT_EQ(resp.host_plan().role(), ::tpu_sync::proto::PLAN_ROLE_SEND);
    EXPECT_EQ(resp.host_plan().host_id(), 0);
    EXPECT_EQ(resp.host_plan().tensors(0).tensor_index(), 0);
  }
  {
    TF_ASSERT_OK_AND_ASSIGN(::tpu_sync::proto::FetchTransferPlanResponse resp,
                         fetch(kSendHost1PlanId));
    ASSERT_TRUE(resp.has_host_plan());
    EXPECT_EQ(resp.host_plan().host_id(), 1);
    EXPECT_EQ(resp.host_plan().tensors(0).tensor_index(), 20);
  }
  {
    TF_ASSERT_OK_AND_ASSIGN(::tpu_sync::proto::FetchTransferPlanResponse resp,
                         fetch(kRecvHost0PlanId));
    ASSERT_TRUE(resp.has_host_plan());
    EXPECT_EQ(resp.host_plan().role(), ::tpu_sync::proto::PLAN_ROLE_RECV);
    EXPECT_EQ(resp.host_plan().tensors(0).tensor_index(), 0);
  }
  EXPECT_THAT(fetch(kRecvHost0PlanId + 1),
              StatusIs(absl::StatusCode::kNotFound));

  // Sender and receiver workers fetch their V2 HostTransferPlans from the
  // orchestrator and transfer 64 bytes end-to-end.
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> send_store,
                       HostStagingStore::CreateAllocated({64}, 1));
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> recv_store,
                       HostStagingStore::CreateAllocated({64}, 1));
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> send_buf,
                       send_store->GetMutableBuffer(0, 0));
  for (size_t i = 0; i < send_buf.size(); ++i) {
    send_buf[i] = static_cast<uint8_t>(i + 1);
  }
  ABSL_ASSERT_OK(send_store->MarkReady(0));

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightTransferEngine> sender,
                       WeightTransferEngine::Create(
                           send_store, WeightTransferEngine::Options{
                                           .control_pipe_config = ctrl_config,
                                           .transfer_plan_holder = orch_ctrl,
                                       }));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightTransferEngine> receiver,
                       WeightTransferEngine::Create(
                           recv_store, WeightTransferEngine::Options{
                                           .control_pipe_config = ctrl_config,
                                           .transfer_plan_holder = orch_ctrl,
                                       }));
  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts send_ports,
                       sender->Start());
  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts recv_ports,
                       receiver->Start());
  const std::string send_ctrl = LocalAddress(send_ports.control_port);
  const std::string recv_ctrl = LocalAddress(recv_ports.control_port);
  const std::string recv_data = LocalAddress(recv_ports.data_port);

  ::tpu_sync::proto::StartWeightTransferRequest recv_req;
  recv_req.set_uuid(900);
  recv_req.set_plan_id(kRecvHost0PlanId);
  recv_req.mutable_push_receive();
  ABSL_ASSERT_OK(client->Call(recv_ctrl, recv_req));

  ::tpu_sync::proto::StartWeightTransferRequest send_req;
  send_req.set_uuid(900);
  send_req.set_plan_id(kSendHost0PlanId);
  auto* dst_job = send_req.mutable_push_send()->add_dst_jobs();
  dst_job->set_job_id("sampler-0");
  auto* w0 = dst_job->add_workers();
  w0->set_control_endpoint(recv_ctrl);
  auto* d0 = w0->add_devices();
  d0->set_device_id(0);
  d0->add_data_endpoints(recv_data);
  ABSL_ASSERT_OK(client->Call(send_ctrl, send_req));

  ::tpu_sync::proto::WaitWeightTransferRequest wait_req;
  wait_req.set_uuid(900);
  wait_req.set_timeout_ms(10000);
  ABSL_ASSERT_OK(client->Call(send_ctrl, wait_req));
  ABSL_ASSERT_OK(client->Call(recv_ctrl, wait_req));

  TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> recv_buf,
                       recv_store->GetBuffer(0, 0));
  EXPECT_EQ(std::vector<uint8_t>(recv_buf.begin(), recv_buf.end()),
            std::vector<uint8_t>(send_buf.begin(), send_buf.end()));

  // Missing plan on orchestrator returns NotFoundError to the worker.
  send_req.set_uuid(901);
  send_req.set_plan_id(kSendHost1PlanId + 99);
  EXPECT_THAT(client->Call(send_ctrl, send_req),
              StatusIs(absl::StatusCode::kNotFound));

  sender->Shutdown();
  receiver->Shutdown();
  orchestrator->Shutdown();
  EXPECT_THAT(orchestrator->RegisterHostTransferPlan(
                  kRecvHost0PlanId + 1,
                  MakeV2ManagerPlan(::tpu_sync::proto::PLAN_ROLE_SEND, 0, 1)),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

INSTANTIATE_TEST_SUITE_P(
    Backends, WeightTransferManagerControlPipeTest,
    ::testing::Values(ControlPipeBackendType::kGrpc,
                      ControlPipeBackendType::kTcp),
    [](const ::testing::TestParamInfo<ControlPipeBackendType>& info) {
      return std::string(ControlPipeBackendTypeName(info.param));
    });

}  // namespace
}  // namespace tpu_raiden::weight_sync

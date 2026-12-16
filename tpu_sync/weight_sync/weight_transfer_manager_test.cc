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
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xla/tsl/platform/statusor.h"  // IWYU pragma: keep
#include "tpu_sync/common/control_pipe/control_pipe_client.h"
#include "tpu_sync/common/control_pipe/control_pipe_types.h"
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
using ::testing::UnorderedElementsAre;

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

TEST(WeightTransferManagerTest, LifecycleAndValidation) {
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferManager> manager,
      WeightTransferManager::Create(WeightTransferManager::Options{}));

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
  EXPECT_THAT(manager->Start(),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  // Outbound RPC methods are currently unimplemented stubs.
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
  EXPECT_THAT(manager->StartTransfer(src_job, {dst_job}, /*uuid=*/10,
                                     /*plan_id=*/1, absl::Seconds(1)),
              StatusIs(absl::StatusCode::kUnimplemented));
  EXPECT_THAT(manager->WaitTransfer({dst_job}, /*uuid=*/10, absl::Seconds(1)),
              StatusIs(absl::StatusCode::kUnimplemented));
  EXPECT_THAT(manager->InstallWeights({dst_job}, /*uuid=*/10, absl::Seconds(1)),
              StatusIs(absl::StatusCode::kUnimplemented));

  // Shutdown is idempotent and rejects subsequent operations.
  manager->Shutdown();
  manager->Shutdown();
  EXPECT_THAT(manager->Start(),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(manager->RegisterTransferPlan(/*plan_id=*/2, MakeTestPlan(2)),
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
    req.set_mode(::tpu_sync::proto::WEIGHT_TRANSFER_MODE_PUSH_RECEIVE);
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
  recv_req.set_mode(::tpu_sync::proto::WEIGHT_TRANSFER_MODE_PUSH_RECEIVE);
  recv_req.set_timeout_ms(10000);
  ABSL_ASSERT_OK(client->Call(recv_ctrl, recv_req));

  ::tpu_sync::proto::StartWeightTransferRequest send_req;
  send_req.set_uuid(kUuid);
  send_req.set_plan_id(kSendPlanId);
  send_req.set_mode(::tpu_sync::proto::WEIGHT_TRANSFER_MODE_PUSH_SEND);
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

INSTANTIATE_TEST_SUITE_P(
    Backends, WeightTransferManagerControlPipeTest,
    ::testing::Values(ControlPipeBackendType::kGrpc,
                      ControlPipeBackendType::kTcp),
    [](const ::testing::TestParamInfo<ControlPipeBackendType>& info) {
      return std::string(ControlPipeBackendTypeName(info.param));
    });

}  // namespace
}  // namespace tpu_raiden::weight_sync

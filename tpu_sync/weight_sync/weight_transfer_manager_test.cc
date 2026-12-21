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
#include <atomic>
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
#include "tpu_sync/weight_sync/host_staging_store.h"
#include "tpu_sync/weight_sync/job_entity.h"
#include "tpu_sync/weight_sync/weight_transfer_engine.h"
#include "tpu_sync/weight_sync/weight_transfer_rpc_traits.h"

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
  using WaitHandler = std::function<absl::Status(
      const ::tpu_sync::proto::WaitWeightTransferRequest&)>;

  static absl::StatusOr<std::unique_ptr<MockWorkerServer>> Create(
      const ControlPipeConfig& config, Handler handler,
      InstallHandler install_handler = nullptr,
      WaitHandler wait_handler = nullptr) {
    std::unique_ptr<ControlPipeServer> server = CreateControlPipeServer(config);
    auto mock = std::unique_ptr<MockWorkerServer>(new MockWorkerServer(
        std::move(server), std::move(handler), std::move(install_handler),
        std::move(wait_handler)));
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
    mock->server_->dispatcher()
        .RegisterHandler<::tpu_sync::proto::WaitWeightTransferRequest>(
            [raw](const ControlContext& /*ctx*/,
                  const ::tpu_sync::proto::WaitWeightTransferRequest& req)
                -> absl::StatusOr<
                    ::tpu_sync::proto::WaitWeightTransferResponse> {
              {
                absl::MutexLock lock(raw->mu_);
                raw->wait_requests_.push_back(req);
              }
              if (raw->wait_handler_ != nullptr) {
                absl::Status status = raw->wait_handler_(req);
                if (!status.ok()) {
                  return status;
                }
              }
              return ::tpu_sync::proto::WaitWeightTransferResponse{};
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

  static absl::StatusOr<std::unique_ptr<MockWorkerServer>> CreateForWait(
      const ControlPipeConfig& config, WaitHandler wait_handler) {
    return Create(config, /*handler=*/nullptr, /*install_handler=*/nullptr,
                  std::move(wait_handler));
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

  std::vector<::tpu_sync::proto::WaitWeightTransferRequest> wait_requests()
      const {
    absl::MutexLock lock(mu_);
    return wait_requests_;
  }

 private:
  MockWorkerServer(std::unique_ptr<ControlPipeServer> server, Handler handler,
                   InstallHandler install_handler, WaitHandler wait_handler)
      : server_(std::move(server)),
        handler_(std::move(handler)),
        install_handler_(std::move(install_handler)),
        wait_handler_(std::move(wait_handler)) {}

  std::unique_ptr<ControlPipeServer> server_;
  Handler handler_;
  InstallHandler install_handler_;
  WaitHandler wait_handler_;
  std::string endpoint_;
  mutable absl::Mutex mu_;
  std::vector<::tpu_sync::proto::StartWeightTransferRequest> requests_;
  std::vector<::tpu_sync::proto::InstallWeightsRequest> install_requests_;
  std::vector<::tpu_sync::proto::WaitWeightTransferRequest> wait_requests_;
};

ControlPipeConfig MakeControlConfig(ControlPipeBackendType backend) {
  ControlPipeConfig config;
  config.backend_type = backend;
  config.allow_legacy_framing = false;
  return config;
}

std::string LocalAddress(int port) { return absl::StrCat("127.0.0.1:", port); }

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

::tpu_sync::proto::HostTransferPlan MakeTwoLayerHostPlan(
    ::tpu_sync::proto::PlanRole role) {
  ::tpu_sync::proto::HostTransferPlan plan;
  plan.set_role(role);
  plan.set_host_id(0);
  {
    auto* tensor = plan.add_tensors();
    tensor->set_tensor_index(0);
    tensor->set_staging_format(
        ::tpu_sync::proto::STAGING_FORMAT_ROW_MAJOR_LOGICAL);
    {
      auto* op = tensor->add_ops();
      op->set_src_host(0);
      op->set_src_local_shard_idx(0);
      auto* target = op->add_dst_targets();
      target->set_host(0);
      target->add_local_shard_indices(0);
      op->mutable_desc()->set_src_byte_offset(0);
      op->mutable_desc()->set_dst_byte_offset(0);
      op->mutable_desc()->set_run_bytes(4);
    }
    {
      auto* op = tensor->add_ops();
      op->set_src_host(0);
      op->set_src_local_shard_idx(1);
      auto* target = op->add_dst_targets();
      target->set_host(0);
      target->add_local_shard_indices(0);
      op->mutable_desc()->set_src_byte_offset(0);
      op->mutable_desc()->set_dst_byte_offset(4);
      op->mutable_desc()->set_run_bytes(4);
    }
  }
  {
    auto* tensor = plan.add_tensors();
    tensor->set_tensor_index(1);
    tensor->set_staging_format(
        ::tpu_sync::proto::STAGING_FORMAT_ROW_MAJOR_LOGICAL);
    auto* op = tensor->add_ops();
    op->set_src_host(0);
    op->set_src_local_shard_idx(0);
    auto* target = op->add_dst_targets();
    target->set_host(0);
    target->add_local_shard_indices(0);
    op->mutable_desc()->set_src_byte_offset(0);
    op->mutable_desc()->set_dst_byte_offset(1);
    op->mutable_desc()->set_run_bytes(4);
  }
  return plan;
}

::tpu_sync::proto::JobEntityProto MakeSingleHostJobProto(
    const std::string& job_id, const std::string& data_endpoint) {
  ::tpu_sync::proto::JobEntityProto job;
  job.set_job_id(job_id);
  auto* device = job.add_workers()->add_devices();
  device->set_device_id(0);
  device->add_data_endpoints(data_endpoint);
  return job;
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

  // StartTransfer, WaitTransfer, and InstallWeights require Start() first.
  EXPECT_THAT(manager
                  ->StartTransfer(src_job, {dst_job}, /*uuid=*/10,
                                  /*plan_id=*/1, absl::Seconds(1))
                  .Await(),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(manager->WaitTransfer({dst_job}, /*uuid=*/10, absl::Seconds(1)),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(
      manager->InstallWeights({dst_job}, /*uuid=*/10, absl::Seconds(1)).Await(),
      StatusIs(absl::StatusCode::kFailedPrecondition));

  // Single-host plan validation before Start().
  auto make_host_plan = [](::tpu_sync::proto::PlanRole role, int32_t host_id) {
    ::tpu_sync::proto::HostTransferPlan plan;
    plan.set_role(role);
    plan.set_host_id(host_id);
    return plan;
  };
  const auto valid_send_0 =
      make_host_plan(::tpu_sync::proto::PLAN_ROLE_SEND, 0);
  const auto valid_recv_0 =
      make_host_plan(::tpu_sync::proto::PLAN_ROLE_RECV, 0);
  EXPECT_THAT(manager->RegisterHostTransferPlan(
                  /*plan_id=*/1,
                  make_host_plan(::tpu_sync::proto::PLAN_ROLE_UNSPECIFIED, 0)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      manager->RegisterHostTransferPlan(
          /*plan_id=*/1, make_host_plan(::tpu_sync::proto::PLAN_ROLE_SEND, -1)),
      StatusIs(absl::StatusCode::kInvalidArgument));
  ABSL_ASSERT_OK(
      manager->RegisterHostTransferPlan(/*plan_id=*/1, valid_send_0));
  EXPECT_THAT(manager->RegisterHostTransferPlan(/*plan_id=*/1, valid_send_0),
              StatusIs(absl::StatusCode::kAlreadyExists));

  // Logical V2 host-plan registration validation.
  EXPECT_THAT(manager->RegisterTransferPlan(/*plan_id=*/40, {}, {valid_recv_0}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("send_plans")));
  EXPECT_THAT(manager->RegisterTransferPlan(/*plan_id=*/40, {valid_send_0}, {}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("recv_plans")));
  EXPECT_THAT(manager->RegisterTransferPlan(
                  /*plan_id=*/40, {valid_recv_0}, {valid_recv_0}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("send_plans[0]")));
  EXPECT_THAT(manager->RegisterTransferPlan(
                  /*plan_id=*/40, {valid_send_0}, {valid_send_0}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("recv_plans[0]")));
  EXPECT_THAT(manager->RegisterTransferPlan(
                  /*plan_id=*/40,
                  {make_host_plan(::tpu_sync::proto::PLAN_ROLE_SEND, 1)},
                  {valid_recv_0}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("host_id=1")));
  EXPECT_THAT(manager->RegisterTransferPlan(
                  /*plan_id=*/1, {valid_send_0}, {valid_recv_0}),
              StatusIs(absl::StatusCode::kAlreadyExists));
  constexpr uint64_t kPushPlanId = 42;
  ABSL_ASSERT_OK(manager->RegisterTransferPlan(kPushPlanId, {valid_send_0},
                                               {valid_recv_0}));
  EXPECT_THAT(manager->RegisterTransferPlan(kPushPlanId, {valid_send_0},
                                            {valid_recv_0}),
              StatusIs(absl::StatusCode::kAlreadyExists));
  EXPECT_THAT(manager->RegisterHostTransferPlan(kPushPlanId, valid_send_0),
              StatusIs(absl::StatusCode::kAlreadyExists));
  // Registered V2 plan still requires Start() before StartTransfer().
  EXPECT_THAT(manager
                  ->StartTransfer(src_job, {dst_job}, /*uuid=*/10, kPushPlanId,
                                  absl::Seconds(1))
                  .Await(),
              StatusIs(absl::StatusCode::kFailedPrecondition));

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

  // WaitTransfer argument validation.
  EXPECT_THAT(
      manager->WaitTransfer(/*dsts=*/{}, /*uuid=*/10, absl::Seconds(1)),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("destination")));
  EXPECT_THAT(manager->WaitTransfer({dst_job}, /*uuid=*/0, absl::Seconds(1)),
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("uuid")));
  EXPECT_THAT(
      manager->WaitTransfer(
          {dst_job},
          static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1,
          absl::Seconds(1)),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("uuid")));
  EXPECT_THAT(manager->WaitTransfer({dst_job}, /*uuid=*/10, absl::Seconds(-1)),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("timeout")));
  EXPECT_THAT(
      manager->WaitTransfer({dst_job}, /*uuid=*/10, absl::InfiniteDuration()),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("timeout")));

  // Push-mode StartTransfer argument validation against registered V2 plan.
  TF_ASSERT_OK_AND_ASSIGN(
      JobEntity two_worker_src,
      JobEntity::Create("trainer-2w",
                        {
                            JobEntity::Worker{.control_endpoint = "127.0.0.1:10"},
                            JobEntity::Worker{.control_endpoint = "127.0.0.1:11"},
                        }));
  TF_ASSERT_OK_AND_ASSIGN(
      JobEntity two_worker_dst,
      JobEntity::Create(
          "sampler-2w",
          {
              JobEntity::Worker{
                  .control_endpoint = "127.0.0.1:20",
                  .devices = {JobEntity::Device{
                      .device_id = 0, .data_endpoints = {"127.0.0.1:2020"}}},
              },
              JobEntity::Worker{
                  .control_endpoint = "127.0.0.1:21",
                  .devices = {JobEntity::Device{
                      .device_id = 1, .data_endpoints = {"127.0.0.1:2021"}}},
              },
          }));
  EXPECT_THAT(manager
                  ->StartTransfer(two_worker_src, {dst_job}, /*uuid=*/10,
                                  kPushPlanId, absl::Seconds(1))
                  .Await(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("source worker")));
  EXPECT_THAT(manager
                  ->StartTransfer(src_job, {two_worker_dst}, /*uuid=*/10,
                                  kPushPlanId, absl::Seconds(1))
                  .Await(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("destination worker")));
  EXPECT_THAT(manager
                  ->StartTransfer(src_job, {dst_job, dst_job}, /*uuid=*/10,
                                  kPushPlanId, absl::Seconds(1))
                  .Await(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("duplicate job_id")));
  TF_ASSERT_OK_AND_ASSIGN(
      JobEntity dst_no_devices,
      JobEntity::Create(
          "sampler-no-dev",
          {JobEntity::Worker{.control_endpoint = "127.0.0.1:3"}}));
  EXPECT_THAT(manager
                  ->StartTransfer(src_job, {dst_no_devices}, /*uuid=*/10,
                                  kPushPlanId, absl::Seconds(1))
                  .Await(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("at least one device")));
  TF_ASSERT_OK_AND_ASSIGN(
      JobEntity dst_no_data_ep,
      JobEntity::Create(
          "sampler-no-ep",
          {JobEntity::Worker{
              .control_endpoint = "127.0.0.1:4",
              .devices = {JobEntity::Device{.device_id = 0}},
          }}));
  EXPECT_THAT(manager
                  ->StartTransfer(src_job, {dst_no_data_ep}, /*uuid=*/10,
                                  kPushPlanId, absl::Seconds(1))
                  .Await(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("data_endpoint")));

  // Shutdown is idempotent and rejects subsequent operations.
  manager->Shutdown();
  manager->Shutdown();
  EXPECT_THAT(manager->controller_address(), IsEmpty());
  EXPECT_THAT(manager->Start(),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(manager->RegisterHostTransferPlan(/*plan_id=*/2, valid_send_0),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(manager->RegisterTransferPlan(/*plan_id=*/43, {valid_send_0},
                                            {valid_recv_0}),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(manager
                  ->StartTransfer(src_job, {dst_job}, /*uuid=*/10,
                                  /*plan_id=*/1, absl::Seconds(1))
                  .Await(),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(manager
                  ->StartTransfer(src_job, {dst_job}, /*uuid=*/10, kPushPlanId,
                                  absl::Seconds(1))
                  .Await(),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(manager->WaitTransfer({dst_job}, /*uuid=*/10, absl::Seconds(1)),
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
  ABSL_ASSERT_OK(orchestrator->RegisterHostTransferPlan(
      kRecvPlanId, MakeTwoLayerHostPlan(::tpu_sync::proto::PLAN_ROLE_RECV)));
  ABSL_ASSERT_OK(orchestrator->RegisterHostTransferPlan(
      kSendPlanId, MakeTwoLayerHostPlan(::tpu_sync::proto::PLAN_ROLE_SEND)));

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
  *send_req.mutable_push_send()->add_dst_jobs() =
      MakeSingleHostJobProto("receiver", LocalAddress(recv_ports.data_port));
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

  // All 2 source workers must enter Phase 1 concurrently, and all 4 destination
  // workers across 2 destination jobs must enter Phase 2 concurrently.
  TimedBarrier src_barrier(2);
  TimedBarrier dst_barrier(4);
  auto src_handler =
      [&](const ::tpu_sync::proto::StartWeightTransferRequest& /*req*/)
      -> absl::Status {
    if (!src_barrier.ArriveAndWait(absl::Seconds(5))) {
      return absl::DeadlineExceededError(
          "Source workers were not dispatched concurrently");
    }
    return absl::OkStatus();
  };
  auto dst_handler =
      [&](const ::tpu_sync::proto::StartWeightTransferRequest& /*req*/)
      -> absl::Status {
    if (!dst_barrier.ArriveAndWait(absl::Seconds(5))) {
      return absl::DeadlineExceededError(
          "Destination workers were not dispatched concurrently");
    }
    return absl::OkStatus();
  };

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<MockWorkerServer> src_w0,
                       MockWorkerServer::Create(ctrl_config, src_handler));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<MockWorkerServer> src_w1,
                       MockWorkerServer::Create(ctrl_config, src_handler));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<MockWorkerServer> dst0_w0,
                       MockWorkerServer::Create(ctrl_config, dst_handler));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<MockWorkerServer> dst0_w1,
                       MockWorkerServer::Create(ctrl_config, dst_handler));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<MockWorkerServer> dst1_w0,
                       MockWorkerServer::Create(ctrl_config, dst_handler));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<MockWorkerServer> dst1_w1,
                       MockWorkerServer::Create(ctrl_config, dst_handler));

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
          {
              JobEntity::Worker{.control_endpoint = dst1_w0->endpoint()},
              JobEntity::Worker{.control_endpoint = dst1_w1->endpoint()},
          }));

  ::tpu_sync::proto::HostTransferPlan single_plan =
      MakeV2ManagerPlan(::tpu_sync::proto::PLAN_ROLE_SEND, 0, 0);
  auto* b0 = single_plan.add_bundles();
  b0->set_bundle_id(0);
  b0->add_tensor_indices(0);
  auto* b1 = single_plan.add_bundles();
  b1->set_bundle_id(1);
  b1->add_tensor_indices(0);

  constexpr uint64_t kUuid = 42;
  constexpr uint64_t kPlanId = 99;
  ABSL_ASSERT_OK(
      manager->RegisterHostTransferPlan(kPlanId, std::move(single_plan)));
  tsl::Future<void> future = manager->StartTransfer(
      src_job, {dst_job_0, dst_job_1}, kUuid, kPlanId, absl::Seconds(10));
  ABSL_ASSERT_OK(future.Await());

  for (const MockWorkerServer* src_worker : {src_w0.get(), src_w1.get()}) {
    const auto reqs = src_worker->requests();
    ASSERT_EQ(reqs.size(), 1);
    EXPECT_EQ(reqs[0].uuid(), kUuid);
    ASSERT_TRUE(reqs[0].has_pull_send());
    EXPECT_THAT(reqs[0].pull_send().bundle_controllers(),
                UnorderedElementsAre(::testing::Pair(0, src_w0->endpoint()),
                                     ::testing::Pair(1, src_w1->endpoint())));
    EXPECT_GT(reqs[0].timeout_ms(), 0);
  }
  for (const MockWorkerServer* dst_worker :
       {dst0_w0.get(), dst0_w1.get(), dst1_w0.get(), dst1_w1.get()}) {
    const auto reqs = dst_worker->requests();
    ASSERT_EQ(reqs.size(), 1);
    EXPECT_EQ(reqs[0].uuid(), kUuid);
    ASSERT_TRUE(reqs[0].has_pull_receive());
    EXPECT_THAT(reqs[0].pull_receive().bundle_controllers(),
                UnorderedElementsAre(::testing::Pair(0, src_w0->endpoint()),
                                     ::testing::Pair(1, src_w1->endpoint())));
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
      JobEntity::Create("sampler-0",
                        {JobEntity::Worker{
                            .control_endpoint = dst_worker->endpoint(),
                            .devices = {{
                                .device_id = 0,
                                .data_endpoints = {"10.0.0.1:9000"},
                            }},
                        }}));

  ABSL_ASSERT_OK(manager->RegisterTransferPlan(
      3,
      {
          MakeV2ManagerPlan(::tpu_sync::proto::PLAN_ROLE_SEND, 0, 0),
          MakeV2ManagerPlan(::tpu_sync::proto::PLAN_ROLE_SEND, 1, 1),
      },
      {MakeV2ManagerPlan(::tpu_sync::proto::PLAN_ROLE_RECV, 0, 0)}));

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
      JobEntity::Create("sampler-0",
                        {
                            JobEntity::Worker{
                                .control_endpoint = dst_ok->endpoint(),
                                .devices = {{
                                    .device_id = 0,
                                    .data_endpoints = {"10.0.0.1:9000"},
                                }},
                            },
                            JobEntity::Worker{
                                .control_endpoint = dst_fail->endpoint(),
                                .devices = {{
                                    .device_id = 1,
                                    .data_endpoints = {"10.0.0.2:9000"},
                                }},
                            },
                        }));

  ABSL_ASSERT_OK(manager->RegisterTransferPlan(
      4, {MakeV2ManagerPlan(::tpu_sync::proto::PLAN_ROLE_SEND, 0, 0)},
      {
          MakeV2ManagerPlan(::tpu_sync::proto::PLAN_ROLE_RECV, 0, 0),
          MakeV2ManagerPlan(::tpu_sync::proto::PLAN_ROLE_RECV, 1, 1),
      }));

  EXPECT_THAT(manager
                  ->StartTransfer(src_job, {dst_job}, /*uuid=*/8,
                                  /*plan_id=*/4, absl::ZeroDuration())
                  .Await(),
              StatusIs(absl::StatusCode::kUnavailable,
                       HasSubstr(dst_fail->endpoint())));
  ASSERT_EQ(src_worker->requests().size(), 0);
  ASSERT_EQ(dst_ok->requests().size(), 1);
  EXPECT_EQ(dst_ok->requests()[0].timeout_ms(), 0);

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

  TF_ASSERT_OK_AND_ASSIGN(
      JobEntity src_job,
      JobEntity::Create("trainer-0",
                        {JobEntity::Worker{
                            .control_endpoint = send_ctrl,
                            .devices = {JobEntity::Device{
                                .device_id = 0,
                                .data_endpoints = {LocalAddress(
                                    send_ports.data_port)},
                            }},
                        }}));
  TF_ASSERT_OK_AND_ASSIGN(
      JobEntity dst_job,
      JobEntity::Create("sampler-0",
                        {JobEntity::Worker{
                            .control_endpoint = recv_ctrl,
                            .devices = {JobEntity::Device{
                                .device_id = 0,
                                .data_endpoints = {recv_data},
                            }},
                        }}));

  // Register a logical V2 transfer plan under one plan_id and drive the
  // 64-byte worker-to-worker transfer via WeightTransferManager.
  constexpr uint64_t kLogicalPlanId = 600;
  ABSL_ASSERT_OK(orchestrator->RegisterTransferPlan(
      kLogicalPlanId,
      {MakeV2ManagerPlan(::tpu_sync::proto::PLAN_ROLE_SEND, 0,
                         /*tensor_index=*/0, /*dst_host=*/0, /*dst_slot=*/0)},
      {MakeV2ManagerPlan(::tpu_sync::proto::PLAN_ROLE_RECV, 0,
                         /*tensor_index=*/0)}));
  ABSL_ASSERT_OK(orchestrator
                     ->StartTransfer(src_job, {dst_job}, /*uuid=*/900,
                                     kLogicalPlanId, absl::Seconds(10))
                     .Await());
  ABSL_ASSERT_OK(
      orchestrator->WaitTransfer({dst_job, src_job}, /*uuid=*/900,
                                 absl::Seconds(10)));

  TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> recv_buf,
                       recv_store->GetBuffer(0, 0));
  EXPECT_EQ(std::vector<uint8_t>(recv_buf.begin(), recv_buf.end()),
            std::vector<uint8_t>(send_buf.begin(), send_buf.end()));

  // Unregistered plan_id returns NotFoundError when workers try to fetch it.
  EXPECT_THAT(orchestrator
                  ->StartTransfer(src_job, {dst_job}, /*uuid=*/901,
                                  kLogicalPlanId + 99, absl::Seconds(10))
                  .Await(),
              StatusIs(absl::StatusCode::kNotFound));

  sender->Shutdown();
  receiver->Shutdown();
  orchestrator->Shutdown();
  EXPECT_THAT(orchestrator->RegisterHostTransferPlan(
                  kRecvHost0PlanId + 1,
                  MakeV2ManagerPlan(::tpu_sync::proto::PLAN_ROLE_SEND, 0, 1)),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST_P(WeightTransferManagerControlPipeTest,
       WaitTransferDispatchesInParallelAndPropagatesFailure) {
  const ControlPipeConfig ctrl_config = MakeControlConfig(GetParam());
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferManager> manager,
      WeightTransferManager::Create(
          WeightTransferManager::Options{.control_pipe_config = ctrl_config}));
  TF_ASSERT_OK_AND_ASSIGN(int port, manager->Start());
  EXPECT_THAT(port, Gt(0));

  TimedBarrier all_workers_barrier(3);
  auto wait_handler =
      [&](const ::tpu_sync::proto::WaitWeightTransferRequest& /*req*/)
      -> absl::Status {
    if (!all_workers_barrier.ArriveAndWait(absl::Seconds(5))) {
      return absl::DeadlineExceededError(
          "WaitTransfer workers were not dispatched concurrently");
    }
    return absl::OkStatus();
  };
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<MockWorkerServer> dst0_w0,
      MockWorkerServer::CreateForWait(ctrl_config, wait_handler));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<MockWorkerServer> dst0_w1,
      MockWorkerServer::CreateForWait(ctrl_config, wait_handler));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<MockWorkerServer> dst1_w0,
      MockWorkerServer::CreateForWait(ctrl_config, wait_handler));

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

  constexpr uint64_t kUuid = 61;
  ABSL_ASSERT_OK(
      manager->WaitTransfer({dst_job_0, dst_job_1}, kUuid, absl::Seconds(10)));
  for (const MockWorkerServer* worker :
       {dst0_w0.get(), dst0_w1.get(), dst1_w0.get()}) {
    const auto reqs = worker->wait_requests();
    ASSERT_EQ(reqs.size(), 1);
    EXPECT_EQ(reqs[0].uuid(), kUuid);
    EXPECT_GT(reqs[0].timeout_ms(), 0);
  }

  // Propagate failure and preserve timeout_ms == 0 when timeout is ZeroDuration.
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<MockWorkerServer> ok_worker,
      MockWorkerServer::CreateForWait(
          ctrl_config, [](const ::tpu_sync::proto::WaitWeightTransferRequest&) {
            return absl::OkStatus();
          }));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<MockWorkerServer> fail_worker,
      MockWorkerServer::CreateForWait(
          ctrl_config, [](const ::tpu_sync::proto::WaitWeightTransferRequest&) {
            return absl::DeadlineExceededError("worker wait timed out");
          }));
  TF_ASSERT_OK_AND_ASSIGN(
      JobEntity mixed_job,
      JobEntity::Create(
          "sampler-mixed",
          {
              JobEntity::Worker{.control_endpoint = ok_worker->endpoint()},
              JobEntity::Worker{.control_endpoint = fail_worker->endpoint()},
          }));
  EXPECT_THAT(
      manager->WaitTransfer({mixed_job}, kUuid + 1, absl::ZeroDuration()),
      StatusIs(absl::StatusCode::kDeadlineExceeded,
               HasSubstr(fail_worker->endpoint())));
  ASSERT_EQ(ok_worker->wait_requests().size(), 1);
  EXPECT_EQ(ok_worker->wait_requests()[0].timeout_ms(), 0);

  manager->Shutdown();
}

TEST_P(WeightTransferManagerControlPipeTest,
       StartTransferPushModeArmsReceiversBeforeSendersAndHandlesFailures) {
  const ControlPipeConfig ctrl_config = MakeControlConfig(GetParam());
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferManager> manager,
      WeightTransferManager::Create(
          WeightTransferManager::Options{.control_pipe_config = ctrl_config}));
  TF_ASSERT_OK_AND_ASSIGN(int port, manager->Start());
  EXPECT_THAT(port, Gt(0));

  // All 4 receivers must enter concurrently and finish before any of the 2
  // senders enters, and both senders must then enter concurrently.
  TimedBarrier recv_barrier(4);
  TimedBarrier send_barrier(2);
  std::atomic<int> armed_receivers{0};
  auto recv_handler =
      [&](const ::tpu_sync::proto::StartWeightTransferRequest& req)
      -> absl::Status {
    if (!req.has_push_receive()) {
      return absl::InvalidArgumentError("expected push_receive");
    }
    if (!recv_barrier.ArriveAndWait(absl::Seconds(5))) {
      return absl::DeadlineExceededError("receivers not dispatched in parallel");
    }
    armed_receivers.fetch_add(1, std::memory_order_acq_rel);
    return absl::OkStatus();
  };
  auto send_handler =
      [&](const ::tpu_sync::proto::StartWeightTransferRequest& req)
      -> absl::Status {
    if (!req.has_push_send()) {
      return absl::InvalidArgumentError("expected push_send");
    }
    if (armed_receivers.load(std::memory_order_acquire) != 4) {
      return absl::FailedPreconditionError(
          "push_send arrived before all receivers were armed");
    }
    if (!send_barrier.ArriveAndWait(absl::Seconds(5))) {
      return absl::DeadlineExceededError("senders not dispatched in parallel");
    }
    return absl::OkStatus();
  };

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<MockWorkerServer> src_w0,
                       MockWorkerServer::Create(ctrl_config, send_handler));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<MockWorkerServer> src_w1,
                       MockWorkerServer::Create(ctrl_config, send_handler));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<MockWorkerServer> dst0_w0,
                       MockWorkerServer::Create(ctrl_config, recv_handler));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<MockWorkerServer> dst0_w1,
                       MockWorkerServer::Create(ctrl_config, recv_handler));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<MockWorkerServer> dst1_w0,
                       MockWorkerServer::Create(ctrl_config, recv_handler));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<MockWorkerServer> dst1_w1,
                       MockWorkerServer::Create(ctrl_config, recv_handler));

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
              JobEntity::Worker{
                  .control_endpoint = dst0_w0->endpoint(),
                  .devices = {JobEntity::Device{
                      .device_id = 0,
                      .data_endpoints = {"10.0.0.1:9000", "10.0.1.1:9000"},
                  }},
              },
              JobEntity::Worker{
                  .control_endpoint = dst0_w1->endpoint(),
                  .devices = {JobEntity::Device{
                      .device_id = 1,
                      .data_endpoints = {"10.0.0.2:9000"},
                  }},
              },
          }));
  TF_ASSERT_OK_AND_ASSIGN(
      JobEntity dst_job_1,
      JobEntity::Create(
          "sampler-1",
          {
              JobEntity::Worker{
                  .control_endpoint = dst1_w0->endpoint(),
                  .devices = {JobEntity::Device{
                      .device_id = 0,
                      .data_endpoints = {"10.0.2.1:9000"},
                  }},
              },
              JobEntity::Worker{
                  .control_endpoint = dst1_w1->endpoint(),
                  .devices = {JobEntity::Device{
                      .device_id = 1,
                      .data_endpoints = {"10.0.2.2:9000"},
                  }},
              },
          }));

  constexpr uint64_t kUuid = 77;
  constexpr uint64_t kPlanId = 100;
  ABSL_ASSERT_OK(manager->RegisterTransferPlan(
      kPlanId,
      {
          MakeV2ManagerPlan(::tpu_sync::proto::PLAN_ROLE_SEND, 0,
                            /*tensor_index=*/0),
          MakeV2ManagerPlan(::tpu_sync::proto::PLAN_ROLE_SEND, 1,
                            /*tensor_index=*/1),
      },
      {
          MakeV2ManagerPlan(::tpu_sync::proto::PLAN_ROLE_RECV, 0,
                            /*tensor_index=*/0),
          MakeV2ManagerPlan(::tpu_sync::proto::PLAN_ROLE_RECV, 1,
                            /*tensor_index=*/1),
      }));
  ABSL_ASSERT_OK(manager
                     ->StartTransfer(src_job, {dst_job_0, dst_job_1}, kUuid,
                                     kPlanId, absl::Seconds(10))
                     .Await());

  ASSERT_EQ(dst0_w0->requests().size(), 1);
  ASSERT_EQ(dst0_w1->requests().size(), 1);
  ASSERT_EQ(dst1_w0->requests().size(), 1);
  ASSERT_EQ(dst1_w1->requests().size(), 1);
  ASSERT_EQ(src_w0->requests().size(), 1);
  ASSERT_EQ(src_w1->requests().size(), 1);

  const uint64_t recv_h0_id = dst0_w0->requests()[0].plan_id();
  const uint64_t recv_h1_id = dst0_w1->requests()[0].plan_id();
  const uint64_t send_h0_id = src_w0->requests()[0].plan_id();
  const uint64_t send_h1_id = src_w1->requests()[0].plan_id();
  EXPECT_EQ(dst1_w0->requests()[0].plan_id(), recv_h0_id);
  EXPECT_EQ(dst1_w1->requests()[0].plan_id(), recv_h1_id);
  EXPECT_NE(recv_h0_id, recv_h1_id);
  EXPECT_NE(send_h0_id, send_h1_id);
  EXPECT_NE(send_h0_id, recv_h0_id);

  // Verify the internally minted plan IDs resolve to the expected per-host
  // HostTransferPlans via FetchTransferPlanRequest.
  std::unique_ptr<ControlPipeClient> client =
      CreateControlPipeClient(ctrl_config);
  auto fetch_host_plan = [&](uint64_t internal_id) {
    ::tpu_sync::proto::FetchTransferPlanRequest req;
    req.set_plan_id(internal_id);
    return client->Call(LocalAddress(port), req);
  };
  {
    TF_ASSERT_OK_AND_ASSIGN(auto resp, fetch_host_plan(send_h0_id));
    ASSERT_TRUE(resp.has_host_plan());
    EXPECT_EQ(resp.host_plan().role(), ::tpu_sync::proto::PLAN_ROLE_SEND);
    EXPECT_EQ(resp.host_plan().host_id(), 0);
    EXPECT_EQ(resp.host_plan().tensors(0).tensor_index(), 0);
  }
  {
    TF_ASSERT_OK_AND_ASSIGN(auto resp, fetch_host_plan(send_h1_id));
    ASSERT_TRUE(resp.has_host_plan());
    EXPECT_EQ(resp.host_plan().role(), ::tpu_sync::proto::PLAN_ROLE_SEND);
    EXPECT_EQ(resp.host_plan().host_id(), 1);
    EXPECT_EQ(resp.host_plan().tensors(0).tensor_index(), 1);
  }
  {
    TF_ASSERT_OK_AND_ASSIGN(auto resp, fetch_host_plan(recv_h0_id));
    ASSERT_TRUE(resp.has_host_plan());
    EXPECT_EQ(resp.host_plan().role(), ::tpu_sync::proto::PLAN_ROLE_RECV);
    EXPECT_EQ(resp.host_plan().host_id(), 0);
  }
  {
    TF_ASSERT_OK_AND_ASSIGN(auto resp, fetch_host_plan(recv_h1_id));
    ASSERT_TRUE(resp.has_host_plan());
    EXPECT_EQ(resp.host_plan().role(), ::tpu_sync::proto::PLAN_ROLE_RECV);
    EXPECT_EQ(resp.host_plan().host_id(), 1);
  }

  for (const MockWorkerServer* src_worker : {src_w0.get(), src_w1.get()}) {
    const auto reqs = src_worker->requests();
    ASSERT_EQ(reqs.size(), 1);
    const auto& req = reqs[0];
    EXPECT_EQ(req.uuid(), kUuid);
    EXPECT_GT(req.timeout_ms(), 0);
    ASSERT_TRUE(req.has_push_send());
    ASSERT_EQ(req.push_send().dst_jobs_size(), 2);
    EXPECT_EQ(req.push_send().dst_jobs(0).job_id(), "sampler-0");
    EXPECT_THAT(
        req.push_send().dst_jobs(0).workers(0).devices(0).data_endpoints(),
        ElementsAre("10.0.0.1:9000", "10.0.1.1:9000"));
    EXPECT_EQ(req.push_send().dst_jobs(1).job_id(), "sampler-1");
    EXPECT_THAT(
        req.push_send().dst_jobs(1).workers(1).devices(0).data_endpoints(),
        ElementsAre("10.0.2.2:9000"));
  }

  constexpr uint64_t kSinglePlanId = 101;
  ABSL_ASSERT_OK(manager->RegisterTransferPlan(
      kSinglePlanId,
      {MakeV2ManagerPlan(::tpu_sync::proto::PLAN_ROLE_SEND, 0, 0)},
      {MakeV2ManagerPlan(::tpu_sync::proto::PLAN_ROLE_RECV, 0, 0)}));

  // Receiver failure aborts without sending push_send to any source worker.
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<MockWorkerServer> src_unused,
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
            return absl::UnavailableError("receiver failed to arm");
          }));
  TF_ASSERT_OK_AND_ASSIGN(
      JobEntity src_single,
      JobEntity::Create(
          "trainer-single",
          {JobEntity::Worker{.control_endpoint = src_unused->endpoint()}}));
  TF_ASSERT_OK_AND_ASSIGN(
      JobEntity dst_fail_job,
      JobEntity::Create(
          "sampler-fail",
          {JobEntity::Worker{
              .control_endpoint = dst_fail->endpoint(),
              .devices = {JobEntity::Device{
                  .device_id = 0,
                  .data_endpoints = {"10.0.3.1:9000"},
              }},
          }}));
  EXPECT_THAT(manager
                  ->StartTransfer(src_single, {dst_fail_job}, kUuid + 1,
                                  kSinglePlanId, absl::Seconds(5))
                  .Await(),
              StatusIs(absl::StatusCode::kUnavailable,
                       HasSubstr(dst_fail->endpoint())));
  EXPECT_THAT(src_unused->requests(), IsEmpty());

  // Sender failure propagates cleanly after receivers arm.
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<MockWorkerServer> src_fail,
      MockWorkerServer::Create(
          ctrl_config,
          [](const ::tpu_sync::proto::StartWeightTransferRequest&) {
            return absl::InternalError("sender failed to start");
          }));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<MockWorkerServer> dst_ok,
      MockWorkerServer::Create(
          ctrl_config,
          [](const ::tpu_sync::proto::StartWeightTransferRequest&) {
            return absl::OkStatus();
          }));
  TF_ASSERT_OK_AND_ASSIGN(
      JobEntity src_fail_job,
      JobEntity::Create(
          "trainer-fail",
          {JobEntity::Worker{.control_endpoint = src_fail->endpoint()}}));
  TF_ASSERT_OK_AND_ASSIGN(
      JobEntity dst_ok_job,
      JobEntity::Create(
          "sampler-ok",
          {JobEntity::Worker{
              .control_endpoint = dst_ok->endpoint(),
              .devices = {JobEntity::Device{
                  .device_id = 0,
                  .data_endpoints = {"10.0.3.2:9000"},
              }},
          }}));
  EXPECT_THAT(manager
                  ->StartTransfer(src_fail_job, {dst_ok_job}, kUuid + 2,
                                  kSinglePlanId, absl::Seconds(5))
                  .Await(),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr(src_fail->endpoint())));
  EXPECT_EQ(dst_ok->requests().size(), 1);

  manager->Shutdown();
}

TEST_P(WeightTransferManagerControlPipeTest,
       StartTransferAssignsBundleControllersAcrossSrcWorkers) {
  const ControlPipeConfig ctrl_config = MakeControlConfig(GetParam());

  auto make_bundled_host_plan = [](absl::Span<const uint64_t> bundle_ids) {
    ::tpu_sync::proto::HostTransferPlan plan =
        MakeV2ManagerPlan(::tpu_sync::proto::PLAN_ROLE_SEND, 0, 0);
    for (uint64_t bundle_id : bundle_ids) {
      auto* b = plan.add_bundles();
      b->set_bundle_id(bundle_id);
      b->add_tensor_indices(0);
    }
    return plan;
  };

  auto ok_handler = [](const ::tpu_sync::proto::StartWeightTransferRequest&) {
    return absl::OkStatus();
  };
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<MockWorkerServer> src_w0,
                       MockWorkerServer::Create(ctrl_config, ok_handler));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<MockWorkerServer> src_w1,
                       MockWorkerServer::Create(ctrl_config, ok_handler));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<MockWorkerServer> src_w2,
                       MockWorkerServer::Create(ctrl_config, ok_handler));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<MockWorkerServer> dst_w0,
                       MockWorkerServer::Create(ctrl_config, ok_handler));

  TF_ASSERT_OK_AND_ASSIGN(
      JobEntity src_job,
      JobEntity::Create(
          "trainer-0",
          {
              JobEntity::Worker{.control_endpoint = src_w0->endpoint()},
              JobEntity::Worker{.control_endpoint = src_w1->endpoint()},
              JobEntity::Worker{.control_endpoint = src_w2->endpoint()},
          }));
  TF_ASSERT_OK_AND_ASSIGN(
      JobEntity dst_job,
      JobEntity::Create(
          "sampler-0",
          {JobEntity::Worker{.control_endpoint = dst_w0->endpoint()}}));

  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferManager> manager,
      WeightTransferManager::Create(WeightTransferManager::Options{
          .control_pipe_config = ctrl_config,
      }));
  TF_ASSERT_OK_AND_ASSIGN(int port, manager->Start());
  EXPECT_THAT(port, Gt(0));
  // Register out of order to verify deterministic round-robin on sorted IDs.
  ABSL_ASSERT_OK(manager->RegisterHostTransferPlan(
      500, make_bundled_host_plan({40ULL, 10ULL, 30ULL, 20ULL})));
  ABSL_ASSERT_OK(manager->RegisterHostTransferPlan(
      501, make_bundled_host_plan({1ULL, 2ULL, 3ULL})));
  // Fewer bundles than source workers: uses one source worker per bundle.
  ABSL_ASSERT_OK(manager->RegisterHostTransferPlan(
      502, make_bundled_host_plan({8ULL, 5ULL})));

  ABSL_ASSERT_OK(manager
                     ->StartTransfer(src_job, {dst_job}, /*uuid=*/70,
                                     /*plan_id=*/500, absl::Seconds(5))
                     .Await());
  ABSL_ASSERT_OK(manager
                     ->StartTransfer(src_job, {dst_job}, /*uuid=*/71,
                                     /*plan_id=*/501, absl::Seconds(5))
                     .Await());
  ABSL_ASSERT_OK(manager
                     ->StartTransfer(src_job, {dst_job}, /*uuid=*/72,
                                     /*plan_id=*/502, absl::Seconds(5))
                     .Await());
  // Unregistered plan is rejected because per-bundle controllers are enforced.
  EXPECT_THAT(manager
                  ->StartTransfer(src_job, {dst_job}, /*uuid=*/73,
                                  /*plan_id=*/999, absl::Seconds(5))
                  .Await(),
              StatusIs(absl::StatusCode::kNotFound));

  const auto src_reqs = src_w0->requests();
  const auto dst_reqs = dst_w0->requests();
  ASSERT_EQ(src_reqs.size(), 3);
  ASSERT_EQ(dst_reqs.size(), 3);

  EXPECT_THAT(src_reqs[0].pull_send().bundle_controllers(),
              UnorderedElementsAre(::testing::Pair(10, src_w0->endpoint()),
                                   ::testing::Pair(20, src_w1->endpoint()),
                                   ::testing::Pair(30, src_w2->endpoint()),
                                   ::testing::Pair(40, src_w0->endpoint())));
  EXPECT_THAT(dst_reqs[0].pull_receive().bundle_controllers(),
              UnorderedElementsAre(::testing::Pair(10, src_w0->endpoint()),
                                   ::testing::Pair(20, src_w1->endpoint()),
                                   ::testing::Pair(30, src_w2->endpoint()),
                                   ::testing::Pair(40, src_w0->endpoint())));

  EXPECT_THAT(src_reqs[1].pull_send().bundle_controllers(),
              UnorderedElementsAre(::testing::Pair(1, src_w0->endpoint()),
                                   ::testing::Pair(2, src_w1->endpoint()),
                                   ::testing::Pair(3, src_w2->endpoint())));
  EXPECT_THAT(dst_reqs[1].pull_receive().bundle_controllers(),
              UnorderedElementsAre(::testing::Pair(1, src_w0->endpoint()),
                                   ::testing::Pair(2, src_w1->endpoint()),
                                   ::testing::Pair(3, src_w2->endpoint())));

  EXPECT_THAT(src_reqs[2].pull_send().bundle_controllers(),
              UnorderedElementsAre(::testing::Pair(5, src_w0->endpoint()),
                                   ::testing::Pair(8, src_w1->endpoint())));
  EXPECT_THAT(dst_reqs[2].pull_receive().bundle_controllers(),
              UnorderedElementsAre(::testing::Pair(5, src_w0->endpoint()),
                                   ::testing::Pair(8, src_w1->endpoint())));
  manager->Shutdown();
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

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

#include <algorithm>
#include <atomic>
#include <chrono>  // NOLINT(build/c++11)
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/mutex.h"
#include "absl/synchronization/notification.h"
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
#include "tpu_sync/transport/transfer_session.h"
#include "tpu_sync/weight_sync/host_staging_store.h"
#include "tpu_sync/weight_sync/transfer_plan_cache.h"
#include "tpu_sync/weight_sync/weight_transfer_rpc_traits.h"
#include "tpu_sync/weight_sync/weight_transfer_spec.h"

namespace tpu_raiden::weight_sync {

class WeightTransferEngineTestPeer {
 public:
  static tsl::Future<> GetTransferDoneFuture(const WeightTransferEngine& engine,
                                             uint64_t uuid) {
    return engine.GetTransferDoneFuture(uuid);
  }

  static absl::Status StartTransfer(
      WeightTransferEngine& engine,
      const ::tpu_sync::proto::StartWeightTransferRequest& request) {
    return engine.StartTransfer(request);
  }

  static absl::Status InstallWeights(
      WeightTransferEngine& engine,
      const ::tpu_sync::proto::InstallWeightsRequest& request) {
    return engine.InstallWeights(request);
  }

  static void SetBeforeSessionStart(
      WeightTransferEngine& engine,
      std::function<void(::tpu_raiden::TransferSession&)> hook) {
    absl::MutexLock lock(engine.mu_);
    engine.before_session_start_for_test_ = std::move(hook);
  }
};

namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::Gt;
using ::testing::HasSubstr;
using ::testing::UnorderedElementsAre;

// Minimal test subclass of HostStagingStore with programmable D2H/H2D hooks.
class FakeHostStagingStore final : public HostStagingStore {
 public:
  using StageFn = std::function<absl::Status(uint64_t, HostStagingStore&)>;
  using InstallFn =
      std::function<absl::Status(uint64_t, const HostStagingStore&)>;

  static absl::StatusOr<std::shared_ptr<FakeHostStagingStore>> Create(
      absl::Span<const size_t> shard_byte_sizes, size_t num_shards,
      StageFn stage_fn = nullptr, InstallFn install_fn = nullptr,
      std::function<void()> on_release = nullptr) {
    std::vector<std::vector<BufferSlot>> buffers;
    buffers.reserve(shard_byte_sizes.size());
    for (size_t byte_size : shard_byte_sizes) {
      std::vector<BufferSlot> shards;
      shards.reserve(num_shards);
      for (size_t s = 0; s < num_shards; ++s) {
        auto backing = std::make_shared<std::vector<uint8_t>>(byte_size, 0);
        shards.push_back(BufferSlot{
            .data = absl::MakeSpan(*backing),
            .owner = std::move(backing),
        });
      }
      buffers.push_back(std::move(shards));
    }
    if (buffers.empty() || num_shards == 0) {
      return absl::InvalidArgumentError(
          "At least one buffer and shard required");
    }
    return std::shared_ptr<FakeHostStagingStore>(
        new FakeHostStagingStore(std::move(buffers), std::move(stage_fn),
                                 std::move(install_fn), std::move(on_release)));
  }

  void SetStageFn(StageFn stage_fn) {
    absl::MutexLock lock(hook_mu_);
    stage_fn_ = std::move(stage_fn);
  }

  void SetInstallFn(InstallFn install_fn) {
    absl::MutexLock lock(hook_mu_);
    install_fn_ = std::move(install_fn);
  }

  absl::Status StageWeights(uint64_t uuid) override {
    StageFn fn;
    {
      absl::MutexLock lock(hook_mu_);
      fn = stage_fn_;
    }
    if (fn == nullptr) {
      return absl::FailedPreconditionError("No source weights bound");
    }
    return fn(uuid, *this);
  }

  absl::Status InstallWeights(uint64_t uuid) override {
    InstallFn fn;
    {
      absl::MutexLock lock(hook_mu_);
      fn = install_fn_;
    }
    if (fn == nullptr) {
      return absl::FailedPreconditionError("No install target bound");
    }
    return fn(uuid, *this);
  }

  void ReleaseDeviceBindings() override {
    std::function<void()> on_release;
    StageFn old_stage;
    InstallFn old_install;
    {
      absl::MutexLock lock(hook_mu_);
      on_release = std::move(on_release_);
      old_stage = std::move(stage_fn_);
      old_install = std::move(install_fn_);
    }
    if (on_release != nullptr) {
      on_release();
    }
  }

 private:
  FakeHostStagingStore(std::vector<std::vector<BufferSlot>> buffers,
                       StageFn stage_fn, InstallFn install_fn,
                       std::function<void()> on_release)
      : HostStagingStore(std::move(buffers)),
        stage_fn_(std::move(stage_fn)),
        install_fn_(std::move(install_fn)),
        on_release_(std::move(on_release)) {}

  mutable absl::Mutex hook_mu_;
  StageFn stage_fn_;
  InstallFn install_fn_;
  std::function<void()> on_release_;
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

::tpu_sync::proto::FetchTransferPlanResponse ToFetchPlanResponse(
    const CompiledTransferPlan& plan) {
  ::tpu_sync::proto::FetchTransferPlanResponse resp;
  resp.set_plan_id(plan.plan_id);
  for (const WeightTransferSpec& spec : plan.bundle_specs) {
    auto* spec_proto = resp.add_bundle_specs();
    spec_proto->set_bundle_id(spec.bundle_id);
    *spec_proto->mutable_request() = spec.request;
  }
  return resp;
}

class TestPlanOrchestrator {
 public:
  using Handler = std::function<absl::StatusOr<
      ::tpu_sync::proto::FetchTransferPlanResponse>(uint64_t plan_id)>;

  static absl::StatusOr<TestPlanOrchestrator> Create(
      const ControlPipeConfig& config, Handler handler) {
    std::unique_ptr<ControlPipeServer> server = CreateControlPipeServer(config);
    server->dispatcher()
        .RegisterHandler<::tpu_sync::proto::FetchTransferPlanRequest>(
            [handler = std::move(handler)](
                const ControlContext& /*ctx*/,
                const ::tpu_sync::proto::FetchTransferPlanRequest& req) {
              return handler(req.plan_id());
            });
    absl::StatusOr<int> port = server->Start(0);
    if (!port.ok()) {
      return port.status();
    }
    return TestPlanOrchestrator(std::move(server), LocalAddress(*port));
  }

  ~TestPlanOrchestrator() {
    if (server_ != nullptr) {
      server_->Stop();
    }
  }

  TestPlanOrchestrator(TestPlanOrchestrator&&) noexcept = default;
  TestPlanOrchestrator& operator=(TestPlanOrchestrator&&) noexcept = default;

  const std::string& address() const { return address_; }

 private:
  TestPlanOrchestrator(std::unique_ptr<ControlPipeServer> server,
                       std::string address)
      : server_(std::move(server)), address_(std::move(address)) {}

  std::unique_ptr<ControlPipeServer> server_;
  std::string address_;
};

TEST(WeightTransferEngineTest, CreateValidatesArguments) {
  EXPECT_THAT(WeightTransferEngine::Create(nullptr),
              StatusIs(absl::StatusCode::kInvalidArgument));

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> store,
                       HostStagingStore::CreateAllocated({4}, 1));
  EXPECT_THAT(
      WeightTransferEngine::Create(
          store, WeightTransferEngine::Options{.data_port = -1}),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("data_port")));
  EXPECT_THAT(
      WeightTransferEngine::Create(
          store, WeightTransferEngine::Options{.data_port = 65536}),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("data_port")));
  EXPECT_THAT(
      WeightTransferEngine::Create(
          store, WeightTransferEngine::Options{.control_port = -1}),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("control_port")));
  EXPECT_THAT(
      WeightTransferEngine::Create(
          store, WeightTransferEngine::Options{.control_port = 65536}),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("control_port")));

  ControlPipeConfig invalid_grpc_config =
      MakeControlConfig(ControlPipeBackendType::kGrpc);
  invalid_grpc_config.max_frame_bytes = 0;
  EXPECT_THAT(WeightTransferEngine::Create(
                  store,
                  WeightTransferEngine::Options{
                      .control_pipe_config = invalid_grpc_config,
                  }),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("max_frame_bytes")));

  EXPECT_THAT(WeightTransferEngine::Create(
                  store,
                  WeightTransferEngine::Options{
                      .transfer_plan_holder = std::string(1025, 'a'),
                  }),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("transfer_plan_holder")));

  EXPECT_THAT(
      WeightTransferEngine::Create(
          store, WeightTransferEngine::Options{.control_mode = true}),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("host_staging")));
  EXPECT_THAT(
      WeightTransferEngine::Create(
          nullptr, WeightTransferEngine::Options{.data_port = 8080,
                                                 .control_mode = true}),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("data_port")));
  EXPECT_THAT(
      WeightTransferEngine::Create(
          nullptr,
          WeightTransferEngine::Options{
              .control_mode = true,
              .install_weights_callback =
                  [](uint64_t, const HostStagingStore&) {
                    return absl::OkStatus();
                  },
          }),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("install_weights_callback")));
  ABSL_EXPECT_OK(WeightTransferEngine::ParseControlBackend("grpc"));
  EXPECT_THAT(WeightTransferEngine::ParseControlBackend("tcp"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(WeightTransferEngine::ParseControlBackend("unknown"),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(WeightTransferEngineTest, LifecycleStartAndShutdown) {
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> store,
                       HostStagingStore::CreateAllocated({8}, 1));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightTransferEngine> engine,
                       WeightTransferEngine::Create(store));
  EXPECT_EQ(engine->host_staging(), store);

  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts ports, engine->Start());
  EXPECT_THAT(ports.data_port, Gt(0));
  EXPECT_THAT(ports.control_port, Gt(0));

  // Default control server uses gRPC.
  std::unique_ptr<ControlPipeClient> client =
      CreateControlPipeClient(MakeControlConfig(ControlPipeBackendType::kGrpc));
  ::tpu_sync::proto::StartWeightTransferRequest req;
  req.set_uuid(1);
  EXPECT_THAT(client->Call(LocalAddress(ports.control_port), req),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Double Start() fails.
  EXPECT_THAT(engine->Start(), StatusIs(absl::StatusCode::kFailedPrecondition));

  // Shutdown is idempotent and prevents restart.
  engine->Shutdown();
  engine->Shutdown();
  EXPECT_THAT(engine->Start(), StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST(WeightTransferEngineTest, DestructorShutsDownStartedAndUnstartedEngines) {
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> store,
                       HostStagingStore::CreateAllocated({8}, 1));

  {
    TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightTransferEngine> unstarted,
                         WeightTransferEngine::Create(store));
  }
  {
    TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightTransferEngine> started,
                         WeightTransferEngine::Create(store));
    ABSL_ASSERT_OK(started->Start());
  }
}

TEST(WeightTransferEngineTest, ShutdownFailsPendingStagingReadiness) {
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> store,
                       HostStagingStore::CreateAllocated({8, 8}, 1));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightTransferEngine> engine,
                       WeightTransferEngine::Create(store));
  ABSL_ASSERT_OK(engine->Start());

  ABSL_ASSERT_OK(engine->host_staging()->MarkReady(0));
  tsl::Future<> pending_layer = engine->host_staging()->GetDataReadyFuture(1);
  EXPECT_FALSE(pending_layer.IsReady());

  absl::Status waiter_status;
  std::thread waiter([&]() { waiter_status = pending_layer.Await(); });

  engine->Shutdown();
  waiter.join();

  EXPECT_THAT(waiter_status, StatusIs(absl::StatusCode::kCancelled));
  ABSL_EXPECT_OK(engine->host_staging()->GetDataReadyFuture(0).Await());
  tsl::Future<> after_shutdown = engine->host_staging()->GetDataReadyFuture(1);
  EXPECT_TRUE(after_shutdown.IsReady());
  EXPECT_THAT(after_shutdown.Await(), StatusIs(absl::StatusCode::kCancelled));
}

TEST(WeightTransferEngineTest,
     GetTransferDoneFutureReturnsNotFoundWhenUnknown) {
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> store,
                       HostStagingStore::CreateAllocated({8}, 1));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightTransferEngine> engine,
                       WeightTransferEngine::Create(store));

  tsl::Future<> missing =
      WeightTransferEngineTestPeer::GetTransferDoneFuture(*engine, 999);
  EXPECT_TRUE(missing.IsReady());
  EXPECT_THAT(missing.Await(), StatusIs(absl::StatusCode::kNotFound));
}

TEST(WeightTransferEngineTest, PlanFetchErrorsAreNotCached) {
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> store,
                       HostStagingStore::CreateAllocated({8}, 1));
  const ControlPipeConfig config =
      MakeControlConfig(ControlPipeBackendType::kGrpc);
  std::unique_ptr<ControlPipeClient> client = CreateControlPipeClient(config);

  // Without transfer_plan_holder, StartWeightTransfer fails with
  // FAILED_PRECONDITION.
  {
    TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightTransferEngine> engine,
                         WeightTransferEngine::Create(store));
    TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts ports,
                         engine->Start());
    ::tpu_sync::proto::StartWeightTransferRequest req;
    req.set_uuid(1);
    req.set_plan_id(7);
    req.mutable_push_receive();
    EXPECT_THAT(client->Call(LocalAddress(ports.control_port), req),
                StatusIs(absl::StatusCode::kFailedPrecondition,
                         HasSubstr("transfer_plan_holder")));
    engine->Shutdown();
  }

  // Invalid plans and orchestrator failures are propagated and not cached.
  std::atomic<int> calls{0};
  TF_ASSERT_OK_AND_ASSIGN(
      TestPlanOrchestrator orchestrator,
      TestPlanOrchestrator::Create(
          config,
          [&calls](uint64_t plan_id)
              -> absl::StatusOr<::tpu_sync::proto::FetchTransferPlanResponse> {
            const int attempt = ++calls;
            if (attempt == 1) {
              ::tpu_sync::proto::FetchTransferPlanResponse resp;
              resp.set_plan_id(plan_id);
              resp.add_bundle_specs()->set_bundle_id(0);
              resp.add_bundle_specs()->set_bundle_id(0);
              return resp;
            }
            if (attempt == 2) {
              return ToFetchPlanResponse(*MakeTestPlan(plan_id + 1));
            }
            return absl::UnavailableError("planner unavailable");
          }));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferEngine> engine,
      WeightTransferEngine::Create(
          store, WeightTransferEngine::Options{
                     .transfer_plan_holder = orchestrator.address(),
                 }));
  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts ports, engine->Start());
  const std::string control_addr = LocalAddress(ports.control_port);

  ::tpu_sync::proto::StartWeightTransferRequest req;
  req.set_uuid(1);
  req.set_plan_id(7);
  req.mutable_push_receive();

  EXPECT_THAT(client->Call(control_addr, req),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(client->Call(control_addr, req),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(client->Call(control_addr, req),
              StatusIs(absl::StatusCode::kUnavailable));
  EXPECT_EQ(calls.load(), 3);
  engine->Shutdown();
}

TEST(WeightTransferEngineTest, ShutdownUnblocksActivePushSendWaitingOnStaging) {
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> store,
                       HostStagingStore::CreateAllocated({4, 4}, 2));
  const ControlPipeConfig config =
      MakeControlConfig(ControlPipeBackendType::kGrpc);
  TF_ASSERT_OK_AND_ASSIGN(
      TestPlanOrchestrator orchestrator,
      TestPlanOrchestrator::Create(config, [](uint64_t plan_id) {
        return ToFetchPlanResponse(
            *MakeTwoLayerPushSendPlan(plan_id, "127.0.0.1:1"));
      }));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferEngine> engine,
      WeightTransferEngine::Create(
          store, WeightTransferEngine::Options{
                     .transfer_plan_holder = orchestrator.address(),
                 }));
  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts ports, engine->Start());

  std::unique_ptr<ControlPipeClient> client = CreateControlPipeClient(config);
  ::tpu_sync::proto::StartWeightTransferRequest req;
  req.set_uuid(55);
  req.set_plan_id(1);
  req.mutable_push_send();
  ABSL_ASSERT_OK(client->Call(LocalAddress(ports.control_port), req));
  tsl::Future<> done_future =
      WeightTransferEngineTestPeer::GetTransferDoneFuture(*engine, 55);
  EXPECT_FALSE(done_future.IsReady());

  // Shutdown fails pending staging readiness so the worker blocked on
  // GetDataReadyFuture wakes immediately and joins cleanly.
  engine->Shutdown();
  EXPECT_THAT(done_future.Await(), StatusIs(absl::StatusCode::kCancelled));
}

TEST(WeightTransferEngineTest, StartTransferSelectsRequestedBundleSubset) {
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> recv_store,
                       HostStagingStore::CreateAllocated({4, 4}, 1));
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> send_store,
                       HostStagingStore::CreateAllocated({4, 4}, 1));
  const ControlPipeConfig config =
      MakeControlConfig(ControlPipeBackendType::kGrpc);

  auto recv_plan = std::make_shared<CompiledTransferPlan>();
  recv_plan->plan_id = 9;
  {
    ::tpu_sync::rpc::StartTransferRequest b0;
    (*b0.mutable_expected_layer_chunk_counts())[0] = 1;
    recv_plan->bundle_specs.push_back(
        WeightTransferSpec{.bundle_id = 0, .request = std::move(b0)});
  }
  {
    ::tpu_sync::rpc::StartTransferRequest b1;
    (*b1.mutable_expected_layer_chunk_counts())[1] = 1;
    recv_plan->bundle_specs.push_back(
        WeightTransferSpec{.bundle_id = 1, .request = std::move(b1)});
  }

  TF_ASSERT_OK_AND_ASSIGN(
      TestPlanOrchestrator recv_orchestrator,
      TestPlanOrchestrator::Create(
          config,
          [recv_plan](uint64_t plan_id)
              -> absl::StatusOr<::tpu_sync::proto::FetchTransferPlanResponse> {
            if (plan_id != 9) {
              return absl::NotFoundError("unknown plan_id");
            }
            return ToFetchPlanResponse(*recv_plan);
          }));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferEngine> receiver,
      WeightTransferEngine::Create(
          recv_store, WeightTransferEngine::Options{
                          .transfer_plan_holder = recv_orchestrator.address(),
                      }));
  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts recv_ports,
                       receiver->Start());

  auto send_plan = std::make_shared<CompiledTransferPlan>();
  send_plan->plan_id = 9;
  for (uint64_t bundle_id : {uint64_t{0}, uint64_t{1}}) {
    ::tpu_sync::rpc::StartTransferRequest req;
    req.set_is_sender(true);
    auto* entry = (*req.mutable_shard_push_schedules())[0].add_entries();
    entry->add_dst_peers(LocalAddress(recv_ports.data_port));
    entry->set_layer_idx(static_cast<int32_t>(bundle_id));
    entry->set_dst_shard_idx(0);
    entry->set_src_offset_bytes(0);
    entry->set_dst_offset_bytes(0);
    entry->set_size_bytes(4);
    send_plan->bundle_specs.push_back(
        WeightTransferSpec{.bundle_id = bundle_id, .request = std::move(req)});
  }

  TF_ASSERT_OK_AND_ASSIGN(
      TestPlanOrchestrator send_orchestrator,
      TestPlanOrchestrator::Create(
          config,
          [send_plan](uint64_t plan_id)
              -> absl::StatusOr<::tpu_sync::proto::FetchTransferPlanResponse> {
            if (plan_id != 9) {
              return absl::NotFoundError("unknown plan_id");
            }
            return ToFetchPlanResponse(*send_plan);
          }));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferEngine> sender,
      WeightTransferEngine::Create(
          send_store, WeightTransferEngine::Options{
                          .transfer_plan_holder = send_orchestrator.address(),
                      }));
  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts send_ports,
                       sender->Start());

  std::unique_ptr<ControlPipeClient> coordinator =
      CreateControlPipeClient(config);

  ::tpu_sync::proto::StartWeightTransferRequest recv_req;
  recv_req.set_uuid(303);
  recv_req.set_plan_id(9);
  recv_req.mutable_push_receive();
  recv_req.add_bundle_ids(1);
  ABSL_ASSERT_OK(
      coordinator->Call(LocalAddress(recv_ports.control_port), recv_req));

  CopyIntoBuffer(*send_store, 1, 0, std::vector<uint8_t>{9, 8, 7, 6});
  ABSL_ASSERT_OK(send_store->MarkReady(1));

  ::tpu_sync::proto::StartWeightTransferRequest send_req;
  send_req.set_uuid(303);
  send_req.set_plan_id(9);
  send_req.mutable_push_send();
  send_req.add_bundle_ids(1);
  ABSL_ASSERT_OK(
      coordinator->Call(LocalAddress(send_ports.control_port), send_req));

  tsl::Future<> send_done =
      WeightTransferEngineTestPeer::GetTransferDoneFuture(*sender, 303);
  tsl::Future<> recv_done =
      WeightTransferEngineTestPeer::GetTransferDoneFuture(*receiver, 303);
  ABSL_EXPECT_OK(send_done.Await());
  ABSL_EXPECT_OK(recv_done.Await());

  EXPECT_THAT(recv_store->GetBuffer(0, 0),
              IsOkAndHolds(ElementsAre(0, 0, 0, 0)));
  EXPECT_THAT(recv_store->GetBuffer(1, 0),
              IsOkAndHolds(ElementsAre(9, 8, 7, 6)));

  sender->Shutdown();
  receiver->Shutdown();
}

TEST(WeightTransferEngineTest, PlanFetchRunsWithoutHoldingEngineLock) {
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> store,
                       HostStagingStore::CreateAllocated({8}, 1));
  const ControlPipeConfig config =
      MakeControlConfig(ControlPipeBackendType::kGrpc);
  absl::Notification fetch_entered;
  absl::Notification allow_fetch_exit;
  TF_ASSERT_OK_AND_ASSIGN(
      TestPlanOrchestrator orchestrator,
      TestPlanOrchestrator::Create(config, [&](uint64_t plan_id) {
        fetch_entered.Notify();
        allow_fetch_exit.WaitForNotification();
        return ToFetchPlanResponse(*MakeTestPlan(plan_id));
      }));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferEngine> engine,
      WeightTransferEngine::Create(
          store, WeightTransferEngine::Options{
                     .transfer_plan_holder = orchestrator.address(),
                 }));
  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts ports, engine->Start());

  std::unique_ptr<ControlPipeClient> client = CreateControlPipeClient(config);
  absl::StatusOr<::tpu_sync::proto::StartWeightTransferResponse> rpc_resp;
  std::thread rpc_thread([&]() {
    ::tpu_sync::proto::StartWeightTransferRequest req;
    req.set_uuid(77);
    req.set_plan_id(1);
    req.mutable_push_receive();
    rpc_resp = client->Call(LocalAddress(ports.control_port), req);
  });

  fetch_entered.WaitForNotification();
  // Start() acquires mu_; succeeding immediately proves FetchTransferPlan runs
  // without holding mu_.
  EXPECT_THAT(engine->Start(), StatusIs(absl::StatusCode::kFailedPrecondition));
  allow_fetch_exit.Notify();
  rpc_thread.join();

  ABSL_ASSERT_OK(rpc_resp);
  engine->Shutdown();
}

TEST(WeightTransferEngineTest,
     RejectsReceiveWhileSendActiveAndRejectsStaleEpochSend) {
  const ControlPipeConfig config =
      MakeControlConfig(ControlPipeBackendType::kGrpc);
  std::unique_ptr<ControlPipeClient> client = CreateControlPipeClient(config);
  TF_ASSERT_OK_AND_ASSIGN(
      TestPlanOrchestrator orchestrator,
      TestPlanOrchestrator::Create(config, [](uint64_t plan_id) {
        if (plan_id == 1) {
          return ToFetchPlanResponse(
              *MakeTwoLayerPushSendPlan(1, "127.0.0.1:1"));
        }
        return ToFetchPlanResponse(*MakeTestPlan(plan_id));
      }));

  // Part 1: receive for the same uuid is rejected while an active send exists
  // (both when send starts first and when a receive is retried during relay).
  {
    TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> store,
                         HostStagingStore::CreateAllocated({4, 4}, 2));
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<WeightTransferEngine> engine,
        WeightTransferEngine::Create(
            store, WeightTransferEngine::Options{
                       .transfer_plan_holder = orchestrator.address(),
                   }));
    TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts ports,
                         engine->Start());
    const std::string control_addr = LocalAddress(ports.control_port);

    ::tpu_sync::proto::StartWeightTransferRequest send_req;
    send_req.set_uuid(101);
    send_req.set_plan_id(1);
    send_req.mutable_push_send();
    ABSL_ASSERT_OK(client->Call(control_addr, send_req));
    tsl::Future<> send_done =
        WeightTransferEngineTestPeer::GetTransferDoneFuture(*engine, 101);
    EXPECT_FALSE(send_done.IsReady());

    // Starting a receive for the same uuid must fail without calling Reset().
    ::tpu_sync::proto::StartWeightTransferRequest recv_req;
    recv_req.set_uuid(101);
    recv_req.set_plan_id(2);
    recv_req.mutable_push_receive();
    EXPECT_THAT(client->Call(control_addr, recv_req),
                StatusIs(absl::StatusCode::kFailedPrecondition));
    EXPECT_EQ(store->uuid(), std::nullopt);
    EXPECT_FALSE(send_done.IsReady());

    engine->Shutdown();
    EXPECT_THAT(send_done.Await(), StatusIs(absl::StatusCode::kCancelled));
  }

  // Part 2: retried receive while a relay send is active is rejected, and a
  // send for a new epoch is rejected if staging still holds the prior uuid.
  {
    TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> store,
                         HostStagingStore::CreateAllocated({4, 4}, 2));
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<WeightTransferEngine> engine,
        WeightTransferEngine::Create(
            store, WeightTransferEngine::Options{
                       .transfer_plan_holder = orchestrator.address(),
                   }));
    TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts ports,
                         engine->Start());
    const std::string control_addr = LocalAddress(ports.control_port);

    // Complete receive for epoch 201, stamping store->uuid() == 201.
    ::tpu_sync::proto::StartWeightTransferRequest recv_req;
    recv_req.set_uuid(201);
    recv_req.set_plan_id(2);
    recv_req.mutable_push_receive();
    ABSL_ASSERT_OK(client->Call(control_addr, recv_req));
    ABSL_EXPECT_OK(
        WeightTransferEngineTestPeer::GetTransferDoneFuture(*engine, 201)
            .Await());
    EXPECT_EQ(store->uuid(), 201u);

    // A send for epoch 202 before receive for 202 is rejected.
    ::tpu_sync::proto::StartWeightTransferRequest stale_send_req;
    stale_send_req.set_uuid(202);
    stale_send_req.set_plan_id(1);
    stale_send_req.mutable_push_send();
    EXPECT_THAT(
        client->Call(control_addr, stale_send_req),
        StatusIs(absl::StatusCode::kFailedPrecondition, HasSubstr("uuid=201")));

    // A send for epoch 201 succeeds, and a retried receive for epoch 201 while
    // that send is active is rejected without resetting staging.
    ::tpu_sync::proto::StartWeightTransferRequest relay_send_req;
    relay_send_req.set_uuid(201);
    relay_send_req.set_plan_id(1);
    relay_send_req.mutable_push_send();
    ABSL_ASSERT_OK(client->Call(control_addr, relay_send_req));
    tsl::Future<> send_done =
        WeightTransferEngineTestPeer::GetTransferDoneFuture(*engine, 201);
    EXPECT_FALSE(send_done.IsReady());

    EXPECT_THAT(client->Call(control_addr, recv_req),
                StatusIs(absl::StatusCode::kFailedPrecondition));
    EXPECT_FALSE(send_done.IsReady());

    engine->Shutdown();
    EXPECT_THAT(send_done.Await(), StatusIs(absl::StatusCode::kCancelled));
  }
}

TEST(WeightTransferEngineTest,
     CompletedTransferOutcomesUseBoundedFifoAndJoinSameUuidSessions) {
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> store,
                       HostStagingStore::CreateAllocated({4, 4}, 2));
  const ControlPipeConfig config =
      MakeControlConfig(ControlPipeBackendType::kGrpc);
  TF_ASSERT_OK_AND_ASSIGN(
      TestPlanOrchestrator orchestrator,
      TestPlanOrchestrator::Create(config, [](uint64_t plan_id) {
        if (plan_id == 1) {
          return ToFetchPlanResponse(
              *MakeTwoLayerPushSendPlan(1, "127.0.0.1:1"));
        }
        return ToFetchPlanResponse(*MakeTestPlan(plan_id));
      }));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferEngine> engine,
      WeightTransferEngine::Create(
          store, WeightTransferEngine::Options{
                     .transfer_plan_holder = orchestrator.address(),
                 }));
  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts ports, engine->Start());
  const std::string control_addr = LocalAddress(ports.control_port);
  std::unique_ptr<ControlPipeClient> client = CreateControlPipeClient(config);

  // Complete more than kMaxCompletedTransferOutcomes (256) epochs.
  constexpr uint64_t kFirstUuid = 500;
  constexpr uint64_t kCompletedEpochs = 260;
  for (uint64_t i = 0; i < kCompletedEpochs; ++i) {
    ::tpu_sync::proto::StartWeightTransferRequest quick_req;
    quick_req.set_uuid(kFirstUuid + i);
    quick_req.set_plan_id(2);
    quick_req.mutable_push_send();
    ABSL_ASSERT_OK(client->Call(control_addr, quick_req));
    ABSL_ASSERT_OK(WeightTransferEngineTestPeer::GetTransferDoneFuture(
                       *engine, kFirstUuid + i)
                       .Await());
  }

  // Start two concurrent sessions (one unsettled, one immediate) for the same
  // active uuid; the oldest completed epoch is evicted while the newest
  // completed epoch and the active multi-session transfer remain tracked.
  const uint64_t active_uuid = kFirstUuid + kCompletedEpochs;
  ::tpu_sync::proto::StartWeightTransferRequest active_req;
  active_req.set_uuid(active_uuid);
  active_req.set_plan_id(1);
  active_req.mutable_push_send();
  ABSL_ASSERT_OK(client->Call(control_addr, active_req));

  ::tpu_sync::proto::StartWeightTransferRequest quick_sibling_req;
  quick_sibling_req.set_uuid(active_uuid);
  quick_sibling_req.set_plan_id(2);
  quick_sibling_req.mutable_push_send();
  ABSL_ASSERT_OK(client->Call(control_addr, quick_sibling_req));

  tsl::Future<> evicted_done =
      WeightTransferEngineTestPeer::GetTransferDoneFuture(*engine, kFirstUuid);
  EXPECT_TRUE(evicted_done.IsReady());
  EXPECT_THAT(evicted_done.Await(), StatusIs(absl::StatusCode::kNotFound));
  tsl::Future<> recent_done =
      WeightTransferEngineTestPeer::GetTransferDoneFuture(
          *engine, kFirstUuid + kCompletedEpochs - 1);
  EXPECT_TRUE(recent_done.IsReady());
  ABSL_EXPECT_OK(recent_done.Await());

  // Active transfer stays unsettled until all sessions for active_uuid finish,
  // and still blocks a conflicting receive.
  tsl::Future<> active_done =
      WeightTransferEngineTestPeer::GetTransferDoneFuture(*engine, active_uuid);
  EXPECT_FALSE(active_done.IsReady());
  ::tpu_sync::proto::StartWeightTransferRequest recv_req;
  recv_req.set_uuid(active_uuid);
  recv_req.set_plan_id(2);
  recv_req.mutable_push_receive();
  EXPECT_THAT(client->Call(control_addr, recv_req),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  engine->Shutdown();
  EXPECT_THAT(active_done.Await(), StatusIs(absl::StatusCode::kCancelled));
}

class WeightTransferEngineControlPipeTest
    : public ::testing::TestWithParam<ControlPipeBackendType> {};

TEST_P(WeightTransferEngineControlPipeTest,
       PublishBundlesAndGetAvailablePeers) {
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> store,
                       HostStagingStore::CreateAllocated({8}, 1));
  ControlPipeConfig config = MakeControlConfig(GetParam());
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferEngine> engine,
      WeightTransferEngine::Create(
          store, WeightTransferEngine::Options{.control_pipe_config = config}));
  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts ports, engine->Start());
  ASSERT_THAT(ports.control_port, Gt(0));
  const std::string control_addr = LocalAddress(ports.control_port);
  std::unique_ptr<ControlPipeClient> client = CreateControlPipeClient(config);

  {
    ::tpu_sync::proto::PublishBundlesRequest req;
    req.set_uuid(10);
    req.add_bundle_ids(0);
    req.add_bundle_ids(1);
    req.set_peer_endpoint("trainer-0:8000");
    ABSL_EXPECT_OK(client->Call(control_addr, req));
  }
  {
    ::tpu_sync::proto::PublishBundlesRequest req;
    req.set_uuid(10);
    req.add_bundle_ids(0);
    req.set_peer_endpoint("sampler-1:8000");
    ABSL_EXPECT_OK(client->Call(control_addr, req));
  }

  {
    ::tpu_sync::proto::GetAvailablePeersRequest req;
    req.set_uuid(10);
    req.set_bundle_id(0);
    TF_ASSERT_OK_AND_ASSIGN(::tpu_sync::proto::GetAvailablePeersResponse resp,
                         client->Call(control_addr, req));
    EXPECT_THAT(resp.peer_endpoints(),
                UnorderedElementsAre("trainer-0:8000", "sampler-1:8000"));
  }

  // Missing bundle returns NOT_FOUND.
  {
    ::tpu_sync::proto::GetAvailablePeersRequest req;
    req.set_uuid(10);
    req.set_bundle_id(99);
    EXPECT_THAT(client->Call(control_addr, req),
                StatusIs(absl::StatusCode::kNotFound));
  }

  // Empty peer_endpoint returns INVALID_ARGUMENT.
  {
    ::tpu_sync::proto::PublishBundlesRequest req;
    req.set_uuid(10);
    req.add_bundle_ids(0);
    EXPECT_THAT(client->Call(control_addr, req),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Oversized peer_endpoint or excessive bundle_ids count returns
  // INVALID_ARGUMENT.
  {
    ::tpu_sync::proto::PublishBundlesRequest req;
    req.set_uuid(10);
    req.add_bundle_ids(0);
    req.set_peer_endpoint(std::string(1025, 'a'));
    EXPECT_THAT(client->Call(control_addr, req),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    ::tpu_sync::proto::PublishBundlesRequest req;
    req.set_uuid(10);
    req.set_peer_endpoint("trainer-0:8000");
    for (uint64_t i = 0; i < 65537; ++i) {
      req.add_bundle_ids(i);
    }
    EXPECT_THAT(client->Call(control_addr, req),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Conflicting active uuid returns FAILED_PRECONDITION.
  {
    ::tpu_sync::proto::PublishBundlesRequest req;
    req.set_uuid(11);
    req.add_bundle_ids(0);
    req.set_peer_endpoint("trainer-1:8000");
    EXPECT_THAT(client->Call(control_addr, req),
                StatusIs(absl::StatusCode::kFailedPrecondition));
  }

  engine->Shutdown();
}

TEST_P(WeightTransferEngineControlPipeTest,
       StartTransferValidationAndPlanLookupErrors) {
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> store,
                       HostStagingStore::CreateAllocated({8}, 1));
  ControlPipeConfig config = MakeControlConfig(GetParam());
  TF_ASSERT_OK_AND_ASSIGN(
      TestPlanOrchestrator orchestrator,
      TestPlanOrchestrator::Create(
          config,
          [](uint64_t plan_id)
              -> absl::StatusOr<::tpu_sync::proto::FetchTransferPlanResponse> {
            if (plan_id != 7) {
              return absl::NotFoundError("unknown plan_id");
            }
            ::tpu_sync::proto::FetchTransferPlanResponse resp;
            resp.set_plan_id(7);
            resp.add_bundle_specs()->set_bundle_id(0);
            resp.add_bundle_specs()->set_bundle_id(1);
            return resp;
          }));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferEngine> engine,
      WeightTransferEngine::Create(
          store, WeightTransferEngine::Options{
                     .control_pipe_config = config,
                     .transfer_plan_holder = orchestrator.address(),
                 }));
  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts ports, engine->Start());
  const std::string control_addr = LocalAddress(ports.control_port);
  std::unique_ptr<ControlPipeClient> client = CreateControlPipeClient(config);

  {
    ::tpu_sync::proto::StartWeightTransferRequest req;
    req.set_uuid(0);
    req.set_plan_id(7);
    req.mutable_push_receive();
    EXPECT_THAT(client->Call(control_addr, req),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    ::tpu_sync::proto::StartWeightTransferRequest req;
    req.set_uuid(static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) +
                 1);
    req.set_plan_id(7);
    req.mutable_push_receive();
    EXPECT_THAT(client->Call(control_addr, req),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    ::tpu_sync::proto::StartWeightTransferRequest req;
    req.set_uuid(1);
    EXPECT_THAT(client->Call(control_addr, req),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    ::tpu_sync::proto::StartWeightTransferRequest req;
    req.set_uuid(1);
    req.mutable_pull_send();
    EXPECT_THAT(client->Call(control_addr, req),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    ::tpu_sync::proto::StartWeightTransferRequest req;
    req.set_uuid(1);
    req.mutable_pull_receive();
    EXPECT_THAT(client->Call(control_addr, req),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    ::tpu_sync::proto::StartWeightTransferRequest req;
    req.set_uuid(1);
    (*req.mutable_pull_send()->mutable_bundle_controllers())[0] = "";
    EXPECT_THAT(client->Call(control_addr, req),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    ::tpu_sync::proto::StartWeightTransferRequest req;
    req.set_uuid(1);
    (*req.mutable_pull_send()->mutable_bundle_controllers())[0] =
        std::string(1025, 'a');
    EXPECT_THAT(client->Call(control_addr, req),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    ::tpu_sync::proto::StartWeightTransferRequest req;
    req.set_uuid(1);
    (*req.mutable_pull_receive()->mutable_bundle_controllers())[0] = "";
    EXPECT_THAT(client->Call(control_addr, req),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    ::tpu_sync::proto::StartWeightTransferRequest req;
    req.set_uuid(1);
    (*req.mutable_pull_receive()->mutable_bundle_controllers())[0] =
        std::string(1025, 'a');
    EXPECT_THAT(client->Call(control_addr, req),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    ::tpu_sync::proto::StartWeightTransferRequest req;
    req.set_uuid(1);
    req.mutable_pull_receive();
    req.set_timeout_ms(-5);
    EXPECT_THAT(client->Call(control_addr, req),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    ::tpu_sync::proto::StartWeightTransferRequest req;
    req.set_uuid(1);
    req.set_plan_id(42);
    req.mutable_push_receive();
    EXPECT_THAT(client->Call(control_addr, req),
                StatusIs(absl::StatusCode::kNotFound));
  }
  {
    ::tpu_sync::proto::StartWeightTransferRequest req;
    req.set_uuid(1);
    req.set_plan_id(7);
    req.mutable_push_receive();
    req.add_bundle_ids(99);
    EXPECT_THAT(client->Call(control_addr, req),
                StatusIs(absl::StatusCode::kNotFound));
  }
  // Duplicate bundle_id within plan size returns INVALID_ARGUMENT.
  {
    ::tpu_sync::proto::StartWeightTransferRequest req;
    req.set_uuid(1);
    req.set_plan_id(7);
    req.mutable_push_receive();
    req.add_bundle_ids(0);
    req.add_bundle_ids(0);
    EXPECT_THAT(
        client->Call(control_addr, req),
        StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("duplicate")));
  }
  // bundle_ids count exceeding the plan bundle count returns INVALID_ARGUMENT.
  {
    ::tpu_sync::proto::StartWeightTransferRequest req;
    req.set_uuid(1);
    req.set_plan_id(7);
    req.mutable_push_receive();
    req.add_bundle_ids(0);
    req.add_bundle_ids(1);
    req.add_bundle_ids(2);
    EXPECT_THAT(client->Call(control_addr, req),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("exceeds bundles")));
  }
  // bundle_ids count exceeding the per-request limit returns INVALID_ARGUMENT.
  {
    ::tpu_sync::proto::StartWeightTransferRequest req;
    req.set_uuid(1);
    req.set_plan_id(7);
    req.mutable_push_receive();
    for (uint64_t i = 0; i < 65537; ++i) {
      req.add_bundle_ids(i);
    }
    EXPECT_THAT(client->Call(control_addr, req),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("bundle_ids count exceeds")));
  }

  engine->Shutdown();
}

TEST_P(WeightTransferEngineControlPipeTest,
       StartTransferRpcPushSendAndReceiveOverControlPipe) {
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> recv_store,
                       HostStagingStore::CreateAllocated({8, 6}, 1));
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> send_store,
                       HostStagingStore::CreateAllocated({4, 4}, 2));
  ControlPipeConfig config = MakeControlConfig(GetParam());
  std::atomic<int> recv_plan_fetches{0};
  TF_ASSERT_OK_AND_ASSIGN(
      TestPlanOrchestrator recv_orchestrator,
      TestPlanOrchestrator::Create(
          config, [&recv_plan_fetches](uint64_t plan_id) {
            ++recv_plan_fetches;
            return ToFetchPlanResponse(*MakeTwoLayerPushReceivePlan(plan_id));
          }));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferEngine> receiver,
      WeightTransferEngine::Create(
          recv_store, WeightTransferEngine::Options{
                          .control_pipe_config = config,
                          .transfer_plan_holder = recv_orchestrator.address(),
                      }));
  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts recv_ports,
                       receiver->Start());

  std::atomic<int> send_plan_fetches{0};
  const std::string recv_data_addr = LocalAddress(recv_ports.data_port);
  TF_ASSERT_OK_AND_ASSIGN(
      TestPlanOrchestrator send_orchestrator,
      TestPlanOrchestrator::Create(
          config, [&send_plan_fetches, recv_data_addr](uint64_t plan_id) {
            ++send_plan_fetches;
            return ToFetchPlanResponse(
                *MakeTwoLayerPushSendPlan(plan_id, recv_data_addr));
          }));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferEngine> sender,
      WeightTransferEngine::Create(
          send_store, WeightTransferEngine::Options{
                          .control_pipe_config = config,
                          .transfer_plan_holder = send_orchestrator.address(),
                      }));
  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts send_ports,
                       sender->Start());

  std::unique_ptr<ControlPipeClient> coordinator =
      CreateControlPipeClient(config);

  // Epoch 1: start receiver before sender via ControlPipe RPC.
  ::tpu_sync::proto::StartWeightTransferRequest recv_req;
  recv_req.set_uuid(101);
  recv_req.set_plan_id(7);
  recv_req.mutable_push_receive();
  recv_req.set_timeout_ms(10000);
  ABSL_ASSERT_OK(
      coordinator->Call(LocalAddress(recv_ports.control_port), recv_req));
  EXPECT_EQ(recv_store->uuid(), 101u);

  // Conflicting receive for another uuid fails without resetting staging.
  {
    ::tpu_sync::proto::StartWeightTransferRequest conflict_req = recv_req;
    conflict_req.set_uuid(999);
    EXPECT_THAT(
        coordinator->Call(LocalAddress(recv_ports.control_port), conflict_req),
        StatusIs(absl::StatusCode::kFailedPrecondition));
    EXPECT_EQ(recv_store->uuid(), 101u);
  }

  ::tpu_sync::proto::StartWeightTransferRequest send_req;
  send_req.set_uuid(101);
  send_req.set_plan_id(7);
  send_req.mutable_push_send();
  send_req.set_timeout_ms(10000);
  ABSL_ASSERT_OK(
      coordinator->Call(LocalAddress(send_ports.control_port), send_req));

  // Stage layers after StartWeightTransfer to verify pipelined readiness.
  CopyIntoBuffer(*send_store, 0, 0, std::vector<uint8_t>{1, 2, 3, 4});
  CopyIntoBuffer(*send_store, 0, 1, std::vector<uint8_t>{5, 6, 7, 8});
  ABSL_ASSERT_OK(send_store->MarkReady(0));
  CopyIntoBuffer(*send_store, 1, 0, std::vector<uint8_t>{10, 20, 30, 40});
  ABSL_ASSERT_OK(send_store->MarkReady(1));

  tsl::Future<> send_done_1 =
      WeightTransferEngineTestPeer::GetTransferDoneFuture(*sender, 101);
  tsl::Future<> recv_done_1 =
      WeightTransferEngineTestPeer::GetTransferDoneFuture(*receiver, 101);
  ABSL_EXPECT_OK(send_done_1.Await());
  ABSL_EXPECT_OK(recv_done_1.Await());

  EXPECT_TRUE(recv_store->GetDataReadyFuture(0).IsReady());
  EXPECT_TRUE(recv_store->GetDataReadyFuture(1).IsReady());
  EXPECT_THAT(recv_store->GetBuffer(0, 0),
              IsOkAndHolds(ElementsAre(1, 2, 3, 4, 5, 6, 7, 8)));
  EXPECT_THAT(recv_store->GetBuffer(1, 0),
              IsOkAndHolds(ElementsAre(0, 10, 20, 30, 40, 0)));

  // Epoch 2 reuses the same cached plan_id (without re-fetching from the
  // orchestrator) while epoch 1 outcomes stay queryable via
  // GetTransferDoneFuture.
  send_store->Reset(/*uuid=*/102);
  CopyIntoBuffer(*send_store, 0, 0, std::vector<uint8_t>{21, 22, 23, 24});
  CopyIntoBuffer(*send_store, 0, 1, std::vector<uint8_t>{25, 26, 27, 28});
  CopyIntoBuffer(*send_store, 1, 0, std::vector<uint8_t>{50, 60, 70, 80});
  ABSL_ASSERT_OK(send_store->MarkReady());

  recv_req.set_uuid(102);
  ABSL_ASSERT_OK(
      coordinator->Call(LocalAddress(recv_ports.control_port), recv_req));

  send_req.set_uuid(102);
  ABSL_ASSERT_OK(
      coordinator->Call(LocalAddress(send_ports.control_port), send_req));

  tsl::Future<> send_done_2 =
      WeightTransferEngineTestPeer::GetTransferDoneFuture(*sender, 102);
  tsl::Future<> recv_done_2 =
      WeightTransferEngineTestPeer::GetTransferDoneFuture(*receiver, 102);
  ABSL_EXPECT_OK(send_done_2.Await());
  ABSL_EXPECT_OK(recv_done_2.Await());

  EXPECT_EQ(recv_plan_fetches.load(), 1);
  EXPECT_EQ(send_plan_fetches.load(), 1);
  EXPECT_EQ(recv_store->uuid(), 102u);
  EXPECT_THAT(recv_store->GetBuffer(0, 0),
              IsOkAndHolds(ElementsAre(21, 22, 23, 24, 25, 26, 27, 28)));
  EXPECT_THAT(recv_store->GetBuffer(1, 0),
              IsOkAndHolds(ElementsAre(0, 50, 60, 70, 80, 0)));

  // Epoch 1's outcome remains retrievable after epoch 2 ran GC.
  tsl::Future<> retained_recv_1 =
      WeightTransferEngineTestPeer::GetTransferDoneFuture(*receiver, 101);
  EXPECT_TRUE(retained_recv_1.IsReady());
  ABSL_EXPECT_OK(retained_recv_1.Await());

  sender->Shutdown();
  receiver->Shutdown();
}

TEST_P(WeightTransferEngineControlPipeTest,
       InstallWeightsValidationAndStubBehavior) {
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> store,
                       HostStagingStore::CreateAllocated({8}, 1));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferEngine> engine,
      WeightTransferEngine::Create(
          store, WeightTransferEngine::Options{
                     .control_pipe_config = MakeControlConfig(GetParam()),
                 }));
  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts ports, engine->Start());

  std::unique_ptr<ControlPipeClient> client =
      CreateControlPipeClient(MakeControlConfig(GetParam()));
  const std::string addr = LocalAddress(ports.control_port);

  // Invalid uuid (0 and > int64 max) and negative timeout_ms are rejected.
  {
    ::tpu_sync::proto::InstallWeightsRequest req;
    req.set_uuid(0);
    EXPECT_THAT(client->Call(addr, req),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    ::tpu_sync::proto::InstallWeightsRequest req;
    req.set_uuid(static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) +
                 1);
    EXPECT_THAT(client->Call(addr, req),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    ::tpu_sync::proto::InstallWeightsRequest req;
    req.set_uuid(42);
    req.set_timeout_ms(-1);
    EXPECT_THAT(client->Call(addr, req),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Fails with FailedPrecondition when no weights are staged.
  {
    ::tpu_sync::proto::InstallWeightsRequest req;
    req.set_uuid(42);
    EXPECT_THAT(client->Call(addr, req),
                StatusIs(absl::StatusCode::kFailedPrecondition,
                         HasSubstr("no weights are currently staged")));
  }

  // Fails with FailedPrecondition when staged uuid does not match.
  store->Reset(/*uuid=*/10);
  {
    ::tpu_sync::proto::InstallWeightsRequest req;
    req.set_uuid(42);
    EXPECT_THAT(client->Call(addr, req),
                StatusIs(absl::StatusCode::kFailedPrecondition,
                         HasSubstr("while host staging holds uuid=10")));
  }

  // Matches staged uuid -> fails with FailedPrecondition when no install
  // callback is configured.
  store->Reset(/*uuid=*/42);
  {
    ::tpu_sync::proto::InstallWeightsRequest req;
    req.set_uuid(42);
    req.set_timeout_ms(5000);
    EXPECT_THAT(client->Call(addr, req),
                StatusIs(absl::StatusCode::kFailedPrecondition,
                         HasSubstr("H2D installation")));
  }

  engine->Shutdown();
}

TEST(WeightTransferEngineTest,
     InstallWeightsInvokesCallbackAndBlocksConcurrentResetAndInstall) {
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> store,
                       HostStagingStore::CreateAllocated({4}, 1));
  const ControlPipeConfig config =
      MakeControlConfig(ControlPipeBackendType::kGrpc);

  absl::Notification install_entered;
  absl::Notification allow_install_exit;
  std::atomic<int> call_count{0};
  std::atomic<uint64_t> observed_uuid{0};
  std::vector<uint8_t> observed_bytes;
  absl::Status callback_status = absl::OkStatus();

  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferEngine> engine,
      WeightTransferEngine::Create(
          store,
          WeightTransferEngine::Options{
              .control_pipe_config = config,
              .install_weights_callback =
                  [&](uint64_t uuid,
                      const HostStagingStore& staging) -> absl::Status {
                const int call_idx =
                    call_count.fetch_add(1, std::memory_order_acq_rel);
                observed_uuid.store(uuid, std::memory_order_release);
                ABSL_ASSIGN_OR_RETURN(absl::Span<const uint8_t> buf,
                                      staging.GetBuffer(0, 0));
                observed_bytes.assign(buf.begin(), buf.end());
                if (call_idx == 0) {
                  install_entered.Notify();
                  allow_install_exit.WaitForNotification();
                }
                return callback_status;
              },
          }));
  ABSL_ASSERT_OK(engine->RegisterTransferPlan(1, MakeTestPlan(1)));
  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts ports, engine->Start());

  std::unique_ptr<ControlPipeClient> client = CreateControlPipeClient(config);
  const std::string addr = LocalAddress(ports.control_port);

  // Stage weights for uuid=42 via StageWeights.
  ABSL_ASSERT_OK(engine->StageWeights(
      /*uuid=*/42, [](uint64_t, HostStagingStore& staging) -> absl::Status {
        CopyIntoBuffer(staging, 0, 0, std::vector<uint8_t>{1, 2, 3, 4});
        return staging.MarkReady(0);
      }));

  // Start InstallWeights(42) on a background thread so we can exercise
  // exclusion while the callback holds the host staging read guard.
  absl::StatusOr<::tpu_sync::proto::InstallWeightsResponse> install_resp;
  std::thread install_thread([&]() {
    ::tpu_sync::proto::InstallWeightsRequest req;
    req.set_uuid(42);
    install_resp = client->Call(addr, req);
  });

  install_entered.WaitForNotification();

  // Concurrent InstallWeights is rejected.
  {
    ::tpu_sync::proto::InstallWeightsRequest dup_req;
    dup_req.set_uuid(42);
    EXPECT_THAT(client->Call(addr, dup_req),
                StatusIs(absl::StatusCode::kFailedPrecondition,
                         HasSubstr("already in progress")));
  }
  // Concurrent push_receive is rejected without resetting host staging.
  {
    ::tpu_sync::proto::StartWeightTransferRequest recv_req;
    recv_req.set_uuid(43);
    recv_req.set_plan_id(1);
    recv_req.mutable_push_receive();
    EXPECT_THAT(client->Call(addr, recv_req),
                StatusIs(absl::StatusCode::kFailedPrecondition,
                         HasSubstr("InstallWeights is in progress")));
    EXPECT_EQ(store->uuid(), 42u);
  }
  // Concurrent StageWeights is rejected without resetting host staging.
  EXPECT_THAT(
      engine->StageWeights(
          43, [](uint64_t, HostStagingStore&) { return absl::OkStatus(); }),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               HasSubstr("InstallWeights is in progress")));
  EXPECT_EQ(store->uuid(), 42u);

  allow_install_exit.Notify();
  install_thread.join();

  ABSL_ASSERT_OK(install_resp);
  EXPECT_EQ(observed_uuid.load(std::memory_order_acquire), 42u);
  EXPECT_THAT(observed_bytes, ElementsAre(1, 2, 3, 4));

  // Callback errors propagate back over RPC.
  callback_status = absl::InternalError("H2D DMA failed");
  {
    ::tpu_sync::proto::InstallWeightsRequest req;
    req.set_uuid(42);
    EXPECT_THAT(client->Call(addr, req),
                StatusIs(absl::StatusCode::kInternal, HasSubstr("H2D DMA")));
  }

  engine->Shutdown();
}

std::shared_ptr<int> MakeDestructionSentinel(
    std::atomic<bool>* destroyed,
    const std::atomic<const WeightTransferEngine*>* engine_for_lock_check =
        nullptr,
    std::atomic<bool>* observed_stopped = nullptr) {
  return std::shared_ptr<int>(
      new int(0), [destroyed, engine_for_lock_check, observed_stopped](int* p) {
        delete p;
        if (engine_for_lock_check != nullptr) {
          const WeightTransferEngine* engine =
              engine_for_lock_check->load(std::memory_order_acquire);
          if (engine != nullptr) {
            // Acquires mu_; would deadlock if destruction ran under mu_.
            const bool stopped = engine->is_stopped();
            if (observed_stopped != nullptr) {
              observed_stopped->store(stopped, std::memory_order_release);
            }
          }
        }
        destroyed->store(true, std::memory_order_release);
      });
}

TEST(WeightTransferEngineTest, SetInstallWeightsCallbackLateBindRebindClear) {
  const ControlPipeConfig config =
      MakeControlConfig(ControlPipeBackendType::kGrpc);
  std::unique_ptr<ControlPipeClient> client = CreateControlPipeClient(config);

  // Late bind after Create(), before Start().
  {
    TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> store,
                         HostStagingStore::CreateAllocated({4}, 1));
    TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightTransferEngine> engine,
                         WeightTransferEngine::Create(
                             store, WeightTransferEngine::Options{
                                        .control_pipe_config = config}));
    EXPECT_FALSE(engine->is_stopped());

    std::atomic<uint64_t> seen_uuid{0};
    ABSL_ASSERT_OK(engine->SetInstallWeightsCallback(
        [&seen_uuid](uint64_t uuid, const HostStagingStore&) {
          seen_uuid.store(uuid, std::memory_order_release);
          return absl::OkStatus();
        }));
    TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts ports,
                         engine->Start());
    store->Reset(/*uuid=*/1);
    ::tpu_sync::proto::InstallWeightsRequest req;
    req.set_uuid(1);
    ABSL_ASSERT_OK(client->Call(LocalAddress(ports.control_port), req));
    EXPECT_EQ(seen_uuid.load(std::memory_order_acquire), 1u);

    engine->Shutdown();
    EXPECT_TRUE(engine->is_stopped());
  }

  // Late bind after Start(), rebind between epochs, and clear with nullptr.
  std::atomic<const WeightTransferEngine*> engine_ptr{nullptr};
  std::atomic<bool> cb1_destroyed{false};
  std::atomic<bool> cb2_destroyed{false};
  std::atomic<bool> cb1_saw_stopped{true};
  std::atomic<bool> cb2_saw_stopped{true};

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> store,
                       HostStagingStore::CreateAllocated({4}, 1));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferEngine> engine,
      WeightTransferEngine::Create(
          store, WeightTransferEngine::Options{.control_pipe_config = config}));
  engine_ptr.store(engine.get(), std::memory_order_release);
  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts ports, engine->Start());
  const std::string addr = LocalAddress(ports.control_port);

  store->Reset(/*uuid=*/1);
  {
    ::tpu_sync::proto::InstallWeightsRequest req;
    req.set_uuid(1);
    EXPECT_THAT(client->Call(addr, req),
                StatusIs(absl::StatusCode::kFailedPrecondition,
                         HasSubstr("H2D installation")));
  }

  std::atomic<int> invoked_tag{0};
  ABSL_ASSERT_OK(engine->SetInstallWeightsCallback(
      [&invoked_tag, sentinel = MakeDestructionSentinel(
                         &cb1_destroyed, &engine_ptr, &cb1_saw_stopped)](
          uint64_t uuid, const HostStagingStore&) {
        invoked_tag.store(100 + static_cast<int>(uuid),
                          std::memory_order_release);
        return absl::OkStatus();
      }));
  {
    ::tpu_sync::proto::InstallWeightsRequest req;
    req.set_uuid(1);
    ABSL_ASSERT_OK(client->Call(addr, req));
    EXPECT_EQ(invoked_tag.load(std::memory_order_acquire), 101);
  }

  // Rebinding destroys cb1 outside mu_ before returning.
  ABSL_ASSERT_OK(engine->SetInstallWeightsCallback(
      [&invoked_tag, sentinel = MakeDestructionSentinel(
                         &cb2_destroyed, &engine_ptr, &cb2_saw_stopped)](
          uint64_t uuid, const HostStagingStore&) {
        invoked_tag.store(200 + static_cast<int>(uuid),
                          std::memory_order_release);
        return absl::OkStatus();
      }));
  EXPECT_TRUE(cb1_destroyed.load(std::memory_order_acquire));
  EXPECT_FALSE(cb1_saw_stopped.load(std::memory_order_acquire));
  EXPECT_FALSE(cb2_destroyed.load(std::memory_order_acquire));

  store->Reset(/*uuid=*/2);
  {
    ::tpu_sync::proto::InstallWeightsRequest req;
    req.set_uuid(2);
    ABSL_ASSERT_OK(client->Call(addr, req));
    EXPECT_EQ(invoked_tag.load(std::memory_order_acquire), 202);
  }

  // Clearing destroys cb2 outside mu_ and makes subsequent installs fail.
  ABSL_ASSERT_OK(engine->SetInstallWeightsCallback(nullptr));
  EXPECT_TRUE(cb2_destroyed.load(std::memory_order_acquire));
  EXPECT_FALSE(cb2_saw_stopped.load(std::memory_order_acquire));
  {
    ::tpu_sync::proto::InstallWeightsRequest req;
    req.set_uuid(2);
    EXPECT_THAT(client->Call(addr, req),
                StatusIs(absl::StatusCode::kFailedPrecondition,
                         HasSubstr("H2D installation")));
  }

  engine->Shutdown();
}

TEST(WeightTransferEngineTest,
     SetInstallWeightsCallbackRejectionsAndReleasesOnShutdown) {
  // control_mode rejects setting a callback and destroys it outside mu_.
  {
    std::atomic<const WeightTransferEngine*> ctrl_ptr{nullptr};
    std::atomic<bool> rejected_destroyed{false};
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<WeightTransferEngine> ctrl_engine,
        WeightTransferEngine::Create(
            nullptr, WeightTransferEngine::Options{.control_mode = true}));
    ctrl_ptr.store(ctrl_engine.get(), std::memory_order_release);
    EXPECT_THAT(ctrl_engine->SetInstallWeightsCallback(
                    [sentinel = MakeDestructionSentinel(&rejected_destroyed,
                                                        &ctrl_ptr)](
                        uint64_t, const HostStagingStore&) {
                      return absl::OkStatus();
                    }),
                StatusIs(absl::StatusCode::kFailedPrecondition,
                         HasSubstr("control_mode")));
    EXPECT_TRUE(rejected_destroyed.load(std::memory_order_acquire));
  }

  // An initial callback passed via Options is not pinned by options_: it is
  // destroyed when replaced, its replacement is destroyed before Shutdown()
  // returns, and post-Shutdown updates fail and destroy the rejected callback.
  {
    std::atomic<const WeightTransferEngine*> engine_ptr{nullptr};
    std::atomic<bool> initial_destroyed{false};
    std::atomic<bool> replacement_destroyed{false};
    std::atomic<bool> replacement_saw_stopped{false};
    std::atomic<bool> rejected_destroyed{false};
    TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> store,
                         HostStagingStore::CreateAllocated({4}, 1));
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<WeightTransferEngine> engine,
        WeightTransferEngine::Create(
            store, WeightTransferEngine::Options{
                       .install_weights_callback =
                           [sentinel = MakeDestructionSentinel(
                                &initial_destroyed, &engine_ptr)](
                               uint64_t, const HostStagingStore&) {
                             return absl::OkStatus();
                           },
                   }));
    engine_ptr.store(engine.get(), std::memory_order_release);
    EXPECT_FALSE(initial_destroyed.load(std::memory_order_acquire));

    ABSL_ASSERT_OK(engine->SetInstallWeightsCallback(
        [sentinel = MakeDestructionSentinel(&replacement_destroyed, &engine_ptr,
                                            &replacement_saw_stopped)](
            uint64_t, const HostStagingStore&) { return absl::OkStatus(); }));
    EXPECT_TRUE(initial_destroyed.load(std::memory_order_acquire));
    EXPECT_FALSE(replacement_destroyed.load(std::memory_order_acquire));

    engine->Shutdown();
    EXPECT_TRUE(engine->is_stopped());
    EXPECT_TRUE(replacement_destroyed.load(std::memory_order_acquire));
    EXPECT_TRUE(replacement_saw_stopped.load(std::memory_order_acquire));

    EXPECT_THAT(engine->SetInstallWeightsCallback(
                    [sentinel = MakeDestructionSentinel(&rejected_destroyed,
                                                        &engine_ptr)](
                        uint64_t, const HostStagingStore&) {
                      return absl::OkStatus();
                    }),
                StatusIs(absl::StatusCode::kFailedPrecondition,
                         HasSubstr("shut down")));
    EXPECT_TRUE(rejected_destroyed.load(std::memory_order_acquire));
  }

  // An unreplaced initial callback passed via Options is also destroyed before
  // Shutdown() returns (while the engine object is still alive).
  {
    std::atomic<bool> initial_destroyed{false};
    TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> store,
                         HostStagingStore::CreateAllocated({4}, 1));
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<WeightTransferEngine> engine,
        WeightTransferEngine::Create(
            store,
            WeightTransferEngine::Options{
                .install_weights_callback =
                    [sentinel = MakeDestructionSentinel(&initial_destroyed)](
                        uint64_t, const HostStagingStore&) {
                      return absl::OkStatus();
                    },
            }));
    engine->Shutdown();
    EXPECT_TRUE(initial_destroyed.load(std::memory_order_acquire));
  }
}

TEST(WeightTransferEngineTest,
     SetInstallWeightsCallbackConcurrentReplacementDuringInstallAndShutdown) {
  std::atomic<const WeightTransferEngine*> engine_ptr{nullptr};
  std::atomic<bool> cb1_destroyed{false};
  std::atomic<bool> cb2_destroyed{false};
  std::atomic<bool> cb2_saw_stopped{false};
  absl::Notification cb1_entered;
  absl::Notification allow_cb1_exit;
  absl::Notification cb2_entered;
  absl::Notification allow_cb2_exit;
  std::atomic<int> cb2_calls{0};

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> store,
                       HostStagingStore::CreateAllocated({4}, 1));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferEngine> engine,
      WeightTransferEngine::Create(
          store, WeightTransferEngine::Options{
                     .install_weights_callback =
                         [&cb1_entered, &allow_cb1_exit,
                          sentinel = MakeDestructionSentinel(&cb1_destroyed,
                                                             &engine_ptr)](
                             uint64_t, const HostStagingStore&) {
                           cb1_entered.Notify();
                           allow_cb1_exit.WaitForNotification();
                           return absl::OkStatus();
                         },
                 }));
  engine_ptr.store(engine.get(), std::memory_order_release);
  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts ports, engine->Start());
  EXPECT_GT(ports.control_port, 0);

  // Start InstallWeights(1) with cb1 and replace it with cb2 mid-flight.
  store->Reset(/*uuid=*/1);
  absl::Status install1_status;
  std::thread install1_thread([&]() {
    ::tpu_sync::proto::InstallWeightsRequest req;
    req.set_uuid(1);
    install1_status =
        WeightTransferEngineTestPeer::InstallWeights(*engine, req);
  });
  cb1_entered.WaitForNotification();

  ABSL_ASSERT_OK(engine->SetInstallWeightsCallback(
      [&cb2_entered, &allow_cb2_exit, &cb2_calls,
       sentinel = MakeDestructionSentinel(&cb2_destroyed, &engine_ptr,
                                          &cb2_saw_stopped)](
          uint64_t, const HostStagingStore&) {
        cb2_calls.fetch_add(1, std::memory_order_acq_rel);
        cb2_entered.Notify();
        allow_cb2_exit.WaitForNotification();
        return absl::OkStatus();
      }));
  EXPECT_FALSE(cb1_destroyed.load(std::memory_order_acquire));
  EXPECT_FALSE(cb2_destroyed.load(std::memory_order_acquire));

  allow_cb1_exit.Notify();
  install1_thread.join();
  ABSL_ASSERT_OK(install1_status);
  EXPECT_TRUE(cb1_destroyed.load(std::memory_order_acquire));
  EXPECT_FALSE(cb2_destroyed.load(std::memory_order_acquire));

  // Start InstallWeights(2) with cb2, clear the stored callback so the
  // in-flight call holds the last reference, and verify Shutdown() waits until
  // cb2's snapshot is destroyed before returning.
  store->Reset(/*uuid=*/2);
  absl::Status install2_status;
  std::thread install2_thread([&]() {
    ::tpu_sync::proto::InstallWeightsRequest req;
    req.set_uuid(2);
    install2_status =
        WeightTransferEngineTestPeer::InstallWeights(*engine, req);
  });
  cb2_entered.WaitForNotification();
  EXPECT_EQ(cb2_calls.load(std::memory_order_acquire), 1);

  ABSL_ASSERT_OK(engine->SetInstallWeightsCallback(nullptr));
  EXPECT_FALSE(cb2_destroyed.load(std::memory_order_acquire));

  absl::Notification shutdown_done;
  std::atomic<bool> cb2_destroyed_when_shutdown_returned{false};
  std::thread shutdown_thread([&]() {
    engine->Shutdown();
    cb2_destroyed_when_shutdown_returned.store(
        cb2_destroyed.load(std::memory_order_acquire),
        std::memory_order_release);
    shutdown_done.Notify();
  });
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (!engine->is_stopped() && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  ASSERT_TRUE(engine->is_stopped());
  EXPECT_FALSE(
      shutdown_done.WaitForNotificationWithTimeout(absl::Milliseconds(50)));

  allow_cb2_exit.Notify();
  shutdown_thread.join();
  EXPECT_TRUE(
      cb2_destroyed_when_shutdown_returned.load(std::memory_order_acquire));
  EXPECT_TRUE(cb2_saw_stopped.load(std::memory_order_acquire));

  install2_thread.join();
  ABSL_ASSERT_OK(install2_status);
}

TEST(WeightTransferEngineTest,
     HostStagingStoreDeviceHooksStageInstallAndRelease) {
  const ControlPipeConfig config =
      MakeControlConfig(ControlPipeBackendType::kGrpc);
  std::unique_ptr<ControlPipeClient> client = CreateControlPipeClient(config);

  std::atomic<uint64_t> staged_uuid{0};
  std::atomic<uint64_t> installed_uuid{0};
  std::atomic<bool> release_called{false};
  std::atomic<bool> saw_stopped_on_release{false};
  std::atomic<const WeightTransferEngine*> engine_ptr{nullptr};
  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<FakeHostStagingStore> store,
      FakeHostStagingStore::Create(
          /*shard_byte_sizes=*/{4, 8}, /*num_shards=*/3,
          /*stage_fn=*/
          [&staged_uuid](uint64_t uuid, HostStagingStore& staging) {
            staged_uuid.store(uuid, std::memory_order_release);
            return staging.MarkReady();
          },
          /*install_fn=*/
          [&installed_uuid](uint64_t uuid, const HostStagingStore& staging) {
            installed_uuid.store(uuid, std::memory_order_release);
            EXPECT_EQ(staging.num_buffers(), 2u);
            EXPECT_EQ(staging.num_shards(), 3u);
            return absl::OkStatus();
          },
          /*on_release=*/
          [&release_called, &saw_stopped_on_release, &engine_ptr]() {
            const WeightTransferEngine* engine =
                engine_ptr.load(std::memory_order_acquire);
            if (engine != nullptr) {
              // Acquires mu_; deadlocks if ReleaseDeviceBindings ran under mu_.
              saw_stopped_on_release.store(engine->is_stopped(),
                                           std::memory_order_release);
            }
            release_called.store(true, std::memory_order_release);
          }));

  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferEngine> engine,
      WeightTransferEngine::Create(
          store, WeightTransferEngine::Options{.control_pipe_config = config}));
  engine_ptr.store(engine.get(), std::memory_order_release);
  EXPECT_EQ(engine->host_staging(), store);

  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts ports, engine->Start());

  // Callback-free StageWeights(uuid) delegates to store->StageWeights(uuid).
  ABSL_ASSERT_OK(engine->StageWeights(/*uuid=*/7));
  EXPECT_EQ(staged_uuid.load(std::memory_order_acquire), 7u);
  EXPECT_EQ(store->uuid(), 7u);

  // Local C++ InstallWeights(uuid) delegates to store->InstallWeights(uuid).
  ABSL_ASSERT_OK(engine->InstallWeights(7));
  EXPECT_EQ(installed_uuid.load(std::memory_order_acquire), 7u);
  EXPECT_THAT(engine->InstallWeights(0),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // RPC InstallWeightsRequest invokes the same HostStagingStore hook.
  ABSL_ASSERT_OK(engine->StageWeights(/*uuid=*/8));
  ::tpu_sync::proto::InstallWeightsRequest req;
  req.set_uuid(8);
  ABSL_ASSERT_OK(client->Call(LocalAddress(ports.control_port), req));
  EXPECT_EQ(installed_uuid.load(std::memory_order_acquire), 8u);

  engine->Shutdown();
  EXPECT_TRUE(engine->is_stopped());
  EXPECT_TRUE(release_called.load(std::memory_order_acquire));
  EXPECT_TRUE(saw_stopped_on_release.load(std::memory_order_acquire));
}

TEST(WeightTransferEngineTest,
     ShutdownDrainsInFlightInstallBeforeReleasingDeviceBindings) {
  std::atomic<const WeightTransferEngine*> engine_ptr{nullptr};
  std::atomic<bool> binding_destroyed{false};
  std::atomic<bool> binding_saw_stopped{false};
  std::atomic<bool> release_called{false};
  absl::Notification install_entered;
  absl::Notification allow_install_exit;

  std::shared_ptr<FakeHostStagingStore> store;
  {
    auto sentinel = MakeDestructionSentinel(&binding_destroyed, &engine_ptr,
                                            &binding_saw_stopped);
    TF_ASSERT_OK_AND_ASSIGN(
        store, FakeHostStagingStore::Create(
                   {4}, 1, /*stage_fn=*/nullptr,
                   [&install_entered, &allow_install_exit, sentinel](
                       uint64_t, const HostStagingStore&) {
                     install_entered.Notify();
                     allow_install_exit.WaitForNotification();
                     return absl::OkStatus();
                   },
                   [&release_called, sentinel]() {
                     release_called.store(true, std::memory_order_release);
                   }));
  }
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightTransferEngine> engine,
                       WeightTransferEngine::Create(store));
  engine_ptr.store(engine.get(), std::memory_order_release);
  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts ports, engine->Start());
  EXPECT_GT(ports.control_port, 0);

  store->Reset(/*uuid=*/1);
  absl::Status install_status;
  std::thread install_thread(
      [&]() { install_status = engine->InstallWeights(1); });
  install_entered.WaitForNotification();

  absl::Notification shutdown_done;
  std::atomic<bool> destroyed_when_shutdown_returned{false};
  std::thread shutdown_thread([&]() {
    engine->Shutdown();
    destroyed_when_shutdown_returned.store(
        binding_destroyed.load(std::memory_order_acquire),
        std::memory_order_release);
    shutdown_done.Notify();
  });
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (!engine->is_stopped() && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  ASSERT_TRUE(engine->is_stopped());
  EXPECT_FALSE(
      shutdown_done.WaitForNotificationWithTimeout(absl::Milliseconds(50)));
  EXPECT_FALSE(release_called.load(std::memory_order_acquire));

  allow_install_exit.Notify();
  shutdown_thread.join();
  EXPECT_TRUE(release_called.load(std::memory_order_acquire));
  EXPECT_TRUE(destroyed_when_shutdown_returned.load(std::memory_order_acquire));
  EXPECT_TRUE(binding_saw_stopped.load(std::memory_order_acquire));

  install_thread.join();
  ABSL_ASSERT_OK(install_status);
}

TEST(WeightTransferEngineTest, InstallWeightsRejectsActiveReceiveSession) {
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> store,
                       HostStagingStore::CreateAllocated({8, 8}, 1));
  const ControlPipeConfig config =
      MakeControlConfig(ControlPipeBackendType::kGrpc);
  std::atomic<int> install_calls{0};
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferEngine> engine,
      WeightTransferEngine::Create(
          store, WeightTransferEngine::Options{
                     .control_pipe_config = config,
                     .install_weights_callback =
                         [&](uint64_t, const HostStagingStore&) {
                           install_calls.fetch_add(1,
                                                   std::memory_order_relaxed);
                           return absl::OkStatus();
                         },
                 }));
  ABSL_ASSERT_OK(
      engine->RegisterTransferPlan(1, MakeTwoLayerPushReceivePlan(1)));
  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts ports, engine->Start());

  std::unique_ptr<ControlPipeClient> client = CreateControlPipeClient(config);
  const std::string addr = LocalAddress(ports.control_port);

  // Start an incomplete push_receive (expects chunks that never arrive).
  ::tpu_sync::proto::StartWeightTransferRequest recv_req;
  recv_req.set_uuid(70);
  recv_req.set_plan_id(1);
  recv_req.set_timeout_ms(5000);
  recv_req.mutable_push_receive();
  ABSL_ASSERT_OK(client->Call(addr, recv_req));
  EXPECT_EQ(store->uuid(), 70u);

  // InstallWeights must fail while the receive session is still active.
  ::tpu_sync::proto::InstallWeightsRequest install_req;
  install_req.set_uuid(70);
  EXPECT_THAT(client->Call(addr, install_req),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("receive session is active")));
  EXPECT_EQ(install_calls.load(std::memory_order_relaxed), 0);

  engine->Shutdown();
}

TEST(WeightTransferEngineTest, FailedReceiveStartResetsStagingUnlessReplaced) {
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> store,
                       HostStagingStore::CreateAllocated({8, 8}, 2));
  const ControlPipeConfig config =
      MakeControlConfig(ControlPipeBackendType::kGrpc);
  std::atomic<int> install_calls{0};
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferEngine> engine,
      WeightTransferEngine::Create(
          store, WeightTransferEngine::Options{
                     .control_pipe_config = config,
                     .install_weights_callback =
                         [&](uint64_t, const HostStagingStore&) {
                           install_calls.fetch_add(1,
                                                   std::memory_order_relaxed);
                           return absl::OkStatus();
                         },
                 }));
  ABSL_ASSERT_OK(
      engine->RegisterTransferPlan(1, MakeTwoLayerPushReceivePlan(1)));
  ABSL_ASSERT_OK(engine->RegisterTransferPlan(
      2, MakeTwoLayerPushSendPlan(2, "127.0.0.1:1")));
  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts ports, engine->Start());

  std::unique_ptr<ControlPipeClient> client = CreateControlPipeClient(config);
  const std::string addr = LocalAddress(ports.control_port);

  // Uncontested failed receive start clears host staging uuid so a subsequent
  // InstallWeights cannot install unpopulated buffers.
  WeightTransferEngineTestPeer::SetBeforeSessionStart(
      *engine, [](::tpu_raiden::TransferSession& session) {
        session.Finish(absl::InternalError("pre-start failure"));
      });
  {
    ::tpu_sync::proto::StartWeightTransferRequest recv_req;
    recv_req.set_uuid(70);
    recv_req.set_plan_id(1);
    recv_req.set_timeout_ms(5000);
    recv_req.mutable_push_receive();
    EXPECT_THAT(client->Call(addr, recv_req),
                StatusIs(absl::StatusCode::kFailedPrecondition));
  }
  EXPECT_EQ(store->uuid(), std::nullopt);
  {
    ::tpu_sync::proto::InstallWeightsRequest install_req;
    install_req.set_uuid(70);
    EXPECT_THAT(client->Call(addr, install_req),
                StatusIs(absl::StatusCode::kFailedPrecondition,
                         HasSubstr("no weights are currently staged")));
  }
  EXPECT_EQ(install_calls.load(std::memory_order_relaxed), 0);

  // A same-uuid StageWeights racing between session failure and cleanup
  // evicts the settled failed receive, advances staging_generation_, and lets
  // InstallWeights succeed both before and after cleanup runs.
  absl::Status stage_status = absl::UnknownError("not run");
  absl::Status install_before_cleanup_status = absl::UnknownError("not run");
  WeightTransferEngineTestPeer::SetBeforeSessionStart(
      *engine, [&](::tpu_raiden::TransferSession& session) {
        session.Finish(absl::InternalError("pre-start failure"));
        stage_status = engine->StageWeights(
            71, [](uint64_t, HostStagingStore& staging) -> absl::Status {
              ABSL_ASSIGN_OR_RETURN(absl::Span<uint8_t> buf,
                                    staging.GetMutableBuffer(0, 0));
              buf[0] = 0xAB;
              return staging.MarkReady();
            });
        ::tpu_sync::proto::InstallWeightsRequest install_req;
        install_req.set_uuid(71);
        install_before_cleanup_status =
            WeightTransferEngineTestPeer::InstallWeights(*engine, install_req);
      });
  {
    ::tpu_sync::proto::StartWeightTransferRequest recv_req;
    recv_req.set_uuid(71);
    recv_req.set_plan_id(1);
    recv_req.set_timeout_ms(5000);
    recv_req.mutable_push_receive();
    EXPECT_THAT(client->Call(addr, recv_req),
                StatusIs(absl::StatusCode::kFailedPrecondition));
  }
  ABSL_EXPECT_OK(stage_status);
  ABSL_EXPECT_OK(install_before_cleanup_status);
  EXPECT_EQ(store->uuid(), 71u);
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> staged_buf,
                       store->GetBuffer(0, 0));
  EXPECT_EQ(staged_buf[0], 0xAB);
  {
    ::tpu_sync::proto::InstallWeightsRequest install_req;
    install_req.set_uuid(71);
    ABSL_EXPECT_OK(client->Call(addr, install_req));
  }
  EXPECT_EQ(install_calls.load(std::memory_order_relaxed), 2);

  // A concurrent active send session for the same uuid prevents Reset(), so
  // cleanup records the failure and fails pending staging futures instead: the
  // active send fails promptly, uuid stays set without resetting under it, and
  // subsequent installs and sends for that uuid are rejected.
  absl::Status send_start_status = absl::UnknownError("not run");
  std::atomic<bool> send_hook_fired{false};
  WeightTransferEngineTestPeer::SetBeforeSessionStart(
      *engine, [&](::tpu_raiden::TransferSession& session) {
        if (send_hook_fired.exchange(true, std::memory_order_acq_rel)) {
          return;
        }
        ::tpu_sync::proto::StartWeightTransferRequest send_req;
        send_req.set_uuid(72);
        send_req.set_plan_id(2);
        send_req.mutable_push_send();
        send_start_status =
            WeightTransferEngineTestPeer::StartTransfer(*engine, send_req);
        session.Finish(absl::InternalError("pre-start failure"));
      });
  {
    ::tpu_sync::proto::StartWeightTransferRequest recv_req;
    recv_req.set_uuid(72);
    recv_req.set_plan_id(1);
    recv_req.set_timeout_ms(5000);
    recv_req.mutable_push_receive();
    EXPECT_THAT(client->Call(addr, recv_req),
                StatusIs(absl::StatusCode::kFailedPrecondition));
  }
  ABSL_EXPECT_OK(send_start_status);
  EXPECT_EQ(store->uuid(), 72u);
  EXPECT_THAT(
      WeightTransferEngineTestPeer::GetTransferDoneFuture(*engine, 72).Await(),
      StatusIs(absl::StatusCode::kFailedPrecondition));
  {
    ::tpu_sync::proto::InstallWeightsRequest install_req;
    install_req.set_uuid(72);
    EXPECT_THAT(client->Call(addr, install_req),
                StatusIs(absl::StatusCode::kFailedPrecondition,
                         HasSubstr("host staging failed")));
  }
  {
    ::tpu_sync::proto::StartWeightTransferRequest send_req;
    send_req.set_uuid(72);
    send_req.set_plan_id(2);
    send_req.mutable_push_send();
    EXPECT_THAT(client->Call(addr, send_req),
                StatusIs(absl::StatusCode::kFailedPrecondition,
                         HasSubstr("host staging failed")));
  }
  EXPECT_EQ(install_calls.load(std::memory_order_relaxed), 2);

  WeightTransferEngineTestPeer::SetBeforeSessionStart(*engine, nullptr);
  engine->Shutdown();
}

TEST(WeightTransferEngineTest,
     InstallWeightsRejectsEvictedFailedReceiveAndStageExpiresTimeout) {
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> store,
                       HostStagingStore::CreateAllocated({8, 8}, 2));
  const ControlPipeConfig config =
      MakeControlConfig(ControlPipeBackendType::kGrpc);
  std::atomic<int> install_calls{0};
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferEngine> engine,
      WeightTransferEngine::Create(
          store, WeightTransferEngine::Options{
                     .control_pipe_config = config,
                     .install_weights_callback =
                         [&](uint64_t, const HostStagingStore&) {
                           install_calls.fetch_add(1,
                                                   std::memory_order_relaxed);
                           return absl::OkStatus();
                         },
                 }));
  ABSL_ASSERT_OK(
      engine->RegisterTransferPlan(1, MakeTwoLayerPushReceivePlan(1)));
  ABSL_ASSERT_OK(engine->RegisterTransferPlan(
      2, MakeTwoLayerPushSendPlan(2, "127.0.0.1:1")));
  ABSL_ASSERT_OK(engine->RegisterTransferPlan(3, MakeTestPlan(3)));
  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts ports, engine->Start());

  std::unique_ptr<ControlPipeClient> client = CreateControlPipeClient(config);
  const std::string addr = LocalAddress(ports.control_port);
  auto wait_past_one_ms = []() {
    const auto wait_until =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(2);
    while (std::chrono::steady_clock::now() <= wait_until) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  };

  // A timed-out passive receive evicted by a same-uuid relay send still blocks
  // InstallWeights until host staging is reset by StageWeights.
  {
    ::tpu_sync::proto::StartWeightTransferRequest recv_req;
    recv_req.set_uuid(80);
    recv_req.set_plan_id(1);
    recv_req.set_timeout_ms(1);
    recv_req.mutable_push_receive();
    ABSL_ASSERT_OK(client->Call(addr, recv_req));
  }
  wait_past_one_ms();
  {
    ::tpu_sync::proto::StartWeightTransferRequest send_req;
    send_req.set_uuid(80);
    send_req.set_plan_id(3);
    send_req.mutable_push_send();
    ABSL_ASSERT_OK(client->Call(addr, send_req));
  }
  ABSL_EXPECT_OK(
      WeightTransferEngineTestPeer::GetTransferDoneFuture(*engine, 80).Await());
  EXPECT_EQ(store->uuid(), 80u);
  {
    ::tpu_sync::proto::InstallWeightsRequest install_req;
    install_req.set_uuid(80);
    EXPECT_THAT(client->Call(addr, install_req),
                StatusIs(absl::StatusCode::kFailedPrecondition,
                         HasSubstr("receive session failed")));
  }
  ABSL_ASSERT_OK(engine->StageWeights(
      80, [](uint64_t, HostStagingStore&) { return absl::OkStatus(); }));
  {
    ::tpu_sync::proto::InstallWeightsRequest install_req;
    install_req.set_uuid(80);
    ABSL_EXPECT_OK(client->Call(addr, install_req));
  }
  EXPECT_EQ(install_calls.load(std::memory_order_relaxed), 1);

  // StageWeights expires a past-deadline passive receive directly without
  // needing an intervening StartTransfer call.
  {
    ::tpu_sync::proto::StartWeightTransferRequest recv_req;
    recv_req.set_uuid(81);
    recv_req.set_plan_id(1);
    recv_req.set_timeout_ms(1);
    recv_req.mutable_push_receive();
    ABSL_ASSERT_OK(client->Call(addr, recv_req));
  }
  wait_past_one_ms();
  ABSL_ASSERT_OK(engine->StageWeights(
      82, [](uint64_t, HostStagingStore&) { return absl::OkStatus(); }));
  EXPECT_EQ(store->uuid(), 82u);
  {
    ::tpu_sync::proto::InstallWeightsRequest install_req;
    install_req.set_uuid(82);
    ABSL_EXPECT_OK(client->Call(addr, install_req));
  }
  EXPECT_EQ(install_calls.load(std::memory_order_relaxed), 2);

  // Rejected receive retries and StageWeights calls while a same-uuid send is
  // active preserve the retained failed-receive outcome.
  {
    ::tpu_sync::proto::StartWeightTransferRequest recv_req;
    recv_req.set_uuid(83);
    recv_req.set_plan_id(1);
    recv_req.set_timeout_ms(1);
    recv_req.mutable_push_receive();
    ABSL_ASSERT_OK(client->Call(addr, recv_req));
  }
  wait_past_one_ms();
  {
    ::tpu_sync::proto::StartWeightTransferRequest send_req;
    send_req.set_uuid(83);
    send_req.set_plan_id(2);
    send_req.mutable_push_send();
    ABSL_ASSERT_OK(client->Call(addr, send_req));
  }
  {
    ::tpu_sync::proto::StartWeightTransferRequest retry_recv_req;
    retry_recv_req.set_uuid(83);
    retry_recv_req.set_plan_id(1);
    retry_recv_req.mutable_push_receive();
    EXPECT_THAT(client->Call(addr, retry_recv_req),
                StatusIs(absl::StatusCode::kFailedPrecondition,
                         HasSubstr("another weight transfer")));
  }
  EXPECT_THAT(
      engine->StageWeights(
          83, [](uint64_t, HostStagingStore&) { return absl::OkStatus(); }),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               HasSubstr("session is active")));
  {
    ::tpu_sync::proto::InstallWeightsRequest install_req;
    install_req.set_uuid(83);
    EXPECT_THAT(client->Call(addr, install_req),
                StatusIs(absl::StatusCode::kFailedPrecondition,
                         HasSubstr("receive session failed")));
  }
  EXPECT_EQ(install_calls.load(std::memory_order_relaxed), 2);

  engine->Shutdown();
}

TEST(WeightTransferEngineTest,
     StageWeightsValidationPipeliningFailureAndShutdownDrain) {
  // Control-mode engine rejects StageWeights.
  {
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<WeightTransferEngine> ctrl_engine,
        WeightTransferEngine::Create(
            nullptr, WeightTransferEngine::Options{.control_mode = true}));
    EXPECT_THAT(
        ctrl_engine->StageWeights(
            1, [](uint64_t, HostStagingStore&) { return absl::OkStatus(); }),
        StatusIs(absl::StatusCode::kFailedPrecondition,
                 HasSubstr("control-only")));
  }

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> store,
                       HostStagingStore::CreateAllocated({4, 4}, 2));
  const ControlPipeConfig config =
      MakeControlConfig(ControlPipeBackendType::kGrpc);
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferEngine> engine,
      WeightTransferEngine::Create(
          store,
          WeightTransferEngine::Options{
              .control_pipe_config = config,
              .install_weights_callback =
                  [](uint64_t, const HostStagingStore&) {
                    return absl::OkStatus();
                  },
          }));
  ABSL_ASSERT_OK(engine->RegisterTransferPlan(1, MakeTestPlan(1)));
  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts ports, engine->Start());
  const std::string addr = LocalAddress(ports.control_port);
  std::unique_ptr<ControlPipeClient> client = CreateControlPipeClient(config);

  // Invalid uuid and null callback are rejected.
  EXPECT_THAT(
      engine->StageWeights(
          0, [](uint64_t, HostStagingStore&) { return absl::OkStatus(); }),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(engine->StageWeights(1, nullptr),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Failed StageWeights fails pending futures and blocks subsequent
  // InstallWeights / send sessions for that uuid.
  EXPECT_THAT(engine->StageWeights(
                  10,
                  [](uint64_t, HostStagingStore& staging) -> absl::Status {
                    ABSL_RETURN_IF_ERROR(staging.MarkReady(0));
                    return absl::InternalError("D2H failed on layer 1");
                  }),
              StatusIs(absl::StatusCode::kInternal, HasSubstr("D2H failed")));
  EXPECT_THAT(store->GetDataReadyFuture(1).Await(),
              StatusIs(absl::StatusCode::kInternal, HasSubstr("D2H failed")));
  {
    ::tpu_sync::proto::InstallWeightsRequest req;
    req.set_uuid(10);
    EXPECT_THAT(client->Call(addr, req),
                StatusIs(absl::StatusCode::kFailedPrecondition,
                         HasSubstr("host staging failed")));
  }
  {
    ::tpu_sync::proto::StartWeightTransferRequest send_req;
    send_req.set_uuid(10);
    send_req.set_plan_id(1);
    send_req.mutable_push_send();
    EXPECT_THAT(client->Call(addr, send_req),
                StatusIs(absl::StatusCode::kFailedPrecondition,
                         HasSubstr("host staging failed")));
  }

  // While StageWeights is running: concurrent StageWeights, InstallWeights,
  // and push_receive are rejected, while Shutdown() drains cleanly.
  absl::Notification stage_entered;
  absl::Notification allow_stage_exit;
  absl::Status stage_status;
  std::thread stage_thread([&]() {
    stage_status = engine->StageWeights(
        11, [&](uint64_t, HostStagingStore& staging) -> absl::Status {
          stage_entered.Notify();
          allow_stage_exit.WaitForNotification();
          CopyIntoBuffer(staging, 0, 0, std::vector<uint8_t>{5, 6, 7, 8});
          return staging.MarkReady(0);
        });
  });

  stage_entered.WaitForNotification();
  EXPECT_EQ(store->uuid(), 11u);
  EXPECT_THAT(
      engine->StageWeights(
          12, [](uint64_t, HostStagingStore&) { return absl::OkStatus(); }),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               HasSubstr("already in progress")));
  {
    ::tpu_sync::proto::InstallWeightsRequest req;
    req.set_uuid(11);
    EXPECT_THAT(client->Call(addr, req),
                StatusIs(absl::StatusCode::kFailedPrecondition,
                         HasSubstr("host staging is being written")));
  }
  {
    ::tpu_sync::proto::StartWeightTransferRequest recv_req;
    recv_req.set_uuid(12);
    recv_req.set_plan_id(1);
    recv_req.mutable_push_receive();
    EXPECT_THAT(client->Call(addr, recv_req),
                StatusIs(absl::StatusCode::kFailedPrecondition,
                         HasSubstr("host staging is being written")));
  }

  // Shutdown() must wait for the in-flight StageWeights callback to unwind.
  absl::Notification shutdown_done;
  std::thread shutdown_thread([&]() {
    engine->Shutdown();
    shutdown_done.Notify();
  });
  EXPECT_FALSE(shutdown_done.WaitForNotificationWithTimeout(
      absl::Milliseconds(50)));
  allow_stage_exit.Notify();
  stage_thread.join();
  shutdown_thread.join();
  ABSL_EXPECT_OK(stage_status);
  EXPECT_TRUE(shutdown_done.HasBeenNotified());
  EXPECT_THAT(
      engine->StageWeights(
          13, [](uint64_t, HostStagingStore&) { return absl::OkStatus(); }),
      StatusIs(absl::StatusCode::kFailedPrecondition, HasSubstr("shut down")));
}

TEST_P(WeightTransferEngineControlPipeTest,
       StartTransferFetchesAndCachesPlanFromOrchestrator) {
  const ControlPipeConfig ctrl_config = MakeControlConfig(GetParam());
  std::atomic<int> fetch_calls{0};
  TF_ASSERT_OK_AND_ASSIGN(
      TestPlanOrchestrator orchestrator,
      TestPlanOrchestrator::Create(
          ctrl_config,
          [&fetch_calls](uint64_t plan_id)
              -> absl::StatusOr<::tpu_sync::proto::FetchTransferPlanResponse> {
            fetch_calls.fetch_add(1, std::memory_order_relaxed);
            if (plan_id != 55) {
              return absl::NotFoundError(
                  absl::StrCat("unknown plan_id=", plan_id));
            }
            ::tpu_sync::proto::FetchTransferPlanResponse resp;
            resp.set_plan_id(55);
            // Empty expected_layer_chunk_counts completes immediately on
            // Start(), letting us test multi-epoch caching without data RPCs.
            resp.add_bundle_specs()->set_bundle_id(0);
            return resp;
          }));

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> store,
                       HostStagingStore::CreateAllocated({8}, 1));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferEngine> engine,
      WeightTransferEngine::Create(
          store, WeightTransferEngine::Options{
                     .control_pipe_config = ctrl_config,
                     .transfer_plan_holder = orchestrator.address(),
                 }));
  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts ports, engine->Start());

  std::unique_ptr<ControlPipeClient> client =
      CreateControlPipeClient(ctrl_config);
  const std::string engine_addr = LocalAddress(ports.control_port);

  // Unknown plan_id propagates orchestrator NotFoundError and is not cached.
  {
    ::tpu_sync::proto::StartWeightTransferRequest req;
    req.set_uuid(100);
    req.set_plan_id(999);
    req.mutable_push_receive();
    EXPECT_THAT(client->Call(engine_addr, req),
                StatusIs(absl::StatusCode::kNotFound));
    EXPECT_EQ(fetch_calls.load(std::memory_order_relaxed), 1);
  }

  // Epoch 1 fetches plan_id=55 from the orchestrator and caches it locally.
  {
    ::tpu_sync::proto::StartWeightTransferRequest req;
    req.set_uuid(101);
    req.set_plan_id(55);
    req.mutable_push_receive();
    req.set_timeout_ms(10000);
    ABSL_ASSERT_OK(client->Call(engine_addr, req));
    ABSL_EXPECT_OK(
        WeightTransferEngineTestPeer::GetTransferDoneFuture(*engine, 101)
            .Await());
    EXPECT_EQ(fetch_calls.load(std::memory_order_relaxed), 2);
  }

  // Epoch 2 reuses the cached plan without sending another FetchTransferPlan.
  {
    ::tpu_sync::proto::StartWeightTransferRequest req;
    req.set_uuid(102);
    req.set_plan_id(55);
    req.mutable_push_receive();
    req.set_timeout_ms(10000);
    ABSL_ASSERT_OK(client->Call(engine_addr, req));
    ABSL_EXPECT_OK(
        WeightTransferEngineTestPeer::GetTransferDoneFuture(*engine, 102)
            .Await());
    EXPECT_EQ(fetch_calls.load(std::memory_order_relaxed), 2);
  }

  engine->Shutdown();
}

TEST_P(WeightTransferEngineControlPipeTest, RegisterAndFetchTransferPlan) {
  const ControlPipeConfig ctrl_config = MakeControlConfig(GetParam());
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> holder_store,
                       HostStagingStore::CreateAllocated({4, 4}, 2));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferEngine> holder,
      WeightTransferEngine::Create(
          holder_store,
          WeightTransferEngine::Options{.control_pipe_config = ctrl_config}));

  // Validation errors on RegisterTransferPlan.
  EXPECT_THAT(holder->RegisterTransferPlan(/*plan_id=*/1, nullptr),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      holder->RegisterTransferPlan(/*plan_id=*/1, MakeTestPlan(2)),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("mismatch")));
  {
    auto dup_plan = std::make_shared<CompiledTransferPlan>();
    dup_plan->plan_id = 1;
    dup_plan->bundle_specs.push_back(WeightTransferSpec{.bundle_id = 3});
    dup_plan->bundle_specs.push_back(WeightTransferSpec{.bundle_id = 3});
    EXPECT_THAT(
        holder->RegisterTransferPlan(/*plan_id=*/1, dup_plan),
        StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("duplicate")));
  }

  // Register a receive plan before Start() and reject duplicate plan_id.
  constexpr uint64_t kRecvPlanId = 42;
  ABSL_ASSERT_OK(holder->RegisterTransferPlan(
      kRecvPlanId, MakeTwoLayerPushReceivePlan(kRecvPlanId)));
  EXPECT_THAT(holder->RegisterTransferPlan(
                  kRecvPlanId, MakeTwoLayerPushReceivePlan(kRecvPlanId)),
              StatusIs(absl::StatusCode::kAlreadyExists));

  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts holder_ports,
                       holder->Start());
  const std::string holder_ctrl = LocalAddress(holder_ports.control_port);
  std::unique_ptr<ControlPipeClient> client =
      CreateControlPipeClient(ctrl_config);

  // Unknown plan_id returns NOT_FOUND.
  {
    ::tpu_sync::proto::FetchTransferPlanRequest req;
    req.set_plan_id(999);
    EXPECT_THAT(client->Call(holder_ctrl, req),
                StatusIs(absl::StatusCode::kNotFound));
  }

  // Registered plan is served over FetchTransferPlanRequest.
  {
    ::tpu_sync::proto::FetchTransferPlanRequest req;
    req.set_plan_id(kRecvPlanId);
    TF_ASSERT_OK_AND_ASSIGN(::tpu_sync::proto::FetchTransferPlanResponse resp,
                         client->Call(holder_ctrl, req));
    EXPECT_EQ(resp.plan_id(), kRecvPlanId);
    ASSERT_EQ(resp.bundle_specs_size(), 1);
    EXPECT_EQ(resp.bundle_specs(0).bundle_id(), 0u);
    EXPECT_EQ(
        resp.bundle_specs(0).request().expected_layer_chunk_counts().at(0), 2);
    EXPECT_EQ(
        resp.bundle_specs(0).request().expected_layer_chunk_counts().at(1), 1);
  }

  // Peer engine fetches its receive plan from holder via FetchTransferPlan,
  // while holder uses its locally registered send plan without setting
  // transfer_plan_holder.
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> recv_store,
                       HostStagingStore::CreateAllocated({8, 6}, 1));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightTransferEngine> receiver,
                       WeightTransferEngine::Create(
                           recv_store, WeightTransferEngine::Options{
                                           .control_pipe_config = ctrl_config,
                                           .transfer_plan_holder = holder_ctrl,
                                       }));
  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts recv_ports,
                       receiver->Start());
  const std::string recv_ctrl = LocalAddress(recv_ports.control_port);

  constexpr uint64_t kSendPlanId = 43;
  ABSL_ASSERT_OK(holder->RegisterTransferPlan(
      kSendPlanId, MakeTwoLayerPushSendPlan(
                       kSendPlanId, LocalAddress(recv_ports.data_port))));

  CopyIntoBuffer(*holder_store, 0, 0, std::vector<uint8_t>{1, 2, 3, 4});
  CopyIntoBuffer(*holder_store, 0, 1, std::vector<uint8_t>{5, 6, 7, 8});
  CopyIntoBuffer(*holder_store, 1, 0, std::vector<uint8_t>{10, 20, 30, 40});
  ABSL_ASSERT_OK(holder_store->MarkReady());

  ::tpu_sync::proto::StartWeightTransferRequest recv_req;
  recv_req.set_uuid(501);
  recv_req.set_plan_id(kRecvPlanId);
  recv_req.mutable_push_receive();
  recv_req.set_timeout_ms(10000);
  ABSL_ASSERT_OK(client->Call(recv_ctrl, recv_req));

  ::tpu_sync::proto::StartWeightTransferRequest send_req;
  send_req.set_uuid(501);
  send_req.set_plan_id(kSendPlanId);
  send_req.mutable_push_send();
  send_req.set_timeout_ms(10000);
  ABSL_ASSERT_OK(client->Call(holder_ctrl, send_req));

  ABSL_EXPECT_OK(
      WeightTransferEngineTestPeer::GetTransferDoneFuture(*holder, 501)
          .Await());
  ABSL_EXPECT_OK(
      WeightTransferEngineTestPeer::GetTransferDoneFuture(*receiver, 501)
          .Await());
  EXPECT_THAT(recv_store->GetBuffer(0, 0),
              IsOkAndHolds(ElementsAre(1, 2, 3, 4, 5, 6, 7, 8)));
  EXPECT_THAT(recv_store->GetBuffer(1, 0),
              IsOkAndHolds(ElementsAre(0, 10, 20, 30, 40, 0)));

  receiver->Shutdown();
  holder->Shutdown();
  EXPECT_THAT(holder->RegisterTransferPlan(/*plan_id=*/99, MakeTestPlan(99)),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

::tpu_sync::proto::HostTransferPlan MakeV2TestHostPlan(
    ::tpu_sync::proto::PlanRole role, int32_t host_id, int32_t dst_host = 0,
    int32_t dst_slot = 0) {
  ::tpu_sync::proto::HostTransferPlan plan;
  plan.set_role(role);
  plan.set_host_id(host_id);
  ::tpu_sync::proto::TensorTransferPlan* t0 = plan.add_tensors();
  t0->set_tensor_index(0);
  t0->set_staging_format(::tpu_sync::proto::STAGING_FORMAT_ROW_MAJOR_LOGICAL);
  ::tpu_sync::proto::CopyOp* op = t0->add_ops();
  op->set_src_host(role == ::tpu_sync::proto::PLAN_ROLE_SEND ? host_id : 0);
  op->set_src_local_shard_idx(0);
  ::tpu_sync::proto::DstTarget* target = op->add_dst_targets();
  target->set_host(role == ::tpu_sync::proto::PLAN_ROLE_RECV ? host_id
                                                             : dst_host);
  target->add_local_shard_indices(dst_slot);
  op->mutable_desc()->set_run_bytes(32);

  ::tpu_sync::proto::TransferBundle* b10 = plan.add_bundles();
  b10->set_bundle_id(10);
  b10->add_tensor_indices(0);
  return plan;
}

TEST(WeightTransferEngineTest, RegisterHostTransferPlanAndV2StartRouting) {
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> store,
                       HostStagingStore::CreateAllocated({64}, 1));
  const ControlPipeConfig ctrl_config =
      MakeControlConfig(ControlPipeBackendType::kGrpc);
  std::unique_ptr<ControlPipeClient> client =
      CreateControlPipeClient(ctrl_config);

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<WeightTransferEngine> engine,
                       WeightTransferEngine::Create(
                           store, WeightTransferEngine::Options{
                                      .control_pipe_config = ctrl_config,
                                  }));

  // RegisterHostTransferPlan rejects invalid role and negative host_id.
  ::tpu_sync::proto::HostTransferPlan invalid_plan;
  invalid_plan.set_host_id(1);
  EXPECT_THAT(engine->RegisterHostTransferPlan(10, invalid_plan),
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("role")));
  EXPECT_THAT(engine->RegisterHostTransferPlan(
                  10, MakeV2TestHostPlan(::tpu_sync::proto::PLAN_ROLE_SEND,
                                         /*host_id=*/-1)),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("host_id >= 0")));

  // Register valid SEND (plan_id=10), RECV (plan_id=11), and legacy
  // (plan_id=12) plans.
  ABSL_ASSERT_OK(engine->RegisterHostTransferPlan(
      10, MakeV2TestHostPlan(::tpu_sync::proto::PLAN_ROLE_SEND, /*host_id=*/1,
                             /*dst_host=*/0, /*dst_slot=*/1)));
  EXPECT_THAT(engine->RegisterHostTransferPlan(
                  10, MakeV2TestHostPlan(::tpu_sync::proto::PLAN_ROLE_SEND, 1)),
              StatusIs(absl::StatusCode::kAlreadyExists));
  ABSL_ASSERT_OK(engine->RegisterHostTransferPlan(
      11,
      MakeV2TestHostPlan(::tpu_sync::proto::PLAN_ROLE_RECV, /*host_id=*/1)));
  {
    auto legacy_plan = std::make_shared<CompiledTransferPlan>();
    legacy_plan->plan_id = 12;
    legacy_plan->bundle_specs.push_back(WeightTransferSpec{.bundle_id = 0});
    ABSL_ASSERT_OK(engine->RegisterTransferPlan(12, std::move(legacy_plan)));
  }

  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts ports, engine->Start());
  const std::string ctrl_addr = LocalAddress(ports.control_port);

  // Malformed push_send.dst_jobs entries are rejected.
  {
    auto make_push_req = []() {
      ::tpu_sync::proto::StartWeightTransferRequest req;
      req.set_uuid(1);
      req.set_plan_id(10);
      req.mutable_push_send();
      return req;
    };
    {
      auto req = make_push_req();
      auto* j = req.mutable_push_send()->add_dst_jobs();
      auto* d = j->add_workers()->add_devices();
      d->set_device_id(0);
      d->add_data_endpoints("127.0.0.1:9000");
      EXPECT_THAT(client->Call(ctrl_addr, req),
                  StatusIs(absl::StatusCode::kInvalidArgument,
                           HasSubstr("job_id")));
    }
    {
      auto req = make_push_req();
      req.mutable_push_send()->add_dst_jobs()->set_job_id(
          std::string(1025, 'r'));
      EXPECT_THAT(client->Call(ctrl_addr, req),
                  StatusIs(absl::StatusCode::kInvalidArgument,
                           HasSubstr("job_id")));
    }
    {
      auto req = make_push_req();
      for (int i = 0; i < 2; ++i) {
        auto* j = req.mutable_push_send()->add_dst_jobs();
        j->set_job_id("dup-sampler");
        auto* d = j->add_workers()->add_devices();
        d->set_device_id(0);
        d->add_data_endpoints("127.0.0.1:9000");
      }
      EXPECT_THAT(client->Call(ctrl_addr, req),
                  StatusIs(absl::StatusCode::kInvalidArgument,
                           HasSubstr("duplicate job_id")));
    }
    {
      auto req = make_push_req();
      req.mutable_push_send()->add_dst_jobs()->set_job_id("sampler-0");
      EXPECT_THAT(client->Call(ctrl_addr, req),
                  StatusIs(absl::StatusCode::kInvalidArgument,
                           HasSubstr("workers must not be empty")));
    }
    {
      auto req = make_push_req();
      auto* j = req.mutable_push_send()->add_dst_jobs();
      j->set_job_id("sampler-0");
      auto* w = j->add_workers();
      w->set_control_endpoint(std::string(1025, 'c'));
      auto* d = w->add_devices();
      d->set_device_id(0);
      d->add_data_endpoints("127.0.0.1:9000");
      EXPECT_THAT(client->Call(ctrl_addr, req),
                  StatusIs(absl::StatusCode::kInvalidArgument,
                           HasSubstr("control_endpoint")));
    }
    {
      auto req = make_push_req();
      auto* j = req.mutable_push_send()->add_dst_jobs();
      j->set_job_id("sampler-0");
      j->add_workers();
      EXPECT_THAT(client->Call(ctrl_addr, req),
                  StatusIs(absl::StatusCode::kInvalidArgument,
                           HasSubstr("devices must not be empty")));
    }
    {
      auto req = make_push_req();
      auto* j = req.mutable_push_send()->add_dst_jobs();
      j->set_job_id("sampler-0");
      auto* d = j->add_workers()->add_devices();
      d->set_device_id(-1);
      d->add_data_endpoints("127.0.0.1:9000");
      EXPECT_THAT(client->Call(ctrl_addr, req),
                  StatusIs(absl::StatusCode::kInvalidArgument,
                           HasSubstr("device_id")));
    }
    {
      auto req = make_push_req();
      auto* j = req.mutable_push_send()->add_dst_jobs();
      j->set_job_id("sampler-0");
      auto* d = j->add_workers()->add_devices();
      d->set_device_id(0);
      EXPECT_THAT(client->Call(ctrl_addr, req),
                  StatusIs(absl::StatusCode::kInvalidArgument,
                           HasSubstr("data_endpoints must not be empty")));
    }
    {
      auto req = make_push_req();
      auto* j = req.mutable_push_send()->add_dst_jobs();
      j->set_job_id("sampler-0");
      auto* d = j->add_workers()->add_devices();
      d->set_device_id(0);
      d->add_data_endpoints("");
      EXPECT_THAT(client->Call(ctrl_addr, req),
                  StatusIs(absl::StatusCode::kInvalidArgument,
                           HasSubstr("must be non-empty")));
    }
    {
      auto req = make_push_req();
      auto* j = req.mutable_push_send()->add_dst_jobs();
      j->set_job_id("sampler-0");
      auto* d = j->add_workers()->add_devices();
      d->set_device_id(0);
      d->add_data_endpoints(std::string(1025, 'e'));
      EXPECT_THAT(client->Call(ctrl_addr, req),
                  StatusIs(absl::StatusCode::kInvalidArgument,
                           HasSubstr("at most")));
    }
  }

  // Legacy bundle_specs plans reject non-empty push_send.dst_jobs.
  {
    ::tpu_sync::proto::StartWeightTransferRequest req;
    req.set_uuid(1);
    req.set_plan_id(12);
    auto* j = req.mutable_push_send()->add_dst_jobs();
    j->set_job_id("sampler-0");
    auto* d = j->add_workers()->add_devices();
    d->set_device_id(0);
    d->add_data_endpoints("127.0.0.1:9000");
    EXPECT_THAT(client->Call(ctrl_addr, req),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("legacy bundle_specs")));
  }

  // HostTransferPlan role mismatch against request transfer_config is rejected.
  {
    ::tpu_sync::proto::StartWeightTransferRequest req;
    req.set_uuid(1);
    req.set_plan_id(10);
    req.mutable_push_receive();
    EXPECT_THAT(
        client->Call(ctrl_addr, req),
        StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("PLAN_ROLE")));
  }
  {
    ::tpu_sync::proto::StartWeightTransferRequest req;
    req.set_uuid(1);
    req.set_plan_id(11);
    req.mutable_push_send();
    EXPECT_THAT(
        client->Call(ctrl_addr, req),
        StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("PLAN_ROLE")));
  }

  // V2 pull_send and pull_receive remain unimplemented.
  {
    ::tpu_sync::proto::StartWeightTransferRequest req;
    req.set_uuid(1);
    req.set_plan_id(10);
    (*req.mutable_pull_send()->mutable_bundle_controllers())[10] =
        "127.0.0.1:1";
    EXPECT_THAT(client->Call(ctrl_addr, req),
                StatusIs(absl::StatusCode::kUnimplemented,
                         HasSubstr("Pull-mode execution")));
  }
  {
    ::tpu_sync::proto::StartWeightTransferRequest req;
    req.set_uuid(1);
    req.set_plan_id(11);
    (*req.mutable_pull_receive()->mutable_bundle_controllers())[10] =
        "127.0.0.1:1";
    EXPECT_THAT(client->Call(ctrl_addr, req),
                StatusIs(absl::StatusCode::kUnimplemented,
                         HasSubstr("Pull-mode execution")));
  }

  // V2 push_receive starts cleanly and requesting a missing bundle fails with
  // NotFound.
  {
    ::tpu_sync::proto::StartWeightTransferRequest req;
    req.set_uuid(2);
    req.set_plan_id(11);
    req.mutable_push_receive();
    req.add_bundle_ids(10);
    ABSL_EXPECT_OK(client->Call(ctrl_addr, req));

    ::tpu_sync::proto::StartWeightTransferRequest bad_bundle_req;
    bad_bundle_req.set_uuid(2);
    bad_bundle_req.set_plan_id(10);
    auto* job = bad_bundle_req.mutable_push_send()->add_dst_jobs();
    job->set_job_id("sampler-0");
    auto* d = job->add_workers()->add_devices();
    d->set_device_id(0);
    d->add_data_endpoints("127.0.0.1:9000");
    bad_bundle_req.add_bundle_ids(999);
    EXPECT_THAT(client->Call(ctrl_addr, bad_bundle_req),
                StatusIs(absl::StatusCode::kNotFound));
  }

  // 0-op V2 host plan completes immediately without needing dst_jobs.
  {
    ::tpu_sync::proto::HostTransferPlan empty_send;
    empty_send.set_role(::tpu_sync::proto::PLAN_ROLE_SEND);
    empty_send.set_host_id(1);
    ABSL_ASSERT_OK(engine->RegisterHostTransferPlan(14, std::move(empty_send)));

    ::tpu_sync::proto::StartWeightTransferRequest req;
    req.set_uuid(2);
    req.set_plan_id(14);
    req.mutable_push_send();
    ABSL_EXPECT_OK(client->Call(ctrl_addr, req));
  }

  engine->Shutdown();
  EXPECT_THAT(engine->RegisterHostTransferPlan(
                  13, MakeV2TestHostPlan(::tpu_sync::proto::PLAN_ROLE_SEND, 1)),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST_P(WeightTransferEngineControlPipeTest,
       DistributedPullTransferPublishesAndPullsAcrossControllers) {
  const ControlPipeConfig ctrl_config = MakeControlConfig(GetParam());

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> trainer0_store,
                       HostStagingStore::CreateAllocated({4, 4}, 1));
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> trainer1_store,
                       HostStagingStore::CreateAllocated({4, 4}, 1));
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> sampler_store,
                       HostStagingStore::CreateAllocated({4, 4}, 1));

  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferEngine> trainer0,
      WeightTransferEngine::Create(
          trainer0_store,
          WeightTransferEngine::Options{.control_pipe_config = ctrl_config}));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferEngine> trainer1,
      WeightTransferEngine::Create(
          trainer1_store,
          WeightTransferEngine::Options{.control_pipe_config = ctrl_config}));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferEngine> sampler,
      WeightTransferEngine::Create(
          sampler_store,
          WeightTransferEngine::Options{.control_pipe_config = ctrl_config}));

  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts t0_ports,
                       trainer0->Start());
  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts t1_ports,
                       trainer1->Start());
  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts s_ports,
                       sampler->Start());

  const std::string t0_ctrl = LocalAddress(t0_ports.control_port);
  const std::string t1_ctrl = LocalAddress(t1_ports.control_port);
  const std::string s_ctrl = LocalAddress(s_ports.control_port);
  const std::string t0_data = LocalAddress(t0_ports.data_port);
  const std::string s_data = LocalAddress(s_ports.data_port);

  // Two-bundle plan: bundle 10 (layer 0) uses trainer0 as its control server;
  // bundle 20 (layer 1) uses trainer1 as its control server.
  constexpr uint64_t kPlanId = 700;
  constexpr uint64_t kUuid = 701;
  auto make_plan = []() {
    auto plan = std::make_shared<CompiledTransferPlan>();
    plan->plan_id = kPlanId;
    for (const auto& [bundle_id, layer_idx] :
         std::vector<std::pair<uint64_t, int>>{{10, 0}, {20, 1}}) {
      ::tpu_sync::rpc::StartTransferRequest req;
      req.set_parallelism(2);
      auto* entry = (*req.mutable_shard_push_schedules())[0].add_entries();
      entry->set_layer_idx(layer_idx);
      entry->set_dst_shard_idx(0);
      entry->set_src_offset_bytes(0);
      entry->set_dst_offset_bytes(0);
      entry->set_size_bytes(4);
      plan->bundle_specs.push_back(WeightTransferSpec{
          .bundle_id = bundle_id, .request = std::move(req)});
    }
    return plan;
  };
  ABSL_ASSERT_OK(trainer0->RegisterTransferPlan(kPlanId, make_plan()));
  ABSL_ASSERT_OK(sampler->RegisterTransferPlan(kPlanId, make_plan()));

  CopyIntoBuffer(*trainer0_store, 0, 0, std::vector<uint8_t>{1, 2, 3, 4});
  CopyIntoBuffer(*trainer0_store, 1, 0, std::vector<uint8_t>{5, 6, 7, 8});

  std::unique_ptr<ControlPipeClient> client =
      CreateControlPipeClient(ctrl_config);

  // Malformed controller endpoints (URI schemes, whitespace, missing/invalid
  // ports) are rejected fail-closed.
  for (const std::string& bad_endpoint :
       {"unix:///tmp/sock", "dns:///example.com:80", "127.0.0.1",
        "127.0.0.1:0", "127.0.0.1:99999", "127.0.0.1:8080\nforged"}) {
    ::tpu_sync::proto::StartWeightTransferRequest bad_req;
    bad_req.set_uuid(kUuid);
    bad_req.set_plan_id(kPlanId);
    (*bad_req.mutable_pull_send()->mutable_bundle_controllers())[10] =
        bad_endpoint;
    EXPECT_THAT(client->Call(t0_ctrl, bad_req),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Missing bundle_controllers entry for bundle 20 without controller_address
  // is rejected fail-closed.
  {
    ::tpu_sync::proto::StartWeightTransferRequest incomplete_req;
    incomplete_req.set_uuid(kUuid);
    incomplete_req.set_plan_id(kPlanId);
    incomplete_req.set_timeout_ms(10000);
    (*incomplete_req.mutable_pull_send()->mutable_bundle_controllers())[10] =
        t0_ctrl;
    EXPECT_THAT(client->Call(t0_ctrl, incomplete_req),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Start pull_send on trainer0 before D2H finishes: bundles are eagerly
  // seeded in their respective controllers immediately upon StartTransfer
  // returning, while PullChunks waits on HostStagingStore readiness.
  ::tpu_sync::proto::StartWeightTransferRequest send_req;
  send_req.set_uuid(kUuid);
  send_req.set_plan_id(kPlanId);
  send_req.set_timeout_ms(10000);
  (*send_req.mutable_pull_send()->mutable_bundle_controllers())[10] = t0_ctrl;
  (*send_req.mutable_pull_send()->mutable_bundle_controllers())[20] = t1_ctrl;
  ABSL_ASSERT_OK(client->Call(t0_ctrl, send_req));

  auto get_peers =
      [&](const std::string& ctrl_addr,
          uint64_t bundle_id) -> absl::StatusOr<std::vector<std::string>> {
    ::tpu_sync::proto::GetAvailablePeersRequest peers_req;
    peers_req.set_uuid(kUuid);
    peers_req.set_bundle_id(bundle_id);
    ABSL_ASSIGN_OR_RETURN(::tpu_sync::proto::GetAvailablePeersResponse resp,
                          client->Call(ctrl_addr, peers_req));
    return std::vector<std::string>(resp.peer_endpoints().begin(),
                                    resp.peer_endpoints().end());
  };
  EXPECT_THAT(get_peers(t0_ctrl, 10), IsOkAndHolds(ElementsAre(t0_data)));
  EXPECT_THAT(get_peers(t1_ctrl, 20), IsOkAndHolds(ElementsAre(t0_data)));

  // Start pull_receive on sampler using the same distributed
  // bundle_controllers, then mark trainer staging ready (simulating D2H).
  ::tpu_sync::proto::StartWeightTransferRequest recv_req;
  recv_req.set_uuid(kUuid);
  recv_req.set_plan_id(kPlanId);
  recv_req.set_timeout_ms(10000);
  (*recv_req.mutable_pull_receive()->mutable_bundle_controllers())[10] =
      t0_ctrl;
  (*recv_req.mutable_pull_receive()->mutable_bundle_controllers())[20] =
      t1_ctrl;
  ABSL_ASSERT_OK(client->Call(s_ctrl, recv_req));
  ABSL_ASSERT_OK(trainer0_store->MarkReady());

  ::tpu_sync::proto::WaitWeightTransferRequest wait_req;
  wait_req.set_uuid(kUuid);
  wait_req.set_timeout_ms(10000);
  ABSL_ASSERT_OK(client->Call(s_ctrl, wait_req));
  ABSL_ASSERT_OK(client->Call(t0_ctrl, wait_req));

  EXPECT_THAT(sampler_store->GetBuffer(0, 0),
              IsOkAndHolds(ElementsAre(1, 2, 3, 4)));
  EXPECT_THAT(sampler_store->GetBuffer(1, 0),
              IsOkAndHolds(ElementsAre(5, 6, 7, 8)));

  // Sampler also promoted itself as a relay peer to each bundle's controller.
  EXPECT_THAT(get_peers(t0_ctrl, 10),
              IsOkAndHolds(UnorderedElementsAre(t0_data, s_data)));
  EXPECT_THAT(get_peers(t1_ctrl, 20),
              IsOkAndHolds(UnorderedElementsAre(t0_data, s_data)));

  sampler->Shutdown();
  trainer1->Shutdown();
  trainer0->Shutdown();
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

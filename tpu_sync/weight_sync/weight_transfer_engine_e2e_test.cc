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

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xla/tsl/concurrency/future.h"
#include "xla/tsl/platform/statusor.h"  // IWYU pragma: keep
#include "tpu_sync/common/control_pipe/control_dispatcher.h"
#include "tpu_sync/common/control_pipe/control_pipe_client.h"
#include "tpu_sync/common/control_pipe/control_pipe_server.h"
#include "tpu_sync/common/control_pipe/control_pipe_types.h"
#include "tpu_sync/proto/weight_transfer_service.pb.h"
#include "tpu_sync/rpc/raiden_service.pb.h"
#include "tpu_sync/weight_sync/host_staging_store.h"
#include "tpu_sync/weight_sync/transfer_plan_cache.h"
#include "tpu_sync/weight_sync/weight_transfer_engine.h"
#include "tpu_sync/weight_sync/weight_transfer_rpc_traits.h"
#include "tpu_sync/weight_sync/weight_transfer_session_manager.h"
#include "tpu_sync/weight_sync/weight_transfer_spec.h"

namespace tpu_raiden::weight_sync {

class WeightTransferEngineTestPeer {
 public:
  static tsl::Future<> GetTransferDoneFuture(const WeightTransferEngine& engine,
                                             uint64_t uuid) {
    return engine.GetTransferDoneFuture(uuid);
  }

  static absl::Status WaitTransfer(
      WeightTransferEngine& engine, uint64_t uuid, int64_t timeout_ms,
      absl::Time rpc_deadline = absl::InfiniteFuture()) {
    return engine.WaitTransfer(uuid, timeout_ms, rpc_deadline);
  }

  static void SetMaxConcurrentWaiters(WeightTransferEngine& engine,
                                      size_t max_waiters) {
    engine.max_concurrent_waiters_ = max_waiters;
  }

  static size_t ActiveWaiters(const WeightTransferEngine& engine) {
    return engine.active_waiters_.load(std::memory_order_acquire);
  }
};

namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::AnyOf;
using ::testing::ElementsAreArray;
using ::testing::HasSubstr;
using ::testing::Not;

ControlPipeConfig MakeControlConfig(ControlPipeBackendType backend) {
  ControlPipeConfig config;
  config.backend_type = backend;
  config.allow_legacy_framing = false;
  return config;
}

std::string LocalAddress(int port) { return absl::StrCat("127.0.0.1:", port); }

std::vector<uint8_t> MakeBytes(size_t count, uint8_t start_value) {
  std::vector<uint8_t> out(count);
  for (size_t i = 0; i < count; ++i) {
    out[i] = static_cast<uint8_t>(start_value + i);
  }
  return out;
}

std::vector<uint8_t> ConcatBytes(absl::Span<const uint8_t> a,
                                 absl::Span<const uint8_t> b) {
  std::vector<uint8_t> out;
  out.reserve(a.size() + b.size());
  out.insert(out.end(), a.begin(), a.end());
  out.insert(out.end(), b.begin(), b.end());
  return out;
}

void CopyIntoBuffer(HostStagingStore& store, uint64_t buffer_id,
                    uint32_t shard_id, absl::Span<const uint8_t> bytes) {
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> dst,
                       store.GetMutableBuffer(buffer_id, shard_id));
  ASSERT_GE(dst.size(), bytes.size());
  std::copy(bytes.begin(), bytes.end(), dst.begin());
}

absl::Status CallStartTransfer(
    ControlPipeClient& client, const std::string& control_addr, uint64_t uuid,
    uint64_t plan_id, WeightTransferSessionType mode, int64_t timeout_ms) {
  ::tpu_sync::proto::StartWeightTransferRequest req;
  req.set_uuid(uuid);
  req.set_plan_id(plan_id);
  switch (mode) {
    case WeightTransferSessionType::kPushSend:
      req.mutable_push_send();
      break;
    case WeightTransferSessionType::kPullSend:
      req.mutable_pull_send();
      break;
    case WeightTransferSessionType::kPushReceive:
      req.mutable_push_receive();
      break;
    case WeightTransferSessionType::kPullReceive:
      req.mutable_pull_receive();
      break;
  }
  req.set_timeout_ms(timeout_ms);
  return client.Call(control_addr, req).status();
}

absl::Status CallWaitTransfer(
    ControlPipeClient& client, const std::string& control_addr, uint64_t uuid,
    int64_t timeout_ms, absl::Duration rpc_timeout = absl::ZeroDuration()) {
  ::tpu_sync::proto::WaitWeightTransferRequest req;
  req.set_uuid(uuid);
  req.set_timeout_ms(timeout_ms);
  return client.Call(control_addr, req, rpc_timeout).status();
}

std::shared_ptr<const CompiledTransferPlan> MakeReceivePlan(
    uint64_t plan_id, absl::Span<const int32_t> chunks_per_layer) {
  ::tpu_sync::rpc::StartTransferRequest req;
  for (size_t layer = 0; layer < chunks_per_layer.size(); ++layer) {
    (*req.mutable_expected_layer_chunk_counts())[static_cast<int32_t>(layer)] =
        chunks_per_layer[layer];
  }
  auto plan = std::make_shared<CompiledTransferPlan>();
  plan->plan_id = plan_id;
  plan->bundle_specs.push_back(
      WeightTransferSpec{.bundle_id = 0, .request = std::move(req)});
  return plan;
}

// Builds a trainer push plan that fans out 2 source shards per layer to:
// - sampler_a_data (resharding 2 -> 1 by concatenating shards into dst shard 0)
// - sampler_b_data (resharding 2 -> 2 by swapping shard 0 <-> shard 1)
std::shared_ptr<const CompiledTransferPlan> MakeFanOutTrainerPlan(
    uint64_t plan_id, absl::Span<const size_t> layer_shard_sizes,
    const std::string& sampler_a_data, const std::string& sampler_b_data) {
  ::tpu_sync::rpc::StartTransferRequest req;
  req.set_is_sender(true);
  req.set_parallelism(2);
  for (size_t layer = 0; layer < layer_shard_sizes.size(); ++layer) {
    const int64_t shard_bytes = static_cast<int64_t>(layer_shard_sizes[layer]);
    for (int32_t src_shard = 0; src_shard < 2; ++src_shard) {
      auto* schedule = &(*req.mutable_shard_push_schedules())[src_shard];

      // Sampler A: 2 -> 1 concatenation into dst_shard_idx = 0.
      auto* to_a = schedule->add_entries();
      to_a->add_dst_peers(sampler_a_data);
      to_a->set_layer_idx(static_cast<int32_t>(layer));
      to_a->set_dst_shard_idx(0);
      to_a->set_src_offset_bytes(0);
      to_a->set_dst_offset_bytes(src_shard * shard_bytes);
      to_a->set_size_bytes(shard_bytes);

      // Sampler B: 2 -> 2 shard swap.
      auto* to_b = schedule->add_entries();
      to_b->add_dst_peers(sampler_b_data);
      to_b->set_layer_idx(static_cast<int32_t>(layer));
      to_b->set_dst_shard_idx(1 - src_shard);
      to_b->set_src_offset_bytes(0);
      to_b->set_dst_offset_bytes(0);
      to_b->set_size_bytes(shard_bytes);
    }
  }
  auto plan = std::make_shared<CompiledTransferPlan>();
  plan->plan_id = plan_id;
  plan->bundle_specs.push_back(
      WeightTransferSpec{.bundle_id = 0, .request = std::move(req)});
  return plan;
}

std::shared_ptr<const CompiledTransferPlan> MakeSingleLayerSendPlan(
    uint64_t plan_id, const std::string& receiver_data_addr,
    int64_t size_bytes) {
  ::tpu_sync::rpc::StartTransferRequest req;
  req.set_is_sender(true);
  req.set_parallelism(1);
  auto* entry = (*req.mutable_shard_push_schedules())[0].add_entries();
  entry->add_dst_peers(receiver_data_addr);
  entry->set_layer_idx(0);
  entry->set_dst_shard_idx(0);
  entry->set_src_offset_bytes(0);
  entry->set_dst_offset_bytes(0);
  entry->set_size_bytes(size_bytes);

  auto plan = std::make_shared<CompiledTransferPlan>();
  plan->plan_id = plan_id;
  plan->bundle_specs.push_back(
      WeightTransferSpec{.bundle_id = 0, .request = std::move(req)});
  return plan;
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

class WeightTransferEngineE2ETest
    : public ::testing::TestWithParam<ControlPipeBackendType> {};

TEST_P(WeightTransferEngineE2ETest,
       CoordinatedPushOneTrainerToTwoSamplersPipelinedAndMultiEpoch) {
  const std::vector<size_t> trainer_layer_sizes = {4, 6, 8};
  const std::vector<size_t> sampler_a_layer_sizes = {8, 12, 16};
  const std::vector<int32_t> chunks_per_layer = {2, 2, 2};
  constexpr uint64_t kPlanId = 100;

  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<HostStagingStore> trainer_store,
      HostStagingStore::CreateAllocated(trainer_layer_sizes, /*num_shards=*/2));
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> sampler_a_store,
                       HostStagingStore::CreateAllocated(sampler_a_layer_sizes,
                                                         /*num_shards=*/1));
  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<HostStagingStore> sampler_b_store,
      HostStagingStore::CreateAllocated(trainer_layer_sizes, /*num_shards=*/2));

  ControlPipeConfig config = MakeControlConfig(GetParam());
  std::atomic<int> sampler_a_plan_fetches{0};
  TF_ASSERT_OK_AND_ASSIGN(TestPlanOrchestrator sampler_a_orchestrator,
                       TestPlanOrchestrator::Create(
                           config, [&sampler_a_plan_fetches,
                                    chunks_per_layer](uint64_t plan_id) {
                             ++sampler_a_plan_fetches;
                             return ToFetchPlanResponse(
                                 *MakeReceivePlan(plan_id, chunks_per_layer));
                           }));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferEngine> sampler_a,
      WeightTransferEngine::Create(
          sampler_a_store,
          WeightTransferEngine::Options{
              .control_pipe_config = config,
              .transfer_plan_holder = sampler_a_orchestrator.address(),
          }));
  std::atomic<int> sampler_b_plan_fetches{0};
  TF_ASSERT_OK_AND_ASSIGN(TestPlanOrchestrator sampler_b_orchestrator,
                       TestPlanOrchestrator::Create(
                           config, [&sampler_b_plan_fetches,
                                    chunks_per_layer](uint64_t plan_id) {
                             ++sampler_b_plan_fetches;
                             return ToFetchPlanResponse(
                                 *MakeReceivePlan(plan_id, chunks_per_layer));
                           }));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferEngine> sampler_b,
      WeightTransferEngine::Create(
          sampler_b_store,
          WeightTransferEngine::Options{
              .control_pipe_config = config,
              .transfer_plan_holder = sampler_b_orchestrator.address(),
          }));

  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts sampler_a_ports,
                       sampler_a->Start());
  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts sampler_b_ports,
                       sampler_b->Start());

  std::atomic<int> trainer_plan_fetches{0};
  const std::string sampler_a_data = LocalAddress(sampler_a_ports.data_port);
  const std::string sampler_b_data = LocalAddress(sampler_b_ports.data_port);
  TF_ASSERT_OK_AND_ASSIGN(
      TestPlanOrchestrator trainer_orchestrator,
      TestPlanOrchestrator::Create(
          config, [&trainer_plan_fetches, trainer_layer_sizes, sampler_a_data,
                   sampler_b_data](uint64_t plan_id) {
            ++trainer_plan_fetches;
            return ToFetchPlanResponse(*MakeFanOutTrainerPlan(
                plan_id, trainer_layer_sizes, sampler_a_data, sampler_b_data));
          }));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferEngine> trainer,
      WeightTransferEngine::Create(
          trainer_store,
          WeightTransferEngine::Options{
              .control_pipe_config = config,
              .transfer_plan_holder = trainer_orchestrator.address(),
          }));
  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts trainer_ports,
                       trainer->Start());

  const std::string trainer_ctrl = LocalAddress(trainer_ports.control_port);
  const std::string sampler_a_ctrl = LocalAddress(sampler_a_ports.control_port);
  const std::string sampler_b_ctrl = LocalAddress(sampler_b_ports.control_port);

  std::unique_ptr<ControlPipeClient> coordinator =
      CreateControlPipeClient(config);

  // Epoch 1: Start receives on both samplers, then send on trainer, then issue
  // concurrent blocking WaitWeightTransfer RPCs before layers are staged.
  ABSL_ASSERT_OK(CallStartTransfer(
      *coordinator, sampler_a_ctrl, /*uuid=*/1, kPlanId,
      WeightTransferSessionType::kPushReceive,
      /*timeout_ms=*/15000));
  ABSL_ASSERT_OK(CallStartTransfer(
      *coordinator, sampler_b_ctrl, /*uuid=*/1, kPlanId,
      WeightTransferSessionType::kPushReceive,
      /*timeout_ms=*/15000));
  ABSL_ASSERT_OK(CallStartTransfer(
      *coordinator, trainer_ctrl, /*uuid=*/1, kPlanId,
      WeightTransferSessionType::kPushSend,
      /*timeout_ms=*/15000));

  absl::Status wait_send_ep1;
  absl::Status wait_a_ep1;
  absl::Status wait_b_ep1;
  std::thread wait_send_thread([&]() {
    wait_send_ep1 = CallWaitTransfer(*coordinator, trainer_ctrl, /*uuid=*/1,
                                     /*timeout_ms=*/15000);
  });
  std::thread wait_a_thread([&]() {
    wait_a_ep1 = CallWaitTransfer(*coordinator, sampler_a_ctrl, /*uuid=*/1,
                                  /*timeout_ms=*/15000);
  });
  std::thread wait_b_thread([&]() {
    wait_b_ep1 = CallWaitTransfer(*coordinator, sampler_b_ctrl, /*uuid=*/1,
                                  /*timeout_ms=*/15000);
  });

  // Pipeline layer-by-layer MarkReady on trainer and observe incremental
  // layer readiness on both samplers before later layers are staged.
  std::vector<std::vector<std::vector<uint8_t>>> ep1_data(3);
  for (size_t layer = 0; layer < trainer_layer_sizes.size(); ++layer) {
    const uint8_t base = static_cast<uint8_t>(10 + layer * 30);
    ep1_data[layer].push_back(MakeBytes(trainer_layer_sizes[layer], base));
    ep1_data[layer].push_back(
        MakeBytes(trainer_layer_sizes[layer], static_cast<uint8_t>(base + 15)));
    CopyIntoBuffer(*trainer_store, layer, 0, ep1_data[layer][0]);
    CopyIntoBuffer(*trainer_store, layer, 1, ep1_data[layer][1]);
    ABSL_ASSERT_OK(trainer_store->MarkReady(layer));

    ABSL_EXPECT_OK(sampler_a_store->GetDataReadyFuture(layer).Await());
    ABSL_EXPECT_OK(sampler_b_store->GetDataReadyFuture(layer).Await());
    if (layer + 1 < trainer_layer_sizes.size()) {
      EXPECT_FALSE(sampler_a_store->GetDataReadyFuture(layer + 1).IsReady());
      EXPECT_FALSE(sampler_b_store->GetDataReadyFuture(layer + 1).IsReady());
    }
  }

  wait_send_thread.join();
  wait_a_thread.join();
  wait_b_thread.join();
  ABSL_EXPECT_OK(wait_send_ep1);
  ABSL_EXPECT_OK(wait_a_ep1);
  ABSL_EXPECT_OK(wait_b_ep1);

  EXPECT_EQ(sampler_a_store->uuid(), 1u);
  EXPECT_EQ(sampler_b_store->uuid(), 1u);
  for (size_t layer = 0; layer < trainer_layer_sizes.size(); ++layer) {
    EXPECT_THAT(sampler_a_store->GetBuffer(layer, 0),
                IsOkAndHolds(ElementsAreArray(
                    ConcatBytes(ep1_data[layer][0], ep1_data[layer][1]))));
    EXPECT_THAT(sampler_b_store->GetBuffer(layer, 0),
                IsOkAndHolds(ElementsAreArray(ep1_data[layer][1])));
    EXPECT_THAT(sampler_b_store->GetBuffer(layer, 1),
                IsOkAndHolds(ElementsAreArray(ep1_data[layer][0])));
  }

  // Epoch 2: Reuse the same cached plan_id with fresh epoch data staged ahead
  // of StartWeightTransfer.
  trainer_store->Reset(/*uuid=*/2);
  std::vector<std::vector<std::vector<uint8_t>>> ep2_data(3);
  for (size_t layer = 0; layer < trainer_layer_sizes.size(); ++layer) {
    const uint8_t base = static_cast<uint8_t>(120 + layer * 30);
    ep2_data[layer].push_back(MakeBytes(trainer_layer_sizes[layer], base));
    ep2_data[layer].push_back(
        MakeBytes(trainer_layer_sizes[layer], static_cast<uint8_t>(base + 15)));
    CopyIntoBuffer(*trainer_store, layer, 0, ep2_data[layer][0]);
    CopyIntoBuffer(*trainer_store, layer, 1, ep2_data[layer][1]);
  }
  ABSL_ASSERT_OK(trainer_store->MarkReady());

  ABSL_ASSERT_OK(CallStartTransfer(
      *coordinator, sampler_a_ctrl, /*uuid=*/2, kPlanId,
      WeightTransferSessionType::kPushReceive,
      /*timeout_ms=*/15000));
  ABSL_ASSERT_OK(CallStartTransfer(
      *coordinator, sampler_b_ctrl, /*uuid=*/2, kPlanId,
      WeightTransferSessionType::kPushReceive,
      /*timeout_ms=*/15000));
  ABSL_ASSERT_OK(CallStartTransfer(
      *coordinator, trainer_ctrl, /*uuid=*/2, kPlanId,
      WeightTransferSessionType::kPushSend,
      /*timeout_ms=*/15000));

  ABSL_EXPECT_OK(CallWaitTransfer(*coordinator, trainer_ctrl, /*uuid=*/2,
                                  /*timeout_ms=*/15000));
  ABSL_EXPECT_OK(CallWaitTransfer(*coordinator, sampler_a_ctrl, /*uuid=*/2,
                                  /*timeout_ms=*/15000));
  ABSL_EXPECT_OK(CallWaitTransfer(*coordinator, sampler_b_ctrl, /*uuid=*/2,
                                  /*timeout_ms=*/15000));

  EXPECT_EQ(sampler_a_store->uuid(), 2u);
  EXPECT_EQ(sampler_b_store->uuid(), 2u);
  for (size_t layer = 0; layer < trainer_layer_sizes.size(); ++layer) {
    EXPECT_THAT(sampler_a_store->GetBuffer(layer, 0),
                IsOkAndHolds(ElementsAreArray(
                    ConcatBytes(ep2_data[layer][0], ep2_data[layer][1]))));
    EXPECT_THAT(sampler_b_store->GetBuffer(layer, 0),
                IsOkAndHolds(ElementsAreArray(ep2_data[layer][1])));
    EXPECT_THAT(sampler_b_store->GetBuffer(layer, 1),
                IsOkAndHolds(ElementsAreArray(ep2_data[layer][0])));
  }

  // Plans were fetched once on epoch 1 and hit TransferPlanCache on epoch 2.
  EXPECT_EQ(trainer_plan_fetches.load(), 1);
  EXPECT_EQ(sampler_a_plan_fetches.load(), 1);
  EXPECT_EQ(sampler_b_plan_fetches.load(), 1);

  // Completed epoch 1 transfer outcome stays queryable via WaitWeightTransfer.
  ABSL_EXPECT_OK(CallWaitTransfer(*coordinator, sampler_a_ctrl, /*uuid=*/1,
                                  /*timeout_ms=*/1000));

  trainer->Shutdown();
  sampler_a->Shutdown();
  sampler_b->Shutdown();
}

TEST_P(WeightTransferEngineE2ETest,
       WaitWeightTransferValidationTimeoutAndErrorPropagation) {
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> trainer_store,
                       HostStagingStore::CreateAllocated({8}, 1));
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> sampler_store,
                       HostStagingStore::CreateAllocated({8}, 1));

  ControlPipeConfig config = MakeControlConfig(GetParam());
  TF_ASSERT_OK_AND_ASSIGN(
      TestPlanOrchestrator sampler_orchestrator,
      TestPlanOrchestrator::Create(config, [](uint64_t plan_id) {
        return ToFetchPlanResponse(*MakeReceivePlan(plan_id, {1}));
      }));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferEngine> sampler,
      WeightTransferEngine::Create(
          sampler_store,
          WeightTransferEngine::Options{
              .control_pipe_config = config,
              .transfer_plan_holder = sampler_orchestrator.address(),
          }));
  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts sampler_ports,
                       sampler->Start());

  const std::string sampler_data = LocalAddress(sampler_ports.data_port);
  TF_ASSERT_OK_AND_ASSIGN(
      TestPlanOrchestrator trainer_orchestrator,
      TestPlanOrchestrator::Create(config, [sampler_data](uint64_t plan_id) {
        return ToFetchPlanResponse(
            *MakeSingleLayerSendPlan(plan_id, sampler_data, 8));
      }));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferEngine> trainer,
      WeightTransferEngine::Create(
          trainer_store,
          WeightTransferEngine::Options{
              .control_pipe_config = config,
              .transfer_plan_holder = trainer_orchestrator.address(),
          }));
  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts trainer_ports,
                       trainer->Start());
  const std::string trainer_ctrl = LocalAddress(trainer_ports.control_port);
  const std::string sampler_ctrl = LocalAddress(sampler_ports.control_port);

  std::unique_ptr<ControlPipeClient> coordinator =
      CreateControlPipeClient(config);

  // Validation and unknown uuid errors.
  EXPECT_THAT(CallWaitTransfer(*coordinator, sampler_ctrl, /*uuid=*/0,
                               /*timeout_ms=*/100),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      CallWaitTransfer(
          *coordinator, sampler_ctrl,
          static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1,
          /*timeout_ms=*/100),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(CallWaitTransfer(*coordinator, sampler_ctrl, /*uuid=*/1,
                               /*timeout_ms=*/-5),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(CallWaitTransfer(*coordinator, sampler_ctrl, /*uuid=*/999,
                               /*timeout_ms=*/100),
              StatusIs(absl::StatusCode::kNotFound));

  // Wait timeout returns DEADLINE_EXCEEDED without cancelling the transfer.
  ABSL_ASSERT_OK(CallStartTransfer(
      *coordinator, sampler_ctrl, /*uuid=*/10, /*plan_id=*/1,
      WeightTransferSessionType::kPushReceive,
      /*timeout_ms=*/10000));
  EXPECT_THAT(CallWaitTransfer(*coordinator, sampler_ctrl, /*uuid=*/10,
                               /*timeout_ms=*/50),
              StatusIs(absl::StatusCode::kDeadlineExceeded));

  const std::vector<uint8_t> payload = MakeBytes(8, 0x30);
  CopyIntoBuffer(*trainer_store, 0, 0, payload);
  ABSL_ASSERT_OK(trainer_store->MarkReady(0));
  ABSL_ASSERT_OK(CallStartTransfer(
      *coordinator, trainer_ctrl, /*uuid=*/10, /*plan_id=*/1,
      WeightTransferSessionType::kPushSend,
      /*timeout_ms=*/10000));
  ABSL_EXPECT_OK(CallWaitTransfer(*coordinator, trainer_ctrl, /*uuid=*/10,
                                  /*timeout_ms=*/10000));
  ABSL_EXPECT_OK(CallWaitTransfer(*coordinator, sampler_ctrl, /*uuid=*/10,
                                  /*timeout_ms=*/10000));
  EXPECT_THAT(sampler_store->GetBuffer(0, 0),
              IsOkAndHolds(ElementsAreArray(payload)));

  // Error propagation: push with no active receive session on the target fails
  // the send session, and WaitWeightTransfer returns that failure status.
  trainer_store->Reset(/*uuid=*/20);
  CopyIntoBuffer(*trainer_store, 0, 0, payload);
  ABSL_ASSERT_OK(trainer_store->MarkReady(0));
  ABSL_ASSERT_OK(CallStartTransfer(
      *coordinator, trainer_ctrl, /*uuid=*/20, /*plan_id=*/1,
      WeightTransferSessionType::kPushSend,
      /*timeout_ms=*/10000));
  const absl::Status wait_err = CallWaitTransfer(
      *coordinator, trainer_ctrl, /*uuid=*/20, /*timeout_ms=*/10000);
  EXPECT_THAT(wait_err, Not(IsOk()));
  EXPECT_NE(wait_err.code(), absl::StatusCode::kDeadlineExceeded);

  trainer->Shutdown();
  sampler->Shutdown();
}

TEST_P(WeightTransferEngineE2ETest,
       WaitTransferHonorsRpcDeadlineWithoutCancellingSession) {
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> trainer_store,
                       HostStagingStore::CreateAllocated({8}, 1));
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> sampler_store,
                       HostStagingStore::CreateAllocated({8}, 1));

  ControlPipeConfig config = MakeControlConfig(GetParam());
  TF_ASSERT_OK_AND_ASSIGN(
      TestPlanOrchestrator sampler_orchestrator,
      TestPlanOrchestrator::Create(config, [](uint64_t plan_id) {
        return ToFetchPlanResponse(*MakeReceivePlan(plan_id, {1}));
      }));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferEngine> sampler,
      WeightTransferEngine::Create(
          sampler_store,
          WeightTransferEngine::Options{
              .control_pipe_config = config,
              .transfer_plan_holder = sampler_orchestrator.address(),
          }));
  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts sampler_ports,
                       sampler->Start());

  const std::string sampler_data = LocalAddress(sampler_ports.data_port);
  TF_ASSERT_OK_AND_ASSIGN(
      TestPlanOrchestrator trainer_orchestrator,
      TestPlanOrchestrator::Create(config, [sampler_data](uint64_t plan_id) {
        return ToFetchPlanResponse(
            *MakeSingleLayerSendPlan(plan_id, sampler_data, 8));
      }));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferEngine> trainer,
      WeightTransferEngine::Create(
          trainer_store,
          WeightTransferEngine::Options{
              .control_pipe_config = config,
              .transfer_plan_holder = trainer_orchestrator.address(),
          }));
  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts trainer_ports,
                       trainer->Start());
  const std::string trainer_ctrl = LocalAddress(trainer_ports.control_port);
  const std::string sampler_ctrl = LocalAddress(sampler_ports.control_port);

  std::unique_ptr<ControlPipeClient> coordinator =
      CreateControlPipeClient(config);
  ABSL_ASSERT_OK(CallStartTransfer(
      *coordinator, sampler_ctrl, /*uuid=*/40, /*plan_id=*/1,
      WeightTransferSessionType::kPushReceive,
      /*timeout_ms=*/10000));

  // Unbounded request timeout_ms (0) is bounded by rpc_deadline.
  EXPECT_THAT(WeightTransferEngineTestPeer::WaitTransfer(
                  *sampler, /*uuid=*/40, /*timeout_ms=*/0,
                  absl::Now() + absl::Milliseconds(50)),
              StatusIs(absl::StatusCode::kDeadlineExceeded));
  // Earlier rpc_deadline also caps a larger finite request timeout_ms.
  EXPECT_THAT(WeightTransferEngineTestPeer::WaitTransfer(
                  *sampler, /*uuid=*/40,
                  /*timeout_ms=*/10000, absl::Now() + absl::Milliseconds(50)),
              StatusIs(absl::StatusCode::kDeadlineExceeded));
  // Already-expired rpc_deadline returns DEADLINE_EXCEEDED immediately.
  EXPECT_THAT(WeightTransferEngineTestPeer::WaitTransfer(
                  *sampler, /*uuid=*/40, /*timeout_ms=*/0,
                  absl::Now() - absl::Seconds(1)),
              StatusIs(absl::StatusCode::kDeadlineExceeded));

  // Over gRPC, ControlPipe propagates the client RPC deadline into
  // ctx.deadline so an unbounded timeout_ms=0 call unwinds when the RPC
  // deadline expires without cancelling the underlying session.
  // Over non-gRPC backends without deadline propagation (e.g. TCP), timeout_ms
  // == 0 falls back to ControlPipeConfig::default_timeout so the server
  // handler still unwinds cleanly.
  if (GetParam() == ControlPipeBackendType::kGrpc) {
    EXPECT_THAT(CallWaitTransfer(*coordinator, sampler_ctrl, /*uuid=*/40,
                                 /*timeout_ms=*/0, absl::Milliseconds(80)),
                StatusIs(absl::StatusCode::kDeadlineExceeded));
  } else {
    TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> tcp_store,
                         HostStagingStore::CreateAllocated({8}, 1));
    ControlPipeConfig short_default_config = MakeControlConfig(GetParam());
    short_default_config.default_timeout = absl::Milliseconds(80);
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<WeightTransferEngine> bounded_sampler,
        WeightTransferEngine::Create(
            tcp_store,
            WeightTransferEngine::Options{
                .control_pipe_config = short_default_config,
                .transfer_plan_holder = sampler_orchestrator.address(),
            }));
    TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts bounded_ports,
                         bounded_sampler->Start());
    const std::string bounded_ctrl = LocalAddress(bounded_ports.control_port);
    ABSL_ASSERT_OK(CallStartTransfer(
        *coordinator, bounded_ctrl, /*uuid=*/41,
        /*plan_id=*/1, WeightTransferSessionType::kPushReceive,
        /*timeout_ms=*/10000));
    EXPECT_THAT(
        CallWaitTransfer(*coordinator, bounded_ctrl, /*uuid=*/41,
                         /*timeout_ms=*/0, absl::Seconds(5)),
        StatusIs(absl::StatusCode::kDeadlineExceeded,
                 HasSubstr("RPC deadline exceeded")));
    // Large positive timeout_ms values are also capped by default_timeout on
    // non-gRPC backends without deadline propagation.
    EXPECT_THAT(
        CallWaitTransfer(*coordinator, bounded_ctrl, /*uuid=*/41,
                         /*timeout_ms=*/600000, absl::Seconds(5)),
        StatusIs(absl::StatusCode::kDeadlineExceeded,
                 HasSubstr("RPC deadline exceeded")));
    EXPECT_FALSE(WeightTransferEngineTestPeer::GetTransferDoneFuture(
                     *bounded_sampler, /*uuid=*/41)
                     .IsReady());
    bounded_sampler->Shutdown();
  }

  // The receive session remains active and completes once the trainer pushes.
  EXPECT_FALSE(
      WeightTransferEngineTestPeer::GetTransferDoneFuture(*sampler, /*uuid=*/40)
          .IsReady());
  const std::vector<uint8_t> payload = MakeBytes(8, 0x70);
  CopyIntoBuffer(*trainer_store, 0, 0, payload);
  ABSL_ASSERT_OK(trainer_store->MarkReady(0));
  ABSL_ASSERT_OK(CallStartTransfer(
      *coordinator, trainer_ctrl, /*uuid=*/40, /*plan_id=*/1,
      WeightTransferSessionType::kPushSend,
      /*timeout_ms=*/10000));
  ABSL_EXPECT_OK(CallWaitTransfer(*coordinator, trainer_ctrl, /*uuid=*/40,
                                  /*timeout_ms=*/10000));
  ABSL_EXPECT_OK(CallWaitTransfer(*coordinator, sampler_ctrl, /*uuid=*/40,
                                  /*timeout_ms=*/10000));
  // An already-completed transfer still returns OK even with a past deadline.
  ABSL_EXPECT_OK(WeightTransferEngineTestPeer::WaitTransfer(
      *sampler, /*uuid=*/40, /*timeout_ms=*/0, absl::Now() - absl::Seconds(1)));

  trainer->Shutdown();
  sampler->Shutdown();
}

TEST_P(WeightTransferEngineE2ETest,
       WaitWeightTransferRejectsExcessConcurrentWaiters) {
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> trainer_store,
                       HostStagingStore::CreateAllocated({8}, 1));
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> sampler_store,
                       HostStagingStore::CreateAllocated({8}, 1));
  ControlPipeConfig config = MakeControlConfig(GetParam());
  TF_ASSERT_OK_AND_ASSIGN(
      TestPlanOrchestrator sampler_orchestrator,
      TestPlanOrchestrator::Create(config, [](uint64_t plan_id) {
        return ToFetchPlanResponse(*MakeReceivePlan(plan_id, {1}));
      }));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferEngine> sampler,
      WeightTransferEngine::Create(
          sampler_store,
          WeightTransferEngine::Options{
              .control_pipe_config = config,
              .transfer_plan_holder = sampler_orchestrator.address(),
          }));
  WeightTransferEngineTestPeer::SetMaxConcurrentWaiters(*sampler, 1);
  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts sampler_ports,
                       sampler->Start());
  const std::string sampler_data = LocalAddress(sampler_ports.data_port);
  const std::string sampler_ctrl = LocalAddress(sampler_ports.control_port);

  TF_ASSERT_OK_AND_ASSIGN(
      TestPlanOrchestrator trainer_orchestrator,
      TestPlanOrchestrator::Create(config, [sampler_data](uint64_t plan_id) {
        return ToFetchPlanResponse(
            *MakeSingleLayerSendPlan(plan_id, sampler_data, 8));
      }));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferEngine> trainer,
      WeightTransferEngine::Create(
          trainer_store,
          WeightTransferEngine::Options{
              .control_pipe_config = config,
              .transfer_plan_holder = trainer_orchestrator.address(),
          }));
  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts trainer_ports,
                       trainer->Start());
  const std::string trainer_ctrl = LocalAddress(trainer_ports.control_port);

  std::unique_ptr<ControlPipeClient> coordinator =
      CreateControlPipeClient(config);
  ABSL_ASSERT_OK(CallStartTransfer(
      *coordinator, sampler_ctrl, /*uuid=*/42, /*plan_id=*/1,
      WeightTransferSessionType::kPushReceive,
      /*timeout_ms=*/10000));

  absl::Status first_wait_status;
  std::thread first_waiter([&]() {
    std::unique_ptr<ControlPipeClient> wait_client =
        CreateControlPipeClient(config);
    first_wait_status = CallWaitTransfer(*wait_client, sampler_ctrl,
                                         /*uuid=*/42, /*timeout_ms=*/10000);
  });

  // Wait until the first waiter occupies the single waiter slot.
  const absl::Time poll_deadline = absl::Now() + absl::Seconds(5);
  while (WeightTransferEngineTestPeer::ActiveWaiters(*sampler) < 1 &&
         absl::Now() < poll_deadline) {
    absl::SleepFor(absl::Milliseconds(5));
  }
  ASSERT_EQ(WeightTransferEngineTestPeer::ActiveWaiters(*sampler), 1);

  // A second concurrent WaitWeightTransfer fails fast with RESOURCE_EXHAUSTED.
  EXPECT_THAT(CallWaitTransfer(*coordinator, sampler_ctrl, /*uuid=*/42,
                               /*timeout_ms=*/5000),
              StatusIs(absl::StatusCode::kResourceExhausted));

  // Complete the transfer so the first waiter finishes and releases its slot.
  CopyIntoBuffer(*trainer_store, 0, 0, MakeBytes(8, 0x90));
  ABSL_ASSERT_OK(trainer_store->MarkReady(0));
  ABSL_ASSERT_OK(CallStartTransfer(
      *coordinator, trainer_ctrl, /*uuid=*/42, /*plan_id=*/1,
      WeightTransferSessionType::kPushSend,
      /*timeout_ms=*/10000));
  ABSL_EXPECT_OK(CallWaitTransfer(*coordinator, trainer_ctrl, /*uuid=*/42,
                                  /*timeout_ms=*/10000));
  first_waiter.join();
  ABSL_EXPECT_OK(first_wait_status);
  EXPECT_EQ(WeightTransferEngineTestPeer::ActiveWaiters(*sampler), 0);

  // Once the slot is released, a new blocking WaitWeightTransfer is accepted.
  ABSL_ASSERT_OK(CallStartTransfer(
      *coordinator, sampler_ctrl, /*uuid=*/43, /*plan_id=*/1,
      WeightTransferSessionType::kPushReceive,
      /*timeout_ms=*/10000));
  EXPECT_THAT(CallWaitTransfer(*coordinator, sampler_ctrl, /*uuid=*/43,
                               /*timeout_ms=*/50),
              StatusIs(absl::StatusCode::kDeadlineExceeded));

  trainer->Shutdown();
  sampler->Shutdown();
}

TEST_P(WeightTransferEngineE2ETest,
       ShutdownUnblocksInFlightWaitWeightTransferAndActivePushSend) {
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> trainer_store,
                       HostStagingStore::CreateAllocated({8}, 1));
  ControlPipeConfig config = MakeControlConfig(GetParam());
  TF_ASSERT_OK_AND_ASSIGN(
      TestPlanOrchestrator trainer_orchestrator,
      TestPlanOrchestrator::Create(config, [](uint64_t plan_id) {
        return ToFetchPlanResponse(
            *MakeSingleLayerSendPlan(plan_id, "127.0.0.1:1", 8));
      }));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferEngine> trainer,
      WeightTransferEngine::Create(
          trainer_store,
          WeightTransferEngine::Options{
              .control_pipe_config = config,
              .transfer_plan_holder = trainer_orchestrator.address(),
          }));
  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts trainer_ports,
                       trainer->Start());
  const std::string trainer_ctrl = LocalAddress(trainer_ports.control_port);

  std::unique_ptr<ControlPipeClient> coordinator =
      CreateControlPipeClient(config);
  ABSL_ASSERT_OK(CallStartTransfer(
      *coordinator, trainer_ctrl, /*uuid=*/30, /*plan_id=*/1,
      WeightTransferSessionType::kPushSend,
      /*timeout_ms=*/0));
  tsl::Future<> done_future =
      WeightTransferEngineTestPeer::GetTransferDoneFuture(*trainer,
                                                          /*uuid=*/30);
  EXPECT_FALSE(done_future.IsReady());

  // Issue an unbounded WaitWeightTransfer RPC while PushSendSession is parked
  // waiting for host staging readiness.
  absl::Status rpc_wait_status;
  std::thread wait_thread([&]() {
    std::unique_ptr<ControlPipeClient> wait_client =
        CreateControlPipeClient(config);
    rpc_wait_status = CallWaitTransfer(*wait_client, trainer_ctrl, /*uuid=*/30,
                                       /*timeout_ms=*/0);
  });

  const absl::Time poll_deadline = absl::Now() + absl::Seconds(5);
  while (WeightTransferEngineTestPeer::ActiveWaiters(*trainer) < 1 &&
         absl::Now() < poll_deadline) {
    absl::SleepFor(absl::Milliseconds(5));
  }
  ASSERT_EQ(WeightTransferEngineTestPeer::ActiveWaiters(*trainer), 1);

  // Shutdown must cancel the in-flight WaitWeightTransfer handler before
  // stopping ControlPipeServer and fail pending staging readiness so neither
  // ControlPipeServer::Stop() nor session teardown deadlocks.
  trainer->Shutdown();
  wait_thread.join();

  EXPECT_THAT(rpc_wait_status,
              AnyOf(StatusIs(absl::StatusCode::kCancelled),
                    StatusIs(absl::StatusCode::kUnavailable)));
  EXPECT_TRUE(done_future.IsReady());
  EXPECT_THAT(done_future.Await(), StatusIs(absl::StatusCode::kCancelled));
  // Calling WaitTransfer after Shutdown (or racing after state_ == kStopped)
  // must consistently return CANCELLED rather than NOT_FOUND.
  EXPECT_THAT(WeightTransferEngineTestPeer::WaitTransfer(*trainer, /*uuid=*/30,
                                                         /*timeout_ms=*/1000),
              StatusIs(absl::StatusCode::kCancelled));
  EXPECT_THAT(WeightTransferEngineTestPeer::GetTransferDoneFuture(*trainer,
                                                                  /*uuid=*/30)
                  .Await(),
              StatusIs(absl::StatusCode::kCancelled));
}

TEST_P(WeightTransferEngineE2ETest,
       WaitWeightTransferByUuidJoinsRelayReceiveAndSendSessions) {
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> trainer_store,
                       HostStagingStore::CreateAllocated({8}, 1));
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> relay_store,
                       HostStagingStore::CreateAllocated({8}, 1));
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<HostStagingStore> leaf_store,
                       HostStagingStore::CreateAllocated({8}, 1));

  ControlPipeConfig config = MakeControlConfig(GetParam());
  TF_ASSERT_OK_AND_ASSIGN(
      TestPlanOrchestrator leaf_orchestrator,
      TestPlanOrchestrator::Create(config, [](uint64_t plan_id) {
        return ToFetchPlanResponse(*MakeReceivePlan(plan_id, {1}));
      }));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferEngine> leaf,
      WeightTransferEngine::Create(
          leaf_store, WeightTransferEngine::Options{
                          .control_pipe_config = config,
                          .transfer_plan_holder = leaf_orchestrator.address(),
                      }));
  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts leaf_ports,
                       leaf->Start());
  const std::string leaf_data = LocalAddress(leaf_ports.data_port);
  const std::string leaf_ctrl = LocalAddress(leaf_ports.control_port);

  TF_ASSERT_OK_AND_ASSIGN(
      TestPlanOrchestrator relay_orchestrator,
      TestPlanOrchestrator::Create(config, [leaf_data](uint64_t plan_id) {
        if (plan_id == 1) {
          return ToFetchPlanResponse(*MakeReceivePlan(plan_id, {1}));
        }
        return ToFetchPlanResponse(
            *MakeSingleLayerSendPlan(plan_id, leaf_data, 8));
      }));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferEngine> relay,
      WeightTransferEngine::Create(
          relay_store, WeightTransferEngine::Options{
                           .control_pipe_config = config,
                           .transfer_plan_holder = relay_orchestrator.address(),
                       }));
  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts relay_ports,
                       relay->Start());
  const std::string relay_data = LocalAddress(relay_ports.data_port);
  const std::string relay_ctrl = LocalAddress(relay_ports.control_port);

  TF_ASSERT_OK_AND_ASSIGN(
      TestPlanOrchestrator trainer_orchestrator,
      TestPlanOrchestrator::Create(config, [relay_data](uint64_t plan_id) {
        return ToFetchPlanResponse(
            *MakeSingleLayerSendPlan(plan_id, relay_data, 8));
      }));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<WeightTransferEngine> trainer,
      WeightTransferEngine::Create(
          trainer_store,
          WeightTransferEngine::Options{
              .control_pipe_config = config,
              .transfer_plan_holder = trainer_orchestrator.address(),
          }));
  TF_ASSERT_OK_AND_ASSIGN(WeightTransferEngine::BoundPorts trainer_ports,
                       trainer->Start());
  const std::string trainer_ctrl = LocalAddress(trainer_ports.control_port);

  std::unique_ptr<ControlPipeClient> coordinator =
      CreateControlPipeClient(config);

  // Start leaf receive, relay receive + relay push-send (two sessions on the
  // same uuid=77), and trainer push-send.
  constexpr uint64_t kRelayUuid = 77;
  ABSL_ASSERT_OK(CallStartTransfer(
      *coordinator, leaf_ctrl, kRelayUuid, /*plan_id=*/1,
      WeightTransferSessionType::kPushReceive,
      /*timeout_ms=*/15000));
  ABSL_ASSERT_OK(CallStartTransfer(
      *coordinator, relay_ctrl, kRelayUuid, /*plan_id=*/1,
      WeightTransferSessionType::kPushReceive,
      /*timeout_ms=*/15000));
  ABSL_ASSERT_OK(CallStartTransfer(
      *coordinator, relay_ctrl, kRelayUuid, /*plan_id=*/2,
      WeightTransferSessionType::kPushSend,
      /*timeout_ms=*/15000));
  ABSL_ASSERT_OK(CallStartTransfer(
      *coordinator, trainer_ctrl, kRelayUuid, /*plan_id=*/1,
      WeightTransferSessionType::kPushSend,
      /*timeout_ms=*/15000));

  absl::Status wait_relay;
  std::thread relay_waiter([&]() {
    std::unique_ptr<ControlPipeClient> wait_client =
        CreateControlPipeClient(config);
    wait_relay = CallWaitTransfer(*wait_client, relay_ctrl, kRelayUuid,
                                  /*timeout_ms=*/15000);
  });

  const std::vector<uint8_t> payload = MakeBytes(8, 0xA0);
  CopyIntoBuffer(*trainer_store, 0, 0, payload);
  ABSL_ASSERT_OK(trainer_store->MarkReady(0));

  ABSL_EXPECT_OK(CallWaitTransfer(*coordinator, trainer_ctrl, kRelayUuid,
                                  /*timeout_ms=*/15000));
  ABSL_EXPECT_OK(CallWaitTransfer(*coordinator, leaf_ctrl, kRelayUuid,
                                  /*timeout_ms=*/15000));
  relay_waiter.join();
  ABSL_EXPECT_OK(wait_relay);

  EXPECT_THAT(relay_store->GetBuffer(0, 0),
              IsOkAndHolds(ElementsAreArray(payload)));
  EXPECT_THAT(leaf_store->GetBuffer(0, 0),
              IsOkAndHolds(ElementsAreArray(payload)));

  trainer->Shutdown();
  relay->Shutdown();
  leaf->Shutdown();
}

INSTANTIATE_TEST_SUITE_P(
    Backends, WeightTransferEngineE2ETest,
    ::testing::Values(ControlPipeBackendType::kGrpc,
                      ControlPipeBackendType::kTcp),
    [](const ::testing::TestParamInfo<ControlPipeBackendType>& info) {
      return std::string(ControlPipeBackendTypeName(info.param));
    });

}  // namespace
}  // namespace tpu_raiden::weight_sync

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

#include "tpu_sync/weight_sync/transfer_plan_cache.h"

#include <atomic>
#include <cstdint>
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
#include "absl/time/time.h"
#include "tpu_sync/common/control_pipe/control_dispatcher.h"
#include "tpu_sync/common/control_pipe/control_pipe.h"
#include "tpu_sync/common/control_pipe/control_pipe_types.h"
#include "tpu_sync/proto/weight_transfer_service.pb.h"
#include "tpu_sync/weight_sync/weight_transfer_rpc_traits.h"
#include "tpu_sync/weight_sync/weight_transfer_spec.h"

namespace tpu_raiden::weight_sync {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::Gt;
using ::testing::HasSubstr;

std::shared_ptr<const CompiledTransferPlan> MakePlan(
    uint64_t plan_id, std::vector<uint64_t> bundle_ids) {
  auto plan = std::make_shared<CompiledTransferPlan>();
  plan->plan_id = plan_id;
  plan->bundle_specs.reserve(bundle_ids.size());
  for (uint64_t bundle_id : bundle_ids) {
    WeightTransferSpec spec;
    spec.bundle_id = bundle_id;
    plan->bundle_specs.push_back(std::move(spec));
  }
  return plan;
}

TEST(TransferPlanCacheTest, PutAndGetRetainsImmutablePlansWithoutEviction) {
  TransferPlanCache cache;

  std::shared_ptr<const CompiledTransferPlan> plan_1 = MakePlan(1, {0, 1});
  std::shared_ptr<const CompiledTransferPlan> plan_2 = MakePlan(2, {10, 20});

  ASSERT_THAT(cache.Put(/*plan_id=*/1, plan_1), IsOk());
  ASSERT_THAT(cache.Put(/*plan_id=*/2, plan_2), IsOk());

  EXPECT_THAT(cache.Get(/*plan_id=*/1), IsOkAndHolds(plan_1));
  EXPECT_THAT(cache.Get(/*plan_id=*/2), IsOkAndHolds(plan_2));
  EXPECT_THAT(cache.Get(/*plan_id=*/999),
              StatusIs(absl::StatusCode::kNotFound, HasSubstr("plan_id=999")));
}

TEST(TransferPlanCacheTest, PutValidatesPlanAndRejectsDuplicates) {
  TransferPlanCache cache;

  EXPECT_THAT(
      cache.Put(/*plan_id=*/1, nullptr),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("plan_id=1")));

  // Mismatched plan_id inside plan struct.
  EXPECT_THAT(
      cache.Put(/*plan_id=*/1, MakePlan(/*plan_id=*/2, {0})),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("mismatch")));

  // Duplicate bundle_id inside bundle_specs.
  EXPECT_THAT(cache.Put(/*plan_id=*/3, MakePlan(/*plan_id=*/3, {5, 5})),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("duplicate bundle_id=5")));

  EXPECT_THAT(cache.Get(/*plan_id=*/1), StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(cache.Get(/*plan_id=*/3), StatusIs(absl::StatusCode::kNotFound));

  std::shared_ptr<const CompiledTransferPlan> original = MakePlan(4, {0});
  std::shared_ptr<const CompiledTransferPlan> replacement = MakePlan(4, {1});
  ASSERT_THAT(cache.Put(/*plan_id=*/4, original), IsOk());
  EXPECT_THAT(
      cache.Put(/*plan_id=*/4, replacement),
      StatusIs(absl::StatusCode::kAlreadyExists, HasSubstr("plan_id=4")));
  // Original immutable plan must remain intact.
  EXPECT_THAT(cache.Get(/*plan_id=*/4), IsOkAndHolds(original));
}

TEST(TransferPlanCacheTest, GetOrComputeFetchesFromOrchestratorAndCaches) {
  absl::StatusOr<std::unique_ptr<ControlPipe>> pipe = CreateGrpcControlPipe();
  ASSERT_THAT(pipe, IsOk());

  std::atomic<int> rpc_calls{0};
  (*pipe)
      ->server()
      ->dispatcher()
      .RegisterHandler<::tpu_sync::proto::FetchTransferPlanRequest>(
          [&rpc_calls](const ControlContext& /*ctx*/,
                       const ::tpu_sync::proto::FetchTransferPlanRequest& req)
              -> absl::StatusOr<::tpu_sync::proto::FetchTransferPlanResponse> {
            rpc_calls.fetch_add(1, std::memory_order_relaxed);
            ::tpu_sync::proto::FetchTransferPlanResponse resp;
            resp.set_plan_id(req.plan_id());
            auto* b0 = resp.add_bundle_specs();
            b0->set_bundle_id(10);
            (*b0->mutable_request()->mutable_expected_layer_chunk_counts())[0] =
                2;
            auto* b1 = resp.add_bundle_specs();
            b1->set_bundle_id(20);
            (*b1->mutable_request()->mutable_expected_layer_chunk_counts())[1] =
                3;
            return resp;
          });
  absl::StatusOr<int> port = (*pipe)->server()->Start(0);
  ASSERT_THAT(port, IsOkAndHolds(Gt(0)));
  const std::string orchestrator_addr = absl::StrCat("127.0.0.1:", *port);

  TransferPlanCache cache(pipe->get(), orchestrator_addr);

  // Concurrent misses for the same plan_id converge on the same immutable
  // cached CompiledTransferPlan instance.
  constexpr int kNumThreads = 6;
  std::vector<absl::StatusOr<std::shared_ptr<const CompiledTransferPlan>>>
      results(kNumThreads);
  std::vector<std::thread> threads;
  threads.reserve(kNumThreads);
  for (int i = 0; i < kNumThreads; ++i) {
    threads.emplace_back([&, i]() {
      results[i] = cache.GetOrCompute(42, absl::ZeroDuration());
    });
  }
  for (std::thread& t : threads) {
    t.join();
  }

  const int calls_after_miss = rpc_calls.load(std::memory_order_relaxed);
  EXPECT_GE(calls_after_miss, 1);
  ASSERT_THAT(results[0], IsOk());
  const std::shared_ptr<const CompiledTransferPlan>& plan = *results[0];
  EXPECT_EQ(plan->plan_id, 42u);
  ASSERT_EQ(plan->bundle_specs.size(), 2u);
  EXPECT_EQ(plan->bundle_specs[0].bundle_id, 10u);
  EXPECT_EQ(plan->bundle_specs[0].request.expected_layer_chunk_counts().at(0),
            2);
  EXPECT_EQ(plan->bundle_specs[1].bundle_id, 20u);
  EXPECT_EQ(plan->bundle_specs[1].request.expected_layer_chunk_counts().at(1),
            3);
  for (int i = 1; i < kNumThreads; ++i) {
    EXPECT_THAT(results[i], IsOkAndHolds(plan));
  }

  // Subsequent lookup hits the local cache without sending another RPC.
  EXPECT_THAT(cache.GetOrCompute(42, absl::ZeroDuration()), IsOkAndHolds(plan));
  EXPECT_EQ(rpc_calls.load(std::memory_order_relaxed), calls_after_miss);

  (*pipe)->server()->Stop();
}

TEST(TransferPlanCacheTest,
     GetOrComputeFetchValidatesConfigAndResponseAndDoesNotCacheErrors) {
  // Default-constructed cache fails on miss but still serves pre-populated
  // plans.
  {
    TransferPlanCache default_cache;
    EXPECT_THAT(default_cache.GetOrCompute(1, absl::ZeroDuration()),
                StatusIs(absl::StatusCode::kFailedPrecondition,
                         HasSubstr("ControlPipe")));
    std::shared_ptr<const CompiledTransferPlan> plan = MakePlan(1, {0});
    ASSERT_THAT(default_cache.Put(1, plan), IsOk());
    EXPECT_THAT(default_cache.GetOrCompute(1, absl::ZeroDuration()),
                IsOkAndHolds(plan));
  }

  absl::StatusOr<std::unique_ptr<ControlPipe>> pipe = CreateGrpcControlPipe();
  ASSERT_THAT(pipe, IsOk());

  // Empty transfer_plan_holder fails on miss.
  {
    TransferPlanCache empty_addr_cache(pipe->get(),
                                       /*transfer_plan_holder=*/"");
    EXPECT_THAT(empty_addr_cache.GetOrCompute(1, absl::ZeroDuration()),
                StatusIs(absl::StatusCode::kFailedPrecondition,
                         HasSubstr("transfer_plan_holder")));
  }

  int attempt = 0;
  (*pipe)
      ->server()
      ->dispatcher()
      .RegisterHandler<::tpu_sync::proto::FetchTransferPlanRequest>(
          [&attempt](const ControlContext& /*ctx*/,
                     const ::tpu_sync::proto::FetchTransferPlanRequest& req)
              -> absl::StatusOr<::tpu_sync::proto::FetchTransferPlanResponse> {
            ++attempt;
            if (attempt == 1) {
              return absl::NotFoundError("plan not compiled yet");
            }
            ::tpu_sync::proto::FetchTransferPlanResponse resp;
            if (attempt == 2) {
              // Mismatched plan_id.
              resp.set_plan_id(req.plan_id() + 1);
              return resp;
            }
            if (attempt == 3) {
              // Duplicate bundle_id.
              resp.set_plan_id(req.plan_id());
              resp.add_bundle_specs()->set_bundle_id(7);
              resp.add_bundle_specs()->set_bundle_id(7);
              return resp;
            }
            resp.set_plan_id(req.plan_id());
            resp.add_bundle_specs()->set_bundle_id(7);
            return resp;
          });
  absl::StatusOr<int> port = (*pipe)->server()->Start(0);
  ASSERT_THAT(port, IsOkAndHolds(Gt(0)));
  const std::string orchestrator_addr = absl::StrCat("127.0.0.1:", *port);

  TransferPlanCache cache(pipe->get(), orchestrator_addr);
  EXPECT_THAT(cache.GetOrCompute(9, absl::ZeroDuration()),
              StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(cache.Get(9), StatusIs(absl::StatusCode::kNotFound));

  EXPECT_THAT(
      cache.GetOrCompute(9, absl::ZeroDuration()),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("mismatch")));
  EXPECT_THAT(cache.Get(9), StatusIs(absl::StatusCode::kNotFound));

  EXPECT_THAT(cache.GetOrCompute(9, absl::ZeroDuration()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("duplicate bundle_id=7")));
  EXPECT_THAT(cache.Get(9), StatusIs(absl::StatusCode::kNotFound));

  absl::StatusOr<std::shared_ptr<const CompiledTransferPlan>> fetched =
      cache.GetOrCompute(9, absl::ZeroDuration());
  ASSERT_THAT(fetched, IsOk());
  EXPECT_EQ((*fetched)->plan_id, 9u);
  ASSERT_EQ((*fetched)->bundle_specs.size(), 1u);
  EXPECT_EQ((*fetched)->bundle_specs[0].bundle_id, 7u);
  EXPECT_EQ(attempt, 4);
  EXPECT_THAT(cache.GetOrCompute(9, absl::ZeroDuration()),
              IsOkAndHolds(*fetched));
  EXPECT_EQ(attempt, 4);

  (*pipe)->server()->Stop();
}

}  // namespace
}  // namespace tpu_raiden::weight_sync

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
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "tpu_sync/weight_sync/weight_transfer_spec.h"

namespace tpu_raiden::weight_sync {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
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

TEST(TransferPlanCacheTest, GetOrComputeComputesOnceAndCachesPermanently) {
  TransferPlanCache cache;
  int compute_calls = 0;

  auto compute =
      [&]() -> absl::StatusOr<std::shared_ptr<const CompiledTransferPlan>> {
    ++compute_calls;
    return MakePlan(/*plan_id=*/42, {0, 1, 2});
  };

  absl::StatusOr<std::shared_ptr<const CompiledTransferPlan>> first =
      cache.GetOrCompute(/*plan_id=*/42, compute);
  ASSERT_THAT(first, IsOk());
  EXPECT_EQ(compute_calls, 1);

  absl::StatusOr<std::shared_ptr<const CompiledTransferPlan>> second =
      cache.GetOrCompute(/*plan_id=*/42, compute);
  ASSERT_THAT(second, IsOk());
  EXPECT_EQ(compute_calls, 1);
  EXPECT_EQ(first->get(), second->get());
}

TEST(TransferPlanCacheTest, GetOrComputeDoesNotCacheErrorsOrInvalidPlans) {
  TransferPlanCache cache;
  int attempts = 0;

  EXPECT_THAT(
      cache.GetOrCompute(
          /*plan_id=*/7,
          [&]() -> absl::StatusOr<std::shared_ptr<const CompiledTransferPlan>> {
            ++attempts;
            return absl::UnavailableError("transient planner error");
          }),
      StatusIs(absl::StatusCode::kUnavailable));
  EXPECT_THAT(cache.Get(/*plan_id=*/7), StatusIs(absl::StatusCode::kNotFound));

  EXPECT_THAT(
      cache.GetOrCompute(
          /*plan_id=*/7,
          [&]() -> absl::StatusOr<std::shared_ptr<const CompiledTransferPlan>> {
            ++attempts;
            return MakePlan(/*plan_id=*/8, {0});
          }),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(cache.Get(/*plan_id=*/7), StatusIs(absl::StatusCode::kNotFound));

  std::shared_ptr<const CompiledTransferPlan> valid = MakePlan(7, {0});
  EXPECT_THAT(
      cache.GetOrCompute(
          /*plan_id=*/7,
          [&]() -> absl::StatusOr<std::shared_ptr<const CompiledTransferPlan>> {
            ++attempts;
            return valid;
          }),
      IsOkAndHolds(valid));
  EXPECT_EQ(attempts, 3);
  EXPECT_THAT(cache.Get(/*plan_id=*/7), IsOkAndHolds(valid));
}

TEST(TransferPlanCacheTest, ConcurrentGetOrComputeComputesOnce) {
  TransferPlanCache cache;
  std::atomic<int> compute_calls{0};
  std::shared_ptr<const CompiledTransferPlan> expected_plan =
      MakePlan(10, {0, 1});

  constexpr int kNumThreads = 8;
  std::vector<absl::StatusOr<std::shared_ptr<const CompiledTransferPlan>>>
      results(kNumThreads);
  std::vector<std::thread> threads;
  threads.reserve(kNumThreads);

  for (int i = 0; i < kNumThreads; ++i) {
    threads.emplace_back([&, i]() {
      results[i] = cache.GetOrCompute(
          /*plan_id=*/10,
          [&]() -> absl::StatusOr<std::shared_ptr<const CompiledTransferPlan>> {
            compute_calls.fetch_add(1, std::memory_order_relaxed);
            return expected_plan;
          });
    });
  }

  for (std::thread& t : threads) {
    t.join();
  }

  EXPECT_EQ(compute_calls.load(std::memory_order_relaxed), 1);
  for (int i = 0; i < kNumThreads; ++i) {
    EXPECT_THAT(results[i], IsOkAndHolds(expected_plan));
  }
}

}  // namespace
}  // namespace tpu_raiden::weight_sync

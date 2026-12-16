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

#include "tpu_sync/weight_sync/parallel_dispatcher.h"

#include <atomic>
#include <cstddef>
#include <thread>  // NOLINT(build/c++11)
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/time.h"
#include "xla/tsl/concurrency/future.h"

namespace tpu_raiden::weight_sync {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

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

TEST(ParallelDispatcherTest, RejectsNullOp) {
  ParallelDispatcher dispatcher(/*max_threads=*/2);
  EXPECT_EQ(dispatcher.max_threads(), 2);

  tsl::Future<void> future = dispatcher.Enqueue(nullptr);
  EXPECT_THAT(future.Await(), StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ParallelDispatcherTest, ExecutesOpsInParallelAndReturnsStatus) {
  ParallelDispatcher dispatcher(/*max_threads=*/4);
  TimedBarrier barrier(4);

  std::vector<tsl::Future<void>> futures;
  futures.reserve(4);
  for (size_t i = 0; i < 4; ++i) {
    futures.push_back(dispatcher.Enqueue([&, i]() -> absl::Status {
      if (!barrier.ArriveAndWait(absl::Seconds(5))) {
        return absl::DeadlineExceededError("ops did not run concurrently");
      }
      if (i == 2) {
        return absl::UnavailableError(absl::StrCat("op-", i));
      }
      return absl::OkStatus();
    }));
  }

  EXPECT_THAT(futures[0].Await(), IsOk());
  EXPECT_THAT(futures[1].Await(), IsOk());
  EXPECT_THAT(futures[2].Await(),
              StatusIs(absl::StatusCode::kUnavailable, HasSubstr("op-2")));
  EXPECT_THAT(futures[3].Await(), IsOk());
}

TEST(ParallelDispatcherTest, DrainsQueueWhenOpsExceedMaxThreads) {
  ParallelDispatcher dispatcher(/*max_threads=*/3);
  constexpr size_t kOpCount = 25;
  std::vector<std::atomic<int>> visited(kOpCount);
  for (std::atomic<int>& v : visited) {
    v.store(0);
  }

  std::vector<tsl::Future<void>> futures;
  futures.reserve(kOpCount);
  for (size_t i = 0; i < kOpCount; ++i) {
    futures.push_back(dispatcher.Enqueue([&, i]() {
      visited[i].fetch_add(1, std::memory_order_relaxed);
      return absl::OkStatus();
    }));
  }

  for (size_t i = 0; i < kOpCount; ++i) {
    EXPECT_THAT(futures[i].Await(), IsOk());
    EXPECT_EQ(visited[i].load(), 1) << "index=" << i;
  }
}

TEST(ParallelDispatcherTest, SupportsConcurrentEnqueueAndPoolReuse) {
  ParallelDispatcher dispatcher(/*max_threads=*/6);
  std::atomic<int> total_executed{0};

  std::vector<std::thread> callers;
  callers.reserve(4);
  for (int c = 0; c < 4; ++c) {
    callers.emplace_back([&]() {
      for (int round = 0; round < 5; ++round) {
        std::vector<tsl::Future<void>> futures;
        futures.reserve(6);
        for (int i = 0; i < 6; ++i) {
          futures.push_back(dispatcher.Enqueue([&]() {
            total_executed.fetch_add(1, std::memory_order_relaxed);
            return absl::OkStatus();
          }));
        }
        for (tsl::Future<void>& future : futures) {
          EXPECT_THAT(future.Await(), IsOk());
        }
      }
    });
  }
  for (std::thread& t : callers) {
    t.join();
  }
  EXPECT_EQ(total_executed.load(), 4 * 5 * 6);
}

TEST(ParallelDispatcherTest, ShutdownIsIdempotentAndRejectsSubsequentEnqueue) {
  ParallelDispatcher dispatcher(/*max_threads=*/0);
  EXPECT_EQ(dispatcher.max_threads(), 1);

  dispatcher.Shutdown();
  dispatcher.Shutdown();

  EXPECT_THAT(dispatcher.Enqueue([]() { return absl::OkStatus(); }).Await(),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

}  // namespace
}  // namespace tpu_raiden::weight_sync

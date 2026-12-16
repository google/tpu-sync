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

#include <algorithm>
#include <cstddef>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/functional/any_invocable.h"
#include "absl/status/status.h"
#include "absl/synchronization/mutex.h"
#include "xla/tsl/concurrency/future.h"

namespace tpu_raiden::weight_sync {

ParallelDispatcher::ParallelDispatcher(size_t max_threads)
    : max_threads_(std::max<size_t>(1, max_threads)) {}

ParallelDispatcher::~ParallelDispatcher() { Shutdown(); }

tsl::Future<void> ParallelDispatcher::Enqueue(
    absl::AnyInvocable<absl::Status() &&> op) {
  if (!op) {
    return tsl::Future<void>(
        absl::InvalidArgumentError("ParallelDispatcher op must not be null"));
  }
  absl::MutexLock lock(mu_);
  if (stopped_) {
    return tsl::Future<void>(
        absl::FailedPreconditionError("ParallelDispatcher has been shut down"));
  }
  auto [promise, future] = tsl::MakePromise<>();
  queue_.push_back(WorkItem{
      .op = std::move(op),
      .promise = std::move(promise),
  });
  if (idle_threads_ < queue_.size() && threads_.size() < max_threads_) {
    threads_.emplace_back([this]() { WorkerLoop(); });
  }
  return future;
}

void ParallelDispatcher::Shutdown() {
  std::vector<std::thread> threads_to_join;
  {
    absl::MutexLock lock(mu_);
    stopped_ = true;
    threads_to_join = std::move(threads_);
    threads_.clear();
  }
  for (std::thread& thread : threads_to_join) {
    if (thread.joinable()) {
      thread.join();
    }
  }
}

void ParallelDispatcher::WorkerLoop() {
  while (true) {
    WorkItem item;
    {
      absl::MutexLock lock(mu_);
      ++idle_threads_;
      auto has_work_or_stopped = [this]() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
        return stopped_ || !queue_.empty();
      };
      mu_.Await(absl::Condition(&has_work_or_stopped));
      --idle_threads_;
      if (queue_.empty()) {
        return;
      }
      item = std::move(queue_.front());
      queue_.pop_front();
    }
    item.promise.Set(std::move(item.op)());
  }
}

}  // namespace tpu_raiden::weight_sync

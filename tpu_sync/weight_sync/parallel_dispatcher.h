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

#ifndef THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_PARALLEL_DISPATCHER_H_
#define THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_PARALLEL_DISPATCHER_H_

#include <cstddef>
#include <deque>
#include <thread>  // NOLINT(build/c++11)
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/functional/any_invocable.h"
#include "absl/status/status.h"
#include "absl/synchronization/mutex.h"
#include "xla/tsl/concurrency/future.h"

namespace tpu_raiden::weight_sync {

// Bounded thread pool that executes enqueued operations in parallel and returns
// a tsl::Future<void> carrying each operation's absl::Status.
//
// Worker threads are spawned lazily up to |max_threads| and reused across
// Enqueue() calls until Shutdown() or destruction. Thread-safe for concurrent
// Enqueue() calls; enqueued operations must not block waiting on other
// operations enqueued to the same ParallelDispatcher if the pool may saturate.
class ParallelDispatcher {
 public:
  // Creates a dispatcher that spawns at most |max_threads| worker threads
  // (clamped to at least 1).
  explicit ParallelDispatcher(size_t max_threads);

  // Drains queued operations and joins all worker threads.
  ~ParallelDispatcher();

  ParallelDispatcher(const ParallelDispatcher&) = delete;
  ParallelDispatcher& operator=(const ParallelDispatcher&) = delete;

  // Enqueues |op| onto the thread pool and returns a future that resolves with
  // the status returned by |op|.
  //
  // Returns an immediately-ready InvalidArgumentError future if |op| is null,
  // or FailedPreconditionError if Shutdown() has already been called.
  tsl::Future<void> Enqueue(absl::AnyInvocable<absl::Status() &&> op);

  // Idempotently stops accepting new operations, drains already-enqueued
  // operations, and joins all spawned worker threads.
  void Shutdown();

  size_t max_threads() const { return max_threads_; }

 private:
  struct WorkItem {
    absl::AnyInvocable<absl::Status() &&> op;
    tsl::Promise<> promise;
  };

  void WorkerLoop();

  const size_t max_threads_;

  absl::Mutex mu_;
  bool stopped_ ABSL_GUARDED_BY(mu_) = false;
  size_t idle_threads_ ABSL_GUARDED_BY(mu_) = 0;
  std::deque<WorkItem> queue_ ABSL_GUARDED_BY(mu_);
  std::vector<std::thread> threads_ ABSL_GUARDED_BY(mu_);
};

}  // namespace tpu_raiden::weight_sync

#endif  // THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_PARALLEL_DISPATCHER_H_

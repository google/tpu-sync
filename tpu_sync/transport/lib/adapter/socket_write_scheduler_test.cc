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

#include "tpu_sync/transport/lib/adapter/socket_write_scheduler.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <string>

namespace tpu_raiden::transport::lib {
namespace {

std::unique_ptr<SocketWriteScheduler::WriteTask> Task(const std::string& peer,
                                                      uint64_t id) {
  auto task = std::make_unique<SocketWriteScheduler::WriteTask>();
  task->peer = peer;
  task->uuid = id;
  return task;
}

TEST(SocketWriteSchedulerTest, RotatesRunnablePeersAndPreservesFifo) {
  SocketWriteScheduler scheduler(3);
  scheduler.Enqueue(Task("a", 1));
  scheduler.Enqueue(Task("a", 3));
  scheduler.Enqueue(Task("b", 2));
  scheduler.Enqueue(Task("b", 4));
  for (int id = 1; id <= 4; ++id) {
    auto task = scheduler.SelectNextTask();
    ASSERT_NE(task, nullptr);
    EXPECT_EQ(task->uuid, id);
    scheduler.Complete(task->peer);
  }
  EXPECT_EQ(scheduler.SelectNextTask(), nullptr);
  EXPECT_EQ(scheduler.NumPeersForTesting(), 0);
}

TEST(SocketWriteSchedulerTest, CompletionReactivatesSaturatedPeerOnlyOnce) {
  SocketWriteScheduler scheduler(2);
  scheduler.Enqueue(Task("a", 1));
  scheduler.Enqueue(Task("a", 2));
  auto first = scheduler.SelectNextTask();
  auto second = scheduler.SelectNextTask();
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  scheduler.Enqueue(Task("a", 4));
  scheduler.Enqueue(Task("a", 5));
  EXPECT_EQ(scheduler.SelectNextTask(), nullptr);
  scheduler.Enqueue(Task("b", 3));
  scheduler.Complete(second->peer);
  scheduler.Complete(first->peer);
  for (int id = 3; id <= 5; ++id) {
    auto task = scheduler.SelectNextTask();
    ASSERT_NE(task, nullptr);
    EXPECT_EQ(task->uuid, id);
    scheduler.Complete(task->peer);
  }
  EXPECT_EQ(scheduler.SelectNextTask(), nullptr);
  EXPECT_EQ(scheduler.NumPeersForTesting(), 0);
}

TEST(SocketWriteSchedulerTest, RequeuesBacklogBehindOtherReadyPeers) {
  SocketWriteScheduler scheduler(1);
  scheduler.Enqueue(Task("a", 1));
  scheduler.Enqueue(Task("a", 3));
  auto first = scheduler.SelectNextTask();
  ASSERT_NE(first, nullptr);
  EXPECT_EQ(first->uuid, 1);
  EXPECT_EQ(scheduler.SelectNextTask(), nullptr);
  scheduler.Enqueue(Task("b", 2));
  scheduler.Complete(first->peer);
  auto second = scheduler.SelectNextTask();
  ASSERT_NE(second, nullptr);
  EXPECT_EQ(second->uuid, 2);
  scheduler.Complete(second->peer);
  auto last = scheduler.SelectNextTask();
  ASSERT_NE(last, nullptr);
  EXPECT_EQ(last->uuid, 3);
  scheduler.Complete(last->peer);
  EXPECT_EQ(scheduler.NumPeersForTesting(), 0);
}

TEST(SocketWriteSchedulerTest, KeepsInFlightPeerButForgetsDrainedPeers) {
  SocketWriteScheduler scheduler(2);
  scheduler.Enqueue(Task("persistent", 0));
  auto running = scheduler.SelectNextTask();
  ASSERT_NE(running, nullptr);
  for (int i = 1; i <= 10000; ++i) {
    scheduler.Enqueue(Task(std::to_string(i), i));
    auto task = scheduler.SelectNextTask();
    ASSERT_NE(task, nullptr);
    EXPECT_EQ(task->uuid, i);
    scheduler.Complete(task->peer);
    ASSERT_EQ(scheduler.NumPeersForTesting(), 1);
  }
  scheduler.Enqueue(Task("persistent", 10001));
  auto next = scheduler.SelectNextTask();
  ASSERT_NE(next, nullptr);
  scheduler.Complete(next->peer);
  EXPECT_EQ(scheduler.NumPeersForTesting(), 1);
  scheduler.Complete(running->peer);
  EXPECT_EQ(scheduler.NumPeersForTesting(), 0);
  EXPECT_EQ(scheduler.SelectNextTask(), nullptr);
}

}  // namespace
}  // namespace tpu_raiden::transport::lib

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

#include "tpu_sync/weight_sync/host_staging_store.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/absl_check.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xla/tsl/concurrency/future.h"

namespace tpu_raiden::weight_sync {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;

template <typename T>
T MustOk(absl::StatusOr<T> value) {
  ABSL_QCHECK_OK(value.status());
  return *std::move(value);
}

TEST(HostStagingStoreTest, CreateAllocatedInitializesZeroedAlignedBuffers) {
  auto store = MustOk(HostStagingStore::CreateAllocated({128, 256}, 2));
  EXPECT_EQ(store->num_buffers(), 2);
  EXPECT_EQ(store->num_shards(), 2);

  absl::Span<uint8_t> b0s0 = MustOk(store->GetMutableBuffer(0, 0));
  EXPECT_EQ(b0s0.size(), 128);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(b0s0.data()) % 64, 0u);
  EXPECT_EQ(b0s0[0], 0u);
  b0s0[0] = 0xAB;

  absl::Span<const uint8_t> ro_b0s0 = MustOk(store->GetBuffer(0, 0));
  EXPECT_EQ(ro_b0s0.size(), 128);
  EXPECT_EQ(ro_b0s0[0], 0xAB);
  EXPECT_EQ(MustOk(store->GetBuffer(1, 1)).size(), 256);

  EXPECT_THAT(store->GetMutableBuffer(2, 0),
              StatusIs(absl::StatusCode::kOutOfRange));
  EXPECT_THAT(store->GetBuffer(0, 2), StatusIs(absl::StatusCode::kOutOfRange));
}

TEST(HostStagingStoreTest, CreateFromBuffersValidatesAndOwnsMemory) {
  EXPECT_THAT(HostStagingStore::CreateAllocated({}, 1),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(HostStagingStore::CreateAllocated({64}, 0),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(HostStagingStore::CreateFromBuffers({}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(HostStagingStore::CreateFromBuffers({{}}),
              StatusIs(absl::StatusCode::kInvalidArgument));

  auto backing = std::make_shared<std::vector<uint8_t>>(100, 0x5A);
  std::weak_ptr<std::vector<uint8_t>> weak = backing;
  std::vector<std::vector<HostStagingStore::BufferSlot>> slots = {{
      {.data = absl::MakeSpan(*backing).first(80), .owner = backing},
      {.data = absl::MakeSpan(*backing), .owner = backing},
      {.data = {}, .owner = nullptr},
  }};
  backing.reset();

  auto store = MustOk(HostStagingStore::CreateFromBuffers(std::move(slots)));
  EXPECT_FALSE(weak.expired());
  EXPECT_EQ(MustOk(store->GetBuffer(0, 0)).size(), 80);
  EXPECT_EQ(MustOk(store->GetBuffer(0, 0))[0], 0x5A);
  EXPECT_EQ(MustOk(store->GetBuffer(0, 1)).size(), 100);
  EXPECT_EQ(MustOk(store->GetBuffer(0, 2)).size(), 0);
  store.reset();
  EXPECT_TRUE(weak.expired());

  std::vector<uint8_t> raw(32, 0);
  EXPECT_THAT(
      HostStagingStore::CreateFromBuffers({
          {{.data = absl::MakeSpan(raw)}},
          {{.data = absl::MakeSpan(raw)}, {.data = absl::MakeSpan(raw)}},
      }),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      HostStagingStore::CreateFromBuffers(
          {{{.data = absl::Span<uint8_t>(nullptr, 16)}}}),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(HostStagingStoreTest, ReadinessAndResetLifecycle) {
  auto store = MustOk(HostStagingStore::CreateAllocated({64, 64}, 1));
  EXPECT_EQ(store->uuid(), std::nullopt);

  tsl::Future<> f0 = store->GetDataReadyFuture(0);
  tsl::Future<> f1 = store->GetDataReadyFuture(1);
  EXPECT_FALSE(f0.IsReady());
  EXPECT_FALSE(f1.IsReady());
  EXPECT_THAT(store->GetDataReadyFuture(2).Await(),
              StatusIs(absl::StatusCode::kOutOfRange));
  EXPECT_THAT(store->MarkReady(2), StatusIs(absl::StatusCode::kOutOfRange));

  bool callback_ran = false;
  f0.OnReady([&](const absl::Status& status) {
    EXPECT_THAT(status, IsOk());
    // Re-entering `store` inside `OnReady` must not deadlock.
    EXPECT_EQ(store->uuid(), std::nullopt);
    callback_ran = true;
  });

  EXPECT_THAT(store->MarkReady(0), IsOk());
  EXPECT_TRUE(callback_ran);
  EXPECT_TRUE(f0.IsReady());
  EXPECT_FALSE(f1.IsReady());
  EXPECT_THAT(store->MarkReady(0), IsOk());

  EXPECT_THAT(store->MarkReady(), IsOk());
  EXPECT_THAT(f1.Await(), IsOk());
  EXPECT_THAT(store->MarkReady(), IsOk());

  store->Reset(/*uuid=*/42);
  EXPECT_EQ(store->uuid(), 42u);
  tsl::Future<> gen2_f0 = store->GetDataReadyFuture(0);
  tsl::Future<> gen2_f1 = store->GetDataReadyFuture(1);
  EXPECT_FALSE(gen2_f0.IsReady());
  EXPECT_FALSE(gen2_f1.IsReady());
  EXPECT_THAT(store->MarkReady(0), IsOk());
  EXPECT_TRUE(gen2_f0.IsReady());

  store->Reset();
  EXPECT_EQ(store->uuid(), std::nullopt);
  EXPECT_THAT(gen2_f1.Await(), StatusIs(absl::StatusCode::kCancelled));

  tsl::Future<> orphaned = store->GetDataReadyFuture(0);
  store.reset();
  EXPECT_THAT(orphaned.Await(), StatusIs(absl::StatusCode::kCancelled));
}

TEST(HostStagingStoreTest, ConcurrentReadinessSignaling) {
  auto store = MustOk(HostStagingStore::CreateAllocated({16, 16}, 1));
  store->Reset(/*uuid=*/7);

  uint8_t seen_b0 = 0;
  uint8_t seen_b1 = 0;
  std::thread reader([&]() {
    ABSL_QCHECK_OK(store->GetDataReadyFuture(0).Await());
    seen_b0 = MustOk(store->GetBuffer(0, 0))[0];
    ABSL_QCHECK_OK(store->GetDataReadyFuture(1).Await());
    seen_b1 = MustOk(store->GetBuffer(1, 0))[0];
  });

  MustOk(store->GetMutableBuffer(0, 0))[0] = 0x11;
  EXPECT_THAT(store->MarkReady(0), IsOk());
  MustOk(store->GetMutableBuffer(1, 0))[0] = 0x22;
  EXPECT_THAT(store->MarkReady(), IsOk());

  reader.join();
  EXPECT_EQ(seen_b0, 0x11);
  EXPECT_EQ(seen_b1, 0x22);
}

TEST(HostStagingStoreTest, FailPendingResolvesUnsettledFuturesAndRejectsOk) {
  auto store = MustOk(HostStagingStore::CreateAllocated({16, 16}, 1));
  EXPECT_THAT(store->FailPending(absl::OkStatus()),
              StatusIs(absl::StatusCode::kInvalidArgument));

  tsl::Future<> f0 = store->GetDataReadyFuture(0);
  tsl::Future<> f1 = store->GetDataReadyFuture(1);
  EXPECT_FALSE(f0.IsReady());
  EXPECT_FALSE(f1.IsReady());

  ABSL_ASSERT_OK(store->MarkReady(0));
  EXPECT_TRUE(f0.IsReady());
  EXPECT_FALSE(f1.IsReady());

  absl::Status waiter_status;
  std::thread waiter([&]() { waiter_status = f1.Await(); });

  ABSL_ASSERT_OK(store->FailPending(absl::CancelledError("engine shut down")));
  waiter.join();

  EXPECT_THAT(waiter_status, StatusIs(absl::StatusCode::kCancelled));
  // Already-ready buffers stay OK; subsequent lookups of failed buffers stay
  // settled with the failure instead of creating new pending futures.
  ABSL_EXPECT_OK(store->GetDataReadyFuture(0).Await());
  tsl::Future<> after_fail = store->GetDataReadyFuture(1);
  EXPECT_TRUE(after_fail.IsReady());
  EXPECT_THAT(after_fail.Await(), StatusIs(absl::StatusCode::kCancelled));

  // A subsequent Reset restores fresh pending readiness for a new epoch.
  store->Reset(/*uuid=*/99);
  tsl::Future<> next_f1 = store->GetDataReadyFuture(1);
  EXPECT_FALSE(next_f1.IsReady());
  ABSL_ASSERT_OK(store->MarkReady(1));
  ABSL_EXPECT_OK(next_f1.Await());
}

TEST(HostStagingStoreTest, DefaultDeviceHooksReturnFailedPrecondition) {
  auto store = MustOk(HostStagingStore::CreateAllocated({16}, 1));
  EXPECT_THAT(store->StageWeights(/*uuid=*/1),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(store->InstallWeights(/*uuid=*/1),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  store->ReleaseDeviceBindings();
}

}  // namespace
}  // namespace tpu_raiden::weight_sync

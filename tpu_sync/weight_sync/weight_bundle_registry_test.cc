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

#include "tpu_sync/weight_sync/weight_bundle_registry.h"

#include <cstdint>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/optional.h"

namespace tpu_raiden::weight_sync {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::Gt;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::Optional;
using ::testing::UnorderedElementsAre;

TEST(WeightBundleRegistryTest, PublishAndGetPeersDeduplicatesAndShuffles) {
  WeightBundleRegistry registry;
  EXPECT_EQ(registry.uuid(), absl::nullopt);

  EXPECT_THAT(registry.PublishBundles(/*uuid=*/10, {0, 1}, "trainer-0:8000"),
              IsOk());
  EXPECT_THAT(registry.PublishBundles(/*uuid=*/10, {0}, "sampler-1:8000"),
              IsOk());
  // Duplicate publish (including repeated bundle_ids) must be idempotent.
  EXPECT_THAT(registry.PublishBundles(/*uuid=*/10, {0, 0}, "trainer-0:8000"),
              IsOk());
  EXPECT_THAT(registry.PublishBundles(/*uuid=*/10, {0}, "sampler-2:8000"),
              IsOk());
  EXPECT_THAT(registry.PublishBundles(/*uuid=*/10, {1}, "trainer-1:8000"),
              IsOk());

  EXPECT_THAT(registry.uuid(), Optional(uint64_t{10}));
  EXPECT_THAT(registry.GetAvailablePeers(/*uuid=*/10, /*bundle_id=*/0),
              IsOkAndHolds(UnorderedElementsAre(
                  "trainer-0:8000", "sampler-1:8000", "sampler-2:8000")));
  EXPECT_THAT(
      registry.GetAvailablePeers(/*uuid=*/10, /*bundle_id=*/1),
      IsOkAndHolds(UnorderedElementsAre("trainer-0:8000", "trainer-1:8000")));

  // Repeated queries shuffle the returned peer order to spread load.
  absl::flat_hash_set<std::string> first_peers;
  for (int i = 0; i < 64; ++i) {
    absl::StatusOr<std::vector<std::string>> peers =
        registry.GetAvailablePeers(/*uuid=*/10, /*bundle_id=*/0);
    ASSERT_THAT(peers, IsOk());
    ASSERT_FALSE(peers->empty());
    first_peers.insert((*peers)[0]);
  }
  EXPECT_THAT(first_peers.size(), Gt(1));
}

TEST(WeightBundleRegistryTest, ValidatesArgumentsAndMissingEntries) {
  WeightBundleRegistry registry;

  EXPECT_THAT(
      registry.PublishBundles(/*uuid=*/7, {2}, ""),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("uuid=7")));
  EXPECT_THAT(
      registry.PublishBundles(/*uuid=*/7, {}, "trainer-0:9000"),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("uuid=7")));
  EXPECT_EQ(registry.uuid(), absl::nullopt);

  EXPECT_THAT(registry.GetAvailablePeers(/*uuid=*/7, /*bundle_id=*/2),
              StatusIs(absl::StatusCode::kNotFound, HasSubstr("uuid=7")));

  ASSERT_THAT(registry.PublishBundles(/*uuid=*/7, {2}, "trainer-0:9000"),
              IsOk());
  EXPECT_THAT(registry.GetAvailablePeers(/*uuid=*/7, /*bundle_id=*/3),
              StatusIs(absl::StatusCode::kNotFound, HasSubstr("bundle_id=3")));
  EXPECT_THAT(registry.GetAvailablePeers(/*uuid=*/8, /*bundle_id=*/2),
              StatusIs(absl::StatusCode::kNotFound, HasSubstr("uuid=8")));
}

TEST(WeightBundleRegistryTest, EnforcesSingleActiveUuidUntilCleared) {
  WeightBundleRegistry registry;

  ASSERT_THAT(registry.PublishBundles(/*uuid=*/100, {0, 1}, "peer-a:1000"),
              IsOk());
  EXPECT_THAT(registry.uuid(), Optional(uint64_t{100}));

  // Publishing for a different uuid while 100 is active must fail without
  // mutating the active transfer.
  EXPECT_THAT(registry.PublishBundles(/*uuid=*/200, {0}, "peer-b:1000"),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("active uuid=100")));
  EXPECT_THAT(registry.uuid(), Optional(uint64_t{100}));
  EXPECT_THAT(registry.GetAvailablePeers(/*uuid=*/100, /*bundle_id=*/0),
              IsOkAndHolds(ElementsAre("peer-a:1000")));
  EXPECT_THAT(registry.GetAvailablePeers(/*uuid=*/200, /*bundle_id=*/0),
              StatusIs(absl::StatusCode::kNotFound));

  // Clear resets the active transfer so a new uuid can be published.
  registry.Clear();
  EXPECT_EQ(registry.uuid(), absl::nullopt);
  EXPECT_THAT(registry.GetAvailablePeers(/*uuid=*/100, /*bundle_id=*/0),
              StatusIs(absl::StatusCode::kNotFound));

  ASSERT_THAT(registry.PublishBundles(/*uuid=*/200, {0}, "peer-b:1000"),
              IsOk());
  EXPECT_THAT(registry.uuid(), Optional(uint64_t{200}));
  EXPECT_THAT(registry.GetAvailablePeers(/*uuid=*/200, /*bundle_id=*/0),
              IsOkAndHolds(ElementsAre("peer-b:1000")));
}

TEST(WeightBundleRegistryTest, ConcurrentPublishAndQueryIsThreadSafe) {
  WeightBundleRegistry registry;

  constexpr uint64_t kUuid = 42;
  constexpr int kNumWriters = 4;
  constexpr int kNumReaders = 4;
  constexpr int kIterations = 200;

  std::vector<std::thread> threads;
  threads.reserve(kNumWriters + kNumReaders);

  for (int w = 0; w < kNumWriters; ++w) {
    threads.emplace_back([&, w]() {
      for (int i = 0; i < kIterations; ++i) {
        const uint64_t bundle_a = static_cast<uint64_t>(i % 4);
        const uint64_t bundle_b = static_cast<uint64_t>((i + 1) % 4);
        EXPECT_THAT(
            registry.PublishBundles(kUuid, {bundle_a, bundle_b},
                                    absl::StrCat("peer-", w, ":", i % 5)),
            IsOk());
      }
    });
  }

  for (int r = 0; r < kNumReaders; ++r) {
    threads.emplace_back([&]() {
      for (int i = 0; i < kIterations; ++i) {
        const uint64_t bundle_id = static_cast<uint64_t>(i % 4);
        absl::StatusOr<std::vector<std::string>> peers =
            registry.GetAvailablePeers(kUuid, bundle_id);
        if (peers.ok()) {
          EXPECT_THAT(*peers, Not(IsEmpty()));
          for (const std::string& peer : *peers) {
            EXPECT_THAT(peer, Not(IsEmpty()));
          }
        } else {
          EXPECT_THAT(peers, StatusIs(absl::StatusCode::kNotFound));
        }
      }
    });
  }

  for (std::thread& t : threads) {
    t.join();
  }

  EXPECT_THAT(registry.uuid(), Optional(kUuid));
}

}  // namespace
}  // namespace tpu_raiden::weight_sync

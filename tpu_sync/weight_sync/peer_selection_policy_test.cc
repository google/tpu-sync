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

#include "tpu_sync/weight_sync/peer_selection_policy.h"

#include <memory>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_set.h"

namespace tpu_raiden::weight_sync {
namespace {

using ::testing::ElementsAre;
using ::testing::Gt;
using ::testing::IsEmpty;
using ::testing::UnorderedElementsAre;

TEST(PeerSelectionPolicyTest, RandomPolicyReturnsAllPeersShuffled) {
  std::shared_ptr<PeerSelectionPolicy> policy =
      CreateRandomPeerSelectionPolicy();

  EXPECT_THAT(policy->SelectPeers(/*uuid=*/1, /*bundle_id=*/0, {}), IsEmpty());
  EXPECT_THAT(
      policy->SelectPeers(/*uuid=*/1, /*bundle_id=*/0, {"trainer-0:8000"}),
      ElementsAre("trainer-0:8000"));

  const std::vector<std::string> peers = {"p0:8000", "p1:8000", "p2:8000",
                                          "p3:8000"};
  absl::flat_hash_set<std::string> seen_primaries;
  for (int i = 0; i < 64; ++i) {
    std::vector<std::string> selected =
        policy->SelectPeers(/*uuid=*/1, /*bundle_id=*/0, peers);
    EXPECT_THAT(selected,
                UnorderedElementsAre("p0:8000", "p1:8000", "p2:8000",
                                     "p3:8000"));
    seen_primaries.insert(selected[0]);
  }
  EXPECT_THAT(seen_primaries.size(), Gt(1u));
}

}  // namespace
}  // namespace tpu_raiden::weight_sync

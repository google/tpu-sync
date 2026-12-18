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

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "absl/random/random.h"
#include "absl/types/span.h"

namespace tpu_raiden::weight_sync {
namespace {

class RandomPeerSelectionPolicy final : public PeerSelectionPolicy {
 public:
  std::vector<std::string> SelectPeers(
      uint64_t /*uuid*/, uint64_t /*bundle_id*/,
      absl::Span<const std::string> available_peers) override {
    std::vector<std::string> peers(available_peers.begin(),
                                   available_peers.end());
    if (peers.size() > 1) {
      absl::BitGen bitgen;
      std::shuffle(peers.begin(), peers.end(), bitgen);
    }
    return peers;
  }
};

}  // namespace

std::shared_ptr<PeerSelectionPolicy> CreateRandomPeerSelectionPolicy() {
  return std::make_shared<RandomPeerSelectionPolicy>();
}

}  // namespace tpu_raiden::weight_sync

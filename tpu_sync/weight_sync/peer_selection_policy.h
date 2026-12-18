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

#ifndef THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_PEER_SELECTION_POLICY_H_
#define THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_PEER_SELECTION_POLICY_H_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "absl/types/span.h"

namespace tpu_raiden::weight_sync {

// Pluggable policy controlling how WeightBundleRegistry orders and selects
// available peers for GetAvailablePeers queries.
//
// In pull mode, |available_peers| grows over time as samplers finish receiving
// bundles and promote themselves via PublishBundles. Implementations must be
// thread-safe.
class PeerSelectionPolicy {
 public:
  virtual ~PeerSelectionPolicy() = default;

  // Selects and orders candidate peers from |available_peers| (non-empty) for
  // (|uuid|, |bundle_id|), with the primary peer at index 0. Must return a
  // non-empty subset or permutation of |available_peers|.
  virtual std::vector<std::string> SelectPeers(
      uint64_t uuid, uint64_t bundle_id,
      absl::Span<const std::string> available_peers) = 0;

  // Optional hook invoked when WeightBundleRegistry::Clear() resets transfer
  // state so stateful policies can clear per-transfer counters.
  virtual void Reset() {}
};

// Creates a policy that returns all available peers in uniformly random
// shuffled order (the default policy for WeightBundleRegistry).
std::shared_ptr<PeerSelectionPolicy> CreateRandomPeerSelectionPolicy();

}  // namespace tpu_raiden::weight_sync

#endif  // THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_PEER_SELECTION_POLICY_H_

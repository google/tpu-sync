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

#ifndef THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_WEIGHT_BUNDLE_REGISTRY_H_
#define THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_WEIGHT_BUNDLE_REGISTRY_H_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/optional.h"
#include "absl/types/span.h"
#include "tpu_sync/weight_sync/peer_selection_policy.h"

namespace tpu_raiden::weight_sync {

// Thread-safe in-memory registry mapping `bundle_id` to deduplicated ready
// peers for the single active transfer (`uuid_`).
class WeightBundleRegistry {
 public:
  WeightBundleRegistry();
  ~WeightBundleRegistry() = default;

  WeightBundleRegistry(const WeightBundleRegistry&) = delete;
  WeightBundleRegistry& operator=(const WeightBundleRegistry&) = delete;

  // Marks |peer_endpoint| ready for |bundle_ids| in transfer |uuid|
  // (idempotent). Fails on empty args (InvalidArgument) or active `uuid_`
  // mismatch until `Clear()` (FailedPrecondition).
  absl::Status PublishBundles(uint64_t uuid,
                              absl::Span<const uint64_t> bundle_ids,
                              absl::string_view peer_endpoint);

  // Returns policy-ordered non-empty ready peer endpoints for
  // (|uuid|, |bundle_id|), or NotFoundError if |uuid| does not match or
  // |bundle_id| has no peers.
  absl::StatusOr<std::vector<std::string>> GetAvailablePeers(
      uint64_t uuid, uint64_t bundle_id) const;

  // Resets the active transfer and clears all bundles.
  void Clear();

  // Returns the active transfer `uuid`, or absl::nullopt if empty.
  absl::optional<uint64_t> uuid() const;

 private:
  struct BundleEntry {
    std::vector<std::string> ready_peers;
  };

  const absl_nonnull std::shared_ptr<PeerSelectionPolicy> selection_policy_;
  mutable absl::Mutex mu_;
  absl::optional<uint64_t> uuid_ ABSL_GUARDED_BY(mu_);
  absl::flat_hash_map<uint64_t, BundleEntry> bundles_ ABSL_GUARDED_BY(mu_);
};

}  // namespace tpu_raiden::weight_sync

#endif  // THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_WEIGHT_BUNDLE_REGISTRY_H_

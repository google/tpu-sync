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

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/optional.h"
#include "absl/types/span.h"
#include "tpu_sync/weight_sync/peer_selection_policy.h"

namespace tpu_raiden::weight_sync {

WeightBundleRegistry::WeightBundleRegistry()
    : selection_policy_(CreateRandomPeerSelectionPolicy()) {}

absl::Status WeightBundleRegistry::PublishBundles(
    uint64_t uuid, absl::Span<const uint64_t> bundle_ids,
    absl::string_view peer_endpoint) {
  if (peer_endpoint.empty()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "WeightBundleRegistry peer_endpoint must be non-empty for uuid=",
        uuid));
  }
  if (bundle_ids.empty()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "WeightBundleRegistry bundle_ids must be non-empty for uuid=", uuid));
  }

  absl::MutexLock lock(mu_);
  if (uuid_.has_value() && *uuid_ != uuid) {
    return absl::FailedPreconditionError(
        absl::StrCat("WeightBundleRegistry already tracks active uuid=", *uuid_,
                     ", cannot publish for uuid=", uuid));
  }
  uuid_ = uuid;

  for (uint64_t bundle_id : bundle_ids) {
    BundleEntry& bundle = bundles_[bundle_id];
    if (std::find(bundle.ready_peers.begin(), bundle.ready_peers.end(),
                  peer_endpoint) == bundle.ready_peers.end()) {
      bundle.ready_peers.emplace_back(peer_endpoint);
    }
  }
  return absl::OkStatus();
}

absl::StatusOr<std::vector<std::string>>
WeightBundleRegistry::GetAvailablePeers(uint64_t uuid,
                                        uint64_t bundle_id) const {
  absl::ReaderMutexLock lock(mu_);
  if (!uuid_.has_value() || *uuid_ != uuid) {
    return absl::NotFoundError(absl::StrCat(
        "No transfer registered in WeightBundleRegistry for uuid=", uuid,
        ", bundle_id=", bundle_id));
  }
  auto bundle_it = bundles_.find(bundle_id);
  if (bundle_it == bundles_.end() || bundle_it->second.ready_peers.empty()) {
    return absl::NotFoundError(absl::StrCat(
        "No ready peers registered in WeightBundleRegistry for uuid=", uuid,
        ", bundle_id=", bundle_id));
  }
  std::vector<std::string> selected = selection_policy_->SelectPeers(
      uuid, bundle_id, bundle_it->second.ready_peers);
  if (selected.empty()) {
    return absl::InternalError(
        absl::StrCat("PeerSelectionPolicy returned no peers for uuid=", uuid,
                     ", bundle_id=", bundle_id));
  }
  return selected;
}

void WeightBundleRegistry::Clear() {
  absl::MutexLock lock(mu_);
  uuid_.reset();
  bundles_.clear();
  selection_policy_->Reset();
}

absl::optional<uint64_t> WeightBundleRegistry::uuid() const {
  absl::MutexLock lock(mu_);
  return uuid_;
}

}  // namespace tpu_raiden::weight_sync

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

#ifndef THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_WEIGHT_TRANSFER_CONTROLLER_CLIENT_H_
#define THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_WEIGHT_TRANSFER_CONTROLLER_CLIENT_H_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "tpu_sync/weight_sync/weight_transfer_spec.h"

namespace tpu_raiden::weight_sync {

// Abstract client interface for querying a weight transfer controller from
// weight transfer sessions (e.g., dynamic source-peer discovery for pull
// receives).
// Implementations must be thread-safe for concurrent calls across worker
// threads.
class WeightTransferControllerClient {
 public:
  virtual ~WeightTransferControllerClient() = default;

  // Queries the controller for available source peer addresses (e.g.,
  // "host:port", ordered by controller preference) that can serve |bundle_id|
  // for transfer |uuid|.
  // When returning OK, the returned vector is guaranteed to be non-empty and
  // contain non-empty peer addresses.
  virtual absl::StatusOr<std::vector<std::string>> GetAvailablePeers(
      uint64_t uuid, uint64_t bundle_id) = 0;
};

// Creates an immutable, thread-safe client serving static source peers
// extracted from each bundle's StartTransferRequest::shard_push_schedules
// (ShardPushEntryProto::dst_peers / dst_peer) across |bundle_specs| for
// transfer |uuid|. Preserves first-seen peer order per bundle while
// deduplicating entries.
//
// Returns InvalidArgumentError if |bundle_specs| contains duplicate bundle IDs,
// or if any bundle has a negative or mismatched uuid, an empty peer string, or
// schedule entries with no peers.
absl::StatusOr<std::unique_ptr<WeightTransferControllerClient>>
CreateStaticPeerControllerClient(
    uint64_t uuid, absl::Span<const WeightTransferSpec> bundle_specs);

}  // namespace tpu_raiden::weight_sync

#endif  // THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_WEIGHT_TRANSFER_CONTROLLER_CLIENT_H_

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

#ifndef THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_DELTA_SEGMENT_TEST_UTIL_H_
#define THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_DELTA_SEGMENT_TEST_UTIL_H_

// Shared deterministic byte-generation and byte-diff helpers for delta segment
// unit tests.

#include <cstddef>
#include <cstdint>
#include <ostream>
#include <vector>

#include "absl/types/span.h"
#include "tpu_sync/weight_sync/delta/segment_format.h"

namespace tpu_raiden::weight_sync::delta {

// Creates a SegmentLayout or crashes if the arguments are invalid.
SegmentLayout LayoutOrDie(uint64_t shard_elements, uint32_t capacity,
                          uint32_t element_size = 1);

// One changed one-byte element: its row-major index in the shard and its new
// value.
struct ChangedByte {
  uint64_t index = 0;
  uint8_t value = 0;

  friend bool operator==(const ChangedByte&, const ChangedByte&) = default;
  friend std::ostream& operator<<(std::ostream& os, const ChangedByte& change) {
    return os << "{" << change.index << ", " << static_cast<int>(change.value)
              << "}";
  }
};

// Returns `size` bytes drawn from a generator seeded with `seed`.
std::vector<uint8_t> RandomBytes(size_t size, uint64_t seed);

// Returns a copy of `bytes` in which `count` distinct positions, chosen with a
// generator seeded with `seed`, hold a different value. `count` must not exceed
// `bytes.size()`.
std::vector<uint8_t> WithRandomChanges(absl::Span<const uint8_t> bytes,
                                       size_t count, uint64_t seed);

// Returns every position where `new_bytes` differs from `old_bytes`, in
// ascending order, by comparing one byte at a time. The spans must have the
// same size.
std::vector<ChangedByte> ReferenceDiff(absl::Span<const uint8_t> old_bytes,
                                       absl::Span<const uint8_t> new_bytes);

}  // namespace tpu_raiden::weight_sync::delta

#endif  // THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_DELTA_SEGMENT_TEST_UTIL_H_

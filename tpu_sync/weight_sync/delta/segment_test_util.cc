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

#include "tpu_sync/weight_sync/delta/segment_test_util.h"

#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include "absl/log/check.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "tpu_sync/weight_sync/delta/segment_format.h"

namespace tpu_raiden::weight_sync::delta {

SegmentLayout LayoutOrDie(uint64_t shard_elements, uint32_t capacity,
                          uint32_t element_size) {
  absl::StatusOr<SegmentLayout> layout =
      SegmentLayout::Create(shard_elements, element_size, capacity);
  CHECK_OK(layout);
  return *layout;
}

std::vector<uint8_t> RandomBytes(size_t size, uint64_t seed) {
  std::mt19937_64 generator(seed);
  std::vector<uint8_t> bytes(size);
  for (uint8_t& byte : bytes) {
    byte = static_cast<uint8_t>(generator());
  }
  return bytes;
}

std::vector<uint8_t> WithRandomChanges(absl::Span<const uint8_t> bytes,
                                       size_t count, uint64_t seed) {
  CHECK_LE(count, bytes.size());
  std::mt19937_64 generator(seed);
  std::vector<uint8_t> changed(bytes.begin(), bytes.end());
  auto mutate = [&](size_t position) {
    // Adding 1 to 255 always gives a different byte.
    changed[position] =
        static_cast<uint8_t>(bytes[position] + 1 + generator() % 255);
  };
  if (count == bytes.size()) {
    for (size_t i = 0; i < bytes.size(); ++i) mutate(i);
    return changed;
  }
  size_t remaining = count;
  while (remaining > 0) {
    const size_t position = generator() % bytes.size();
    if (changed[position] != bytes[position]) continue;
    mutate(position);
    --remaining;
  }
  return changed;
}

std::vector<ChangedByte> ReferenceDiff(absl::Span<const uint8_t> old_bytes,
                                       absl::Span<const uint8_t> new_bytes) {
  CHECK_EQ(old_bytes.size(), new_bytes.size());
  std::vector<ChangedByte> changes;
  for (size_t i = 0; i < new_bytes.size(); ++i) {
    if (old_bytes[i] != new_bytes[i]) {
      changes.push_back({.index = i, .value = new_bytes[i]});
    }
  }
  return changes;
}

}  // namespace tpu_raiden::weight_sync::delta

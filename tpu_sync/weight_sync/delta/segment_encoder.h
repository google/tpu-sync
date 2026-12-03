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

#ifndef THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_DELTA_SEGMENT_ENCODER_H_
#define THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_DELTA_SEGMENT_ENCODER_H_

#include <cstdint>
#include <optional>

#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "tpu_sync/weight_sync/delta/segment_format.h"

namespace tpu_raiden::weight_sync::delta {

struct EncodeOptions {
  // Generation of the bytes currently in the staging buffer, when the caller
  // knows that every receiver holds exactly that generation. Leave unset when
  // there is no such generation; the segment then has status kNoBase.
  std::optional<uint64_t> base_generation;
  // Generation of the new bytes.
  uint64_t new_generation = 0;
  // Fills the unused entry words with 0xFFFFFFFF. For debugging only: decoders
  // never read those words, and filling them costs a write of the whole
  // segment on every round.
  bool fill_unused_entries = false;
};

struct EncodeResult {
  SegmentStatus status = SegmentStatus::kOk;
  // Number of entries in the segment. Zero unless `status` is kOk.
  uint32_t entry_count = 0;
  // Number of elements whose value changed. Counted in full for kOverflow, and
  // zero for kNoBase, where nothing is compared.
  uint64_t changed_elements = 0;
};

// Compares `new_bytes` with `staging`, which holds the previous generation of
// the same shard, writes the differences to `segment`, and copies `new_bytes`
// into `staging`.
//
// On an OK return `staging` equals `new_bytes` whatever the segment's status,
// so the caller can still send the shard in full. The segment is always
// well-formed: with status kOverflow if more than `layout.capacity()` elements
// changed, and kNoBase if `options.base_generation` is unset.
//
// `new_bytes` and `staging` must each hold `layout.shard_bytes()` bytes,
// `segment` must hold `layout.total_words()` words, and the three buffers must
// not overlap. Otherwise returns InvalidArgument and writes nothing.
absl::StatusOr<EncodeResult> EncodeSegment(const SegmentLayout& layout,
                                           const EncodeOptions& options,
                                           absl::Span<const uint8_t> new_bytes,
                                           absl::Span<uint8_t> staging,
                                           absl::Span<uint32_t> segment);

}  // namespace tpu_raiden::weight_sync::delta

#endif  // THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_DELTA_SEGMENT_ENCODER_H_

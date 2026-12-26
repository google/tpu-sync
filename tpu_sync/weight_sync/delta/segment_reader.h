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

#ifndef THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_DELTA_SEGMENT_READER_H_
#define THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_DELTA_SEGMENT_READER_H_

// Validation and application of delta segments. The two are separate so that a
// receiver can validate every segment of a round before it changes any weight.

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "absl/base/attributes.h"
#include "absl/functional/function_ref.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "tpu_sync/weight_sync/delta/segment_format.h"

namespace tpu_raiden::weight_sync::delta {

// Returned in place of a position for an element that is not stored in the
// destination buffer.
inline constexpr uint64_t kSkipElement = std::numeric_limits<uint64_t>::max();

// Largest number of elements passed to one MapSortedFn call.
inline constexpr size_t kMaxMapBatch = 4096;

// Tells ApplySegment() where elements live in the destination buffer.
//
// `source_indices` are row-major element indices within the shard the segment
// was encoded from, strictly ascending within a call and across the calls of
// one ApplySegment(). For each one the callee stores in the same slot of
// `positions` (which has the same length) the byte offset of the element's
// first byte in the destination buffer, or kSkipElement if the destination
// does not hold that element. The bytes of one element are contiguous.
using MapSortedFn = absl::FunctionRef<void(
    absl::Span<const uint64_t> source_indices, absl::Span<uint64_t> positions)>;

// How ApplySegment() maps segment entries into `destination`.
enum class ApplyMode {
  // Each segment entry maps one-to-one to a byte offset via `map`.
  kElements,
  // Each 1-byte segment entry holds two packed 4-bit nibbles (even column in
  // bits [3:0], odd column in bits [7:4]). ApplySegment() expands each entry
  // index `i` to ascending nibble indices `(2*i, 2*i + 1)`, passes them to
  // `map` (which returns destination nibble offsets: byte `pos >> 1`, bit shift
  // `(pos & 1) * 4`, or kSkipElement for both), and updates each nibble.
  kPacked4BitNibbles,
};

struct ValidateOptions {
  // When set, the segment's base generation must equal this value. Only
  // checked for segments with status kOk, the only ones that have a base.
  std::optional<uint64_t> base_generation;
  // When set, the segment's new generation must equal this value.
  std::optional<uint64_t> new_generation;
};

struct ApplyResult {
  // Number of elements written to the destination.
  uint64_t applied_elements = 0;
  // Number of elements the mapper reported as not held by the destination.
  uint64_t skipped_elements = 0;
};

// A segment that passed ValidateSegment(). Refers to the validated words, which
// must stay alive and unchanged for as long as this object is used.
class ValidatedSegment {
 public:
  ValidatedSegment(const ValidatedSegment&) = delete;
  ValidatedSegment& operator=(const ValidatedSegment&) = delete;
  ValidatedSegment(ValidatedSegment&&) = default;
  ValidatedSegment& operator=(ValidatedSegment&&) = default;

  const SegmentLayout& layout() const { return layout_; }
  SegmentStatus status() const { return header_.status; }
  // Meaningful only when status() is kOk.
  uint64_t base_generation() const { return header_.base_generation; }
  uint64_t new_generation() const { return header_.new_generation; }
  uint32_t entry_count() const { return header_.entry_count; }
  // Number of elements the encoder found changed; see EncodeResult.
  uint64_t changed_elements() const { return header_.changed_elements; }

 private:
  friend absl::StatusOr<ValidatedSegment> ValidateSegment(
      const SegmentLayout& layout, absl::Span<const uint32_t> segment,
      const ValidateOptions& options);
  friend absl::StatusOr<ApplyResult> ApplySegment(
      const ValidatedSegment& segment, absl::Span<uint8_t> destination,
      MapSortedFn map, ApplyMode mode);

  ValidatedSegment(const SegmentLayout& layout, const SegmentHeader& header,
                   absl::Span<const uint32_t> entries,
                   std::vector<uint32_t> page_ends)
      : layout_(layout),
        header_(header),
        entries_(entries),
        page_ends_(std::move(page_ends)) {}

  SegmentLayout layout_;
  SegmentHeader header_;
  // The meaningful entries, inside the caller's buffer.
  absl::Span<const uint32_t> entries_;
  // Copy of the directory, so that applying never trusts the buffer for where
  // to read.
  std::vector<uint32_t> page_ends_;
};

// Checks that `segment` is a well-formed segment for `layout` and returns a
// handle for applying it. A segment with status kOverflow or kNoBase is
// well-formed; check status() before applying.
//
// `segment` may be shorter than `layout.total_words()` as long as it holds the
// header, the directory and every meaningful entry.
//
// Returns InvalidArgument if `segment` is too short or too long for `layout`,
// DataLoss if its contents are not a valid segment for `layout`, and
// FailedPrecondition if a generation named in `options` does not match. Never
// reads outside `segment`.
absl::StatusOr<ValidatedSegment> ValidateSegment(
    const SegmentLayout& layout,
    absl::Span<const uint32_t> segment ABSL_ATTRIBUTE_LIFETIME_BOUND,
    const ValidateOptions& options = {});

// A MapSortedFn for a destination that holds the whole source shard of one-byte
// elements in row-major order. Copies element indices directly as byte offsets;
// do not use for multi-byte elements. `positions` must have the same length as
// `source_indices`.
void MapIdentity(absl::Span<const uint64_t> source_indices,
                 absl::Span<uint64_t> positions);

// Writes the new values of `segment` into `destination` at the positions given
// by `map`. Applying the same segment again changes nothing.
//
// Returns FailedPrecondition if the segment's status is not kOk,
// InvalidArgument if `destination` overlaps the segment's entries (writing
// nothing) or, in kPacked4BitNibbles mode, if the segment element size is not
// 1 byte or `map` marks only one nibble of a pair as kSkipElement, OutOfRange
// if `map` returns a position outside `destination`, and DataLoss if the
// segment's words changed since validation. Never writes outside `destination`.
// After an OutOfRange or DataLoss error `destination` may hold a mix of old and
// new values: the caller must treat it as holding no known generation.
absl::StatusOr<ApplyResult> ApplySegment(
    const ValidatedSegment& segment, absl::Span<uint8_t> destination,
    MapSortedFn map, ApplyMode mode = ApplyMode::kElements);

}  // namespace tpu_raiden::weight_sync::delta

#endif  // THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_DELTA_SEGMENT_READER_H_

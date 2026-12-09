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

#ifndef THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_DELTA_SEGMENT_FORMAT_H_
#define THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_DELTA_SEGMENT_FORMAT_H_

// Wire format of a delta segment.
//
// A segment describes how the bytes of one shard of one weight layer changed
// between two generations. It is an array of little-endian uint32 words whose
// length is fixed when the layer is created:
//
//   words [0, 16)                       header, see the kHeaderWord* constants
//   words [16, 16 + num_pages)          directory
//   words [16 + num_pages, ... + capacity)  entries
//
// The shard is cut into pages of 2^(32 - 8 * element_size) elements in
// row-major order (2^24 elements for one-byte elements, 2^16 for two-byte
// elements). An entry is
// `in_page_offset << (8 * element_size) | new_value` and means "set this
// element to this value", so applying a segment twice gives the same result as
// applying it once. Entries are sorted by element index, which makes the
// entries of one page contiguous; directory[p] is the index one past the last
// entry of page p.
//
// Only the first `entry count` entries are meaningful. The words after them are
// unspecified and are never read.
//
// The header CRC covers header words [0, 15), the directory and the meaningful
// entries.

#include <cstddef>
#include <cstdint>

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"

namespace tpu_raiden::weight_sync::delta {

// "RDLT" when the word is read as little-endian bytes.
inline constexpr uint32_t kSegmentMagic = 0x544C4452;
inline constexpr uint32_t kSegmentFormatVersion = 1;
inline constexpr size_t kSegmentHeaderWords = 16;

// Positions of the header fields, in words. 64-bit fields take two words, low
// word first.
inline constexpr size_t kHeaderWordMagic = 0;
inline constexpr size_t kHeaderWordFormatVersion = 1;
inline constexpr size_t kHeaderWordElementSize = 2;
inline constexpr size_t kHeaderWordStatus = 3;
inline constexpr size_t kHeaderWordBaseGeneration = 4;
inline constexpr size_t kHeaderWordNewGeneration = 6;
inline constexpr size_t kHeaderWordShardElements = 8;
inline constexpr size_t kHeaderWordCapacity = 10;
inline constexpr size_t kHeaderWordEntryCount = 11;
inline constexpr size_t kHeaderWordChangedElements = 12;
inline constexpr size_t kHeaderWordNumPages = 14;
inline constexpr size_t kHeaderWordCrc = 15;

// What a segment holds.
enum class SegmentStatus : uint32_t {
  // The entries turn the base generation into the new generation.
  kOk = 0,
  // More elements changed than the segment has room for. No entries.
  kOverflow = 1,
  // The encoder had no usable base generation to compare with. No entries.
  kNoBase = 2,
};

// Returns "OK", "OVERFLOW" or "NO_BASE", or "UNKNOWN" for any other value.
absl::string_view SegmentStatusName(SegmentStatus status);

// Sizes of the parts of a segment for one shard. Fixed for the lifetime of the
// layer; both ends must build it from the same arguments.
class SegmentLayout {
 public:
  // Returns the layout for a shard of `shard_elements` elements of
  // `element_size` bytes each, with room for `capacity` entries. Returns
  // InvalidArgument if `shard_elements` is zero, `element_size` is not 1 or 2,
  // or the shard is too large to address.
  static absl::StatusOr<SegmentLayout> Create(uint64_t shard_elements,
                                              uint32_t element_size,
                                              uint32_t capacity);

  SegmentLayout(const SegmentLayout&) = default;
  SegmentLayout& operator=(const SegmentLayout&) = default;
  SegmentLayout(SegmentLayout&&) = default;
  SegmentLayout& operator=(SegmentLayout&&) = default;

  uint64_t shard_elements() const { return shard_elements_; }
  uint32_t element_size() const { return element_size_; }
  uint32_t capacity() const { return capacity_; }
  uint64_t shard_bytes() const { return shard_elements_ * element_size_; }

  // log2 of the number of elements in a page.
  uint32_t page_bits() const { return 32 - 8 * element_size_; }
  uint32_t num_pages() const { return num_pages_; }
  // Number of elements in page `page`, which must be less than num_pages().
  // Every page is full except possibly the last.
  uint64_t PageElements(uint32_t page) const;

  size_t directory_offset() const { return kSegmentHeaderWords; }
  size_t entries_offset() const { return kSegmentHeaderWords + num_pages_; }
  // Length of the whole segment, in words.
  size_t total_words() const { return entries_offset() + capacity_; }

 private:
  SegmentLayout(uint64_t shard_elements, uint32_t element_size,
                uint32_t capacity, uint32_t num_pages)
      : shard_elements_(shard_elements),
        element_size_(element_size),
        capacity_(capacity),
        num_pages_(num_pages) {}

  uint64_t shard_elements_;
  uint32_t element_size_;
  uint32_t capacity_;
  uint32_t num_pages_;
};

// The header fields that vary from round to round. The other fields follow from
// the SegmentLayout.
struct SegmentHeader {
  SegmentStatus status = SegmentStatus::kOk;
  uint64_t base_generation = 0;
  uint64_t new_generation = 0;
  uint32_t entry_count = 0;
  uint64_t changed_elements = 0;
};

// Returns the CRC32C stored in header word kHeaderWordCrc over separated header
// words [0, 15), directory words, and meaningful entry words. `header_prefix`
// must hold exactly kHeaderWordCrc (15) words.
uint32_t ComputeSegmentCrc(absl::Span<const uint32_t> header_prefix,
                           absl::Span<const uint32_t> directory,
                           absl::Span<const uint32_t> entries);

// Returns the CRC32C stored in header word kHeaderWordCrc: over header words
// [0, 15), the `num_pages` directory words and the first `entry_count` entries.
// `segment` must hold at least 16 + num_pages + entry_count words.
uint32_t ComputeSegmentCrc(absl::Span<const uint32_t> segment,
                           uint32_t num_pages, uint32_t entry_count);

// Writes all 16 header words of `segment`, including the CRC. The directory and
// the first `header.entry_count` entries must already be in place. `segment`
// must hold `layout.total_words()` words and `header.entry_count` must not
// exceed `layout.capacity()`.
void WriteSegmentHeader(const SegmentLayout& layout,
                        const SegmentHeader& header,
                        absl::Span<uint32_t> segment);

}  // namespace tpu_raiden::weight_sync::delta

#endif  // THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_DELTA_SEGMENT_FORMAT_H_

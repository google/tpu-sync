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

#include "tpu_sync/weight_sync/delta/segment_format.h"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "absl/crc/crc32c.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"

namespace tpu_raiden::weight_sync::delta {
namespace {

// Segments are defined as little-endian words and are read and written in
// place.
static_assert(std::endian::native == std::endian::little,
              "delta segments require a little-endian host");

// Returns the bytes of `words`.
absl::string_view AsBytes(absl::Span<const uint32_t> words) {
  return absl::string_view(reinterpret_cast<const char*>(words.data()),
                           words.size() * sizeof(uint32_t));
}

void StoreU64(uint64_t value, size_t word, absl::Span<uint32_t> segment) {
  segment[word] = static_cast<uint32_t>(value);
  segment[word + 1] = static_cast<uint32_t>(value >> 32);
}

}  // namespace

absl::string_view SegmentStatusName(SegmentStatus status) {
  switch (status) {
    case SegmentStatus::kOk:
      return "OK";
    case SegmentStatus::kOverflow:
      return "OVERFLOW";
    case SegmentStatus::kNoBase:
      return "NO_BASE";
  }
  return "UNKNOWN";
}

absl::StatusOr<SegmentLayout> SegmentLayout::Create(uint64_t shard_elements,
                                                    uint32_t element_size,
                                                    uint32_t capacity) {
  if (element_size != 1 && element_size != 2) {
    return absl::InvalidArgumentError(absl::StrCat(
        "delta segment element size must be 1 or 2 bytes, got ", element_size));
  }
  if (shard_elements == 0) {
    return absl::InvalidArgumentError("delta segment shard has no elements");
  }
  const uint32_t page_bits = 32 - 8 * element_size;
  const uint64_t num_pages =
      ((shard_elements - 1) >> page_bits) + 1;  // Rounds up without overflow.
  if (num_pages > std::numeric_limits<uint32_t>::max()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "delta segment shard of ", shard_elements, " elements needs ",
        num_pages, " pages, more than 2^32 - 1"));
  }
  return SegmentLayout(shard_elements, element_size, capacity,
                       static_cast<uint32_t>(num_pages));
}

uint64_t SegmentLayout::PageElements(uint32_t page) const {
  CHECK_LT(page, num_pages_);
  const uint64_t page_begin = uint64_t{page} << page_bits();
  const uint64_t page_size = uint64_t{1} << page_bits();
  const uint64_t remaining = shard_elements_ - page_begin;
  return remaining < page_size ? remaining : page_size;
}

uint32_t ComputeSegmentCrc(absl::Span<const uint32_t> header_prefix,
                           absl::Span<const uint32_t> directory,
                           absl::Span<const uint32_t> entries) {
  CHECK_EQ(header_prefix.size(), kHeaderWordCrc);
  absl::crc32c_t crc = absl::ComputeCrc32c(AsBytes(header_prefix));
  crc = absl::ExtendCrc32c(crc, AsBytes(directory));
  crc = absl::ExtendCrc32c(crc, AsBytes(entries));
  return static_cast<uint32_t>(crc);
}

uint32_t ComputeSegmentCrc(absl::Span<const uint32_t> segment,
                           uint32_t num_pages, uint32_t entry_count) {
  CHECK_GE(segment.size(),
           uint64_t{kSegmentHeaderWords} + num_pages + entry_count);
  return ComputeSegmentCrc(
      segment.first(kHeaderWordCrc),
      segment.subspan(kSegmentHeaderWords, num_pages),
      segment.subspan(kSegmentHeaderWords + size_t{num_pages}, entry_count));
}

void WriteSegmentHeader(const SegmentLayout& layout,
                        const SegmentHeader& header,
                        absl::Span<uint32_t> segment) {
  CHECK_EQ(segment.size(), layout.total_words());
  CHECK_LE(header.entry_count, layout.capacity());
  segment[kHeaderWordMagic] = kSegmentMagic;
  segment[kHeaderWordFormatVersion] = kSegmentFormatVersion;
  segment[kHeaderWordElementSize] = layout.element_size();
  segment[kHeaderWordStatus] = static_cast<uint32_t>(header.status);
  StoreU64(header.base_generation, kHeaderWordBaseGeneration, segment);
  StoreU64(header.new_generation, kHeaderWordNewGeneration, segment);
  StoreU64(layout.shard_elements(), kHeaderWordShardElements, segment);
  segment[kHeaderWordCapacity] = layout.capacity();
  segment[kHeaderWordEntryCount] = header.entry_count;
  StoreU64(header.changed_elements, kHeaderWordChangedElements, segment);
  segment[kHeaderWordNumPages] = layout.num_pages();
  segment[kHeaderWordCrc] =
      ComputeSegmentCrc(segment, layout.num_pages(), header.entry_count);
}

}  // namespace tpu_raiden::weight_sync::delta

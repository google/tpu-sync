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

#include "tpu_sync/weight_sync/delta/segment_reader.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "tpu_sync/weight_sync/delta/segment_format.h"

namespace tpu_raiden::weight_sync::delta {
namespace {

// Returns true if the two byte ranges share any byte.
bool Overlap(absl::Span<const uint8_t> a, absl::Span<const uint8_t> b) {
  if (a.empty() || b.empty()) return false;
  const uintptr_t a_begin = reinterpret_cast<uintptr_t>(a.data());
  const uintptr_t b_begin = reinterpret_cast<uintptr_t>(b.data());
  return a_begin >= b_begin ? (a_begin - b_begin) < b.size()
                            : (b_begin - a_begin) < a.size();
}

uint64_t LoadU64(absl::Span<const uint32_t> words, size_t word) {
  return uint64_t{words[word]} | uint64_t{words[word + 1]} << 32;
}

// Returns DataLoss saying that header field `field` holds `actual` where the
// layout requires `expected`.
absl::Status HeaderMismatch(absl::string_view field, uint64_t actual,
                            uint64_t expected) {
  return absl::DataLossError(absl::StrCat("delta segment has ", field, " ",
                                          actual, ", expected ", expected));
}

// Checks that the entry and changed-element counts of a segment are possible
// for its status and for a segment span that has room for `available_entries`
// entries.
absl::Status CheckCounts(const SegmentLayout& layout,
                         const SegmentHeader& header,
                         size_t available_entries) {
  switch (header.status) {
    case SegmentStatus::kOk:
      if (header.entry_count > layout.capacity()) {
        return absl::DataLossError(absl::StrCat(
            "delta segment has ", header.entry_count,
            " entries, more than its capacity of ", layout.capacity()));
      }
      if (header.entry_count > available_entries) {
        return absl::DataLossError(absl::StrCat(
            "delta segment is truncated: it has room for ", available_entries,
            " of its ", header.entry_count, " entries"));
      }
      if (header.changed_elements != header.entry_count) {
        return absl::DataLossError(absl::StrCat(
            "delta segment reports ", header.changed_elements,
            " changed elements but has ", header.entry_count, " entries"));
      }
      return absl::OkStatus();
    case SegmentStatus::kOverflow:
      if (header.entry_count != 0 ||
          header.changed_elements <= layout.capacity() ||
          header.changed_elements > layout.shard_elements()) {
        return absl::DataLossError(absl::StrCat(
            "delta segment with status OVERFLOW has ", header.entry_count,
            " entries and ", header.changed_elements,
            " changed elements for a capacity of ", layout.capacity(),
            " and shard size of ", layout.shard_elements()));
      }
      return absl::OkStatus();
    case SegmentStatus::kNoBase:
      if (header.entry_count != 0 || header.changed_elements != 0) {
        return absl::DataLossError(absl::StrCat(
            "delta segment with status NO_BASE has ", header.entry_count,
            " entries and ", header.changed_elements, " changed elements"));
      }
      return absl::OkStatus();
  }
  return absl::DataLossError(
      absl::StrCat("delta segment has unknown status ",
                   static_cast<uint32_t>(header.status)));
}

// Checks that the offsets of `entries`, the entries of page `page`, are
// strictly ascending and inside the page.
absl::Status CheckPageEntries(const SegmentLayout& layout, uint32_t page,
                              absl::Span<const uint32_t> entries) {
  if (entries.empty()) return absl::OkStatus();
  const int value_bits = 8 * layout.element_size();
  uint32_t previous_offset = entries[0] >> value_bits;
  for (size_t i = 1; i < entries.size(); ++i) {
    const uint32_t offset = entries[i] >> value_bits;
    if (offset <= previous_offset) {
      return absl::DataLossError(
          absl::StrCat("delta segment entries of page ", page,
                       " are not strictly ascending: offset ", offset,
                       " follows ", previous_offset));
    }
    previous_offset = offset;
  }
  if (previous_offset >= layout.PageElements(page)) {
    return absl::DataLossError(absl::StrCat(
        "delta segment entry of page ", page, " has offset ", previous_offset,
        ", outside the page's ", layout.PageElements(page), " elements"));
  }
  return absl::OkStatus();
}

template <typename Element>
absl::Status WriteMappedBatch(absl::Span<const uint64_t> indices,
                              absl::Span<const uint64_t> positions,
                              absl::Span<const uint16_t> values,
                              absl::Span<uint8_t> destination,
                              ApplyResult& result) {
  for (size_t i = 0; i < positions.size(); ++i) {
    const uint64_t position = positions[i];
    if (position == kSkipElement) {
      ++result.skipped_elements;
      continue;
    }
    if (position > destination.size() ||
        destination.size() - position < sizeof(Element)) {
      return absl::OutOfRangeError(absl::StrCat(
          "delta segment element ", indices[i], " was mapped to byte ",
          position, " of a destination of ", destination.size(),
          " bytes (need ", sizeof(Element), " bytes)"));
    }
    const Element value = static_cast<Element>(values[i]);
    std::memcpy(destination.data() + position, &value, sizeof(Element));
    ++result.applied_elements;
  }
  return absl::OkStatus();
}

absl::Status WriteMappedNibblePairBatch(absl::Span<const uint64_t> indices,
                                        absl::Span<const uint64_t> positions,
                                        absl::Span<const uint16_t> values,
                                        absl::Span<uint8_t> destination,
                                        ApplyResult& result) {
  for (size_t i = 0; i < values.size(); ++i) {
    const uint64_t even_nib = positions[2 * i];
    const uint64_t odd_nib = positions[2 * i + 1];
    const bool skip_even = even_nib == kSkipElement;
    const bool skip_odd = odd_nib == kSkipElement;
    if (skip_even && skip_odd) {
      ++result.skipped_elements;
      continue;
    }
    if (skip_even != skip_odd) {
      return absl::InvalidArgumentError(absl::StrCat(
          "delta segment element ", indices[2 * i] >> 1,
          " mapped only one nibble of a packed 4-bit pair to kSkipElement"));
    }
    const uint64_t even_byte = even_nib >> 1;
    const uint64_t odd_byte = odd_nib >> 1;
    if (even_byte >= destination.size() || odd_byte >= destination.size()) {
      return absl::OutOfRangeError(absl::StrCat(
          "delta segment element ", indices[2 * i] >> 1,
          " was mapped to nibbles (", even_nib, ", ", odd_nib,
          ") outside a destination of ", destination.size(), " bytes"));
    }
    const uint8_t pair = static_cast<uint8_t>(values[i]);
    if ((even_nib & 1) == 0 && odd_nib == even_nib + 1) {
      destination[even_byte] = pair;
    } else {
      const uint8_t even_shift = static_cast<uint8_t>((even_nib & 1) * 4);
      const uint8_t odd_shift = static_cast<uint8_t>((odd_nib & 1) * 4);
      destination[even_byte] = static_cast<uint8_t>(
          (destination[even_byte] & ~(uint8_t{0x0F} << even_shift)) |
          ((pair & 0x0Fu) << even_shift));
      destination[odd_byte] = static_cast<uint8_t>(
          (destination[odd_byte] & ~(uint8_t{0x0F} << odd_shift)) |
          (((pair >> 4) & 0x0Fu) << odd_shift));
    }
    ++result.applied_elements;
  }
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<ValidatedSegment> ValidateSegment(
    const SegmentLayout& layout, absl::Span<const uint32_t> segment,
    const ValidateOptions& options) {
  const size_t entries_offset = layout.entries_offset();
  if (segment.size() < entries_offset ||
      segment.size() > layout.total_words()) {
    return absl::InvalidArgumentError(
        absl::StrCat("delta segment of ", segment.size(),
                     " words cannot belong to a layout "
                     "of ",
                     entries_offset, " header and directory words and ",
                     layout.capacity(), " entries"));
  }

  // Snapshot the header once so layout checks, generation checks, and CRC
  // verification all observe the exact same header words.
  std::array<uint32_t, kSegmentHeaderWords> header_words;
  std::copy_n(segment.data(), kSegmentHeaderWords, header_words.data());

  if (header_words[kHeaderWordMagic] != kSegmentMagic) {
    return HeaderMismatch("magic", header_words[kHeaderWordMagic],
                          kSegmentMagic);
  }
  if (header_words[kHeaderWordFormatVersion] != kSegmentFormatVersion) {
    return HeaderMismatch("format version",
                          header_words[kHeaderWordFormatVersion],
                          kSegmentFormatVersion);
  }
  if (header_words[kHeaderWordElementSize] != layout.element_size()) {
    return HeaderMismatch("element size", header_words[kHeaderWordElementSize],
                          layout.element_size());
  }
  const uint64_t shard_elements =
      LoadU64(header_words, kHeaderWordShardElements);
  if (shard_elements != layout.shard_elements()) {
    return HeaderMismatch("shard element count", shard_elements,
                          layout.shard_elements());
  }
  if (header_words[kHeaderWordCapacity] != layout.capacity()) {
    return HeaderMismatch("capacity", header_words[kHeaderWordCapacity],
                          layout.capacity());
  }
  if (header_words[kHeaderWordNumPages] != layout.num_pages()) {
    return HeaderMismatch("page count", header_words[kHeaderWordNumPages],
                          layout.num_pages());
  }

  SegmentHeader header;
  header.status = static_cast<SegmentStatus>(header_words[kHeaderWordStatus]);
  header.base_generation = LoadU64(header_words, kHeaderWordBaseGeneration);
  header.new_generation = LoadU64(header_words, kHeaderWordNewGeneration);
  header.entry_count = header_words[kHeaderWordEntryCount];
  header.changed_elements = LoadU64(header_words, kHeaderWordChangedElements);
  if (absl::Status status =
          CheckCounts(layout, header, segment.size() - entries_offset);
      !status.ok()) {
    return status;
  }

  // Copy the directory once so validation, CRC verification, and
  // ValidatedSegment observe a single consistent snapshot even if the caller's
  // buffer changes concurrently.
  const absl::Span<const uint32_t> directory =
      segment.subspan(layout.directory_offset(), layout.num_pages());
  std::vector<uint32_t> page_ends(directory.begin(), directory.end());
  uint32_t previous_end = 0;
  for (uint32_t page = 0; page < layout.num_pages(); ++page) {
    if (page_ends[page] < previous_end ||
        page_ends[page] > header.entry_count) {
      return absl::DataLossError(absl::StrCat(
          "delta segment directory entry ", page, " is ", page_ends[page],
          ", outside [", previous_end, ", ", header.entry_count, "]"));
    }
    previous_end = page_ends[page];
  }
  if (previous_end != header.entry_count) {
    return absl::DataLossError(
        absl::StrCat("delta segment directory ends at ", previous_end,
                     " but the segment has ", header.entry_count, " entries"));
  }

  const absl::Span<const uint32_t> entries =
      segment.subspan(entries_offset, header.entry_count);
  const uint32_t crc =
      ComputeSegmentCrc(absl::MakeConstSpan(header_words).first(kHeaderWordCrc),
                        page_ends, entries);
  const uint32_t expected_crc = header_words[kHeaderWordCrc];
  if (expected_crc != crc) {
    return absl::DataLossError(absl::StrCat("delta segment CRC is ",
                                            expected_crc, ", computed ", crc));
  }
  uint32_t page_begin = 0;
  for (uint32_t page = 0; page < layout.num_pages(); ++page) {
    if (absl::Status status = CheckPageEntries(
            layout, page,
            entries.subspan(page_begin, page_ends[page] - page_begin));
        !status.ok()) {
      return status;
    }
    page_begin = page_ends[page];
  }

  if (header.status == SegmentStatus::kOk &&
      options.base_generation.has_value() &&
      header.base_generation != *options.base_generation) {
    return absl::FailedPreconditionError(absl::StrCat(
        "delta segment is based on generation ", header.base_generation,
        ", expected ", *options.base_generation));
  }
  if (options.new_generation.has_value() &&
      header.new_generation != *options.new_generation) {
    return absl::FailedPreconditionError(absl::StrCat(
        "delta segment produces generation ", header.new_generation,
        ", expected ", *options.new_generation));
  }

  return ValidatedSegment(layout, header, entries, std::move(page_ends));
}

void MapIdentity(absl::Span<const uint64_t> source_indices,
                 absl::Span<uint64_t> positions) {
  CHECK_EQ(positions.size(), source_indices.size());
  std::copy(source_indices.begin(), source_indices.end(), positions.begin());
}

absl::StatusOr<ApplyResult> ApplySegment(const ValidatedSegment& segment,
                                         absl::Span<uint8_t> destination,
                                         MapSortedFn map, ApplyMode mode) {
  if (segment.status() != SegmentStatus::kOk) {
    return absl::FailedPreconditionError(
        absl::StrCat("cannot apply a delta segment with status ",
                     SegmentStatusName(segment.status())));
  }
  const SegmentLayout& layout = segment.layout_;
  const uint32_t element_size = layout.element_size();
  CHECK(element_size == 1 || element_size == 2);
  const bool nibble_pairs = mode == ApplyMode::kPacked4BitNibbles;
  if (nibble_pairs && element_size != 1) {
    return absl::InvalidArgumentError(absl::StrCat(
        "packed 4-bit nibble-pair delta apply requires 1-byte segments, got ",
        element_size, " bytes"));
  }
  if (nibble_pairs &&
      layout.shard_elements() > (std::numeric_limits<uint64_t>::max() >> 1)) {
    return absl::InvalidArgumentError(
        "packed 4-bit delta shard element count overflows nibble indexing");
  }

  const absl::Span<const uint32_t> entries = segment.entries_;
  const absl::Span<const uint8_t> entry_bytes(
      reinterpret_cast<const uint8_t*>(entries.data()),
      entries.size() * sizeof(uint32_t));
  if (Overlap(destination, entry_bytes)) {
    return absl::InvalidArgumentError(
        "delta apply destination overlaps segment entries");
  }
  static_assert(kMaxMapBatch >= 2);
  const size_t max_batch = nibble_pairs ? kMaxMapBatch / 2 : kMaxMapBatch;
  const size_t batch_capacity = std::min<size_t>(max_batch, entries.size());
  const size_t map_capacity =
      nibble_pairs ? 2 * batch_capacity : batch_capacity;
  std::vector<uint64_t> indices(map_capacity);
  std::vector<uint64_t> positions(map_capacity);
  std::vector<uint16_t> values(batch_capacity);
  size_t batch_size = 0;
  ApplyResult result;

  // Maps and writes the elements gathered in the batch.
  auto flush = [&]() -> absl::Status {
    if (batch_size == 0) return absl::OkStatus();
    const size_t map_count = nibble_pairs ? 2 * batch_size : batch_size;
    const absl::Span<const uint64_t> batch_indices =
        absl::MakeConstSpan(indices).first(map_count);
    const absl::Span<uint64_t> batch_positions =
        absl::MakeSpan(positions).first(map_count);
    const absl::Span<const uint16_t> batch_values =
        absl::MakeConstSpan(values).first(batch_size);
    map(batch_indices, batch_positions);
    absl::Status status =
        nibble_pairs
            ? WriteMappedNibblePairBatch(batch_indices, batch_positions,
                                         batch_values, destination, result)
            : (element_size == 1
                   ? WriteMappedBatch<uint8_t>(batch_indices, batch_positions,
                                               batch_values, destination,
                                               result)
                   : WriteMappedBatch<uint16_t>(batch_indices, batch_positions,
                                                batch_values, destination,
                                                result));
    if (!status.ok()) return status;
    batch_size = 0;
    return absl::OkStatus();
  };

  // The entries were checked by ValidateSegment(), but they live in the
  // caller's buffer. Check each offset again, which is cheap, so that a buffer
  // that changed in the meantime cannot hand the mapper an element outside the
  // shard or out of order.
  const int page_bits = layout.page_bits();
  const int value_bits = 8 * element_size;
  const uint32_t value_mask = element_size == 1 ? 0xFFu : 0xFFFFu;
  size_t entry = 0;
  for (uint32_t page = 0; page < layout.num_pages(); ++page) {
    const uint64_t page_base = uint64_t{page} << page_bits;
    const uint64_t page_elements = layout.PageElements(page);
    const size_t page_end = segment.page_ends_[page];
    int64_t previous_offset = -1;
    for (; entry < page_end; ++entry) {
      const uint32_t word = entries[entry];
      const uint32_t offset = word >> value_bits;
      if (offset >= page_elements || offset <= previous_offset) {
        return absl::DataLossError(absl::StrCat(
            "delta segment entry ", entry, " changed after validation: offset ",
            offset, " in page ", page));
      }
      previous_offset = offset;
      const uint64_t element_index = page_base + offset;
      if (nibble_pairs) {
        indices[2 * batch_size] = 2 * element_index;
        indices[2 * batch_size + 1] = 2 * element_index + 1;
      } else {
        indices[batch_size] = element_index;
      }
      values[batch_size] = static_cast<uint16_t>(word & value_mask);
      if (++batch_size == batch_capacity) {
        if (absl::Status status = flush(); !status.ok()) return status;
      }
    }
  }
  if (absl::Status status = flush(); !status.ok()) return status;
  return result;
}

}  // namespace tpu_raiden::weight_sync::delta

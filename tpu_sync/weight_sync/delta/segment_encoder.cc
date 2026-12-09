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

#include "tpu_sync/weight_sync/delta/segment_encoder.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "tpu_sync/weight_sync/delta/segment_format.h"

namespace tpu_raiden::weight_sync::delta {
namespace {

// The comparison reads this many bytes at a time. Most blocks are unchanged
// and are skipped after one test.
constexpr size_t kBlockWords = 8;
constexpr size_t kBlockBytes = kBlockWords * sizeof(uint64_t);

constexpr uint32_t kUnusedEntryFill = 0xFFFFFFFF;

// Appends entries to a fixed-capacity array, and keeps counting once the array
// is full.
class EntryWriter {
 public:
  explicit EntryWriter(absl::Span<uint32_t> entries) : entries_(entries) {}

  // Records that the `Element` at `in_page_offset` of the current page now
  // holds `value`.
  template <typename Element>
  void Add(uint32_t in_page_offset, Element value) {
    constexpr int kElementBits = 8 * sizeof(Element);
    if (changed_ < entries_.size()) {
      entries_[changed_] = (in_page_offset << kElementBits) | value;
    }
    ++changed_;
  }

  // Number of Add() calls.
  uint64_t changed() const { return changed_; }
  bool overflowed() const { return changed_ > entries_.size(); }

 private:
  absl::Span<uint32_t> entries_;
  uint64_t changed_ = 0;
};

// Adds an entry for every `Element` lane of `new_word` selected by a non-zero
// lane of `diff`. Lane i of the word is the element at `in_page_offset + i`.
template <typename Element>
void AddChangedElements(uint64_t new_word, uint64_t diff,
                        uint32_t in_page_offset, EntryWriter& writer) {
  constexpr int kElementBits = 8 * sizeof(Element);
  constexpr uint64_t kElementMask = (uint64_t{1} << kElementBits) - 1;
  while (diff != 0) {
    const int elem_index = std::countr_zero(diff) / kElementBits;
    const int shift = kElementBits * elem_index;
    writer.Add<Element>(in_page_offset + elem_index,
                        static_cast<Element>(new_word >> shift));
    diff &= ~(kElementMask << shift);
  }
}

// Compares the `elements` elements of one page at `new_bytes` and `staging`,
// adds an entry for each element that differs, and makes `staging` equal to
// `new_bytes`.
template <typename Element>
void EncodePage(const uint8_t* new_bytes, uint8_t* staging, size_t elements,
                EntryWriter& writer) {
  constexpr size_t kElementsPerWord = sizeof(uint64_t) / sizeof(Element);
  constexpr size_t kBlockElements = kBlockBytes / sizeof(Element);
  size_t elem_offset = 0;
  for (; elem_offset + kBlockElements <= elements;
       elem_offset += kBlockElements) {
    const size_t byte_offset = elem_offset * sizeof(Element);
    uint64_t new_words[kBlockWords];
    uint64_t old_words[kBlockWords];
    std::memcpy(new_words, new_bytes + byte_offset, kBlockBytes);
    std::memcpy(old_words, staging + byte_offset, kBlockBytes);
    uint64_t any_diff = 0;
    for (size_t i = 0; i < kBlockWords; ++i) {
      any_diff |= new_words[i] ^ old_words[i];
    }
    if (any_diff == 0) continue;
    for (size_t i = 0; i < kBlockWords; ++i) {
      const uint64_t diff = new_words[i] ^ old_words[i];
      if (diff == 0) continue;
      AddChangedElements<Element>(
          new_words[i], diff,
          static_cast<uint32_t>(elem_offset + i * kElementsPerWord), writer);
    }
    std::memcpy(staging + byte_offset, new_words, kBlockBytes);
  }
  for (; elem_offset < elements; ++elem_offset) {
    const size_t byte_offset = elem_offset * sizeof(Element);
    Element new_val;
    Element old_val;
    std::memcpy(&new_val, new_bytes + byte_offset, sizeof(Element));
    std::memcpy(&old_val, staging + byte_offset, sizeof(Element));
    if (new_val == old_val) continue;
    writer.Add<Element>(static_cast<uint32_t>(elem_offset), new_val);
    std::memcpy(staging + byte_offset, &new_val, sizeof(Element));
  }
}

// Returns true if the two byte ranges share any byte.
bool Overlap(absl::Span<const uint8_t> a, absl::Span<const uint8_t> b) {
  if (a.empty() || b.empty()) return false;
  const uintptr_t a_begin = reinterpret_cast<uintptr_t>(a.data());
  const uintptr_t b_begin = reinterpret_cast<uintptr_t>(b.data());
  return a_begin >= b_begin ? (a_begin - b_begin) < b.size()
                            : (b_begin - a_begin) < a.size();
}

}  // namespace

absl::StatusOr<EncodeResult> EncodeSegment(const SegmentLayout& layout,
                                           const EncodeOptions& options,
                                           absl::Span<const uint8_t> new_bytes,
                                           absl::Span<uint8_t> staging,
                                           absl::Span<uint32_t> segment) {
  const uint32_t element_size = layout.element_size();
  CHECK(element_size == 1 || element_size == 2);
  if (new_bytes.size() != layout.shard_bytes() ||
      staging.size() != layout.shard_bytes()) {
    return absl::InvalidArgumentError(
        absl::StrCat("delta encoder expects ", layout.shard_bytes(),
                     " bytes per shard, got ", new_bytes.size(), " new and ",
                     staging.size(), " staging"));
  }
  if (segment.size() != layout.total_words()) {
    return absl::InvalidArgumentError(
        absl::StrCat("delta encoder expects a segment of ",
                     layout.total_words(), " words, got ", segment.size()));
  }
  const absl::Span<const uint8_t> segment_bytes(
      reinterpret_cast<const uint8_t*>(segment.data()),
      segment.size() * sizeof(uint32_t));
  if (Overlap(new_bytes, staging) || Overlap(segment_bytes, new_bytes) ||
      Overlap(segment_bytes, staging)) {
    return absl::InvalidArgumentError(
        "delta encoder was given overlapping buffers");
  }

  const absl::Span<uint32_t> directory =
      segment.subspan(layout.directory_offset(), layout.num_pages());
  const absl::Span<uint32_t> entries =
      segment.subspan(layout.entries_offset(), layout.capacity());
  SegmentHeader header;
  header.new_generation = options.new_generation;

  if (!options.base_generation.has_value()) {
    std::memcpy(staging.data(), new_bytes.data(), new_bytes.size());
    header.status = SegmentStatus::kNoBase;
  } else {
    header.base_generation = *options.base_generation;
    EntryWriter writer(entries);
    const int page_bits = layout.page_bits();
    for (uint32_t page = 0; page < layout.num_pages(); ++page) {
      const size_t page_byte_begin = (size_t{page} << page_bits) * element_size;
      if (element_size == 1) {
        EncodePage<uint8_t>(new_bytes.data() + page_byte_begin,
                            staging.data() + page_byte_begin,
                            layout.PageElements(page), writer);
      } else {
        EncodePage<uint16_t>(new_bytes.data() + page_byte_begin,
                             staging.data() + page_byte_begin,
                             layout.PageElements(page), writer);
      }
      // Meaningless after an overflow; the directory is cleared below.
      directory[page] = static_cast<uint32_t>(
          std::min<uint64_t>(writer.changed(), entries.size()));
    }
    header.changed_elements = writer.changed();
    if (writer.overflowed()) {
      header.status = SegmentStatus::kOverflow;
    } else {
      header.status = SegmentStatus::kOk;
      header.entry_count = static_cast<uint32_t>(writer.changed());
    }
  }

  if (header.status != SegmentStatus::kOk) {
    std::fill(directory.begin(), directory.end(), 0);
  }
  if (options.fill_unused_entries) {
    std::fill(entries.begin() + header.entry_count, entries.end(),
              kUnusedEntryFill);
  }
  WriteSegmentHeader(layout, header, segment);

  EncodeResult result;
  result.status = header.status;
  result.entry_count = header.entry_count;
  result.changed_elements = header.changed_elements;
  return result;
}

}  // namespace tpu_raiden::weight_sync::delta

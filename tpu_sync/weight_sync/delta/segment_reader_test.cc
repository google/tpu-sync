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
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "tpu_sync/weight_sync/delta/segment_encoder.h"
#include "tpu_sync/weight_sync/delta/segment_format.h"
#include "tpu_sync/weight_sync/delta/segment_test_util.h"

namespace tpu_raiden::weight_sync::delta {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::Each;
using ::testing::HasSubstr;

constexpr uint64_t kPageElements = uint64_t{1} << 24;

// Builds a one-byte kOk segment directly from format rules without the encoder.
std::vector<uint32_t> BuildSegment(const SegmentLayout& layout,
                                   absl::Span<const ChangedByte> changes,
                                   uint64_t base_generation,
                                   uint64_t new_generation) {
  std::vector<uint32_t> segment(layout.total_words(), 0);
  size_t entry = 0;
  for (uint32_t page = 0; page < layout.num_pages(); ++page) {
    for (; entry < changes.size() && changes[entry].index >> 24 == page;
         ++entry) {
      segment[layout.entries_offset() + entry] =
          static_cast<uint32_t>(changes[entry].index & 0xFFFFFF) << 8 |
          changes[entry].value;
    }
    segment[layout.directory_offset() + page] = static_cast<uint32_t>(entry);
  }
  SegmentHeader header;
  header.status = SegmentStatus::kOk;
  header.base_generation = base_generation;
  header.new_generation = new_generation;
  header.entry_count = static_cast<uint32_t>(changes.size());
  header.changed_elements = changes.size();
  WriteSegmentHeader(layout, header, absl::MakeSpan(segment));
  return segment;
}

void FixCrc(const SegmentLayout& layout, absl::Span<uint32_t> segment) {
  segment[kHeaderWordCrc] = ComputeSegmentCrc(segment, layout.num_pages(),
                                              segment[kHeaderWordEntryCount]);
}

SegmentLayout SmallLayout() { return LayoutOrDie(1000, 8); }

std::vector<uint32_t> SmallSegment() {
  const ChangedByte changes[] = {{10, 0xA1}, {20, 0xA2}, {999, 0xA3}};
  return BuildSegment(SmallLayout(), changes, /*base_generation=*/7,
                      /*new_generation=*/8);
}

std::vector<uint32_t> Encode(const SegmentLayout& layout,
                             absl::Span<const uint8_t> old_bytes,
                             absl::Span<const uint8_t> new_bytes) {
  std::vector<uint8_t> staging(old_bytes.begin(), old_bytes.end());
  std::vector<uint32_t> segment(layout.total_words());
  CHECK_OK(EncodeSegment(layout, {.base_generation = 7, .new_generation = 8},
                         new_bytes, absl::MakeSpan(staging),
                         absl::MakeSpan(segment)));
  return segment;
}

void MapIdentityTwoByte(absl::Span<const uint64_t> source_indices,
                        absl::Span<uint64_t> positions) {
  for (size_t i = 0; i < source_indices.size(); ++i) {
    positions[i] = source_indices[i] * 2;
  }
}

TEST(ValidateSegmentTest, AcceptsAWellFormedSegmentAndReportsItsHeader) {
  const std::vector<uint32_t> segment = SmallSegment();

  TF_ASSERT_OK_AND_ASSIGN(const ValidatedSegment validated,
                       ValidateSegment(SmallLayout(), segment));

  EXPECT_EQ(validated.status(), SegmentStatus::kOk);
  EXPECT_EQ(validated.base_generation(), 7);
  EXPECT_EQ(validated.new_generation(), 8);
  EXPECT_EQ(validated.entry_count(), 3);
  EXPECT_EQ(validated.changed_elements(), 3);
  EXPECT_EQ(validated.layout().shard_elements(), 1000);
}

TEST(ValidateSegmentTest, ChecksGenerationsWhenAsked) {
  const std::vector<uint32_t> segment = SmallSegment();

  EXPECT_THAT(ValidateSegment(SmallLayout(), segment,
                              {.base_generation = 7, .new_generation = 8}),
              IsOk());
  EXPECT_THAT(
      ValidateSegment(SmallLayout(), segment, {.base_generation = 6}),
      StatusIs(absl::StatusCode::kFailedPrecondition, HasSubstr("based on")));
  EXPECT_THAT(
      ValidateSegment(SmallLayout(), segment, {.new_generation = 9}),
      StatusIs(absl::StatusCode::kFailedPrecondition, HasSubstr("produces")));
}

TEST(ValidateSegmentTest, RejectsHeaderAndLayoutMismatches) {
  const SegmentLayout layout = SmallLayout();
  struct Mutation {
    size_t word;
    uint32_t value;
    const char* substr;
  };
  const Mutation mutations[] = {
      {kHeaderWordMagic, kSegmentMagic ^ 1, "magic"},
      {kHeaderWordFormatVersion, 2, "format version"},
      {kHeaderWordCapacity, 9, "capacity"},
      {kHeaderWordNumPages, 2, "page count"},
      {kHeaderWordStatus, 3, "unknown status"},
  };
  for (const Mutation& m : mutations) {
    std::vector<uint32_t> segment = SmallSegment();
    segment[m.word] = m.value;
    FixCrc(layout, absl::MakeSpan(segment));
    EXPECT_THAT(ValidateSegment(layout, segment),
                StatusIs(absl::StatusCode::kDataLoss, HasSubstr(m.substr)))
        << "word=" << m.word << " substr=" << m.substr;
  }

  // Same segment length, so only header fields distinguish these layouts.
  const std::vector<uint32_t> segment = SmallSegment();
  EXPECT_THAT(
      ValidateSegment(LayoutOrDie(1001, 8), segment),
      StatusIs(absl::StatusCode::kDataLoss, HasSubstr("shard element count")));
  TF_ASSERT_OK_AND_ASSIGN(const SegmentLayout two_byte_layout,
                       SegmentLayout::Create(1000, 2, 8));
  EXPECT_THAT(ValidateSegment(two_byte_layout, segment),
              StatusIs(absl::StatusCode::kDataLoss, HasSubstr("element size")));

  // High 32 bits of 64-bit header fields (LoadU64).
  constexpr uint64_t kBigShard = (uint64_t{2} << 32) + 1000;
  constexpr uint64_t kBigBase = (uint64_t{3} << 32) + 7;
  constexpr uint64_t kBigNew = (uint64_t{4} << 32) + 8;
  const SegmentLayout big_layout = LayoutOrDie(kBigShard, 0);
  std::vector<uint32_t> big_seg =
      BuildSegment(big_layout, {}, kBigBase, kBigNew);
  TF_ASSERT_OK_AND_ASSIGN(const ValidatedSegment big_ok,
                       ValidateSegment(big_layout, big_seg,
                                       {.base_generation = kBigBase,
                                        .new_generation = kBigNew}));
  EXPECT_EQ(big_ok.base_generation(), kBigBase);
  EXPECT_EQ(big_ok.new_generation(), kBigNew);
  EXPECT_THAT(
      ValidateSegment(big_layout, big_seg,
                      {.base_generation = kBigBase ^ (uint64_t{1} << 32)}),
      StatusIs(absl::StatusCode::kFailedPrecondition, HasSubstr("based on")));
  EXPECT_THAT(
      ValidateSegment(big_layout, big_seg,
                      {.new_generation = kBigNew ^ (uint64_t{1} << 32)}),
      StatusIs(absl::StatusCode::kFailedPrecondition, HasSubstr("produces")));
  big_seg[kHeaderWordShardElements + 1] ^= 1;
  FixCrc(big_layout, absl::MakeSpan(big_seg));
  EXPECT_THAT(
      ValidateSegment(big_layout, big_seg),
      StatusIs(absl::StatusCode::kDataLoss, HasSubstr("shard element count")));
}

TEST(ValidateSegmentTest, RejectsEntryCountAboveCapacityAndMaxUint32) {
  for (const uint32_t bad_count : {9u, 0xFFFFFFFFu}) {
    std::vector<uint32_t> segment = SmallSegment();
    segment[kHeaderWordEntryCount] = bad_count;
    segment[kHeaderWordChangedElements] = bad_count;
    segment[SmallLayout().directory_offset()] = bad_count;
    EXPECT_THAT(ValidateSegment(SmallLayout(), segment),
                StatusIs(absl::StatusCode::kDataLoss,
                         HasSubstr("more than its capacity")))
        << "bad_count=" << bad_count;
  }
}

TEST(ValidateSegmentTest, RejectsMismatchedDirectoryAndChangedCounts) {
  for (const uint32_t count : {2u, 4u}) {
    std::vector<uint32_t> segment = SmallSegment();
    segment[kHeaderWordEntryCount] = count;
    segment[kHeaderWordChangedElements] = count;
    FixCrc(SmallLayout(), absl::MakeSpan(segment));
    EXPECT_THAT(ValidateSegment(SmallLayout(), segment),
                StatusIs(absl::StatusCode::kDataLoss, HasSubstr("directory")))
        << "count=" << count;
  }

  std::vector<uint32_t> changed = SmallSegment();
  changed[kHeaderWordChangedElements] = 4;
  FixCrc(SmallLayout(), absl::MakeSpan(changed));
  EXPECT_THAT(
      ValidateSegment(SmallLayout(), changed),
      StatusIs(absl::StatusCode::kDataLoss, HasSubstr("changed elements")));
}

TEST(ValidateSegmentTest, RejectsBitFlipsAnywhereInCoveredWords) {
  const SegmentLayout layout = SmallLayout();
  const std::vector<uint32_t> segment = SmallSegment();
  const size_t covered_words = layout.entries_offset() + 3;

  for (const int bit : {0, 7, 8, 31}) {
    std::vector<uint32_t> corrupted = segment;
    corrupted[kHeaderWordCrc] ^= uint32_t{1} << bit;
    EXPECT_THAT(ValidateSegment(layout, corrupted),
                StatusIs(absl::StatusCode::kDataLoss, HasSubstr("CRC")))
        << "crc bit=" << bit;
  }
  for (size_t word = 0; word < covered_words; ++word) {
    if (word == kHeaderWordCrc) continue;
    for (const int bit : {0, 7, 8, 31}) {
      std::vector<uint32_t> corrupted = segment;
      corrupted[word] ^= uint32_t{1} << bit;
      EXPECT_THAT(ValidateSegment(layout, corrupted),
                  StatusIs(absl::StatusCode::kDataLoss))
          << "word=" << word << " bit=" << bit;
    }
  }
}

TEST(ValidateSegmentTest, RejectsNonAscendingAndDuplicateEntries) {
  const SegmentLayout layout = SmallLayout();
  std::vector<uint32_t> swapped = SmallSegment();
  std::swap(swapped[layout.entries_offset()],
            swapped[layout.entries_offset() + 1]);
  FixCrc(layout, absl::MakeSpan(swapped));
  EXPECT_THAT(
      ValidateSegment(layout, swapped),
      StatusIs(absl::StatusCode::kDataLoss, HasSubstr("strictly ascending")));

  std::vector<uint32_t> duplicate = SmallSegment();
  duplicate[layout.entries_offset() + 1] = 10 << 8 | 0xEE;
  FixCrc(layout, absl::MakeSpan(duplicate));
  EXPECT_THAT(
      ValidateSegment(layout, duplicate),
      StatusIs(absl::StatusCode::kDataLoss, HasSubstr("strictly ascending")));
}

TEST(ValidateSegmentTest, RejectsOutOfRangeOffsetsAndTwoByteOffsets) {
  const SegmentLayout layout = SmallLayout();
  std::vector<uint32_t> segment = SmallSegment();
  segment[layout.entries_offset() + 2] = 1000 << 8 | 0xA3;
  FixCrc(layout, absl::MakeSpan(segment));
  EXPECT_THAT(ValidateSegment(layout, segment),
              StatusIs(absl::StatusCode::kDataLoss, HasSubstr("outside")));

  // Partial last page for 1-byte layout.
  const SegmentLayout multi = LayoutOrDie(kPageElements + 100, 4);
  const ChangedByte in_range[] = {{5, 1}, {kPageElements + 99, 2}};
  const std::vector<uint32_t> valid = BuildSegment(multi, in_range, 7, 8);
  std::vector<uint32_t> corrupted = valid;
  corrupted[multi.entries_offset() + 1] = 100 << 8 | 2;
  FixCrc(multi, absl::MakeSpan(corrupted));
  EXPECT_THAT(ValidateSegment(multi, valid), IsOk());
  EXPECT_THAT(ValidateSegment(multi, corrupted),
              StatusIs(absl::StatusCode::kDataLoss, HasSubstr("outside")));

  // 2-byte layout out-of-range offset (uses 16-bit value shift).
  TF_ASSERT_OK_AND_ASSIGN(const SegmentLayout layout_2b,
                       SegmentLayout::Create(50, /*element_size=*/2, 4));
  std::vector<uint8_t> old_2b(100, 0);
  std::vector<uint8_t> new_2b(100, 0);
  new_2b[0] = 0x12;
  std::vector<uint32_t> seg_2b = Encode(layout_2b, old_2b, new_2b);
  seg_2b[layout_2b.entries_offset()] = (50u << 16) | 0x0012u;
  FixCrc(layout_2b, absl::MakeSpan(seg_2b));
  EXPECT_THAT(ValidateSegment(layout_2b, seg_2b),
              StatusIs(absl::StatusCode::kDataLoss, HasSubstr("outside")));
}

TEST(ValidateSegmentTest, RejectsDirectoryThatDecreases) {
  const SegmentLayout layout = LayoutOrDie(2 * kPageElements + 100, 4);
  const ChangedByte changes[] = {
      {5, 1}, {kPageElements + 5, 2}, {2 * kPageElements + 5, 3}};
  std::vector<uint32_t> segment = BuildSegment(layout, changes, 7, 8);
  ASSERT_THAT(ValidateSegment(layout, segment), IsOk());
  segment[layout.directory_offset() + 1] = 0;
  FixCrc(layout, absl::MakeSpan(segment));

  EXPECT_THAT(ValidateSegment(layout, segment),
              StatusIs(absl::StatusCode::kDataLoss, HasSubstr("directory")));
}

TEST(ValidateSegmentTest, AcceptsOverflowAndNoBaseSegments) {
  const SegmentLayout layout = LayoutOrDie(100, 2);
  std::vector<uint8_t> staging(100, 0);
  const std::vector<uint8_t> new_bytes(100, 1);
  std::vector<uint32_t> overflow_segment(layout.total_words());
  ASSERT_OK(EncodeSegment(layout, {.base_generation = 7, .new_generation = 8},
                          new_bytes, absl::MakeSpan(staging),
                          absl::MakeSpan(overflow_segment)));
  std::vector<uint32_t> no_base_segment(layout.total_words());
  ASSERT_OK(EncodeSegment(layout, {.new_generation = 8}, new_bytes,
                          absl::MakeSpan(staging),
                          absl::MakeSpan(no_base_segment)));

  // A base generation is ignored for non-kOk segments, while new_generation is
  // still enforced.
  TF_ASSERT_OK_AND_ASSIGN(
      const ValidatedSegment overflow,
      ValidateSegment(layout, overflow_segment,
                      {.base_generation = 999, .new_generation = 8}));
  TF_ASSERT_OK_AND_ASSIGN(
      const ValidatedSegment no_base,
      ValidateSegment(layout, no_base_segment,
                      {.base_generation = 7, .new_generation = 8}));
  EXPECT_THAT(
      ValidateSegment(layout, overflow_segment, {.new_generation = 9}),
      StatusIs(absl::StatusCode::kFailedPrecondition, HasSubstr("produces")));
  EXPECT_THAT(
      ValidateSegment(layout, no_base_segment, {.new_generation = 9}),
      StatusIs(absl::StatusCode::kFailedPrecondition, HasSubstr("produces")));

  EXPECT_EQ(overflow.status(), SegmentStatus::kOverflow);
  EXPECT_EQ(overflow.changed_elements(), 100);
  EXPECT_EQ(overflow.entry_count(), 0);
  EXPECT_EQ(no_base.status(), SegmentStatus::kNoBase);
  EXPECT_EQ(no_base.new_generation(), 8);
}

TEST(ValidateSegmentTest, RejectsNonOkSegmentsWithImpossibleCounts) {
  const SegmentLayout layout = SmallLayout();
  // OVERFLOW below/at capacity (8) or above shard_elements (1000).
  for (const uint64_t bad_changed :
       {uint64_t{8}, uint64_t{1001}, std::numeric_limits<uint64_t>::max()}) {
    std::vector<uint32_t> overflow = BuildSegment(layout, {}, 7, 8);
    overflow[kHeaderWordStatus] = 1;
    overflow[kHeaderWordChangedElements] = static_cast<uint32_t>(bad_changed);
    overflow[kHeaderWordChangedElements + 1] =
        static_cast<uint32_t>(bad_changed >> 32);
    FixCrc(layout, absl::MakeSpan(overflow));
    EXPECT_THAT(ValidateSegment(layout, overflow),
                StatusIs(absl::StatusCode::kDataLoss, HasSubstr("OVERFLOW")))
        << "bad_changed=" << bad_changed;
  }
  // OVERFLOW with valid changed_elements but non-zero entry_count.
  {
    std::vector<uint32_t> overflow = SmallSegment();
    overflow[kHeaderWordStatus] = 1;
    overflow[kHeaderWordChangedElements] = 100;
    FixCrc(layout, absl::MakeSpan(overflow));
    EXPECT_THAT(ValidateSegment(layout, overflow),
                StatusIs(absl::StatusCode::kDataLoss, HasSubstr("OVERFLOW")));
  }

  // NO_BASE with non-zero entry_count alone or changed_elements alone.
  for (const auto& [entries, changed] :
       std::vector<std::pair<uint32_t, uint32_t>>{{3, 0}, {0, 1}}) {
    std::vector<uint32_t> no_base =
        entries == 0 ? BuildSegment(layout, {}, 7, 8) : SmallSegment();
    no_base[kHeaderWordStatus] = 2;
    no_base[kHeaderWordEntryCount] = entries;
    no_base[kHeaderWordChangedElements] = changed;
    FixCrc(layout, absl::MakeSpan(no_base));
    EXPECT_THAT(ValidateSegment(layout, no_base),
                StatusIs(absl::StatusCode::kDataLoss, HasSubstr("NO_BASE")))
        << "entries=" << entries << " changed=" << changed;
  }
}

TEST(ValidateSegmentTest, HandlesTrailingWordsShortPrefixAndInvalidSpans) {
  const SegmentLayout layout = SmallLayout();
  std::vector<uint32_t> segment = SmallSegment();
  for (size_t word = layout.entries_offset() + 3; word < segment.size();
       ++word) {
    segment[word] = 0xDEADBEEF;
  }
  const absl::Span<const uint32_t> all = segment;

  EXPECT_THAT(ValidateSegment(layout, all), IsOk());
  EXPECT_THAT(ValidateSegment(layout, all.first(layout.entries_offset() + 3)),
              IsOk());
  EXPECT_THAT(ValidateSegment(layout, all.first(layout.entries_offset() + 2)),
              StatusIs(absl::StatusCode::kDataLoss, HasSubstr("truncated")));
  EXPECT_THAT(ValidateSegment(layout, all.first(0)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ValidateSegment(layout, all.first(layout.entries_offset() - 1)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  segment.push_back(0);
  EXPECT_THAT(ValidateSegment(layout, segment),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ApplySegmentTest, RandomRoundTripReproducesNewBytesAndIsIdempotent) {
  struct Case {
    size_t shard_bytes;
    size_t changes;
  };
  const Case cases[] = {{1, 1},          {8, 8},      {65, 2},
                        {1000, 10},      {4099, 400}, {100'003, 190},
                        {50'000, 50'000}};
  for (const Case& test_case : cases) {
    SCOPED_TRACE(absl::StrCat("shard_bytes=", test_case.shard_bytes,
                              " changes=", test_case.changes));
    const SegmentLayout layout =
        LayoutOrDie(test_case.shard_bytes, test_case.changes);
    const std::vector<uint8_t> old_bytes =
        RandomBytes(test_case.shard_bytes, /*seed=*/1);
    const std::vector<uint8_t> new_bytes =
        WithRandomChanges(old_bytes, test_case.changes, /*seed=*/2);
    const std::vector<uint32_t> segment = Encode(layout, old_bytes, new_bytes);
    std::vector<uint8_t> destination = old_bytes;

    TF_ASSERT_OK_AND_ASSIGN(const ValidatedSegment validated,
                         ValidateSegment(layout, segment));
    TF_ASSERT_OK_AND_ASSIGN(
        const ApplyResult result,
        ApplySegment(validated, absl::MakeSpan(destination), MapIdentity));
    EXPECT_EQ(result.applied_elements, test_case.changes);
    EXPECT_EQ(result.skipped_elements, 0);
    EXPECT_EQ(destination, new_bytes);

    // Re-applying is idempotent.
    ASSERT_OK(
        ApplySegment(validated, absl::MakeSpan(destination), MapIdentity));
    EXPECT_EQ(destination, new_bytes);
  }
}

TEST(ApplySegmentTest, OneByteMultiPageBoundariesAndAllOnesEntry) {
  const uint64_t shard_bytes = 2 * kPageElements + 17;
  const SegmentLayout layout = LayoutOrDie(shard_bytes, 16);
  // kPageElements - 1 set to 0xFF encodes as the all-ones word 0xFFFFFFFF.
  const ChangedByte changes[] = {
      {0, 0x01},
      {kPageElements - 1, 0xFF},
      {kPageElements, 0x02},
      {2 * kPageElements - 1, 0x03},
      {2 * kPageElements, 0x04},
      {shard_bytes - 1, 0x05},
  };
  const std::vector<uint32_t> segment = BuildSegment(layout, changes, 7, 8);
  ASSERT_EQ(segment[layout.entries_offset() + 1], 0xFFFFFFFFu);

  std::vector<uint8_t> destination(shard_bytes, 0);
  TF_ASSERT_OK_AND_ASSIGN(const ValidatedSegment validated,
                       ValidateSegment(layout, segment));
  TF_ASSERT_OK_AND_ASSIGN(
      const ApplyResult result,
      ApplySegment(validated, absl::MakeSpan(destination), MapIdentity));

  EXPECT_EQ(result.applied_elements, 6);
  for (const ChangedByte& c : changes) {
    EXPECT_EQ(destination[c.index], c.value);
  }
  EXPECT_EQ(destination[kPageElements - 2], 0);
}

TEST(ApplySegmentTest, ZeroChangesLeavesDestinationAlone) {
  const SegmentLayout layout = LayoutOrDie(1000, 4);
  const std::vector<uint8_t> bytes = RandomBytes(1000, /*seed=*/1);
  const std::vector<uint32_t> segment = Encode(layout, bytes, bytes);
  std::vector<uint8_t> destination = bytes;

  TF_ASSERT_OK_AND_ASSIGN(const ValidatedSegment validated,
                       ValidateSegment(layout, segment));
  TF_ASSERT_OK_AND_ASSIGN(
      const ApplyResult result,
      ApplySegment(validated, absl::MakeSpan(destination), MapIdentity));

  EXPECT_EQ(result.applied_elements, 0);
  EXPECT_EQ(destination, bytes);
}

TEST(ApplySegmentTest, WritesAtMappedPositionsAndSkipsWhenTold) {
  const SegmentLayout layout = LayoutOrDie(100, 8);
  const ChangedByte changes[] = {{3, 0x33}, {4, 0x44}, {50, 0x55}, {99, 0x99}};
  const std::vector<uint32_t> segment = BuildSegment(layout, changes, 7, 8);
  std::vector<uint8_t> destination(50, 0);
  auto reversed_first_half = [](absl::Span<const uint64_t> source_indices,
                                absl::Span<uint64_t> positions) {
    for (size_t i = 0; i < source_indices.size(); ++i) {
      positions[i] =
          source_indices[i] < 50 ? 49 - source_indices[i] : kSkipElement;
    }
  };

  TF_ASSERT_OK_AND_ASSIGN(const ValidatedSegment validated,
                       ValidateSegment(layout, segment));
  TF_ASSERT_OK_AND_ASSIGN(const ApplyResult result,
                       ApplySegment(validated, absl::MakeSpan(destination),
                                    reversed_first_half));

  EXPECT_EQ(result.applied_elements, 2);
  EXPECT_EQ(result.skipped_elements, 2);
  std::vector<uint8_t> expected(50, 0);
  expected[46] = 0x33;
  expected[45] = 0x44;
  EXPECT_EQ(destination, expected);
}

TEST(ApplySegmentTest, PassesAscendingIndicesInBoundedBatches) {
  // 2-page 2-byte shard (~141 KB) with > 2 * kMaxMapBatch entries across pages.
  constexpr uint64_t kElements = 65'536 + 5'000;
  constexpr size_t kChanges = 10'000;
  TF_ASSERT_OK_AND_ASSIGN(
      const SegmentLayout layout,
      SegmentLayout::Create(kElements, /*element_size=*/2, kChanges));
  const std::vector<uint8_t> old_bytes(kElements * 2, 0);
  std::vector<uint8_t> new_bytes = old_bytes;
  std::vector<uint64_t> expected_indices;
  expected_indices.reserve(kChanges);
  for (size_t i = 0; i < kChanges; ++i) {
    const uint64_t elem = i * 7;
    expected_indices.push_back(elem);
    new_bytes[elem * 2] = static_cast<uint8_t>((i & 0xFF) | 1);
  }
  const std::vector<uint32_t> segment = Encode(layout, old_bytes, new_bytes);
  std::vector<uint8_t> destination = old_bytes;
  std::vector<uint64_t> seen_indices;
  size_t largest_batch = 0;
  size_t batch_calls = 0;
  bool sizes_match = true;
  auto recording_mapper = [&](absl::Span<const uint64_t> source_indices,
                              absl::Span<uint64_t> positions) {
    ++batch_calls;
    sizes_match = sizes_match && source_indices.size() == positions.size();
    largest_batch = std::max(largest_batch, source_indices.size());
    seen_indices.insert(seen_indices.end(), source_indices.begin(),
                        source_indices.end());
    MapIdentityTwoByte(source_indices, positions);
  };

  TF_ASSERT_OK_AND_ASSIGN(const ValidatedSegment validated,
                       ValidateSegment(layout, segment));
  ASSERT_OK(
      ApplySegment(validated, absl::MakeSpan(destination), recording_mapper));

  EXPECT_TRUE(sizes_match);
  EXPECT_GT(batch_calls, 2);
  EXPECT_LE(largest_batch, kMaxMapBatch);
  EXPECT_EQ(seen_indices, expected_indices);
  EXPECT_EQ(destination, new_bytes);
}

TEST(ApplySegmentTest, RejectsOutOfBoundsAndHugePositionsWithoutOverwriting) {
  const SegmentLayout layout = LayoutOrDie(100, 8);
  // Position 50 hits the exact destination.size() boundary for 1-byte writes.
  const ChangedByte changes[] = {{3, 0x33}, {50, 0x55}, {99, 0x99}};
  const std::vector<uint32_t> segment = BuildSegment(layout, changes, 7, 8);
  TF_ASSERT_OK_AND_ASSIGN(const ValidatedSegment validated,
                       ValidateSegment(layout, segment));

  // Middle 50 bytes of a 150-byte buffer; guard bands must remain untouched.
  std::vector<uint8_t> buffer(150, 0xCC);
  const absl::Span<uint8_t> destination =
      absl::MakeSpan(buffer).subspan(50, 50);
  EXPECT_THAT(ApplySegment(validated, destination, MapIdentity),
              StatusIs(absl::StatusCode::kOutOfRange));
  EXPECT_THAT(absl::MakeConstSpan(buffer).first(50), Each(0xCC));
  EXPECT_THAT(absl::MakeConstSpan(buffer).last(50), Each(0xCC));

  // Huge position just below kSkipElement must not be treated as skip.
  std::vector<uint8_t> clean_dest(100, 0);
  auto almost_skip = [](absl::Span<const uint64_t>,
                        absl::Span<uint64_t> positions) {
    for (uint64_t& p : positions) p = kSkipElement - 1;
  };
  EXPECT_THAT(ApplySegment(validated, absl::MakeSpan(clean_dest), almost_skip),
              StatusIs(absl::StatusCode::kOutOfRange));
  EXPECT_THAT(clean_dest, Each(0));

  // All entries skipped succeeds even with an empty destination span.
  auto skip_all = [](absl::Span<const uint64_t>,
                     absl::Span<uint64_t> positions) {
    for (uint64_t& p : positions) p = kSkipElement;
  };
  TF_ASSERT_OK_AND_ASSIGN(
      const ApplyResult skipped,
      ApplySegment(validated, absl::Span<uint8_t>(), skip_all));
  EXPECT_EQ(skipped.applied_elements, 0);
  EXPECT_EQ(skipped.skipped_elements, 3);

  // Overlapping destination and segment entries is rejected without writing.
  std::vector<uint32_t> aliased_segment = segment;
  TF_ASSERT_OK_AND_ASSIGN(const ValidatedSegment aliased_validated,
                       ValidateSegment(layout, aliased_segment));
  const absl::Span<uint8_t> aliased_dest(
      reinterpret_cast<uint8_t*>(aliased_segment.data() +
                                 layout.entries_offset()),
      3 * sizeof(uint32_t));
  EXPECT_THAT(ApplySegment(aliased_validated, aliased_dest, MapIdentity),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_EQ(aliased_segment, segment);
}

TEST(ApplySegmentTest, RefusesSegmentsThatAreNotOk) {
  const SegmentLayout layout = LayoutOrDie(100, 2);
  std::vector<uint8_t> staging(100, 0);
  const std::vector<uint8_t> new_bytes(100, 1);
  std::vector<uint32_t> overflow_segment(layout.total_words());
  ASSERT_OK(EncodeSegment(layout, {.base_generation = 7}, new_bytes,
                          absl::MakeSpan(staging),
                          absl::MakeSpan(overflow_segment)));
  std::vector<uint32_t> no_base_segment(layout.total_words());
  ASSERT_OK(EncodeSegment(layout, {}, new_bytes, absl::MakeSpan(staging),
                          absl::MakeSpan(no_base_segment)));
  std::vector<uint8_t> destination(100, 0);

  TF_ASSERT_OK_AND_ASSIGN(const ValidatedSegment overflow,
                       ValidateSegment(layout, overflow_segment));
  TF_ASSERT_OK_AND_ASSIGN(const ValidatedSegment no_base,
                       ValidateSegment(layout, no_base_segment));

  EXPECT_THAT(
      ApplySegment(overflow, absl::MakeSpan(destination), MapIdentity),
      StatusIs(absl::StatusCode::kFailedPrecondition, HasSubstr("OVERFLOW")));
  EXPECT_THAT(
      ApplySegment(no_base, absl::MakeSpan(destination), MapIdentity),
      StatusIs(absl::StatusCode::kFailedPrecondition, HasSubstr("NO_BASE")));
  EXPECT_THAT(destination, Each(0));
}

TEST(ApplySegmentTest, DetectsEntriesMutatedOrReorderedAfterValidation) {
  const SegmentLayout layout = SmallLayout();
  {
    std::vector<uint32_t> segment = SmallSegment();
    std::vector<uint8_t> buffer(1200, 0xCC);
    TF_ASSERT_OK_AND_ASSIGN(const ValidatedSegment validated,
                         ValidateSegment(layout, segment));
    segment[layout.entries_offset() + 2] = 1100 << 8 | 0xA3;
    EXPECT_THAT(ApplySegment(validated, absl::MakeSpan(buffer).first(1000),
                             MapIdentity),
                StatusIs(absl::StatusCode::kDataLoss));
    EXPECT_THAT(absl::MakeConstSpan(buffer).last(200), Each(0xCC));
  }
  {
    std::vector<uint32_t> segment = SmallSegment();
    std::vector<uint8_t> destination(1000, 0);
    TF_ASSERT_OK_AND_ASSIGN(const ValidatedSegment validated,
                         ValidateSegment(layout, segment));
    std::swap(segment[layout.entries_offset()],
              segment[layout.entries_offset() + 1]);
    bool mapper_called = false;
    auto recording = [&](absl::Span<const uint64_t> src,
                         absl::Span<uint64_t> pos) {
      mapper_called = true;
      MapIdentity(src, pos);
    };
    EXPECT_THAT(ApplySegment(validated, absl::MakeSpan(destination), recording),
                StatusIs(absl::StatusCode::kDataLoss));
    EXPECT_FALSE(mapper_called);
  }
  {
    std::vector<uint32_t> segment = SmallSegment();
    std::vector<uint8_t> destination(1000, 0);
    TF_ASSERT_OK_AND_ASSIGN(const ValidatedSegment validated,
                         ValidateSegment(layout, segment));
    // Duplicate offset (offset == previous_offset).
    segment[layout.entries_offset() + 1] = 10 << 8 | 0xEE;
    EXPECT_THAT(
        ApplySegment(validated, absl::MakeSpan(destination), MapIdentity),
        StatusIs(absl::StatusCode::kDataLoss));
    EXPECT_THAT(destination, Each(0));
  }
}

TEST(ApplySegmentTest, TwoByteMultiPageRoundTripIdempotentAndAllOnes) {
  constexpr uint64_t kElements = 2 * 65'536 + 19;
  TF_ASSERT_OK_AND_ASSIGN(
      const SegmentLayout layout,
      SegmentLayout::Create(kElements, /*element_size=*/2, 32));
  const std::vector<uint8_t> old_bytes =
      RandomBytes(kElements * 2, /*seed=*/71);
  std::vector<uint8_t> new_bytes = old_bytes;
  auto set_u16 = [&](uint64_t elem, uint16_t val) {
    new_bytes[elem * 2] = static_cast<uint8_t>(val & 0xFF);
    new_bytes[elem * 2 + 1] = static_cast<uint8_t>(val >> 8);
  };
  // 0xFFFF at in-page offset 65535 encodes as the all-ones word 0xFFFFFFFF.
  set_u16(0, 0x1234);
  set_u16(65'535, 0xFFFF);
  set_u16(65'536, 0x0000);
  set_u16(2 * 65'536 - 1, 0xABCD);
  set_u16(2 * 65'536, 0xDEAD);
  set_u16(kElements - 1, 0xBEEF);

  std::vector<uint8_t> staging = old_bytes;
  std::vector<uint32_t> segment(layout.total_words(), 0);
  TF_ASSERT_OK_AND_ASSIGN(
      const EncodeResult encoded,
      EncodeSegment(layout, {.base_generation = 10, .new_generation = 11},
                    new_bytes, absl::MakeSpan(staging),
                    absl::MakeSpan(segment)));
  ASSERT_EQ(encoded.status, SegmentStatus::kOk);
  ASSERT_EQ(encoded.entry_count, 6);

  std::vector<uint8_t> destination = old_bytes;
  TF_ASSERT_OK_AND_ASSIGN(
      const ValidatedSegment validated,
      ValidateSegment(layout, segment,
                      {.base_generation = 10, .new_generation = 11}));
  TF_ASSERT_OK_AND_ASSIGN(
      const ApplyResult first,
      ApplySegment(validated, absl::MakeSpan(destination), MapIdentityTwoByte));
  EXPECT_EQ(first.applied_elements, 6);
  EXPECT_EQ(first.skipped_elements, 0);
  EXPECT_EQ(destination, new_bytes);

  ASSERT_OK(
      ApplySegment(validated, absl::MakeSpan(destination), MapIdentityTwoByte));
  EXPECT_EQ(destination, new_bytes);
}

TEST(ApplySegmentTest, TwoByteRejectsOffByOneAndHugePositions) {
  TF_ASSERT_OK_AND_ASSIGN(const SegmentLayout layout,
                       SegmentLayout::Create(50, /*element_size=*/2, 4));
  std::vector<uint8_t> old_bytes(100, 0);
  std::vector<uint8_t> new_bytes = old_bytes;
  new_bytes[0] = 0x34;
  new_bytes[1] = 0x12;
  const std::vector<uint32_t> segment = Encode(layout, old_bytes, new_bytes);
  TF_ASSERT_OK_AND_ASSIGN(const ValidatedSegment validated,
                       ValidateSegment(layout, segment));

  // Position 99 in a 100-byte destination leaves only 1 byte; kSkipElement - 1
  // must not wrap around when checking 2 bytes.
  std::vector<uint8_t> buffer(102, 0xCC);
  const absl::Span<uint8_t> dest = absl::MakeSpan(buffer).first(100);
  for (const uint64_t bad_pos : {uint64_t{99}, kSkipElement - 1}) {
    auto mapper = [bad_pos](absl::Span<const uint64_t>,
                            absl::Span<uint64_t> positions) {
      for (uint64_t& p : positions) p = bad_pos;
    };
    EXPECT_THAT(ApplySegment(validated, dest, mapper),
                StatusIs(absl::StatusCode::kOutOfRange))
        << "bad_pos=" << bad_pos;
  }
  EXPECT_THAT(buffer, Each(0xCC));
}

TEST(ApplySegmentTest, MultiPageWithEmptyLeadingAndMiddlePages) {
  constexpr uint64_t kElements = 2 * 65'536 + 10;
  const SegmentLayout layout = LayoutOrDie(kElements, 8, /*element_size=*/2);
  const std::vector<uint8_t> old_bytes(kElements * 2, 0);
  std::vector<uint8_t> new_bytes = old_bytes;
  // Empty page 1 (middle) in a 3-page layout.
  new_bytes[5 * 2] = 0x11;
  new_bytes[5 * 2 + 1] = 0x22;
  new_bytes[(2 * 65'536 + 7) * 2] = 0x33;
  new_bytes[(2 * 65'536 + 7) * 2 + 1] = 0x44;
  const std::vector<uint32_t> seg_mid = Encode(layout, old_bytes, new_bytes);
  std::vector<uint8_t> dest = old_bytes;
  TF_ASSERT_OK_AND_ASSIGN(const ValidatedSegment validated_mid,
                       ValidateSegment(layout, seg_mid));
  TF_ASSERT_OK_AND_ASSIGN(
      const ApplyResult res_mid,
      ApplySegment(validated_mid, absl::MakeSpan(dest), MapIdentityTwoByte));
  EXPECT_EQ(res_mid.applied_elements, 2);
  EXPECT_EQ(dest, new_bytes);

  // Empty pages 0 and 1 (leading pages empty).
  std::vector<uint8_t> tail_bytes = old_bytes;
  tail_bytes[(2 * 65'536 + 2) * 2] = 0x55;
  const std::vector<uint32_t> seg_tail = Encode(layout, old_bytes, tail_bytes);
  dest = old_bytes;
  TF_ASSERT_OK_AND_ASSIGN(const ValidatedSegment validated_tail,
                       ValidateSegment(layout, seg_tail));
  TF_ASSERT_OK_AND_ASSIGN(
      const ApplyResult res_tail,
      ApplySegment(validated_tail, absl::MakeSpan(dest), MapIdentityTwoByte));
  EXPECT_EQ(res_tail.applied_elements, 1);
  EXPECT_EQ(dest, tail_bytes);
}

TEST(ApplySegmentPacked4BitTest, UpdatesSharedAndContiguousBytesIdempotently) {
  const SegmentLayout layout = LayoutOrDie(4, 4, /*element_size=*/1);
  const std::vector<uint8_t> old_bytes = {0x12, 0x34, 0x56, 0x78};
  const std::vector<uint8_t> new_bytes = {0xAB, 0x34, 0xCD, 0x9E};
  const std::vector<uint32_t> segment = Encode(layout, old_bytes, new_bytes);
  TF_ASSERT_OK_AND_ASSIGN(const ValidatedSegment validated,
                       ValidateSegment(layout, segment));

  // Byte 0 holds (elem0.low, elem2.low); byte 1 holds (elem0.high, elem2.high).
  // Byte 2 receives elem3 via contiguous-pair fast path (nibbles 4, 5).
  // Byte 3 holds untouched nibbles (0xE, 0xF).
  std::vector<uint8_t> destination = {0x00, 0x00, 0x00, 0xEF};
  auto mapper = [](absl::Span<const uint64_t> nibble_indices,
                   absl::Span<uint64_t> positions) {
    for (size_t i = 0; i < nibble_indices.size(); ++i) {
      switch (nibble_indices[i]) {
        case 0:
          positions[i] = 0;  // byte 0 low
          break;
        case 1:
          positions[i] = 2;  // byte 1 low
          break;
        case 4:
          positions[i] = 1;  // byte 0 high
          break;
        case 5:
          positions[i] = 3;  // byte 1 high
          break;
        case 6:
          positions[i] = 4;  // byte 2 low
          break;
        case 7:
          positions[i] = 5;  // byte 2 high
          break;
        default:
          positions[i] = kSkipElement;
          break;
      }
    }
  };
  TF_ASSERT_OK_AND_ASSIGN(
      const ApplyResult first,
      ApplySegment(validated, absl::MakeSpan(destination), mapper,
                   ApplyMode::kPacked4BitNibbles));
  EXPECT_EQ(first.applied_elements, 3);
  EXPECT_EQ(first.skipped_elements, 0);
  EXPECT_THAT(destination, testing::ElementsAre(0xDB, 0xCA, 0x9E, 0xEF));

  TF_ASSERT_OK_AND_ASSIGN(
      const ApplyResult second,
      ApplySegment(validated, absl::MakeSpan(destination), mapper,
                   ApplyMode::kPacked4BitNibbles));
  EXPECT_EQ(second.applied_elements, 3);
  EXPECT_THAT(destination, testing::ElementsAre(0xDB, 0xCA, 0x9E, 0xEF));
}

TEST(ApplySegmentPacked4BitTest, RejectsInvalidMappingsAndTwoByteSegments) {
  const SegmentLayout layout1 = LayoutOrDie(4, 4, /*element_size=*/1);
  const std::vector<uint8_t> old1 = {0, 0, 0, 0};
  const std::vector<uint8_t> new1 = {0xAB, 0, 0, 0};
  const std::vector<uint32_t> seg1 = Encode(layout1, old1, new1);
  TF_ASSERT_OK_AND_ASSIGN(const ValidatedSegment val1,
                       ValidateSegment(layout1, seg1));

  std::vector<uint8_t> dest(2, 0x55);
  EXPECT_THAT(
      ApplySegment(
          val1, absl::MakeSpan(dest),
          [](absl::Span<const uint64_t>, absl::Span<uint64_t> pos) {
            pos[0] = kSkipElement;
            pos[1] = 0;
          },
          ApplyMode::kPacked4BitNibbles),
      StatusIs(absl::StatusCode::kInvalidArgument));
  for (const uint64_t bad_nib : {uint64_t{4}, kSkipElement - 1}) {
    EXPECT_THAT(
        ApplySegment(
            val1, absl::MakeSpan(dest),
            [bad_nib](absl::Span<const uint64_t>, absl::Span<uint64_t> pos) {
              pos[0] = 0;
              pos[1] = bad_nib;
            },
            ApplyMode::kPacked4BitNibbles),
        StatusIs(absl::StatusCode::kOutOfRange));
  }
  EXPECT_THAT(dest, Each(0x55));

  const SegmentLayout layout2 = LayoutOrDie(4, 4, /*element_size=*/2);
  const std::vector<uint8_t> old2(8, 0);
  std::vector<uint8_t> new2 = old2;
  new2[0] = 1;
  const std::vector<uint32_t> seg2 = Encode(layout2, old2, new2);
  TF_ASSERT_OK_AND_ASSIGN(const ValidatedSegment val2,
                       ValidateSegment(layout2, seg2));
  EXPECT_THAT(
      ApplySegment(
          val2, absl::MakeSpan(dest),
          [](absl::Span<const uint64_t>, absl::Span<uint64_t>) {},
          ApplyMode::kPacked4BitNibbles),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace tpu_raiden::weight_sync::delta

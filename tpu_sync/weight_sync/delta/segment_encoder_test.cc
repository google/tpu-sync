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

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "tpu_sync/weight_sync/delta/segment_format.h"
#include "tpu_sync/weight_sync/delta/segment_test_util.h"

namespace tpu_raiden::weight_sync::delta {
namespace {

using ::absl_testing::StatusIs;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::IsEmpty;

constexpr uint64_t kPageElements = uint64_t{1} << 24;

std::vector<uint32_t> Directory(const SegmentLayout& layout,
                                absl::Span<const uint32_t> segment) {
  const absl::Span<const uint32_t> directory =
      segment.subspan(layout.directory_offset(), layout.num_pages());
  return std::vector<uint32_t>(directory.begin(), directory.end());
}

// Reads a one-byte kOk segment directly through its directory as an independent
// reference decoder for encoder tests.
std::vector<ChangedByte> ReadEntries(const SegmentLayout& layout,
                                     absl::Span<const uint32_t> segment) {
  std::vector<ChangedByte> changes;
  size_t entry = 0;
  for (uint32_t page = 0; page < layout.num_pages(); ++page) {
    const size_t page_end = segment[layout.directory_offset() + page];
    for (; entry < page_end; ++entry) {
      const uint32_t word = segment[layout.entries_offset() + entry];
      changes.push_back({.index = (uint64_t{page} << 24) + (word >> 8),
                         .value = static_cast<uint8_t>(word)});
    }
  }
  return changes;
}

TEST(EncodeSegmentTest, RandomChangesMatchByteForByteReference) {
  struct Case {
    size_t shard_bytes;
    size_t changes;
  };
  // Sizes around the 8- and 64-byte steps of the comparison loop, and change
  // densities from sparse to every byte.
  const Case cases[] = {{1, 1},      {7, 3},        {8, 8},     {63, 5},
                        {64, 1},     {65, 2},       {127, 127}, {1000, 10},
                        {4099, 400}, {100'003, 190}};
  for (const Case& test_case : cases) {
    SCOPED_TRACE(absl::StrCat("shard_bytes=", test_case.shard_bytes,
                              " changes=", test_case.changes));
    const SegmentLayout layout =
        LayoutOrDie(test_case.shard_bytes, test_case.changes + 2);
    const std::vector<uint8_t> old_bytes =
        RandomBytes(test_case.shard_bytes, /*seed=*/1);
    const std::vector<uint8_t> new_bytes =
        WithRandomChanges(old_bytes, test_case.changes, /*seed=*/2);
    std::vector<uint8_t> staging = old_bytes;
    std::vector<uint32_t> segment(layout.total_words());

    TF_ASSERT_OK_AND_ASSIGN(
        const EncodeResult result,
        EncodeSegment(layout, {.base_generation = 5}, new_bytes,
                      absl::MakeSpan(staging), absl::MakeSpan(segment)));

    EXPECT_EQ(result.status, SegmentStatus::kOk);
    EXPECT_EQ(result.entry_count, test_case.changes);
    EXPECT_EQ(result.changed_elements, test_case.changes);
    EXPECT_THAT(ReadEntries(layout, segment),
                ElementsAreArray(ReferenceDiff(old_bytes, new_bytes)));
    EXPECT_EQ(staging, new_bytes);
  }
}

TEST(EncodeSegmentTest, WritesHeaderFields) {
  const SegmentLayout layout = LayoutOrDie(100, 4);
  const std::vector<uint8_t> old_bytes = RandomBytes(100, /*seed=*/1);
  const std::vector<uint8_t> new_bytes =
      WithRandomChanges(old_bytes, 3, /*seed=*/2);
  std::vector<uint8_t> staging = old_bytes;
  std::vector<uint32_t> segment(layout.total_words());

  ASSERT_OK(EncodeSegment(
      layout,
      {.base_generation = 0x1'0000'0002, .new_generation = 0x3'0000'0004},
      new_bytes, absl::MakeSpan(staging), absl::MakeSpan(segment)));

  EXPECT_EQ(segment[kHeaderWordMagic], kSegmentMagic);
  EXPECT_EQ(segment[kHeaderWordFormatVersion], kSegmentFormatVersion);
  EXPECT_EQ(segment[kHeaderWordElementSize], 1);
  EXPECT_EQ(segment[kHeaderWordStatus], 0);
  EXPECT_EQ(segment[kHeaderWordBaseGeneration], 2);
  EXPECT_EQ(segment[kHeaderWordBaseGeneration + 1], 1);
  EXPECT_EQ(segment[kHeaderWordNewGeneration], 4);
  EXPECT_EQ(segment[kHeaderWordNewGeneration + 1], 3);
  EXPECT_EQ(segment[kHeaderWordShardElements], 100);
  EXPECT_EQ(segment[kHeaderWordCapacity], 4);
  EXPECT_EQ(segment[kHeaderWordEntryCount], 3);
  EXPECT_EQ(segment[kHeaderWordChangedElements], 3);
  EXPECT_EQ(segment[kHeaderWordNumPages], 1);
  EXPECT_EQ(segment[kHeaderWordCrc], ComputeSegmentCrc(segment, 1, 3));
}

TEST(EncodeSegmentTest, NoChangesGivesEmptyOkSegment) {
  const SegmentLayout layout = LayoutOrDie(1000, 4);
  const std::vector<uint8_t> bytes = RandomBytes(1000, /*seed=*/1);
  std::vector<uint8_t> staging = bytes;
  std::vector<uint32_t> segment(layout.total_words());

  TF_ASSERT_OK_AND_ASSIGN(
      const EncodeResult result,
      EncodeSegment(layout, {.base_generation = 5}, bytes,
                    absl::MakeSpan(staging), absl::MakeSpan(segment)));

  EXPECT_EQ(result.status, SegmentStatus::kOk);
  EXPECT_EQ(result.entry_count, 0);
  EXPECT_EQ(result.changed_elements, 0);
  EXPECT_THAT(Directory(layout, segment), ElementsAre(0));
  EXPECT_EQ(staging, bytes);
}

TEST(EncodeSegmentTest, CapacityBoundaryExactFitAndOneOver) {
  const SegmentLayout layout = LayoutOrDie(1000, 40);
  const std::vector<uint8_t> old_bytes = RandomBytes(1000, /*seed=*/1);

  const std::vector<uint8_t> fit_bytes =
      WithRandomChanges(old_bytes, 40, /*seed=*/2);
  std::vector<uint8_t> staging = old_bytes;
  std::vector<uint32_t> segment(layout.total_words());
  TF_ASSERT_OK_AND_ASSIGN(
      const EncodeResult fit,
      EncodeSegment(layout, {.base_generation = 5}, fit_bytes,
                    absl::MakeSpan(staging), absl::MakeSpan(segment)));
  EXPECT_EQ(fit.status, SegmentStatus::kOk);
  EXPECT_EQ(fit.entry_count, 40);
  EXPECT_THAT(ReadEntries(layout, segment),
              ElementsAreArray(ReferenceDiff(old_bytes, fit_bytes)));
  EXPECT_EQ(staging, fit_bytes);

  const std::vector<uint8_t> over_bytes =
      WithRandomChanges(old_bytes, 41, /*seed=*/3);
  staging = old_bytes;
  TF_ASSERT_OK_AND_ASSIGN(
      const EncodeResult over,
      EncodeSegment(layout, {.base_generation = 5}, over_bytes,
                    absl::MakeSpan(staging), absl::MakeSpan(segment)));
  EXPECT_EQ(over.status, SegmentStatus::kOverflow);
  EXPECT_EQ(over.entry_count, 0);
  EXPECT_EQ(over.changed_elements, 41);
  EXPECT_EQ(segment[kHeaderWordStatus], 1);
  EXPECT_EQ(segment[kHeaderWordEntryCount], 0);
  EXPECT_EQ(segment[kHeaderWordChangedElements], 41);
  EXPECT_THAT(Directory(layout, segment), ElementsAre(0));
  EXPECT_EQ(segment[kHeaderWordCrc], ComputeSegmentCrc(segment, 1, 0));
  EXPECT_EQ(staging, over_bytes);
}

TEST(EncodeSegmentTest, StoresBoundaryByteValues) {
  const SegmentLayout layout = LayoutOrDie(8, 8);
  // Each new value flips specific boundary bits (top bit, bottom bit, all).
  std::vector<uint8_t> staging = {0x01, 0x00, 0x00, 0x00,
                                  0xFF, 0x80, 0x7F, 0xFE};
  const std::vector<uint8_t> new_bytes = {0x00, 0x7F, 0x80, 0xFF,
                                          0x00, 0x00, 0xFF, 0xFF};
  std::vector<uint32_t> segment(layout.total_words());

  ASSERT_OK(EncodeSegment(layout, {.base_generation = 5}, new_bytes,
                          absl::MakeSpan(staging), absl::MakeSpan(segment)));

  EXPECT_THAT(ReadEntries(layout, segment),
              ElementsAre(ChangedByte{0, 0x00}, ChangedByte{1, 0x7F},
                          ChangedByte{2, 0x80}, ChangedByte{3, 0xFF},
                          ChangedByte{4, 0x00}, ChangedByte{5, 0x00},
                          ChangedByte{6, 0xFF}, ChangedByte{7, 0xFF}));
  EXPECT_EQ(staging, new_bytes);
}

TEST(EncodeSegmentTest, ShardLargerThanOnePageUsesTheDirectory) {
  const uint64_t shard_bytes = 2 * kPageElements + 1000;
  const SegmentLayout layout = LayoutOrDie(shard_bytes, 16);
  ASSERT_EQ(layout.num_pages(), 3);
  std::vector<uint8_t> staging(shard_bytes, 0);
  std::vector<uint8_t> new_bytes(shard_bytes, 0);
  // Both sides of each page boundary, and both ends of the shard. The entry for
  // the last element of page 0 with value 0xFF is the word 0xFFFFFFFF.
  const std::vector<ChangedByte> changes = {
      {0, 0x01},
      {kPageElements - 1, 0xFF},
      {kPageElements, 0x02},
      {2 * kPageElements - 1, 0x03},
      {2 * kPageElements, 0x04},
      {shard_bytes - 1, 0x05},
  };
  for (const ChangedByte& change : changes) {
    new_bytes[change.index] = change.value;
  }
  std::vector<uint32_t> segment(layout.total_words());

  TF_ASSERT_OK_AND_ASSIGN(
      const EncodeResult result,
      EncodeSegment(layout, {.base_generation = 5}, new_bytes,
                    absl::MakeSpan(staging), absl::MakeSpan(segment)));

  EXPECT_EQ(result.status, SegmentStatus::kOk);
  EXPECT_EQ(result.entry_count, 6);
  EXPECT_THAT(Directory(layout, segment), ElementsAre(2, 4, 6));
  EXPECT_EQ(segment[layout.entries_offset() + 1], 0xFFFFFFFF);
  EXPECT_THAT(ReadEntries(layout, segment), ElementsAreArray(changes));
  EXPECT_EQ(staging, new_bytes);
}

TEST(EncodeSegmentTest, WithoutBaseCopiesAndReportsNoBase) {
  const SegmentLayout layout = LayoutOrDie(1000, 4);
  const std::vector<uint8_t> new_bytes = RandomBytes(1000, /*seed=*/1);
  std::vector<uint8_t> staging = RandomBytes(1000, /*seed=*/2);
  std::vector<uint32_t> segment(layout.total_words(), 0xABABABAB);

  TF_ASSERT_OK_AND_ASSIGN(
      const EncodeResult result,
      EncodeSegment(layout, {.new_generation = 9}, new_bytes,
                    absl::MakeSpan(staging), absl::MakeSpan(segment)));

  EXPECT_EQ(result.status, SegmentStatus::kNoBase);
  EXPECT_EQ(result.entry_count, 0);
  EXPECT_EQ(result.changed_elements, 0);
  EXPECT_EQ(segment[kHeaderWordStatus], 2);
  EXPECT_EQ(segment[kHeaderWordNewGeneration], 9);
  EXPECT_EQ(segment[kHeaderWordEntryCount], 0);
  EXPECT_THAT(Directory(layout, segment), ElementsAre(0));
  EXPECT_EQ(segment[kHeaderWordCrc], ComputeSegmentCrc(segment, 1, 0));
  EXPECT_EQ(staging, new_bytes);
}

TEST(EncodeSegmentTest, UnusedEntryWordsPreservedByDefaultAndFilledOnRequest) {
  const SegmentLayout layout = LayoutOrDie(100, 5);
  std::vector<uint8_t> new_bytes(100, 0);
  new_bytes[10] = 1;

  std::vector<uint8_t> staging(100, 0);
  std::vector<uint32_t> segment(layout.total_words(), 0xABABABAB);
  ASSERT_OK(EncodeSegment(layout, {.base_generation = 5}, new_bytes,
                          absl::MakeSpan(staging), absl::MakeSpan(segment)));
  EXPECT_THAT(absl::MakeConstSpan(segment).subspan(layout.entries_offset() + 1),
              Each(0xABABABAB));

  staging.assign(100, 0);
  segment.assign(layout.total_words(), 0xABABABAB);
  ASSERT_OK(EncodeSegment(
      layout, {.base_generation = 5, .fill_unused_entries = true}, new_bytes,
      absl::MakeSpan(staging), absl::MakeSpan(segment)));
  EXPECT_EQ(segment[layout.entries_offset()], 10 << 8 | 1);
  EXPECT_THAT(absl::MakeConstSpan(segment).subspan(layout.entries_offset() + 1),
              Each(0xFFFFFFFF));
}

TEST(EncodeSegmentTest, SecondRoundDiffsAgainstTheFirstRoundsBytes) {
  const SegmentLayout layout = LayoutOrDie(500, 20);
  const std::vector<uint8_t> round0 = RandomBytes(500, /*seed=*/1);
  const std::vector<uint8_t> round1 = WithRandomChanges(round0, 7, /*seed=*/2);
  const std::vector<uint8_t> round2 = WithRandomChanges(round1, 9, /*seed=*/3);
  std::vector<uint8_t> staging = round0;
  std::vector<uint32_t> segment(layout.total_words());
  ASSERT_OK(EncodeSegment(layout, {.base_generation = 0, .new_generation = 1},
                          round1, absl::MakeSpan(staging),
                          absl::MakeSpan(segment)));

  ASSERT_OK(EncodeSegment(layout, {.base_generation = 1, .new_generation = 2},
                          round2, absl::MakeSpan(staging),
                          absl::MakeSpan(segment)));

  EXPECT_THAT(ReadEntries(layout, segment),
              ElementsAreArray(ReferenceDiff(round1, round2)));
  EXPECT_EQ(staging, round2);
}

TEST(EncodeSegmentTest, RejectsInvalidAndOverlappingBuffersWithoutWriting) {
  const SegmentLayout layout = LayoutOrDie(100, 4);
  const std::vector<uint8_t> new_bytes(100, 1);
  const std::vector<uint8_t> short_new_bytes(99, 1);
  const std::vector<uint8_t> long_new_bytes(101, 1);
  std::vector<uint8_t> staging(100, 0);
  std::vector<uint8_t> long_staging(101, 0);
  std::vector<uint32_t> segment(layout.total_words(), 0);
  std::vector<uint32_t> short_segment(layout.total_words() - 1, 0);
  std::vector<uint32_t> long_segment(layout.total_words() + 1, 0);
  std::vector<uint8_t> overlapping(150, 0);
  std::vector<uint32_t> shared_words(layout.total_words() + 25, 0x5A5A5A5Au);
  const absl::Span<uint8_t> shared_bytes(
      reinterpret_cast<uint8_t*>(shared_words.data()),
      shared_words.size() * sizeof(uint32_t));
  const absl::Span<uint32_t> shared_segment =
      absl::MakeSpan(shared_words).first(layout.total_words());

  EXPECT_THAT(EncodeSegment(layout, {.base_generation = 5}, short_new_bytes,
                            absl::MakeSpan(staging), absl::MakeSpan(segment)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(EncodeSegment(layout, {.base_generation = 5}, long_new_bytes,
                            absl::MakeSpan(staging), absl::MakeSpan(segment)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      EncodeSegment(layout, {.base_generation = 5}, new_bytes,
                    absl::MakeSpan(long_staging), absl::MakeSpan(segment)),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      EncodeSegment(layout, {.base_generation = 5}, new_bytes,
                    absl::MakeSpan(staging), absl::MakeSpan(short_segment)),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      EncodeSegment(layout, {.base_generation = 5}, new_bytes,
                    absl::MakeSpan(staging), absl::MakeSpan(long_segment)),
      StatusIs(absl::StatusCode::kInvalidArgument));
  // Forward overlap, reverse overlap, and identical spans.
  EXPECT_THAT(EncodeSegment(layout, {.base_generation = 5},
                            absl::MakeConstSpan(overlapping).first(100),
                            absl::MakeSpan(overlapping).last(100),
                            absl::MakeSpan(segment)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(EncodeSegment(layout, {.base_generation = 5},
                            absl::MakeConstSpan(overlapping).last(100),
                            absl::MakeSpan(overlapping).first(100),
                            absl::MakeSpan(segment)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(EncodeSegment(layout, {.base_generation = 5},
                            absl::MakeConstSpan(overlapping).first(100),
                            absl::MakeSpan(overlapping).first(100),
                            absl::MakeSpan(segment)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  // Segment overlapping new_bytes or staging.
  EXPECT_THAT(EncodeSegment(layout, {.base_generation = 5},
                            shared_bytes.subspan(4, 100),
                            absl::MakeSpan(staging), shared_segment),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(EncodeSegment(layout, {.base_generation = 5}, new_bytes,
                            shared_bytes.subspan(4, 100), shared_segment),
              StatusIs(absl::StatusCode::kInvalidArgument));

  EXPECT_THAT(staging, Each(0));
  EXPECT_THAT(long_staging, Each(0));
  EXPECT_THAT(segment, Each(0));
  EXPECT_THAT(short_segment, Each(0));
  EXPECT_THAT(long_segment, Each(0));
  EXPECT_THAT(shared_words, Each(0x5A5A5A5Au));

  // Adjacent non-overlapping spans are allowed.
  std::vector<uint8_t> adjacent(200, 0);
  adjacent[0] = 0x42;
  TF_ASSERT_OK_AND_ASSIGN(const EncodeResult ok_adjacent,
                       EncodeSegment(layout, {.base_generation = 5},
                                     absl::MakeConstSpan(adjacent).first(100),
                                     absl::MakeSpan(adjacent).last(100),
                                     absl::MakeSpan(segment)));
  EXPECT_EQ(ok_adjacent.status, SegmentStatus::kOk);
  EXPECT_EQ(ok_adjacent.entry_count, 1);
  EXPECT_EQ(adjacent[100], 0x42);
}

TEST(EncodeSegmentTest, TwoByteElementsEncodeSingleBlockTailAndByteFlips) {
  // 35 two-byte elements = 70 bytes: 1 full 64-byte block (32 elements) +
  // 3-element (6-byte) tail.
  TF_ASSERT_OK_AND_ASSIGN(const SegmentLayout layout,
                       SegmentLayout::Create(35, /*element_size=*/2, 10));
  std::vector<uint8_t> staging(70, 0x10);
  std::vector<uint8_t> new_bytes = staging;
  // Elem 0: low byte only; Elem 5: high byte only; Elem 31 & 34: both bytes.
  new_bytes[0] = 0x11;
  new_bytes[5 * 2 + 1] = 0x22;
  new_bytes[31 * 2] = 0xEF;
  new_bytes[31 * 2 + 1] = 0xBE;
  new_bytes[34 * 2] = 0xFE;
  new_bytes[34 * 2 + 1] = 0xCA;

  std::vector<uint32_t> segment(layout.total_words(), 0);
  TF_ASSERT_OK_AND_ASSIGN(const EncodeResult result,
                       EncodeSegment(layout,
                                     {.base_generation = 5,
                                      .new_generation = 6,
                                      .fill_unused_entries = true},
                                     new_bytes, absl::MakeSpan(staging),
                                     absl::MakeSpan(segment)));

  EXPECT_EQ(result.status, SegmentStatus::kOk);
  EXPECT_EQ(result.entry_count, 4);
  EXPECT_EQ(result.changed_elements, 4);
  EXPECT_EQ(staging, new_bytes);
  EXPECT_EQ(segment[kHeaderWordElementSize], 2);
  EXPECT_EQ(segment[layout.directory_offset()], 4);
  EXPECT_THAT(absl::MakeConstSpan(segment).subspan(layout.entries_offset(), 4),
              ElementsAre((0u << 16) | 0x1011u, (5u << 16) | 0x2210u,
                          (31u << 16) | 0xBEEFu, (34u << 16) | 0xCAFEu));
  EXPECT_THAT(absl::MakeConstSpan(segment).subspan(layout.entries_offset() + 4),
              Each(0xFFFFFFFFu));
}

TEST(EncodeSegmentTest, TwoByteMultiPageZeroChangeNoBaseAndOverflow) {
  // 2 full pages (2 * 65536) + 17 elements = 131,089 elements (3 pages).
  constexpr uint64_t kElements = 2 * 65'536 + 17;
  TF_ASSERT_OK_AND_ASSIGN(const SegmentLayout layout,
                       SegmentLayout::Create(kElements, /*element_size=*/2, 8));
  ASSERT_EQ(layout.num_pages(), 3);
  std::vector<uint8_t> staging(kElements * 2, 0x05);
  std::vector<uint8_t> new_bytes = staging;
  auto set_u16 = [&](uint64_t elem, uint16_t val) {
    new_bytes[elem * 2] = static_cast<uint8_t>(val & 0xFF);
    new_bytes[elem * 2 + 1] = static_cast<uint8_t>(val >> 8);
  };
  set_u16(0, 0x1111);
  set_u16(65'535, 0x2222);
  set_u16(65'536, 0x3333);
  set_u16(2 * 65'536 - 1, 0x4444);
  set_u16(2 * 65'536, 0x5555);
  set_u16(kElements - 1, 0x6666);

  std::vector<uint32_t> segment(layout.total_words(), 0);
  TF_ASSERT_OK_AND_ASSIGN(
      const EncodeResult multi,
      EncodeSegment(layout, {.base_generation = 1, .new_generation = 2},
                    new_bytes, absl::MakeSpan(staging),
                    absl::MakeSpan(segment)));
  EXPECT_EQ(multi.status, SegmentStatus::kOk);
  EXPECT_EQ(multi.entry_count, 6);
  EXPECT_EQ(staging, new_bytes);
  EXPECT_THAT(Directory(layout, segment), ElementsAre(2, 4, 6));
  EXPECT_THAT(absl::MakeConstSpan(segment).subspan(layout.entries_offset(), 6),
              ElementsAre((0u << 16) | 0x1111u, (65'535u << 16) | 0x2222u,
                          (0u << 16) | 0x3333u, (65'535u << 16) | 0x4444u,
                          (0u << 16) | 0x5555u, (16u << 16) | 0x6666u));

  // Zero changes (frozen shard): kOk with entry_count == 0 and zero directory.
  TF_ASSERT_OK_AND_ASSIGN(
      const EncodeResult frozen,
      EncodeSegment(layout, {.base_generation = 2, .new_generation = 3},
                    new_bytes, absl::MakeSpan(staging),
                    absl::MakeSpan(segment)));
  EXPECT_EQ(frozen.status, SegmentStatus::kOk);
  EXPECT_EQ(frozen.entry_count, 0);
  EXPECT_EQ(frozen.changed_elements, 0);
  EXPECT_THAT(Directory(layout, segment), ElementsAre(0, 0, 0));

  // No base: stages weights and reports kNoBase.
  set_u16(10, 0x7777);
  TF_ASSERT_OK_AND_ASSIGN(
      const EncodeResult no_base,
      EncodeSegment(layout, {.new_generation = 4}, new_bytes,
                    absl::MakeSpan(staging), absl::MakeSpan(segment)));
  EXPECT_EQ(no_base.status, SegmentStatus::kNoBase);
  EXPECT_EQ(no_base.entry_count, 0);
  EXPECT_EQ(staging, new_bytes);

  // Overflow spanning all 3 pages (including page 2) updates staging, clears
  // every directory word, and counts changes in later pages past overflow.
  for (uint64_t i = 0; i < 11; ++i) set_u16(i * 10'000, 0x9000 + i);
  set_u16(kElements - 1, 0x9999);
  TF_ASSERT_OK_AND_ASSIGN(
      const EncodeResult overflow,
      EncodeSegment(layout, {.base_generation = 4, .new_generation = 5},
                    new_bytes, absl::MakeSpan(staging),
                    absl::MakeSpan(segment)));
  EXPECT_EQ(overflow.status, SegmentStatus::kOverflow);
  EXPECT_EQ(overflow.entry_count, 0);
  EXPECT_EQ(overflow.changed_elements, 12);
  EXPECT_THAT(Directory(layout, segment), ElementsAre(0, 0, 0));
  EXPECT_EQ(staging, new_bytes);
}

TEST(EncodeSegmentTest, ZeroCapacityOverflowsOnTheFirstChange) {
  const SegmentLayout layout = LayoutOrDie(100, 0);
  std::vector<uint8_t> staging(100, 0);
  std::vector<uint8_t> new_bytes(100, 0);
  new_bytes[50] = 1;
  std::vector<uint32_t> segment(layout.total_words(), 0);

  TF_ASSERT_OK_AND_ASSIGN(
      const EncodeResult result,
      EncodeSegment(layout, {.base_generation = 5}, new_bytes,
                    absl::MakeSpan(staging), absl::MakeSpan(segment)));

  EXPECT_EQ(result.status, SegmentStatus::kOverflow);
  EXPECT_EQ(result.changed_elements, 1);
  EXPECT_EQ(staging, new_bytes);
  EXPECT_THAT(ReadEntries(layout, segment), IsEmpty());
}

TEST(EncodeSegmentTest, TwoByteDenseWordLanesAndBlockBoundariesMatchReference) {
  // Exercises all four 2-byte lanes inside one uint64_t word (including
  // elem_index == 2 and multiple loop iterations in AddChangedElements) and
  // sizes around the 64-byte (32-element) block boundary.
  for (const size_t elements : {1u, 3u, 4u, 31u, 32u, 33u, 65u}) {
    SCOPED_TRACE(absl::StrCat("elements=", elements));
    const SegmentLayout layout = LayoutOrDie(elements, elements, 2);
    const std::vector<uint8_t> old_bytes =
        RandomBytes(elements * 2, /*seed=*/1);
    std::vector<uint8_t> new_bytes = old_bytes;
    std::vector<uint32_t> expected_entries;
    for (size_t e = 0; e < elements; ++e) {
      // Mutate all 4 lanes of word 0 (elements 0..3), and alternate low/high/
      // both bytes across the rest of the shard.
      if (e >= 4 && e % 3 == 1) continue;
      if (e % 3 == 0) new_bytes[e * 2] ^= 0x55;
      if (e % 3 != 0) new_bytes[e * 2 + 1] ^= 0xAA;
      if (e == 2) new_bytes[e * 2] ^= 0x0F;
      const uint16_t val = static_cast<uint16_t>(new_bytes[e * 2]) |
                           (static_cast<uint16_t>(new_bytes[e * 2 + 1]) << 8);
      expected_entries.push_back((static_cast<uint32_t>(e) << 16) | val);
    }
    std::vector<uint8_t> staging = old_bytes;
    std::vector<uint32_t> segment(layout.total_words(), 0);
    TF_ASSERT_OK_AND_ASSIGN(
        const EncodeResult result,
        EncodeSegment(layout, {.base_generation = 1, .new_generation = 2},
                      new_bytes, absl::MakeSpan(staging),
                      absl::MakeSpan(segment)));
    EXPECT_EQ(result.status, SegmentStatus::kOk);
    EXPECT_EQ(result.entry_count, expected_entries.size());
    EXPECT_THAT(absl::MakeConstSpan(segment).subspan(layout.entries_offset(),
                                                     result.entry_count),
                ElementsAreArray(expected_entries));
    EXPECT_EQ(staging, new_bytes);
  }
}

TEST(EncodeSegmentTest, MultiPageWithEmptyLeadingAndMiddlePages) {
  constexpr uint64_t kElements = 2 * 65'536 + 10;
  const SegmentLayout layout = LayoutOrDie(kElements, 8, /*element_size=*/2);
  std::vector<uint8_t> staging(kElements * 2, 0);
  std::vector<uint8_t> new_bytes = staging;
  // Changes only in page 2 (pages 0 and 1 empty).
  new_bytes[(2 * 65'536 + 3) * 2] = 0x7A;
  std::vector<uint32_t> segment(layout.total_words(), 0);
  TF_ASSERT_OK_AND_ASSIGN(
      const EncodeResult tail_only,
      EncodeSegment(layout, {.base_generation = 1, .new_generation = 2},
                    new_bytes, absl::MakeSpan(staging),
                    absl::MakeSpan(segment)));
  EXPECT_EQ(tail_only.status, SegmentStatus::kOk);
  EXPECT_THAT(Directory(layout, segment), ElementsAre(0, 0, 1));

  // Changes in pages 0 and 2 (middle page 1 empty).
  new_bytes[2 * 2] = 0x1B;
  new_bytes[(2 * 65'536 + 4) * 2] = 0x2C;
  TF_ASSERT_OK_AND_ASSIGN(
      const EncodeResult skip_middle,
      EncodeSegment(layout, {.base_generation = 2, .new_generation = 3},
                    new_bytes, absl::MakeSpan(staging),
                    absl::MakeSpan(segment)));
  EXPECT_EQ(skip_middle.status, SegmentStatus::kOk);
  EXPECT_THAT(Directory(layout, segment), ElementsAre(1, 1, 2));
}

}  // namespace
}  // namespace tpu_raiden::weight_sync::delta

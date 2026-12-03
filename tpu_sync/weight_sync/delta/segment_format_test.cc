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

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/types/span.h"

namespace tpu_raiden::weight_sync::delta {
namespace {

using ::absl_testing::StatusIs;

TEST(SegmentLayoutTest, OneBytePageBoundaries) {
  TF_ASSERT_OK_AND_ASSIGN(const SegmentLayout single,
                       SegmentLayout::Create(1, 1, 0));
  EXPECT_EQ(single.num_pages(), 1);
  EXPECT_EQ(single.PageElements(0), 1);
  EXPECT_EQ(single.total_words(), 17);

  TF_ASSERT_OK_AND_ASSIGN(const SegmentLayout one_page,
                       SegmentLayout::Create(uint64_t{1} << 24, 1, 100));
  EXPECT_EQ(one_page.shard_bytes(), uint64_t{1} << 24);
  EXPECT_EQ(one_page.page_bits(), 24);
  EXPECT_EQ(one_page.num_pages(), 1);
  EXPECT_EQ(one_page.PageElements(0), uint64_t{1} << 24);
  EXPECT_EQ(one_page.directory_offset(), 16);
  EXPECT_EQ(one_page.entries_offset(), 17);
  EXPECT_EQ(one_page.total_words(), 117);

  TF_ASSERT_OK_AND_ASSIGN(const SegmentLayout three_pages,
                       SegmentLayout::Create((uint64_t{1} << 25) + 1, 1, 8));
  EXPECT_EQ(three_pages.num_pages(), 3);
  EXPECT_EQ(three_pages.PageElements(0), uint64_t{1} << 24);
  EXPECT_EQ(three_pages.PageElements(1), uint64_t{1} << 24);
  EXPECT_EQ(three_pages.PageElements(2), 1);
  EXPECT_EQ(three_pages.total_words(), 16 + 3 + 8);
}

TEST(SegmentLayoutTest, TwoBytePageBoundaries) {
  TF_ASSERT_OK_AND_ASSIGN(const SegmentLayout one_page,
                       SegmentLayout::Create(65'536, /*element_size=*/2, 16));
  EXPECT_EQ(one_page.page_bits(), 16);
  EXPECT_EQ(one_page.num_pages(), 1);
  EXPECT_EQ(one_page.shard_bytes(), 131'072);
  EXPECT_EQ(one_page.PageElements(0), 65'536);

  TF_ASSERT_OK_AND_ASSIGN(const SegmentLayout two_pages,
                       SegmentLayout::Create(65'537, /*element_size=*/2, 16));
  EXPECT_EQ(two_pages.num_pages(), 2);
  EXPECT_EQ(two_pages.PageElements(0), 65'536);
  EXPECT_EQ(two_pages.PageElements(1), 1);

  TF_ASSERT_OK_AND_ASSIGN(const SegmentLayout multi_page,
                       SegmentLayout::Create(3'973'120, /*element_size=*/2, 4));
  EXPECT_EQ(multi_page.shard_bytes(), 7'946'240);
  EXPECT_EQ(multi_page.num_pages(), 61);
  EXPECT_EQ(multi_page.PageElements(60), 40'960);
  EXPECT_EQ(multi_page.entries_offset(), kSegmentHeaderWords + 61);
  EXPECT_EQ(multi_page.total_words(), kSegmentHeaderWords + 61 + 4);
}

TEST(SegmentLayoutTest, RejectsInvalidArguments) {
  EXPECT_THAT(SegmentLayout::Create(0, 1, 4),
              StatusIs(absl::StatusCode::kInvalidArgument));
  for (const uint32_t bad_size : {0u, 3u, 4u}) {
    EXPECT_THAT(SegmentLayout::Create(16, bad_size, 4),
                StatusIs(absl::StatusCode::kInvalidArgument))
        << "element_size=" << bad_size;
  }
  // Exact 2^32 pages exceeds uint32_t::max().
  EXPECT_THAT(SegmentLayout::Create(uint64_t{1} << 56, 1, 4),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(SegmentLayout::Create(uint64_t{1} << 48, 2, 4),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(SegmentStatusNameTest, NamesEveryStatus) {
  EXPECT_EQ(SegmentStatusName(SegmentStatus::kOk), "OK");
  EXPECT_EQ(SegmentStatusName(SegmentStatus::kOverflow), "OVERFLOW");
  EXPECT_EQ(SegmentStatusName(SegmentStatus::kNoBase), "NO_BASE");
  EXPECT_EQ(SegmentStatusName(static_cast<SegmentStatus>(7)), "UNKNOWN");
}

TEST(WriteSegmentHeaderTest, PutsEveryFieldInItsWord) {
  // Use shard_elements >= 2^32, a non-zero sentinel fill, and non-zero
  // entry_count so no assertion can pass coincidentally on untouched words.
  TF_ASSERT_OK_AND_ASSIGN(const SegmentLayout layout,
                       SegmentLayout::Create(uint64_t{0x2'0000'0005}, 1, 3));
  std::vector<uint32_t> segment(layout.total_words(), 0xAAAA'AAAAu);
  SegmentHeader header;
  header.status = SegmentStatus::kOverflow;
  header.base_generation = 0x1111'2222'3333'4444;
  header.new_generation = 0x5555'6666'7777'8888;
  header.entry_count = 2;
  header.changed_elements = 0x9'0000'0007;

  WriteSegmentHeader(layout, header, absl::MakeSpan(segment));

  EXPECT_EQ(segment[kHeaderWordMagic], 0x544C4452);
  EXPECT_EQ(segment[kHeaderWordFormatVersion], 1);
  EXPECT_EQ(segment[kHeaderWordElementSize], 1);
  EXPECT_EQ(segment[kHeaderWordStatus], 1);
  EXPECT_EQ(segment[kHeaderWordBaseGeneration], 0x3333'4444);
  EXPECT_EQ(segment[kHeaderWordBaseGeneration + 1], 0x1111'2222);
  EXPECT_EQ(segment[kHeaderWordNewGeneration], 0x7777'8888);
  EXPECT_EQ(segment[kHeaderWordNewGeneration + 1], 0x5555'6666);
  EXPECT_EQ(segment[kHeaderWordShardElements], 5);
  EXPECT_EQ(segment[kHeaderWordShardElements + 1], 2);
  EXPECT_EQ(segment[kHeaderWordCapacity], 3);
  EXPECT_EQ(segment[kHeaderWordEntryCount], 2);
  EXPECT_EQ(segment[kHeaderWordChangedElements], 7);
  EXPECT_EQ(segment[kHeaderWordChangedElements + 1], 9);
  EXPECT_EQ(segment[kHeaderWordNumPages], 513);
  EXPECT_EQ(segment[kHeaderWordCrc], ComputeSegmentCrc(segment, 513, 2));
}

TEST(ComputeSegmentCrcTest, CoversHeaderDirectoryAndMeaningfulEntriesOnly) {
  TF_ASSERT_OK_AND_ASSIGN(const SegmentLayout layout,
                       SegmentLayout::Create(1000, 1, 4));
  std::vector<uint32_t> segment(layout.total_words(), 0);
  segment[layout.directory_offset()] = 2;
  const uint32_t crc = ComputeSegmentCrc(segment, 1, 2);
  EXPECT_EQ(
      ComputeSegmentCrc(
          absl::MakeConstSpan(segment).first(kHeaderWordCrc),
          absl::MakeConstSpan(segment).subspan(layout.directory_offset(), 1),
          absl::MakeConstSpan(segment).subspan(layout.entries_offset(), 2)),
      crc);

  for (const size_t covered_word :
       {kHeaderWordStatus, layout.directory_offset(),
        layout.entries_offset() + 1}) {
    std::vector<uint32_t> changed = segment;
    changed[covered_word] ^= 1;
    EXPECT_NE(ComputeSegmentCrc(changed, 1, 2), crc)
        << "covered_word=" << covered_word;
  }

  // Neither the CRC word itself nor the words after the last entry count.
  std::vector<uint32_t> uncovered_changed = segment;
  uncovered_changed[kHeaderWordCrc] ^= 1;
  uncovered_changed[layout.entries_offset() + 2] ^= 1;
  uncovered_changed[layout.entries_offset() + 3] ^= 1;
  EXPECT_EQ(ComputeSegmentCrc(uncovered_changed, 1, 2), crc);
}

}  // namespace
}  // namespace tpu_raiden::weight_sync::delta

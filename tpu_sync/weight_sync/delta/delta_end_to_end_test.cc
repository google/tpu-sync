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

// End-to-end host test of delta weight sync for one tensor: the sender encodes
// each trainer shard against its previous bytes, and the receiver validates
// every segment and applies it to a rollout device's staging buffer. The result
// must equal, byte for byte, what a full transfer of the new weights leaves in
// that buffer.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <ostream>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "xla/layout.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"
#include "tpu_sync/weight_sync/delta/segment_encoder.h"
#include "tpu_sync/weight_sync/delta/segment_format.h"
#include "tpu_sync/weight_sync/delta/segment_reader.h"
#include "tpu_sync/weight_sync/delta/segment_test_util.h"
#include "tpu_sync/weight_sync/delta/tiling/tiled_index_mapper.h"
#include "tpu_sync/weight_sync/tiling_utils.h"

namespace tpu_raiden::weight_sync::delta {
namespace {

using ::absl_testing::StatusIs;
using ::testing::SizeIs;
using ::tpu_raiden::weight_sync::delta::tiling::ElementBox;
using ::tpu_raiden::weight_sync::delta::tiling::SourceBoxesOfPatchSegments;
using ::tpu_raiden::weight_sync::delta::tiling::StagingFormat;
using ::tpu_raiden::weight_sync::delta::tiling::StagingLayout;
using ::tpu_raiden::weight_sync::delta::tiling::TiledIndexMapper;

static_assert(tiling::kElementNotOnDevice == kSkipElement);

constexpr uint64_t kBaseGeneration = 41;
constexpr uint64_t kNewGeneration = 42;

testing::AssertionResult BuffersEqual(absl::Span<const uint8_t> actual,
                                      absl::Span<const uint8_t> expected) {
  if (actual.size() != expected.size()) {
    return testing::AssertionFailure()
           << "buffer sizes differ: actual=" << actual.size()
           << " expected=" << expected.size();
  }
  const auto [actual_it, expected_it] =
      std::mismatch(actual.begin(), actual.end(), expected.begin());
  if (actual_it == actual.end()) {
    return testing::AssertionSuccess();
  }
  const size_t offset = static_cast<size_t>(actual_it - actual.begin());
  return testing::AssertionFailure()
         << absl::StrCat("buffers first differ at byte ", offset, ": actual=0x",
                         absl::Hex(*actual_it, absl::kZeroPad2), " expected=0x",
                         absl::Hex(*expected_it, absl::kZeroPad2));
}

struct Scenario {
  std::string name;
  std::vector<int64_t> global;
  std::vector<int64_t> trainer_shards;
  ElementBox destination;
  std::vector<xla::Tile> tiles;
  StagingFormat format = StagingFormat::kDeviceTiled;
  size_t expected_sources = 0;
  xla::PrimitiveType dtype = xla::U8;
  uint32_t element_size = 1;

  friend std::ostream& operator<<(std::ostream& os, const Scenario& scenario) {
    return os << scenario.name;
  }
};

void ChangeElements(size_t count, uint32_t element_size, uint64_t seed,
                    std::vector<uint8_t>& bytes) {
  const size_t num_elements = bytes.size() / element_size;
  std::mt19937_64 generator(seed);
  std::vector<bool> changed(num_elements, false);
  auto change = [&](size_t elem) {
    if (changed[elem]) return false;
    changed[elem] = true;
    const size_t byte_pos = elem * element_size;
    bytes[byte_pos] =
        static_cast<uint8_t>(bytes[byte_pos] + 1 + generator() % 255);
    if (element_size == 2 && (generator() & 1)) {
      bytes[byte_pos + 1] ^= 0x5A;
    }
    return true;
  };
  size_t remaining = count;
  if (count >= 2) {
    change(0);
    change(num_elements - 1);
    remaining -= 2;
  }
  while (remaining > 0) {
    if (change(generator() % num_elements)) --remaining;
  }
}

std::vector<uint8_t> ExtractBox(const ElementBox& outer,
                                absl::Span<const uint8_t> outer_bytes,
                                const ElementBox& box, uint32_t element_size) {
  const size_t rank = box.size.size();
  const size_t row_bytes =
      static_cast<size_t>(box.size[rank - 1]) * element_size;
  std::vector<uint8_t> result;
  result.reserve(static_cast<uint64_t>(xla::Product(box.size)) * element_size);
  std::vector<int64_t> coordinates(rank, 0);
  while (true) {
    uint64_t outer_index = 0;
    for (size_t d = 0; d < rank; ++d) {
      outer_index = outer_index * outer.size[d] +
                    (box.start[d] - outer.start[d] + coordinates[d]);
    }
    const size_t outer_byte = outer_index * element_size;
    result.insert(result.end(), outer_bytes.begin() + outer_byte,
                  outer_bytes.begin() + outer_byte + row_bytes);
    int d = static_cast<int>(rank) - 2;
    for (; d >= 0; --d) {
      if (++coordinates[d] < box.size[d]) break;
      coordinates[d] = 0;
    }
    if (d < 0) return result;
  }
}

class Receiver {
 public:
  static absl::StatusOr<Receiver> Create(
      const Scenario& scenario, absl::Span<const uint8_t> logical_bytes) {
    Receiver receiver;
    std::vector<int64_t> minor_to_major(scenario.destination.size.size());
    for (size_t i = 0; i < minor_to_major.size(); ++i) {
      minor_to_major[i] = static_cast<int64_t>(minor_to_major.size() - 1 - i);
    }
    receiver.shape_ = xla::ShapeUtil::MakeShapeWithDenseLayout(
        scenario.dtype, scenario.destination.size, minor_to_major,
        scenario.tiles);
    receiver.element_size_ = scenario.element_size;
    receiver.format_ = scenario.format;
    absl::StatusOr<StagingLayout> layout = StagingLayout::Create(
        receiver.shape_, receiver.shape_.layout(), scenario.format);
    if (!layout.ok()) return layout.status();
    receiver.layout_.emplace(*std::move(layout));
    absl::StatusOr<std::vector<uint8_t>> staging =
        receiver.StagingAfterFullTransfer(logical_bytes);
    if (!staging.ok()) return staging.status();
    receiver.staging_ = *std::move(staging);
    return receiver;
  }

  absl::StatusOr<std::vector<uint8_t>> StagingAfterFullTransfer(
      absl::Span<const uint8_t> logical_bytes) const {
    if (format_ == StagingFormat::kLogical) {
      return std::vector<uint8_t>(logical_bytes.begin(), logical_bytes.end());
    }
    std::vector<uint8_t> tiled(GetTiledBufferElements(shape_) * element_size_,
                               0);
    if (absl::Status status = TileBuffer(logical_bytes.data(), tiled.data(),
                                         shape_, shape_.layout());
        !status.ok()) {
      return status;
    }
    return tiled;
  }

  // Validates every segment first and applies none unless all are OK.
  absl::StatusOr<uint64_t> ApplyRound(
      const Scenario& scenario, const std::vector<ElementBox>& sources,
      const std::vector<SegmentLayout>& segment_layouts,
      const std::vector<std::vector<uint32_t>>& segments) {
    std::vector<ValidatedSegment> validated;
    validated.reserve(segments.size());
    for (size_t j = 0; j < segments.size(); ++j) {
      absl::StatusOr<ValidatedSegment> segment =
          ValidateSegment(segment_layouts[j], segments[j],
                          {.base_generation = kBaseGeneration,
                           .new_generation = kNewGeneration});
      if (!segment.ok()) return segment.status();
      if (segment->status() != SegmentStatus::kOk) {
        return absl::AbortedError(
            absl::StrCat("segment ", j, " has status ",
                         SegmentStatusName(segment->status())));
      }
      validated.push_back(*std::move(segment));
    }
    uint64_t applied = 0;
    for (size_t j = 0; j < validated.size(); ++j) {
      absl::StatusOr<TiledIndexMapper> mapper = TiledIndexMapper::Create(
          scenario.global, sources[j], scenario.destination, *layout_);
      if (!mapper.ok()) return mapper.status();
      absl::StatusOr<ApplyResult> result =
          ApplySegment(validated[j], absl::MakeSpan(staging_),
                       [&](absl::Span<const uint64_t> source_indices,
                           absl::Span<uint64_t> positions) {
                         mapper->MapSorted(source_indices, positions);
                       });
      if (!result.ok()) return result.status();
      if (result->skipped_elements != 0) {
        return absl::InternalError(
            absl::StrCat("segment ", j, " had ", result->skipped_elements,
                         " elements outside the device"));
      }
      applied += result->applied_elements;
    }
    return applied;
  }

  const StagingLayout& layout() const { return *layout_; }
  const std::vector<uint8_t>& staging() const { return staging_; }
  absl::Span<uint8_t> mutable_staging() { return absl::MakeSpan(staging_); }

 private:
  Receiver() = default;

  xla::Shape shape_;
  uint32_t element_size_ = 1;
  StagingFormat format_ = StagingFormat::kLogical;
  std::optional<StagingLayout> layout_;
  std::vector<uint8_t> staging_;
};

struct EncodedRound {
  std::vector<ElementBox> sources;
  std::vector<SegmentLayout> layouts;
  std::vector<std::vector<uint32_t>> segments;
  std::vector<EncodeResult> results;
  bool sender_staging_is_new = true;
};

absl::StatusOr<EncodedRound> EncodeRound(const Scenario& scenario,
                                         absl::Span<const uint8_t> old_logical,
                                         absl::Span<const uint8_t> new_logical,
                                         uint32_t capacity) {
  EncodedRound round;
  absl::StatusOr<std::vector<ElementBox>> sources = SourceBoxesOfPatchSegments(
      scenario.global, scenario.trainer_shards, scenario.destination);
  if (!sources.ok()) return sources.status();
  round.sources = *std::move(sources);
  for (const ElementBox& source : round.sources) {
    std::vector<uint8_t> staging = ExtractBox(scenario.destination, old_logical,
                                              source, scenario.element_size);
    const std::vector<uint8_t> new_bytes = ExtractBox(
        scenario.destination, new_logical, source, scenario.element_size);
    absl::StatusOr<SegmentLayout> layout =
        SegmentLayout::Create(new_bytes.size() / scenario.element_size,
                              scenario.element_size, capacity);
    if (!layout.ok()) return layout.status();
    std::vector<uint32_t> segment(layout->total_words());
    absl::StatusOr<EncodeResult> result = EncodeSegment(
        *layout,
        {.base_generation = kBaseGeneration, .new_generation = kNewGeneration},
        new_bytes, absl::MakeSpan(staging), absl::MakeSpan(segment));
    if (!result.ok()) return result.status();
    round.sender_staging_is_new =
        round.sender_staging_is_new && staging == new_bytes;
    round.layouts.push_back(*layout);
    round.segments.push_back(std::move(segment));
    round.results.push_back(*result);
  }
  return round;
}

uint32_t RoomyCapacity(const Scenario& scenario) {
  const uint64_t per_shard =
      static_cast<uint64_t>(xla::Product(scenario.destination.size)) /
      scenario.expected_sources;
  return static_cast<uint32_t>(std::max<uint64_t>(1000, per_shard / 20));
}

Scenario U8NotAMultipleOfTile() {
  return {.name = "U8_NotAMultipleOfTile",
          .global = {6, 100, 200},
          .trainer_shards = {2, 4, 1},
          .destination = {.start = {3, 0, 0}, .size = {3, 100, 200}},
          .tiles = {xla::Tile({32, 128}), xla::Tile({4, 1})},
          .format = StagingFormat::kDeviceTiled,
          .expected_sources = 4};
}

Scenario Bf16_2dMultiPage() {
  return {.name = "Bf16_2dMultiPage",
          .global = {512, 2048},
          .trainer_shards = {4, 2},
          .destination = {.start = {0, 1024}, .size = {512, 1024}},
          .tiles = {xla::Tile({8, 128}), xla::Tile({2, 1})},
          .format = StagingFormat::kDeviceTiled,
          .expected_sources = 4,
          .dtype = xla::BF16,
          .element_size = 2};
}

std::vector<Scenario> RepresentativeScenarios() {
  return {U8NotAMultipleOfTile(), Bf16_2dMultiPage()};
}

std::vector<Scenario> AllScenarios() {
  using xla::Tile;
  return {
      // 3D 1-byte tensor split along the middle dimension (8 trainer shards).
      {.name = "U8_3dMiddleSplit",
       .global = {8, 512, 256},
       .trainer_shards = {2, 8, 1},
       .destination = {.start = {4, 0, 0}, .size = {4, 512, 256}},
       .tiles = {Tile({32, 128}), Tile({4, 1})},
       .format = StagingFormat::kDeviceTiled,
       .expected_sources = 8},
      // 3D 1-byte tensor split along the last dimension (8 trainer shards).
      {.name = "U8_3dLastDimSplit",
       .global = {8, 256, 512},
       .trainer_shards = {2, 1, 8},
       .destination = {.start = {4, 0, 0}, .size = {4, 256, 512}},
       .tiles = {Tile({32, 128}), Tile({4, 1})},
       .format = StagingFormat::kDeviceTiled,
       .expected_sources = 8},
      // > 2^24 elements (~16.1 MiB) exercises both 1-byte multi-page segments
      // and TileBuffer()'s parallelization path (> 8 MiB).
      {.name = "U8_MultiPageParallel",
       .global = {2, 4096, 4128},
       .trainer_shards = {2, 1, 1},
       .destination = {.start = {1, 0, 0}, .size = {1, 4096, 4128}},
       .tiles = {Tile({32, 128}), Tile({4, 1})},
       .format = StagingFormat::kDeviceTiled,
       .expected_sources = 1},
      U8NotAMultipleOfTile(),
      // Uneven split along the last dimension: 200 / 3 leaves a remainder.
      {.name = "U8_UnevenTrainerShards",
       .global = {4, 70, 200},
       .trainer_shards = {2, 1, 3},
       .destination = {.start = {0, 0, 0}, .size = {2, 70, 200}},
       .tiles = {Tile({32, 128}), Tile({4, 1})},
       .format = StagingFormat::kDeviceTiled,
       .expected_sources = 3},
      {.name = "U8_Logical",
       .global = {16, 96, 256},
       .trainer_shards = {4, 3, 2},
       .destination = {.start = {8, 0, 0}, .size = {8, 96, 256}},
       .tiles = {},
       .format = StagingFormat::kLogical,
       .expected_sources = 12},
      Bf16_2dMultiPage(),
      {.name = "Bf16_3dMultiPage",
       .global = {128, 64, 128},
       .trainer_shards = {2, 2, 1},
       .destination = {.start = {0, 32, 0}, .size = {128, 32, 128}},
       .tiles = {Tile({8, 128}), Tile({2, 1})},
       .format = StagingFormat::kDeviceTiled,
       .expected_sources = 2,
       .dtype = xla::BF16,
       .element_size = 2},
      {.name = "Bf16_NotAMultipleOfTile",
       .global = {6, 100, 200},
       .trainer_shards = {2, 4, 1},
       .destination = {.start = {3, 0, 0}, .size = {3, 100, 200}},
       .tiles = {Tile({8, 128}), Tile({2, 1})},
       .format = StagingFormat::kDeviceTiled,
       .expected_sources = 4,
       .dtype = xla::BF16,
       .element_size = 2},
      {.name = "Bf16_Logical",
       .global = {16, 96, 256},
       .trainer_shards = {4, 2, 1},
       .destination = {.start = {8, 0, 0}, .size = {8, 96, 256}},
       .tiles = {},
       .format = StagingFormat::kLogical,
       .expected_sources = 4,
       .dtype = xla::BF16,
       .element_size = 2},
  };
}

class DeltaEndToEndShapeTest : public testing::TestWithParam<Scenario> {};

INSTANTIATE_TEST_SUITE_P(Shapes, DeltaEndToEndShapeTest,
                         testing::ValuesIn(AllScenarios()),
                         [](const testing::TestParamInfo<Scenario>& info) {
                           return info.param.name;
                         });

TEST_P(DeltaEndToEndShapeTest, PatchedStagingEqualsStagingOfAFullTransfer) {
  const Scenario& scenario = GetParam();
  const uint64_t elements =
      static_cast<uint64_t>(xla::Product(scenario.destination.size));
  const std::vector<uint8_t> old_logical =
      RandomBytes(elements * scenario.element_size, /*seed=*/1);
  std::vector<uint8_t> new_logical = old_logical;
  const size_t changes = std::max<size_t>(2, elements * 19 / 10'000);
  ChangeElements(changes, scenario.element_size, /*seed=*/2, new_logical);

  TF_ASSERT_OK_AND_ASSIGN(
      const EncodedRound round,
      EncodeRound(scenario, old_logical, new_logical, RoomyCapacity(scenario)));
  ASSERT_THAT(round.segments, SizeIs(scenario.expected_sources));
  TF_ASSERT_OK_AND_ASSIGN(Receiver receiver,
                       Receiver::Create(scenario, old_logical));
  TF_ASSERT_OK_AND_ASSIGN(const std::vector<uint8_t> expected_staging,
                       receiver.StagingAfterFullTransfer(new_logical));
  ASSERT_FALSE(BuffersEqual(receiver.staging(), expected_staging));

  TF_ASSERT_OK_AND_ASSIGN(const uint64_t applied,
                       receiver.ApplyRound(scenario, round.sources,
                                           round.layouts, round.segments));
  EXPECT_EQ(applied, changes);
  EXPECT_TRUE(round.sender_staging_is_new);
  EXPECT_TRUE(BuffersEqual(receiver.staging(), expected_staging));
}

class DeltaEndToEndBehaviorTest : public testing::TestWithParam<Scenario> {};

INSTANTIATE_TEST_SUITE_P(Representative, DeltaEndToEndBehaviorTest,
                         testing::ValuesIn(RepresentativeScenarios()),
                         [](const testing::TestParamInfo<Scenario>& info) {
                           return info.param.name;
                         });

TEST_P(DeltaEndToEndBehaviorTest, ZeroChangeRoundLeavesStagingUntouched) {
  const Scenario& scenario = GetParam();
  const uint64_t elements =
      static_cast<uint64_t>(xla::Product(scenario.destination.size));
  const std::vector<uint8_t> old_logical =
      RandomBytes(elements * scenario.element_size, /*seed=*/3);

  TF_ASSERT_OK_AND_ASSIGN(
      const EncodedRound empty_round,
      EncodeRound(scenario, old_logical, old_logical, /*capacity=*/8));
  TF_ASSERT_OK_AND_ASSIGN(Receiver receiver,
                       Receiver::Create(scenario, old_logical));
  const std::vector<uint8_t> initial_staging = receiver.staging();
  TF_ASSERT_OK_AND_ASSIGN(
      const uint64_t zero_applied,
      receiver.ApplyRound(scenario, empty_round.sources, empty_round.layouts,
                          empty_round.segments));
  EXPECT_EQ(zero_applied, 0);
  for (const EncodeResult& r : empty_round.results) {
    EXPECT_EQ(r.status, SegmentStatus::kOk);
    EXPECT_EQ(r.entry_count, 0);
  }
  EXPECT_TRUE(BuffersEqual(receiver.staging(), initial_staging));
}

TEST_P(DeltaEndToEndBehaviorTest, SecondApplyIsIdempotent) {
  const Scenario& scenario = GetParam();
  const uint64_t elements =
      static_cast<uint64_t>(xla::Product(scenario.destination.size));
  const std::vector<uint8_t> old_logical =
      RandomBytes(elements * scenario.element_size, /*seed=*/3);
  std::vector<uint8_t> new_logical = old_logical;
  ChangeElements(elements / 1000 + 2, scenario.element_size, /*seed=*/4,
                 new_logical);

  TF_ASSERT_OK_AND_ASSIGN(
      const EncodedRound round,
      EncodeRound(scenario, old_logical, new_logical, RoomyCapacity(scenario)));
  TF_ASSERT_OK_AND_ASSIGN(Receiver receiver,
                       Receiver::Create(scenario, old_logical));
  ASSERT_OK(receiver.ApplyRound(scenario, round.sources, round.layouts,
                                round.segments));
  const std::vector<uint8_t> after_first = receiver.staging();
  ASSERT_OK(receiver.ApplyRound(scenario, round.sources, round.layouts,
                                round.segments));
  EXPECT_TRUE(BuffersEqual(receiver.staging(), after_first));
}

TEST_P(DeltaEndToEndBehaviorTest, OverflowSegmentLeavesStagingUntouched) {
  const Scenario& scenario = GetParam();
  const uint64_t elements =
      static_cast<uint64_t>(xla::Product(scenario.destination.size));
  const std::vector<uint8_t> old_logical =
      RandomBytes(elements * scenario.element_size, /*seed=*/6);
  std::vector<uint8_t> new_logical = old_logical;
  constexpr uint32_t kCapacity = 16;
  TF_ASSERT_OK_AND_ASSIGN(
      const std::vector<ElementBox> sources,
      SourceBoxesOfPatchSegments(scenario.global, scenario.trainer_shards,
                                 scenario.destination));
  // Start at `step` so the sparse perturbations stay disjoint from the
  // shard-0 overflow rows starting at index 0 below.
  const uint64_t step = elements / 7 + 1;
  for (uint64_t i = step; i < elements; i += step) {
    new_logical[i * scenario.element_size] ^= 0x5A;
  }
  const size_t rank = scenario.destination.size.size();
  ASSERT_GT(sources[0].size[rank - 2], kCapacity);
  for (size_t row = 0; row <= kCapacity; ++row) {
    const uint64_t elem = row * scenario.destination.size[rank - 1];
    ASSERT_LT(elem, step);
    new_logical[elem * scenario.element_size] ^= 0xA5;
  }
  TF_ASSERT_OK_AND_ASSIGN(
      const EncodedRound round,
      EncodeRound(scenario, old_logical, new_logical, kCapacity));
  size_t overflowed = 0;
  size_t ok = 0;
  for (const EncodeResult& r : round.results) {
    overflowed += r.status == SegmentStatus::kOverflow;
    ok += r.status == SegmentStatus::kOk;
  }
  ASSERT_GE(overflowed, 1);
  ASSERT_GE(ok, 1);
  TF_ASSERT_OK_AND_ASSIGN(Receiver receiver,
                       Receiver::Create(scenario, old_logical));
  const std::vector<uint8_t> staging_before = receiver.staging();
  EXPECT_THAT(receiver.ApplyRound(scenario, round.sources, round.layouts,
                                  round.segments),
              StatusIs(absl::StatusCode::kAborted));
  EXPECT_TRUE(round.sender_staging_is_new);
  EXPECT_TRUE(BuffersEqual(receiver.staging(), staging_before));
}

TEST_P(DeltaEndToEndBehaviorTest, CorruptSegmentLeavesStagingUntouched) {
  const Scenario& scenario = GetParam();
  const uint64_t elements =
      static_cast<uint64_t>(xla::Product(scenario.destination.size));
  const std::vector<uint8_t> old_logical =
      RandomBytes(elements * scenario.element_size, /*seed=*/6);
  std::vector<uint8_t> new_logical = old_logical;
  ChangeElements(elements / 1000 + 2, scenario.element_size, /*seed=*/8,
                 new_logical);
  TF_ASSERT_OK_AND_ASSIGN(
      EncodedRound round,
      EncodeRound(scenario, old_logical, new_logical, RoomyCapacity(scenario)));
  ASSERT_GT(round.results.back().entry_count, 0);
  round.segments.back()[round.layouts.back().entries_offset()] ^= 0x100;
  TF_ASSERT_OK_AND_ASSIGN(Receiver receiver,
                       Receiver::Create(scenario, old_logical));
  const std::vector<uint8_t> staging_before = receiver.staging();
  EXPECT_THAT(receiver.ApplyRound(scenario, round.sources, round.layouts,
                                  round.segments),
              StatusIs(absl::StatusCode::kDataLoss));
  EXPECT_TRUE(BuffersEqual(receiver.staging(), staging_before));
}

TEST_P(DeltaEndToEndBehaviorTest, ThreeRoundsOfDeltasTrackFullTransfers) {
  const Scenario& scenario = GetParam();
  const uint64_t elements =
      static_cast<uint64_t>(xla::Product(scenario.destination.size));
  std::vector<uint8_t> logical =
      RandomBytes(elements * scenario.element_size, /*seed=*/9);
  TF_ASSERT_OK_AND_ASSIGN(Receiver receiver, Receiver::Create(scenario, logical));

  for (int round_number = 0; round_number < 3; ++round_number) {
    SCOPED_TRACE(absl::StrCat("round ", round_number));
    std::vector<uint8_t> new_logical = logical;
    ChangeElements(300, scenario.element_size, /*seed=*/10 + round_number,
                   new_logical);
    TF_ASSERT_OK_AND_ASSIGN(
        const EncodedRound round,
        EncodeRound(scenario, logical, new_logical, /*capacity=*/1000));
    ASSERT_OK(receiver.ApplyRound(scenario, round.sources, round.layouts,
                                  round.segments));
    TF_ASSERT_OK_AND_ASSIGN(const std::vector<uint8_t> expected_staging,
                         receiver.StagingAfterFullTransfer(new_logical));
    EXPECT_TRUE(BuffersEqual(receiver.staging(), expected_staging));
    logical = std::move(new_logical);
  }
}

TEST(DeltaEndToEndSkipTest, PartiallyOverlappingSourceSkipsOffDeviceElements) {
  const Scenario scenario = {
      .name = "PartialOverlap",
      .global = {32, 256},
      .destination = {.start = {8, 64}, .size = {16, 128}},
      .tiles = {xla::Tile({8, 128}), xla::Tile({2, 1})},
      .format = StagingFormat::kDeviceTiled,
      .dtype = xla::BF16,
      .element_size = 2};
  const ElementBox whole = {.start = {0, 0}, .size = scenario.global};
  const ElementBox source = {.start = {0, 0}, .size = {20, 160}};

  const std::vector<uint8_t> old_global =
      RandomBytes(static_cast<uint64_t>(xla::Product(scenario.global)) *
                      scenario.element_size,
                  /*seed=*/21);
  std::vector<uint8_t> new_global = old_global;
  // 3 inside overlap [8, 20) x [64, 160), 4 inside `source` outside dest.
  for (const auto& [row, col] :
       std::vector<std::pair<int64_t, int64_t>>{{8, 64},
                                                {13, 100},
                                                {19, 159},
                                                {0, 0},
                                                {7, 100},
                                                {12, 63},
                                                {19, 0}}) {
    const size_t pos = static_cast<size_t>(row * scenario.global[1] + col) * 2;
    new_global[pos] ^= 0x5A;
    new_global[pos + 1] ^= 0xA5;
  }

  std::vector<uint8_t> sender_staging =
      ExtractBox(whole, old_global, source, scenario.element_size);
  const std::vector<uint8_t> new_source =
      ExtractBox(whole, new_global, source, scenario.element_size);
  const SegmentLayout seg_layout =
      LayoutOrDie(static_cast<uint64_t>(xla::Product(source.size)),
                  /*capacity=*/16, scenario.element_size);
  std::vector<uint32_t> segment(seg_layout.total_words());
  ASSERT_OK(EncodeSegment(
      seg_layout,
      {.base_generation = kBaseGeneration, .new_generation = kNewGeneration},
      new_source, absl::MakeSpan(sender_staging), absl::MakeSpan(segment)));
  TF_ASSERT_OK_AND_ASSIGN(const ValidatedSegment validated,
                       ValidateSegment(seg_layout, segment,
                                       {.base_generation = kBaseGeneration,
                                        .new_generation = kNewGeneration}));

  TF_ASSERT_OK_AND_ASSIGN(
      Receiver receiver,
      Receiver::Create(scenario,
                       ExtractBox(whole, old_global, scenario.destination,
                                  scenario.element_size)));
  TF_ASSERT_OK_AND_ASSIGN(
      const std::vector<uint8_t> expected_staging,
      receiver.StagingAfterFullTransfer(ExtractBox(
          whole, new_global, scenario.destination, scenario.element_size)));
  TF_ASSERT_OK_AND_ASSIGN(
      const TiledIndexMapper mapper,
      TiledIndexMapper::Create(scenario.global, source, scenario.destination,
                               receiver.layout()));
  TF_ASSERT_OK_AND_ASSIGN(
      const ApplyResult applied,
      ApplySegment(validated, receiver.mutable_staging(),
                   [&](absl::Span<const uint64_t> source_indices,
                       absl::Span<uint64_t> positions) {
                     mapper.MapSorted(source_indices, positions);
                   }));
  EXPECT_EQ(applied.applied_elements, 3);
  EXPECT_EQ(applied.skipped_elements, 4);
  EXPECT_TRUE(BuffersEqual(receiver.staging(), expected_staging));
}

TEST(DeltaPacked4BitEndToEndTest, MatchesTileBufferAcrossLayoutsAndShards) {
  struct Case {
    std::string name;
    std::vector<int64_t> global_nibbles;
    std::vector<int64_t> trainer_shards;  // in packed byte-pair coords
    ElementBox dest_pairs;
    std::vector<xla::Tile> tiles;
    StagingFormat format;
  };
  const std::vector<Case> cases = {
      {
          .name = "logical_fp4",
          .global_nibbles = {4, 64, 256},
          .trainer_shards = {2, 2, 1},
          .dest_pairs = {.start = {2, 0, 0}, .size = {2, 64, 128}},
          .tiles = {xla::Tile({8, 128}), xla::Tile({8, 1})},
          .format = StagingFormat::kLogical,
      },
      {
          .name = "aligned_t8x128_e4",
          .global_nibbles = {4, 64, 256},
          .trainer_shards = {2, 4, 2},
          .dest_pairs = {.start = {2, 0, 0}, .size = {2, 64, 128}},
          .tiles = {xla::Tile({8, 128}), xla::Tile({8, 1})},
          .format = StagingFormat::kDeviceTiled,
      },
      {
          .name = "padded_2x13x130_t8x128_e4",
          .global_nibbles = {2, 13, 130},
          .trainer_shards = {1, 1, 1},
          .dest_pairs = {.start = {0, 0, 0}, .size = {2, 13, 65}},
          .tiles = {xla::Tile({8, 128}), xla::Tile({8, 1})},
          .format = StagingFormat::kDeviceTiled,
      },
      {
          .name = "tile_w1_splits_pair_across_tiles",
          .global_nibbles = {2, 8, 16},
          .trainer_shards = {1, 2, 2},
          .dest_pairs = {.start = {0, 0, 0}, .size = {2, 8, 8}},
          .tiles = {xla::Tile({2, 1}), xla::Tile({2, 1})},
          .format = StagingFormat::kDeviceTiled,
      },
  };

  for (const Case& c : cases) {
    SCOPED_TRACE(c.name);
    const std::vector<int64_t> global_pairs = {
        c.global_nibbles[0], c.global_nibbles[1], c.global_nibbles[2] / 2};
    const ElementBox whole_pairs = {.start = {0, 0, 0}, .size = global_pairs};
    xla::Shape dest_shape = xla::ShapeUtil::MakeShapeWithDenseLayout(
        xla::F4E2M1FN,
        {c.dest_pairs.size[0], c.dest_pairs.size[1], c.dest_pairs.size[2] * 2},
        {2, 1, 0}, c.tiles);
    dest_shape.mutable_layout()->set_element_size_in_bits(4);

    const std::vector<uint8_t> old_global =
        RandomBytes(static_cast<uint64_t>(xla::Product(global_pairs)),
                    /*seed=*/101);
    std::vector<uint8_t> new_global = old_global;
    ChangeElements(/*count=*/32, /*element_size=*/1, /*seed=*/202, new_global);

    const std::vector<uint8_t> old_dest_logical =
        ExtractBox(whole_pairs, old_global, c.dest_pairs, /*element_size=*/1);
    const std::vector<uint8_t> new_dest_logical =
        ExtractBox(whole_pairs, new_global, c.dest_pairs, /*element_size=*/1);

    std::vector<uint8_t> staging;
    std::vector<uint8_t> expected;
    if (c.format == StagingFormat::kLogical) {
      staging = old_dest_logical;
      expected = new_dest_logical;
    } else {
      TF_ASSERT_OK_AND_ASSIGN(const int64_t tiled_bytes,
                           GetTiledBufferBytes(dest_shape));
      staging.assign(tiled_bytes, 0);
      expected.assign(tiled_bytes, 0);
      ASSERT_OK(TileBuffer(old_dest_logical.data(), staging.data(), dest_shape,
                           dest_shape.layout()));
      ASSERT_OK(TileBuffer(new_dest_logical.data(), expected.data(), dest_shape,
                           dest_shape.layout()));
    }

    TF_ASSERT_OK_AND_ASSIGN(
        const StagingLayout layout,
        StagingLayout::Create(dest_shape, dest_shape.layout(), c.format));
    TF_ASSERT_OK_AND_ASSIGN(
        const std::vector<ElementBox> sources,
        SourceBoxesOfPatchSegments(global_pairs, c.trainer_shards,
                                   c.dest_pairs));
    const ElementBox dest_nibbles = {
        .start = {c.dest_pairs.start[0], c.dest_pairs.start[1],
                  c.dest_pairs.start[2] * 2},
        .size = {c.dest_pairs.size[0], c.dest_pairs.size[1],
                 c.dest_pairs.size[2] * 2},
    };
    for (const ElementBox& source : sources) {
      std::vector<uint8_t> sender_staging =
          ExtractBox(whole_pairs, old_global, source, /*element_size=*/1);
      const std::vector<uint8_t> new_source =
          ExtractBox(whole_pairs, new_global, source, /*element_size=*/1);
      const SegmentLayout seg_layout =
          LayoutOrDie(static_cast<uint64_t>(xla::Product(source.size)),
                      /*capacity=*/64, /*element_size=*/1);
      std::vector<uint32_t> segment(seg_layout.total_words());
      ASSERT_OK(EncodeSegment(
          seg_layout,
          {.base_generation = kBaseGeneration, .new_generation = kNewGeneration},
          new_source, absl::MakeSpan(sender_staging), absl::MakeSpan(segment)));
      TF_ASSERT_OK_AND_ASSIGN(
          const ValidatedSegment validated,
          ValidateSegment(seg_layout, segment,
                          {.base_generation = kBaseGeneration,
                           .new_generation = kNewGeneration}));
      const ElementBox source_nibbles = {
          .start = {source.start[0], source.start[1], source.start[2] * 2},
          .size = {source.size[0], source.size[1], source.size[2] * 2},
      };
      TF_ASSERT_OK_AND_ASSIGN(
          const TiledIndexMapper mapper,
          TiledIndexMapper::Create(c.global_nibbles, source_nibbles,
                                   dest_nibbles, layout));
      ASSERT_OK(ApplySegment(
          validated, absl::MakeSpan(staging),
          [&](absl::Span<const uint64_t> source_indices,
              absl::Span<uint64_t> positions) {
            mapper.MapSorted(source_indices, positions);
          },
          ApplyMode::kPacked4BitNibbles));
    }
    EXPECT_TRUE(BuffersEqual(staging, expected));
  }
}

}  // namespace
}  // namespace tpu_raiden::weight_sync::delta

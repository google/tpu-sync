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

#include "tpu_sync/weight_sync/delta/tiling/tiled_index_mapper.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numeric>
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
#include "absl/strings/str_join.h"
#include "absl/types/span.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"
#include "tpu_sync/weight_sync/tiling_utils.h"

namespace tpu_raiden::weight_sync::delta::tiling {
namespace {

using ::absl_testing::StatusIs;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::Eq;
using ::testing::HasSubstr;
using ::testing::SizeIs;

constexpr size_t kMapBatch = 4096;

ElementBox WholeTensor(absl::Span<const int64_t> dimensions) {
  return {.start = std::vector<int64_t>(dimensions.size(), 0),
          .size = std::vector<int64_t>(dimensions.begin(), dimensions.end())};
}

std::vector<uint64_t> AllIndices(uint64_t elements) {
  std::vector<uint64_t> indices(elements);
  std::iota(indices.begin(), indices.end(), uint64_t{0});
  return indices;
}

std::vector<int64_t> Coordinates(absl::Span<const int64_t> dimensions,
                                 uint64_t index) {
  std::vector<int64_t> coordinates(dimensions.size());
  for (size_t d = dimensions.size(); d-- > 0;) {
    const uint64_t size = static_cast<uint64_t>(dimensions[d]);
    coordinates[d] = static_cast<int64_t>(index % size);
    index /= size;
  }
  return coordinates;
}

// Encodes (element_index + 1) digit by digit through TileBuffer() and returns
// the value found at each queried byte offset (0 for padding or out-of-range).
absl::StatusOr<std::vector<uint64_t>> ElementsStoredByTileBuffer(
    const xla::Shape& shape, const xla::Layout& layout,
    absl::Span<const uint64_t> positions) {
  const size_t element_bytes = static_cast<size_t>(
      xla::ShapeUtil::ByteSizeOfPrimitiveType(shape.element_type()));
  const uint64_t elements =
      static_cast<uint64_t>(xla::ShapeUtil::ElementsIn(shape));
  xla::Shape tiled_shape = shape;
  *tiled_shape.mutable_layout() = layout;
  const uint64_t tiled_bytes =
      static_cast<uint64_t>(GetTiledBufferElements(tiled_shape)) *
      element_bytes;

  std::vector<uint8_t> logical(elements * element_bytes);
  std::vector<uint8_t> tiled(tiled_bytes);
  std::vector<uint64_t> stored(positions.size(), 0);
  const size_t digit_bytes = std::min<size_t>(element_bytes, sizeof(uint64_t));
  const int digit_bits = static_cast<int>(8 * digit_bytes);
  for (int shift = 0; shift < 64 && (elements >> shift) != 0;
       shift += digit_bits) {
    for (uint64_t i = 0; i < elements; ++i) {
      const uint64_t digit = (i + 1) >> shift;
      std::memcpy(&logical[i * element_bytes], &digit, digit_bytes);
    }
    std::fill(tiled.begin(), tiled.end(), 0);
    if (absl::Status status =
            TileBuffer(logical.data(), tiled.data(), shape, layout);
        !status.ok()) {
      return status;
    }
    for (size_t q = 0; q < positions.size(); ++q) {
      const uint64_t position = positions[q];
      if (position > tiled_bytes || tiled_bytes - position < element_bytes) {
        continue;
      }
      uint64_t digit = 0;
      std::memcpy(&digit, &tiled[position], digit_bytes);
      stored[q] |= digit << shift;
    }
  }
  return stored;
}

struct MappingReport {
  uint64_t on_device = 0;
  uint64_t wrong_position = 0;
  std::string first_error;

  bool ok() const { return first_error.empty(); }
};

absl::StatusOr<MappingReport> CheckMapper(
    const TiledIndexMapper& mapper, const ElementBox& source_box,
    const ElementBox& destination_box, const xla::Shape& destination_shape,
    StagingFormat format, absl::Span<const uint64_t> source_indices) {
  const size_t rank = source_box.size.size();
  const size_t count = source_indices.size();
  std::vector<uint64_t> positions(count);
  for (size_t begin = 0; begin < count; begin += kMapBatch) {
    const size_t length = std::min(kMapBatch, count - begin);
    mapper.MapSorted(source_indices.subspan(begin, length),
                     absl::MakeSpan(positions).subspan(begin, length));
  }

  MappingReport report;
  auto note_error = [&](std::string msg) {
    if (report.first_error.empty()) report.first_error = std::move(msg);
  };
  std::vector<uint64_t> on_device_positions;
  std::vector<uint64_t> expected_elements;
  std::vector<uint64_t> checked_indices;
  for (size_t i = 0; i < count; ++i) {
    const uint64_t single = mapper.Map(source_indices[i]);
    if (single != positions[i]) {
      note_error(absl::StrCat("index ", source_indices[i], ": MapSorted=",
                              positions[i], " vs Map=", single));
    }
    const std::vector<int64_t> coords =
        Coordinates(source_box.size, source_indices[i]);
    bool inside = true;
    uint64_t dst_index = 0;
    for (size_t d = 0; d < rank; ++d) {
      const int64_t local =
          source_box.start[d] + coords[d] - destination_box.start[d];
      if (local < 0 || local >= destination_box.size[d]) {
        inside = false;
        break;
      }
      dst_index = dst_index * static_cast<uint64_t>(destination_box.size[d]) +
                  static_cast<uint64_t>(local);
    }
    if (inside) ++report.on_device;
    if (inside != (positions[i] != kElementNotOnDevice)) {
      note_error(absl::StrCat("index ", source_indices[i], " at [",
                              absl::StrJoin(coords, ","), "] is ",
                              inside ? "inside" : "outside", " but mapped to ",
                              positions[i]));
      continue;
    }
    if (inside) {
      on_device_positions.push_back(positions[i]);
      expected_elements.push_back(dst_index + 1);
      checked_indices.push_back(source_indices[i]);
    }
  }

  const uint64_t element_bytes =
      static_cast<uint64_t>(xla::ShapeUtil::ByteSizeOfPrimitiveType(
          destination_shape.element_type()));
  std::vector<uint64_t> held_elements;
  if (format == StagingFormat::kLogical) {
    held_elements.resize(on_device_positions.size());
    for (size_t i = 0; i < on_device_positions.size(); ++i) {
      const uint64_t p = on_device_positions[i];
      held_elements[i] = p % element_bytes == 0 ? p / element_bytes + 1 : 0;
    }
  } else {
    absl::StatusOr<std::vector<uint64_t>> stored = ElementsStoredByTileBuffer(
        destination_shape, destination_shape.layout(), on_device_positions);
    if (!stored.ok()) return stored.status();
    held_elements = *std::move(stored);
  }
  const uint64_t dst_bytes = mapper.destination_bytes();
  for (size_t i = 0; i < on_device_positions.size(); ++i) {
    const uint64_t p = on_device_positions[i];
    const bool in_buffer = p <= dst_bytes && dst_bytes - p >= element_bytes;
    if (!in_buffer || held_elements[i] != expected_elements[i]) {
      ++report.wrong_position;
      note_error(absl::StrCat(
          "index ", checked_indices[i], " expected element ",
          expected_elements[i] - 1, " at byte ", p, ", got ",
          held_elements[i] == 0 ? std::string("none")
                                : absl::StrCat(held_elements[i] - 1)));
    }
  }
  return report;
}

// Which TileBuffer() code path a layout takes.
enum class TilePath {
  kNoTiles,
  kRowMajor,
  kColumnMajor,
  kGeneric,
};

struct LayoutCase {
  std::string name;
  TilePath path;
  xla::PrimitiveType element_type;
  std::vector<int64_t> dimensions;
  std::vector<int64_t> minor_to_major;
  std::vector<xla::Tile> tiles;
};

std::ostream& operator<<(std::ostream& os, const LayoutCase& layout_case) {
  return os << layout_case.name;
}

xla::Shape ShapeOf(const LayoutCase& layout_case) {
  return xla::ShapeUtil::MakeShapeWithDenseLayout(
      layout_case.element_type, layout_case.dimensions,
      layout_case.minor_to_major, layout_case.tiles);
}

TilePath TilePathOf(const xla::Shape& shape) {
  if (shape.layout().tiles().empty()) return TilePath::kNoTiles;
  if (IsStandardRowMajorTiled(shape, shape.layout())) {
    return TilePath::kRowMajor;
  }
  if (IsStandardColMajorTiled(shape, shape.layout())) {
    return TilePath::kColumnMajor;
  }
  return TilePath::kGeneric;
}

std::vector<LayoutCase> SmallLayoutCases() {
  using xla::Tile;
  return {
      // No tiles: TileBuffer() copies the bytes regardless of minor_to_major.
      {"NoTilesRowMajor",
       TilePath::kNoTiles,
       xla::S8,
       {3, 5, 7},
       {2, 1, 0},
       {}},
      {"NoTilesPermuted",
       TilePath::kNoTiles,
       xla::BF16,
       {3, 5, 7},
       {0, 2, 1},
       {}},

      // Row-major, one 2D tile.
      {"RowMajor2dExact",
       TilePath::kRowMajor,
       xla::S8,
       {16, 256},
       {1, 0},
       {Tile({8, 128})}},
      {"RowMajor2dPadded",
       TilePath::kRowMajor,
       xla::S8,
       {13, 300},
       {1, 0},
       {Tile({8, 128})}},
      {"RowMajor2dSmallTile",
       TilePath::kRowMajor,
       xla::F32,
       {5, 7},
       {1, 0},
       {Tile({4, 4})}},
      {"RowMajor2dSingleTileColumn",
       TilePath::kRowMajor,
       xla::BF16,
       {24, 128},
       {1, 0},
       {Tile({8, 128})}},
      {"RowMajor2dSingleRow",
       TilePath::kRowMajor,
       xla::BF16,
       {1, 300},
       {1, 0},
       {Tile({8, 128})}},
      {"RowMajor3dPadded",
       TilePath::kRowMajor,
       xla::BF16,
       {3, 13, 300},
       {2, 1, 0},
       {Tile({8, 128})}},
      {"RowMajor4dPadded",
       TilePath::kRowMajor,
       xla::S8,
       {2, 3, 9, 130},
       {3, 2, 1, 0},
       {Tile({8, 128})}},

      // Row-major, 2D tile with packed sub-tiles (2x1 for 2B, 4x1 for 1B).
      {"RowMajorPacked2Exact",
       TilePath::kRowMajor,
       xla::BF16,
       {16, 256},
       {1, 0},
       {Tile({8, 128}), Tile({2, 1})}},
      {"RowMajorPacked2Padded",
       TilePath::kRowMajor,
       xla::BF16,
       {3, 13, 300},
       {2, 1, 0},
       {Tile({8, 128}), Tile({2, 1})}},
      {"RowMajorPacked4Exact",
       TilePath::kRowMajor,
       xla::S8,
       {2, 64, 256},
       {2, 1, 0},
       {Tile({32, 128}), Tile({4, 1})}},
      {"RowMajorPacked4Padded",
       TilePath::kRowMajor,
       xla::U8,
       {3, 45, 300},
       {2, 1, 0},
       {Tile({32, 128}), Tile({4, 1})}},
      {"RowMajorPacked4SmallTile",
       TilePath::kRowMajor,
       xla::S8,
       {5, 11, 9},
       {2, 1, 0},
       {Tile({4, 4}), Tile({4, 1})}},

      // Row-major, rank 1.
      {"Rank1Tile1d",
       TilePath::kRowMajor,
       xla::BF16,
       {1000},
       {0},
       {Tile({128})}},
      {"Rank1Tile1dNested",
       TilePath::kRowMajor,
       xla::BF16,
       {3000},
       {0},
       {Tile({1024}), Tile({128})}},
      {"Rank1Tile2d",
       TilePath::kRowMajor,
       xla::BF16,
       {1000},
       {0},
       {Tile({8, 128})}},
      {"Rank1Tile2dPacked2",
       TilePath::kRowMajor,
       xla::BF16,
       {1000},
       {0},
       {Tile({8, 128}), Tile({2, 1})}},
      {"Rank1Packed2",
       TilePath::kRowMajor,
       xla::BF16,
       {1000},
       {0},
       {Tile({128}), Tile({2, 1})}},
      {"Rank1Packed4",
       TilePath::kRowMajor,
       xla::S8,
       {1000},
       {0},
       {Tile({128}), Tile({4, 1})}},
      {"Rank1NestedPacked2",
       TilePath::kRowMajor,
       xla::BF16,
       {3000},
       {0},
       {Tile({1024}), Tile({128}), Tile({2, 1})}},
      {"Rank1NestedPacked4",
       TilePath::kRowMajor,
       xla::S8,
       {5000},
       {0},
       {Tile({1024}), Tile({128}), Tile({4, 1})}},

      // Column-major.
      {"ColumnMajor2d",
       TilePath::kColumnMajor,
       xla::BF16,
       {300, 13},
       {0, 1},
       {Tile({8, 128})}},
      {"ColumnMajor2dExact",
       TilePath::kColumnMajor,
       xla::S8,
       {256, 16},
       {0, 1},
       {Tile({8, 128})}},
      {"ColumnMajorPacked2",
       TilePath::kColumnMajor,
       xla::BF16,
       {300, 13},
       {0, 1},
       {Tile({8, 128}), Tile({2, 1})}},
      {"ColumnMajorPacked2F32",
       TilePath::kColumnMajor,
       xla::F32,
       {300, 13},
       {0, 1},
       {Tile({8, 128}), Tile({2, 1})}},
      {"ColumnMajor3dPacked4",
       TilePath::kColumnMajor,
       xla::S8,
       {3, 300, 13},
       {1, 2, 0},
       {Tile({8, 128}), Tile({4, 1})}},

      // Generic XLA-indexed layouts.
      {"Generic2dTile1d",
       TilePath::kGeneric,
       xla::BF16,
       {13, 300},
       {1, 0},
       {Tile({128})}},
      {"GenericPacked2F32",
       TilePath::kGeneric,
       xla::F32,
       {13, 300},
       {1, 0},
       {Tile({8, 128}), Tile({2, 1})}},
      {"GenericPermuted3d",
       TilePath::kGeneric,
       xla::S8,
       {5, 13, 30},
       {1, 0, 2},
       {Tile({4, 8})}},
      {"GenericTile3d",
       TilePath::kGeneric,
       xla::S8,
       {5, 13, 30},
       {2, 1, 0},
       {Tile({2, 4, 8})}},
  };
}

class TiledLayoutTest : public testing::TestWithParam<LayoutCase> {};

INSTANTIATE_TEST_SUITE_P(SmallShapes, TiledLayoutTest,
                         testing::ValuesIn(SmallLayoutCases()),
                         [](const testing::TestParamInfo<LayoutCase>& info) {
                           return info.param.name;
                         });

TEST_P(TiledLayoutTest, TakesTheIntendedTileBufferPath) {
  EXPECT_EQ(TilePathOf(ShapeOf(GetParam())), GetParam().path);
}

TEST_P(TiledLayoutTest, StagingBufferSizeMatchesTileBuffer) {
  const xla::Shape shape = ShapeOf(GetParam());
  const int64_t element_bytes =
      xla::ShapeUtil::ByteSizeOfPrimitiveType(shape.element_type());

  TF_ASSERT_OK_AND_ASSIGN(const StagingLayout tiled,
                       StagingLayout::Create(shape, shape.layout(),
                                             StagingFormat::kDeviceTiled));
  EXPECT_EQ(
      tiled.staging_bytes(),
      static_cast<uint64_t>(GetTiledBufferElements(shape) * element_bytes));
  EXPECT_EQ(tiled.element_bytes(), element_bytes);
  EXPECT_THAT(tiled.dimensions(), ElementsAreArray(shape.dimensions()));
}

TEST_P(TiledLayoutTest, EveryElementIsWhereTileBufferPutsIt) {
  const xla::Shape shape = ShapeOf(GetParam());
  const ElementBox whole = WholeTensor(shape.dimensions());
  const uint64_t elements =
      static_cast<uint64_t>(xla::ShapeUtil::ElementsIn(shape));
  TF_ASSERT_OK_AND_ASSIGN(const StagingLayout layout,
                       StagingLayout::Create(shape, shape.layout(),
                                             StagingFormat::kDeviceTiled));
  TF_ASSERT_OK_AND_ASSIGN(
      const TiledIndexMapper mapper,
      TiledIndexMapper::Create(shape.dimensions(), whole, whole, layout));

  TF_ASSERT_OK_AND_ASSIGN(
      const MappingReport report,
      CheckMapper(mapper, whole, whole, shape, StagingFormat::kDeviceTiled,
                  AllIndices(elements)));
  EXPECT_TRUE(report.ok()) << report.first_error;
  EXPECT_EQ(report.on_device, elements);
  EXPECT_EQ(mapper.source_elements(), elements);
  EXPECT_EQ(mapper.mapped_elements(), elements);
}

TEST_P(TiledLayoutTest, PositionAgreesWithXlaNestedTilingIndex) {
  const xla::Shape shape = ShapeOf(GetParam());
  if (GetParam().path == TilePath::kNoTiles) {
    GTEST_SKIP() << "TileBuffer() ignores the dimension order without tiles";
  }
  const uint64_t element_bytes =
      xla::ShapeUtil::ByteSizeOfPrimitiveType(shape.element_type());
  TF_ASSERT_OK_AND_ASSIGN(const StagingLayout layout,
                       StagingLayout::Create(shape, shape.layout(),
                                             StagingFormat::kDeviceTiled));

  uint64_t differences = 0;
  xla::ShapeUtil::ForEachIndexNoStatus(
      shape, [&](absl::Span<const int64_t> indices) {
        const uint64_t expected =
            xla::LayoutUtil::LinearIndexForNestedTiling(shape, indices) *
            element_bytes;
        if (layout.Position(indices) != expected) ++differences;
        return true;
      });
  EXPECT_EQ(differences, 0);
}

TEST(TiledIndexMapperTest, LogicalFormatIsRowMajorAcrossRanksAndDtypes) {
  const std::vector<xla::Shape> shapes = {
      xla::ShapeUtil::MakeShape(xla::S8, {19}),
      xla::ShapeUtil::MakeShape(xla::BF16, {4, 6}),
      xla::ShapeUtil::MakeShape(xla::F32, {3, 5, 7}),
      xla::ShapeUtil::MakeShape(xla::S8, {2, 3, 4, 5}),
  };
  for (const xla::Shape& shape : shapes) {
    SCOPED_TRACE(shape.ToString());
    const ElementBox whole = WholeTensor(shape.dimensions());
    const uint64_t elements =
        static_cast<uint64_t>(xla::ShapeUtil::ElementsIn(shape));
    const uint64_t elem_bytes =
        xla::ShapeUtil::ByteSizeOfPrimitiveType(shape.element_type());
    TF_ASSERT_OK_AND_ASSIGN(
        const StagingLayout layout,
        StagingLayout::Create(shape, xla::Layout(), StagingFormat::kLogical));
    EXPECT_EQ(layout.staging_bytes(), elements * elem_bytes);
    TF_ASSERT_OK_AND_ASSIGN(
        const TiledIndexMapper mapper,
        TiledIndexMapper::Create(shape.dimensions(), whole, whole, layout));
    TF_ASSERT_OK_AND_ASSIGN(
        const MappingReport report,
        CheckMapper(mapper, whole, whole, shape, StagingFormat::kLogical,
                    AllIndices(elements)));
    EXPECT_TRUE(report.ok()) << report.first_error;
    EXPECT_EQ(report.on_device, elements);
  }
}

TEST(TiledIndexMapperTest, SourceBoxesOverlapDestinationInEveryWay) {
  const std::vector<xla::Shape> shapes = {
      xla::ShapeUtil::MakeShapeWithDenseLayout(xla::BF16, {19}, {0},
                                               {xla::Tile({8})}),
      xla::ShapeUtil::MakeShapeWithDenseLayout(
          xla::BF16, {13, 20}, {1, 0}, {xla::Tile({8, 16}), xla::Tile({2, 1})}),
      xla::ShapeUtil::MakeShapeWithDenseLayout(
          xla::S8, {3, 11, 17}, {2, 1, 0},
          {xla::Tile({8, 16}), xla::Tile({4, 1})}),
      xla::ShapeUtil::MakeShapeWithDenseLayout(
          xla::S8, {2, 3, 5, 9}, {3, 2, 1, 0}, {xla::Tile({4, 8})}),
  };
  for (const xla::Shape& shape : shapes) {
    SCOPED_TRACE(shape.ToString());
    const size_t rank = shape.dimensions().size();
    std::vector<int64_t> global(rank);
    ElementBox destination;
    destination.start.resize(rank);
    destination.size.assign(shape.dimensions().begin(),
                            shape.dimensions().end());
    for (size_t d = 0; d < rank; ++d) {
      destination.start[d] = 1 + static_cast<int64_t>(d % 2);
      global[d] = destination.start[d] + destination.size[d] + 2;
    }
    ElementBox low_corner, high_corner, inside;
    ElementBox outside = WholeTensor(global);
    outside.size[0] = destination.start[0];
    for (size_t d = 0; d < rank; ++d) {
      const int64_t half = global[d] / 2;
      low_corner.start.push_back(0);
      low_corner.size.push_back(half + 1);
      high_corner.start.push_back(half);
      high_corner.size.push_back(global[d] - half);
      const int64_t margin = destination.size[d] >= 3 ? 1 : 0;
      inside.start.push_back(destination.start[d] + margin);
      inside.size.push_back(destination.size[d] - 2 * margin);
    }
    static constexpr const char* kSourceNames[] = {
        "whole", "low_corner", "high_corner", "inside", "outside"};
    const std::vector<ElementBox> sources = {WholeTensor(global), low_corner,
                                             high_corner, inside, outside};

    TF_ASSERT_OK_AND_ASSIGN(const StagingLayout layout,
                         StagingLayout::Create(shape, shape.layout(),
                                               StagingFormat::kDeviceTiled));
    for (size_t s = 0; s < sources.size(); ++s) {
      SCOPED_TRACE(kSourceNames[s]);
      TF_ASSERT_OK_AND_ASSIGN(
          const TiledIndexMapper mapper,
          TiledIndexMapper::Create(global, sources[s], destination, layout));
      TF_ASSERT_OK_AND_ASSIGN(const MappingReport report,
                           CheckMapper(mapper, sources[s], destination, shape,
                                       StagingFormat::kDeviceTiled,
                                       AllIndices(static_cast<uint64_t>(
                                           xla::Product(sources[s].size)))));
      EXPECT_TRUE(report.ok()) << report.first_error;
      EXPECT_EQ(report.on_device, mapper.mapped_elements());
      if (s == 0) {
        EXPECT_EQ(mapper.mapped_elements(),
                  static_cast<uint64_t>(xla::Product(destination.size)));
      } else if (s == sources.size() - 1) {
        EXPECT_EQ(mapper.mapped_elements(), 0);
      }
    }
  }
}

TEST(TiledIndexMapperTest, ThirtyTwoSourceBoxesCoverTheDestinationExactlyOnce) {
  const std::vector<int64_t> global = {16, 64, 32};
  const std::vector<int64_t> shards = {8, 32, 1};
  const ElementBox destination = {.start = {6, 0, 0}, .size = {2, 64, 32}};
  const xla::Shape shape = xla::ShapeUtil::MakeShapeWithDenseLayout(
      xla::S8, destination.size, {2, 1, 0},
      {xla::Tile({8, 16}), xla::Tile({4, 1})});
  TF_ASSERT_OK_AND_ASSIGN(const StagingLayout layout,
                       StagingLayout::Create(shape, shape.layout(),
                                             StagingFormat::kDeviceTiled));
  TF_ASSERT_OK_AND_ASSIGN(const std::vector<ElementBox> sources,
                       SourceBoxesOfPatchSegments(global, shards, destination));
  ASSERT_THAT(sources, SizeIs(32));

  std::vector<int> hits(layout.staging_bytes(), 0);
  for (const ElementBox& source : sources) {
    TF_ASSERT_OK_AND_ASSIGN(
        const TiledIndexMapper mapper,
        TiledIndexMapper::Create(global, source, destination, layout));
    const std::vector<uint64_t> indices =
        AllIndices(static_cast<uint64_t>(xla::Product(source.size)));
    TF_ASSERT_OK_AND_ASSIGN(const MappingReport report,
                         CheckMapper(mapper, source, destination, shape,
                                     StagingFormat::kDeviceTiled, indices));
    ASSERT_TRUE(report.ok()) << report.first_error;
    ASSERT_EQ(report.on_device, indices.size());
    for (uint64_t index : indices) ++hits[mapper.Map(index)];
  }
  EXPECT_THAT(hits, Each(Eq(1)));
}

TEST(TiledIndexMapperTest, CheckerReportsPositionsOfADifferentTiling) {
  const std::vector<int64_t> dimensions = {2, 64, 256};
  const xla::Shape tile32 = xla::ShapeUtil::MakeShapeWithDenseLayout(
      xla::S8, dimensions, {2, 1, 0},
      {xla::Tile({32, 128}), xla::Tile({4, 1})});
  const xla::Shape tile8 = xla::ShapeUtil::MakeShapeWithDenseLayout(
      xla::S8, dimensions, {2, 1, 0}, {xla::Tile({8, 128}), xla::Tile({4, 1})});
  const ElementBox whole = WholeTensor(dimensions);
  const uint64_t elements = static_cast<uint64_t>(xla::Product(dimensions));
  TF_ASSERT_OK_AND_ASSIGN(const StagingLayout layout,
                       StagingLayout::Create(tile8, tile8.layout(),
                                             StagingFormat::kDeviceTiled));
  TF_ASSERT_OK_AND_ASSIGN(
      const TiledIndexMapper mapper,
      TiledIndexMapper::Create(dimensions, whole, whole, layout));

  TF_ASSERT_OK_AND_ASSIGN(
      const MappingReport against_other_tiling,
      CheckMapper(mapper, whole, whole, tile32, StagingFormat::kDeviceTiled,
                  AllIndices(elements)));
  TF_ASSERT_OK_AND_ASSIGN(
      const MappingReport against_logical,
      CheckMapper(mapper, whole, whole, tile8, StagingFormat::kLogical,
                  AllIndices(elements)));
  EXPECT_FALSE(against_other_tiling.ok());
  EXPECT_GT(against_other_tiling.wrong_position, elements / 2);
  EXPECT_FALSE(against_logical.ok());
  EXPECT_GT(against_logical.wrong_position, elements / 2);
}

TEST(TiledIndexMapperTest, SourceBoxOfAnotherDeviceMapsNothing) {
  const std::vector<int64_t> global = {16, 64, 32};
  const ElementBox destination = {.start = {6, 0, 0}, .size = {2, 64, 32}};
  const ElementBox other_device = {.start = {8, 2, 0}, .size = {2, 2, 32}};
  const xla::Shape shape = xla::ShapeUtil::MakeShapeWithDenseLayout(
      xla::S8, destination.size, {2, 1, 0},
      {xla::Tile({8, 16}), xla::Tile({4, 1})});
  TF_ASSERT_OK_AND_ASSIGN(const StagingLayout layout,
                       StagingLayout::Create(shape, shape.layout(),
                                             StagingFormat::kDeviceTiled));
  TF_ASSERT_OK_AND_ASSIGN(
      const TiledIndexMapper mapper,
      TiledIndexMapper::Create(global, other_device, destination, layout));
  const std::vector<uint64_t> indices = AllIndices(mapper.source_elements());
  std::vector<uint64_t> positions(indices.size() + 2, 0);

  mapper.MapSorted(indices, absl::MakeSpan(positions));

  EXPECT_EQ(mapper.mapped_elements(), 0);
  EXPECT_THAT(positions, Each(Eq(kElementNotOnDevice)));
}

TEST(TiledIndexMapperTest, MapSortedAcceptsAnyOrder) {
  const std::vector<int64_t> dimensions = {3, 13, 300};
  const xla::Shape shape = xla::ShapeUtil::MakeShapeWithDenseLayout(
      xla::S8, dimensions, {2, 1, 0}, {xla::Tile({8, 128}), xla::Tile({4, 1})});
  const ElementBox whole = WholeTensor(dimensions);
  TF_ASSERT_OK_AND_ASSIGN(const StagingLayout layout,
                       StagingLayout::Create(shape, shape.layout(),
                                             StagingFormat::kDeviceTiled));
  TF_ASSERT_OK_AND_ASSIGN(
      const TiledIndexMapper mapper,
      TiledIndexMapper::Create(dimensions, whole, whole, layout));

  std::mt19937_64 rng(/*seed=*/7);
  std::vector<uint64_t> indices = {0, mapper.source_elements() - 1};
  for (int i = 0; i < 2000; ++i) {
    indices.push_back(rng() % mapper.source_elements());
  }
  std::sort(indices.rbegin(), indices.rend());
  indices.insert(indices.end(), {5, 5, 4, 11699, 0, 301, 300, 299});
  std::vector<uint64_t> expected;
  expected.reserve(indices.size());
  for (uint64_t index : indices) expected.push_back(mapper.Map(index));
  std::vector<uint64_t> positions(indices.size(), 0);

  mapper.MapSorted(indices, absl::MakeSpan(positions));
  EXPECT_THAT(positions, ElementsAreArray(expected));
}

TEST(TiledIndexMapperTest, OutOfRangeIndicesAndMismatchedSpanLengths) {
  const std::vector<int64_t> dimensions = {4, 6};
  const xla::Shape shape = xla::ShapeUtil::MakeShape(xla::S8, dimensions);
  const ElementBox whole = WholeTensor(dimensions);
  TF_ASSERT_OK_AND_ASSIGN(
      const StagingLayout layout,
      StagingLayout::Create(shape, xla::Layout(), StagingFormat::kLogical));
  TF_ASSERT_OK_AND_ASSIGN(
      const TiledIndexMapper mapper,
      TiledIndexMapper::Create(dimensions, whole, whole, layout));

  const std::vector<uint64_t> oob = {
      23, 24, 25, 1u << 20, ~uint64_t{0}, ~uint64_t{0} - 5, 3};
  std::vector<uint64_t> positions(oob.size(), 0);
  mapper.MapSorted(oob, absl::MakeSpan(positions));
  EXPECT_THAT(positions,
              ElementsAre(23, kElementNotOnDevice, kElementNotOnDevice,
                          kElementNotOnDevice, kElementNotOnDevice,
                          kElementNotOnDevice, 3));
  EXPECT_EQ(mapper.Map(24), kElementNotOnDevice);
  EXPECT_EQ(mapper.Map(~uint64_t{0}), kElementNotOnDevice);

  const std::vector<uint64_t> three = {1, 2, 3};
  std::vector<uint64_t> longer(5, 77);
  std::vector<uint64_t> shorter(2, 77);
  mapper.MapSorted(three, absl::MakeSpan(longer));
  mapper.MapSorted(three, absl::MakeSpan(shorter));
  EXPECT_THAT(longer,
              ElementsAre(1, 2, 3, kElementNotOnDevice, kElementNotOnDevice));
  EXPECT_THAT(shorter, ElementsAre(1, 2));
}

TEST(StagingLayoutTest, PositionRejectsIndicesOutsideTheShard) {
  const xla::Shape shape = xla::ShapeUtil::MakeShape(xla::S8, {4, 6});
  TF_ASSERT_OK_AND_ASSIGN(
      const StagingLayout layout,
      StagingLayout::Create(shape, xla::Layout(), StagingFormat::kLogical));

  EXPECT_EQ(layout.Position({3, 5}), 23);
  EXPECT_EQ(layout.Position({4, 0}), kElementNotOnDevice);
  EXPECT_EQ(layout.Position({0, -1}), kElementNotOnDevice);
  EXPECT_EQ(layout.Position({0}), kElementNotOnDevice);
  EXPECT_EQ(layout.Position({0, 0, 0}), kElementNotOnDevice);
}

TEST(StagingLayoutTest, RejectsShapesItCannotIndex) {
  const xla::Layout no_tiles;

  EXPECT_THAT(StagingLayout::Create(xla::ShapeUtil::MakeShape(xla::S8, {}),
                                    no_tiles, StagingFormat::kLogical),
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("rank")));
  EXPECT_THAT(StagingLayout::Create(xla::ShapeUtil::MakeShape(
                                        xla::S8, {1, 1, 1, 1, 1, 1, 1, 1, 1}),
                                    no_tiles, StagingFormat::kLogical),
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("rank")));
  EXPECT_THAT(
      StagingLayout::Create(xla::ShapeUtil::MakeShape(xla::S8, {4, 0}),
                            no_tiles, StagingFormat::kLogical),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("non-positive")));
  EXPECT_THAT(
      StagingLayout::Create(xla::ShapeUtil::MakeTupleShape({}), no_tiles,
                            StagingFormat::kLogical),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("not an array")));
  for (const xla::PrimitiveType sub_byte : {xla::S4, xla::U4, xla::F4E2M1FN}) {
    const xla::Shape sub_byte_shape =
        xla::ShapeUtil::MakeShape(sub_byte, {8, 8});
    SCOPED_TRACE(sub_byte_shape.ToString());
    EXPECT_THAT(
        StagingLayout::Create(sub_byte_shape, no_tiles,
                              StagingFormat::kLogical),
        StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("byte-sized")));
  }
  // Non-positive dimension still yields InvalidArgument after a huge dimension.
  EXPECT_THAT(
      StagingLayout::Create(
          xla::ShapeUtil::MakeShape(xla::S8, {int64_t{1} << 30, 0}), no_tiles,
          StagingFormat::kLogical),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("non-positive")));
  // Product overflow (2^60 > 2^56) with axis sum (131,072) well below cap.
  EXPECT_THAT(
      StagingLayout::Create(xla::ShapeUtil::MakeShape(
                                xla::S8, {int64_t{1} << 15, int64_t{1} << 15,
                                          int64_t{1} << 15, int64_t{1} << 15}),
                            no_tiles, StagingFormat::kLogical),
      StatusIs(absl::StatusCode::kResourceExhausted));
  // Skewed single axis and cumulative axis-table sum exceeding 2^24 entries.
  const xla::Shape skewed =
      xla::ShapeUtil::MakeShape(xla::S8, {1, int64_t{1} << 40});
  const xla::Shape skewed_tiled = xla::ShapeUtil::MakeShapeWithDenseLayout(
      xla::S8, {1, int64_t{1} << 40}, {1, 0}, {xla::Tile({8, 128})});
  EXPECT_THAT(StagingLayout::Create(skewed, no_tiles, StagingFormat::kLogical),
              StatusIs(absl::StatusCode::kResourceExhausted));
  EXPECT_THAT(StagingLayout::Create(skewed_tiled, skewed_tiled.layout(),
                                    StagingFormat::kDeviceTiled),
              StatusIs(absl::StatusCode::kResourceExhausted));
  EXPECT_THAT(StagingLayout::Create(
                  xla::ShapeUtil::MakeShape(
                      xla::S8, {int64_t{1} << 23, (int64_t{1} << 23) + 1}),
                  no_tiles, StagingFormat::kLogical),
              StatusIs(absl::StatusCode::kResourceExhausted));
}

TEST(StagingLayoutTest, RejectsMalformedPackedAndOverflowingDeviceLayouts) {
  const xla::Shape shape = xla::ShapeUtil::MakeShape(xla::S8, {16, 256});
  xla::Layout wrong_rank;
  wrong_rank.add_minor_to_major(0);
  wrong_rank.add_tiles()->add_dimensions(128);
  xla::Layout repeated_dimension;
  repeated_dimension.add_minor_to_major(1);
  repeated_dimension.add_minor_to_major(1);
  repeated_dimension.add_tiles()->add_dimensions(128);
  xla::Layout dimension_out_of_range;
  dimension_out_of_range.add_minor_to_major(2);
  dimension_out_of_range.add_minor_to_major(0);
  dimension_out_of_range.add_tiles()->add_dimensions(128);
  xla::Layout empty_tile;
  empty_tile.add_minor_to_major(1);
  empty_tile.add_minor_to_major(0);
  empty_tile.add_tiles();
  xla::Layout zero_tile = empty_tile;
  zero_tile.mutable_tiles(0)->add_dimensions(0);
  xla::Layout negative_tile = empty_tile;
  negative_tile.mutable_tiles(0)->add_dimensions(-8);
  xla::Layout match_dimension_tile = empty_tile;
  match_dimension_tile.mutable_tiles(0)->add_dimensions(
      xla::Tile::kMatchDimension);
  xla::Layout too_many_tile_levels;
  too_many_tile_levels.add_minor_to_major(1);
  too_many_tile_levels.add_minor_to_major(0);
  for (int level = 0; level < 9; ++level) {
    too_many_tile_levels.add_tiles()->add_dimensions(2);
  }
  xla::Layout tile_too_many_dims = empty_tile;
  for (int d = 0; d < 2 * kMaxRank + 1; ++d) {
    tile_too_many_dims.mutable_tiles(0)->add_dimensions(2);
  }

  for (const xla::Layout& layout :
       {wrong_rank, repeated_dimension, dimension_out_of_range, empty_tile,
        zero_tile, negative_tile, match_dimension_tile, too_many_tile_levels,
        tile_too_many_dims}) {
    SCOPED_TRACE(layout.ToString());
    EXPECT_THAT(
        StagingLayout::Create(shape, layout, StagingFormat::kDeviceTiled),
        StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Packed sub-byte element_size_in_bits is rejected whether tiled or untiled.
  xla::Layout packed_tiled = empty_tile;
  packed_tiled.mutable_tiles(0)->add_dimensions(128);
  packed_tiled.set_element_size_in_bits(4);
  xla::Layout packed_untiled;
  packed_untiled.add_minor_to_major(1);
  packed_untiled.add_minor_to_major(0);
  packed_untiled.set_element_size_in_bits(4);
  EXPECT_THAT(
      StagingLayout::Create(shape, packed_tiled, StagingFormat::kDeviceTiled),
      StatusIs(absl::StatusCode::kUnimplemented));
  EXPECT_THAT(
      StagingLayout::Create(shape, packed_untiled, StagingFormat::kDeviceTiled),
      StatusIs(absl::StatusCode::kUnimplemented));

  // Huge tile product that would wrap signed int64_t must return
  // ResourceExhausted without UB.
  xla::Layout overflowing_tile;
  overflowing_tile.add_minor_to_major(1);
  overflowing_tile.add_minor_to_major(0);
  xla::Tile* tile = overflowing_tile.add_tiles();
  tile->add_dimensions(4);
  tile->add_dimensions((int64_t{1} << 62) + 1);
  EXPECT_THAT(
      StagingLayout::Create(xla::ShapeUtil::MakeShape(xla::S8, {1, 1}),
                            overflowing_tile, StagingFormat::kDeviceTiled),
      StatusIs(absl::StatusCode::kResourceExhausted));

  // Logical format ignores device layout entirely.
  EXPECT_OK(StagingLayout::Create(shape, zero_tile, StagingFormat::kLogical));
}

TEST(TiledIndexMapperTest, RejectsBoxesThatDoNotFit) {
  const std::vector<int64_t> global = {8, 10};
  const ElementBox destination = {.start = {2, 0}, .size = {4, 10}};
  const ElementBox source = {.start = {0, 0}, .size = {8, 5}};
  TF_ASSERT_OK_AND_ASSIGN(
      const StagingLayout layout,
      StagingLayout::Create(xla::ShapeUtil::MakeShape(xla::S8, {4, 10}),
                            xla::Layout(), StagingFormat::kLogical));

  EXPECT_OK(TiledIndexMapper::Create(global, source, destination, layout));
  EXPECT_THAT(TiledIndexMapper::Create({}, source, destination, layout),
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("rank")));
  EXPECT_THAT(
      TiledIndexMapper::Create({8, 0}, source, destination, layout),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("non-positive")));
  EXPECT_THAT(
      TiledIndexMapper::Create({8, 10, 2}, source, destination, layout),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("source box")));
  EXPECT_THAT(
      TiledIndexMapper::Create(global, {.start = {0, 6}, .size = {8, 5}},
                               destination, layout),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("source box")));
  EXPECT_THAT(
      TiledIndexMapper::Create(global, {.start = {0, 0}, .size = {8, 0}},
                               destination, layout),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("source box")));
  EXPECT_THAT(
      TiledIndexMapper::Create(global, {.start = {-1, 0}, .size = {8, 5}},
                               destination, layout),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("source box")));
  EXPECT_THAT(TiledIndexMapper::Create(
                  global, source, {.start = {6, 0}, .size = {4, 10}}, layout),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("destination box")));
  EXPECT_THAT(TiledIndexMapper::Create(
                  global, source, {.start = {2, 0}, .size = {3, 10}}, layout),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("staging layout")));

  // Product overflow (2^60 > 2^56) with axis sum well below 2^24.
  TF_ASSERT_OK_AND_ASSIGN(
      const StagingLayout unit_4d,
      StagingLayout::Create(xla::ShapeUtil::MakeShape(xla::S8, {1, 1, 1, 1}),
                            xla::Layout(), StagingFormat::kLogical));
  const std::vector<int64_t> huge_4d(4, int64_t{1} << 15);
  EXPECT_THAT(TiledIndexMapper::Create(
                  huge_4d, WholeTensor(huge_4d),
                  {.start = {0, 0, 0, 0}, .size = {1, 1, 1, 1}}, unit_4d),
              StatusIs(absl::StatusCode::kResourceExhausted));

  // Skewed single axis and cumulative axis-table sum exceeding 2^24 entries.
  TF_ASSERT_OK_AND_ASSIGN(
      const StagingLayout unit_2d,
      StagingLayout::Create(xla::ShapeUtil::MakeShape(xla::S8, {1, 1}),
                            xla::Layout(), StagingFormat::kLogical));
  const std::vector<int64_t> skewed_2d = {1, int64_t{1} << 40};
  EXPECT_THAT(
      TiledIndexMapper::Create(skewed_2d, WholeTensor(skewed_2d),
                               {.start = {0, 0}, .size = {1, 1}}, unit_2d),
      StatusIs(absl::StatusCode::kResourceExhausted));
  const std::vector<int64_t> sum_overflow_2d = {int64_t{1} << 23,
                                                (int64_t{1} << 23) + 1};
  EXPECT_THAT(
      TiledIndexMapper::Create(sum_overflow_2d, WholeTensor(sum_overflow_2d),
                               {.start = {0, 0}, .size = {1, 1}}, unit_2d),
      StatusIs(absl::StatusCode::kResourceExhausted));
}

TEST(TiledIndexMapperTest, MaxRankAndTrailingUnitDimension) {
  // Rank == kMaxRank (8) with trailing dimension 1 exercises all 2^8 corner
  // probes in StagingLayout::Create and last.shift == 0 in Map/MapSorted.
  const std::vector<int64_t> dimensions = {2, 2, 2, 2, 2, 2, 2, 1};
  ASSERT_THAT(dimensions, SizeIs(kMaxRank));
  const xla::Shape shape = xla::ShapeUtil::MakeShapeWithDenseLayout(
      xla::BF16, dimensions, {7, 6, 5, 4, 3, 2, 1, 0}, {xla::Tile({2, 2})});
  const ElementBox whole = WholeTensor(dimensions);
  const uint64_t elements =
      static_cast<uint64_t>(xla::ShapeUtil::ElementsIn(shape));
  TF_ASSERT_OK_AND_ASSIGN(const StagingLayout layout,
                       StagingLayout::Create(shape, shape.layout(),
                                             StagingFormat::kDeviceTiled));
  TF_ASSERT_OK_AND_ASSIGN(
      const TiledIndexMapper mapper,
      TiledIndexMapper::Create(dimensions, whole, whole, layout));

  std::vector<uint64_t> indices = AllIndices(elements);
  indices.insert(indices.end(), {0, 0, elements - 1, elements - 1, 5, 4});
  TF_ASSERT_OK_AND_ASSIGN(const MappingReport report,
                       CheckMapper(mapper, whole, whole, shape,
                                   StagingFormat::kDeviceTiled, indices));
  EXPECT_TRUE(report.ok()) << report.first_error;
  EXPECT_EQ(mapper.mapped_elements(), elements);
}

TEST(SourceBoxesOfPatchSegmentsTest, Splits3dTensorAlongMiddleDimension) {
  TF_ASSERT_OK_AND_ASSIGN(const std::vector<ElementBox> mid,
                       SourceBoxesOfPatchSegments(
                           {512, 4096, 2048}, {8, 32, 1},
                           {.start = {192, 0, 0}, .size = {64, 4096, 2048}}));
  ASSERT_THAT(mid, SizeIs(32));
  for (int j = 0; j < 32; ++j) {
    EXPECT_THAT(mid[j].start, ElementsAre(192, 128 * j, 0)) << "j=" << j;
    EXPECT_THAT(mid[j].size, ElementsAre(64, 128, 2048)) << "j=" << j;
  }
}

TEST(SourceBoxesOfPatchSegmentsTest, Splits3dTensorAlongLastDimension) {
  TF_ASSERT_OK_AND_ASSIGN(const std::vector<ElementBox> last,
                       SourceBoxesOfPatchSegments(
                           {512, 1024, 4096}, {8, 1, 32},
                           {.start = {448, 0, 0}, .size = {64, 1024, 4096}}));
  ASSERT_THAT(last, SizeIs(32));
  for (int j = 0; j < 32; ++j) {
    EXPECT_THAT(last[j].start, ElementsAre(448, 0, 128 * j)) << "j=" << j;
    EXPECT_THAT(last[j].size, ElementsAre(64, 1024, 128)) << "j=" << j;
  }
}

TEST(SourceBoxesOfPatchSegmentsTest, SegmentsAreInRowMajorOrderOfTheShardGrid) {
  TF_ASSERT_OK_AND_ASSIGN(
      const std::vector<ElementBox> boxes,
      SourceBoxesOfPatchSegments({8, 15}, {4, 3},
                                 {.start = {2, 0}, .size = {4, 15}}));
  ASSERT_THAT(boxes, SizeIs(6));
  EXPECT_THAT(boxes[0].start, ElementsAre(2, 0));
  EXPECT_THAT(boxes[1].start, ElementsAre(2, 5));
  EXPECT_THAT(boxes[2].start, ElementsAre(2, 10));
  EXPECT_THAT(boxes[3].start, ElementsAre(4, 0));
  EXPECT_THAT(boxes[4].start, ElementsAre(4, 5));
  EXPECT_THAT(boxes[5].start, ElementsAre(4, 10));
  for (const ElementBox& box : boxes) {
    EXPECT_THAT(box.size, ElementsAre(2, 5));
  }
}

TEST(SourceBoxesOfPatchSegmentsTest, LastShardTakesTheRemainder) {
  // 10 elements in 3 shards: [0, 3), [3, 6), [6, 10).
  TF_ASSERT_OK_AND_ASSIGN(
      const std::vector<ElementBox> all,
      SourceBoxesOfPatchSegments({10}, {3}, {.start = {0}, .size = {10}}));
  ASSERT_THAT(all, SizeIs(3));
  EXPECT_THAT(all[0].size, ElementsAre(3));
  EXPECT_THAT(all[2].start, ElementsAre(6));
  EXPECT_THAT(all[2].size, ElementsAre(4));

  TF_ASSERT_OK_AND_ASSIGN(
      const std::vector<ElementBox> tail,
      SourceBoxesOfPatchSegments({10}, {3}, {.start = {3}, .size = {7}}));
  ASSERT_THAT(tail, SizeIs(2));
  EXPECT_THAT(tail[0].start, ElementsAre(3));
  EXPECT_THAT(tail[1].start, ElementsAre(6));
  EXPECT_THAT(tail[1].size, ElementsAre(4));

  // Remainder equal to shard_size: 10 / 4 -> [0, 2), [2, 4), [4, 6), [6, 10).
  TF_ASSERT_OK_AND_ASSIGN(
      const std::vector<ElementBox> four,
      SourceBoxesOfPatchSegments({10}, {4}, {.start = {0}, .size = {10}}));
  ASSERT_THAT(four, SizeIs(4));
  EXPECT_THAT(four[3].start, ElementsAre(6));
  EXPECT_THAT(four[3].size, ElementsAre(4));
}

TEST(SourceBoxesOfPatchSegmentsTest, RejectsPartialShard) {
  EXPECT_THAT(SourceBoxesOfPatchSegments({8, 16}, {4, 1},
                                         {.start = {1, 0}, .size = {2, 16}}),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("whole trainer shards")));
  EXPECT_THAT(SourceBoxesOfPatchSegments({8, 16}, {4, 1},
                                         {.start = {2, 0}, .size = {3, 16}}),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(
      SourceBoxesOfPatchSegments({10}, {3}, {.start = {7}, .size = {2}}),
      StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(
      SourceBoxesOfPatchSegments({10}, {3}, {.start = {6}, .size = {3}}),
      StatusIs(absl::StatusCode::kFailedPrecondition));
  // Splits inside the oversized final shard [6, 10) for 10 / 4 must fail.
  EXPECT_THAT(
      SourceBoxesOfPatchSegments({10}, {4}, {.start = {6}, .size = {2}}),
      StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(
      SourceBoxesOfPatchSegments({10}, {4}, {.start = {8}, .size = {2}}),
      StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST(SourceBoxesOfPatchSegmentsTest, RejectsSegmentCountOverflow) {
  // 2^20 * 2^44 wraps uint64_t to 0 mod 2^64; check before multiplying.
  for (const int64_t dim1 : {int64_t{1} << 44, (int64_t{1} << 44) + 1}) {
    const std::vector<int64_t> dims = {int64_t{1} << 20, dim1};
    EXPECT_THAT(SourceBoxesOfPatchSegments(dims, dims, WholeTensor(dims)),
                StatusIs(absl::StatusCode::kResourceExhausted))
        << "dim1=" << dim1;
  }
}

TEST(SourceBoxesOfPatchSegmentsTest, RejectsMalformedArguments) {
  const ElementBox box = {.start = {0, 0}, .size = {8, 16}};
  EXPECT_THAT(SourceBoxesOfPatchSegments({8, 16}, {4}, box),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(SourceBoxesOfPatchSegments({8, 16}, {0, 1}, box),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(SourceBoxesOfPatchSegments({8, 16}, {9, 1}, box),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(SourceBoxesOfPatchSegments({8, 16}, {4, 1},
                                         {.start = {0, 0}, .size = {9, 16}}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(SourceBoxesOfPatchSegments({}, {}, {}),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(StagingLayoutTest, Packed4BitLogicalAndTiledMatchNestedTiling) {
  const std::vector<xla::Tile> fp4_tiles = {xla::Tile({8, 128}),
                                            xla::Tile({8, 1})};
  const std::vector<std::vector<int64_t>> shapes = {
      {4, 64, 256},  // Aligned T(8,128)(8,1)E(4).
      {2, 13, 130},  // Padded in H and W.
  };
  for (const xla::PrimitiveType dtype : {xla::F4E2M1FN, xla::S4, xla::U4}) {
    for (const auto& dims : shapes) {
      xla::Shape shape = xla::ShapeUtil::MakeShapeWithDenseLayout(
          dtype, dims, {2, 1, 0}, fp4_tiles);
      shape.mutable_layout()->set_element_size_in_bits(4);
      SCOPED_TRACE(shape.ToString(/*print_layout=*/true));

      TF_ASSERT_OK_AND_ASSIGN(
          const StagingLayout logical,
          StagingLayout::Create(shape, shape.layout(),
                                StagingFormat::kLogical));
      EXPECT_TRUE(logical.is_packed_4bit());
      EXPECT_EQ(logical.element_bits(), 4);
      EXPECT_EQ(logical.element_bytes(), 0);
      EXPECT_THAT(logical.dimensions(), ElementsAre(dims[0], dims[1], dims[2]));
      EXPECT_EQ(logical.staging_bytes(),
                static_cast<uint64_t>(dims[0] * dims[1] * dims[2] / 2));
      EXPECT_EQ(logical.Position({1, 2, 7}),
                static_cast<uint64_t>((1 * dims[1] + 2) * dims[2] + 7));

      TF_ASSERT_OK_AND_ASSIGN(
          const StagingLayout tiled,
          StagingLayout::Create(shape, shape.layout(),
                                StagingFormat::kDeviceTiled));
      EXPECT_TRUE(tiled.is_packed_4bit());
      EXPECT_EQ(tiled.element_bits(), 4);
      EXPECT_THAT(tiled.dimensions(), ElementsAre(dims[0], dims[1], dims[2]));
      TF_ASSERT_OK_AND_ASSIGN(const int64_t expected_bytes,
                           GetTiledBufferBytes(shape));
      EXPECT_EQ(tiled.staging_bytes(), static_cast<uint64_t>(expected_bytes));

      for (int64_t b = 0; b < dims[0]; ++b) {
        for (int64_t r = 0; r < dims[1]; ++r) {
          for (int64_t c = 0; c < dims[2]; ++c) {
            EXPECT_EQ(tiled.Position({b, r, c}),
                      static_cast<uint64_t>(
                          xla::LayoutUtil::LinearIndexForNestedTiling(
                              shape, {b, r, c})));
          }
        }
      }
      EXPECT_EQ(tiled.Position({-1, 0, 0}), kElementNotOnDevice);
    }
  }

  // Untiled packed 4-bit uses row-major nibble offsets even for kDeviceTiled.
  xla::Shape untiled = xla::ShapeUtil::MakeShapeWithDenseLayout(
      xla::F4E2M1FN, {2, 4, 6}, {2, 1, 0});
  untiled.mutable_layout()->set_element_size_in_bits(4);
  TF_ASSERT_OK_AND_ASSIGN(
      const StagingLayout untiled_layout,
      StagingLayout::Create(untiled, untiled.layout(),
                            StagingFormat::kDeviceTiled));
  EXPECT_TRUE(untiled_layout.is_packed_4bit());
  EXPECT_THAT(untiled_layout.dimensions(), ElementsAre(2, 4, 6));
  EXPECT_EQ(untiled_layout.staging_bytes(), 24u);
  EXPECT_EQ(untiled_layout.Position({1, 2, 5}), 41u);
}

TEST(TiledIndexMapperTest, Packed4BitMapSortedPartialOverlap) {
  xla::Shape dest_shape = xla::ShapeUtil::MakeShapeWithDenseLayout(
      xla::F4E2M1FN, {4, 8}, {1, 0}, {xla::Tile({2, 1}), xla::Tile({2, 1})});
  dest_shape.mutable_layout()->set_element_size_in_bits(4);
  TF_ASSERT_OK_AND_ASSIGN(
      const StagingLayout dest_layout,
      StagingLayout::Create(dest_shape, dest_shape.layout(),
                            StagingFormat::kDeviceTiled));
  TF_ASSERT_OK_AND_ASSIGN(
      const TiledIndexMapper mapper,
      TiledIndexMapper::Create({8, 16}, {.start = {0, 0}, .size = {8, 16}},
                               {.start = {2, 8}, .size = {4, 8}}, dest_layout));
  EXPECT_TRUE(mapper.is_packed_4bit());
  EXPECT_EQ(mapper.mapped_elements(), 32u);

  const std::vector<uint64_t> indices = {
      0,            // (0, 0) off-device
      2 * 16 + 8,   // (2, 8) -> dest (0, 0)
      2 * 16 + 9,   // (2, 9) -> dest (0, 1)
      5 * 16 + 15,  // (5, 15) -> dest (3, 7)
      6 * 16 + 8,   // (6, 8) off-device
      999,          // out of range
  };
  std::vector<uint64_t> positions(indices.size() + 1, 0);
  mapper.MapSorted(indices, absl::MakeSpan(positions));
  EXPECT_EQ(positions[0], kElementNotOnDevice);
  EXPECT_EQ(positions[1], dest_layout.Position({0, 0}));
  EXPECT_EQ(positions[2], dest_layout.Position({0, 1}));
  EXPECT_EQ(positions[3], dest_layout.Position({3, 7}));
  EXPECT_EQ(positions[4], kElementNotOnDevice);
  EXPECT_EQ(positions[5], kElementNotOnDevice);
  EXPECT_EQ(positions[6], kElementNotOnDevice);
}

}  // namespace
}  // namespace tpu_raiden::weight_sync::delta::tiling

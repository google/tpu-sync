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
#include <bit>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/optimization.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/primitive_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"
#include "tpu_sync/weight_sync/tiling_utils.h"

namespace tpu_raiden::weight_sync::delta::tiling {
namespace {

// Staging buffers must be smaller than this, which keeps every position sum
// far below the off-device marker and every product below 2^63.
constexpr uint64_t kMaxStagingBytes = uint64_t{1} << 56;

// Most tile levels a layout may nest. TPU layouts use up to three.
constexpr int kMaxTileLevels = 8;

// Most patch segments one device may receive for one tensor.
constexpr uint64_t kMaxPatchSegments = uint64_t{1} << 20;

// Most total entries across all per-dimension lookup tables in one
// StagingLayout or TiledIndexMapper (128 MiB of uint64_t offsets). Prevents
// skewed shapes such as {1, 2^40} from OOMing before returning
// ResourceExhausted.
constexpr uint64_t kMaxAxisTableEntries = uint64_t{1} << 24;

std::string FormatDimensions(absl::Span<const int64_t> dimensions) {
  return absl::StrCat("[", absl::StrJoin(dimensions, ","), "]");
}

// Validates that `dimensions` has positive entries whose product is at most
// `max_elements` and whose sum is at most `kMaxAxisTableEntries`, returning the
// element count.
absl::StatusOr<uint64_t> CheckedElementCount(
    absl::Span<const int64_t> dimensions, uint64_t max_elements,
    absl::string_view label) {
  for (int64_t dimension : dimensions) {
    if (dimension <= 0) {
      return absl::InvalidArgumentError(
          absl::StrCat(label, " ", FormatDimensions(dimensions),
                       " has a non-positive dimension"));
    }
  }
  uint64_t elements = 1;
  uint64_t axis_entries = 0;
  for (int64_t dimension : dimensions) {
    const uint64_t size = static_cast<uint64_t>(dimension);
    if (elements > max_elements / size) {
      return absl::ResourceExhaustedError(absl::StrCat(
          label, " ", FormatDimensions(dimensions), " is too large"));
    }
    if (size > kMaxAxisTableEntries - axis_entries) {
      return absl::ResourceExhaustedError(
          absl::StrCat(label, " ", FormatDimensions(dimensions),
                       " exceeds the axis lookup-table limit of ",
                       kMaxAxisTableEntries, " entries"));
    }
    elements *= size;
    axis_entries += size;
  }
  return elements;
}

// Returns InvalidArgument unless `layout` is one that
// xla::LayoutUtil::LinearIndexForNestedTiling() can evaluate for a shape of
// rank `rank` without crashing.
absl::Status ValidateTiledLayout(const xla::Layout& layout, int rank) {
  if (layout.minor_to_major().size() != rank) {
    return absl::InvalidArgumentError(
        absl::StrCat("device layout orders ", layout.minor_to_major().size(),
                     " dimensions but the shard has ", rank));
  }
  std::vector<bool> seen(rank, false);
  for (int64_t dimension : layout.minor_to_major()) {
    if (dimension < 0 || dimension >= rank || seen[dimension]) {
      return absl::InvalidArgumentError(absl::StrCat(
          "device layout minor_to_major ",
          FormatDimensions(layout.minor_to_major()),
          " is not a permutation of the shard's ", rank, " dimensions"));
    }
    seen[dimension] = true;
  }
  if (layout.tiles().size() > kMaxTileLevels) {
    return absl::InvalidArgumentError(absl::StrCat(
        "device layout nests ", layout.tiles().size(), " tile levels; at most ",
        kMaxTileLevels, " are supported"));
  }
  for (const xla::Tile& tile : layout.tiles()) {
    if (tile.dimensions().empty() || tile.dimensions().size() > 2 * kMaxRank) {
      return absl::InvalidArgumentError(absl::StrCat(
          "device layout has a tile of rank ", tile.dimensions().size()));
    }
    for (int64_t tile_dimension : tile.dimensions()) {
      // This also rejects the special values Tile::kCombineDimension and
      // Tile::kMatchDimension, which TileBuffer() does not handle either.
      if (tile_dimension <= 0) {
        return absl::InvalidArgumentError(
            absl::StrCat("device layout has a tile with dimension ",
                         tile_dimension, "; tile dimensions must be positive"));
      }
    }
  }
  return absl::OkStatus();
}

// Overflow-checked upper-bound validation matching GetTiledBufferElements() so
// huge positive tile dimensions cannot trigger signed int64_t overflow UB.
absl::Status CheckTiledBufferElementsLimit(absl::Span<const int64_t> dimensions,
                                           const xla::Layout& layout,
                                           uint64_t max_elements) {
  std::vector<uint64_t> current_shape;
  current_shape.reserve(dimensions.size());
  for (int i = static_cast<int>(dimensions.size()) - 1; i >= 0; --i) {
    current_shape.push_back(
        static_cast<uint64_t>(dimensions[layout.minor_to_major(i)]));
  }
  for (const xla::Tile& tile : layout.tiles()) {
    const size_t tile_rank = tile.dimensions().size();
    if (tile_rank > current_shape.size()) {
      current_shape.insert(current_shape.begin(),
                           tile_rank - current_shape.size(), 1);
    }
    const size_t suffix_start = current_shape.size() - tile_rank;
    std::vector<uint64_t> next_shape;
    next_shape.reserve(current_shape.size() + tile_rank);
    next_shape.insert(next_shape.end(), current_shape.begin(),
                      current_shape.begin() + suffix_start);
    for (size_t i = 0; i < tile_rank; ++i) {
      const uint64_t d = current_shape[suffix_start + i];
      const uint64_t t = static_cast<uint64_t>(tile.dimension(i));
      next_shape.push_back(((d - 1) / t) + 1);
    }
    for (size_t i = 0; i < tile_rank; ++i) {
      next_shape.push_back(static_cast<uint64_t>(tile.dimension(i)));
    }
    current_shape = std::move(next_shape);
  }
  uint64_t total = 1;
  for (uint64_t dim : current_shape) {
    if (dim > max_elements / total) {
      return absl::ResourceExhaustedError(
          absl::StrCat("tiled shard of shape ", FormatDimensions(dimensions),
                       " is too large"));
    }
    total *= dim;
  }
  return absl::OkStatus();
}

// Returns InvalidArgument unless `box` has `rank` dimensions and is a non-empty
// box inside a tensor of shape `global_dimensions`. `name` names the box in
// the error.
absl::Status ValidateBox(const ElementBox& box,
                         absl::Span<const int64_t> global_dimensions,
                         absl::string_view name) {
  const size_t rank = global_dimensions.size();
  if (box.start.size() != rank || box.size.size() != rank) {
    return absl::InvalidArgumentError(
        absl::StrCat(name, " box has ", box.start.size(), " starts and ",
                     box.size.size(), " sizes for a tensor of rank ", rank));
  }
  for (size_t d = 0; d < rank; ++d) {
    if (box.start[d] < 0 || box.size[d] <= 0 ||
        box.start[d] > global_dimensions[d] ||
        box.size[d] > global_dimensions[d] - box.start[d]) {
      return absl::InvalidArgumentError(
          absl::StrCat(name, " box start ", FormatDimensions(box.start),
                       " size ", FormatDimensions(box.size),
                       " is empty or not inside the tensor of shape ",
                       FormatDimensions(global_dimensions)));
    }
  }
  return absl::OkStatus();
}

// Returns InvalidArgument unless `global_dimensions` is the shape of a tensor
// of rank 1 to kMaxRank with positive dimensions.
absl::Status ValidateGlobalDimensions(
    absl::Span<const int64_t> global_dimensions) {
  if (global_dimensions.empty() || global_dimensions.size() > kMaxRank) {
    return absl::InvalidArgumentError(
        absl::StrCat("tensor rank ", global_dimensions.size(),
                     " is not in [1, ", kMaxRank, "]"));
  }
  for (int64_t dimension : global_dimensions) {
    if (dimension <= 0) {
      return absl::InvalidArgumentError(
          absl::StrCat("tensor shape ", FormatDimensions(global_dimensions),
                       " has a non-positive dimension"));
    }
  }
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<StagingLayout> StagingLayout::Create(
    const xla::Shape& shard_shape, const xla::Layout& device_layout,
    StagingFormat format) {
  if (!shard_shape.IsArrayExcludingBuffer()) {
    return absl::InvalidArgumentError("shard shape is not an array");
  }
  const absl::Span<const int64_t> dimensions = shard_shape.dimensions();
  const int rank = dimensions.size();
  if (rank < 1 || rank > kMaxRank) {
    return absl::InvalidArgumentError(
        absl::StrCat("shard rank ", rank, " is not in [1, ", kMaxRank, "]"));
  }
  const xla::PrimitiveType element_type = shard_shape.element_type();
  const bool packed_4bit = IsPacked4Bit(shard_shape, device_layout);
  if (!packed_4bit &&
      (xla::primitive_util::IsSubByteNonPredType(element_type) ||
       xla::primitive_util::IsF6Type(element_type) ||
       xla::primitive_util::StorageBitWidth(element_type) < 8 ||
       xla::primitive_util::StorageBitWidth(element_type) % 8 != 0)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "shard element type ",
        xla::primitive_util::LowercasePrimitiveTypeName(element_type),
        " is not byte-sized"));
  }
  const int64_t element_bits =
      packed_4bit ? 4 : xla::primitive_util::StorageBitWidth(element_type);
  const uint64_t unit_scale =
      packed_4bit ? 1 : static_cast<uint64_t>(element_bits / 8);
  const uint64_t max_elements =
      packed_4bit ? 2 * kMaxStagingBytes : kMaxStagingBytes / unit_scale;
  absl::StatusOr<uint64_t> elements =
      CheckedElementCount(dimensions, max_elements, "shard shape");
  if (!elements.ok()) {
    return elements.status();
  }
  if (!packed_4bit && format == StagingFormat::kDeviceTiled &&
      device_layout.element_size_in_bits() != 0 &&
      device_layout.element_size_in_bits() != element_bits) {
    return absl::UnimplementedError(absl::StrCat(
        "device layout stores elements in ",
        device_layout.element_size_in_bits(), " bits but the element type has ",
        element_bits, "; packed elements are not supported"));
  }

  StagingLayout result;
  result.dimensions_.assign(dimensions.begin(), dimensions.end());
  result.element_bits_ = element_bits;
  result.format_ = format;
  result.axis_positions_.resize(rank);

  // TileBuffer() copies the bytes unchanged when the layout has no tiles,
  // whatever its dimension order, so that case is row-major too.
  if (format == StagingFormat::kLogical || device_layout.tiles().empty()) {
    uint64_t stride = unit_scale;
    for (int d = rank - 1; d >= 0; --d) {
      std::vector<uint64_t>& positions = result.axis_positions_[d];
      positions.resize(dimensions[d]);
      for (int64_t i = 0; i < dimensions[d]; ++i) {
        positions[i] = static_cast<uint64_t>(i) * stride;
      }
      stride *= static_cast<uint64_t>(dimensions[d]);
    }
    result.staging_bytes_ = packed_4bit ? ((*elements - 1) / 2) + 1
                                        : *elements * unit_scale;
    return result;
  }

  if (absl::Status status = ValidateTiledLayout(device_layout, rank);
      !status.ok()) {
    return status;
  }
  if (absl::Status status = CheckTiledBufferElementsLimit(
          dimensions, device_layout, max_elements);
      !status.ok()) {
    return status;
  }
  xla::Shape tiled_shape = xla::ShapeUtil::MakeShape(element_type, dimensions);
  *tiled_shape.mutable_layout() = device_layout;
  const int64_t tiled_elements = GetTiledBufferElements(tiled_shape);
  if (tiled_elements <= 0 ||
      static_cast<uint64_t>(tiled_elements) > max_elements) {
    return absl::ResourceExhaustedError(
        absl::StrCat("tiled shard of shape ", FormatDimensions(dimensions),
                     " is too large"));
  }
  result.staging_bytes_ =
      packed_4bit ? ((static_cast<uint64_t>(tiled_elements) - 1) / 2) + 1
                  : static_cast<uint64_t>(tiled_elements) * unit_scale;

  // The element offset TileBuffer() gives the element at `indices` (in bytes
  // for whole-byte types, or in nibbles for packed 4-bit types). Every
  // TileBuffer() code path agrees with this XLA function; the unit tests
  // compare the two for each path.
  auto tiled_element_offset = [&tiled_shape](
                                  absl::Span<const int64_t> indices) {
    return xla::LayoutUtil::LinearIndexForNestedTiling(tiled_shape, indices);
  };

  // Nested tiling splits each dimension's index into tile coordinates on its
  // own, so the offset is a sum of one term per dimension. Tabulate each term
  // by walking one dimension at a time from the origin.
  std::vector<int64_t> indices(rank, 0);
  if (tiled_element_offset(indices) != 0) {
    return absl::InternalError(
        "device layout does not place the first element at offset 0");
  }
  uint64_t largest_position = 0;
  for (int d = 0; d < rank; ++d) {
    std::vector<uint64_t>& positions = result.axis_positions_[d];
    positions.resize(dimensions[d]);
    uint64_t largest_on_axis = 0;
    for (int64_t i = 0; i < dimensions[d]; ++i) {
      indices[d] = i;
      const int64_t offset = tiled_element_offset(indices);
      if (offset < 0 || offset >= tiled_elements) {
        return absl::InternalError(absl::StrCat(
            "device layout places an element at offset ", offset,
            " outside the tiled buffer of ", tiled_elements, " elements"));
      }
      positions[i] = static_cast<uint64_t>(offset) * unit_scale;
      largest_on_axis = std::max(largest_on_axis, positions[i]);
    }
    indices[d] = 0;
    largest_position += largest_on_axis;
  }
  const uint64_t max_units =
      packed_4bit ? static_cast<uint64_t>(tiled_elements)
                  : result.staging_bytes_;
  if (largest_position + unit_scale > max_units) {
    return absl::InternalError(absl::StrCat(
        "device layout addresses ", packed_4bit ? "nibble " : "byte ",
        largest_position, " outside the tiled buffer of ", max_units,
        packed_4bit ? " nibbles" : " bytes"));
  }

  // Check the per-dimension sums against XLA at every corner and the midpoint,
  // so a non-decomposable layout fails here instead of returning wrong offsets.
  auto probe_matches = [&]() {
    const int64_t offset = tiled_element_offset(indices);
    return offset >= 0 &&
           result.Position(indices) ==
               static_cast<uint64_t>(offset) * unit_scale;
  };
  for (uint32_t corner = 0; corner < (uint32_t{1} << rank); ++corner) {
    for (int d = 0; d < rank; ++d) {
      indices[d] = ((corner >> d) & 1) != 0 ? dimensions[d] - 1 : 0;
    }
    if (!probe_matches()) {
      return absl::InternalError(
          "device layout is not a sum of per-dimension offsets");
    }
  }
  for (int d = 0; d < rank; ++d) {
    indices[d] = dimensions[d] / 2;
  }
  if (!probe_matches()) {
    return absl::InternalError(
        "device layout is not a sum of per-dimension offsets");
  }
  return result;
}

uint64_t StagingLayout::Position(absl::Span<const int64_t> indices) const {
  if (indices.size() != dimensions_.size()) {
    return kElementNotOnDevice;
  }
  uint64_t position = 0;
  for (size_t d = 0; d < indices.size(); ++d) {
    if (indices[d] < 0 || indices[d] >= dimensions_[d]) {
      return kElementNotOnDevice;
    }
    position += axis_positions_[d][indices[d]];
  }
  return position;
}

absl::StatusOr<TiledIndexMapper> TiledIndexMapper::Create(
    absl::Span<const int64_t> global_dimensions, const ElementBox& source_box,
    const ElementBox& destination_box,
    const StagingLayout& destination_layout) {
  if (absl::Status status = ValidateGlobalDimensions(global_dimensions);
      !status.ok()) {
    return status;
  }
  if (absl::Status status =
          ValidateBox(source_box, global_dimensions, "source");
      !status.ok()) {
    return status;
  }
  if (absl::Status status =
          ValidateBox(destination_box, global_dimensions, "destination");
      !status.ok()) {
    return status;
  }
  const absl::Span<const int64_t> layout_dimensions =
      destination_layout.dimensions();
  if (!std::equal(destination_box.size.begin(), destination_box.size.end(),
                  layout_dimensions.begin(), layout_dimensions.end())) {
    return absl::InvalidArgumentError(absl::StrCat(
        "destination box size ", FormatDimensions(destination_box.size),
        " differs from the staging layout's shard shape ",
        FormatDimensions(layout_dimensions)));
  }

  const uint64_t max_source_elements = destination_layout.is_packed_4bit()
                                           ? 2 * kMaxStagingBytes
                                           : kMaxStagingBytes;
  absl::StatusOr<uint64_t> source_elements = CheckedElementCount(
      source_box.size, max_source_elements, "source box of size");
  if (!source_elements.ok()) {
    return source_elements.status();
  }

  const int rank = global_dimensions.size();
  TiledIndexMapper mapper;
  mapper.element_bits_ = destination_layout.element_bits();
  mapper.destination_bytes_ = destination_layout.staging_bytes();
  mapper.axes_.resize(rank);
  uint64_t mapped_elements = 1;
  for (int d = 0; d < rank; ++d) {
    const uint64_t size = static_cast<uint64_t>(source_box.size[d]);

    Axis& axis = mapper.axes_[d];
    axis.size = size;
    axis.shift = std::has_single_bit(size) ? std::countr_zero(size) : -1;
    axis.positions.resize(size);
    const std::vector<uint64_t>& destination_positions =
        destination_layout.axis_positions_[d];
    uint64_t on_device = 0;
    for (int64_t i = 0; i < source_box.size[d]; ++i) {
      // Both starts are at most the tensor dimension, so this cannot overflow.
      const int64_t destination_index =
          source_box.start[d] + i - destination_box.start[d];
      if (destination_index >= 0 &&
          destination_index < destination_box.size[d]) {
        axis.positions[i] = destination_positions[destination_index];
        ++on_device;
      } else {
        axis.positions[i] = kOffDevice;
      }
    }
    mapped_elements *= on_device;
  }
  mapper.source_elements_ = *source_elements;
  mapper.mapped_elements_ = mapped_elements;
  return mapper;
}

uint64_t TiledIndexMapper::RowPosition(uint64_t row) const {
  const size_t rank = axes_.size();
  if (rank == 1) {
    return 0;
  }
  uint64_t position = 0;
  for (size_t d = rank - 2; d > 0; --d) {
    const Axis& axis = axes_[d];
    uint64_t coordinate;
    if (axis.shift >= 0) {
      coordinate = row & (axis.size - 1);
      row >>= axis.shift;
    } else {
      coordinate = row % axis.size;
      row /= axis.size;
    }
    position += axis.positions[coordinate];
  }
  // What is left of `row` is the coordinate along the first dimension.
  return position + axes_[0].positions[row];
}

uint64_t TiledIndexMapper::Map(uint64_t source_index) const {
  if (source_index >= source_elements_) {
    return kElementNotOnDevice;
  }
  const Axis& last = axes_.back();
  const uint64_t row =
      last.shift >= 0 ? source_index >> last.shift : source_index / last.size;
  const uint64_t position =
      RowPosition(row) + last.positions[source_index - row * last.size];
  return position >= kOffDevice ? kElementNotOnDevice : position;
}

void TiledIndexMapper::MapSorted(absl::Span<const uint64_t> source_indices,
                                 absl::Span<uint64_t> positions) const {
  if (mapped_elements_ == 0) {
    std::fill(positions.begin(), positions.end(), kElementNotOnDevice);
    return;
  }
  const size_t count = std::min(source_indices.size(), positions.size());
  std::fill(positions.begin() + count, positions.end(), kElementNotOnDevice);

  const Axis& last = axes_.back();
  const uint64_t last_size = last.size;
  const int last_shift = last.shift;
  const uint64_t* const last_positions = last.positions.data();
  // The source row (every coordinate but the last) of the previous index, kept
  // so that further indices in the same row cost one table lookup. Starts at a
  // value that no valid index is within `last_size` of.
  uint64_t row_start = uint64_t{0} - last_size;
  uint64_t row_position = 0;
  for (size_t i = 0; i < count; ++i) {
    const uint64_t source_index = source_indices[i];
    if (ABSL_PREDICT_FALSE(source_index >= source_elements_)) {
      positions[i] = kElementNotOnDevice;
      continue;
    }
    uint64_t column = source_index - row_start;
    if (column >= last_size) {
      const uint64_t row = last_shift >= 0 ? source_index >> last_shift
                                           : source_index / last_size;
      row_start = row * last_size;
      column = source_index - row_start;
      row_position = RowPosition(row);
    }
    const uint64_t position = row_position + last_positions[column];
    positions[i] = position >= kOffDevice ? kElementNotOnDevice : position;
  }
}

absl::StatusOr<std::vector<ElementBox>> SourceBoxesOfPatchSegments(
    absl::Span<const int64_t> global_dimensions,
    absl::Span<const int64_t> shards_per_dimension,
    const ElementBox& destination_box) {
  if (absl::Status status = ValidateGlobalDimensions(global_dimensions);
      !status.ok()) {
    return status;
  }
  if (absl::Status status =
          ValidateBox(destination_box, global_dimensions, "destination");
      !status.ok()) {
    return status;
  }
  const int rank = global_dimensions.size();
  if (shards_per_dimension.size() != rank) {
    return absl::InvalidArgumentError(
        absl::StrCat("shard counts ", FormatDimensions(shards_per_dimension),
                     " do not match the tensor rank ", rank));
  }

  // Along each dimension: the size of a trainer shard, and the first shard
  // and number of shards the destination box covers.
  std::vector<int64_t> shard_size(rank);
  std::vector<int64_t> first_shard(rank);
  std::vector<int64_t> shard_count(rank);
  uint64_t segments = 1;
  for (int d = 0; d < rank; ++d) {
    const int64_t shards = shards_per_dimension[d];
    if (shards <= 0 || shards > global_dimensions[d]) {
      return absl::InvalidArgumentError(
          absl::StrCat("cannot split dimension ", d, " of size ",
                       global_dimensions[d], " into ", shards, " shards"));
    }
    shard_size[d] = global_dimensions[d] / shards;
    const int64_t box_start = destination_box.start[d];
    const int64_t box_end = box_start + destination_box.size[d];
    // The last shard also holds the remainder, so it starts at a multiple of
    // the shard size but ends at the tensor's end.
    const int64_t first = std::min(box_start / shard_size[d], shards - 1);
    const bool starts_on_boundary = first * shard_size[d] == box_start;
    int64_t last = shards - 1;
    bool ends_on_boundary = box_end == global_dimensions[d];
    if (!ends_on_boundary && box_end % shard_size[d] == 0 &&
        box_end / shard_size[d] <= shards - 1) {
      last = box_end / shard_size[d] - 1;
      ends_on_boundary = true;
    }
    if (!starts_on_boundary || !ends_on_boundary || last < first) {
      return absl::FailedPreconditionError(absl::StrCat(
          "destination box [", box_start, ", ", box_end, ") along dimension ",
          d, " is not a union of whole trainer shards of ", shard_size[d],
          " elements (", shards, " shards over ", global_dimensions[d],
          " elements)"));
    }
    first_shard[d] = first;
    shard_count[d] = last - first + 1;
    const uint64_t count = static_cast<uint64_t>(shard_count[d]);
    if (count > kMaxPatchSegments / segments) {
      return absl::ResourceExhaustedError(
          "destination box covers too many trainer shards");
    }
    segments *= count;
  }

  std::vector<ElementBox> boxes;
  boxes.reserve(segments);
  // Coordinates of the current shard within the covered part of the grid,
  // advanced in row-major order.
  std::vector<int64_t> coordinates(rank, 0);
  for (uint64_t segment = 0; segment < segments; ++segment) {
    ElementBox box;
    box.start.resize(rank);
    box.size.resize(rank);
    for (int d = 0; d < rank; ++d) {
      const int64_t shard = first_shard[d] + coordinates[d];
      box.start[d] = shard * shard_size[d];
      box.size[d] = shard == shards_per_dimension[d] - 1
                        ? global_dimensions[d] - box.start[d]
                        : shard_size[d];
    }
    boxes.push_back(std::move(box));
    for (int d = rank - 1; d >= 0; --d) {
      if (++coordinates[d] < shard_count[d]) {
        break;
      }
      coordinates[d] = 0;
    }
  }
  return boxes;
}

}  // namespace tpu_raiden::weight_sync::delta::tiling

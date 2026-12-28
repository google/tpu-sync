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

#ifndef THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_DELTA_TILING_TILED_INDEX_MAPPER_H_
#define THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_DELTA_TILING_TILED_INDEX_MAPPER_H_

// Maps elements of one shard of a tensor to their bytes in another shard's host
// staging buffer.
//
// Delta weight sync sends, per trainer shard, a list of changed elements
// addressed by their row-major index within that shard. A rollout device holds
// a different slice of the same tensor, and its staging buffer may hold the
// slice in the device's tiled layout rather than in row-major order. The
// classes below turn "element i of the trainer shard" into "byte offset in
// this device's staging buffer", or report that the element is stored on
// another device.

#include <cstdint>
#include <limits>
#include <vector>

#include "absl/base/attributes.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xla/layout.h"
#include "xla/shape.h"

namespace tpu_raiden::weight_sync::delta::tiling {

// Position reported for an element that is not stored in the destination
// buffer. Equal to the skip value of the delta apply step.
inline constexpr uint64_t kElementNotOnDevice =
    std::numeric_limits<uint64_t>::max();

// Largest tensor rank the mappers accept.
inline constexpr int kMaxRank = 8;

// An axis-aligned box of tensor elements in the tensor's global coordinates:
// along dimension d it covers [start[d], start[d] + size[d]).
struct ElementBox {
  std::vector<int64_t> start;
  std::vector<int64_t> size;
};

// How a shard's elements are arranged in its host staging buffer.
enum class StagingFormat {
  // Row-major (C order) over the shard, which is how a weight transfer delivers
  // them. A buffer stays in this format when the layer is not tiled on arrival.
  kLogical,
  // The device layout, exactly as TileBuffer() in weight_sync/tiling_utils.h
  // writes it. A buffer is in this format after it has been tiled on arrival,
  // or when it was filled by a relay that sent already tiled bytes.
  kDeviceTiled,
};

// Where each element of one shard lives in that shard's staging buffer.
//
// Immutable after creation and safe to share between threads. One instance
// serves every tensor that has the same shard shape, element type, device
// layout and staging format.
class StagingLayout {
 public:
  // Describes a staging buffer that holds a shard of shape `shard_shape`
  // (dimensions and element type; its own layout is ignored) in `format`.
  // `device_layout` is the layout TileBuffer() would be called with for this
  // shard; besides kDeviceTiled geometry, `device_layout.element_size_in_bits()
  // == 4` is consulted for packed 4-bit sub-byte types (F4E2M1FN, S4, U4),
  // which expose nibble offsets (4 bits per element, is_packed_4bit() == true)
  // in shard_shape.dimensions().
  //
  // Returns InvalidArgument if the shape is not an array of rank 1 to kMaxRank
  // with positive dimensions, or if `format` is kDeviceTiled with non-empty
  // `device_layout.tiles()` and `device_layout` is malformed (its
  // minor_to_major is not a permutation of the dimensions, or a tile has no
  // dimensions or a non-positive one); minor_to_major is ignored when
  // `device_layout.tiles()` is empty (matching TileBuffer()). Returns
  // Unimplemented for other layouts that pack elements below byte granularity,
  // and ResourceExhausted if the shard or its axis lookup tables are too large.
  static absl::StatusOr<StagingLayout> Create(const xla::Shape& shard_shape,
                                              const xla::Layout& device_layout,
                                              StagingFormat format);

  StagingLayout(const StagingLayout&) = default;
  StagingLayout& operator=(const StagingLayout&) = default;
  StagingLayout(StagingLayout&&) = default;
  StagingLayout& operator=(StagingLayout&&) = default;

  // Number of elements of the shard along each dimension.
  absl::Span<const int64_t> dimensions() const ABSL_ATTRIBUTE_LIFETIME_BOUND {
    return dimensions_;
  }

  // Size of one element in bits (4 for packed 4-bit types, 8 * element_bytes()
  // otherwise).
  int64_t element_bits() const { return element_bits_; }

  // Size of one element in bytes, or 0 when is_packed_4bit() is true. For
  // byte-sized types, the bytes of an element are contiguous in both formats.
  int64_t element_bytes() const { return element_bits_ / 8; }

  // Number of staging bytes the positions address, padding included. For
  // byte-sized types every position plus element_bytes() is at most this; for
  // packed 4-bit types every nibble offset is below 2 * staging_bytes().
  uint64_t staging_bytes() const { return staging_bytes_; }

  StagingFormat format() const { return format_; }

  // True when elements are packed 4-bit nibbles (Position() returns a nibble
  // offset: byte `pos >> 1`, bit shift `(pos & 1) * 4`).
  bool is_packed_4bit() const { return element_bits_ == 4; }

  // Returns the offset of the element at `indices` (one index per dimension,
  // each within dimensions()) in bytes, or in nibbles when is_packed_4bit() is
  // true, or kElementNotOnDevice if `indices` is out of range.
  uint64_t Position(absl::Span<const int64_t> indices) const;

 private:
  friend class TiledIndexMapper;

  StagingLayout() = default;

  std::vector<int64_t> dimensions_;
  int64_t element_bits_ = 0;
  uint64_t staging_bytes_ = 0;
  StagingFormat format_ = StagingFormat::kLogical;
  // The position of an element is the sum over dimensions d of
  // axis_positions_[d][index along d] (in bytes, or in nibbles when
  // is_packed_4bit() is true). Every layout TileBuffer() supports decomposes
  // this way; Create() verifies it.
  std::vector<std::vector<uint64_t>> axis_positions_;
};

// Maps row-major element indices within a source box to byte positions in the
// staging buffer of a destination box of the same tensor.
//
// Immutable after creation and safe to share between threads. Creation is
// cheap (it copies one table entry per source dimension element), so a mapper
// can be built per patch segment and dropped afterwards.
class TiledIndexMapper {
 public:
  // Creates the mapper from `source_box` (for example one trainer shard) to
  // the buffer described by `destination_layout`, which holds
  // `destination_box` (one rollout device's slice). Both boxes are in the
  // coordinates of a tensor of shape `global_dimensions`. The boxes may
  // overlap fully, partly or not at all.
  //
  // Returns InvalidArgument if the ranks differ, a box is empty or not inside
  // the tensor, or the size of `destination_box` differs from
  // `destination_layout.dimensions()`, and ResourceExhausted if `source_box`
  // or its axis lookup tables are too large.
  static absl::StatusOr<TiledIndexMapper> Create(
      absl::Span<const int64_t> global_dimensions, const ElementBox& source_box,
      const ElementBox& destination_box,
      const StagingLayout& destination_layout);

  TiledIndexMapper(const TiledIndexMapper&) = default;
  TiledIndexMapper& operator=(const TiledIndexMapper&) = default;
  TiledIndexMapper(TiledIndexMapper&&) = default;
  TiledIndexMapper& operator=(TiledIndexMapper&&) = default;

  // Number of elements in the source box; valid indices are below this.
  uint64_t source_elements() const { return source_elements_; }

  // Number of source elements that are stored in the destination buffer.
  uint64_t mapped_elements() const { return mapped_elements_; }

  // Size of one element in bits (4 for packed 4-bit types, 8 * element_bytes()
  // otherwise).
  int64_t element_bits() const { return element_bits_; }

  // Size of one element in bytes, or 0 when is_packed_4bit() is true.
  int64_t element_bytes() const { return element_bits_ / 8; }

  // Size of the destination staging buffer the positions address. For
  // byte-sized types every returned position plus element_bytes() is at most
  // this; for packed 4-bit types every returned nibble offset is below
  // 2 * destination_bytes().
  uint64_t destination_bytes() const { return destination_bytes_; }

  // True when Map()/MapSorted() return nibble offsets for a packed 4-bit
  // destination staging buffer.
  bool is_packed_4bit() const { return element_bits_ == 4; }

  // Returns the offset, in the destination staging buffer, of the source
  // element with row-major index `source_index` (in bytes, or in nibbles when
  // is_packed_4bit() is true), or kElementNotOnDevice if that element is not in
  // the destination box or `source_index` is not below source_elements().
  uint64_t Map(uint64_t source_index) const;

  // Sets positions[i] to Map(source_indices[i]) for every i. Correct for any
  // order of indices; fastest when they ascend, as in a patch segment.
  //
  // `positions` must be as long as `source_indices`. If it is shorter, only
  // its length is processed; if it is longer, the rest is set to
  // kElementNotOnDevice.
  void MapSorted(absl::Span<const uint64_t> source_indices,
                 absl::Span<uint64_t> positions) const;

 private:
  // One dimension of the source box.
  struct Axis {
    // Number of source elements along the dimension.
    uint64_t size = 1;
    // log2(size) if size is a power of two, otherwise -1.
    int shift = -1;
    // Indexed by the source coordinate: the element's contribution to the
    // destination position, or kOffDevice if the destination box does not
    // contain that coordinate.
    std::vector<uint64_t> positions;
  };

  // Added to a position sum once per dimension along which the element lies
  // outside the destination box. Larger than any staging buffer, and small
  // enough that kMaxRank of them do not overflow.
  static constexpr uint64_t kOffDevice = uint64_t{1} << 59;

  TiledIndexMapper() = default;

  // Returns the summed table entries of every dimension but the last for the
  // source row `row` (the source index divided by the last dimension's size).
  uint64_t RowPosition(uint64_t row) const;

  // Dimensions of the source box, major to minor.
  std::vector<Axis> axes_;
  uint64_t source_elements_ = 0;
  uint64_t mapped_elements_ = 0;
  int64_t element_bits_ = 0;
  uint64_t destination_bytes_ = 0;
};

// Returns the source boxes of the patch segments that a rollout device
// receives for one tensor, in the order the segments appear in the device's
// patch-layer buffer.
//
// The trainer splits dimension d of a tensor of shape `global_dimensions` into
// `shards_per_dimension[d]` slices of global_dimensions[d] /
// shards_per_dimension[d] elements, the last slice taking any remainder (the
// rule of compute_nd_shard_slices() in kv_cache/nd_slice_math.py). Each
// trainer shard produces one patch segment. The patch layer is declared with
// one leading dimension per tensor dimension, of size shards_per_dimension[d]
// (dimensions of size 1 may be left out, which does not change the order),
// followed by the segment length. A device whose slice of the tensor is
// `destination_box` receives the segments of the trainer shards that make up
// that box, in row-major order over the shard grid: segment j is at offset
// j * segment length of the device's patch-layer buffer and patches the j-th
// box of the result.
//
// Returns InvalidArgument for malformed arguments, FailedPrecondition if
// `destination_box` is not a union of whole trainer shards (in which case the
// patch layer cannot be routed this way), and ResourceExhausted if
// `destination_box` covers too many trainer shards.
absl::StatusOr<std::vector<ElementBox>> SourceBoxesOfPatchSegments(
    absl::Span<const int64_t> global_dimensions,
    absl::Span<const int64_t> shards_per_dimension,
    const ElementBox& destination_box);

}  // namespace tpu_raiden::weight_sync::delta::tiling

#endif  // THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_DELTA_TILING_TILED_INDEX_MAPPER_H_

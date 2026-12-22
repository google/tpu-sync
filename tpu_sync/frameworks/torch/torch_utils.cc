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

#include "tpu_sync/frameworks/torch/torch_utils.h"

#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

#include "ATen/core/TensorBody.h"
#include "xla/shape.h"
#include "tpu_sync/core/raw_transfer_core.h"
#include "tpu_sync/frameworks/torch/torch_tpu_utils.h"

namespace tpu_raiden {
namespace torch {
namespace {

bool SameLogicalMetadata(const UnpackedTensors& out,
                         const UnpackedTensor& tensor) {
  return out.logical_dimensions == tensor.logical_dimensions &&
         out.logical_slice_byte_size == tensor.logical_slice_byte_size &&
         out.logical_physical_size == tensor.logical_physical_size;
}

}  // namespace

UnpackedTensors UnpackTorchTensors(
    const std::vector<std::vector<at::Tensor>>& device_tensors,
    bool unsafe_skip_buffer_lock, FoldedViews folded_views) {
  UnpackedTensors out;
  size_t num_layers = device_tensors.size();
  if (num_layers == 0) return out;

  size_t num_shards = device_tensors[0].size();
  out.buffers.reserve(num_layers);
  bool logical_metadata_mismatch = false;
  bool missing_logical_metadata = false;
  // Whether some tensor reads its base buffer as rows of another leading
  // dimension (FoldedViews::kAcceptRank2ByteRows), so only its logical
  // metadata gives the row size.
  bool byte_rows = false;

  for (size_t l = 0; l < num_layers; ++l) {
    if (device_tensors[l].size() != num_shards) {
      throw std::invalid_argument(
          "Symmetrical shards count mismatch across layers during PyTorch "
          "unpack");
    }
    std::vector<raiden::RaidenBufferHandle> shard_buffers;
    shard_buffers.reserve(num_shards);
    for (size_t sh = 0; sh < num_shards; ++sh) {
      UnpackedTensor unpacked = UnpackTorchTensor(
          device_tensors[l][sh], unsafe_skip_buffer_lock, folded_views);

      const xla::Shape& base_shape = unpacked.buffer.shape;
      if (folded_views == FoldedViews::kAcceptRank2ByteRows &&
          !unpacked.logical_dimensions.empty() &&
          base_shape.dimensions().size() >= 2 &&
          base_shape.dimensions(0) != unpacked.logical_dimensions[0]) {
        byte_rows = true;
      }
      if (unpacked.logical_slice_byte_size == 0 ||
          unpacked.logical_physical_size == 0 ||
          unpacked.logical_dimensions.empty()) {
        missing_logical_metadata = true;
      } else if (!logical_metadata_mismatch) {
        if (!out.has_logical_metadata) {
          out.logical_dimensions = unpacked.logical_dimensions;
          out.logical_slice_byte_size = unpacked.logical_slice_byte_size;
          out.logical_physical_size = unpacked.logical_physical_size;
          out.has_logical_metadata = true;
        } else if (!SameLogicalMetadata(out, unpacked)) {
          out.has_logical_metadata = false;
          out.logical_dimensions.clear();
          out.logical_slice_byte_size = 0;
          out.logical_physical_size = 0;
          logical_metadata_mismatch = true;
        }
      }
      shard_buffers.push_back(unpacked.buffer);
      // Retain every owning ref so the base storage buffers stay pinned for
      // the lifetime of `out.refs`. (The test mock returns no ref -- nullopt --
      // since it hands back pre-registered buffers with no materialization.)
      if (unpacked.ref) {
        out.refs.push_back(std::move(*unpacked.ref));
      }
    }
    out.buffers.push_back(std::move(shard_buffers));
  }
  if (byte_rows && (logical_metadata_mismatch || missing_logical_metadata)) {
    // Without shared logical metadata, consumers size rows by the base
    // buffers' leading dimension, which a byte-row view does not use.
    throw std::invalid_argument(
        "Tensors that read their base storage buffers as rows of another "
        "leading dimension must all have the same shape, dtype and size");
  }
  return out;
}

}  // namespace torch
}  // namespace tpu_raiden

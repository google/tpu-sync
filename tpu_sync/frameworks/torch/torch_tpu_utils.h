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

#ifndef THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_FRAMEWORKS_TORCH_TORCH_TPU_UTILS_H_
#define THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_FRAMEWORKS_TORCH_TORCH_TPU_UTILS_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "ATen/core/TensorBody.h"
#include "csrc/api/tensor_buffer.h"
#include "tpu_sync/core/raw_transfer_core.h"

namespace tpu_raiden {
namespace torch {

// A materialized PjRtBuffer together with the owning TensorBufferHandle that
// keeps it alive.
//
// IMPORTANT: the `buffer` pointer is only valid while `ref` is alive. Callers
// that retain `buffer` past this call MUST keep `ref` alive for as long as they
// use it (e.g. store it in a member / attach it to the transfer future).
struct UnpackedTensor {
  raiden::RaidenBufferHandle buffer;
  std::optional<torch_tpu::TensorBufferHandle> ref;
  std::vector<int64_t> logical_dimensions;
  size_t logical_slice_byte_size = 0;
  size_t logical_physical_size = 0;
};

// How UnpackTorchTensor treats a tensor whose leading dimension differs from
// its base storage buffer's (outside of rank-1 raw byte storage), such as a
// folded view (`x.reshape(E * F, D).clone()`, which torch_tpu backs with x's
// [E, F, D] buffer) or a rank-2 byte-row view. Consumers that address the
// unpacked buffer in units of the base buffer's leading dimension must reject
// such tensors.
enum class FoldedViews {
  kReject,
  // Accepts a rank-2 view with any other leading dimension as rows of bytes
  // (e.g. [B * 8, n] over a [B * 25, 128, 8, 128] KV cache, keeping each
  // page's leading bytes), if the device keeps the base buffer's dimension-0
  // slices contiguous and unpadded: view row r is device bytes
  // [r * row_bytes, (r + 1) * row_bytes) of the buffer, in device order, not
  // the view's element order. Used by KVCacheManager, which addresses buffers
  // by `logical_slice_byte_size` and copies bytes as they are. Higher-rank
  // folded views (e.g. [2, 8, 8, 128] viewed as [16, 8, 128]) remain rejected.
  kAcceptRank2ByteRows,
  // Accepts the tensor if its base buffer keeps every element at the device
  // byte offset where a buffer of the tensor's shape would, which suffices for
  // consumers that copy whole buffers.
  kAcceptIfLayoutMatches,
};

// Unpacks a single PyTorch tensor into its materialized PjRtBuffer AND the
// owning TensorBufferHandle. Throws if validation or materialization fails.
UnpackedTensor UnpackTorchTensor(const at::Tensor& tensor,
                                 bool unsafe_skip_buffer_lock,
                                 FoldedViews folded_views);

}  // namespace torch
}  // namespace tpu_raiden

#endif  // THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_FRAMEWORKS_TORCH_TORCH_TPU_UTILS_H_

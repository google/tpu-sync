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

#ifndef THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_FRAMEWORKS_TORCH_TORCH_RAW_TRANSFER_H_
#define THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_FRAMEWORKS_TORCH_TORCH_RAW_TRANSFER_H_

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "ATen/core/TensorBody.h"
#include "csrc/api/tensor_buffer.h"
#include "xla/pjrt/pjrt_client.h"
#include "tpu_sync/core/raw_transfer_core.h"

namespace raiden {

class RawHostBuffer {
 public:
  explicit RawHostBuffer(int64_t size_bytes);
  ~RawHostBuffer() = default;

  uintptr_t DataPtr() const;
  void* MutableData() const;
  const void* Data() const;
  size_t SizeBytes() const;
  bool IsPjRtBacked() const;
  void EnsureBoundToDevice(xla::PjRtDevice* device);

 private:
  size_t size_bytes_ = 0;
  void* data_ptr_ = nullptr;
  std::unique_ptr<xla::PjRtBuffer> pjrt_buffer_;
  c10::DataPtr data_;
};

class PinnedHostView {
 public:
  explicit PinnedHostView(const at::Tensor& tpu_tensor);
  ~PinnedHostView() = default;

  PinnedHostView(const PinnedHostView&) = delete;
  PinnedHostView& operator=(const PinnedHostView&) = delete;
  PinnedHostView(PinnedHostView&&) = default;
  PinnedHostView& operator=(PinnedHostView&&) = default;

  uintptr_t DataPtr() const;
  size_t SizeBytes() const;
  const std::string& Layout() const;
  const std::vector<int64_t>& MinorToMajor() const;
  const std::vector<std::vector<int64_t>>& Tiles() const;
  bool IsClosed() const;
  void Close();

 private:
  uintptr_t data_ptr_ = 0;
  size_t size_bytes_ = 0;
  std::string layout_;
  std::vector<int64_t> minor_to_major_;
  std::vector<std::vector<int64_t>> tiles_;
  bool closed_ = false;
  // Destroy `buffer_` before `buffer_ref_` (matches PreparedTorchRawTransfer).
  std::optional<torch_tpu::TensorBufferHandle> buffer_ref_;
  RaidenBufferHandle buffer_;
};

class PreparedTorchRawTransfer
    : public std::enable_shared_from_this<PreparedTorchRawTransfer> {
 public:
  PreparedTorchRawTransfer(const at::Tensor& tpu_tensor,
                           std::shared_ptr<RawHostBuffer> host_buffer,
                           bool unsafe_skip_buffer_lock);

  size_t PhysicalSizeBytes() const;
  std::shared_ptr<RawHostBuffer> HostBuffer() const;

  PjRtCopyFuture D2HAsync();
  PjRtCopyFuture H2DAsync();
  void D2H();
  void H2D();

 private:
  std::shared_ptr<RawHostBuffer> host_buffer_;
  // Pins the base storage buffer behind `buffer_` for this object's lifetime.
  std::optional<torch_tpu::TensorBufferHandle> buffer_ref_;
  size_t physical_size_ = 0;
  RaidenBufferHandle buffer_;
};

// Raw device<->host DMA over torch tensors, mirroring the JAX-side
// _raw_transfer surface. Each call materializes the TPU tensor's PjRtBuffer
// and awaits its ready future before issuing the copy (the raw PJRT copy API
// does not chain on buffer readiness), so a transfer issued right after the
// producing op reads committed data. Later torch ops on the same tensor
// produce new device buffers; re-issue the transfer (or re-create a
// PreparedTorchRawTransfer) to observe them. Host tensors must be CPU,
// contiguous, and SHOULD be pinned (pin_memory=True or RawHostBuffer):
// pageable memory silently degrades to staged copies — a warning is logged,
// and TPU_RAIDEN_RAW_REQUIRE_PINNED_HOST=1 turns it into an error.
// `unsafe_skip_buffer_lock` skips the dynamic safety locking of the device
// buffer for the duration of the copy, matching the JAX bindings' parameter.
PjRtCopyFuture TransferD2HBatchAsync(
    const std::vector<at::Tensor>& src_arrs,
    const std::vector<at::Tensor>& dst_arrs,
    const std::vector<int64_t>& src_offsets_major_dim,
    const std::vector<int64_t>& dst_offsets_major_dim,
    const std::vector<int64_t>& copy_sizes_major_dim,
    bool unsafe_skip_buffer_lock = false);

PjRtCopyFuture TransferH2DBatchAsync(
    const std::vector<at::Tensor>& src_arrs,
    const std::vector<at::Tensor>& dst_arrs,
    const std::vector<int64_t>& src_offsets_major_dim,
    const std::vector<int64_t>& dst_offsets_major_dim,
    const std::vector<int64_t>& copy_sizes_major_dim,
    bool unsafe_skip_buffer_lock = false);

// Bytes of one major-dimension slice of `tpu_tensor` as laid out on the
// device: what one unit of `copy_sizes_major_dim` moves and what a host
// buffer must hold per unit. Differs from nbytes / size(0) for tensors whose
// device layout pads the minor dimensions or packs sub-byte elements (the
// float4_e2m1fn_x2 weights, whose storage XLA accounts at one byte per
// nibble).
int64_t MajorSliceBytes(const at::Tensor& tpu_tensor,
                        bool unsafe_skip_buffer_lock = false);

PjRtCopyFuture TransferD2HAsync(
    const at::Tensor& src_arr, const at::Tensor& dst_arr,
    const std::vector<int64_t>& src_offsets_major_dim,
    const std::vector<int64_t>& dst_offsets_major_dim,
    const std::vector<int64_t>& copy_sizes_major_dim,
    bool unsafe_skip_buffer_lock = false);

PjRtCopyFuture TransferH2DAsync(
    const at::Tensor& src_arr, const at::Tensor& dst_arr,
    const std::vector<int64_t>& src_offsets_major_dim,
    const std::vector<int64_t>& dst_offsets_major_dim,
    const std::vector<int64_t>& copy_sizes_major_dim,
    bool unsafe_skip_buffer_lock = false);

}  // namespace raiden

#endif  // THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_FRAMEWORKS_TORCH_TORCH_RAW_TRANSFER_H_

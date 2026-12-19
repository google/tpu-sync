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

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/plugin/xla_cpu/xla_cpu_pjrt_client.h"
#include "tpu_sync/core/buffer_utils.h"
#include "tpu_sync/core/raw_transfer_core.h"
#include "tpu_sync/core/raw_transfer_impl.h"
#include "tpu_sync/core/utils.h"

namespace tpu_raiden {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;

class RawTransferBoundsTest : public ::testing::Test {
 protected:
  void SetUp() override {
    TF_ASSERT_OK_AND_ASSIGN(client_,
                         xla::GetXlaPjrtCpuClient(xla::CpuClientOptions()));
    TF_ASSERT_OK_AND_ASSIGN(
        xla::PjRtMemorySpace * memory_space,
        client_->addressable_devices()[0]->default_memory_space());
    // f32[16, 32, 32]: 16 slices of 4096 bytes each (65536 bytes total).
    std::vector<float> data(16 * 32 * 32, 1.0f);
    TF_ASSERT_OK_AND_ASSIGN(
        pjrt_buffer_,
        client_->BufferFromHostBuffer(
            data.data(), xla::F32, {16, 32, 32}, /*byte_strides=*/std::nullopt,
            xla::PjRtClient::HostBufferSemantics::
                kImmutableUntilTransferCompletes,
            /*on_done_with_host_buffer=*/nullptr, memory_space,
            /*device_layout=*/nullptr));
    ASSERT_THAT(pjrt_buffer_->GetReadyFuture().Await(), IsOk());
    std::vector<std::vector<xla::PjRtBuffer*>> device_buffers = {
        {pjrt_buffer_.get()}};
    TF_ASSERT_OK_AND_ASSIGN(
        handles_,
        UnpackLayers(device_buffers, /*unsafe_skip_buffer_lock=*/true));
  }

  std::unique_ptr<xla::PjRtClient> client_;
  std::unique_ptr<xla::PjRtBuffer> pjrt_buffer_;
  std::vector<std::vector<raiden::RaidenBufferHandle>> handles_;
};

TEST_F(RawTransferBoundsTest, D2hRejectsNegativeOffsetsAndSizes) {
  std::vector<uint8_t> host(4 * 4096, 0);
  std::vector<uint8_t*> dst_ptrs = {host.data()};
  std::vector<size_t> dst_sizes = {host.size()};

  // Negative destination offset whose end (dst + cnt = 4 slices) would
  // otherwise pass the upper-bound check and write 16 KiB before `host`.
  EXPECT_THAT(raiden::transfer_d2h_core(handles_[0], dst_ptrs, dst_sizes,
                                        /*src_offsets_major_dim=*/{0},
                                        /*dst_offsets_major_dim=*/{-4},
                                        /*copy_sizes_major_dim=*/{8},
                                        /*unsafe_skip_buffer_lock=*/true),
              StatusIs(absl::StatusCode::kInvalidArgument));

  EXPECT_THAT(raiden::transfer_d2h_core(handles_[0], dst_ptrs, dst_sizes,
                                        /*src_offsets_major_dim=*/{-1},
                                        /*dst_offsets_major_dim=*/{0},
                                        /*copy_sizes_major_dim=*/{2},
                                        /*unsafe_skip_buffer_lock=*/true),
              StatusIs(absl::StatusCode::kInvalidArgument));

  EXPECT_THAT(raiden::transfer_d2h_core(handles_[0], dst_ptrs, dst_sizes,
                                        /*src_offsets_major_dim=*/{0},
                                        /*dst_offsets_major_dim=*/{0},
                                        /*copy_sizes_major_dim=*/{-1},
                                        /*unsafe_skip_buffer_lock=*/true),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(RawTransferBoundsTest, D2hRejectsOverflowingOffsetsAndSizes) {
  std::vector<uint8_t> host(4 * 4096, 0);
  std::vector<uint8_t*> dst_ptrs = {host.data()};
  std::vector<size_t> dst_sizes = {host.size()};
  constexpr int64_t kMaxI64 = std::numeric_limits<int64_t>::max();
  // Multiplication overflow: (kMaxI64 / 4096 + 1) * 4096 overflows int64_t.
  constexpr int64_t kMulOverflow = kMaxI64 / 4096 + 1;
  // Addition overflow: two non-overflowing byte values whose sum overflows.
  constexpr int64_t kHalfSlices = (kMaxI64 / 4096) / 2 + 1;

  EXPECT_THAT(
      raiden::transfer_d2h_core(handles_[0], dst_ptrs, dst_sizes,
                                /*src_offsets_major_dim=*/{0},
                                /*dst_offsets_major_dim=*/{kMulOverflow},
                                /*copy_sizes_major_dim=*/{1},
                                /*unsafe_skip_buffer_lock=*/true),
      StatusIs(absl::StatusCode::kInvalidArgument));

  EXPECT_THAT(raiden::transfer_d2h_core(handles_[0], dst_ptrs, dst_sizes,
                                        /*src_offsets_major_dim=*/{kHalfSlices},
                                        /*dst_offsets_major_dim=*/{0},
                                        /*copy_sizes_major_dim=*/{kHalfSlices},
                                        /*unsafe_skip_buffer_lock=*/true),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(RawTransferBoundsTest, D2hValidatesAllSegmentsBeforeIssuingCopies) {
  std::vector<uint8_t> host(4 * 4096, 0xAB);
  std::vector<uint8_t*> dst_ptrs = {host.data()};
  std::vector<size_t> dst_sizes = {host.size()};

  // Segment 0 is valid, segment 1 is negative: rejected before segment 0 runs.
  EXPECT_THAT(raiden::transfer_d2h_core(handles_[0], dst_ptrs, dst_sizes,
                                        /*src_offsets_major_dim=*/{0, 0},
                                        /*dst_offsets_major_dim=*/{0, -1},
                                        /*copy_sizes_major_dim=*/{1, 2},
                                        /*unsafe_skip_buffer_lock=*/true),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_EQ(host[0], 0xAB);
}

TEST_F(RawTransferBoundsTest, H2dRejectsNegativeAndOverflowingOffsets) {
  std::vector<uint8_t> host(4 * 4096, 0);
  std::vector<const uint8_t*> src_ptrs = {host.data()};
  std::vector<size_t> src_sizes = {host.size()};
  constexpr int64_t kMaxI64 = std::numeric_limits<int64_t>::max();
  constexpr int64_t kMulOverflow = kMaxI64 / 4096 + 1;
  constexpr int64_t kHalfSlices = (kMaxI64 / 4096) / 2 + 1;

  // Negative source offset whose end (src + cnt = 4 slices) would otherwise
  // pass the upper-bound check and read 16 KiB before `host`.
  EXPECT_THAT(raiden::transfer_h2d_core(handles_[0], src_ptrs, src_sizes,
                                        /*src_offsets_major_dim=*/{-4},
                                        /*dst_offsets_major_dim=*/{0},
                                        /*copy_sizes_major_dim=*/{8},
                                        /*unsafe_skip_buffer_lock=*/true),
              StatusIs(absl::StatusCode::kInvalidArgument));

  EXPECT_THAT(raiden::transfer_h2d_core(handles_[0], src_ptrs, src_sizes,
                                        /*src_offsets_major_dim=*/{0},
                                        /*dst_offsets_major_dim=*/{-1},
                                        /*copy_sizes_major_dim=*/{2},
                                        /*unsafe_skip_buffer_lock=*/true),
              StatusIs(absl::StatusCode::kInvalidArgument));

  EXPECT_THAT(raiden::transfer_h2d_core(handles_[0], src_ptrs, src_sizes,
                                        /*src_offsets_major_dim=*/{0},
                                        /*dst_offsets_major_dim=*/{0},
                                        /*copy_sizes_major_dim=*/{-1},
                                        /*unsafe_skip_buffer_lock=*/true),
              StatusIs(absl::StatusCode::kInvalidArgument));

  EXPECT_THAT(
      raiden::transfer_h2d_core(handles_[0], src_ptrs, src_sizes,
                                /*src_offsets_major_dim=*/{kMulOverflow},
                                /*dst_offsets_major_dim=*/{0},
                                /*copy_sizes_major_dim=*/{1},
                                /*unsafe_skip_buffer_lock=*/true),
      StatusIs(absl::StatusCode::kInvalidArgument));

  EXPECT_THAT(raiden::transfer_h2d_core(handles_[0], src_ptrs, src_sizes,
                                        /*src_offsets_major_dim=*/{0},
                                        /*dst_offsets_major_dim=*/{kHalfSlices},
                                        /*copy_sizes_major_dim=*/{kHalfSlices},
                                        /*unsafe_skip_buffer_lock=*/true),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(RawTransferBoundsTest, RejectsOutOfRangeAndSmallSecondaryShard) {
  std::vector<uint8_t> host(4 * 4096, 0xAB);
  std::vector<uint8_t*> dst_ptrs = {host.data()};
  std::vector<size_t> dst_sizes = {host.size()};
  std::vector<const uint8_t*> src_ptrs = {host.data()};
  std::vector<size_t> src_sizes = {host.size()};

  // Non-overflowing out-of-range segment returns OutOfRangeError.
  EXPECT_THAT(raiden::transfer_d2h_core(handles_[0], dst_ptrs, dst_sizes,
                                        /*src_offsets_major_dim=*/{0},
                                        /*dst_offsets_major_dim=*/{3},
                                        /*copy_sizes_major_dim=*/{2},
                                        /*unsafe_skip_buffer_lock=*/true),
              StatusIs(absl::StatusCode::kOutOfRange));
  EXPECT_THAT(raiden::transfer_h2d_core(handles_[0], src_ptrs, src_sizes,
                                        /*src_offsets_major_dim=*/{3},
                                        /*dst_offsets_major_dim=*/{0},
                                        /*copy_sizes_major_dim=*/{2},
                                        /*unsafe_skip_buffer_lock=*/true),
              StatusIs(absl::StatusCode::kOutOfRange));

  // Multi-shard: shard 0 fits, shard 1 is too small. Rejected upfront without
  // writing to shard 0.
  std::vector<uint8_t> small_host(1 * 4096, 0xCD);
  std::vector<raiden::RaidenBufferHandle> two_shards = {handles_[0][0],
                                                        handles_[0][0]};
  EXPECT_THAT(
      raiden::transfer_d2h_core(two_shards, {host.data(), small_host.data()},
                                {host.size(), small_host.size()},
                                /*src_offsets_major_dim=*/{0},
                                /*dst_offsets_major_dim=*/{0},
                                /*copy_sizes_major_dim=*/{2},
                                /*unsafe_skip_buffer_lock=*/true),
      StatusIs(absl::StatusCode::kOutOfRange));
  EXPECT_EQ(host[0], 0xAB);

  EXPECT_THAT(
      raiden::transfer_h2d_core(two_shards, {host.data(), small_host.data()},
                                {host.size(), small_host.size()},
                                /*src_offsets_major_dim=*/{0},
                                /*dst_offsets_major_dim=*/{0},
                                /*copy_sizes_major_dim=*/{2},
                                /*unsafe_skip_buffer_lock=*/true),
      StatusIs(absl::StatusCode::kOutOfRange));
}

TEST_F(RawTransferBoundsTest, ValidPartialD2hAndH2dSucceed) {
  std::vector<uint8_t> host(4 * 4096, 0);
  std::vector<uint8_t*> dst_ptrs = {host.data()};
  std::vector<size_t> dst_sizes = {host.size()};
  TF_ASSERT_OK_AND_ASSIGN(
      raiden::PjRtCopyFuture d2h,
      raiden::transfer_d2h_core(handles_[0], dst_ptrs, dst_sizes,
                                /*src_offsets_major_dim=*/{2},
                                /*dst_offsets_major_dim=*/{1},
                                /*copy_sizes_major_dim=*/{2},
                                /*unsafe_skip_buffer_lock=*/true));
  ASSERT_THAT(d2h.Await(), IsOk());

  std::vector<const uint8_t*> src_ptrs = {host.data()};
  std::vector<size_t> src_sizes = {host.size()};
  TF_ASSERT_OK_AND_ASSIGN(
      raiden::PjRtCopyFuture h2d,
      raiden::transfer_h2d_core(handles_[0], src_ptrs, src_sizes,
                                /*src_offsets_major_dim=*/{1},
                                /*dst_offsets_major_dim=*/{2},
                                /*copy_sizes_major_dim=*/{2},
                                /*unsafe_skip_buffer_lock=*/true));
  ASSERT_THAT(h2d.Await(), IsOk());
}

TEST(ComputeAndValidateChunksTest, RejectsInvalidSizesAndSegments) {
  constexpr int64_t kSlice = 4096;
  constexpr int64_t kPhys = 16 * kSlice;
  constexpr int64_t kCpu = 4 * kSlice;
  constexpr int64_t kMaxI64 = std::numeric_limits<int64_t>::max();
  constexpr int64_t kMulOverflow = kMaxI64 / kSlice + 1;
  constexpr int64_t kHalfSlices = (kMaxI64 / kSlice) / 2 + 1;

  // Negative offsets.
  EXPECT_THAT(ComputeAndValidateChunks(kSlice, kPhys, kCpu, /*is_partial=*/true,
                                       {0}, {-4}, {8}, /*is_d2h=*/true),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ComputeAndValidateChunks(kSlice, kPhys, kCpu, /*is_partial=*/true,
                                       {-4}, {0}, {8}, /*is_d2h=*/false),
              StatusIs(absl::StatusCode::kInvalidArgument));
  // Multiplication and addition overflow.
  EXPECT_THAT(
      ComputeAndValidateChunks(kSlice, kPhys, kCpu, /*is_partial=*/true, {0},
                               {kMulOverflow}, {1}, /*is_d2h=*/true),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ComputeAndValidateChunks(kSlice, kPhys, kCpu, /*is_partial=*/true,
                                       {kHalfSlices}, {0}, {kHalfSlices},
                                       /*is_d2h=*/false),
              StatusIs(absl::StatusCode::kInvalidArgument));
  // Negative slice size, mismatched list lengths, negative buffer sizes.
  EXPECT_THAT(ComputeAndValidateChunks(/*slice_byte_size=*/-1, kPhys, kCpu,
                                       /*is_partial=*/true, {0}, {0}, {1},
                                       /*is_d2h=*/true),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ComputeAndValidateChunks(kSlice, kPhys, kCpu, /*is_partial=*/true,
                                       {0, 1}, {0}, {1}, /*is_d2h=*/true),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ComputeAndValidateChunks(kSlice, /*physical_size=*/-1, kCpu,
                                       /*is_partial=*/false, {}, {}, {},
                                       /*is_d2h=*/true),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ComputeAndValidateChunks(kSlice, kPhys, /*max_cpu_size=*/-1,
                                       /*is_partial=*/false, {}, {}, {},
                                       /*is_d2h=*/false),
              StatusIs(absl::StatusCode::kInvalidArgument));
  // CPU tensor too small for a full copy.
  EXPECT_THAT(
      ComputeAndValidateChunks(kSlice, kPhys, kCpu, /*is_partial=*/false, {},
                               {}, {}, /*is_d2h=*/true),
      StatusIs(absl::StatusCode::kInvalidArgument));
  // Partial-copy chunk past the end of the CPU tensor.
  EXPECT_THAT(ComputeAndValidateChunks(kSlice, kPhys, kCpu, /*is_partial=*/true,
                                       {0}, {3}, {2}, /*is_d2h=*/true),
              StatusIs(absl::StatusCode::kOutOfRange));
  EXPECT_THAT(ComputeAndValidateChunks(kSlice, kPhys, kCpu, /*is_partial=*/true,
                                       {3}, {0}, {2}, /*is_d2h=*/false),
              StatusIs(absl::StatusCode::kOutOfRange));
}

TEST(ComputeAndValidateChunksTest, ConvertsValidSegmentsToBytes) {
  constexpr int64_t kSlice = 4096;
  constexpr int64_t kPhys = 16 * kSlice;
  constexpr int64_t kCpu = 4 * kSlice;

  TF_ASSERT_OK_AND_ASSIGN(
      const std::vector<RawCopyChunk> chunks,
      ComputeAndValidateChunks(kSlice, kPhys, kCpu, /*is_partial=*/true, {2},
                               {1}, {2}, /*is_d2h=*/true));
  ASSERT_EQ(chunks.size(), 1u);
  EXPECT_EQ(chunks[0].src_offset, 2 * kSlice);
  EXPECT_EQ(chunks[0].dst_offset, 1 * kSlice);
  EXPECT_EQ(chunks[0].size_bytes, 2 * kSlice);

  // A buffer with an empty minor dimension has zero-byte slices; its partial
  // copies stay valid and are zero-length.
  TF_ASSERT_OK_AND_ASSIGN(
      const std::vector<RawCopyChunk> empty_chunks,
      ComputeAndValidateChunks(/*slice_byte_size=*/0, /*physical_size=*/0,
                               /*max_cpu_size=*/0, /*is_partial=*/true, {1},
                               {2}, {3}, /*is_d2h=*/true));
  ASSERT_EQ(empty_chunks.size(), 1u);
  EXPECT_EQ(empty_chunks[0].src_offset, 0);
  EXPECT_EQ(empty_chunks[0].dst_offset, 0);
  EXPECT_EQ(empty_chunks[0].size_bytes, 0);
}

TEST_F(RawTransferBoundsTest, AcquireExternalDmaAccessUnimplementedOnCpu) {
  TF_ASSERT_OK_AND_ASSIGN(raiden::RaidenBufferHandle handle,
                       raiden::RaidenBufferHandle::Acquire(pjrt_buffer_.get()));
  EXPECT_THAT(handle.AcquireExternalDmaAccess(),
              StatusIs(absl::StatusCode::kUnimplemented));
}

}  // namespace
}  // namespace tpu_raiden

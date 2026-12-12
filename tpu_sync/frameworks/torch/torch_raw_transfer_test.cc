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

#include "tpu_sync/frameworks/torch/torch_raw_transfer.h"

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "ATen/ops/equal.h"
#include "absl/status/status_matchers.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/plugin/xla_cpu/xla_cpu_pjrt_client.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/platform/test.h"
#include "tpu_sync/core/raw_dma_pacer.h"
#include "tpu_sync/frameworks/torch/torch_tpu_utils_mock.h"
#include "torch/csrc/autograd/generated/variable_factories.h"
#include "torch/torch.h"

namespace raiden {
namespace {

using ::tpu_raiden::torch::RegisterMockTensor;

class TorchRawTransferTest : public ::testing::Test {
 protected:
  void SetUp() override {
    TF_ASSERT_OK_AND_ASSIGN(client_,
                            xla::GetXlaPjrtCpuClient(xla::CpuClientOptions()));
    device_ = client_->addressable_devices()[0];
  }

  std::unique_ptr<xla::PjRtClient> client_;
  xla::PjRtDevice* device_;
};

TEST_F(TorchRawTransferTest, RawHostBufferAllocation) {
  RawHostBuffer buffer(1024);
  EXPECT_EQ(buffer.SizeBytes(), 1024);
  EXPECT_FALSE(buffer.IsPjRtBacked());

  buffer.EnsureBoundToDevice(device_);
  EXPECT_TRUE(buffer.IsPjRtBacked() || buffer.DataPtr() != 0);
  EXPECT_NE(buffer.DataPtr(), 0);
}

TEST_F(TorchRawTransferTest, PreparedTransferD2HAndH2D) {
  // Create a real CPU PJRT buffer to mock TPU buffer
  TF_ASSERT_OK_AND_ASSIGN(xla::PjRtMemorySpace * memory_space,
                          device_->default_memory_space());
  std::vector<float> initial_data(256, 42.0f);
  TF_ASSERT_OK_AND_ASSIGN(
      auto pjrt_buffer, client_->BufferFromHostBuffer(
                            initial_data.data(), xla::F32, {256},
                            /*byte_strides=*/std::nullopt,
                            xla::PjRtClient::HostBufferSemantics::
                                kImmutableUntilTransferCompletes,
                            /*on_done_with_host_buffer=*/nullptr, memory_space,
                            /*device_layout=*/nullptr));

  // Create a CPU PyTorch tensor to represent the TPU tensor
  at::Tensor tpu_tensor = ::torch::zeros({256}, ::torch::kFloat32);
  RegisterMockTensor(tpu_tensor, pjrt_buffer.get());

  // Create Host buffer
  auto host_buffer = std::make_shared<RawHostBuffer>(256 * sizeof(float));
  host_buffer->EnsureBoundToDevice(device_);

  // Prepare transfer
  auto transfer = std::make_shared<PreparedTorchRawTransfer>(
      tpu_tensor, host_buffer, /*unsafe_skip_buffer_lock=*/true);

  // Test D2H (Device to Host)
  transfer->D2H();

  // Verify host buffer has the data
  float* host_data = reinterpret_cast<float*>(host_buffer->MutableData());
  for (int i = 0; i < 256; ++i) {
    EXPECT_EQ(host_data[i], 42.0f);
  }

  // Modify host buffer data
  for (int i = 0; i < 256; ++i) {
    host_data[i] = 24.0f;
  }

  // Test H2D (Host to Device)
  transfer->H2D();

  // To verify H2D, we would need to read back from pjrt_buffer.
  // We can do this by creating another tensor/buffer and doing D2H again,
  // or just use PJRT API to read from pjrt_buffer.
  // Let's use PJRT API to check.
  std::vector<float> readback_data(256);
  ASSERT_OK(
      pjrt_buffer->CopyRawToHost(readback_data.data(), 0, 256 * sizeof(float))
          .Await());

  for (int i = 0; i < 256; ++i) {
    EXPECT_EQ(readback_data[i], 24.0f);
  }
}

TEST_F(TorchRawTransferTest, BatchTransferD2HAndH2D) {
  TF_ASSERT_OK_AND_ASSIGN(xla::PjRtMemorySpace * memory_space,
                          device_->default_memory_space());
  std::vector<float> initial_data(256, 42.0f);
  TF_ASSERT_OK_AND_ASSIGN(
      auto pjrt_buffer, client_->BufferFromHostBuffer(
                            initial_data.data(), xla::F32, {256},
                            /*byte_strides=*/std::nullopt,
                            xla::PjRtClient::HostBufferSemantics::
                                kImmutableUntilTransferCompletes,
                            /*on_done_with_host_buffer=*/nullptr, memory_space,
                            /*device_layout=*/nullptr));

  at::Tensor tpu_tensor = ::torch::zeros({256}, ::torch::kFloat32);
  RegisterMockTensor(tpu_tensor, pjrt_buffer.get());

  at::Tensor host_tensor = ::torch::zeros({256}, ::torch::kFloat32);

  // D2H Batch Async
  auto future = TransferD2HBatchAsync({tpu_tensor}, {host_tensor}, {}, {}, {});
  ASSERT_OK(future.Await());

  float* host_data = reinterpret_cast<float*>(host_tensor.data_ptr());
  for (int i = 0; i < 256; ++i) {
    EXPECT_EQ(host_data[i], 42.0f);
  }

  // Modify host data
  for (int i = 0; i < 256; ++i) {
    host_data[i] = 24.0f;
  }

  // H2D Batch Async
  auto future2 = TransferH2DBatchAsync({host_tensor}, {tpu_tensor}, {}, {}, {});
  ASSERT_OK(future2.Await());

  // Verify
  std::vector<float> readback_data(256);
  ASSERT_OK(
      pjrt_buffer->CopyRawToHost(readback_data.data(), 0, 256 * sizeof(float))
          .Await());

  for (int i = 0; i < 256; ++i) {
    EXPECT_EQ(readback_data[i], 24.0f);
  }
}

// Shrinks the process-wide DMA window so a small CPU buffer is split into
// many pieces, and restores the previous limits afterwards.
class ScopedTinyDmaWindow {
 public:
  explicit ScopedTinyDmaWindow(RawDmaPacer& pacer)
      : pacer_(pacer), saved_(pacer.options()) {
    pacer_.SetOptions(RawDmaPacerOptions{kWindowBytes, kChunkBytes});
    pacer_.ResetPeak();
  }
  ~ScopedTinyDmaWindow() { pacer_.SetOptions(saved_); }

  static constexpr int64_t kChunkBytes = 4096;
  static constexpr int64_t kWindowBytes = 4 * kChunkBytes;

 private:
  RawDmaPacer& pacer_;
  RawDmaPacerOptions saved_;
};

TEST_F(TorchRawTransferTest, PacedBatchTransferIsByteExact) {
  TF_ASSERT_OK_AND_ASSIGN(RawDmaPacer * pacer, RawDmaPacer::Global());
  ScopedTinyDmaWindow window(*pacer);
  // 1 MiB + 3 KiB: many full pieces plus an unaligned tail.
  constexpr int64_t kCount = (1 << 18) + 768;
  TF_ASSERT_OK_AND_ASSIGN(xla::PjRtMemorySpace * memory_space,
                          device_->default_memory_space());
  std::vector<float> zeros(kCount, 0.0f);
  TF_ASSERT_OK_AND_ASSIGN(
      auto pjrt_buffer, client_->BufferFromHostBuffer(
                            zeros.data(), xla::F32, {kCount},
                            /*byte_strides=*/std::nullopt,
                            xla::PjRtClient::HostBufferSemantics::
                                kImmutableUntilTransferCompletes,
                            /*on_done_with_host_buffer=*/nullptr, memory_space,
                            /*device_layout=*/nullptr));
  at::Tensor tpu_tensor = ::torch::zeros({kCount}, ::torch::kFloat32);
  RegisterMockTensor(tpu_tensor, pjrt_buffer.get());

  at::Tensor source = ::torch::arange(kCount, ::torch::kFloat32);
  ABSL_ASSERT_OK(
      TransferH2DBatchAsync({source}, {tpu_tensor}, {}, {}, {}).Await());
  std::vector<float> readback(kCount);
  ABSL_ASSERT_OK(
      pjrt_buffer->CopyRawToHost(readback.data(), 0, kCount * sizeof(float))
          .Await());
  for (int64_t i = 0; i < kCount; ++i) {
    ASSERT_EQ(readback[i], static_cast<float>(i)) << "at element " << i;
  }

  at::Tensor sink = ::torch::zeros({kCount}, ::torch::kFloat32);
  ABSL_ASSERT_OK(
      TransferD2HBatchAsync({tpu_tensor}, {sink}, {}, {}, {}).Await());
  EXPECT_TRUE(::torch::equal(sink, source));

  const RawDmaPacerStats stats = pacer->stats();
  EXPECT_LE(stats.peak_inflight_bytes, ScopedTinyDmaWindow::kWindowBytes);
  EXPECT_EQ(stats.inflight_bytes, 0);
}

TEST_F(TorchRawTransferTest, PacedPreparedTransferIsByteExact) {
  TF_ASSERT_OK_AND_ASSIGN(RawDmaPacer * pacer, RawDmaPacer::Global());
  ScopedTinyDmaWindow window(*pacer);
  constexpr int64_t kCount = 3 * 4096 + 5;  // Three full pieces plus a tail.
  TF_ASSERT_OK_AND_ASSIGN(xla::PjRtMemorySpace * memory_space,
                          device_->default_memory_space());
  std::vector<float> initial(kCount);
  for (int64_t i = 0; i < kCount; ++i) {
    initial[i] = static_cast<float>(i) * 0.5f;
  }
  TF_ASSERT_OK_AND_ASSIGN(
      auto pjrt_buffer, client_->BufferFromHostBuffer(
                            initial.data(), xla::F32, {kCount},
                            /*byte_strides=*/std::nullopt,
                            xla::PjRtClient::HostBufferSemantics::
                                kImmutableUntilTransferCompletes,
                            /*on_done_with_host_buffer=*/nullptr, memory_space,
                            /*device_layout=*/nullptr));
  at::Tensor tpu_tensor = ::torch::zeros({kCount}, ::torch::kFloat32);
  RegisterMockTensor(tpu_tensor, pjrt_buffer.get());
  auto host_buffer = std::make_shared<RawHostBuffer>(kCount * sizeof(float));
  host_buffer->EnsureBoundToDevice(device_);
  auto transfer = std::make_shared<PreparedTorchRawTransfer>(
      tpu_tensor, host_buffer, /*unsafe_skip_buffer_lock=*/true);

  transfer->D2H();
  float* host = reinterpret_cast<float*>(host_buffer->MutableData());
  for (int64_t i = 0; i < kCount; ++i) {
    ASSERT_EQ(host[i], initial[i]) << "at element " << i;
    host[i] = -host[i];
  }
  transfer->H2D();
  std::vector<float> readback(kCount);
  ABSL_ASSERT_OK(
      pjrt_buffer->CopyRawToHost(readback.data(), 0, kCount * sizeof(float))
          .Await());
  for (int64_t i = 0; i < kCount; ++i) {
    ASSERT_EQ(readback[i], -initial[i]) << "at element " << i;
  }
  EXPECT_LE(pacer->stats().peak_inflight_bytes,
            ScopedTinyDmaWindow::kWindowBytes);
}

xla::PjRtMemorySpace* FindPinnedHostMemorySpace(xla::PjRtDevice* device) {
  if (auto mem = device->memory_space_by_kind("pinned_host"); mem.ok()) {
    return mem.value();
  }
  for (xla::PjRtMemorySpace* ms : device->memory_spaces()) {
    if (ms->kind() == "pinned_host" || ms->kind() == "PINNED_HOST") return ms;
  }
  return nullptr;
}

static_assert(!std::is_copy_constructible_v<PinnedHostView>);
static_assert(!std::is_copy_assignable_v<PinnedHostView>);
static_assert(!std::is_move_constructible_v<PinnedHostView>);
static_assert(!std::is_move_assignable_v<PinnedHostView>);

TEST_F(TorchRawTransferTest, PinnedHostView1DAnd2DRoundTrip) {
  xla::PjRtMemorySpace* pinned_host = FindPinnedHostMemorySpace(device_);
  ASSERT_NE(pinned_host, nullptr);

  auto verify_shape = [&](std::vector<int64_t> dims,
                          std::vector<int64_t> expected_minor_to_major) {
    int64_t count = 1;
    for (int64_t d : dims) count *= d;
    std::vector<int32_t> initial(count);
    for (int64_t i = 0; i < count; ++i) initial[i] = static_cast<int32_t>(i + 1);
    TF_ASSERT_OK_AND_ASSIGN(
        auto pjrt_buffer,
        client_->BufferFromHostBuffer(
            initial.data(), xla::S32, dims, /*byte_strides=*/std::nullopt,
            xla::PjRtClient::HostBufferSemantics::
                kImmutableUntilTransferCompletes,
            /*on_done_with_host_buffer=*/nullptr, pinned_host,
            /*device_layout=*/nullptr));

    at::Tensor tensor = ::torch::zeros(dims, ::torch::kInt32);
    RegisterMockTensor(tensor, pjrt_buffer.get());

    PinnedHostView view(tensor);
    EXPECT_FALSE(view.IsClosed());
    EXPECT_NE(view.DataPtr(), 0u);
    EXPECT_EQ(view.SizeBytes(), static_cast<size_t>(count) * sizeof(int32_t));
    EXPECT_FALSE(view.Layout().empty());
    EXPECT_EQ(view.MinorToMajor(), expected_minor_to_major);

    auto* words = reinterpret_cast<int32_t*>(view.DataPtr());
    for (int64_t i = 0; i < count; ++i) {
      ASSERT_EQ(words[i], static_cast<int32_t>(i + 1));
      words[i] = static_cast<int32_t>(0x1000 + i);
    }

    std::vector<int32_t> readback(count);
    ABSL_ASSERT_OK(
        pjrt_buffer->CopyRawToHost(readback.data(), 0, count * sizeof(int32_t))
            .Await());
    for (int64_t i = 0; i < count; ++i) {
      EXPECT_EQ(readback[i], static_cast<int32_t>(0x1000 + i));
    }

    view.Close();
    view.Close();
    EXPECT_TRUE(view.IsClosed());
    EXPECT_EQ(view.DataPtr(), 0u);
    EXPECT_EQ(view.SizeBytes(), 0u);
    EXPECT_TRUE(view.Layout().empty());
    EXPECT_TRUE(view.MinorToMajor().empty());
    EXPECT_TRUE(view.Tiles().empty());
  };

  verify_shape({256}, {0});
  verify_shape({16, 64}, {1, 0});
}

TEST_F(TorchRawTransferTest, RaidenBufferHandleCApiGetHostPointer) {
  struct MockError {
    std::string msg;
  };
  static int destroyed_buffers = 0;
  static int destroyed_errors = 0;
  static void* returned_ptr = nullptr;
  static bool return_error = false;
  destroyed_buffers = 0;
  destroyed_errors = 0;

  PJRT_Api api{};
  api.struct_size = PJRT_Api_STRUCT_SIZE;
  api.PJRT_Error_Message = +[](PJRT_Error_Message_Args* a) {
    auto* err = reinterpret_cast<const MockError*>(a->error);
    a->message = err->msg.data();
    a->message_size = err->msg.size();
  };
  api.PJRT_Error_Destroy = +[](PJRT_Error_Destroy_Args* a) {
    delete reinterpret_cast<MockError*>(a->error);
    ++destroyed_errors;
  };

  auto mock_get = +[](PJRT_RawBuffer_GetHostPointer_Args* a) -> PJRT_Error* {
    if (return_error) {
      return reinterpret_cast<PJRT_Error*>(new MockError{"mock err"});
    }
    a->host_pointer = returned_ptr;
    return nullptr;
  };

  int32_t backing = 42;
  auto* raw_buf = reinterpret_cast<PJRT_RawBuffer*>(&backing);
  auto make_handle = [&](PJRT_RawBuffer_Extension* ext) {
    RaidenBufferHandle h;
    h.c_raw_buffer = raw_buf;
    h.c_hold = std::make_shared<RawBufferHolder>(&api, ext, raw_buf);
    return h;
  };

  PJRT_RawBuffer_Extension ext{};
  ext.base.struct_size = PJRT_STRUCT_SIZE(PJRT_RawBuffer_Extension,
                                          PJRT_RawBuffer_GetHostPointer);
  ext.PJRT_RawBuffer_Destroy = +[](PJRT_RawBuffer_Destroy_Args*) -> PJRT_Error* {
    ++destroyed_buffers;
    return nullptr;
  };
  ext.PJRT_RawBuffer_GetHostPointer = mock_get;

  returned_ptr = &backing;
  return_error = false;
  EXPECT_EQ(make_handle(&ext).GetHostPointer(), &backing);

  returned_ptr = nullptr;
  EXPECT_EQ(make_handle(&ext).GetHostPointer(), nullptr);

  return_error = true;
  EXPECT_THROW((void)make_handle(&ext).GetHostPointer(), std::runtime_error);
  EXPECT_EQ(destroyed_errors, 1);

  ext.PJRT_RawBuffer_GetHostPointer = nullptr;
  EXPECT_THROW((void)make_handle(&ext).GetHostPointer(), std::runtime_error);

  ext.PJRT_RawBuffer_GetHostPointer = mock_get;
  ext.base.struct_size = PJRT_STRUCT_SIZE(PJRT_RawBuffer_Extension,
                                          PJRT_RawBuffer_CopyRawDeviceToHost);
  EXPECT_THROW((void)make_handle(&ext).GetHostPointer(), std::runtime_error);
  EXPECT_EQ(destroyed_buffers, 5);
}

TEST_F(TorchRawTransferTest, PinnedHostViewRejectsInvalidInputs) {
  TF_ASSERT_OK_AND_ASSIGN(xla::PjRtMemorySpace * device_space,
                          device_->default_memory_space());
  std::vector<float> initial(64, 1.0f);
  TF_ASSERT_OK_AND_ASSIGN(
      auto pjrt_buffer,
      client_->BufferFromHostBuffer(
          initial.data(), xla::F32, {64}, /*byte_strides=*/std::nullopt,
          xla::PjRtClient::HostBufferSemantics::
              kImmutableUntilTransferCompletes,
          /*on_done_with_host_buffer=*/nullptr, device_space,
          /*device_layout=*/nullptr));

  at::Tensor non_pinned = ::torch::zeros({64}, ::torch::kFloat32);
  RegisterMockTensor(non_pinned, pjrt_buffer.get());
  EXPECT_THROW((void)PinnedHostView(non_pinned), std::invalid_argument);

  at::Tensor unregistered = ::torch::zeros({16}, ::torch::kInt32);
  EXPECT_THROW((void)PinnedHostView(unregistered), std::runtime_error);
}

}  // namespace
}  // namespace raiden

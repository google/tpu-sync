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
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "dlpack/dlpack.h"
#include "xla/pjrt/c_api_client/pjrt_c_api_client.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_common.h"
#include "xla/pjrt/plugin/plugin_names.h"
#include "xla/xla_data.pb.h"
#include "tpu_sync/core/raw_transfer_core.h"
#include "tpu_sync/frameworks/dlpack/dlpack_buffer.h"
#include "tpu_sync/rpc/raiden_service.pb.h"
#include "tpu_sync/weight_sync/weight_synchronizer_base.h"

namespace tpu_raiden::dlpack {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAreArray;
using ::testing::HasSubstr;

constexpr int64_t kRows = 256;
constexpr int64_t kCols = 128;
constexpr size_t kWeightBytes = kRows * kCols * sizeof(float);

// Stands in for a tensor that another framework allocated on the GPU: device
// memory that the PJRT client under test does not own, described by DLPack.
class DLPackGpuTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // The exporter shares the GPU with the client, so the client must not
    // reserve the device memory up front.
    TF_ASSERT_OK_AND_ASSIGN(
        client_, xla::GetCApiClient(kGpuPjrtName, {{"preallocate", false}}));
    TF_ASSERT_OK_AND_ASSIGN(
        xla::PjRtMemorySpace * memory_space,
        client_->addressable_devices()[0]->default_memory_space());

    weight_.resize(kRows * kCols);
    std::iota(weight_.begin(), weight_.end(), 1.0f);
    TF_ASSERT_OK_AND_ASSIGN(exporter_buffer_,
                         client_->BufferFromHostBuffer(
                             weight_.data(), xla::F32, {kRows, kCols},
                             /*byte_strides=*/std::nullopt,
                             xla::PjRtClient::HostBufferSemantics::
                                 kImmutableUntilTransferCompletes,
                             /*on_done_with_host_buffer=*/nullptr, memory_space,
                             /*device_layout=*/nullptr));
    ASSERT_OK(exporter_buffer_->GetReadyFuture().Await());
    TF_ASSERT_OK_AND_ASSIGN(const std::uintptr_t device_ptr,
                         client_->UnsafeBufferPointer(exporter_buffer_.get()));

    shape_ = {kRows, kCols};
    tensor_.dl_tensor.data = reinterpret_cast<void*>(device_ptr);
    tensor_.dl_tensor.device = {kDLCUDA, /*device_id=*/0};
    tensor_.dl_tensor.ndim = 2;
    tensor_.dl_tensor.dtype = {kDLFloat, /*bits=*/32, /*lanes=*/1};
    tensor_.dl_tensor.shape = shape_.data();
    tensor_.dl_tensor.strides = nullptr;
    tensor_.dl_tensor.byte_offset = 0;
    tensor_.manager_ctx = &deleter_calls_;
    tensor_.deleter = [](DLManagedTensor* self) {
      ++*static_cast<int*>(self->manager_ctx);
    };
  }

  std::unique_ptr<xla::PjRtClient> client_;
  std::vector<float> weight_;
  std::unique_ptr<xla::PjRtBuffer> exporter_buffer_;
  std::vector<int64_t> shape_;
  DLManagedTensor tensor_ = {};
  int deleter_calls_ = 0;
};

TEST_F(DLPackGpuTest, BufferOwnsTensorUntilDestroyed) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtBuffer> view,
                       PjRtBufferFromDLPack(client_.get(), &tensor_));
  EXPECT_EQ(view->dimensions(), absl::MakeConstSpan(shape_));
  EXPECT_EQ(view->element_type(), xla::F32);
  EXPECT_EQ(deleter_calls_, 0);

  view.reset();

  EXPECT_EQ(deleter_calls_, 1);
}

// The whole path of a weight sync source: a DLPack tensor becomes a PJRT
// buffer, the synchronizer copies it off the GPU and pushes it to a receiver.
TEST_F(DLPackGpuTest, WeightSyncPushesTensorToHostReceiver) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtBuffer> view,
                       PjRtBufferFromDLPack(client_.get(), &tensor_));
  TF_ASSERT_OK_AND_ASSIGN(raiden::RaidenBufferHandle handle,
                       raiden::RaidenBufferHandle::Acquire(view.get()));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<weight_sync::WeightSynchronizerBase> source,
      weight_sync::WeightSynchronizerBase::Create({{handle}},
                                                  /*local_port=*/0));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<weight_sync::WeightSynchronizerBase> receiver,
      weight_sync::WeightSynchronizerBase::Create(
          /*num_layers=*/1, /*num_shards=*/1, kWeightBytes, /*local_port=*/0,
          /*host_blocks_to_allocate=*/1));
  ASSERT_TRUE(receiver->local_port().has_value());

  tpu_sync::rpc::StartTransferRequest request;
  request.set_uuid(1);
  request.set_skip_d2h(false);
  tpu_sync::rpc::ShardPushEntryProto* entry =
      (*request.mutable_shard_push_schedules())[0].add_entries();
  entry->set_dst_peer(absl::StrCat("localhost:", *receiver->local_port()));
  entry->set_dst_shard_idx(0);
  entry->set_src_offset_bytes(0);
  entry->set_dst_offset_bytes(0);
  entry->set_size_bytes(kWeightBytes);
  entry->set_count(1);
  entry->set_layer_idx(0);
  ASSERT_OK(receiver->RegisterExpectedChunks(request.uuid(), 1));
  ASSERT_OK(source->PushWeightsResharded(request));
  ASSERT_OK(receiver->WaitForTransferCompletion(request.uuid()));

  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> received,
                       receiver->GetHostBuffer(0, 0));
  ASSERT_GE(received.size(), kWeightBytes);
  EXPECT_THAT(
      absl::MakeConstSpan(reinterpret_cast<const float*>(received.data()),
                          weight_.size()),
      ElementsAreArray(weight_));
}

TEST_F(DLPackGpuTest, RejectsHostTensorAndLeavesItWithCaller) {
  tensor_.dl_tensor.device = {kDLCPU, /*device_id=*/0};

  EXPECT_THAT(PjRtBufferFromDLPack(client_.get(), &tensor_),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("is not supported")));
  EXPECT_EQ(deleter_calls_, 0);
}

TEST_F(DLPackGpuTest, RejectsDeviceThatClientDoesNotHave) {
  tensor_.dl_tensor.device = {kDLCUDA, /*device_id=*/1000};

  EXPECT_THAT(PjRtBufferFromDLPack(client_.get(), &tensor_),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("no device 1000")));
  EXPECT_EQ(deleter_calls_, 0);
}

TEST_F(DLPackGpuTest, RejectsTensorThatIsNotCompactRowMajor) {
  // The strides of a transposed [kCols, kRows] tensor.
  std::vector<int64_t> strides = {1, kCols};
  tensor_.dl_tensor.strides = strides.data();

  EXPECT_THAT(PjRtBufferFromDLPack(client_.get(), &tensor_),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("not compact row-major")));
  EXPECT_EQ(deleter_calls_, 0);
}

// A weight in an 8-bit float format has the bytes of the tensor and one byte
// per element.
TEST_F(DLPackGpuTest, ViewsFp8Tensor) {
  shape_ = {kRows, kCols * static_cast<int64_t>(sizeof(float))};
  tensor_.dl_tensor.shape = shape_.data();
  tensor_.dl_tensor.dtype = {kDLFloat8_e4m3fn, /*bits=*/8, /*lanes=*/1};

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtBuffer> view,
                       PjRtBufferFromDLPack(client_.get(), &tensor_));

  EXPECT_EQ(view->element_type(), xla::F8E4M3FN);
  TF_ASSERT_OK_AND_ASSIGN(raiden::RaidenBufferHandle handle,
                       raiden::RaidenBufferHandle::Acquire(view.get()));
  EXPECT_EQ(handle.GetOnDeviceSizeInBytes(), kWeightBytes);
}

TEST_F(DLPackGpuTest, RejectsElementTypeNarrowerThanAByte) {
  tensor_.dl_tensor.dtype = {kDLFloat4_e2m1fn, /*bits=*/4, /*lanes=*/1};

  EXPECT_THAT(PjRtBufferFromDLPack(client_.get(), &tensor_),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("narrower than a byte")));
  EXPECT_EQ(deleter_calls_, 0);
}

// How PyTorch exports its packed 4-bit float (float4_e2m1fn_x2).
TEST_F(DLPackGpuTest, RejectsPackedFp4WithTwoLanes) {
  tensor_.dl_tensor.dtype = {kDLFloat4_e2m1fn, /*bits=*/4, /*lanes=*/2};

  EXPECT_THAT(PjRtBufferFromDLPack(client_.get(), &tensor_),
              StatusIs(absl::StatusCode::kUnimplemented, HasSubstr("lanes")));
  EXPECT_EQ(deleter_calls_, 0);
}

TEST_F(DLPackGpuTest, RejectsElementTypeThatXlaDoesNotHave) {
  tensor_.dl_tensor.dtype = {kDLOpaqueHandle, /*bits=*/64, /*lanes=*/1};

  EXPECT_THAT(PjRtBufferFromDLPack(client_.get(), &tensor_),
              StatusIs(absl::StatusCode::kUnimplemented));
  EXPECT_EQ(deleter_calls_, 0);
}

}  // namespace
}  // namespace tpu_raiden::dlpack

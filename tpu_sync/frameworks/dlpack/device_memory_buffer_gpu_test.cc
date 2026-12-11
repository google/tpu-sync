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
#include <optional>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "xla/pjrt/c_api_client/pjrt_c_api_client.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/plugin/plugin_names.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"
#include "tpu_sync/core/raw_transfer_core.h"
#include "tpu_sync/frameworks/dlpack/device_memory_buffer.h"
#include "tpu_sync/rpc/raiden_service.pb.h"
#include "tpu_sync/weight_sync/weight_synchronizer_base.h"

namespace tpu_raiden::dlpack {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAreArray;
using ::testing::HasSubstr;

constexpr size_t kBytes = 256 * 128 * sizeof(float);
// The view sees the memory as bytes: a transfer moves bytes.
xla::Shape BytesShape() {
  return xla::ShapeUtil::MakeShape(xla::U8, {static_cast<int64_t>(kBytes)});
}

// Stands in for device memory that another library allocated: memory of the
// GPU that is known to the code under test only by its address and size.
class DeviceMemoryGpuTest : public ::testing::Test {
 protected:
  void SetUp() override {
    TF_ASSERT_OK_AND_ASSIGN(
        client_, xla::GetCApiClient(kGpuPjrtName, {{"preallocate", false}}));
    TF_ASSERT_OK_AND_ASSIGN(
        memory_space_,
        client_->addressable_devices()[0]->default_memory_space());
    contents_.resize(kBytes);
    std::iota(contents_.begin(), contents_.end(), 1);
    TF_ASSERT_OK_AND_ASSIGN(
        owner_, client_->BufferFromHostBuffer(
                    contents_.data(), xla::U8, {static_cast<int64_t>(kBytes)},
                    /*byte_strides=*/std::nullopt,
                    xla::PjRtClient::HostBufferSemantics::
                        kImmutableUntilTransferCompletes,
                    /*on_done_with_host_buffer=*/nullptr, memory_space_,
                    /*device_layout=*/nullptr));
    ASSERT_OK(owner_->GetReadyFuture().Await());
    TF_ASSERT_OK_AND_ASSIGN(const std::uintptr_t device_ptr,
                         client_->UnsafeBufferPointer(owner_.get()));
    data_ = reinterpret_cast<void*>(device_ptr);
  }

  std::unique_ptr<xla::PjRtClient> client_;
  // Where the test allocates the memory that stands in for foreign memory.
  xla::PjRtMemorySpace* memory_space_ = nullptr;
  std::vector<uint8_t> contents_;
  std::unique_ptr<xla::PjRtBuffer> owner_;
  void* data_ = nullptr;
  int done_calls_ = 0;
};

TEST_F(DeviceMemoryGpuTest, CallsOnDoneWhenBufferIsDestroyed) {
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> view,
      PjRtBufferFromDeviceMemory(memory_space_, data_, BytesShape(),
                                 [this]() { ++done_calls_; }));
  EXPECT_EQ(view->element_type(), xla::U8);
  EXPECT_THAT(view->dimensions(),
              ElementsAreArray({static_cast<int64_t>(kBytes)}));
  EXPECT_EQ(done_calls_, 0);

  view.reset();

  EXPECT_EQ(done_calls_, 1);
}

// The whole path of a weight sync source that only knows an address and a
// size: the bytes become a PJRT buffer, and the synchronizer copies them off
// the GPU and pushes them to a receiver.
TEST_F(DeviceMemoryGpuTest, WeightSyncPushesBytesToHostReceiver) {
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> view,
      PjRtBufferFromDeviceMemory(memory_space_, data_, BytesShape(),
                                 /*on_done=*/nullptr));
  TF_ASSERT_OK_AND_ASSIGN(raiden::RaidenBufferHandle handle,
                       raiden::RaidenBufferHandle::Acquire(view.get()));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<weight_sync::WeightSynchronizerBase> source,
      weight_sync::WeightSynchronizerBase::Create({{handle}},
                                                  /*local_port=*/0));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<weight_sync::WeightSynchronizerBase> receiver,
      weight_sync::WeightSynchronizerBase::Create(
          /*num_layers=*/1, /*num_shards=*/1, kBytes, /*local_port=*/0,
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
  entry->set_size_bytes(kBytes);
  entry->set_count(1);
  entry->set_layer_idx(0);
  ASSERT_OK(receiver->RegisterExpectedChunks(request.uuid(), 1));
  ASSERT_OK(source->PushWeightsResharded(request));
  ASSERT_OK(receiver->WaitForTransferCompletion(request.uuid()));

  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> received,
                       receiver->GetHostBuffer(0, 0));
  ASSERT_GE(received.size(), kBytes);
  EXPECT_THAT(received.first(kBytes), ElementsAreArray(contents_));
}

TEST_F(DeviceMemoryGpuTest, RejectsNullMemorySpace) {
  EXPECT_THAT(
      PjRtBufferFromDeviceMemory(/*memory_space=*/nullptr, data_, BytesShape(),
                                 [this]() { ++done_calls_; }),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("memory_space must not be null")));
  EXPECT_EQ(done_calls_, 0);
}

TEST_F(DeviceMemoryGpuTest, RejectsNullAddress) {
  EXPECT_THAT(
      PjRtBufferFromDeviceMemory(memory_space_, /*data=*/nullptr, BytesShape(),
                                 [this]() { ++done_calls_; }),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("no address")));
  EXPECT_EQ(done_calls_, 0);
}

}  // namespace
}  // namespace tpu_raiden::dlpack

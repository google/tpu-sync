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

#include <memory>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "dlpack/dlpack.h"
#include "xla/pjrt/c_api_client/pjrt_c_api_client.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/plugin/plugin_names.h"
#include "xla/pjrt/plugin/xla_cpu/cpu_client_options.h"
#include "xla/pjrt/plugin/xla_cpu/xla_cpu_pjrt_client.h"
#include "tpu_sync/frameworks/dlpack/dlpack_device.h"

namespace tpu_raiden::dlpack {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

class DLDeviceGpuTest : public ::testing::Test {
 protected:
  void SetUp() override {
    TF_ASSERT_OK_AND_ASSIGN(
        client_, xla::GetCApiClient(kGpuPjrtName, {{"preallocate", false}}));
    device_ = client_->addressable_devices()[0];
  }

  std::unique_ptr<xla::PjRtClient> client_;
  xla::PjRtDevice* device_ = nullptr;
};

TEST_F(DLDeviceGpuTest, CudaIsTheDeviceMemoryOfTheDeviceWithThatHardwareId) {
  TF_ASSERT_OK_AND_ASSIGN(xla::PjRtMemorySpace * expected,
                       device_->memory_space_by_kind(kDeviceMemoryKind));

  EXPECT_THAT(MemorySpaceForDLDevice(
                  client_.get(),
                  DLDevice{kDLCUDA, device_->local_hardware_id().value()}),
              IsOkAndHolds(expected));
}

TEST_F(DLDeviceGpuTest, RejectsUnsupportedDeviceType) {
  EXPECT_THAT(MemorySpaceForDLDevice(client_.get(), DLDevice{kDLCUDAHost, 0}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("is not supported")));
}

TEST_F(DLDeviceGpuTest, RejectsDeviceThatClientDoesNotHave) {
  EXPECT_THAT(MemorySpaceForDLDevice(client_.get(), DLDevice{kDLCUDA, 1000}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("no device 1000")));
}

TEST(DLDeviceTest, RejectsClientOfAnotherPlatform) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> cpu_client,
                       xla::GetXlaPjrtCpuClient(xla::CpuClientOptions()));

  EXPECT_THAT(MemorySpaceForDLDevice(cpu_client.get(), DLDevice{kDLCUDA, 0}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("PJRT client is for")));
}

TEST(DLDeviceTest, RejectsNullClient) {
  EXPECT_THAT(MemorySpaceForDLDevice(nullptr, DLDevice{kDLCUDA, 0}),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace tpu_raiden::dlpack

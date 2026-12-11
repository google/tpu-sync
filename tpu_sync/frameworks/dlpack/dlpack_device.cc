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

#include "tpu_sync/frameworks/dlpack/dlpack_device.h"

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "dlpack/dlpack.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_common.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "tsl/platform/fingerprint.h"
#include "tpu_sync/core/xla_compat.h"

namespace tpu_raiden::dlpack {
namespace {

// The platform id of `client`. Raiden does not call `PjRtClient` virtuals here
// (xla_compat.h): this is how `PjRtCApiClient` computes `platform_id()`, from
// the platform name that the plugin reports.
xla::PjRtPlatformId PlatformId(xla::PjRtClient* client) {
  return tsl::Fingerprint64(raiden::PjRtClientPlatformName(client));
}

}  // namespace

absl::StatusOr<xla::PjRtMemorySpace*> MemorySpaceForDLDevice(
    xla::PjRtClient* client, DLDevice device) {
  if (client == nullptr) {
    return absl::InvalidArgumentError("client must not be null");
  }
  if (device.device_type != kDLCUDA) {
    return absl::InvalidArgumentError(absl::StrCat(
        "DLPack device type ", static_cast<int>(device.device_type),
        " is not supported; only kDLCUDA is"));
  }
  if (PlatformId(client) != xla::CudaId()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "The tensor is on a CUDA device, but the PJRT client is for \"",
        raiden::PjRtClientPlatformName(client), "\""));
  }
  for (xla::PjRtDevice* pjrt_device : client->addressable_devices()) {
    if (pjrt_device->local_hardware_id().value() != device.device_id) {
      continue;
    }
    for (xla::PjRtMemorySpace* memory_space : pjrt_device->memory_spaces()) {
      if (memory_space->kind() == kDeviceMemoryKind) {
        return memory_space;
      }
    }
    return absl::InvalidArgumentError(
        absl::StrCat("Device ", device.device_id,
                     " of the PJRT client has no memory space of kind \"",
                     kDeviceMemoryKind, "\""));
  }
  return absl::InvalidArgumentError(
      absl::StrCat("The PJRT client has no device ", device.device_id));
}

}  // namespace tpu_raiden::dlpack

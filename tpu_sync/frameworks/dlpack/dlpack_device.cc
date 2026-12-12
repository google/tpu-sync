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

namespace tpu_raiden::dlpack {

absl::StatusOr<xla::PjRtMemorySpace*> MemorySpaceForDLDevice(
    xla::PjRtClient* client, DLDevice device) {
  if (client == nullptr) {
    return absl::InvalidArgumentError("client must not be null");
  }
  // One case per row of the mapping in the header: the PJRT platform that the
  // device type belongs to, and the kind of its memory space.
  xla::PjRtPlatformId platform_id;
  absl::string_view memory_kind;
  switch (device.device_type) {
    case kDLCUDA:
      platform_id = xla::CudaId();
      memory_kind = kDeviceMemoryKind;
      break;
    default:
      return absl::InvalidArgumentError(absl::StrCat(
          "DLPack device type ", static_cast<int>(device.device_type),
          " is not supported; only kDLCUDA is"));
  }
  // PJRT reports -1 for a device whose local hardware id is undefined, so a
  // negative id must not match any device.
  if (device.device_id < 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("DLPack device id ", device.device_id, " is not valid"));
  }
  if (client->platform_id() != platform_id) {
    return absl::InvalidArgumentError(absl::StrCat(
        "The tensor is on DLPack device type ",
        static_cast<int>(device.device_type), ", but the PJRT client is for \"",
        client->platform_name(), "\""));
  }
  for (xla::PjRtDevice* pjrt_device : client->addressable_devices()) {
    if (pjrt_device->local_hardware_id().value() != device.device_id) {
      continue;
    }
    for (xla::PjRtMemorySpace* memory_space : pjrt_device->memory_spaces()) {
      if (memory_space->kind() == memory_kind) {
        return memory_space;
      }
    }
    return absl::InvalidArgumentError(
        absl::StrCat("Device ", device.device_id,
                     " of the PJRT client has no memory space of kind \"",
                     memory_kind, "\""));
  }
  return absl::InvalidArgumentError(
      absl::StrCat("The PJRT client has no device ", device.device_id));
}

}  // namespace tpu_raiden::dlpack

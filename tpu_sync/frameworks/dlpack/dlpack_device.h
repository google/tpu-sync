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

#ifndef THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_FRAMEWORKS_DLPACK_DLPACK_DEVICE_H_
#define THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_FRAMEWORKS_DLPACK_DLPACK_DEVICE_H_

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "dlpack/dlpack.h"
#include "xla/pjrt/pjrt_client.h"

namespace tpu_raiden::dlpack {

// The kind of the memory space of a GPU's own memory, as the GPU PJRT plugin
// reports it (`PjRtMemorySpace::kind()`; the XLA GPU client defines it as
// "device"). PJRT has no plugin-independent constant for it.
inline constexpr absl::string_view kDeviceMemoryKind = "device";

// Returns the memory space of `client` that the memory of a DLPack tensor on
// `device` is in. This is Raiden's mapping from DLPack to PJRT; the DLPack
// entry (PjRtBufferFromDLPack) uses it, and so should any other Raiden code
// that needs it.
//
// It rests on the definitions on each side:
// - DLPack (dlpack.h): the device type says what memory it is, and `device_id`
//   is the device number of the runtime that allocated it.
// - PJRT: that number is the `local_hardware_id()` of an addressable device,
//   which PJRT documents as the id to use with code outside PJRT, such as the
//   CUDA device number.
//
// The mapping:
//
//   DLPack device type | PJRT platform | Memory space
//   -------------------+---------------+--------------------------------------
//   kDLCUDA            | CUDA          | kDeviceMemoryKind of the device whose
//                      |               | local hardware id is `device_id`
//
// Other device types are not supported yet. jaxlib does the same mapping for
// kDLCUDA, but looks the device up by local device id and takes its default
// memory space; on CUDA, both give the same device and memory space.
//
// `client` must be a client that this library created (the Python module's
// PjrtClient, for example), not one handed over by a framework that is built
// against another XLA: the lookup goes through the PJRT C++ interface of
// `client` and its devices, which is only safe within one build. This cannot be
// checked here.
//
// Returns InvalidArgument if the device type is not supported, `device_id` is
// negative, `client` is not on its platform, `client` has no device with that
// local hardware id, or the device has no memory space of that kind.
absl::StatusOr<xla::PjRtMemorySpace*> MemorySpaceForDLDevice(
    xla::PjRtClient* client, DLDevice device);

}  // namespace tpu_raiden::dlpack

#endif  // THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_FRAMEWORKS_DLPACK_DLPACK_DEVICE_H_

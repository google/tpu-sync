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

#ifndef THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_FRAMEWORKS_DLPACK_DLPACK_BUFFER_H_
#define THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_FRAMEWORKS_DLPACK_DLPACK_BUFFER_H_

#include <memory>

#include "absl/status/statusor.h"
#include "dlpack/dlpack.h"
#include "xla/pjrt/pjrt_client.h"

namespace tpu_raiden::dlpack {

// Returns a PJRT buffer that is a view of the device memory of `tensor`. No
// data is copied, so the buffer and the framework that exported `tensor` share
// the memory. This is how a tensor of another framework (anything that exports
// DLPack, such as a PyTorch CUDA tensor) becomes a buffer that Raiden can use.
//
// This is PjRtBufferFromDeviceMemory() (device_memory_buffer.h) with what the
// DLPack description adds: the tensor is checked against `client`, its device
// gives the memory space (MemorySpaceForDLDevice in dlpack_device.h), the buffer
// has the tensor's shape and element type, and the buffer keeps the tensor
// alive.
//
// The view is read-only for PJRT. The caller has to make sure that the work
// that defines the contents of `tensor` has finished before a transfer reads
// the buffer, because the view is not ordered against the exporter's streams.
//
// On success the returned buffer owns `tensor` and calls its deleter when the
// buffer is destroyed. On error the caller still owns `tensor`.
//
// Returns InvalidArgument if `tensor` is not on a device of `client`, is not
// compact row-major, or has an element type narrower than a byte, and
// Unimplemented if XLA has no element type for the tensor's.
absl::StatusOr<std::unique_ptr<xla::PjRtBuffer>> PjRtBufferFromDLPack(
    xla::PjRtClient* client, DLManagedTensor* tensor);

}  // namespace tpu_raiden::dlpack

#endif  // THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_FRAMEWORKS_DLPACK_DLPACK_BUFFER_H_

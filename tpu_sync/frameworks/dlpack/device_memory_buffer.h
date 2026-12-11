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

#ifndef THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_FRAMEWORKS_DLPACK_DEVICE_MEMORY_BUFFER_H_
#define THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_FRAMEWORKS_DLPACK_DEVICE_MEMORY_BUFFER_H_

#include <memory>

#include "absl/functional/any_invocable.h"
#include "absl/status/statusor.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/shape.h"

namespace tpu_raiden::dlpack {

// Returns a PJRT buffer of `shape` that is a view of the memory at `data` in
// `memory_space`. No data is copied.
//
// This is the lowest level at which memory that the PJRT client did not
// allocate becomes a buffer that Raiden can use. The caller vouches for what
// PJRT cannot check: that `data` is memory of `memory_space`, that it holds at
// least the on-device size of `shape`, that it is the compact row-major storage
// of the array (not a strided or transposed view of other storage), and that
// the work defining its contents has finished before a transfer reads the
// buffer. The view is read-only for PJRT.
//
// `on_done`, if not null, is called once when the returned buffer is destroyed
// and no longer refers to the memory; the memory must stay valid until then.
// It is not called if this function returns an error.
//
// Returns InvalidArgument if `memory_space` or `data` is null, or `shape` is
// not a valid static array shape.
absl::StatusOr<std::unique_ptr<xla::PjRtBuffer>> PjRtBufferFromDeviceMemory(
    xla::PjRtMemorySpace* memory_space, void* data, const xla::Shape& shape,
    absl::AnyInvocable<void() &&> on_done);

}  // namespace tpu_raiden::dlpack

#endif  // THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_FRAMEWORKS_DLPACK_DEVICE_MEMORY_BUFFER_H_

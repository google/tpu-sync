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

// Returns a PJRT buffer that views the device memory of `tensor`, without
// copying. The buffer has the tensor's shape and element type.
//
// On success the buffer holds `tensor` as a reference to the exporter's memory
// and releases it through its deleter when the buffer is destroyed. On error
// the caller still holds `tensor`.
//
// The caller must make sure that the writes to `tensor` have finished before a
// transfer reads the buffer. PJRT does not see the exporter's streams.
//
// Returns InvalidArgument if `tensor` is not on a device of `client`, has an
// invalid shape or no elements, is not compact row-major, or has an element
// type narrower than a byte. Returns Unimplemented if XLA has no element type
// for the tensor's.
absl::StatusOr<std::unique_ptr<xla::PjRtBuffer>> PjRtBufferFromDLPack(
    xla::PjRtClient* client, DLManagedTensor* tensor);

}  // namespace tpu_raiden::dlpack

#endif  // THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_FRAMEWORKS_DLPACK_DLPACK_BUFFER_H_

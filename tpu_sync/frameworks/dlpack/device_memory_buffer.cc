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

#include "tpu_sync/frameworks/dlpack/device_memory_buffer.h"

#include <functional>
#include <memory>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/shape.h"

namespace tpu_raiden::dlpack {

absl::StatusOr<std::unique_ptr<xla::PjRtBuffer>> PjRtBufferFromDeviceMemory(
    xla::PjRtMemorySpace* memory_space, void* data, const xla::Shape& shape,
    std::function<void()> on_done) {
  if (memory_space == nullptr) {
    return absl::InvalidArgumentError("memory_space must not be null");
  }
  if (data == nullptr) {
    return absl::InvalidArgumentError("The device memory has no address");
  }

  // PJRT runs the callback when it is done with the memory, also if creating
  // the view fails part way. `armed` keeps `on_done` from running in that case.
  auto armed = std::make_shared<bool>(false);
  std::function<void()> on_delete = [armed, on_done = std::move(on_done)]() {
    if (*armed && on_done != nullptr) {
      on_done();
    }
  };
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<xla::PjRtBuffer> buffer,
                        memory_space->client()->CreateViewOfDeviceBuffer(
                            data, shape, memory_space, std::move(on_delete)));
  *armed = true;
  return buffer;
}

}  // namespace tpu_raiden::dlpack

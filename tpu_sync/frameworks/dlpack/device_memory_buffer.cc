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

#include "absl/functional/any_invocable.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/shape.h"
#include "xla/shape_util.h"

namespace tpu_raiden::dlpack {

absl::StatusOr<std::unique_ptr<xla::PjRtBuffer>> PjRtBufferFromDeviceMemory(
    xla::PjRtMemorySpace* memory_space, void* data, const xla::Shape& shape,
    absl::AnyInvocable<void() &&> on_done) {
  if (memory_space == nullptr) {
    return absl::InvalidArgumentError("memory_space must not be null");
  }
  if (data == nullptr) {
    return absl::InvalidArgumentError("The device memory has no address");
  }

  // A view needs a static array shape; PJRT does not check it.
  if (!shape.IsArray() || shape.is_dynamic()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "A view needs a static array shape, got ", shape.ToString()));
  }
  ABSL_RETURN_IF_ERROR(xla::ShapeUtil::ValidateShapeWithOptionalLayout(shape));

  // `on_done` goes into `slot` only once the view exists. Whether PJRT runs or
  // frees the callback when creating the view fails depends on where it fails,
  // so the callback holds nothing of the caller's until then: on failure,
  // `on_done` neither runs nor stays alive. A plain assignment suffices: the
  // callback runs only once the returned buffer is destroyed, after this
  // function has returned it.
  std::shared_ptr<absl::AnyInvocable<void() &&>> slot;
  std::function<void()> on_delete;
  if (on_done != nullptr) {
    slot = std::make_shared<absl::AnyInvocable<void() &&>>();
    on_delete = [slot]() {
      if (*slot != nullptr) {
        std::move (*slot)();
      }
    };
  }
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<xla::PjRtBuffer> buffer,
                        memory_space->client()->CreateViewOfDeviceBuffer(
                            data, shape, memory_space, std::move(on_delete)));
  if (slot != nullptr) {
    *slot = std::move(on_done);
  }
  return buffer;
}

}  // namespace tpu_raiden::dlpack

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

#include "tpu_sync/frameworks/dlpack/dlpack_buffer.h"

#include <cstdint>
#include <memory>
#include <vector>

#include "absl/base/attributes.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "dlpack/dlpack.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/primitive_util.h"
#include "xla/python/dlpack_types.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"
#include "tpu_sync/frameworks/dlpack/device_memory_buffer.h"
#include "tpu_sync/frameworks/dlpack/dlpack_device.h"

namespace tpu_raiden::dlpack {
namespace {

// Returns the XLA element type of a DLPack element type.
//
// Element types narrower than a byte (4-bit floats) are rejected. An exporter
// can pack or pad them, and DLManagedTensor cannot say which, so a view could
// read the wrong elements. Types with lanes get Unimplemented from
// DLDataTypeToPrimitiveType().
absl::StatusOr<xla::PrimitiveType> ElementType(const DLDataType& type) {
  ABSL_ASSIGN_OR_RETURN(const xla::PrimitiveType element_type,
                        xla::DLDataTypeToPrimitiveType(type));
  if (element_type != xla::PRED &&
      xla::primitive_util::BitWidth(element_type) < 8) {
    return absl::InvalidArgumentError(absl::StrCat(
        "DLPack element types narrower than a byte are not supported, got ",
        xla::primitive_util::LowercasePrimitiveTypeName(element_type)));
  }
  return element_type;
}

// Returns true if `tensor` is contiguous in row-major order. DLPack strides are
// in elements, and null strides mean this layout. A dimension of size 1 can
// have any stride. The dimensions of `tensor` must be positive, and their
// product must fit in an int64_t, so the partial products below do too.
bool IsCompactRowMajor(const DLTensor& tensor) {
  if (tensor.strides == nullptr) {
    return true;
  }
  int64_t expected = 1;
  for (int i = tensor.ndim - 1; i >= 0; --i) {
    if (tensor.shape[i] != 1 && tensor.strides[i] != expected) {
      return false;
    }
    expected *= tensor.shape[i];
  }
  return true;
}

// The deleter is in the exporter's library, so CFI cannot check the call.
ABSL_ATTRIBUTE_NO_SANITIZE_CFI void CallDeleter(DLManagedTensor* tensor) {
  if (tensor->deleter != nullptr) {
    tensor->deleter(tensor);
  }
}

}  // namespace

absl::StatusOr<std::unique_ptr<xla::PjRtBuffer>> PjRtBufferFromDLPack(
    xla::PjRtClient* client, DLManagedTensor* tensor) {
  if (client == nullptr || tensor == nullptr) {
    return absl::InvalidArgumentError("client and tensor must not be null");
  }
  const DLTensor& dl_tensor = tensor->dl_tensor;
  ABSL_ASSIGN_OR_RETURN(xla::PjRtMemorySpace* const memory_space,
                        MemorySpaceForDLDevice(client, dl_tensor.device));
  if (dl_tensor.ndim < 0 ||
      (dl_tensor.ndim > 0 && dl_tensor.shape == nullptr)) {
    return absl::InvalidArgumentError("The tensor has no valid shape");
  }
  ABSL_ASSIGN_OR_RETURN(const xla::PrimitiveType element_type,
                        ElementType(dl_tensor.dtype));
  const std::vector<int64_t> dims(dl_tensor.shape,
                                  dl_tensor.shape + dl_tensor.ndim);
  // Rejects a negative dimension and dimensions whose product overflows.
  ABSL_ASSIGN_OR_RETURN(const xla::Shape shape,
                        xla::ShapeUtil::MakeValidatedShape(element_type, dims));
  // XLA reads the smallest int64_t as a dynamic dimension and accepts it.
  if (shape.is_dynamic()) {
    return absl::InvalidArgumentError("The tensor has a dynamic dimension");
  }
  // There is nothing to sync, and DLPack lets such a tensor have no data.
  if (xla::ShapeUtil::IsZeroElementArray(shape)) {
    return absl::InvalidArgumentError("The tensor has no elements");
  }
  if (dl_tensor.data == nullptr) {
    return absl::InvalidArgumentError("The tensor has no data");
  }
  if (!IsCompactRowMajor(dl_tensor)) {
    return absl::InvalidArgumentError(
        "The tensor is not compact row-major; export a contiguous tensor");
  }
  void* device_ptr = static_cast<char*>(dl_tensor.data) + dl_tensor.byte_offset;
  return PjRtBufferFromDeviceMemory(memory_space, device_ptr, shape,
                                    [tensor]() { CallDeleter(tensor); });
}

}  // namespace tpu_raiden::dlpack

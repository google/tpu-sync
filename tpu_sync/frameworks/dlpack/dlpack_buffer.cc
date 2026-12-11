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
#include <functional>
#include <memory>
#include <vector>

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

// The XLA element type of a DLPack element type.
//
// Types narrower than a byte (4-bit floats) are not supported. They come in
// two forms, and neither can be viewed as is:
// - With several elements per DLPack element (`lanes` > 1). PyTorch exports
//   its packed 4-bit float this way, as 4 bits and 2 lanes: one byte holds two
//   values. XLA has no element type for lanes, and stores such a tensor as an
//   array of twice the minor dimension that it accounts at one byte per
//   element, so the shape and the size of a view would have to be adjusted.
//   DLDataTypeToPrimitiveType() returns Unimplemented for these.
// - With one element per DLPack element. These are packed by default, but an
//   exporter may pad each element to a byte. It can only say so with
//   DLPACK_FLAG_BITMASK_IS_SUBBYTE_TYPE_PADDED, a flag of
//   DLManagedTensorVersioned that the DLManagedTensor taken here does not
//   have, and a view over the other form would read the wrong elements
//   without any error. These are rejected here.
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

// Strides are in elements. A null `strides` means compact row-major.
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

}  // namespace

absl::StatusOr<std::unique_ptr<xla::PjRtBuffer>> PjRtBufferFromDLPack(
    xla::PjRtClient* client, DLManagedTensor* tensor) {
  if (client == nullptr || tensor == nullptr) {
    return absl::InvalidArgumentError("client and tensor must not be null");
  }
  const DLTensor& dl_tensor = tensor->dl_tensor;
  ABSL_ASSIGN_OR_RETURN(xla::PjRtMemorySpace* const memory_space,
                        MemorySpaceForDLDevice(client, dl_tensor.device));
  if (dl_tensor.data == nullptr) {
    return absl::InvalidArgumentError("The tensor has no data");
  }
  if (!IsCompactRowMajor(dl_tensor)) {
    return absl::InvalidArgumentError(
        "The tensor is not compact row-major; export a contiguous tensor");
  }
  ABSL_ASSIGN_OR_RETURN(const xla::PrimitiveType element_type,
                        ElementType(dl_tensor.dtype));
  const std::vector<int64_t> dims(dl_tensor.shape,
                                  dl_tensor.shape + dl_tensor.ndim);
  const xla::Shape shape = xla::ShapeUtil::MakeShape(element_type, dims);
  void* device_ptr = static_cast<char*>(dl_tensor.data) + dl_tensor.byte_offset;
  return PjRtBufferFromDeviceMemory(memory_space, device_ptr, shape,
                                    [tensor]() {
                                      if (tensor->deleter != nullptr) {
                                        tensor->deleter(tensor);
                                      }
                                    });
}

}  // namespace tpu_raiden::dlpack

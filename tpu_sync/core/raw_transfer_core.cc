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

#include "tpu_sync/core/raw_transfer_core.h"

#include <cstddef>
#include <cstdint>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "tpu_sync/core/tpu_utils.h"

#if RAIDEN_JAX >= 1100
#include "absl/base/attributes.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/notification.h"
#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/c/pjrt_c_api_device_event.h"
#include "xla/pjrt/c/pjrt_c_api_raw_buffer_extension.h"
#endif  // RAIDEN_JAX >= 1100

namespace raiden {
#if RAIDEN_JAX >= 1100
namespace {

absl::Status MakePjrtStatus(PJRT_Error_Code code, absl::string_view message) {
  const absl::StatusCode status_code =
      (code > PJRT_Error_Code_OK && code <= PJRT_Error_Code_UNAUTHENTICATED)
          ? static_cast<absl::StatusCode>(code)
          : absl::StatusCode::kInternal;
  return absl::Status(status_code, message);
}

// Converts `err` to an `absl::Status` and destroys it. PJRT vtables come from a
// dynamically loaded plugin, so CFI cannot check them.
ABSL_ATTRIBUTE_NO_SANITIZE_CFI absl::Status PjrtErrorToStatus(
    PJRT_Error* err, absl::string_view op) {
  PJRT_Error_Code code = PJRT_Error_Code_INTERNAL;
  if (err->vtable != nullptr) {
    code = err->vtable->get_code(err);
    err->vtable->destroy(err);
  }
  return MakePjrtStatus(code,
                        absl::StrCat("PJRT ", op, " failed (code=", code, ")"));
}

}  // namespace

ABSL_ATTRIBUTE_NO_SANITIZE_CFI void ExternalDmaAccess::Release() {
  if (access_.vtable != nullptr) {
    access_.vtable->destroy(&access_);
    access_ = {};
  }
}

ABSL_ATTRIBUTE_NO_SANITIZE_CFI absl::StatusOr<ExternalDmaAccess>
RaidenBufferHandle::AcquireExternalDmaAccess() const {
  // Both `CommonPjRtBuffer` and `PjRtCApiBuffer` expose a `PJRT_RawBuffer` C
  // vtable. Check `struct_size` so older plugins return Unimplemented; this
  // assumes the plugin does not carry the legacy v0.117 `get_external_dma_info`
  // slot replaced in place (neither `pjrt_api_version` nor the extension
  // version was bumped).
  PJRT_RawBuffer* raw_buffer =
      is_common_buffer ? common_raw_buffer.get() : c_raw_buffer;
  if (raw_buffer == nullptr || raw_buffer->vtable == nullptr ||
      raw_buffer->vtable->struct_size <
          PJRT_STRUCT_SIZE(PJRT_RawBuffer_FunctionTable,
                           acquire_external_dma_access) ||
      raw_buffer->vtable->acquire_external_dma_access == nullptr) {
    return absl::UnimplementedError(
        "PJRT plugin does not support acquire_external_dma_access");
  }

  PJRT_ExternalDmaAccess c_access = {nullptr, nullptr};
  if (PJRT_Error* err = raw_buffer->vtable->acquire_external_dma_access(
          raw_buffer, &c_access);
      err != nullptr) {
    return PjrtErrorToStatus(err, "acquire_external_dma_access");
  }
  if (c_access.vtable == nullptr) {
    return absl::InternalError(
        "PJRT acquire_external_dma_access returned null vtable");
  }
  ExternalDmaAccess access(c_access);

  // Wait until the allocation-ready event resolves so the HBM address is final.
  PJRT_DeviceEvent event = access.access_.vtable->get_event(&access.access_);
  if (event.vtable == nullptr || event.device_event == nullptr) {
    return absl::InternalError(
        "PJRT external DMA get_event returned invalid event");
  }
  absl::Notification ready;
  event.vtable->and_then(
      event.device_event,
      +[](void* arg) { static_cast<absl::Notification*>(arg)->Notify(); },
      &ready);
  ready.WaitForNotification();

  PJRT_Error_Code err_code = PJRT_Error_Code_OK;
  const char* err_msg = nullptr;
  size_t err_msg_size = 0;
  if (event.vtable->get_error_if_present(event.device_event, &err_code,
                                         &err_msg, &err_msg_size) != 0) {
    const absl::string_view detail =
        err_msg != nullptr ? absl::string_view(err_msg, err_msg_size)
                           : absl::string_view();
    return MakePjrtStatus(err_code,
                          absl::StrCat("PJRT external DMA event failed (code=",
                                       err_code, "): ", detail));
  }

  int fd = -1;
  uint64_t offset = 0;
  uint64_t size = 0;
  if (PJRT_Error* err =
          access.access_.vtable->get_info(&access.access_, &fd, &offset, &size);
      err != nullptr) {
    return PjrtErrorToStatus(err, "external DMA get_info");
  }
  if (fd < 0 || size == 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("PJRT external DMA returned invalid info: fd=", fd,
                     " offset=", offset, " size=", size));
  }

  access.fd_ = fd;
  access.offset_ = offset;
  access.size_ = size;
  return access;
}
#else
absl::StatusOr<ExternalDmaAccess>
RaidenBufferHandle::AcquireExternalDmaAccess() const {
  return absl::UnimplementedError("PJRT external DMA requires JAX >= 0.11.0");
}
#endif  // RAIDEN_JAX >= 1100

std::vector<int> DetectNumaNodes(
    const std::vector<std::vector<RaidenBufferHandle>>& layer_buffers) {
  std::vector<int> unique_numa_nodes;
  for (const auto& layer : layer_buffers) {
    for (const auto& buf : layer) {
      if (buf.device) {
        int node = tpu_raiden::GetPjRtDeviceNumaNode(buf.device);
        if (node >= 0) {
          bool found = false;
          for (int n : unique_numa_nodes) {
            if (n == node) {
              found = true;
              break;
            }
          }
          if (!found) unique_numa_nodes.push_back(node);
        }
      }
    }
  }
  return unique_numa_nodes;
}

std::vector<tpu_raiden::transport::ShardInfo> DetectShards(
    const std::vector<std::vector<RaidenBufferHandle>>& layer_buffers) {
  std::vector<tpu_raiden::transport::ShardInfo> shards;
  if (layer_buffers.empty()) {
    return shards;
  }
  // Every layer places shard `i` on the same device, so layer 0 is
  // representative.
  shards.reserve(layer_buffers[0].size());
  for (size_t sh = 0; sh < layer_buffers[0].size(); ++sh) {
    const RaidenBufferHandle& buf = layer_buffers[0][sh];
    int node = -1;
    if (buf.device) {
      node = tpu_raiden::GetPjRtDeviceNumaNode(buf.device);
    }
    shards.push_back({.local_index = static_cast<int>(sh),
                      .numa_node = node >= 0 ? node : -1});
  }
  return shards;
}

}  // namespace raiden

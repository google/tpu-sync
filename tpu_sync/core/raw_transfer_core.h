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

#ifndef THIRD_PARTY_TPU_RAIDEN_RAIDEN_LIB_RAW_TRANSFER_RAW_TRANSFER_CORE_H_
#define THIRD_PARTY_TPU_RAIDEN_RAIDEN_LIB_RAW_TRANSFER_RAW_TRANSFER_CORE_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"  // IWYU pragma: keep
#include "absl/types/span.h"
#include "xla/future.h"
#include "xla/layout.h"
#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/c/pjrt_c_api_raw_buffer_extension.h"
#include "xla/pjrt/c/pjrt_c_api_raw_buffer_external.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/primitive_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/concurrency/ref_count.h"
#include "tpu_sync/common/trace.h"
#include "tpu_sync/core/xla_compat.h"
#include "tpu_sync/transport/block_transport_delegate.h"

namespace raiden {

struct RawBufferHolder {
  const PJRT_Api* c_api;
  const PJRT_RawBuffer_Extension* extension;
  PJRT_RawBuffer* buffer;

  RawBufferHolder(const PJRT_Api* api, const PJRT_RawBuffer_Extension* ext,
                  PJRT_RawBuffer* buf)
      : c_api(api), extension(ext), buffer(buf) {}

  ~RawBufferHolder() {
    if (buffer) {
      pjrt::PjRtCApiRawBuffer_Destroy(c_api, extension, buffer);
    }
  }
};

// Self-contained PJRT_Error -> absl::Status (consumes/destroys the error).
inline absl::Status PjrtErrorToStatusLocal(const PJRT_Api* c_api,
                                           PJRT_Error* error) {
  if (error == nullptr) return absl::OkStatus();
  PJRT_Error_Message_Args ma;
  ma.struct_size = PJRT_Error_Message_Args_STRUCT_SIZE;
  ma.extension_start = nullptr;
  ma.error = error;
  ma.message = nullptr;
  ma.message_size = 0;
  c_api->PJRT_Error_Message(&ma);
  std::string msg(ma.message, ma.message_size);
  PJRT_Error_Destroy_Args da;
  da.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
  da.extension_start = nullptr;
  da.error = error;
  c_api->PJRT_Error_Destroy(&da);
  return absl::InternalError(msg);
}

inline int64_t GetMajorSliceByteSize(const xla::Shape& shape) {
  if (shape.dimensions_size() == 0) return 0;

  int64_t itemsize =
      xla::ShapeUtil::ByteSizeOfPrimitiveType(shape.element_type());
  int64_t stride = 1;
  for (int i = 1; i < shape.dimensions_size(); ++i) {
    stride *= shape.dimensions(i);
  }

  const xla::Layout* xla_layout = nullptr;
  if (shape.has_layout()) {
    xla_layout = &shape.layout();
  }

  if (xla_layout && !xla_layout->tiles().empty() &&
      shape.dimensions_size() >= 3) {
    const xla::Tile& tile = xla_layout->tiles()[0];
    auto tile_dims = tile.dimensions();
    if (tile_dims.size() != 2) {
      throw std::runtime_error("Only 2D tiling supported for now");
    }
    int64_t tH = tile_dims[0];
    int64_t tW = tile_dims[1];
    int64_t rank = shape.dimensions_size();

    // Find the two most minor logical dimensions physically.
    int64_t logical_minor_0 = xla_layout->minor_to_major(0);
    int64_t logical_minor_1 = xla_layout->minor_to_major(1);

    int64_t num_tiles_0 = (shape.dimensions(logical_minor_0) + tW - 1) / tW;
    int64_t num_tiles_1 = (shape.dimensions(logical_minor_1) + tH - 1) / tH;
    int64_t tiled_2d_block_size =
        num_tiles_0 * num_tiles_1 * tH * tW * itemsize;

    int64_t multiplier = 1;
    for (int i = 1; i < rank; ++i) {
      if (i != logical_minor_0 && i != logical_minor_1) {
        multiplier *= shape.dimensions(i);
      }
    }

    int64_t size_per_major_dim = tiled_2d_block_size * multiplier;

    return size_per_major_dim;
  }

  return stride * itemsize;
}

// Bytes of one major-dimension slice of `shape` as laid out on the device,
// given the buffer's on-device size.
//
// For whole-byte element types this is the shape-only size above. XLA packs
// the 4-bit types (F4E2M1FN, S4, U4) two per byte, but
// ShapeUtil::ByteSizeOfPrimitiveType cannot report less than one byte per
// element, so for them the shape-only size is twice the physical one and the
// chunk offsets it would produce land on the wrong slices. Their slice is the
// on-device size over the major dimension, which the callers have established
// as the outermost physical dimension.
inline int64_t GetMajorSliceByteSize(const xla::Shape& shape,
                                     int64_t physical_size) {
  if (shape.dimensions_size() == 0 || physical_size <= 0) {
    return GetMajorSliceByteSize(shape);
  }
  const xla::PrimitiveType type = shape.element_type();
  const bool sub_byte =
      type != xla::PRED && xla::primitive_util::BitWidth(type) < 8;
  if (!sub_byte) {
    return GetMajorSliceByteSize(shape);
  }
  const int64_t major = shape.dimensions(0);
  if (major <= 0 || physical_size % major != 0) {
    throw std::invalid_argument(absl::StrCat(
        "sub-byte buffer of ", physical_size,
        " bytes is not a whole number of ", major, " major-dimension slices"));
  }
  return physical_size / major;
}

// Move-only RAII guard for a PJRT external DMA pin on a `RaidenBufferHandle`,
// holding its `dma-buf` fd, byte offset, and size (released on destruction).
class ExternalDmaAccess {
 public:
  ExternalDmaAccess() = default;
  ExternalDmaAccess(const ExternalDmaAccess&) = delete;
  ExternalDmaAccess& operator=(const ExternalDmaAccess&) = delete;
  int fd() const { return fd_; }
  uint64_t offset() const { return offset_; }
  uint64_t size() const { return size_; }
#if RAIDEN_JAX >= 1100
  ExternalDmaAccess(ExternalDmaAccess&& other) noexcept
      : access_(std::exchange(other.access_, {})),
        fd_(std::exchange(other.fd_, -1)),
        offset_(std::exchange(other.offset_, 0)),
        size_(std::exchange(other.size_, 0)) {}
  ExternalDmaAccess& operator=(ExternalDmaAccess&& other) noexcept {
    if (this != &other) {
      Release();
      access_ = std::exchange(other.access_, {});
      fd_ = std::exchange(other.fd_, -1);
      offset_ = std::exchange(other.offset_, 0);
      size_ = std::exchange(other.size_, 0);
    }
    return *this;
  }
  ~ExternalDmaAccess() { Release(); }

 private:
  friend struct RaidenBufferHandle;
  explicit ExternalDmaAccess(PJRT_ExternalDmaAccess access) : access_(access) {}
  void Release();

  PJRT_ExternalDmaAccess access_{};
#else
  ExternalDmaAccess(ExternalDmaAccess&&) = default;
  ExternalDmaAccess& operator=(ExternalDmaAccess&&) = default;
  ~ExternalDmaAccess() = default;

 private:
#endif  // RAIDEN_JAX >= 1100
  int fd_ = -1;
  uint64_t offset_ = 0;
  uint64_t size_ = 0;
};

struct RaidenBufferHandle {
  xla::PjRtBuffer* buffer =
      nullptr;  // ABSL_DEPRECATED("Use shape/device or raw handles instead")
  xla::PjRtDevice* device = nullptr;

  xla::Shape shape;
  bool is_common_buffer = false;

  // For CommonPjRtBuffer:
  RawBufferRef common_raw_buffer;
  ScopedHold common_hold;

  // For PjRtCApiBuffer:
  PJRT_RawBuffer* c_raw_buffer = nullptr;
  std::shared_ptr<RawBufferHolder> c_hold;

  static absl::StatusOr<RaidenBufferHandle> Acquire(
      xla::PjRtBuffer* buf, const PJRT_Api* c_api = nullptr,
      const PJRT_RawBuffer_Extension* extension = nullptr,
      bool unsafe_skip_buffer_lock = false) {
    RaidenBufferHandle result;
    result.buffer = buf;
    if (buf) {
      result.shape = buf->on_device_shape();
      result.device = buf->device();
    }

    switch (ClassifyBuffer(buf)) {
      case BufferKind::kCommon: {
        auto acquisition = AcquireCommonRawBuffer(buf, unsafe_skip_buffer_lock);
        if (!acquisition.ok()) {
          return acquisition.status();
        }
        result.is_common_buffer = true;
        result.common_raw_buffer = std::move(acquisition->raw_buffer);
        result.common_hold = std::move(acquisition->hold);
        return result;
      }
      case BufferKind::kCApi: {
        result.is_common_buffer = false;
        if (!extension) {
          extension = GetRawBufferExtension(buf, &c_api);
          if (!extension) {
            return absl::InternalError("RawBuffer extension missing");
          }
        }
        auto raw_buffer = CreateCApiRawAlias(buf, c_api, extension);
        if (!raw_buffer.ok()) {
          return raw_buffer.status();
        }
        result.c_raw_buffer = raw_buffer.value();
        result.c_hold = std::make_shared<RawBufferHolder>(c_api, extension,
                                                          result.c_raw_buffer);
        return result;
      }
      case BufferKind::kUnsupported:
        return absl::InvalidArgumentError("Unsupported PjRtBuffer type");
    }
    return absl::InvalidArgumentError("Unsupported PjRtBuffer type");
  }

  static absl::StatusOr<RaidenBufferHandle> AcquireFromRaw(
      RawBuffer* raw_buf, const xla::Shape& shape,
      bool unsafe_skip_buffer_lock = false) {
    RaidenBufferHandle result;
    result.shape = shape;
    if (raw_buf && raw_buf->memory_space() &&
        !raw_buf->memory_space()->devices().empty()) {
      result.device = raw_buf->memory_space()->devices()[0];
    }

    result.is_common_buffer = true;
    result.common_raw_buffer = tsl::FormRef(raw_buf);
    return result;
  }

  size_t GetOnDeviceSizeInBytes() const {
    if (is_common_buffer) {
      return common_raw_buffer->GetOnDeviceSizeInBytes();
    }
    return pjrt::PjRtCApiRawBuffer_GetOnDeviceSizeInBytes(
        c_hold->c_api, c_hold->extension, c_raw_buffer);
  }

  void* GetHostPointer() const {
    if (is_common_buffer) {
      return common_raw_buffer->GetHostPointer();
    }
    if (common_raw_buffer) {
      return common_raw_buffer->GetHostPointer();
    }
    if (c_hold && c_raw_buffer) {
      const PJRT_RawBuffer_Extension* extension = c_hold->extension;
      if (extension == nullptr ||
          extension->base.struct_size <
              PJRT_STRUCT_SIZE(PJRT_RawBuffer_Extension,
                               PJRT_RawBuffer_GetHostPointer) ||
          extension->PJRT_RawBuffer_GetHostPointer == nullptr) {
        throw std::runtime_error(
            "PJRT RawBuffer extension does not support GetHostPointer");
      }
      PJRT_RawBuffer_GetHostPointer_Args args{};
      args.struct_size = PJRT_RawBuffer_GetHostPointer_Args_STRUCT_SIZE;
      args.extension_start = nullptr;
      args.buffer = c_raw_buffer;
      args.host_pointer = nullptr;
      PJRT_Error* err = extension->PJRT_RawBuffer_GetHostPointer(&args);
      if (err != nullptr) {
        absl::Status status = PjrtErrorToStatusLocal(c_hold->c_api, err);
        throw std::runtime_error(absl::StrCat(
            "PJRT_RawBuffer_GetHostPointer failed: ", status.message()));
      }
      return args.host_pointer;
    }
    throw std::runtime_error(
        "GetHostPointer called on an empty RaidenBufferHandle");
  }

  xla::Future<> CopyRawHostToDevice(const void* src, int64_t device_offset,
                                    int64_t size) const {
    if (is_common_buffer) {
      return common_raw_buffer->CopyRawHostToDevice(src, device_offset, size);
    }
    return pjrt::PjRtCApiRawBuffer_CopyRawHostToDevice(
        c_hold->c_api, c_hold->extension, c_raw_buffer, src, device_offset,
        size);
  }

  xla::Future<> CopyRawDeviceToHost(void* host_ptr, int64_t device_offset,
                                    int64_t size) const {
    if (is_common_buffer) {
      return common_raw_buffer->CopyRawDeviceToHost(host_ptr, device_offset,
                                                    size);
    }
    return pjrt::PjRtCApiRawBuffer_CopyRawDeviceToHost(
        c_hold->c_api, c_hold->extension, c_raw_buffer, host_ptr, device_offset,
        size);
  }

  // --- PJRT C-API completion path (raw PJRT_Event*, NOT xla::Future) ---
  // Routes completion through the stable C ABI, avoiding xla::Future /
  // tsl::AsyncValue / JoinFutures, whose C++ ABI mismatches when raiden and
  // the framework (torch_tpu libpywrap) are independent XLA builds. Valid
  // only for C-API buffers (TPU); common buffers use the xla::Future path.
  bool supports_event() const { return !is_common_buffer && c_hold != nullptr; }
  const PJRT_Api* c_api() const { return c_hold ? c_hold->c_api : nullptr; }

  absl::StatusOr<PJRT_Event*> CopyRawHostToDeviceEvent(const void* src,
                                                       int64_t device_offset,
                                                       int64_t size) const {
    PJRT_RawBuffer_CopyRawHostToDevice_Args args;
    args.struct_size = PJRT_RawBuffer_CopyRawHostToDevice_Args_STRUCT_SIZE;
    args.extension_start = nullptr;
    args.buffer = c_raw_buffer;
    args.src = src;
    args.offset = device_offset;
    args.transfer_size = size;
    args.event = nullptr;
    PJRT_Error* err =
        c_hold->extension->PJRT_RawBuffer_CopyRawHostToDevice(&args);
    if (err) return PjrtErrorToStatusLocal(c_hold->c_api, err);
    return args.event;
  }

  absl::StatusOr<PJRT_Event*> CopyRawDeviceToHostEvent(void* host_ptr,
                                                       int64_t device_offset,
                                                       int64_t size) const {
    PJRT_RawBuffer_CopyRawDeviceToHost_Args args;
    args.struct_size = PJRT_RawBuffer_CopyRawDeviceToHost_Args_STRUCT_SIZE;
    args.extension_start = nullptr;
    args.buffer = c_raw_buffer;
    args.dst = host_ptr;
    args.offset = device_offset;
    args.transfer_size = size;
    args.event = nullptr;
    PJRT_Error* err =
        c_hold->extension->PJRT_RawBuffer_CopyRawDeviceToHost(&args);
    if (err) return PjrtErrorToStatusLocal(c_hold->c_api, err);
    return args.event;
  }

  // Pins this buffer's device memory for external DMA (waiting until the
  // allocation is ready). Returns a handle holding the pin and its `dma-buf`
  // fd, byte offset, and size, or `UnimplementedError` if the plugin lacks
  // support or on JAX < 0.11.0 builds.
  absl::StatusOr<ExternalDmaAccess> AcquireExternalDmaAccess() const;
};

using BufferHoldAndAlias = RaidenBufferHandle;

// Distinct NUMA nodes (in first-seen order) of the devices backing
// |layer_buffers|. Devices whose NUMA node cannot be resolved are skipped.
std::vector<int> DetectNumaNodes(
    const std::vector<std::vector<RaidenBufferHandle>>& layer_buffers);

// Placement of each shard of |layer_buffers| (one entry per
// `layer_buffers[0]` element, in shard order): `local_index` is the shard's
// position, `numa_node` the NUMA node of its device (-1 when it cannot be
// resolved) and `global_index` is left unknown (-1). Returns an empty vector
// when |layer_buffers| is empty.
std::vector<tpu_raiden::transport::ShardInfo> DetectShards(
    const std::vector<std::vector<RaidenBufferHandle>>& layer_buffers);

struct BufferHolder {
  std::shared_ptr<RawBufferHolder> c_api_hold;
  ScopedHold hold;
  std::shared_ptr<xla::PjRtBuffer::ExternalReference> ext_hold;
  std::shared_ptr<void> user_hold;
};

using BufferHolders = std::vector<BufferHolder>;

inline xla::Future<BufferHolder> CreateBufferFuture(
    std::vector<xla::Future<>> futures,
    std::shared_ptr<RawBufferHolder> c_api_hold = nullptr,
    ScopedHold hold = nullptr,
    std::shared_ptr<xla::PjRtBuffer::ExternalReference> ext_hold = nullptr,
    std::shared_ptr<void> user_hold = nullptr) {
  auto join_future = xla::JoinFutures(futures);
  if (!join_future.IsValid()) {
    return xla::Future<BufferHolder>(
        BufferHolder{std::move(c_api_hold), std::move(hold),
                     std::move(ext_hold), std::move(user_hold)});
  }
  return join_future.Map([c_api_hold = std::move(c_api_hold),
                          hold = std::move(hold),
                          ext_hold = std::move(ext_hold),
                          user_hold = std::move(user_hold)]() mutable {
    return BufferHolder{std::move(c_api_hold), std::move(hold),
                        std::move(ext_hold), std::move(user_hold)};
  });
}

inline xla::Future<BufferHolders> FlattenPjRtFutures(
    xla::Future<std::vector<BufferHolders>> futures) {
  if (!futures.IsValid()) {
    return xla::Future<BufferHolders>(BufferHolders{});
  }
  return futures.Map([](std::vector<BufferHolders> vecs) {
    std::vector<BufferHolder> result;
    for (auto& vec : vecs) {
      for (auto& h : vec) {
        result.push_back(std::move(h));
      }
    }
    return result;
  });
}

// Shared bundle of PJRT_Events; destroys them once when the last copy of the
// owning PjRtCopyFuture drops. Copy-safe (shared ownership).
struct PjRtEventBundle {
  const PJRT_Api* c_api = nullptr;
  std::vector<PJRT_Event*> events;
  ~PjRtEventBundle() {
    if (!c_api) return;
    for (PJRT_Event* e : events) {
      if (!e) continue;
      PJRT_Event_Destroy_Args a;
      a.struct_size = PJRT_Event_Destroy_Args_STRUCT_SIZE;
      a.extension_start = nullptr;
      a.event = e;
      CHECK_OK(PjrtErrorToStatusLocal(c_api, c_api->PJRT_Event_Destroy(&a)));
    }
  }
};

struct PjRtCopyFuture {
  xla::Future<> future;
  BufferHolders holds;
  std::shared_ptr<void> keep_alive;
  // PJRT C-API completion (stable C ABI; offload/TPU path). When set, IsReady/
  // Await use PJRT_Event_* instead of xla::Future/AsyncValue. A vector so that
  // JoinPjRtCopyFutures can aggregate bundles without re-owning/freeing events.
  std::vector<std::shared_ptr<PjRtEventBundle>> event_bundles;

  PjRtCopyFuture() = default;
  PjRtCopyFuture(xla::Future<> f, BufferHolders h,
                 std::shared_ptr<void> k = nullptr)
      : future(std::move(f)), holds(std::move(h)), keep_alive(std::move(k)) {}

  explicit PjRtCopyFuture(BufferHolders h)
      : future(xla::Future<>()), holds(std::move(h)) {}

  template <typename T>
  static PjRtCopyFuture FromFuture(xla::Future<T> f) {
    auto ready_future = f.GetReadyFuture();
    auto keep_alive = std::make_shared<xla::Future<T>>(std::move(f));
    return PjRtCopyFuture(std::move(ready_future), {}, std::move(keep_alive));
  }

  // Build from raw PJRT_Events (C-API completion path).
  static PjRtCopyFuture FromEvents(const PJRT_Api* c_api,
                                   std::vector<PJRT_Event*> evs,
                                   BufferHolders h) {
    PjRtCopyFuture out;
    out.holds = std::move(h);
    auto bundle = std::make_shared<PjRtEventBundle>();
    bundle->c_api = c_api;
    bundle->events = std::move(evs);
    out.event_bundles.push_back(std::move(bundle));
    return out;
  }

  bool IsValid() const {
    if (future.IsValid()) return true;
    for (const auto& b : event_bundles) {
      if (b && !b->events.empty()) return true;
    }
    return false;
  }

  bool IsReady() const {
    for (const auto& b : event_bundles) {
      if (!b || !b->c_api) continue;
      for (PJRT_Event* e : b->events) {
        PJRT_Event_IsReady_Args a;
        a.struct_size = PJRT_Event_IsReady_Args_STRUCT_SIZE;
        a.extension_start = nullptr;
        a.event = e;
        a.is_ready = false;
        PJRT_Error* err = b->c_api->PJRT_Event_IsReady(&a);
        if (err) {
          (void)PjrtErrorToStatusLocal(b->c_api, err);
          return false;
        }
        if (!a.is_ready) return false;
      }
    }
    if (future.IsValid() && !future.IsReady()) return false;
    return true;
  }

  // Non-blocking error probe. Returns the failure status if a *ready* event or
  // the future already carries an error, and OkStatus otherwise (still pending
  // or completed successfully). Unlike Await() it never blocks -- it issues no
  // PJRT_Event_Await / BlockUntilReady -- so it is safe to call from a poll
  // loop racing the live model. Pair it with IsReady() to distinguish a
  // successful completion from a failed one.
  absl::Status PollError() {
    absl::Status status = absl::OkStatus();
    for (const auto& b : event_bundles) {
      if (!b || !b->c_api) continue;
      for (PJRT_Event* e : b->events) {
        PJRT_Event_IsReady_Args ra;
        ra.struct_size = PJRT_Event_IsReady_Args_STRUCT_SIZE;
        ra.extension_start = nullptr;
        ra.event = e;
        ra.is_ready = false;
        PJRT_Error* rerr = b->c_api->PJRT_Event_IsReady(&ra);
        if (rerr) {
          status.Update(PjrtErrorToStatusLocal(b->c_api, rerr));
          continue;
        }
        if (!ra.is_ready) continue;  // pending: no error to report yet
        PJRT_Event_Error_Args ee;
        ee.struct_size = PJRT_Event_Error_Args_STRUCT_SIZE;
        ee.extension_start = nullptr;
        ee.event = e;
        PJRT_Error* eerr = b->c_api->PJRT_Event_Error(&ee);
        if (eerr) status.Update(PjrtErrorToStatusLocal(b->c_api, eerr));
      }
    }
    if (future.IsValid() && future.IsReady()) {
      // IsReady() is true, so Await() returns the stored status immediately
      // without blocking.
      status.Update(future.Await());
    }
    return status;
  }

  // Carries one PJRT event's completion into its own promise. The bundle
  // reference keeps the event alive -- the bundle destructor destroys it --
  // until the callback has run.
  struct EventPromiseCtx {
    xla::Promise<> promise;
    std::shared_ptr<PjRtEventBundle> bundle;
  };

  template <typename F>
  void OnReady(F&& f) {
    if (!future.IsValid() && !event_bundles.empty()) {
      // One PJRT completion callback per event, joined into a single future.
      // Callbacks run on PJRT completion threads, so no thread is held per
      // in-flight copy.
      std::vector<xla::Future<>> event_futures;
      for (const auto& b : event_bundles) {
        if (!b || !b->c_api) continue;
        for (PJRT_Event* e : b->events) {
          if (e == nullptr) continue;
          auto [promise, fut] = xla::MakePromise();
          event_futures.push_back(std::move(fut));
          auto* ctx = new EventPromiseCtx{std::move(promise), b};
          PJRT_Event_OnReady_Args oa;
          oa.struct_size = PJRT_Event_OnReady_Args_STRUCT_SIZE;
          oa.extension_start = nullptr;
          oa.event = e;
          oa.user_arg = ctx;
          oa.callback = +[](PJRT_Error* error, void* user_arg) {
            std::unique_ptr<EventPromiseCtx> cb_ctx(
                static_cast<EventPromiseCtx*>(user_arg));
            if (error != nullptr) {
              cb_ctx->promise.Set(
                  PjrtErrorToStatusLocal(cb_ctx->bundle->c_api, error));
            } else {
              cb_ctx->promise.Set();
            }
          };
          PJRT_Error* rerr = b->c_api->PJRT_Event_OnReady(&oa);
          if (rerr != nullptr) {
            // The callback will never fire for this event.
            ctx->promise.Set(PjrtErrorToStatusLocal(b->c_api, rerr));
            delete ctx;
          }
        }
      }
      // With no live events this is an already-successful future.
      future = xla::JoinFutures(event_futures);
    }

    if (future.IsValid()) {
      future.OnReady([holds = holds, keep_alive = keep_alive,
                      f = std::forward<F>(f)](absl::Status status) mutable {
        if (status.ok()) {
          std::forward<F>(f)(absl::StatusOr<BufferHolders>(holds));
        } else {
          std::forward<F>(f)(absl::StatusOr<BufferHolders>(status));
        }
      });
      return;
    }
    // Reached only with no future and no events, i.e. nothing to complete
    // against: run the callback with the buffers the caller already holds.
    std::forward<F>(f)(absl::StatusOr<BufferHolders>(holds));
  }

  absl::Status Await() {
    RAIDEN_TRACE("RawTransfer::CopyFutureAwait");
    absl::Status status = absl::OkStatus();
    for (const auto& b : event_bundles) {
      if (!b || !b->c_api) continue;
      for (PJRT_Event* e : b->events) {
        PJRT_Event_Await_Args aw;
        aw.struct_size = PJRT_Event_Await_Args_STRUCT_SIZE;
        aw.extension_start = nullptr;
        aw.event = e;
        PJRT_Error* err = b->c_api->PJRT_Event_Await(&aw);
        if (err) {
          status.Update(PjrtErrorToStatusLocal(b->c_api, err));
          continue;
        }
        PJRT_Event_Error_Args ee;
        ee.struct_size = PJRT_Event_Error_Args_STRUCT_SIZE;
        ee.extension_start = nullptr;
        ee.event = e;
        PJRT_Error* eerr = b->c_api->PJRT_Event_Error(&ee);
        if (eerr) status.Update(PjrtErrorToStatusLocal(b->c_api, eerr));
      }
    }
    if (future.IsValid()) {
      status.Update(future.Await());
    }
    return status;
  }

  void AddKeepAlive(std::shared_ptr<void> k) {
    if (!k) return;
    if (!keep_alive) {
      keep_alive = std::move(k);
    } else {
      struct CombinedKeepAlive {
        std::shared_ptr<void> old_ka;
        std::shared_ptr<void> new_ka;
      };
      keep_alive = std::make_shared<CombinedKeepAlive>(
          CombinedKeepAlive{std::move(keep_alive), std::move(k)});
    }
  }
};

inline PjRtCopyFuture JoinPjRtCopyFutures(
    absl::Span<const PjRtCopyFuture> futures) {
  std::vector<xla::Future<>> sub_futures;
  BufferHolders combined_holds;
  PjRtCopyFuture joined;
  for (const auto& f : futures) {
    if (f.future.IsValid()) {
      sub_futures.push_back(f.future);
    }
    for (const auto& h : f.holds) {
      combined_holds.push_back(h);
    }
    for (const auto& b : f.event_bundles) {
      if (b) joined.event_bundles.push_back(b);
    }
    if (f.keep_alive) {
      joined.AddKeepAlive(f.keep_alive);
    }
  }
  // Only build an xla::Future join if there is at least one (avoids
  // instantiating the JoinFutures/AsyncValue path on the pure-event path).
  if (!sub_futures.empty()) {
    joined.future = xla::JoinFutures(sub_futures);
  }
  joined.holds = std::move(combined_holds);
  return joined;
}

// One shard's worth of D2h copies (device->host). offsets in BYTES.
struct D2hCopy {
  void* dst;
  int64_t src_off;
  int64_t size;
};
struct H2dCopy {
  const void* src;
  int64_t dst_off;
  int64_t size;
};

// A shard that fails partway has copies in flight for every entry already in
// `events`. Wait for them and release their events before the error is
// returned: the caller treats a failed shard as "nothing ran" and releases the
// buffers, so returning early would let a DMA write into memory that has been
// freed or handed to the next transfer.
inline void DrainIssuedEvents(const PJRT_Api* c_api,
                              std::vector<PJRT_Event*>& events) {
  if (c_api == nullptr) {
    events.clear();
    return;
  }
  for (PJRT_Event* e : events) {
    if (e == nullptr) continue;
    PJRT_Event_Await_Args await_args;
    await_args.struct_size = PJRT_Event_Await_Args_STRUCT_SIZE;
    await_args.extension_start = nullptr;
    await_args.event = e;
    (void)PjrtErrorToStatusLocal(c_api, c_api->PJRT_Event_Await(&await_args));
    PJRT_Event_Destroy_Args destroy_args;
    destroy_args.struct_size = PJRT_Event_Destroy_Args_STRUCT_SIZE;
    destroy_args.extension_start = nullptr;
    destroy_args.event = e;
    CHECK_OK(PjrtErrorToStatusLocal(
        c_api, c_api->PJRT_Event_Destroy(&destroy_args)));
  }
  events.clear();
}

// Issue a shard's copies and return one completion future. Uses the PJRT
// C-API event path when the buffer supports it (TPU); otherwise the legacy
// xla::Future path. `copies` offsets are already in bytes.
inline absl::StatusOr<PjRtCopyFuture> IssueD2hShard(
    const BufferHoldAndAlias& hold, const std::vector<D2hCopy>& copies) {
  RAIDEN_TRACE_FN("RawTransfer::IssueD2hShard",
                  [&]() { return absl::StrCat("copies=", copies.size()); });
  BufferHolders holds{
      BufferHolder{hold.c_hold, hold.common_hold, nullptr, nullptr}};
  if (!hold.is_common_buffer && hold.c_hold == nullptr) {
    return PjRtCopyFuture(std::move(holds));
  }

  if (hold.supports_event()) {
    std::vector<PJRT_Event*> evs;
    evs.reserve(copies.size());
    for (const auto& c : copies) {
      auto ev = hold.CopyRawDeviceToHostEvent(c.dst, c.src_off, c.size);
      if (!ev.ok()) {
        const absl::Status status = ev.status();
        DrainIssuedEvents(hold.c_api(), evs);
        return status;
      }
      evs.push_back(ev.value());
    }
    return PjRtCopyFuture::FromEvents(hold.c_api(), std::move(evs),
                                      std::move(holds));
  }
  std::vector<xla::Future<>> fs;
  fs.reserve(copies.size());
  for (const auto& c : copies) {
    fs.push_back(hold.CopyRawDeviceToHost(c.dst, c.src_off, c.size));
  }
  return PjRtCopyFuture::FromFuture(
      CreateBufferFuture(std::move(fs), hold.c_hold, hold.common_hold));
}

inline absl::StatusOr<PjRtCopyFuture> IssueH2dShard(
    const BufferHoldAndAlias& hold, const std::vector<H2dCopy>& copies) {
  RAIDEN_TRACE_FN("RawTransfer::IssueH2dShard",
                  [&]() { return absl::StrCat("copies=", copies.size()); });
  BufferHolders holds{
      BufferHolder{hold.c_hold, hold.common_hold, nullptr, nullptr}};
  if (!hold.is_common_buffer && hold.c_hold == nullptr) {
    return PjRtCopyFuture(std::move(holds));
  }

  if (hold.supports_event()) {
    std::vector<PJRT_Event*> evs;
    evs.reserve(copies.size());
    for (const auto& c : copies) {
      auto ev = hold.CopyRawHostToDeviceEvent(c.src, c.dst_off, c.size);
      if (!ev.ok()) {
        const absl::Status status = ev.status();
        DrainIssuedEvents(hold.c_api(), evs);
        return status;
      }
      evs.push_back(ev.value());
    }
    return PjRtCopyFuture::FromEvents(hold.c_api(), std::move(evs),
                                      std::move(holds));
  }
  std::vector<xla::Future<>> fs;
  fs.reserve(copies.size());
  for (const auto& c : copies) {
    fs.push_back(hold.CopyRawHostToDevice(c.src, c.dst_off, c.size));
  }
  return PjRtCopyFuture::FromFuture(
      CreateBufferFuture(std::move(fs), hold.c_hold, hold.common_hold));
}

}  // namespace raiden

#endif  // THIRD_PARTY_TPU_RAIDEN_RAIDEN_LIB_RAW_TRANSFER_RAW_TRANSFER_CORE_H_

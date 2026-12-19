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

#include <stdexcept>

#include <gtest/gtest.h>
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"
#include "tpu_sync/core/raw_transfer_core.h"

#if RAIDEN_JAX >= 1100
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <utility>

#include <gmock/gmock.h>
#include "absl/base/thread_annotations.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "absl/synchronization/notification.h"
#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/c/pjrt_c_api_device_event.h"
#include "xla/pjrt/c/pjrt_c_api_raw_buffer_extension.h"
#endif  // RAIDEN_JAX >= 1100

namespace raiden {
namespace {

TEST(GetMajorSliceByteSize, WholeByteTypesKeepTheShapeOnlySize) {
  const xla::Shape u8 = xla::ShapeUtil::MakeShape(xla::U8, {6, 1024, 2560});
  EXPECT_EQ(GetMajorSliceByteSize(u8), 1024 * 2560);
  EXPECT_EQ(GetMajorSliceByteSize(u8, /*physical_size=*/6 * 1024 * 2560),
            1024 * 2560);
  const xla::Shape f32 = xla::ShapeUtil::MakeShape(xla::F32, {192, 2560});
  EXPECT_EQ(GetMajorSliceByteSize(f32, /*physical_size=*/192 * 2560 * 4),
            2560 * 4);
}

TEST(GetMajorSliceByteSize, SubByteTypesComeFromTheOnDeviceSize) {
  // XLA reports one byte per F4 element from the shape; the device packs two.
  const xla::Shape f4 =
      xla::ShapeUtil::MakeShape(xla::F4E2M1FN, {6, 1024, 2560});
  EXPECT_EQ(GetMajorSliceByteSize(f4), 1024 * 2560);
  EXPECT_EQ(GetMajorSliceByteSize(f4, /*physical_size=*/6 * 1024 * 2560 / 2),
            1024 * 2560 / 2);
  // Without a physical size the shape-only answer stands.
  EXPECT_EQ(GetMajorSliceByteSize(f4, /*physical_size=*/0), 1024 * 2560);
}

TEST(GetMajorSliceByteSize, SubByteBufferMustSplitIntoWholeSlices) {
  const xla::Shape f4 = xla::ShapeUtil::MakeShape(xla::F4E2M1FN, {6, 8, 128});
  EXPECT_THROW(GetMajorSliceByteSize(f4, /*physical_size=*/6 * 8 * 128 / 2 + 1),
               std::invalid_argument);
}

TEST(GetMajorSliceByteSize, PredIsNotTreatedAsSubByte) {
  const xla::Shape pred = xla::ShapeUtil::MakeShape(xla::PRED, {4, 8, 128});
  EXPECT_EQ(GetMajorSliceByteSize(pred, /*physical_size=*/4 * 8 * 128),
            8 * 128);
}

#if RAIDEN_JAX >= 1100
using ::absl_testing::StatusIs;

// Pure C-API fake for `PJRT_RawBuffer` external DMA access so this test runs
// without XLA's C++ `ExternalDmaAccess` or `xla_cpu_pjrt_client`.
class FakeExternalDmaRawBuffer {
 public:
  FakeExternalDmaRawBuffer(int fd, uint64_t offset, uint64_t size,
                           std::atomic<int>* active_pins,
                           bool async_ready = false,
                           PJRT_Error_Code error_code = PJRT_Error_Code_OK,
                           std::string error_message = "")
      : fd_(fd),
        offset_(offset),
        size_(size),
        active_pins_(active_pins),
        async_ready_(async_ready),
        error_code_(error_code),
        error_message_(std::move(error_message)) {
    raw_vtable_.struct_size = PJRT_STRUCT_SIZE(PJRT_RawBuffer_FunctionTable,
                                               acquire_external_dma_access);
    raw_vtable_.acquire_external_dma_access = &Acquire;
    raw_.base.vtable = &raw_vtable_;
    raw_.owner = this;

    access_vtable_.struct_size =
        PJRT_STRUCT_SIZE(PJRT_ExternalDmaAccess_FunctionTable, get_info);
    access_vtable_.destroy = &DestroyAccess;
    access_vtable_.get_event = &GetEvent;
    access_vtable_.get_info = &GetInfo;

    event_vtable_.struct_size =
        PJRT_STRUCT_SIZE(PJRT_DeviceEvent_FunctionTable, get_state);
    event_vtable_.and_then = &EventAndThen;
    event_vtable_.get_error_if_present = &EventGetError;
    event_vtable_.get_state = &EventGetState;
  }

  ~FakeExternalDmaRawBuffer() {
    if (event_ != nullptr && !event_->and_then_registered.HasBeenNotified()) {
      event_->and_then_registered.Notify();
    }
    if (ready_thread_.joinable()) ready_thread_.join();
  }

  RaidenBufferHandle MakeHandle() {
    RaidenBufferHandle handle;
    handle.is_common_buffer = false;
    handle.c_raw_buffer = &raw_.base;
    return handle;
  }

  int destroy_calls() const {
    return destroy_calls_.load(std::memory_order_acquire);
  }

 private:
  struct FakeRaw {
    PJRT_RawBuffer base{};
    FakeExternalDmaRawBuffer* owner = nullptr;
  };

  struct FakeEvent {
    absl::Mutex mu;
    PJRT_DeviceEvent_State state ABSL_GUARDED_BY(mu) =
        PJRT_DeviceEvent_State_Ready;
    PJRT_DeviceEvent_AndThen callback ABSL_GUARDED_BY(mu) = nullptr;
    void* user_arg ABSL_GUARDED_BY(mu) = nullptr;
    PJRT_Error_Code error_code = PJRT_Error_Code_OK;
    std::string error_message;
    absl::Notification and_then_registered;
  };

  struct FakeAccess {
    int fd;
    uint64_t offset;
    uint64_t size;
    const PJRT_DeviceEvent_FunctionTable* event_vtable;
    std::shared_ptr<FakeEvent> event;
    std::atomic<int>* active_pins;
    std::atomic<int>* destroy_calls;

    ~FakeAccess() {
      if (active_pins != nullptr) {
        active_pins->fetch_sub(1, std::memory_order_acq_rel);
      }
      if (destroy_calls != nullptr) {
        destroy_calls->fetch_add(1, std::memory_order_acq_rel);
      }
    }
  };

  static PJRT_Error* Acquire(PJRT_RawBuffer* raw_buffer,
                             PJRT_ExternalDmaAccess* out) {
    FakeExternalDmaRawBuffer* self =
        reinterpret_cast<FakeRaw*>(raw_buffer)->owner;
    auto event = std::make_shared<FakeEvent>();
    event->error_code = self->error_code_;
    event->error_message = self->error_message_;
    if (self->async_ready_) {
      absl::MutexLock lock(event->mu);
      event->state = PJRT_DeviceEvent_State_Unavailable;
    } else if (self->error_code_ != PJRT_Error_Code_OK) {
      absl::MutexLock lock(event->mu);
      event->state = PJRT_DeviceEvent_State_Error;
    }
    if (self->active_pins_ != nullptr) {
      self->active_pins_->fetch_add(1, std::memory_order_acq_rel);
    }
    auto* access = new FakeAccess{self->fd_,
                                  self->offset_,
                                  self->size_,
                                  &self->event_vtable_,
                                  event,
                                  self->active_pins_,
                                  &self->destroy_calls_};
    if (self->async_ready_) {
      self->event_ = event;
      self->ready_thread_ = std::thread([event]() {
        event->and_then_registered.WaitForNotification();
        PJRT_DeviceEvent_AndThen cb = nullptr;
        void* arg = nullptr;
        {
          absl::MutexLock lock(event->mu);
          event->state = event->error_code == PJRT_Error_Code_OK
                             ? PJRT_DeviceEvent_State_Ready
                             : PJRT_DeviceEvent_State_Error;
          cb = event->callback;
          arg = event->user_arg;
          event->callback = nullptr;
        }
        if (cb != nullptr) cb(arg);
      });
    }
    out->vtable = &self->access_vtable_;
    out->access = access;
    return nullptr;
  }

  static void DestroyAccess(PJRT_ExternalDmaAccess* access) {
    delete static_cast<FakeAccess*>(access->access);
  }

  static PJRT_DeviceEvent GetEvent(const PJRT_ExternalDmaAccess* access) {
    auto* impl = static_cast<FakeAccess*>(access->access);
    return PJRT_DeviceEvent{impl->event_vtable, impl->event.get()};
  }

  static PJRT_Error* GetInfo(const PJRT_ExternalDmaAccess* access, int* fd,
                             uint64_t* offset, uint64_t* size) {
    auto* impl = static_cast<FakeAccess*>(access->access);
    *fd = impl->fd;
    *offset = impl->offset;
    *size = impl->size;
    return nullptr;
  }

  static PJRT_DeviceEvent_State EventGetState(void* device_event) {
    auto* event = static_cast<FakeEvent*>(device_event);
    absl::MutexLock lock(event->mu);
    return event->state;
  }

  static void EventAndThen(void* device_event,
                           PJRT_DeviceEvent_AndThen callback, void* user_arg) {
    auto* event = static_cast<FakeEvent*>(device_event);
    bool run_now = false;
    {
      absl::MutexLock lock(event->mu);
      if (event->state == PJRT_DeviceEvent_State_Unavailable) {
        event->callback = callback;
        event->user_arg = user_arg;
      } else {
        run_now = true;
      }
    }
    if (!event->and_then_registered.HasBeenNotified()) {
      event->and_then_registered.Notify();
    }
    if (run_now) callback(user_arg);
  }

  static int EventGetError(void* device_event, PJRT_Error_Code* code,
                           const char** message, size_t* message_size) {
    auto* event = static_cast<FakeEvent*>(device_event);
    if (event->error_code == PJRT_Error_Code_OK) return 0;
    *code = event->error_code;
    *message = event->error_message.data();
    *message_size = event->error_message.size();
    return 1;
  }

  int fd_;
  uint64_t offset_;
  uint64_t size_;
  std::atomic<int>* active_pins_;
  bool async_ready_;
  PJRT_Error_Code error_code_;
  std::string error_message_;
  std::atomic<int> destroy_calls_{0};
  PJRT_RawBuffer_FunctionTable raw_vtable_{};
  PJRT_ExternalDmaAccess_FunctionTable access_vtable_{};
  PJRT_DeviceEvent_FunctionTable event_vtable_{};
  FakeRaw raw_;
  std::shared_ptr<FakeEvent> event_;
  std::thread ready_thread_;
};

TEST(RaidenExternalDmaTest, AcquireReturnsBar2AddressAndReleasesOnDestroy) {
  std::atomic<int> active_pins{0};
  FakeExternalDmaRawBuffer raw(/*fd=*/17, /*offset=*/8192, /*size=*/8192,
                               &active_pins);
  RaidenBufferHandle handle = raw.MakeHandle();
  EXPECT_EQ(active_pins.load(), 0);

  {
    absl::StatusOr<ExternalDmaAccess> access =
        handle.AcquireExternalDmaAccess();
    ASSERT_TRUE(access.ok()) << access.status();
    EXPECT_EQ(access->fd(), 17);
    EXPECT_EQ(access->offset(), 8192);
    EXPECT_EQ(access->size(), 8192);
    EXPECT_EQ(active_pins.load(), 1);

    // Moving transfers ownership; resetting releases the pin while `handle`
    // stays alive.
    ExternalDmaAccess moved = *std::move(access);
    moved = ExternalDmaAccess{};
    EXPECT_EQ(active_pins.load(), 0);
  }
  EXPECT_EQ(raw.destroy_calls(), 1);
}

TEST(RaidenExternalDmaTest, WaitsForAsyncExternalDmaEvent) {
  std::atomic<int> active_pins{0};
  FakeExternalDmaRawBuffer raw(/*fd=*/23, /*offset=*/4096, /*size=*/4096,
                               &active_pins, /*async_ready=*/true);
  RaidenBufferHandle handle = raw.MakeHandle();

  {
    absl::StatusOr<ExternalDmaAccess> access =
        handle.AcquireExternalDmaAccess();
    ASSERT_TRUE(access.ok()) << access.status();
    EXPECT_EQ(access->fd(), 23);
    EXPECT_EQ(access->offset(), 4096);
    EXPECT_EQ(access->size(), 4096);
    EXPECT_EQ(active_pins.load(), 1);
  }
  EXPECT_EQ(active_pins.load(), 0);
}

TEST(RaidenExternalDmaTest, EventErrorLeavesBufferUnpinned) {
  std::atomic<int> active_pins{0};
  FakeExternalDmaRawBuffer raw(/*fd=*/23, /*offset=*/0, /*size=*/4096,
                               &active_pins, /*async_ready=*/false,
                               PJRT_Error_Code_FAILED_PRECONDITION, "no bar2");
  RaidenBufferHandle handle = raw.MakeHandle();

  EXPECT_THAT(handle.AcquireExternalDmaAccess(),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_EQ(active_pins.load(), 0);
  EXPECT_EQ(raw.destroy_calls(), 1);
}
#endif  // RAIDEN_JAX >= 1100

}  // namespace
}  // namespace raiden

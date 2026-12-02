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

#include "tpu_sync/kv_cache/host_slab_allocator.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "xla/pjrt/pjrt_client.h"
#include "tpu_sync/core/host_memory_allocator.h"
#include "tpu_sync/core/staging_arena.h"

namespace tpu_raiden {
namespace {

using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

const xla::PjRtDevice* FakeDevice(uintptr_t id) {
  return reinterpret_cast<const xla::PjRtDevice*>(id);
}

TEST(HostSlabAllocatorTest, GroupsByUniqueDeviceAndAlignsOffsets) {
  struct AllocCall {
    size_t size;
    const xla::PjRtDevice* device;
  };
  std::vector<AllocCall> calls;
  int next_fd = 100;

  HostBufferAllocator allocator = [&](size_t size_bytes,
                                      const xla::PjRtDevice* device)
      -> absl::StatusOr<HostBufferAllocation> {
    calls.push_back({size_bytes, device});
    auto storage = std::make_shared<std::vector<uint8_t>>(size_bytes, 0);
    HostBufferAllocation alloc;
    alloc.ptr = storage->data();
    alloc.size = size_bytes;
    alloc.fd = next_fd++;
    alloc.fd_offset = 4096;
    alloc.owner = std::move(storage);
    return alloc;
  };

  // 2 layers x 4 shards on 4 distinct devices -> 4 slabs (1 per device, not 8).
  const std::vector<const xla::PjRtDevice*> devs = {
      FakeDevice(0x10), FakeDevice(0x20), FakeDevice(0x30), FakeDevice(0x40)};
  std::vector<HostSlabLayerSpec> specs = {
      {.buffer_bytes = 500, .devices = devs, .device_sizes = {1, 2, 3, 4}},
      {.buffer_bytes = 5000, .devices = devs, .device_sizes = {5, 6, 7, 8}},
  };

  TF_ASSERT_OK_AND_ASSIGN(
      HostSlabAllocationResult res,
      AllocateHostLayerSlabs(specs, /*num_shards=*/4, allocator));

  ASSERT_EQ(calls.size(), 4);
  ASSERT_EQ(res.slabs.size(), 4);
  // Per device: layer 0 at 0 (500 B -> aligned next 4096), layer 1 at 4096
  // (5000 B -> end 9096 -> aligned slab 12288).
  for (size_t sh = 0; sh < 4; ++sh) {
    EXPECT_EQ(calls[sh].device, devs[sh]);
    EXPECT_EQ(calls[sh].size, 12288);
    EXPECT_EQ(res.slabs[sh].device, devs[sh]);
  }
  EXPECT_EQ(res.total_buffer_bytes, (500 + 5000) * 4);

  for (size_t l = 0; l < 2; ++l) {
    for (size_t sh = 0; sh < 4; ++sh) {
      const ShardBufferInfoBase& info = res.layers[l].shards[sh];
      const HostSlab& slab = res.slabs[sh];
      const auto* slab_base = static_cast<const uint8_t*>(slab.ptr);
      ASSERT_GE(info.host_ptr, slab_base);
      const size_t rel = static_cast<size_t>(info.host_ptr - slab_base);
      EXPECT_EQ(rel % 4096, 0);
      EXPECT_LE(rel + info.host_size, slab.size);
      EXPECT_EQ(info.host_size, specs[l].buffer_bytes);
      EXPECT_EQ(info.host_fd, 100 + static_cast<int>(sh));
      EXPECT_EQ(info.host_fd_offset, 4096 + static_cast<int64_t>(rel));
      EXPECT_EQ(info.device, devs[sh]);
      EXPECT_EQ(info.device_size, specs[l].device_sizes[sh]);
    }
  }
}

TEST(HostSlabAllocatorTest, SupportsRotatingDevicesAcrossLayers) {
  // Mirrors perf benchmark Scenario A: 1 shard per layer, rotating across 2
  // devices (layer 0 -> dev0, layer 1 -> dev1, layer 2 -> dev0, layer 3 -> dev1).
  std::vector<const xla::PjRtDevice*> alloc_devices;
  HostBufferAllocator allocator = [&](size_t size_bytes,
                                      const xla::PjRtDevice* device)
      -> absl::StatusOr<HostBufferAllocation> {
    alloc_devices.push_back(device);
    auto storage = std::make_shared<std::vector<uint8_t>>(size_bytes, 0);
    HostBufferAllocation alloc;
    alloc.ptr = storage->data();
    alloc.size = size_bytes;
    alloc.owner = std::move(storage);
    return alloc;
  };

  std::vector<HostSlabLayerSpec> specs = {
      {.buffer_bytes = 128, .devices = {FakeDevice(0x10)}},
      {.buffer_bytes = 128, .devices = {FakeDevice(0x20)}},
      {.buffer_bytes = 128, .devices = {FakeDevice(0x10)}},
      {.buffer_bytes = 128, .devices = {FakeDevice(0x20)}},
  };
  TF_ASSERT_OK_AND_ASSIGN(
      HostSlabAllocationResult res,
      AllocateHostLayerSlabs(specs, /*num_shards=*/1, allocator));

  ASSERT_EQ(res.slabs.size(), 2);
  EXPECT_EQ(alloc_devices,
            (std::vector<const xla::PjRtDevice*>{FakeDevice(0x10),
                                                 FakeDevice(0x20)}));
  EXPECT_EQ(res.slabs[0].device, FakeDevice(0x10));
  EXPECT_EQ(res.slabs[1].device, FakeDevice(0x20));
  // Layer 0 and Layer 2 share slab 0; Layer 1 and Layer 3 share slab 1.
  EXPECT_EQ(res.layers[0].shards[0].host_ptr, res.slabs[0].ptr);
  EXPECT_EQ(res.layers[2].shards[0].host_ptr,
            static_cast<const uint8_t*>(res.slabs[0].ptr) + 4096);
  EXPECT_EQ(res.layers[1].shards[0].host_ptr, res.slabs[1].ptr);
  EXPECT_EQ(res.layers[3].shards[0].host_ptr,
            static_cast<const uint8_t*>(res.slabs[1].ptr) + 4096);
}

TEST(HostSlabAllocatorTest, NullDevicesAndNullAllocatorProduceOneZeroSlabPerShard) {
  std::vector<HostSlabLayerSpec> specs = {
      {.buffer_bytes = 128},
      {.buffer_bytes = 256},
  };
  TF_ASSERT_OK_AND_ASSIGN(
      HostSlabAllocationResult res,
      AllocateHostLayerSlabs(specs, /*num_shards=*/3,
                             /*host_allocator=*/nullptr));

  ASSERT_EQ(res.slabs.size(), 3);
  EXPECT_EQ(res.total_buffer_bytes, (128 + 256) * 3);

  for (size_t sh = 0; sh < 3; ++sh) {
    EXPECT_EQ(res.slabs[sh].device, nullptr);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(res.slabs[sh].ptr) % 4096, 0);
    const auto* slab_base = static_cast<const uint8_t*>(res.slabs[sh].ptr);
    for (size_t l = 0; l < 2; ++l) {
      const ShardBufferInfoBase& info = res.layers[l].shards[sh];
      ASSERT_GE(info.host_ptr, slab_base);
      const size_t rel = static_cast<size_t>(info.host_ptr - slab_base);
      EXPECT_EQ(rel % 4096, 0);
      EXPECT_LE(rel + info.host_size, res.slabs[sh].size);
      EXPECT_EQ(info.host_size, specs[l].buffer_bytes);
      EXPECT_EQ(info.host_fd, -1);
      EXPECT_EQ(info.host_fd_offset, 0);
      for (size_t b = 0; b < info.host_size; ++b) {
        EXPECT_EQ(info.host_ptr[b], 0);
      }
    }
  }
}

TEST(HostSlabAllocatorTest, SlabLivesUntilLastCarvedBufferReleased) {
  int deleter_calls = 0;
  HostBufferAllocator allocator = [&](size_t size_bytes,
                                      const xla::PjRtDevice* /*device*/)
      -> absl::StatusOr<HostBufferAllocation> {
    auto* raw = new uint8_t[size_bytes]();
    HostBufferAllocation alloc;
    alloc.ptr = raw;
    alloc.size = size_bytes;
    alloc.owner = std::shared_ptr<void>(raw, [&deleter_calls](void* p) {
      ++deleter_calls;
      delete[] static_cast<uint8_t*>(p);
    });
    return alloc;
  };

  std::vector<HostSlabLayerSpec> specs = {{.buffer_bytes = 64},
                                          {.buffer_bytes = 64}};
  TF_ASSERT_OK_AND_ASSIGN(
      HostSlabAllocationResult res,
      AllocateHostLayerSlabs(specs, /*num_shards=*/1, allocator));
  ASSERT_EQ(res.slabs.size(), 1);
  EXPECT_EQ(deleter_calls, 0);

  res.layers[0].shards[0].ReleaseMemory();
  EXPECT_EQ(deleter_calls, 0);

  res.layers[1].shards[0].ReleaseMemory();
  EXPECT_EQ(deleter_calls, 1);
}

TEST(HostSlabAllocatorTest, PartialAllocationFailureReleasesEarlierSlabs) {
  int call_count = 0;
  int deleter_calls = 0;
  HostBufferAllocator allocator = [&](size_t size_bytes,
                                      const xla::PjRtDevice* /*device*/)
      -> absl::StatusOr<HostBufferAllocation> {
    if (++call_count == 2) {
      return absl::ResourceExhaustedError("oom on second slab");
    }
    auto* raw = new uint8_t[size_bytes]();
    HostBufferAllocation alloc;
    alloc.ptr = raw;
    alloc.size = size_bytes;
    alloc.owner = std::shared_ptr<void>(raw, [&deleter_calls](void* p) {
      ++deleter_calls;
      delete[] static_cast<uint8_t*>(p);
    });
    return alloc;
  };

  std::vector<HostSlabLayerSpec> specs = {
      {.buffer_bytes = 64, .devices = {FakeDevice(0x10), FakeDevice(0x20)}},
  };
  EXPECT_THAT(AllocateHostLayerSlabs(specs, /*num_shards=*/2, allocator),
              StatusIs(absl::StatusCode::kResourceExhausted,
                       HasSubstr("oom on second slab")));
  EXPECT_EQ(call_count, 2);
  EXPECT_EQ(deleter_calls, 1);
}

TEST(HostSlabAllocatorTest, ZeroSizedBuffersSkipSlabAllocation) {
  int calls = 0;
  HostBufferAllocator allocator = [&](size_t size_bytes,
                                      const xla::PjRtDevice* /*device*/)
      -> absl::StatusOr<HostBufferAllocation> {
    ++calls;
    return absl::InternalError("should not be called");
  };

  std::vector<HostSlabLayerSpec> specs = {{.buffer_bytes = 0}};
  TF_ASSERT_OK_AND_ASSIGN(
      HostSlabAllocationResult res,
      AllocateHostLayerSlabs(specs, /*num_shards=*/2, allocator));
  EXPECT_EQ(calls, 0);
  EXPECT_TRUE(res.slabs.empty());
  ASSERT_EQ(res.layers.size(), 1);
  ASSERT_EQ(res.layers[0].shards.size(), 2);
  EXPECT_EQ(res.layers[0].shards[0].host_ptr, nullptr);
  EXPECT_EQ(res.layers[0].shards[0].host_size, 0);
}

TEST(HostSlabAllocatorTest, RejectsMismatchedDevicesOrDeviceSizesLength) {
  std::vector<HostSlabLayerSpec> bad_devices = {
      {.buffer_bytes = 64, .devices = {FakeDevice(0x10)}},
  };
  EXPECT_THAT(
      AllocateHostLayerSlabs(bad_devices, /*num_shards=*/2, nullptr),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("devices size")));

  std::vector<HostSlabLayerSpec> bad_sizes = {
      {.buffer_bytes = 64, .device_sizes = {128}},
  };
  EXPECT_THAT(AllocateHostLayerSlabs(bad_sizes, /*num_shards=*/2, nullptr),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("device_sizes size")));
}

TEST(HostSlabAllocatorTest, RejectsSlabSizeOverflow) {
  // Two layers on the same device each requesting > SIZE_MAX / 2 overflows
  // offset + buf_bytes.
  std::vector<HostSlabLayerSpec> add_overflow = {
      {.buffer_bytes = (std::numeric_limits<size_t>::max() / 2) + 4096},
      {.buffer_bytes = (std::numeric_limits<size_t>::max() / 2) + 4096},
  };
  EXPECT_THAT(AllocateHostLayerSlabs(add_overflow, /*num_shards=*/1, nullptr),
              StatusIs(absl::StatusCode::kResourceExhausted));

  // Single layer requesting SIZE_MAX overflows final slab alignment.
  std::vector<HostSlabLayerSpec> align_overflow = {
      {.buffer_bytes = std::numeric_limits<size_t>::max()},
  };
  EXPECT_THAT(AllocateHostLayerSlabs(align_overflow, /*num_shards=*/1, nullptr),
              StatusIs(absl::StatusCode::kResourceExhausted));
}

TEST(HostSlabAllocatorTest, PropagatesAllocatorErrorAndValidatesResult) {
  std::vector<HostSlabLayerSpec> specs = {{.buffer_bytes = 64}};

  HostBufferAllocator failing_allocator =
      [](size_t, const xla::PjRtDevice*)
      -> absl::StatusOr<HostBufferAllocation> {
    return absl::PermissionDeniedError("no dma");
  };
  EXPECT_THAT(
      AllocateHostLayerSlabs(specs, /*num_shards=*/1, failing_allocator),
      StatusIs(absl::StatusCode::kPermissionDenied, HasSubstr("no dma")));

  HostBufferAllocator null_ptr_allocator =
      [](size_t size_bytes, const xla::PjRtDevice*)
      -> absl::StatusOr<HostBufferAllocation> {
    return HostBufferAllocation{.ptr = nullptr, .size = size_bytes};
  };
  EXPECT_THAT(
      AllocateHostLayerSlabs(specs, /*num_shards=*/1, null_ptr_allocator),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("null slab")));

  HostBufferAllocator undersized_allocator =
      [](size_t size_bytes, const xla::PjRtDevice*)
      -> absl::StatusOr<HostBufferAllocation> {
    auto buf = std::make_shared<std::vector<uint8_t>>(size_bytes - 1, 0);
    return HostBufferAllocation{
        .ptr = buf->data(), .size = buf->size(), .owner = buf};
  };
  EXPECT_THAT(
      AllocateHostLayerSlabs(specs, /*num_shards=*/1, undersized_allocator),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("undersized slab")));
}

}  // namespace
}  // namespace tpu_raiden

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
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "xla/pjrt/pjrt_client.h"
#include "tpu_sync/core/host_memory_allocator.h"
#include "tpu_sync/core/staging_arena.h"

namespace tpu_raiden {
namespace {

constexpr size_t kSlabAlignment = 4096;

std::optional<size_t> AlignUpToSlabAlignment(size_t value) {
  static_assert((kSlabAlignment & (kSlabAlignment - 1)) == 0,
                "kSlabAlignment must be a power of two");
  if (value > std::numeric_limits<size_t>::max() - (kSlabAlignment - 1)) {
    return std::nullopt;
  }
  return (value + kSlabAlignment - 1) & ~(kSlabAlignment - 1);
}

struct CarvedEntry {
  size_t layer_idx = 0;
  size_t shard_idx = 0;
  size_t offset = 0;
  size_t size = 0;
};

struct SlabGroup {
  // Non-null device groups by `device`; null device groups by `null_shard_idx`.
  const xla::PjRtDevice* device = nullptr;
  size_t null_shard_idx = 0;
  std::vector<CarvedEntry> entries;
  size_t next_offset = 0;

  bool Matches(const xla::PjRtDevice* dev, size_t shard_idx) const {
    if (dev != nullptr) return device == dev;
    return device == nullptr && null_shard_idx == shard_idx;
  }
};

}  // namespace

absl::StatusOr<HostSlabAllocationResult> AllocateHostLayerSlabs(
    absl::Span<const HostSlabLayerSpec> layer_specs, size_t num_shards,
    const HostBufferAllocator& host_allocator) {
  const size_t num_layers = layer_specs.size();

  // Validate per-layer metadata sizes.
  for (size_t l = 0; l < num_layers; ++l) {
    const HostSlabLayerSpec& spec = layer_specs[l];
    if (!spec.devices.empty() && spec.devices.size() != num_shards) {
      return absl::InvalidArgumentError(absl::StrCat(
          "layer ", l, " devices size (", spec.devices.size(),
          ") does not match num_shards (", num_shards, ")"));
    }
    if (!spec.device_sizes.empty() && spec.device_sizes.size() != num_shards) {
      return absl::InvalidArgumentError(absl::StrCat(
          "layer ", l, " device_sizes size (", spec.device_sizes.size(),
          ") does not match num_shards (", num_shards, ")"));
    }
  }

  // Pre-populate layers with shard metadata (device, device_size).
  HostSlabAllocationResult result;
  result.layers.resize(num_layers);
  for (size_t l = 0; l < num_layers; ++l) {
    result.layers[l].shards.resize(num_shards);
    for (size_t sh = 0; sh < num_shards; ++sh) {
      ShardBufferInfoBase& shard_info = result.layers[l].shards[sh];
      if (sh < layer_specs[l].devices.size()) {
        shard_info.device = layer_specs[l].devices[sh];
      }
      if (sh < layer_specs[l].device_sizes.size()) {
        shard_info.device_size = layer_specs[l].device_sizes[sh];
      }
    }
  }

  if (num_layers == 0 || num_shards == 0) {
    return result;
  }

  // Pass 1: group (layer, shard) entries by unique non-null PjRtDevice* (or by
  // shard_idx when device == nullptr) in deterministic first-seen order and
  // compute 4 KiB-aligned intra-slab offsets.
  std::vector<SlabGroup> groups;
  for (size_t l = 0; l < num_layers; ++l) {
    const size_t buf_bytes = layer_specs[l].buffer_bytes;
    if (buf_bytes == 0) continue;
    for (size_t sh = 0; sh < num_shards; ++sh) {
      const xla::PjRtDevice* dev =
          sh < layer_specs[l].devices.size() ? layer_specs[l].devices[sh]
                                             : nullptr;
      SlabGroup* target = nullptr;
      for (SlabGroup& group : groups) {
        if (group.Matches(dev, sh)) {
          target = &group;
          break;
        }
      }
      if (target == nullptr) {
        groups.push_back(SlabGroup{.device = dev, .null_shard_idx = sh});
        target = &groups.back();
      }
      std::optional<size_t> aligned_offset =
          AlignUpToSlabAlignment(target->next_offset);
      if (!aligned_offset.has_value()) {
        return absl::ResourceExhaustedError(
            "Host slab offset overflowed size_t");
      }
      const size_t offset = *aligned_offset;
      if (offset > std::numeric_limits<size_t>::max() - buf_bytes) {
        return absl::ResourceExhaustedError(
            "Host slab size overflowed size_t");
      }
      target->entries.push_back(CarvedEntry{
          .layer_idx = l,
          .shard_idx = sh,
          .offset = offset,
          .size = buf_bytes,
      });
      target->next_offset = offset + buf_bytes;
    }
  }

  // Pass 2 & 3: allocate one contiguous slab per group and carve slices.
  result.slabs.reserve(groups.size());
  for (const SlabGroup& group : groups) {
    if (group.entries.empty()) continue;

    std::optional<size_t> aligned_slab_bytes =
        AlignUpToSlabAlignment(group.next_offset);
    if (!aligned_slab_bytes.has_value()) {
      return absl::ResourceExhaustedError(
          "Aligned host slab size overflowed size_t");
    }
    const size_t slab_bytes = *aligned_slab_bytes;

    uint8_t* slab_ptr = nullptr;
    size_t slab_alloc_size = slab_bytes;
    int slab_fd = -1;
    int64_t slab_fd_offset = 0;
    std::shared_ptr<void> slab_owner;

    if (host_allocator) {
      absl::StatusOr<HostBufferAllocation> host_alloc =
          host_allocator(slab_bytes, group.device);
      if (!host_alloc.ok()) {
        return absl::Status(
            host_alloc.status().code(),
            absl::StrCat("Host allocator failed for slab size: ", slab_bytes,
                         ", error: ", host_alloc.status().ToString()));
      }
      HostBufferAllocation alloc = *std::move(host_alloc);
      if (alloc.ptr == nullptr) {
        return absl::InternalError(absl::StrCat(
            "Host allocator returned null slab for size: ", slab_bytes));
      }
      if (alloc.size < slab_bytes) {
        return absl::InternalError(absl::StrCat(
            "Host allocator returned undersized slab. Requested: ", slab_bytes,
            ", allocated: ", alloc.size));
      }
      slab_ptr = alloc.ptr;
      slab_alloc_size = alloc.size;
      slab_fd = alloc.fd;
      slab_fd_offset = alloc.fd_offset;
      slab_owner = std::move(alloc.owner);
    } else {
      void* raw_ptr = nullptr;
      if (posix_memalign(&raw_ptr, kSlabAlignment, slab_bytes) != 0) {
        return absl::ResourceExhaustedError(absl::StrCat(
            "Failed to allocate host slab of size: ", slab_bytes));
      }
      std::memset(raw_ptr, 0, slab_bytes);
      slab_ptr = static_cast<uint8_t*>(raw_ptr);
      slab_owner = std::shared_ptr<void>(raw_ptr, std::free);
    }

    result.slabs.push_back(HostSlab{
        .ptr = slab_ptr,
        .size = slab_alloc_size,
        .device = group.device,
    });

    for (const CarvedEntry& entry : group.entries) {
      ShardBufferInfoBase& shard_info =
          result.layers[entry.layer_idx].shards[entry.shard_idx];
      uint8_t* carved_ptr = slab_ptr + entry.offset;
      shard_info.host_ptr = carved_ptr;
      shard_info.host_size = entry.size;
      shard_info.host_fd = slab_fd;
      shard_info.host_fd_offset =
          slab_fd >= 0 ? slab_fd_offset + static_cast<int64_t>(entry.offset)
                       : 0;
      shard_info.host_owner = std::shared_ptr<void>(slab_owner, carved_ptr);
      result.total_buffer_bytes += entry.size;
    }
  }

  return result;
}

}  // namespace tpu_raiden

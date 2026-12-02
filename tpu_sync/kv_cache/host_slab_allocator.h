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

#ifndef THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_KV_CACHE_HOST_SLAB_ALLOCATOR_H_
#define THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_KV_CACHE_HOST_SLAB_ALLOCATOR_H_

#include <cstddef>
#include <vector>

#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xla/pjrt/pjrt_client.h"
#include "tpu_sync/core/host_memory_allocator.h"
#include "tpu_sync/core/staging_arena.h"

namespace tpu_raiden {

// One contiguous host memory slab backing all host buffers assigned to a
// single PJRT device (or to a single shard index when device == nullptr).
struct HostSlab {
  void* ptr = nullptr;
  size_t size = 0;
  const xla::PjRtDevice* device = nullptr;
};

// Allocation parameters for one host layer across all shards.
struct HostSlabLayerSpec {
  // Byte size of each shard's host buffer in this layer.
  size_t buffer_bytes = 0;
  // Optional per-shard PJRT devices (empty or length == num_shards).
  std::vector<const xla::PjRtDevice*> devices;
  // Optional per-shard device buffer sizes (empty or length == num_shards).
  std::vector<size_t> device_sizes;
};

struct HostSlabAllocationResult {
  std::vector<LayerInfoBase> layers;
  std::vector<HostSlab> slabs;
  size_t total_buffer_bytes = 0;
};

// Allocates one contiguous host slab per unique non-null `PjRtDevice*` across
// `layer_specs` (and one slab per `shard_idx` for entries with
// `device == nullptr`) and carves `layers` out of those slabs at 4 KiB-aligned
// intra-slab offsets using aliasing `host_owner` shared_ptrs so each slab stays
// alive until its last carved shard buffer is destroyed. Base pointer alignment
// of each slab is determined by `host_allocator` (page-aligned for mmap-backed
// allocators and the null-allocator `posix_memalign(4096)` fallback; 64-byte
// aligned for `MallocHostMemoryAllocator`).
//
// When `host_allocator` is null, each slab allocates one 4 KiB-aligned
// zero-initialized buffer via `posix_memalign`.
absl::StatusOr<HostSlabAllocationResult> AllocateHostLayerSlabs(
    absl::Span<const HostSlabLayerSpec> layer_specs, size_t num_shards,
    const HostBufferAllocator& host_allocator);

}  // namespace tpu_raiden

#endif  // THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_KV_CACHE_HOST_SLAB_ALLOCATOR_H_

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

#include "tpu_sync/weight_sync/pjrt_host_staging_store.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/primitive_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/concurrency/future.h"
#include "tpu_sync/core/host_memory_allocator.h"
#include "tpu_sync/core/raw_transfer_core.h"
#include "tpu_sync/core/tpu_utils.h"
#include "tpu_sync/proto/transfer_plan.pb.h"
#include "tpu_sync/weight_sync/host_staging_store.h"
#include "tpu_sync/weight_sync/tiling_utils.h"

namespace tpu_raiden::weight_sync {
namespace {

bool HasRawBuffer(const raiden::RaidenBufferHandle& handle) {
  return handle.is_common_buffer
             ? handle.common_raw_buffer != nullptr
             : handle.c_hold != nullptr && handle.c_raw_buffer != nullptr;
}

std::string ShardLabel(size_t tensor_index, uint32_t slot) {
  return absl::StrCat("tensor ", tensor_index, " slot ", slot);
}

absl::Status WithPrefix(const absl::Status& status, absl::string_view prefix) {
  if (status.ok()) {
    return status;
  }
  return absl::Status(status.code(),
                      absl::StrCat(prefix, ": ", status.message()));
}

// Returns a copy of |handle| whose holds do not own, for issuing raw copies
// whose completion callbacks run before the owning BoundTargets is destroyed.
raiden::RaidenBufferHandle WithUnownedHolds(
    const raiden::RaidenBufferHandle& handle) {
  raiden::RaidenBufferHandle unowned = handle;
  unowned.c_hold = std::shared_ptr<raiden::RawBufferHolder>(
      std::shared_ptr<void>(), handle.c_hold.get());
  unowned.common_hold = {};
  return unowned;
}

std::string ValidateLayout(const xla::Layout& layout, int64_t rank) {
  const absl::Span<const int64_t> order = layout.minor_to_major();
  std::vector<bool> seen(static_cast<size_t>(rank), false);
  bool permutation = static_cast<int64_t>(order.size()) == rank;
  for (size_t i = 0; permutation && i < order.size(); ++i) {
    permutation = order[i] >= 0 && order[i] < rank &&
                  !seen[static_cast<size_t>(order[i])];
    if (permutation) {
      seen[static_cast<size_t>(order[i])] = true;
    }
  }
  if (!permutation) {
    return absl::StrCat("has minor_to_major [", absl::StrJoin(order, ","),
                        "], not a permutation of its ", rank, " dimensions");
  }
  for (const xla::Tile& tile : layout.tiles()) {
    if (tile.dimensions().empty()) {
      return "has an empty tile";
    }
    for (int64_t dim : tile.dimensions()) {
      if (dim <= 0) {
        return absl::StrCat("has tile dimension ", dim,
                            "; tile dimensions must be positive");
      }
    }
  }
  return "";
}

absl::StatusOr<int64_t> ValidateRawBufferAndLogicalBytes(
    const raiden::RaidenBufferHandle& handle, absl::string_view label) {
  if (!HasRawBuffer(handle)) {
    return absl::InvalidArgumentError(
        absl::StrCat(label, ": device buffer handle has no raw buffer"));
  }
  const xla::Shape& shape = handle.shape;
  if (!shape.IsArray()) {
    return absl::InvalidArgumentError(absl::StrCat(
        label, ": device shape ", shape.ToString(/*print_layout=*/true),
        " is not an array"));
  }
  const xla::PrimitiveType type = shape.element_type();
  if (xla::primitive_util::IsSubByteNonPredType(type)) {
    return absl::InvalidArgumentError(absl::StrCat(
        label, ": device shape ", shape.ToString(/*print_layout=*/true),
        " has a sub-byte element type"));
  }
  const int64_t itemsize = xla::ShapeUtil::ByteSizeOfPrimitiveType(type);
  if (itemsize <= 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        label, ": device shape ", shape.ToString(/*print_layout=*/true),
        " has invalid element byte size ", itemsize));
  }
  if (shape.has_layout()) {
    const int64_t elem_bits = shape.layout().element_size_in_bits();
    if (elem_bits != 0 && elem_bits != 8 * itemsize) {
      return absl::InvalidArgumentError(absl::StrCat(
          label, ": device shape ", shape.ToString(/*print_layout=*/true),
          " packs elements of ", elem_bits, " bits"));
    }
  }
  for (int64_t dim : shape.dimensions()) {
    if (dim < 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          label, ": device shape ", shape.ToString(/*print_layout=*/true),
          " has negative dimension ", dim));
    }
  }
  return xla::ShapeUtil::ByteSizeOf(shape);
}

absl::StatusOr<int64_t> ComputeTiledBytes(const xla::Shape& shape,
                                          absl::string_view label) {
  const int64_t itemsize =
      xla::ShapeUtil::ByteSizeOfPrimitiveType(shape.element_type());
  if (shape.dimensions().empty()) {
    return itemsize;
  }
  const xla::Layout& layout = shape.layout();
  std::vector<int64_t> dims;  // Major to minor, then tiled as XLA does.
  dims.reserve(shape.dimensions().size() + layout.tiles().size() * 2);
  for (int64_t i = static_cast<int64_t>(shape.dimensions().size()) - 1; i >= 0;
       --i) {
    dims.push_back(shape.dimensions(layout.minor_to_major(i)));
  }
  for (const xla::Tile& tile : layout.tiles()) {
    const absl::Span<const int64_t> tile_dims = tile.dimensions();
    if (tile_dims.size() > dims.size()) {
      dims.insert(dims.begin(), tile_dims.size() - dims.size(), 1);
    }
    const size_t start = dims.size() - tile_dims.size();
    for (size_t i = 0; i < tile_dims.size(); ++i) {
      const int64_t d = dims[start + i];
      dims[start + i] = d / tile_dims[i] + (d % tile_dims[i] != 0 ? 1 : 0);
    }
    dims.insert(dims.end(), tile_dims.begin(), tile_dims.end());
  }
  int64_t bytes = itemsize;
  for (const int64_t d : dims) {
    if (d != 0 && bytes > std::numeric_limits<int64_t>::max() / d) {
      return absl::OutOfRangeError(absl::StrCat(
          label, ": tiled byte size of ", shape.ToString(/*print_layout=*/true),
          " overflows int64"));
    }
    bytes *= d;
  }
  return bytes;
}

absl::StatusOr<std::vector<DeviceTransferOptions::SelectedShard>>
ResolveSelectedShards(absl::Span<const std::vector<size_t>> slot_byte_sizes,
                      size_t num_shards, const DeviceTransferOptions& options) {
  const size_t num_buffers = slot_byte_sizes.size();
  std::vector<DeviceTransferOptions::SelectedShard> selected;
  if (options.selected_shards.has_value()) {
    const std::vector<DeviceTransferOptions::SelectedShard>& entries =
        *options.selected_shards;
    absl::flat_hash_set<std::pair<size_t, uint32_t>> seen;
    seen.reserve(entries.size());
    selected.reserve(entries.size());
    for (const DeviceTransferOptions::SelectedShard& entry : entries) {
      if (entry.tensor_index >= num_buffers) {
        return absl::OutOfRangeError(
            absl::StrCat("selected tensor_index ", entry.tensor_index,
                         " out of range [0, ", num_buffers, ")"));
      }
      if (entry.device_slot >= num_shards) {
        return absl::OutOfRangeError(
            absl::StrCat("selected device_slot ", entry.device_slot,
                         " out of range [0, ", num_shards, ")"));
      }
      if (entry.staging_slot >= num_shards) {
        return absl::OutOfRangeError(
            absl::StrCat("selected staging_slot ", entry.staging_slot,
                         " out of range [0, ", num_shards, ")"));
      }
      if (!seen.insert({entry.tensor_index, entry.device_slot}).second) {
        return absl::InvalidArgumentError(
            absl::StrCat("duplicate selected shard (", entry.tensor_index, ", ",
                         entry.device_slot, ")"));
      }
      selected.push_back(entry);
    }
    return selected;
  }

  selected.reserve(num_buffers * num_shards);
  for (size_t t = 0; t < num_buffers; ++t) {
    for (size_t s = 0; s < num_shards; ++s) {
      if (slot_byte_sizes[t][s] > 0) {
        const uint32_t slot = static_cast<uint32_t>(s);
        selected.push_back(
            {.tensor_index = t, .device_slot = slot, .staging_slot = slot});
      }
    }
  }
  return selected;
}

}  // namespace

// Owns per-PjRtClient HostMemoryAllocator instances and outlives every
// HostBufferAllocation handed out (including base HostStagingStore::buffers_).
struct PjRtHostStagingStore::AllocatorPool {
  absl::StatusOr<tpu_raiden::HostBufferAllocation> Allocate(
      size_t bytes, xla::PjRtDevice* device) {
    if (bytes == 0) {
      return tpu_raiden::HostBufferAllocation{};
    }
    xla::PjRtClient* client = device != nullptr ? device->client() : nullptr;
    tpu_raiden::HostMemoryAllocator* allocator = nullptr;
    {
      absl::MutexLock lock(mu_);
      std::unique_ptr<tpu_raiden::HostMemoryAllocator>& entry =
          allocators_[client];
      if (entry == nullptr) {
        ABSL_ASSIGN_OR_RETURN(entry,
                              tpu_raiden::HostMemoryAllocator::Create(client));
      }
      allocator = entry.get();
    }
    if (device == nullptr) {
      return allocator->Allocate(bytes);
    }
    return allocator->AllocateDmaMappedForDevice(bytes, device);
  }

  absl::Mutex mu_;
  absl::flat_hash_map<xla::PjRtClient*,
                      std::unique_ptr<tpu_raiden::HostMemoryAllocator>>
      allocators_ ABSL_GUARDED_BY(mu_);
};

absl::StatusOr<DeviceWeightBuffers> DeviceWeightBuffers::FromPjRtBuffers(
    absl::Span<const std::vector<xla::PjRtBuffer*>> device_buffers,
    std::shared_ptr<const void> owner, bool unsafe_skip_buffer_lock) {
  if (device_buffers.empty() || device_buffers[0].empty()) {
    return absl::InvalidArgumentError(
        "DeviceWeightBuffers::FromPjRtBuffers requires at least one tensor and "
        "one local shard");
  }
  const size_t num_shards = device_buffers[0].size();
  DeviceWeightBuffers result;
  result.owner = std::move(owner);
  result.shards.resize(device_buffers.size());
  for (size_t t = 0; t < device_buffers.size(); ++t) {
    if (device_buffers[t].size() != num_shards) {
      return absl::InvalidArgumentError(
          absl::StrCat("tensor ", t, " has ", device_buffers[t].size(),
                       " shards, expected ", num_shards));
    }
    result.shards[t].reserve(num_shards);
    for (size_t s = 0; s < num_shards; ++s) {
      xla::PjRtBuffer* buf = device_buffers[t][s];
      if (buf == nullptr) {
        return absl::InvalidArgumentError(
            absl::StrCat(ShardLabel(t, static_cast<uint32_t>(s)),
                         ": PjRtBuffer pointer must not be null"));
      }
      ABSL_ASSIGN_OR_RETURN(
          raiden::RaidenBufferHandle handle,
          raiden::RaidenBufferHandle::Acquire(buf, /*c_api=*/nullptr,
                                              /*extension=*/nullptr,
                                              unsafe_skip_buffer_lock));
      result.shards[t].push_back(std::move(handle));
    }
  }
  return result;
}

absl::StatusOr<DeviceTransferOptions>
DeviceTransferOptions::FromHostTransferPlan(
    const ::tpu_sync::proto::HostTransferPlan& host_plan, size_t num_tensors) {
  if (host_plan.role() != ::tpu_sync::proto::PLAN_ROLE_SEND &&
      host_plan.role() != ::tpu_sync::proto::PLAN_ROLE_RECV) {
    return absl::InvalidArgumentError(
        absl::StrCat("HostTransferPlan has unsupported role ",
                     ::tpu_sync::proto::PlanRole_Name(host_plan.role())));
  }
  if (host_plan.host_id() < 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "HostTransferPlan has negative host_id ", host_plan.host_id()));
  }
  DeviceTransferOptions opts;
  opts.staging_formats.assign(
      num_tensors, ::tpu_sync::proto::STAGING_FORMAT_ROW_MAJOR_LOGICAL);
  opts.selected_shards.emplace();
  std::vector<bool> seen_tensors(num_tensors, false);
  // Maps (tensor_index, device_slot) -> staging_slot to deduplicate shards and
  // verify consistent primary slots on RECV.
  absl::flat_hash_map<std::pair<size_t, uint32_t>, uint32_t> seen_slots;

  for (const ::tpu_sync::proto::TensorTransferPlan& tensor :
       host_plan.tensors()) {
    if (tensor.tensor_index() < 0 ||
        static_cast<size_t>(tensor.tensor_index()) >= num_tensors) {
      return absl::OutOfRangeError(
          absl::StrCat("HostTransferPlan tensor_index ", tensor.tensor_index(),
                       " out of range [0, ", num_tensors, ")"));
    }
    const size_t tensor_idx = static_cast<size_t>(tensor.tensor_index());
    if (seen_tensors[tensor_idx]) {
      return absl::InvalidArgumentError(absl::StrCat(
          "HostTransferPlan has duplicate tensor_index ", tensor_idx));
    }
    seen_tensors[tensor_idx] = true;
    if (tensor.staging_format() !=
        ::tpu_sync::proto::STAGING_FORMAT_UNSPECIFIED) {
      opts.staging_formats[tensor_idx] = tensor.staging_format();
    }
    if (host_plan.role() == ::tpu_sync::proto::PLAN_ROLE_SEND) {
      for (const ::tpu_sync::proto::CopyOp& op : tensor.ops()) {
        if (op.src_host() != host_plan.host_id()) {
          continue;
        }
        if (op.src_local_shard_idx() < 0) {
          return absl::InvalidArgumentError(absl::StrCat(
              "HostTransferPlan tensor ", tensor_idx,
              " has negative src_local_shard_idx ", op.src_local_shard_idx()));
        }
        const uint32_t slot = static_cast<uint32_t>(op.src_local_shard_idx());
        if (seen_slots.emplace(std::make_pair(tensor_idx, slot), slot).second) {
          opts.selected_shards->push_back({.tensor_index = tensor_idx,
                                           .device_slot = slot,
                                           .staging_slot = slot});
        }
      }
    } else {
      for (const ::tpu_sync::proto::CopyOp& op : tensor.ops()) {
        for (const ::tpu_sync::proto::DstTarget& target : op.dst_targets()) {
          if (target.host() != host_plan.host_id()) {
            continue;
          }
          if (target.local_shard_indices().empty()) {
            return absl::InvalidArgumentError(
                absl::StrCat("HostTransferPlan tensor ", tensor_idx,
                             " has empty local_shard_indices for host ",
                             host_plan.host_id()));
          }
          if (target.local_shard_indices(0) < 0) {
            return absl::InvalidArgumentError(
                absl::StrCat("HostTransferPlan tensor ", tensor_idx,
                             " has negative primary local_shard_idx ",
                             target.local_shard_indices(0)));
          }
          const uint32_t primary_slot =
              static_cast<uint32_t>(target.local_shard_indices(0));
          for (int32_t raw_slot : target.local_shard_indices()) {
            if (raw_slot < 0) {
              return absl::InvalidArgumentError(
                  absl::StrCat("HostTransferPlan tensor ", tensor_idx,
                               " has negative local_shard_idx ", raw_slot));
            }
            const uint32_t slot = static_cast<uint32_t>(raw_slot);
            auto [it, inserted] = seen_slots.emplace(
                std::make_pair(tensor_idx, slot), primary_slot);
            if (!inserted) {
              if (it->second != primary_slot) {
                return absl::InvalidArgumentError(absl::StrCat(
                    "HostTransferPlan tensor ", tensor_idx, " slot ", slot,
                    " has inconsistent primary staging slots ", it->second,
                    " vs ", primary_slot));
              }
              continue;
            }
            opts.selected_shards->push_back({.tensor_index = tensor_idx,
                                             .device_slot = slot,
                                             .staging_slot = primary_slot});
          }
        }
      }
    }
  }
  return opts;
}

absl::StatusOr<std::shared_ptr<PjRtHostStagingStore>>
PjRtHostStagingStore::Create(const DeviceWeightBuffers& template_buffers) {
  if (template_buffers.shards.empty() || template_buffers.shards[0].empty()) {
    return absl::InvalidArgumentError(
        "PjRtHostStagingStore::Create requires at least one tensor and one "
        "local shard");
  }
  const size_t num_buffers = template_buffers.shards.size();
  const size_t num_shards = template_buffers.shards[0].size();
  std::vector<std::vector<size_t>> slot_byte_sizes(
      num_buffers, std::vector<size_t>(num_shards, 0));
  std::vector<std::vector<xla::PjRtDevice*>> slot_devices(
      num_buffers, std::vector<xla::PjRtDevice*>(num_shards, nullptr));

  // Validate all template shards before allocating any host memory.
  for (size_t t = 0; t < num_buffers; ++t) {
    if (template_buffers.shards[t].size() != num_shards) {
      return absl::InvalidArgumentError(
          absl::StrCat("tensor ", t, " has ", template_buffers.shards[t].size(),
                       " local shards, expected ", num_shards));
    }
    for (size_t s = 0; s < num_shards; ++s) {
      const raiden::RaidenBufferHandle& handle = template_buffers.shards[t][s];
      ABSL_ASSIGN_OR_RETURN(
          int64_t logical_bytes,
          ValidateRawBufferAndLogicalBytes(
              handle, ShardLabel(t, static_cast<uint32_t>(s))));
      slot_byte_sizes[t][s] = static_cast<size_t>(logical_bytes);
      slot_devices[t][s] = handle.device;
    }
  }

  auto allocator_pool = std::make_shared<AllocatorPool>();
  // Keeps |allocator_pool| alive until after |alloc_owner| releases its
  // mapping, independent of base/derived member destruction order.
  struct PoolBackedOwner {
    std::shared_ptr<AllocatorPool> pool;
    std::shared_ptr<void> alloc_owner;
  };
  std::vector<std::vector<BufferSlot>> buffers(
      num_buffers, std::vector<BufferSlot>(num_shards));
  for (size_t t = 0; t < num_buffers; ++t) {
    for (size_t s = 0; s < num_shards; ++s) {
      const size_t bytes = slot_byte_sizes[t][s];
      if (bytes == 0) {
        continue;
      }
      ABSL_ASSIGN_OR_RETURN(
          tpu_raiden::HostBufferAllocation alloc,
          allocator_pool->Allocate(bytes, slot_devices[t][s]));
      std::memset(alloc.ptr, 0, bytes);
      auto owner = std::make_shared<PoolBackedOwner>(PoolBackedOwner{
          .pool = allocator_pool, .alloc_owner = std::move(alloc.owner)});
      buffers[t][s] = BufferSlot{
          .data = absl::MakeSpan(alloc.ptr, bytes),
          .owner = std::move(owner),
      };
    }
  }

  return std::shared_ptr<PjRtHostStagingStore>(
      new PjRtHostStagingStore(std::move(buffers), std::move(slot_byte_sizes),
                               std::move(allocator_pool)));
}

PjRtHostStagingStore::PjRtHostStagingStore(
    std::vector<std::vector<BufferSlot>> buffers,
    std::vector<std::vector<size_t>> slot_byte_sizes,
    std::shared_ptr<AllocatorPool> allocator_pool)
    : HostStagingStore(std::move(buffers)),
      slot_byte_sizes_(std::move(slot_byte_sizes)),
      allocator_pool_(std::move(allocator_pool)) {}

PjRtHostStagingStore::~PjRtHostStagingStore() { ReleaseDeviceBindings(); }

absl::StatusOr<std::vector<PjRtHostStagingStore::PreparedShard>>
PjRtHostStagingStore::ValidateAndPrepareShards(
    DeviceWeightBuffers& buffers, const DeviceTransferOptions& options) const {
  const size_t num_buffers = slot_byte_sizes_.size();
  const size_t num_shards = this->num_shards();
  if (buffers.shards.size() != num_buffers) {
    return absl::InvalidArgumentError(
        absl::StrCat("DeviceWeightBuffers has ", buffers.shards.size(),
                     " tensors, expected ", num_buffers));
  }
  for (size_t t = 0; t < num_buffers; ++t) {
    if (buffers.shards[t].size() != num_shards) {
      return absl::InvalidArgumentError(
          absl::StrCat("tensor ", t, " has ", buffers.shards[t].size(),
                       " local shards, expected ", num_shards));
    }
  }
  if (!options.staging_formats.empty() &&
      options.staging_formats.size() != num_buffers) {
    return absl::InvalidArgumentError(
        absl::StrCat("staging_formats size ", options.staging_formats.size(),
                     " does not match tensor count ", num_buffers));
  }

  ABSL_ASSIGN_OR_RETURN(
      std::vector<DeviceTransferOptions::SelectedShard> selected,
      ResolveSelectedShards(slot_byte_sizes_, num_shards, options));

  std::vector<PreparedShard> prepared;
  prepared.reserve(selected.size());
  for (const DeviceTransferOptions::SelectedShard& entry : selected) {
    const uint32_t staging_slot = entry.staging_slot;
    const size_t expected_slot_bytes =
        slot_byte_sizes_[entry.tensor_index][staging_slot];
    const std::string label = ShardLabel(entry.tensor_index, entry.device_slot);
    raiden::RaidenBufferHandle& handle =
        buffers.shards[entry.tensor_index][entry.device_slot];
    ABSL_ASSIGN_OR_RETURN(int64_t logical_bytes,
                          ValidateRawBufferAndLogicalBytes(handle, label));
    if (static_cast<size_t>(logical_bytes) != expected_slot_bytes) {
      return absl::InvalidArgumentError(absl::StrCat(
          label, ": device shard byte size ", logical_bytes,
          " does not match host staging slot size ", expected_slot_bytes));
    }
    if (expected_slot_bytes == 0) {
      continue;
    }
    const xla::Shape& shape = handle.shape;
    if (!shape.has_layout()) {
      return absl::InvalidArgumentError(absl::StrCat(
          label, ": device shape ", shape.ToString(), " has no layout"));
    }
    const xla::Layout& layout = shape.layout();
    if (const std::string problem =
            ValidateLayout(layout, shape.dimensions().size());
        !problem.empty()) {
      return absl::InvalidArgumentError(
          absl::StrCat(label, ": device shape ",
                       shape.ToString(/*print_layout=*/true), " ", problem));
    }
    const bool is_tiled = !layout.tiles().empty();
    if (!is_tiled && !xla::LayoutUtil::IsMonotonicWithDim0Major(layout)) {
      return absl::UnimplementedError(absl::StrCat(
          label, ": untiled device layout ",
          shape.ToString(/*print_layout=*/true), " is not row-major"));
    }
    int64_t copy_bytes = logical_bytes;
    if (is_tiled) {
      ABSL_ASSIGN_OR_RETURN(copy_bytes, ComputeTiledBytes(shape, label));
    }
    const size_t on_device_bytes = handle.GetOnDeviceSizeInBytes();
    if (on_device_bytes < static_cast<size_t>(copy_bytes)) {
      return absl::InvalidArgumentError(absl::StrCat(
          label, ": device shape ", shape.ToString(/*print_layout=*/true),
          " has ", on_device_bytes, " bytes on device, fewer than ", copy_bytes,
          " required for copy"));
    }

    const ::tpu_sync::proto::StagingFormat fmt =
        options.staging_formats.empty()
            ? ::tpu_sync::proto::STAGING_FORMAT_ROW_MAJOR_LOGICAL
            : options.staging_formats[entry.tensor_index];
    const bool pass_through_tiled =
        fmt == ::tpu_sync::proto::STAGING_FORMAT_DEVICE_TILED && is_tiled &&
        copy_bytes == logical_bytes;

    std::optional<int> numa_node;
    if (handle.device != nullptr) {
      const int node = tpu_raiden::GetPjRtDeviceNumaNode(handle.device);
      if (node >= 0) {
        numa_node = node;
      }
    }

    prepared.push_back(PreparedShard{
        .tensor_index = entry.tensor_index,
        .slot = entry.device_slot,
        .staging_slot = staging_slot,
        .handle = std::move(handle),
        .needs_tile_convert = is_tiled && !pass_through_tiled,
        .copy_bytes = copy_bytes,
        .numa_node = numa_node,
        .name = label,
    });
  }

  // Verify identical physical shapes across local replicas sharing a staging
  // slot when using STAGING_FORMAT_DEVICE_TILED pass-through.
  if (!options.staging_formats.empty()) {
    absl::flat_hash_map<std::pair<size_t, uint32_t>, const xla::Shape*>
        tiled_replica_shapes;
    for (const PreparedShard& shard : prepared) {
      if (options.staging_formats[shard.tensor_index] !=
          ::tpu_sync::proto::STAGING_FORMAT_DEVICE_TILED) {
        continue;
      }
      auto [it, inserted] = tiled_replica_shapes.emplace(
          std::make_pair(shard.tensor_index, shard.staging_slot),
          &shard.handle.shape);
      if (!inserted && *it->second != shard.handle.shape) {
        return absl::InvalidArgumentError(absl::StrCat(
            shard.name,
            ": StagingFormat::kTiled requires identical physical device "
            "layouts across local replicas; got ",
            shard.handle.shape.ToString(/*print_layout=*/true), " vs ",
            it->second->ToString(/*print_layout=*/true)));
      }
    }
  }

  return prepared;
}

absl::Status PjRtHostStagingStore::BindWeights(
    DeviceWeightBuffers buffers, const DeviceTransferOptions& options) {
  {
    absl::MutexLock lock(bridge_mu_);
    if (stopped_) {
      return absl::FailedPreconditionError(
          "WeightTransferEngine has been shut down");
    }
  }

  // Validate outside |bridge_mu_| so rejected |buffers| are destroyed unlocked.
  ABSL_ASSIGN_OR_RETURN(std::vector<PreparedShard> prepared,
                        ValidateAndPrepareShards(buffers, options));

  auto next = std::make_shared<BoundTargets>();
  next->owner = std::move(buffers.owner);
  next->shards = std::move(prepared);

  std::shared_ptr<const BoundTargets> old;
  {
    absl::MutexLock lock(bridge_mu_);
    if (stopped_) {
      return absl::FailedPreconditionError(
          "WeightTransferEngine has been shut down");
    }
    old = std::move(bound_weights_);
    bound_weights_ = std::move(next);
  }
  // |old| (or |next| on shutdown race) is destroyed outside |bridge_mu_|.
  return absl::OkStatus();
}

void PjRtHostStagingStore::UnbindWeights() {
  std::shared_ptr<const BoundTargets> old;
  {
    absl::MutexLock lock(bridge_mu_);
    old = std::move(bound_weights_);
  }
}

void PjRtHostStagingStore::ReleaseDeviceBindings() {
  std::shared_ptr<const BoundTargets> old;
  {
    absl::MutexLock lock(bridge_mu_);
    stopped_ = true;
    old = std::move(bound_weights_);
  }
  // |old| is destroyed outside |bridge_mu_|.
}

absl::Status PjRtHostStagingStore::StageWeights(uint64_t /*uuid*/) {
  std::shared_ptr<const BoundTargets> sources;
  {
    absl::MutexLock lock(bridge_mu_);
    if (stopped_) {
      return absl::FailedPreconditionError(
          "WeightTransferEngine has been shut down");
    }
    if (bound_weights_ == nullptr) {
      return absl::FailedPreconditionError(
          "No weights bound on PjRtHostStagingStore");
    }
    sources = bound_weights_;
  }

  const size_t num_buffers = this->num_buffers();
  std::vector<absl::Span<uint8_t>> dst_spans;
  dst_spans.reserve(sources->shards.size());
  absl::flat_hash_set<std::pair<size_t, uint32_t>> seen_staging_slots;
  for (const PreparedShard& shard : sources->shards) {
    if (!seen_staging_slots.emplace(shard.tensor_index, shard.staging_slot)
             .second) {
      return absl::InvalidArgumentError(
          absl::StrCat(shard.name, ": duplicate target staging slot ",
                       shard.staging_slot, " in StageWeights"));
    }
    ABSL_ASSIGN_OR_RETURN(
        absl::Span<uint8_t> dst,
        GetMutableBuffer(shard.tensor_index, shard.staging_slot));
    dst_spans.push_back(dst);
  }

  struct TensorSyncState {
    std::vector<std::atomic<size_t>> remaining;
    std::vector<std::atomic<bool>> failed;
    explicit TensorSyncState(size_t n) : remaining(n), failed(n) {
      for (size_t i = 0; i < n; ++i) {
        remaining[i].store(0, std::memory_order_relaxed);
        failed[i].store(false, std::memory_order_relaxed);
      }
    }
    absl::Status FinishShard(size_t tensor_idx, absl::Status status,
                             HostStagingStore& staging) {
      if (!status.ok()) {
        failed[tensor_idx].store(true, std::memory_order_release);
      }
      if (remaining[tensor_idx].fetch_sub(1, std::memory_order_acq_rel) == 1 &&
          !failed[tensor_idx].load(std::memory_order_acquire)) {
        absl::Status mark_status = staging.MarkReady(tensor_idx);
        if (!mark_status.ok() && status.ok()) {
          return mark_status;
        }
      }
      return status;
    }
  };

  auto sync_state = std::make_shared<TensorSyncState>(num_buffers);
  for (const PreparedShard& shard : sources->shards) {
    sync_state->remaining[shard.tensor_index].fetch_add(
        1, std::memory_order_relaxed);
  }
  for (size_t t = 0; t < num_buffers; ++t) {
    if (sync_state->remaining[t].load(std::memory_order_relaxed) == 0) {
      ABSL_RETURN_IF_ERROR(MarkReady(t));
    }
  }

  std::vector<tsl::Future<>> copies;
  copies.reserve(sources->shards.size());
  for (size_t i = 0; i < sources->shards.size(); ++i) {
    const PreparedShard& shard = sources->shards[i];
    uint8_t* const staging_ptr = dst_spans[i].data();
    const bool needs_detile = shard.needs_tile_convert;

    tpu_raiden::HostBufferAllocation scratch;
    if (needs_detile) {
      absl::StatusOr<tpu_raiden::HostBufferAllocation> alloc =
          allocator_pool_->Allocate(static_cast<size_t>(shard.copy_bytes),
                                    shard.handle.device);
      if (!alloc.ok()) {
        copies.push_back(sync_state->FinishShard(
            shard.tensor_index,
            WithPrefix(alloc.status(),
                       absl::StrCat(shard.name, ": tiled scratch buffer")),
            *this));
        continue;
      }
      scratch = *std::move(alloc);
    }

    uint8_t* const copy_dst = needs_detile ? scratch.ptr : staging_ptr;
    absl::StatusOr<raiden::PjRtCopyFuture> copy = raiden::IssueD2hShard(
        WithUnownedHolds(shard.handle),
        {raiden::D2hCopy{
            .dst = copy_dst, .src_off = 0, .size = shard.copy_bytes}});
    if (!copy.ok()) {
      copies.push_back(sync_state->FinishShard(
          shard.tensor_index,
          WithPrefix(copy.status(), absl::StrCat(shard.name, ": D2H")), *this));
      continue;
    }

    auto [promise, future] = tsl::MakePromise();
    copy->OnReady([promise = std::move(promise), staging_ptr, needs_detile,
                   scratch = std::move(scratch), shape = shard.handle.shape,
                   numa_node = shard.numa_node, name = shard.name,
                   tensor_idx = shard.tensor_index, sync_state,
                   this](absl::StatusOr<raiden::BufferHolders> done) mutable {
      absl::Status status =
          WithPrefix(done.status(), absl::StrCat(name, ": D2H"));
      if (status.ok() && needs_detile) {
        status = WithPrefix(DetileBuffer(scratch.ptr, staging_ptr, shape,
                                         shape.layout(), numa_node),
                            absl::StrCat(name, ": de-tile"));
      }
      scratch = {};
      promise.Set(
          sync_state->FinishShard(tensor_idx, std::move(status), *this));
    });
    copies.push_back(std::move(future));
  }

  // Wait for every issued D2H copy (and de-tile) before returning so |sources|
  // handles and owner outlive all in-flight DMA.
  return tsl::JoinFutures(copies).Await();
}

absl::Status PjRtHostStagingStore::InstallWeights(uint64_t /*uuid*/) {
  std::shared_ptr<const BoundTargets> targets;
  {
    absl::MutexLock lock(bridge_mu_);
    if (stopped_) {
      return absl::FailedPreconditionError(
          "WeightTransferEngine has been shut down");
    }
    if (bound_weights_ == nullptr) {
      return absl::FailedPreconditionError(
          "No weights bound on PjRtHostStagingStore");
    }
    targets = bound_weights_;
  }

  // Share one tiled scratch buffer across local replicas reading the same
  // (tensor_index, staging_slot) with equal physical xla::Shape.
  struct TiledScratchEntry {
    const xla::Shape* shape = nullptr;
    tpu_raiden::HostBufferAllocation scratch;
  };
  absl::flat_hash_map<std::pair<size_t, uint32_t>,
                      std::vector<TiledScratchEntry>>
      tiled_scratches;

  std::vector<tsl::Future<>> copies;
  copies.reserve(targets->shards.size());
  for (const PreparedShard& target : targets->shards) {
    absl::StatusOr<absl::Span<const uint8_t>> src =
        GetBuffer(target.tensor_index, target.staging_slot);
    if (!src.ok()) {
      copies.push_back(WithPrefix(src.status(), target.name));
      continue;
    }
    const uint8_t* copy_src = src->data();
    std::shared_ptr<void> scratch_owner;

    if (target.needs_tile_convert) {
      const xla::Shape& shape = target.handle.shape;
      std::vector<TiledScratchEntry>& entries =
          tiled_scratches[{target.tensor_index, target.staging_slot}];
      TiledScratchEntry* match = nullptr;
      for (TiledScratchEntry& entry : entries) {
        if (*entry.shape == shape) {
          match = &entry;
          break;
        }
      }
      if (match == nullptr) {
        absl::StatusOr<tpu_raiden::HostBufferAllocation> scratch =
            allocator_pool_->Allocate(static_cast<size_t>(target.copy_bytes),
                                      target.handle.device);
        if (!scratch.ok()) {
          copies.push_back(
              WithPrefix(scratch.status(),
                         absl::StrCat(target.name, ": tiled scratch buffer")));
          continue;
        }
        absl::Status tile_status = TileBuffer(src->data(), scratch->ptr, shape,
                                              shape.layout(), target.numa_node);
        if (!tile_status.ok()) {
          copies.push_back(
              WithPrefix(tile_status, absl::StrCat(target.name, ": tile")));
          continue;
        }
        entries.push_back(
            TiledScratchEntry{.shape = &shape, .scratch = *std::move(scratch)});
        match = &entries.back();
      }
      copy_src = match->scratch.ptr;
      scratch_owner = match->scratch.owner;
    }

    absl::StatusOr<raiden::PjRtCopyFuture> copy = raiden::IssueH2dShard(
        WithUnownedHolds(target.handle),
        {raiden::H2dCopy{
            .src = copy_src, .dst_off = 0, .size = target.copy_bytes}});
    if (!copy.ok()) {
      copies.push_back(
          WithPrefix(copy.status(), absl::StrCat(target.name, ": H2D")));
      continue;
    }
    auto [promise, future] = tsl::MakePromise();
    copy->OnReady(
        [promise = std::move(promise), scratch_owner = std::move(scratch_owner),
         name =
             target.name](absl::StatusOr<raiden::BufferHolders> done) mutable {
          scratch_owner.reset();
          promise.Set(WithPrefix(done.status(), absl::StrCat(name, ": H2D")));
        });
    copies.push_back(std::move(future));
  }

  // Wait for every H2D copy to complete before releasing |targets| (and its
  // handles/owner) and before returning (which unpins host staging).
  return tsl::JoinFutures(copies).Await();
}

}  // namespace tpu_raiden::weight_sync

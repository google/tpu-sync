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

#include "tpu_sync/weight_sync/weight_synchronizer_base.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>  // NOLINT(build/c++11)
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <future>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/base/optimization.h"
#include "absl/base/thread_annotations.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/flags/flag.h"
#include "absl/functional/any_invocable.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/log/vlog_is_on.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "grpcpp/channel.h"
#include "peregrine/src/api/v1/rate_limiter.h"
#include "xla/future.h"
#include "xla/layout.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/primitive_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/xla_data.pb.h"
#include "tpu_sync/common/cancel_scope.h"
#include "tpu_sync/common/control_pipe/control_pipe_types.h"
#include "tpu_sync/common/control_pipe/grpc_control_pipe.h"
#include "tpu_sync/common/trace.h"
#include "tpu_sync/core/host_memory_allocator.h"
#include "tpu_sync/core/numa_thread_pool.h"
#include "tpu_sync/core/raiden_manager_base.h"
#include "tpu_sync/core/raiden_transfer_endpoint.h"
#include "tpu_sync/core/raw_transfer_core.h"
#include "tpu_sync/core/staging_arena.h"
#include "tpu_sync/core/tpu_utils.h"
#include "tpu_sync/rpc/raiden_service.pb.h"
#include "tpu_sync/telemetry/metrics_api.h"
#include "tpu_sync/telemetry/metrics_backend.h"
#include "tpu_sync/transport/block_transport_delegate.h"
#include "tpu_sync/transport/buffer_push_task.h"
#include "tpu_sync/transport/transfer_session.h"
#include "tpu_sync/weight_sync/delta/segment_format.h"
#include "tpu_sync/weight_sync/delta/segment_reader.h"
#include "tpu_sync/weight_sync/delta/tiling/tiled_index_mapper.h"
#include "tpu_sync/weight_sync/shard_push_entry.h"
#include "tpu_sync/weight_sync/tiling_utils.h"
#include "tpu_sync/weight_sync/weight_receive_session.h"
#include "tpu_sync/weight_sync/weight_synchronizer_listener.h"
#include "tpu_sync/weight_sync/weight_transfer_spec.h"
#include "tpu_sync/weight_sync/weight_version.h"

ABSL_FLAG(size_t, raiden_weight_sync_host_buffer_scratchpad_size, 256 * 1024,
          "Amount of scratchpad to allocate to host buffers for resharding "
          "pulls.");

namespace tpu_raiden {
namespace weight_sync {

namespace {
static std::atomic<size_t> global_allocated_host_dram_bytes_{0};

std::vector<transport::ShardInfo> BuildDefaultShards(size_t num_shards) {
  std::vector<transport::ShardInfo> shards;
  shards.reserve(num_shards);
  for (size_t sh = 0; sh < num_shards; ++sh) {
    shards.push_back({.local_index = static_cast<int>(sh),
                      .global_index = static_cast<int64_t>(sh),
                      .numa_node = -1});
  }
  return shards;
}

// Bound of the reuse cache of the client that creates PSP-TCP key-exchange
// channels. An evicted channel is created again on the next lookup; the
// cost of a bound that is too small is re-created channels, not failures.
// TODO(justinlu): Provisional; derive it from a production fan-out figure.
constexpr size_t kMaxCachedPeerControlChannels = 1024;

std::unique_ptr<GrpcControlPipeClient> CreatePeregrineChannelClient() {
  ControlPipeConfig config;
  config.backend_type = ControlPipeBackendType::kGrpc;
  config.max_cached_grpc_stubs = kMaxCachedPeerControlChannels;
  return std::make_unique<GrpcControlPipeClient>(config);
}

// Returns the data-plane peers |entry| pushes to: dst_peers when non-empty,
// otherwise the deprecated dst_peer when set.
std::vector<std::string> PushEntryPeers(
    const tpu_sync::rpc::ShardPushEntryProto& entry) {
  std::vector<std::string> peers;
  if (!entry.dst_peers().empty()) {
    peers.assign(entry.dst_peers().begin(), entry.dst_peers().end());
  } else if (!entry.dst_peer().empty()) {
    peers.push_back(entry.dst_peer());
  }
  return peers;
}

// Returns `s` with `prefix` prepended to its message, keeping its code.
absl::Status PrefixStatus(absl::string_view prefix, const absl::Status& s) {
  return absl::Status(s.code(), absl::StrCat(prefix, s.message()));
}
}  // namespace

WeightSynchronizerBase::WeightSynchronizerBase(
    const std::vector<std::vector<raiden::RaidenBufferHandle>>& layer_buffers,
    std::optional<int> local_port, int parallelism,
    std::optional<std::string> bind_ip, std::vector<std::string> layer_names,
    bool auto_h2d, size_t num_patch_layers)
    : tpu_raiden::RaidenManagerBase(
          layer_buffers.size() + num_patch_layers,
          raiden::DetectShards(layer_buffers),
          layer_buffers.empty() ? 0
                                : layer_buffers[0][0].GetOnDeviceSizeInBytes(),
          local_port, parallelism, bind_ip,
          raiden::DetectNumaNodes(layer_buffers), GetLocalHostNicAddresses(),
          /*socket_only_transport=*/true),
      auto_h2d_(auto_h2d),
      peregrine_channel_client_(
          psp_tcp_required() ? CreatePeregrineChannelClient() : nullptr),
      push_pool_(std::make_unique<tpu_raiden::NumaThreadPool>(
          std::max(parallelism_, 4))),
      shard_pool_(std::make_unique<tpu_raiden::NumaThreadPool>(
          std::max<size_t>(num_shards_, 1))) {
  const absl::Status timeout_status =
      SetAcceptedReadStallTimeout(kAcceptedReadStallTimeout);
  DCHECK_OK(timeout_status);
  num_weight_layers_ = layer_buffers.size();
  if (layer_names.empty()) {
    layer_names_.reserve(num_layers_);
    for (size_t i = 0; i < num_weight_layers_; ++i) {
      layer_names_.push_back(absl::StrCat("weights_", i));
    }
  } else {
    layer_names_ = std::move(layer_names);
  }
  for (size_t i = 0; i < num_patch_layers; ++i) {
    layer_names_.push_back(absl::StrCat("delta_patch_", i));
  }
}

absl::Status WeightSynchronizerBase::InitDeviceBuffers(
    const std::vector<std::vector<raiden::RaidenBufferHandle>>& layer_buffers,
    const std::optional<std::vector<const uint8_t*>>& external_host_ptrs,
    std::optional<int> listener_port, const DeltaSyncOptions& delta) {
  if (num_layers_ == 0 || num_shards_ == 0) {
    return absl::OkStatus();
  }

  const auto& first_handle = layer_buffers[0][0];
  physical_size_ = first_handle.GetOnDeviceSizeInBytes();

  if (!first_handle.is_common_buffer && first_handle.c_hold) {
    c_api_ = first_handle.c_hold->c_api;
    extension_ = first_handle.c_hold->extension;
  }

  shard_factor_ = 1;
  major_dim_size_ = 1;

  xla::PjRtClient* client = nullptr;
  if (first_handle.buffer) {
    client = const_cast<xla::PjRtClient*>(first_handle.buffer->client());
  } else if (first_handle.device) {
    client = const_cast<xla::PjRtClient*>(first_handle.device->client());
  }

  const char* disable_dma_map_env = std::getenv("TPU_RAIDEN_DISABLE_HOST_DMA_MAP");
  const bool disable_dma_map =
      disable_dma_map_env != nullptr && disable_dma_map_env[0] == '1';
  if (client && !disable_dma_map) {
    auto alloc = HostMemoryAllocator::Create(client);
    if (alloc.ok()) {
      host_allocator_ = *std::move(alloc);
    }
  }
  HostMemoryAllocator* host_allocator = host_allocator_.get();

  size_t shard_idx = 0;
  std::vector<LayerInfoBase> layers;
  layers.reserve(num_layers_);
  std::vector<std::vector<raiden::BufferHoldAndAlias>> holds;
  holds.reserve(num_weight_layers_);

  for (size_t layer_idx = 0; layer_idx < num_weight_layers_; ++layer_idx) {
    const auto& dst_buffers = layer_buffers[layer_idx];
    if (dst_buffers.size() != num_shards_) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Number of shards mismatch across layers during weight sync init: "
          "layer ",
          layer_idx, " has ", dst_buffers.size(), " shards, expected ",
          num_shards_));
    }

    LayerInfoBase layer_info;
    layer_info.shards.reserve(num_shards_);
    std::vector<raiden::BufferHoldAndAlias> hold_info;
    hold_info.reserve(num_shards_);

    for (size_t i = 0; i < num_shards_; ++i) {
      const auto& dst_buffer = dst_buffers[i];
      ShardBufferInfoBase shard_info;
      shard_info.device = dst_buffer.device;

      shard_info.device_size = dst_buffer.GetOnDeviceSizeInBytes();

      size_t alloc_size =
          shard_info.device_size +
          absl::GetFlag(FLAGS_raiden_weight_sync_host_buffer_scratchpad_size);
      if (external_host_ptrs.has_value()) {
        if (shard_idx >= external_host_ptrs->size()) {
          return absl::InvalidArgumentError(
              absl::StrCat("External host pointers size mismatch: got ",
                           external_host_ptrs->size(), " pointers for ",
                           num_weight_layers_ * num_shards_, " shards"));
        }
        shard_info.host_ptr = (*external_host_ptrs)[shard_idx];
        shard_info.host_size = alloc_size;
        shard_idx++;
      } else {
        if (alloc_size > 0) {
          if (host_allocator && dst_buffer.device) {
            auto alloc = host_allocator->AllocateDmaMappedForDevice(
                alloc_size, dst_buffer.device);
            if (alloc.ok()) {
              shard_info.host_ptr = (*alloc).ptr;
              shard_info.host_size = alloc_size;
              shard_info.host_owner = (*alloc).owner;
            }
          }
          if (shard_info.host_ptr == nullptr) {
            void* ptr = nullptr;
            if (posix_memalign(&ptr, 64, alloc_size) != 0) {
              return absl::ResourceExhaustedError(
                  absl::StrCat("Failed to allocate ", alloc_size,
                               " byte host weights buffer for layer ",
                               layer_idx, " shard ", i));
            }
            std::memset(ptr, 0, alloc_size);
            shard_info.owned_host_buffer =
                std::unique_ptr<uint8_t[], void (*)(void*)>(
                    static_cast<uint8_t*>(ptr), [](void* p) { free(p); });
            shard_info.host_ptr = shard_info.owned_host_buffer.get();
            shard_info.host_size = alloc_size;
          }
        }
      }

      const xla::Layout* xla_layout = nullptr;
      if (dst_buffer.shape.has_layout()) {
        xla_layout = &dst_buffer.shape.layout();
      }
      if (xla_layout && !xla_layout->tiles().empty()) {
        int64_t itemsize = xla::ShapeUtil::ByteSizeOfPrimitiveType(
            dst_buffer.shape.element_type());
        size_t physical_bytes =
            tpu_raiden::weight_sync::GetTiledBufferElements(dst_buffer.shape) *
            itemsize;
        if (physical_bytes > 0) {
          shard_info.tiled_size = physical_bytes;
        }
      }

      hold_info.push_back(dst_buffer);
      layer_info.shards.push_back(std::move(shard_info));
    }
    layers.push_back(std::move(layer_info));
    holds.push_back(std::move(hold_info));
  }
  ABSL_RETURN_IF_ERROR(InitDeltaLayers(layer_buffers, delta, layers));
  {
    absl::MutexLock lock(buffer_holds_mu_);
    buffer_holds_ = std::move(holds);
  }
  layers_ =
      StagingArena(std::move(layers),
                   host_allocator ? MakeHostBufferAllocator(host_allocator)
                                  : MakeDefaultHostBufferAllocator());

  FinishInit(listener_port);
  return absl::OkStatus();
}

WeightSynchronizerBase::WeightSynchronizerBase(
    size_t num_layers, size_t num_shards,
    const std::vector<size_t>& slice_byte_sizes, std::optional<int> local_port,
    int parallelism, std::optional<std::string> bind_ip,
    std::vector<std::string> layer_names, bool auto_h2d,
    std::vector<int> numa_nodes, std::vector<HostNicAddress> host_nics,
    std::vector<transport::ShardInfo> shards)
    : tpu_raiden::RaidenManagerBase(
          num_layers,
          shards.size() == num_shards ? std::move(shards)
                                      : BuildDefaultShards(num_shards),
          slice_byte_sizes.empty() ? 0 : slice_byte_sizes[0], local_port,
          parallelism, bind_ip, std::move(numa_nodes), std::move(host_nics),
          /*socket_only_transport=*/true),
      auto_h2d_(auto_h2d),
      peregrine_channel_client_(
          psp_tcp_required() ? CreatePeregrineChannelClient() : nullptr),
      push_pool_(std::make_unique<tpu_raiden::NumaThreadPool>(
          std::max(parallelism_, 4))),
      shard_pool_(std::make_unique<tpu_raiden::NumaThreadPool>(
          std::max<size_t>(num_shards_, 1))) {
  const absl::Status timeout_status =
      SetAcceptedReadStallTimeout(kAcceptedReadStallTimeout);
  DCHECK_OK(timeout_status);
  if (layer_names.empty()) {
    layer_names_.reserve(num_layers_);
    for (size_t i = 0; i < num_layers_; ++i) {
      layer_names_.push_back(absl::StrCat("weights_", i));
    }
  } else {
    layer_names_ = std::move(layer_names);
  }
  num_weight_layers_ = num_layers_;
}

absl::Status WeightSynchronizerBase::InitHostBuffers(
    const std::vector<size_t>& slice_byte_sizes,
    std::optional<int> listener_port) {
  physical_size_ = slice_byte_size_;
  shard_factor_ = 1;
  major_dim_size_ = 1;

  std::vector<LayerInfoBase> layers;
  layers.reserve(num_layers_);
  for (size_t layer_idx = 0; layer_idx < num_layers_; ++layer_idx) {
    size_t current_slice_byte_size = (layer_idx < slice_byte_sizes.size())
                                         ? slice_byte_sizes[layer_idx]
                                         : slice_byte_size_;
    LayerInfoBase layer_info;
    layer_info.shards.reserve(num_shards_);

    for (size_t i = 0; i < num_shards_; ++i) {
      ShardBufferInfoBase shard_info;
      shard_info.device_size = current_slice_byte_size;

      size_t alloc_size =
          current_slice_byte_size +
          absl::GetFlag(FLAGS_raiden_weight_sync_host_buffer_scratchpad_size);
      void* ptr = nullptr;
      if (alloc_size > 0) {
        if (posix_memalign(&ptr, 64, alloc_size) != 0) {
          return absl::ResourceExhaustedError(absl::StrCat(
              "Failed to allocate ", alloc_size,
              " byte host weights buffer for layer ", layer_idx, " shard ", i));
        }
        std::memset(ptr, 0, alloc_size);
      }
      shard_info.owned_host_buffer =
          std::unique_ptr<uint8_t[], void (*)(void*)>(
              static_cast<uint8_t*>(ptr), [](void* p) { free(p); });
      shard_info.host_ptr = shard_info.owned_host_buffer.get();
      shard_info.host_size = alloc_size;

      layer_info.shards.push_back(std::move(shard_info));
    }
    layers.push_back(std::move(layer_info));
  }
  layers_ = StagingArena(std::move(layers), MakeDefaultHostBufferAllocator());

  FinishInit(listener_port);
  return absl::OkStatus();
}

void WeightSynchronizerBase::FinishInit(std::optional<int> listener_port) {
  if (listener_port) {
    listener_ =
        std::make_unique<WeightSynchronizerListener>(this, *listener_port);
  }
  if (auto_h2d_) {
    h2d_pool_ =
        std::make_unique<tpu_raiden::NumaThreadPool>(std::max(parallelism_, 4));
  }

  tiled_scratchpads_.reserve(num_shards_);
  for (size_t i = 0; i < num_shards_; ++i) {
    tiled_scratchpads_.push_back(std::make_unique<ShardScratchpad>());
  }
  ClearExplicitD2hState();
  {
    absl::MutexLock lock(staging_state_mu_);
    staging_generation_.assign(num_layers_, 0);
    staging_device_layout_.assign(num_layers_, false);
  }

  size_t init_host_bytes = 0;
  for (size_t i = 0; i < layers_.size(); ++i) {
    for (const auto& shard : layers_[i].shards) {
      init_host_bytes += shard.host_size;
    }
  }
  if (init_host_bytes > 0) {
    UpdateAllocatedOccupancyMetric(init_host_bytes);
  }
}

absl::StatusOr<std::unique_ptr<WeightSynchronizerBase>>
WeightSynchronizerBase::Create(
    const std::vector<std::vector<raiden::RaidenBufferHandle>>& layer_buffers,
    std::optional<int> local_port,
    std::optional<std::vector<const uint8_t*>> external_host_ptrs,
    bool unsafe_skip_buffer_lock, int parallelism,
    std::optional<int> listener_port, std::optional<std::string> bind_ip,
    std::vector<std::string> layer_names, bool auto_h2d) {
  // The constructor sizes the synchronizer from layer_buffers[0][0], so every
  // layer must have at least one shard before it runs.
  for (size_t layer_idx = 0; layer_idx < layer_buffers.size(); ++layer_idx) {
    if (layer_buffers[layer_idx].empty()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "WeightSynchronizerBase::Create: layer ", layer_idx,
          " has no shards; every layer needs at least one device buffer"));
    }
  }
  auto ws = absl::WrapUnique(new WeightSynchronizerBase(
      layer_buffers, local_port, parallelism, std::move(bind_ip),
      std::move(layer_names), auto_h2d));
  ABSL_RETURN_IF_ERROR(
      ws->InitDeviceBuffers(layer_buffers, external_host_ptrs, listener_port));
  return ws;
}

absl::StatusOr<std::unique_ptr<WeightSynchronizerBase>>
WeightSynchronizerBase::CreateWithDelta(
    const std::vector<std::vector<raiden::RaidenBufferHandle>>& layer_buffers,
    const DeltaSyncOptions& delta, std::optional<int> local_port,
    bool unsafe_skip_buffer_lock, int parallelism,
    std::optional<int> listener_port, std::optional<std::string> bind_ip,
    std::vector<std::string> layer_names, bool auto_h2d) {
  if (layer_buffers.empty()) {
    return absl::InvalidArgumentError(
        "WeightSynchronizerBase::CreateWithDelta: no layers");
  }
  for (size_t layer_idx = 0; layer_idx < layer_buffers.size(); ++layer_idx) {
    if (layer_buffers[layer_idx].empty()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "WeightSynchronizerBase::CreateWithDelta: layer ", layer_idx,
          " has no shards; every layer needs at least one device buffer"));
    }
  }
  if (!layer_names.empty() && layer_names.size() != layer_buffers.size()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "WeightSynchronizerBase::CreateWithDelta: ", layer_names.size(),
        " layer names for ", layer_buffers.size(), " weight layers"));
  }
  if (delta.layers.size() > layer_buffers.size()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "WeightSynchronizerBase::CreateWithDelta: ", delta.layers.size(),
        " delta layers exceed ", layer_buffers.size(), " weight layers"));
  }
  auto ws = absl::WrapUnique(new WeightSynchronizerBase(
      layer_buffers, local_port, parallelism, std::move(bind_ip),
      std::move(layer_names), auto_h2d, delta.layers.size()));
  ABSL_RETURN_IF_ERROR(ws->InitDeviceBuffers(
      layer_buffers, /*external_host_ptrs=*/std::nullopt, listener_port,
      delta));
  return ws;
}

absl::Status WeightSynchronizerBase::InitDeltaLayers(
    const std::vector<std::vector<raiden::RaidenBufferHandle>>& layer_buffers,
    const DeltaSyncOptions& delta, std::vector<LayerInfoBase>& layers) {
  delta_layers_.reserve(delta.layers.size());
  for (size_t k = 0; k < delta.layers.size(); ++k) {
    const DeltaLayerOptions& options = delta.layers[k];
    const size_t weight_layer_idx = options.weight_layer_idx;
    const std::string context =
        absl::StrCat("delta sync of weight layer ", weight_layer_idx, ": ");
    if (weight_layer_idx >= num_weight_layers_ ||
        (k > 0 && weight_layer_idx <= delta.layers[k - 1].weight_layer_idx)) {
      return absl::InvalidArgumentError(absl::StrCat(
          context, "layers must be below ", num_weight_layers_,
          " and in strictly ascending order"));
    }
    if (options.patch_capacity == 0) {
      return absl::InvalidArgumentError(
          absl::StrCat(context, "patch_capacity must be positive"));
    }
    if (options.shard_boxes.size() != num_shards_) {
      return absl::InvalidArgumentError(
          absl::StrCat(context, options.shard_boxes.size(), " shard boxes for ",
                       num_shards_, " shards"));
    }
    if (options.global_dimensions.empty() ||
        options.global_dimensions.size() !=
            options.sender_shards_per_dimension.size()) {
      return absl::InvalidArgumentError(absl::StrCat(
          context, "global_dimensions (rank ", options.global_dimensions.size(),
          ") and sender_shards_per_dimension (rank ",
          options.sender_shards_per_dimension.size(),
          ") must be non-empty and have the same rank"));
    }
    uint64_t source_elements = 1;
    for (size_t d = 0; d < options.global_dimensions.size(); ++d) {
      const int64_t dim = options.global_dimensions[d];
      const int64_t shards = options.sender_shards_per_dimension[d];
      if (dim <= 0 || shards <= 0 || dim % shards != 0) {
        return absl::InvalidArgumentError(absl::StrCat(
            context, "dimension ", d, " of size ", dim,
            " is not evenly divisible into ", shards, " sender shards"));
      }
      const uint64_t shard_dim = static_cast<uint64_t>(dim / shards);
      if (source_elements > std::numeric_limits<uint64_t>::max() / shard_dim) {
        return absl::InvalidArgumentError(
            absl::StrCat(context, "sender shard element count overflows "
                         "uint64_t"));
      }
      source_elements *= shard_dim;
    }

    uint32_t element_size = 0;
    std::vector<DeltaShardPlan> shard_plans(num_shards_);
    LayerInfoBase layer_info;
    layer_info.shards.reserve(num_shards_);
    for (size_t i = 0; i < num_shards_; ++i) {
      const xla::Shape& shape = layer_buffers[weight_layer_idx][i].shape;
      const delta::tiling::ElementBox& box = options.shard_boxes[i];
      if (!shape.IsArrayExcludingBuffer()) {
        return absl::InvalidArgumentError(
            absl::StrCat(context, "shard ", i, " shape is not an array"));
      }
      const xla::PrimitiveType element_type = shape.element_type();
      if (xla::primitive_util::IsSubByteNonPredType(element_type) ||
          xla::primitive_util::IsF6Type(element_type) ||
          xla::primitive_util::StorageBitWidth(element_type) < 8 ||
          xla::primitive_util::StorageBitWidth(element_type) % 8 != 0) {
        return absl::InvalidArgumentError(absl::StrCat(
            context, "shard ", i, " element type ",
            xla::primitive_util::LowercasePrimitiveTypeName(element_type),
            " is not byte-sized"));
      }
      const int64_t elem_bytes =
          xla::primitive_util::StorageBitWidth(element_type) / 8;
      if (elem_bytes != 1 && elem_bytes != 2) {
        return absl::InvalidArgumentError(absl::StrCat(
            context,
            "only layers with 1-byte or 2-byte elements can be delta-encoded, "
            "got ",
            elem_bytes, " bytes"));
      }
      if (element_size == 0) {
        element_size = static_cast<uint32_t>(elem_bytes);
      } else if (element_size != static_cast<uint32_t>(elem_bytes)) {
        return absl::InvalidArgumentError(
            absl::StrCat(context, "shard ", i, " has ", elem_bytes,
                         "-byte elements, differing from previous shard's ",
                         element_size, "-byte elements"));
      }
      if (!std::equal(box.size.begin(), box.size.end(),
                      shape.dimensions().begin(), shape.dimensions().end())) {
        return absl::InvalidArgumentError(absl::StrCat(
            context, "shard ", i, " box size [", absl::StrJoin(box.size, ","),
            "] differs from the device buffer's shape [",
            absl::StrJoin(shape.dimensions(), ","), "]"));
      }
      absl::StatusOr<std::vector<delta::tiling::ElementBox>> source_boxes =
          delta::tiling::SourceBoxesOfPatchSegments(
              options.global_dimensions, options.sender_shards_per_dimension,
              box);
      if (!source_boxes.ok()) {
        return absl::InvalidArgumentError(absl::StrCat(
            context, "shard ", i, ": ", source_boxes.status().message()));
      }
      shard_plans[i].destination_box = box;
      shard_plans[i].source_boxes = *std::move(source_boxes);
    }
    absl::StatusOr<delta::SegmentLayout> segment_layout =
        delta::SegmentLayout::Create(source_elements, element_size,
                                     options.patch_capacity);
    if (!segment_layout.ok()) {
      return absl::InvalidArgumentError(
          absl::StrCat(context, segment_layout.status().message()));
    }
    static_assert(sizeof(size_t) >= sizeof(uint64_t),
                  "segment byte sizes require 64-bit size_t");
    const size_t seg_bytes = segment_layout->total_words() * sizeof(uint32_t);

    for (size_t i = 0; i < num_shards_; ++i) {
      // The whole buffer is the "device size", so that a relay, which sends
      // device-size shards, forwards every segment.
      const size_t num_segments = shard_plans[i].source_boxes.size();
      if (num_segments > std::numeric_limits<size_t>::max() / seg_bytes) {
        return absl::ResourceExhaustedError(absl::StrCat(
            context, "patch buffer size overflows size_t for shard ", i));
      }
      const size_t buffer_bytes = num_segments * seg_bytes;
      void* ptr = nullptr;
      if (posix_memalign(&ptr, 64, buffer_bytes) != 0) {
        return absl::ResourceExhaustedError(
            absl::StrCat(context, "failed to allocate ", buffer_bytes,
                         " byte patch buffer for shard ", i));
      }
      // Zeroed words are not a valid segment, so a patch layer that was never
      // received is rejected.
      std::memset(ptr, 0, buffer_bytes);
      ShardBufferInfoBase shard_info;
      shard_info.owned_host_buffer =
          std::unique_ptr<uint8_t[], void (*)(void*)>(
              static_cast<uint8_t*>(ptr), [](void* p) { free(p); });
      shard_info.host_ptr = shard_info.owned_host_buffer.get();
      shard_info.host_size = buffer_bytes;
      shard_info.device_size = buffer_bytes;
      layer_info.shards.push_back(std::move(shard_info));
    }
    layers.push_back(std::move(layer_info));
    delta_layers_.push_back(DeltaPatchLayer{
        .weight_layer_idx = weight_layer_idx,
        .patch_layer_idx = num_weight_layers_ + k,
        .segment_layout = *segment_layout,
        .global_dimensions = options.global_dimensions,
        .shards = std::move(shard_plans),
    });
  }
  return absl::OkStatus();
}

std::vector<DeltaPatchLayerInfo> WeightSynchronizerBase::delta_patch_layers()
    const {
  std::vector<DeltaPatchLayerInfo> infos;
  infos.reserve(delta_layers_.size());
  for (const DeltaPatchLayer& patch : delta_layers_) {
    DeltaPatchLayerInfo info;
    info.patch_layer_idx = patch.patch_layer_idx;
    info.weight_layer_idx = patch.weight_layer_idx;
    info.patch_capacity = patch.segment_layout.capacity();
    info.segment_words = patch.segment_layout.total_words();
    for (const DeltaShardPlan& shard : patch.shards) {
      info.segments_per_shard.push_back(shard.source_boxes.size());
    }
    infos.push_back(std::move(info));
  }
  return infos;
}

uint64_t WeightSynchronizerBase::StagingGeneration(size_t layer_idx) const {
  absl::MutexLock lock(staging_state_mu_);
  return layer_idx < staging_generation_.size() ? staging_generation_[layer_idx]
                                                : 0;
}

bool WeightSynchronizerBase::StagingHoldsDeviceLayout(size_t layer_idx) const {
  absl::MutexLock lock(staging_state_mu_);
  return layer_idx < staging_device_layout_.size() &&
         staging_device_layout_[layer_idx];
}

void WeightSynchronizerBase::SetStagingGeneration(
    absl::Span<const size_t> layers, uint64_t generation) {
  absl::MutexLock lock(staging_state_mu_);
  for (size_t layer_idx : layers) {
    if (layer_idx < num_weight_layers_) {
      staging_generation_[layer_idx] = generation;
    }
  }
}

void WeightSynchronizerBase::SetStagingDeviceLayout(size_t layer_idx,
                                                    bool device_layout) {
  absl::MutexLock lock(staging_state_mu_);
  if (layer_idx < staging_device_layout_.size()) {
    staging_device_layout_[layer_idx] = device_layout;
  }
}

absl::StatusOr<std::unique_ptr<WeightSynchronizerBase>>
WeightSynchronizerBase::Create(
    size_t num_layers, size_t num_shards, size_t slice_byte_size,
    std::optional<int> local_port, std::optional<int> host_blocks_to_allocate,
    int parallelism, std::optional<int> listener_port,
    std::optional<std::string> bind_ip, std::vector<std::string> layer_names,
    bool auto_h2d) {
  return Create(num_layers, num_shards,
                std::vector<size_t>(num_layers, slice_byte_size), local_port,
                host_blocks_to_allocate, parallelism, listener_port,
                std::move(bind_ip), std::move(layer_names), auto_h2d);
}

absl::StatusOr<std::unique_ptr<WeightSynchronizerBase>>
WeightSynchronizerBase::Create(
    size_t num_layers, size_t num_shards, std::vector<size_t> slice_byte_sizes,
    std::optional<int> local_port, std::optional<int> host_blocks_to_allocate,
    int parallelism, std::optional<int> listener_port,
    std::optional<std::string> bind_ip, std::vector<std::string> layer_names,
    bool auto_h2d, std::vector<int> numa_nodes,
    std::vector<HostNicAddress> host_nics,
    std::vector<transport::ShardInfo> shards) {
  auto ws = absl::WrapUnique(new WeightSynchronizerBase(
      num_layers, num_shards, slice_byte_sizes, local_port, parallelism,
      std::move(bind_ip), std::move(layer_names), auto_h2d,
      std::move(numa_nodes), std::move(host_nics), std::move(shards)));
  ABSL_RETURN_IF_ERROR(ws->InitHostBuffers(slice_byte_sizes, listener_port));
  return ws;
}

std::optional<int> WeightSynchronizerBase::listener_port() const {
  if (listener_) {
    return listener_->listener_port();
  }
  return std::nullopt;
}

bool WeightSynchronizerBase::is_listener_active() const {
  if (listener_) {
    return listener_->is_active();
  }
  return false;
}

std::vector<RaidenTransferEndpoint>
WeightSynchronizerBase::get_local_endpoints() const {
  const int port = local_port().value_or(0);
  std::vector<RaidenTransferEndpoint> eps;
  for (const std::string& ip : local_ips()) {
    std::string ep = absl::StrContains(ip, ':')
                         ? absl::StrCat("[", ip, "]:", port)
                         : absl::StrCat(ip, ":", port);
    std::vector<int64_t> local_shards = shards_for_local_ip(ip);
    std::vector<int64_t> shards;
    shards.reserve(local_shards.size());
    for (int64_t local_sh : local_shards) {
      if (local_sh >= 0 &&
          static_cast<size_t>(local_sh) < global_shard_indices_.size()) {
        shards.push_back(global_shard_indices_[local_sh]);
      } else {
        shards.push_back(local_sh);
      }
    }
    eps.push_back(RaidenTransferEndpoint{std::move(ep), std::move(shards)});
  }
  return eps;
}

WeightSynchronizerBase::~WeightSynchronizerBase() {
  // The listener's gRPC server dispatches into the transport-owned
  // PeregrineService, so it must be fully stopped before the transport is
  // destroyed. Both steps stay ahead of member destruction. The transport
  // keeps delivering receive callbacks during the listener shutdown, which
  // waits for in-flight handlers without a time limit; see
  // weight_synchronizer_listener.h.
  listener_.reset();
  {
    absl::MutexLock lock(receive_state_mu_);
    if (active_receive_uuid_ != 0) {
      auto it = receives_.find(active_receive_uuid_);
      DCHECK(it != receives_.end());
      if (it != receives_.end()) {
        FailActiveLocked(
            it->second,
            absl::CancelledError("WeightSynchronizerBase shutting down"),
            /*retired=*/nullptr);
      }
    }
  }
  StopTransportServer();
  {
    // Destroy sessions after releasing receive_state_mu_.
    absl::flat_hash_map<uint64_t, ReceiveEntry> dropped_receives;
    absl::MutexLock lock(receive_state_mu_);
    DCHECK_EQ(active_read_pins_, 0);
    dropped_receives = std::exchange(receives_, {});
    staged_version_.reset();
    pinned_version_.reset();
    live_receive_uuids_.clear();
    finished_receive_uuids_.clear();
    active_receive_uuid_ = 0;
    receive_event_signal_->Notify();
  }
  {
    absl::MutexLock op_lock(d2h_op_mu_);
    WaitForInFlightD2h();
  }
  h2d_pool_.reset();
  shard_pool_.reset();
  push_pool_.reset();
  for (auto& sp : tiled_scratchpads_) {
    if (sp) {
      absl::MutexLock lock(sp->mu);
      if (sp->in_flight_future.IsValid()) {
        (void)sp->in_flight_future.Await();
      }
    }
  }
  size_t instance_bytes =
      allocated_host_dram_bytes_.exchange(0, std::memory_order_relaxed);
  if (instance_bytes > 0) {
    size_t prev_total = global_allocated_host_dram_bytes_.fetch_sub(
        instance_bytes, std::memory_order_relaxed);
    size_t total =
        (prev_total >= instance_bytes) ? (prev_total - instance_bytes) : 0;
    telemetry::RaidenMetricStore::GetGlobalMetricStore().SetGauge(
        telemetry::metric_names::kWeightSyncBufferAllocatedBytes, {},
        static_cast<double>(total));
  }
}

size_t WeightSynchronizerBase::GetPipelineGroupSize() const {
  if (pipeline_group_size_override_.has_value()) {
    return *pipeline_group_size_override_;
  }
  const char* env_val = std::getenv("RAIDEN_WEIGHT_SYNC_PIPELINE_GROUP_SIZE");
  if (env_val != nullptr) {
    int parsed_val = 0;
    if (absl::SimpleAtoi(env_val, &parsed_val) && parsed_val >= 0) {
      return static_cast<size_t>(parsed_val);
    }
  }
  return 1;
}

absl::StatusOr<uint8_t*> WeightSynchronizerBase::AcquireTiledScratchpadLocked(
    ShardScratchpad& sp, size_t required_bytes, const xla::PjRtDevice* device) {
  if (sp.in_flight_future.IsValid()) {
    TF_RETURN_IF_ERROR(sp.in_flight_future.Await());
  }
  if (sp.capacity < required_bytes) {
    const size_t old_capacity = sp.capacity;
    sp.ptr = nullptr;
    sp.owner.reset();
    sp.owned_buffer.reset();
    if (host_allocator_ && device) {
      auto alloc =
          host_allocator_->AllocateDmaMappedForDevice(required_bytes, device);
      if (alloc.ok()) {
        sp.ptr = (*alloc).ptr;
        sp.owner = (*alloc).owner;
        sp.capacity = required_bytes;
      }
    }
    if (sp.ptr == nullptr) {
      void* raw_ptr = nullptr;
      if (posix_memalign(&raw_ptr, 64, required_bytes) != 0) {
        return absl::ResourceExhaustedError(
            "Failed to allocate host tiled scratch buffer");
      }
      std::memset(raw_ptr, 0, required_bytes);
      sp.owned_buffer = std::unique_ptr<uint8_t[], void (*)(void*)>(
          static_cast<uint8_t*>(raw_ptr), [](void* p) { free(p); });
      sp.ptr = sp.owned_buffer.get();
      sp.capacity = required_bytes;
    }
    if (required_bytes > old_capacity) {
      UpdateAllocatedOccupancyMetric(required_bytes - old_capacity);
    }
  }
  return sp.ptr;
}

void WeightSynchronizerBase::UpdateAllocatedOccupancyMetric(size_t delta) {
  allocated_host_dram_bytes_ += delta;
  size_t total = global_allocated_host_dram_bytes_.fetch_add(
                     delta, std::memory_order_relaxed) +
                 delta;
  telemetry::RaidenMetricStore::GetGlobalMetricStore().SetGauge(
      telemetry::metric_names::kWeightSyncBufferAllocatedBytes, {},
      static_cast<double>(total));
}

std::vector<bool> WeightSynchronizerBase::GetActiveSkipTiling(uint64_t uuid) {
  absl::MutexLock lock(skip_tiling_mu_);
  if (uuid != 0) {
    auto it = uuid_to_skip_tiling_.find(uuid);
    if (it != uuid_to_skip_tiling_.end() && !it->second.empty()) {
      return it->second;
    }
  }
  if (!latest_skip_tiling_.empty()) {
    return latest_skip_tiling_;
  }
  return std::vector<bool>(num_layers_, false);
}

namespace {

bool HasTiledLayout(const xla::Shape& shape) {
  return shape.has_layout() && !shape.layout().tiles().empty();
}

// Joins `futures` and keeps `hold` (including c_hold, common_hold, and
// common_raw_buffer) alive only until `futures` settle, dropping `hold`
// strictly before the returned status-only future resolves.
xla::Future<> ReleaseBufferHoldOnCompletion(std::vector<xla::Future<>> futures,
                                            raiden::BufferHoldAndAlias hold) {
  xla::Future<> join_future = xla::JoinFutures(absl::MakeSpan(futures));
  if (!join_future.IsValid()) {
    return xla::Future<>(absl::OkStatus());
  }
  auto [promise, done] = xla::MakePromise();
  auto shared_hold =
      std::make_shared<raiden::BufferHoldAndAlias>(std::move(hold));
  std::move(join_future)
      .OnReady(
          [promise = std::move(promise),
           shared_hold = std::move(shared_hold)](absl::Status status) mutable {
            shared_hold.reset();
            promise.Set(std::move(status));
          });
  return done;
}

std::vector<bool> ExtractRequestSkipTiling(
    size_t num_layers, const tpu_sync::rpc::StartTransferRequest& request) {
  std::vector<bool> skip(num_layers, false);
  for (const auto& [layer_idx, skip_val] : request.skip_tiling()) {
    if (layer_idx >= 0 && static_cast<size_t>(layer_idx) < num_layers) {
      skip[layer_idx] = skip_val;
    }
  }
  return skip;
}

// Returns `copy` with `on_success` run once it completes successfully. When
// `copy` completes through its xla::Future (every copy issued by this file),
// `on_success` runs before the returned future becomes ready, so a caller that
// awaits the result observes everything `on_success` did. A failed copy skips
// `on_success`.
raiden::PjRtCopyFuture RunOnCopySuccess(raiden::PjRtCopyFuture copy,
                                        absl::AnyInvocable<void()> on_success) {
  if (!copy.IsValid()) {
    // Nothing in flight, e.g. no device buffers: the copy is already done.
    on_success();
    return copy;
  }
  if (copy.future.IsValid()) {
    auto [promise, done] = xla::MakePromise();
    std::move(copy.future)
        .OnReady([promise = std::move(promise),
                  on_success = std::move(on_success)](absl::Status s) mutable {
          if (s.ok()) on_success();
          promise.Set(std::move(s));
        });
    copy.future = std::move(done);
    return copy;
  }
  // PjRt-event-only completion: `on_success` runs from the event callback.
  copy.OnReady(
      [on_success = std::move(on_success)](
          const absl::StatusOr<raiden::BufferHolders>& result) mutable {
        if (result.ok()) on_success();
      });
  return copy;
}

void UpdateAtomicMax(std::atomic<int64_t>& target, int64_t value) {
  int64_t prev = target.load(std::memory_order_relaxed);
  while (value > prev &&
         !target.compare_exchange_weak(prev, value,
                                       std::memory_order_relaxed)) {
  }
}

// Inspects the 64-byte RDLT header at `ptr` (covering a fixed-size segment of
// `seg_bytes` bytes) and returns the active prefix length
// `(16 + num_pages + entry_count) * 4` bytes if the header is well-formed,
// matches `expected_uuid`, and (when provided) matches `expected_layout`.
// Returns std::nullopt on any mismatch or malformed header so callers safely
// fall back to sending the full buffer.
std::optional<size_t> ActiveSegmentBytes(
    const uint8_t* ptr, size_t seg_bytes, uint64_t expected_uuid,
    const delta::SegmentLayout* expected_layout = nullptr) {
  constexpr size_t kHeaderBytes = delta::kSegmentHeaderWords * sizeof(uint32_t);
  if (ptr == nullptr || seg_bytes < kHeaderBytes ||
      (seg_bytes % sizeof(uint32_t)) != 0) {
    return std::nullopt;
  }
  uint32_t header[delta::kSegmentHeaderWords];
  std::memcpy(header, ptr, sizeof(header));
  if (header[delta::kHeaderWordMagic] != delta::kSegmentMagic ||
      header[delta::kHeaderWordFormatVersion] != delta::kSegmentFormatVersion) {
    return std::nullopt;
  }
  const uint64_t new_gen =
      static_cast<uint64_t>(header[delta::kHeaderWordNewGeneration]) |
      (static_cast<uint64_t>(header[delta::kHeaderWordNewGeneration + 1])
       << 32);
  if (new_gen != expected_uuid) {
    return std::nullopt;
  }
  const uint32_t element_size = header[delta::kHeaderWordElementSize];
  if (element_size != 1 && element_size != 2) {
    return std::nullopt;
  }
  const uint32_t status = header[delta::kHeaderWordStatus];
  if (status > static_cast<uint32_t>(delta::SegmentStatus::kNoBase)) {
    return std::nullopt;
  }
  const uint32_t capacity = header[delta::kHeaderWordCapacity];
  const uint32_t entry_count = header[delta::kHeaderWordEntryCount];
  const uint32_t num_pages = header[delta::kHeaderWordNumPages];
  if (num_pages == 0 || entry_count > capacity ||
      (status != static_cast<uint32_t>(delta::SegmentStatus::kOk) &&
       entry_count != 0)) {
    return std::nullopt;
  }
  if (expected_layout != nullptr &&
      (element_size != expected_layout->element_size() ||
       capacity != expected_layout->capacity() ||
       num_pages != expected_layout->num_pages())) {
    return std::nullopt;
  }
  const uint64_t total_words =
      static_cast<uint64_t>(delta::kSegmentHeaderWords) + num_pages + capacity;
  if (total_words * sizeof(uint32_t) != seg_bytes) {
    return std::nullopt;
  }
  const uint64_t active_words =
      static_cast<uint64_t>(delta::kSegmentHeaderWords) + num_pages +
      entry_count;
  return static_cast<size_t>(active_words * sizeof(uint32_t));
}

}  // namespace

void WeightSynchronizerBase::ClearExplicitD2hState() {
  absl::MutexLock lock(explicit_d2h_mu_);
  explicit_d2h_ready_.assign(num_layers_, xla::Future<>());
  explicit_d2h_skip_tiling_.assign(num_layers_, std::nullopt);
}

void WeightSynchronizerBase::ClearExplicitD2hLayer(size_t layer_idx) {
  absl::MutexLock lock(explicit_d2h_mu_);
  if (layer_idx < explicit_d2h_ready_.size()) {
    explicit_d2h_ready_[layer_idx] = xla::Future<>();
  }
  if (layer_idx < explicit_d2h_skip_tiling_.size()) {
    explicit_d2h_skip_tiling_[layer_idx] = std::nullopt;
  }
}

void WeightSynchronizerBase::TrackInFlightD2h(xla::Future<> future) {
  if (!future.IsValid()) return;
  absl::MutexLock lock(explicit_d2h_mu_);
  if (in_flight_d2h_.IsValid() && !in_flight_d2h_.IsReady()) {
    std::array<xla::Future<>, 2> both = {std::move(in_flight_d2h_),
                                         std::move(future)};
    in_flight_d2h_ = xla::JoinFutures(absl::MakeSpan(both));
  } else {
    in_flight_d2h_ = std::move(future);
  }
}

void WeightSynchronizerBase::WaitForInFlightD2h() const {
  xla::Future<> in_flight;
  {
    absl::MutexLock lock(explicit_d2h_mu_);
    in_flight = in_flight_d2h_;
  }
  if (in_flight.IsValid()) {
    (void)in_flight.Await();
  }
}

absl::Status WeightSynchronizerBase::CheckNoActiveH2hPushes(
    absl::string_view caller) const {
  absl::MutexLock lock(metrics_mu_);
  if (active_h2h_pushes_ == 0) return absl::OkStatus();
  return absl::FailedPreconditionError(absl::StrCat(
      "WeightSynchronizer cannot call ", caller, " while ", active_h2h_pushes_,
      " H2H transfer push(es) are reading host staging buffers "
      "(active_h2h_pushes=",
      active_h2h_pushes_,
      "); await the in-flight transfer before bind_weights()/d2h() for the "
      "next sync."));
}

xla::Future<> WeightSynchronizerBase::ExplicitD2hReadyFuture(
    size_t layer_idx) const {
  absl::MutexLock lock(explicit_d2h_mu_);
  if (layer_idx < explicit_d2h_ready_.size()) {
    return explicit_d2h_ready_[layer_idx];
  }
  return xla::Future<>();
}

absl::Status WeightSynchronizerBase::WaitForAllExplicitD2h() const {
  std::vector<xla::Future<>> ready_list;
  {
    absl::MutexLock lock(explicit_d2h_mu_);
    ready_list = explicit_d2h_ready_;
  }
  for (const xla::Future<>& ready : ready_list) {
    if (ready.IsValid()) {
      ABSL_RETURN_IF_ERROR(ready.Await());
    }
  }
  return absl::OkStatus();
}

namespace {

absl::Status ValidateLocalShardIndex(const tpu_raiden::StagingArena& layers,
                                     size_t layer_idx, size_t local_shard_idx) {
  if (layer_idx >= layers.size()) {
    return absl::OutOfRangeError(
        absl::StrCat("Host buffer index out of range: layer_idx=", layer_idx,
                     " (num_layers=", layers.size(),
                     "), local_shard_idx=", local_shard_idx));
  }
  if (local_shard_idx >= layers[layer_idx].shards.size()) {
    return absl::OutOfRangeError(
        absl::StrCat("Host buffer index out of range: layer_idx=", layer_idx,
                     ", local_shard_idx=", local_shard_idx,
                     " (num_shards=", layers[layer_idx].shards.size(), ")"));
  }
  return absl::OkStatus();
}

template <typename Byte>
xla::Future<absl::Span<Byte>> MakeLocalHostBufferFuture(
    const tpu_raiden::StagingArena& layers, size_t layer_idx,
    size_t local_shard_idx,
    absl::AnyInvocable<xla::Future<>() const> get_ready) {
  if (absl::Status status =
          ValidateLocalShardIndex(layers, layer_idx, local_shard_idx);
      !status.ok()) {
    return xla::Future<absl::Span<Byte>>(std::move(status));
  }
  const tpu_raiden::ShardBufferInfoBase& shard =
      layers[layer_idx].shards[local_shard_idx];
  if (shard.host_ptr == nullptr) {
    return xla::Future<absl::Span<Byte>>(absl::FailedPreconditionError(
        absl::StrCat("layer ", layer_idx, " local shard ", local_shard_idx,
                     " has no host buffer")));
  }
  absl::Span<Byte> span(const_cast<Byte*>(shard.host_ptr), shard.host_size);
  xla::Future<> ready = get_ready();
  if (!ready.IsValid()) {
    return xla::Future<absl::Span<Byte>>(span);
  }
  if (ready.IsReady()) {
    const absl::Status& status = ready.Await();
    return status.ok() ? xla::Future<absl::Span<Byte>>(span)
                       : xla::Future<absl::Span<Byte>>(status);
  }
  return ready.MapTo(span);
}

}  // namespace

xla::Future<absl::Span<const uint8_t>>
WeightSynchronizerBase::GetHostBufferWithLocalIndex(
    size_t layer_idx, size_t local_shard_idx) const {
  return MakeLocalHostBufferFuture<const uint8_t>(
      layers_, layer_idx, local_shard_idx,
      [this, layer_idx]() { return ExplicitD2hReadyFuture(layer_idx); });
}

xla::Future<absl::Span<uint8_t>>
WeightSynchronizerBase::GetHostBufferWithLocalIndex(size_t layer_idx,
                                                    size_t local_shard_idx) {
  // The span views manager-owned mutable staging memory.
  return MakeLocalHostBufferFuture<uint8_t>(
      layers_, layer_idx, local_shard_idx,
      [this, layer_idx]() { return ExplicitD2hReadyFuture(layer_idx); });
}

size_t WeightSynchronizerBase::LayerDeviceBytes(size_t layer_idx) const {
  // Patch layers have no device buffer.
  if (layer_idx >= num_weight_layers_) return 0;
  size_t bytes = 0;
  for (const auto& shard : layers_[layer_idx].shards) {
    bytes += shard.device_size;
  }
  return bytes;
}

absl::StatusOr<WeightSynchronizerBase::ShardScratchpad*>
WeightSynchronizerBase::GetTiledScratchpad(size_t shard_idx) {
  if (shard_idx >= tiled_scratchpads_.size() ||
      !tiled_scratchpads_[shard_idx]) {
    return absl::InternalError("Shard index out of range for scratchpad");
  }
  return tiled_scratchpads_[shard_idx].get();
}

absl::StatusOr<absl::Span<const uint8_t>>
WeightSynchronizerBase::TileShardLocked(
    size_t layer_idx, size_t shard_idx,
    const raiden::BufferHoldAndAlias& shard_hold, ShardScratchpad& sp) {
  const auto& shard_info = layers_[layer_idx].shards[shard_idx];
  const size_t logical_bytes =
      static_cast<size_t>(xla::ShapeUtil::ByteSizeOf(shard_hold.shape));
  if (logical_bytes > shard_info.host_size) {
    return absl::InternalError(absl::StrCat(
        "TileShard layer ", layer_idx, " shard ", shard_idx, ": logical size ",
        logical_bytes, " exceeds host staging buffer size ",
        shard_info.host_size));
  }
  if (logical_bytes > 0 && shard_info.host_ptr == nullptr) {
    return absl::InternalError(absl::StrCat(
        "TileShard layer ", layer_idx, " shard ", shard_idx,
        ": host staging buffer is null for ", logical_bytes, " logical bytes"));
  }
  const size_t physical_bytes =
      tpu_raiden::weight_sync::GetTiledBufferElements(shard_hold.shape) *
      xla::ShapeUtil::ByteSizeOfPrimitiveType(shard_hold.shape.element_type());
  ABSL_ASSIGN_OR_RETURN(
      uint8_t* tiled_buffer_ptr,
      AcquireTiledScratchpadLocked(sp, physical_bytes, shard_hold.device));
  if (tiled_buffer_ptr == nullptr) {
    return absl::InternalError("Tiled buffer pointer is null for tiled shape");
  }
  const absl::Time tile_start = absl::Now();
  ABSL_RETURN_IF_ERROR(tpu_raiden::weight_sync::TileBuffer(
      shard_info.host_ptr, tiled_buffer_ptr, shard_hold.shape,
      shard_hold.shape.layout(), shard_numa_node(shard_idx)));
  const double tile_time_ms =
      absl::ToDoubleMilliseconds(absl::Now() - tile_start);
  {
    absl::MutexLock metrics_lock(metrics_mu_);
    metrics_.last_tiling_time_ms =
        std::max(metrics_.last_tiling_time_ms, tile_time_ms);
    metrics_.total_tiling_time_ms += tile_time_ms;
    metrics_.last_tiled_bytes += physical_bytes;
    metrics_.total_tiled_bytes += physical_bytes;
  }
  return absl::Span<const uint8_t>(tiled_buffer_ptr, physical_bytes);
}

absl::StatusOr<xla::Future<raiden::BufferHolder>>
WeightSynchronizerBase::H2dShard(size_t layer_idx, size_t shard_idx,
                                 bool tile) {
  const auto& shard_info = layers_[layer_idx].shards[shard_idx];
  raiden::BufferHoldAndAlias shard_hold;
  {
    absl::MutexLock lock(buffer_holds_mu_);
    if (weights_unbound_) {
      return absl::FailedPreconditionError(
          "WeightSynchronizer device weights are unbound; call bind_weights() "
          "before H2d.");
    }
    if (layer_idx >= buffer_holds_.size() ||
        shard_idx >= buffer_holds_[layer_idx].size()) {
      return absl::InternalError(absl::StrCat("H2dShard index out of bounds: (",
                                              layer_idx, ", ", shard_idx, ")"));
    }
    shard_hold = buffer_holds_[layer_idx][shard_idx];
  }
  const bool is_tiled = tile && HasTiledLayout(shard_hold.shape);
  VLOG(1) << "[WeightSynchronizerBase] H2dLayer " << layer_idx << " shard "
          << shard_idx << " (layer: "
          << (layer_idx < layer_names_.size() ? layer_names_[layer_idx]
                                              : "unknown")
          << ", is_tiled=" << is_tiled << ", tile=" << tile
          << ", shape=" << shard_hold.shape.ToString()
          << ", size=" << shard_info.device_size << " bytes)";

  std::vector<xla::Future<>> shard_futures;
  if (is_tiled) {
    ABSL_ASSIGN_OR_RETURN(ShardScratchpad * sp, GetTiledScratchpad(shard_idx));
    absl::MutexLock lock(sp->mu);
    ABSL_ASSIGN_OR_RETURN(
        absl::Span<const uint8_t> tiled,
        TileShardLocked(layer_idx, shard_idx, shard_hold, *sp));
    // The scratchpad is reused once this copy completes; see
    // AcquireTiledScratchpadLocked().
    xla::Future<> future =
        shard_hold.CopyRawHostToDevice(tiled.data(), 0, tiled.size());
    sp->in_flight_future = future;
    shard_futures.push_back(std::move(future));
  } else {
    shard_futures.push_back(shard_hold.CopyRawHostToDevice(
        shard_info.host_ptr, 0, shard_info.device_size));
  }
  return raiden::CreateBufferFuture(std::move(shard_futures), shard_hold.c_hold,
                                    shard_hold.common_hold);
}

bool WeightSynchronizerBase::IsTilingSkipped(size_t layer_idx, uint64_t uuid) {
  const std::vector<bool> skip = GetActiveSkipTiling(uuid);
  return layer_idx < skip.size() && skip[layer_idx];
}

tpu_sync::rpc::HostTilingMode WeightSynchronizerBase::GetReceiverTiling(
    uint64_t uuid) {
  absl::MutexLock lock(skip_tiling_mu_);
  auto it = receiver_tiling_.find(uuid);
  return it == receiver_tiling_.end() ? tpu_sync::rpc::HOST_TILING_MODE_DEFERRED
                                      : it->second;
}

absl::Status WeightSynchronizerBase::TileLayer(size_t layer_idx,
                                               uint64_t uuid) {
  // Patch layers are used as received.
  if (layer_idx >= num_weight_layers_ || IsTilingSkipped(layer_idx, uuid)) {
    return absl::OkStatus();
  }
  {
    absl::MutexLock lock(buffer_holds_mu_);
    if (weights_unbound_) {
      return absl::FailedPreconditionError(
          "WeightSynchronizer device weights are unbound; call bind_weights() "
          "before TileLayer.");
    }
    if (buffer_holds_.empty()) {
      return absl::OkStatus();
    }
  }
  // Await: the receive coordinator issues this layer's H2D right after.
  return ForEachShardNumaLocal(
             *shard_pool_,
             [this, layer_idx](size_t i) -> xla::Future<> {
               raiden::BufferHoldAndAlias shard_hold;
               {
                 absl::MutexLock lock(buffer_holds_mu_);
                 if (weights_unbound_) {
                   return absl::FailedPreconditionError(
                       "WeightSynchronizer device weights are unbound; call "
                       "bind_weights() before TileLayer.");
                 }
                 if (layer_idx >= buffer_holds_.size() ||
                     i >= buffer_holds_[layer_idx].size()) {
                   return absl::OkStatus();
                 }
                 shard_hold = buffer_holds_[layer_idx][i];
               }
               if (!HasTiledLayout(shard_hold.shape)) return absl::OkStatus();
               const ShardBufferInfoBase& shard_info =
                   layers_[layer_idx].shards[i];
               const size_t physical_bytes =
                   tpu_raiden::weight_sync::GetTiledBufferElements(
                       shard_hold.shape) *
                   xla::ShapeUtil::ByteSizeOfPrimitiveType(
                       shard_hold.shape.element_type());
               const size_t logical_bytes = static_cast<size_t>(
                   xla::ShapeUtil::ByteSizeOf(shard_hold.shape));
               if (physical_bytes > shard_info.host_size) {
                 return absl::InternalError(
                     absl::StrCat("TileLayer layer ", layer_idx, " shard ", i,
                                  ": tiled size ", physical_bytes,
                                  " exceeds host staging buffer size ",
                                  shard_info.host_size));
               }
               if (logical_bytes > shard_info.host_size) {
                 return absl::InternalError(
                     absl::StrCat("TileLayer layer ", layer_idx, " shard ", i,
                                  ": logical size ", logical_bytes,
                                  " exceeds host staging buffer size ",
                                  shard_info.host_size));
               }
               if ((physical_bytes > 0 || logical_bytes > 0) &&
                   shard_info.host_ptr == nullptr) {
                 return absl::InternalError(
                     absl::StrCat("TileLayer layer ", layer_idx, " shard ", i,
                                  ": host staging buffer is null for ",
                                  physical_bytes, " tiled bytes"));
               }
               ABSL_ASSIGN_OR_RETURN(ShardScratchpad * sp,
                                     GetTiledScratchpad(i));
               absl::MutexLock lock(sp->mu);
               ABSL_ASSIGN_OR_RETURN(
                   absl::Span<const uint8_t> tiled,
                   TileShardLocked(layer_idx, i, shard_hold, *sp));
               DCHECK_LE(tiled.size(), shard_info.host_size);
               if (!tiled.empty()) {
                 std::memcpy(const_cast<uint8_t*>(shard_info.host_ptr),
                             tiled.data(), tiled.size());
               }
               return absl::OkStatus();
             })
      .Await();
}

void WeightSynchronizerBase::LayerTileReady::Set(absl::Status status) {
  absl::MutexLock lock(mu_);
  if (done_) return;
  status_ = std::move(status);
  done_ = true;
}

absl::Status WeightSynchronizerBase::LayerTileReady::Wait() {
  absl::MutexLock lock(mu_);
  while (!mu_.AwaitWithTimeout(absl::Condition(&done_), absl::Seconds(60))) {
    LOG(WARNING) << "Still waiting for a received layer to be ready on host";
  }
  return status_;
}

bool WeightSynchronizerBase::LayerTileReady::IsSet() {
  absl::MutexLock lock(mu_);
  return done_;
}

void WeightSynchronizerBase::SetLayerTileReady(
    size_t layer_idx, std::shared_ptr<LayerTileReady> ready) {
  if (layer_idx >= num_layers_) return;
  absl::MutexLock lock(tile_ready_mu_);
  layer_tile_ready_.resize(num_layers_);
  layer_tile_ready_[layer_idx] = std::move(ready);
}

void WeightSynchronizerBase::SetLayerPatchReady(
    size_t weight_layer_idx, std::shared_ptr<LayerTileReady> ready) {
  if (weight_layer_idx >= num_weight_layers_) return;
  absl::MutexLock lock(tile_ready_mu_);
  layer_patch_ready_.resize(num_weight_layers_);
  layer_patch_ready_[weight_layer_idx] = std::move(ready);
}

void WeightSynchronizerBase::MarkHostBufferUntiled() {
  absl::MutexLock lock(tile_ready_mu_);
  layer_tile_ready_.assign(num_layers_, nullptr);
  layer_patch_ready_.assign(num_weight_layers_, nullptr);
}

std::chrono::steady_clock::time_point
WeightSynchronizerBase::H2dRoundTracker::BeginLayer() {
  absl::MutexLock lock(mu_);
  const std::chrono::steady_clock::time_point now =
      std::chrono::steady_clock::now();
  if (!min_start_.has_value()) {
    min_start_ = now;
  }
  if (active_layers_ == 0) {
    active_window_start_ = now;
  }
  ++active_layers_;
  return now;
}

void WeightSynchronizerBase::H2dRoundTracker::EndLayer(
    std::chrono::steady_clock::time_point start_time) {
  absl::MutexLock lock(mu_);
  DCHECK_GT(active_layers_, 0u);
  const std::chrono::steady_clock::time_point now =
      std::chrono::steady_clock::now();
  DCHECK(now >= start_time);
  work_ += absl::FromChrono(now - start_time);
  max_end_ = now;
  --active_layers_;
  if (active_layers_ == 0) {
    DCHECK(now >= active_window_start_);
    active_ += absl::FromChrono(now - active_window_start_);
  }
}

WeightSynchronizerBase::H2dRoundSnapshot
WeightSynchronizerBase::H2dRoundTracker::Snapshot() const {
  absl::MutexLock lock(mu_);
  H2dRoundSnapshot snap;
  snap.active_ms = absl::ToDoubleMilliseconds(active_);
  snap.work_ms = absl::ToDoubleMilliseconds(work_);
  if (min_start_.has_value() && max_end_.has_value()) {
    snap.span_ms =
        absl::ToDoubleMilliseconds(absl::FromChrono(*max_end_ - *min_start_));
  }
  return snap;
}

WeightSynchronizerBase::LayerH2dSpan::LayerH2dSpan(
    std::shared_ptr<H2dRoundTracker> tracker, size_t num_shards)
    : tracker_(std::move(tracker)), remaining_(num_shards) {
  DCHECK(tracker_ != nullptr);
}

WeightSynchronizerBase::LayerH2dSpan::~LayerH2dSpan() {
  absl::MutexLock lock(mu_);
  FinishLocked();
}

void WeightSynchronizerBase::LayerH2dSpan::OnShardStart() {
  absl::MutexLock lock(mu_);
  if (!started_ && !finished_) {
    started_ = true;
    start_time_ = tracker_->BeginLayer();
  }
}

void WeightSynchronizerBase::LayerH2dSpan::OnShardDone() {
  absl::MutexLock lock(mu_);
  if (remaining_ > 0) --remaining_;
  if (remaining_ == 0) {
    FinishLocked();
  }
}

void WeightSynchronizerBase::LayerH2dSpan::FinishLocked() {
  if (finished_) return;
  finished_ = true;
  if (started_) {
    tracker_->EndLayer(start_time_);
  }
}

absl::StatusOr<xla::Future<raiden::BufferHolder>>
WeightSynchronizerBase::StartTimedH2dShard(
    size_t layer_idx, size_t shard_idx, bool tile,
    const std::shared_ptr<LayerH2dSpan>& layer_span) {
  DCHECK(layer_span != nullptr);
  layer_span->OnShardStart();
  absl::StatusOr<xla::Future<raiden::BufferHolder>> future =
      H2dShard(layer_idx, shard_idx, tile);
  if (!future.ok()) {
    layer_span->OnShardDone();
    return future.status();
  }
  auto [promise, timed_future] = xla::MakePromise<raiden::BufferHolder>();
  std::move(*future).OnReady(
      [promise = std::move(promise).ToShared(),
       layer_span](const absl::StatusOr<raiden::BufferHolder>& result) {
        layer_span->OnShardDone();
        promise->Set(result);
      });
  return std::move(timed_future);
}

absl::StatusOr<raiden::PjRtCopyFuture> WeightSynchronizerBase::H2dLayer(
    size_t layer_idx, bool tile, std::shared_ptr<H2dRoundTracker> h2d_tracker) {
  DCHECK(h2d_tracker != nullptr);
  {
    absl::MutexLock lock(buffer_holds_mu_);
    if (weights_unbound_) {
      return absl::FailedPreconditionError(
          "WeightSynchronizer device weights are unbound; call bind_weights() "
          "before H2d.");
    }
    if (buffer_holds_.empty() || layer_idx >= num_weight_layers_) {
      return raiden::PjRtCopyFuture(std::vector<raiden::BufferHolder>{});
    }
  }
  auto layer_span =
      std::make_shared<LayerH2dSpan>(std::move(h2d_tracker), num_shards_);
  return raiden::PjRtCopyFuture::FromFuture(
      ForEachShardNumaLocal<raiden::BufferHolder>(
          *shard_pool_,
          [this, layer_idx, tile, layer_span = std::move(layer_span)](
              size_t i) -> xla::Future<raiden::BufferHolder> {
            ABSL_ASSIGN_OR_RETURN(
                xla::Future<raiden::BufferHolder> future,
                StartTimedH2dShard(layer_idx, i, tile, layer_span));
            return future;
          }));
}

namespace {

size_t ResolveH2dChunkSize() {
  const char* raw = std::getenv("TPU_RAIDEN_H2D_CHUNK_SIZE");
  if (raw == nullptr || raw[0] == '\0') return 0;
  int64_t parsed = 0;
  if (!absl::SimpleAtoi(raw, &parsed) || parsed <= 0) {
    LOG(WARNING) << "Ignoring invalid TPU_RAIDEN_H2D_CHUNK_SIZE='" << raw
                 << "'; expected positive integer.";
    return 0;
  }
  return static_cast<size_t>(parsed);
}

}  // namespace

raiden::PjRtCopyFuture WeightSynchronizerBase::ScheduleH2dCopies(
    std::vector<bool> tile_layer,
    std::shared_ptr<H2dRoundTracker> h2d_tracker) {
  DCHECK_EQ(tile_layer.size(), num_weight_layers_);
  DCHECK(h2d_tracker != nullptr);
  using LayerCopies = xla::Future<std::vector<raiden::BufferHolder>>;
  auto layer_spans =
      std::make_shared<std::vector<std::shared_ptr<LayerH2dSpan>>>();
  layer_spans->reserve(num_weight_layers_);
  for (size_t layer_idx = 0; layer_idx < num_weight_layers_; ++layer_idx) {
    layer_spans->push_back(
        std::make_shared<LayerH2dSpan>(h2d_tracker, num_shards_));
  }
  const size_t h2d_chunk_size = ResolveH2dChunkSize();
  // Each shard has its own device and tiling scratchpad, so shards are tiled
  // and copied concurrently on their own NUMA node. Layers of a shard stay in
  // order because they share the scratchpad.
  return raiden::PjRtCopyFuture::FromFuture(
      ForEachShardNumaLocal<std::vector<raiden::BufferHolder>>(
          *shard_pool_,
          [this, h2d_chunk_size, tile_layer = std::move(tile_layer),
           layer_spans = std::move(layer_spans)](
              size_t shard_idx) -> LayerCopies {
            std::vector<xla::Future<raiden::BufferHolder>> pending;
            pending.reserve(h2d_chunk_size > 0
                                ? std::min(h2d_chunk_size, num_weight_layers_)
                                : num_weight_layers_);
            std::vector<raiden::BufferHolder> completed_holders;
            if (h2d_chunk_size > 0) {
              completed_holders.reserve(num_weight_layers_);
            }
            for (size_t layer_idx = 0; layer_idx < num_weight_layers_;
                 ++layer_idx) {
              absl::StatusOr<xla::Future<raiden::BufferHolder>> future =
                  StartTimedH2dShard(layer_idx, shard_idx,
                                     tile_layer[layer_idx],
                                     (*layer_spans)[layer_idx]);
              if (!future.ok()) {
                for (size_t skipped = layer_idx + 1;
                     skipped < num_weight_layers_; ++skipped) {
                  (*layer_spans)[skipped]->OnShardDone();
                }
                // Fail only once the copies already started for this shard
                // stop reading host staging.
                pending.push_back(
                    xla::Future<raiden::BufferHolder>(future.status()));
                break;
              }
              pending.push_back(*std::move(future));
              if (h2d_chunk_size > 0 && pending.size() >= h2d_chunk_size &&
                  layer_idx + 1 < num_weight_layers_) {
                absl::StatusOr<std::vector<raiden::BufferHolder>> chunk_res =
                    xla::JoinFutures(absl::MakeSpan(pending)).Await();
                if (!chunk_res.ok()) {
                  for (size_t skipped = layer_idx + 1;
                       skipped < num_weight_layers_; ++skipped) {
                    (*layer_spans)[skipped]->OnShardDone();
                  }
                  return LayerCopies(chunk_res.status());
                }
                for (auto& holder : *chunk_res) {
                  completed_holders.push_back(std::move(holder));
                }
                pending.clear();
              }
            }
            if (completed_holders.empty()) {
              return xla::JoinFutures(absl::MakeSpan(pending));
            }
            return xla::JoinFutures(absl::MakeSpan(pending))
                .Map([completed = std::move(completed_holders)](
                         std::vector<raiden::BufferHolder> tail) mutable {
                  completed.reserve(completed.size() + tail.size());
                  for (auto& holder : tail) {
                    completed.push_back(std::move(holder));
                  }
                  return std::move(completed);
                });
          }));
}

absl::StatusOr<std::vector<bool>> WeightSynchronizerBase::PrepareH2dTiling(
    uint64_t effective_uuid, const StagedVersion* absl_nullable staged) {
  std::vector<std::shared_ptr<LayerTileReady>> tile_ready;
  std::vector<std::shared_ptr<LayerTileReady>> patch_ready;
  bool any_in_place = false;
  std::vector<bool> tile_layer(num_weight_layers_, false);

  if (staged != nullptr) {
    switch (staged->host_tiling_mode) {
      case tpu_sync::rpc::HOST_TILING_MODE_DEFERRED:
        // BuildReceiveSpec() sizes skip_tiling to num_layers_.
        CHECK_EQ(staged->skip_tiling.size(), num_layers_);
        for (size_t layer_idx = 0; layer_idx < num_weight_layers_;
             ++layer_idx) {
          tile_layer[layer_idx] = !staged->skip_tiling[layer_idx];
        }
        break;
      case tpu_sync::rpc::HOST_TILING_MODE_PRE_TILED:
        break;
      default:
        return absl::InternalError(absl::StrCat(
            "unsupported host_tiling_mode=",
            tpu_sync::rpc::HostTilingMode_Name(staged->host_tiling_mode)));
    }
  } else {
    {
      absl::MutexLock lock(tile_ready_mu_);
      tile_ready = layer_tile_ready_;
      patch_ready = layer_patch_ready_;
    }
    // Patch layers have no device buffer; FULL rounds never re-arm them, so
    // restrict `H2d()` waits and `any_in_place` strictly to weight layers.
    tile_ready.resize(num_weight_layers_);
    patch_ready.resize(num_weight_layers_);
    for (const std::shared_ptr<LayerTileReady>& ready : tile_ready) {
      any_in_place = any_in_place || ready != nullptr;
    }
  }

  VLOG(1) << "Starting H2d across " << num_weight_layers_
          << " weight layers (uuid=" << effective_uuid
          << ", any_in_place=" << any_in_place << ")...";
  if (!any_in_place) {
    // All layers are tiled below; otherwise keep the metrics recorded while
    // tiling in place on receive.
    absl::MutexLock lock(metrics_mu_);
    metrics_.last_tiling_time_ms = 0.0;
    metrics_.last_tiled_bytes = 0;
  }
  // The transport acks before OnLayerDataReceived runs, so a layer's receive
  // callback (in-place tiling or delta patch application) may still be in
  // flight. Wait here on the caller: tiling and patching run on the shard/H2D
  // pools used below, so a shard-pool task must never block on them.
  for (const std::shared_ptr<LayerTileReady>& ready : tile_ready) {
    if (ready != nullptr) {
      ABSL_RETURN_IF_ERROR(ready->Wait());
    }
  }
  for (const std::shared_ptr<LayerTileReady>& ready : patch_ready) {
    if (ready != nullptr) {
      ABSL_RETURN_IF_ERROR(ready->Wait());
    }
  }
  if (staged == nullptr) {
    // Layers whose host buffers are in device layout are copied as is; the rest
    // are tiled into the scratchpads unless skipped. Read after waiting on
    // `tile_ready` and `patch_ready` so StagingHoldsDeviceLayout() observes the
    // completed receive/patch layout.
    const std::vector<bool> active_skip = GetActiveSkipTiling(effective_uuid);
    for (size_t layer_idx = 0; layer_idx < num_weight_layers_; ++layer_idx) {
      tile_layer[layer_idx] =
          tile_ready[layer_idx] == nullptr &&
          !(layer_idx < active_skip.size() && active_skip[layer_idx]) &&
          !(delta_enabled() && StagingHoldsDeviceLayout(layer_idx));
    }
  }
  return tile_layer;
}

void WeightSynchronizerBase::RecordH2dMetrics(
    uint64_t effective_uuid, absl::Time start_time, size_t h2d_bytes,
    const H2dRoundSnapshot& h2d_snap) {
  const double h2d_time_ms =
      absl::ToDoubleMilliseconds(absl::Now() - start_time);
  double tiling_time_ms = 0.0;
  {
    absl::MutexLock lock(metrics_mu_);
    metrics_.last_h2d_time_ms = h2d_time_ms;
    metrics_.total_h2d_time_ms += h2d_time_ms;
    metrics_.last_h2d_bytes = h2d_bytes;
    metrics_.total_h2d_bytes += h2d_bytes;
    metrics_.last_h2d_active_ms = h2d_snap.active_ms;
    metrics_.last_h2d_span_ms = h2d_snap.span_ms;
    metrics_.last_h2d_work_ms = h2d_snap.work_ms;
    tiling_time_ms = metrics_.last_tiling_time_ms;
  }
  auto& store = telemetry::RaidenMetricStore::GetGlobalMetricStore();
  if (store.HasBackends()) {
    store.ObserveHistogram(
        telemetry::metric_names::kWeightSyncH2dTransferTimeMs, {}, h2d_time_ms);
    if (tiling_time_ms > 0.0) {
      store.ObserveHistogram(telemetry::metric_names::kWeightSyncTilingTimeMs,
                             {}, tiling_time_ms);
    }
    store.FlushToCloudLogging("destination_h2d", effective_uuid);
  }
}

absl::StatusOr<raiden::PjRtCopyFuture> WeightSynchronizerBase::H2dImpl(
    uint64_t effective_uuid, const StagedVersion* absl_nullable staged,
    bool host_buffers_pre_tiled) {
  ABSL_RETURN_IF_ERROR(RefreshDeviceBuffers());
  {
    absl::MutexLock lock(buffer_holds_mu_);
    if (weights_unbound_) {
      return absl::FailedPreconditionError(
          "WeightSynchronizer device weights are unbound; call bind_weights() "
          "before H2d.");
    }
    if (buffer_holds_.empty()) {
      return raiden::PjRtCopyFuture(std::vector<raiden::BufferHolder>{});
    }
  }
  if (!host_buffers_pre_tiled) {
    ABSL_RETURN_IF_ERROR(WaitForAllExplicitD2h());
  }
  const absl::Time start_time = absl::Now();
  std::vector<bool> tile_layer;
  if (host_buffers_pre_tiled) {
    DCHECK(staged == nullptr);
    tile_layer.assign(num_weight_layers_, false);
  } else {
    ABSL_ASSIGN_OR_RETURN(tile_layer, PrepareH2dTiling(effective_uuid, staged));
  }
  auto h2d_tracker = std::make_shared<H2dRoundTracker>();
  raiden::PjRtCopyFuture joined =
      ScheduleH2dCopies(std::move(tile_layer), h2d_tracker);
  VLOG(1) << "Done with scheduling H2d across " << num_weight_layers_
          << " weight layers x " << num_shards_
          << " shards (uuid=" << effective_uuid << ") in "
          << absl::ToDoubleMilliseconds(absl::Now() - start_time) << " ms.";

  size_t h2d_bytes = 0;
  for (size_t layer_idx = 0; layer_idx < num_weight_layers_; ++layer_idx) {
    h2d_bytes += LayerDeviceBytes(layer_idx);
  }
  // `this` outlives in-flight copies.
  joined = RunOnCopySuccess(
      std::move(joined), [this, effective_uuid, start_time, h2d_bytes,
                          h2d_tracker = std::move(h2d_tracker)]() {
        RecordH2dMetrics(effective_uuid, start_time, h2d_bytes,
                         h2d_tracker->Snapshot());
      });

  if (staged != nullptr) {
    ABSL_RETURN_IF_ERROR(joined.Await());
    LOG(INFO) << "Copied receive uuid=" << effective_uuid << " of "
              << staged->version << " to device in "
              << absl::ToDoubleMilliseconds(absl::Now() - start_time) << " ms";
    return raiden::PjRtCopyFuture(std::vector<raiden::BufferHolder>{});
  }
  return joined;
}

absl::StatusOr<raiden::PjRtCopyFuture> WeightSynchronizerBase::H2d(
    uint64_t uuid, std::optional<WeightVersion> version) {
  RAIDEN_TRACE("WeightSynchronizerBase::H2d");
  if (version.has_value() && uuid != 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("H2d(uuid=", uuid, ", version=", *version,
                     "): cannot specify both non-zero uuid and version"));
  }
  if (!version.has_value()) {
    return H2dImpl(uuid, /*staged=*/nullptr);
  }
  absl::StatusOr<StagingReadPin> pin = StagingReadPin::Acquire(*this, *version);
  if (!pin.ok()) {
    return PrefixStatus(absl::StrCat("H2d(version=", *version, "): "),
                        pin.status());
  }
  const StagedVersion& staged = pin->staged();
  absl::StatusOr<raiden::PjRtCopyFuture> result = H2dImpl(staged.uuid, &staged);
  if (!result.ok()) {
    return PrefixStatus(
        absl::StrCat("H2d(version=", *version,
                     ") of receive uuid=", staged.uuid, ": "),
        result.status());
  }
  return result;
}

absl::StatusOr<raiden::PjRtCopyFuture> WeightSynchronizerBase::D2hLayer(
    size_t layer_idx, uint64_t uuid,
    std::shared_ptr<std::atomic<double>> max_detile_ms) {
  const std::vector<bool> active_skip = GetActiveSkipTiling(uuid);
  const bool skip_tiling =
      layer_idx < active_skip.size() && active_skip[layer_idx];
  return D2hLayerWithSkipTiling(layer_idx, skip_tiling,
                                std::move(max_detile_ms));
}

absl::StatusOr<raiden::PjRtCopyFuture>
WeightSynchronizerBase::D2hLayerWithSkipTiling(
    size_t layer_idx, bool skip_tiling,
    std::shared_ptr<std::atomic<double>> max_detile_ms) {
  {
    absl::MutexLock lock(buffer_holds_mu_);
    if (weights_unbound_) {
      return absl::FailedPreconditionError(
          "WeightSynchronizer device weights are unbound; call bind_weights() "
          "before D2h.");
    }
    if (buffer_holds_.empty() || layer_idx >= num_weight_layers_) {
      return raiden::PjRtCopyFuture(std::vector<raiden::BufferHolder>{});
    }
  }
  // The copy overwrites host staging with whatever is on device, in logical
  // layout (or raw device bytes with skip_tiling), so staging no longer holds
  // a received generation.
  SetStagingGeneration({layer_idx}, 0);
  SetStagingDeviceLayout(layer_idx, skip_tiling);
  // Each shard's D2H copy is issued from a thread pinned to that shard's NUMA
  // node, matching where its host staging buffer and scratchpad live. Each
  // shard releases its device BufferHolder as soon as its copy+detile settles,
  // so the returned PjRtCopyFuture carries no device holds.
  xla::Future<> shard_copies = ForEachShardNumaLocal(
      *shard_pool_,
      [this, layer_idx, skip_tiling,
       max_detile_ms = std::move(max_detile_ms)](size_t shard_idx) {
        return D2hShard(layer_idx, shard_idx, skip_tiling, max_detile_ms);
      });
  return raiden::PjRtCopyFuture(std::move(shard_copies),
                                raiden::BufferHolders{});
}

xla::Future<> WeightSynchronizerBase::D2hShard(
    size_t layer_idx, size_t shard_idx, bool skip_tiling,
    std::shared_ptr<std::atomic<double>> max_detile_ms) {
  auto& layer_info = layers_[layer_idx];
  auto& shard_info = layer_info.shards[shard_idx];
  raiden::BufferHoldAndAlias shard_hold;
  {
    absl::MutexLock lock(buffer_holds_mu_);
    if (weights_unbound_) {
      return absl::FailedPreconditionError(
          "WeightSynchronizer device weights are unbound; call bind_weights() "
          "before D2h.");
    }
    if (layer_idx >= buffer_holds_.size() ||
        shard_idx >= buffer_holds_[layer_idx].size()) {
      return absl::InternalError(absl::StrCat("D2hShard index out of bounds: (",
                                              layer_idx, ", ", shard_idx, ")"));
    }
    shard_hold = buffer_holds_[layer_idx][shard_idx];
  }
  uint8_t* dst_host_ptr = const_cast<uint8_t*>(shard_info.host_ptr);

  const xla::Layout* xla_layout = nullptr;
  if (shard_hold.shape.has_layout()) {
    xla_layout = &shard_hold.shape.layout();
  }
  bool is_tiled = xla_layout && !xla_layout->tiles().empty();
  if (skip_tiling) {
    is_tiled = false;
  }
  VLOG(1) << "[WeightSynchronizerBase] D2hShard " << layer_idx << " shard "
          << shard_idx << " (layer: "
          << (layer_idx < layer_names_.size() ? layer_names_[layer_idx]
                                              : "unknown")
          << ", is_tiled=" << is_tiled << ", skip_tiling=" << skip_tiling
          << ", shape=" << shard_hold.shape.ToString()
          << ", size=" << shard_info.device_size << " bytes)";

  std::vector<xla::Future<>> shard_futures;
  if (is_tiled) {
    int64_t itemsize = xla::ShapeUtil::ByteSizeOfPrimitiveType(
        shard_hold.shape.element_type());
    size_t physical_bytes =
        tpu_raiden::weight_sync::GetTiledBufferElements(shard_hold.shape) *
        itemsize;

    if (shard_idx >= tiled_scratchpads_.size() ||
        !tiled_scratchpads_[shard_idx]) {
      return absl::InternalError("Shard index out of range for scratchpad");
    }
    auto& sp = *tiled_scratchpads_[shard_idx];
    absl::MutexLock lock(sp.mu);
    ABSL_ASSIGN_OR_RETURN(
        uint8_t* tiled_buffer_ptr,
        AcquireTiledScratchpadLocked(sp, physical_bytes, shard_hold.device));
    if (tiled_buffer_ptr == nullptr) {
      return absl::InternalError(
          "Tiled buffer pointer is null for tiled shape");
    }

    xla::Future<> copy_future =
        shard_hold.CopyRawDeviceToHost(tiled_buffer_ptr, 0, physical_bytes);

    xla::Future<> detile_future = copy_future.Map(
        [this, tiled_buffer_ptr, dst_host_ptr, shape = shard_hold.shape,
         layout = *xla_layout, physical_bytes, max_detile_ms,
         numa_node = shard_numa_node(shard_idx)]() -> absl::Status {
          auto detile_start = absl::Now();
          absl::Status status = tpu_raiden::weight_sync::DetileBuffer(
              tiled_buffer_ptr, dst_host_ptr, shape, layout, numa_node);
          double detile_time_ms =
              absl::ToDoubleMilliseconds(absl::Now() - detile_start);
          if (status.ok()) {
            if (max_detile_ms != nullptr) {
              double current = max_detile_ms->load(std::memory_order_relaxed);
              while (detile_time_ms > current &&
                     !max_detile_ms->compare_exchange_weak(
                         current, detile_time_ms, std::memory_order_relaxed)) {
              }
            }
            absl::MutexLock metrics_lock(metrics_mu_);
            metrics_.last_detiling_time_ms =
                std::max(metrics_.last_detiling_time_ms, detile_time_ms);
            metrics_.total_detiling_time_ms += detile_time_ms;
            metrics_.last_detiled_bytes += physical_bytes;
            metrics_.total_detiled_bytes += physical_bytes;
          }
          return status;
        });

    sp.in_flight_future = detile_future;
    shard_futures.push_back(std::move(detile_future));
  } else {
    xla::Future<> future =
        shard_hold.CopyRawDeviceToHost(dst_host_ptr, 0, shard_info.device_size);
    shard_futures.push_back(std::move(future));
  }
  return ReleaseBufferHoldOnCompletion(std::move(shard_futures),
                                       std::move(shard_hold));
}

absl::StatusOr<raiden::PjRtCopyFuture> WeightSynchronizerBase::D2h(
    uint64_t uuid) {
  RAIDEN_TRACE("WeightSynchronizerBase::D2h");
  absl::MutexLock op_lock(d2h_op_mu_);
  WaitForInFlightD2h();
  ABSL_RETURN_IF_ERROR(CheckNoActiveH2hPushes("D2h()"));
  ABSL_RETURN_IF_ERROR(RefreshDeviceBuffers());
  {
    absl::MutexLock lock(buffer_holds_mu_);
    if (weights_unbound_) {
      return absl::FailedPreconditionError(
          "WeightSynchronizer device weights are unbound; call bind_weights() "
          "before D2h.");
    }
    if (buffer_holds_.empty()) {
      return raiden::PjRtCopyFuture(std::vector<raiden::BufferHolder>{});
    }
  }
  const auto start_time = absl::Now();
  VLOG(1) << "Starting D2h across " << num_layers_ << " layers (uuid=" << uuid
          << ")...";
  const std::vector<bool> active_skip = GetActiveSkipTiling(uuid);
  // D2h writes logical-layout (or skip_tiling raw) bytes into the host staging
  // buffers, replacing any receiver in-place tiled state.
  MarkHostBufferUntiled();
  {
    absl::MutexLock lock(metrics_mu_);
    metrics_.last_detiling_time_ms = 0.0;
    metrics_.last_detiled_bytes = 0;
  }
  std::vector<xla::Promise<>> layer_promises;
  std::vector<xla::Future<>> layer_ready;
  layer_promises.reserve(num_layers_);
  layer_ready.reserve(num_layers_);
  for (size_t l = 0; l < num_layers_; ++l) {
    auto [promise, future] = xla::MakePromise();
    layer_promises.push_back(std::move(promise));
    layer_ready.push_back(std::move(future));
  }
  {
    absl::MutexLock lock(explicit_d2h_mu_);
    explicit_d2h_ready_ = layer_ready;
    explicit_d2h_skip_tiling_.resize(num_layers_);
    for (size_t l = 0; l < num_layers_; ++l) {
      explicit_d2h_skip_tiling_[l] = (l < active_skip.size() && active_skip[l]);
    }
  }
  auto max_detile_ms = std::make_shared<std::atomic<double>>(0.0);
  std::vector<raiden::PjRtCopyFuture> layer_futures;
  layer_futures.reserve(num_layers_);
  size_t scheduled_layers = 0;
  absl::Status schedule_error;
  auto partial_cleanup = absl::MakeCleanup([&]() {
    if (!schedule_error.ok()) {
      for (size_t l = scheduled_layers; l < layer_promises.size(); ++l) {
        layer_promises[l].Set(schedule_error);
      }
      if (!layer_futures.empty()) {
        TrackInFlightD2h(raiden::JoinPjRtCopyFutures(layer_futures).future);
      }
    }
  });
  for (size_t layer_idx = 0; layer_idx < num_layers_; ++layer_idx) {
    const bool layer_skip =
        layer_idx < active_skip.size() && active_skip[layer_idx];
    absl::StatusOr<raiden::PjRtCopyFuture> layer_copy =
        D2hLayerWithSkipTiling(layer_idx, layer_skip, max_detile_ms);
    if (!layer_copy.ok()) {
      schedule_error = layer_copy.status();
      return schedule_error;
    }
    ++scheduled_layers;
    if (layer_copy->future.IsValid()) {
      auto [promise, gated_future] = xla::MakePromise();
      std::move(layer_copy->future)
          .OnReady([layer_promise = std::move(layer_promises[layer_idx]),
                    promise = std::move(promise)](absl::Status s) mutable {
            layer_promise.Set(s);
            promise.Set(std::move(s));
          });
      layer_futures.emplace_back(std::move(gated_future),
                                 raiden::BufferHolders{});
    } else {
      layer_promises[layer_idx].Set(absl::OkStatus());
      layer_futures.push_back(*std::move(layer_copy));
    }
  }
  VLOG(1) << "Done with scheduling D2h across " << num_layers_
          << " layers (uuid=" << uuid << ").";
  raiden::PjRtCopyFuture joined = raiden::JoinPjRtCopyFutures(layer_futures);
  size_t d2h_bytes = 0;
  for (size_t layer_idx = 0; layer_idx < num_layers_; ++layer_idx) {
    d2h_bytes += LayerDeviceBytes(layer_idx);
  }
  // `this` outlives in-flight copies; ~WeightSynchronizerBase awaits
  // `in_flight_d2h_`.
  joined = RunOnCopySuccess(std::move(joined), [this, start_time, d2h_bytes]() {
    const double d2h_time_ms =
        absl::ToDoubleMilliseconds(absl::Now() - start_time);
    absl::MutexLock lock(metrics_mu_);
    metrics_.last_d2h_time_ms = d2h_time_ms;
    metrics_.total_d2h_time_ms += d2h_time_ms;
    metrics_.last_d2h_bytes = d2h_bytes;
    metrics_.total_d2h_bytes += d2h_bytes;
    metrics_.d2h_call_count++;
  });
  auto& store = telemetry::RaidenMetricStore::GetGlobalMetricStore();
  if (store.HasBackends()) {
    joined.OnReady([start_time, max_detile_ms](const auto& result) {
      if (result.ok()) {
        auto& store = telemetry::RaidenMetricStore::GetGlobalMetricStore();
        store.ObserveHistogram(
            telemetry::metric_names::kWeightSyncD2hTransferTimeMs, {},
            absl::ToDoubleMilliseconds(absl::Now() - start_time));
        double detiling_time_ms =
            max_detile_ms->load(std::memory_order_relaxed);
        if (detiling_time_ms > 0.0) {
          store.ObserveHistogram(
              telemetry::metric_names::kWeightSyncDetilingTimeMs, {},
              detiling_time_ms);
        }
      }
    });
  }
  TrackInFlightD2h(joined.future);
  return joined;
}

absl::Status WeightSynchronizerBase::PushWeights(
    const std::vector<std::string>& peers) {
  RAIDEN_TRACE("WeightSynchronizerBase::PushWeights");
  return PushWeightsLocal(peers);
}

absl::Status WeightSynchronizerBase::PushWeightsLocal(
    const std::vector<std::string>& peers) {
  if (peers.empty()) {
    return absl::InvalidArgumentError(
        "Peer list cannot be empty for trainer weights sync");
  }

  TF_ASSIGN_OR_RETURN(raiden::PjRtCopyFuture d2h_future, D2h());
  TF_RETURN_IF_ERROR(d2h_future.Await());

  std::vector<int> weights_block_id = {0};
  for (const std::string& peer : peers) {
    TF_RETURN_IF_ERROR(H2hWriteDirect(peer, weights_block_id).status());
  }
  return absl::OkStatus();
}

absl::Status WeightSynchronizerBase::RecordPeerControlEndpoints(
    const std::vector<std::string>& peers,
    const tpu_sync::rpc::StartTransferRequest& request) {
  if (!psp_peer_channels_required()) return absl::OkStatus();

  std::vector<std::string> unique_peers = peers;
  std::sort(unique_peers.begin(), unique_peers.end());
  unique_peers.erase(std::unique(unique_peers.begin(), unique_peers.end()),
                     unique_peers.end());
  const auto& endpoints = request.peer_control_endpoints();
  std::vector<absl::string_view> unmapped_peers;
  for (const std::string& peer : unique_peers) {
    if (!endpoints.contains(peer)) unmapped_peers.push_back(peer);
  }
  if (!unmapped_peers.empty()) {
    return absl::FailedPreconditionError(absl::StrCat(
        "PSP-TCP is required but StartTransferRequest.peer_control_endpoints "
        "has no listener endpoint for data-plane peer(s): ",
        absl::StrJoin(unmapped_peers, ", ")));
  }

  for (const std::string& peer : unique_peers) {
    if (endpoints.at(peer).empty()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "StartTransferRequest.peer_control_endpoints has an empty listener "
          "endpoint for data-plane peer '",
          peer, "'"));
    }
  }
  absl::MutexLock lock(peer_control_endpoints_mu_);
  for (const std::string& peer : unique_peers) {
    peer_control_endpoints_.insert_or_assign(peer, endpoints.at(peer));
  }
  return absl::OkStatus();
}

std::shared_ptr<grpc::Channel> WeightSynchronizerBase::GetPeregrineChannel(
    absl::string_view peer) {
  if (peregrine_channel_client_ == nullptr) return nullptr;
  std::string endpoint;
  {
    absl::MutexLock lock(peer_control_endpoints_mu_);
    auto it = peer_control_endpoints_.find(peer);
    if (it != peer_control_endpoints_.end()) endpoint = it->second;
  }
  if (endpoint.empty()) {
    LOG_EVERY_N_SEC(ERROR, 10)
        << "No listener endpoint is recorded for data-plane peer '" << peer
        << "'; the PSP-TCP connection to it will fail";
    return nullptr;
  }
  absl::StatusOr<std::shared_ptr<grpc::Channel>> channel =
      peregrine_channel_client_->GetOrCreateChannel(endpoint);
  if (!channel.ok()) {
    LOG_EVERY_N_SEC(ERROR, 10)
        << "Cannot create the PSP-TCP key-exchange channel to listener "
           "endpoint '"
        << endpoint << "' of data-plane peer '" << peer
        << "': " << channel.status();
    return nullptr;
  }
  return *std::move(channel);
}

absl::Status WeightSynchronizerBase::PushWeightsResharded(
    const tpu_sync::rpc::StartTransferRequest& request) {
  RAIDEN_TRACE("WeightSynchronizerBase::PushWeightsResharded");
  return PushWeightsReshardedLocal(request);
}

absl::StatusOr<std::vector<WeightSynchronizerBase::ShardPushSchedule>>
WeightSynchronizerBase::ResolveShardPushSchedules(
    const tpu_sync::rpc::StartTransferRequest& request) {
  const auto& schedules = request.shard_push_schedules();
  // Schedules are keyed by local shard index unless some key falls outside
  // the local index space, in which case they are keyed by global index. An
  // empty `local_shard_indices_` denotes the identity mapping [0, num_shards_).
  bool use_global_keys = false;
  if (!global_shard_indices_.empty()) {
    for (const auto& [sched_key, _] : schedules) {
      bool in_local;
      if (local_shard_indices_.empty()) {
        in_local =
            sched_key >= 0 && static_cast<size_t>(sched_key) < num_shards_;
      } else {
        in_local =
            std::find(local_shard_indices_.begin(), local_shard_indices_.end(),
                      static_cast<int>(sched_key)) !=
            local_shard_indices_.end();
      }
      if (!in_local) {
        use_global_keys = true;
        break;
      }
    }
  }
  std::vector<int32_t> sorted_sliced_keys;
  if (schedules.size() == num_shards_ && num_shards_ > 0) {
    bool is_default_zero_based = true;
    bool any_direct_match = false;
    for (size_t i = 0; i < num_shards_; ++i) {
      int64_t g_sh = global_shard_index(i);
      int64_t l_sh = local_shard_index(i);
      if (g_sh != static_cast<int64_t>(i) || l_sh != static_cast<int64_t>(i)) {
        is_default_zero_based = false;
        break;
      }
      if (schedules.contains(static_cast<int32_t>(l_sh)) ||
          schedules.contains(static_cast<int32_t>(g_sh))) {
        any_direct_match = true;
        break;
      }
    }
    if (is_default_zero_based && !any_direct_match) {
      sorted_sliced_keys.reserve(schedules.size());
      for (const auto& [sched_key, _] : schedules) {
        sorted_sliced_keys.push_back(sched_key);
      }
      std::sort(sorted_sliced_keys.begin(), sorted_sliced_keys.end());
    }
  }
  if (global_shard_indices_.empty() && sorted_sliced_keys.empty()) {
    std::vector<int32_t> offending_keys;
    for (const auto& [sched_key, _] : schedules) {
      bool in_local = false;
      if (!local_shard_indices_.empty()) {
        in_local =
            std::find(local_shard_indices_.begin(), local_shard_indices_.end(),
                      static_cast<int>(sched_key)) !=
            local_shard_indices_.end();
      } else {
        in_local =
            (sched_key >= 0 && static_cast<size_t>(sched_key) < num_shards_);
      }
      if (!in_local) {
        offending_keys.push_back(sched_key);
      }
    }
    if (!offending_keys.empty()) {
      std::sort(offending_keys.begin(), offending_keys.end());
      return absl::FailedPreconditionError(absl::StrCat(
          "Received schedule keys not among local shard indices while "
          "global_shard_indices_ is empty: [",
          absl::StrJoin(offending_keys, ", "), "], num_shards_=", num_shards_));
    }
  }
  std::vector<ShardPushSchedule> shard_schedules;
  shard_schedules.reserve(num_shards_);
  for (size_t i = 0; i < num_shards_; ++i) {
    int64_t global_shard = global_shard_index(i);
    int64_t local_shard = local_shard_index(i);
    auto it = schedules.end();
    if (use_global_keys) {
      if (global_shard >= 0) {
        it = schedules.find(static_cast<int32_t>(global_shard));
      }
    } else {
      if (local_shard >= 0) {
        it = schedules.find(static_cast<int32_t>(local_shard));
      }
      if (it == schedules.end() && global_shard >= 0) {
        it = schedules.find(static_cast<int32_t>(global_shard));
      }
    }
    if (it == schedules.end() && i < sorted_sliced_keys.size()) {
      it = schedules.find(sorted_sliced_keys[i]);
    }
    if (it != schedules.end()) {
      shard_schedules.push_back({i, it->second});
    }
  }
  return shard_schedules;
}

absl::StatusOr<std::vector<std::string>>
WeightSynchronizerBase::PushSchedulePeers(
    const tpu_sync::rpc::StartTransferRequest& request) {
  ABSL_ASSIGN_OR_RETURN(const std::vector<ShardPushSchedule> shard_schedules,
                        ResolveShardPushSchedules(request));
  std::vector<std::string> peers;
  for (const ShardPushSchedule& shard_schedule : shard_schedules) {
    for (const tpu_sync::rpc::ShardPushEntryProto& entry :
         shard_schedule.schedule.entries()) {
      std::vector<std::string> entry_peers = PushEntryPeers(entry);
      peers.insert(peers.end(), std::make_move_iterator(entry_peers.begin()),
                   std::make_move_iterator(entry_peers.end()));
    }
  }
  return peers;
}

absl::StatusOr<std::vector<std::vector<transport::BufferPushTask>>>
WeightSynchronizerBase::BuildLayerPushTasks(
    const tpu_sync::rpc::StartTransferRequest& request) {
  int fallback_layer_idx = -1;
  bool checked_fallback = false;
  auto get_fallback_layer_idx = [&]() -> absl::StatusOr<int> {
    if (checked_fallback) return fallback_layer_idx;
    checked_fallback = true;
    if (request.src_units().empty()) {
      return absl::InvalidArgumentError("src_units list cannot be empty");
    }
    std::string data_name = request.src_units(0).data_name();
    for (size_t l = 0; l < layer_names_.size(); ++l) {
      if (layer_names_[l] == data_name) {
        fallback_layer_idx = static_cast<int>(l);
        break;
      }
    }
    if (fallback_layer_idx == -1) {
      return absl::NotFoundError(absl::StrCat(
          "Layer name not found in WeightSynchronizer: ", data_name));
    }
    return fallback_layer_idx;
  };

  // A relay of host buffers that are (or are being tiled) in device layout.
  const bool pre_tiled =
      request.host_tiling_mode() == tpu_sync::rpc::HOST_TILING_MODE_PRE_TILED;
  if (pre_tiled && !request.skip_d2h()) {
    return absl::InvalidArgumentError(
        "HOST_TILING_MODE_PRE_TILED pushes must skip D2H");
  }

  std::vector<std::vector<transport::BufferPushTask>> tasks_by_layer(
      num_layers_);
  TF_ASSIGN_OR_RETURN(const std::vector<ShardPushSchedule> shard_schedules,
                      ResolveShardPushSchedules(request));
  for (const ShardPushSchedule& shard_schedule : shard_schedules) {
    const size_t i = shard_schedule.shard_idx;
    const tpu_sync::rpc::ShardPushScheduleProto& schedule =
        shard_schedule.schedule;

    for (int e_idx = 0; e_idx < schedule.entries_size(); ++e_idx) {
      const tpu_sync::rpc::ShardPushEntryProto& entry = schedule.entries(e_idx);
      int layer_idx_to_use = -1;
      if (entry.has_layer_idx()) {
        layer_idx_to_use = entry.layer_idx();
      } else {
        TF_ASSIGN_OR_RETURN(layer_idx_to_use, get_fallback_layer_idx());
      }
      if (layer_idx_to_use < 0 ||
          static_cast<size_t>(layer_idx_to_use) >= num_layers_) {
        return absl::InvalidArgumentError(
            absl::StrCat("Layer index out of bounds: ", layer_idx_to_use));
      }
      const uint8_t* base_host_ptr =
          (i < layers_[layer_idx_to_use].shards.size())
              ? layers_[layer_idx_to_use].shards[i].host_ptr
              : nullptr;
      if (base_host_ptr == nullptr) {
        return absl::InternalError(
            "Host pointer is null during resharded push");
      }
      const size_t shard_host_size =
          layers_[layer_idx_to_use].shards[i].host_size;
      const size_t shard_device_size =
          layers_[layer_idx_to_use].shards[i].device_size;
      const std::string entry_ctx =
          absl::StrCat("BuildLayerPushTasks (uuid=", request.uuid(), ") shard ",
                       i, " entry[", e_idx, "]");
      // For PRE_TILED relays, ShardPushEntry::FromProto() forces count=1,
      // src_offset=dst_offset=0, and size=shard_device_size so the whole
      // device-layout shard (including any tiling padding) is sent verbatim.
      ABSL_ASSIGN_OR_RETURN(
          const ShardPushEntry push_entry,
          ShardPushEntry::FromProto(entry, entry_ctx,
                                    {.pre_tiled = pre_tiled,
                                     .device_size = shard_device_size,
                                     .host_size = shard_host_size}));

      const std::vector<std::string> peers = PushEntryPeers(entry);
      const absl::Span<const uint64_t> outer_counts = push_entry.outer_counts();
      const absl::Span<const uint64_t> outer_src_strides =
          push_entry.outer_src_strides();
      const absl::Span<const uint64_t> outer_dst_strides =
          push_entry.outer_dst_strides();
      for (uint64_t outer_idx = 0; outer_idx < push_entry.num_outer();
           ++outer_idx) {
        uint64_t curr_src_offset = push_entry.src_offset();
        uint64_t curr_dst_offset = push_entry.dst_offset();
        uint64_t temp = outer_idx;
        for (int d = static_cast<int>(outer_counts.size()) - 1; d >= 0; --d) {
          const uint64_t coord = temp % outer_counts[d];
          temp /= outer_counts[d];
          curr_src_offset += coord * outer_src_strides[d];
          curr_dst_offset += coord * outer_dst_strides[d];
        }

        // ShardPushEntry::FromProto() already bounded
        // curr_src_offset + push_entry.inner_src_span() <= shard_host_size.

        for (const std::string& peer : peers) {
          if (push_entry.is_inner_contiguous()) {
            tasks_by_layer[layer_idx_to_use].push_back({
                .peer = peer,
                .buffer_id = static_cast<size_t>(layer_idx_to_use),
                .dst_shard_idx =
                    static_cast<size_t>(push_entry.dst_shard_idx()),
                .dst_offset_bytes = static_cast<size_t>(curr_dst_offset),
                .data_ptr = base_host_ptr + curr_src_offset,
                .size_bytes = static_cast<size_t>(push_entry.inner_src_span()),
                .dst_stride_bytes = 0,
                .count = 1,
                .src_stride_bytes = 0,
            });
          } else {
            tasks_by_layer[layer_idx_to_use].push_back({
                .peer = peer,
                .buffer_id = static_cast<size_t>(layer_idx_to_use),
                .dst_shard_idx =
                    static_cast<size_t>(push_entry.dst_shard_idx()),
                .dst_offset_bytes = static_cast<size_t>(curr_dst_offset),
                .data_ptr = base_host_ptr + curr_src_offset,
                .size_bytes = static_cast<size_t>(push_entry.size()),
                .dst_stride_bytes =
                    static_cast<size_t>(push_entry.effective_dst_stride()),
                .count = static_cast<size_t>(push_entry.count()),
                .src_stride_bytes =
                    static_cast<size_t>(push_entry.effective_src_stride()),
            });
          }
        }
      }
    }
  }
  return tasks_by_layer;
}

void WeightSynchronizerBase::ClampPatchLayerPushTasks(
    size_t layer_idx, uint64_t uuid, bool pre_tiled,
    std::vector<transport::BufferPushTask>& tasks) const {
  const bool is_receiver_patch_layer =
      delta_enabled() && layer_idx >= num_weight_layers_;
  const bool is_sender_patch_layer =
      layer_idx >= first_sender_patch_layer_.load(std::memory_order_acquire);
  if (!is_receiver_patch_layer && !is_sender_patch_layer) {
    return;
  }

  if (!pre_tiled) {
    // Trainer / direct sender: each push task carries one contiguous segment.
    for (transport::BufferPushTask& task : tasks) {
      if (task.count != 1 || task.src_stride_bytes != 0 ||
          task.dst_stride_bytes != 0 || task.data_ptr == nullptr ||
          task.size_bytes == 0) {
        continue;
      }
      if (std::optional<size_t> active =
              ActiveSegmentBytes(task.data_ptr, task.size_bytes, uuid);
          active.has_value() && *active < task.size_bytes) {
        task.size_bytes = *active;
      }
    }
    return;
  }

  // PRE_TILED relay: each shard's patch buffer holds N fixed-stride segments
  // of `seg_bytes = patch.segment_layout.total_words() * sizeof(uint32_t)`.
  if (!is_receiver_patch_layer) {
    return;
  }
  const size_t patch_pos = layer_idx - num_weight_layers_;
  if (patch_pos >= delta_layers_.size()) {
    return;
  }
  const DeltaPatchLayer& patch = delta_layers_[patch_pos];
  const size_t seg_bytes =
      patch.segment_layout.total_words() * sizeof(uint32_t);
  for (transport::BufferPushTask& task : tasks) {
    if (task.count != 1 || task.src_stride_bytes != 0 ||
        task.dst_stride_bytes != 0 || task.data_ptr == nullptr ||
        task.size_bytes == 0 || (task.size_bytes % seg_bytes) != 0) {
      continue;
    }
    const size_t num_segs = task.size_bytes / seg_bytes;
    size_t max_active = 0;
    bool all_valid = true;
    for (size_t j = 0; j < num_segs; ++j) {
      std::optional<size_t> active =
          ActiveSegmentBytes(task.data_ptr + j * seg_bytes, seg_bytes, uuid,
                             &patch.segment_layout);
      if (!active.has_value()) {
        all_valid = false;
        break;
      }
      max_active = std::max(max_active, *active);
    }
    if (!all_valid || max_active == 0 || max_active >= seg_bytes) {
      continue;
    }
    task.size_bytes = max_active;
    if (num_segs > 1) {
      task.count = num_segs;
      task.src_stride_bytes = seg_bytes;
      task.dst_stride_bytes = seg_bytes;
    }
  }
}

absl::Status WeightSynchronizerBase::PushWeightsReshardedLocal(
    const tpu_sync::rpc::StartTransferRequest& request) {
  VLOG(1) << "Starting PushWeightsResharded for uuid=" << request.uuid()
          << " across " << num_layers_
          << " layers (skip_d2h=" << request.skip_d2h() << ")...";
  StoreSkipTilingLocal(request.uuid(), request);
  const std::vector<bool> planned_skip_tiling =
      ExtractRequestSkipTiling(num_layers_, request);

  auto push_start = absl::Now();

  auto staging_start = absl::Now();
  ABSL_ASSIGN_OR_RETURN(
      std::vector<std::vector<transport::BufferPushTask>> tasks_by_layer,
      BuildLayerPushTasks(request));
  double staging_time_ms =
      absl::ToDoubleMilliseconds(absl::Now() - staging_start);

  if (psp_peer_channels_required()) {
    ABSL_ASSIGN_OR_RETURN(const std::vector<std::string> push_peers,
                          PushSchedulePeers(request));
    ABSL_RETURN_IF_ERROR(RecordPeerControlEndpoints(push_peers, request));
  }

  bool already_completed = false;
  bool has_device_buffers = false;
  uint64_t uuid = request.uuid();
  std::shared_ptr<UuidD2hState> d2h_state;
  std::vector<raiden::PjRtCopyFuture> d2h_layer_futures;
  d2h_layer_futures.reserve(num_layers_);
  auto drain_d2h_futures = absl::MakeCleanup([&d2h_layer_futures]() {
    for (auto& fut : d2h_layer_futures) {
      if (fut.IsValid()) {
        (void)fut.Await();
      }
    }
  });
  auto d2h_start = absl::Now();
  if (!request.skip_d2h()) {
    if (uuid != 0) {
      absl::MutexLock lock(d2h_mu_);
      already_completed = !completed_d2h_uuids_.insert(uuid).second;
      auto& state_ref = d2h_states_[uuid];
      if (!state_ref) {
        state_ref = std::make_shared<UuidD2hState>(num_layers_);
      }
      d2h_state = state_ref;
    }
    if (!already_completed) {
      absl::MutexLock op_lock(d2h_op_mu_);
      auto track_scheduled_d2h =
          absl::MakeCleanup([this, &d2h_layer_futures]() {
            if (!d2h_layer_futures.empty()) {
              TrackInFlightD2h(
                  raiden::JoinPjRtCopyFutures(d2h_layer_futures).future);
            }
          });
      WaitForInFlightD2h();
      VLOG(1)
          << "PushWeightsResharded: Executing pipelined D2H copies for uuid "
          << uuid;
      absl::Status refresh_status = RefreshDeviceBuffers();
      if (!refresh_status.ok()) {
        if (d2h_state != nullptr) {
          absl::MutexLock lock(d2h_state->mu);
          d2h_state->status = refresh_status;
          d2h_state->all_ready = true;
        }
        return refresh_status;
      }
      {
        absl::MutexLock lock(buffer_holds_mu_);
        has_device_buffers = !weights_unbound_ && !buffer_holds_.empty();
      }
      ClearExplicitD2hState();
      for (size_t l = 0; l < num_layers_; ++l) {
        absl::StatusOr<raiden::PjRtCopyFuture> layer_copy =
            D2hLayerWithSkipTiling(l, planned_skip_tiling[l]);
        if (!layer_copy.ok()) {
          if (d2h_state != nullptr) {
            absl::MutexLock lock(d2h_state->mu);
            d2h_state->status = layer_copy.status();
            d2h_state->all_ready = true;
          }
          return layer_copy.status();
        }
        if (has_device_buffers) {
          absl::MutexLock lock(explicit_d2h_mu_);
          explicit_d2h_skip_tiling_[l] = planned_skip_tiling[l];
        }
        d2h_layer_futures.push_back(*std::move(layer_copy));
      }
    } else {
      VLOG(1) << "RAIDEN_DIAG push PushWeightsResharded: Coalescing D2H copy"
                 " (already completed for uuid "
              << uuid << " req_id=" << request.req_id() << ")";
    }
  } else {
    VLOG(1) << "PushWeightsResharded: Skipping D2H copy.";
  }

  auto d2h_state_cleanup = absl::MakeCleanup(
      [&d2h_state, already_completed, skip_d2h = request.skip_d2h()]() {
        if (!skip_d2h && !already_completed && d2h_state != nullptr) {
          absl::MutexLock lock(d2h_state->mu);
          if (!d2h_state->all_ready) {
            if (d2h_state->status.ok()) {
              d2h_state->status = absl::InternalError(
                  "D2H leader exited before completing all layers");
            }
            d2h_state->all_ready = true;
          }
        }
      });

  auto h2h_start = absl::Now();
  {
    absl::MutexLock lock(metrics_mu_);
    if (active_h2h_pushes_ == 0) {
      h2h_active_window_start_ = h2h_start;
    }
    active_h2h_pushes_++;
  }
  auto h2h_window_cleanup = absl::MakeCleanup([this]() {
    absl::MutexLock lock(metrics_mu_);
    absl::Time now = absl::Now();
    metrics_.total_h2h_time_ms +=
        absl::ToDoubleMilliseconds(now - h2h_active_window_start_);
    h2h_active_window_start_ = now;
    active_h2h_pushes_--;
  });

  size_t total_h2h_bytes = 0;
  size_t total_d2h_bytes = 0;
  absl::Time last_d2h_done_time = d2h_start;
  absl::Duration d2h_wait_duration = absl::ZeroDuration();

  const bool diag_vlog = VLOG_IS_ON(1);
  struct PushTaskTiming {
    absl::Mutex mu;
    std::vector<double> queue_waits ABSL_GUARDED_BY(mu);
  };
  auto task_timing = ABSL_PREDICT_FALSE(diag_vlog)
                         ? std::make_shared<PushTaskTiming>()
                         : nullptr;

  const bool sync_explicit_d2h =
      request.skip_d2h() &&
      request.host_tiling_mode() != tpu_sync::rpc::HOST_TILING_MODE_PRE_TILED;
  std::vector<xla::Future<>> explicit_d2h_ready;
  std::vector<std::optional<bool>> staged_skip_tiling;
  bool needs_per_layer_staging_sync = false;
  if (sync_explicit_d2h) {
    {
      absl::MutexLock lock(explicit_d2h_mu_);
      explicit_d2h_ready = explicit_d2h_ready_;
      staged_skip_tiling = explicit_d2h_skip_tiling_;
    }
    explicit_d2h_ready.resize(num_layers_);
    staged_skip_tiling.resize(num_layers_);
    for (size_t l = 0; l < num_layers_; ++l) {
      if (tasks_by_layer[l].empty()) continue;
      if ((explicit_d2h_ready[l].IsValid() &&
           !explicit_d2h_ready[l].IsReady()) ||
          (staged_skip_tiling[l].has_value() &&
           *staged_skip_tiling[l] != planned_skip_tiling[l])) {
        needs_per_layer_staging_sync = true;
        break;
      }
    }
  }

  size_t pipeline_group_size = GetPipelineGroupSize();
  if (((request.skip_d2h() && !needs_per_layer_staging_sync) ||
       already_completed) &&
      !pipeline_group_size_override_.has_value() &&
      std::getenv("RAIDEN_WEIGHT_SYNC_PIPELINE_GROUP_SIZE") == nullptr) {
    pipeline_group_size = 0;
  }
  size_t group_size =
      (pipeline_group_size == 0) ? num_layers_ : pipeline_group_size;
  if (group_size == 0) {
    group_size = 1;
  }

  std::vector<std::future<absl::Status>> push_futures;
  push_futures.reserve((num_layers_ + group_size - 1) / group_size);
  auto schedule_push = [&](std::vector<transport::BufferPushTask> tasks) {
    if (tasks.empty()) return;
    int push_parallelism =
        request.parallelism() > 0 ? request.parallelism() : parallelism_;
    absl::Time schedule_time =
        (task_timing != nullptr) ? absl::Now() : absl::InfinitePast();
    // A layer group's push tasks span every shard and are fanned out by the
    // transport's own pool, so the coordinator is not NUMA-pinned.
    push_futures.push_back(push_pool_->Schedule(
        [this, tasks = std::move(tasks), push_parallelism,
         uuid = request.uuid(), schedule_time, task_timing]() {
          if (task_timing != nullptr) {
            double wait_ms =
                absl::ToDoubleMilliseconds(absl::Now() - schedule_time);
            absl::MutexLock lock(task_timing->mu);
            task_timing->queue_waits.push_back(wait_ms);
          }
          return PushWeightsChunks(tasks, push_parallelism, uuid);
        }));
  };

  // A relay seed may still be tiling layers it received from the trainer.
  std::vector<std::shared_ptr<LayerTileReady>> tile_ready;
  if (request.host_tiling_mode() == tpu_sync::rpc::HOST_TILING_MODE_PRE_TILED) {
    absl::MutexLock lock(tile_ready_mu_);
    tile_ready = layer_tile_ready_;
  }
  tile_ready.resize(num_layers_);

  bool refreshed_for_restage = false;
  for (size_t group_start = 0; group_start < num_layers_;
       group_start += group_size) {
    size_t group_end = std::min(num_layers_, group_start + group_size);
    std::vector<transport::BufferPushTask> group_tasks;

    for (size_t l = group_start; l < group_end; ++l) {
      total_d2h_bytes += LayerDeviceBytes(l);
      if (!request.skip_d2h() && !already_completed) {
        absl::Time d2h_wait_start =
            ABSL_PREDICT_FALSE(diag_vlog) ? absl::Now() : absl::InfinitePast();
        absl::Status await_status = d2h_layer_futures[l].Await();
        if (!await_status.ok()) {
          if (d2h_state != nullptr) {
            absl::MutexLock lock(d2h_state->mu);
            d2h_state->status = await_status;
            d2h_state->all_ready = true;
          }
          return await_status;
        }
        if (ABSL_PREDICT_FALSE(diag_vlog)) {
          d2h_wait_duration += (absl::Now() - d2h_wait_start);
        }
        last_d2h_done_time = absl::Now();
      } else if (!request.skip_d2h() && already_completed &&
                 d2h_state != nullptr) {
        absl::Time d2h_wait_start =
            ABSL_PREDICT_FALSE(diag_vlog) ? absl::Now() : absl::InfinitePast();
        {
          absl::MutexLock lock(d2h_state->mu);
          struct WaitCtx {
            const UuidD2hState* state;
            size_t target_layer;
          } wait_ctx{d2h_state.get(), l};
          auto cond_fn = +[](WaitCtx* c) ABSL_NO_THREAD_SAFETY_ANALYSIS {
            return c->state->all_ready ||
                   c->state->layer_ready[c->target_layer];
          };
          d2h_state->mu.Await(absl::Condition(cond_fn, &wait_ctx));
          ABSL_RETURN_IF_ERROR(d2h_state->status);
        }
        if (ABSL_PREDICT_FALSE(diag_vlog)) {
          d2h_wait_duration += (absl::Now() - d2h_wait_start);
        }
      }
      auto& layer_tasks = tasks_by_layer[l];
      if (sync_explicit_d2h && !layer_tasks.empty()) {
        if (explicit_d2h_ready[l].IsValid()) {
          if (!explicit_d2h_ready[l].IsReady()) {
            schedule_push(std::exchange(group_tasks, {}));
          }
          absl::Time d2h_wait_start = ABSL_PREDICT_FALSE(diag_vlog)
                                          ? absl::Now()
                                          : absl::InfinitePast();
          ABSL_RETURN_IF_ERROR(explicit_d2h_ready[l].Await());
          if (ABSL_PREDICT_FALSE(diag_vlog)) {
            d2h_wait_duration += (absl::Now() - d2h_wait_start);
          }
        }
        if (staged_skip_tiling[l].has_value() &&
            *staged_skip_tiling[l] != planned_skip_tiling[l]) {
          schedule_push(std::exchange(group_tasks, {}));
          absl::MutexLock restage_lock(restage_mu_);
          std::optional<bool> current_staged;
          {
            absl::MutexLock lock(explicit_d2h_mu_);
            if (l < explicit_d2h_skip_tiling_.size()) {
              current_staged = explicit_d2h_skip_tiling_[l];
            }
          }
          const bool planned_skip = planned_skip_tiling[l];
          if (current_staged.has_value() && *current_staged != planned_skip) {
            const bool staged_skip = *current_staged;
            const std::string layer_name = l < layer_names_.size()
                                               ? layer_names_[l]
                                               : absl::StrCat("weights_", l);
            auto make_unbound_mismatch_error = [&]() {
              return absl::FailedPreconditionError(absl::StrCat(
                  "PushWeightsResharded with skip_d2h=true cannot re-stage "
                  "layer ",
                  l, " ('", layer_name, "') for uuid=", uuid,
                  ": explicit d2h() staged skip_tiling=",
                  (staged_skip ? "true" : "false"),
                  " before the transfer plan set skip_tiling=",
                  (planned_skip ? "true" : "false"),
                  ", and device weights are unbound. Keep weights bound until "
                  "the first transfer finishes, or use skip_d2h=false."));
            };
            auto run_restage = [&]() -> absl::Status {
              raiden::PjRtCopyFuture restage_future;
              {
                absl::MutexLock op_lock(d2h_op_mu_);
                WaitForInFlightD2h();
                if (!refreshed_for_restage) {
                  ABSL_RETURN_IF_ERROR(RefreshDeviceBuffers());
                  refreshed_for_restage = true;
                }
                ABSL_ASSIGN_OR_RETURN(restage_future,
                                      D2hLayerWithSkipTiling(l, planned_skip));
                TrackInFlightD2h(restage_future.future);
              }
              return restage_future.Await();
            };
            if (absl::Status s = run_restage(); !s.ok()) {
              return absl::IsFailedPrecondition(s)
                         ? make_unbound_mismatch_error()
                         : s;
            }
            {
              absl::MutexLock lock(explicit_d2h_mu_);
              if (l < explicit_d2h_skip_tiling_.size()) {
                explicit_d2h_skip_tiling_[l] = planned_skip;
              }
            }
          }
        }
      }
      if (!layer_tasks.empty() && tile_ready[l] != nullptr) {
        if (!tile_ready[l]->IsSet()) {
          // Start sending the layers that are ready while this one tiles.
          schedule_push(std::exchange(group_tasks, {}));
        }
        ABSL_RETURN_IF_ERROR(tile_ready[l]->Wait());
      }
      if (!layer_tasks.empty()) {
        ClampPatchLayerPushTasks(
            l, uuid,
            request.host_tiling_mode() ==
                tpu_sync::rpc::HOST_TILING_MODE_PRE_TILED,
            layer_tasks);
        for (const auto& t : layer_tasks) {
          total_h2h_bytes += (t.count > 0 ? t.count : 1) * t.size_bytes;
        }
        group_tasks.insert(group_tasks.end(), layer_tasks.begin(),
                           layer_tasks.end());
      }
    }

    if (!request.skip_d2h() && !already_completed && d2h_state != nullptr &&
        group_end > 0) {
      absl::MutexLock lock(d2h_state->mu);
      for (size_t l = group_start; l < group_end; ++l) {
        d2h_state->layer_ready[l] = true;
      }
      if (group_end >= num_layers_) {
        d2h_state->all_ready = true;
      }
    }

    schedule_push(std::move(group_tasks));
  }
  if (!request.skip_d2h() && !already_completed && d2h_state != nullptr &&
      num_layers_ == 0) {
    absl::MutexLock lock(d2h_state->mu);
    d2h_state->all_ready = true;
  }

  for (auto& fut : push_futures) {
    TF_RETURN_IF_ERROR(fut.get());
  }
  auto h2h_end = absl::Now();
  double h2h_time_ms = absl::ToDoubleMilliseconds(h2h_end - h2h_start);

  double total_push_time_ms =
      absl::ToDoubleMilliseconds(absl::Now() - push_start);
  // Every layer's D2H has completed by `last_d2h_done_time`.
  const double d2h_time_ms =
      absl::ToDoubleMilliseconds(last_d2h_done_time - d2h_start);
  double last_detiling_time_ms = 0.0;
  {
    absl::MutexLock lock(metrics_mu_);
    std::move(h2h_window_cleanup).Cancel();
    metrics_.total_h2h_time_ms +=
        absl::ToDoubleMilliseconds(h2h_end - h2h_active_window_start_);
    h2h_active_window_start_ = h2h_end;
    active_h2h_pushes_--;
    metrics_.total_h2h_bytes += total_h2h_bytes;
    metrics_.total_push_resharded_time_ms += total_push_time_ms;

    if (!request.skip_d2h() && !already_completed) {
      metrics_.last_d2h_time_ms = d2h_time_ms;
      metrics_.last_d2h_bytes = total_d2h_bytes;
      metrics_.total_d2h_time_ms += d2h_time_ms;
      metrics_.total_d2h_bytes += total_d2h_bytes;
      metrics_.d2h_call_count++;
    }
    metrics_.last_staging_time_ms = staging_time_ms;
    metrics_.total_staging_time_ms += staging_time_ms;
    metrics_.last_h2h_time_ms = h2h_time_ms;
    metrics_.last_h2h_bytes = total_h2h_bytes;
    metrics_.last_total_push_resharded_time_ms = total_push_time_ms;
    metrics_.push_resharded_call_count++;
    last_detiling_time_ms = metrics_.last_detiling_time_ms;
  }
  auto& store = telemetry::RaidenMetricStore::GetGlobalMetricStore();
  if (store.HasBackends()) {
    if (!request.skip_d2h() && !already_completed && has_device_buffers) {
      store.ObserveHistogram(
          telemetry::metric_names::kWeightSyncD2hTransferTimeMs, {},
          d2h_time_ms);
      if (last_detiling_time_ms > 0.0) {
        store.ObserveHistogram(
            telemetry::metric_names::kWeightSyncDetilingTimeMs, {},
            last_detiling_time_ms);
      }
    }
    store.ObserveHistogram(telemetry::metric_names::kWeightSyncPushDurationMs,
                           {}, total_push_time_ms);
    store.FlushToCloudLogging("source_push", request.uuid(), request.req_id());
  }
  if (ABSL_PREDICT_FALSE(diag_vlog)) {
    double d2h_wait_ms = absl::ToDoubleMilliseconds(d2h_wait_duration);
    size_t num_push_tasks = 0;
    double max_queue_wait_ms = 0.0;
    double sum_queue_wait_ms = 0.0;
    if (task_timing != nullptr) {
      absl::MutexLock lock(task_timing->mu);
      num_push_tasks = task_timing->queue_waits.size();
      for (double w : task_timing->queue_waits) {
        max_queue_wait_ms = std::max(max_queue_wait_ms, w);
        sum_queue_wait_ms += w;
      }
    }
    double avg_queue_wait_ms =
        num_push_tasks > 0 ? (sum_queue_wait_ms / num_push_tasks) : 0.0;
    std::string d2h_status =
        request.skip_d2h() ? "skipped"
                           : (already_completed ? "coalesced" : "executed");
    VLOG(1) << "RAIDEN_DIAG push PushWeightsResharded complete"
            << " uuid=" << request.uuid() << " req_id=" << request.req_id()
            << " staging_time_ms=" << staging_time_ms
            << " d2h_wait_ms=" << d2h_wait_ms << " h2h_time_ms=" << h2h_time_ms
            << " total_push_time_ms=" << total_push_time_ms
            << " total_h2h_bytes=" << total_h2h_bytes
            << " push_tasks=" << num_push_tasks << " d2h_status=" << d2h_status
            << " queue_wait_avg_ms=" << avg_queue_wait_ms
            << " queue_wait_max_ms=" << max_queue_wait_ms;
  }
  VLOG(1) << "Done with PushWeightsResharded (uuid=" << request.uuid()
          << ", total_push_time=" << total_push_time_ms
          << " ms, h2h_time=" << h2h_time_ms << " ms).";
  return absl::OkStatus();
}

absl::Status WeightSynchronizerBase::BindWeights(
    const std::vector<std::vector<raiden::RaidenBufferHandle>>& layer_buffers,
    absl::AnyInvocable<void()> on_rebind) {
  RAIDEN_TRACE("WeightSynchronizerBase::BindWeights");
  if (layer_buffers.empty()) {
    UnbindWeights();
    return absl::OkStatus();
  }
  absl::MutexLock op_lock(d2h_op_mu_);
  WaitForInFlightD2h();
  ABSL_RETURN_IF_ERROR(CheckNoActiveH2hPushes("BindWeights()"));
  ABSL_RETURN_IF_ERROR(CheckDeviceBuffersMatch(layer_buffers));

  xla::PjRtClient* client = nullptr;
  if (!layer_buffers.empty() && !layer_buffers[0].empty()) {
    const auto& first_handle = layer_buffers[0][0];
    physical_size_ = first_handle.GetOnDeviceSizeInBytes();
    if (!first_handle.is_common_buffer && first_handle.c_hold) {
      c_api_ = first_handle.c_hold->c_api;
      extension_ = first_handle.c_hold->extension;
    }
    if (first_handle.buffer) {
      client = const_cast<xla::PjRtClient*>(first_handle.buffer->client());
    } else if (first_handle.device) {
      client = const_cast<xla::PjRtClient*>(first_handle.device->client());
    }
  }

  if (client && host_allocator_ == nullptr) {
    auto alloc = HostMemoryAllocator::Create(client);
    if (alloc.ok()) {
      host_allocator_ = *std::move(alloc);
    }
  }

  absl::MutexLock resolver_lock(device_buffer_resolver_mu_);
  ClearExplicitD2hState();
  ReplaceBufferHolds(layer_buffers, /*allow_from_unbound=*/true);
  if (on_rebind != nullptr) {
    on_rebind();
  }
  return absl::OkStatus();
}

absl::Status WeightSynchronizerBase::CheckDeviceBuffersMatch(
    const std::vector<std::vector<raiden::RaidenBufferHandle>>& layer_buffers)
    const {
  if (layer_buffers.size() != num_weight_layers_) {
    return absl::InvalidArgumentError("Number of layers mismatch");
  }
  for (size_t layer_idx = 0; layer_idx < num_weight_layers_; ++layer_idx) {
    if (layer_buffers[layer_idx].size() != num_shards_) {
      return absl::InvalidArgumentError("Number of shards mismatch");
    }
    for (size_t shard_idx = 0; shard_idx < num_shards_; ++shard_idx) {
      const auto& new_buffer = layer_buffers[layer_idx][shard_idx];
      size_t new_size = new_buffer.GetOnDeviceSizeInBytes();
      if (new_size != layers_[layer_idx].shards[shard_idx].device_size) {
        return absl::InvalidArgumentError("Buffer size mismatch");
      }
    }
  }
  return absl::OkStatus();
}

void WeightSynchronizerBase::ReplaceBufferHolds(
    const std::vector<std::vector<raiden::RaidenBufferHandle>>& layer_buffers,
    bool allow_from_unbound) {
  std::vector<std::vector<raiden::BufferHoldAndAlias>> new_holds;
  std::vector<std::vector<std::optional<size_t>>> new_tiled_sizes(
      num_weight_layers_, std::vector<std::optional<size_t>>(num_shards_));
  new_holds.reserve(num_weight_layers_);
  for (size_t layer_idx = 0; layer_idx < num_weight_layers_; ++layer_idx) {
    std::vector<raiden::BufferHoldAndAlias> hold_info;
    hold_info.reserve(num_shards_);
    for (size_t shard_idx = 0; shard_idx < num_shards_; ++shard_idx) {
      const auto& new_buffer = layer_buffers[layer_idx][shard_idx];
      const xla::Layout* xla_layout = nullptr;
      if (new_buffer.shape.has_layout()) {
        xla_layout = &new_buffer.shape.layout();
      }
      if (xla_layout && !xla_layout->tiles().empty()) {
        int64_t itemsize = xla::ShapeUtil::ByteSizeOfPrimitiveType(
            new_buffer.shape.element_type());
        size_t physical_bytes =
            tpu_raiden::weight_sync::GetTiledBufferElements(new_buffer.shape) *
            itemsize;
        if (physical_bytes > 0) {
          new_tiled_sizes[layer_idx][shard_idx] = physical_bytes;
        }
      }
      hold_info.push_back(new_buffer);
    }
    new_holds.push_back(std::move(hold_info));
  }
  absl::MutexLock lock(buffer_holds_mu_);
  if (!allow_from_unbound && weights_unbound_) {
    return;
  }
  for (size_t layer_idx = 0; layer_idx < num_weight_layers_; ++layer_idx) {
    for (size_t shard_idx = 0; shard_idx < num_shards_; ++shard_idx) {
      if (new_tiled_sizes[layer_idx][shard_idx].has_value()) {
        layers_[layer_idx].shards[shard_idx].tiled_size =
            *new_tiled_sizes[layer_idx][shard_idx];
      }
    }
  }
  buffer_holds_ = std::move(new_holds);
  weights_unbound_ = false;
}

void WeightSynchronizerBase::SetDeviceBufferResolver(
    DeviceBufferResolver resolver) {
  absl::MutexLock lock(device_buffer_resolver_mu_);
  device_buffer_resolver_ = std::move(resolver);
}

absl::Status WeightSynchronizerBase::RefreshDeviceBuffers() {
  absl::MutexLock lock(device_buffer_resolver_mu_);
  if (device_buffer_resolver_ == nullptr) {
    return absl::OkStatus();
  }
  {
    absl::MutexLock holds_lock(buffer_holds_mu_);
    if (weights_unbound_) {
      return absl::OkStatus();
    }
  }
  RAIDEN_TRACE("WeightSynchronizerBase::RefreshDeviceBuffers");
  ABSL_ASSIGN_OR_RETURN(
      std::vector<std::vector<raiden::RaidenBufferHandle>> layer_buffers,
      device_buffer_resolver_());
  ABSL_RETURN_IF_ERROR(CheckDeviceBuffersMatch(layer_buffers));
  ReplaceBufferHolds(layer_buffers, /*allow_from_unbound=*/false);
  return absl::OkStatus();
}

void WeightSynchronizerBase::UnbindWeights() {
  RAIDEN_TRACE("WeightSynchronizerBase::UnbindWeights");
  absl::MutexLock lock(buffer_holds_mu_);
  buffer_holds_.clear();
  weights_unbound_ = true;
}

absl::Status WeightSynchronizerBase::RegisterExpectedChunks(
    uint64_t uuid, uint32_t expected_chunks) {
  return RegisterExpectedChunksLocal(uuid, expected_chunks);
}

absl::Status WeightSynchronizerBase::RegisterExpectedChunksLocal(
    uint64_t uuid, uint32_t expected_chunks) {
  if (expected_chunks > 0) {
    ClearExplicitD2hState();
    bool has_pending_layer_state = false;
    {
      absl::MutexLock lock(pending_h2d_mu_);
      has_pending_layer_state = pending_h2d_states_.contains(uuid);
    }
    if (!has_pending_layer_state &&
        GetReceiverTiling(uuid) == tpu_sync::rpc::HOST_TILING_MODE_DEFERRED) {
      MarkHostBufferUntiled();
      absl::MutexLock lock(staging_state_mu_);
      if (delta_enabled()) {
        std::fill(staging_generation_.begin(), staging_generation_.end(), 0);
      }
      std::fill(staging_device_layout_.begin(), staging_device_layout_.end(),
                false);
    }
  }
  return RaidenManagerBase::RegisterExpectedChunks(uuid, expected_chunks);
}

absl::Status WeightSynchronizerBase::RegisterExpectedLayerChunks(
    uint64_t uuid,
    const absl::flat_hash_map<size_t, uint32_t>& expected_layer_chunks) {
  return RegisterExpectedLayerChunksLocal(uuid, expected_layer_chunks);
}

absl::Status WeightSynchronizerBase::RegisterExpectedLayerChunksLocal(
    uint64_t uuid,
    const absl::flat_hash_map<size_t, uint32_t>& expected_layer_chunks) {
  for (const auto& [layer_idx, count] : expected_layer_chunks) {
    if (count > 0) ClearExplicitD2hLayer(layer_idx);
  }
  bool arms_patch_layer = false;
  absl::flat_hash_set<size_t> already_at_uuid_weight_layers;
  if (delta_enabled()) {
    // Staging of a layer that is about to be overwritten holds no complete
    // generation until the transfer completes. A re-arm of a uuid that already
    // completed (see below) leaves the record alone.
    absl::MutexLock lock(staging_state_mu_);
    for (const auto& [layer_idx, count] : expected_layer_chunks) {
      if (count == 0) continue;
      if (layer_idx >= num_weight_layers_) {
        arms_patch_layer = true;
        const size_t patch_pos = layer_idx - num_weight_layers_;
        if (patch_pos < delta_layers_.size()) {
          const size_t weight_layer_idx =
              delta_layers_[patch_pos].weight_layer_idx;
          if (uuid != 0 && staging_generation_[weight_layer_idx] == uuid) {
            already_at_uuid_weight_layers.insert(weight_layer_idx);
          }
        }
      } else if (staging_generation_[layer_idx] != uuid) {
        staging_generation_[layer_idx] = 0;
      }
    }
  }
  // The transport fires OnLayerDataReceived only for layers with a non-zero
  // expected count.
  //
  // The transport acks the final chunk to the sender before it runs the
  // receive callbacks, so H2d() may be called before OnLayerDataReceived has
  // run. Create the per-layer readiness signals here, before any data can
  // arrive, so that H2d() waits for them.
  //
  // A tree broadcast re-arms each receiver with the same uuid and the full
  // counts before every pipeline stage, so layers that already have a signal
  // or have been received under `uuid` are left alone.
  const bool signal_layers =
      GetReceiverTiling(uuid) != tpu_sync::rpc::HOST_TILING_MODE_DEFERRED;
  if (auto_h2d_) {
    // Auto-H2D copies each layer as it arrives, so resolve the device buffers
    // once per uuid, before any of its data can arrive. A re-arm of the same
    // uuid may race that uuid's in-flight H2Ds and must not rebind.
    bool is_new_uuid;
    {
      absl::MutexLock lock(pending_h2d_mu_);
      is_new_uuid = !pending_h2d_states_.contains(uuid);
    }
    if (is_new_uuid) {
      ABSL_RETURN_IF_ERROR(RefreshDeviceBuffers());
    }
  }
  std::vector<size_t> newly_armed_deferred;
  {
    absl::MutexLock lock(pending_h2d_mu_);
    bool is_new_uuid = !pending_h2d_states_.contains(uuid);
    auto& state = pending_h2d_states_[uuid];
    state.delta_round = state.delta_round || arms_patch_layer;
    if (is_new_uuid) {
      absl::MutexLock metrics_lock(metrics_mu_);
      metrics_.last_tiling_time_ms = 0.0;
      metrics_.last_tiled_bytes = 0;
    }
    size_t expected_layers = 0;
    for (const auto& [layer_idx, count] : expected_layer_chunks) {
      if (count == 0) continue;
      ++expected_layers;
      state.armed_layers.insert(layer_idx);
      if (state.tile_ready.contains(layer_idx) ||
          state.layer_futures.contains(layer_idx)) {
        continue;
      }
      std::shared_ptr<LayerTileReady> ready;
      if (signal_layers && layer_idx < num_layers_) {
        ready = std::make_shared<LayerTileReady>();
        state.tile_ready[layer_idx] = ready;
      } else if (!signal_layers && layer_idx < num_weight_layers_) {
        newly_armed_deferred.push_back(layer_idx);
      }
      // Without a signal, H2d() treats the layer as logical layout.
      SetLayerTileReady(layer_idx, std::move(ready));
      if (layer_idx < num_weight_layers_) {
        if (!state.patch_applied.contains(layer_idx)) {
          SetLayerPatchReady(layer_idx, nullptr);
        }
      } else if (delta_enabled()) {
        const size_t patch_pos = layer_idx - num_weight_layers_;
        if (patch_pos < delta_layers_.size()) {
          const size_t weight_layer_idx =
              delta_layers_[patch_pos].weight_layer_idx;
          if (!state.patch_applied.contains(weight_layer_idx) &&
              !already_at_uuid_weight_layers.contains(weight_layer_idx)) {
            auto patch_ready = std::make_shared<LayerTileReady>();
            state.patch_applied[weight_layer_idx] = patch_ready;
            SetLayerPatchReady(weight_layer_idx, std::move(patch_ready));
          }
        }
      }
    }
    state.expected_layers = expected_layers;
    if (state.delta_round) {
      CheckDeltaLayerConflictLocked(uuid, state);
    }
  }
  if (delta_enabled() && !newly_armed_deferred.empty()) {
    absl::MutexLock lock(staging_state_mu_);
    for (size_t layer_idx : newly_armed_deferred) {
      if (staging_generation_[layer_idx] != uuid) {
        staging_device_layout_[layer_idx] = false;
      }
    }
  }
  return RaidenManagerBase::RegisterExpectedLayerChunks(uuid,
                                                        expected_layer_chunks);
}

void WeightSynchronizerBase::CheckDeltaLayerConflictLocked(
    uint64_t uuid, PendingH2dState& state) {
  if (state.delta_runtime == nullptr) {
    state.delta_runtime = std::make_shared<DeltaRoundRuntime>();
  }
  if (state.delta_runtime->conflict_status.ok()) {
    for (size_t layer_idx : state.armed_layers) {
      if (layer_idx < num_weight_layers_) continue;
      const size_t patch_pos = layer_idx - num_weight_layers_;
      if (patch_pos >= delta_layers_.size()) continue;
      const size_t weight_layer_idx = delta_layers_[patch_pos].weight_layer_idx;
      if (state.armed_layers.contains(weight_layer_idx)) {
        state.delta_runtime->conflict_status = absl::InvalidArgumentError(
            absl::StrCat("transfer uuid=", uuid, " carries both weight layer ",
                         weight_layer_idx, " and its patch layer ", layer_idx));
        state.delta_runtime->aborted.store(true, std::memory_order_release);
        break;
      }
    }
  }
  if (!state.delta_runtime->conflict_status.ok()) {
    for (auto& [weight_layer_idx, patch_ready] : state.patch_applied) {
      patch_ready->Set(state.delta_runtime->conflict_status);
    }
  }
}

void WeightSynchronizerBase::OnTransferReceiveSpanRecorded(
    uint64_t uuid, double recv_span_ms) {
  if (!std::isfinite(recv_span_ms) || recv_span_ms < 0.0) return;
  absl::MutexLock lock(pending_h2d_mu_);
  pending_h2d_states_[uuid].transport_recv_span_ms = recv_span_ms;
}

absl::Status WeightSynchronizerBase::OnLayerDataReceived(size_t layer_idx,
                                                         uint64_t uuid) {
  ClearExplicitD2hLayer(layer_idx);
  const tpu_sync::rpc::HostTilingMode tiling = GetReceiverTiling(uuid);
  absl::MutexLock lock(pending_h2d_mu_);
  if (!h2d_pool_) {
    h2d_pool_ =
        std::make_unique<tpu_raiden::NumaThreadPool>(std::max(parallelism_, 4));
  }
  if (auto_h2d_) {
    active_h2d_uuids_.insert(uuid);
  }
  auto& state = pending_h2d_states_[uuid];
  if (auto_h2d_ && state.h2d_tracker == nullptr) {
    state.h2d_tracker = std::make_shared<H2dRoundTracker>();
  }
  std::shared_ptr<LayerTileReady> ready;
  if (auto it = state.tile_ready.find(layer_idx);
      it != state.tile_ready.end()) {
    ready = std::move(it->second);
    state.tile_ready.erase(it);
  } else {
    // Not armed via RegisterExpectedLayerChunksLocal().
    if (tiling != tpu_sync::rpc::HOST_TILING_MODE_DEFERRED) {
      ready = std::make_shared<LayerTileReady>();
    }
    SetLayerTileReady(layer_idx, ready);
    if (layer_idx < num_weight_layers_ &&
        !state.patch_applied.contains(layer_idx)) {
      SetLayerPatchReady(layer_idx, nullptr);
    }
  }
  const bool tile_in_place =
      tiling == tpu_sync::rpc::HOST_TILING_MODE_ON_ARRIVAL;
  const bool is_patch_layer = layer_idx >= num_weight_layers_;
  std::shared_ptr<LayerTileReady> patch_ready;
  state.armed_layers.insert(layer_idx);
  if (is_patch_layer) {
    state.delta_round = true;
    if (delta_enabled()) {
      const size_t patch_pos = layer_idx - num_weight_layers_;
      if (patch_pos < delta_layers_.size()) {
        const size_t weight_layer_idx =
            delta_layers_[patch_pos].weight_layer_idx;
        auto [it, inserted] = state.patch_applied.try_emplace(weight_layer_idx);
        if (inserted) {
          it->second = std::make_shared<LayerTileReady>();
          SetLayerPatchReady(weight_layer_idx, it->second);
        }
        patch_ready = it->second;
      }
    }
  }
  if (state.delta_round) {
    CheckDeltaLayerConflictLocked(uuid, state);
  }
  const bool copy_on_arrival = auto_h2d_;
  std::shared_ptr<DeltaRoundRuntime> delta_runtime = state.delta_runtime;
  std::shared_ptr<H2dRoundTracker> h2d_tracker = state.h2d_tracker;
  // Not NUMA-pinned: TileLayer()/H2dLayer()/ApplyDeltaPatchLayerOnArrival()
  // run each shard on its own node.
  state.layer_futures[layer_idx] = h2d_pool_->Schedule(
      [this, layer_idx, uuid, ready, patch_ready, tile_in_place,
       copy_on_arrival, is_patch_layer,
       delta_runtime = std::move(delta_runtime),
       h2d_tracker = std::move(h2d_tracker)]()
          -> absl::StatusOr<raiden::PjRtCopyFuture> {
        if (is_patch_layer) {
          // Patch buffers are host-only and relayed verbatim; release any
          // waiting PRE_TILED relay push immediately so forwarding overlaps
          // with local validate+apply+H2D (relay only reads P_i; apply only
          // reads P_i and writes W_i).
          if (ready != nullptr) ready->Set(absl::OkStatus());
          if (!copy_on_arrival) {
            return raiden::PjRtCopyFuture(std::vector<raiden::BufferHolder>{});
          }
          absl::StatusOr<raiden::PjRtCopyFuture> copy =
              ApplyDeltaPatchLayerOnArrival(layer_idx, uuid, delta_runtime,
                                            patch_ready,
                                            std::move(h2d_tracker));
          if (!copy.ok()) {
            delta_runtime->aborted.store(true, std::memory_order_release);
            if (patch_ready != nullptr) {
              patch_ready->Set(copy.status());
            }
          }
          return copy;
        }
        if (delta_runtime != nullptr &&
            delta_runtime->aborted.load(std::memory_order_acquire)) {
          if (ready != nullptr) {
            ready->Set(absl::CancelledError("Delta transfer aborted"));
          }
          return raiden::PjRtCopyFuture(std::vector<raiden::BufferHolder>{});
        }
        if (ready == nullptr) {
          // Logical-layout host buffers (raw device bytes with skip_tiling);
          // tile into a scratchpad.
          const bool skip_tiling = IsTilingSkipped(layer_idx, uuid);
          SetStagingDeviceLayout(layer_idx, skip_tiling);
          if (!copy_on_arrival) {
            return raiden::PjRtCopyFuture(std::vector<raiden::BufferHolder>{});
          }
          return H2dLayer(layer_idx, /*tile=*/!skip_tiling,
                          std::move(h2d_tracker));
        }
        // Pre-tiled data arrived in device layout and is used as is.
        absl::Status tile_status =
            tile_in_place ? TileLayer(layer_idx, uuid) : absl::OkStatus();
        ready->Set(tile_status);
        TF_RETURN_IF_ERROR(tile_status);
        SetStagingDeviceLayout(layer_idx, true);
        if (!copy_on_arrival) {
          return raiden::PjRtCopyFuture(std::vector<raiden::BufferHolder>{});
        }
        return H2dLayer(layer_idx, /*tile=*/false, std::move(h2d_tracker));
      });
  return absl::OkStatus();
}

WeightSynchronizerBase::TakenPendingH2d
WeightSynchronizerBase::TakeLayerFuturesWhenScheduled(uint64_t uuid) {
  absl::MutexLock lock(pending_h2d_mu_);
  // The transport releases its progress lock before invoking callbacks, so
  // another thread's OnLayerDataReceived may still be in flight when the
  // final chunk triggers OnDataReceived. Wait until every expected layer has
  // scheduled its future.
  auto all_layers_scheduled =
      [this, uuid]() ABSL_EXCLUSIVE_LOCKS_REQUIRED(pending_h2d_mu_) {
        auto it = pending_h2d_states_.find(uuid);
        return it == pending_h2d_states_.end() ||
               it->second.layer_futures.size() >= it->second.expected_layers;
      };
  pending_h2d_mu_.Await(absl::Condition(&all_layers_scheduled));
  TakenPendingH2d taken;
  auto it = pending_h2d_states_.find(uuid);
  if (it != pending_h2d_states_.end()) {
    taken.layer_futures = std::move(it->second.layer_futures);
    taken.patch_applied = std::move(it->second.patch_applied);
    taken.delta_round = it->second.delta_round;
    taken.delta_runtime = std::move(it->second.delta_runtime);
    taken.h2h_recv_span_ms = it->second.transport_recv_span_ms.value_or(0.0);
    taken.h2d_tracker = std::move(it->second.h2d_tracker);
    pending_h2d_states_.erase(it);
  }
  return taken;
}

absl::StatusOr<WeightSynchronizerBase::ValidatedDeltaShard>
WeightSynchronizerBase::ValidateDeltaShard(
    const DeltaPatchLayer& patch, size_t shard_idx, const xla::Shape& shape,
    uint64_t uuid, uint64_t base_generation,
    delta::tiling::StagingFormat format) const {
  const std::string context =
      absl::StrCat("transfer uuid=", uuid, " patch layer ",
                   patch.patch_layer_idx, " shard ", shard_idx, ": ");
  const xla::Layout device_layout =
      shape.has_layout() ? shape.layout() : xla::Layout();
  absl::StatusOr<delta::tiling::StagingLayout> layout =
      delta::tiling::StagingLayout::Create(shape, device_layout, format);
  if (!layout.ok()) {
    return absl::Status(layout.status().code(),
                        absl::StrCat(context, layout.status().message()));
  }
  const ShardBufferInfoBase& weight_shard =
      layers_[patch.weight_layer_idx].shards[shard_idx];
  if (weight_shard.host_ptr == nullptr ||
      layout->staging_bytes() > weight_shard.host_size) {
    return absl::InternalError(absl::StrCat(
        context, "weight staging of ", weight_shard.host_size,
        " bytes is smaller than the ", layout->staging_bytes(),
        " bytes its layout needs"));
  }
  const ShardBufferInfoBase& patch_shard =
      layers_[patch.patch_layer_idx].shards[shard_idx];
  const DeltaShardPlan& plan = patch.shards[shard_idx];
  const size_t num_segments = plan.source_boxes.size();
  const size_t segment_words = patch.segment_layout.total_words();
  const size_t expected_words = num_segments * segment_words;
  const size_t expected_bytes = expected_words * sizeof(uint32_t);
  if (patch_shard.host_ptr == nullptr ||
      patch_shard.host_size < expected_bytes ||
      (reinterpret_cast<uintptr_t>(patch_shard.host_ptr) % alignof(uint32_t)) !=
          0) {
    return absl::InternalError(absl::StrCat(
        context, "patch staging of ", patch_shard.host_size,
        " bytes is invalid or misaligned for ", expected_bytes, " bytes"));
  }
  const absl::Span<const uint32_t> words(
      reinterpret_cast<const uint32_t*>(patch_shard.host_ptr), expected_words);
  ValidatedDeltaShard out;
  out.layout = *std::move(layout);
  out.segments.reserve(num_segments);
  out.mappers.reserve(num_segments);
  for (size_t j = 0; j < num_segments; ++j) {
    const absl::Span<const uint32_t> seg_words =
        words.subspan(j * segment_words, segment_words);
    absl::StatusOr<delta::ValidatedSegment> segment = delta::ValidateSegment(
        patch.segment_layout, seg_words,
        {.base_generation = base_generation, .new_generation = uuid});
    if (!segment.ok()) {
      return absl::Status(
          segment.status().code(),
          absl::StrCat(context, "segment ", j, ": ",
                       segment.status().message()));
    }
    if (segment->status() != delta::SegmentStatus::kOk) {
      return absl::FailedPreconditionError(absl::StrCat(
          context, "segment ", j, " has status ",
          delta::SegmentStatusName(segment->status()),
          "; the sender must send this round in full"));
    }
    absl::StatusOr<delta::tiling::TiledIndexMapper> mapper =
        delta::tiling::TiledIndexMapper::Create(
            patch.global_dimensions, plan.source_boxes[j], plan.destination_box,
            *out.layout);
    if (!mapper.ok()) {
      return absl::Status(
          mapper.status().code(),
          absl::StrCat(context, "segment ", j, ": ",
                       mapper.status().message()));
    }
    out.segments.push_back(*std::move(segment));
    out.mappers.push_back(*std::move(mapper));
  }
  return out;
}

absl::StatusOr<uint64_t> WeightSynchronizerBase::ApplyValidatedDeltaShard(
    const DeltaPatchLayer& patch, size_t shard_idx,
    const ValidatedDeltaShard& validated) {
  const ShardBufferInfoBase& weight_shard =
      layers_[patch.weight_layer_idx].shards[shard_idx];
  const absl::Span<uint8_t> staging(
      const_cast<uint8_t*>(weight_shard.host_ptr),
      validated.layout->staging_bytes());
  uint64_t shard_applied = 0;
  for (size_t j = 0; j < validated.segments.size(); ++j) {
    const delta::tiling::TiledIndexMapper& mapper = validated.mappers[j];
    ABSL_ASSIGN_OR_RETURN(
        const delta::ApplyResult result,
        delta::ApplySegment(
            validated.segments[j], staging,
            [&mapper](absl::Span<const uint64_t> source_indices,
                      absl::Span<uint64_t> positions) {
              mapper.MapSorted(source_indices, positions);
            }));
    shard_applied += result.applied_elements;
  }
  return shard_applied;
}

absl::StatusOr<raiden::PjRtCopyFuture>
WeightSynchronizerBase::ApplyDeltaPatchLayerOnArrival(
    size_t patch_layer_idx, uint64_t uuid,
    std::shared_ptr<DeltaRoundRuntime> runtime,
    std::shared_ptr<LayerTileReady> patch_ready,
    std::shared_ptr<H2dRoundTracker> h2d_tracker) {
  DCHECK(runtime != nullptr);
  DCHECK(h2d_tracker != nullptr);
  if (runtime->aborted.load(std::memory_order_acquire)) {
    if (patch_ready != nullptr) {
      patch_ready->Set(absl::CancelledError("Delta transfer aborted"));
    }
    return raiden::PjRtCopyFuture(std::vector<raiden::BufferHolder>{});
  }
  if (!delta_enabled() || patch_layer_idx < num_weight_layers_ ||
      (patch_layer_idx - num_weight_layers_) >= delta_layers_.size()) {
    return absl::InvalidArgumentError(
        absl::StrCat("transfer uuid=", uuid, " unexpected patch layer ",
                     patch_layer_idx));
  }
  const DeltaPatchLayer& patch =
      delta_layers_[patch_layer_idx - num_weight_layers_];
  const size_t weight_layer_idx = patch.weight_layer_idx;

  // Snapshot shapes and staging state separately; never hold any mutex across
  // shard_pool_ .Await().
  std::vector<xla::Shape> shard_shapes;
  {
    absl::MutexLock holds_lock(buffer_holds_mu_);
    if (weights_unbound_) {
      return absl::FailedPreconditionError(
          "WeightSynchronizer device weights are unbound; call bind_weights() "
          "before a delta transfer.");
    }
    if (buffer_holds_.empty() || weight_layer_idx >= buffer_holds_.size() ||
        buffer_holds_[weight_layer_idx].size() < num_shards_) {
      return absl::FailedPreconditionError(
          absl::StrCat("transfer uuid=", uuid, " weight layer ",
                       weight_layer_idx, " has no bound device buffers"));
    }
    shard_shapes.reserve(num_shards_);
    for (size_t i = 0; i < num_shards_; ++i) {
      shard_shapes.push_back(buffer_holds_[weight_layer_idx][i].shape);
    }
  }

  uint64_t base_generation = 0;
  bool device_layout = false;
  {
    absl::MutexLock state_lock(staging_state_mu_);
    base_generation = staging_generation_[weight_layer_idx];
    device_layout = staging_device_layout_[weight_layer_idx];
  }
  if (base_generation == 0) {
    return absl::FailedPreconditionError(absl::StrCat(
        "transfer uuid=", uuid, " patches weight layer ", weight_layer_idx,
        ", whose host staging holds no known generation; it must be sent "
        "in full"));
  }
  const delta::tiling::StagingFormat format =
      device_layout ? delta::tiling::StagingFormat::kDeviceTiled
                    : delta::tiling::StagingFormat::kLogical;

  auto validated_shards =
      std::make_shared<std::vector<ValidatedDeltaShard>>(num_shards_);

  // Pass 1: validate all shards of this patch layer in parallel on shard_pool_.
  // If any shard fails, W_i's staging, device buffer, and generation remain
  // untouched. Measure per-shard validate execution inside the shard_pool_
  // lambda (taking max across shards, matching apply_us) so shard_pool_ FIFO
  // queue wait does not masquerade as validation CPU time.
  // Safe to capture `shard_shapes` and `layer_max_validate_us` by reference:
  // `tsl::JoinFutures` waits for every input future before `.Await()` returns.
  std::atomic<int64_t> layer_max_validate_us{0};
  absl::Status validate_status =
      ForEachShardNumaLocal(
          *shard_pool_,
          [this, &patch, &shard_shapes, validated_shards,
           &layer_max_validate_us, uuid, base_generation,
           format](size_t s) -> xla::Future<> {
            const absl::Time shard_validate_start = absl::Now();
            auto record_validate = absl::MakeCleanup([&]() {
              UpdateAtomicMax(layer_max_validate_us,
                              absl::ToInt64Microseconds(
                                  absl::Now() - shard_validate_start));
            });
            ABSL_ASSIGN_OR_RETURN((*validated_shards)[s],
                                  ValidateDeltaShard(patch, s, shard_shapes[s],
                                                     uuid, base_generation,
                                                     format));
            return absl::OkStatus();
          })
          .Await();
  runtime->validate_us.fetch_add(
      layer_max_validate_us.load(std::memory_order_relaxed),
      std::memory_order_relaxed);
  ABSL_RETURN_IF_ERROR(validate_status);
  if (runtime->aborted.load(std::memory_order_acquire)) {
    if (patch_ready != nullptr) {
      patch_ready->Set(absl::CancelledError("Delta transfer aborted"));
    }
    return raiden::PjRtCopyFuture(std::vector<raiden::BufferHolder>{});
  }

  // Pass 2: clear W_i's generation before mutating staging, then apply each
  // shard and immediately issue H2dShard on shard_pool_.
  SetStagingGeneration({weight_layer_idx}, 0);
  struct LayerTimings {
    std::atomic<int64_t> apply_us{0};
    std::atomic<int64_t> h2d_us{0};
  };
  auto timings = std::make_shared<LayerTimings>();
  auto layer_span =
      std::make_shared<LayerH2dSpan>(std::move(h2d_tracker), num_shards_);
  const bool tile = !device_layout;
  raiden::PjRtCopyFuture copy = raiden::PjRtCopyFuture::FromFuture(
      ForEachShardNumaLocal<raiden::BufferHolder>(
          *shard_pool_,
          [this, &patch, validated_shards, runtime, timings, weight_layer_idx,
           tile, layer_span = std::move(layer_span)](
              size_t s) -> xla::Future<raiden::BufferHolder> {
            const absl::Time shard_apply_start = absl::Now();
            absl::StatusOr<uint64_t> shard_applied =
                ApplyValidatedDeltaShard(patch, s, (*validated_shards)[s]);
            if (!shard_applied.ok()) {
              layer_span->OnShardDone();
              runtime->aborted.store(true, std::memory_order_release);
              return shard_applied.status();
            }
            UpdateAtomicMax(timings->apply_us,
                            absl::ToInt64Microseconds(absl::Now() -
                                                      shard_apply_start));
            runtime->applied_elements.fetch_add(*shard_applied,
                                                std::memory_order_relaxed);
            const absl::Time shard_h2d_start = absl::Now();
            layer_span->OnShardStart();
            absl::StatusOr<xla::Future<raiden::BufferHolder>> h2d_future =
                H2dShard(weight_layer_idx, s, tile);
            if (!h2d_future.ok()) {
              layer_span->OnShardDone();
              runtime->aborted.store(true, std::memory_order_release);
              return h2d_future.status();
            }
            auto [promise, timed_future] =
                xla::MakePromise<raiden::BufferHolder>();
            std::move(*h2d_future)
                .OnReady([promise = std::move(promise).ToShared(), timings,
                          runtime, shard_h2d_start, layer_span](
                             const absl::StatusOr<raiden::BufferHolder>&
                                 result) {
                  UpdateAtomicMax(timings->h2d_us,
                                  absl::ToInt64Microseconds(absl::Now() -
                                                            shard_h2d_start));
                  layer_span->OnShardDone();
                  if (!result.ok()) {
                    runtime->aborted.store(true, std::memory_order_release);
                  }
                  promise->Set(result);
                });
            return std::move(timed_future);
          }));
  auto on_copy_done = [runtime = std::move(runtime),
                       timings = std::move(timings),
                       patch_ready = std::move(patch_ready)](
                          const absl::Status& s) mutable {
    if (s.ok()) {
      runtime->apply_us.fetch_add(
          timings->apply_us.load(std::memory_order_relaxed),
          std::memory_order_relaxed);
      runtime->h2d_us.fetch_add(timings->h2d_us.load(std::memory_order_relaxed),
                                std::memory_order_relaxed);
    }
    if (patch_ready != nullptr) {
      patch_ready->Set(s);
    }
  };
  if (copy.future.IsValid()) {
    auto [promise, done] = xla::MakePromise();
    std::move(copy.future)
        .OnReady([promise = std::move(promise),
                  on_copy_done = std::move(on_copy_done)](
                     absl::Status s) mutable {
          on_copy_done(s);
          promise.Set(std::move(s));
        });
    copy.future = std::move(done);
  } else {
    on_copy_done(absl::OkStatus());
  }
  return copy;
}

absl::Status WeightSynchronizerBase::OnDataReceived(uint64_t uuid) {
  absl::Status status = OnDataReceivedInternal(uuid);
  if (!status.ok() && delta_enabled()) {
    RecordTransferFailure(uuid, status);
  }
  return status;
}

void WeightSynchronizerBase::RecordTransferFailure(uint64_t uuid,
                                                   const absl::Status& status) {
  LOG(ERROR) << "Weight transfer uuid=" << uuid << " failed: " << status;
  absl::MutexLock lock(completed_transfers_mu_);
  failed_transfers_.insert_or_assign(uuid, status);
  last_completed_transfer_status_ = status;
  last_completed_transfer_uuid_ = uuid;
  completed_transfers_.insert(uuid);
}

absl::Status WeightSynchronizerBase::OnDataReceivedInternal(uint64_t uuid) {
  auto set_patch_signals =
      [](absl::flat_hash_map<size_t, std::shared_ptr<LayerTileReady>>& signals,
         const absl::Status& status) {
        for (auto& [weight_layer_idx, ready] : signals) {
          ready->Set(status);
        }
      };
  const bool has_h2d_hooks = !auto_h2d_ && HasH2dHooks();
  auto record_completion = [this, uuid]() {
    if (uuid > 0) {
      absl::MutexLock lock(completed_transfers_mu_);
      completed_transfers_.insert(uuid);
      failed_transfers_.erase(uuid);
      last_completed_transfer_status_ = absl::OkStatus();
      last_completed_transfer_uuid_ = uuid;
    }
  };
  TakenPendingH2d taken = TakeLayerFuturesWhenScheduled(uuid);
  std::optional<absl::Status> patch_signal_status;
  auto release_patch_signals = absl::MakeCleanup([&]() {
    if (!taken.patch_applied.empty()) {
      set_patch_signals(
          taken.patch_applied,
          patch_signal_status.value_or(
              absl::InternalError("delta patch completion status unset")));
    }
  });
  auto finish = [&patch_signal_status](absl::Status status) {
    patch_signal_status = status;
    return status;
  };
  auto& layer_futures_map = taken.layer_futures;
  const bool is_delta_round = taken.delta_round;
  std::vector<size_t> received_layers;
  received_layers.reserve(layer_futures_map.size());
  for (const auto& [layer_idx, layer_future] : layer_futures_map) {
    received_layers.push_back(layer_idx);
  }
  std::sort(received_layers.begin(), received_layers.end());

  if (!auto_h2d_) {
    // Wait for all per-layer tasks scheduled by OnLayerDataReceived before
    // returning any error or invoking H2D hooks. For in-place uuids these tile
    // the host buffers so that a later H2d() can perform a raw copy.
    absl::Status first_error;
    for (auto& [layer_idx, tile_future] : layer_futures_map) {
      absl::Status s = tile_future.get().status();
      if (!s.ok() && first_error.ok()) {
        first_error = std::move(s);
      }
    }
    if (!first_error.ok()) {
      return finish(std::move(first_error));
    }
    if (is_delta_round) {
      if (has_h2d_hooks) {
        return finish(absl::UnimplementedError(
            "delta weight sync does not support H2D hooks"));
      }
      if (taken.delta_runtime != nullptr &&
          !taken.delta_runtime->conflict_status.ok()) {
        return finish(taken.delta_runtime->conflict_status);
      }
      // The caller's explicit H2d() copies the patched staging to device.
      absl::Status apply_status =
          ApplyDeltaRound(uuid, received_layers, taken.h2h_recv_span_ms);
      if (!apply_status.ok()) {
        return finish(std::move(apply_status));
      }
    } else {
      if (has_h2d_hooks) {
        // Copy to device (bracketed by the hooks) before recording completion
        // below, so a completed transfer implies updated device weights.
        ABSL_RETURN_IF_ERROR(finish(HookedH2d(uuid)));
      }
      if (delta_enabled()) {
        SetStagingGeneration(received_layers, uuid);
      }
      absl::MutexLock lock(metrics_mu_);
      metrics_.last_h2h_recv_span_ms = taken.h2h_recv_span_ms;
      metrics_.last_delta_applied_elements = 0;
      metrics_.last_delta_validate_ms = 0.0;
      metrics_.last_delta_apply_ms = 0.0;
      metrics_.last_delta_h2d_ms = 0.0;
    }
    auto& store = telemetry::RaidenMetricStore::GetGlobalMetricStore();
    if (store.IsCloudLoggingEnabled()) {
      store.FlushToCloudLogging("destination_receive", uuid);
    }
    record_completion();
    if (ABSL_PREDICT_FALSE(VLOG_IS_ON(1))) {
      std::string req_id;
      {
        absl::MutexLock lock(skip_tiling_mu_);
        auto it = uuid_to_req_id_.find(uuid);
        if (it != uuid_to_req_id_.end()) {
          req_id = std::move(it->second);
          uuid_to_req_id_.erase(it);
        }
      }
      VLOG(1) << "RAIDEN_DIAG recv OnDataReceived complete uuid=" << uuid
              << (req_id.empty() ? "" : absl::StrCat(" req_id=", req_id))
              << " h2d_time_ms=0 auto_h2d=false";
    }
    return finish(absl::OkStatus());
  }
  VLOG(1) << "Starting OnDataReceived (auto_h2d for uuid=" << uuid << ")...";
  auto erase_active_h2d = absl::MakeCleanup([this, uuid]() {
    absl::MutexLock lock(pending_h2d_mu_);
    active_h2d_uuids_.erase(uuid);
  });
  auto h2d_start = absl::Now();

  // Always drain EVERY per-layer future and EVERY already-issued PJRT H2D
  // copy before returning an error, so no task or DMA remains referencing host
  // staging buffers when a recovery round starts.
  absl::Status first_error;
  if (taken.delta_runtime != nullptr &&
      !taken.delta_runtime->conflict_status.ok()) {
    first_error = taken.delta_runtime->conflict_status;
  }
  std::vector<raiden::PjRtCopyFuture> futures_to_await;
  futures_to_await.reserve(layer_futures_map.size());
  size_t h2d_bytes = 0;
  for (auto& [layer_idx, layer_future] : layer_futures_map) {
    absl::StatusOr<raiden::PjRtCopyFuture> copy_future = layer_future.get();
    if (!copy_future.ok()) {
      if (first_error.ok()) {
        first_error = copy_future.status();
      }
      continue;
    }
    futures_to_await.push_back(*std::move(copy_future));
    h2d_bytes += LayerDeviceBytes(layer_idx);
  }
  if (!futures_to_await.empty()) {
    raiden::PjRtCopyFuture joined_future =
        raiden::JoinPjRtCopyFutures(futures_to_await);
    absl::Status await_status = joined_future.Await();
    if (!await_status.ok() && first_error.ok()) {
      first_error = std::move(await_status);
    }
  }
  if (!first_error.ok()) {
    return finish(std::move(first_error));
  }

  uint64_t delta_applied_elements = 0;
  double delta_validate_ms = 0.0;
  double delta_apply_ms = 0.0;
  double delta_h2d_ms = 0.0;
  if (is_delta_round) {
    std::vector<size_t> updated_weight_layers;
    updated_weight_layers.reserve(received_layers.size());
    size_t patched_count = 0;
    size_t full_count = 0;
    for (size_t layer_idx : received_layers) {
      if (layer_idx < num_weight_layers_) {
        updated_weight_layers.push_back(layer_idx);
        ++full_count;
      } else {
        const size_t patch_pos = layer_idx - num_weight_layers_;
        if (patch_pos < delta_layers_.size()) {
          const size_t weight_layer_idx =
              delta_layers_[patch_pos].weight_layer_idx;
          updated_weight_layers.push_back(weight_layer_idx);
          h2d_bytes += LayerDeviceBytes(weight_layer_idx);
          ++patched_count;
        }
      }
    }
    SetStagingGeneration(updated_weight_layers, uuid);
    if (taken.delta_runtime != nullptr) {
      delta_applied_elements = taken.delta_runtime->applied_elements.load(
          std::memory_order_relaxed);
      delta_validate_ms =
          static_cast<double>(taken.delta_runtime->validate_us.load(
              std::memory_order_relaxed)) /
          1000.0;
      delta_apply_ms =
          static_cast<double>(
              taken.delta_runtime->apply_us.load(std::memory_order_relaxed)) /
          1000.0;
      delta_h2d_ms =
          static_cast<double>(
              taken.delta_runtime->h2d_us.load(std::memory_order_relaxed)) /
          1000.0;
    }
    LOG(INFO) << "Delta weight transfer uuid=" << uuid << ": patched "
              << patched_count << " layers (" << delta_applied_elements
              << " elements), received " << full_count
              << " in full; validate_ms=" << delta_validate_ms
              << " apply_ms=" << delta_apply_ms << " h2d_ms=" << delta_h2d_ms;
  } else if (delta_enabled()) {
    SetStagingGeneration(received_layers, uuid);
  }

  double h2d_time_ms = absl::ToDoubleMilliseconds(absl::Now() - h2d_start);
  const H2dRoundSnapshot h2d_snap = taken.h2d_tracker != nullptr
                                        ? taken.h2d_tracker->Snapshot()
                                        : H2dRoundSnapshot{};
  double last_tiling_time_ms = 0.0;
  {
    absl::MutexLock lock(metrics_mu_);
    metrics_.last_h2d_time_ms = h2d_time_ms;
    metrics_.total_h2d_time_ms += h2d_time_ms;
    metrics_.last_h2d_bytes = h2d_bytes;
    metrics_.total_h2d_bytes += h2d_bytes;
    metrics_.last_h2h_recv_span_ms = taken.h2h_recv_span_ms;
    metrics_.last_h2d_active_ms = h2d_snap.active_ms;
    metrics_.last_h2d_span_ms = h2d_snap.span_ms;
    metrics_.last_h2d_work_ms = h2d_snap.work_ms;
    metrics_.last_delta_applied_elements = delta_applied_elements;
    metrics_.last_delta_validate_ms = delta_validate_ms;
    metrics_.last_delta_apply_ms = delta_apply_ms;
    metrics_.last_delta_h2d_ms = delta_h2d_ms;
    last_tiling_time_ms = metrics_.last_tiling_time_ms;
  }
  auto& store = telemetry::RaidenMetricStore::GetGlobalMetricStore();
  if (store.HasBackends()) {
    store.ObserveHistogram(
        telemetry::metric_names::kWeightSyncH2dTransferTimeMs, {}, h2d_time_ms);
    if (last_tiling_time_ms > 0.0) {
      store.ObserveHistogram(telemetry::metric_names::kWeightSyncTilingTimeMs,
                             {}, last_tiling_time_ms);
    }
    store.FlushToCloudLogging("destination_on_data_received", uuid);
  }
  record_completion();
  std::move(erase_active_h2d).Invoke();
  if (ABSL_PREDICT_FALSE(VLOG_IS_ON(1))) {
    std::string req_id;
    {
      absl::MutexLock lock(skip_tiling_mu_);
      auto it = uuid_to_req_id_.find(uuid);
      if (it != uuid_to_req_id_.end()) {
        req_id = std::move(it->second);
        uuid_to_req_id_.erase(it);
      }
    }
    VLOG(1) << "RAIDEN_DIAG recv OnDataReceived complete uuid=" << uuid
            << (req_id.empty() ? "" : absl::StrCat(" req_id=", req_id))
            << " h2d_time_ms=" << h2d_time_ms;
  }
  VLOG(1) << "Done with OnDataReceived (auto_h2d for uuid=" << uuid
          << ", h2d_time=" << h2d_time_ms << " ms).";
  return finish(absl::OkStatus());
}

void WeightSynchronizerBase::DrainPendingH2d() {
  // Runs in both auto_h2d modes: a receiver armed with an in-place tiling mode
  // holds LayerTileReady signals that H2d() (and a PRE_TILED relay push) wait
  // on, and WaitForTransferCompletion() waits on completed_transfers_. Neither
  // is released by anything else once the transport stops delivering data, so
  // the drain must cancel the signals and record the pending uuids regardless
  // of who issues the H2D.
  absl::flat_hash_map<uint64_t, PendingH2dState> pending_states;
  {
    absl::MutexLock lock(pending_h2d_mu_);
    pending_states = std::move(pending_h2d_states_);
    pending_h2d_states_.clear();
    active_h2d_uuids_.clear();
  }
  // Layers whose data never arrived will not be tiled.
  for (auto& [uuid, state] : pending_states) {
    if (state.delta_runtime != nullptr) {
      state.delta_runtime->aborted.store(true, std::memory_order_release);
    }
    for (auto& [layer_idx, ready] : state.tile_ready) {
      ready->Set(absl::CancelledError("Pending H2D was drained"));
    }
    for (auto& [weight_layer_idx, ready] : state.patch_applied) {
      ready->Set(absl::CancelledError("Pending H2D was drained"));
    }
  }

  if (pending_states.empty()) {
    // Legacy auto-H2D behavior: if no transfer ever completed, copy the host
    // buffers once so the device is not left stale. Without auto_h2d the
    // caller issues H2d() itself.
    if (!auto_h2d_) return;
    bool needs_h2d = false;
    {
      absl::MutexLock lock(completed_transfers_mu_);
      needs_h2d = completed_transfers_.empty();
    }
    if (needs_h2d) {
      auto status_or_future = H2d(0);
      if (status_or_future.ok()) {
        (void)status_or_future->Await();
      }
      absl::MutexLock lock(completed_transfers_mu_);
      completed_transfers_.insert(0);
      last_completed_transfer_status_ = absl::OkStatus();
      last_completed_transfer_uuid_ = 0;
    }
    return;
  }

  for (auto& [uuid, state] : pending_states) {
    std::vector<raiden::PjRtCopyFuture> futures_to_await;
    futures_to_await.reserve(state.layer_futures.size());
    for (auto& [layer_idx, layer_future] : state.layer_futures) {
      absl::StatusOr<raiden::PjRtCopyFuture> copy_future = layer_future.get();
      if (copy_future.ok()) {
        futures_to_await.push_back(*std::move(copy_future));
      }
    }
    if (!futures_to_await.empty()) {
      raiden::PjRtCopyFuture joined_future =
          raiden::JoinPjRtCopyFutures(futures_to_await);
      (void)joined_future.Await();
    }
    if (uuid > 0) {
      if (state.delta_round) {
        RecordTransferFailure(
            uuid,
            absl::CancelledError(absl::StrCat(
                "Delta transfer uuid=", uuid,
                " was drained before all layers arrived")));
      } else {
        absl::MutexLock lock(completed_transfers_mu_);
        completed_transfers_.insert(uuid);
        failed_transfers_.erase(uuid);
        last_completed_transfer_status_ = absl::OkStatus();
        last_completed_transfer_uuid_ = uuid;
      }
    }
  }
}

absl::Status WeightSynchronizerBase::WaitForTransferCompletion(uint64_t uuid) {
  absl::MutexLock lock(completed_transfers_mu_);
  auto condition_fn =
      +[](std::pair<absl::flat_hash_set<uint64_t>*, uint64_t>* p)
           ABSL_NO_THREAD_SAFETY_ANALYSIS {
             return p->second == 0 ? !p->first->empty()
                                   : p->first->contains(p->second);
           };
  std::pair<absl::flat_hash_set<uint64_t>*, uint64_t> ctx{&completed_transfers_,
                                                          uuid};
  completed_transfers_mu_.Await(absl::Condition(condition_fn, &ctx));
  if (uuid == 0) {
    return last_completed_transfer_status_;
  }
  if (auto it = failed_transfers_.find(uuid); it != failed_transfers_.end()) {
    return it->second;
  }
  return absl::OkStatus();
}

absl::Status WeightSynchronizerBase::RunInParallel(
    size_t count, absl::FunctionRef<absl::Status(size_t)> fn) {
  std::atomic<size_t> next{0};
  absl::Mutex error_mu;
  absl::Status first_error;
  std::atomic<bool> failed{false};
  auto work = [&]() {
    while (!failed.load(std::memory_order_relaxed)) {
      const size_t i = next.fetch_add(1, std::memory_order_relaxed);
      if (i >= count) return;
      if (absl::Status status = fn(i); !status.ok()) {
        absl::MutexLock lock(error_mu);
        if (first_error.ok()) first_error = std::move(status);
        failed.store(true, std::memory_order_relaxed);
      }
    }
  };
  std::vector<std::future<void>> helper_futures;
  {
    absl::MutexLock lock(pending_h2d_mu_);
    if (h2d_pool_ != nullptr && count > 1) {
      const size_t helpers = std::min(count, h2d_pool_->num_threads()) - 1;
      helper_futures.reserve(helpers);
      for (size_t h = 0; h < helpers; ++h) {
        helper_futures.push_back(h2d_pool_->Schedule(work));
      }
    }
  }
  work();
  for (std::future<void>& helper : helper_futures) {
    helper.get();
  }
  return first_error;
}

absl::Status WeightSynchronizerBase::ApplyDeltaRound(
    uint64_t uuid, const std::vector<size_t>& received_layers,
    double h2h_recv_span_ms) {
  const absl::Time start = absl::Now();
  // One unit of work: the patch buffer of one shard of one patch layer.
  struct ShardWork {
    const DeltaPatchLayer* patch = nullptr;
    size_t shard_idx = 0;
    uint64_t base_generation = 0;
    delta::tiling::StagingFormat format =
        delta::tiling::StagingFormat::kLogical;
    xla::Shape shape;
    ValidatedDeltaShard validated;
    uint64_t applied_elements = 0;
  };
  std::vector<ShardWork> work;
  std::vector<size_t> patched_layers;
  std::vector<size_t> full_layers;
  std::vector<const DeltaPatchLayer*> round_patches;
  for (size_t layer_idx : received_layers) {
    if (layer_idx < num_weight_layers_) {
      full_layers.push_back(layer_idx);
      continue;
    }
    const size_t patch_pos = layer_idx - num_weight_layers_;
    if (!delta_enabled() || patch_pos >= delta_layers_.size()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "transfer uuid=", uuid, " unexpected patch layer ", layer_idx));
    }
    const DeltaPatchLayer& patch = delta_layers_[patch_pos];
    round_patches.push_back(&patch);
    patched_layers.push_back(patch.weight_layer_idx);
  }

  // Snapshot buffer shapes and staging state separately so both
  // `buffer_holds_mu_` and `staging_state_mu_` remain leaf mutexes.
  work.reserve(round_patches.size() * num_shards_);
  {
    absl::MutexLock holds_lock(buffer_holds_mu_);
    if (weights_unbound_) {
      return absl::FailedPreconditionError(
          "WeightSynchronizer device weights are unbound; call bind_weights() "
          "before a delta transfer.");
    }
    for (const DeltaPatchLayer* patch : round_patches) {
      const size_t weight_layer_idx = patch->weight_layer_idx;
      if (buffer_holds_.empty() || weight_layer_idx >= buffer_holds_.size() ||
          buffer_holds_[weight_layer_idx].size() < num_shards_) {
        return absl::FailedPreconditionError(
            absl::StrCat("transfer uuid=", uuid, " weight layer ",
                         weight_layer_idx, " has no bound device buffers"));
      }
      for (size_t i = 0; i < num_shards_; ++i) {
        ShardWork shard_work;
        shard_work.patch = patch;
        shard_work.shard_idx = i;
        shard_work.shape = buffer_holds_[weight_layer_idx][i].shape;
        work.push_back(std::move(shard_work));
      }
    }
  }
  {
    absl::MutexLock state_lock(staging_state_mu_);
    for (ShardWork& shard_work : work) {
      const size_t weight_layer_idx = shard_work.patch->weight_layer_idx;
      const uint64_t base_generation = staging_generation_[weight_layer_idx];
      if (base_generation == 0) {
        return absl::FailedPreconditionError(absl::StrCat(
            "transfer uuid=", uuid, " patches weight layer ", weight_layer_idx,
            ", whose host staging holds no known generation; it must be sent "
            "in full"));
      }
      shard_work.base_generation = base_generation;
      shard_work.format = staging_device_layout_[weight_layer_idx]
                              ? delta::tiling::StagingFormat::kDeviceTiled
                              : delta::tiling::StagingFormat::kLogical;
    }
  }

  // Phase 1: validate everything. Nothing is modified if anything is wrong.
  ABSL_RETURN_IF_ERROR(
      RunInParallel(work.size(), [&](size_t w) -> absl::Status {
        ShardWork& shard_work = work[w];
        ABSL_ASSIGN_OR_RETURN(
            shard_work.validated,
            ValidateDeltaShard(*shard_work.patch, shard_work.shard_idx,
                               shard_work.shape, uuid,
                               shard_work.base_generation, shard_work.format));
        return absl::OkStatus();
      }));
  const absl::Time validated = absl::Now();

  // Phase 2: apply. From here on a failure leaves the patched layers without
  // a known generation.
  SetStagingGeneration(patched_layers, 0);
  ABSL_RETURN_IF_ERROR(
      RunInParallel(work.size(), [&](size_t w) -> absl::Status {
        ShardWork& shard_work = work[w];
        ABSL_ASSIGN_OR_RETURN(
            shard_work.applied_elements,
            ApplyValidatedDeltaShard(*shard_work.patch, shard_work.shard_idx,
                                     shard_work.validated));
        return absl::OkStatus();
      }));
  const absl::Time applied = absl::Now();

  SetStagingGeneration(patched_layers, uuid);
  SetStagingGeneration(full_layers, uuid);
  uint64_t applied_elements = 0;
  for (const ShardWork& shard_work : work) {
    applied_elements += shard_work.applied_elements;
  }
  const double validate_ms = absl::ToDoubleMilliseconds(validated - start);
  const double apply_ms = absl::ToDoubleMilliseconds(applied - validated);
  {
    absl::MutexLock lock(metrics_mu_);
    metrics_.last_h2h_recv_span_ms = h2h_recv_span_ms;
    metrics_.last_delta_applied_elements = applied_elements;
    metrics_.last_delta_validate_ms = validate_ms;
    metrics_.last_delta_apply_ms = apply_ms;
    metrics_.last_delta_h2d_ms = 0.0;
  }
  LOG(INFO) << "Delta weight transfer uuid=" << uuid << ": patched "
            << patched_layers.size() << " layers (" << applied_elements
            << " elements), received " << full_layers.size()
            << " in full; validate_ms=" << validate_ms
            << " apply_ms=" << apply_ms << " h2d_ms=0";
  return absl::OkStatus();
}

void WeightSynchronizerBase::StoreSkipTiling(
    uint64_t uuid, const tpu_sync::rpc::StartTransferRequest& request) {
  StoreSkipTilingLocal(uuid, request);
}

void WeightSynchronizerBase::StoreSkipTilingLocal(
    uint64_t uuid, const tpu_sync::rpc::StartTransferRequest& request) {
  std::vector<bool> skip = ExtractRequestSkipTiling(num_layers_, request);
  VLOG(1) << "[WeightSynchronizerBase] StoreSkipTiling uuid=" << uuid
          << " with " << request.skip_tiling_size()
          << " entries in StartTransferRequest";
  absl::MutexLock lock(skip_tiling_mu_);
  latest_skip_tiling_ = skip;
  uuid_to_skip_tiling_[uuid] = std::move(skip);
  if (!request.is_sender()) {
    const tpu_sync::rpc::HostTilingMode mode = request.host_tiling_mode();
    if (mode == tpu_sync::rpc::HOST_TILING_MODE_UNSPECIFIED ||
        mode == tpu_sync::rpc::HOST_TILING_MODE_DEFERRED) {
      receiver_tiling_.erase(uuid);
    } else {
      receiver_tiling_[uuid] = mode;
    }
  }
  if (ABSL_PREDICT_FALSE(VLOG_IS_ON(1))) {
    if (!request.req_id().empty()) {
      uuid_to_req_id_[uuid] = request.req_id();
    }
  }
}

bool WeightSynchronizerBase::RecordBlockPushShards(
    absl::Span<const int> shard_ids, uint64_t uuid) {
  // Count the shards delivered for `uuid` and report completion only once all
  // of them are in; H2d(uuid) copies all layers and shards and would otherwise
  // upload host buffers whose other shards are still in flight. An unrouted
  // stream carries every shard, so it completes at once (one H2D per stream,
  // as before).
  absl::MutexLock lock(block_push_shards_mu_);
  const size_t finished = block_push_shards_[uuid] += shard_ids.size();
  if (finished < num_shards_) {
    VLOG(1) << "OnBlockShardsReceived: uuid " << uuid << " has " << finished
            << " / " << num_shards_ << " shards; deferring H2D";
    return false;
  }
  return true;
}

absl::Status WeightSynchronizerBase::OnBlockShardsReceived(
    const std::vector<int>& block_ids, absl::Span<const int> shard_ids,
    uint64_t uuid) {
  // Legacy block pushes overwrite host staging directly with logical bytes
  // without calling RegisterExpectedLayerChunksLocal(), so clear any prior
  // in-place tiling / patch readiness and recorded staging state.
  MarkHostBufferUntiled();
  {
    absl::MutexLock lock(staging_state_mu_);
    if (delta_enabled()) {
      std::fill(staging_generation_.begin(), staging_generation_.end(), 0);
    }
    std::fill(staging_device_layout_.begin(), staging_device_layout_.end(),
              false);
  }
  if (!auto_h2d_ && !HasH2dHooks()) {
    return absl::OkStatus();
  }
  // Copy to device once every shard of this push has landed. Streams that
  // carry all shards (the default) complete immediately, i.e. one H2D per
  // incoming push.
  if (!RecordBlockPushShards(shard_ids, uuid)) {
    return absl::OkStatus();
  }
  if (!auto_h2d_) {
    return HookedH2d(uuid);
  }
  TF_ASSIGN_OR_RETURN(raiden::PjRtCopyFuture h2d_future, H2d(uuid));
  return h2d_future.Await();
}

void WeightSynchronizerBase::RegisterH2dStartHook(
    absl::AnyInvocable<void()> hook) {
  absl::MutexLock lock(h2d_hook_mu_);
  h2d_start_hook_ = std::move(hook);
}

void WeightSynchronizerBase::RegisterH2dEndHook(
    absl::AnyInvocable<void(const absl::Status&)> hook) {
  absl::MutexLock lock(h2d_hook_mu_);
  h2d_end_hook_ = std::move(hook);
}

bool WeightSynchronizerBase::HasH2dHooks() const {
  absl::MutexLock lock(h2d_hook_mu_);
  return h2d_start_hook_ != nullptr || h2d_end_hook_ != nullptr;
}

absl::Status WeightSynchronizerBase::PrepareHostBuffersForHookedH2d(
    uint64_t uuid) {
  ABSL_RETURN_IF_ERROR(RefreshDeviceBuffers());
  {
    absl::MutexLock lock(buffer_holds_mu_);
    if (weights_unbound_) {
      return absl::FailedPreconditionError(
          "WeightSynchronizer device weights are unbound; call bind_weights() "
          "before H2d.");
    }
    if (buffer_holds_.empty()) {
      return absl::OkStatus();
    }
  }
  ABSL_RETURN_IF_ERROR(WaitForAllExplicitD2h());
  ABSL_ASSIGN_OR_RETURN(const std::vector<bool> tile_layer,
                        PrepareH2dTiling(uuid, /*staged=*/nullptr));
  for (size_t layer_idx = 0; layer_idx < tile_layer.size(); ++layer_idx) {
    if (!tile_layer[layer_idx]) continue;
    ABSL_RETURN_IF_ERROR(TileLayer(layer_idx, uuid));
    auto ready = std::make_shared<LayerTileReady>();
    ready->Set(absl::OkStatus());
    SetLayerTileReady(layer_idx, std::move(ready));
    SetStagingDeviceLayout(layer_idx, true);
  }
  return absl::OkStatus();
}

absl::Status WeightSynchronizerBase::HookedH2d(uint64_t uuid) {
  absl::MutexLock lock(h2d_hook_mu_);
  const absl::Time pre_tile_start = absl::Now();
  // Finish all host tiling before invoking h2d_start_hook_ so the hook window
  // (e.g. serving pause) brackets only the device H2D copy. Pre-hook failures
  // return without invoking either hook.
  ABSL_RETURN_IF_ERROR(PrepareHostBuffersForHookedH2d(uuid));
  const absl::Time start_hook_start = absl::Now();
  if (h2d_start_hook_) {
    h2d_start_hook_();
  }
  const absl::Time h2d_start = absl::Now();
  absl::Status h2d_status = [&]() -> absl::Status {
    ABSL_ASSIGN_OR_RETURN(
        raiden::PjRtCopyFuture h2d_future,
        H2dImpl(uuid, /*staged=*/nullptr, /*host_buffers_pre_tiled=*/true));
    return h2d_future.Await();
  }();
  const absl::Time h2d_end = absl::Now();
  if (h2d_end_hook_) {
    h2d_end_hook_(h2d_status);
  }
  LOG(INFO) << "Hooked weight sync H2D uuid=" << uuid
            << " status=" << h2d_status << " pre_tile_ms="
            << absl::ToDoubleMilliseconds(start_hook_start - pre_tile_start)
            << " start_hook_ms="
            << absl::ToDoubleMilliseconds(h2d_start - start_hook_start)
            << " h2d_ms=" << absl::ToDoubleMilliseconds(h2d_end - h2d_start);
  return h2d_status;
}

void WeightSynchronizerBase::ForgetPushProgress(uint64_t uuid) {
  RaidenManagerBase::ForgetPushProgress(uuid);
  {
    absl::MutexLock lock(completed_transfers_mu_);
    completed_transfers_.erase(uuid);
    failed_transfers_.erase(uuid);
    if (last_completed_transfer_uuid_ == uuid) {
      last_completed_transfer_status_ = absl::OkStatus();
      last_completed_transfer_uuid_ = 0;
    }
  }
  {
    absl::MutexLock lock(block_push_shards_mu_);
    block_push_shards_.erase(uuid);
  }
  {
    absl::MutexLock lock(skip_tiling_mu_);
    uuid_to_skip_tiling_.erase(uuid);
    receiver_tiling_.erase(uuid);
    uuid_to_req_id_.erase(uuid);
  }
  {
    absl::MutexLock lock(d2h_mu_);
    completed_d2h_uuids_.erase(uuid);
    d2h_states_.erase(uuid);
  }
  absl::flat_hash_map<size_t, std::shared_ptr<LayerTileReady>> tile_ready;
  absl::flat_hash_map<size_t, std::shared_ptr<LayerTileReady>> patch_applied;
  {
    absl::MutexLock lock(pending_h2d_mu_);
    auto it = pending_h2d_states_.find(uuid);
    if (it != pending_h2d_states_.end()) {
      if (it->second.delta_runtime != nullptr) {
        it->second.delta_runtime->aborted.store(true,
                                                std::memory_order_release);
      }
      tile_ready = std::move(it->second.tile_ready);
      patch_applied = std::move(it->second.patch_applied);
      pending_h2d_states_.erase(it);
    }
  }
  // Layers whose data never arrived will not be tiled or patched.
  for (auto& [layer_idx, ready] : tile_ready) {
    ready->Set(absl::CancelledError("Receive was forgotten"));
  }
  for (auto& [weight_layer_idx, ready] : patch_applied) {
    ready->Set(absl::CancelledError("Receive was forgotten"));
  }
}

absl::StatusOr<absl::Span<const uint8_t>> WeightSynchronizerBase::GetHostBuffer(
    size_t layer_idx, size_t shard_idx) const {
  if (layer_idx >= layers_.size()) {
    return absl::OutOfRangeError(absl::StrCat("layer_idx ", layer_idx,
                                              " out of range: ", layers_.size(),
                                              " host layers"));
  }
  if (layers_[layer_idx].shards.empty()) {
    return absl::OutOfRangeError(absl::StrCat("shard_idx ", shard_idx,
                                              " out of range: layer ",
                                              layer_idx, " has no shards"));
  }
  std::optional<size_t> local_idx;
  if (local_shard_indices_.empty() && global_shard_indices_.empty()) {
    local_idx = shard_idx % layers_[layer_idx].shards.size();
  } else {
    if (!local_shard_indices_.empty()) {
      auto it = std::find_if(
          local_shard_indices_.begin(), local_shard_indices_.end(),
          [shard_idx](int idx) { return std::cmp_equal(idx, shard_idx); });
      if (it != local_shard_indices_.end()) {
        local_idx = static_cast<size_t>(
            std::distance(local_shard_indices_.begin(), it));
      }
    }
    if (!local_idx.has_value() && !global_shard_indices_.empty()) {
      auto git = std::find_if(
          global_shard_indices_.begin(), global_shard_indices_.end(),
          [shard_idx](int64_t idx) { return std::cmp_equal(idx, shard_idx); });
      if (git != global_shard_indices_.end()) {
        local_idx = static_cast<size_t>(
            std::distance(global_shard_indices_.begin(), git));
      }
    }
    // Match ResolveShardPushSchedules: an empty local_shard_indices_ denotes
    // the identity mapping [0, shards.size()), checked after
    // global_shard_indices_ so global entries take precedence over overlapping
    // local slots (e.g., global {0, 2, 4, 6} maps 2 -> slot 1).
    if (!local_idx.has_value() && local_shard_indices_.empty() &&
        shard_idx < layers_[layer_idx].shards.size()) {
      local_idx = shard_idx;
    }
    if (!local_idx.has_value()) {
      return absl::OutOfRangeError(absl::StrCat(
          "shard_idx ", shard_idx,
          " is not mapped to any local or global shard index on layer ",
          layer_idx));
    }
  }
  if (*local_idx >= layers_[layer_idx].shards.size()) {
    return absl::OutOfRangeError(
        absl::StrCat("shard_idx ", shard_idx, " maps to local slot ",
                     *local_idx, " which is out of range for layer ", layer_idx,
                     " (", layers_[layer_idx].shards.size(), " local shards)"));
  }
  const ShardBufferInfoBase& shard = layers_[layer_idx].shards[*local_idx];
  if (shard.host_ptr == nullptr) {
    return absl::FailedPreconditionError(absl::StrCat(
        "layer ", layer_idx, " shard ", shard_idx, " has no host buffer"));
  }
  return absl::Span<const uint8_t>(shard.host_ptr, shard.host_size);
}

void WeightSynchronizerBase::SetTestOnlyRateLimiters(
    std::shared_ptr<peregrine::v1::TestOnlyRateLimiter> egress,
    std::shared_ptr<peregrine::v1::TestOnlyRateLimiter> ingress) {
  RaidenManagerBase::SetTestOnlyRateLimiters(std::move(egress),
                                             std::move(ingress));
}

namespace {
using SteadyTimePoint = std::chrono::steady_clock::time_point;

SteadyTimePoint AddSteadySaturating(SteadyTimePoint base, absl::Duration d) {
  if (d <= absl::ZeroDuration()) return base;
  if (d == absl::InfiniteDuration() ||
      d >= absl::FromChrono(SteadyTimePoint::max() - base)) {
    return SteadyTimePoint::max();
  }
  return base + std::chrono::duration_cast<SteadyTimePoint::duration>(
                    absl::ToChronoNanoseconds(d));
}

absl::Status AnnotateReceiveStatus(const absl::Status& s,
                                   absl::string_view operation, uint64_t uuid) {
  // OSS Abseil status_macros.h lacks StatusBuilder; annotate directly.
  return absl::Status(s.code(), absl::StrCat(s.message(), "; ", operation,
                                             "(uuid=", uuid, ")"));
}

absl::StatusOr<VersionedReceiveSpec> BuildReceiveSpec(
    const tpu_sync::rpc::StartTransferRequest& req,
    const VersionedReceiveOptions& opts, size_t num_layers) {
  auto bad = [&](auto&&... parts) {
    return absl::InvalidArgumentError(absl::StrCat(
        "PrepareVersionedReceive(uuid=", req.uuid(), "): ", parts...));
  };
  auto check_layer = [&](int32_t layer, absl::string_view field) {
    return (layer < 0 || static_cast<size_t>(layer) >= num_layers)
               ? bad(field, " layer=", layer, " out of [0, ", num_layers, ")")
               : absl::OkStatus();
  };
  if (req.uuid() <= 0) return bad("requires positive uuid");
  if (req.is_sender()) return bad("requires is_sender=false");
  if (!tpu_sync::rpc::HostTilingMode_IsValid(req.host_tiling_mode())) {
    return bad("invalid host_tiling_mode=",
               static_cast<int>(req.host_tiling_mode()));
  }
  // Commit means the staged bytes are final, which needs on-arrival tiling to
  // finish first; that comes with H2D.
  if (req.host_tiling_mode() == tpu_sync::rpc::HOST_TILING_MODE_ON_ARRIVAL) {
    return absl::UnimplementedError(
        absl::StrCat("PrepareVersionedReceive(uuid=", req.uuid(),
                     "): HOST_TILING_MODE_ON_ARRIVAL is not supported yet"));
  }
  if (opts.drain_timeout < absl::ZeroDuration()) {
    return bad("negative drain_timeout=",
               absl::FormatDuration(opts.drain_timeout));
  }
  if (opts.receive_timeout < absl::ZeroDuration()) {
    return bad("negative receive_timeout=",
               absl::FormatDuration(opts.receive_timeout));
  }
  VersionedReceiveSpec spec{
      .version = opts.version,
      .host_tiling_mode =
          req.host_tiling_mode() == tpu_sync::rpc::HOST_TILING_MODE_UNSPECIFIED
              ? tpu_sync::rpc::HOST_TILING_MODE_DEFERRED
              : req.host_tiling_mode(),
      .skip_tiling = std::vector<bool>(num_layers, false),
      .expected_layer_chunks = std::vector<size_t>(num_layers, 0),
  };
  for (const auto& [layer, skip] : req.skip_tiling()) {
    ABSL_RETURN_IF_ERROR(check_layer(layer, "skip_tiling"));
    spec.skip_tiling[static_cast<size_t>(layer)] = skip;
  }
  for (const auto& [layer, count] : req.expected_layer_chunk_counts()) {
    ABSL_RETURN_IF_ERROR(check_layer(layer, "expected_layer_chunk_counts"));
    if (count < 0 ||
        static_cast<uint64_t>(count) > std::numeric_limits<size_t>::max()) {
      return bad("invalid chunk count=", count, " for layer=", layer);
    }
    spec.expected_layer_chunks[static_cast<size_t>(layer)] =
        static_cast<size_t>(count);
  }
  return spec;
}

absl::Status DescribeSpecMismatch(uint64_t uuid, const VersionedReceiveSpec& a,
                                  const VersionedReceiveSpec& b) {
  std::vector<std::string> d;
  if (a.version != b.version) {
    d.push_back(absl::StrCat("version (", a.version, " vs ", b.version, ")"));
  }
  if (a.host_tiling_mode != b.host_tiling_mode) {
    d.push_back(absl::StrCat(
        "host_tiling_mode (",
        tpu_sync::rpc::HostTilingMode_Name(a.host_tiling_mode), " vs ",
        tpu_sync::rpc::HostTilingMode_Name(b.host_tiling_mode), ")"));
  }
  if (a.skip_tiling != b.skip_tiling) d.push_back("skip_tiling");
  if (a.expected_layer_chunks != b.expected_layer_chunks) {
    d.push_back("expected_layer_chunks");
  }
  return absl::InvalidArgumentError(
      absl::StrCat("PrepareVersionedReceive(uuid=", uuid,
                   ") settings mismatch: ", absl::StrJoin(d, ", ")));
}
}  // namespace

absl::StatusOr<WeightSynchronizerBase::StagingReadPin>
WeightSynchronizerBase::StagingReadPin::Acquire(WeightSynchronizerBase& owner,
                                                const WeightVersion& version) {
  absl::MutexLock lock(owner.receive_state_mu_);
  if (owner.staged_version_ == nullptr ||
      owner.staged_version_->version != version) {
    return absl::NotFoundError(absl::StrCat(
        "staged version ", version, " is not held: staging buffer holds ",
        owner.staged_version_ != nullptr
            ? absl::StrCat(owner.staged_version_->version)
            : std::string("no version")));
  }
  if (owner.active_read_pins_ == 0) {
    owner.pinned_version_ = owner.staged_version_;
  }
  ++owner.active_read_pins_;
  return StagingReadPin(&owner, owner.staged_version_);
}

void WeightSynchronizerBase::StagingReadPin::Release() {
  WeightSynchronizerBase* owner = std::exchange(owner_, nullptr);
  std::shared_ptr<const StagedVersion> dropped_pin = std::move(staged_);
  if (owner == nullptr) return;
  std::shared_ptr<const StagedVersion> dropped_pinned;
  absl::MutexLock lock(owner->receive_state_mu_);
  DCHECK_GT(owner->active_read_pins_, 0)
      << "StagingReadPin::Release() without matching pin";
  if (owner->active_read_pins_ == 0) return;
  if (--owner->active_read_pins_ == 0) {
    dropped_pinned = std::move(owner->pinned_version_);
    owner->receive_event_signal_->Notify();
  }
}

void WeightSynchronizerBase::RetireIfDoneLocked(
    ReceiveEntry& e, std::vector<RetiredSession>& retired) {
  if (e.IsActive() || e.session == nullptr ||
      !e.session->GetDoneFuture().IsReady()) {
    return;
  }
  if (live_receive_uuids_.erase(e.uuid) == 0) return;
  retired.push_back(
      {.uuid = e.uuid, .forget_push_progress = true, .session = nullptr});
}

std::vector<uint64_t> WeightSynchronizerBase::CollectUndrainedSessionsLocked(
    uint64_t self_uuid, std::vector<RetiredSession>& retired,
    std::vector<tsl::Future<>>* absl_nullable futures_to_watch) {
  std::vector<ReceiveEntry*> done;
  std::vector<uint64_t> undrained;
  for (uint64_t id : live_receive_uuids_) {
    if (id == self_uuid) continue;
    auto it = receives_.find(id);
    DCHECK(it != receives_.end());
    if (it == receives_.end()) continue;
    ReceiveEntry& other = it->second;
    const bool ready = other.session->GetDoneFuture().IsReady();
    if (!other.IsActive() && ready) {
      done.push_back(&other);
    } else if (!ready) {
      undrained.push_back(id);
      if (futures_to_watch != nullptr && !other.done_watcher_attached) {
        other.done_watcher_attached = true;
        futures_to_watch->push_back(other.session->GetDoneFuture());
      }
    }
  }
  for (ReceiveEntry* entry : done) RetireIfDoneLocked(*entry, retired);
  std::sort(undrained.begin(), undrained.end());
  return undrained;
}

void WeightSynchronizerBase::RetireUnlocked(
    std::vector<RetiredSession>& retired) {
  for (const RetiredSession& r : retired) {
    if (r.forget_push_progress) ForgetPushProgress(r.uuid);
  }
  retired.clear();
}

void WeightSynchronizerBase::AttachSessionDoneWatchersUnlocked(
    absl::Span<tsl::Future<>> futures_to_watch) {
  for (tsl::Future<>& future : futures_to_watch) {
    future.OnReady([signal = receive_event_signal_](const absl::Status&) {
      signal->Notify();
    });
  }
}

void WeightSynchronizerBase::FailActiveLocked(
    ReceiveEntry& e, const absl::Status& status,
    std::vector<RetiredSession>* absl_nullable retired) {
  DCHECK(!status.ok());
  DCHECK(e.IsActive() && active_receive_uuid_ == e.uuid);
  e.session->Finish(status);
  const absl::Status session_status = e.session->GetStatus();
  e.outcome = !session_status.ok() ? session_status : status;
  e.phase = ReceivePhase::kFailed;
  active_receive_uuid_ = 0;
  finished_receive_uuids_.push_back(e.uuid);
  // Free backing storage (`clear()` keeps capacity); unused once finished.
  std::vector<size_t>().swap(e.spec.expected_layer_chunks);
  if (retired != nullptr) RetireIfDoneLocked(e, *retired);
  receive_event_signal_->Notify();
}

void WeightSynchronizerBase::CommitActiveLocked(
    ReceiveEntry& e, std::vector<RetiredSession>& retired) {
  DCHECK(e.phase == ReceivePhase::kReady && active_receive_uuid_ == e.uuid &&
         active_read_pins_ == 0 && staged_version_ == nullptr);
  staged_version_ = std::make_shared<const StagedVersion>(
      StagedVersion{.uuid = e.uuid,
                    .version = e.spec.version,
                    .host_tiling_mode = e.spec.host_tiling_mode,
                    .skip_tiling = e.spec.skip_tiling});
  e.phase = ReceivePhase::kCommitted;
  e.outcome = absl::OkStatus();
  active_receive_uuid_ = 0;
  finished_receive_uuids_.push_back(e.uuid);
  // Free backing storage (`clear()` keeps capacity); unused once finished.
  std::vector<size_t>().swap(e.spec.expected_layer_chunks);
  RetireIfDoneLocked(e, retired);
  receive_event_signal_->Notify();
  LOG(INFO) << "Committed receive uuid=" << e.uuid << " of " << e.spec.version;
}

void WeightSynchronizerBase::CompleteVersionedReceivesLocked(
    std::vector<RetiredSession>& retired) {
  if (active_receive_uuid_ != 0) {
    ReceiveEntry& e = receives_.at(active_receive_uuid_);
    if (e.phase == ReceivePhase::kReady) {
      // Pushes call Finish() only while they are still in progress, so once a
      // session is done only this class can change its status, and only under
      // receive_state_mu_. Read GetDoneFuture().IsReady() first for that
      // reason.
      const bool done = e.session->GetDoneFuture().IsReady();
      const absl::Status status = e.session->GetStatus();
      if (!status.ok()) {
        LOG(WARNING) << "Receive uuid=" << e.uuid << " failed: " << status;
        FailActiveLocked(e, status, &retired);
      } else if (done) {
        CommitActiveLocked(e, retired);
      } else if (!e.session->IsDraining() &&
                 e.session->deadline() <= std::chrono::steady_clock::now()) {
        // A session checks its deadline only when data arrives, so a receive
        // whose sender stopped is timed out here. A session that finished is
        // already draining, so it is not timed out. A push that finishes the
        // session right after the IsDraining() check still loses to the
        // timeout, as in KV.
        const absl::Status timed_out = absl::DeadlineExceededError(
            absl::StrCat("Receive uuid=", e.uuid, " timed out"));
        LOG(WARNING) << timed_out;
        FailActiveLocked(e, timed_out, &retired);
      }
    }
  }
  // Retire any settled inactive sessions before checking for evictions.
  std::vector<ReceiveEntry*> settled;
  for (uint64_t id : live_receive_uuids_) {
    auto it = receives_.find(id);
    DCHECK(it != receives_.end());
    if (it != receives_.end() && !it->second.IsActive() &&
        it->second.session->GetDoneFuture().IsReady()) {
      settled.push_back(&it->second);
    }
  }
  for (ReceiveEntry* entry : settled) RetireIfDoneLocked(*entry, retired);
  while (finished_receive_uuids_.size() > max_finished_receives_) {
    const uint64_t oldest = finished_receive_uuids_.front();
    if (live_receive_uuids_.contains(oldest)) break;
    auto it = receives_.find(oldest);
    DCHECK(it != receives_.end());
    retired.push_back({.uuid = oldest,
                       .forget_push_progress = false,
                       .session = std::move(it->second.session)});
    receives_.erase(it);
    finished_receive_uuids_.pop_front();
  }
}

absl::StatusOr<WeightSynchronizerBase::ReceivePhase>
WeightSynchronizerBase::CheckActiveReceiveLocked(
    ReceiveEntry& e, const VersionedReceiveSpec* absl_nullable expected_spec,
    std::vector<RetiredSession>& retired) {
  if (!e.IsActive()) {
    if (e.phase == ReceivePhase::kCommitted) {
      return absl::FailedPreconditionError(
          absl::StrCat("Prepare refused: receive uuid=", e.uuid,
                       " already committed version ", e.spec.version));
    }
    return absl::AbortedError(
        absl::StrCat("Prepare refused: receive uuid=", e.uuid,
                     " already failed: ", e.outcome.ToString()));
  }
  if (expected_spec != nullptr && e.spec != *expected_spec) {
    return DescribeSpecMismatch(e.uuid, e.spec, *expected_spec);
  }
  if (absl::Status s = e.session->GetStatus(); !s.ok()) {
    FailActiveLocked(e, s, &retired);
    return AnnotateReceiveStatus(s, "PrepareVersionedReceive", e.uuid);
  }
  return e.phase;
}

absl::Status WeightSynchronizerBase::StartOrFailPendingReceiveLocked(
    ReceiveEntry& e, std::vector<RetiredSession>& retired) {
  absl::Status started = e.session->Start();
  if (!started.ok()) {
    FailActiveLocked(e, started, &retired);
    return e.outcome;
  }
  e.phase = ReceivePhase::kReady;
  receive_event_signal_->Notify();
  return absl::OkStatus();
}

absl::Status WeightSynchronizerBase::FormatDrainTimeoutErrorLocked(
    uint64_t uuid, absl::Span<const uint64_t> undrained) const {
  std::string msg =
      absl::StrCat("Prepare of uuid=", uuid, " timed out waiting for drain");
  // active_read_pins_ > 0 and !undrained.empty() are mutually exclusive
  // (a kReady receive starts only after active_read_pins_ == 0 with
  // staged_version_ cleared); keep both branches defensively.
  if (active_read_pins_ > 0) {
    absl::StrAppend(&msg, "; active read pins: ", active_read_pins_);
    if (pinned_version_ != nullptr) {
      absl::StrAppend(&msg, " of ", pinned_version_->version);
    }
  }
  if (!undrained.empty()) {
    absl::StrAppend(&msg, "; earlier sessions still running: [",
                    absl::StrJoin(undrained, ", "), "]");
  }
  return absl::DeadlineExceededError(msg);
}

absl::StatusOr<WeightSynchronizerBase::ReceivePhase>
WeightSynchronizerBase::RegisterOrJoinReceive(
    uint64_t uuid, VersionedReceiveSpec spec, absl::Time caller_deadline,
    std::shared_ptr<TransferSession> candidate_session) {
  std::vector<RetiredSession> retired;
  absl::Cleanup retire = [&] { RetireUnlocked(retired); };
  absl::MutexLock lock(receive_state_mu_);

  // Existing receive (e.g., another sender joining the same transfer): reject
  // if inactive/mismatched/failed, or return its active phase.
  if (auto it = receives_.find(uuid); it != receives_.end()) {
    return CheckActiveReceiveLocked(it->second, &spec, retired);
  }

  // New receive: settle any ready receive, unstage prior version, and
  // supersede any active receive.
  CompleteVersionedReceivesLocked(retired);
  staged_version_.reset();
  if (active_receive_uuid_ != 0) {
    auto active_it = receives_.find(active_receive_uuid_);
    DCHECK(active_it != receives_.end());
    if (active_it != receives_.end()) {
      FailActiveLocked(
          active_it->second,
          absl::AbortedError(
              absl::StrCat("Replaced by newer receive uuid=", uuid)),
          &retired);
    }
  }
  auto [it, inserted] = receives_.emplace(
      uuid, ReceiveEntry{.uuid = uuid,
                         .spec = std::move(spec),
                         .session = std::move(candidate_session),
                         .phase = ReceivePhase::kPending,
                         .drain_deadline = caller_deadline});
  DCHECK(inserted);
  const bool live_inserted = live_receive_uuids_.insert(uuid).second;
  DCHECK(live_inserted);
  active_receive_uuid_ = uuid;

  // Fast path: when staging is free, register and Start() atomically.
  if (active_read_pins_ == 0 &&
      CollectUndrainedSessionsLocked(uuid, retired).empty()) {
    ABSL_RETURN_IF_ERROR(StartOrFailPendingReceiveLocked(it->second, retired));
    return ReceivePhase::kReady;
  }
  return ReceivePhase::kPending;
}

absl::Status WeightSynchronizerBase::WaitForStagingDrainAndStart(
    uint64_t uuid, absl::Time caller_deadline) {
  while (true) {
    uint64_t observed_counter = 0;
    absl::Time wait_deadline = caller_deadline;
    {
      std::vector<RetiredSession> retired;
      std::vector<tsl::Future<>> futures_to_watch;
      absl::Cleanup post_unlock = [&] {
        RetireUnlocked(retired);
        AttachSessionDoneWatchersUnlocked(absl::MakeSpan(futures_to_watch));
      };
      absl::MutexLock lock(receive_state_mu_);

      // Sample before checking state so any subsequent event bumps counter past
      // observed_counter.
      observed_counter = receive_event_signal_->Counter();

      auto it = receives_.find(uuid);
      if (it == receives_.end()) {
        return absl::AbortedError(
            absl::StrCat("Prepare refused: receive uuid=", uuid, " ended"));
      }
      ReceiveEntry& e = it->second;
      ABSL_ASSIGN_OR_RETURN(
          const ReceivePhase phase,
          CheckActiveReceiveLocked(e, /*expected_spec=*/nullptr, retired));
      if (phase == ReceivePhase::kReady) return absl::OkStatus();

      if (!e.done_watcher_attached) {
        e.done_watcher_attached = true;
        futures_to_watch.push_back(e.session->GetDoneFuture());
      }

      std::vector<uint64_t> undrained =
          CollectUndrainedSessionsLocked(uuid, retired, &futures_to_watch);
      if (active_read_pins_ == 0 && undrained.empty()) {
        // Check readiness before deadline so drain_timeout == 0 succeeds on a
        // free buffer.
        return StartOrFailPendingReceiveLocked(e, retired);
      }

      wait_deadline = std::min(caller_deadline, e.drain_deadline);
      const absl::Time now = absl::Now();
      if (now >= wait_deadline) {
        absl::Status err = FormatDrainTimeoutErrorLocked(uuid, undrained);
        if (wait_deadline >= e.drain_deadline || now >= e.drain_deadline) {
          FailActiveLocked(e, err, &retired);
          return e.outcome;
        }
        return err;
      }

      // Retire finished sessions or attach OnReady watchers unlocked before
      // waiting.
      if (!retired.empty() || !futures_to_watch.empty()) continue;
    }

    receive_event_signal_->WaitUntilCounterChanges(observed_counter,
                                                   wait_deadline);
  }
}

absl::Status WeightSynchronizerBase::PrepareVersionedReceive(
    const tpu_sync::rpc::StartTransferRequest& request,
    const VersionedReceiveOptions& options) {
  ABSL_ASSIGN_OR_RETURN(VersionedReceiveSpec spec,
                        BuildReceiveSpec(request, options, num_layers_));
  if (auto_h2d_ || HasH2dHooks()) {
    return absl::UnimplementedError(absl::StrCat(
        "PrepareVersionedReceive(uuid=", request.uuid(),
        "): versioned receives do not run automatic or hooked H2D (engine has ",
        auto_h2d_ ? "auto_h2d" : "H2D hooks",
        "); use an engine without auto_h2d or H2D hooks and call H2d(version) "
        "after the receive commits"));
  }
  if (delta_enabled()) {
    return absl::UnimplementedError(absl::StrCat(
        "PrepareVersionedReceive(uuid=", request.uuid(),
        "): versioned receives do not support delta weight sync"));
  }
  const uint64_t uuid = static_cast<uint64_t>(request.uuid());
  const absl::Duration drain_wait =
      (options.receive_timeout > absl::ZeroDuration() &&
       options.receive_timeout < options.drain_timeout)
          ? options.receive_timeout
          : options.drain_timeout;
  const absl::Time caller_deadline = absl::Now() + drain_wait;
  const SteadyTimePoint session_deadline =
      (options.receive_timeout > absl::ZeroDuration() &&
       options.receive_timeout != absl::InfiniteDuration())
          ? AddSteadySaturating(std::chrono::steady_clock::now(),
                                options.receive_timeout)
          : SteadyTimePoint::max();
  ABSL_ASSIGN_OR_RETURN(
      std::shared_ptr<TransferSession> candidate_session,
      WeightReceiveSession::CreatePushReceiveSession(
          {WeightTransferSpec{.bundle_id = 0, .request = request}},
          WeightReceiveSessionOptions{.deadline = session_deadline}));

  ABSL_ASSIGN_OR_RETURN(
      const ReceivePhase phase,
      RegisterOrJoinReceive(uuid, std::move(spec), caller_deadline,
                            std::move(candidate_session)));
  if (phase == ReceivePhase::kReady) return absl::OkStatus();
  return WaitForStagingDrainAndStart(uuid, caller_deadline);
}

void WeightSynchronizerBase::FailVersionedReceive(uint64_t uuid,
                                                  absl::Status status) {
  DCHECK(!status.ok()) << "FailVersionedReceive requires a non-OK status";
  if (status.ok()) {
    status = absl::InternalError("FailVersionedReceive called with OK status");
  }
  std::vector<RetiredSession> retired;
  absl::Cleanup retire = [&] { RetireUnlocked(retired); };
  absl::MutexLock lock(receive_state_mu_);
  CompleteVersionedReceivesLocked(retired);
  auto it = receives_.find(uuid);
  if (it != receives_.end() && it->second.IsActive()) {
    FailActiveLocked(it->second, status, &retired);
  }
}

absl::StatusOr<VersionedReceiveAwaitResult>
WeightSynchronizerBase::AwaitVersionedReceive(uint64_t uuid,
                                              absl::Duration timeout,
                                              CancelScope& cancel_scope) {
  if (timeout < absl::ZeroDuration()) {
    return absl::InvalidArgumentError(
        absl::StrCat("AwaitVersionedReceive(uuid=", uuid,
                     "): negative timeout=", absl::FormatDuration(timeout)));
  }
  const absl::Time wait_deadline = (timeout == absl::ZeroDuration())
                                       ? absl::InfinitePast()
                                       : (absl::Now() + timeout);
  // Registered lazily once we need to block, outside receive_state_mu_ so
  // destroying it never holds a lock its callback takes.
  std::optional<CancelScope::Registration> cancel_reg;
  while (true) {
    uint64_t observed_counter = 0;
    absl::Time wake_deadline = wait_deadline;
    {
      std::vector<RetiredSession> retired;
      std::vector<tsl::Future<>> futures_to_watch;
      absl::Cleanup post_unlock = [&] {
        RetireUnlocked(retired);
        AttachSessionDoneWatchersUnlocked(absl::MakeSpan(futures_to_watch));
      };
      absl::MutexLock lock(receive_state_mu_);

      // Sample before checking state so any subsequent event bumps counter past
      // observed_counter.
      observed_counter = receive_event_signal_->Counter();
      CompleteVersionedReceivesLocked(retired);
      auto it = receives_.find(uuid);
      if (it == receives_.end()) {
        return absl::NotFoundError(
            absl::StrCat("AwaitVersionedReceive(uuid=", uuid,
                         "): unknown or forgotten transfer"));
      }
      ReceiveEntry& e = it->second;
      if (e.phase == ReceivePhase::kCommitted) {
        return VersionedReceiveAwaitResult{
            .state = VersionedReceiveState::kCommitted,
            .version = e.spec.version};
      }
      if (e.phase == ReceivePhase::kFailed) {
        return AnnotateReceiveStatus(e.outcome, "AwaitVersionedReceive", uuid);
      }
      if (cancel_scope.cancelled()) {
        return absl::CancelledError(
            absl::StrCat("AwaitVersionedReceive(uuid=", uuid, "): cancelled"));
      }
      const absl::Time now = absl::Now();
      if (now >= wait_deadline) {
        return VersionedReceiveAwaitResult{
            .state = VersionedReceiveState::kInProgress,
            .version = e.spec.version};
      }

      if (!e.done_watcher_attached) {
        e.done_watcher_attached = true;
        futures_to_watch.push_back(e.session->GetDoneFuture());
      }
      // Cap the sleep to the session deadline when active and not draining so
      // receive timeouts settle without polling.
      if (e.phase == ReceivePhase::kReady && !e.session->IsDraining()) {
        const SteadyTimePoint session_deadline = e.session->deadline();
        if (session_deadline != SteadyTimePoint::max()) {
          const SteadyTimePoint steady_now = std::chrono::steady_clock::now();
          if (session_deadline <= steady_now) continue;
          wake_deadline =
              std::min(wake_deadline,
                       now + absl::FromChrono(session_deadline - steady_now));
        }
      }

      // Retire finished sessions or attach OnReady watchers unlocked before
      // waiting.
      if (!retired.empty() || !futures_to_watch.empty()) continue;
    }

    if (!cancel_reg.has_value()) {
      absl::StatusOr<CancelScope::Registration> reg = cancel_scope.OnCancel(
          [signal = receive_event_signal_] { signal->Notify(); });
      if (reg.ok()) {
        cancel_reg.emplace(*std::move(reg));
      } else {
        // Already cancelled; re-check so a settled result still wins over
        // cancellation.
        continue;
      }
    }

    receive_event_signal_->WaitUntilCounterChanges(observed_counter,
                                                   wake_deadline);
  }
}

absl::StatusOr<std::shared_ptr<TransferSession>>
WeightSynchronizerBase::GetSession(uint64_t uuid) const {
  absl::MutexLock lock(receive_state_mu_);
  auto it = receives_.find(uuid);
  if (it == receives_.end()) {
    return absl::NotFoundError(
        absl::StrCat("No receive session for uuid=", uuid));
  }
  return it->second.session;
}

}  // namespace weight_sync
}  // namespace tpu_raiden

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

#ifndef THIRD_PARTY_TPU_RAIDEN_TPU_RAIDEN_TRANSPORT_BLOCK_TRANSPORT_DELEGATE_H_
#define THIRD_PARTY_TPU_RAIDEN_TPU_RAIDEN_TRANSPORT_BLOCK_TRANSPORT_DELEGATE_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <thread>  // NOLINT
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "tpu_sync/transport/lib/raw_buffer_transport_delegate.h"
#include "tpu_sync/transport/transfer_session.h"

namespace tpu_raiden {
namespace transport {

// Represents a contiguous span of memory within a block transport operation.
struct BlockChunk {
  // Pointer to the local host memory address of this chunk.
  uint8_t* ptr = nullptr;
  // Length of this memory chunk in bytes.
  size_t size = 0;
  // Remote address of this chunk when the receiver's layout is known;
  // nullptr otherwise.
  uint8_t* raddr = nullptr;
};

// Receiver-side expectation contract for one plan-declared (pool-keyed)
// transfer. The transport keeps a single progress map for every push; a
// registered plan supplies this spec and switches the expectation source for
// its uuid from the wire header's per-push parallelism to the plan's global
// per-pool push count. expected_pools retires all progress records for the
// uuid once the final declared pool completes.
struct PoolPushProgressSpec {
  size_t expected_pushes = 0;
  size_t expected_pools = 0;
};

// Placement of one shard of a delegate's buffers. Descriptive only: the wire
// (chunk headers, shard masks) keeps addressing shards by `local_index`.
struct ShardInfo {
  // Position of the shard within this delegate, i.e. the `shard_idx` passed to
  // GetHostBuffer() and carried in chunk headers.
  int local_index = 0;
  // Index of the shard in the full sharding of the tensor across every
  // manager and host (e.g. its mesh position), or -1 when unknown. Not
  // necessarily `rank * num_shards + local_index`; only equal to that under a
  // uniform split.
  int64_t global_index = -1;
  // NUMA node of the device backing the shard, or -1 when unknown.
  int numa_node = -1;
};

// Delegate interface for BlockTransport inheriting raw memory primitives.
class BlockTransportDelegate : public lib::RawBufferTransportDelegate {
 public:
  ~BlockTransportDelegate() override = default;

  // Explicit-destination (op=6) pushes normally ride a registered transfer
  // plan. Legacy uniform-layer delegates accept plan-less explicit pushes
  // (the ad-hoc H2H contract); pool-mode delegates reject them so that a
  // mis-addressed push cannot resolve chunks against a bystander pool's
  // host mirror.
  virtual bool AcceptsPlanlessExplicitPush(uint64_t uuid) const { return true; }

  // The transport address space is historically one block array per manager
  // layer. Explicit pool tables widen that address space to one block array
  // per pool without changing the wire's integer index.
  virtual size_t num_block_arrays() const { return num_layers(); }

  // Geometry and host bounds for one wire-addressable block array. Legacy
  // delegates inherit the uniform layer behavior; pool-aware delegates may
  // map an array to an interior range of a different backing storage. When
  // |uuid| is non-zero, resolves the host staging buffer leased to |uuid| for
  // |block_array_idx|.
  virtual size_t block_bytes(size_t block_array_idx) const {
    return slice_byte_size();
  }
  // Returns the host bytes addressable for |block_array_idx| and |shard_idx|
  // (under |uuid|'s staging lease when |uuid| is non-zero). An OK empty span
  // whose data() is nullptr means the delegate exposes no flat host base for
  // the array (only per-block pointers), so callers cannot bounds-check
  // against it. A non-OK status means the span could not be resolved, e.g.
  // no staging slot is leased for |uuid|, the array does not fit its
  // backing host buffer, or |block_array_idx| / |shard_idx| is out of range.
  // The default views GetHostBuffer(): a target without a host buffer yields
  // the OK empty span, and every other error propagates (e.g. OutOfRange for
  // a bad |block_array_idx| or a layer with no shards).
  virtual absl::StatusOr<absl::Span<const uint8_t>> GetBlockArrayHostSpan(
      size_t block_array_idx, size_t shard_idx, uint64_t uuid = 0) {
    absl::StatusOr<absl::Span<const uint8_t>> host_buffer =
        std::as_const(*this).GetHostBuffer(block_array_idx, shard_idx);
    if (absl::IsFailedPrecondition(host_buffer.status())) {
      // No host buffer: this delegate exposes no flat host base (see above).
      return absl::Span<const uint8_t>();
    }
    ABSL_RETURN_IF_ERROR(host_buffer.status());
    return *host_buffer;
  }

  // Returns the active node ID (rank) of the worker.
  virtual int64_t node_id() const { return -1; }

  // Placement of each local shard, in `local_index` order, with
  // `size() == num_shards()` when known. Descriptive only (NIC selection,
  // endpoint advertisement); it never changes how the wire addresses shards.
  // The default reports nothing, so callers must fall back to `num_shards()`
  // with unknown global index and NUMA node.
  virtual absl::Span<const ShardInfo> shards() const { return {}; }

  // Returns the list of contiguous chunks that constitute a block range
  // for a specific transaction (identified by uuid).
  // Optionally accepts the sender_node_id to distinguish senders in many-to-one
  // transfers.
  // If `src_block_id` is provided (not -1), it is used to resolve correct chunk
  // offsets when multiple source blocks merge into a single destination block
  // (heterogeneous block sizes). If `dst_block_id` is provided (not -1), the
  // sender resolution is restricted to that destination block. This is needed
  // when one source block fans out to multiple blocks on the same peer.
  virtual std::vector<BlockChunk> GetBlockChunks(
      size_t layer_idx, size_t shard_idx, absl::Span<const int64_t> block_ids,
      size_t total_bytes, uint64_t uuid, int64_t sender_node_id = -1,
      absl::string_view peer = "", int64_t src_block_id = -1,
      int64_t dst_block_id = -1) {
    // Default implementation: blocks are contiguous and of uniform size.
    std::vector<BlockChunk> result;
    size_t accumulated_bytes = 0;
    for (int64_t block_id : block_ids) {
      if (accumulated_bytes >= total_bytes) break;
      size_t size =
          std::min(block_bytes(layer_idx), total_bytes - accumulated_bytes);
      result.push_back(
          {GetBlockHostPointer(layer_idx, shard_idx, block_id), size});
      accumulated_bytes += size;
    }
    return result;
  }

  virtual absl::StatusOr<std::vector<int>> AllocateBlocks(
      size_t num_blocks, uint64_t uuid = 0) = 0;

  virtual absl::Status OnLayerReceived(size_t layer_idx, uint64_t uuid) {
    return absl::OkStatus();
  }

  // Resolves the receive-progress expectation source for one wire-addressed
  // block array. A registered pool plan returns its contract (plan-declared
  // mode); nullopt selects the legacy header-declared mode; an error rejects
  // the push before any payload is read (e.g. a pool outside the plan's
  // transfer set).
  virtual absl::StatusOr<std::optional<PoolPushProgressSpec>>
  GetPoolPushProgressSpec(size_t pool_idx, uint64_t uuid) const {
    return std::nullopt;
  }

  // Number of distinct senders whose pushes assemble each block array of
  // `uuid` on this receiver, when a registered receive plan declares them
  // (e.g. several source ranks each writing a head slice of the same block).
  // A block array is complete, and OnLayerReceived fires, only once every
  // declared sender's streams for it have landed. nullopt selects the
  // header-declared contract: one push's own parallelism completes the array.
  virtual std::optional<size_t> ExpectedPushSenders(uint64_t uuid) const {
    return std::nullopt;
  }

  // Fired once per incoming push stream after its payload for |block_ids| has
  // landed in host memory. |shard_ids| is the set of shards that stream
  // carried: every shard for an unrouted push, or one route's subset for a
  // shard-routed push, in which case the same |block_ids| are reported again
  // by the streams carrying the remaining shards. A delegate that needs
  // "all shards of a block are present" must accumulate |shard_ids| across
  // calls; the transport does not merge streams.
  virtual absl::Status OnBlockShardsReceived(const std::vector<int>& block_ids,
                                             absl::Span<const int> shard_ids,
                                             uint64_t uuid = 0) {
    return OnDataReceived();
  }

  virtual absl::Status OnSingleBlockReceived(int block_id, size_t size_bytes) {
    return OnDataReceived();
  }

  virtual void ScheduleAsyncTask(std::function<void()> task) {
    std::thread(std::move(task)).detach();
  }

  virtual uint8_t* GetBlockHostPointer(size_t layer_idx, size_t shard_idx,
                                       int block_id) {
    const absl::StatusOr<absl::Span<const uint8_t>> span =
        GetBlockArrayHostSpan(layer_idx, shard_idx);
    if (!span.ok() || span->data() == nullptr || block_id < 0) {
      return nullptr;
    }
    // The span views delegate-owned mutable storage; callers write received
    // blocks through the returned pointer.
    uint8_t* base = const_cast<uint8_t*>(span->data());
    return base + static_cast<size_t>(block_id) * block_bytes(layer_idx);
  }

  virtual int GetRemoteReadBlockId(int base_remote_id, int chunk_k) = 0;

  // Returns the transfer session registered under |uuid| (it may not accept
  // pushes yet or any more; callers check TryBeginOp()), or kNotFound when no
  // session holds it. Block pushes refuse on any error; raw pushes take the
  // legacy path on kNotFound (see RawBufferTransportDelegate).
  absl::StatusOr<std::shared_ptr<TransferSession>> GetSession(
      uint64_t uuid) const override = 0;

  virtual size_t num_layers() const = 0;
  virtual size_t num_shards() const = 0;
  virtual size_t slice_byte_size() const = 0;
  virtual size_t shard_factor() const = 0;
};

}  // namespace transport
}  // namespace tpu_raiden

#endif  // THIRD_PARTY_TPU_RAIDEN_TPU_RAIDEN_TRANSPORT_BLOCK_TRANSPORT_DELEGATE_H_

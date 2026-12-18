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

#ifndef THIRD_PARTY_TPU_RAIDEN_TRANSPORT_BLOCK_TRANSPORT_H_
#define THIRD_PARTY_TPU_RAIDEN_TRANSPORT_BLOCK_TRANSPORT_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <thread>  // NOLINT
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/synchronization/notification.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "peregrine/src/api/v1/rate_limiter.h"
#include "peregrine/src/internal/control/service.grpc.pb.h"
#include "xla/tsl/concurrency/future.h"
#include "tpu_sync/transport/block_transport_delegate.h"
#include "tpu_sync/transport/block_transport_session.h"
#include "tpu_sync/transport/buffer_push_task.h"
#include "tpu_sync/transport/lib/adapter/peregrine_transport_adapter.h"
#include "tpu_sync/transport/lib/adapter/socket_transport_adapter.h"
#include "tpu_sync/transport/lib/adapter/transport_adapter.h"
#include "tpu_sync/transport/lib/chunk.h"
#include "tpu_sync/transport/lib/metrics/transport_metrics_exporter.h"
#include "tpu_sync/transport/lib/psp/peregrine_control_service.h"
#include "tpu_sync/transport/lib/raw_buffer_transport.h"
#include "tpu_sync/transport/peer_endpoint.h"
#include "tpu_sync/transport/transfer_session.h"

namespace tpu_raiden {
namespace transport {

using BlockReceivedCallback = lib::BlockReceivedCallback;

// High-speed Key-Value block transport engine.
class BlockTransport final {
 public:
  using Config = BlockTransportConfig;

  // Constructor sets up a TCP listening socket on the given `local_port`. It
  // starts #`parallelism` worker threads to handle incoming `WriteTask`s.
  //
  // When the delegate's shards (`delegate->shards()`) span more than one NUMA
  // node, push streams whose shards live on node N are sent by worker threads
  // pinned to N (see lib::SocketTransportAdapter). Otherwise every stream
  // uses the default (unpinned) send path exactly as before.
  //
  // Throws std::runtime_error if the listening socket cannot be created, or if
  // TPU_RAIDEN_ENABLE_PEREGRINE selects Peregrine for any block op and the
  // Peregrine transport fails to start.
  BlockTransport(BlockTransportDelegate* delegate, int local_port,
                 const std::vector<std::string>& local_ips = {},
                 int parallelism = 1, bool socket_only_transport = false,
                 MajorOrder major_order = MajorOrder::kLayerMajor);

  // Destructor closes all sockets and joins all threads.
  ~BlockTransport();

  const Config& config() const { return config_; }

  int handshake_read_timeout_ms() const {
    return config_.handshake_read_timeout_ms;
  }
  int payload_read_timeout_ms() const {
    return config_.payload_read_timeout_ms;
  }
  int ack_write_timeout_ms() const { return config_.ack_write_timeout_ms; }
  int payload_write_timeout_ms() const {
    return config_.payload_write_timeout_ms;
  }

  // Return the TCP listening socket port.
  int local_port() const { return raw_transport_.local_port(); }

  // Return the bound IP address.
  // It is the first IP in `local_ips` if provided, otherwise "127.0.0.1".
  const std::string& bound_ip() const { return raw_transport_.bound_ip(); }

  // Port of the Peregrine control endpoint, 0 when the Peregrine transport is
  // not running. It is a separate kernel-assigned port from `local_port()`;
  // a peer addressing a Peregrine-backed op must use this one.
  int peregrine_local_port() const {
    return peregrine_adapter_ == nullptr ? 0 : peregrine_adapter_->local_port();
  }

  // Registers or unregisters a contiguous host buffer with the Peregrine
  // transport (no-op when the Peregrine transport is not running).
  absl::Status RegisterMemory(void* addr, size_t length) {
    return peregrine_adapter_ == nullptr
               ? absl::OkStatus()
               : peregrine_adapter_->RegisterMemory(addr, length);
  }
  absl::Status UnregisterMemory(const void* addr) {
    return peregrine_adapter_ == nullptr
               ? absl::OkStatus()
               : peregrine_adapter_->UnregisterMemory(addr);
  }

  // Closes the idle pooled connections to `peer` (lib::ConnPool::CloseIdle).
  // In-flight streams keep their sockets; the next push to `peer` dials
  // afresh. Returns how many connections were closed.
  size_t CloseIdleConnections(absl::string_view peer) {
    return raw_transport_.CloseIdleConnections(peer);
  }

  // Idle pooled connections to `peer`, for tests and diagnostics.
  size_t IdleConnectionCount(absl::string_view peer) const {
    return raw_transport_.IdleConnectionCount(peer);
  }

  // Returns PeregrineService to register onto the host gRPC server.
  ::peregrine::internal::control::PeregrineService::Service*
  peregrine_control_service() {
    return peregrine_control_.get();
  }

  // True when the transport requires PSP-TCP, so peers must reach
  // peregrine_control_service() over gRPC before they can connect.
  bool require_psp_tcp() const { return raw_transport_.require_psp_tcp(); }

  // Asynchronous Scatter-Gather Push (op = 1 / op = 6). `layer_idx` selects the
  // local block array; `wire_layer_idx`, when set, is the index the receiver
  // resolves the pushed blocks against (a sender whose pool table is a subset
  // of the receiver's).
  //
  // The blocks are split evenly into `parallelism` streams and stream `i`
  // goes to `peers[i % n]`. When the delegate reports shards on more than one
  // NUMA node (`shards()`), the push is additionally split by NUMA node: each
  // node gets its own `parallelism` streams carrying only that node's shards
  // (`ChunkHeader::buffer_id` = shard mask), sent from the node's local NICs by
  // threads pinned to it. This requires explicit `dst_block_ids` (op 6) and at
  // most kMaxShardMaskBits shards; otherwise, and whenever every shard is on
  // one node, the legacy single-group layout is used unchanged.
  //
  // Returns a future that resolves with the destination block ids once every
  // peer has acknowledged, or with the first error. Callers that need a
  // blocking push call `Await()` on the result; asynchronous callers attach a
  // continuation with `OnReady()`, which runs on the transport thread that
  // completes the push (or inline if the push already failed validation).
  tsl::Future<std::vector<int>> AsyncPush(
      const std::vector<PeerEndpoint>& peers,
      const std::vector<int>& src_block_ids,
      const std::vector<int>& dst_block_ids = {}, int parallelism = 1,
      MajorOrder major_order = MajorOrder::kLayerMajor, uint64_t uuid = 0,
      int layer_idx = -1, std::optional<int> wire_layer_idx = std::nullopt);

  // Block-major overload of `AsyncPush`: pushes a single block
  // (`src_block_id` -> `dst_block_id`) across `layer_ids`, splitting
  // `layer_ids` evenly across `parallelism` streams.
  //
  // Returns a future that resolves with `layer_ids` once every peer has
  // acknowledged, or with the first error.
  tsl::Future<std::vector<int>> AsyncPush(
      const std::vector<PeerEndpoint>& peers, int src_block_id,
      int dst_block_id, const std::vector<int>& layer_ids, int parallelism = 1,
      uint64_t uuid = 0);

  // Synchronous Scatter-Gather Pull (op = 2)
  // When explicit_dst_ptrs is supplied it contains one base pointer per
  // (block array, shard), in block-array-major order.
  absl::StatusOr<std::vector<int>> SyncPull(
      const std::vector<PeerEndpoint>& peers,
      const std::vector<int>& src_block_ids,
      const std::vector<int>& local_block_ids = {},
      const std::vector<uint8_t*>& explicit_dst_ptrs = {}, int parallelism = 1,
      MajorOrder major_order = MajorOrder::kLayerMajor,
      BlockReceivedCallback on_block_received = {}, uint64_t uuid = 0);

  // Drops receive-progress counters belonging to a finished, failed, or
  // timed-out plan so the `uuid` can be safely reused.
  void ForgetPushProgress(uint64_t uuid);

  // Receiver-side completion for a Peregrine push: one call per Post, with the
  // Post's metadata, that of each of its requests, and the transport status.
  // Posts whose op has no receive handler are rejected.
  absl::Status OnRecvComplete(
      const lib::PostMetadata& post,
      absl::Span<const lib::RequestMetadata> requests,
      const absl::Status& post_status = absl::OkStatus());

  // Receiver-side target buffer resolution for incoming Peregrine request.
  // Empty when the Post's op has no receive handler or the request is refused.
  absl::Span<uint8_t> ResolveRecvBuffer(const lib::PostMetadata& post,
                                        const lib::RequestMetadata& req);

  // Synchronously pushes a buffer identified by `buffer_id` to the remote
  // `peer`, by sending out a `kOpBufferPush ChunkHeader` followed by the data.
  // It waits for a one-byte ack from the `peer` before it returns.
  absl::Status PushBuffer(absl::string_view peer, size_t buffer_id,
                          size_t dst_shard_idx, size_t dst_offset_bytes,
                          const uint8_t* data_ptr, size_t size_bytes,
                          uint64_t uuid = 0);

  // Synchronously pulls |size_bytes| starting at |src_offset_bytes| of the
  // remote |peer|'s buffer |buffer_id| / |src_shard_idx| into the local
  // buffer |buffer_id| / |dst_shard_idx| at |dst_offset_bytes|. The transfer
  // is driven entirely by the caller; the source does not need to be armed.
  // Ranges larger than 1 GiB are split into sequential slices.
  // TODO(justinlu): Add a batched pull only if many small ranges make the
  // per-request round trip dominate. That needs a new wire op (one request
  // listing N ranges, streamed back with writev) analogous to
  // kOpBufferPushBatched; looping PullBuffer on a pool gains nothing here.
  absl::Status PullBuffer(absl::string_view peer, size_t buffer_id,
                          size_t src_shard_idx, size_t src_offset_bytes,
                          size_t dst_shard_idx, size_t dst_offset_bytes,
                          size_t size_bytes);

  // Pushes a vector of buffers to multiple peers, bounded by `send_session`
  // when set (see lib::RawBufferTransport::PushBuffers()).
  absl::Status PushBuffers(
      const std::vector<BufferPushTask>& tasks, int parallelism, uint64_t uuid,
      const TransferSession* absl_nullable send_session = nullptr);

  // Registers the expected number of chunks for the given `uuid`.
  // If the completed number of chunks is equal to the expected, it triggers
  // the delegate's `OnDataReceived()` H2D callback.
  absl::Status RegisterExpectedChunks(uint64_t uuid, uint32_t expected_chunks) {
    return raw_transport_.RegisterExpectedChunks(uuid, expected_chunks);
  }

  // Registers the per-layer expected number of chunks for the given `uuid`.
  // When all chunks for a layer arrive, it triggers
  // `OnLayerDataReceived(layer_idx, uuid)`.
  absl::Status RegisterExpectedLayerChunks(
      uint64_t uuid,
      const absl::flat_hash_map<size_t, uint32_t>& expected_layer_chunks) {
    return raw_transport_.RegisterExpectedLayerChunks(uuid,
                                                      expected_layer_chunks);
  }

  void SetTestOnlyRateLimiters(
      std::shared_ptr<peregrine::v1::TestOnlyRateLimiter> egress,
      std::shared_ptr<peregrine::v1::TestOnlyRateLimiter> ingress) {
    raw_transport_.SetTestOnlyRateLimiters(std::move(egress),
                                           std::move(ingress));
  }

  // See lib::RawBufferTransport::SetAcceptedReadStallTimeout(). The timeout
  // also fails block-op requests whose blocking reads on those connections
  // receive nothing for that long.
  absl::Status SetAcceptedReadStallTimeout(absl::Duration timeout) {
    return raw_transport_.SetAcceptedReadStallTimeout(timeout);
  }

 private:
  // Major-order-agnostic implementation backing `AsyncPush`.
  tsl::Future<std::vector<int>> AsyncPushInternal(
      const std::vector<PeerEndpoint>& peers,
      const std::vector<int>& src_minor_dim_indices,
      const std::vector<int>& dst_minor_dim_indices, int parallelism,
      MajorOrder major_order, uint64_t uuid, int major_dim_idx,
      std::optional<int> wire_major_dim_idx);

  // One push of |shard_ids| only, through |adapter|, which implements
  // |backend| (`BackendForTransfer`). `AsyncPushInternal` calls this once per
  // source NUMA node group and joins the futures; |num_groups| is the number of
  // such calls, so the header declares the stream count over all of them and
  // the receiver completes only once every group has landed.
  tsl::Future<std::vector<int>> AsyncPushShards(
      absl::Span<const PeerEndpoint> peers,
      const std::vector<int>& src_minor_dim_indices,
      const std::vector<int>& dst_minor_dim_indices, int parallelism,
      MajorOrder major_order, uint64_t uuid, int major_dim_idx,
      std::optional<int> wire_major_dim_idx, absl::Span<const int> shard_ids,
      size_t num_groups, TransportBackend backend,
      lib::TransportAdapter* adapter);

  lib::Request BuildBlockRequest(
      lib::TransferOp op, uint8_t* laddr, uint8_t* raddr, size_t len,
      uint32_t count_or_size, uint32_t request_id, uint64_t uuid,
      uint64_t buffer_id, int parallelism, MajorOrder major_order,
      uint32_t remote_id, uint32_t local_id, int stream_idx = 0,
      BlockReceivedCallback on_block_received = nullptr,
      uint16_t shard_mask = 0, int total_streams = 0, int32_t dst_block_id = -1,
      int32_t src_block_id = -1, uint16_t chunk_idx = 0);

  // Builds the Requests of one block push for |shard_ids| only: `parallelism`
  // streams (stream_idx 0..parallelism-1) over an even block partition, each
  // carrying every layer of |shard_ids|. |total_streams| is what the receiver
  // completes the push on; pass the sum over all shard groups when a push is
  // split into several calls (one per NUMA node), 0 for `parallelism`. The
  // wire shard mask is 0 (legacy) when |shard_ids| is every shard.
  absl::StatusOr<std::vector<lib::Request>> BuildBlockRequests(
      absl::string_view peer, const std::vector<int>& src_minor_dim_indices,
      const std::vector<int>& dst_minor_dim_indices, MajorOrder major_order,
      uint64_t uuid, int major_dim_idx, int parallelism,
      std::optional<int> wire_major_dim_idx, absl::Span<const int> shard_ids,
      int total_streams = 0);

  // Adapter that sends streams reading from |numa_node|: the per-node adapter
  // when one exists, otherwise the default `transport_adapter_`.
  lib::TransportAdapter* AdapterFor(int numa_node);

  // Returns the backend to use for a transfer.
  TransportBackend BackendForTransfer(
      lib::TransferOp op, absl::Span<const PeerEndpoint> peers) const;

  // Returns the adapter for `backend`.
  absl::StatusOr<lib::TransportAdapter*> AdapterForBackend(
      TransportBackend backend);

  // Projects `peers` into the backend-specific address list: `.data`
  // for `kSocket`, `{peers.front().peregrine}` for `kPeregrine`.
  absl::StatusOr<std::vector<std::string>> SelectAdapterPeers(
      TransportBackend backend, absl::Span<const PeerEndpoint> peers) const;

  // Builds a batch of Requests for block pull transfer.
  absl::StatusOr<std::vector<lib::Request>> BuildBlockPullRequests(
      const std::vector<int>& src_minor_dim_indices,
      const std::vector<int>& dst_minor_dim_indices,
      const std::vector<uint8_t*>& explicit_dst_ptrs, MajorOrder major_order,
      uint64_t uuid = 0, int parallelism = 1,
      BlockReceivedCallback on_block_received = nullptr);

  absl::Status HandleIncomingPush(int client_fd,
                                  const lib::ChunkHeader& header);
  absl::Status HandleIncomingPull(int client_fd,
                                  const lib::ChunkHeader& header);
  std::shared_ptr<BlockTransportServerPushSession> GetOrCreatePushSession(
      uint64_t uuid);
  // Erases |session| once it is done: only while it is still the session
  // mapped for its uuid, and only once nothing it admitted is in flight.
  void DeletePushSession(
      const std::shared_ptr<BlockTransportServerPushSession>& session);
  // Erases the active pull session for |session_id| from active_pull_sessions_.
  void DeletePullSession(uint64_t session_id);
  // Starts the Peregrine transport on the primary IP of `local_ips` when a
  // block op selects it, and returns null otherwise.
  std::unique_ptr<lib::PeregrineTransportAdapter> StartPeregrineIfConfigured(
      const std::vector<std::string>& local_ips);

  absl::StatusOr<std::vector<int>> SyncPullInternal(
      absl::Span<const PeerEndpoint> peers,
      const std::vector<int>& src_block_ids,
      const std::vector<int>& local_block_ids,
      const std::vector<uint8_t*>& explicit_dst_ptrs, int parallelism,
      MajorOrder major_order, BlockReceivedCallback on_block_received,
      uint64_t uuid);

  absl::Status HandleCustomRequest(int client_fd,
                                   const lib::ChunkHeader& header);

 private:
  BlockTransportDelegate* const block_delegate_;
  const int parallelism_;
  const Config config_;

  absl::Mutex server_sessions_mu_;
  absl::flat_hash_map<uint64_t,
                      std::shared_ptr<BlockTransportServerPushSession>>
      active_push_sessions_ ABSL_GUARDED_BY(server_sessions_mu_);
  uint64_t next_pull_session_id_ ABSL_GUARDED_BY(server_sessions_mu_) = 0;
  absl::flat_hash_map<uint64_t,
                      std::shared_ptr<BlockTransportServerPullSession>>
      active_pull_sessions_ ABSL_GUARDED_BY(server_sessions_mu_);
  lib::TransportMetricsExporter metrics_exporter_;
  absl::Notification stop_metrics_thread_;
  std::thread metrics_thread_;

  // Peregrine transport for the block ops whose backend is kPeregrine;
  // non-null when `config_.uses_peregrine()`.
  std::unique_ptr<lib::PeregrineTransportAdapter> peregrine_adapter_;
  lib::RawBufferTransport raw_transport_;
  std::unique_ptr<lib::PeregrineControlServiceImpl> peregrine_control_;
  std::unique_ptr<lib::TransportAdapter> transport_adapter_;
  // One extra adapter per NUMA node the delegate's shards span (only when
  // they span more than one), with its send workers pinned to that node.
  // Push streams for shards on that node go through it; everything else
  // (pulls, single-group pushes) uses `transport_adapter_`.
  absl::flat_hash_map<int, std::unique_ptr<lib::SocketTransportAdapter>>
      numa_adapters_;
};

}  // namespace transport
}  // namespace tpu_raiden

#endif  // THIRD_PARTY_TPU_RAIDEN_TRANSPORT_BLOCK_TRANSPORT_H_

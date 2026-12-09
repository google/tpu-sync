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

#ifndef THIRD_PARTY_TPU_RAIDEN_TRANSPORT_LIB_RAW_BUFFER_TRANSPORT_H_
#define THIRD_PARTY_TPU_RAIDEN_TRANSPORT_LIB_RAW_BUFFER_TRANSPORT_H_

#include <sys/uio.h>

#include <atomic>
#include <chrono>  // NOLINT(build/c++11)
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <thread>  // NOLINT
#include <vector>

#include "absl/base/nullability.h"
#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/functional/any_invocable.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "grpcpp/channel.h"
#include "peregrine/src/api/v1/conn_pool.h"
#include "peregrine/src/api/v1/psp/psp.h"
#include "peregrine/src/api/v1/rate_limiter.h"
#include "tpu_sync/common/detached_thread_group.h"
#include "tpu_sync/core/numa_thread_pool.h"
#include "tpu_sync/telemetry/metrics_api.h"
#include "tpu_sync/transport/buffer_push_task.h"
#include "tpu_sync/transport/lib/chunk.h"
#include "tpu_sync/transport/lib/raw_buffer_transport_delegate.h"
#include "tpu_sync/transport/transfer_session.h"

namespace tpu_raiden::transport::lib {

struct RawProgress {
  uint32_t completed_chunks = 0;
  std::optional<uint32_t> expected_chunks;
  absl::flat_hash_map<size_t, uint32_t> completed_chunks_per_layer;
  absl::flat_hash_map<size_t, uint32_t> expected_chunks_per_layer;
  absl::flat_hash_set<size_t> triggered_layers;
  absl::Time arm_time = absl::InfinitePast();
  absl::Time first_chunk_time = absl::InfinitePast();
  std::optional<std::chrono::steady_clock::time_point> first_recv_start;
  std::optional<std::chrono::steady_clock::time_point> last_recv_end;
  uint64_t total_bytes = 0;
};

// Weight-sync buffer push/pull (kOpBufferPush / kOpBufferPull /
// kOpBufferPushBatched). Served by RawBufferTransport directly over its TCP
// sockets.
struct BufferRequest {
  uint8_t opcode;
  uint8_t* laddr;
  size_t len;
  int layer_idx;
  uint64_t remote_id;  // dst/src byte offset.
  uint32_t local_id;   // dst/src shard index.
  uint64_t uuid;
  size_t dst_stride_bytes = 0;
  size_t stride_count = 1;
  size_t src_stride_bytes = 0;
};

// Builds a single BufferRequest for buffer push/pull operations.
absl::StatusOr<BufferRequest> BuildBufferRequest(
    size_t buffer_id, size_t shard_idx, size_t offset_bytes,
    const uint8_t* data_ptr, size_t size_bytes, uint64_t uuid, uint8_t opcode,
    size_t dst_stride_bytes = 0, size_t stride_count = 1,
    size_t src_stride_bytes = 0);

// Builds a batch of BufferRequests for a span of BufferPushTasks.
absl::StatusOr<std::vector<BufferRequest>> BuildBufferRequests(
    absl::Span<const BufferPushTask> tasks, uint64_t uuid, uint8_t opcode);

// Standalone raw buffer TCP socket transport engine.
class RawBufferTransport final {
 public:
  using CustomRequestHandler = absl::AnyInvocable<absl::Status(
      int client_fd, const ChunkHeader& header)>;

  // Constructor sets up a TCP listening socket on the given `local_port`.
  // IPv6 is preferred with IPv4 as a fallback.
  RawBufferTransport(RawBufferTransportDelegate* delegate, int local_port,
                     const std::vector<std::string>& local_ips = {},
                     CustomRequestHandler custom_request_handler = nullptr,
                     size_t coalesce_window_bytes = 0);

  // Destructor closes all sockets and joins all threads.
  ~RawBufferTransport();

  // Return the TCP listening socket port.
  int local_port() const { return local_port_; }

  // Primary local IP: the first entry of `local_ips`, or "127.0.0.1" when none
  // was given. Used for advertisement and metric labels; outbound connections
  // do not bind to it (see SourceIpForPeer).
  const std::string& bound_ip() const { return bound_ip_; }

  // Return the local IP addresses.
  absl::Span<const std::string> local_ips() const { return local_ips_; }

  // True when this transport requires PSP-TCP on its connections
  // (--peregrine_enable_psp_tcp, read once at construction).
  bool require_psp_tcp() const { return require_psp_tcp_; }

  // Borrows a connection from the connection pool, resolving the gRPC channel
  // for PSP key exchange if enabled.
  absl::StatusOr<int> BorrowConnection(absl::string_view peer,
                                       absl::string_view local_ip = "") {
    std::shared_ptr<grpc::Channel> channel = nullptr;
    if (require_psp_tcp_ && raw_delegate_ != nullptr) {
      channel = raw_delegate_->GetPeregrineChannel(peer);
    }
    return conn_pool_.Borrow(peer, local_ip, require_psp_tcp_, channel);
  }

  // Returns a connection to the connection pool.
  void ReturnConnection(bool ok_to_pool, int fd, absl::string_view peer,
                        absl::string_view local_ip = "") {
    conn_pool_.Return(ok_to_pool, fd, peer, local_ip);
  }

  // Closes the idle pooled connections to `peer` under any local IP; borrowed
  // connections are unaffected. See ConnPool::CloseIdle.
  size_t CloseIdleConnections(absl::string_view peer) {
    return conn_pool_.CloseIdle(peer);
  }

  // Idle pooled connections to `peer`, for tests and diagnostics.
  size_t IdleConnectionCount(absl::string_view peer) const {
    return conn_pool_.IdleCount(peer);
  }

  // Synchronously pulls a buffer identified by `buffer_id` from the remote
  // `peer`, by sending out a `kOpBufferPull ChunkHeader` and then receiving
  // the data from the peer. Used by BlockTransport::PullBuffer.
  absl::Status PullBuffer(absl::string_view peer, size_t buffer_id,
                          size_t src_shard_idx, size_t src_offset_bytes,
                          size_t dst_shard_idx, size_t dst_offset_bytes,
                          size_t size_bytes);

  // Synchronously pushes a buffer (Op 5) by sending out a
  // `kOpBufferPush ChunkHeader` followed by the data. It waits for a one-byte
  // ack from the `peer` before it returns.
  absl::Status ProcessSocketBufferPush(absl::string_view peer,
                                       const BufferRequest& request);

  // Pushes a vector of buffers to multiple peers using
  // `ProcessSocketBufferBatchPush()`.
  //
  // Without `send_session`, each batch's socket sends and its ACK read block
  // for as long as they need. With it, the session bounds the push for the
  // caller that drives the session; it must outlive the call, and the push
  // only reads it, never finishes it. A batch that would start once the
  // session is draining or past its deadline() sends nothing. A started batch
  // checks the session before each part it sends, before its ACK read, and
  // whenever it waits on the socket, which it does in polls of a short tick
  // that end at the deadline, and stops once the session is draining or past
  // its deadline. The push then fails with Cancelled, naming the session's
  // status, or DeadlineExceeded, and the stopped batch's connection is closed
  // instead of pooled. A batch that got its ACK keeps its pooled connection.
  // Connecting to a peer is bounded by the connection pool's own connect
  // timeout, not by the session; a connect that fails after the session
  // stopped fails the push as the stopped session does.
  absl::Status PushBuffers(
      const std::vector<BufferPushTask>& tasks, int parallelism, uint64_t uuid,
      const TransferSession* absl_nullable send_session = nullptr);

  // Registers the expected number of chunks for the given `uuid`.
  // If the completed number of chunks is equal to the expected, it triggers
  // the delegate's `OnDataReceived()` H2D callback.
  absl::Status RegisterExpectedChunks(uint64_t uuid, uint32_t expected_chunks);

  // Registers the per-layer expected number of chunks for the given `uuid`.
  // When all chunks for a layer arrive, it triggers
  // `OnLayerDataReceived(layer_idx, uuid)`.
  absl::Status RegisterExpectedLayerChunks(
      uint64_t uuid,
      const absl::flat_hash_map<size_t, uint32_t>& expected_layer_chunks);

  // Drops receive-progress counters belonging to the give `uuid`.
  void ForgetPushProgress(uint64_t uuid);

  // Registers incoming client PSP key and returns server's allocated RX key.
  // Triggered by ProcessUnary() in PeregrineControlServiceImpl.
  absl::StatusOr<::peregrine::v1::PspToken> RegisterPspPeer(
      uint32_t client_spi, absl::string_view client_key,
      absl::string_view peer_target);

  void SetTestOnlyRateLimiters(
      std::shared_ptr<peregrine::v1::TestOnlyRateLimiter> egress,
      std::shared_ptr<peregrine::v1::TestOnlyRateLimiter> ingress);

  // Gives connections accepted from now on a read-stall timeout: a read of a
  // request on such a connection (its header, the op-7 item list, a push
  // payload) that receives nothing for `timeout` fails, so the request fails
  // and the connection closes. A versioned push then ends as on any read
  // error (Finish(error), then EndOp, no ACK) and a legacy push gets no ACK.
  // A failed blocking read that took at least `timeout` is reported as
  // DeadlineExceeded, so a reset after that long of steady receiving is
  // reported that way too. A versioned push's payload read polls for bytes
  // instead of blocking, checking its session whenever it waits (see
  // ProcessPeerRequest()), and reports DeadlineExceeded once it has received
  // nothing for `timeout`. A connection waiting idle between requests is
  // never closed by it. Blocking reads of the custom request handler on these
  // connections time out too, but fail as the handler's read call reports a
  // timeout (peregrine's ReadExact(): Internal "recvmsg timeout"), not with
  // DeadlineExceeded. Zero, the default, sets no timeout; connections
  // accepted earlier keep the timeout they were accepted with, so set it
  // before publishing this transport's endpoint. Returns InvalidArgument for
  // a negative or infinite `timeout`. Thread-safe.
  absl::Status SetAcceptedReadStallTimeout(absl::Duration timeout);

 private:
  // Pulls a buffer request from `peer` over a borrowed TCP connection.
  absl::Status ProcessSocketBufferPull(absl::string_view peer,
                                       const BufferRequest& request);

  // Pushes buffer requests to `peer` over a borrowed TCP connection, bounded
  // by `send_session` when set (see PushBuffers()).
  absl::Status ProcessSocketBufferBatchPush(
      absl::string_view peer, absl::Span<const BufferRequest> requests,
      const TransferSession* absl_nullable send_session);

  // Client-side source address for an outbound connection to `peer`, or ""
  // to let the kernel choose by route. Non-empty only when source binding
  // is enabled, round-robining across the entries of `local_ips_` that route
  // to `peer` through their own NIC (SourceIpRoutesToPeer).
  std::string SourceIpForPeer(absl::string_view peer) const;

  // Processes a single peer request from the given `client_fd`. These requests
  // are those sent by `PullBuffer`, `PushBuffer`, `PushBuffers` calls.
  // `read_stall_timeout` is the connection's read-stall timeout, zero for
  // none (SetAcceptedReadStallTimeout()).
  //
  // An op-7 push that its session admitted (see
  // RawBufferTransportDelegate::GetSession()) reads its payload only while
  // the session is live: whenever the read waits for bytes, it stops once the
  // session is draining (noticed within a short poll tick) or past its
  // deadline(). The push then fails, with DeadlineExceeded past the deadline
  // or Cancelled once the session is draining, and fails the session with
  // that error unless the session has already failed (superseded, failed or
  // timed out), which keeps its own status. Either way the push ends its op
  // once and sends no ACK, and the connection closes.
  absl::Status ProcessPeerRequest(int client_fd,
                                  absl::Duration read_stall_timeout);

  // Accepts incoming connections and creates worker threads.
  void ListenerLoop();

  // Polls the socket `client_fd` and processes incoming peer requests.
  // `read_stall_timeout` is as for ProcessPeerRequest().
  void ConnectionWorker(int client_fd, absl::Duration read_stall_timeout);

 private:
  RawBufferTransportDelegate* const raw_delegate_;
  CustomRequestHandler custom_request_handler_;

  const size_t coalesce_window_bytes_;
  const std::string bound_ip_;
  const std::vector<std::string> local_ips_;
  int local_port_;
  const bool require_psp_tcp_;
  // When true (TPU_RAIDEN_PIN_RECV_THREAD_TO_NIC_NUMA), each accepted
  // connection's worker thread pins itself to the NUMA node of the local NIC
  // the connection arrived on. See ConnectionWorker().
  const bool pin_recv_threads_to_nic_numa_;
  std::atomic<int> server_fd_;  // owned by listener_thread_
  std::atomic<bool> stopping_;
  mutable std::atomic<size_t> source_ip_rr_{0};

  // The active_client_fds do not own the sockets it contains. It is only used
  // to shutdown the sockets, thus unblocking the connection workers. Each
  // worker thread owns the client_fd passed to it.
  absl::Mutex mu_;
  absl::flat_hash_set<int> active_client_fds_ ABSL_GUARDED_BY(mu_);

  // Read-stall timeout of connections accepted from now on, rounded up to
  // whole microseconds (the SO_RCVTIMEO granularity); 0 sets none.
  std::atomic<int64_t> accepted_read_stall_timeout_us_{0};

  // The destructor drains this so `this` outlives every in-flight connection.
  DetachedThreadGroup connection_threads_{"RawBufferTransport connection"};

  // The conn_pool_ owns the sockets that connect to peers. In comparison, the
  // active_client_fds above are those sockets accepted from peers.
  ::peregrine::v1::ConnPool conn_pool_;

  absl::Mutex raw_progress_mu_;
  absl::flat_hash_map<uint64_t, RawProgress> raw_progress_
      ABSL_GUARDED_BY(raw_progress_mu_);

  absl::Mutex push_pool_mu_;
  std::unique_ptr<tpu_raiden::NumaThreadPool> push_pool_
      ABSL_GUARDED_BY(push_pool_mu_);

  // To protect multiple gRPC threads can call RegisterPspPeer concurrently
  absl::Mutex psp_mu_;

  // Note: Google3's libc++ does not implement the C++20
  // std::atomic<std::shared_ptr<T>> specialization, and atomic raw pointers
  // allow lock-free relaxed loads on the socket hot path.
  std::shared_ptr<peregrine::v1::TestOnlyRateLimiter>
      test_only_egress_rate_limiter_ = nullptr;
  std::shared_ptr<peregrine::v1::TestOnlyRateLimiter>
      test_only_ingress_rate_limiter_ = nullptr;
  std::atomic<peregrine::v1::TestOnlyRateLimiter*>
      test_only_egress_rate_limiter_raw_{nullptr};
  std::atomic<peregrine::v1::TestOnlyRateLimiter*>
      test_only_ingress_rate_limiter_raw_{nullptr};

  std::thread listener_thread_;
  telemetry::RaidenMetricStore* store_ = nullptr;
};

}  // namespace tpu_raiden::transport::lib

#endif  // THIRD_PARTY_TPU_RAIDEN_TRANSPORT_LIB_RAW_BUFFER_TRANSPORT_H_

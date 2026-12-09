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

#include "tpu_sync/transport/lib/raw_buffer_transport.h"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>  // NOLINT
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>  // NOLINT
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/base/optimization.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/flat_hash_map.h"
#include "absl/flags/flag.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/log/vlog_is_on.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/blocking_counter.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "peregrine/src/api/v1/conn_pool.h"
#include "peregrine/src/api/v1/histogram.h"
#include "peregrine/src/api/v1/ip_util.h"
#include "peregrine/src/api/v1/psp/psp.h"
#include "peregrine/src/api/v1/rate_limiter.h"
#include "peregrine/src/api/v1/socket_util.h"
#include "tpu_sync/core/numa_thread_pool.h"
#include "tpu_sync/core/tpu_utils.h"
#include "tpu_sync/fault_injection/fault_injector.h"
#include "tpu_sync/fault_injection/hooks.h"
#include "tpu_sync/telemetry/label_util.h"
#include "tpu_sync/telemetry/metrics_api.h"
#include "tpu_sync/telemetry/metrics_backend.h"
#include "tpu_sync/transport/buffer_push_task.h"
#include "tpu_sync/transport/lib/chunk.h"
#include "tpu_sync/transport/lib/chunk_serializer.h"
#include "tpu_sync/transport/lib/raw_buffer_transport_delegate.h"
#include "tpu_sync/transport/transfer_session.h"

namespace tpu_raiden::transport::lib {

using ::peregrine::v1::GetAddrPortPair;
using ::peregrine::v1::Histogram;
using ::peregrine::v1::IsEnvVarEnabled;
using ::peregrine::v1::IsPspEnabled;
using ::peregrine::v1::PspRegisterPeer;
using ::peregrine::v1::PspToken;
using ::peregrine::v1::ReadExact;
using ::peregrine::v1::ReadVExact;
using ::peregrine::v1::SourceIpRoutesToPeer;
using ::peregrine::v1::TestOnlyRateLimiter;
using ::peregrine::v1::WriteExact;
using ::peregrine::v1::WriteVExact;
using ::tpu_raiden::telemetry::ExtractFirstEndpointIp;
using ::tpu_raiden::telemetry::MetricLabel;
using ::tpu_raiden::telemetry::RaidenMetricStore;
namespace metric_labels = ::tpu_raiden::telemetry::metric_labels;
namespace metric_names = ::tpu_raiden::telemetry::metric_names;

namespace {
// Whether to pin the client-side source address of outbound data connections
// (env TPU_RAIDEN_ENABLE_SOURCE_IP_BIND is "1", "true", "yes" or "on").
//
// Binding a source IP only steers egress onto a particular NIC when the host
// has a policy routing rule for that address (`ip rule from <src> ...`). That
// setup exists on multi-NIC deployments where peer addresses are not covered
// by specific routes and would otherwise all leave via the control-plane NIC.
//
// Without such a rule the kernel still routes by destination, so the bound
// address disagrees with the interface the packet leaves on, and cloud
// anti-spoofing filters drop it. bind() itself succeeds and only the data path
// breaks, so the failure surfaces as a hang rather than an error. Callers must
// therefore only bind a source when the kernel's own route lookup confirms
// that the source's NIC is the egress for that peer (SourceIpRoutesToPeer).
// Binding stays opt-in because the policy routing that makes it useful is a
// property of the host.
bool IsSourceBindEnabled() {
  return IsEnvVarEnabled("TPU_RAIDEN_ENABLE_SOURCE_IP_BIND");
}

constexpr MetricLabel kPullResponseLabels[] = {
    {.key = metric_labels::kDirection,
     .value = metric_labels::kDirectionPullResponse},
};

void RecordWeightSyncP2pTransferTime(
    RaidenMetricStore* store, std::chrono::steady_clock::time_point start_ts,
    std::chrono::steady_clock::time_point end_ts, absl::string_view src_ip,
    absl::string_view dst_ip) {
  if (store == nullptr) return;
  const absl::Duration duration = absl::FromChrono(end_ts - start_ts);
  if (duration < absl::ZeroDuration()) return;
  const double duration_ms = absl::ToDoubleMilliseconds(duration);
  const MetricLabel p2p_labels[] = {
      {.key = metric_labels::kSrcIp,
       .value = src_ip.empty() ? metric_labels::kUnknownIp : src_ip},
      {.key = metric_labels::kDstIp,
       .value = dst_ip.empty() ? metric_labels::kUnknownIp : dst_ip},
  };
  store->ObserveHistogram(metric_names::kWeightSyncP2pTransferTimeMs,
                          p2p_labels, duration_ms);
}

void RecordWeightSyncFailure(RaidenMetricStore* store,
                             const absl::Status& status,
                             absl::string_view direction) {
  if (store == nullptr || status.ok()) return;
  const absl::string_view error_code =
      absl::StatusCodeToStringView(status.code());
  const MetricLabel labels[] = {
      {.key = metric_labels::kErrorCode, .value = error_code},
      {.key = metric_labels::kDirection, .value = direction},
  };
  store->IncrementCounter(metric_names::kWeightSyncTransferFailuresTotal,
                          labels, 1);
}

constexpr int kMaxPushThreads = 16;
// Effective listen queue depth is bounded by kernel sysctls
// net.core.somaxconn and net.ipv4.tcp_max_syn_backlog.
constexpr int kDefaultListenBacklog = 4096;
constexpr int kDefaultAcceptBatchReserve = 128;

int GetPositiveIntFromEnvOrDefault(const char* name, int default_val) {
  const char* value = std::getenv(name);
  if (value == nullptr || value[0] == '\0') {
    return default_val;
  }
  int parsed = 0;
  if (!absl::SimpleAtoi(value, &parsed) || parsed <= 0) {
    LOG(WARNING) << name << "=\"" << value
                 << "\" must be a positive integer; using default "
                 << default_val;
    return default_val;
  }
  return parsed;
}

// Whether inbound connection workers pin themselves to the NUMA node of the
// NIC their connection arrived on. Opt-in while the end-to-end NUMA-affine
// path (sender-side shard-to-NIC steering) is still being rolled out.
bool PinRecvThreadsToNicNumaEnabled() {
  const char* v = std::getenv("TPU_RAIDEN_PIN_RECV_THREAD_TO_NIC_NUMA");
  if (v == nullptr) return false;
  const absl::string_view sv(v);
  return sv == "1" || absl::EqualsIgnoreCase(sv, "true") ||
         absl::EqualsIgnoreCase(sv, "yes") || absl::EqualsIgnoreCase(sv, "on");
}

absl::Status InternalError(absl::string_view msg, int _errno) {
  return absl::InternalError(absl::StrCat(msg, ": ", std::strerror(_errno)));
}

absl::StatusOr<std::pair<int, int>> CreateTcpIPv4Socket(const int port) {
  const int fd = socket(AF_INET, SOCK_STREAM, /*protocol=*/0);
  if (fd < 0) {
    const int last_errno = errno;
    return InternalError("tcp/ipv4 create socket", last_errno);
  }
  int opt = 1;
  if (setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt)) < 0) {
    const int last_errno = errno;
    close(fd);
    return InternalError("tcp/ipv4 setsockopt SO_REUSEADDR", last_errno);
  }
  struct sockaddr_in sa;
  socklen_t len = sizeof(sa);
  std::memset(&sa, 0, sizeof(sa));
  sa.sin_family = AF_INET;
  sa.sin_addr.s_addr = INADDR_ANY;
  sa.sin_port = htons(port);
  if (bind(fd, reinterpret_cast<struct sockaddr*>(&sa), sizeof(sa)) < 0) {
    const int last_errno = errno;
    close(fd);
    return InternalError("tcp/ipv4 bind", last_errno);
  }
  if (getsockname(fd, reinterpret_cast<struct sockaddr*>(&sa), &len) < 0) {
    const int last_errno = errno;
    close(fd);
    return InternalError("tcp/ipv4 getsockname", last_errno);
  }
  DCHECK_GE(fd, 0);
  return std::make_pair(fd, ntohs(sa.sin_port));
}

absl::StatusOr<std::pair<int, int>> CreateTcpIPv6Socket(const int port) {
  const int fd = socket(AF_INET6, SOCK_STREAM, /*protocol=*/0);
  if (fd < 0) {
    const int last_errno = errno;
    return InternalError("tcp/ipv6 create socket", last_errno);
  }
  int opt = 1;
  if (setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt)) < 0) {
    const int last_errno = errno;
    close(fd);
    return InternalError("tcp/ipv6 setsockopt SO_REUSEADDR", last_errno);
  }
  int v6only = 0;
  if (setsockopt(fd, IPPROTO_IPV6, IPV6_V6ONLY, &v6only, sizeof(v6only)) < 0) {
    LOG(WARNING) << "Failed to set IPV6_V6ONLY=0: " << std::strerror(errno);
  }
  struct sockaddr_in6 sa;
  socklen_t len = sizeof(sa);
  std::memset(&sa, 0, sizeof(sa));
  sa.sin6_family = AF_INET6;
  sa.sin6_addr = in6addr_any;
  sa.sin6_port = htons(port);
  if (bind(fd, reinterpret_cast<struct sockaddr*>(&sa), sizeof(sa)) < 0) {
    const int last_errno = errno;
    close(fd);
    return InternalError("tcp/ipv6 bind", last_errno);
  }
  if (getsockname(fd, reinterpret_cast<struct sockaddr*>(&sa), &len) < 0) {
    const int last_errno = errno;
    close(fd);
    return InternalError("tcp/ipv6 getsockname", last_errno);
  }
  DCHECK_GE(fd, 0);
  return std::make_pair(fd, ntohs(sa.sin6_port));
}

absl::StatusOr<std::pair<int, int>> CreateSocket(const int port) {
  const auto fd_port = CreateTcpIPv6Socket(port);
  return fd_port.ok() ? fd_port : CreateTcpIPv4Socket(port);
}

inline bool IsValidSocket(int fd) { return fcntl(fd, F_GETFD) >= 0; }

inline void AppendOrMergeIov(std::vector<struct iovec>& iovs, uint8_t* ptr,
                             size_t len) {
  if (len == 0) return;
  if (!iovs.empty() &&
      static_cast<uint8_t*>(iovs.back().iov_base) + iovs.back().iov_len ==
          ptr) {
    iovs.back().iov_len += len;
  } else {
    iovs.push_back({.iov_base = ptr, .iov_len = len});
  }
}

// Returns the session that holds a push's uuid, or nullptr when the push takes
// the legacy path: uuid 0 (never looked up) or a uuid the delegate does not
// know (NotFound). Any other lookup error refuses the push.
absl::StatusOr<std::shared_ptr<TransferSession>> LookupPushSession(
    const RawBufferTransportDelegate& delegate, uint64_t uuid) {
  if (uuid == 0) return nullptr;
  absl::StatusOr<std::shared_ptr<TransferSession>> session =
      delegate.GetSession(uuid);
  if (absl::IsNotFound(session.status())) return nullptr;
  ABSL_RETURN_IF_ERROR(session.status());
  if (*session == nullptr) {
    return absl::InternalError(absl::StrCat("GetSession(uuid=", uuid,
                                            ") returned OK without a session"));
  }
  return session;
}

// Admits one op-7 push into `session`, like KV's BeginIncomingPush().
absl::Status BeginSessionPush(TransferSession& session, uint64_t uuid) {
  if (session.TryBeginOp()) return absl::OkStatus();
  return absl::CancelledError(
      absl::StrCat("op-7 push of uuid=", uuid,
                   " refused: the session is not accepting pushes"));
}

// Ends a push admitted by BeginSessionPush() exactly once, like KV's
// EndIncomingPush(): a failed push first fails the session, unless the session
// has already failed (it is draining with an error: superseded, failed or timed
// out), which keeps its own status. An OK session, live or already finished OK,
// takes the push's error, so a push that fails after the receive completed
// still keeps it from committing. Returns the push's error, or Cancelled when
// the session itself failed.
absl::Status EndSessionPush(TransferSession& session, uint64_t uuid,
                            const absl::Status& status) {
  if (!status.ok()) {
    const bool session_failed =
        session.IsDraining() && !session.GetStatus().ok();
    if (!session_failed) session.Finish(status);
  }
  session.EndOp();
  ABSL_RETURN_IF_ERROR(status);
  const absl::Status session_status = session.GetStatus();
  if (session_status.ok()) return absl::OkStatus();
  return absl::CancelledError(
      absl::StrCat("op-7 push of uuid=", uuid,
                   " ended in a failed session: ", session_status.message()));
}

// The kernel turns SO_RCVTIMEO into scheduler ticks and can wake up to one
// tick (at most 10 ms, at CONFIG_HZ=100) before the requested time. An
// accepted connection's receive timeout is its read-stall timeout plus this
// margin, so a read that fails at the receive timeout has waited at least the
// read-stall timeout, which ReadVExactAccepted() compares elapsed time with.
constexpr absl::Duration kReceiveTimeoutTickMargin = absl::Milliseconds(10);

// Sets the receive timeout of accepted socket `fd` for its read-stall timeout:
// nothing for zero, else SO_RCVTIMEO of `read_stall_timeout` plus
// kReceiveTimeoutTickMargin.
absl::Status ApplyReadStallTimeout(int fd, absl::Duration read_stall_timeout) {
  if (read_stall_timeout == absl::ZeroDuration()) return absl::OkStatus();
  const absl::Duration receive_timeout =
      read_stall_timeout + kReceiveTimeoutTickMargin;
  const timeval tv = absl::ToTimeval(receive_timeout);
  if (setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) == 0) {
    return absl::OkStatus();
  }
  const int last_errno = errno;
  return InternalError(absl::StrCat("setsockopt SO_RCVTIMEO=",
                                    absl::FormatDuration(receive_timeout),
                                    " on accepted tcp socket ", fd),
                       last_errno);
}

// ReadVExact() of a request on an accepted connection whose read-stall timeout
// is `read_stall_timeout`, zero for none. A failed read that took at least
// that long is reported as DeadlineExceeded: elapsed time decides, not the
// error message.
absl::Status ReadVExactAccepted(int fd, absl::Span<const struct iovec> iovs,
                                absl::Duration read_stall_timeout) {
  if (read_stall_timeout == absl::ZeroDuration()) return ReadVExact(fd, iovs);
  const std::chrono::steady_clock::time_point start =
      std::chrono::steady_clock::now();
  absl::Status status = ReadVExact(fd, iovs);
  if (status.ok()) return status;
  const absl::Duration elapsed =
      absl::FromChrono(std::chrono::steady_clock::now() - start);
  if (elapsed < read_stall_timeout) return status;
  return absl::DeadlineExceededError(absl::StrCat(
      "read failed after ", absl::FormatDuration(elapsed),
      ", at or past the accepted-connection read-stall timeout of ",
      absl::FormatDuration(read_stall_timeout), ": ", status.message()));
}

// ReadExact() counterpart of ReadVExactAccepted().
absl::Status ReadExactAccepted(int fd, void* buf, size_t len,
                               absl::Duration read_stall_timeout) {
  return ReadVExactAccepted(fd, {{buf, len}}, read_stall_timeout);
}

// How often a socket wait bounded by a session checks whether the session is
// draining, and so the longest such a wait takes to notice it.
constexpr absl::Duration kSessionPollTick = absl::Milliseconds(20);

// OK while `session` is live. Once it is draining, Cancelled naming its
// status; else, once its deadline() has passed, DeadlineExceeded (the clock
// decides). `what` names the operation that the session bounds.
absl::Status SessionStopStatus(const TransferSession& session,
                               absl::string_view what) {
  if (session.IsDraining()) {
    return absl::CancelledError(
        absl::StrCat(what, " stopped: its session is draining with status ",
                     session.GetStatus().ToString()));
  }
  const std::chrono::steady_clock::time_point deadline = session.deadline();
  if (deadline == std::chrono::steady_clock::time_point::max()) {
    return absl::OkStatus();
  }
  const std::chrono::steady_clock::time_point now =
      std::chrono::steady_clock::now();
  if (now < deadline) return absl::OkStatus();
  return absl::DeadlineExceededError(absl::StrCat(
      what, " stopped ", absl::FormatDuration(absl::FromChrono(now - deadline)),
      " past its session's deadline"));
}

// Waits until `fd` is ready for `events` (POLLIN or POLLOUT), has an error or
// hangup that the next send or receive reports, or has waited `max_wait`.
// Polls in ticks of at most kSessionPollTick, the last one ending at the
// deadline of `session` or once `max_wait` has passed, and returns
// SessionStopStatus() as soon as it is not OK. Returns OK once `fd` is ready
// or `max_wait` has passed; the caller's next send or receive tells which.
// Every socket step that a session bounds waits here.
absl::Status AwaitSocketForSession(
    int fd, int16_t events, const TransferSession& session,
    absl::string_view what,
    absl::Duration max_wait = absl::InfiniteDuration()) {
  const std::chrono::steady_clock::time_point start =
      std::chrono::steady_clock::now();
  while (true) {
    ABSL_RETURN_IF_ERROR(SessionStopStatus(session, what));
    const std::chrono::steady_clock::time_point now =
        std::chrono::steady_clock::now();
    const absl::Duration wait_left = max_wait - absl::FromChrono(now - start);
    if (wait_left <= absl::ZeroDuration()) return absl::OkStatus();
    absl::Duration wait = std::min(kSessionPollTick, wait_left);
    const std::chrono::steady_clock::time_point deadline = session.deadline();
    if (deadline != std::chrono::steady_clock::time_point::max()) {
      wait = std::min(wait, absl::FromChrono(deadline - now));
    }
    // Rounded up to at least 1 ms, so that a wait that times out has reached
    // the deadline (which SessionStopStatus() then reports) or `max_wait`.
    const int wait_ms =
        std::max(1, static_cast<int>(absl::ToInt64Milliseconds(
                        absl::Ceil(wait, absl::Milliseconds(1)))));
    struct pollfd pfd = {.fd = fd, .events = events, .revents = 0};
    const int ready = poll(&pfd, /*nfds=*/1, wait_ms);
    if (ready > 0) return absl::OkStatus();
    if (ready < 0) {
      const int last_errno = errno;
      if (last_errno != EINTR) {
        return InternalError(absl::StrCat(what, ": poll on tcp socket ", fd),
                             last_errno);
      }
    }
  }
}

// The bytes of at most IOV_MAX iovecs that partial sends or receives have not
// moved yet.
class PendingIovecs {
 public:
  explicit PendingIovecs(absl::Span<const struct iovec> iovs)
      : iovs_(iovs.begin(), iovs.end()) {
    for (const struct iovec& iov : iovs) bytes_left_ += iov.iov_len;
  }

  size_t bytes_left() const { return bytes_left_; }

  // A sendmsg() or recvmsg() message over the bytes left.
  struct msghdr Message() {
    struct msghdr msg = {};
    msg.msg_iov = iovs_.data() + first_iov_;
    msg.msg_iovlen = iovs_.size() - first_iov_;
    return msg;
  }

  // Marks the first `bytes` of the bytes left as moved.
  void Advance(size_t bytes) {
    bytes_left_ -= bytes;
    while (bytes > 0) {
      struct iovec& head = iovs_[first_iov_];
      if (bytes < head.iov_len) {
        head.iov_base = static_cast<uint8_t*>(head.iov_base) + bytes;
        head.iov_len -= bytes;
        return;
      }
      bytes -= head.iov_len;
      ++first_iov_;
    }
  }

 private:
  std::vector<struct iovec> iovs_;
  size_t first_iov_ = 0;  // The first iovec with bytes left.
  size_t bytes_left_ = 0;
};

// Sends all bytes of `iovs` (at most IOV_MAX of them) on blocking socket `fd`,
// like peregrine's WriteVExact(), but stops once `session` is not live
// (SessionStopStatus()): checks it first, then sends without blocking and
// waits in AwaitSocketForSession() whenever the socket buffer is full.
absl::Status SendVForSession(int fd, absl::Span<const struct iovec> iovs,
                             const TransferSession& session,
                             absl::string_view what) {
  ABSL_RETURN_IF_ERROR(SessionStopStatus(session, what));
  PendingIovecs pending(iovs);
  while (pending.bytes_left() > 0) {
    struct msghdr msg = pending.Message();
    const ssize_t sent = sendmsg(fd, &msg, MSG_DONTWAIT | MSG_NOSIGNAL);
    if (sent > 0) {
      pending.Advance(static_cast<size_t>(sent));
      continue;
    }
    const int last_errno = errno;
    if (sent == 0) {
      return absl::InternalError(
          absl::StrCat(what, ": sendmsg on tcp socket ", fd, " sent nothing"));
    }
    if (last_errno == EINTR) continue;
    if (last_errno == EAGAIN || last_errno == EWOULDBLOCK) {
      ABSL_RETURN_IF_ERROR(AwaitSocketForSession(fd, POLLOUT, session, what));
      continue;
    }
    return InternalError(absl::StrCat(what, ": sendmsg on tcp socket ", fd),
                         last_errno);
  }
  return absl::OkStatus();
}

// How much longer a receive on `fd` that last received bytes at
// `last_received` may wait for more under `read_stall_timeout`: infinitely for
// zero, which sets no timeout. Once the receive has received nothing for the
// whole timeout, returns DeadlineExceeded instead, which elapsed time decides,
// as in ReadVExactAccepted(). `what` names the receive.
absl::StatusOr<absl::Duration> ReadStallWaitLeft(
    int fd, absl::string_view what,
    std::chrono::steady_clock::time_point last_received,
    absl::Duration read_stall_timeout) {
  if (read_stall_timeout == absl::ZeroDuration()) {
    return absl::InfiniteDuration();
  }
  const absl::Duration stalled =
      absl::FromChrono(std::chrono::steady_clock::now() - last_received);
  if (stalled < read_stall_timeout) return read_stall_timeout - stalled;
  return absl::DeadlineExceededError(absl::StrCat(
      what, ": received nothing on tcp socket ", fd, " for ",
      absl::FormatDuration(stalled),
      ", at or past the accepted-connection read-stall timeout of ",
      absl::FormatDuration(read_stall_timeout)));
}

// Receives exactly the bytes of `iovs` (at most IOV_MAX of them) from blocking
// socket `fd`, like peregrine's ReadVExact(), but stops once `session` is not
// live (SessionStopStatus()): checks it first, then receives without blocking
// and waits in AwaitSocketForSession() whenever nothing is queued. A peer that
// closes the connection first fails it with Internal. A non-zero
// `read_stall_timeout` (an accepted connection's) also fails it once it has
// received nothing for that long (ReadStallWaitLeft()): SO_RCVTIMEO does not
// apply to receives that do not block.
absl::Status RecvVForSession(
    int fd, absl::Span<const struct iovec> iovs, const TransferSession& session,
    absl::string_view what,
    absl::Duration read_stall_timeout = absl::ZeroDuration()) {
  ABSL_RETURN_IF_ERROR(SessionStopStatus(session, what));
  PendingIovecs pending(iovs);
  // When this receive started or last received bytes.
  std::chrono::steady_clock::time_point last_received =
      std::chrono::steady_clock::now();
  while (pending.bytes_left() > 0) {
    struct msghdr msg = pending.Message();
    const ssize_t received = recvmsg(fd, &msg, MSG_DONTWAIT);
    if (received > 0) {
      pending.Advance(static_cast<size_t>(received));
      last_received = std::chrono::steady_clock::now();
      continue;
    }
    const int last_errno = errno;
    if (received == 0) {
      return absl::InternalError(
          absl::StrCat(what, ": peer closed tcp socket ", fd, " (eof) with ",
                       pending.bytes_left(), " byte(s) left to receive"));
    }
    if (last_errno == EINTR) continue;
    if (last_errno == EAGAIN || last_errno == EWOULDBLOCK) {
      ABSL_ASSIGN_OR_RETURN(
          const absl::Duration max_wait,
          ReadStallWaitLeft(fd, what, last_received, read_stall_timeout));
      ABSL_RETURN_IF_ERROR(
          AwaitSocketForSession(fd, POLLIN, session, what, max_wait));
      continue;
    }
    return InternalError(absl::StrCat(what, ": recvmsg on tcp socket ", fd),
                         last_errno);
  }
  return absl::OkStatus();
}

void RecordChunkReceiveWindow(
    RawProgress& prog, std::chrono::steady_clock::time_point recv_start,
    std::chrono::steady_clock::time_point recv_end) {
  if (!prog.first_recv_start.has_value() ||
      recv_start < *prog.first_recv_start) {
    prog.first_recv_start = recv_start;
  }
  if (!prog.last_recv_end.has_value() || recv_end > *prog.last_recv_end) {
    prog.last_recv_end = recv_end;
  }
}

std::optional<double> ComputeReceiveSpanMs(const RawProgress& prog) {
  if (!prog.first_recv_start.has_value() || !prog.last_recv_end.has_value() ||
      *prog.last_recv_end < *prog.first_recv_start) {
    return std::nullopt;
  }
  return absl::ToDoubleMilliseconds(
      absl::FromChrono(*prog.last_recv_end - *prog.first_recv_start));
}
}  // namespace

RawBufferTransport::RawBufferTransport(
    RawBufferTransportDelegate* delegate, int local_port,
    const std::vector<std::string>& local_ips,
    CustomRequestHandler custom_request_handler, size_t coalesce_window_bytes)
    : raw_delegate_(delegate),
      custom_request_handler_(std::move(custom_request_handler)),
      coalesce_window_bytes_(coalesce_window_bytes),
      bound_ip_(local_ips.empty() ? "127.0.0.1" : local_ips[0]),
      local_ips_(local_ips),
      local_port_(local_port),
      require_psp_tcp_(absl::GetFlag(FLAGS_peregrine_enable_psp_tcp)),
      pin_recv_threads_to_nic_numa_(PinRecvThreadsToNicNumaEnabled()),
      server_fd_(-1),
      stopping_(false),
      store_(RaidenMetricStore::GetGlobalMetricStore().HasBackends()
                 ? &RaidenMetricStore::GetGlobalMetricStore()
                 : nullptr) {
  // 1. Setup server listening socket.
  const absl::StatusOr<std::pair<int, int>> fd_port = CreateSocket(local_port_);
  if (!fd_port.ok()) {
    throw std::runtime_error(
        absl::StrCat("Failed to create server tcp listening socket: ",
                     fd_port.status().message()));
  }

  server_fd_ = fd_port->first;
  local_port_ = fd_port->second;
  DCHECK_GE(server_fd_, 0);
  DCHECK(1 <= local_port_ && local_port_ <= 65535);
  DCHECK(IsValidSocket(server_fd_));

  const int listen_backlog = GetPositiveIntFromEnvOrDefault(
      "TPU_RAIDEN_TCP_LISTEN_BACKLOG", kDefaultListenBacklog);
  if (listen(server_fd_, listen_backlog) < 0) {
    LOG(FATAL) << "Failed to listen on server socket: " << std::strerror(errno);
  }
  LOG(INFO) << "bound_ip_: " << bound_ip_
            << ", local_ips_: " << absl::StrJoin(local_ips_, ",")
            << ", local_port_: " << local_port_ << ", listening tcp socket "
            << server_fd_ << ": " << GetAddrPortPair(server_fd_)
            << ", listen_backlog: " << listen_backlog
            << ", pin_recv_threads_to_nic_numa: "
            << pin_recv_threads_to_nic_numa_;

  // 2. Start listener
  listener_thread_ = std::thread(&RawBufferTransport::ListenerLoop, this);
}

RawBufferTransport::~RawBufferTransport() {
  stopping_ = true;
  if (server_fd_ < 0) return;

  // 1. Listener side:
  // 1.1 Shutdown on all active sockets to unblock the threads.
  DCHECK(IsValidSocket(server_fd_));
  shutdown(server_fd_, SHUT_RDWR);
  {
    absl::MutexLock _(mu_);
    for (int fd : active_client_fds_) {
      shutdown(fd, SHUT_RDWR);
    }
  }
  // 1.2 Join the listener, then drain the detached connection workers.
  if (listener_thread_.joinable()) {
    listener_thread_.join();
  }
  connection_threads_.AwaitAllDone();
  {
    absl::MutexLock _(mu_);
    // Each worker thread should have closed its own client_fd.
    DCHECK(active_client_fds_.empty());
  }
  // 1.3 Close the listening socket after listener_thread_ has joined.
  close(server_fd_);
  server_fd_ = -1;

  // 2. Connector side:
  // Close all pooled file descriptors _after_ all the threads are joined.
  conn_pool_.Close();
}

absl::Status RawBufferTransport::ProcessPeerRequest(
    int client_fd, absl::Duration read_stall_timeout) {
  char header_buf[kChunkHeaderSize];
  FaultInjectSocket(hooks::kRawBufferTransportRecvHeader, client_fd);
  ABSL_RETURN_IF_ERROR(ReadExactAccepted(
      client_fd, header_buf, sizeof(header_buf), read_stall_timeout));
  ABSL_ASSIGN_OR_RETURN(const ChunkHeader header,
                        DeserializeChunkHeader(header_buf));

  if ABSL_PREDICT_FALSE (header.op == kOpBufferPull) {  // peer pull request
    const uint32_t src_offset = header.remote_id;
    const uint32_t src_shard_idx = header.local_id;
    const uint32_t size_bytes = header.count_or_size;
    const uint16_t buf_id = header.buffer_id;

    ABSL_ASSIGN_OR_RETURN(
        const absl::Span<uint8_t> host_buffer,
        raw_delegate_->GetHostBuffer(buf_id, src_shard_idx),
        _.SetCode(absl::StatusCode::kInvalidArgument).SetPrepend()
            << "Source out of bounds: ");
    uint8_t* const base_host_ptr = host_buffer.data();
    const size_t host_size = host_buffer.size();
    if (size_bytes > host_size || src_offset > host_size - size_bytes) {
      return absl::InvalidArgumentError("Source out of bounds");
    }
    uint8_t* const src_ptr = base_host_ptr + src_offset;
    ABSL_RETURN_IF_ERROR(WriteExact(client_fd, src_ptr, size_bytes));
    if (size_bytes > 0 && store_ != nullptr) {
      store_->IncrementCounter(metric_names::kWeightSyncSentBytesTotal, {},
                               size_bytes);
    }
    return absl::OkStatus();

  } else if (header.op == kOpBufferPush) {  // peer push request
    const std::chrono::steady_clock::time_point recv_start =
        std::chrono::steady_clock::now();
    const uint32_t dst_offset = header.remote_id;
    const uint32_t dst_shard_idx = header.local_id;
    const uint32_t size_bytes = header.count_or_size;
    const uint16_t buf_id = header.buffer_id;

    ABSL_ASSIGN_OR_RETURN(const std::shared_ptr<TransferSession> session,
                          LookupPushSession(*raw_delegate_, header.uuid));
    if (session != nullptr) {
      return absl::FailedPreconditionError(absl::StrCat(
          "op-5 push of uuid=", header.uuid,
          " refused: a session holds this uuid; versioned data uses op 7"));
    }

    ABSL_ASSIGN_OR_RETURN(
        const absl::Span<uint8_t> host_buffer,
        raw_delegate_->GetHostBuffer(buf_id, dst_shard_idx),
        _.SetCode(absl::StatusCode::kInvalidArgument).SetPrepend()
            << "Destination out of bounds: ");
    uint8_t* const base_host_ptr = host_buffer.data();
    const size_t host_size = host_buffer.size();
    if (size_bytes > host_size || dst_offset > host_size - size_bytes) {
      return absl::InvalidArgumentError("Destination out of bounds");
    }
    uint8_t* const dest_ptr = base_host_ptr + dst_offset;
    ABSL_RETURN_IF_ERROR(
        ReadExactAccepted(client_fd, dest_ptr, size_bytes, read_stall_timeout));
    if (size_bytes > 0 && store_ != nullptr) {
      store_->IncrementCounter(metric_names::kWeightSyncReceivedBytesTotal, {},
                               size_bytes);
    }

    TestOnlyRateLimiter* const limiter =
        test_only_ingress_rate_limiter_raw_.load(std::memory_order_relaxed);
    if (ABSL_PREDICT_FALSE(limiter != nullptr)) {
      limiter->Consume(size_bytes);
    }
    const std::chrono::steady_clock::time_point recv_end =
        std::chrono::steady_clock::now();

    const uint8_t ack = 1;
    ABSL_RETURN_IF_ERROR(WriteExact(client_fd, &ack, 1));

    bool trigger_h2d = false;
    std::optional<double> recv_span_ms;
    std::vector<size_t> layers_to_trigger;
    if (header.uuid > 0) {
      absl::MutexLock lock(raw_progress_mu_);
      auto& prog = raw_progress_[header.uuid];
      prog.completed_chunks++;
      RecordChunkReceiveWindow(prog, recv_start, recv_end);
      if (ABSL_PREDICT_FALSE(VLOG_IS_ON(1))) {
        prog.total_bytes += size_bytes;
        if (prog.first_chunk_time == absl::InfinitePast()) {
          prog.first_chunk_time = absl::Now();
          double elapsed_since_arm_ms =
              (prog.arm_time != absl::InfinitePast())
                  ? absl::ToDoubleMilliseconds(prog.first_chunk_time -
                                               prog.arm_time)
                  : -1.0;
          VLOG(1) << "RAIDEN_DIAG recv first_chunk uuid=" << header.uuid
                  << " batch_size=1"
                  << " elapsed_since_arm_ms=" << elapsed_since_arm_ms;
        }
      }
      prog.completed_chunks_per_layer[buf_id]++;
      auto it = prog.expected_chunks_per_layer.find(buf_id);
      if (it != prog.expected_chunks_per_layer.end() && it->second > 0 &&
          prog.completed_chunks_per_layer[buf_id] >= it->second &&
          !prog.triggered_layers.contains(buf_id)) {
        prog.triggered_layers.insert(buf_id);
        layers_to_trigger.push_back(buf_id);
      }
      VLOG(1) << "Received chunk for uuid=" << header.uuid
              << " shard=" << dst_shard_idx << " offset=" << dst_offset
              << " size=" << size_bytes << " progress=" << prog.completed_chunks
              << "/"
              << (prog.expected_chunks.has_value()
                      ? std::to_string(*prog.expected_chunks)
                      : "unknown");
      // Tolerate receiving more chunks than registered (e.g. when the
      // expected count is a lower-bound estimate) so completion triggers
      // reliably: use '>=' rather than '=='.
      if (prog.expected_chunks.has_value() &&
          prog.completed_chunks >= *prog.expected_chunks) {
        if (ABSL_PREDICT_FALSE(VLOG_IS_ON(1))) {
          auto now = absl::Now();
          double elapsed_since_arm_ms =
              (prog.arm_time != absl::InfinitePast())
                  ? absl::ToDoubleMilliseconds(now - prog.arm_time)
                  : -1.0;
          double elapsed_since_first_chunk_ms =
              (prog.first_chunk_time != absl::InfinitePast())
                  ? absl::ToDoubleMilliseconds(now - prog.first_chunk_time)
                  : -1.0;
          VLOG(1) << "RAIDEN_DIAG recv complete uuid=" << header.uuid
                  << " received_count=" << prog.completed_chunks
                  << " expected_count=" << *prog.expected_chunks
                  << " elapsed_since_arm_ms=" << elapsed_since_arm_ms
                  << " elapsed_since_first_chunk_ms="
                  << elapsed_since_first_chunk_ms
                  << " bytes=" << prog.total_bytes;
        }
        recv_span_ms = ComputeReceiveSpanMs(prog);
        raw_progress_.erase(header.uuid);
        trigger_h2d = true;
        VLOG(1) << "Triggering H2D for uuid=" << header.uuid;
      }
    }

    for (size_t l : layers_to_trigger) {
      ABSL_RETURN_IF_ERROR(raw_delegate_->OnLayerDataReceived(l, header.uuid));
    }
    if (trigger_h2d) {
      if (recv_span_ms.has_value()) {
        raw_delegate_->OnTransferReceiveSpanRecorded(header.uuid,
                                                     *recv_span_ms);
      }
      ABSL_RETURN_IF_ERROR(raw_delegate_->OnDataReceived(header.uuid));
    }

    return absl::OkStatus();

  } else if (header.op == kOpBufferPushBatched) {  // peer batched push request
    const std::chrono::steady_clock::time_point recv_start =
        std::chrono::steady_clock::now();
    const uint32_t batch_size = header.count_or_size;
    static_assert(IOV_MAX == 1024);
    if (batch_size > IOV_MAX) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Batch size ", batch_size, " exceeds IOV_MAX (", IOV_MAX, ")"));
    }
    const size_t m_size = GetChunkMetadataSize(header.version);
    std::vector<char> meta_buf(m_size * batch_size);
    ABSL_RETURN_IF_ERROR(ReadExactAccepted(
        client_fd, meta_buf.data(), meta_buf.size(), read_stall_timeout));

    std::vector<ChunkMetadata> metadata(batch_size);
    for (uint32_t i = 0; i < batch_size; ++i) {
      absl::Span<const char> item_bytes(meta_buf.data() + i * m_size, m_size);
      ABSL_ASSIGN_OR_RETURN(
          metadata[i], DeserializeChunkMetadata(item_bytes, header.version));
    }

    // If a session holds the push's uuid, that session must admit the push
    // before any payload byte is written, bounds the payload read (it stops
    // once the session is draining or past its deadline()), is told about each
    // item once its bytes are in host memory, and decides the transfer's
    // outcome, as for KV's block pushes and gRPC pushes. Pushes that no session
    // holds take the legacy path.
    ABSL_ASSIGN_OR_RETURN(const std::shared_ptr<TransferSession> session,
                          LookupPushSession(*raw_delegate_, header.uuid));
    if (session != nullptr) {
      ABSL_RETURN_IF_ERROR(BeginSessionPush(*session, header.uuid));
    }

    uint64_t total_bytes = 0;
    const absl::Status op_status = [&]() -> absl::Status {
      // Validate every item upfront with overflow-checked uint64_t arithmetic
      // and zero iovec allocation; payload iovecs are streamed in fixed IOV_MAX
      // windows below.
      constexpr uint64_t kMaxTotalBytes =
          static_cast<uint64_t>(std::numeric_limits<ssize_t>::max());
      constexpr uint64_t kMaxIovs = static_cast<uint64_t>(IOV_MAX);
      std::vector<uint8_t*> base_ptrs(batch_size, nullptr);
      uint64_t iov_hint = 0;

      for (uint32_t i = 0; i < batch_size; ++i) {
        const ChunkMetadata& meta = metadata[i];
        ABSL_ASSIGN_OR_RETURN(
            const absl::Span<uint8_t> host_buffer,
            raw_delegate_->GetHostBuffer(meta.layer_idx, meta.dst_shard_idx),
            _.SetCode(absl::StatusCode::kInvalidArgument).SetPrepend()
                << "Destination host pointer is null in batched push: ");
        base_ptrs[i] = host_buffer.data();
        const uint64_t host_size = host_buffer.size();
        const uint64_t count =
            meta.count > 0 ? static_cast<uint64_t>(meta.count) : uint64_t{1};
        const uint64_t dst_stride =
            meta.dst_stride_bytes > 0 ? meta.dst_stride_bytes : meta.size_bytes;
        const bool is_contiguous = count == 1 || dst_stride == meta.size_bytes;

        uint64_t item_bytes = 0;
        if (is_contiguous) {
          if (meta.size_bytes > 0 && count > host_size / meta.size_bytes) {
            return absl::InvalidArgumentError(absl::StrCat(
                "Destination out of bounds in batched push: item ", i,
                " (layer ", meta.layer_idx, ", shard ", meta.dst_shard_idx,
                ") count ", count, " * size_bytes ", meta.size_bytes,
                " exceeds host buffer size ", host_size));
          }
          item_bytes = count * meta.size_bytes;
          if (meta.dst_offset_bytes > host_size - item_bytes) {
            return absl::InvalidArgumentError(absl::StrCat(
                "Destination out of bounds in batched push: item ", i,
                " (layer ", meta.layer_idx, ", shard ", meta.dst_shard_idx,
                ") offset ", meta.dst_offset_bytes, " + bytes ", item_bytes,
                " exceeds host buffer size ", host_size));
          }
        } else {
          if (dst_stride < meta.size_bytes) {
            return absl::InvalidArgumentError(absl::StrCat(
                "Destination stride (", dst_stride,
                ") cannot be smaller than slice size (", meta.size_bytes,
                ") in strided push for item ", i, " (layer ", meta.layer_idx,
                ", shard ", meta.dst_shard_idx, ")"));
          }
          if (meta.size_bytes > host_size) {
            return absl::InvalidArgumentError(absl::StrCat(
                "Destination out of bounds in strided push: item ", i,
                " (layer ", meta.layer_idx, ", shard ", meta.dst_shard_idx,
                ") size_bytes ", meta.size_bytes, " exceeds host buffer size ",
                host_size));
          }
          if (count - 1 > (host_size - meta.size_bytes) / dst_stride) {
            return absl::InvalidArgumentError(absl::StrCat(
                "Destination out of bounds in strided push: item ", i,
                " (layer ", meta.layer_idx, ", shard ", meta.dst_shard_idx,
                ") count ", count, " with stride ", dst_stride,
                " and size_bytes ", meta.size_bytes,
                " exceeds host buffer size ", host_size));
          }
          const uint64_t span = (count - 1) * dst_stride + meta.size_bytes;
          if (meta.dst_offset_bytes > host_size - span) {
            return absl::InvalidArgumentError(absl::StrCat(
                "Destination out of bounds in strided push: item ", i,
                " (layer ", meta.layer_idx, ", shard ", meta.dst_shard_idx,
                ") offset ", meta.dst_offset_bytes, " + span ", span,
                " exceeds host buffer size ", host_size));
          }
          item_bytes = count * meta.size_bytes;
        }

        if (item_bytes > kMaxTotalBytes - total_bytes) {
          return absl::InvalidArgumentError(absl::StrCat(
              "Total batched push bytes overflow at item ", i, " (layer ",
              meta.layer_idx, ", shard ", meta.dst_shard_idx, "): total_bytes ",
              total_bytes, " + item_bytes ", item_bytes, " exceeds limit ",
              kMaxTotalBytes));
        }
        total_bytes += item_bytes;
        if (meta.size_bytes > 0) {
          iov_hint += std::min(is_contiguous ? uint64_t{1} : count,
                               kMaxIovs - iov_hint);
        }
      }

      if (total_bytes > 0) {
        std::vector<struct iovec> iovs;
        iovs.reserve(static_cast<size_t>(iov_hint));
        auto flush_iovs = [&]() -> absl::Status {
          if (iovs.empty()) return absl::OkStatus();
          ABSL_RETURN_IF_ERROR(
              session == nullptr
                  ? ReadVExactAccepted(client_fd, iovs, read_stall_timeout)
                  : RecvVForSession(
                        client_fd, iovs, *session,
                        absl::StrCat("op-7 push of uuid=", header.uuid),
                        read_stall_timeout));
          iovs.clear();
          return absl::OkStatus();
        };
        auto push_iov = [&](uint8_t* ptr, size_t len) -> absl::Status {
          if (len == 0) return absl::OkStatus();
          if (!iovs.empty() && static_cast<uint8_t*>(iovs.back().iov_base) +
                                       iovs.back().iov_len ==
                                   ptr) {
            iovs.back().iov_len += len;
            return absl::OkStatus();
          }
          if (iovs.size() == IOV_MAX) {
            ABSL_RETURN_IF_ERROR(flush_iovs());
          }
          iovs.push_back({.iov_base = ptr, .iov_len = len});
          return absl::OkStatus();
        };

        for (uint32_t i = 0; i < batch_size; ++i) {
          const ChunkMetadata& meta = metadata[i];
          if (meta.size_bytes == 0) continue;
          uint8_t* const base_host_ptr = base_ptrs[i];
          const uint64_t count =
              meta.count > 0 ? static_cast<uint64_t>(meta.count) : uint64_t{1};
          const uint64_t dst_stride = meta.dst_stride_bytes > 0
                                          ? meta.dst_stride_bytes
                                          : meta.size_bytes;
          if (count == 1 || dst_stride == meta.size_bytes) {
            const size_t task_bytes =
                static_cast<size_t>(count * meta.size_bytes);
            ABSL_RETURN_IF_ERROR(
                push_iov(base_host_ptr + meta.dst_offset_bytes, task_bytes));
          } else {
            for (uint64_t c = 0; c < count; ++c) {
              ABSL_RETURN_IF_ERROR(push_iov(
                  base_host_ptr + meta.dst_offset_bytes + c * dst_stride,
                  static_cast<size_t>(meta.size_bytes)));
            }
          }
        }
        ABSL_RETURN_IF_ERROR(flush_iovs());
      }
      if (total_bytes > 0 && store_ != nullptr) {
        store_->IncrementCounter(metric_names::kWeightSyncReceivedBytesTotal,
                                 {}, total_bytes);
      }

      TestOnlyRateLimiter* const limiter =
          test_only_ingress_rate_limiter_raw_.load(std::memory_order_relaxed);
      if (ABSL_PREDICT_FALSE(limiter != nullptr)) {
        limiter->Consume(total_bytes);
      }

      if (session != nullptr) {
        // One OnDataReceived() call per item, including items with no bytes:
        // the receive session counts pushed items per layer, the same unit the
        // sender's schedule uses.
        for (const ChunkMetadata& meta : metadata) {
          const int shard = static_cast<int>(meta.dst_shard_idx);
          ABSL_RETURN_IF_ERROR(
              session->OnDataReceived(meta.layer_idx, {}, {shard}));
        }
      }
      return absl::OkStatus();
    }();

    if (session != nullptr) {
      ABSL_RETURN_IF_ERROR(EndSessionPush(*session, header.uuid, op_status));
      // The ACK goes out only after the push ended cleanly. On an error the
      // connection closes, so the sender sees the push fail.
      const uint8_t ack = 1;
      return WriteExact(client_fd, &ack, 1);
    }
    ABSL_RETURN_IF_ERROR(op_status);
    const std::chrono::steady_clock::time_point recv_end =
        std::chrono::steady_clock::now();

    const uint8_t ack = 1;
    ABSL_RETURN_IF_ERROR(WriteExact(client_fd, &ack, 1));

    bool trigger_h2d = false;
    std::optional<double> recv_span_ms;
    std::vector<size_t> layers_to_trigger;
    if (header.uuid > 0) {
      // Collapse the batch into a per-layer histogram *before* taking the
      // lock. `metadata` is thread-local to this connection worker, so this
      // needs no synchronization. Chunks of a batch normally all belong to the
      // same layer, so the histogram usually holds a single entry: this turns
      // ~3 hash operations per chunk under `raw_progress_mu_` into ~3 per
      // distinct layer.
      Histogram<size_t> layer_histogram;
      for (uint32_t i = 0; i < batch_size; ++i) {
        layer_histogram.Add(metadata[i].layer_idx, 1);
      }

      absl::MutexLock lock(raw_progress_mu_);
      auto& prog = raw_progress_[header.uuid];
      prog.completed_chunks += batch_size;
      if (batch_size > 0) {
        RecordChunkReceiveWindow(prog, recv_start, recv_end);
      }
      if (ABSL_PREDICT_FALSE(VLOG_IS_ON(1))) {
        prog.total_bytes += total_bytes;
        if (prog.first_chunk_time == absl::InfinitePast()) {
          prog.first_chunk_time = absl::Now();
          double elapsed_since_arm_ms =
              (prog.arm_time != absl::InfinitePast())
                  ? absl::ToDoubleMilliseconds(prog.first_chunk_time -
                                               prog.arm_time)
                  : -1.0;
          VLOG(1) << "RAIDEN_DIAG recv first_chunk uuid=" << header.uuid
                  << " batch_size=" << batch_size
                  << " elapsed_since_arm_ms=" << elapsed_since_arm_ms;
        }
      }
      for (const auto& [l, count] : layer_histogram) {
        // Adding the whole run at once crosses the per-layer threshold exactly
        // when the equivalent sequence of single increments would, because the
        // counter only ever grows.
        uint32_t& completed = prog.completed_chunks_per_layer[l];
        completed += count;
        auto it = prog.expected_chunks_per_layer.find(l);
        if (it != prog.expected_chunks_per_layer.end() && it->second > 0 &&
            completed >= it->second && !prog.triggered_layers.contains(l)) {
          prog.triggered_layers.insert(l);
          layers_to_trigger.push_back(l);
        }
      }
      VLOG(1) << "Received batched chunks for uuid=" << header.uuid
              << " batch_size=" << batch_size
              << " distinct_layers=" << layer_histogram.size()
              << " progress=" << prog.completed_chunks << "/"
              << (prog.expected_chunks.has_value()
                      ? std::to_string(*prog.expected_chunks)
                      : "unknown");
      if (prog.expected_chunks.has_value() &&
          prog.completed_chunks >= *prog.expected_chunks) {
        if (ABSL_PREDICT_FALSE(VLOG_IS_ON(1))) {
          auto now = absl::Now();
          double elapsed_since_arm_ms =
              (prog.arm_time != absl::InfinitePast())
                  ? absl::ToDoubleMilliseconds(now - prog.arm_time)
                  : -1.0;
          double elapsed_since_first_chunk_ms =
              (prog.first_chunk_time != absl::InfinitePast())
                  ? absl::ToDoubleMilliseconds(now - prog.first_chunk_time)
                  : -1.0;
          VLOG(1) << "RAIDEN_DIAG recv complete uuid=" << header.uuid
                  << " received_count=" << prog.completed_chunks
                  << " expected_count=" << *prog.expected_chunks
                  << " elapsed_since_arm_ms=" << elapsed_since_arm_ms
                  << " elapsed_since_first_chunk_ms="
                  << elapsed_since_first_chunk_ms
                  << " bytes=" << prog.total_bytes;
        }
        recv_span_ms = ComputeReceiveSpanMs(prog);
        raw_progress_.erase(header.uuid);
        trigger_h2d = true;
        VLOG(1) << "Triggering H2D for uuid=" << header.uuid;
      }
    }

    for (size_t l : layers_to_trigger) {
      ABSL_RETURN_IF_ERROR(raw_delegate_->OnLayerDataReceived(l, header.uuid));
    }
    if (trigger_h2d) {
      if (recv_span_ms.has_value()) {
        raw_delegate_->OnTransferReceiveSpanRecorded(header.uuid,
                                                     *recv_span_ms);
      }
      ABSL_RETURN_IF_ERROR(raw_delegate_->OnDataReceived(header.uuid));
    }

    return absl::OkStatus();
  } else {
    if (custom_request_handler_) {
      return custom_request_handler_(client_fd, header);
    }
    return absl::UnimplementedError(
        absl::StrCat("Unsupported raw transport op code: ", header.op));
  }
}

void RawBufferTransport::ConnectionWorker(int client_fd,
                                          absl::Duration read_stall_timeout) {
  DCHECK_GE(client_fd, 0);
  // One connection is served by exactly this thread for its whole life, and
  // the kernel's copy into the delegate's host buffers runs on whichever CPU
  // this thread occupies. Pinning to the NUMA node of the NIC the connection
  // arrived on keeps that copy node-local when the sender steers each shard's
  // stream to the NIC adjacent to the shard's host memory. The lookup is a
  // getsockname() plus a cached table scan, paid once per connection.
  std::string numa_note;
  if (pin_recv_threads_to_nic_numa_) {
    std::optional<HostNicAddress> nic = GetSocketLocalNic(client_fd);
    if (nic.has_value() && nic->numa_node >= 0) {
      const int rc = PinCurrentThreadToNumaNode(nic->numa_node);
      numa_note = absl::StrCat(", nic=", nic->interface_name,
                               ", numa=", nic->numa_node);
      if (rc == 0) {
        absl::StrAppend(&numa_note, ", pinned");
      } else {
        absl::StrAppend(&numa_note, ", pin failed rc=", rc);
      }
    } else {
      numa_note = ", nic=unresolved, not pinned";
    }
  }
  LOG(INFO) << absl::StrCat("accepted tcp socket ", client_fd, ": ",
                            GetAddrPortPair(client_fd), numa_note);
  while (!stopping_) {
    struct pollfd pfd;
    pfd.fd = client_fd;
    pfd.events = POLLIN;
    int ret = poll(&pfd, 1, 50);
    if (ret < 0) {
      // EINTR (interrupted by a signal) and EAGAIN (transient kernel resource
      // pressure) are benign: retry the poll rather than tearing down a healthy
      // connection. Only a genuine error closes the connection.
      if (errno == EINTR || errno == EAGAIN) continue;
      break;
    }
    if (ret == 0) continue;

    // A peer that closes an idle connection between requests (a sender
    // releasing its connections once a transfer settled) delivers EOF with no
    // header: the connection simply ended, no request failed. The destructor's
    // shutdown() also reads as EOF here; that is a local stop, not a peer
    // close, so it is not logged.
    char peek = 0;
    const ssize_t peeked = recv(client_fd, &peek, 1, MSG_PEEK | MSG_DONTWAIT);
    if (peeked == 0) {
      if (!stopping_) {
        LOG(INFO) << absl::StrCat("peer closed tcp socket ", client_fd, ": ",
                                  GetAddrPortPair(client_fd));
      }
      break;
    }

    if (absl::Status status = ProcessPeerRequest(client_fd, read_stall_timeout);
        !status.ok()) {
      LOG(ERROR) << "ProcessPeerRequest failed: " << status;
      break;
    }
  }

  DCHECK_GE(client_fd, 0);
  {
    absl::MutexLock lock(mu_);
    active_client_fds_.erase(client_fd);
  }
  close(client_fd);
}

absl::StatusOr<PspToken> RawBufferTransport::RegisterPspPeer(
    uint32_t client_spi, absl::string_view client_key,
    absl::string_view peer_target) {
  if (!require_psp_tcp_) {
    return absl::InvalidArgumentError(
        "PSP is not enabled in transport");
  }
  absl::MutexLock lock(psp_mu_);
  if (stopping_ || server_fd_ < 0) {
    return absl::FailedPreconditionError(
        "Transport is stopping or listening socket is not initialized.");
  }

  return PspRegisterPeer(server_fd_, client_spi, client_key, peer_target);
}

void RawBufferTransport::ListenerLoop() {
  const int server_fd = server_fd_.load();
  DCHECK(IsValidSocket(server_fd));
  const size_t accept_batch_reserve =
      static_cast<size_t>(GetPositiveIntFromEnvOrDefault(
          "TPU_RAIDEN_TCP_ACCEPT_BATCH_RESERVE", kDefaultAcceptBatchReserve));
  while (!stopping_) {
    struct pollfd pfd;
    pfd.fd = server_fd;
    pfd.events = POLLIN;
    int ret = poll(&pfd, 1, 50);
    if (ret <= 0) {
      if (stopping_) break;
      continue;
    }

    // Each connection accepted in this batch, with the read-stall timeout its
    // socket was given.
    struct AcceptedConnection {
      int fd;
      absl::Duration read_stall_timeout;  // Zero for none.
    };
    std::vector<AcceptedConnection> accepted;
    accepted.reserve(accept_batch_reserve);
    while (!stopping_) {
      struct sockaddr_in6 client_addr;
      socklen_t clilen = sizeof(client_addr);
      int client_fd =
          FaultInjectErrno(hooks::kRawBufferTransportAccept, EMFILE)
              ? -1
              : accept(server_fd,
                       reinterpret_cast<struct sockaddr*>(&client_addr),
                       &clilen);
      if (client_fd < 0) {
        if (!stopping_) {
          const int err = errno;
          LOG_EVERY_N_SEC(ERROR, 1) << "accept() failed: " << std::strerror(err)
                                    << " (errno=" << err << ")";
        }
        break;
      }
      if (require_psp_tcp_ && !IsPspEnabled(client_fd)) {
        close(client_fd);
        LOG_EVERY_N_SEC(ERROR, 1)
            << "Unencrypted TCP connection rejected on PSP listener";
      } else {
        int opt = 1;
        setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, &opt, sizeof(opt));
        int buf_opt = 16 * 1024 * 1024;  // 16MB
        setsockopt(client_fd, SOL_SOCKET, SO_SNDBUF, &buf_opt, sizeof(buf_opt));
        setsockopt(client_fd, SOL_SOCKET, SO_RCVBUF, &buf_opt, sizeof(buf_opt));
        DCHECK_GE(client_fd, 0);
        const absl::Duration read_stall_timeout =
            absl::Microseconds(accepted_read_stall_timeout_us_.load());
        if (const absl::Status status =
                ApplyReadStallTimeout(client_fd, read_stall_timeout);
            !status.ok()) {
          close(client_fd);
          LOG_EVERY_N_SEC(ERROR, 1)
              << "Accepted tcp connection closed: " << status;
        } else {
          accepted.push_back({client_fd, read_stall_timeout});
        }
      }

      struct pollfd next_pfd;
      next_pfd.fd = server_fd;
      next_pfd.events = POLLIN;
      next_pfd.revents = 0;
      if (poll(&next_pfd, 1, 0) <= 0 || (next_pfd.revents & POLLIN) == 0) {
        break;
      }
    }

    if (accepted.empty()) {
      if (stopping_) break;
      continue;
    }

    {
      absl::MutexLock lock(mu_);
      if (stopping_) {
        for (const AcceptedConnection& connection : accepted) {
          close(connection.fd);
        }
        accepted.clear();
      } else {
        for (const AcceptedConnection& connection : accepted) {
          active_client_fds_.insert(connection.fd);
        }
      }
    }
    for (const AcceptedConnection& connection : accepted) {
      connection_threads_.Spawn([this, connection] {
        ConnectionWorker(connection.fd, connection.read_stall_timeout);
      });
    }
  }
}

absl::Status RawBufferTransport::PullBuffer(
    absl::string_view peer, size_t buffer_id, size_t src_shard_idx,
    size_t src_offset_bytes, size_t dst_shard_idx, size_t dst_offset_bytes,
    size_t size_bytes) {
  if (peer.empty()) {
    return absl::InvalidArgumentError("Source peer address cannot be empty");
  }

  // A missing destination buffer is rejected for any |size_bytes|, including 0.
  ABSL_ASSIGN_OR_RETURN(
      const absl::Span<uint8_t> host_buffer,
      raw_delegate_->GetHostBuffer(buffer_id, dst_shard_idx),
      _.SetCode(absl::StatusCode::kInvalidArgument).SetPrepend()
          << "Destination host pointer is null: ");
  uint8_t* const base_host_ptr = host_buffer.data();
  const size_t host_size = host_buffer.size();
  if (size_bytes > host_size || dst_offset_bytes > host_size - size_bytes) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Destination offset out of bounds. Offset: ", dst_offset_bytes,
        ", Size: ", size_bytes, ", Shard Host Size: ", host_size));
  }

  uint8_t* dest_ptr = base_host_ptr + dst_offset_bytes;
  ABSL_ASSIGN_OR_RETURN(
      const BufferRequest req,
      BuildBufferRequest(buffer_id, src_shard_idx, src_offset_bytes, dest_ptr,
                         size_bytes,
                         /*uuid=*/0, kOpBufferPull));
  return ProcessSocketBufferPull(peer, req);
}

std::string RawBufferTransport::SourceIpForPeer(absl::string_view peer) const {
  if (!require_psp_tcp_ && !IsSourceBindEnabled()) return "";
  std::vector<std::string> routable;
  for (const std::string& local_ip : local_ips_) {
    const absl::StatusOr<bool> routes = SourceIpRoutesToPeer(local_ip, peer);
    if (!routes.ok()) {
      LOG_FIRST_N(WARNING, 8)
          << "Skipping source IP " << local_ip << " for peer " << peer
          << ": route lookup failed: " << routes.status();
      continue;
    }
    if (*routes) routable.push_back(local_ip);
  }
  if (routable.empty()) {
    LOG_FIRST_N(WARNING, 8)
        << "No source IP in [" << absl::StrJoin(local_ips_, ", ")
        << "] routes to peer " << peer
        << " through its own NIC; letting the kernel pick the source";
    return "";
  }
  const size_t idx = source_ip_rr_.fetch_add(1, std::memory_order_relaxed);
  return routable[idx % routable.size()];
}

absl::Status RawBufferTransport::ProcessSocketBufferPull(
    absl::string_view peer, const BufferRequest& request) {
  if (peer.empty()) {
    absl::Status status =
        absl::InvalidArgumentError("Source peer address cannot be empty");
    RecordWeightSyncFailure(store_, status, metric_labels::kDirectionPull);
    return status;
  }
  // ChunkHeader wire protocol uses 32-bit fields for remote_id and
  // count_or_size; validate against uint32 max to prevent silent truncation on
  // the wire.
  if (request.remote_id > std::numeric_limits<uint32_t>::max()) {
    absl::Status status =
        absl::InvalidArgumentError("Source offset exceeds uint32 max");
    RecordWeightSyncFailure(store_, status, metric_labels::kDirectionPull);
    return status;
  }
  if (request.len > std::numeric_limits<uint32_t>::max()) {
    absl::Status status =
        absl::InvalidArgumentError("Pull size exceeds uint32 max");
    RecordWeightSyncFailure(store_, status, metric_labels::kDirectionPull);
    return status;
  }

  const std::string source_ip = SourceIpForPeer(peer);
  auto conn_or = BorrowConnection(peer, source_ip);
  if (!conn_or.ok()) {
    RecordWeightSyncFailure(store_, conn_or.status(),
                            metric_labels::kDirectionPull);
    return conn_or.status();
  }
  const int fd = *conn_or;
  bool ok_to_pool = false;
  auto fd_cleaner = absl::MakeCleanup(
      [&] { ReturnConnection(ok_to_pool, fd, peer, source_ip); });

  ChunkHeader header = {};
  header.version = 1;
  header.op = kOpBufferPull;
  header.buffer_id = static_cast<uint16_t>(request.layer_idx);
  header.remote_id = static_cast<uint32_t>(request.remote_id);
  header.local_id = request.local_id;
  header.count_or_size = static_cast<uint32_t>(request.len);

  const auto s_header = SerializeChunkHeader(header);
  const auto start_ts = std::chrono::steady_clock::now();

  auto pull_body = [&]() -> absl::Status {
    ABSL_RETURN_IF_ERROR(WriteExact(fd, s_header.data(), s_header.size()));

    if (request.len > 0) {
      if (request.laddr == nullptr) {
        return absl::InvalidArgumentError("Destination host pointer is null");
      }
      ABSL_RETURN_IF_ERROR(ReadExact(fd, request.laddr, request.len));
    }
    return absl::OkStatus();
  };

  absl::Status status = pull_body();
  if (!status.ok()) {
    RecordWeightSyncFailure(store_, status, metric_labels::kDirectionPull);
    return status;
  }
  const auto end_ts = std::chrono::steady_clock::now();

  if (request.len > 0 && store_ != nullptr) {
    store_->IncrementCounter(metric_names::kWeightSyncReceivedBytesTotal,
                             kPullResponseLabels, request.len);
    RecordWeightSyncP2pTransferTime(store_, start_ts, end_ts,
                                    ExtractFirstEndpointIp({std::string(peer)}),
                                    bound_ip_);
  }

  ok_to_pool = true;
  return absl::OkStatus();
}

absl::Status RawBufferTransport::RegisterExpectedChunks(
    uint64_t uuid, uint32_t expected_chunks) {
  if (expected_chunks == 0) {
    return absl::OkStatus();
  }

  bool trigger_h2d = false;
  std::optional<double> recv_span_ms;
  {
    absl::MutexLock lock(raw_progress_mu_);
    auto& prog = raw_progress_[uuid];
    prog.expected_chunks = expected_chunks;
    if (ABSL_PREDICT_FALSE(VLOG_IS_ON(1))) {
      if (prog.arm_time == absl::InfinitePast()) {
        prog.arm_time = absl::Now();
      }
    }
    VLOG(1) << "RegisterExpectedChunks: uuid=" << uuid
            << " expected_chunks=" << expected_chunks
            << " completed_chunks=" << prog.completed_chunks;
    if (prog.completed_chunks >= expected_chunks) {
      if (ABSL_PREDICT_FALSE(VLOG_IS_ON(1))) {
        auto now = absl::Now();
        double elapsed_since_arm_ms =
            (prog.arm_time != absl::InfinitePast())
                ? absl::ToDoubleMilliseconds(now - prog.arm_time)
                : -1.0;
        double elapsed_since_first_chunk_ms =
            (prog.first_chunk_time != absl::InfinitePast())
                ? absl::ToDoubleMilliseconds(now - prog.first_chunk_time)
                : -1.0;
        VLOG(1) << "RAIDEN_DIAG recv complete uuid=" << uuid
                << " received_count=" << prog.completed_chunks
                << " expected_count=" << expected_chunks
                << " elapsed_since_arm_ms=" << elapsed_since_arm_ms
                << " elapsed_since_first_chunk_ms="
                << elapsed_since_first_chunk_ms
                << " bytes=" << prog.total_bytes;
      }
      recv_span_ms = ComputeReceiveSpanMs(prog);
      raw_progress_.erase(uuid);
      trigger_h2d = true;
      VLOG(1) << "RegisterExpectedChunks triggering H2D for uuid=" << uuid;
    }
  }

  if (trigger_h2d) {
    if (recv_span_ms.has_value()) {
      raw_delegate_->OnTransferReceiveSpanRecorded(uuid, *recv_span_ms);
    }
    ABSL_RETURN_IF_ERROR(raw_delegate_->OnDataReceived(uuid));
  }

  return absl::OkStatus();
}

absl::Status RawBufferTransport::RegisterExpectedLayerChunks(
    uint64_t uuid,
    const absl::flat_hash_map<size_t, uint32_t>& expected_layer_chunks) {
  if (expected_layer_chunks.empty()) {
    return absl::OkStatus();
  }

  std::vector<size_t> layers_to_trigger;
  {
    absl::MutexLock lock(raw_progress_mu_);
    auto& prog = raw_progress_[uuid];
    prog.expected_chunks_per_layer = expected_layer_chunks;
    for (const auto& [layer_idx, expected_count] : expected_layer_chunks) {
      if (expected_count == 0) continue;
      auto it = prog.completed_chunks_per_layer.find(layer_idx);
      if (it != prog.completed_chunks_per_layer.end() &&
          it->second >= expected_count &&
          !prog.triggered_layers.contains(layer_idx)) {
        prog.triggered_layers.insert(layer_idx);
        layers_to_trigger.push_back(layer_idx);
      }
    }
  }

  for (size_t layer_idx : layers_to_trigger) {
    ABSL_RETURN_IF_ERROR(raw_delegate_->OnLayerDataReceived(layer_idx, uuid));
  }

  return absl::OkStatus();
}

absl::Status RawBufferTransport::ProcessSocketBufferPush(
    absl::string_view peer, const BufferRequest& request) {
  if (peer.empty()) {
    absl::Status status =
        absl::InvalidArgumentError("Destination peer address cannot be empty");
    RecordWeightSyncFailure(store_, status, metric_labels::kDirectionPush);
    return status;
  }

  const uint64_t uuid = request.uuid;

  if (request.opcode != kOpBufferPush) {
    absl::Status status = absl::InvalidArgumentError(
        absl::StrCat("Unsupported buffer push opcode: ", request.opcode));
    RecordWeightSyncFailure(store_, status, metric_labels::kDirectionPush);
    return status;
  }

  if (request.stride_count > 1) {
    return absl::InvalidArgumentError(
        "Strided push (count > 1) is not supported in single PushBuffer; use "
        "PushBuffers instead.");
  }

  // ChunkHeader wire protocol uses 32-bit fields for remote_id and
  // count_or_size; validate against uint32 max to prevent silent truncation on
  // the wire.
  if (request.remote_id > std::numeric_limits<uint32_t>::max()) {
    absl::Status status =
        absl::InvalidArgumentError("Destination offset exceeds uint32 max");
    RecordWeightSyncFailure(store_, status, metric_labels::kDirectionPush);
    return status;
  }
  if (request.len > std::numeric_limits<uint32_t>::max()) {
    absl::Status status =
        absl::InvalidArgumentError("Push size exceeds uint32 max");
    RecordWeightSyncFailure(store_, status, metric_labels::kDirectionPush);
    return status;
  }

  const std::string source_ip = SourceIpForPeer(peer);
  auto conn_or = BorrowConnection(peer, source_ip);
  if (!conn_or.ok()) {
    RecordWeightSyncFailure(store_, conn_or.status(),
                            metric_labels::kDirectionPush);
    return conn_or.status();
  }
  const int fd = *conn_or;
  bool ok_to_pool = false;
  auto fd_cleaner = absl::MakeCleanup(
      [&] { ReturnConnection(ok_to_pool, fd, peer, source_ip); });

  ChunkHeader header = {};
  header.version = 1;
  header.op = kOpBufferPush;
  header.buffer_id = static_cast<uint16_t>(request.layer_idx);
  header.remote_id = static_cast<uint32_t>(request.remote_id);
  header.local_id = request.local_id;
  header.count_or_size = static_cast<uint32_t>(request.len);
  header.uuid = uuid;

  VLOG(1) << "Pushing chunk to peer=" << peer << " uuid=" << uuid
          << " dst_shard=" << request.local_id
          << " dst_offset=" << request.remote_id << " size=" << request.len;

  const auto s_header = SerializeChunkHeader(header);
  const std::array<struct iovec, 2> iovs = {
      iovec(const_cast<char*>(s_header.data()), s_header.size()),
      iovec(request.laddr, request.len),
  };

  const auto start_ts = std::chrono::steady_clock::now();
  auto send_body = [&]() -> absl::Status {
    FaultInjectDelay(hooks::kRawBufferTransportSendJitter);
    ABSL_RETURN_IF_ERROR(WriteVExact(fd, iovs));

    uint8_t ack = 0;
    ABSL_RETURN_IF_ERROR(ReadExact(fd, &ack, 1));
    if (ack != 1) {
      return absl::InternalError("PushBuffer verification failed");
    }
    return absl::OkStatus();
  };

  absl::Status status = send_body();
  if (!status.ok()) {
    RecordWeightSyncFailure(store_, status, metric_labels::kDirectionPush);
    return status;
  }
  const auto end_ts = std::chrono::steady_clock::now();

  if (request.len > 0 && store_ != nullptr) {
    store_->IncrementCounter(metric_names::kWeightSyncSentBytesTotal, {},
                             request.len);
    RecordWeightSyncP2pTransferTime(
        store_, start_ts, end_ts, bound_ip_,
        ExtractFirstEndpointIp({std::string(peer)}));
  }

  TestOnlyRateLimiter* const limiter =
      test_only_egress_rate_limiter_raw_.load(std::memory_order_relaxed);
  if (ABSL_PREDICT_FALSE(limiter != nullptr)) {
    limiter->Consume(request.len);
  }

  ok_to_pool = true;
  return absl::OkStatus();
}

absl::StatusOr<BufferRequest> BuildBufferRequest(
    size_t buffer_id, size_t shard_idx, size_t offset_bytes,
    const uint8_t* data_ptr, size_t size_bytes, uint64_t uuid, uint8_t opcode,
    size_t dst_stride_bytes, size_t stride_count, size_t src_stride_bytes) {
  return BufferRequest{
      .opcode = opcode,
      .laddr = const_cast<uint8_t*>(data_ptr),
      .len = size_bytes,
      .layer_idx = static_cast<int>(buffer_id),
      .remote_id = offset_bytes,
      .local_id = static_cast<uint32_t>(shard_idx),
      .uuid = uuid,
      .dst_stride_bytes = dst_stride_bytes,
      .stride_count = stride_count > 0 ? stride_count : 1,
      .src_stride_bytes = src_stride_bytes,
  };
}

absl::StatusOr<std::vector<BufferRequest>> BuildBufferRequests(
    absl::Span<const BufferPushTask> tasks, uint64_t uuid, uint8_t opcode) {
  std::vector<BufferRequest> requests;
  requests.reserve(tasks.size());
  for (const auto& task : tasks) {
    ABSL_ASSIGN_OR_RETURN(
        auto req,
        BuildBufferRequest(task.buffer_id, task.dst_shard_idx,
                           task.dst_offset_bytes, task.data_ptr,
                           task.size_bytes, uuid, opcode, task.dst_stride_bytes,
                           task.count, task.src_stride_bytes));
    requests.push_back(std::move(req));
  }
  return requests;
}

absl::Status RawBufferTransport::PushBuffers(
    const std::vector<BufferPushTask>& tasks, int parallelism, uint64_t uuid,
    const TransferSession* absl_nullable send_session) {
  std::vector<BufferPushTask> grouped_tasks = tasks;
  absl::flat_hash_map<std::string, size_t> peer_first_seen;
  for (const auto& task : tasks) {
    peer_first_seen.try_emplace(task.peer, peer_first_seen.size());
  }
  if (peer_first_seen.size() > 1) {
    const auto& const_peer_first_seen = peer_first_seen;
    std::stable_sort(grouped_tasks.begin(), grouped_tasks.end(),
                     [&const_peer_first_seen](const BufferPushTask& a,
                                              const BufferPushTask& b) {
                       if (a.peer == b.peer) return false;
                       return const_peer_first_seen.at(a.peer) <
                              const_peer_first_seen.at(b.peer);
                     });
  }

  struct BatchInfo {
    std::string peer;
    size_t start_idx;
    size_t count;
  };

  std::vector<BatchInfo> batches;
  for (size_t i = 0; i < grouped_tasks.size();) {
    const std::string peer = grouped_tasks[i].peer;
    size_t peer_start = i;
    size_t peer_task_count = 0;
    while (i < grouped_tasks.size() && grouped_tasks[i].peer == peer) {
      peer_task_count++;
      i++;
    }

    const size_t p = std::max(1, parallelism);
    const size_t target_batch_size = (peer_task_count + p - 1) / p;
    const size_t base_batch_size =
        std::clamp(target_batch_size, size_t{1}, static_cast<size_t>(IOV_MAX));

    size_t tasks_processed = 0;
    while (tasks_processed < peer_task_count) {
      const size_t chunk_size =
          std::min(base_batch_size, peer_task_count - tasks_processed);
      const size_t chunk_start = peer_start + tasks_processed;

      if (coalesce_window_bytes_ > 0) {
        // Coalescing enabled: split this chunk into sub-batches that fit in
        // `coalesce_window_bytes_`.
        size_t sub_tasks_added = 0;
        while (sub_tasks_added < chunk_size) {
          size_t sub_batch_bytes = 0;
          size_t sub_batch_count = 0;
          for (size_t j = sub_tasks_added; j < chunk_size; ++j) {
            const auto& t = grouped_tasks[chunk_start + j];
            const size_t task_size = (t.count > 0 ? t.count : 1) * t.size_bytes;
            if (sub_batch_count > 0 &&
                sub_batch_bytes + task_size > coalesce_window_bytes_) {
              break;
            }
            sub_batch_bytes += task_size;
            sub_batch_count++;
          }
          batches.push_back(
              {peer, chunk_start + sub_tasks_added, sub_batch_count});
          sub_tasks_added += sub_batch_count;
        }
      } else {
        // Coalescing disabled: keep the chunk as one batch fits in IOV_MAX.
        batches.push_back({peer, chunk_start, chunk_size});
      }
      tasks_processed += chunk_size;
    }
  }

  if (batches.empty()) {
    return absl::OkStatus();
  }

  const bool diag_vlog = VLOG_IS_ON(1);
  struct BatchTiming {
    absl::Time start_time = absl::InfiniteFuture();
    absl::Time end_time = absl::InfinitePast();
  };
  std::vector<BatchTiming> batch_timings;
  std::vector<uint8_t> batch_executed;
  if (ABSL_PREDICT_FALSE(diag_vlog)) {
    batch_timings.resize(batches.size());
    batch_executed.assign(batches.size(), 0);
  }

  auto push_batch = [&](size_t batch_idx) -> absl::Status {
    const auto& batch = batches[batch_idx];
    if (ABSL_PREDICT_FALSE(diag_vlog)) {
      batch_timings[batch_idx].start_time = absl::Now();
    }
    ABSL_ASSIGN_OR_RETURN(
        std::vector<BufferRequest> requests,
        BuildBufferRequests(absl::MakeConstSpan(grouped_tasks)
                                .subspan(batch.start_idx, batch.count),
                            uuid, kOpBufferPushBatched));
    absl::Status s =
        ProcessSocketBufferBatchPush(batch.peer, requests, send_session);
    if (ABSL_PREDICT_FALSE(diag_vlog)) {
      batch_timings[batch_idx].end_time = absl::Now();
    }
    return s;
  };

  std::vector<absl::Status> statuses(batches.size(), absl::OkStatus());
  if (parallelism <= 1 || batches.size() == 1) {
    for (size_t i = 0; i < batches.size(); ++i) {
      if (ABSL_PREDICT_FALSE(diag_vlog)) {
        batch_executed[i] = 1;
      }
      statuses[i] = push_batch(i);
      if (!statuses[i].ok()) {
        break;
      }
    }
  } else {
    tpu_raiden::NumaThreadPool* pool = nullptr;
    {
      absl::MutexLock lock(push_pool_mu_);
      if (!push_pool_) {
        push_pool_ =
            std::make_unique<tpu_raiden::NumaThreadPool>(kMaxPushThreads);
      }
      pool = push_pool_.get();
    }

    absl::BlockingCounter counter(batches.size());
    for (size_t i = 0; i < batches.size(); ++i) {
      pool->Schedule([&push_batch, i, &counter, &status = statuses[i],
                      &batch_executed, diag_vlog]() {
        if (ABSL_PREDICT_FALSE(diag_vlog)) {
          batch_executed[i] = 1;
        }
        status = push_batch(i);
        counter.DecrementCount();
      });
    }
    counter.Wait();
  }

  if (ABSL_PREDICT_FALSE(diag_vlog)) {
    struct PeerSummary {
      size_t bytes = 0;
      size_t batches = 0;
      absl::Time first_send = absl::InfiniteFuture();
      absl::Time last_ack = absl::InfinitePast();
    };
    absl::flat_hash_map<std::string, PeerSummary> peer_summaries;
    for (size_t i = 0; i < batches.size(); ++i) {
      if (!batch_executed[i] || !statuses[i].ok()) {
        continue;
      }
      const auto& batch = batches[i];
      auto& summary = peer_summaries[batch.peer];
      summary.batches++;
      if (batch_timings[i].start_time < summary.first_send) {
        summary.first_send = batch_timings[i].start_time;
      }
      if (batch_timings[i].end_time > summary.last_ack) {
        summary.last_ack = batch_timings[i].end_time;
      }
      for (size_t j = 0; j < batch.count; ++j) {
        const auto& t = grouped_tasks[batch.start_idx + j];
        summary.bytes += (t.count > 0 ? t.count : 1) * t.size_bytes;
      }
    }

    for (const auto& [peer, summary] : peer_summaries) {
      double elapsed_ms = (summary.last_ack > summary.first_send)
                              ? absl::ToDoubleMilliseconds(summary.last_ack -
                                                           summary.first_send)
                              : 0.0;
      double gbps =
          (elapsed_ms > 0.0) ? (summary.bytes * 8.0 / (elapsed_ms * 1e6)) : 0.0;
      size_t threads_used =
          (parallelism <= 1 || batches.size() == 1)
              ? 1
              : std::min(summary.batches, static_cast<size_t>(parallelism));
      VLOG(1) << "RAIDEN_DIAG peer_xfer uuid=" << uuid << " peer=" << peer
              << " bytes=" << summary.bytes << " batches=" << summary.batches
              << " threads=" << threads_used << " elapsed_ms=" << elapsed_ms
              << " gbps=" << gbps;
    }
  }

  for (const auto& s : statuses) {
    ABSL_RETURN_IF_ERROR(s);
  }
  return absl::OkStatus();
}

absl::Status RawBufferTransport::ProcessSocketBufferBatchPush(
    absl::string_view peer, absl::Span<const BufferRequest> requests,
    const TransferSession* absl_nullable send_session) {
  if (peer.empty()) {
    absl::Status status =
        absl::InvalidArgumentError("Destination peer address cannot be empty");
    RecordWeightSyncFailure(store_, status, metric_labels::kDirectionPush);
    return status;
  }
  if (requests.empty()) {
    return absl::OkStatus();
  }

  // Names the batch in the errors of its send session's bounds.
  std::string push_name;
  if (send_session != nullptr) {
    push_name =
        absl::StrCat("op-7 push of uuid=", requests.front().uuid, " to ", peer);
    // Sends nothing, not even a connect, once the session is not live.
    if (absl::Status status = SessionStopStatus(*send_session, push_name);
        !status.ok()) {
      RecordWeightSyncFailure(store_, status, metric_labels::kDirectionPush);
      return status;
    }
  }

  const std::string source_ip = SourceIpForPeer(peer);
  auto conn_or = BorrowConnection(peer, source_ip);
  if (!conn_or.ok()) {
    absl::Status status = conn_or.status();
    // A session that stopped while the connect ran decides the error; the
    // connect's own error stays in the message.
    if (send_session != nullptr) {
      if (const absl::Status stop = SessionStopStatus(*send_session, push_name);
          !stop.ok()) {
        status = absl::Status(
            stop.code(), absl::StrCat(stop.message(), " (connecting failed: ",
                                      status.ToString(), ")"));
      }
    }
    RecordWeightSyncFailure(store_, status, metric_labels::kDirectionPush);
    return status;
  }
  const int fd = *conn_or;
  bool ok_to_pool = false;
  auto fd_cleaner = absl::MakeCleanup(
      [&] { ReturnConnection(ok_to_pool, fd, peer, source_ip); });

  const size_t batch_size = requests.size();
  const uint64_t uuid = requests.front().uuid;

  bool is_v2 = false;
  for (const auto& req : requests) {
    const uint32_t count = req.stride_count > 0 ? req.stride_count : 1;
    if (count > 1) {
      is_v2 = true;
      break;
    }
  }
  const uint16_t version = is_v2 ? 2 : 1;

  ChunkHeader header = {};
  header.version = version;
  header.op = kOpBufferPushBatched;
  header.buffer_id = 0;
  header.metadata_size = GetChunkMetadataSize(version);
  header.remote_id = 0;
  header.local_id = 0;
  header.count_or_size = static_cast<uint32_t>(batch_size);
  header.uuid = uuid;

  std::vector<char> s_metadata_buf(batch_size * header.metadata_size);
  size_t total_bytes = 0;
  size_t total_sender_iovs = 0;
  for (size_t i = 0; i < batch_size; ++i) {
    const auto& req = requests[i];
    const uint32_t count = req.stride_count > 0 ? req.stride_count : 1;
    const size_t src_stride =
        req.src_stride_bytes > 0 ? req.src_stride_bytes : req.len;
    if (count > 1 && src_stride < req.len) {
      return absl::InvalidArgumentError(
          absl::StrCat("Source stride (", src_stride,
                       ") cannot be smaller than slice size (", req.len,
                       ") in strided push"));
    }
    total_sender_iovs += (count == 1 || src_stride == req.len) ? 1 : count;
    ChunkMetadata meta = {
        .layer_idx = static_cast<uint32_t>(req.layer_idx),
        .dst_shard_idx = req.local_id,
        .dst_offset_bytes = req.remote_id,
        .size_bytes = req.len,
        .dst_stride_bytes = req.dst_stride_bytes,
        .count = count,
    };
    const auto s_meta = SerializeChunkMetadata(meta, version);
    DCHECK_EQ(s_meta.size(), header.metadata_size);
    std::memcpy(s_metadata_buf.data() + i * header.metadata_size, s_meta.data(),
                s_meta.size());
    total_bytes += count * req.len;
  }
  const auto s_header = SerializeChunkHeader(header);
  const std::array<struct iovec, 2> iovs = {
      iovec(const_cast<char*>(s_header.data()), s_header.size()),
      iovec(s_metadata_buf.data(), s_metadata_buf.size()),
  };
  const auto start_ts = std::chrono::steady_clock::now();
  // Sends one part of the batch: without a send session, blocking for as long
  // as it takes; with one, checking the session before the part and whenever
  // it waits for room in the socket (SendVForSession()).
  const auto send_part = [&](absl::Span<const struct iovec> part) {
    return send_session == nullptr
               ? WriteVExact(fd, part)
               : SendVForSession(fd, part, *send_session, push_name);
  };
  auto send_body = [&]() -> absl::Status {
    ABSL_RETURN_IF_ERROR(send_part(iovs));

    FaultInjectDelay(hooks::kRawBufferTransportSendJitter);

    if (coalesce_window_bytes_ > 0) {
      // Coalesced path: pack and write
      std::vector<uint8_t> pack_buf(total_bytes);
      size_t pack_offset = 0;
      for (size_t i = 0; i < batch_size; ++i) {
        const auto& req = requests[i];
        const uint32_t count = req.stride_count > 0 ? req.stride_count : 1;
        const size_t src_stride =
            req.src_stride_bytes > 0 ? req.src_stride_bytes : req.len;
        const size_t task_bytes = count * req.len;
        if (task_bytes > 0) {
          if (req.laddr == nullptr) {
            return absl::InvalidArgumentError(
                "Null data pointer in batch push request");
          }
          if (count == 1 || src_stride == req.len) {
            std::memcpy(pack_buf.data() + pack_offset, req.laddr, task_bytes);
            pack_offset += task_bytes;
          } else {
            for (uint32_t c = 0; c < count; ++c) {
              std::memcpy(pack_buf.data() + pack_offset,
                          req.laddr + c * src_stride, req.len);
              pack_offset += req.len;
            }
          }
        }
      }
      ABSL_RETURN_IF_ERROR(send_part({{pack_buf.data(), total_bytes}}));
    } else {
      // Uncoalesced path: gather write (writev) directly from requests.
      std::vector<struct iovec> iovs;
      iovs.reserve(total_sender_iovs);
      for (size_t i = 0; i < batch_size; ++i) {
        const auto& req = requests[i];
        const uint32_t count = req.stride_count > 0 ? req.stride_count : 1;
        const size_t src_stride =
            req.src_stride_bytes > 0 ? req.src_stride_bytes : req.len;
        const size_t task_bytes = count * req.len;
        if (task_bytes > 0) {
          if (req.laddr == nullptr) {
            return absl::InvalidArgumentError(
                "Null data pointer in batch push request");
          }
          if (count == 1 || src_stride == req.len) {
            AppendOrMergeIov(iovs, req.laddr, task_bytes);
          } else {
            for (uint32_t c = 0; c < count; ++c) {
              AppendOrMergeIov(iovs, req.laddr + c * src_stride, req.len);
            }
          }
        }
      }
      if (!iovs.empty()) {
        absl::Span<const struct iovec> remaining_iovs = iovs;
        while (!remaining_iovs.empty()) {
          size_t chunk =
              std::min(remaining_iovs.size(), static_cast<size_t>(IOV_MAX));
          ABSL_RETURN_IF_ERROR(send_part(remaining_iovs.subspan(0, chunk)));
          remaining_iovs = remaining_iovs.subspan(chunk);
        }
      }
    }

    uint8_t ack = 0;
    ABSL_RETURN_IF_ERROR(
        send_session == nullptr
            ? ReadExact(fd, &ack, 1)
            : RecvVForSession(fd, {{&ack, 1}}, *send_session, push_name));
    if (ack != 1) {
      return absl::InternalError(
          "ProcessSocketBufferBatchPush verification failed");
    }
    return absl::OkStatus();
  };

  absl::Status status = send_body();
  if (!status.ok()) {
    RecordWeightSyncFailure(store_, status, metric_labels::kDirectionPush);
    return status;
  }
  const auto end_ts = std::chrono::steady_clock::now();

  if (total_bytes > 0 && store_ != nullptr) {
    store_->IncrementCounter(metric_names::kWeightSyncSentBytesTotal, {},
                             total_bytes);
    RecordWeightSyncP2pTransferTime(
        store_, start_ts, end_ts, bound_ip_,
        ExtractFirstEndpointIp({std::string(peer)}));
  }

  TestOnlyRateLimiter* const limiter =
      test_only_egress_rate_limiter_raw_.load(std::memory_order_relaxed);
  if (ABSL_PREDICT_FALSE(limiter != nullptr)) {
    limiter->Consume(total_bytes);
  }

  ok_to_pool = true;
  return absl::OkStatus();
}

void RawBufferTransport::SetTestOnlyRateLimiters(
    std::shared_ptr<TestOnlyRateLimiter> egress,
    std::shared_ptr<TestOnlyRateLimiter> ingress) {
  test_only_egress_rate_limiter_ = std::move(egress);
  test_only_ingress_rate_limiter_ = std::move(ingress);
  test_only_egress_rate_limiter_raw_.store(test_only_egress_rate_limiter_.get(),
                                           std::memory_order_relaxed);
  test_only_ingress_rate_limiter_raw_.store(
      test_only_ingress_rate_limiter_.get(), std::memory_order_relaxed);
}

absl::Status RawBufferTransport::SetAcceptedReadStallTimeout(
    absl::Duration timeout) {
  if (timeout < absl::ZeroDuration() || timeout == absl::InfiniteDuration()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "accepted-connection read-stall timeout must be finite and "
        "non-negative (zero sets none); got ",
        absl::FormatDuration(timeout)));
  }
  // A positive timeout below the SO_RCVTIMEO granularity would truncate to
  // zero, which the kernel takes as no timeout at all.
  const absl::Duration rounded_timeout =
      absl::Ceil(timeout, absl::Microseconds(1));
  accepted_read_stall_timeout_us_.store(
      absl::ToInt64Microseconds(rounded_timeout));
  LOG(INFO) << "Port " << local_port_
            << ": connections accepted from now on get a read-stall timeout of "
            << absl::FormatDuration(rounded_timeout);
  return absl::OkStatus();
}

void RawBufferTransport::ForgetPushProgress(uint64_t uuid) {
  absl::MutexLock lock(raw_progress_mu_);
  raw_progress_.erase(uuid);
}

}  // namespace tpu_raiden::transport::lib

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

#ifndef THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_WEIGHT_SYNCHRONIZER_BASE_H_
#define THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_WEIGHT_SYNCHRONIZER_BASE_H_

#include <atomic>
#include <chrono>  // NOLINT(build/c++11)
#include <cstddef>
#include <cstdint>
#include <deque>
#include <future>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/functional/any_invocable.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "grpcpp/channel.h"
#include "peregrine/src/api/v1/rate_limiter.h"
#include "xla/future.h"
#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/c/pjrt_c_api_raw_buffer_extension.h"
#include "xla/shape.h"
#include "xla/tsl/concurrency/future.h"
#include "tpu_sync/common/cancel_scope.h"
#include "tpu_sync/common/control_pipe/grpc_control_pipe.h"
#include "tpu_sync/core/numa_thread_pool.h"
#include "tpu_sync/core/raiden_manager_base.h"
#include "tpu_sync/core/raiden_transfer_endpoint.h"
#include "tpu_sync/core/raw_transfer_core.h"
#include "tpu_sync/core/tpu_utils.h"
#include "tpu_sync/rpc/raiden_service.pb.h"
#include "tpu_sync/transport/block_transport_delegate.h"
#include "tpu_sync/transport/transfer_session.h"
#include "tpu_sync/weight_sync/delta/segment_format.h"
#include "tpu_sync/weight_sync/delta/segment_reader.h"
#include "tpu_sync/weight_sync/delta/tiling/tiled_index_mapper.h"
#include "tpu_sync/weight_sync/weight_version.h"

namespace tpu_sync {
namespace rpc {
class StartTransferRequest;
}  // namespace rpc
}  // namespace tpu_sync

namespace tpu_raiden {
class HostMemoryAllocator;

namespace weight_sync {

struct WeightSyncMetrics {
  // `last_*` fields describe the most recently completed operation and are
  // overwritten by the next one; `total_*` fields accumulate over all
  // operations since the last ResetMetrics().

  // Duration of the most recent completed D2H: from issuing the copy of the
  // first layer until every layer of every shard is in host staging (including
  // host detiling). Recorded by D2h() and by PushWeightsResharded() when it
  // performs the D2H.
  double last_d2h_time_ms = 0.0;
  // Duration of the most recent completed H2D: from H2d() (or the auto-H2D of
  // a received transfer) until every copied layer is on device (including host
  // tiling).
  double last_h2d_time_ms = 0.0;
  double last_h2h_time_ms = 0.0;
  double last_staging_time_ms = 0.0;
  double last_tiling_time_ms = 0.0;
  double last_detiling_time_ms = 0.0;
  double last_total_push_resharded_time_ms = 0.0;

  // D2H/H2D bytes are the on-device bytes copied, not the (larger) capacity of
  // the host staging buffers.
  size_t last_d2h_bytes = 0;
  size_t last_h2d_bytes = 0;
  size_t last_h2h_bytes = 0;
  size_t last_tiled_bytes = 0;
  size_t last_detiled_bytes = 0;

  double total_d2h_time_ms = 0.0;
  double total_h2d_time_ms = 0.0;
  double total_h2h_time_ms = 0.0;
  double total_staging_time_ms = 0.0;
  double total_tiling_time_ms = 0.0;
  double total_detiling_time_ms = 0.0;
  double total_push_resharded_time_ms = 0.0;

  size_t total_d2h_bytes = 0;
  size_t total_h2d_bytes = 0;
  size_t total_h2h_bytes = 0;
  size_t total_tiled_bytes = 0;
  size_t total_detiled_bytes = 0;

  uint64_t d2h_call_count = 0;
  uint64_t push_resharded_call_count = 0;

  // Number of elements applied by the most recent completed DELTA round
  // (0 for FULL rounds or when delta sync is off).
  uint64_t last_delta_applied_elements = 0;
  // Time spent validating delta segments, applying patches to host staging, and
  // executing patched-layer H2D copies in the most recent completed DELTA round
  // (0.0 for FULL rounds):
  // - With auto_h2d=true: cumulative per-layer max-shard work time (sum across
  //   patched layers, not wall-clock span), since layers run concurrently and
  //   overlap with network receive.
  // - With auto_h2d=false: wall-clock span of the round's validation and apply
  //   phases, with `last_delta_h2d_ms == 0.0` (H2D runs via explicit H2d()).
  double last_delta_validate_ms = 0.0;
  double last_delta_apply_ms = 0.0;
  double last_delta_h2d_ms = 0.0;

  // Receiver-side H2H network receive wall span (ms) of the most recent
  // completed legacy transfer: first incoming slice/chunk read start to last
  // incoming slice/chunk read end, prior to OnDataReceived draining
  // (single-host monotonic clock; symmetric for FULL and DELTA rounds; 0.0
  // when no transport span is recorded; not populated by session-based
  // versioned receives).
  double last_h2h_recv_span_ms = 0.0;
  // Receiver-side H2D latency metrics (ms) of the most recent completed round,
  // symmetric for FULL and DELTA rounds across all device-copied layers
  // (dense + patched) under auto_h2d=true, explicit/hooked H2d(), and
  // versioned H2d(version). Each layer's interval runs from its first shard's
  // H2dShard() entry to its final shard's async copy completion, including
  // host tiling and per-shard scratchpad wait when tiled at H2D time (so for
  // sequentially scheduled layers sharing a scratchpad, `last_h2d_work_ms`
  // includes waiting for the prior layer's copy to release the scratchpad):
  // - last_h2d_active_ms: merged union of active live H2D windows (count
  //   0->1 starts window, 1->0 accumulates duration; excludes inter-stage
  //   network wait gaps and does not double-count concurrent layers).
  // - last_h2d_span_ms: earliest H2D start to latest H2D completion wall
  //   envelope.
  // - last_h2d_work_ms: cumulative per-layer H2D duration sum across all
  //   device-copied layers.
  double last_h2d_active_ms = 0.0;
  double last_h2d_span_ms = 0.0;
  double last_h2d_work_ms = 0.0;
};

// Delta sync settings of one delta-encoded weight layer; see DeltaSyncOptions.
struct DeltaLayerOptions {
  // Index of the weight layer whose changes arrive as patches.
  size_t weight_layer_idx = 0;
  // Number of entries each patch segment can hold. Must be positive and equal
  // to the sender's.
  uint32_t patch_capacity = 0;
  // Shape of the whole (unsharded) tensor.
  std::vector<int64_t> global_dimensions;
  // Number of shards the sender splits each dimension of the tensor into. The
  // sender produces one patch segment per shard, so every dimension must be
  // divisible by its shard count.
  std::vector<int64_t> sender_shards_per_dimension;
  // For each local shard, in shard order, the slice of the tensor it holds.
  // Each must be a union of whole sender shards.
  std::vector<delta::tiling::ElementBox> shard_boxes;
};

// Turns on delta weight sync for a receiving synchronizer. A sender may then
// send, instead of a delta-encoded weight layer, a patch layer that holds the
// elements that changed since the generation the receiver's host staging
// buffer holds; the receiver applies it to that buffer and copies the layer to
// device.
//
// One patch layer is appended after all weight layers for each entry of
// `layers`, in order, so weight layer indices do not change. Patch layers have
// host staging only and no device buffer. An empty `layers` turns delta sync
// off.
struct DeltaSyncOptions {
  // In strictly ascending order of weight_layer_idx.
  std::vector<DeltaLayerOptions> layers;
};

// Describes one patch layer of a synchronizer created with DeltaSyncOptions.
struct DeltaPatchLayerInfo {
  size_t patch_layer_idx = 0;
  size_t weight_layer_idx = 0;
  uint32_t patch_capacity = 0;
  // Size of one patch segment in 32-bit words.
  uint64_t segment_words = 0;
  // Number of segments in the patch-layer staging buffer of each local shard.
  std::vector<size_t> segments_per_shard;
};

class WeightSynchronizerListener;

// Settings for one versioned weight receive. Repeated prepares for the same
// transfer ID must agree on these fields.
struct VersionedReceiveSpec {
  WeightVersion version;
  tpu_sync::rpc::HostTilingMode host_tiling_mode =
      tpu_sync::rpc::HOST_TILING_MODE_DEFERRED;
  std::vector<bool> skip_tiling;
  std::vector<size_t> expected_layer_chunks;

  bool operator==(const VersionedReceiveSpec&) const = default;
};

struct VersionedReceiveOptions {
  WeightVersion version;
  // Max transfer duration (0 or infinite means no limit; negative fails).
  absl::Duration receive_timeout = absl::ZeroDuration();
  // Max wait for active read pins and earlier receive sessions to finish.
  absl::Duration drain_timeout = absl::Seconds(30);
};

enum class VersionedReceiveState { kCommitted, kInProgress };

struct VersionedReceiveAwaitResult {
  VersionedReceiveState state;
  WeightVersion version;
};

class WeightSynchronizerBase : public tpu_raiden::RaidenManagerBase {
 public:
  // Default accepted-connection read-stall timeout enabled by the constructors;
  // override with SetAcceptedReadStallTimeout().
  // TODO(raiden-eng): Confirm default with production telemetry.
  static constexpr absl::Duration kAcceptedReadStallTimeout = absl::Seconds(60);

  // Creates a synchronizer wrapping the raw PJRT buffers in `layer_buffers`
  // (outer index = layer, inner index = shard) and allocates (or, when
  // `external_host_ptrs` is set, adopts) one host staging buffer per shard.
  // Returns InvalidArgument if the layers disagree on shard count or
  // `external_host_ptrs` has fewer entries than shards, and ResourceExhausted
  // if a host staging buffer cannot be allocated.
  static absl::StatusOr<std::unique_ptr<WeightSynchronizerBase>> Create(
      const std::vector<std::vector<raiden::RaidenBufferHandle>>& layer_buffers,
      std::optional<int> local_port = std::nullopt,
      std::optional<std::vector<const uint8_t*>> external_host_ptrs =
          std::nullopt,
      bool unsafe_skip_buffer_lock = false, int parallelism = 1,
      std::optional<int> listener_port = std::nullopt,
      std::optional<std::string> bind_ip = std::nullopt,
      std::vector<std::string> layer_names = {}, bool auto_h2d = false);

  // As Create() for device buffers, with delta sync turned on as described by
  // `delta` (see DeltaSyncOptions). `layer_names`, when given, names the weight
  // layers only. Also returns InvalidArgument if `delta` is malformed: it names
  // a layer that does not exist or is not ascending, a capacity is 0, a
  // delta-encoded layer does not have 1-byte or 2-byte elements, or a shard box
  // does not match its device buffer's shape or is not a union of equal sender
  // shards.
  static absl::StatusOr<std::unique_ptr<WeightSynchronizerBase>>
  CreateWithDelta(
      const std::vector<std::vector<raiden::RaidenBufferHandle>>& layer_buffers,
      const DeltaSyncOptions& delta,
      std::optional<int> local_port = std::nullopt,
      bool unsafe_skip_buffer_lock = false, int parallelism = 1,
      std::optional<int> listener_port = std::nullopt,
      std::optional<std::string> bind_ip = std::nullopt,
      std::vector<std::string> layer_names = {}, bool auto_h2d = false);

  // Creates a CPU-only synchronizer (no device buffers) for remote workers and
  // mock E2E testing, with `slice_byte_size` bytes per layer. Returns
  // ResourceExhausted if a host staging buffer cannot be allocated.
  static absl::StatusOr<std::unique_ptr<WeightSynchronizerBase>> Create(
      size_t num_layers, size_t num_shards, size_t slice_byte_size,
      std::optional<int> local_port = std::nullopt,
      std::optional<int> host_blocks_to_allocate = std::nullopt,
      int parallelism = 1, std::optional<int> listener_port = std::nullopt,
      std::optional<std::string> bind_ip = std::nullopt,
      std::vector<std::string> layer_names = {}, bool auto_h2d = false);

  // As above, with heterogeneous per-layer `slice_byte_sizes` and custom
  // `layer_names`.
  static absl::StatusOr<std::unique_ptr<WeightSynchronizerBase>> Create(
      size_t num_layers, size_t num_shards,
      std::vector<size_t> slice_byte_sizes,
      std::optional<int> local_port = std::nullopt,
      std::optional<int> host_blocks_to_allocate = std::nullopt,
      int parallelism = 1, std::optional<int> listener_port = std::nullopt,
      std::optional<std::string> bind_ip = std::nullopt,
      std::vector<std::string> layer_names = {}, bool auto_h2d = false,
      std::vector<int> numa_nodes = {},
      std::vector<HostNicAddress> host_nics = GetLocalHostNicAddresses(),
      std::vector<transport::ShardInfo> shards = {});

  std::optional<int> listener_port() const;
  bool is_listener_active() const;
  virtual std::vector<RaidenTransferEndpoint> get_local_endpoints() const;

  // Positive ID identifying this live synchronizer instance (see
  // `target_incarnation_id` in weight_transfer_worker_service.proto). Derived
  // from the creation time in microseconds since the Unix epoch so a
  // restarted worker gets a distinct ID; compared only for equality, never
  // interpreted as a timestamp or ordered.
  int64_t incarnation_id() const { return incarnation_id_; }

  // Number of weight layers. Layers at or above this index are the patch
  // layers of delta sync; without delta sync it equals num_layers().
  size_t num_weight_layers() const { return num_weight_layers_; }

  // True if this synchronizer was created with delta sync turned on.
  bool delta_enabled() const { return !delta_layers_.empty(); }

  // Returns the patch layers, in layer order. Empty without delta sync.
  std::vector<DeltaPatchLayerInfo> delta_patch_layers() const;

  // Returns the generation (the uuid of the transfer) whose weights the host
  // staging buffers of weight layer `layer_idx` hold completely, or 0 if that
  // is not known: nothing was received yet, a receive is in progress or
  // failed, or a D2H overwrote the buffers. Only maintained with delta sync
  // turned on; otherwise always 0.
  uint64_t StagingGeneration(size_t layer_idx) const
      ABSL_LOCKS_EXCLUDED(staging_state_mu_);

  // Returns true if the host staging buffers of weight layer `layer_idx` hold
  // the layer in device layout (as tiled on arrival or relayed pre-tiled), and
  // false if they hold it in logical row-major order.
  bool StagingHoldsDeviceLayout(size_t layer_idx) const
      ABSL_LOCKS_EXCLUDED(staging_state_mu_);

  ~WeightSynchronizerBase() override;

  void SetGlobalShardIndices(std::vector<int64_t> indices) {
    global_shard_indices_ = std::move(indices);
  }
  int64_t global_shard_index(size_t local_shard_idx) const {
    if (local_shard_idx < global_shard_indices_.size()) {
      return global_shard_indices_[local_shard_idx];
    }
    return static_cast<int64_t>(local_shard_idx);
  }
  void SetLocalShardIndices(std::vector<int> indices) {
    local_shard_indices_ = std::move(indices);
  }
  int64_t local_shard_index(size_t local_shard_idx) const {
    if (local_shard_idx < local_shard_indices_.size()) {
      return local_shard_indices_[local_shard_idx];
    }
    return static_cast<int64_t>(local_shard_idx);
  }

  virtual absl::Status PushWeights(const std::vector<std::string>& peers);
  virtual absl::Status PushWeightsLocal(const std::vector<std::string>& peers);

  /**
   * Executes a distributed resharding push transfer based on precise
   * centralized Controller schedules.
   *
   * Automatically copies active local weight buffers from TPU device HBM to
   * Host staging memory (via D2H), iterates over all active local shards, and
   * pipelines non-contiguous byte chunks across persistent TCP connections to
   * target remote peer host buffers.
   *
   * @param request Demarshaled StartTransferRequest protobuf containing exact
   *                1D memory copy byte chunks, peer network coordinates, and
   *                offset schedules.
   * @return absl::OkStatus() upon complete, successfully ACK-handshaked
   * delivery to all remote peers.
   */
  virtual absl::Status PushWeightsResharded(
      const tpu_sync::rpc::StartTransferRequest& request);
  virtual absl::Status PushWeightsReshardedLocal(
      const tpu_sync::rpc::StartTransferRequest& request);

  // RawBufferTransportDelegate. Returns the gRPC channel to the listener
  // endpoint a push recorded for data-plane |peer| from
  // StartTransferRequest.peer_control_endpoints. Returns nullptr, which fails
  // the connection, when no endpoint is recorded for |peer| or the channel
  // cannot be created. Called from transport send threads when PSP-TCP is
  // required. Thread-safe.
  std::shared_ptr<grpc::Channel> GetPeregrineChannel(absl::string_view peer)
      override ABSL_LOCKS_EXCLUDED(peer_control_endpoints_mu_);

  // Local host staging buffer of (|layer_idx|, |local_shard_idx|) without
  // `local_shard_indices_` or `global_shard_indices_` remapping. Checks index
  // bounds (`OutOfRange`) and non-null `host_ptr` (`FailedPrecondition`), and
  // waits on any in-flight explicit `D2h()` on |layer_idx| before resolving to
  // the buffer span (an OK span has a non-null `data()` and may be empty). When
  // no explicit `D2h()` is pending for |layer_idx|, the returned future is
  // already ready.
  xla::Future<absl::Span<const uint8_t>> GetHostBufferWithLocalIndex(
      size_t layer_idx, size_t local_shard_idx) const
      ABSL_LOCKS_EXCLUDED(explicit_d2h_mu_);
  xla::Future<absl::Span<uint8_t>> GetHostBufferWithLocalIndex(
      size_t layer_idx, size_t local_shard_idx)
      ABSL_LOCKS_EXCLUDED(explicit_d2h_mu_);

  // Host staging buffer of (|layer_idx|, |shard_idx|), remapping |shard_idx|
  // via `local_shard_indices_`, then `global_shard_indices_`, falling back to
  // identity `[0, shards.size())` when `local_shard_indices_` is empty (and
  // modulo `shards.size()` only when both index lists are empty). Returns
  // OutOfRange when |layer_idx| has no host layer, that layer has no shards,
  // |shard_idx| is unmapped when shard index maps are configured, or the
  // resolved local slot is >= `shards.size()`, and FailedPrecondition
  // ("has no host buffer") when the resolved shard has no host buffer. An OK
  // span has a non-null `data()` and may be empty.
  using RaidenManagerBase::GetHostBuffer;
  absl::StatusOr<absl::Span<const uint8_t>> GetHostBuffer(
      size_t layer_idx, size_t shard_idx) const override;

  // Returns the tiling scratchpad of `shard_idx`, shared by all layers. The
  // pointer may be reallocated by a later H2D/D2H that needs more space.
  uint8_t* GetTiledPointer(size_t layer_idx, size_t shard_idx) {
    if (shard_idx < tiled_scratchpads_.size() &&
        tiled_scratchpads_[shard_idx]) {
      absl::MutexLock lock(tiled_scratchpads_[shard_idx]->mu);
      return tiled_scratchpads_[shard_idx]->ptr;
    }
    return nullptr;
  }
  const uint8_t* GetTiledPointer(size_t layer_idx, size_t shard_idx) const {
    if (shard_idx < tiled_scratchpads_.size() &&
        tiled_scratchpads_[shard_idx]) {
      absl::MutexLock lock(tiled_scratchpads_[shard_idx]->mu);
      return tiled_scratchpads_[shard_idx]->ptr;
    }
    return nullptr;
  }

  // Returns the list of layer names associated with the weight synchronizer.
  const std::vector<std::string>& layer_names() const { return layer_names_; }

  // Copies all weight layers from host staging buffers to device (host-only
  // delta patch layers are skipped). Must not be called from receive callbacks
  // or shard-pool tasks since it may block on tiling or patching scheduled
  // there.
  //
  // - Legacy mode (`version` unset): schedules the copy asynchronously using
  //   `uuid`'s tiling state, waiting on in-flight in-place tiling
  //   (`HOST_TILING_MODE_ON_ARRIVAL` / `HOST_TILING_MODE_PRE_TILED`) and any
  //   armed delta patch application (in any tiling mode; when `auto_h2d=true`,
  //   waits until the overlapped copy finishes), returning any validation,
  //   apply, or cancellation error.
  // - Versioned mode (`version` set, `uuid == 0`): pins the committed staged
  //   `version`, copies using its recorded tiling mode, waits until the copy
  //   finishes, and returns a ready future (does not commit or run H2D hooks).
  //
  // Fails with `InvalidArgument` if both `uuid` and `version` are set,
  // `NotFound` if `version` is not staged, or `FailedPrecondition` if weights
  // are unbound. Do not mix legacy and versioned writes on one synchronizer.
  absl::StatusOr<raiden::PjRtCopyFuture> H2d(
      uint64_t uuid = 0, std::optional<WeightVersion> version = std::nullopt)
      ABSL_LOCKS_EXCLUDED(receive_state_mu_);
  // Tiles the host staging buffers of `layer_idx` into device layout and
  // copies the tiled bytes back into the same host buffers. No-op for shards
  // without tiled layouts or when skip_tiling is set for `layer_idx` under
  // `uuid`.
  absl::Status TileLayer(size_t layer_idx, uint64_t uuid = 0);
  // Copies bound device buffers into host staging buffers asynchronously:
  // skip_d2h=true pushes and GetHostBufferWithLocalIndex() wait per layer;
  // H2d() waits for the whole in-flight D2h(). The future holds no
  // device buffers; once a shard's copy+detile completes it no longer holds
  // them (bound weights keep theirs until UnbindWeights()). Serializes behind
  // in-flight D2H; fails if unbound or H2H is sending.
  virtual absl::StatusOr<raiden::PjRtCopyFuture> D2h(uint64_t uuid = 0);
  absl::StatusOr<raiden::PjRtCopyFuture> D2hLayer(
      size_t layer_idx, uint64_t uuid = 0,
      std::shared_ptr<std::atomic<double>> max_detile_ms = nullptr);

  // Replaces bound device buffers in-place (matching initial layer/shard/size).
  // Drains in-flight D2H first, fails if H2H is sending (empty `layer_buffers`
  // aliases UnbindWeights() and stays allowed), and runs `on_rebind` atomically
  // under `device_buffer_resolver_mu_`.
  absl::Status BindWeights(
      const std::vector<std::vector<raiden::RaidenBufferHandle>>& layer_buffers,
      absl::AnyInvocable<void()> on_rebind = nullptr);

  // Releases all device buffer holds while keeping host staging buffers,
  // metadata, and listeners intact for a later BindWeights(). Subsequent
  // D2h()/H2d() or device-reading pushes return FailedPrecondition until
  // rebound. Guarded by buffer_holds_mu_; safe once D2H completes even while a
  // skip_d2h=true H2H push streams (keep weights bound across the first
  // transfer to an uncached topology so layout mismatches can re-stage).
  virtual void UnbindWeights() ABSL_LOCKS_EXCLUDED(buffer_holds_mu_);

  virtual void StoreSkipTiling(
      uint64_t uuid, const tpu_sync::rpc::StartTransferRequest& request);
  virtual void StoreSkipTilingLocal(
      uint64_t uuid, const tpu_sync::rpc::StartTransferRequest& request);

  virtual void SetSkipTiling(const std::vector<bool>& skip_tiling) {
    absl::MutexLock lock(skip_tiling_mu_);
    latest_skip_tiling_ = skip_tiling;
  }
  virtual void SetSkipTiling(bool skip_all) {
    absl::MutexLock lock(skip_tiling_mu_);
    latest_skip_tiling_.assign(num_layers_, skip_all);
  }

  virtual WeightSyncMetrics GetMetrics() const {
    absl::MutexLock lock(metrics_mu_);
    return metrics_;
  }

  virtual void ResetMetrics() {
    absl::MutexLock lock(metrics_mu_);
    metrics_ = WeightSyncMetrics{};
    if (active_h2h_pushes_ > 0) {
      h2h_active_window_start_ = absl::Now();
    }
  }

  void SetMetricsForTesting(const WeightSyncMetrics& m) {
    absl::MutexLock lock(metrics_mu_);
    metrics_ = m;
  }

  void SetTestOnlyRateLimiters(
      std::shared_ptr<peregrine::v1::TestOnlyRateLimiter> egress,
      std::shared_ptr<peregrine::v1::TestOnlyRateLimiter> ingress);

  void SetPipelineGroupSize(std::optional<size_t> group_size) {
    pipeline_group_size_override_ = group_size;
  }
  std::optional<size_t> pipeline_group_size_override() const {
    return pipeline_group_size_override_;
  }
  size_t GetPipelineGroupSize() const;

  // Marks layers `[first_patch_layer, num_layers())` as delta patch layers on a
  // sender-only synchronizer (such as JAX FFI) constructed via Create() rather
  // than CreateWithDelta(). Enables variable-length short-send clamping in
  // PushWeightsResharded() for those layers.
  void SetPatchLayers(size_t first_patch_layer) {
    first_sender_patch_layer_.store(first_patch_layer,
                                    std::memory_order_release);
  }

  // Block-push completion. Counts the shards reported for `uuid` and runs the
  // auto H2D (which copies every layer and shard) only once the count reaches
  // num_shards(); see block_push_shards_.
  absl::Status OnBlockShardsReceived(const std::vector<int>& block_ids,
                                     absl::Span<const int> shard_ids,
                                     uint64_t uuid = 0) override;

  absl::Status RegisterExpectedChunks(uint64_t uuid,
                                      uint32_t expected_chunks) override;
  virtual absl::Status RegisterExpectedChunksLocal(uint64_t uuid,
                                                   uint32_t expected_chunks);

  absl::Status RegisterExpectedLayerChunks(
      uint64_t uuid,
      const absl::flat_hash_map<size_t, uint32_t>& expected_layer_chunks)
      override;
  virtual absl::Status RegisterExpectedLayerChunksLocal(
      uint64_t uuid,
      const absl::flat_hash_map<size_t, uint32_t>& expected_layer_chunks);

  absl::Status OnLayerDataReceived(size_t layer_idx,
                                   uint64_t uuid = 0) override;
  void OnTransferReceiveSpanRecorded(uint64_t uuid,
                                     double recv_span_ms) override;
  absl::Status OnDataReceived(uint64_t uuid = 0) override;

  // Blocks until the transfer `uuid` (or, for 0, any transfer) has completed.
  // With delta sync turned on, returns the error of a transfer that failed,
  // for example because a patch was rejected; layers rejected during validation
  // keep their prior generation, while layers whose staging was overwritten or
  // mutated hold no known generation (0) and must be sent in full.
  virtual absl::Status WaitForTransferCompletion(uint64_t uuid = 0);
  virtual void DrainPendingH2d();

  // Hooks around the device copy of a fully received transfer ("hooked H2D").
  //
  // TODO(justinlu): Remove these temporary hooks once H2D is invoked directly
  // by the controller instead of automatically upon transfer receipt.
  //
  // With auto_h2d=false the synchronizer normally only records a transfer as
  // complete once it has landed in host staging; nothing is written to device
  // until an explicit H2d(). Registering either hook changes that: once a whole
  // transfer (OnDataReceived) or every shard of a block push
  // (OnBlockShardsReceived) has landed, the synchronizer finishes all host
  // tiling in place first, then calls the start hook, copies all layers to
  // device and waits for the copy, calls the end hook with the copy status, and
  // only then records the transfer as complete, so WaitForTransferCompletion()
  // returning means device weights are updated. Hooked H2Ds are serialized
  // across concurrently completing transfers.
  //
  // Because host tiling completes before the start hook runs, the hooks bracket
  // only the device H2D copy. Pre-hook failures (such as unbound weights, a
  // device buffer resolver error, or a host tiling error) return immediately
  // without invoking either hook.
  //
  // The start hook may block to quiesce device access (e.g. pause serving) and
  // must return only once overwriting device weights is safe; the end hook is
  // always called if the start hook was, including on failure. Hooks run under
  // `h2d_hook_mu_` (no re-entering hooks or H2d()), are ignored with
  // auto_h2d=true, and must be registered before any transfer starts.
  void RegisterH2dStartHook(absl::AnyInvocable<void()> hook)
      ABSL_LOCKS_EXCLUDED(h2d_hook_mu_);
  void RegisterH2dEndHook(absl::AnyInvocable<void(const absl::Status&)> hook)
      ABSL_LOCKS_EXCLUDED(h2d_hook_mu_);

  // Returns the device buffers that currently back the bound weights, in the
  // [layer][shard] form BindWeights() takes.
  using DeviceBufferResolver = absl::AnyInvocable<
      absl::StatusOr<std::vector<std::vector<raiden::RaidenBufferHandle>>>()>;

  // Installs `resolver`, which is called to rebind the weights to the buffers
  // that currently back them before every D2h(), every controller-driven push
  // that runs a D2H, every H2d() and, with auto_h2d, whenever a receiver is
  // armed for a new uuid. Frameworks whose tensors move to a new device buffer
  // while keeping their identity (TorchTPU replaces a tensor's buffer on
  // in-place ops) install one, so that transfers never copy a buffer the
  // framework no longer uses. A resolver error fails the transfer, as does a
  // buffer whose size differs from the bound one. Must be called before any
  // transfer starts.
  void SetDeviceBufferResolver(DeviceBufferResolver resolver)
      ABSL_LOCKS_EXCLUDED(device_buffer_resolver_mu_);

  void ForgetPushProgress(uint64_t uuid) override;

  // Prepares the shared host staging buffer to receive `request.uuid()`, or
  // joins an active receive for the same `uuid` with matching settings. For a
  // new transfer, if the ready receive's session is done with OK, it is
  // committed first; otherwise any earlier active receive is cancelled.
  // Unstages any prior version; when staging is free, registers and starts the
  // session atomically, otherwise registers an unstarted session (so early
  // pushes are refused) and waits until active read pins and earlier receive
  // sessions drain before calling Start(). A prepare (or waiting joiner) for a
  // receive that already committed gets FailedPrecondition.
  // HOST_TILING_MODE_ON_ARRIVAL and engines with auto_h2d, H2D hooks, or delta
  // weight sync enabled get Unimplemented (versioned receives stage host memory
  // only; call H2d(/*uuid=*/0, version) to copy to device). Returns once the
  // session is ready to accept pushes (does not wait for transfer data to
  // arrive).
  //
  // A synchronizer runs either V1 legacy transfers or versioned receives: do
  // not mix legacy host-staging writers (D2H, legacy pushes, TileLayer, direct
  // GetHostBuffer writes) with PrepareVersionedReceive().
  absl::Status PrepareVersionedReceive(
      const tpu_sync::rpc::StartTransferRequest& request,
      const VersionedReceiveOptions& options)
      ABSL_LOCKS_EXCLUDED(receive_state_mu_);

  // Fails the active receive for `uuid` with non-OK `status` and cleans up
  // unlocked. First settles the active receive if it is ready (commits it if
  // its session is done with OK, fails it if its session failed or is past its
  // deadline). Then fails `uuid` if it is still active; otherwise does nothing
  // more.
  void FailVersionedReceive(uint64_t uuid, absl::Status status)
      ABSL_LOCKS_EXCLUDED(receive_state_mu_);

  // Waits up to `timeout` for transfer `uuid` to commit all received data into
  // host staging (not copied to device until H2d(/*uuid=*/0, version); a newer
  // receive may overwrite it later). Each call also settles the ready receive;
  // nothing does this in the background.
  //
  // Returns:
  //   1. `{kCommitted, version}` once the receive commits.
  //   2. `{kInProgress, version}` if still running when `timeout` expires
  //      (`0` checks once).
  //   3. `Cancelled` if `cancel_scope` is cancelled (leaving the receive
  //      running).
  //   4. `NotFound` for an unknown or forgotten transfer (at least the last
  //      `kMaxFinishedReceives` finished receives are kept).
  //   5. `InvalidArgument` for a negative `timeout`.
  //   6. The receive's own error status if it failed (e.g., `Aborted` if
  //      replaced or `DeadlineExceeded` if it timed out). Because a failed
  //      receive keeps its own code, `NotFound`, `InvalidArgument`, or
  //      `Cancelled` can also come from the receive itself.
  absl::StatusOr<VersionedReceiveAwaitResult> AwaitVersionedReceive(
      uint64_t uuid, absl::Duration timeout, CancelScope& cancel_scope)
      ABSL_LOCKS_EXCLUDED(receive_state_mu_);

  // Returns the receive session for any known `uuid` (pending, ready, or
  // retained after finishing), or NotFound when `uuid` is unknown or forgotten
  // (so RawBufferTransport takes the legacy path). Callers check TryBeginOp()
  // on the returned session; pending and finished sessions refuse pushes before
  // any payload byte is written.
  absl::StatusOr<std::shared_ptr<TransferSession>> GetSession(
      uint64_t uuid) const override ABSL_LOCKS_EXCLUDED(receive_state_mu_);

 protected:
  // Two-phase construction for Create() and subclasses: the constructors only
  // initialize the base class, thread pools and layer names and never fail;
  // the matching Init*() allocates host staging buffers and starts the
  // listener. An instance whose Init*() failed must be destroyed, not used.
  //
  // Device-buffer variant; follow with InitDeviceBuffers().
  WeightSynchronizerBase(
      const std::vector<std::vector<raiden::RaidenBufferHandle>>& layer_buffers,
      std::optional<int> local_port, int parallelism,
      std::optional<std::string> bind_ip, std::vector<std::string> layer_names,
      bool auto_h2d, size_t num_patch_layers = 0);
  // CPU-only variant; follow with InitHostBuffers().
  WeightSynchronizerBase(
      size_t num_layers, size_t num_shards,
      const std::vector<size_t>& slice_byte_sizes,
      std::optional<int> local_port, int parallelism,
      std::optional<std::string> bind_ip, std::vector<std::string> layer_names,
      bool auto_h2d, std::vector<int> numa_nodes = {},
      std::vector<HostNicAddress> host_nics = GetLocalHostNicAddresses(),
      std::vector<transport::ShardInfo> shards = {});

  // Takes PJRT holds on `layer_buffers` and sets up one host staging buffer
  // per shard, adopting `external_host_ptrs` when provided. Starts the
  // listener on `listener_port` when set.
  absl::Status InitDeviceBuffers(
      const std::vector<std::vector<raiden::RaidenBufferHandle>>& layer_buffers,
      const std::optional<std::vector<const uint8_t*>>& external_host_ptrs,
      std::optional<int> listener_port, const DeltaSyncOptions& delta = {});
  // Allocates one host staging buffer per shard sized by `slice_byte_sizes`
  // (falling back to slice_byte_size() for missing entries). Starts the
  // listener on `listener_port` when set.
  absl::Status InitHostBuffers(const std::vector<size_t>& slice_byte_sizes,
                               std::optional<int> listener_port);

  // Records the shards of one block-push stream for `uuid` and returns true
  // once the shards reported so far reach num_shards(), i.e. the host buffers
  // of `uuid` are complete and may be copied to device. Subclasses that
  // override OnBlockShardsReceived() should gate their device copy on this.
  bool RecordBlockPushShards(absl::Span<const int> shard_ids, uint64_t uuid)
      ABSL_LOCKS_EXCLUDED(block_push_shards_mu_);

  std::unique_ptr<WeightSynchronizerListener> listener_;
  const PJRT_Api* c_api_ = nullptr;
  const PJRT_RawBuffer_Extension* extension_ = nullptr;
  size_t physical_size_ = 0;
  // Opaque human-readable name labels mapped to logical layer index boundaries.
  std::vector<std::string> layer_names_;

  // Leaf mutex guarding `buffer_holds_` and `weights_unbound_`.
  mutable absl::Mutex buffer_holds_mu_;
  // Separate PJRT active holds matrix E2E!
  std::vector<std::vector<raiden::BufferHoldAndAlias>> buffer_holds_
      ABSL_GUARDED_BY(buffer_holds_mu_);

  // Set by UnbindWeights() and cleared by BindWeights(). While set, D2h()/H2d()
  // return FailedPrecondition instead of silently no-op'ing on the (now empty)
  // buffer_holds_, so a missing re-bind cannot ship stale host staging data.
  // CPU-only instances never set this flag and keep their no-op behavior.
  bool weights_unbound_ ABSL_GUARDED_BY(buffer_holds_mu_) = false;

  // Override parent AllocateBlocks as simple identity indices since we sync
  // entire buffers E2E!
  absl::StatusOr<std::vector<int>> AllocateBlocks(size_t num_blocks,
                                                  uint64_t uuid = 0) override {
    std::vector<int> ids(num_blocks);
    for (size_t i = 0; i < num_blocks; ++i) ids[i] = static_cast<int>(i);
    return ids;
  }

  int GetRemoteReadBlockId(int base_remote_id, int chunk_k) override {
    return base_remote_id + chunk_k;
  }

 private:
  // Calls RecordPeerControlEndpoints() for plan-less pushes.
  friend class WeightSynchronizerListener;
  friend class WeightSynchronizerBaseTestPeer;

  // Shared tail of InitDeviceBuffers()/InitHostBuffers(): starts the listener
  // on `listener_port` when set, creates the auto-H2D pool and per-shard
  // scratchpads, and records the initial host-buffer occupancy metric.
  void FinishInit(std::optional<int> listener_port);

  // One local shard of a patch layer.
  struct DeltaShardPlan {
    // The slice of the tensor the weight shard holds.
    delta::tiling::ElementBox destination_box;
    // The sender shard each segment of the patch buffer was encoded from, in
    // buffer order.
    std::vector<delta::tiling::ElementBox> source_boxes;
  };
  // One patch layer and the weight layer it patches.
  struct DeltaPatchLayer {
    size_t weight_layer_idx = 0;
    size_t patch_layer_idx = 0;
    delta::SegmentLayout segment_layout;
    std::vector<int64_t> global_dimensions;
    // Indexed by local shard.
    std::vector<DeltaShardPlan> shards;
  };
  // Validated segments, index mappers, and staging layout for one local shard
  // of a patch layer.
  struct ValidatedDeltaShard {
    std::optional<delta::tiling::StagingLayout> layout;
    std::vector<delta::ValidatedSegment> segments;
    std::vector<delta::tiling::TiledIndexMapper> mappers;
  };

  // Validates `delta` against `layer_buffers`, fills delta_layers_ and appends
  // one host-only layer per patch layer to `layers`.
  absl::Status InitDeltaLayers(
      const std::vector<std::vector<raiden::RaidenBufferHandle>>& layer_buffers,
      const DeltaSyncOptions& delta, std::vector<LayerInfoBase>& layers);

  // Validates all segments of `patch` for local `shard_idx` against
  // `base_generation` and `uuid` without mutating host staging.
  absl::StatusOr<ValidatedDeltaShard> ValidateDeltaShard(
      const DeltaPatchLayer& patch, size_t shard_idx, const xla::Shape& shape,
      uint64_t uuid, uint64_t base_generation,
      delta::tiling::StagingFormat format) const;
  // Applies previously validated segments for `shard_idx` to its weight host
  // staging buffer and returns the number of elements written.
  absl::StatusOr<uint64_t> ApplyValidatedDeltaShard(
      const DeltaPatchLayer& patch, size_t shard_idx,
      const ValidatedDeltaShard& validated);

  // Body of OnDataReceived(), which records its failure for waiters.
  absl::Status OnDataReceivedInternal(uint64_t uuid);
  // Makes WaitForTransferCompletion(uuid) return `status`.
  void RecordTransferFailure(uint64_t uuid, const absl::Status& status)
      ABSL_LOCKS_EXCLUDED(completed_transfers_mu_);
  // Completes a host-only (auto_h2d=false) DELTA round whose layers
  // `received_layers` are all in host staging: validates every segment of every
  // received patch layer against the generation its weight layer's staging
  // holds, applies them all in place, and records `uuid` as the generation of
  // those layers. The caller's explicit H2d() copies staging to device. If
  // validation fails, nothing has been modified. After an apply failure the
  // affected layers hold no known generation.
  absl::Status ApplyDeltaRound(uint64_t uuid,
                               const std::vector<size_t>& received_layers,
                               double h2h_recv_span_ms)
      ABSL_LOCKS_EXCLUDED(staging_state_mu_, buffer_holds_mu_);
  // Runs fn(0) ... fn(count - 1) on this thread and helper tasks queued on the
  // H2D pool, blocking until all queued helpers have run. Returns the first
  // error; items not yet started are then skipped.
  absl::Status RunInParallel(size_t count,
                             absl::FunctionRef<absl::Status(size_t)> fn);
  // Records `generation` as what the staging of `layers` holds; patch layers
  // in `layers` are ignored.
  void SetStagingGeneration(absl::Span<const size_t> layers,
                            uint64_t generation)
      ABSL_LOCKS_EXCLUDED(staging_state_mu_);
  void SetStagingDeviceLayout(size_t layer_idx, bool device_layout)
      ABSL_LOCKS_EXCLUDED(staging_state_mu_);

  // True if RegisterH2dStartHook() or RegisterH2dEndHook() has been called.
  bool HasH2dHooks() const ABSL_LOCKS_EXCLUDED(h2d_hook_mu_);
  // Returns the on-device bytes of all shards of `layer_idx`, i.e. what one
  // D2H or H2D of the layer copies.
  size_t LayerDeviceBytes(size_t layer_idx) const;
  // Prepares host staging buffers for a hooked device copy by refreshing device
  // buffers, waiting for any in-flight explicit D2H and on-arrival tiling, and
  // tiling any remaining logical-layout weight layers in place so the
  // subsequent H2d() performs only the raw device copy.
  absl::Status PrepareHostBuffersForHookedH2d(uint64_t uuid)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(h2d_hook_mu_);
  // Finishes host tiling via PrepareHostBuffersForHookedH2d(), then runs the
  // start hook, copies all layers of `uuid` to device and waits, and runs the
  // end hook with the copy status, which is returned. Pre-hook failures return
  // without invoking either hook. Holds `h2d_hook_mu_` throughout so hooked
  // H2Ds never overlap.
  absl::Status HookedH2d(uint64_t uuid) ABSL_LOCKS_EXCLUDED(h2d_hook_mu_);

  // Returns InvalidArgument unless `layer_buffers` has the bound number of
  // layers and shards and every buffer has the bound shard's device size.
  absl::Status CheckDeviceBuffersMatch(
      const std::vector<std::vector<raiden::RaidenBufferHandle>>& layer_buffers)
      const;
  // Replaces buffer_holds_ with `layer_buffers`, which must have passed
  // CheckDeviceBuffersMatch(). When `allow_from_unbound` is false (refreshing
  // already-bound weights), leaves an intervening UnbindWeights() untouched.
  absl::Status ReplaceBufferHolds(
      const std::vector<std::vector<raiden::RaidenBufferHandle>>& layer_buffers,
      bool allow_from_unbound) ABSL_LOCKS_EXCLUDED(buffer_holds_mu_);
  // Rebinds the weights to the buffers `device_buffer_resolver_` returns. A
  // no-op without a resolver or while the weights are unbound.
  absl::Status RefreshDeviceBuffers()
      ABSL_LOCKS_EXCLUDED(device_buffer_resolver_mu_);

  // Guards the resolver and serializes RefreshDeviceBuffers() calls.
  absl::Mutex device_buffer_resolver_mu_;
  DeviceBufferResolver device_buffer_resolver_
      ABSL_GUARDED_BY(device_buffer_resolver_mu_);

  // Guards the hooks and serializes hooked H2Ds. The destructor stops the
  // listener and transport server (waiting for in-flight callbacks) before any
  // member is destroyed, so a running HookedH2d() always finishes first.
  mutable absl::Mutex h2d_hook_mu_;
  // Called synchronously inside HookedH2d() (under `h2d_hook_mu_`, only when
  // `auto_h2d_` is false) after the full transfer lands and all host tiling
  // completes, right before the raw device H2D copy. Clients may block here to
  // quiesce device access (e.g. pause serving and drain in-flight runs) before
  // weights are overwritten; must not re-enter hooks or call H2d().
  absl::AnyInvocable<void()> h2d_start_hook_ ABSL_GUARDED_BY(h2d_hook_mu_);
  // Called under `h2d_hook_mu_` with the H2D status once the copy finishes
  // (always invoked if `h2d_start_hook_` ran, including on failure).
  absl::AnyInvocable<void(const absl::Status&)> h2d_end_hook_
      ABSL_GUARDED_BY(h2d_hook_mu_);
  std::vector<int64_t> global_shard_indices_;
  std::vector<int> local_shard_indices_;

  // When enabled, automatically schedules asynchronous device transfers (H2D)
  // upon complete host buffer writes.
  bool auto_h2d_ = false;

  // See incarnation_id().
  const int64_t incarnation_id_ = absl::ToUnixMicros(absl::Now());

  // Signals that a received layer's host buffers hold device-layout bytes,
  // i.e. the layer has arrived and, if needed, been tiled in place.
  // Thread-safe.
  class LayerTileReady {
   public:
    // Records `status` and wakes all waiters. Calls after the first are
    // ignored.
    void Set(absl::Status status) ABSL_LOCKS_EXCLUDED(mu_);
    // Blocks until Set() has been called and returns the recorded status.
    absl::Status Wait() ABSL_LOCKS_EXCLUDED(mu_);
    // Returns true if Set() has been called.
    bool IsSet() ABSL_LOCKS_EXCLUDED(mu_);

   private:
    absl::Mutex mu_;
    bool done_ ABSL_GUARDED_BY(mu_) = false;
    absl::Status status_ ABSL_GUARDED_BY(mu_);
  };

  // Per-round shared runtime state for overlapped delta apply+H2D under
  // auto_h2d=true. Held via shared_ptr so per-layer tasks and OnReady callbacks
  // never dangle even if a round fails or is drained.
  struct DeltaRoundRuntime {
    std::atomic<bool> aborted{false};
    std::atomic<uint64_t> applied_elements{0};
    // Cumulative per-layer work time in microseconds (sum across patched
    // layers, not wall-clock span).
    std::atomic<int64_t> validate_us{0};
    std::atomic<int64_t> apply_us{0};
    std::atomic<int64_t> h2d_us{0};
    // Set during RegisterExpectedLayerChunksLocal if a round illegally arms
    // both a weight layer and its patch layer.
    absl::Status conflict_status;
  };

  // Immutable snapshot of per-round receiver-side H2D timings.
  struct H2dRoundSnapshot {
    double active_ms = 0.0;
    double span_ms = 0.0;
    double work_ms = 0.0;
  };

  // Per-round tracker of live per-layer H2D intervals (from H2dShard() entry
  // to async copy completion; held via shared_ptr by async PjRtCopyFuture
  // OnReady callbacks so it never dangles on abort or drain). Uses a
  // single-host monotonic clock and exact absl::Duration under a leaf mutex so
  // work >= active and span >= active always hold. Every EndLayer() call must
  // match an earlier BeginLayer() call.
  class H2dRoundTracker {
   public:
    std::chrono::steady_clock::time_point BeginLayer() ABSL_LOCKS_EXCLUDED(mu_);
    void EndLayer(std::chrono::steady_clock::time_point start_time)
        ABSL_LOCKS_EXCLUDED(mu_);
    H2dRoundSnapshot Snapshot() const ABSL_LOCKS_EXCLUDED(mu_);

   private:
    mutable absl::Mutex mu_;
    size_t active_layers_ ABSL_GUARDED_BY(mu_) = 0;
    std::optional<std::chrono::steady_clock::time_point> min_start_
        ABSL_GUARDED_BY(mu_);
    std::optional<std::chrono::steady_clock::time_point> max_end_
        ABSL_GUARDED_BY(mu_);
    std::chrono::steady_clock::time_point active_window_start_
        ABSL_GUARDED_BY(mu_){};
    absl::Duration active_ ABSL_GUARDED_BY(mu_) = absl::ZeroDuration();
    absl::Duration work_ ABSL_GUARDED_BY(mu_) = absl::ZeroDuration();
  };

  // Tracks a single layer's multi-shard H2D interval: begins on the first
  // shard's H2dShard() entry and ends when the final shard's async copy future
  // completes (before fulfilling the joined promise, ensuring happens-before
  // with Await()). `tracker` must be non-null. Lock order: LayerH2dSpan::mu_
  // before H2dRoundTracker::mu_.
  class LayerH2dSpan {
   public:
    LayerH2dSpan(std::shared_ptr<H2dRoundTracker> tracker, size_t num_shards);
    ~LayerH2dSpan();

    void OnShardStart() ABSL_LOCKS_EXCLUDED(mu_);
    void OnShardDone() ABSL_LOCKS_EXCLUDED(mu_);

   private:
    void FinishLocked() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);

    std::shared_ptr<H2dRoundTracker> tracker_;
    absl::Mutex mu_;
    size_t remaining_ ABSL_GUARDED_BY(mu_);
    bool started_ ABSL_GUARDED_BY(mu_) = false;
    bool finished_ ABSL_GUARDED_BY(mu_) = false;
    std::chrono::steady_clock::time_point start_time_ ABSL_GUARDED_BY(mu_){};
  };

  struct PendingH2dState {
    // Number of layers with a non-zero expected chunk count, set by
    // RegisterExpectedLayerChunksLocal. OnDataReceived waits until
    // `layer_futures` holds this many entries.
    size_t expected_layers = 0;
    // Per-layer futures scheduled by OnLayerDataReceived, keyed by layer index.
    absl::flat_hash_map<size_t,
                        std::future<absl::StatusOr<raiden::PjRtCopyFuture>>>
        layer_futures;
    // Per-layer readiness signals created when the uuid was armed with a
    // non-deferred tiling mode, keyed by layer index. OnLayerDataReceived
    // takes each one and sets it once the layer is ready for a raw H2D;
    // signals still here when the uuid is dropped are cancelled.
    absl::flat_hash_map<size_t, std::shared_ptr<LayerTileReady>> tile_ready;
    // Per-weight-layer patch-application signals created when a patch layer is
    // armed (in any tiling mode), keyed by weight layer index. Set once patch
    // validation/application (and overlapped copy under auto_h2d=true) settles;
    // signals still here when the uuid is dropped are cancelled.
    absl::flat_hash_map<size_t, std::shared_ptr<LayerTileReady>> patch_applied;
    // True if the uuid was armed with chunks for a patch layer.
    bool delta_round = false;
    // All layers armed with non-zero expected chunks for this uuid (persists
    // across tree-broadcast re-arms to detect weight+patch conflicts).
    absl::flat_hash_set<size_t> armed_layers;
    // Non-null for delta rounds; shared with per-layer overlapped apply tasks.
    std::shared_ptr<DeltaRoundRuntime> delta_runtime;
    // Transport-recorded H2H receive wall span (ms), set before OnDataReceived.
    std::optional<double> transport_recv_span_ms;
    // Shared across all device-copied layers (dense + patched) of an
    // auto_h2d=true round; created lazily in OnLayerDataReceived().
    std::shared_ptr<H2dRoundTracker> h2d_tracker;
  };

  struct TakenPendingH2d {
    absl::flat_hash_map<size_t,
                        std::future<absl::StatusOr<raiden::PjRtCopyFuture>>>
        layer_futures;
    absl::flat_hash_map<size_t, std::shared_ptr<LayerTileReady>> patch_applied;
    bool delta_round = false;
    std::shared_ptr<DeltaRoundRuntime> delta_runtime;
    double h2h_recv_span_ms = 0.0;
    std::shared_ptr<H2dRoundTracker> h2d_tracker;
  };

  // Checks whether `state.armed_layers` carries both a weight layer and its
  // patch layer; if so, records `conflict_status` and marks the round aborted.
  void CheckDeltaLayerConflictLocked(uint64_t uuid, PendingH2dState& state)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(pending_h2d_mu_);

  // Blocks until every expected layer of `uuid` has scheduled its future via
  // OnLayerDataReceived, then removes and returns those futures and delta
  // runtime state.
  TakenPendingH2d TakeLayerFuturesWhenScheduled(uint64_t uuid)
      ABSL_LOCKS_EXCLUDED(pending_h2d_mu_);

  // Validates, applies, and issues H2D for a single arrived patch layer on
  // shard_pool_ (under auto_h2d=true), overlapping with network receive of
  // remaining layers. Never holds mutexes across .Await(). `runtime` must be
  // non-null; `patch_ready` (when non-null) is set when the async copy settles.
  absl::StatusOr<raiden::PjRtCopyFuture> ApplyDeltaPatchLayerOnArrival(
      size_t patch_layer_idx, uint64_t uuid,
      std::shared_ptr<DeltaRoundRuntime> runtime,
      std::shared_ptr<LayerTileReady> patch_ready,
      std::shared_ptr<H2dRoundTracker> h2d_tracker);

  // Clamps push tasks for delta patch layers to their active RDLT segment
  // bytes (trainer 1-segment or PRE_TILED relay N-segment strided v2) after
  // staging is ready and verified for `uuid`.
  void ClampPatchLayerPushTasks(
      size_t layer_idx, uint64_t uuid, bool pre_tiled,
      std::vector<transport::BufferPushTask>& tasks) const;

  // Returns true if skip_tiling is set for `layer_idx` under `uuid`, falling
  // back to the latest stored skip_tiling when `uuid` is unknown.
  bool IsTilingSkipped(size_t layer_idx, uint64_t uuid)
      ABSL_LOCKS_EXCLUDED(skip_tiling_mu_);
  // Returns the StartTransferRequest.host_tiling_mode the receiver was armed
  // with for `uuid`, normalized so that UNSPECIFIED becomes
  // HOST_TILING_MODE_DEFERRED.
  tpu_sync::rpc::HostTilingMode GetReceiverTiling(uint64_t uuid)
      ABSL_LOCKS_EXCLUDED(skip_tiling_mu_);
  // Sets the in-place tiling signal of `layer_idx` for `uuid` (when non-zero)
  // as well as the latest fallback vector; nullptr marks the layer's host
  // buffers as holding logical-layout bytes.
  void SetLayerTileReady(uint64_t uuid, size_t layer_idx,
                         std::shared_ptr<LayerTileReady> ready)
      ABSL_LOCKS_EXCLUDED(tile_ready_mu_);
  // Sets the delta patch-application signal of weight layer `weight_layer_idx`
  // for `uuid` (when non-zero) as well as the latest fallback vector; nullptr
  // clears any pending signal (e.g. when a FULL round arms the layer).
  void SetLayerPatchReady(uint64_t uuid, size_t weight_layer_idx,
                          std::shared_ptr<LayerTileReady> ready)
      ABSL_LOCKS_EXCLUDED(tile_ready_mu_);
  // Marks the host staging buffers of all layers as holding logical-layout
  // bytes, so that the next H2d() tiles them. When `uuid` is non-zero, only
  // clears that uuid's per-uuid readiness entry (alongside the latest fallback
  // vectors) so an overlapping earlier uuid's readiness is not clobbered; when
  // `uuid` is 0, clears all per-uuid entries as well.
  void MarkHostBufferUntiled(uint64_t uuid = 0)
      ABSL_LOCKS_EXCLUDED(tile_ready_mu_);

  // True when pushes must record peer control endpoints: the transport
  // required PSP-TCP when this engine was constructed.
  bool psp_peer_channels_required() const {
    return peregrine_channel_client_ != nullptr;
  }
  // Creates and caches the key-exchange channels, keyed by listener endpoint.
  // Non-null iff psp_tcp_required() held at construction.
  const std::unique_ptr<GrpcControlPipeClient> peregrine_channel_client_;
  mutable absl::Mutex peer_control_endpoints_mu_;
  // Listener endpoint of each data-plane peer, keyed by the peer endpoint
  // exactly as the push APIs name it.
  absl::flat_hash_map<std::string, std::string> peer_control_endpoints_
      ABSL_GUARDED_BY(peer_control_endpoints_mu_);

  std::unique_ptr<tpu_raiden::NumaThreadPool> h2d_pool_;
  absl_nonnull std::unique_ptr<tpu_raiden::NumaThreadPool> push_pool_;
  // Runs ForEachShardNumaLocal()'s per-shard tasks (tiling, H2D/D2H issue).
  // Separate from `h2d_pool_` so that H2d() never waits on tasks queued behind
  // its own caller. It has one thread per shard, so a task on it must never
  // block on another task of this pool (e.g. H2d() waiting for in-place tiling
  // done by TileLayer()).
  absl_nonnull std::unique_ptr<tpu_raiden::NumaThreadPool> shard_pool_;
  std::unique_ptr<HostMemoryAllocator> host_allocator_;

  // Shared reusable scratchpad per shard (one per local device/chip) to avoid
  // allocating redundant tiled staging buffers across all layers.
  struct ShardScratchpad {
    absl::Mutex mu;
    uint8_t* ptr ABSL_GUARDED_BY(mu) = nullptr;
    size_t capacity ABSL_GUARDED_BY(mu) = 0;
    std::shared_ptr<void> owner ABSL_GUARDED_BY(mu);
    std::unique_ptr<uint8_t[], void (*)(void*)> owned_buffer
        ABSL_GUARDED_BY(mu) = {nullptr, [](void*) {}};
    // Copy that still reads (H2D) or writes (D2H) `ptr`. Awaited before the
    // buffer is reused or reallocated.
    xla::Future<> in_flight_future ABSL_GUARDED_BY(mu);
  };
  std::vector<std::unique_ptr<ShardScratchpad>> tiled_scratchpads_;

  absl::StatusOr<uint8_t*> AcquireTiledScratchpadLocked(
      ShardScratchpad& sp, size_t required_bytes, const xla::PjRtDevice* device)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(sp.mu);

  // Returns the per-layer skip-tiling mask for `uuid`, falling back to the
  // latest mask set via SetSkipTiling() and then to all-false.
  std::vector<bool> GetActiveSkipTiling(uint64_t uuid);

  // Starts the host-to-device copy of shard `shard_idx` of layer `layer_idx`.
  // If `tile` is true and the shard has a tiled layout, first tiles the host
  // bytes into the shard's scratchpad and copies that; otherwise copies the
  // host bytes as is. Tiling runs on the calling thread before this returns;
  // the copy is asynchronous. Safe to call concurrently for distinct shards;
  // calls for the same shard serialize on its scratchpad.
  absl::StatusOr<xla::Future<raiden::BufferHolder>> H2dShard(size_t layer_idx,
                                                             size_t shard_idx,
                                                             bool tile);
  // Starts H2dShard() and records its lifetime in `layer_span` (non-null).
  absl::StatusOr<xla::Future<raiden::BufferHolder>> StartTimedH2dShard(
      size_t layer_idx, size_t shard_idx, bool tile,
      const std::shared_ptr<LayerH2dSpan>& layer_span);
  // Copies all shards of `layer_idx` to device via H2dShard(), recording the
  // layer interval in `h2d_tracker` (non-null).
  absl::StatusOr<raiden::PjRtCopyFuture> H2dLayer(
      size_t layer_idx, bool tile,
      std::shared_ptr<H2dRoundTracker> h2d_tracker);
  // Starts the device-to-host copy of shard `shard_idx` of layer `layer_idx`
  // into its host staging buffer. If the shard has a tiled layout and
  // `skip_tiling` is false, copies into the shard's scratchpad and detiles into
  // the staging buffer once the copy completes, recording the detile time in
  // `max_detile_ms` when non-null. Releases the shard's device buffer hold as
  // soon as the copy+detile completes. Errors are returned as a failed future.
  xla::Future<> D2hShard(size_t layer_idx, size_t shard_idx, bool skip_tiling,
                         std::shared_ptr<std::atomic<double>> max_detile_ms)
      ABSL_LOCKS_EXCLUDED(buffer_holds_mu_);
  absl::StatusOr<raiden::PjRtCopyFuture> D2hLayerWithSkipTiling(
      size_t layer_idx, bool skip_tiling,
      std::shared_ptr<std::atomic<double>> max_detile_ms = nullptr)
      ABSL_LOCKS_EXCLUDED(buffer_holds_mu_);
  void TrackInFlightD2h(xla::Future<> future)
      ABSL_LOCKS_EXCLUDED(explicit_d2h_mu_);
  void WaitForInFlightD2h() const ABSL_LOCKS_EXCLUDED(explicit_d2h_mu_);
  absl::Status WaitForAllExplicitD2h() const
      ABSL_LOCKS_EXCLUDED(explicit_d2h_mu_);
  xla::Future<> ExplicitD2hReadyFuture(size_t layer_idx) const
      ABSL_LOCKS_EXCLUDED(explicit_d2h_mu_);
  absl::Status CheckNoActiveH2hPushes(absl::string_view caller) const
      ABSL_LOCKS_EXCLUDED(metrics_mu_);
  void ClearExplicitD2hState() ABSL_LOCKS_EXCLUDED(explicit_d2h_mu_);
  void ClearExplicitD2hLayer(size_t layer_idx)
      ABSL_LOCKS_EXCLUDED(explicit_d2h_mu_);
  // A local shard and its schedule in a StartTransferRequest.
  struct ShardPushSchedule {
    size_t shard_idx;
    const tpu_sync::rpc::ShardPushScheduleProto& schedule;
  };
  // Returns the local shards that have an entry in `request`'s
  // shard_push_schedules (keyed by global or local shard index, or by sorted
  // key order for zero-based slicing), in ascending shard order. The
  // references point into `request`.
  absl::StatusOr<std::vector<ShardPushSchedule>> ResolveShardPushSchedules(
      const tpu_sync::rpc::StartTransferRequest& request);
  // Returns the data-plane peers BuildLayerPushTasks() creates tasks for:
  // the peers of every entry of |request|'s local shard schedules. May contain
  // duplicates.
  absl::StatusOr<std::vector<std::string>> PushSchedulePeers(
      const tpu_sync::rpc::StartTransferRequest& request);
  // Records, for every data-plane peer in |peers|, the listener endpoint
  // |request|.peer_control_endpoints names for it, so that
  // GetPeregrineChannel() can reach the peer's PeregrineService. Thread-safe.
  //
  // When PSP-TCP is not required, records nothing and returns OK. Otherwise
  // only |request|'s own map counts, never what an earlier request recorded:
  // FailedPrecondition names every peer it has no entry for, and
  // InvalidArgument a peer with an empty endpoint. Nothing is recorded on
  // error.
  //
  // A recorded endpoint stays until a later call names the peer again, which
  // replaces it.
  //
  // PushWeightsResharded() does this itself, from its request. PushWeights()
  // cannot (it has no request), so the listener does it before it calls
  // PushWeights().
  absl::Status RecordPeerControlEndpoints(
      const std::vector<std::string>& peers,
      const tpu_sync::rpc::StartTransferRequest& request)
      ABSL_LOCKS_EXCLUDED(peer_control_endpoints_mu_);

  // Expands `request`'s shard_push_schedules into per-layer push tasks.
  absl::StatusOr<std::vector<std::vector<transport::BufferPushTask>>>
  BuildLayerPushTasks(const tpu_sync::rpc::StartTransferRequest& request);
  // Returns the scratchpad of shard `shard_idx`.
  absl::StatusOr<ShardScratchpad*> GetTiledScratchpad(size_t shard_idx);
  // Tiles the host bytes of shard `shard_idx` of layer `layer_idx` into `sp`
  // using `shard_hold` and records tiling metrics. Returns the tiled bytes,
  // valid while `sp.mu` is held.
  absl::StatusOr<absl::Span<const uint8_t>> TileShardLocked(
      size_t layer_idx, size_t shard_idx,
      const raiden::BufferHoldAndAlias& shard_hold, ShardScratchpad& sp)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(sp.mu);

  // Serializes on-demand per-layer re-staging when concurrent skip_d2h=true
  // pushes encounter a staged-vs-planned skip_tiling mismatch.
  absl::Mutex restage_mu_;

  // Serializes D2H scheduling (D2h(), in-push D2H, re-staging) and non-empty
  // BindWeights(). Ordered after restage_mu_ and before d2h_mu_,
  // device_buffer_resolver_mu_, explicit_d2h_mu_, buffer_holds_mu_,
  // tile_ready_mu_, metrics_mu_, and skip_tiling_mu_.
  mutable absl::Mutex d2h_op_mu_;

  // Per-layer readiness and layout recorded by explicit D2h() (and layout
  // recorded by in-push D2H / re-staging), plus combined in-flight D2H future.
  // Cleared by BindWeights(), receiver chunk registration, and per-layer by
  // OnLayerDataReceived(); preserved across UnbindWeights() so a subsequent
  // skip_d2h=true push can detect layout mismatches.
  mutable absl::Mutex explicit_d2h_mu_;
  std::vector<xla::Future<>> explicit_d2h_ready_
      ABSL_GUARDED_BY(explicit_d2h_mu_);
  std::vector<std::optional<bool>> explicit_d2h_skip_tiling_
      ABSL_GUARDED_BY(explicit_d2h_mu_);
  xla::Future<> in_flight_d2h_ ABSL_GUARDED_BY(explicit_d2h_mu_);

  // Per-layer in-place tiling state of the host staging buffers, indexed by
  // layer. A non-null entry means the layer's host buffers hold device-layout
  // bytes once the signal is set; null means they hold logical-layout bytes.
  // Keyed per transfer uuid in `uuid_to_layer_tile_ready_` /
  // `uuid_to_layer_patch_ready_` so an overlapping next sync's START_TRANSFER
  // cannot overwrite an in-flight sync's readiness signals; `layer_tile_ready_`
  // and `layer_patch_ready_` retain the latest state as a fallback for uuid==0
  // or legacy callers.
  // Lock order: pending_h2d_mu_ before tile_ready_mu_.
  absl::Mutex tile_ready_mu_;
  std::vector<std::shared_ptr<LayerTileReady>> layer_tile_ready_
      ABSL_GUARDED_BY(tile_ready_mu_);
  absl::flat_hash_map<uint64_t, std::vector<std::shared_ptr<LayerTileReady>>>
      uuid_to_layer_tile_ready_ ABSL_GUARDED_BY(tile_ready_mu_);
  // Per-weight-layer delta patch-application signals (indexed by weight layer).
  // Kept separate from `layer_tile_ready_` so tiling-mode selection and
  // PRE_TILED relay release on patch arrival stay independent of host patching.
  std::vector<std::shared_ptr<LayerTileReady>> layer_patch_ready_
      ABSL_GUARDED_BY(tile_ready_mu_);
  absl::flat_hash_map<uint64_t, std::vector<std::shared_ptr<LayerTileReady>>>
      uuid_to_layer_patch_ready_ ABSL_GUARDED_BY(tile_ready_mu_);

  mutable absl::Mutex skip_tiling_mu_;
  absl::flat_hash_map<uint64_t, std::vector<bool>> uuid_to_skip_tiling_
      ABSL_GUARDED_BY(skip_tiling_mu_);
  std::vector<bool> latest_skip_tiling_ ABSL_GUARDED_BY(skip_tiling_mu_);
  absl::flat_hash_map<uint64_t, std::string> uuid_to_req_id_
      ABSL_GUARDED_BY(skip_tiling_mu_);
  // Receiver uuids armed with a non-default
  // StartTransferRequest.host_tiling_mode.
  absl::flat_hash_map<uint64_t, tpu_sync::rpc::HostTilingMode> receiver_tiling_
      ABSL_GUARDED_BY(skip_tiling_mu_);

  struct UuidD2hState {
    explicit UuidD2hState(size_t num_layers) : layer_ready(num_layers, false) {}
    absl::Mutex mu;
    std::vector<bool> layer_ready ABSL_GUARDED_BY(mu);
    bool all_ready ABSL_GUARDED_BY(mu) = false;
    absl::Status status ABSL_GUARDED_BY(mu);
  };

  mutable absl::Mutex d2h_mu_;
  absl::flat_hash_set<uint64_t> completed_d2h_uuids_ ABSL_GUARDED_BY(d2h_mu_);
  absl::flat_hash_map<uint64_t, std::shared_ptr<UuidD2hState>> d2h_states_
      ABSL_GUARDED_BY(d2h_mu_);

  mutable absl::Mutex pending_h2d_mu_;
  absl::flat_hash_map<uint64_t, PendingH2dState> pending_h2d_states_
      ABSL_GUARDED_BY(pending_h2d_mu_);
  absl::flat_hash_set<uint64_t> active_h2d_uuids_
      ABSL_GUARDED_BY(pending_h2d_mu_);

  mutable absl::Mutex metrics_mu_;
  WeightSyncMetrics metrics_ ABSL_GUARDED_BY(metrics_mu_);
  size_t active_h2h_pushes_ ABSL_GUARDED_BY(metrics_mu_) = 0;
  absl::Time h2h_active_window_start_ ABSL_GUARDED_BY(metrics_mu_) =
      absl::InfinitePast();

  mutable absl::Mutex completed_transfers_mu_;
  absl::flat_hash_set<uint64_t> completed_transfers_
      ABSL_GUARDED_BY(completed_transfers_mu_);
  // Transfers in completed_transfers_ that failed, with their error. Only
  // filled with delta sync turned on.
  absl::flat_hash_map<uint64_t, absl::Status> failed_transfers_
      ABSL_GUARDED_BY(completed_transfers_mu_);
  // Status and uuid of the most recently completed (or failed) transfer,
  // returned by WaitForTransferCompletion(0) so a later successful round clears
  // an earlier failure.
  absl::Status last_completed_transfer_status_
      ABSL_GUARDED_BY(completed_transfers_mu_);
  uint64_t last_completed_transfer_uuid_
      ABSL_GUARDED_BY(completed_transfers_mu_) = 0;

  // Number of weight layers; layers_ holds the patch layers after them.
  size_t num_weight_layers_ = 0;
  // First delta patch layer index on a sender-only synchronizer (set via
  // SetPatchLayers); SIZE_MAX when unset.
  std::atomic<size_t> first_sender_patch_layer_{
      std::numeric_limits<size_t>::max()};
  // The patch layers, in layer order. Not modified after initialization.
  std::vector<DeltaPatchLayer> delta_layers_;
  // Leaf mutex guarding the per-layer records of what host staging holds.
  mutable absl::Mutex staging_state_mu_;
  // See StagingGeneration(). Indexed by layer.
  std::vector<uint64_t> staging_generation_ ABSL_GUARDED_BY(staging_state_mu_);
  // See StagingHoldsDeviceLayout(). Indexed by layer.
  std::vector<bool> staging_device_layout_ ABSL_GUARDED_BY(staging_state_mu_);

  // Number of shards reported by OnBlockShardsReceived per block-push uuid. A
  // routed push delivers a block range over several streams that each carry a
  // shard subset; H2d(uuid) copies all shards, so it waits until the count
  // reaches num_shards(). Cleared by ForgetPushProgress.
  mutable absl::Mutex block_push_shards_mu_;
  absl::flat_hash_map<uint64_t, size_t> block_push_shards_
      ABSL_GUARDED_BY(block_push_shards_mu_);

  std::optional<size_t> pipeline_group_size_override_;
  void UpdateAllocatedOccupancyMetric(size_t delta = 0);
  std::atomic<size_t> allocated_host_dram_bytes_{0};

  // TODO(raiden-eng): Confirm with production telemetry.
  static constexpr size_t kMaxFinishedReceives = 1024;
  // Versioned receive lifecycle (at most one active entry in `kPending` or
  // `kReady`; terminal entries stay in `receives_` until drained and evicted):
  //
  //   Prepare -> kPending --(drained, Start OK)--> kReady
  //                 |                                | |
  //                 | (drain timeout / Start err /   | +-(done+OK)-> kCommitted
  //                 |  Fail / superseded)            |
  //                 +------------------------------->+-(err / timeout /
  //                                                  |  Fail / superseded)
  //                                                  v
  //                                               kFailed
  enum class ReceivePhase { kPending, kReady, kCommitted, kFailed };
  struct ReceiveEntry {
    uint64_t uuid = 0;
    VersionedReceiveSpec spec;
    std::shared_ptr<TransferSession> session;
    ReceivePhase phase = ReceivePhase::kPending;
    bool done_watcher_attached = false;
    absl::Time drain_deadline = absl::InfiniteFuture();
    absl::Status outcome;
    bool IsActive() const {
      return phase == ReceivePhase::kPending || phase == ReceivePhase::kReady;
    }
  };
  struct RetiredSession {
    uint64_t uuid = 0;
    bool forget_push_progress = false;
    std::shared_ptr<TransferSession> session;
  };
  // Wakes WaitForStagingDrainAndStart() when a read pin releases, a receive
  // changes state, or a TransferSession's done future fires. Kept as a
  // separate shared_ptr object with its own leaf mutex (lock order:
  // receive_state_mu_ -> mu) rather than a plain CondVar on receive_state_mu_
  // so synchronous OnReady() callbacks cannot deadlock on receive_state_mu_ or
  // touch a destroyed WeightSynchronizerBase.
  struct ReceiveEventSignal {
    void Notify() {
      absl::MutexLock lock(mu);
      ++counter;
    }
    uint64_t Counter() {
      absl::MutexLock lock(mu);
      return counter;
    }
    void WaitUntilCounterChanges(uint64_t observed_counter,
                                 absl::Time deadline) {
      absl::MutexLock lock(mu);
      const auto changed = [this, observed_counter]()
                               ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu) {
                                 return counter != observed_counter;
                               };
      mu.AwaitWithDeadline(absl::Condition(&changed), deadline);
    }

    absl::Mutex mu;
    uint64_t counter ABSL_GUARDED_BY(mu) = 0;
  };
  // Committed version currently residing in host staging buffers.
  struct StagedVersion {
    uint64_t uuid = 0;
    WeightVersion version;
    tpu_sync::rpc::HostTilingMode host_tiling_mode =
        tpu_sync::rpc::HOST_TILING_MODE_DEFERRED;
    std::vector<bool> skip_tiling;
  };
  // Move-only RAII pin keeping staged host buffers protected from new versioned
  // receives while a reader copies from them. Must not outlive its
  // WeightSynchronizerBase.
  class StagingReadPin {
   public:
    static absl::StatusOr<StagingReadPin> Acquire(WeightSynchronizerBase& owner,
                                                  const WeightVersion& version);

    StagingReadPin() = default;
    StagingReadPin(StagingReadPin&& other) noexcept
        : owner_(std::exchange(other.owner_, nullptr)),
          staged_(std::move(other.staged_)) {}
    StagingReadPin& operator=(StagingReadPin&& other) noexcept {
      if (this != &other) {
        Release();
        owner_ = std::exchange(other.owner_, nullptr);
        staged_ = std::move(other.staged_);
      }
      return *this;
    }
    ~StagingReadPin() { Release(); }
    StagingReadPin(const StagingReadPin&) = delete;
    StagingReadPin& operator=(const StagingReadPin&) = delete;

    const StagedVersion& staged() const {
      DCHECK(staged_ != nullptr);
      return *staged_;
    }

   private:
    StagingReadPin(WeightSynchronizerBase* owner,
                   std::shared_ptr<const StagedVersion> staged)
        : owner_(owner), staged_(std::move(staged)) {}
    void Release();

    WeightSynchronizerBase* owner_ = nullptr;
    std::shared_ptr<const StagedVersion> staged_;
  };

  // Starts the host-to-device copy of every weight layer of every shard via
  // H2dShard(), tiling layer `layer_idx` iff `tile_layer[layer_idx]`
  // (`num_weight_layers_` entries; host-only delta patch layers are skipped).
  // Shards are tiled and copied concurrently on `shard_pool_`. If a layer of a
  // shard fails to start, the returned future fails only once the copies
  // already started for that shard have finished.
  raiden::PjRtCopyFuture ScheduleH2dCopies(
      std::vector<bool> tile_layer,
      std::shared_ptr<H2dRoundTracker> h2d_tracker);

  // Resolves the per-weight-layer tiling mask for H2d(), resetting tiling
  // metrics when no in-place tiling is active and waiting for any in-flight
  // legacy in-place tiling and delta patch application to finish.
  absl::StatusOr<std::vector<bool>> PrepareH2dTiling(
      uint64_t effective_uuid, const StagedVersion* absl_nullable staged);

  // Updates H2D metrics and flushes telemetry after copies complete.
  void RecordH2dMetrics(uint64_t effective_uuid, absl::Time start_time,
                        size_t h2d_bytes, const H2dRoundSnapshot& h2d_snap);

  // Runs H2d() after argument validation and (when `staged` is non-null)
  // read-pin acquisition. When `staged` is non-null, awaits copy completion
  // before returning so the caller's pin stays held across the copy. When
  // `host_buffers_pre_tiled` is true (used by HookedH2d() after
  // PrepareHostBuffersForHookedH2d()), skips WaitForAllExplicitD2h() and
  // PrepareH2dTiling() and issues raw host-to-device copies for every weight
  // layer.
  absl::StatusOr<raiden::PjRtCopyFuture> H2dImpl(
      uint64_t effective_uuid, const StagedVersion* absl_nullable staged,
      bool host_buffers_pre_tiled = false);

  // If `e` is inactive and its session is settled, schedules push-progress
  // cleanup in `retired` and removes `e.uuid` from live tracking.
  void RetireIfDoneLocked(ReceiveEntry& e, std::vector<RetiredSession>& retired)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(receive_state_mu_);

  // Retires settled inactive sessions (scheduling push-progress cleanup in
  // `retired`) and returns sorted UUIDs of other sessions still draining.
  // Optionally collects unsettled futures to watch outside `receive_state_mu_`.
  std::vector<uint64_t> CollectUndrainedSessionsLocked(
      uint64_t self_uuid, std::vector<RetiredSession>& retired,
      std::vector<tsl::Future<>>* absl_nullable futures_to_watch = nullptr)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(receive_state_mu_);

  // Forgets push progress and destroys sessions in `retired` without holding
  // `receive_state_mu_`.
  void RetireUnlocked(std::vector<RetiredSession>& retired)
      ABSL_LOCKS_EXCLUDED(receive_state_mu_);

  // Registers OnReady callbacks on `futures_to_watch` to notify
  // `receive_event_signal_` when those sessions settle.
  void AttachSessionDoneWatchersUnlocked(
      absl::Span<tsl::Future<>> futures_to_watch)
      ABSL_LOCKS_EXCLUDED(receive_state_mu_);

  // Finishes active receive `e` with `status`, marks it failed, records it
  // finished, notifies waiters, and retires it into `retired` if settled.
  void FailActiveLocked(ReceiveEntry& e, const absl::Status& status,
                        std::vector<RetiredSession>* absl_nullable retired)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(receive_state_mu_);

  // Validates that `e` is active and healthy, failing `e` if its session
  // failed. If `expected_spec` is non-null, verifies `e.spec` matches first.
  // Returns `e.phase` (kReady or kPending) on success.
  absl::StatusOr<ReceivePhase> CheckActiveReceiveLocked(
      ReceiveEntry& e, const VersionedReceiveSpec* absl_nullable expected_spec,
      std::vector<RetiredSession>& retired)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(receive_state_mu_);

  // Calls Start() on pending receive `e`, marking it ready and notifying
  // waiters on success or failing it via FailActiveLocked() on error.
  absl::Status StartOrFailPendingReceiveLocked(
      ReceiveEntry& e, std::vector<RetiredSession>& retired)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(receive_state_mu_);

  // Builds a DeadlineExceeded error listing active read pins and undrained
  // earlier sessions blocking `uuid`.
  absl::Status FormatDrainTimeoutErrorLocked(
      uint64_t uuid, absl::Span<const uint64_t> undrained) const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(receive_state_mu_);

  // Registers a new receive or joins an existing one. Starts atomically and
  // returns kReady when staging is free; otherwise returns kPending for
  // WaitForStagingDrainAndStart().
  absl::StatusOr<ReceivePhase> RegisterOrJoinReceive(
      uint64_t uuid, VersionedReceiveSpec spec, absl::Time caller_deadline,
      std::shared_ptr<TransferSession> candidate_session)
      ABSL_LOCKS_EXCLUDED(receive_state_mu_);

  // Waits on `receive_event_signal_` until active read pins and earlier
  // sessions drain, then starts `uuid` or fails it once `caller_deadline`
  // (capped by the entry's `drain_deadline`) expires.
  absl::Status WaitForStagingDrainAndStart(uint64_t uuid,
                                           absl::Time caller_deadline)
      ABSL_LOCKS_EXCLUDED(receive_state_mu_);

  // Settles the ready receive (fails on session error or deadline timeout, or
  // commits once done with OK), retires settled sessions, and evicts finished
  // receives past `max_finished_receives_` (stopping if the oldest is live).
  void CompleteVersionedReceivesLocked(std::vector<RetiredSession>& retired)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(receive_state_mu_);

  // Commits ready receive `e` (whose session is already verified done with OK),
  // stages its version, records it finished, and notifies waiters.
  void CommitActiveLocked(ReceiveEntry& e, std::vector<RetiredSession>& retired)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(receive_state_mu_);

  // Only one receive uses the staging buffer at a time. Never hold this mutex
  // while blocking on external I/O, waiting on receive_event_signal_, calling
  // ForgetPushProgress(), attaching OnReady callbacks, or destroying a session.
  mutable absl::Mutex receive_state_mu_;
  const std::shared_ptr<ReceiveEventSignal> receive_event_signal_ =
      std::make_shared<ReceiveEventSignal>();
  // UUID membership across `receives_`, `active_receive_uuid_`,
  // `live_receive_uuids_`, and `finished_receive_uuids_` (UUIDs are never
  // reused; sessions stay attached in `receives_` until evicted so late
  // prepares are refused and `AwaitVersionedReceive()` can report results):
  //
  //   Stage              | receives_ | active | live | finished (oldest-first)
  //   -------------------+-----------+--------+------+------------------------
  //   Active (kPending/  |    yes    |  yes   | yes  | no
  //           kReady)    |           |        |      |
  //   Failed, draining   |    yes    |  no    | yes  | yes (blocks eviction)
  //   Committed / Failed |    yes    |  no    | no   | yes (evicted past cap)
  //     (retired)        |           |        |      |
  //   Evicted            |    no     |  no    | no   | no
  absl::flat_hash_map<uint64_t, ReceiveEntry> receives_
      ABSL_GUARDED_BY(receive_state_mu_);
  std::deque<uint64_t> finished_receive_uuids_
      ABSL_GUARDED_BY(receive_state_mu_);
  size_t max_finished_receives_ ABSL_GUARDED_BY(receive_state_mu_) =
      kMaxFinishedReceives;
  absl::flat_hash_set<uint64_t> live_receive_uuids_
      ABSL_GUARDED_BY(receive_state_mu_);
  uint64_t active_receive_uuid_ ABSL_GUARDED_BY(receive_state_mu_) = 0;
  // Currently staged version available to new readers. Set by
  // CommitActiveLocked; cleared immediately when a new PrepareVersionedReceive
  // claims the buffer.
  std::shared_ptr<const StagedVersion> staged_version_
      ABSL_GUARDED_BY(receive_state_mu_);
  // Count of live StagingReadPins reading host staging (a refcount rather than
  // a bool because concurrent async H2d calls can read the same staged
  // version). New receives wait for this to reach 0 before calling Start().
  int64_t active_read_pins_ ABSL_GUARDED_BY(receive_state_mu_) = 0;
  // Copy of the staged version held by active_read_pins_ (non-null iff
  // active_read_pins_ > 0). Kept for drain-timeout error diagnostics after
  // staged_version_ has been cleared by a waiting PrepareVersionedReceive.
  std::shared_ptr<const StagedVersion> pinned_version_
      ABSL_GUARDED_BY(receive_state_mu_);
};

}  // namespace weight_sync
}  // namespace tpu_raiden

#endif  // THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_WEIGHT_SYNCHRONIZER_BASE_H_

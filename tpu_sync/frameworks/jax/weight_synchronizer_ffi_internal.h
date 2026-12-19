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

#ifndef THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_FRAMEWORKS_JAX_WEIGHT_SYNCHRONIZER_FFI_INTERNAL_H_
#define THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_FRAMEWORKS_JAX_WEIGHT_SYNCHRONIZER_FFI_INTERNAL_H_

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
// The zero-copy FFI includes the internal XLA FFI header, which defines the
// same `xla::ffi` types as the external API header; skip the latter there.
#ifndef TENSORFLOW_COMPILER_XLA_FFI_FFI_H_
#include "xla/ffi/api/ffi.h"
#endif  // TENSORFLOW_COMPILER_XLA_FFI_FFI_H_
#include "xla/stream_executor/stream.h"
#include "tpu_sync/core/tpu_utils.h"
#include "tpu_sync/frameworks/jax/weight_synchronizer_ffi.h"
#include "tpu_sync/weight_sync/delta/segment_format.h"

namespace tpu_raiden {
namespace weight_sync {

extern std::unique_ptr<stream_executor::Stream> g_streams[kMaxShards];
void ClearSharedWsMap();

// Resolves the host control-plane IP reachable from external orchestrator nodes
// (e.g., GKE CPU nodepools). Probes the kernel default route first when
// |use_default_route_probe| is true, then falls back to `eth0` in |host_nics|,
// any physical `kControlPlane` NIC in |host_nics|, and finally |fallback_ip|.
std::string ResolveControlPlaneIp(absl::Span<const HostNicAddress> host_nics,
                                  absl::string_view fallback_ip,
                                  bool use_default_route_probe = true);

// Packs |ip_str| (IPv4 or IPv6) as a 16-byte IPv4-mapped IPv6 / IPv6 address
// into 4 `int32_t` elements at |dst|.
void PackIpToInt32s(absl::string_view ip_str, int32_t* dst);

// Per-chip shard descriptor passed to the init FFIs in `shard_idx_buf`, laid
// out as `[shard_idx, local_slot, submanager_idx, global_shard_idx, numa_0,
// ..., numa_{num_shards-1}]`. Only `shard_idx` is required; the first four
// elements may be truncated (missing ones keep their defaults), and the NUMA
// list is either absent or complete.
struct FfiShardDescriptor {
  int32_t shard_idx = 0;
  int32_t local_slot = -1;
  int32_t submanager_idx = -1;
  int32_t global_shard_idx = -1;
  // NUMA node (socket) of the device in every local slot of the submanager,
  // indexed by local slot; -1 marks an unknown socket. Empty when the caller
  // passed no sockets, which is equivalent to all -1: the synchronizer then
  // binds only the host's first data NIC.
  std::vector<int32_t> slot_numa_nodes;

  // Parses |raw| for a submanager of |num_shards| slots. Fails if |raw| is
  // empty, `shard_idx` is outside [0, kMaxShards), `local_slot`,
  // `submanager_idx`, or `global_shard_idx` is below -1 (absent), |raw| has
  // more than 4 but not exactly `4 + num_shards` elements, or a NUMA node is
  // below -1.
  static absl::StatusOr<FfiShardDescriptor> FromSpan(
      absl::Span<const int32_t> raw, int32_t num_shards);

  // `submanager_idx` if set, else `shard_idx / num_shards` (0 if
  // |num_shards| <= 0).
  int32_t effective_submanager_idx(int32_t num_shards) const;
  // `global_shard_idx` if set, else `shard_idx`.
  int64_t effective_global_shard() const;
  bool has_explicit_global() const { return global_shard_idx >= 0; }
};

// Per-shard endpoint row written by the init FFIs into a buffer of 5, 6, or
// >= 10 `int32_t` elements: [0..3] packed data IP, [4] data port,
// [5] listener port (width >= 6), [6..9] packed control-plane IP (width >= 10).
struct ShardEndpoints {
  std::string data_ip;
  int32_t data_port = 0;
  int32_t listener_port = 0;
  std::string control_ip;

  // Writes the fields that fit in |out|. Fails if |out| has fewer than 5
  // elements.
  absl::Status PackToSpan(absl::Span<int32_t> out) const;
};

// Width, in `int32_t` elements, of the row written by the delta init-and-D2H
// FFI: a `ShardEndpoints` row of width 10 followed by the device's delta
// status.
inline constexpr size_t kDeltaRowWidth = 16;
// Worst `delta::SegmentStatus` over the device's segments (NO_BASE over
// OVERFLOW over OK).
inline constexpr size_t kDeltaRowStatus = 10;
// Number of changed elements summed over the device's segments, as the low
// and high halves of a 64-bit count.
inline constexpr size_t kDeltaRowChangedLow = 11;
inline constexpr size_t kDeltaRowChangedHigh = 12;
// Largest changed-element count of any one of the device's segments,
// saturated at the largest `int32_t`.
inline constexpr size_t kDeltaRowMaxSegmentChanged = 13;
// Number of segments the device wrote. Element 15 is reserved and zero.
inline constexpr size_t kDeltaRowSegments = 14;

// Length of the generations operand of the delta init-and-D2H FFI:
// `[has_base, base_low, base_high, new_low, new_high]`, the halves of the two
// 64-bit generations reinterpreted as `int32_t`.
inline constexpr size_t kDeltaGenerationsLength = 5;

// Delta encoding state of one instance created with patch capacities. The
// instance has one patch layer per delta-encoded weight layer, after all
// weight layers and in their order; a patch layer holds, per local slot, the
// delta segment (see weight_sync/delta/segment_format.h) of that slot's shard
// of the weight layer. Instances with delta state are sender-only and must not
// also be receive targets: transport receives overwrite staging without
// clearing `staged_generation`.
struct FfiDeltaState {
  struct Layer {
    size_t weight_layer;
    size_t patch_layer;
    delta::SegmentLayout layout;
  };
  // What one local slot keeps between rounds. A slot is used by one FFI call
  // at a time; `mu` makes that safe if two calls ever name the same shard.
  struct Slot {
    absl::Mutex mu;
    // Indexed like `layers`. Receives the device bytes of a round so that
    // they can be compared with the staging buffer, which still holds the
    // previous round. Allocated on first use.
    std::vector<std::unique_ptr<uint8_t[]>> scratch ABSL_GUARDED_BY(mu);
    // Indexed like `layers`: the generation of the bytes in the weight
    // layer's staging buffer, if they were put there by a delta D2H that
    // completed.
    std::vector<std::optional<uint64_t>> staged_generation ABSL_GUARDED_BY(mu);
    // Generation of the non-delta (dense) layers in staging, if they were put
    // there by a completed delta D2H and not overwritten by a plain D2H.
    std::optional<uint64_t> dense_staged_generation ABSL_GUARDED_BY(mu);
  };

  // Per-host accumulator for opt-in `RAIDEN_LOG_DENSE_BF16_STATS=1` logging.
  struct DenseBf16RoundStats {
    uint64_t insert_seq = 0;
    uint64_t base_generation = 0;
    bool has_base = false;
    // Cleared if any local slot lacked a dense base or reported a mismatched
    // base generation or layer layout, suppressing stale or mixed-base logs.
    bool valid = true;
    size_t slots_reported = 0;
    int32_t first_shard = std::numeric_limits<int32_t>::max();
    std::vector<bool> reported_slots;
    std::vector<size_t> layer_indices;
    std::vector<uint64_t> sum_changed;
    std::vector<uint64_t> max_shard_changed;
    std::vector<uint64_t> shard_totals;
  };

  // The delta-encoded layers, by ascending weight layer.
  std::vector<Layer> layers;
  // Indexed by weight layer: its position in `layers`, or -1.
  std::vector<int> layer_of_weight_layer;
  // Indexed by local slot.
  std::vector<std::unique_ptr<Slot>> slots;
  // Opt-in per-host dense BF16 diff stats, keyed by new_generation.
  absl::Mutex dense_stats_mu;
  uint64_t next_dense_stats_seq ABSL_GUARDED_BY(dense_stats_mu) = 0;
  absl::flat_hash_map<uint64_t, DenseBf16RoundStats> dense_stats_by_gen
      ABSL_GUARDED_BY(dense_stats_mu);
};

// Owns the `WeightSynchronizerBase` instances behind one family of FFI
// handlers, keyed by `shard_idx`. Shards of the same submanager (same
// submanager index, listener port, and local port) share one instance, which
// avoids re-binding its sockets; each shard is assigned a local slot within
// that instance. Re-initializing a shard with the arguments it was registered
// with returns the same instance and changes nothing; re-initializing it with
// conflicting arguments fails until the registry is cleared. Instances are only
// deleted by `Clear(/*delete_instances=*/true)`.
//
// There are two independent process-wide registries. `Default()` holds the
// instances created by the standard FFI (`init_weight_synchronizer`, `ws_*`),
// which copies between device memory and the instance's host staging buffers
// with StreamExecutor (or `memcpy` without a stream). `ZeroCopy()` holds the
// instances created by the Google-internal zero-copy FFI
// (`raiden_weight_synchronizer_*`), which wraps the XLA device buffers as PJRT
// raw buffers, binds them into the instance (`BindWeights`), and copies through
// those raw buffers. Both create instances with the same parameters; they are
// kept apart because only the zero-copy path binds device buffers and keeps
// per-shard raw-buffer state, and because it is Copybara-stripped from the
// open-source build.
class WeightSynchronizerFfiManager {
 public:
  // Registry of the standard FFI handlers.
  static WeightSynchronizerFfiManager& Default();
  // Registry of the zero-copy FFI handlers.
  static WeightSynchronizerFfiManager& ZeroCopy();

  // |host_nics| lists this host's NICs; it is called when an instance is
  // created (to pick its data NICs) and when endpoints are written (to resolve
  // the control-plane IP).
  explicit WeightSynchronizerFfiManager(
      std::function<std::vector<HostNicAddress>()> host_nics =
          [] { return GetLocalHostNicAddresses(); })
      : host_nics_(std::move(host_nics)) {}

  WeightSynchronizerFfiManager(const WeightSynchronizerFfiManager&) = delete;
  WeightSynchronizerFfiManager& operator=(const WeightSynchronizerFfiManager&) =
      delete;

  // Returns the instance shared by |desc|'s submanager, keyed by
  // `desc.effective_submanager_idx(num_shards)`, |listener_port|, and
  // |local_port|, creating it on first use, and registers `desc.shard_idx` in
  // it at local slot `desc.local_slot` (`shard_idx % num_shards` if absent)
  // with global shard index `desc.effective_global_shard()`. A new instance
  // gets one shard per local slot on `desc.slot_numa_nodes` and binds the data
  // NICs of the known NUMA nodes, or only the host's first data NIC when no
  // node is known (see `RaidenManagerBase::InitTransportServer`).
  //
  // Calling it again with the arguments a shard was registered with returns
  // the same instance and changes nothing. Fails with InvalidArgument if
  // |num_shards| <= 0, `desc.slot_numa_nodes` is neither empty nor
  // |num_shards| long, or `desc.local_slot` >= |num_shards|. Fails with
  // FailedPrecondition, leaving the registry unchanged, if `desc.shard_idx` is
  // registered to another instance or at another slot or global shard index,
  // its slot is taken by another shard, the instance was created with another
  // |num_layers|, |num_shards|, |parallelism|, |slice_byte_sizes|, or
  // (non-empty) `desc.slot_numa_nodes`, or a new instance would derive the
  // same listener or data port as an existing one. Re-initializing with
  // different arguments requires `Clear(/*delete_instances=*/true)` first; a
  // clear that keeps the instances also keeps their ports bound.
  //
  // |patch_capacities| turns on delta encoding. It is empty (off) or has one
  // entry per weight layer: the number of entries of that layer's delta
  // segments, or 0 if the layer is not delta-encoded. All zeros is the same as
  // empty (its length must still equal |num_layers| when non-empty). With delta
  // encoding the instance gets, after its |num_layers| weight layers, one patch
  // layer per delta-encoded layer (see `FfiDeltaState`), and |slice_byte_sizes|
  // and |patch_element_sizes| must each have |num_layers| entries, where
  // |patch_element_sizes| gives the element byte size (1 or 2) of every
  // delta-encoded weight layer. Both capacities and element sizes of
  // delta-encoded layers are creation arguments: an instance created with
  // different values fails with FailedPrecondition as above.
  absl::StatusOr<WeightSynchronizerBase*> GetOrCreateSynchronizer(
      const FfiShardDescriptor& desc, int32_t listener_port, int32_t num_layers,
      int32_t parallelism, const std::vector<size_t>& slice_byte_sizes,
      int32_t local_port, int32_t num_shards,
      absl::Span<const uint32_t> patch_capacities = {},
      absl::Span<const uint32_t> patch_element_sizes = {})
      ABSL_LOCKS_EXCLUDED(mu_);

  // Returns the instance registered for |shard_idx|, or nullptr if none is or
  // |shard_idx| is out of range.
  WeightSynchronizerBase* GetSynchronizerForShard(int32_t shard_idx) const
      ABSL_LOCKS_EXCLUDED(mu_);

  // Returns the delta encoding state of |shard_idx|'s instance, or nullptr if
  // the shard is not registered or its instance was created without patch
  // capacities. The state lives until the registry is cleared via `Clear()`.
  FfiDeltaState* GetDeltaState(int32_t shard_idx) const
      ABSL_LOCKS_EXCLUDED(mu_);

  // Returns true if any registered instance has an active listener.
  bool HasActiveListener() const ABSL_LOCKS_EXCLUDED(mu_);

  // Returns |shard_idx|'s local slot within its instance (0 if unregistered).
  size_t GetLocalSlot(int32_t shard_idx) const ABSL_LOCKS_EXCLUDED(mu_);

  // Packs the endpoints of |shard_idx|'s instance into |out| (see
  // `ShardEndpoints`). The data IP is entry `local_slot % n` of the n local
  // IPs serving |shard_idx|'s local slot (`local_ips_for_shard`), i.e. a NIC
  // on the slot's NUMA node when known. The control-plane IP is resolved only
  // when |out| has room for it, and is the same for every slot of an instance.
  absl::Status WriteShardEndpoints(int32_t shard_idx,
                                   absl::Span<int32_t> out) const;

  // Records one completed multi-H2D shard. Returns true when a full round over
  // max(1, initialized shards, |num_shards|) shards has completed.
  bool RecordMultiH2dCompletion(size_t num_shards);

  // Drops all bookkeeping and unregisters every shard. If |delete_instances|,
  // also deletes the distinct instances that were registered to shards.
  void Clear(bool delete_instances) ABSL_LOCKS_EXCLUDED(mu_);

 private:
  // Selects the instance shared by one submanager, from the
  // `GetOrCreateSynchronizer` arguments that determine its ports. A negative
  // port means "none" and is stored as -1.
  struct InstanceKey {
    int32_t submanager_idx;
    int32_t listener_port;
    int32_t local_port;

    friend bool operator==(const InstanceKey& a, const InstanceKey& b) {
      return a.submanager_idx == b.submanager_idx &&
             a.listener_port == b.listener_port && a.local_port == b.local_port;
    }
    template <typename H>
    friend H AbslHashValue(H h, const InstanceKey& key) {
      return H::combine(std::move(h), key.submanager_idx, key.listener_port,
                        key.local_port);
    }
    template <typename Sink>
    friend void AbslStringify(Sink& sink, const InstanceKey& key) {
      sink.Append(absl::StrCat("{submanager_idx=", key.submanager_idx,
                               ", listener_port=", key.listener_port,
                               ", local_port=", key.local_port, "}"));
    }
  };

  struct SlotAndGlobal {
    size_t slot;
    int64_t global_shard;
  };

  // Creation arguments and registered shards of one instance.
  struct InstanceInfo {
    InstanceKey key;
    int32_t parallelism;
    std::vector<size_t> slice_byte_sizes;
    // NUMA node of every local slot; all -1 if created without NUMA nodes.
    std::vector<int32_t> slot_numa_nodes;
    // Local slot and global shard index of every registered `shard_idx`.
    absl::flat_hash_map<int32_t, SlotAndGlobal> shards;
    // Patch capacity of every weight layer; empty without delta encoding.
    std::vector<uint32_t> patch_capacities;
    // Element size in bytes (1 or 2) for each delta-encoded weight layer (0 for
    // non-delta layers); empty without delta encoding.
    std::vector<uint32_t> patch_element_sizes;
    // Null without delta encoding.
    std::unique_ptr<FfiDeltaState> delta;
  };

  // Fails with FailedPrecondition if registering |desc| with these arguments
  // in the existing instance |ws| would require different creation arguments.
  absl::Status ValidateReuse(
      WeightSynchronizerBase* ws, const FfiShardDescriptor& desc,
      int32_t num_layers, int32_t num_shards, int32_t parallelism,
      const std::vector<size_t>& slice_byte_sizes,
      absl::Span<const uint32_t> patch_capacities,
      absl::Span<const uint32_t> patch_element_sizes) const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);

  mutable absl::Mutex mu_;
  const std::function<std::vector<HostNicAddress>()> host_nics_;
  std::array<WeightSynchronizerBase*, kMaxShards> shard_table_
      ABSL_GUARDED_BY(mu_) = {};
  absl::flat_hash_map<InstanceKey, WeightSynchronizerBase*> ws_map_
      ABSL_GUARDED_BY(mu_);
  absl::flat_hash_map<WeightSynchronizerBase*, InstanceInfo> instances_
      ABSL_GUARDED_BY(mu_);
  std::atomic<size_t> initialized_shards_{0};
  std::atomic<size_t> multi_h2d_completed_shards_{0};
};

#ifndef TENSORFLOW_COMPILER_XLA_FFI_FFI_H_
xla::ffi::Error TriggerWeightSynchronizerInitImpl(
    xla::ffi::AnyBuffer x, xla::ffi::AnyBuffer shard_idx_buf,
    xla::ffi::AnyBuffer slice_byte_sizes_buf, int32_t local_port,
    int32_t parallelism, int32_t num_layers, int32_t listener_port,
    int32_t num_shards, xla::ffi::Result<xla::ffi::AnyBuffer> out);

xla::ffi::Error TriggerWeightSynchronizerInitAndD2hHelper(
    xla::ffi::AnyBuffer shard_idx_buf, xla::ffi::AnyBuffer slice_byte_sizes_buf,
    absl::Span<const xla::ffi::AnyBuffer> jax_arrays, int32_t local_port,
    int32_t parallelism, int32_t num_layers, int32_t listener_port,
    int32_t num_shards, xla::ffi::Result<xla::ffi::AnyBuffer> out);

// As TriggerWeightSynchronizerInitAndD2hHelper(), with delta encoding.
//
// |patch_capacities_buf| holds one `int32_t` per weight layer (see
// `GetOrCreateSynchronizer`), and |jax_arrays| must hold every weight layer.
// |generations_buf| holds `kDeltaGenerationsLength` `int32_t` elements naming
// the non-zero transfer uuid (`new_generation`) that sends the weights in
// |jax_arrays| and, optionally, the non-zero transfer uuid (`base_generation`)
// that every receiver last completed (0 is reserved on receivers for "unknown
// staging generation"). Returns InvalidArgument if `new_generation` is 0, if
// `base_generation` is set and 0, or if `base_generation == new_generation`.
//
// For each delta-encoded layer, compares the device bytes with the staging
// buffer and writes a delta segment into the shard's slot of the patch layer.
// The segment has status NO_BASE unless a base generation is given and equals
// the generation the staging buffer was left with by the previous delta D2H
// of this shard. Whatever the status, the staging buffers hold the new weights
// afterwards. |out| must have at least `kDeltaRowWidth` `int32_t` elements and
// receives the endpoints and the delta status of the device.
xla::ffi::Error TriggerWeightSynchronizerInitAndD2hDeltaHelper(
    xla::ffi::AnyBuffer shard_idx_buf, xla::ffi::AnyBuffer slice_byte_sizes_buf,
    xla::ffi::AnyBuffer patch_capacities_buf,
    xla::ffi::AnyBuffer generations_buf,
    absl::Span<const xla::ffi::AnyBuffer> jax_arrays, int32_t local_port,
    int32_t parallelism, int32_t num_layers, int32_t listener_port,
    int32_t num_shards, xla::ffi::Result<xla::ffi::AnyBuffer> out);

xla::ffi::Error TriggerMultiH2DImpl(xla::ffi::AnyBuffer shard_idx_buf,
                                    xla::ffi::RemainingRets rets);

xla::ffi::Error TriggerD2HImpl(xla::ffi::AnyBuffer anchor,
                               xla::ffi::AnyBuffer shard_idx_buf,
                               int32_t layer_idx,
                               xla::ffi::Result<xla::ffi::AnyBuffer> out);

xla::ffi::Error TriggerMultiD2HImpl(xla::ffi::AnyBuffer shard_idx_buf,
                                    xla::ffi::AnyBuffer start_layer_idx_buf,
                                    xla::ffi::RemainingArgs jax_arrays,
                                    xla::ffi::Result<xla::ffi::AnyBuffer> out);
#endif  // TENSORFLOW_COMPILER_XLA_FFI_FFI_H_

}  // namespace weight_sync
}  // namespace tpu_raiden

#endif  // THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_FRAMEWORKS_JAX_WEIGHT_SYNCHRONIZER_FFI_INTERNAL_H_

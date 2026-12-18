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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/operators.h>  // IWYU pragma: keep
#include <nanobind/stl/optional.h>  // IWYU pragma: keep
#include <nanobind/stl/pair.h>  // IWYU pragma: keep
#include <nanobind/stl/shared_ptr.h>  // IWYU pragma: keep
#include <nanobind/stl/string.h>  // IWYU pragma: keep
#include <nanobind/stl/string_view.h>  // IWYU pragma: keep
#include <nanobind/stl/tuple.h>  // IWYU pragma: keep
#include <nanobind/stl/unique_ptr.h>  // IWYU pragma: keep
#include <nanobind/stl/vector.h>  // IWYU pragma: keep
#include "xla/future.h"
#include "xla/pjrt/status_casters.h"
#include "tpu_sync/core/raiden_future.h"
#include "tpu_sync/core/raw_transfer_core.h"
#include "tpu_sync/frameworks/jax/kv_cache_manager.h"
#include "tpu_sync/frameworks/jax/nb_statusor.h"  // IWYU pragma: keep
#include "tpu_sync/frameworks/jax/raw_transfer_internal.h"
#include "tpu_sync/frameworks/jax/weight_synchronizer.h"
#include "tpu_sync/frameworks/jax/weight_transfer_engine_bindings.h"
#include "tpu_sync/kv_cache_offload/backends/backend.h"
#include "tpu_sync/kv_cache_offload/kv_cache_store.h"
#include "tpu_sync/kv_cache_offload/kv_cache_store_backend_factory.h"
#include "tpu_sync/kv_cache_offload/kv_cache_store_wrapper.h"
#include "tpu_sync/solutions/mooncake/jax/mooncake_provider_bindings.h"
#include "tpu_sync/solutions/mooncake/mooncake_provider.h"
#include "tpu_sync/telemetry/python/telemetry_binding.h"
#include "tpu_sync/weight_sync/weight_synchronizer_base.h"

namespace nb = nanobind;

using ::tpu_raiden::jax::WeightSynchronizer;

namespace tpu_raiden {
namespace kv_cache {
namespace {

std::vector<std::string> ToStdStringVector(
    const std::vector<nb::bytes>& bytes_vec) {
  std::vector<std::string> str_vec;
  str_vec.reserve(bytes_vec.size());
  for (const auto& b : bytes_vec) {
    str_vec.push_back(std::string(b.c_str(), b.size()));
  }
  return str_vec;
}

}  // namespace
}  // namespace kv_cache
}  // namespace tpu_raiden

using ::tpu_raiden::kv_cache::ToStdStringVector;

// Mooncake dlopen()s this extension to serve the handles that its
// mooncake_provider submodule exports, so the entry point is defined here, in
// the extension's own sources; marked weak so binaries statically linking both
// _tpu_raiden_jax and _tpu_raiden_torch merge the identical definitions
// cleanly. See tpu_sync/solutions/mooncake/mooncake_provider.h.
extern "C" __attribute__((weak)) int mc_tpu_buffer_provider_get(
    raiden::mooncake::ProviderTable* out) {
  return raiden::mooncake::GetProviderTable(out);
}

NB_MODULE(_tpu_raiden_jax, m) {
  // =========================================================================
  // 1. Bind KVCacheManager
  // =========================================================================

  // Bind the new Future class as RaidenFuture to maintain duck-typing
  // compatibility.
  nb::class_<tpu_raiden::RaidenFuture>(m, "RaidenFuture")
      .def("Await",
           [](tpu_raiden::RaidenFuture& self) {
             nb::gil_scoped_release release;
             absl::Status status = self.Await();
             if (!status.ok()) {
               throw std::runtime_error("Async copy failed: " +
                                        std::string(status.message()));
             }
           })
      .def("wait",
           [](tpu_raiden::RaidenFuture& self) {
             nb::gil_scoped_release release;
             absl::Status status = self.Await();
             if (!status.ok()) {
               throw std::runtime_error("Async copy failed: " +
                                        std::string(status.message()));
             }
           })
      .def("IsReady", &tpu_raiden::RaidenFuture::IsReady)
      .def("is_ready", &tpu_raiden::RaidenFuture::IsReady);

  nb::class_<tpu_raiden::kv_cache::backends::ParallelismConfig>(
      m, "ParallelismConfig")
      .def(nb::init<>())
      .def_rw("tp_rank",
              &tpu_raiden::kv_cache::backends::ParallelismConfig::tp_rank)
      .def_rw("tp_size",
              &tpu_raiden::kv_cache::backends::ParallelismConfig::tp_size)
      .def_rw("pcp_rank",
              &tpu_raiden::kv_cache::backends::ParallelismConfig::pcp_rank)
      .def_rw("pcp_size",
              &tpu_raiden::kv_cache::backends::ParallelismConfig::pcp_size)
      .def_rw("pp_rank",
              &tpu_raiden::kv_cache::backends::ParallelismConfig::pp_rank)
      .def_rw("pp_size",
              &tpu_raiden::kv_cache::backends::ParallelismConfig::pp_size);

  nb::class_<tpu_raiden::kv_cache::BackendConfig>(m, "BackendConfig")
      .def(nb::init<>())
      .def_rw("type", &tpu_raiden::kv_cache::BackendConfig::type)
      .def_rw(
          "dynamically_loaded_backend_path",
          &tpu_raiden::kv_cache::BackendConfig::dynamically_loaded_backend_path)
      .def_rw("parallelism", &tpu_raiden::kv_cache::BackendConfig::parallelism)
      .def("set_property", &tpu_raiden::kv_cache::BackendConfig::SetProperty)
      .def("get_property", &tpu_raiden::kv_cache::BackendConfig::GetProperty,
           nb::arg("key"), nb::arg("default_value") = "");

  // =========================================================================
  // 1. Bind KVCacheManager
  // =========================================================================
  nb::class_<tpu_raiden::kv_cache::jax::KVCacheManager>(m, "KVCacheManager")
      .def(nb::new_(xla::ValueOrThrowWrapper(
               static_cast<absl::StatusOr<std::unique_ptr<
                   tpu_raiden::kv_cache::jax::KVCacheManager>> (&)(
                   nb::list, std::optional<int>, std::optional<int>, bool, int,
                   int, std::optional<std::string>, std::optional<std::string>,
                   int64_t, bool)>(
                   tpu_raiden::kv_cache::jax::KVCacheManager::Create))),
           nb::arg("device_arrays"), nb::arg("local_port") = nb::none(),
           nb::arg("host_blocks_to_allocate") = nb::none(),
           nb::arg("unsafe_skip_buffer_lock") = false,
           nb::arg("parallelism") = 1, nb::arg("raiden_worker_port") = 0,
           nb::arg("raiden_controller_address") = nb::none(),
           nb::arg("worker_id") = nb::none(), nb::arg("node_id") = 0,
           nb::arg("enable_shm") = false)
      .def(nb::new_(xla::ValueOrThrowWrapper(
               tpu_raiden::kv_cache::jax::KVCacheManager::CreateWithNodeId)),
           nb::arg("kv_caches"), nb::arg("node_id") = 0,
           nb::arg("local_control_port"), nb::arg("max_blocks"),
           nb::arg("num_slots"), nb::arg("timeout_s") = 120.0,
           nb::arg("unsafe_skip_buffer_lock") = true,
           nb::arg("parallelism") = 4, nb::arg("raiden_worker_port") = 0,
           nb::arg("raiden_controller_address") = nb::none(),
           nb::arg("worker_id") = nb::none(), nb::arg("enable_shm") = false)

      // Use lambdas to wrap the returned raiden::PjRtCopyFuture into
      // KVCacheManagerFuture
      .def(
          "h2d",
          [](tpu_raiden::kv_cache::jax::KVCacheManager& self,
             const std::vector<int64_t>& src_offsets,
             const std::vector<int64_t>& dst_offsets,
             const std::vector<int64_t>& copy_sizes)
              -> absl::StatusOr<tpu_raiden::RaidenFuture> {
            auto res = self.H2d(src_offsets, dst_offsets, copy_sizes);
            if (!res.ok()) return res.status();
            return tpu_raiden::RaidenFuture{std::move(res.value())};
          },
          nb::arg("src_offsets_major_dim") = nb::list(),
          nb::arg("dst_offsets_major_dim") = nb::list(),
          nb::arg("copy_sizes_major_dim") = nb::list())

      .def(
          "d2h",
          [](tpu_raiden::kv_cache::jax::KVCacheManager& self,
             const std::vector<int64_t>& src_offsets,
             const std::vector<int64_t>& dst_offsets,
             const std::vector<int64_t>& copy_sizes)
              -> absl::StatusOr<tpu_raiden::RaidenFuture> {
            auto res = self.D2h(src_offsets, dst_offsets, copy_sizes);
            if (!res.ok()) return res.status();
            return tpu_raiden::RaidenFuture{std::move(res.value())};
          },
          nb::arg("src_offsets_major_dim") = nb::list(),
          nb::arg("dst_offsets_major_dim") = nb::list(),
          nb::arg("copy_sizes_major_dim") = nb::list())

      // Transfers `host_block_ids.size()` blocks across all layers between a
      // pre-packed HBM `jax.Array` (`[bucket_blocks, num_layers, ...]`) and
      // Host DRAM slots in a single bulk PJRT DMA per TPU shard. Used by the
      // Python HBM-staging path (`api/jax/kv_cache_manager.py`) to avoid
      // `num_blocks * num_layers` fragmented PCIe DMAs.
      .def(
          "copy_packed",
          [](tpu_raiden::kv_cache::jax::KVCacheManager& self,
             const nb::object& packed_array,
             const std::vector<int64_t>& host_block_ids, bool device_to_host,
             bool unsafe_skip_buffer_lock)
              -> absl::StatusOr<tpu_raiden::RaidenFuture> {
            ABSL_ASSIGN_OR_RETURN(
                raiden::PjRtCopyFuture cf,
                self.CopyPacked(packed_array, host_block_ids, device_to_host,
                                unsafe_skip_buffer_lock));
            return tpu_raiden::RaidenFuture{std::move(cf)};
          },
          nb::arg("packed_array"), nb::arg("host_block_ids"),
          nb::arg("device_to_host"),
          nb::arg("unsafe_skip_buffer_lock") = false)

      .def(
          "d2h_auto_allocate",
          xla::ValueOrThrowWrapper(
              [](tpu_raiden::kv_cache::jax::KVCacheManager& self,
                 const std::vector<int64_t>& src_offsets,
                 const std::vector<int64_t>& copy_sizes)
                  -> absl::StatusOr<
                      std::pair<std::vector<int>, tpu_raiden::RaidenFuture>> {
                auto res = self.D2hAutoAllocate(src_offsets, copy_sizes);
                if (!res.ok()) return res.status();
                return std::make_pair(
                    res.value().first,
                    tpu_raiden::RaidenFuture{std::move(res.value().second)});
              }),
          nb::arg("src_offsets_major_dim") = nb::list(),
          nb::arg("copy_sizes_major_dim") = nb::list())

      .def(
          "h2h_write",
          [](tpu_raiden::kv_cache::jax::KVCacheManager& self, std::string peer,
             const std::vector<int>& src_block_ids)
              -> absl::StatusOr<
                  std::pair<std::vector<int>, tpu_raiden::RaidenFuture>> {
            auto res = self.H2hWrite(peer, src_block_ids);
            if (!res.ok()) return res.status();
            return std::make_pair(
                res.value().first,
                tpu_raiden::RaidenFuture{std::move(res.value().second)});
          },
          nb::arg("peer"), nb::arg("src_block_ids"))

      .def(
          "h2h_read",
          [](tpu_raiden::kv_cache::jax::KVCacheManager& self, std::string peer,
             const std::vector<int>& src_block_ids)
              -> absl::StatusOr<
                  std::pair<std::vector<int>, tpu_raiden::RaidenFuture>> {
            auto res = self.H2hRead(peer, src_block_ids);
            if (!res.ok()) return res.status();
            return std::make_pair(
                res.value().first,
                tpu_raiden::RaidenFuture{std::move(res.value().second)});
          },
          nb::arg("peer"), nb::arg("src_block_ids"))

      .def("local_port", &tpu_raiden::kv_cache::jax::KVCacheManager::local_port)
      .def("get_raiden_worker_port",
           &tpu_raiden::kv_cache::jax::KVCacheManager::GetRaidenWorkerPort)
      .def(
          "read_host_memory",
          [](const tpu_raiden::kv_cache::jax::KVCacheManager& self,
             size_t layer_idx, size_t shard_idx,
             size_t num_floats) -> nb::list {
            absl::StatusOr<absl::Span<const uint8_t>> host_buffer =
                self.GetHostBuffer(layer_idx, shard_idx);
            nb::list lst;
            // Python contract: any unavailable host buffer (bad index or no
            // buffer) is returned as an empty list, never raised.
            if (!host_buffer.ok()) return lst;
            const size_t count =
                std::min(num_floats, host_buffer->size() / sizeof(float));
            const uint8_t* ptr = host_buffer->data();
            for (size_t i = 0; i < count; ++i) {
              float val = 0.0f;
              std::memcpy(&val, ptr + i * sizeof(float), sizeof(float));
              lst.append(val);
            }
            return lst;
          },
          nb::arg("layer_idx"), nb::arg("shard_idx"), nb::arg("num_floats"))
      .def_prop_ro("num_layers",
                   &tpu_raiden::kv_cache::jax::KVCacheManager::num_layers)
      .def_prop_ro("num_shards",
                   &tpu_raiden::kv_cache::jax::KVCacheManager::num_shards)
      .def_prop_ro("slice_byte_size",
                   &tpu_raiden::kv_cache::jax::KVCacheManager::slice_byte_size)
      .def_prop_ro("num_block_arrays",
                   &tpu_raiden::kv_cache::jax::KVCacheManager::num_block_arrays)
      .def("block_bytes",
           &tpu_raiden::kv_cache::jax::KVCacheManager::block_bytes,
           nb::arg("block_array_idx"))
      .def_prop_ro(
          "local_control_port",
          &tpu_raiden::kv_cache::jax::KVCacheManager::local_control_port)
      .def("get_local_endpoints",
           [](const tpu_raiden::kv_cache::jax::KVCacheManager& self) {
             auto eps = self.get_local_endpoints();
             nb::list py_eps;
             for (const auto& ep : eps) {
               nb::dict d;
               d["endpoint"] = ep.endpoint;
               d["shards"] = ep.shards;
               d["peregrine_endpoint"] = ep.peregrine_endpoint;
               py_eps.append(d);
             }
             return py_eps;
           })
      .def("notify_for_read",
           &tpu_raiden::kv_cache::jax::KVCacheManager::NotifyForRead,
           nb::arg("req_id"), nb::arg("uuid"), nb::arg("block_ids"))
      .def(
          "start_read",
          [](tpu_raiden::kv_cache::jax::KVCacheManager& self,
             const std::string& req_id, uint64_t uuid,
             nb::object remote_endpoint,
             const std::vector<int64_t>& remote_block_ids,
             const std::vector<int64_t>& local_block_ids, int parallelism,
             std::optional<std::vector<int64_t>> local_host_block_ids) {
            if (nb::isinstance<nb::str>(remote_endpoint)) {
              self.StartRead(req_id, uuid,
                             nb::cast<std::string>(remote_endpoint),
                             remote_block_ids, local_block_ids, parallelism,
                             local_host_block_ids);
            } else if (nb::isinstance<nb::list>(remote_endpoint)) {
              std::vector<tpu_raiden::RaidenTransferEndpoint> descriptors;
              nb::list ep_list = nb::cast<nb::list>(remote_endpoint);
              for (size_t i = 0; i < ep_list.size(); ++i) {
                nb::dict d = nb::cast<nb::dict>(ep_list[i]);
                tpu_raiden::RaidenTransferEndpoint desc;
                desc.endpoint = nb::cast<std::string>(d["endpoint"]);
                desc.shards = nb::cast<std::vector<int64_t>>(d["shards"]);
                descriptors.push_back(std::move(desc));
              }
              self.StartRead(req_id, uuid, descriptors, remote_block_ids,
                             local_block_ids, parallelism,
                             local_host_block_ids);
            } else {
              throw std::runtime_error(
                  "remote_endpoint must be str or list of dicts");
            }
          },
          nb::arg("req_id"), nb::arg("uuid"), nb::arg("remote_endpoint"),
          nb::arg("remote_block_ids"), nb::arg("local_block_ids"),
          nb::arg("parallelism") = 1,
          nb::arg("local_host_block_ids") = nb::none())
      .def("complete_read",
           [](tpu_raiden::kv_cache::jax::KVCacheManager& self) {
             auto [done_sending, done_recving, failed_recving] =
                 self.CompleteReadRaw();
             return nb::make_tuple(done_sending, done_recving, failed_recving);
           })
      .def("unlock_blocks",
           &tpu_raiden::kv_cache::jax::KVCacheManager::UnlockBlocks,
           nb::arg("block_ids"))
      // Reserves and locks `num_blocks` Host DRAM staging slots across all NUMA
      // sub-managers without launching a per-layer DMA, so Python's HBM-staged
      // `d2h_auto_allocate` can gather blocks in HBM first and transfer them
      // via `copy_packed`.
      .def("allocate_blocks",
           &tpu_raiden::kv_cache::jax::KVCacheManager::AllocateBlocks,
           nb::arg("num_blocks"))
      .def("dump_metrics_to_string",
           &tpu_raiden::kv_cache::jax::KVCacheManager::DumpMetricsToString)
      .def(
          "register_kv_backends",
          [](tpu_raiden::kv_cache::jax::KVCacheManager& self,
             const std::vector<tpu_raiden::kv_cache::BackendConfig>& configs) {
            self.RegisterKVBackends(configs);
          },
          nb::arg("configs"), "Registers optional backends on this worker.");

  // =========================================================================
  // 2. Bind WeightSynchronizer
  // =========================================================================
  nb::class_<WeightSynchronizer>(m, "WeightSynchronizer")
      .def(nb::new_(xla::ValueOrThrowWrapper(WeightSynchronizer::Create)),
           nb::arg("jax_arrays"), nb::arg("local_port") = nb::none(),
           nb::arg("parallelism") = 1,
           nb::arg("unsafe_skip_buffer_lock") = false,
           nb::arg("listener_port") = nb::none(),
           nb::arg("bind_ip") = nb::none(), nb::arg("auto_h2d") = false,
           nb::arg("global_shard_indices") = nb::none())

      // Each element of `delta_layers` describes one delta-encoded weight
      // layer: (weight_layer_idx, patch_capacity, global_dimensions,
      // sender_shards_per_dimension, shard_starts, shard_sizes), the last two
      // with one entry per local shard.
      .def_static(
          "create_with_delta",
          [](nb::list jax_arrays,
             const std::vector<std::tuple<
                 size_t, uint32_t, std::vector<int64_t>, std::vector<int64_t>,
                 std::vector<std::vector<int64_t>>,
                 std::vector<std::vector<int64_t>>>>& delta_layers,
             std::optional<int> local_port, int parallelism,
             bool unsafe_skip_buffer_lock, std::optional<int> listener_port,
             std::optional<std::string> bind_ip, bool auto_h2d,
             std::optional<std::vector<int64_t>> global_shard_indices) {
            tpu_raiden::weight_sync::DeltaSyncOptions delta;
            delta.layers.reserve(delta_layers.size());
            for (const auto& [weight_layer_idx, patch_capacity,
                              global_dimensions, sender_shards, shard_starts,
                              shard_sizes] : delta_layers) {
              if (shard_starts.size() != shard_sizes.size()) {
                throw std::invalid_argument(absl::StrCat(
                    "delta layer ", weight_layer_idx, ": shard_starts count (",
                    shard_starts.size(), ") != shard_sizes count (",
                    shard_sizes.size(), ")"));
              }
              tpu_raiden::weight_sync::DeltaLayerOptions layer;
              layer.weight_layer_idx = weight_layer_idx;
              layer.patch_capacity = patch_capacity;
              layer.global_dimensions = global_dimensions;
              layer.sender_shards_per_dimension = sender_shards;
              layer.shard_boxes.reserve(shard_starts.size());
              for (size_t i = 0; i < shard_starts.size(); ++i) {
                layer.shard_boxes.push_back(
                    {.start = shard_starts[i], .size = shard_sizes[i]});
              }
              delta.layers.push_back(std::move(layer));
            }
            return xla::ValueOrThrow(WeightSynchronizer::CreateWithDelta(
                jax_arrays, delta, local_port, parallelism,
                unsafe_skip_buffer_lock, listener_port, std::move(bind_ip),
                auto_h2d, std::move(global_shard_indices)));
          },
          nb::arg("jax_arrays"), nb::arg("delta_layers"),
          nb::arg("local_port") = nb::none(), nb::arg("parallelism") = 1,
          nb::arg("unsafe_skip_buffer_lock") = false,
          nb::arg("listener_port") = nb::none(),
          nb::arg("bind_ip") = nb::none(), nb::arg("auto_h2d") = false,
          nb::arg("global_shard_indices") = nb::none())
      // Returns (patch_layer_idx, weight_layer_idx, patch_capacity,
      // segment_words, segments_per_shard) per patch layer.
      .def("delta_patch_layers",
           [](const WeightSynchronizer& self) {
             std::vector<tpu_raiden::weight_sync::DeltaPatchLayerInfo> infos =
                 self.delta_patch_layers();
             std::vector<std::tuple<size_t, size_t, uint32_t, uint64_t,
                                    std::vector<size_t>>>
                 result;
             result.reserve(infos.size());
             for (const tpu_raiden::weight_sync::DeltaPatchLayerInfo& info :
                  infos) {
               result.emplace_back(info.patch_layer_idx, info.weight_layer_idx,
                                   info.patch_capacity, info.segment_words,
                                   info.segments_per_shard);
             }
             return result;
           })
      .def("staging_generation", &WeightSynchronizer::StagingGeneration,
           nb::arg("layer_idx"))

      .def("test_only_set_bandwidth_limit",
           &WeightSynchronizer::test_only_set_bandwidth_limit,
           nb::arg("test_only_simulated_egress_gbps") = 0.0,
           nb::arg("test_only_simulated_ingress_gbps") = 0.0)

      .def_static(
          "test_only_create_cpu_instance",
          [](size_t num_layers, size_t num_shards, size_t slice_byte_size,
             std::optional<int> local_port, int parallelism,
             std::optional<int> listener_port,
             std::optional<std::string> bind_ip, bool auto_h2d,
             std::optional<std::vector<int64_t>> global_shard_indices,
             double test_only_simulated_egress_gbps,
             double test_only_simulated_ingress_gbps) {
            return xla::ValueOrThrow(
                WeightSynchronizer::test_only_create_cpu_instance(
                    num_layers, num_shards, slice_byte_size, local_port,
                    parallelism, listener_port, bind_ip, auto_h2d,
                    global_shard_indices, test_only_simulated_egress_gbps,
                    test_only_simulated_ingress_gbps));
          },
          nb::arg("num_layers"), nb::arg("num_shards"),
          nb::arg("slice_byte_size"), nb::arg("local_port") = nb::none(),
          nb::arg("parallelism") = 1, nb::arg("listener_port") = nb::none(),
          nb::arg("bind_ip") = nb::none(), nb::arg("auto_h2d") = false,
          nb::arg("global_shard_indices") = nb::none(),
          nb::arg("test_only_simulated_egress_gbps") = 0.0,
          nb::arg("test_only_simulated_ingress_gbps") = 0.0)

      .def_static(
          "test_only_create_cpu_instance",
          [](size_t num_layers, size_t num_shards,
             std::vector<size_t> slice_byte_sizes,
             std::optional<int> local_port, int parallelism,
             std::optional<int> listener_port,
             std::optional<std::string> bind_ip, bool auto_h2d,
             std::optional<std::vector<int64_t>> global_shard_indices,
             double test_only_simulated_egress_gbps,
             double test_only_simulated_ingress_gbps) {
            return xla::ValueOrThrow(
                WeightSynchronizer::test_only_create_cpu_instance(
                    num_layers, num_shards, std::move(slice_byte_sizes),
                    local_port, parallelism, listener_port, bind_ip, auto_h2d,
                    global_shard_indices, test_only_simulated_egress_gbps,
                    test_only_simulated_ingress_gbps));
          },
          nb::arg("num_layers"), nb::arg("num_shards"),
          nb::arg("slice_byte_size"), nb::arg("local_port") = nb::none(),
          nb::arg("parallelism") = 1, nb::arg("listener_port") = nb::none(),
          nb::arg("bind_ip") = nb::none(), nb::arg("auto_h2d") = false,
          nb::arg("global_shard_indices") = nb::none(),
          nb::arg("test_only_simulated_egress_gbps") = 0.0,
          nb::arg("test_only_simulated_ingress_gbps") = 0.0)

      .def(
          "D2h",
          [](WeightSynchronizer& self) {
            auto status_or_future = self.D2h();
            if (!status_or_future.ok()) {
              throw std::runtime_error(
                  "Weight sync D2H failed: " +
                  std::string(status_or_future.status().message()));
            }
            absl::Status status = status_or_future.value().Await();
            if (!status.ok()) {
              throw std::runtime_error("Weight sync D2H copy failed: " +
                                       std::string(status.message()));
            }
          },
          nb::call_guard<nb::gil_scoped_release>())
      .def(
          "H2d",
          [](WeightSynchronizer& self, std::optional<uint64_t> uuid) {
            absl::StatusOr<raiden::PjRtCopyFuture> future =
                self.H2d(uuid.value_or(0));
            if (!future.ok()) {
              throw std::runtime_error(absl::StrCat("Weight sync H2D failed: ",
                                                    future.status().message()));
            }
            absl::Status status = future->Await();
            if (!status.ok()) {
              throw std::runtime_error(absl::StrCat(
                  "Weight sync H2D copy failed: ", status.message()));
            }
          },
          nb::call_guard<nb::gil_scoped_release>(),
          nb::arg("uuid") = nb::none())
      .def(
          "wait_for_transfer_completion",
          [](WeightSynchronizer& self, std::optional<uint64_t> uuid) {
            absl::Status status =
                self.WaitForTransferCompletion(uuid.value_or(0));
            if (!status.ok()) {
              throw std::runtime_error("WaitForTransferCompletion failed: " +
                                       std::string(status.message()));
            }
          },
          nb::call_guard<nb::gil_scoped_release>(),
          nb::arg("uuid") = nb::none())
      .def(
          "set_skip_tiling",
          [](WeightSynchronizer& self, bool skip_all) {
            self.SetSkipTiling(skip_all);
          },
          nb::arg("skip_all"))
      .def(
          "set_skip_tiling",
          [](WeightSynchronizer& self, const std::vector<bool>& skip_tiling) {
            self.SetSkipTiling(skip_tiling);
          },
          nb::arg("skip_tiling"))
      .def(
          "bind_weights",
          [](WeightSynchronizer& self, nb::list jax_arrays) {
            absl::Status status = self.BindWeights(jax_arrays);
            if (!status.ok()) {
              throw std::runtime_error("Bind weights failed: " +
                                       std::string(status.message()));
            }
          },
          nb::arg("jax_arrays"))
      .def(
          "unbind_weights",
          [](WeightSynchronizer& self) { self.UnbindWeights(); },
          nb::call_guard<nb::gil_scoped_release>())

      .def(
          "get_host_buffer",
          [](WeightSynchronizer& self, size_t layer_idx, size_t shard_idx) {
            xla::Future<absl::Span<uint8_t>> future =
                self.GetHostBufferWithLocalIndex(layer_idx, shard_idx);
            absl::Span<uint8_t> host_buffer;
            {
              nb::gil_scoped_release release;
              host_buffer = xla::ValueOrThrow(std::move(future).Await());
            }
            size_t shape[1] = {host_buffer.size()};
            return nb::ndarray<uint8_t, nb::numpy, nb::c_contig>(
                host_buffer.data(), 1, shape, nb::find(&self));
          },
          nb::arg("layer_idx") = 0, nb::arg("shard_idx") = 0)
      .def_prop_ro("local_port", &WeightSynchronizer::local_port)
      .def_prop_ro("listener_port", &WeightSynchronizer::listener_port)
      .def_prop_ro("is_listener_active",
                   &WeightSynchronizer::is_listener_active)
      .def("get_local_endpoints",
           [](const WeightSynchronizer& self) {
             auto eps = self.get_local_endpoints();
             nb::list py_eps;
             for (const auto& ep : eps) {
               nb::dict d;
               d["endpoint"] = ep.endpoint;
               d["shards"] = ep.shards;
               py_eps.append(d);
             }
             return py_eps;
           })
      .def_prop_ro("num_layers", &WeightSynchronizer::num_layers)
      .def_prop_ro("num_weight_layers", &WeightSynchronizer::num_weight_layers)
      .def_prop_ro("num_shards", &WeightSynchronizer::num_shards)
      .def_prop_ro("slice_byte_size", &WeightSynchronizer::slice_byte_size)
      .def("get_metrics", &WeightSynchronizer::GetMetrics)
      .def("reset_metrics", &WeightSynchronizer::ResetMetrics);

  nb::class_<tpu_raiden::weight_sync::WeightSyncMetrics>(m, "WeightSyncMetrics")
      .def_ro("last_d2h_time_ms",
              &tpu_raiden::weight_sync::WeightSyncMetrics::last_d2h_time_ms)
      .def_ro("last_h2d_time_ms",
              &tpu_raiden::weight_sync::WeightSyncMetrics::last_h2d_time_ms)
      .def_ro("last_h2h_time_ms",
              &tpu_raiden::weight_sync::WeightSyncMetrics::last_h2h_time_ms)
      .def_ro("last_staging_time_ms",
              &tpu_raiden::weight_sync::WeightSyncMetrics::last_staging_time_ms)
      .def_ro("last_tiling_time_ms",
              &tpu_raiden::weight_sync::WeightSyncMetrics::last_tiling_time_ms)
      .def_ro(
          "last_detiling_time_ms",
          &tpu_raiden::weight_sync::WeightSyncMetrics::last_detiling_time_ms)
      .def_ro("last_total_push_resharded_time_ms",
              &tpu_raiden::weight_sync::WeightSyncMetrics::
                  last_total_push_resharded_time_ms)
      .def_ro("last_d2h_bytes",
              &tpu_raiden::weight_sync::WeightSyncMetrics::last_d2h_bytes)
      .def_ro("last_h2d_bytes",
              &tpu_raiden::weight_sync::WeightSyncMetrics::last_h2d_bytes)
      .def_ro("last_h2h_bytes",
              &tpu_raiden::weight_sync::WeightSyncMetrics::last_h2h_bytes)
      .def_ro("last_tiled_bytes",
              &tpu_raiden::weight_sync::WeightSyncMetrics::last_tiled_bytes)
      .def_ro("last_detiled_bytes",
              &tpu_raiden::weight_sync::WeightSyncMetrics::last_detiled_bytes)
      .def_ro("total_d2h_time_ms",
              &tpu_raiden::weight_sync::WeightSyncMetrics::total_d2h_time_ms)
      .def_ro("total_h2d_time_ms",
              &tpu_raiden::weight_sync::WeightSyncMetrics::total_h2d_time_ms)
      .def_ro("total_h2h_time_ms",
              &tpu_raiden::weight_sync::WeightSyncMetrics::total_h2h_time_ms)
      .def_ro(
          "total_staging_time_ms",
          &tpu_raiden::weight_sync::WeightSyncMetrics::total_staging_time_ms)
      .def_ro("total_tiling_time_ms",
              &tpu_raiden::weight_sync::WeightSyncMetrics::total_tiling_time_ms)
      .def_ro(
          "total_detiling_time_ms",
          &tpu_raiden::weight_sync::WeightSyncMetrics::total_detiling_time_ms)
      .def_ro("total_push_resharded_time_ms",
              &tpu_raiden::weight_sync::WeightSyncMetrics::
                  total_push_resharded_time_ms)
      .def_ro("total_d2h_bytes",
              &tpu_raiden::weight_sync::WeightSyncMetrics::total_d2h_bytes)
      .def_ro("total_h2d_bytes",
              &tpu_raiden::weight_sync::WeightSyncMetrics::total_h2d_bytes)
      .def_ro("total_h2h_bytes",
              &tpu_raiden::weight_sync::WeightSyncMetrics::total_h2h_bytes)
      .def_ro("total_tiled_bytes",
              &tpu_raiden::weight_sync::WeightSyncMetrics::total_tiled_bytes)
      .def_ro("total_detiled_bytes",
              &tpu_raiden::weight_sync::WeightSyncMetrics::total_detiled_bytes)
      .def_ro("d2h_call_count",
              &tpu_raiden::weight_sync::WeightSyncMetrics::d2h_call_count)
      .def_ro("push_resharded_call_count",
              &tpu_raiden::weight_sync::WeightSyncMetrics::
                  push_resharded_call_count)
      .def_ro("last_delta_applied_elements",
              &tpu_raiden::weight_sync::WeightSyncMetrics::
                  last_delta_applied_elements)
      .def_ro(
          "last_delta_validate_ms",
          &tpu_raiden::weight_sync::WeightSyncMetrics::last_delta_validate_ms)
      .def_ro("last_delta_apply_ms",
              &tpu_raiden::weight_sync::WeightSyncMetrics::last_delta_apply_ms)
      .def_ro("last_delta_h2d_ms",
              &tpu_raiden::weight_sync::WeightSyncMetrics::last_delta_h2d_ms)
      .def_ro(
          "last_h2h_recv_span_ms",
          &tpu_raiden::weight_sync::WeightSyncMetrics::last_h2h_recv_span_ms)
      .def_ro("last_h2d_active_ms",
              &tpu_raiden::weight_sync::WeightSyncMetrics::last_h2d_active_ms)
      .def_ro("last_h2d_span_ms",
              &tpu_raiden::weight_sync::WeightSyncMetrics::last_h2d_span_ms)
      .def_ro("last_h2d_work_ms",
              &tpu_raiden::weight_sync::WeightSyncMetrics::last_h2d_work_ms);

  // =========================================================================
  // 3. Bind KVCacheStore
  // =========================================================================
  nb::class_<tpu_raiden::kv_cache::RaidenId>(m, "RaidenId")
      .def(nb::init<std::string, std::string, std::string, int>(),
           nb::arg("job_name") = "", nb::arg("job_replica_id") = "",
           nb::arg("data_name") = "", nb::arg("data_replica_idx") = 0)
      .def_rw("job_name", &tpu_raiden::kv_cache::RaidenId::job_name)
      .def_rw("job_replica_id", &tpu_raiden::kv_cache::RaidenId::job_replica_id)
      .def_rw("data_name", &tpu_raiden::kv_cache::RaidenId::data_name)
      .def_rw("data_replica_idx",
              &tpu_raiden::kv_cache::RaidenId::data_replica_idx)
      .def("empty", &tpu_raiden::kv_cache::RaidenId::empty)
      .def(nb::self == nb::self)
      .def(nb::self != nb::self)
      .def("__hash__",
           [](const tpu_raiden::kv_cache::RaidenId& id) {
             return tpu_raiden::RaidenIdHash()(id);
           })
      .def("__repr__",
           [](const tpu_raiden::kv_cache::RaidenId& id) {
             return absl::StrCat(
                 "RaidenId(job_name='", id.job_name, "', job_replica_id='",
                 id.job_replica_id, "', data_name='", id.data_name,
                 "', data_replica_idx=", id.data_replica_idx, ")");
           })
      .def("__str__", [](const tpu_raiden::kv_cache::RaidenId& id) {
        return absl::StrCat(
            "RaidenId(job_name='", id.job_name, "', job_replica_id='",
            id.job_replica_id, "', data_name='", id.data_name,
            "', data_replica_idx=", id.data_replica_idx, ")");
      });

  nb::enum_<tpu_raiden::kv_cache::BlockStatus>(m, "BlockStatus")
      .value("INIT", tpu_raiden::kv_cache::BlockStatus::INIT)
      .value("REMOTE", tpu_raiden::kv_cache::BlockStatus::REMOTE)
      .value("HBM", tpu_raiden::kv_cache::BlockStatus::HBM)
      .value("HOST", tpu_raiden::kv_cache::BlockStatus::HOST)
      .value("HOST_AND_HBM", tpu_raiden::kv_cache::BlockStatus::HOST_AND_HBM)
      .value("SHARED_STORAGE",
             tpu_raiden::kv_cache::BlockStatus::SHARED_STORAGE);

  nb::enum_<tpu_raiden::kv_cache::LookupMatchMode>(m, "LookupMatchMode")
      .value("PREFIX", tpu_raiden::kv_cache::LookupMatchMode::kPrefix)
      .value("SUBSET", tpu_raiden::kv_cache::LookupMatchMode::kSubset);

  nb::class_<tpu_raiden::kv_cache::RaidenBlockId>(m, "RaidenBlockId")
      .def(nb::init<tpu_raiden::kv_cache::RaidenId, int,
                    tpu_raiden::kv_cache::BlockStatus>(),
           nb::arg("raiden_id") = tpu_raiden::kv_cache::RaidenId(),
           nb::arg("host_block_id") = -1,
           nb::arg("status") = tpu_raiden::kv_cache::BlockStatus::INIT)
      .def(nb::init<tpu_raiden::kv_cache::RaidenId, int, int,
                    tpu_raiden::kv_cache::BlockStatus>(),
           nb::arg("raiden_id") = tpu_raiden::kv_cache::RaidenId(),
           nb::arg("host_block_id") = -1, nb::arg("device_block_id") = -1,
           nb::arg("status") = tpu_raiden::kv_cache::BlockStatus::INIT)
      .def_rw("raiden_id", &tpu_raiden::kv_cache::RaidenBlockId::raiden_id)
      .def_rw("host_block_id",
              &tpu_raiden::kv_cache::RaidenBlockId::host_block_id)
      .def_rw("device_block_id",
              &tpu_raiden::kv_cache::RaidenBlockId::device_block_id)
      .def_rw("status", &tpu_raiden::kv_cache::RaidenBlockId::status);

  nb::class_<tpu_raiden::kv_cache::KVCacheStoreWrapper>(m, "KVCacheStore")
      .def(nb::init<size_t, std::string, tpu_raiden::kv_cache::RaidenId, int,
                    int64_t, std::string, int, int, std::string,
                    std::vector<tpu_raiden::kv_cache::BackendConfig>>(),
           nb::arg("capacity"), nb::arg("global_registry_address") = "",
           nb::arg("raiden_id") = tpu_raiden::kv_cache::RaidenId(),
           // No defaults: every KVCacheStore has a controller and a
           // publishable address, so 0/"" are not
           // valid values a caller can fall into by omission.
           nb::arg("num_shards"), nb::arg("shard_size_bytes") = 0,
           nb::arg("store_server_ip"), nb::arg("raiden_controller_port") = 0,
           // When expected_worker_count > 0, constructor blocks until that
           // many workers have registered with the controller (times out and
           // throws after RAIDEN_EXPECTED_WORKERS_TIMEOUT_S, default 120s).
           nb::arg("expected_worker_count") = 0,
           // KV pool group this store's KVTransferSpec is published under
           // (see global_registry.proto); empty falls back to
           // raiden_id.job_name.
           nb::arg("kv_pool_group") = "",
           nb::arg("secondary_backend_configs") =
               std::vector<tpu_raiden::kv_cache::BackendConfig>{},
           // Release the GIL during construction so concurrent in-process
           // Python threads (e.g., worker registration threads) can run and
           // avoid deadlocking on the expected_worker_count barrier.
           nb::call_guard<nb::gil_scoped_release>())
      .def_prop_ro(
          "raiden_id",
          [](tpu_raiden::kv_cache::KVCacheStoreWrapper& self) {
            return (*self).raiden_id();
          },
          "Returns the RaidenId associated with this store.")
      .def_prop_ro("raiden_controller_address",
                   [](tpu_raiden::kv_cache::KVCacheStoreWrapper& self) {
                     return self->raiden_controller_address();
                   })
      .def_prop_ro("store_server_address",
                   [](tpu_raiden::kv_cache::KVCacheStoreWrapper& self) {
                     return self->store_server_address();
                   })
      .def(
          "lookup",
          [](tpu_raiden::kv_cache::KVCacheStoreWrapper& self,
             const std::vector<nb::bytes>& block_hashes, bool enable_global,
             bool pin_found, bool host_resident_only,
             tpu_raiden::kv_cache::LookupMatchMode mode) {
            auto hashes = ToStdStringVector(block_hashes);
            tpu_raiden::kv_cache::LookupOptions options;
            options.enable_global = enable_global;
            options.pin_found = pin_found;
            options.host_resident_only = host_resident_only;
            options.match_mode = mode;
            // Released around the C++ call ONLY. ToStdStringVector above and
            // nb::bytes below touch CPython refcounts, so they must run with
            // the GIL held.
            auto res = [&] {
              nb::gil_scoped_release release;
              return self->Lookup(hashes, options);
            }();
            if (!res.ok()) {
              throw std::runtime_error(absl::StrCat(
                  "KVCacheStore lookup failed: ", res.status().message()));
            }
            std::vector<
                std::pair<nb::bytes, tpu_raiden::kv_cache::RaidenBlockId>>
                py_res;
            py_res.reserve(res.value().size());
            for (const auto& pair : res.value()) {
              py_res.push_back(std::make_pair(
                  nb::bytes(pair.first.data(), pair.first.size()),
                  pair.second));
            }
            return py_res;
          },
          nb::arg("block_hashes"), nb::arg("enable_global") = false,
          nb::arg("pin_found") = true, nb::arg("host_resident_only") = false,
          nb::arg("mode") = tpu_raiden::kv_cache::LookupMatchMode::kPrefix,
          "Checks the LRU directory and secondary storage tiers for cached "
          "block hashes. In LookupMatchMode.PREFIX (default), returns matched "
          "replica pairs prior to the first miss. In LookupMatchMode.SUBSET, "
          "checks every hash independently across host RAM and storage tiers, "
          "skipping misses and returning all matches in input order (or "
          "snapshotting host RAM when block_hashes is empty); cannot be "
          "combined with enable_global=true. Pins every local hit unless "
          "pin_found is false. When host_resident_only is true, targets only "
          "local host DRAM (HOST / HOST_AND_HBM), skipping HBM-only entries "
          "and secondary storage tiers (cannot be combined with "
          "enable_global=true).")
      .def(
          "insert",
          [](tpu_raiden::kv_cache::KVCacheStoreWrapper& self,
             const std::vector<nb::bytes>& block_hashes,
             const std::vector<tpu_raiden::kv_cache::RaidenBlockId>& slices,
             bool on_host) -> bool {
            auto hashes = ToStdStringVector(block_hashes);
            absl::Status status = self->Insert(hashes, slices, on_host);
            // A REMOTE slice is a caller bug, not a full cache: surface it as
            // ValueError instead of an indistinguishable False.
            if (absl::IsInvalidArgument(status)) {
              throw std::invalid_argument(std::string(status.message()));
            }
            return status.ok();
          },
          nb::arg("block_hashes"), nb::arg("slices"), nb::arg("on_host"))
      .def("capacity",
           [](tpu_raiden::kv_cache::KVCacheStoreWrapper& self) {
             return self->capacity();
           })
      .def(
          "release",
          [](tpu_raiden::kv_cache::KVCacheStoreWrapper& self,
             const std::vector<nb::bytes>& block_hashes) {
            auto hashes = ToStdStringVector(block_hashes);
            self->Release(hashes);
          },
          nb::arg("block_hashes"))
      .def(
          "save",
          [](tpu_raiden::kv_cache::KVCacheStoreWrapper& self,
             const std::vector<nb::bytes>& block_hashes,
             const std::optional<tpu_raiden::kv_cache::RaidenId>& dst_raiden_id)
              -> bool {
            auto hashes = ToStdStringVector(block_hashes);
            return self->Save(hashes, dst_raiden_id).ok();
          },
          nb::arg("block_hashes"), nb::arg("dst_raiden_id") = nb::none())
      .def(
          "load",
          [](tpu_raiden::kv_cache::KVCacheStoreWrapper& self,
             const std::vector<nb::bytes>& block_hashes,
             const std::vector<int>& device_block_ids) -> bool {
            auto hashes = ToStdStringVector(block_hashes);
            return self->Load(hashes, device_block_ids).ok();
          },
          nb::arg("block_hashes"), nb::arg("device_block_ids"))
      .def(
          "load",
          [](tpu_raiden::kv_cache::KVCacheStoreWrapper& self,
             const std::vector<nb::bytes>& block_hashes,
             const std::vector<tpu_raiden::kv_cache::RaidenBlockId>& slices,
             const std::vector<int>& device_block_ids) -> bool {
            auto hashes = ToStdStringVector(block_hashes);
            return self->Load(hashes, slices, device_block_ids).ok();
          },
          nb::arg("block_hashes"), nb::arg("slices"),
          nb::arg("device_block_ids"))
      .def("poll_save_status",
           [](tpu_raiden::kv_cache::KVCacheStoreWrapper& self) {
             // Poll drains whatever futures completed and can make blocking
             // RPCs on the way -- one verdict call per outstanding remote
             // save. Holding the GIL across that stalls every Python thread,
             // not just this one.
             //
             // Released around the C++ call ONLY. The nb::bytes below are
             // Python objects, so building them and letting std::make_tuple
             // copy the vectors touches CPython refcounts, which must happen
             // with the GIL held. This is why nb::call_guard is wrong here:
             // it would span the whole lambda, including that.
             // Five vectors. `existing` and `unregistered` annotate REMOTE
             // save failures rather than being outcomes of their own, and are
             // empty for local saves. See KVCacheStore::PollSaveStatus.
             std::vector<std::string> done, failed, pending, existing,
                 unregistered;
             {
               nb::gil_scoped_release release;
               auto res = self->PollSaveStatus();
               done = std::move(res.done);
               failed = std::move(res.failed);
               pending = std::move(res.pending);
               existing = std::move(res.existing);
               unregistered = std::move(res.unregistered);
             }
             std::vector<nb::bytes> py_done, py_failed, py_pending, py_existing,
                 py_unregistered;
             py_done.reserve(done.size());
             for (const auto& h : done) {
               py_done.push_back(nb::bytes(h.data(), h.size()));
             }
             py_failed.reserve(failed.size());
             for (const auto& h : failed) {
               py_failed.push_back(nb::bytes(h.data(), h.size()));
             }
             py_pending.reserve(pending.size());
             for (const auto& h : pending) {
               py_pending.push_back(nb::bytes(h.data(), h.size()));
             }
             py_existing.reserve(existing.size());
             for (const auto& h : existing) {
               py_existing.push_back(nb::bytes(h.data(), h.size()));
             }
             py_unregistered.reserve(unregistered.size());
             for (const auto& h : unregistered) {
               py_unregistered.push_back(nb::bytes(h.data(), h.size()));
             }
             return std::make_tuple(py_done, py_failed, py_pending, py_existing,
                                    py_unregistered);
           })
      .def("poll_load_status",
           [](tpu_raiden::kv_cache::KVCacheStoreWrapper& self) {
             // Released around the C++ call ONLY. The subsequent nb::bytes
             // initialization happens with the GIL held (nb::call_guard
             // is wrong here since it would span the whole lambda).
             // See poll_save_status for the detailed stall analysis.
             std::vector<std::string> done, failed, pending;
             {
               nb::gil_scoped_release release;
               auto res = self->PollLoadStatus();
               done = std::move(res.done);
               failed = std::move(res.failed);
               pending = std::move(res.pending);
             }
             std::vector<nb::bytes> py_done, py_failed, py_pending;
             py_done.reserve(done.size());
             for (const auto& h : done) {
               py_done.push_back(nb::bytes(h.data(), h.size()));
             }
             py_failed.reserve(failed.size());
             for (const auto& h : failed) {
               py_failed.push_back(nb::bytes(h.data(), h.size()));
             }
             py_pending.reserve(pending.size());
             for (const auto& h : pending) {
               py_pending.push_back(nb::bytes(h.data(), h.size()));
             }
             return std::make_tuple(py_done, py_failed, py_pending);
           })
      .def(
          "set_eviction_callback",
          [](tpu_raiden::kv_cache::KVCacheStoreWrapper& self,
             nb::object py_cb) {
            if (py_cb.is_none()) {
              self->SetEvictionCallback(nullptr);
              return;
            }
            nb::callable cb_callable = nb::cast<nb::callable>(py_cb);
            // The callback outlives this call and is released by whichever
            // thread drops it last -- possibly the background eviction
            // thread, which holds no GIL. Own the handle through a deleter
            // that takes the GIL, so its refcount is only touched with the
            // GIL held; copying the shared_ptr itself is GIL-free.
            auto callable = std::shared_ptr<nb::callable>(
                new nb::callable(std::move(cb_callable)),
                [](nb::callable* held) {
                  nb::gil_scoped_acquire acquire;
                  delete held;
                });
            self->SetEvictionCallback(
                [callable = std::move(callable)](
                    absl::Span<const std::string> evicted) {
                  nb::gil_scoped_acquire acquire;
                  std::vector<nb::bytes> py_evicted;
                  py_evicted.reserve(evicted.size());
                  for (const auto& h : evicted) {
                    py_evicted.push_back(nb::bytes(h.data(), h.size()));
                  }
                  try {
                    (*callable)(py_evicted);
                  } catch (...) {
                    // Ignore Python exceptions to avoid terminating host
                    // process.
                  }
                });
          },
          // .none(): nanobind rejects None unless the argument opts in, and
          // None is how callers unregister.
          nb::arg("callback").none())
      .def(
          "read_remote",
          [](tpu_raiden::kv_cache::KVCacheStoreWrapper& self,
             const std::vector<nb::bytes>& block_hashes,
             const std::vector<tpu_raiden::kv_cache::RaidenBlockId>& slices,
             const std::vector<int32_t>& device_block_ids) -> bool {
            auto hashes = ToStdStringVector(block_hashes);
            return self->ReadRemote(hashes, slices, device_block_ids).ok();
          },
          nb::arg("block_hashes"), nb::arg("slices"),
          nb::arg("device_block_ids"))
      .def("poll_remote_read_status",
           [](tpu_raiden::kv_cache::KVCacheStoreWrapper& self) {
             // Released around the C++ call ONLY. The subsequent nb::bytes
             // initialization happens with the GIL held (nb::call_guard
             // is wrong here since it would span the whole lambda).
             // See poll_save_status for the detailed stall analysis.
             std::vector<std::string> done, failed, pending;
             {
               nb::gil_scoped_release release;
               std::tie(done, failed, pending) = self->PollRemoteReadStatus();
             }
             std::vector<nb::bytes> py_done, py_failed, py_pending;
             py_done.reserve(done.size());
             for (const auto& h : done) {
               py_done.push_back(nb::bytes(h.data(), h.size()));
             }
             py_failed.reserve(failed.size());
             for (const auto& h : failed) {
               py_failed.push_back(nb::bytes(h.data(), h.size()));
             }
             py_pending.reserve(pending.size());
             for (const auto& h : pending) {
               py_pending.push_back(nb::bytes(h.data(), h.size()));
             }
             return std::make_tuple(py_done, py_failed, py_pending);
           });

  // Capability marker for connectors' version-skew probe: present and true
  // iff the KV cache store composes a per-worker KVTransferSpec when its
  // workers register different block arrays.
  m.attr("kv_cache_store_supports_per_worker_kv_transfer_spec") = true;

  tpu_raiden::telemetry::BindTelemetryApi(m);

  tpu_raiden::jax::BindWeightTransferEngine(m);

  // TPU buffer provider for Mooncake TENT. Mounted here, mirroring
  // _tpu_raiden_torch, so the wheel needs no second JAX-linked .so.
  nb::module_ mooncake_provider = m.def_submodule(
      "mooncake_provider", "TPU buffer provider for Mooncake TENT.");
  raiden::mooncake::BindJaxMooncakeProvider(mooncake_provider);
}

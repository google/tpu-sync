# Copyright 2026 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""High-performance PyTorch Weight Synchronizer for Trainer-Inference Pipelines."""

from collections.abc import Mapping, Sequence
from typing import Any, Dict, List, Optional, Union

import torch

from tpu_sync.api import common
from tpu_sync.api import weight_sync_common
from tpu_sync.api.torch import torch_abi
from tpu_sync.api.torch import torch_tpu_common_loader

torch_tpu_common_loader.load_torch_tpu_common()

_weight_synchronizer = torch_abi.load_extension(
    "tpu_sync.frameworks.torch",
    "_tpu_raiden_torch",
)

# Native future type returned by `WeightSynchronizer.d2h()`.
RaidenFuture = _weight_synchronizer.RaidenFuture

common.register_telemetry_callbacks(
    increment_counter=_weight_synchronizer.increment_counter,
    set_gauge=_weight_synchronizer.set_gauge,
    observe_histogram=_weight_synchronizer.observe_histogram,
    flush_cloud_logging=_weight_synchronizer.flush_cloud_logging,
)


# Keys a torch `delta_layers` entry carries beyond the shared ones: a local
# shard tensor knows neither the global shape nor its position in it.
_DELTA_LAYER_TORCH_KEYS = frozenset({"global_shape", "shard_offsets"})


def _delta_layer_specs(
    device_tensors: Sequence[Sequence[torch.Tensor]],
    delta_layers: Mapping[int, Mapping[str, Any]],
) -> list[
    tuple[int, int, list[int], list[int], list[list[int]], list[list[int]]]
]:
  """Builds the native description of the delta-encoded layers.

  Args:
    device_tensors: The [layer][shard] tensors the synchronizer is created on.
    delta_layers: See `WeightSynchronizer.__init__`.

  Returns:
    One tuple per delta-encoded layer, in index order: (index, patch capacity,
    global shape, sender shards per dimension, start of each local shard's
    slice, size of each local shard's slice).

  Raises:
    ValueError: If keys, counts, types, ranks, or shard offsets are invalid.
  """
  specs = []
  for layer_idx in weight_sync_common.delta_layer_indices(
      delta_layers, len(device_tensors)
  ):
    spec = delta_layers[layer_idx]
    patch_capacity, sender_shards = weight_sync_common.parse_delta_layer_spec(
        layer_idx, spec, extra_keys=_DELTA_LAYER_TORCH_KEYS
    )
    global_shape = weight_sync_common.require_int_sequence(
        spec["global_shape"],
        f"delta layer {layer_idx} global_shape",
        min_value=1,
        max_value=weight_sync_common.INT64_MAX,
    )
    if not global_shape:
      raise ValueError(f"delta layer {layer_idx}: global_shape is empty")
    if len(sender_shards) != len(global_shape):
      raise ValueError(
          f"delta layer {layer_idx}: sender_shards {sender_shards} does not"
          f" match global_shape {global_shape}"
      )
    shards = device_tensors[layer_idx]
    raw_offsets = spec["shard_offsets"]
    if isinstance(raw_offsets, (str, bytes)) or not isinstance(
        raw_offsets, Sequence
    ):
      raise ValueError(
          f"delta layer {layer_idx}: shard_offsets must be a sequence of"
          f" per-shard offset sequences, got {type(raw_offsets).__name__}"
      )
    if len(raw_offsets) != len(shards):
      raise ValueError(
          f"delta layer {layer_idx}: shard_offsets has {len(raw_offsets)}"
          f" entries for {len(shards)} local shards"
      )
    starts = []
    sizes = []
    for shard_idx, (shard, raw_start) in enumerate(
        zip(shards, raw_offsets, strict=True)
    ):
      shard_start = weight_sync_common.require_int_sequence(
          raw_start,
          f"delta layer {layer_idx} shard_offsets[{shard_idx}]",
          min_value=0,
          max_value=weight_sync_common.INT64_MAX,
      )
      shard_size = [int(d) for d in shard.shape]
      if len(shard_start) != len(global_shape) or len(shard_size) != len(
          global_shape
      ):
        raise ValueError(
            f"delta layer {layer_idx} shard {shard_idx}: offsets"
            f" {shard_start} and tensor shape {shard_size} must have the rank"
            f" of global_shape {global_shape}"
        )
      for dim_idx, (start, size, dim) in enumerate(
          zip(shard_start, shard_size, global_shape, strict=True)
      ):
        if start + size > dim:
          raise ValueError(
              f"delta layer {layer_idx} shard {shard_idx} dim {dim_idx}:"
              f" slice [{start}, {start + size}) exceeds global dimension"
              f" {dim}"
          )
      starts.append(shard_start)
      sizes.append(shard_size)
    specs.append((
        layer_idx,
        patch_capacity,
        global_shape,
        sender_shards,
        starts,
        sizes,
    ))
  return specs


def configure_telemetry(exporter_types: Optional[list[str]] = None) -> None:
  """Configures the telemetry backend exporters in RaidenMetricStore."""
  _weight_synchronizer.configure_telemetry(exporter_types)


def get_and_reset_metric_samples() -> dict[str, Any]:
  """Retrieves and clears buffered metric samples from RaidenMetricStore."""
  return _weight_synchronizer.get_and_reset_metric_samples()


def get_raiden_metrics_prometheus_text() -> str:
  """Returns current Prometheus metric exposition text from RaidenMetricStore."""
  return _weight_synchronizer.get_raiden_metrics_prometheus_text()


def flush_cloud_logging(
    phase: str,
    uuid: int = 0,
    req_id: str = "",
) -> str:
  """Flushes buffered telemetry metrics to Cloud Logging (stdout JSON) if enabled."""
  return _weight_synchronizer.flush_cloud_logging(phase, uuid, req_id)


class WeightSynchronizer:
  """Zero-copy PyTorch Weight Synchronizer."""

  def __init__(
      self,
      device_tensors: List[List[torch.Tensor]],
      local_port: Optional[int] = None,
      parallelism: int = 1,
      listener_port: Optional[int] = None,
      bind_ip: Optional[str] = None,
      unsafe_skip_buffer_lock: bool = True,
      auto_h2d: bool = False,
      global_shard_indices: Optional[List[int]] = None,
      delta_layers: Mapping[int, Mapping[str, Any]] | None = None,
  ):
    """Instantiates the PyTorch Weight Synchronizer shims.

    Args:
      device_tensors: List of list of device-placed contiguous Tensors
        representing the sharded model weights [layers, shards].
      local_port: Sockets listener port assigned for incoming pulls (inference
        mode).
      parallelism: Parallel TCP sockets workers count.
      listener_port: RPC control listener port.
      bind_ip: Sockets server bind IP address.
      unsafe_skip_buffer_lock: Whether to bypass buffer lock safety.
      auto_h2d: Automatically execute H2D ingestion upon data arrival.
      global_shard_indices: Optional list of global shard indices corresponding
        to each local shard on this process. If None, defaults to [rank *
        num_shards + i for i in range(num_shards)] when torch.distributed is
        initialized, or [0, ..., num_shards - 1] otherwise.
      delta_layers: Turns on delta weight sync for a receiver. Maps the index in
        `device_tensors` of each delta-encoded layer to a mapping with
        "patch_capacity" (entries per patch segment, matching the sender),
        "sender_shards" (number of shards the sender splits each dimension
        into), "global_shape" (shape of the whole, unsharded tensor), and
        "shard_offsets" (for each local shard of the layer, in order, the start
        index of its slice in every dimension; its size is the shard tensor's
        shape). A local shard tensor carries neither the global shape nor its
        position, unlike a `jax.Array`, so both are given here. One host-only
        patch layer per entry is appended after the weight layers, in index
        order; see `delta_patch_layers`. None or empty leaves delta sync off.

    Raises:
      ValueError: If `delta_layers` fails Python validation (wrong types,
        missing or unexpected keys, out-of-range integer values, rank
        mismatch, a shard offset count other than the layer's shard count, or
        a shard slice that exceeds `global_shape`).
      RuntimeError: If native construction fails, including a delta layer whose
        element size is not 1 or 2 bytes (packed `torch.float4_e2m1fn_x2` layers
        with an even last dimension are supported as 1-byte packed pairs), a
        dimension not evenly divisible by its sender shard count, a local shard
        that is not a union of whole sender shards, or a folded-view tensor
        (unpacked with `FoldedViews::kAcceptIfLayoutMatches`, which keeps base
        storage dimensions in `RaidenBufferHandle::shape` while delta specs use
        `shard.shape`). Delta sync assumes V1 uniform shard counts, even
        divisibility, and unpadded `shard.shape` matching logical box extents
        (in packed `[..., N/2]` byte-pair coordinates for
        `float4_e2m1fn_x2`).
    """
    weight_sync_common.check_delta_layers_mapping(delta_layers)
    self._has_explicit_global_shard_indices = global_shard_indices is not None
    if global_shard_indices is None:
      num_shards = len(device_tensors[0]) if device_tensors else 0
      offset = 0
      if (
          torch.distributed.is_available()
          and torch.distributed.is_initialized()
      ):
        offset = torch.distributed.get_rank() * num_shards
      global_shard_indices = [offset + i for i in range(num_shards)]

    self._global_shard_indices = (
        list(global_shard_indices) if global_shard_indices is not None else []
    )

    if delta_layers:
      self._impl = _weight_synchronizer.WeightSynchronizer.create_with_delta(
          device_tensors,
          _delta_layer_specs(device_tensors, delta_layers),
          local_port,
          parallelism,
          listener_port,
          bind_ip,
          unsafe_skip_buffer_lock,
          auto_h2d,
          global_shard_indices,
      )
    else:
      self._impl = _weight_synchronizer.WeightSynchronizer(
          device_tensors,
          local_port,
          parallelism,
          listener_port,
          bind_ip,
          unsafe_skip_buffer_lock,
          auto_h2d,
          global_shard_indices,
      )

  @classmethod
  def test_only_create_cpu_instance(
      cls,
      num_layers: int,
      num_shards: int,
      slice_byte_size: Union[int, List[int]],
      local_port: Optional[int] = None,
      parallelism: int = 1,
      listener_port: Optional[int] = None,
      bind_ip: Optional[str] = "127.0.0.1",
      auto_h2d: bool = False,
      global_shard_indices: Optional[List[int]] = None,
      test_only_simulated_egress_gbps: float = 0.0,
      test_only_simulated_ingress_gbps: float = 0.0,
  ) -> "WeightSynchronizer":
    """Instantiates a CPU-only WeightSynchronizer allocating host DRAM without TPU devices."""
    instance = cls.__new__(cls)
    instance._impl = (
        _weight_synchronizer.WeightSynchronizer.test_only_create_cpu_instance(
            num_layers,
            num_shards,
            slice_byte_size,
            local_port,
            parallelism,
            listener_port,
            bind_ip,
            auto_h2d,
            global_shard_indices,
            test_only_simulated_egress_gbps,
            test_only_simulated_ingress_gbps,
        )
    )
    instance._global_shard_indices = list(global_shard_indices or [])
    instance._has_explicit_global_shard_indices = (
        global_shard_indices is not None
    )
    return instance

  def test_only_set_bandwidth_limit(
      self,
      test_only_simulated_egress_gbps: float = 0.0,
      test_only_simulated_ingress_gbps: float = 0.0,
  ) -> None:
    """Sets the simulated transport bandwidth limit in Gbps (for testing only)."""
    self._impl.test_only_set_bandwidth_limit(
        test_only_simulated_egress_gbps,
        test_only_simulated_ingress_gbps,
    )

  def push_weights(self, peers: List[str]) -> None:
    """Trainer pushes model weights to peer inference server coordinates."""
    self._impl.PushWeights(peers)

  def test_only_set_skip_tiling(self, skip: bool | List[bool]) -> None:
    """Sets whether D2H/H2D should skip CPU tiling/detiling (for testing only)."""
    if isinstance(skip, bool):
      self._impl.set_skip_tiling(skip)
    else:
      self._impl.set_skip_tiling(list(skip))

  def bind_weights(self, device_tensors: List[List[torch.Tensor]]) -> None:
    """Dynamically re-binds new device weights in-place without daemon restart.

    Host staging buffers are single-buffered: non-empty `bind_weights()` raises
    if an H2H push is still reading host memory — await the in-flight transfer
    before calling `bind_weights()` / `d2h()` for the next sync.
    `bind_weights([])`
    aliases `unbind_weights()` and remains allowed during H2H.

    With delta sync on, `device_tensors` has `num_weight_layers` layers (the
    host-only patch layers are not device tensors) and the delta configuration
    and host staging generations carry over.

    Args:
      device_tensors: New per-layer, per-shard device tensors matching the
        initial configuration, or `[]` to unbind.
    """
    if not device_tensors:
      self.unbind_weights()
      return
    self._impl.bind_weights(device_tensors)

  def unbind_weights(self) -> None:
    """Releases all bound device tensors and their TPU HBM holds immediately.

    Host staging buffers, listeners, and controller registration stay alive for
    a later `bind_weights()`. After unbinding, `d2h()`, `h2d()`, and any push
    that must read device buffers raise until `bind_weights()` is called again.

    Once `d2h().wait()` finishes, `unbind_weights()` may run while a
    `skip_d2h=True` transfer streams from host memory (await that transfer
    before non-empty `bind_weights()` / `d2h()` for the next sync). Keep weights
    bound across the first transfer to an uncached destination topology so any
    `skip_tiling` mismatch can be re-staged from device.
    """
    self._impl.unbind_weights()

  def d2h(self) -> RaidenFuture:
    """Starts a non-blocking D2H copy of bound weights into host staging buffers.

    `skip_d2h=True` transfers and `get_host_buffer()` wait per layer; `h2d()`
    waits for the whole in-flight `d2h()`. The future holds no device buffers;
    once it completes the copy no longer reads them, so `unbind_weights()` can
    release them (and their HBM) even while a `skip_d2h=True` transfer is still
    sending from host staging memory. Await that transfer before non-empty
    `bind_weights()` or `d2h()` for the next sync, and keep weights bound across
    the first transfer to an uncached topology so layout mismatches re-stage.

    Returns:
      A `RaidenFuture` (`wait()`, `is_ready()`, `ok()`, `error_message()`).

    Raises:
      RuntimeError: If weights are unbound, an H2H push is still reading host
        staging buffers, or refreshing bound device buffers fails.
    """
    return self._impl.D2h()

  def h2d(self, uuid: int | None = None) -> None:
    """Copies the staged host buffers of all weight layers to device.

    Blocks until the copy completes. Waits for layers that an in-flight receive
    tiles on arrival, relays pre-tiled, or patches (delta sync), but does not
    select or wait for a default deferred full transfer to finish receiving:
    call `wait_for_transfer_completion(uuid)` first.

    Args:
      uuid: Transfer UUID whose per-transfer skip-tiling settings apply and that
        tags logs and telemetry. None (or 0) uses the latest settings.

    Raises:
      ValueError: If `uuid` is not an int (excluding bool) in `[0, 2**64)`.
      RuntimeError: If the copy fails, including a rejected delta patch.
    """
    self._impl.H2d(weight_sync_common.require_uuid(uuid))

  def wait_for_transfer_completion(self, uuid: Optional[int] = None) -> None:
    """Blocks until the transfer finishes ingestion.

    Args:
      uuid: Transfer UUID to wait for, or None for any transfer.

    Raises:
      ValueError: If `uuid` is not an int (excluding bool) in `[0, 2**64)`.
      RuntimeError: If the transfer fails (for example, with delta sync on,
        when a patch is rejected).
    """
    self._impl.wait_for_transfer_completion(
        weight_sync_common.require_uuid(uuid)
    )

  def delta_patch_layers(self) -> list[dict[str, Any]]:
    """Returns the patch layers of delta sync, in layer order (empty when off).

    Each entry has "patch_layer_idx", "weight_layer_idx", "patch_capacity",
    "segment_words" (32-bit words per patch segment), and "segments_per_shard".
    """
    return weight_sync_common.delta_patch_layers_to_dicts(
        self._impl.delta_patch_layers()
    )

  def staging_generation(self, layer_idx: int) -> int:
    """Returns the generation held in host staging for a weight layer.

    Args:
      layer_idx: Weight layer index in `[0, num_weight_layers)`.

    Returns:
      The UUID of the transfer whose weights the layer's host staging holds
      completely, or 0 if unknown (nothing was received yet, a receive is in
      progress or failed, or a D2H overwrote staging). Always 0 when delta sync
      is off.

    Raises:
      ValueError: If `layer_idx` is not an int (excluding bool) in
        `[0, num_weight_layers)`.
    """
    return self._impl.staging_generation(
        weight_sync_common.require_layer_idx(layer_idx, self.num_weight_layers)
    )

  def get_host_buffer(
      self, layer_idx: int = 0, shard_idx: int = 0
  ) -> torch.Tensor:
    """Returns a zero-copy Host CPU PyTorch Tensor view of staging buffer.

    The view keeps the native synchronizer, with its ports, threads and host
    staging memory, alive for as long as the view or any tensor sharing its
    storage exists, even after `shutdown()`. Do not hand the view to
    asynchronous consumers (for example raw-transfer copies) that can outlive
    the caller's references: the final release then tears the synchronizer
    down on that consumer's thread.

    Args:
      layer_idx: Target layer index to fetch.
      shard_idx: Target shard index to fetch.
    """
    return self._impl.get_host_buffer(layer_idx, shard_idx)

  def get_local_endpoints(self) -> List[Dict[str, Any]]:
    """Returns the list of transfer endpoints advertised by this instance."""
    eps = self._impl.get_local_endpoints()
    if (
        not self._has_explicit_global_shard_indices
        and self._global_shard_indices
    ):
      g_to_l = {g: i for i, g in enumerate(self._global_shard_indices)}
      normalized = []
      for ep in eps:
        raw_shards = ep["shards"]
        local_shards = [g_to_l.get(s, s) for s in raw_shards]
        normalized.append({
            "endpoint": ep["endpoint"],
            "shards": local_shards,
            "global_shards": list(raw_shards),
        })
      return normalized
    return eps

  @property
  def local_port(self) -> Optional[int]:
    """Returns assigned ephemeral listener port coordinates."""
    if self._impl is None:
      return None
    return self._impl.local_port

  @property
  def listener_port(self) -> Optional[int]:
    """Returns assigned RPC listener port coordinate."""
    if self._impl is None:
      return None
    return self._impl.listener_port

  @property
  def is_listener_active(self) -> bool:
    """Returns whether the native C++ listener thread is actively running."""
    if self._impl is None:
      return False
    return self._impl.is_listener_active

  @property
  def num_layers(self) -> int:
    """Total registered layers (weight layers plus any delta patch layers)."""
    return self._impl.num_layers

  @property
  def num_weight_layers(self) -> int:
    """Device weight layer count (excludes host-only delta patch layers)."""
    return self._impl.num_weight_layers

  @property
  def num_shards(self) -> int:
    """Returns physical devices shards count."""
    return self._impl.num_shards

  @property
  def slice_byte_size(self) -> int:
    """Returns individual major dimension slice byte size capacity."""
    return self._impl.slice_byte_size

  def get_metrics(self) -> Dict[str, float | int]:
    """Returns a dictionary of internal performance metrics."""
    return weight_sync_common.metrics_to_dict(self._impl.get_metrics())

  def reset_metrics(self) -> None:
    """Resets all recorded internal metrics."""
    self._impl.reset_metrics()

  @classmethod
  def configure_telemetry(
      cls, exporter_types: Optional[list[str]] = None
  ) -> None:
    """Configures the telemetry backend exporters in RaidenMetricStore."""
    configure_telemetry(exporter_types)

  @classmethod
  def get_and_reset_metric_samples(cls) -> dict[str, Any]:
    """Retrieves and clears buffered metric samples from RaidenMetricStore."""
    return get_and_reset_metric_samples()

  @classmethod
  def get_raiden_metrics_prometheus_text(cls) -> str:
    """Returns current Prometheus metric exposition text from RaidenMetricStore."""
    return get_raiden_metrics_prometheus_text()

  @classmethod
  def flush_cloud_logging(
      cls, phase: str, uuid: int = 0, req_id: str = ""
  ) -> str:
    """Flushes buffered telemetry metrics to Cloud Logging (stdout JSON) if enabled."""
    return flush_cloud_logging(phase, uuid, req_id)

  def shutdown(self) -> None:
    """Drops this wrapper's reference to the C++ synchronizer instance.

    The native synchronizer, with its ports, threads and host staging memory,
    is destroyed once its last reference is gone, including any view returned
    by `get_host_buffer()`. Until then it keeps running.
    """
    self._impl = None

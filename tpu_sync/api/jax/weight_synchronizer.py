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

"""High-performance JAX Weight Synchronizer for RL Trainer-Inference Pipelines."""

from collections.abc import Mapping, Sequence
from typing import Any, Dict, List, Optional, Union

import jax

from tpu_sync.api import common
from tpu_sync.api import weight_sync_common
# Import Nanobind binary library directly E2E!
from tpu_sync.frameworks.jax import _tpu_raiden_jax as _weight_synchronizer

common.register_telemetry_callbacks(
    increment_counter=_weight_synchronizer.increment_counter,
    set_gauge=_weight_synchronizer.set_gauge,
    observe_histogram=_weight_synchronizer.observe_histogram,
    flush_cloud_logging=_weight_synchronizer.flush_cloud_logging,
)

configure_telemetry = _weight_synchronizer.configure_telemetry
get_and_reset_metric_samples = _weight_synchronizer.get_and_reset_metric_samples
get_raiden_metrics_prometheus_text = (
    _weight_synchronizer.get_raiden_metrics_prometheus_text
)
flush_cloud_logging = _weight_synchronizer.flush_cloud_logging

_DELTA_LAYER_KEYS = frozenset({"patch_capacity", "sender_shards"})
_UINT32_MAX = (1 << 32) - 1
_INT64_MAX = (1 << 63) - 1
_UINT64_MAX = (1 << 64) - 1


def _require_int(
    value: Any,
    name: str,
    *,
    min_value: int = 0,
    max_value: int | None = None,
) -> int:
  """Converts an integer (rejecting bool) within `[min_value, max_value]`."""
  if isinstance(value, bool) or not isinstance(value, (int, jax.numpy.integer)):
    raise ValueError(
        f"{name} must be an int (not bool), got {type(value).__name__}:"
        f" {value!r}"
    )
  int_value = int(value)
  if int_value < min_value:
    raise ValueError(f"{name} must be >= {min_value}, got {int_value}")
  if max_value is not None and int_value > max_value:
    raise ValueError(f"{name} must be <= {max_value}, got {int_value}")
  return int_value


def _delta_layer_specs(
    jax_arrays: Sequence[Any],
    delta_layers: Mapping[int, Mapping[str, Any]],
) -> list[
    tuple[int, int, list[int], list[int], list[list[int]], list[list[int]]]
]:
  """Builds the native description of the delta-encoded layers.

  Args:
    jax_arrays: The arrays the synchronizer is created on.
    delta_layers: See `WeightSynchronizer.__init__`.

  Returns:
    One tuple per delta-encoded array, in index order: (index, patch capacity,
    global shape, sender shards per dimension, start of each local shard's
    slice, size of each local shard's slice).

  Raises:
    ValueError: If keys, counts, types, or shard slice steps are invalid.
  """
  validated_indices: list[int] = []
  for raw_idx in delta_layers:
    layer_idx = _require_int(raw_idx, "delta_layers key", min_value=0)
    if layer_idx >= len(jax_arrays):
      raise ValueError(
          f"delta_layers names array {layer_idx}, but there are"
          f" {len(jax_arrays)} arrays"
      )
    validated_indices.append(layer_idx)

  specs = []
  for layer_idx in sorted(validated_indices):
    spec = delta_layers[layer_idx]
    if not isinstance(spec, Mapping):
      raise ValueError(
          f"delta layer {layer_idx}: spec must be a mapping, got"
          f" {type(spec).__name__}"
      )
    keys = set(spec.keys())
    if keys != _DELTA_LAYER_KEYS:
      missing = sorted(_DELTA_LAYER_KEYS - keys, key=repr)
      extra = sorted(keys - _DELTA_LAYER_KEYS, key=repr)
      raise ValueError(
          f"delta layer {layer_idx}: invalid keys (missing={missing},"
          f" unexpected={extra})"
      )
    patch_capacity = _require_int(
        spec["patch_capacity"],
        f"delta layer {layer_idx} patch_capacity",
        min_value=1,
        max_value=_UINT32_MAX,
    )
    raw_sender_shards = spec["sender_shards"]
    if isinstance(raw_sender_shards, (str, bytes)) or not isinstance(
        raw_sender_shards, Sequence
    ):
      raise ValueError(
          f"delta layer {layer_idx}: sender_shards must be a sequence of ints,"
          f" got {type(raw_sender_shards).__name__}"
      )
    arr = jax_arrays[layer_idx]
    shape = [int(d) for d in arr.shape]
    sender_shards = [
        _require_int(
            n,
            f"delta layer {layer_idx} sender_shards[{dim_idx}]",
            min_value=1,
            max_value=_INT64_MAX,
        )
        for dim_idx, n in enumerate(raw_sender_shards)
    ]
    if len(sender_shards) != len(shape):
      raise ValueError(
          f"delta layer {layer_idx}: sender_shards {sender_shards} does not"
          f" match the array's shape {shape}"
      )
    starts = []
    sizes = []
    for shard_idx, shard in enumerate(arr.addressable_shards):
      shard_starts = []
      shard_sizes = []
      for dim_idx, (idx, dim) in enumerate(
          zip(shard.index, shape, strict=True)
      ):
        start, stop, step = idx.indices(dim)
        if step != 1:
          raise ValueError(
              f"delta layer {layer_idx} shard {shard_idx} dim {dim_idx}:"
              f" non-unit slice step {step} is unsupported"
          )
        shard_starts.append(start)
        shard_sizes.append(stop - start)
      starts.append(shard_starts)
      sizes.append(shard_sizes)
    specs.append((
        layer_idx,
        patch_capacity,
        shape,
        sender_shards,
        starts,
        sizes,
    ))
  return specs


class WeightSynchronizer:
  """Zero-copy distributed Weight Synchronizer for JAX."""

  def __init__(
      self,
      jax_arrays: List[any],
      local_port: Optional[int] = None,
      parallelism: int = 1,
      unsafe_skip_buffer_lock: bool = False,
      listener_port: Optional[int] = None,
      bind_ip: Optional[str] = None,
      auto_h2d: bool = False,
      global_shard_indices: Optional[List[int]] = None,
      delta_layers: Mapping[int, Mapping[str, Any]] | None = None,
  ):
    """Instantiates the Weight Synchronizer on a JAX weights list.

    Args:
      jax_arrays: A list of JAX arrays representing the sharded model weights.
      local_port: Sockets server port for incoming pulls (inference mode).
      parallelism: Number of parallel network stream TCP sockets workers.
      unsafe_skip_buffer_lock: Skip PJRT buffer locks during weights unpack.
      listener_port: Sockets server port for incoming C++ Listener commands.
      bind_ip: Sockets server bind IP address.
      auto_h2d: Automatically execute H2D ingestion upon data arrival.
      global_shard_indices: Explicit vector of global shard indices.
      delta_layers: Turns on delta weight sync for a receiver. Maps the index in
        `jax_arrays` of each delta-encoded array to a mapping with
        "patch_capacity" (entries per patch segment, matching the sender) and
        "sender_shards" (number of shards the sender splits each dimension
        into). One host-only patch layer per entry is appended after the weight
        layers, in index order; see `delta_patch_layers`. None or empty leaves
        delta sync off.

    Raises:
      ValueError: If `delta_layers` fails Python validation (wrong types,
        missing or unexpected keys, out-of-range integer values, rank mismatch,
        or a non-unit shard slice step).
      RuntimeError: If native construction fails, including a delta layer whose
        element size is not 1 or 2 bytes, a dimension not evenly divisible by
        its sender shard count, or a local shard that is not a union of whole
        sender shards.
    """
    if delta_layers is not None and not isinstance(delta_layers, Mapping):
      raise ValueError(
          "delta_layers must be a mapping or None, got"
          f" {type(delta_layers).__name__}"
      )
    self._has_explicit_global_shard_indices = global_shard_indices is not None
    if global_shard_indices is None:
      if jax_arrays and hasattr(jax_arrays[0], "addressable_shards"):
        arr = jax_arrays[0]
        if (
            hasattr(arr, "sharding")
            and getattr(arr.sharding, "mesh", None) is not None
        ):
          mesh = arr.sharding.mesh
          flat_devices = list(mesh.devices.flat)
          indices = []
          for s in arr.addressable_shards:
            try:
              indices.append(flat_devices.index(s.device))
            except (ValueError, AttributeError):
              pass
          if len(indices) == len(arr.addressable_shards):
            global_shard_indices = indices

    if global_shard_indices is None:
      num_shards = (
          len(jax_arrays[0].addressable_shards)
          if jax_arrays and hasattr(jax_arrays[0], "addressable_shards")
          else len(jax.local_devices())
      )
      offset = (
          jax.process_index() * len(jax.local_devices())
          if jax.process_count() > 1
          else 0
      )
      global_shard_indices = [offset + i for i in range(num_shards)]

    self._global_shard_indices = (
        list(global_shard_indices) if global_shard_indices is not None else []
    )

    if delta_layers:
      self._impl = _weight_synchronizer.WeightSynchronizer.create_with_delta(
          jax_arrays,
          _delta_layer_specs(jax_arrays, delta_layers),
          local_port,
          parallelism,
          unsafe_skip_buffer_lock,
          listener_port,
          bind_ip,
          auto_h2d,
          global_shard_indices,
      )
    else:
      self._impl = _weight_synchronizer.WeightSynchronizer(
          jax_arrays,
          local_port,
          parallelism,
          unsafe_skip_buffer_lock,
          listener_port,
          bind_ip,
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

  def d2h(self) -> None:
    """Triggers asynchronous Device-to-Host (D2H) copy of current weights to Host buffer."""
    # TODO(raiden-eng): Return the copy's `RaidenFuture` without blocking, as
    # the PyTorch `WeightSynchronizer.d2h()` does.
    self._impl.D2h()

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
    if uuid is not None:
      uuid = _require_int(uuid, "uuid", min_value=0, max_value=_UINT64_MAX)
    self._impl.H2d(uuid)

  def wait_for_transfer_completion(self, uuid: Optional[int] = None) -> None:
    """Blocks until the transfer finishes ingestion.

    Args:
      uuid: Transfer UUID to wait for, or None for any transfer.

    Raises:
      ValueError: If `uuid` is not an int (excluding bool) in `[0, 2**64)`.
      RuntimeError: If the transfer fails (for example, with delta sync on,
        when a patch is rejected).
    """
    if uuid is not None:
      uuid = _require_int(uuid, "uuid", min_value=0, max_value=_UINT64_MAX)
    self._impl.wait_for_transfer_completion(uuid)

  def delta_patch_layers(self) -> list[dict[str, Any]]:
    """Returns the patch layers of delta sync, in layer order (empty when off).

    Each entry has "patch_layer_idx", "weight_layer_idx", "patch_capacity",
    "segment_words" (32-bit words per patch segment), and "segments_per_shard".
    """
    return [
        {
            "patch_layer_idx": patch_layer_idx,
            "weight_layer_idx": weight_layer_idx,
            "patch_capacity": patch_capacity,
            "segment_words": segment_words,
            "segments_per_shard": list(segments_per_shard),
        }
        for (
            patch_layer_idx,
            weight_layer_idx,
            patch_capacity,
            segment_words,
            segments_per_shard,
        ) in self._impl.delta_patch_layers()
    ]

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
    layer_idx = _require_int(
        layer_idx, "layer_idx", max_value=self.num_weight_layers - 1
    )
    return self._impl.staging_generation(layer_idx)

  def test_only_set_skip_tiling(self, skip: bool | List[bool]) -> None:
    """Sets whether D2H/H2D should skip CPU tiling/detiling (for testing only)."""
    if isinstance(skip, bool):
      self._impl.set_skip_tiling(skip)
    else:
      self._impl.set_skip_tiling(list(skip))

  def bind_weights(self, jax_arrays: List[any]) -> None:
    """Binds the JAX arrays to the weight synchronizer in-place.

    Args:
      jax_arrays: A list of JAX arrays representing the updated sharded model
        weights.
    """
    self._impl.bind_weights(jax_arrays)

  def unbind_weights(self) -> None:
    """Releases all bound device buffer holds without tearing down staging.

    Host staging buffers, listeners, and transport endpoints stay alive for a
    later `bind_weights()`. After unbinding, `d2h()`, `h2d()`, and any push
    that must read device buffers raise until `bind_weights()` is called again.

    Once `d2h()` finishes, `unbind_weights()` may be called while a
    `skip_d2h=True` transfer streams from host memory (await that transfer
    before calling `bind_weights()` / `d2h()` for the next sync).
    """
    if self._impl is None:
      return
    self._impl.unbind_weights()

  def get_host_buffer(self, layer_idx: int = 0, shard_idx: int = 0) -> any:
    """Returns a zero-copy Host-side CPU NumPy ndarray view of the C++ staging buffer.

    The view keeps the native synchronizer, with its ports, threads and host
    staging memory, alive for as long as the view or any array sharing its
    memory exists, even after `shutdown()`. Do not hand the view to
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
      g_to_l = {int(g): idx for idx, g in enumerate(self._global_shard_indices)}
      normalized = []
      for ep in eps:
        raw_shards = ep.get("shards", [])
        local_shards = [g_to_l.get(int(s), int(s)) for s in raw_shards]
        normalized.append({
            **ep,
            "shards": local_shards,
            "global_shards": list(raw_shards),
        })
      return normalized
    return eps

  @property
  def local_port(self) -> Optional[int]:
    """Returns the active local port assigned to the transceiving sockets server."""
    if self._impl is None:
      return None
    return self._impl.local_port

  @property
  def listener_port(self) -> Optional[int]:
    """Returns the active local port assigned to the C++ Listener."""
    if self._impl is None:
      return None
    return self._impl.listener_port

  @property
  def is_listener_active(self) -> bool:
    """Returns whether the native C++ Listener is actively running."""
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
    """Returns the sharded devices count per layer."""
    return self._impl.num_shards

  @property
  def slice_byte_size(self) -> int:
    """Returns the slice capacity per device block."""
    return self._impl.slice_byte_size

  def get_metrics(self) -> dict[str, float | int]:
    """Returns a dictionary of internal performance metrics."""
    return weight_sync_common.metrics_to_dict(self._impl.get_metrics())

  def reset_metrics(self) -> None:
    """Resets all recorded internal metrics."""
    self._impl.reset_metrics()

  @classmethod
  def configure_telemetry(cls, backends: Optional[List[str]] = None) -> None:
    """Configures active C++ telemetry backends."""
    _weight_synchronizer.configure_telemetry(backends)

  @classmethod
  def get_and_reset_metric_samples(cls) -> Dict[str, List[float]]:
    """Extracts and resets buffered telemetry metric samples across all backends."""
    return _weight_synchronizer.get_and_reset_metric_samples()

  @classmethod
  def get_raiden_metrics_prometheus_text(cls) -> str:
    """Exports Prometheus text snapshot of TPU Raiden metrics."""
    return _weight_synchronizer.get_raiden_metrics_prometheus_text()

  @classmethod
  def flush_cloud_logging(
      cls, phase: str, uuid: int = 0, req_id: str = ""
  ) -> str:
    """Flushes buffered telemetry metrics to Cloud Logging (stdout JSON) if enabled."""
    return _weight_synchronizer.flush_cloud_logging(phase, uuid, req_id)

  def shutdown(self) -> None:
    """Drops this wrapper's reference to the C++ synchronizer instance.

    The native synchronizer, with its ports, threads and host staging memory,
    is destroyed once its last reference is gone, including any view returned
    by `get_host_buffer()`. Until then it keeps running.
    """
    self._impl = None

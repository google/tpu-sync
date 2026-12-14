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

"""V1 WeightSynchronizer helpers shared by the JAX and Torch Python APIs.

These helpers encode V1 `WeightSynchronizer` invariants (transfer `uuid` in
`[0, 2**64)` including `0` and `None`, positional layer indices, and appended
host-only delta patch layers). V2 `WeightTransferEngine` uses different bounds
and name-sorted `LayoutSet` / `HostStagingStore` metadata and should not reuse
them directly.
"""

from collections.abc import Mapping, Sequence
import numbers
from typing import Any

UINT32_MAX = (1 << 32) - 1
INT64_MAX = (1 << 63) - 1
UINT64_MAX = (1 << 64) - 1

# Keys every `delta_layers` entry carries; a framework may require more.
DELTA_LAYER_BASE_KEYS = frozenset({"patch_capacity", "sender_shards"})


def require_int(
    value: Any,
    name: str,
    *,
    min_value: int = 0,
    max_value: int | None = None,
) -> int:
  """Converts an integer (rejecting bool) within `[min_value, max_value]`.

  Accepts Python ints and NumPy integer scalars (`numbers.Integral`), as the
  FFI does, and rejects `bool` and `numpy.bool_`.
  """
  if isinstance(value, bool) or not isinstance(value, numbers.Integral):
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


def require_int_sequence(
    value: Any, name: str, *, min_value: int, max_value: int | None = None
) -> list[int]:
  """Converts a non-string sequence of integers with `require_int`."""
  if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
    raise ValueError(
        f"{name} must be a sequence of ints, got {type(value).__name__}"
    )
  return [
      require_int(
          n, f"{name}[{dim_idx}]", min_value=min_value, max_value=max_value
      )
      for dim_idx, n in enumerate(value)
  ]


def require_uuid(uuid: Any) -> int | None:
  """Validates a V1 transfer `uuid` in `[0, 2**64)`; `None` passes through.

  V1 `WeightSynchronizer` allows `0` and `[0, 2**64)` (unlike V2
  `WeightTransferEngine`, which requires `[1, 2**63)`).
  """
  if uuid is None:
    return None
  return require_int(uuid, "uuid", min_value=0, max_value=UINT64_MAX)


def require_layer_idx(layer_idx: Any, num_weight_layers: int) -> int:
  """Validates a weight layer index in `[0, num_weight_layers)`."""
  return require_int(layer_idx, "layer_idx", max_value=num_weight_layers - 1)


def check_delta_layers_mapping(delta_layers: Any) -> None:
  """Raises ValueError unless `delta_layers` is a mapping or None."""
  if delta_layers is not None and not isinstance(delta_layers, Mapping):
    raise ValueError(
        "delta_layers must be a mapping or None, got"
        f" {type(delta_layers).__name__}"
    )


def delta_layer_indices(
    delta_layers: Mapping[int, Any], num_layers: int
) -> list[int]:
  """Returns the validated keys of `delta_layers` in ascending order.

  Raises:
    ValueError: If a key is not a non-bool integer in `[0, num_layers)`.
  """
  indices = []
  for raw_idx in delta_layers:
    layer_idx = require_int(raw_idx, "delta_layers key", min_value=0)
    if layer_idx >= num_layers:
      raise ValueError(
          f"delta_layers names layer {layer_idx}, but there are"
          f" {num_layers} layers"
      )
    indices.append(layer_idx)
  return sorted(indices)


def parse_delta_layer_spec(
    layer_idx: int,
    spec: Any,
    *,
    extra_keys: frozenset[str] = frozenset(),
) -> tuple[int, list[int]]:
  """Validates one `delta_layers` entry's keys, capacity and sender shards.

  Args:
    layer_idx: The entry's weight layer index, for error messages.
    spec: The entry; must be a mapping with exactly `DELTA_LAYER_BASE_KEYS |
      extra_keys`.
    extra_keys: Framework-specific keys the entry must also carry; the caller
      validates their values.

  Returns:
    `(patch_capacity, sender_shards)` as validated ints.

  Raises:
    ValueError: If `spec` is not a mapping, its key set differs, or
      `patch_capacity` / `sender_shards` fail type or range checks.
  """
  if not isinstance(spec, Mapping):
    raise ValueError(
        f"delta layer {layer_idx}: spec must be a mapping, got"
        f" {type(spec).__name__}"
    )
  expected_keys = DELTA_LAYER_BASE_KEYS | extra_keys
  keys = set(spec.keys())
  if keys != expected_keys:
    missing = sorted(expected_keys - keys, key=repr)
    extra = sorted(keys - expected_keys, key=repr)
    raise ValueError(
        f"delta layer {layer_idx}: invalid keys (missing={missing},"
        f" unexpected={extra})"
    )
  patch_capacity = require_int(
      spec["patch_capacity"],
      f"delta layer {layer_idx} patch_capacity",
      min_value=1,
      max_value=UINT32_MAX,
  )
  sender_shards = require_int_sequence(
      spec["sender_shards"],
      f"delta layer {layer_idx} sender_shards",
      min_value=1,
      max_value=INT64_MAX,
  )
  return patch_capacity, sender_shards


def delta_patch_layers_to_dicts(
    patch_layers: Sequence[tuple[int, int, int, int, Sequence[int]]],
) -> list[dict[str, Any]]:
  """Converts native `delta_patch_layers()` tuples into dicts.

  Each native tuple is `(patch_layer_idx, weight_layer_idx, patch_capacity,
  segment_words, segments_per_shard)`.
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
      ) in patch_layers
  ]


def _bandwidth_gbps(num_bytes: int, time_ms: float) -> float:
  """Returns `num_bytes` over `time_ms` in GB/s, or 0.0 if nothing was moved."""
  if num_bytes <= 0:
    return 0.0
  return (num_bytes / 1e9) / max(time_ms / 1000.0, 1e-9)


def metrics_to_dict(m: Any) -> dict[str, float | int]:
  """Converts a native `WeightSyncMetrics` into the `get_metrics()` dict.

  Shared by the JAX and Torch `WeightSynchronizer` wrappers. Each framework
  extension binds its own `WeightSyncMetrics` class with the same fields, so
  `m` is accepted by duck typing.

  Args:
    m: A `WeightSyncMetrics` returned by a native `WeightSynchronizer`.

  Returns:
    The raw `last_*`, `total_*` and call count fields, plus `*_bandwidth_gbps`
    values derived from the matching bytes and time fields. For
    `last_delta_{validate,apply,h2d}_ms` (0.0 for FULL rounds): with
    `auto_h2d=True`, they report cumulative per-layer max-shard work time
    (summed across patched layers, not wall-clock span, since layers overlap
    with each other and network receive); with `auto_h2d=False`, validate and
    apply report the round's wall-clock phase spans and `last_delta_h2d_ms` is
    0.0 (H2D runs via explicit `h2d()`). `last_h2h_recv_span_ms` reports the
    receiver's single-host monotonic network receive wall span (first chunk
    read start to last chunk read end for legacy transfers; 0.0 when no
    transport span is recorded), and `last_h2d_{active,span,work}_ms` report
    merged active union, wall envelope, and cumulative per-layer H2D times
    (from `H2dShard()` entry to async copy completion, including host tiling
    and per-shard scratchpad wait when tiled at H2D time) symmetrically across
    FULL and DELTA rounds.
  """
  return {
      "last_d2h_time_ms": m.last_d2h_time_ms,
      "last_h2d_time_ms": m.last_h2d_time_ms,
      "last_h2h_time_ms": m.last_h2h_time_ms,
      "last_staging_time_ms": m.last_staging_time_ms,
      "last_tiling_time_ms": m.last_tiling_time_ms,
      "last_detiling_time_ms": m.last_detiling_time_ms,
      "last_total_push_resharded_time_ms": m.last_total_push_resharded_time_ms,
      "last_d2h_bytes": m.last_d2h_bytes,
      "last_h2d_bytes": m.last_h2d_bytes,
      "last_h2h_bytes": m.last_h2h_bytes,
      "last_tiled_bytes": m.last_tiled_bytes,
      "last_detiled_bytes": m.last_detiled_bytes,
      "total_d2h_time_ms": m.total_d2h_time_ms,
      "total_h2d_time_ms": m.total_h2d_time_ms,
      "total_h2h_time_ms": m.total_h2h_time_ms,
      "total_staging_time_ms": m.total_staging_time_ms,
      "total_tiling_time_ms": m.total_tiling_time_ms,
      "total_detiling_time_ms": m.total_detiling_time_ms,
      "total_push_resharded_time_ms": m.total_push_resharded_time_ms,
      "total_d2h_bytes": m.total_d2h_bytes,
      "total_h2d_bytes": m.total_h2d_bytes,
      "total_h2h_bytes": m.total_h2h_bytes,
      "total_tiled_bytes": m.total_tiled_bytes,
      "total_detiled_bytes": m.total_detiled_bytes,
      "d2h_call_count": m.d2h_call_count,
      "push_resharded_call_count": m.push_resharded_call_count,
      "last_delta_applied_elements": m.last_delta_applied_elements,
      "last_delta_validate_ms": m.last_delta_validate_ms,
      "last_delta_apply_ms": m.last_delta_apply_ms,
      "last_delta_h2d_ms": m.last_delta_h2d_ms,
      "last_h2h_recv_span_ms": m.last_h2h_recv_span_ms,
      "last_h2d_active_ms": m.last_h2d_active_ms,
      "last_h2d_span_ms": m.last_h2d_span_ms,
      "last_h2d_work_ms": m.last_h2d_work_ms,
      "d2h_bandwidth_gbps": _bandwidth_gbps(
          m.last_d2h_bytes, m.last_d2h_time_ms
      ),
      "h2d_bandwidth_gbps": _bandwidth_gbps(
          m.last_h2d_bytes, m.last_h2d_time_ms
      ),
      "h2h_bandwidth_gbps": _bandwidth_gbps(
          m.last_h2h_bytes, m.last_h2h_time_ms
      ),
      "total_h2h_bandwidth_gbps": _bandwidth_gbps(
          m.total_h2h_bytes, m.total_h2h_time_ms
      ),
      "tiling_bandwidth_gbps": _bandwidth_gbps(
          m.last_tiled_bytes, m.last_tiling_time_ms
      ),
      "detiling_bandwidth_gbps": _bandwidth_gbps(
          m.last_detiled_bytes, m.last_detiling_time_ms
      ),
  }

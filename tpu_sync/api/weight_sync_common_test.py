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

import types

from absl.testing import absltest

from tpu_sync.api import weight_sync_common

# Every field bound on the native `WeightSyncMetrics`.
_METRIC_FIELDS = (
    "last_d2h_time_ms",
    "last_h2d_time_ms",
    "last_h2h_time_ms",
    "last_staging_time_ms",
    "last_tiling_time_ms",
    "last_detiling_time_ms",
    "last_total_push_resharded_time_ms",
    "last_d2h_bytes",
    "last_h2d_bytes",
    "last_h2h_bytes",
    "last_tiled_bytes",
    "last_detiled_bytes",
    "total_d2h_time_ms",
    "total_h2d_time_ms",
    "total_h2h_time_ms",
    "total_staging_time_ms",
    "total_tiling_time_ms",
    "total_detiling_time_ms",
    "total_push_resharded_time_ms",
    "total_d2h_bytes",
    "total_h2d_bytes",
    "total_h2h_bytes",
    "total_tiled_bytes",
    "total_detiled_bytes",
    "d2h_call_count",
    "push_resharded_call_count",
    "last_delta_applied_elements",
    "last_delta_validate_ms",
    "last_delta_apply_ms",
    "last_delta_h2d_ms",
    "last_h2h_recv_span_ms",
    "last_h2d_active_ms",
    "last_h2d_span_ms",
    "last_h2d_work_ms",
)


class WeightSyncCommonTest(absltest.TestCase):

  def test_metrics_to_dict(self):
    fields = {name: 0 for name in _METRIC_FIELDS}
    fields.update(
        last_d2h_time_ms=2.0,
        last_d2h_bytes=4_000_000,
        last_h2d_time_ms=4.0,
        last_h2d_bytes=2_000_000,
        total_h2d_time_ms=10.0,
        total_h2d_bytes=6_000_000,
        total_h2h_time_ms=1.0,
        total_h2h_bytes=3_000_000,
        d2h_call_count=3,
        last_delta_applied_elements=42,
        last_delta_validate_ms=1.25,
        last_delta_apply_ms=2.5,
        last_delta_h2d_ms=3.75,
        last_h2h_recv_span_ms=12.5,
        last_h2d_active_ms=3.25,
        last_h2d_span_ms=5.5,
        last_h2d_work_ms=7.75,
    )
    # Bytes recorded with zero time must not divide by zero.
    fields.update(last_tiling_time_ms=0.0, last_tiled_bytes=1_000)

    d = weight_sync_common.metrics_to_dict(types.SimpleNamespace(**fields))

    # Every native field is passed through unchanged.
    for name, value in fields.items():
      self.assertEqual(d[name], value, name)
    # 4 MB in 2 ms is 2 GB/s; 2 MB in 4 ms is 0.5 GB/s.
    self.assertAlmostEqual(d["d2h_bandwidth_gbps"], 2.0)
    self.assertAlmostEqual(d["h2d_bandwidth_gbps"], 0.5)
    self.assertAlmostEqual(d["total_h2h_bandwidth_gbps"], 3.0)
    # No bytes moved means no bandwidth, regardless of the time.
    self.assertEqual(d["h2h_bandwidth_gbps"], 0.0)
    self.assertEqual(d["detiling_bandwidth_gbps"], 0.0)
    self.assertGreater(d["tiling_bandwidth_gbps"], 0.0)


class DeltaHelpersTest(absltest.TestCase):

  def test_require_int_accepts_integral_and_rejects_bool_and_range(self):
    self.assertEqual(weight_sync_common.require_int(3, "x"), 3)
    self.assertEqual(
        weight_sync_common.require_int(7, "x", min_value=7, max_value=7), 7
    )
    for bad in (True, False, 1.5, "1", None):
      with self.assertRaisesRegex(ValueError, "x must be an int"):
        weight_sync_common.require_int(bad, "x")
    with self.assertRaisesRegex(ValueError, "x must be >= 1"):
      weight_sync_common.require_int(0, "x", min_value=1)
    with self.assertRaisesRegex(ValueError, "x must be <= 4"):
      weight_sync_common.require_int(5, "x", max_value=4)

  def test_require_int_sequence(self):
    self.assertEqual(
        weight_sync_common.require_int_sequence((4, 2), "s", min_value=1),
        [4, 2],
    )
    for bad in ("42", b"42", 42, {"a": 1}):
      with self.assertRaisesRegex(ValueError, "s must be a sequence of ints"):
        weight_sync_common.require_int_sequence(bad, "s", min_value=1)
    with self.assertRaisesRegex(ValueError, r"s\[1\] must be >= 1"):
      weight_sync_common.require_int_sequence([4, 0], "s", min_value=1)

  def test_require_uuid_and_layer_idx(self):
    self.assertIsNone(weight_sync_common.require_uuid(None))
    self.assertEqual(weight_sync_common.require_uuid(0), 0)
    self.assertEqual(
        weight_sync_common.require_uuid(weight_sync_common.UINT64_MAX),
        weight_sync_common.UINT64_MAX,
    )
    for bad in (True, -1, 1 << 64, 1.5, "1"):
      with self.assertRaisesRegex(ValueError, "uuid"):
        weight_sync_common.require_uuid(bad)
    self.assertEqual(weight_sync_common.require_layer_idx(1, 2), 1)
    for bad in (True, -1, 2, 99, 0.0, "0"):
      with self.assertRaisesRegex(ValueError, "layer_idx"):
        weight_sync_common.require_layer_idx(bad, 2)

  def test_delta_layers_mapping_and_indices(self):
    weight_sync_common.check_delta_layers_mapping(None)
    weight_sync_common.check_delta_layers_mapping({})
    with self.assertRaisesRegex(ValueError, "mapping or None"):
      weight_sync_common.check_delta_layers_mapping([])
    self.assertEqual(
        weight_sync_common.delta_layer_indices({2: {}, 0: {}}, 3), [0, 2]
    )
    with self.assertRaisesRegex(ValueError, "not bool"):
      weight_sync_common.delta_layer_indices({True: {}}, 3)
    with self.assertRaisesRegex(ValueError, ">= 0"):
      weight_sync_common.delta_layer_indices({-1: {}}, 3)
    with self.assertRaisesRegex(ValueError, "names layer 3, but there are 3"):
      weight_sync_common.delta_layer_indices({3: {}}, 3)

  def test_parse_delta_layer_spec(self):
    good = {"patch_capacity": 64, "sender_shards": (4, 4)}
    self.assertEqual(
        weight_sync_common.parse_delta_layer_spec(0, good), (64, [4, 4])
    )
    # Extra keys are required when asked for, and rejected otherwise.
    with_extra = {**good, "global_shape": [8, 8]}
    self.assertEqual(
        weight_sync_common.parse_delta_layer_spec(
            0, with_extra, extra_keys=frozenset({"global_shape"})
        ),
        (64, [4, 4]),
    )
    with self.assertRaisesRegex(ValueError, "unexpected=\\['global_shape'\\]"):
      weight_sync_common.parse_delta_layer_spec(0, with_extra)
    with self.assertRaisesRegex(ValueError, "missing=\\['global_shape'\\]"):
      weight_sync_common.parse_delta_layer_spec(
          0, good, extra_keys=frozenset({"global_shape"})
      )
    bad_cases = (
        ("not_a_mapping", "must be a mapping"),
        ({"patch_capacity": 64}, "invalid keys"),
        ({**good, 1: 2}, "invalid keys"),
        ({**good, "patch_capacity": True}, "not bool"),
        ({**good, "patch_capacity": 0}, ">= 1"),
        ({**good, "patch_capacity": 1 << 32}, "<="),
        ({**good, "sender_shards": "44"}, "sequence of ints"),
        ({**good, "sender_shards": [True, 4]}, "not bool"),
        ({**good, "sender_shards": [0, 4]}, ">= 1"),
    )
    for bad, pattern in bad_cases:
      with self.assertRaisesRegex(ValueError, pattern):
        weight_sync_common.parse_delta_layer_spec(0, bad)

  def test_delta_patch_layers_to_dicts(self):
    self.assertEqual(
        weight_sync_common.delta_patch_layers_to_dicts(
            [(2, 0, 64, 81, (4, 4)), (3, 1, 8, 25, (1,))]
        ),
        [
            {
                "patch_layer_idx": 2,
                "weight_layer_idx": 0,
                "patch_capacity": 64,
                "segment_words": 81,
                "segments_per_shard": [4, 4],
            },
            {
                "patch_layer_idx": 3,
                "weight_layer_idx": 1,
                "patch_capacity": 8,
                "segment_words": 25,
                "segments_per_shard": [1],
            },
        ],
    )
    self.assertEqual(weight_sync_common.delta_patch_layers_to_dicts([]), [])


if __name__ == "__main__":
  absltest.main()

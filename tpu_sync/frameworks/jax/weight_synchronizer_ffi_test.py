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

"""Unit tests for weight_synchronizer_ffi APIs.

The FFI round-trip tests need TPU devices. The CPU test target sets
`RAIDEN_FFI_TEST_ALLOW_CPU=1`, which skips them so that only the pure-Python
helper tests run there.
"""

import collections
import dataclasses
import importlib
import importlib.util
import math
import os
import socket
import struct
from unittest import mock
from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tpu_sync.frameworks.jax import weight_synchronizer_ffi

_ALLOW_CPU_ENV = "RAIDEN_FFI_TEST_ALLOW_CPU"


class WeightSynchronizerFfiTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if os.environ.get(_ALLOW_CPU_ENV) == "1":
      self.skipTest(f"FFI round trips need TPU devices ({_ALLOW_CPU_ENV}=1).")
    self.devices = jax.devices()
    self.num_devices = len(self.devices)
    self.mesh = jax.sharding.Mesh(np.array(self.devices), ("x",))
    self.weight_sharding = jax.sharding.NamedSharding(
        self.mesh, jax.sharding.PartitionSpec("x", None)
    )
    self.shard_idx = jax.device_put(
        jnp.arange(self.num_devices, dtype=jnp.int32),
        jax.sharding.NamedSharding(self.mesh, jax.sharding.PartitionSpec("x")),
    )

  def tearDown(self):
    weight_synchronizer_ffi.destroy_weight_synchronizer()
    os.environ.pop("RAIDEN_FFI_USE_DIRECT_DEVICE_BUFFER", None)
    super().tearDown()

  @parameterized.named_parameters(
      ("legacy", "0"),
      ("zerocopy", "1"),
  )
  def test_init_weight_synchronizer_and_d2h(self, direct_buffer_env):
    os.environ["RAIDEN_FFI_USE_DIRECT_DEVICE_BUFFER"] = direct_buffer_env
    w0 = jax.device_put(
        jnp.arange(self.num_devices * 16, dtype=jnp.bfloat16).reshape(
            self.num_devices, 16
        ),
        self.weight_sharding,
    )
    w1 = jax.device_put(
        jnp.ones((self.num_devices, 32), dtype=jnp.bfloat16),
        self.weight_sharding,
    )
    device_arrays = [w0, w1]
    slice_byte_sizes = jax.device_put(
        jnp.array([16 * 2, 32 * 2], dtype=jnp.int32),
        jax.sharding.NamedSharding(self.mesh, jax.sharding.PartitionSpec(None)),
    )

    meta = weight_synchronizer_ffi.init_weight_synchronizer_and_d2h(
        device_arrays=device_arrays,
        shard_idx=self.shard_idx,
        mesh=self.mesh,
        slice_byte_sizes=slice_byte_sizes,
        local_port=0,
        parallelism=1,
        num_layers=len(device_arrays),
        listener_port=0,
        num_shards=self.num_devices,
    )
    jax.block_until_ready(meta)

    meta_np = np.asarray(meta)
    self.assertEqual(meta_np.shape, (self.num_devices, 10))
    for rank in range(self.num_devices):
      self.assertGreater(int(meta_np[rank, 4]), 0)
      self.assertGreater(int(meta_np[rank, 5]), 0)

  @parameterized.named_parameters(
      ("legacy", "0"),
      ("zerocopy", "1"),
  )
  def test_d2h_and_h2d(self, direct_buffer_env):
    os.environ["RAIDEN_FFI_USE_DIRECT_DEVICE_BUFFER"] = direct_buffer_env
    src_w0 = jax.device_put(
        jnp.arange(self.num_devices * 16, dtype=jnp.bfloat16).reshape(
            self.num_devices, 16
        ),
        self.weight_sharding,
    )
    src_w1 = jax.device_put(
        jnp.full((self.num_devices, 32), 3.5, dtype=jnp.bfloat16),
        self.weight_sharding,
    )
    slice_byte_sizes = jax.device_put(
        jnp.array([16 * 2, 32 * 2], dtype=jnp.int32),
        jax.sharding.NamedSharding(self.mesh, jax.sharding.PartitionSpec(None)),
    )

    meta = weight_synchronizer_ffi.init_weight_synchronizer(
        device_arrays=[src_w0, src_w1],
        shard_idx=self.shard_idx,
        mesh=self.mesh,
        slice_byte_sizes=slice_byte_sizes,
        local_port=0,
        parallelism=1,
        num_layers=2,
        listener_port=0,
        num_shards=self.num_devices,
    )
    jax.block_until_ready(meta)

    d2h_w0 = weight_synchronizer_ffi.d2h(
        src_w0, self.shard_idx, self.mesh, layer_idx=0
    )
    d2h_w1 = weight_synchronizer_ffi.d2h(
        src_w1, self.shard_idx, self.mesh, layer_idx=1
    )
    jax.block_until_ready(d2h_w0)
    jax.block_until_ready(d2h_w1)

    dst_w0_init = jax.device_put(
        jnp.zeros_like(src_w0),
        self.weight_sharding,
    )
    dst_w1_init = jax.device_put(
        jnp.zeros_like(src_w1),
        self.weight_sharding,
    )

    dst_w0 = weight_synchronizer_ffi.h2d(
        dst_w0_init, self.shard_idx, self.mesh, layer_idx=0
    )
    dst_w1 = weight_synchronizer_ffi.h2d(
        dst_w1_init, self.shard_idx, self.mesh, layer_idx=1
    )
    jax.block_until_ready(dst_w0)
    jax.block_until_ready(dst_w1)

    np.testing.assert_array_equal(np.asarray(dst_w0), np.asarray(src_w0))
    np.testing.assert_array_equal(np.asarray(dst_w1), np.asarray(src_w1))

  def test_multi_d2h_and_h2d(self):
    os.environ["RAIDEN_FFI_USE_DIRECT_DEVICE_BUFFER"] = "0"
    src_arrays = [
        jax.device_put(
            jnp.full((self.num_devices, 16), i + 1, dtype=jnp.bfloat16),
            self.weight_sharding,
        )
        for i in range(4)
    ]
    slice_byte_sizes = jax.device_put(
        jnp.array([16 * 2] * 4, dtype=jnp.int32),
        jax.sharding.NamedSharding(self.mesh, jax.sharding.PartitionSpec(None)),
    )
    meta = weight_synchronizer_ffi.init_weight_synchronizer(
        device_arrays=src_arrays,
        shard_idx=self.shard_idx,
        mesh=self.mesh,
        slice_byte_sizes=slice_byte_sizes,
        local_port=0,
        parallelism=1,
        num_layers=4,
        listener_port=0,
        num_shards=self.num_devices,
    )
    jax.block_until_ready(meta)

    c0 = weight_synchronizer_ffi.multi_d2h(
        src_arrays[:2], self.shard_idx, self.mesh, start_layer_idx=0
    )
    c1 = weight_synchronizer_ffi.multi_d2h(
        src_arrays[2:], self.shard_idx, self.mesh, start_layer_idx=2
    )
    jax.block_until_ready(c0)
    jax.block_until_ready(c1)

    for layer_idx, src in enumerate(src_arrays):
      dst = weight_synchronizer_ffi.h2d(
          jax.device_put(jnp.zeros_like(src), self.weight_sharding),
          self.shard_idx,
          self.mesh,
          layer_idx=layer_idx,
      )
      jax.block_until_ready(dst)
      np.testing.assert_array_equal(np.asarray(dst), np.asarray(src))

  @parameterized.named_parameters(
      ("legacy", "0"),
      ("zerocopy", "1"),
  )
  def test_multi_h2d(self, direct_buffer_env):
    os.environ["RAIDEN_FFI_USE_DIRECT_DEVICE_BUFFER"] = direct_buffer_env
    src_w0 = jax.device_put(
        jnp.arange(self.num_devices * 16, dtype=jnp.bfloat16).reshape(
            self.num_devices, 16
        ),
        self.weight_sharding,
    )
    src_w1 = jax.device_put(
        jnp.full((self.num_devices, 32), 7.25, dtype=jnp.bfloat16),
        self.weight_sharding,
    )
    src_arrays = [src_w0, src_w1]
    slice_byte_sizes = jax.device_put(
        jnp.array([16 * 2, 32 * 2], dtype=jnp.int32),
        jax.sharding.NamedSharding(self.mesh, jax.sharding.PartitionSpec(None)),
    )

    meta = weight_synchronizer_ffi.init_weight_synchronizer_and_d2h(
        device_arrays=src_arrays,
        shard_idx=self.shard_idx,
        mesh=self.mesh,
        slice_byte_sizes=slice_byte_sizes,
        local_port=0,
        parallelism=1,
        num_layers=len(src_arrays),
        listener_port=0,
        num_shards=self.num_devices,
    )
    jax.block_until_ready(meta)

    dst_templates = [
        jax.device_put(jnp.zeros_like(arr), self.weight_sharding)
        for arr in src_arrays
    ]
    restored = weight_synchronizer_ffi.multi_h2d(
        dst_templates, self.shard_idx, self.mesh
    )
    for orig, rest in zip(src_arrays, restored):
      jax.block_until_ready(rest)
      np.testing.assert_array_equal(np.asarray(rest), np.asarray(orig))

  @parameterized.named_parameters(
      ("legacy", "0"),
      ("direct_device_buffer", "1"),
  )
  def test_init_weight_synchronizer_multi_layer_bind(self, direct_buffer_env):
    os.environ["RAIDEN_FFI_USE_DIRECT_DEVICE_BUFFER"] = direct_buffer_env
    src_w0 = jax.device_put(
        jnp.arange(self.num_devices * 16, dtype=jnp.bfloat16).reshape(
            self.num_devices, 16
        ),
        self.weight_sharding,
    )
    src_w1 = jax.device_put(
        jnp.full((self.num_devices, 32), 3.5, dtype=jnp.bfloat16),
        self.weight_sharding,
    )
    src_arrays = [src_w0, src_w1]
    slice_byte_sizes = jax.device_put(
        jnp.array([16 * 2, 32 * 2], dtype=jnp.int32),
        jax.sharding.NamedSharding(self.mesh, jax.sharding.PartitionSpec(None)),
    )

    meta = weight_synchronizer_ffi.init_weight_synchronizer(
        device_arrays=src_arrays,
        shard_idx=self.shard_idx,
        mesh=self.mesh,
        slice_byte_sizes=slice_byte_sizes,
        local_port=0,
        parallelism=1,
        num_layers=len(src_arrays),
        listener_port=0,
        num_shards=self.num_devices,
    )
    meta_np = np.asarray(meta).reshape(-1, 10)
    self.assertEqual(meta_np.shape, (self.num_devices, 10))
    for row in meta_np:
      self.assertGreater(int(row[4]), 0)
      self.assertGreater(int(row[5]), 0)


@dataclasses.dataclass(frozen=True)
class _FakeDevice:
  """Minimal stand-in for a jax.Device in a multi-process mesh."""

  process_index: int
  id: int
  numa_node: int | None = None


@dataclasses.dataclass
class _FakeMesh:
  """Minimal stand-in for a jax.sharding.Mesh over `_FakeDevice`s."""

  devices: np.ndarray

  @property
  def axis_names(self) -> tuple[str, ...]:
    return tuple(f"axis_{i}" for i in range(self.devices.ndim))


class DeriveHostSlotsTest(absltest.TestCase):

  def _assert_each_host_owns_exactly_slots_0_to_n(
      self, host_indices: np.ndarray, local_slots: np.ndarray, num_shards: int
  ) -> None:
    slots_by_host = collections.defaultdict(list)
    for host_idx, slot in zip(host_indices.flat, local_slots.flat):
      slots_by_host[int(host_idx)].append(int(slot))
    for host_idx, slots in slots_by_host.items():
      self.assertEqual(
          sorted(slots),
          list(range(num_shards)),
          f"host_idx={host_idx} slots={slots}",
      )

  def test_single_process_mesh_groups_contiguous_runs_of_num_shards(self):
    devices = np.array(jax.devices())
    self.assertLen(devices, 8)
    self.assertLen({d.process_index for d in devices}, 1)

    host_indices, local_slots = weight_synchronizer_ffi._derive_host_slots(
        devices, num_shards=4
    )

    self.assertEqual(host_indices.tolist(), [0, 0, 0, 0, 1, 1, 1, 1])
    self.assertEqual(local_slots.tolist(), [0, 1, 2, 3, 0, 1, 2, 3])
    self._assert_each_host_owns_exactly_slots_0_to_n(
        host_indices, local_slots, num_shards=4
    )

  def test_single_process_mesh_single_synchronizer_for_all_devices(self):
    devices = np.array(jax.devices())
    self.assertLen(devices, 8)

    host_indices, local_slots = weight_synchronizer_ffi._derive_host_slots(
        devices, num_shards=8
    )

    self.assertEqual(host_indices.tolist(), [0] * 8)
    self.assertEqual(local_slots.tolist(), list(range(8)))
    self._assert_each_host_owns_exactly_slots_0_to_n(
        host_indices, local_slots, num_shards=8
    )

  def test_single_process_2d_mesh_uses_flat_row_major_order(self):
    devices = np.array(jax.devices()).reshape(2, 4)

    host_indices, local_slots = weight_synchronizer_ffi._derive_host_slots(
        devices, num_shards=4
    )

    self.assertEqual(host_indices.shape, (2, 4))
    self.assertEqual(host_indices.tolist(), [[0, 0, 0, 0], [1, 1, 1, 1]])
    self.assertEqual(local_slots.tolist(), [[0, 1, 2, 3], [0, 1, 2, 3]])
    self._assert_each_host_owns_exactly_slots_0_to_n(
        host_indices, local_slots, num_shards=4
    )

  def test_single_process_mesh_rejects_num_shards_not_dividing_devices(self):
    devices = np.array(jax.devices())
    self.assertLen(devices, 8)
    with self.assertRaisesRegex(
        ValueError, "8 devices, which is not a multiple of num_shards=3"
    ):
      weight_synchronizer_ffi._derive_host_slots(devices, num_shards=3)

  def test_rejects_non_positive_num_shards(self):
    devices = np.array(jax.devices())
    with self.assertRaisesRegex(ValueError, "num_shards must be positive"):
      weight_synchronizer_ffi._derive_host_slots(devices, num_shards=0)

  def test_multi_process_mesh_uses_process_index_and_rank_within_process(
      self,
  ):
    # 2 processes x 4 devices, interleaved along the minor mesh axis so that
    # a process's devices are NOT a contiguous run in flat order.
    devices = np.empty((2, 4), dtype=object)
    for row in range(2):
      for col in range(4):
        devices[row, col] = _FakeDevice(process_index=col % 2, id=row * 4 + col)

    host_indices, local_slots = weight_synchronizer_ffi._derive_host_slots(
        devices, num_shards=4
    )

    self.assertEqual(host_indices.tolist(), [[0, 1, 0, 1], [0, 1, 0, 1]])
    self.assertEqual(local_slots.tolist(), [[0, 0, 1, 1], [2, 2, 3, 3]])
    self._assert_each_host_owns_exactly_slots_0_to_n(
        host_indices, local_slots, num_shards=4
    )

  def test_multi_process_mesh_rejects_process_not_owning_num_shards(self):
    devices = np.array(
        [_FakeDevice(process_index=0, id=i) for i in range(5)]
        + [_FakeDevice(process_index=1, id=5 + i) for i in range(3)]
    )
    with self.assertRaisesRegex(
        ValueError, "process_index 0 owns 5 mesh devices but num_shards=4"
    ):
      weight_synchronizer_ffi._derive_host_slots(devices, num_shards=4)

  def test__prepare_shard_info_packs_slot_host_and_global_mesh_columns(self):
    mesh = jax.sharding.Mesh(np.array(jax.devices()).reshape(2, 4), ("x", "y"))
    shard_idx = jax.device_put(
        jnp.arange(8, dtype=jnp.int32).reshape(2, 4),
        jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("x", "y")),
    )

    packed = weight_synchronizer_ffi._prepare_shard_info(
        shard_idx, mesh, num_shards=4
    )

    packed_np = np.asarray(packed)
    self.assertEqual(packed_np.shape, (2, 4, 8))
    self.assertTrue(
        packed.sharding.is_equivalent_to(
            jax.sharding.NamedSharding(
                mesh, jax.sharding.PartitionSpec("x", "y", None)
            ),
            packed_np.ndim,
        )
    )
    self.assertEqual(packed_np[..., 0].tolist(), [[0, 1, 2, 3], [4, 5, 6, 7]])
    self.assertEqual(packed_np[..., 1].tolist(), [[0, 1, 2, 3], [0, 1, 2, 3]])
    self.assertEqual(packed_np[..., 2].tolist(), [[0, 0, 0, 0], [1, 1, 1, 1]])
    self.assertEqual(packed_np[..., 3].tolist(), [[0, 1, 2, 3], [4, 5, 6, 7]])
    # Every device carries the sockets of its host's slots; host h is mesh row
    # h.
    device_numa_nodes = weight_synchronizer_ffi._resolve_device_numa_nodes(mesh)
    for row in range(2):
      for col in range(4):
        self.assertEqual(
            packed_np[row, col, 4:].tolist(), device_numa_nodes[row].tolist()
        )
    if jax.default_backend() == "cpu":
      # CPU devices report no numa_node.
      self.assertEqual(packed_np[..., 4:].tolist(), [[[-1] * 4] * 4] * 2)


class DeviceNumaNodesTest(absltest.TestCase):

  def test_resolve_reads_numa_node_attribute_and_marks_others_unknown(self):
    devices = np.array([
        _FakeDevice(process_index=0, id=0, numa_node=0),
        _FakeDevice(process_index=0, id=1, numa_node=1),
        _FakeDevice(process_index=0, id=2, numa_node=None),
        _FakeDevice(process_index=0, id=3, numa_node=-1),
    ]).reshape(2, 2)

    numa_nodes = weight_synchronizer_ffi._resolve_device_numa_nodes(
        _FakeMesh(devices)
    )

    self.assertEqual(numa_nodes.dtype, np.int32)
    self.assertEqual(numa_nodes.tolist(), [[0, 1], [-1, -1]])

  def test_derive_slot_numa_nodes_single_process_contiguous_hosts(self):
    host_indices = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    local_slots = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    numa_by_device = np.array([0, 0, 1, 1, 1, 1, -1, 0])

    slot_numa_nodes = weight_synchronizer_ffi._derive_slot_numa_nodes(
        numa_by_device, host_indices, local_slots, num_shards=4
    )

    self.assertEqual(
        slot_numa_nodes.tolist(), [[0, 0, 1, 1]] * 4 + [[1, 1, -1, 0]] * 4
    )

  def test_derive_slot_numa_nodes_multi_process_interleaved_hosts(self):
    # Same interleaved layout as
    # test_multi_process_mesh_uses_process_index_and_rank_within_process.
    host_indices = np.array([[0, 1, 0, 1], [0, 1, 0, 1]])
    local_slots = np.array([[0, 0, 1, 1], [2, 2, 3, 3]])
    numa_by_device = np.array([[0, 1, 0, 1], [1, 0, 1, 0]])

    slot_numa_nodes = weight_synchronizer_ffi._derive_slot_numa_nodes(
        numa_by_device, host_indices, local_slots, num_shards=4
    )

    host_0, host_1 = [0, 0, 1, 1], [1, 1, 0, 0]
    self.assertEqual(
        slot_numa_nodes.tolist(),
        [[host_0, host_1, host_0, host_1], [host_0, host_1, host_0, host_1]],
    )

  def test_derive_slot_numa_nodes_rejects_mismatched_shapes(self):
    with self.assertRaisesRegex(ValueError, "must have the same shape"):
      weight_synchronizer_ffi._derive_slot_numa_nodes(
          np.zeros(4), np.zeros(4), np.zeros(3), num_shards=4
      )

  def test_decode_ip_empty(self):
    self.assertEqual(weight_synchronizer_ffi._decode_ip([0, 0, 0, 0]), "")

  def test_decode_ip_ipv4_mapped(self):
    self.assertEqual(
        weight_synchronizer_ffi._decode_ip([0, 0, -65536, 0x0100007F]),
        "127.0.0.1",
    )

  def test_decode_ip_ipv6(self):
    packed = socket.inet_pton(socket.AF_INET6, "2001:db8::1")
    words = list(struct.unpack("<4i", packed))
    self.assertEqual(weight_synchronizer_ffi._decode_ip(words), "[2001:db8::1]")

  def test_start_weight_synchronizer_multihost_mesh(self):
    devices = np.array(
        [_FakeDevice(process_index=i // 4, id=i) for i in range(8)]
    )
    mesh = _FakeMesh(devices)

    def _ip_words(ip):
      if ":" in ip:
        packed = socket.inet_pton(socket.AF_INET6, ip)
      else:
        packed = (
            b"\x00" * 10 + b"\xff\xff" + socket.inet_pton(socket.AF_INET, ip)
        )
      return list(struct.unpack("<4i", packed))

    def mock_init(*args, **kwargs):
      del args, kwargs
      rows = []
      for m in range(8):
        host = m // 4
        slot = m % 4
        if host == 0:
          data_ip = "10.0.0.2" if slot < 2 else "10.0.0.4"
          ctrl_ip = "10.128.0.5"
        else:
          data_ip = "10.0.1.2" if slot < 2 else "10.0.1.4"
          ctrl_ip = "10.128.1.5"

        row = _ip_words(data_ip) + [1000 + m, 39000] + _ip_words(ctrl_ip)
        rows.append(row)
      return np.array(rows, dtype=np.int32)

    original_init = weight_synchronizer_ffi.init_weight_synchronizer
    weight_synchronizer_ffi.init_weight_synchronizer = mock_init
    try:
      eps = weight_synchronizer_ffi.start_weight_synchronizer(
          [jnp.zeros(1)],
          mesh,
          shard_idx=jnp.zeros(8, dtype=np.int32),
          slice_byte_sizes=jnp.zeros(1, dtype=np.int32),
      )
      self.assertLen(eps.hosts, 2)

      self.assertEqual(eps.hosts[0].host_index, 0)
      self.assertEqual(eps.hosts[0].control_address, "10.128.0.5:39000")
      self.assertLen(eps.hosts[0].shards, 4)
      self.assertEqual(eps.hosts[0].shards[0].data_address, "10.0.0.2:1000")
      self.assertEqual(eps.hosts[0].shards[3].data_address, "10.0.0.4:1003")
      self.assertEqual(eps.hosts[0].devices, tuple(devices[0:4]))

      self.assertEqual(eps.hosts[1].host_index, 1)
      self.assertEqual(eps.hosts[1].control_address, "10.128.1.5:39000")

      shards_list, ctrl_str = eps.single_unit_registration()
      self.assertLen(shards_list, 8)
      self.assertEqual(shards_list[0], "10.0.0.2:1000")
      self.assertEqual(shards_list[7], "10.0.1.4:1007")
      self.assertEqual(ctrl_str, "10.128.0.5:39000,10.128.1.5:39000")
    finally:
      weight_synchronizer_ffi.init_weight_synchronizer = original_init

  def test_start_weight_synchronizer_auto_derive_and_d2h(self):
    devices = np.array([_FakeDevice(process_index=0, id=i) for i in range(2)])
    mesh = _FakeMesh(devices)

    def _ip_words(ip):
      packed = b"\x00" * 10 + b"\xff\xff" + socket.inet_pton(socket.AF_INET, ip)
      return list(struct.unpack("<4i", packed))

    called_with = {}

    def mock_init_d2h(*args, **kwargs):
      called_with["args"] = args
      called_with["kwargs"] = kwargs
      rows = []
      for _ in range(2):
        rows.append(
            _ip_words("127.0.0.1") + [1000, 2000] + _ip_words("127.0.0.1")
        )
      return np.array(rows, dtype=np.int32)

    original_init = weight_synchronizer_ffi.init_weight_synchronizer_and_d2h
    weight_synchronizer_ffi.init_weight_synchronizer_and_d2h = mock_init_d2h
    try:
      weight_synchronizer_ffi.start_weight_synchronizer(
          [jnp.zeros((2, 2)), jnp.zeros(2)],
          mesh,
          d2h=True,
          shard_idx=jnp.zeros(2, dtype=np.int32),
          slice_byte_sizes=jnp.zeros(2, dtype=np.int32),
      )
      self.assertIsNotNone(called_with.get("kwargs"))
      self.assertEqual(called_with["kwargs"]["num_shards"], 2)
      self.assertEqual(called_with["kwargs"]["num_layers"], 2)
      self.assertIsNotNone(called_with["args"][1])
      self.assertIsNotNone(called_with["args"][3])
    finally:
      weight_synchronizer_ffi.init_weight_synchronizer_and_d2h = original_init

  def test_start_weight_synchronizer_error_cases(self):
    devices = np.array([_FakeDevice(process_index=0, id=i) for i in range(2)])
    mesh = _FakeMesh(devices)

    with self.assertRaisesRegex(ValueError, "listener_port cannot be < 0"):
      weight_synchronizer_ffi.start_weight_synchronizer(
          [jnp.zeros(1)], mesh, listener_port=-1
      )

    with self.assertRaisesRegex(ValueError, "pre-packed shard_idx"):
      weight_synchronizer_ffi.start_weight_synchronizer(
          [jnp.zeros(1)], mesh, shard_idx=jnp.zeros((1, 1))
      )

    def _ip_words(ip):
      packed = b"\x00" * 10 + b"\xff\xff" + socket.inet_pton(socket.AF_INET, ip)
      return list(struct.unpack("<4i", packed))

    def mock_init_empty(*args, **kwargs):
      del args, kwargs
      return np.array(
          [
              _ip_words("127.0.0.1") + [1000, 2000] + [0, 0, 0, 0],
              _ip_words("127.0.0.1") + [1001, 2000] + [0, 0, 0, 0],
          ],
          dtype=np.int32,
      )

    original_init = weight_synchronizer_ffi.init_weight_synchronizer
    weight_synchronizer_ffi.init_weight_synchronizer = mock_init_empty
    try:
      with self.assertRaisesRegex(
          weight_synchronizer_ffi.EndpointError, "invalid endpoint"
      ):
        weight_synchronizer_ffi.start_weight_synchronizer(
            [jnp.zeros(1)],
            mesh,
            shard_idx=jnp.zeros(2, dtype=np.int32),
            slice_byte_sizes=jnp.zeros(1, dtype=np.int32),
        )
    finally:
      weight_synchronizer_ffi.init_weight_synchronizer = original_init

    def mock_init_conflict(*args, **kwargs):
      del args, kwargs
      return np.array(
          [
              _ip_words("127.0.0.1") + [1000, 2000] + _ip_words("10.0.0.1"),
              _ip_words("127.0.0.1") + [1001, 2000] + _ip_words("10.0.0.2"),
          ],
          dtype=np.int32,
      )

    weight_synchronizer_ffi.init_weight_synchronizer = mock_init_conflict
    try:
      with self.assertRaisesRegex(
          weight_synchronizer_ffi.EndpointError, "conflicting control addresses"
      ):
        weight_synchronizer_ffi.start_weight_synchronizer(
            [jnp.zeros(1)],
            mesh,
            shard_idx=jnp.zeros(2, dtype=np.int32),
            slice_byte_sizes=jnp.zeros(1, dtype=np.int32),
        )
    finally:
      weight_synchronizer_ffi.init_weight_synchronizer = original_init

  def test_sync_endpoints_single_unit_non_contiguous(self):
    ep1 = weight_synchronizer_ffi.ShardEndpoint(0, None, "10.0.0.1:1")
    ep2 = weight_synchronizer_ffi.ShardEndpoint(2, None, "10.0.0.2:2")
    host = weight_synchronizer_ffi.HostEndpoints(0, "10.1.1.1:20", (ep1, ep2))
    eps = weight_synchronizer_ffi.SyncEndpoints((host,))
    with self.assertRaisesRegex(
        weight_synchronizer_ffi.EndpointError, "has mesh_index 2, expected 1"
    ):
      eps.single_unit_registration()

  def test_start_weight_synchronizer_2d_mesh(self):
    devices = np.array(
        [_FakeDevice(process_index=i // 4, id=i) for i in range(8)]
    ).reshape(2, 4)
    mesh = _FakeMesh(devices)

    def _ip_words(ip):
      if ":" in ip:
        packed = socket.inet_pton(socket.AF_INET6, ip)
      else:
        packed = (
            b"\x00" * 10 + b"\xff\xff" + socket.inet_pton(socket.AF_INET, ip)
        )
      return list(struct.unpack("<4i", packed))

    def mock_init(*args, **kwargs):
      del args, kwargs
      # Should return (2, 4, 10)
      rows = []
      for host in range(2):
        host_rows = []
        for slot in range(4):
          data_ip = f"10.0.{host}.{2 if slot < 2 else 4}"
          ctrl_ip = f"10.128.{host}.5"
          m = host * 4 + slot
          host_rows.append(
              _ip_words(data_ip) + [1000 + m, 39000] + _ip_words(ctrl_ip)
          )
        rows.append(host_rows)
      return np.array(rows, dtype=np.int32)

    original_init = weight_synchronizer_ffi.init_weight_synchronizer
    weight_synchronizer_ffi.init_weight_synchronizer = mock_init
    try:
      eps = weight_synchronizer_ffi.start_weight_synchronizer(
          [jnp.zeros(1)],
          mesh,
          shard_idx=jnp.zeros(8, dtype=np.int32).reshape(2, 4),
          slice_byte_sizes=jnp.zeros(1, dtype=np.int32),
      )
      self.assertLen(eps.hosts, 2)
      self.assertLen(eps.hosts[0].shards, 4)
      self.assertLen(eps.hosts[1].shards, 4)
      self.assertEqual(eps.hosts[0].shards[0].data_address, "10.0.0.2:1000")
      self.assertEqual(eps.hosts[1].shards[3].data_address, "10.0.1.4:1007")
    finally:
      weight_synchronizer_ffi.init_weight_synchronizer = original_init

  def test_start_weight_synchronizer_single_process_interleaved_hosts(self):
    devices = np.array(
        [_FakeDevice(process_index=0, id=i) for i in range(4)]
    ).reshape(2, 2)
    mesh = _FakeMesh(devices)

    def _ip_words(ip):
      packed = b"\x00" * 10 + b"\xff\xff" + socket.inet_pton(socket.AF_INET, ip)
      return list(struct.unpack("<4i", packed))

    def mock_init(*args, **kwargs):
      del args, kwargs
      # Interleaved in flat mesh order: [host0, host1, host0, host1]
      return np.array(
          [
              _ip_words("10.0.0.1") + [1000, 2000] + _ip_words("10.0.0.1"),
              _ip_words("10.0.0.2") + [1000, 2000] + _ip_words("10.0.0.2"),
              _ip_words("10.0.0.1") + [1001, 2000] + _ip_words("10.0.0.1"),
              _ip_words("10.0.0.2") + [1001, 2000] + _ip_words("10.0.0.2"),
          ],
          dtype=np.int32,
      )

    original_init = weight_synchronizer_ffi.init_weight_synchronizer
    weight_synchronizer_ffi.init_weight_synchronizer = mock_init
    try:
      eps = weight_synchronizer_ffi.start_weight_synchronizer(
          [jnp.zeros(1)],
          mesh,
          shard_idx=jnp.zeros((2, 2), dtype=np.int32),
          slice_byte_sizes=jnp.zeros(1, dtype=np.int32),
          num_shards=2,
      )
      self.assertLen(eps.hosts, 2)
      self.assertEqual(eps.hosts[0].host_index, 0)
      self.assertEqual(eps.hosts[0].control_address, "10.0.0.1:2000")
      self.assertLen(eps.hosts[0].shards, 2)
      self.assertEqual(
          eps.hosts[0].data_addresses, ("10.0.0.1:1000", "10.0.0.1:1001")
      )
      self.assertEqual(eps.hosts[0].devices, (devices.flat[0], devices.flat[2]))
      self.assertEqual(eps.hosts[1].host_index, 1)
      self.assertEqual(eps.hosts[1].control_address, "10.0.0.2:2000")
      self.assertLen(eps.hosts[1].shards, 2)
      self.assertEqual(
          eps.hosts[1].data_addresses, ("10.0.0.2:1000", "10.0.0.2:1001")
      )
      self.assertEqual(eps.hosts[1].devices, (devices.flat[1], devices.flat[3]))
    finally:
      weight_synchronizer_ffi.init_weight_synchronizer = original_init


def _ipv4_mapped_words(ip: str) -> list[int]:
  packed = b"\x00" * 10 + b"\xff\xff" + socket.inet_pton(socket.AF_INET, ip)
  return list(struct.unpack("<4i", packed))


def _loopback_endpoint_row() -> list[int]:
  return (
      _ipv4_mapped_words("127.0.0.1")
      + [1000, 2000]
      + _ipv4_mapped_words("127.0.0.1")
  )


class DeltaSyncTest(absltest.TestCase):

  def test_patch_layer_infos_numbers_patch_layers_after_weight_layers(self):
    arrays = [
        jnp.zeros((4, 8), dtype=jnp.uint8),
        jnp.zeros((2, 3), dtype=jnp.float32),
        jnp.zeros((100,), dtype=jnp.int8),
    ]

    infos = weight_synchronizer_ffi.patch_layer_infos(arrays, None, [5, 0, 7])

    self.assertEqual(
        infos,
        (
            weight_synchronizer_ffi.PatchLayerInfo(
                weight_layer_index=0,
                patch_layer_index=3,
                shard_elements=32,
                capacity=5,
                segment_words=16 + 1 + 5,
                segment_bytes=4 * 22,
            ),
            weight_synchronizer_ffi.PatchLayerInfo(
                weight_layer_index=2,
                patch_layer_index=4,
                shard_elements=100,
                capacity=7,
                segment_words=16 + 1 + 7,
                segment_bytes=4 * 24,
            ),
        ),
    )

  def test_patch_layer_infos_adds_a_directory_word_per_16m_elements(self):
    exactly_one_page = jnp.zeros((1 << 24,), dtype=jnp.uint8)
    one_more = jnp.zeros(((1 << 24) + 1,), dtype=jnp.uint8)

    infos = weight_synchronizer_ffi.patch_layer_infos(
        [exactly_one_page, one_more], None, [10, 10]
    )

    self.assertEqual(infos[0].segment_words, 16 + 1 + 10)
    self.assertEqual(infos[1].segment_words, 16 + 2 + 10)

  def test_patch_layer_infos_two_byte_bf16_pages(self):
    exactly_one_page = jnp.zeros((1 << 16,), dtype=jnp.bfloat16)
    one_more = jnp.zeros(((1 << 16) + 1,), dtype=jnp.bfloat16)
    embed_shard = jnp.zeros((970, 4096), dtype=jnp.bfloat16)

    infos = weight_synchronizer_ffi.patch_layer_infos(
        [exactly_one_page, one_more, embed_shard], None, [10, 10, 1024]
    )

    self.assertEqual(infos[0].shard_elements, 1 << 16)
    self.assertEqual(infos[0].segment_words, 16 + 1 + 10)
    self.assertEqual(infos[1].shard_elements, (1 << 16) + 1)
    self.assertEqual(infos[1].segment_words, 16 + 2 + 10)
    # 970 * 4096 = 3,973,120 elems -> ceil(3,973,120 / 65,536) = 61 pages.
    self.assertEqual(infos[2].shard_elements, 970 * 4096)
    self.assertEqual(infos[2].segment_words, 16 + 61 + 1024)
    self.assertEqual(infos[2].segment_bytes, 4 * (16 + 61 + 1024))

  def test_patch_layer_infos_rejects_bad_arguments(self):
    byte_array = jnp.zeros((8,), dtype=jnp.uint8)
    f32_array = jnp.zeros((8,), dtype=jnp.float32)
    int4_array = jnp.zeros((8,), dtype=jnp.int4)
    empty_array = jnp.zeros((0,), dtype=jnp.uint8)
    with self.assertRaisesRegex(ValueError, "one per array"):
      weight_synchronizer_ffi.patch_layer_infos([byte_array], None, [1, 2])
    with self.assertRaisesRegex(ValueError, "1-byte or 2-byte"):
      weight_synchronizer_ffi.patch_layer_infos([f32_array], None, [1])
    with self.assertRaisesRegex(ValueError, "1-byte or 2-byte"):
      weight_synchronizer_ffi.patch_layer_infos([int4_array], None, [1])
    with self.assertRaisesRegex(ValueError, "empty shard"):
      weight_synchronizer_ffi.patch_layer_infos([empty_array], None, [1])
    with self.assertRaisesRegex(ValueError, "must be an integer"):
      weight_synchronizer_ffi.patch_layer_infos([byte_array], None, [True])
    with self.assertRaisesRegex(ValueError, r"\[0, 2\*\*31\)"):
      weight_synchronizer_ffi.patch_layer_infos([byte_array], None, [-1])
    with self.assertRaisesRegex(ValueError, "2 GiB"):
      weight_synchronizer_ffi.patch_layer_infos([byte_array], None, [2**30])
    # A 4-byte or sub-byte array that is not delta-encoded is fine.
    self.assertEmpty(
        weight_synchronizer_ffi.patch_layer_infos(
            [f32_array, int4_array], None, [0, 0]
        )
    )

  def test_pack_generations_splits_64_bit_values_into_int32_halves(self):
    packed = weight_synchronizer_ffi._pack_generations(
        (3 << 32) + 5, (0xFFFFFFFF << 32) + 0x80000001
    )

    self.assertEqual(packed.dtype, np.int32)
    self.assertEqual(
        packed.view(np.uint32).tolist(), [1, 5, 3, 0x80000001, 0xFFFFFFFF]
    )

  def test_pack_generations_without_base(self):
    packed = weight_synchronizer_ffi._pack_generations(None, 9)

    self.assertEqual(packed.tolist(), [0, 0, 0, 9, 0])

  def test_pack_generations_rejects_out_of_range_and_bool_values(self):
    with self.assertRaisesRegex(ValueError, "base generation"):
      weight_synchronizer_ffi._pack_generations(-1, 1)
    with self.assertRaisesRegex(ValueError, "base generation"):
      weight_synchronizer_ffi._pack_generations(0, 1)
    with self.assertRaisesRegex(ValueError, "new generation"):
      weight_synchronizer_ffi._pack_generations(None, 0)
    with self.assertRaisesRegex(ValueError, "new generation"):
      weight_synchronizer_ffi._pack_generations(None, 2**64)
    with self.assertRaisesRegex(ValueError, "must differ"):
      weight_synchronizer_ffi._pack_generations(5, 5)
    with self.assertRaisesRegex(ValueError, "must be an integer"):
      weight_synchronizer_ffi._pack_generations(True, 2)
    with self.assertRaisesRegex(ValueError, "must be an integer"):
      weight_synchronizer_ffi._pack_generations(None, False)

  def test_delta_status_from_rows_decodes_every_column(self):
    rows = np.zeros((3, 16), dtype=np.int32)
    rows[0, 10:14] = [0, 7, 0, 4]
    # 2**32 + 2**31 changed elements: the low half has its top bit set.
    rows[1, 10:14] = [1, -(2**31), 1, 2**31 - 1]
    rows[2, 10:14] = [2, 0, 0, 0]

    status = weight_synchronizer_ffi._delta_status_from_rows(rows)

    self.assertEqual(status.device_statuses, ("OK", "OVERFLOW", "NO_BASE"))
    self.assertEqual(status.changed_elements, (7, 2**32 + 2**31, 0))
    self.assertEqual(status.max_segment_changed, (4, 2**31 - 1, 0))
    self.assertEqual(status.round_status, "NO_BASE")

  def test_round_status_is_the_worst_device_status(self):
    def status_of(*statuses):
      return weight_synchronizer_ffi.DeltaSyncStatus(
          device_statuses=statuses,
          changed_elements=(0,) * len(statuses),
          max_segment_changed=(0,) * len(statuses),
      ).round_status

    self.assertEqual(status_of("OK", "OK"), "OK")
    self.assertEqual(status_of("OK", "OVERFLOW", "OK"), "OVERFLOW")
    self.assertEqual(status_of("OVERFLOW", "NO_BASE"), "NO_BASE")
    self.assertEqual(status_of(), "OK")

  def test_delta_status_from_rows_rejects_bad_rows(self):
    with self.assertRaisesRegex(weight_synchronizer_ffi.EndpointError, "shape"):
      weight_synchronizer_ffi._delta_status_from_rows(
          np.zeros((2, 10), dtype=np.int32)
      )
    rows = np.zeros((1, 16), dtype=np.int32)
    rows[0, 10] = 3
    with self.assertRaisesRegex(
        weight_synchronizer_ffi.EndpointError, "unknown delta status 3"
    ):
      weight_synchronizer_ffi._delta_status_from_rows(rows)
    neg_rows = np.zeros((1, 16), dtype=np.int32)
    neg_rows[0, 13] = -1
    with self.assertRaisesRegex(
        weight_synchronizer_ffi.EndpointError, "negative max_segment_changed"
    ):
      weight_synchronizer_ffi._delta_status_from_rows(neg_rows)

  def test_start_weight_synchronizer_with_patch_capacities(self):
    devices = np.array([_FakeDevice(process_index=0, id=i) for i in range(2)])
    mesh = _FakeMesh(devices)
    called_with = {}

    def fake_delta_d2h(*args, **kwargs):
      called_with["args"] = args
      called_with["kwargs"] = kwargs
      endpoint = _loopback_endpoint_row()
      return np.array(
          [endpoint + [0, 3, 0, 2, 1, 0], endpoint + [1, 9, 0, 9, 1, 0]],
          dtype=np.int32,
      )

    arrays = [jnp.zeros((2, 2), dtype=jnp.uint8), jnp.zeros(2)]
    with mock.patch.object(
        weight_synchronizer_ffi,
        "init_weight_synchronizer_and_d2h_delta",
        side_effect=fake_delta_d2h,
        autospec=True,
    ):
      endpoints = weight_synchronizer_ffi.start_weight_synchronizer(
          arrays,
          mesh,
          d2h=True,
          shard_idx=jnp.zeros(2, dtype=jnp.int32),
          slice_byte_sizes=jnp.zeros(2, dtype=jnp.int32),
          patch_capacities=[4, 0],
          base_generation=11,
          new_generation=12,
      )

    self.assertEqual(called_with["args"][4], [4, 0])
    self.assertEqual(called_with["kwargs"]["base_generation"], 11)
    self.assertEqual(called_with["kwargs"]["new_generation"], 12)
    self.assertEqual(called_with["kwargs"]["num_shards"], 2)
    self.assertLen(endpoints.hosts, 1)
    self.assertEqual(endpoints.delta.device_statuses, ("OK", "OVERFLOW"))
    self.assertEqual(endpoints.delta.changed_elements, (3, 9))
    self.assertEqual(endpoints.delta.max_segment_changed, (2, 9))
    self.assertEqual(endpoints.delta.round_status, "OVERFLOW")

  def test_start_weight_synchronizer_without_patch_capacities_has_no_delta(
      self,
  ):
    devices = np.array([_FakeDevice(process_index=0, id=i) for i in range(2)])
    mesh = _FakeMesh(devices)

    def fake_d2h(*unused_args, **unused_kwargs):
      endpoint = _loopback_endpoint_row()
      return np.array([endpoint, endpoint], dtype=np.int32)

    with mock.patch.object(
        weight_synchronizer_ffi,
        "init_weight_synchronizer_and_d2h",
        side_effect=fake_d2h,
        autospec=True,
    ):
      endpoints = weight_synchronizer_ffi.start_weight_synchronizer(
          [jnp.zeros(2)],
          mesh,
          d2h=True,
          shard_idx=jnp.zeros(2, dtype=jnp.int32),
          slice_byte_sizes=jnp.zeros(1, dtype=jnp.int32),
      )

    self.assertIsNone(endpoints.delta)

  def test_start_weight_synchronizer_rejects_delta_misuse(self):
    devices = np.array([_FakeDevice(process_index=0, id=i) for i in range(2)])
    mesh = _FakeMesh(devices)
    arrays = [jnp.zeros((2, 2), dtype=jnp.uint8)]
    common = dict(
        shard_idx=jnp.zeros(2, dtype=jnp.int32),
        slice_byte_sizes=jnp.zeros(1, dtype=jnp.int32),
    )
    with self.assertRaisesRegex(ValueError, "requires d2h=True"):
      weight_synchronizer_ffi.start_weight_synchronizer(
          arrays, mesh, patch_capacities=[4], **common
      )
    with self.assertRaisesRegex(ValueError, "every layer"):
      weight_synchronizer_ffi.start_weight_synchronizer(
          arrays,
          mesh,
          d2h=True,
          num_layers=2,
          patch_capacities=[4],
          new_generation=1,
          **common,
      )
    with self.assertRaisesRegex(ValueError, "requires new_generation"):
      weight_synchronizer_ffi.start_weight_synchronizer(
          arrays, mesh, d2h=True, patch_capacities=[4], **common
      )
    with self.assertRaisesRegex(ValueError, "one per array"):
      weight_synchronizer_ffi.start_weight_synchronizer(
          arrays,
          mesh,
          d2h=True,
          patch_capacities=[4, 4],
          new_generation=1,
          **common,
      )
    # Omit shard_idx/slice_byte_sizes so any device work on _FakeMesh fails.
    with self.assertRaisesRegex(ValueError, "require patch_capacities"):
      weight_synchronizer_ffi.start_weight_synchronizer(
          arrays, mesh, d2h=True, base_generation=1
      )
    with self.assertRaisesRegex(ValueError, "require patch_capacities"):
      weight_synchronizer_ffi.start_weight_synchronizer(
          arrays, mesh, d2h=True, new_generation=1
      )

  def test_default_slice_byte_sizes_packs_sub_byte_dtypes(self):
    devices = np.array(jax.devices())
    mesh = jax.sharding.Mesh(devices, ("x",))
    sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec("x", None)
    )
    n = devices.size
    arrays = [
        jax.device_put(jnp.zeros((n, 4), dtype=jnp.int4), sharding),
        jax.device_put(jnp.zeros((n, 3), dtype=jnp.int4), sharding),
        jax.device_put(jnp.zeros((n, 1), dtype=jnp.uint4), sharding),
        jax.device_put(jnp.zeros((n, 5), dtype=jnp.float4_e2m1fn), sharding),
        jax.device_put(jnp.zeros((n, 5), dtype=jnp.uint8), sharding),
        jax.device_put(jnp.zeros((n, 3), dtype=jnp.bfloat16), sharding),
    ]
    sizes = weight_synchronizer_ffi._default_slice_byte_sizes(arrays, mesh)
    self.assertEqual(np.asarray(sizes).tolist(), [2, 2, 1, 3, 5, 6])

  def test_init_and_d2h_delta_marshals_and_reuses_cached_program(self):
    weight_synchronizer_ffi._compiled_delta_init_and_d2h.cache_clear()
    self.addCleanup(
        weight_synchronizer_ffi._compiled_delta_init_and_d2h.cache_clear
    )
    raw_devices = np.array(jax.devices())
    if raw_devices.size >= 2 and raw_devices.size % 2 == 0:
      mesh = jax.sharding.Mesh(raw_devices.reshape(2, -1), ("x", "y"))
      w_spec = jax.sharding.PartitionSpec("x", "y")
    else:
      mesh = jax.sharding.Mesh(raw_devices, ("x",))
      w_spec = jax.sharding.PartitionSpec("x", None)
    n = mesh.devices.size
    w_sharding = jax.sharding.NamedSharding(mesh, w_spec)
    w0 = jax.device_put(
        jnp.zeros((mesh.devices.shape[0] * 2, n * 4), dtype=jnp.uint8),
        w_sharding,
    )
    # Odd shard element count (3) for 4-bit non-delta layer -> 2 packed bytes.
    w1_sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec(*mesh.axis_names, None)
    )
    w1 = jax.device_put(
        jnp.zeros(mesh.devices.shape + (3,), dtype=jnp.int4), w1_sharding
    )
    shard_idx = weight_synchronizer_ffi._default_shard_idx(mesh)
    slice_sizes = weight_synchronizer_ffi._default_slice_byte_sizes(
        [w0, w1], mesh
    )
    traces = []

    def fake_ffi_call(target_name, out_type, *, has_side_effect=False):
      def invoke(s_idx, sizes, caps, gens, *anchors, **attrs):
        traces.append({
            "target_name": target_name,
            "out_type": out_type,
            "has_side_effect": has_side_effect,
            "operand_shapes": (
                tuple(a.shape for a in (s_idx, sizes, caps, gens))
                + tuple(a.shape for a in anchors)
            ),
            "operand_dtypes": (
                tuple(a.dtype for a in (s_idx, sizes, caps, gens))
                + tuple(a.dtype for a in anchors)
            ),
            "attrs": attrs,
        })
        row = jnp.concatenate([
            s_idx.reshape(-1)[:1],
            sizes.reshape(-1)[:2],
            caps.reshape(-1)[:2],
            gens.reshape(-1)[:5],
            jnp.zeros((6,), dtype=jnp.int32),
        ])
        return row.reshape(out_type.shape)

      return invoke

    gen1 = (1 << 32) + 7
    gen2 = (2 << 32) + 9
    with mock.patch.object(jax.ffi, "ffi_call", side_effect=fake_ffi_call):
      out1 = weight_synchronizer_ffi.init_weight_synchronizer_and_d2h_delta(
          [w0, w1],
          shard_idx,
          mesh,
          slice_sizes,
          [8, 0],
          base_generation=None,
          new_generation=gen1,
          local_port=1234,
          parallelism=2,
          listener_port=5678,
          num_shards=n,
      )
      traces_after_r1 = len(traces)
      w0_next = w0 + jnp.uint8(1)
      out2 = weight_synchronizer_ffi.init_weight_synchronizer_and_d2h_delta(
          [w0_next, w1],
          shard_idx,
          mesh,
          slice_sizes,
          [8, 0],
          base_generation=gen1,
          new_generation=gen2,
          local_port=1234,
          parallelism=2,
          listener_port=5678,
          num_shards=n,
      )

    self.assertGreaterEqual(traces_after_r1, 1)
    self.assertLen(traces, traces_after_r1)
    trace = traces[0]
    self.assertEqual(
        trace["target_name"], "init_weight_synchronizer_and_d2h_delta"
    )
    self.assertTrue(trace["has_side_effect"])
    expected_local_out = (1,) * len(mesh.axis_names) + (16,)
    self.assertEqual(
        trace["out_type"], jax.ShapeDtypeStruct(expected_local_out, jnp.int32)
    )
    self.assertEqual(
        trace["operand_shapes"],
        (
            (1,) * len(mesh.axis_names) + (4 + n,),
            (2,),
            (2,),
            (5,),
            w0.sharding.shard_shape(w0.shape),
            w1.sharding.shard_shape(w1.shape),
        ),
    )
    self.assertEqual(
        trace["operand_dtypes"],
        (jnp.int32, jnp.int32, jnp.int32, jnp.int32, jnp.uint8, jnp.int4),
    )
    self.assertEqual(
        trace["attrs"],
        {
            "local_port": np.int32(1234),
            "parallelism": np.int32(2),
            "num_layers": np.int32(2),
            "listener_port": np.int32(5678),
            "num_shards": np.int32(n),
        },
    )
    self.assertEqual(out1.shape, mesh.devices.shape + (16,))
    self.assertEqual(out1.dtype, jnp.int32)
    self.assertEqual(out2.shape, mesh.devices.shape + (16,))
    w0_shard_bytes = math.prod(w0.sharding.shard_shape(w0.shape))
    rows1 = np.asarray(out1).reshape(n, 16)
    rows2 = np.asarray(out2).reshape(n, 16)
    for rank in range(n):
      self.assertEqual(
          rows1[rank, :10].tolist(),
          [rank, w0_shard_bytes, 2, 8, 0, 0, 0, 0, 7, 1],
      )
      self.assertEqual(
          rows2[rank, :10].tolist(),
          [rank, w0_shard_bytes, 2, 8, 0, 1, 7, 1, 9, 2],
      )

  def test_init_and_d2h_delta_validates_direct_calls(self):
    byte_array = jnp.zeros((4,), dtype=jnp.uint8)
    with self.assertRaisesRegex(ValueError, "listener_port"):
      weight_synchronizer_ffi.init_weight_synchronizer_and_d2h_delta(
          [byte_array],
          None,
          None,
          None,
          [4],
          base_generation=None,
          new_generation=1,
          listener_port=-1,
      )
    with self.assertRaisesRegex(ValueError, "non-empty"):
      weight_synchronizer_ffi.init_weight_synchronizer_and_d2h_delta(
          [], None, None, None, [], base_generation=None, new_generation=1
      )
    with self.assertRaisesRegex(ValueError, r"\[0, 2\*\*31\)"):
      weight_synchronizer_ffi.init_weight_synchronizer_and_d2h_delta(
          [byte_array],
          None,
          None,
          None,
          [2**31],
          base_generation=None,
          new_generation=1,
      )
    with self.assertRaisesRegex(ValueError, "new generation"):
      weight_synchronizer_ffi.init_weight_synchronizer_and_d2h_delta(
          [byte_array],
          None,
          None,
          None,
          [4],
          base_generation=None,
          new_generation=0,
      )
    with self.assertRaisesRegex(ValueError, "base generation"):
      weight_synchronizer_ffi.init_weight_synchronizer_and_d2h_delta(
          [byte_array],
          None,
          None,
          None,
          [4],
          base_generation=0,
          new_generation=1,
      )
    with self.assertRaisesRegex(ValueError, "must differ"):
      weight_synchronizer_ffi.init_weight_synchronizer_and_d2h_delta(
          [byte_array],
          None,
          None,
          None,
          [4],
          base_generation=7,
          new_generation=7,
      )

  def test_delta_d2h_is_not_available_with_direct_device_buffers(self):
    with mock.patch.dict(
        os.environ, {"RAIDEN_FFI_USE_DIRECT_DEVICE_BUFFER": "1"}
    ):
      with self.assertRaisesRegex(
          NotImplementedError, "RAIDEN_FFI_USE_DIRECT_DEVICE_BUFFER"
      ):
        weight_synchronizer_ffi.init_weight_synchronizer_and_d2h_delta(
            [], None, None, None, [], base_generation=None, new_generation=1
        )


class PurePythonFfiFallbackTest(absltest.TestCase):

  def test_prepare_extended_info(self):
    ws = weight_synchronizer_ffi
    got = ws.prepare_extended_info(
        [10, 11, 12, 13, 14, 20, 21, 22, 23, 24, 99, 99],
        [0, 3],
        [0, 8],
        [8, 16],
        [0, 4],
        [4, 8],
    )
    self.assertEqual(
        got,
        [10, 11, 12, 13, 14, 0, 0, 8, 0, 4, 20, 21, 22, 23, 24, 3, 8, 16, 4, 8],
    )
    self.assertEqual(ws.prepare_extended_info([], [], [], [], [], []), [])
    with self.assertRaisesRegex(IndexError, "expected at least 10"):
      ws.prepare_extended_info(
          list(range(9)), [0, 1], [0, 8], [8, 16], [0, 4], [4, 8]
      )

  def test_ffi_dispatch_when_present_or_absent(self):
    ws = weight_synchronizer_ffi
    with mock.patch.object(ws, "_weight_synchronizer_ffi", None):
      self.assertIsNone(ws.destroy_weight_synchronizer())
      self.assertFalse(ws.is_listener_active(3))
    fake = mock.MagicMock(**{"is_listener_active.return_value": True})
    with mock.patch.object(ws, "_weight_synchronizer_ffi", fake):
      ws.destroy_weight_synchronizer()
      self.assertTrue(ws.is_listener_active(2))
      fake.destroy_weight_synchronizer.assert_called_once_with()
      fake.is_listener_active.assert_called_once_with(2)

  def test_load_weight_synchronizer_ffi(self):
    ws = weight_synchronizer_ffi
    ffi_mod = f"{ws.__package__}._weight_synchronizer_ffi"
    with (
        mock.patch.object(
            importlib.util, "find_spec", return_value=None
        ) as mock_find,
        mock.patch.object(importlib, "import_module") as mock_imp,
    ):
      self.assertIsNone(ws._load_weight_synchronizer_ffi())
      mock_find.assert_called_once_with(ffi_mod)
      mock_imp.assert_not_called()

    sentinel = object()
    with (
        mock.patch.object(importlib.util, "find_spec", return_value=object()),
        mock.patch.object(
            importlib, "import_module", return_value=sentinel
        ) as mock_imp,
    ):
      self.assertIs(ws._load_weight_synchronizer_ffi(), sentinel)
      mock_imp.assert_called_once_with(ffi_mod)

    with (
        mock.patch.object(importlib.util, "find_spec", return_value=object()),
        mock.patch.object(
            importlib,
            "import_module",
            side_effect=ModuleNotFoundError("nested_dep", name="nested_dep"),
        ),
    ):
      with self.assertRaisesRegex(ModuleNotFoundError, "nested_dep"):
        ws._load_weight_synchronizer_ffi()

  def test_multi_d2h_validation_and_cache(self):
    ws = weight_synchronizer_ffi
    with self.assertRaisesRegex(ValueError, "non-empty"):
      ws.multi_d2h([])
    dummy = jax.device_put(
        jnp.ones((1, 4), dtype=jnp.bfloat16),
        jax.sharding.NamedSharding(
            jax.sharding.Mesh(np.array(jax.devices()[:1]), ("x",)),
            jax.sharding.PartitionSpec("x", None),
        ),
    )
    with self.assertRaisesRegex(ValueError, "start_layer_idx"):
      ws.multi_d2h([dummy], start_layer_idx=-1)
    with self.assertRaisesRegex(ValueError, "start_layer_idx"):
      ws.multi_d2h([dummy], start_layer_idx=True)
    with self.assertRaisesRegex(ValueError, "start_layer_idx"):
      ws.multi_d2h([dummy], start_layer_idx=1 << 31)
    with mock.patch.dict(
        os.environ, {"RAIDEN_FFI_USE_DIRECT_DEVICE_BUFFER": "1"}
    ):
      with self.assertRaisesRegex(
          ValueError, "RAIDEN_FFI_USE_DIRECT_DEVICE_BUFFER=1"
      ):
        ws.multi_d2h([dummy])

    ws._compiled_multi_d2h.cache_clear()
    self.addCleanup(ws._compiled_multi_d2h.cache_clear)
    traces = []

    def fake_ffi_call(target_name, out_type, *, has_side_effect=False):
      def invoke(s_idx, start_idx, *anchors):
        traces.append({
            "target_name": target_name,
            "has_side_effect": has_side_effect,
            "operand_dtypes": tuple(a.dtype for a in (s_idx, start_idx) + anchors),
        })
        return jnp.broadcast_to(start_idx.reshape((1,) * len(out_type.shape)), out_type.shape)

      return invoke

    with mock.patch.object(
        ws, "_compiled_multi_d2h", wraps=ws._compiled_multi_d2h
    ) as mock_compiled:
      with mock.patch.object(jax.ffi, "ffi_call", side_effect=fake_ffi_call):
        out0 = ws.multi_d2h([dummy], start_layer_idx=0)
        out1 = ws.multi_d2h([dummy], start_layer_idx=1)
        jax.block_until_ready(out0)
        jax.block_until_ready(out1)
      self.assertEqual(mock_compiled.call_count, 2)
      self.assertEqual(ws._compiled_multi_d2h.cache_info().hits, 1)
      self.assertLen(traces, 1)
      self.assertEqual(traces[0]["target_name"], "ws_multi_d2h")
      self.assertTrue(traces[0]["has_side_effect"])
      self.assertEqual(
          traces[0]["operand_dtypes"], (jnp.int32, jnp.int32, jnp.bfloat16)
      )


if __name__ == "__main__":
  absltest.main()

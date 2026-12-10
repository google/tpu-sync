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

"""Integration tests for JAX WeightSynchronizer Python API."""

import gc
import os

from absl.testing import absltest  # pylint: disable=g-import-not-at-top
import jax
import jax.numpy as jnp
import numpy as np

from tpu_sync.api.jax import weight_synchronizer
from tpu_sync.common.control_pipe import control_pipe_client
from tpu_sync.rpc import raiden_service_pb2

os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"

WeightSynchronizer = weight_synchronizer.WeightSynchronizer


def _send_control_request(
    port: int, request: raiden_service_pb2.ControlRequest
) -> raiden_service_pb2.ControlResponse:
  pipe_client = control_pipe_client.ControlPipeClient(
      backend=control_pipe_client.ControlPipeBackendType.GRPC
  )
  try:
    resp_bytes = pipe_client.send_raw_bytes_sync(
        f"localhost:{port}",
        request.SerializeToString(),
        timeout=10.0,
        message_type="tpu_sync.rpc.ControlRequest",
    )
  finally:
    pipe_client.close()
  response = raiden_service_pb2.ControlResponse()
  response.ParseFromString(resp_bytes)
  return response


_RDLT_MAGIC = 0x544C4452  # "RDLT"
_RDLT_VERSION = 1
_RDLT_HEADER_WORDS = 16
_RDLT_STATUS_OK = 0
_CRC32C_POLY = 0x82F63B78


def _crc32c(data: bytes) -> int:
  crc = 0xFFFFFFFF
  for byte in data:
    crc ^= byte
    for _ in range(8):
      crc = (crc >> 1) ^ _CRC32C_POLY if (crc & 1) else (crc >> 1)
  return crc ^ 0xFFFFFFFF


def _encode_i8_segment(
    *,
    base_gen: int,
    new_gen: int,
    shard_elements: int,
    capacity: int,
    entries: list[tuple[int, int]],
) -> np.ndarray:
  num_pages = 1
  words = np.zeros(_RDLT_HEADER_WORDS + num_pages + capacity, dtype=np.uint32)
  words[0] = _RDLT_MAGIC
  words[1] = _RDLT_VERSION
  words[2] = 1  # element_size = 1 byte
  words[3] = _RDLT_STATUS_OK
  words[4] = base_gen & 0xFFFFFFFF
  words[5] = (base_gen >> 32) & 0xFFFFFFFF
  words[6] = new_gen & 0xFFFFFFFF
  words[7] = (new_gen >> 32) & 0xFFFFFFFF
  words[8] = shard_elements & 0xFFFFFFFF
  words[9] = (shard_elements >> 32) & 0xFFFFFFFF
  words[10] = capacity
  words[11] = len(entries)
  words[12] = len(entries) & 0xFFFFFFFF
  words[13] = (len(entries) >> 32) & 0xFFFFFFFF
  words[14] = num_pages
  words[16] = len(entries)  # directory[0]
  for i, (idx, val) in enumerate(entries):
    words[17 + i] = ((idx & 0xFFFFFF) << 8) | (val & 0xFF)
  crc_bytes = (
      words[:15].tobytes()
      + words[
          _RDLT_HEADER_WORDS : _RDLT_HEADER_WORDS + num_pages + len(entries)
      ].tobytes()
  )
  words[15] = _crc32c(crc_bytes)
  return words


class _StubShard:

  def __init__(self, index):
    self.index = index


class _StubArray:

  def __init__(self, shape, index):
    self.shape = shape
    self.addressable_shards = [_StubShard(index)]


def _live_np(arr: jax.Array) -> np.ndarray:
  # Read via a JAX op (+ 0) so JAX's cached _npy_value does not hide subsequent
  # in-place H2D writes into the same PJRT buffer.
  return np.asarray(arr + jnp.zeros((), dtype=arr.dtype))


def _run_layer_transfer(
    test_case: absltest.TestCase,
    ws_source: WeightSynchronizer,
    ws_dest: WeightSynchronizer,
    uuid: int,
    layer_shard_bytes: tuple[tuple[int, int], ...],
    num_shards: int = 4,
) -> None:
  dst_req = raiden_service_pb2.ControlRequest(
      command=raiden_service_pb2.ControlRequest.COMMAND_START_TRANSFER,
      start_transfer_request=raiden_service_pb2.StartTransferRequest(
          is_sender=False,
          uuid=uuid,
          expected_block_count=len(layer_shard_bytes) * num_shards,
          expected_layer_chunk_counts={
              layer_idx: num_shards for layer_idx, _ in layer_shard_bytes
          },
      ),
  )
  resp = _send_control_request(ws_dest.listener_port, dst_req)
  test_case.assertTrue(resp.success, resp.message)

  src_transfer_req = raiden_service_pb2.StartTransferRequest(
      is_sender=True,
      uuid=uuid,
      skip_d2h=True,
  )
  for layer_idx, shard_bytes in layer_shard_bytes:
    for shard_idx in range(num_shards):
      entry = src_transfer_req.shard_push_schedules[shard_idx].entries.add()
      entry.dst_peer = f"127.0.0.1:{ws_dest.local_port}"
      entry.dst_shard_idx = shard_idx
      entry.src_offset_bytes = 0
      entry.dst_offset_bytes = 0
      entry.size_bytes = shard_bytes
      entry.count = 1
      entry.layer_idx = layer_idx
  resp = _send_control_request(
      ws_source.listener_port,
      raiden_service_pb2.ControlRequest(
          command=raiden_service_pb2.ControlRequest.COMMAND_START_TRANSFER,
          start_transfer_request=src_transfer_req,
      ),
  )
  test_case.assertTrue(resp.success, resp.message)
  ws_dest.wait_for_transfer_completion(uuid)


class WeightSynchronizerIntegrationTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    try:
      self.devices = jax.devices("tpu")
    except RuntimeError:
      self.devices = jax.devices("cpu")
    self.mesh = jax.sharding.Mesh(np.array(self.devices), ("data",))
    self.sharding = jax.sharding.NamedSharding(
        self.mesh, jax.sharding.PartitionSpec("data")
    )
    self.mesh_2d = jax.sharding.Mesh(
        np.array(self.devices[:4]).reshape(2, 2), ("x", "y")
    )
    self.shape = (8, 128)
    self.dtype = jnp.float32

  def test_push_synchronization(self):
    src_arrs = [
        jax.device_put(
            jnp.ones(self.shape, dtype=self.dtype) * 5.0, self.sharding
        )
    ]
    dst1_arrs = [
        jax.device_put(jnp.zeros(self.shape, dtype=self.dtype), self.sharding)
    ]
    dst2_arrs = [
        jax.device_put(jnp.zeros(self.shape, dtype=self.dtype), self.sharding)
    ]

    for arr in src_arrs:
      arr.block_until_ready()
    for arr in dst1_arrs:
      arr.block_until_ready()
    for arr in dst2_arrs:
      arr.block_until_ready()

    ws_source = WeightSynchronizer(
        jax_arrays=src_arrs,
        local_port=0,
        unsafe_skip_buffer_lock=True,
        listener_port=0,
        bind_ip="127.0.0.1",
    )
    ws_dest1 = WeightSynchronizer(
        jax_arrays=dst1_arrs,
        local_port=0,
        unsafe_skip_buffer_lock=True,
        bind_ip="127.0.0.1",
    )
    ws_dest2 = WeightSynchronizer(
        jax_arrays=dst2_arrs,
        local_port=0,
        unsafe_skip_buffer_lock=True,
        bind_ip="127.0.0.1",
    )

    req = raiden_service_pb2.ControlRequest(
        command=raiden_service_pb2.ControlRequest.COMMAND_START_TRANSFER,
        peers=[
            f"127.0.0.1:{ws_dest1.local_port}",
            f"127.0.0.1:{ws_dest2.local_port}",
        ],
        start_transfer_request=raiden_service_pb2.StartTransferRequest(
            is_sender=True
        ),
    )
    resp = _send_control_request(ws_source.listener_port, req)
    assert resp.success

    ws_dest1.h2d()
    ws_dest2.h2d()

    for arr in dst1_arrs:
      np.testing.assert_array_equal(np.asarray(arr), 5.0)
    for arr in dst2_arrs:
      np.testing.assert_array_equal(np.asarray(arr), 5.0)

  def test_create_cpu_instance(self):
    ws = WeightSynchronizer.test_only_create_cpu_instance(
        num_layers=2,
        num_shards=1,
        slice_byte_size=1024,
        local_port=0,
        listener_port=0,
        bind_ip="127.0.0.1",
    )
    self.assertIsNotNone(ws.local_port)
    self.assertIsNotNone(ws.listener_port)
    self.assertEqual(ws.num_layers, 2)
    self.assertEqual(ws.num_shards, 1)
    self.assertEqual(ws.slice_byte_size, 1024)

    buf = ws.get_host_buffer(layer_idx=0, shard_idx=0)
    self.assertGreaterEqual(len(buf), 1024)
    buf[:10] = 42
    self.assertEqual(buf[0], 42)

    ws.shutdown()
    self.assertIsNone(ws.local_port)

  def test_create_cpu_instance_heterogeneous(self):
    ws = WeightSynchronizer.test_only_create_cpu_instance(
        num_layers=2,
        num_shards=1,
        slice_byte_size=[512, 2048],
        local_port=0,
        listener_port=0,
        bind_ip="127.0.0.1",
    )
    self.assertIsNotNone(ws.local_port)
    self.assertIsNotNone(ws.listener_port)
    self.assertEqual(ws.num_layers, 2)
    self.assertEqual(ws.num_shards, 1)

    buf0 = ws.get_host_buffer(layer_idx=0, shard_idx=0)
    buf1 = ws.get_host_buffer(layer_idx=1, shard_idx=0)
    self.assertGreaterEqual(len(buf0), 512)
    self.assertGreaterEqual(len(buf1), 2048)
    buf0[:4] = 11
    buf1[:4] = 22
    self.assertEqual(buf0[0], 11)
    self.assertEqual(buf1[0], 22)

    ws.shutdown()
    self.assertIsNone(ws.local_port)

  def test_wait_for_transfer_completion_api_exists(self):
    arrs = [
        jax.device_put(jnp.zeros(self.shape, dtype=self.dtype), self.sharding)
    ]
    ws = WeightSynchronizer(jax_arrays=arrs, local_port=0)
    self.assertTrue(hasattr(ws, "wait_for_transfer_completion"))
    self.assertTrue(callable(ws.wait_for_transfer_completion))

  def test_bind_weights(self):
    src_arrs = [
        jax.device_put(
            jnp.ones(self.shape, dtype=self.dtype) * 5.0, self.sharding
        )
    ]
    dst_arrs = [
        jax.device_put(jnp.zeros(self.shape, dtype=self.dtype), self.sharding)
    ]

    for arr in src_arrs:
      arr.block_until_ready()
    for arr in dst_arrs:
      arr.block_until_ready()

    ws_source = WeightSynchronizer(
        jax_arrays=src_arrs,
        local_port=0,
        unsafe_skip_buffer_lock=True,
        listener_port=0,
        bind_ip="127.0.0.1",
    )
    ws_dest = WeightSynchronizer(
        jax_arrays=dst_arrs,
        local_port=0,
        unsafe_skip_buffer_lock=True,
        bind_ip="127.0.0.1",
    )

    # --- Sync 1 (V1: 5.0 -> 0.0) ---
    req = raiden_service_pb2.ControlRequest(
        command=raiden_service_pb2.ControlRequest.COMMAND_START_TRANSFER,
        peers=[
            f"127.0.0.1:{ws_dest.local_port}",
        ],
        start_transfer_request=raiden_service_pb2.StartTransferRequest(
            is_sender=True
        ),
    )
    resp = _send_control_request(ws_source.listener_port, req)
    assert resp.success

    ws_dest.h2d()

    # Verify Sync 1
    for arr in dst_arrs:
      np.testing.assert_array_equal(np.asarray(arr), 5.0)

    # --- Bind weights to V2 ---
    new_src_arrs = [
        jax.device_put(
            jnp.ones(self.shape, dtype=self.dtype) * 10.0, self.sharding
        )
    ]
    for arr in new_src_arrs:
      arr.block_until_ready()

    ws_source.bind_weights(new_src_arrs)
    ws_source.d2h()  # Stage the V2 weights

    new_dst_arrs = [
        jax.device_put(
            jnp.ones(self.shape, dtype=self.dtype) * -1.0, self.sharding
        )
    ]
    for arr in new_dst_arrs:
      arr.block_until_ready()

    ws_dest.bind_weights(new_dst_arrs)

    # --- Sync 2 (V2: 10.0 -> -1.0) ---
    resp = _send_control_request(ws_source.listener_port, req)
    assert resp.success

    ws_dest.h2d()

    # Verify Sync 2
    for arr in new_dst_arrs:
      np.testing.assert_array_equal(np.asarray(arr), 10.0)

    # Verify original V1 arrays were NOT overwritten by Sync 2
    # (should still be 5.0)
    for arr in dst_arrs:
      np.testing.assert_array_equal(np.asarray(arr), 5.0)

  def _run_resharding_test(self, src_sharding, dst_sharding, shape):
    src_arrs = [
        jax.device_put(
            jnp.arange(np.prod(shape), dtype=self.dtype).reshape(shape),
            src_sharding,
        )
    ]
    dst_arrs = [
        jax.device_put(jnp.zeros(shape, dtype=self.dtype), dst_sharding)
    ]

    for arr in src_arrs:
      arr.block_until_ready()
    for arr in dst_arrs:
      arr.block_until_ready()

    ws_source = WeightSynchronizer(
        jax_arrays=src_arrs,
        local_port=0,
        unsafe_skip_buffer_lock=True,
        listener_port=0,
        bind_ip="127.0.0.1",
    )
    ws_dest = WeightSynchronizer(
        jax_arrays=dst_arrs,
        local_port=0,
        unsafe_skip_buffer_lock=True,
        bind_ip="127.0.0.1",
    )

    req = raiden_service_pb2.ControlRequest(
        command=raiden_service_pb2.ControlRequest.COMMAND_START_TRANSFER,
        peers=[
            f"127.0.0.1:{ws_dest.local_port}",
        ],
        start_transfer_request=raiden_service_pb2.StartTransferRequest(
            is_sender=True
        ),
    )
    resp = _send_control_request(ws_source.listener_port, req)
    self.assertTrue(resp.success)

    ws_dest.h2d()

    # Verify data integrity
    np.testing.assert_array_equal(
        np.asarray(dst_arrs[0]), np.asarray(src_arrs[0])
    )

  def test_push_sync_aligned_to_aligned(self):
    src_sharding = jax.sharding.NamedSharding(
        self.mesh_2d, jax.sharding.PartitionSpec("x", "y")
    )
    dst_sharding = jax.sharding.NamedSharding(
        self.mesh_2d, jax.sharding.PartitionSpec("x", "y")
    )
    self._run_resharding_test(src_sharding, dst_sharding, (8, 8))

  def _run_heterogeneous_push_sync_test(self, shapes):
    src_arrs = [
        jax.device_put(
            jnp.ones(shape, dtype=self.dtype) * (i + 1.0), self.sharding
        )
        for i, shape in enumerate(shapes)
    ]
    dst_arrs = [
        jax.device_put(jnp.zeros(shape, dtype=self.dtype), self.sharding)
        for shape in shapes
    ]

    for arr in src_arrs:
      arr.block_until_ready()
    for arr in dst_arrs:
      arr.block_until_ready()

    ws_source = WeightSynchronizer(
        jax_arrays=src_arrs,
        local_port=0,
        unsafe_skip_buffer_lock=True,
        listener_port=0,
        bind_ip="127.0.0.1",
    )
    ws_dest = WeightSynchronizer(
        jax_arrays=dst_arrs,
        local_port=0,
        unsafe_skip_buffer_lock=True,
        bind_ip="127.0.0.1",
    )

    req = raiden_service_pb2.ControlRequest(
        command=raiden_service_pb2.ControlRequest.COMMAND_START_TRANSFER,
        peers=[f"127.0.0.1:{ws_dest.local_port}"],
        start_transfer_request=raiden_service_pb2.StartTransferRequest(
            is_sender=True
        ),
    )
    resp = _send_control_request(ws_source.listener_port, req)
    self.assertTrue(resp.success)

    ws_dest.h2d()

    for i in range(len(shapes)):
      np.testing.assert_array_equal(
          np.asarray(dst_arrs[i]), np.asarray(src_arrs[i])
      )

  def test_heterogeneous_layers_small_first(self):
    self._run_heterogeneous_push_sync_test(
        [(1024,), (1024, 3072), (2048, 2048)]
    )

  def test_heterogeneous_layers_large_first(self):
    self._run_heterogeneous_push_sync_test([(1024, 3072), (1024,), (128,)])

  def test_heterogeneous_layers_local_roundtrip(self):
    shapes = [(1024,), (1024, 3072), (2048, 2048)]
    arrs = [
        jax.device_put(
            jnp.ones(shape, dtype=self.dtype) * (i + 10.0), self.sharding
        )
        for i, shape in enumerate(shapes)
    ]
    for arr in arrs:
      arr.block_until_ready()

    ws = WeightSynchronizer(
        jax_arrays=arrs,
        local_port=0,
        unsafe_skip_buffer_lock=True,
    )
    ws.d2h()

    # Mutate device arrays to 0
    zero_arrs = [
        jax.device_put(jnp.zeros(shape, dtype=self.dtype), self.sharding)
        for shape in shapes
    ]
    for arr in zero_arrs:
      arr.block_until_ready()
    ws.bind_weights(zero_arrs)

    # Ingest staged weights back to device
    ws.h2d()

    for i in range(len(shapes)):
      np.testing.assert_array_equal(np.asarray(zero_arrs[i]), i + 10.0)

  def test_explicit_global_shard_indices(self):
    sharding_2d = jax.sharding.NamedSharding(
        self.mesh_2d, jax.sharding.PartitionSpec("x", "y")
    )
    arrs = [jax.device_put(jnp.zeros((8, 8), dtype=self.dtype), sharding_2d)]
    for arr in arrs:
      arr.block_until_ready()

    ws = WeightSynchronizer(
        jax_arrays=arrs,
        local_port=0,
        unsafe_skip_buffer_lock=True,
        global_shard_indices=[0, 1, 4, 5],
    )
    eps = ws.get_local_endpoints()
    self.assertNotEmpty(eps)
    self.assertEqual(eps[0]["shards"], [0, 1, 4, 5])

  def test_explicit_global_shard_indices_8_shards(self):
    arrs = [
        jax.device_put(jnp.zeros(self.shape, dtype=self.dtype), self.sharding)
    ]
    for arr in arrs:
      arr.block_until_ready()

    expected_indices = [0, 1, 4, 5, 8, 9, 12, 13]
    ws = WeightSynchronizer(
        jax_arrays=arrs,
        local_port=0,
        unsafe_skip_buffer_lock=True,
        global_shard_indices=expected_indices,
    )
    eps = ws.get_local_endpoints()
    self.assertNotEmpty(eps)
    self.assertEqual(eps[0]["shards"], expected_indices)

  def test_automatic_global_shard_indices_derivation(self):
    sharding_2d = jax.sharding.NamedSharding(
        self.mesh_2d, jax.sharding.PartitionSpec("x", "y")
    )
    arrs = [jax.device_put(jnp.zeros((8, 8), dtype=self.dtype), sharding_2d)]
    for arr in arrs:
      arr.block_until_ready()

    ws = WeightSynchronizer(
        jax_arrays=arrs,
        local_port=0,
        unsafe_skip_buffer_lock=True,
    )
    eps = ws.get_local_endpoints()
    self.assertNotEmpty(eps)
    # 2x2 mesh with 4 local devices should automatically derive flat indices [0, 1, 2, 3]
    self.assertEqual(eps[0]["shards"], [0, 1, 2, 3])

  def test_non_contiguous_subgrid_transfer(self):
    sharding_2d = jax.sharding.NamedSharding(
        self.mesh_2d, jax.sharding.PartitionSpec("x", "y")
    )
    src_arrs = [
        jax.device_put(
            jnp.arange(64, dtype=self.dtype).reshape(8, 8), sharding_2d
        )
    ]
    dst_arrs = [
        jax.device_put(jnp.zeros((8, 8), dtype=self.dtype), sharding_2d)
    ]
    for arr in src_arrs:
      arr.block_until_ready()
    for arr in dst_arrs:
      arr.block_until_ready()

    # Configure non-contiguous global shard indices [0, 1, 4, 5] on both sides
    ws_source = WeightSynchronizer(
        jax_arrays=src_arrs,
        local_port=0,
        unsafe_skip_buffer_lock=True,
        listener_port=0,
        bind_ip="127.0.0.1",
        global_shard_indices=[0, 1, 4, 5],
    )
    ws_dest = WeightSynchronizer(
        jax_arrays=dst_arrs,
        local_port=0,
        unsafe_skip_buffer_lock=True,
        bind_ip="127.0.0.1",
        global_shard_indices=[0, 1, 4, 5],
    )

    req = raiden_service_pb2.ControlRequest(
        command=raiden_service_pb2.ControlRequest.COMMAND_START_TRANSFER,
        peers=[f"127.0.0.1:{ws_dest.local_port}"],
        start_transfer_request=raiden_service_pb2.StartTransferRequest(
            is_sender=True
        ),
    )
    resp = _send_control_request(ws_source.listener_port, req)
    self.assertTrue(resp.success)

    ws_dest.h2d()

    np.testing.assert_array_equal(
        np.asarray(dst_arrs[0]), np.asarray(src_arrs[0])
    )

  def test_metrics_accumulation_bandwidth_and_reset(self):
    ws_source = WeightSynchronizer.test_only_create_cpu_instance(
        num_layers=1,
        num_shards=1,
        slice_byte_size=1024,
        local_port=0,
        listener_port=0,
        bind_ip="127.0.0.1",
    )
    ws_dest = WeightSynchronizer.test_only_create_cpu_instance(
        num_layers=1,
        num_shards=1,
        slice_byte_size=1024,
        local_port=0,
        listener_port=0,
        bind_ip="127.0.0.1",
    )
    self.addCleanup(ws_source.shutdown)
    self.addCleanup(ws_dest.shutdown)

    m0 = ws_source.get_metrics()
    self.assertEqual(m0["total_h2h_bytes"], 0)
    self.assertEqual(m0["total_h2h_time_ms"], 0.0)
    self.assertEqual(m0["total_h2h_bandwidth_gbps"], 0.0)

    def _send_ctrl_req(port: int, req: raiden_service_pb2.ControlRequest):
      resp = _send_control_request(port, req)
      self.assertTrue(resp.success, resp.message)

    for step in range(2):
      uuid = 70001 + step
      dst_req = raiden_service_pb2.ControlRequest(
          command=raiden_service_pb2.ControlRequest.COMMAND_START_TRANSFER,
          start_transfer_request=raiden_service_pb2.StartTransferRequest(
              is_sender=False,
              uuid=uuid,
              expected_block_count=1,
              expected_layer_chunk_counts={0: 1},
          ),
      )
      _send_ctrl_req(ws_dest.listener_port, dst_req)

      src_transfer_req = raiden_service_pb2.StartTransferRequest(
          is_sender=True,
          uuid=uuid,
          skip_d2h=True,
      )
      sched = src_transfer_req.shard_push_schedules[0]
      entry = sched.entries.add()
      entry.dst_peer = f"127.0.0.1:{ws_dest.local_port}"
      entry.dst_shard_idx = 0
      entry.src_offset_bytes = 0
      entry.dst_offset_bytes = 0
      entry.size_bytes = 1024
      entry.count = 1
      entry.layer_idx = 0

      src_req = raiden_service_pb2.ControlRequest(
          command=raiden_service_pb2.ControlRequest.COMMAND_START_TRANSFER,
          start_transfer_request=src_transfer_req,
      )
      _send_ctrl_req(ws_source.listener_port, src_req)
      ws_dest.wait_for_transfer_completion(uuid)

    m2 = ws_source.get_metrics()
    self.assertEqual(m2["total_h2h_bytes"], 2048)
    self.assertGreater(m2["total_h2h_time_ms"], 0.0)
    self.assertGreater(m2["total_h2h_bandwidth_gbps"], 0.0)
    self.assertEqual(m2["push_resharded_call_count"], 2)

    ws_source.reset_metrics()
    m_reset = ws_source.get_metrics()
    self.assertEqual(m_reset["total_h2h_bytes"], 0)
    self.assertEqual(m_reset["total_h2h_time_ms"], 0.0)
    self.assertEqual(m_reset["total_h2h_bandwidth_gbps"], 0.0)
    self.assertEqual(m_reset["push_resharded_call_count"], 0)

  def test_local_d2h_and_h2d_record_metrics(self):
    """Explicit d2h()/h2d() calls show up in get_metrics()."""
    # Tile-aligned shapes, so the on-device size has no layout padding.
    shapes = [(256, 1024), (512, 2048)]
    arrs = [
        jax.device_put(jnp.full(shape, 3.0, dtype=self.dtype), self.sharding)
        for shape in shapes
    ]
    for arr in arrs:
      arr.block_until_ready()
    logical_bytes = sum(arr.nbytes for arr in arrs)
    ws = WeightSynchronizer(
        jax_arrays=arrs,
        local_port=0,
        unsafe_skip_buffer_lock=True,
    )
    self.addCleanup(ws.shutdown)

    m0 = ws.get_metrics()
    self.assertEqual(m0["d2h_call_count"], 0)
    self.assertEqual(m0["last_d2h_bytes"], 0)
    self.assertEqual(m0["last_h2d_bytes"], 0)
    self.assertEqual(m0["h2d_bandwidth_gbps"], 0.0)

    ws.d2h()
    m1 = ws.get_metrics()
    self.assertEqual(m1["d2h_call_count"], 1)
    self.assertGreaterEqual(m1["last_d2h_bytes"], logical_bytes)
    self.assertEqual(m1["total_d2h_bytes"], m1["last_d2h_bytes"])
    self.assertGreater(m1["last_d2h_time_ms"], 0.0)
    self.assertGreater(m1["d2h_bandwidth_gbps"], 0.0)

    ws.h2d()
    m2 = ws.get_metrics()
    # H2D writes back exactly the bytes D2H read.
    self.assertEqual(m2["last_h2d_bytes"], m1["last_d2h_bytes"])
    self.assertEqual(m2["total_h2d_bytes"], m2["last_h2d_bytes"])
    self.assertGreater(m2["last_h2d_time_ms"], 0.0)
    self.assertEqual(m2["total_h2d_time_ms"], m2["last_h2d_time_ms"])
    self.assertGreater(m2["h2d_bandwidth_gbps"], 0.0)
    self.assertGreater(m2["last_h2d_active_ms"], 0.0)
    self.assertGreater(m2["last_h2d_span_ms"], 0.0)
    self.assertGreater(m2["last_h2d_work_ms"], 0.0)
    self.assertGreaterEqual(m2["last_h2d_work_ms"], m2["last_h2d_active_ms"])
    self.assertGreaterEqual(m2["last_h2d_span_ms"], m2["last_h2d_active_ms"])
    self.assertEqual(m2["last_h2h_recv_span_ms"], 0.0)

    ws.d2h()
    ws.h2d()
    m3 = ws.get_metrics()
    self.assertEqual(m3["d2h_call_count"], 2)
    self.assertEqual(m3["total_d2h_bytes"], 2 * m1["last_d2h_bytes"])
    self.assertEqual(m3["total_h2d_bytes"], 2 * m2["last_h2d_bytes"])

    ws.reset_metrics()
    m_reset = ws.get_metrics()
    self.assertEqual(m_reset["d2h_call_count"], 0)
    self.assertEqual(m_reset["total_h2d_bytes"], 0)
    self.assertEqual(m_reset["total_h2d_time_ms"], 0.0)
    self.assertEqual(m_reset["last_h2h_recv_span_ms"], 0.0)
    self.assertEqual(m_reset["last_h2d_active_ms"], 0.0)
    self.assertEqual(m_reset["last_h2d_span_ms"], 0.0)
    self.assertEqual(m_reset["last_h2d_work_ms"], 0.0)

  def test_push_to_local_shard_when_global_shard_indices_collide(self):
    ws_source = WeightSynchronizer.test_only_create_cpu_instance(
        num_layers=1,
        num_shards=4,
        slice_byte_size=64,
        local_port=0,
        listener_port=0,
        bind_ip="127.0.0.1",
        global_shard_indices=[0, 4, 8, 12],
    )
    # Process 1 on a 4-process mesh has global_shard_indices=[1, 5, 9, 13],
    # where global_shard_indices[0] == 1 collides with local dst_shard_idx == 1.
    ws_dest = WeightSynchronizer.test_only_create_cpu_instance(
        num_layers=1,
        num_shards=4,
        slice_byte_size=64,
        local_port=0,
        listener_port=0,
        bind_ip="127.0.0.1",
        global_shard_indices=[1, 5, 9, 13],
    )
    self.addCleanup(ws_source.shutdown)
    self.addCleanup(ws_dest.shutdown)

    for shard_idx in range(4):
      src_buf = ws_source.get_host_buffer(layer_idx=0, shard_idx=shard_idx)
      src_buf[:64] = 10 + shard_idx
      dst_buf = ws_dest.get_host_buffer(layer_idx=0, shard_idx=shard_idx)
      dst_buf[:64] = 0

    def _send_ctrl_req(port: int, req: raiden_service_pb2.ControlRequest):
      resp = _send_control_request(port, req)
      self.assertTrue(resp.success, resp.message)

    uuid = 80001
    dst_req = raiden_service_pb2.ControlRequest(
        command=raiden_service_pb2.ControlRequest.COMMAND_START_TRANSFER,
        start_transfer_request=raiden_service_pb2.StartTransferRequest(
            is_sender=False,
            uuid=uuid,
            expected_block_count=4,
            expected_layer_chunk_counts={0: 4},
        ),
    )
    _send_ctrl_req(ws_dest.listener_port, dst_req)

    src_transfer_req = raiden_service_pb2.StartTransferRequest(
        is_sender=True,
        uuid=uuid,
        skip_d2h=True,
    )
    for shard_idx in range(4):
      sched = src_transfer_req.shard_push_schedules[shard_idx]
      entry = sched.entries.add()
      entry.dst_peer = f"127.0.0.1:{ws_dest.local_port}"
      entry.dst_shard_idx = shard_idx
      entry.src_offset_bytes = 0
      entry.dst_offset_bytes = 0
      entry.size_bytes = 64
      entry.count = 1
      entry.layer_idx = 0

    src_req = raiden_service_pb2.ControlRequest(
        command=raiden_service_pb2.ControlRequest.COMMAND_START_TRANSFER,
        start_transfer_request=src_transfer_req,
    )
    _send_ctrl_req(ws_source.listener_port, src_req)
    ws_dest.wait_for_transfer_completion(uuid)

    for shard_idx in range(4):
      dst_buf = ws_dest.get_host_buffer(layer_idx=0, shard_idx=shard_idx)
      np.testing.assert_array_equal(dst_buf[:64], 10 + shard_idx)

  def _make_delta_test_arrays(
      self, i8_fill: int, f32_fill: float
  ) -> list[jax.Array]:
    sharding_2d = jax.sharding.NamedSharding(
        self.mesh_2d, jax.sharding.PartitionSpec("x", "y")
    )
    arrs = [
        jax.device_put(jnp.full((8, 16), i8_fill, dtype=jnp.int8), sharding_2d),
        jax.device_put(
            jnp.full((8, 8), f32_fill, dtype=jnp.float32), sharding_2d
        ),
    ]
    for arr in arrs:
      arr.block_until_ready()
    return arrs

  def test_delta_layers_metadata_and_validation(self):
    arrs = self._make_delta_test_arrays(0, 0.0)

    # Delta off (None or empty dict): no patch layers, generation stays 0.
    for empty_delta in (None, {}):
      ws_off = WeightSynchronizer(
          jax_arrays=arrs,
          local_port=0,
          unsafe_skip_buffer_lock=True,
          bind_ip="127.0.0.1",
          delta_layers=empty_delta,
      )
      self.addCleanup(ws_off.shutdown)
      self.assertEmpty(ws_off.delta_patch_layers())
      self.assertEqual(ws_off.num_weight_layers, 2)
      self.assertEqual(ws_off.num_layers, 2)
      self.assertEqual(ws_off.staging_generation(0), 0)

    # Delta on for layer 0 (1-byte [8, 16] split 2x2 locally, 4x4 on sender).
    ws = WeightSynchronizer(
        jax_arrays=arrs,
        local_port=0,
        unsafe_skip_buffer_lock=True,
        bind_ip="127.0.0.1",
        delta_layers={0: {"patch_capacity": 64, "sender_shards": [4, 4]}},
    )
    self.addCleanup(ws.shutdown)
    self.assertEqual(
        ws.delta_patch_layers(),
        [{
            "patch_layer_idx": 2,
            "weight_layer_idx": 0,
            "patch_capacity": 64,
            "segment_words": _RDLT_HEADER_WORDS + 1 + 64,
            "segments_per_shard": [4, 4, 4, 4],
        }],
    )
    self.assertEqual(ws.staging_generation(0), 0)
    self.assertEqual(ws.staging_generation(1), 0)
    patch_buf = ws.get_host_buffer(layer_idx=2, shard_idx=0)
    self.assertEqual(patch_buf.size, 4 * (_RDLT_HEADER_WORDS + 1 + 64) * 4)

    # Integer validation traps on h2d(uuid), wait_for_transfer_completion(uuid),
    # and staging_generation(layer_idx), plus numpy.integer parity with FFI.
    self.assertEqual(ws.staging_generation(np.int64(0)), 0)
    for bad_uuid in (True, False, np.bool_(True), -1, 1 << 64, 1.5, "1"):
      with self.assertRaisesRegex(ValueError, "uuid"):
        ws.h2d(bad_uuid)
      with self.assertRaisesRegex(ValueError, "uuid"):
        ws.wait_for_transfer_completion(bad_uuid)
    for bad_layer_idx in (
        True,
        False,
        np.bool_(True),
        -1,
        2,
        99,
        1 << 64,
        0.0,
        "0",
    ):
      with self.assertRaisesRegex(ValueError, "layer_idx"):
        ws.staging_generation(bad_layer_idx)

    # Invalid specs rejected by Python validation with ValueError.
    py_bad_cases = (
        ([], "mapping or None"),
        (
            {True: {"patch_capacity": 64, "sender_shards": [4, 4]}},
            "not bool",
        ),
        (
            {np.bool_(True): {"patch_capacity": 64, "sender_shards": [4, 4]}},
            "not bool",
        ),
        (
            {-1: {"patch_capacity": 64, "sender_shards": [4, 4]}},
            ">= 0",
        ),
        (
            {5: {"patch_capacity": 64, "sender_shards": [4, 4]}},
            "names array 5",
        ),
        ({0: "not_a_mapping"}, "must be a mapping"),
        ({0: {"patch_capacity": 64}}, "invalid keys"),
        (
            {
                0: {
                    "patch_capacity": 64,
                    "sender_shards": [4, 4],
                    1: 2,
                    "extra": 3,
                }
            },
            "invalid keys",
        ),
        (
            {0: {"patch_capacity": True, "sender_shards": [4, 4]}},
            "not bool",
        ),
        (
            {0: {"patch_capacity": 0, "sender_shards": [4, 4]}},
            ">= 1",
        ),
        (
            {0: {"patch_capacity": 1 << 32, "sender_shards": [4, 4]}},
            "<=",
        ),
        (
            {0: {"patch_capacity": 64, "sender_shards": "44"}},
            "sequence of ints",
        ),
        (
            {0: {"patch_capacity": 64, "sender_shards": [True, 4]}},
            "not bool",
        ),
        (
            {0: {"patch_capacity": 64, "sender_shards": [0, 4]}},
            ">= 1",
        ),
        (
            {0: {"patch_capacity": 64, "sender_shards": [4]}},
            "does not match the array's shape",
        ),
    )
    for bad_delta, pattern in py_bad_cases:
      with self.assertRaisesRegex(ValueError, pattern):
        WeightSynchronizer(
            jax_arrays=arrs,
            local_port=0,
            unsafe_skip_buffer_lock=True,
            bind_ip="127.0.0.1",
            delta_layers=bad_delta,
        )

    # Non-unit slice step rejected loudly instead of silently dropping step.
    strided_arr = _StubArray((8, 16), (slice(0, 8, 2), slice(0, 16)))
    with self.assertRaisesRegex(ValueError, "non-unit slice step"):
      WeightSynchronizer(
          jax_arrays=[strided_arr],
          global_shard_indices=[0],
          delta_layers={0: {"patch_capacity": 8, "sender_shards": [1, 1]}},
      )

    # Invalid specs rejected by C++ CreateWithDelta (dtype / divisibility).
    cpp_bad_cases = (
        (
            {1: {"patch_capacity": 64, "sender_shards": [2, 2]}},
            "1-byte or 2-byte",
        ),
        (
            {0: {"patch_capacity": 64, "sender_shards": [3, 4]}},
            "not evenly divisible",
        ),
    )
    for bad_delta, pattern in cpp_bad_cases:
      with self.assertRaisesRegex(RuntimeError, pattern):
        WeightSynchronizer(
            jax_arrays=arrs,
            local_port=0,
            unsafe_skip_buffer_lock=True,
            bind_ip="127.0.0.1",
            delta_layers=bad_delta,
        )

  def test_delta_layers_rebind_preserves_staging_generation_and_delta_round(
      self,
  ):
    """Regression test for Round-1 rebind with delta_layers enabled."""
    for auto_h2d in (True, False):
      with self.subTest(auto_h2d=auto_h2d):
        src_arrs = self._make_delta_test_arrays(7, 5.0)
        dst_arrs = self._make_delta_test_arrays(0, 0.0)

        ws_source = WeightSynchronizer(
            jax_arrays=src_arrs,
            local_port=0,
            unsafe_skip_buffer_lock=True,
            listener_port=0,
            bind_ip="127.0.0.1",
        )
        ws_dest = WeightSynchronizer(
            jax_arrays=dst_arrs,
            local_port=0,
            unsafe_skip_buffer_lock=True,
            listener_port=0,
            bind_ip="127.0.0.1",
            auto_h2d=auto_h2d,
            delta_layers={0: {"patch_capacity": 64, "sender_shards": [4, 4]}},
        )
        self.addCleanup(ws_source.shutdown)
        self.addCleanup(ws_dest.shutdown)
        self.assertEqual(ws_dest.num_weight_layers, 2)
        self.assertEqual(ws_dest.num_layers, 3)

        # Round 0: FULL transfer (uuid=92001).
        ws_source.d2h()
        full_uuid = 92001
        _run_layer_transfer(
            self,
            ws_source,
            ws_dest,
            full_uuid,
            ((0, 4 * 8 * 1), (1, 4 * 4 * 4)),
        )
        if not auto_h2d:
          ws_dest.h2d(np.uint64(full_uuid))
        self.assertEqual(ws_dest.staging_generation(0), full_uuid)
        self.assertEqual(ws_dest.staging_generation(1), full_uuid)
        full_metrics = ws_dest.get_metrics()
        self.assertEqual(full_metrics["last_delta_applied_elements"], 0)
        self.assertEqual(full_metrics["last_delta_validate_ms"], 0.0)
        self.assertEqual(full_metrics["last_delta_apply_ms"], 0.0)
        self.assertEqual(full_metrics["last_delta_h2d_ms"], 0.0)
        np.testing.assert_array_equal(np.asarray(dst_arrs[0]), 7)
        np.testing.assert_array_equal(np.asarray(dst_arrs[1]), 5.0)

        # Round 1 rebind: bind_weights() must expect num_weight_layers (2), not
        # num_layers (3), and must preserve staging_generation across rebind.
        rebound_dst_arrs = self._make_delta_test_arrays(-1, -1.0)
        with self.assertRaisesRegex(RuntimeError, "expected 2, got 3"):
          ws_dest.bind_weights(rebound_dst_arrs + [rebound_dst_arrs[0]])

        ws_dest.bind_weights(rebound_dst_arrs)
        self.assertEqual(ws_dest.staging_generation(0), full_uuid)
        self.assertEqual(ws_dest.staging_generation(1), full_uuid)
        self.assertLen(ws_dest.delta_patch_layers(), 1)

        ws_dest.h2d(full_uuid)
        np.testing.assert_array_equal(_live_np(rebound_dst_arrs[0]), 7)
        np.testing.assert_array_equal(_live_np(rebound_dst_arrs[1]), 5.0)
        np.testing.assert_array_equal(_live_np(dst_arrs[0]), 7)

        # Round 1 DELTA transfer (uuid=92002): patch layer 0 via patch layer 2
        # with distinct values per (shard, segment) to pin routing/ordering,
        # and send layer 1 in full (updated to 9.0).
        delta_uuid = 92002
        patch_info = ws_dest.delta_patch_layers()[0]
        patch_layer_idx = patch_info["patch_layer_idx"]
        seg_words = patch_info["segment_words"]
        segs_per_shard = patch_info["segments_per_shard"][0]
        patch_shard_bytes = segs_per_shard * seg_words * 4
        ws_delta_src = WeightSynchronizer.test_only_create_cpu_instance(
            num_layers=3,
            num_shards=4,
            slice_byte_size=[4 * 8 * 1, 4 * 4 * 4, patch_shard_bytes],
            local_port=0,
            listener_port=0,
            bind_ip="127.0.0.1",
        )
        self.addCleanup(ws_delta_src.shutdown)
        for shard_idx in range(4):
          dense_buf = ws_delta_src.get_host_buffer(
              layer_idx=1, shard_idx=shard_idx
          )
          dense_buf[: 4 * 4 * 4] = (
              np.full((4, 4), 9.0, dtype=np.float32).view(np.uint8).ravel()
          )
          # Source sender_shards=[4, 4] on [8, 16] => 2*4=8 elems per shard.
          segs = [
              _encode_i8_segment(
                  base_gen=full_uuid,
                  new_gen=delta_uuid,
                  shard_elements=8,
                  capacity=64,
                  entries=[(0, 11 + 4 * shard_idx + seg_idx)],
              )
              for seg_idx in range(segs_per_shard)
          ]
          patch_buf = ws_delta_src.get_host_buffer(
              layer_idx=patch_layer_idx, shard_idx=shard_idx
          )
          patch_buf[:patch_shard_bytes] = np.concatenate(segs).view(np.uint8)

        _run_layer_transfer(
            self,
            ws_delta_src,
            ws_dest,
            delta_uuid,
            ((1, 4 * 4 * 4), (patch_layer_idx, patch_shard_bytes)),
        )
        if not auto_h2d:
          ws_dest.h2d(delta_uuid)

        self.assertEqual(ws_dest.staging_generation(0), delta_uuid)
        self.assertEqual(ws_dest.staging_generation(1), delta_uuid)
        delta_metrics = ws_dest.get_metrics()
        self.assertEqual(delta_metrics["last_delta_applied_elements"], 16)
        if not auto_h2d:
          self.assertEqual(delta_metrics["last_delta_h2d_ms"], 0.0)

        expected_l0 = np.full((8, 16), 7, dtype=np.int8)
        for shard_idx, shard in enumerate(
            rebound_dst_arrs[0].addressable_shards
        ):
          row0, col0 = (
              sl.indices(dim)[0]
              for sl, dim in zip(shard.index, (8, 16), strict=True)
          )
          for seg_idx in range(segs_per_shard):
            expected_l0[row0 + 2 * (seg_idx // 2), col0 + 4 * (seg_idx % 2)] = (
                11 + 4 * shard_idx + seg_idx
            )
        np.testing.assert_array_equal(
            _live_np(rebound_dst_arrs[0]), expected_l0
        )
        np.testing.assert_array_equal(_live_np(rebound_dst_arrs[1]), 9.0)
        # Original Round 0 arrays remain untouched after rebind + Round 1 delta.
        np.testing.assert_array_equal(_live_np(dst_arrs[0]), 7)
        np.testing.assert_array_equal(_live_np(dst_arrs[1]), 5.0)

        # Round 2 rejected patch (stale base_gen): wait raises RuntimeError and
        # layer 0 keeps its prior staging_generation (Pass 1 validation fails
        # before modifying staging).
        bad_uuid = 92003
        stale_seg = _encode_i8_segment(
            base_gen=full_uuid,  # Stale: receiver now holds delta_uuid.
            new_gen=bad_uuid,
            shard_elements=8,
            capacity=64,
            entries=[(0, 99)],
        )
        for shard_idx in range(4):
          patch_buf = ws_delta_src.get_host_buffer(
              layer_idx=patch_layer_idx, shard_idx=shard_idx
          )
          patch_buf[:patch_shard_bytes] = np.tile(
              stale_seg, segs_per_shard
          ).view(np.uint8)
        with self.assertRaisesRegex(RuntimeError, "base_generation|generation"):
          _run_layer_transfer(
              self,
              ws_delta_src,
              ws_dest,
              bad_uuid,
              ((patch_layer_idx, patch_shard_bytes),),
          )
        self.assertEqual(ws_dest.staging_generation(0), delta_uuid)
        np.testing.assert_array_equal(
            _live_np(rebound_dst_arrs[0]), expected_l0
        )

        ws_dest.reset_metrics()
        reset_metrics = ws_dest.get_metrics()
        self.assertEqual(reset_metrics["last_delta_applied_elements"], 0)
        self.assertEqual(reset_metrics["last_delta_validate_ms"], 0.0)
        self.assertEqual(reset_metrics["last_delta_apply_ms"], 0.0)
        self.assertEqual(reset_metrics["last_delta_h2d_ms"], 0.0)

        # Explicit d2h() overwrites host staging and clears staging_generation.
        ws_dest.d2h()
        self.assertEqual(ws_dest.staging_generation(0), 0)
        self.assertEqual(ws_dest.staging_generation(1), 0)

  def test_unbind_weights_and_rebind(self):
    """Verifies unbind_weights(), unbound guards, and rebind with persistent dest."""
    for auto_h2d in (True, False):
      with self.subTest(auto_h2d=auto_h2d):
        src_v1 = [
            jax.device_put(
                jnp.full(self.shape, 5.0, dtype=self.dtype), self.sharding
            )
        ]
        dst_arrs = [
            jax.device_put(
                jnp.zeros(self.shape, dtype=self.dtype), self.sharding
            )
        ]
        src_v1[0].block_until_ready()
        dst_arrs[0].block_until_ready()

        ws_source = WeightSynchronizer(
            jax_arrays=src_v1,
            local_port=0,
            unsafe_skip_buffer_lock=True,
            listener_port=0,
            bind_ip="127.0.0.1",
        )
        ws_dest = WeightSynchronizer(
            jax_arrays=dst_arrs,
            local_port=0,
            unsafe_skip_buffer_lock=True,
            listener_port=0,
            bind_ip="127.0.0.1",
            auto_h2d=auto_h2d,
        )
        self.addCleanup(ws_source.shutdown)
        self.addCleanup(ws_dest.shutdown)

        # Round 1: transfer V1 (5.0 -> 0.0).
        ws_source.d2h()
        shard_bytes = (
            (self.shape[0] // len(self.devices)) * self.shape[1] * 4
        )
        _run_layer_transfer(
            self,
            ws_source,
            ws_dest,
            uuid=93001 if auto_h2d else 93002,
            layer_shard_bytes=((0, shard_bytes),),
            num_shards=len(self.devices),
        )
        if not auto_h2d:
          ws_dest.h2d()
        np.testing.assert_array_equal(_live_np(dst_arrs[0]), 5.0)

        # Unbind source twice (idempotent); ports and host staging stay alive.
        orig_port = ws_source.local_port
        orig_listener = ws_source.listener_port
        orig_host_size = ws_source.get_host_buffer(
            layer_idx=0, shard_idx=0
        ).size
        ws_source.unbind_weights()
        ws_source.unbind_weights()
        self.assertEqual(ws_source.local_port, orig_port)
        self.assertEqual(ws_source.listener_port, orig_listener)
        self.assertEqual(
            ws_source.get_host_buffer(layer_idx=0, shard_idx=0).size,
            orig_host_size,
        )
        self.assertGreaterEqual(orig_host_size, shard_bytes)

        # Device transfers fail loudly while unbound; empty bind stays invalid.
        with self.assertRaisesRegex(RuntimeError, "unbound"):
          ws_source.d2h()
        with self.assertRaisesRegex(RuntimeError, "unbound"):
          ws_source.h2d()
        with self.assertRaises(RuntimeError):
          ws_source.bind_weights([])

        # Round 2: re-bind source to V2 (10.0) without re-binding destination.
        src_v2 = [
            jax.device_put(
                jnp.full(self.shape, 10.0, dtype=self.dtype), self.sharding
            )
        ]
        src_v2[0].block_until_ready()
        ws_source.bind_weights(src_v2)
        ws_source.d2h()
        _run_layer_transfer(
            self,
            ws_source,
            ws_dest,
            uuid=93003 if auto_h2d else 93004,
            layer_shard_bytes=((0, shard_bytes),),
            num_shards=len(self.devices),
        )
        if not auto_h2d:
          ws_dest.h2d()
        np.testing.assert_array_equal(_live_np(dst_arrs[0]), 10.0)
        np.testing.assert_array_equal(_live_np(src_v1[0]), 5.0)

        # Unbinding after shutdown is a safe no-op.
        ws_source.shutdown()
        ws_source.unbind_weights()

  def test_unbind_weights_releases_device_memory(self):
    """Verifies unbind_weights() releases native device HBM holds."""
    is_tpu = self.devices[0].platform == "tpu"
    if is_tpu:
      for dev in self.devices:
        self.assertIsNotNone(dev.memory_stats())
    has_mem_stats = self.devices[0].memory_stats() is not None
    # Use an (8, N) per-shard shape (tile-aligned on TPU) = 64 MiB/shard on TPU.
    cols = 2 * 1024 * 1024 if has_mem_stats else 128
    shard_bytes = 8 * cols * 4  # float32
    shape = (len(self.devices) * 8, cols)

    def bytes_in_use_per_device():
      return [dev.memory_stats()["bytes_in_use"] for dev in self.devices]

    make_tmp = jax.jit(
        lambda val: jnp.full(shape, val, dtype=jnp.float32),
        out_shardings=self.sharding,
    )
    # Warm up compilation before measuring baseline HBM.
    warmup = make_tmp(0.0)
    warmup.block_until_ready()
    del warmup
    gc.collect()

    baseline = bytes_in_use_per_device() if has_mem_stats else []

    # Round 1: initial WeightSynchronizer construction pins HBM.
    tmp1 = make_tmp(3.0)
    tmp1.block_until_ready()
    ws = WeightSynchronizer(
        jax_arrays=[tmp1],
        local_port=0,
        unsafe_skip_buffer_lock=True,
        bind_ip="127.0.0.1",
    )
    self.addCleanup(ws.shutdown)
    ws.d2h()

    r1_bound = bytes_in_use_per_device() if has_mem_stats else []
    del tmp1
    gc.collect()
    r1_after_py_drop = bytes_in_use_per_device() if has_mem_stats else []
    ws.unbind_weights()
    gc.collect()
    r1_after_unbind = bytes_in_use_per_device() if has_mem_stats else []

    if has_mem_stats:
      for i in range(len(self.devices)):
        self.assertGreaterEqual(r1_bound[i] - baseline[i], shard_bytes // 2)
        # Dropping Python refs alone does not free HBM while native holds live.
        self.assertGreaterEqual(
            r1_after_py_drop[i] - baseline[i], shard_bytes // 2
        )
        # unbind_weights() drops native buffer_holds_ and reclaims HBM.
        self.assertLessEqual(r1_after_unbind[i], r1_bound[i] - shard_bytes // 2)

    with self.assertRaisesRegex(RuntimeError, "unbound"):
      ws.d2h()

    # Round 2: re-binding via bind_weights() and unbinding again frees HBM too.
    tmp2 = make_tmp(7.0)
    tmp2.block_until_ready()
    ws.bind_weights([tmp2])
    ws.d2h()
    r2_bound = bytes_in_use_per_device() if has_mem_stats else []
    del tmp2
    gc.collect()
    r2_after_py_drop = bytes_in_use_per_device() if has_mem_stats else []
    ws.unbind_weights()
    gc.collect()
    r2_after_unbind = bytes_in_use_per_device() if has_mem_stats else []

    if has_mem_stats:
      for i in range(len(self.devices)):
        self.assertGreaterEqual(
            r2_after_py_drop[i] - r1_after_unbind[i], shard_bytes // 2
        )
        self.assertLessEqual(r2_after_unbind[i], r2_bound[i] - shard_bytes // 2)

    with self.assertRaisesRegex(RuntimeError, "unbound"):
      ws.d2h()


if __name__ == "__main__":
  absltest.main()

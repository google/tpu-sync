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

import os

from absl.testing import absltest  # pylint: disable=g-import-not-at-top
import jax
import jax.numpy as jnp
import numpy as np

from tpu_sync.api.jax import weight_synchronizer
from tpu_sync.common.control_pipe import control_pipe_client
from tpu_sync.rpc import raiden_service_pb2
from tpu_sync.rpc import weight_transfer_worker_service_pb2 as worker_service_pb2

os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"

WeightSynchronizer = weight_synchronizer.WeightSynchronizer

# Longest weight version a synchronizer accepts (kMaxWeightVersionBytes).
_MAX_WEIGHT_VERSION_BYTES = 256

# Timeout of a control RPC to a synchronizer's listener.
_LISTENER_RPC_TIMEOUT_SECS = 10.0

# Longest wait of an AwaitWeightReceiveRequest for its receive to commit; below
# _LISTENER_RPC_TIMEOUT_SECS so that the listener answers before the RPC fails.
_AWAIT_TIMEOUT_MS = 5000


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

  def test_h2d_version_copies_only_the_committed_version_to_device(self):
    # Tile-aligned shards, so device and logical bytes also match on TPU.
    shape = (64, 128)
    src_arrs = [
        jax.device_put(
            jnp.arange(np.prod(shape), dtype=self.dtype).reshape(shape),
            self.sharding,
        )
    ]
    dst_arrs = [
        jax.device_put(jnp.zeros(shape, dtype=self.dtype), self.sharding)
    ]
    for arr in src_arrs + dst_arrs:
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
        listener_port=0,
        bind_ip="127.0.0.1",
    )
    self.addCleanup(ws_source.shutdown)
    self.addCleanup(ws_dest.shutdown)
    pipe_client = control_pipe_client.ControlPipeClient(
        backend=control_pipe_client.ControlPipeBackendType.GRPC
    )
    self.addCleanup(pipe_client.close)
    # An embedded NUL and a non-UTF-8 byte, which the binding must keep.
    version = b"v\x00\xff"
    version_pattern = r'version\(len=3, "v\\x00\\xff"\)'
    with self.assertRaisesRegex(
        RuntimeError, "NOT_FOUND: .*" + version_pattern
    ):
      ws_dest.h2d_version(version)

    # Commits `version` on ws_dest as a coordinator does: prepare, push, await.
    uuid = 90001
    newer_uuid = 90002
    src_shards = src_arrs[0].addressable_shards
    prepare = worker_service_pb2.PrepareWeightReceiveRequest(
        uuid=uuid,
        expected_senders=["trainer/0"],
        chunks=[
            worker_service_pb2.Chunks(
                sender="trainer/0", layer_chunk_counts={0: len(src_shards)}
            )
        ],
    )
    prepare.version.tag = version
    pipe_client.call_sync(
        f"localhost:{ws_dest.listener_port}",
        prepare,
        worker_service_pb2.PrepareWeightReceiveResponse,
        timeout=_LISTENER_RPC_TIMEOUT_SECS,
    )
    # Sends each source shard whole to the destination shard of its device.
    push = worker_service_pb2.StartWeightPushRequest(uuid=uuid)
    for shard_idx, shard in enumerate(src_shards):
      entry = push.coordinated.shard_push_schedules[shard_idx].entries.add()
      entry.dst_peers.append(f"127.0.0.1:{ws_dest.local_port}")
      entry.dst_shard_idx = shard_idx
      entry.size_bytes = shard.data.nbytes
      entry.layer_idx = 0
    pipe_client.call_sync(
        f"localhost:{ws_source.listener_port}",
        push,
        worker_service_pb2.StartWeightPushResponse,
        timeout=_LISTENER_RPC_TIMEOUT_SECS,
    )
    await_request = worker_service_pb2.AwaitWeightReceiveRequest(
        uuid=uuid, timeout_ms=_AWAIT_TIMEOUT_MS
    )
    await_request.version.tag = version
    awaited = pipe_client.call_sync(
        f"localhost:{ws_dest.listener_port}",
        await_request,
        worker_service_pb2.AwaitWeightReceiveResponse,
        timeout=_LISTENER_RPC_TIMEOUT_SECS,
    )
    self.assertEqual(
        awaited.state,
        worker_service_pb2.AwaitWeightReceiveResponse.STATE_COMMITTED,
    )
    # The commit only staged host memory. jnp.any() reads the device buffers
    # without caching a host copy of the array, which np.asarray() would.
    self.assertFalse(jnp.any(dst_arrs[0]))

    ws_dest.h2d_version(version)

    np.testing.assert_array_equal(
        np.asarray(dst_arrs[0]), np.asarray(src_arrs[0])
    )
    with self.assertRaisesRegex(
        RuntimeError, r'NOT_FOUND: .*version\(len=2, "v2"\)'
    ):
      ws_dest.h2d_version(b"v2")
    # A newer receive unstages `version`.
    prepare.uuid = newer_uuid
    prepare.version.tag = b"v2"
    pipe_client.call_sync(
        f"localhost:{ws_dest.listener_port}",
        prepare,
        worker_service_pb2.PrepareWeightReceiveResponse,
        timeout=_LISTENER_RPC_TIMEOUT_SECS,
    )
    with self.assertRaisesRegex(
        RuntimeError, "NOT_FOUND: .*" + version_pattern
    ):
      ws_dest.h2d_version(version)

  def test_h2d_version_rejects_versions_longer_than_256_bytes(self):
    ws = WeightSynchronizer.test_only_create_cpu_instance(
        num_layers=1, num_shards=1, slice_byte_size=1024
    )
    self.addCleanup(ws.shutdown)
    # The longest valid version passes parsing and reaches the staging buffer.
    with self.assertRaisesRegex(
        RuntimeError, r"NOT_FOUND: .*version\(len=256, "
    ):
      ws.h2d_version(b"x" * _MAX_WEIGHT_VERSION_BYTES)
    with self.assertRaisesRegex(
        RuntimeError,
        "INVALID_ARGUMENT: h2d_version version has"
        f" {_MAX_WEIGHT_VERSION_BYTES + 1} bytes, more than"
        f" kMaxWeightVersionBytes={_MAX_WEIGHT_VERSION_BYTES}",
    ):
      ws.h2d_version(b"x" * (_MAX_WEIGHT_VERSION_BYTES + 1))


if __name__ == "__main__":
  absltest.main()

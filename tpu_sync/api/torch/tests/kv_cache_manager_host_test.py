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

"""Host-only tests for the Python pool-admission surface."""

import enum
import os
import unittest
from unittest import mock

from tpu_sync.api.torch import kv_cache_manager
from tpu_sync.api.torch import pool_layout


class KVCacheManagerHostTest(unittest.TestCase):

  def test_aliased_pool_admits_last_live_region_without_trailing_padding(self):
    manager = kv_cache_manager.KVCacheManager.create_host_only_for_testing(
        num_layers=1,
        num_shards=1,
        slice_byte_size=128,
        node_id=7,
        host_blocks=2,
        parallelism=1,
    )
    pool = pool_layout.PoolSpec(
        tag="aliased",
        storage_index=0,
        base_offset_bytes=32,
        block_stride_bytes=128,
        num_blocks=2,
        regions=(
            pool_layout.RegionSpec(
                name="payload",
                offset_bytes=0,
                stride_bytes=64,
                unit_bytes=32,
                num_units=2,
            ),
        ),
    )

    self.assertEqual(pool.storage_extent_end_bytes, 256)
    pool.validate(storage_bytes=256)
    self.assertTrue(manager.register_pools((pool,))["admitted"])
    first = manager.get_block_ref(pool_idx=0, block_id=0)
    last = manager.get_block_ref(pool_idx=0, block_id=1)
    self.assertEqual(last["ptr"], first["ptr"] + 128)

  def test_register_refs_tags_and_admission_summary(self):
    manager = kv_cache_manager.KVCacheManager.create_host_only_for_testing(
        num_layers=1,
        num_shards=1,
        slice_byte_size=256,
        node_id=7,
        host_blocks=4,
        parallelism=1,
    )
    first_pool = pool_layout.PoolSpec(
        tag="kind_a",
        storage_index=0,
        base_offset_bytes=32,
        block_stride_bytes=128,
        num_blocks=4,
        regions=(
            pool_layout.RegionSpec(
                name="payload",
                offset_bytes=0,
                stride_bytes=128,
                unit_bytes=128,
                num_units=1,
            ),
        ),
        dtype_tag="dtype_a",
    )
    second_pool = pool_layout.PoolSpec(
        tag="kind_b",
        storage_index=0,
        base_offset_bytes=640,
        block_stride_bytes=64,
        num_blocks=4,
        regions=(
            pool_layout.RegionSpec(
                name="payload",
                offset_bytes=0,
                stride_bytes=64,
                unit_bytes=64,
                num_units=1,
            ),
        ),
        dtype_tag="dtype_b",
    )

    summary = manager.register_pools((first_pool, second_pool))

    self.assertEqual(
        summary,
        {
            "admitted": True,
            "pools": 2,
            "storages": 1,
            "tags": {"kind_a": 1, "kind_b": 1},
            "host_staging": {
                "mode": "full",
                "leases": 0,
                "bounded_storage_bytes_per_shard": 0,
                "full_storage_bytes_per_shard": 1024,
                "storages": [{
                    "storage_index": 0,
                    "bounded": False,
                    "stride_bytes": 0,
                    "num_slots": 0,
                    "blocks_per_lease": 0,
                    "host_bytes_per_shard": 1024,
                    "free_slots": 0,
                }],
            },
        },
    )
    self.assertEqual(manager.admission_summary(), summary)
    self.assertEqual(manager.num_pools(), 2)
    self.assertEqual(manager.pool_ids_with_tag("kind_a"), [0])
    self.assertEqual(manager.pool_ids_with_tag("kind_b"), [1])
    self.assertEqual(manager.pool_ids_with_tag("missing"), [])

    first_ref = manager.get_block_ref(pool_idx=0, block_id=0)
    first_ref_last = manager.get_block_ref(pool_idx=0, block_id=3)
    second_ref = manager.get_block_ref(pool_idx=1, block_id=2)
    self.assertEqual(first_ref_last["ptr"], first_ref["ptr"] + 3 * 128)
    self.assertEqual(second_ref["ptr"], first_ref["ptr"] + (640 - 32) + 2 * 64)
    self.assertEqual(first_ref["block_stride_bytes"], 128)
    self.assertEqual(second_ref["block_stride_bytes"], 64)
    self.assertEqual(first_ref["tag"], "kind_a")
    self.assertEqual(second_ref["tag"], "kind_b")
    self.assertEqual(second_ref["dtype_tag"], "dtype_b")
    self.assertEqual(manager.pool_spec(1)["base_offset_bytes"], 640)

    with self.assertRaisesRegex(RuntimeError, "host-only manager"):
      manager.d2h_pool_blocks(pool_idx=0, block_ids=[0])
    with self.assertRaisesRegex(RuntimeError, "host-only manager"):
      manager.h2d_pool_blocks(pool_idx=0, block_ids=[0])

  def test_shared_memory_mapping_api(self):
    manager = kv_cache_manager.KVCacheManager.create_host_only_for_testing(
        num_layers=1,
        num_shards=1,
        slice_byte_size=128,
        node_id=7,
        host_blocks=2,
        parallelism=1,
    )
    self.assertFalse(manager.experimental_is_shared_memory_mapped)

    # Map with null address or 0 size raises RuntimeError
    with self.assertRaises(RuntimeError):
      manager.experimental_map_shared_memory(0, 4096)
    with self.assertRaises(RuntimeError):
      manager.experimental_map_shared_memory(4096, 0)

    # Unmap when not mapped raises RuntimeError
    with self.assertRaises(RuntimeError):
      manager.experimental_unmap_shared_memory()

    # Host-only manager has no active PJRT client for DMA mapping
    with self.assertRaisesRegex(RuntimeError, "no active PJRT client"):
      manager.experimental_map_shared_memory(4096, 4096)

    # The binding accepts page_nbytes, and the missing client is reported
    # before the page is validated: page_nbytes=0 would otherwise be rejected.
    with self.assertRaisesRegex(RuntimeError, "no active PJRT client"):
      manager.experimental_map_shared_memory(4096, 4096, page_nbytes=0)

  def test_cancel_and_settled_receive_and_send_surface(self):
    # pylint: disable=g-import-not-at-top
    from tpu_sync.frameworks.torch import _tpu_raiden_host
    # pylint: enable=g-import-not-at-top

    self.assertTrue(kv_cache_manager.SUPPORTS_CANCEL_RECEIVE)
    self.assertTrue(kv_cache_manager.SUPPORTS_CANCEL_SEND)
    self.assertTrue(kv_cache_manager.KVCacheManager.SUPPORTS_CANCEL_RECEIVE)
    self.assertTrue(kv_cache_manager.KVCacheManager.SUPPORTS_CANCEL_SEND)
    self.assertTrue(_tpu_raiden_host.SUPPORTS_CANCEL_RECEIVE)
    self.assertTrue(_tpu_raiden_host.SUPPORTS_CANCEL_SEND)
    self.assertTrue(_tpu_raiden_host.KVCacheManager.SUPPORTS_CANCEL_RECEIVE)
    self.assertTrue(_tpu_raiden_host.KVCacheManager.SUPPORTS_CANCEL_SEND)

    manager = kv_cache_manager.KVCacheManager.create_host_only_for_testing(
        num_layers=1,
        num_shards=1,
        slice_byte_size=128,
        node_id=7,
        host_blocks=4,
        parallelism=1,
    )

    # Unknown UUIDs never error and report settled=True immediately.
    self.assertTrue(manager.is_receive_settled(9101))
    self.assertTrue(manager.cancel_receive(9101))
    self.assertTrue(manager.is_receive_settled(9101))
    with self.assertRaisesRegex(RuntimeError, "was cancelled"):
      manager.register_active_plan(9101, b"", is_sender=False)
    self.assertTrue(manager.is_send_settled(9201))
    self.assertTrue(manager.cancel_send(9201))
    self.assertTrue(manager.is_send_settled(9201))

    # Direct native _tpu_raiden_host.KVCacheManager exposes the same surface.
    raw_host = _tpu_raiden_host.KVCacheManager(
        num_layers=1,
        num_shards=1,
        slice_byte_size=128,
        node_id=8,
        host_blocks_to_allocate=2,
        parallelism=1,
    )
    self.assertTrue(raw_host.SUPPORTS_CANCEL_RECEIVE)
    self.assertTrue(raw_host.SUPPORTS_CANCEL_SEND)
    self.assertTrue(raw_host.is_receive_settled(9301))
    self.assertTrue(raw_host.cancel_receive(9301))
    self.assertTrue(raw_host.is_send_settled(9302))
    self.assertTrue(raw_host.cancel_send(9302))

  def test_peregrine_transfer_address_reflects_peregrine_enablement(self):
    with mock.patch.dict(os.environ, {}, clear=False):
      os.environ.pop("TPU_RAIDEN_ENABLE_PEREGRINE", None)
      manager_off = (
          kv_cache_manager.KVCacheManager.create_host_only_for_testing(
              num_layers=1,
              num_shards=1,
              slice_byte_size=128,
              node_id=7,
              local_port=0,
              host_blocks=2,
              parallelism=1,
          )
      )
      self.assertEqual(manager_off.peregrine_transfer_address, "")
      eps_off = manager_off.get_local_endpoints()
      self.assertGreater(len(eps_off), 0)
      self.assertEqual(eps_off[0]["peregrine_endpoint"], "")

    with mock.patch.dict(
        os.environ, {"TPU_RAIDEN_ENABLE_PEREGRINE": "1"}, clear=False
    ):
      manager_on = kv_cache_manager.KVCacheManager.create_host_only_for_testing(
          num_layers=1,
          num_shards=1,
          slice_byte_size=128,
          node_id=8,
          local_port=0,
          host_blocks=2,
          parallelism=1,
      )
      self.assertNotEqual(manager_on.peregrine_transfer_address, "")
      eps_on = manager_on.get_local_endpoints()
      self.assertGreater(len(eps_on), 0)
      self.assertEqual(
          manager_on.peregrine_transfer_address,
          eps_on[0]["peregrine_endpoint"],
      )

  def test_read_and_write_block_bytes_roundtrip_and_errors(self):
    manager = kv_cache_manager.KVCacheManager.create_host_only_for_testing(
        num_layers=1,
        num_shards=1,
        slice_byte_size=128,
        node_id=7,
        host_blocks=2,
        parallelism=1,
    )
    payload_0 = b"A" * 128
    payload_1 = b"B" * 128
    manager.write_block_bytes(layer_idx=0, block_id=0, payload=payload_0)
    manager.write_block_bytes(layer_idx=0, block_id=1, payload=payload_1)
    self.assertEqual(
        manager.read_block_bytes(layer_idx=0, block_id=0), payload_0
    )
    self.assertEqual(
        manager.read_block_bytes(layer_idx=0, block_id=1), payload_1
    )

    with self.assertRaisesRegex(RuntimeError, "out of range"):
      manager.read_block_bytes(layer_idx=1, block_id=0)
    with self.assertRaisesRegex(RuntimeError, "out of range"):
      manager.write_block_bytes(layer_idx=1, block_id=0, payload=payload_0)

    with self.assertRaisesRegex(RuntimeError, "exceeds host buffer"):
      manager.read_block_bytes(layer_idx=0, block_id=2)
    with self.assertRaisesRegex(RuntimeError, "exceeds host buffer"):
      manager.write_block_bytes(layer_idx=0, block_id=2, payload=payload_0)

    no_host_manager = (
        kv_cache_manager.KVCacheManager.create_host_only_for_testing(
            num_layers=1,
            num_shards=1,
            slice_byte_size=128,
            node_id=7,
            host_blocks=0,
            parallelism=1,
        )
    )
    with self.assertRaisesRegex(RuntimeError, "has no host buffer"):
      no_host_manager.read_block_bytes(layer_idx=0, block_id=0)
    with self.assertRaisesRegex(RuntimeError, "has no host buffer"):
      no_host_manager.write_block_bytes(
          layer_idx=0, block_id=0, payload=payload_0
      )


class _FakeDetailsImpl:

  def complete_read(self):
    return (
        ["sent"],
        ["received"],
        ["failed"],
        {"sent": {"completed_ns": 10}, "received": {"completed_ns": 20}},
    )


class _FakeFailureImpl:

  def complete_read(self):
    return (
        [],
        [],
        ["failed"],
        {
            "failed": {
                "completed_ns": 30,
                "elapsed_ns": 20,
                "peer": "10.0.0.2:31000",
                "code": "DEADLINE_EXCEEDED",
                "reason": "Send session timed out",
                "phase": "d2h",
            }
        },
    )


class PollStatsWithDetailsTest(unittest.TestCase):

  def test_attaches_details_to_each_req_id(self):
    manager = object.__new__(kv_cache_manager.KVCacheManager)
    manager._impl = _FakeDetailsImpl()  # pylint: disable=protected-access

    stats = manager.poll_stats_with_details()

    settled = kv_cache_manager.SettledTransfer
    self.assertEqual(stats.sent, [settled("sent", completed_ns=10)])
    self.assertEqual(stats.received, [settled("received", completed_ns=20)])
    self.assertEqual(stats.failed, [settled("failed")])
    self.assertIsNone(stats.failed[0].completed_ns)

  def test_poll_stats_keeps_its_shape(self):
    manager = object.__new__(kv_cache_manager.KVCacheManager)
    manager._impl = _FakeDetailsImpl()  # pylint: disable=protected-access

    self.assertEqual(manager.poll_stats(), (["sent"], ["received"], ["failed"]))

  def test_failed_transfer_says_why(self):
    manager = object.__new__(kv_cache_manager.KVCacheManager)
    manager._impl = _FakeFailureImpl()  # pylint: disable=protected-access

    [failed] = manager.poll_stats_with_details().failed

    self.assertEqual(failed.req_id, "failed")
    self.assertEqual(failed.completed_ns, 30)
    self.assertEqual(failed.elapsed_ns, 20)
    self.assertEqual(failed.peer, "10.0.0.2:31000")
    self.assertEqual(failed.code, "DEADLINE_EXCEEDED")
    self.assertEqual(failed.reason, "Send session timed out")
    self.assertEqual(failed.phase, "d2h")


class _FakeBlockLocation(enum.Enum):
  """Stands in for the extension's ``BlockLocation`` enum."""

  DEVICE = 0
  HOST = 1


class _FakeTorchModule:
  BlockLocation = _FakeBlockLocation


class _FakeReadImpl:

  def __init__(self):
    self.calls = []

  def notify_for_read(self, *args, source):
    self.calls.append((*args, source))
    return 1

  def start_read(self, *args, destination):
    self.calls.append((*args, destination))


class HostMemoryReadTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    # The host-only test cannot load the torch extension; the wrapper only
    # needs its BlockLocation enum here.
    self.enterContext(
        mock.patch.object(kv_cache_manager, "_TORCH_IMPL", _FakeTorchModule())
    )

  def test_read_source_and_destination(self):
    manager = object.__new__(kv_cache_manager.KVCacheManager)
    manager._impl = impl = _FakeReadImpl()  # pylint: disable=protected-access
    with self.assertRaisesRegex(ValueError, "source must be 'device' or"):
      manager.register_read("r", 7, [1], source="hbm")
    with self.assertRaisesRegex(ValueError, "destination must be 'device' or"):
      manager.start_read("r", 7, "h", [1], [1], destination="x")
    self.assertEqual(impl.calls, [])

    self.assertTrue(manager.register_read("r", 7, [1, 2], source="host"))
    self.assertTrue(manager.register_read("r", 8, [3]))
    manager.start_read("r", 7, "h", [1, 2], [5, 6], destination="host")
    manager.start_read("r", 8, "h", [3], [9])
    host, device = _FakeBlockLocation.HOST, _FakeBlockLocation.DEVICE
    self.assertEqual(impl.calls[0], ("r", 7, [1, 2], host))
    self.assertEqual(impl.calls[1], ("r", 8, [3], device))
    self.assertEqual(impl.calls[2], ("r", 7, "h", [1, 2], [5, 6], 1, host))
    self.assertEqual(impl.calls[3], ("r", 8, "h", [3], [9], 1, device))


if __name__ == "__main__":
  unittest.main()

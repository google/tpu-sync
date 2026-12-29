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

"""Tests for RaidenController metadata protos at many destination units."""

from unittest import mock

from absl.testing import absltest

from tpu_sync.api.common import RaidenId
from tpu_sync.rpc import raiden_controller

# 96 TP16 sampler engines: one work unit per engine rank.
_NUM_ENGINES = 96
_TP = 16


class _NoopWorkerRpcClient(raiden_controller.WorkerRpcClient):

  async def start_transfer(self, target_id, transfer_plan, address=None):
    pass


class RaidenControllerMetadataTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.controller = raiden_controller.RaidenController(
        port=0, worker_rpc_client=_NoopWorkerRpcClient()
    )
    self.units = []
    for i in range(_NUM_ENGINES * _TP):
      engine, rank = divmod(i, _TP)
      unit = RaidenId(
          job_name=f"sampler-{engine}",
          job_replica_id=str(rank),
          data_name="weights",
          data_replica_idx=0,
      )
      host = f"10.{engine // 128}.{engine % 128}.{rank // 4}"
      # Every 7th unit has no control-plane endpoint.
      self.controller.register_work_unit(
          unit,
          shards=[f"{host}:{9000 + rank % 4}"],
          control_plane_rpc_address=None if i % 7 == 0 else f"{host}:7000",
      )
      self.units.append(unit)

  def _assert_addresses(self, metadata):
    expected = self.controller.get_entity_rpc_addresses()
    self.assertLen(metadata, len(self.units))
    for unit, meta in zip(self.units, metadata):
      self.assertEqual(meta.control_plane_rpc_address, expected.get(unit, ""))
    self.assertTrue(any(m.control_plane_rpc_address for m in metadata))
    self.assertTrue(any(not m.control_plane_rpc_address for m in metadata))

  def test_local_metadata_builds_endpoint_map_once(self):
    with mock.patch.object(
        self.controller,
        "get_entity_rpc_addresses",
        wraps=self.controller.get_entity_rpc_addresses,
    ) as spy:
      metadata = self.controller._get_local_metadata(self.units)  # pylint: disable=protected-access
    self.assertEqual(spy.call_count, 1)
    self._assert_addresses(metadata)

  def test_all_metadata_builds_endpoint_map_once(self):
    with mock.patch.object(
        self.controller,
        "get_entity_rpc_addresses",
        wraps=self.controller.get_entity_rpc_addresses,
    ) as spy:
      metadata = self.controller.get_all_metadata()
    self.assertEqual(spy.call_count, 1)
    self._assert_addresses(metadata)

  def test_each_call_sees_current_endpoints(self):
    unit = self.units[1]
    self.controller.register_work_unit(
        unit,
        shards=list(self.controller.get_all_metadata()[1].shards),
        control_plane_rpc_address="10.9.9.9:7000",
    )
    (meta,) = self.controller._get_local_metadata([unit])  # pylint: disable=protected-access
    self.assertEqual(meta.control_plane_rpc_address, "10.9.9.9:7000")
    self.assertEqual(
        self.controller.get_all_metadata()[1].control_plane_rpc_address,
        "10.9.9.9:7000",
    )


if __name__ == "__main__":
  absltest.main()

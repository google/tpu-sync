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

"""Runtime tests for C++ CompleteReadResult nanobind serialization."""

import unittest

from tpu_sync.api.torch import kv_cache_manager
from tpu_sync.frameworks.torch import _transfer_details_nanobind_test_ext as test_ext


class _NanobindBridgeImpl:

  def complete_read(self):
    return test_ext.make_sample_complete_read()


class TransferDetailsNanobindTest(unittest.TestCase):

  def test_round_trip_to_settled_transfer(self):
    manager = object.__new__(kv_cache_manager.KVCacheManager)
    manager._impl = _NanobindBridgeImpl()  # pylint: disable=protected-access

    stats = manager.poll_stats_with_details()
    by_id = {t.req_id: t for t in stats.sent + stats.received + stats.failed}

    self.assertEqual(
        by_id["sent"].phases,
        {"staging": (0, 50), "d2h": (50, 300), "push": (100, 500)},
    )
    self.assertIsNone(by_id["empty_phases"].phases)
    self.assertEqual(
        by_id["received"].phases,
        {"receive": (0, 200), "h2d": (50, 300)},
    )
    self.assertEqual(by_id["failed"].code, "INTERNAL")
    self.assertEqual(by_id["failed"].reason, "copy failed\\xff")
    self.assertIsNone(by_id["failed"].phases)


if __name__ == "__main__":
  unittest.main()

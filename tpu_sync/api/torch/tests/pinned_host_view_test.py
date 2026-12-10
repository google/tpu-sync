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

"""Real-TPU test: PinnedHostView on 1D and 2D torch.ops.ao.offload tensors."""

import ctypes

from absl.testing import absltest
import torch

try:
  import torch_tpu  # noqa: F401  # pylint: disable=g-import-not-at-top,unused-import
  from torch._functorch._activation_offloading import offload_ops  # noqa: F401  # pylint: disable=g-import-not-at-top,unused-import
  from torch_tpu._internal import sync as tpu_sync  # pylint: disable=g-import-not-at-top
except ImportError:
  torch_tpu = None
  tpu_sync = None

from tpu_sync.api.torch import raw_transfer  # pylint: disable=g-import-not-at-top


def _tpu_available():
  try:
    return (
        torch_tpu is not None
        and torch.accelerator.is_available()
        and torch.accelerator.current_accelerator().type == "tpu"
    )
  except Exception:  # noqa: BLE001  # pylint: disable=broad-exception-caught
    return False


class PinnedHostViewTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    if not _tpu_available():
      self.skipTest("needs a TPU")

  def _make_offload(self, shape):
    dev = torch.zeros(shape, dtype=torch.int32, device="tpu")
    tpu_sync.synchronize([dev], wait=True)
    off = torch.ops.ao.offload(dev)
    tpu_sync.synchronize([off], wait=True)
    return off, dev.device

  def test_1d_ao_offload_roundtrip(self):
    count = 1024
    off, dev = self._make_offload((count,))
    with raw_transfer.PinnedHostView(off) as view:
      self.assertNotEqual(view.data_ptr, 0)
      self.assertEqual(view.size_bytes, count * 4)
      self.assertEqual(view.minor_to_major, [0])
      self.assertEqual(view.tiles, [[1024]])
      self.assertIn("T(1024)", view.layout)
      buf = (ctypes.c_int32 * count).from_address(view.data_ptr)
      for i in range(count):
        buf[i] = 1000 + i

    self.assertTrue(view.is_closed)
    self.assertEqual(view.data_ptr, 0)
    self.assertEqual(view.layout, "")
    reloaded = torch.ops.ao.reload(off, dev)
    tpu_sync.synchronize([reloaded], wait=True)
    self.assertTrue(
        torch.equal(reloaded.cpu(), torch.arange(1000, 1000 + count, dtype=torch.int32))
    )

  def test_2d_ao_offload_tiled_roundtrip(self):
    rows, cols = 16, 64
    off, dev = self._make_offload((rows, cols))
    with raw_transfer.PinnedHostView(off) as view:
      self.assertNotEqual(view.data_ptr, 0)
      self.assertEqual(view.size_bytes, rows * 128 * 4)
      self.assertEqual(view.minor_to_major, [1, 0])
      self.assertEqual(view.tiles, [[8, 128]])
      self.assertIn("T(8,128)", view.layout)
      buf = (ctypes.c_int32 * (rows * 128)).from_address(view.data_ptr)
      expected = torch.empty((rows, cols), dtype=torch.int32)
      for r in range(rows):
        for c in range(cols):
          val = 0x2000 + r * cols + c
          buf[r * 128 + c] = val
          expected[r, c] = val

    reloaded = torch.ops.ao.reload(off, dev)
    tpu_sync.synchronize([reloaded], wait=True)
    self.assertTrue(torch.equal(reloaded.cpu(), expected))

  def test_rejects_hbm_and_cpu(self):
    hbm = torch.zeros((16, 64), dtype=torch.int32, device="tpu")
    tpu_sync.synchronize([hbm], wait=True)
    with self.assertRaises(ValueError):
      raw_transfer.PinnedHostView(hbm)
    with self.assertRaises(ValueError):
      raw_transfer.PinnedHostView(torch.zeros((16, 64), dtype=torch.int32))


if __name__ == "__main__":
  absltest.main()

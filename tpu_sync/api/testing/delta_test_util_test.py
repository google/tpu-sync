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

import struct

from absl.testing import absltest

from tpu_sync.api.testing import delta_test_util


class DeltaTestUtilTest(absltest.TestCase):

  def test_crc32c_known_vector(self):
    # RFC 3720 B.4 check value for "123456789".
    self.assertEqual(delta_test_util.crc32c(b"123456789"), 0xE3069283)

  def test_encode_i8_segment_layout(self):
    seg = delta_test_util.encode_i8_segment(
        base_gen=(1 << 40) + 5,
        new_gen=7,
        shard_elements=8,
        capacity=4,
        entries=[(3, 0xAB), (0, 0x01)],
    )
    self.assertLen(seg, 4 * delta_test_util.segment_words(4))
    words = struct.unpack(f"<{len(seg) // 4}I", seg)
    self.assertEqual(words[0], delta_test_util.RDLT_MAGIC)
    self.assertEqual(words[1], delta_test_util.RDLT_VERSION)
    self.assertEqual(words[2], 1)
    self.assertEqual((words[5] << 32) | words[4], (1 << 40) + 5)
    self.assertEqual((words[7] << 32) | words[6], 7)
    self.assertEqual(words[8], 8)
    self.assertEqual(words[10], 4)
    self.assertEqual(words[11], 2)
    self.assertEqual(words[14], 1)
    self.assertEqual(words[16], 2)
    self.assertEqual(words[17], (3 << 8) | 0xAB)
    self.assertEqual(words[18], (0 << 8) | 0x01)
    self.assertEqual(words[19], 0)
    # The CRC covers the header before it plus the directory and entries.
    covered = seg[: 15 * 4] + seg[16 * 4 : (16 + 1 + 2) * 4]
    self.assertEqual(words[15], delta_test_util.crc32c(covered))


if __name__ == "__main__":
  absltest.main()

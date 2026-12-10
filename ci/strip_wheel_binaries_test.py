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

"""Unit tests for ci/strip_wheel_binaries.py."""

import os
import pathlib
import shutil
import stat
import struct
import subprocess
import tempfile
import unittest

from ci import strip_wheel_binaries


def _fixture_elf_path() -> pathlib.Path:
  env_path = os.environ.get("TEST_ELF_BINARY")
  if env_path:
    candidate = pathlib.Path(env_path)
    if candidate.is_file():
      return candidate
  sibling = (
      pathlib.Path(__file__).resolve().parent
      / "strip_wheel_binaries_test_fixture"
  )
  if sibling.is_file():
    return sibling
  raise FileNotFoundError(
      "Could not locate strip_wheel_binaries_test_fixture via "
      f"TEST_ELF_BINARY={env_path!r} or {sibling}"
  )


def _strip_tool() -> str:
  env_tool = os.environ.get("TEST_STRIP_TOOL")
  if env_tool:
    return str(pathlib.Path(env_tool).resolve())
  for candidate in ("llvm-strip", "strip"):
    resolved = shutil.which(candidate)
    if resolved is not None:
      return resolved
  raise FileNotFoundError("Could not locate llvm-strip or strip for testing.")


def _write_synthetic_elf(
    path: pathlib.Path,
    *,
    is_64bit: bool,
    sections: list[tuple[str, int]],
) -> None:
  """Writes a minimal valid ELF32/ELF64 with the given (name, sh_type) list."""
  shstrtab = bytearray(b"\x00")
  offsets: list[int] = [0]
  for name, _ in sections:
    offsets.append(len(shstrtab))
    shstrtab.extend(name.encode("utf-8") + b"\x00")
  shstrtab_name_offset = len(shstrtab)
  shstrtab.extend(b".shstrtab\x00")

  if is_64bit:
    ehdr_size = 64
    shdr_size = 64
    ehdr_fmt = "<16sHHIQQQIHHHHHH"
    shdr_fmt = "<IIQQQQIIQQ"
    ei_class = 2
  else:
    ehdr_size = 52
    shdr_size = 40
    ehdr_fmt = "<16sHHIIIIIHHHHHH"
    shdr_fmt = "<IIIIIIIIII"
    ei_class = 1

  shstrtab_offset = ehdr_size
  shoff = shstrtab_offset + len(shstrtab)
  # Null section + requested sections + .shstrtab.
  shnum = 1 + len(sections) + 1
  shstrndx = shnum - 1

  e_ident = bytes([0x7F, ord("E"), ord("L"), ord("F"), ei_class, 1, 1]) + (
      b"\x00" * 9
  )
  ehdr = struct.pack(
      ehdr_fmt,
      e_ident,
      2,  # ET_EXEC
      62 if is_64bit else 3,
      1,  # EV_CURRENT
      0,
      0,
      shoff,
      0,
      ehdr_size,
      0,
      0,
      shdr_size,
      shnum,
      shstrndx,
  )
  shdrs = bytearray()
  # Section 0: SHT_NULL
  shdrs.extend(struct.pack(shdr_fmt, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0))
  for idx, (_, sh_type) in enumerate(sections, start=1):
    shdrs.extend(
        struct.pack(shdr_fmt, offsets[idx], sh_type, 0, 0, 0, 0, 0, 0, 0, 0)
    )
  # Final section: .shstrtab (SHT_STRTAB = 3)
  shdrs.extend(
      struct.pack(
          shdr_fmt,
          shstrtab_name_offset,
          3,
          0,
          0,
          shstrtab_offset,
          len(shstrtab),
          0,
          0,
          0,
          0,
      )
  )
  path.write_bytes(ehdr + bytes(shstrtab) + bytes(shdrs))


class StripWheelBinariesTest(unittest.TestCase):

  def _stage_unpacked_wheel(self, root: pathlib.Path) -> list[pathlib.Path]:
    fixture = _fixture_elf_path()
    staged: list[pathlib.Path] = []
    for rel_path in strip_wheel_binaries.STANDALONE_SERVER_BINARIES:
      dst = root / rel_path
      dst.parent.mkdir(parents=True, exist_ok=True)
      shutil.copyfile(fixture, dst)
      # Match Bazel's read-only executable outputs (0555).
      dst.chmod(0o555)
      staged.append(dst)
    return staged

  def test_strip_unpacked_torch_wheel_strips_binaries_and_stays_runnable(
      self,
  ) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      pkg_dir = pathlib.Path(tmp)
      staged = self._stage_unpacked_wheel(pkg_dir)

      before_sizes: dict[pathlib.Path, int] = {}
      for binary in staged:
        unstripped = strip_wheel_binaries.find_unstripped_sections(binary)
        self.assertIn(".symtab", unstripped)
        self.assertIn(".strtab", unstripped)
        before_sizes[binary] = binary.stat().st_size

      strip_tool = _strip_tool()
      self.assertEqual(
          strip_wheel_binaries.main([str(pkg_dir), "--strip-tool", strip_tool]),
          0,
      )

      for binary in staged:
        self.assertEqual(
            strip_wheel_binaries.find_unstripped_sections(binary), ()
        )
        self.assertLess(binary.stat().st_size, before_sizes[binary])
        self.assertEqual(stat.S_IMODE(binary.stat().st_mode), 0o555)
        proc = subprocess.run([str(binary)], check=False)
        self.assertEqual(proc.returncode, 0)

      # Re-running on already-stripped binaries is idempotent.
      results = strip_wheel_binaries.strip_unpacked_torch_wheel(
          pkg_dir, strip_tool=strip_tool
      )
      self.assertEqual(
          set(results.keys()),
          set(strip_wheel_binaries.STANDALONE_SERVER_BINARIES),
      )

  def test_strip_binary_fails_loudly_when_sections_remain(self) -> None:
    true_bin = shutil.which("true")
    self.assertIsNotNone(true_bin)
    with tempfile.TemporaryDirectory() as tmp:
      binary = pathlib.Path(tmp) / "server"
      shutil.copyfile(_fixture_elf_path(), binary)
      binary.chmod(0o555)

      with self.assertRaisesRegex(
          RuntimeError,
          r"still contains unstripped sections.*\.strtab.*\.symtab",
      ):
        strip_wheel_binaries.strip_binary(binary, strip_tool=true_bin)

      self.assertEqual(stat.S_IMODE(binary.stat().st_mode), 0o555)

  def test_strip_binary_fails_loudly_on_strip_tool_error_and_restores_mode(
      self,
  ) -> None:
    false_bin = shutil.which("false")
    self.assertIsNotNone(false_bin)
    with tempfile.TemporaryDirectory() as tmp:
      binary = pathlib.Path(tmp) / "server"
      shutil.copyfile(_fixture_elf_path(), binary)
      binary.chmod(0o555)

      with self.assertRaisesRegex(RuntimeError, r"--strip-all failed"):
        strip_wheel_binaries.strip_binary(binary, strip_tool=false_bin)

      self.assertEqual(stat.S_IMODE(binary.stat().st_mode), 0o555)

  def test_strip_unpacked_torch_wheel_rejects_missing_binary(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      pkg_dir = pathlib.Path(tmp)
      first_rel = strip_wheel_binaries.STANDALONE_SERVER_BINARIES[0]
      first_dst = pkg_dir / first_rel
      first_dst.parent.mkdir(parents=True, exist_ok=True)
      shutil.copyfile(_fixture_elf_path(), first_dst)
      first_dst.chmod(0o755)

      second_rel = strip_wheel_binaries.STANDALONE_SERVER_BINARIES[1]
      with self.assertRaisesRegex(FileNotFoundError, second_rel):
        strip_wheel_binaries.strip_unpacked_torch_wheel(
            pkg_dir, strip_tool=_strip_tool()
        )

  def test_strip_binary_rejects_non_elf_file(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      non_elf = pathlib.Path(tmp) / "not_elf"
      non_elf.write_bytes(b"#!/bin/sh\nexit 0\n")
      with self.assertRaisesRegex(ValueError, "Not an ELF binary"):
        strip_wheel_binaries.strip_binary(non_elf)

  def test_find_unstripped_sections_detects_debug_and_elf32_symtab(
      self,
  ) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      elf64 = pathlib.Path(tmp) / "debug64"
      _write_synthetic_elf(
          elf64,
          is_64bit=True,
          sections=[(".text", 1), (".debug_info", 1), (".zdebug_line", 1)],
      )
      self.assertEqual(
          strip_wheel_binaries.find_unstripped_sections(elf64),
          (".debug_info", ".zdebug_line"),
      )

      elf32 = pathlib.Path(tmp) / "symtab32"
      _write_synthetic_elf(
          elf32,
          is_64bit=False,
          sections=[(".text", 1), (".renamed_symtab", 2)],
      )
      self.assertEqual(
          strip_wheel_binaries.find_unstripped_sections(elf32),
          ("SHT_SYMTAB",),
      )

  def test_main_rejects_invalid_argc(self) -> None:
    with self.assertRaises(SystemExit):
      strip_wheel_binaries.main([])
    with self.assertRaises(SystemExit):
      strip_wheel_binaries.main(["a", "b"])


if __name__ == "__main__":
  unittest.main()

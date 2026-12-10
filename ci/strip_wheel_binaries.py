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

"""Strips symbol tables from standalone server binaries in an unpacked wheel."""

from collections.abc import Mapping, Sequence
import pathlib
import shutil
import stat
import struct
import subprocess
import sys

STANDALONE_SERVER_BINARIES: tuple[str, ...] = (
    "tpu_sync/kv_cache_offload/global_registry/global_registry_server",
    "tpu_sync/store_node/kv_cache_host_store_node_main",
)

_ELF_MAGIC = b"\x7fELF"
_ELFCLASS32 = 1
_ELFCLASS64 = 2
_ELFDATA2LSB = 1
_ELFDATA2MSB = 2
_SHT_SYMTAB = 2
_SHN_XINDEX = 0xFFFF
_FORBIDDEN_SECTION_NAMES = frozenset({".symtab", ".strtab"})
_FORBIDDEN_SECTION_PREFIXES = (".debug_", ".zdebug_")


def inspect_elf_sections(
    binary_path: pathlib.Path,
) -> tuple[frozenset[str], frozenset[int]]:
  """Reads ELF section names and section types from |binary_path|.

  Args:
    binary_path: Path to an ELF binary.

  Returns:
    A tuple of (section_names, section_types) present in the section header
    table. Returns empty sets if the ELF binary has no section header table.

  Raises:
    ValueError: If |binary_path| is not a valid ELF32/ELF64 file or has
      malformed section headers.
  """
  raw = binary_path.read_bytes()
  if len(raw) < 16 or raw[:4] != _ELF_MAGIC:
    raise ValueError(f"Not an ELF binary: {binary_path}")

  ei_class = raw[4]
  ei_data = raw[5]
  if ei_data == _ELFDATA2LSB:
    endian = "<"
  elif ei_data == _ELFDATA2MSB:
    endian = ">"
  else:
    raise ValueError(f"Unsupported ELF endianness {ei_data}: {binary_path}")

  if ei_class == _ELFCLASS64:
    ehdr_fmt = endian + "HHIQQQIHHHHHH"
    shdr_fmt = endian + "IIQQQQIIQQ"
  elif ei_class == _ELFCLASS32:
    ehdr_fmt = endian + "HHIIIIIHHHHHH"
    shdr_fmt = endian + "IIIIIIIIII"
  else:
    raise ValueError(f"Unsupported ELF class {ei_class}: {binary_path}")

  ehdr_end = 16 + struct.calcsize(ehdr_fmt)
  if len(raw) < ehdr_end:
    raise ValueError(f"Truncated ELF header: {binary_path}")

  ehdr = struct.unpack_from(ehdr_fmt, raw, 16)
  e_shoff = ehdr[5]
  e_shentsize = ehdr[10]
  e_shnum = ehdr[11]
  e_shstrndx = ehdr[12]

  if e_shoff == 0:
    return frozenset(), frozenset()

  shdr_min_size = struct.calcsize(shdr_fmt)
  if e_shentsize < shdr_min_size:
    raise ValueError(
        f"Invalid ELF section header entry size {e_shentsize}: {binary_path}"
    )

  if e_shoff + e_shentsize > len(raw):
    raise ValueError(f"Truncated ELF section header 0: {binary_path}")

  sh0 = struct.unpack_from(shdr_fmt, raw, e_shoff)
  shnum = sh0[5] if e_shnum == 0 else e_shnum
  shstrndx = sh0[6] if e_shstrndx == _SHN_XINDEX else e_shstrndx

  if shnum == 0:
    return frozenset(), frozenset()

  table_end = e_shoff + shnum * e_shentsize
  if table_end > len(raw):
    raise ValueError(f"Truncated ELF section header table: {binary_path}")
  if shstrndx >= shnum:
    raise ValueError(
        f"ELF shstrndx {shstrndx} out of range (shnum={shnum}): {binary_path}"
    )

  shstr_hdr = struct.unpack_from(
      shdr_fmt, raw, e_shoff + shstrndx * e_shentsize
  )
  shstr_offset = shstr_hdr[4]
  shstr_size = shstr_hdr[5]
  if shstr_offset + shstr_size > len(raw):
    raise ValueError(f"Truncated ELF section string table: {binary_path}")
  shstrtab = raw[shstr_offset : shstr_offset + shstr_size]

  names: set[str] = set()
  types: set[int] = set()
  for idx in range(shnum):
    shdr = struct.unpack_from(shdr_fmt, raw, e_shoff + idx * e_shentsize)
    sh_name = shdr[0]
    sh_type = shdr[1]
    types.add(sh_type)
    if sh_name >= len(shstrtab):
      raise ValueError(
          f"ELF section name offset {sh_name} out of range: {binary_path}"
      )
    end = shstrtab.find(b"\x00", sh_name)
    if end == -1:
      raise ValueError(
          f"Unterminated ELF section name at {sh_name}: {binary_path}"
      )
    names.add(shstrtab[sh_name:end].decode("utf-8", errors="replace"))

  return frozenset(names), frozenset(types)


def find_unstripped_sections(binary_path: pathlib.Path) -> tuple[str, ...]:
  """Returns sorted symbol/debug section names still present in |binary_path|."""
  section_names, section_types = inspect_elf_sections(binary_path)
  offending = {
      name
      for name in section_names
      if name in _FORBIDDEN_SECTION_NAMES
      or name.startswith(_FORBIDDEN_SECTION_PREFIXES)
  }
  if _SHT_SYMTAB in section_types and ".symtab" not in offending:
    offending.add("SHT_SYMTAB")
  return tuple(sorted(offending))


def strip_binary(
    binary_path: pathlib.Path,
    *,
    strip_tool: str = "llvm-strip",
) -> tuple[int, int]:
  """Strips symbol tables from |binary_path| and verifies none remain.

  Args:
    binary_path: Path to the ELF executable to strip in place.
    strip_tool: Name or path of the `llvm-strip` / `strip` executable.

  Returns:
    A tuple of (bytes_before, bytes_after).

  Raises:
    FileNotFoundError: If |binary_path| or |strip_tool| does not exist.
    ValueError: If |binary_path| is not a valid ELF binary.
    RuntimeError: If stripping fails or symbol/debug sections remain.
  """
  if not binary_path.is_file():
    raise FileNotFoundError(f"Expected bundled binary not found: {binary_path}")

  # Validate ELF headers upfront before modifying the file.
  inspect_elf_sections(binary_path)

  strip_cmd = shutil.which(strip_tool)
  if strip_cmd is None:
    raise FileNotFoundError(
        f"strip tool {strip_tool!r} not found on PATH; install llvm-18 or pass"
        " --strip-tool."
    )

  stat_result = binary_path.stat()
  before_size = stat_result.st_size
  orig_mode = stat.S_IMODE(stat_result.st_mode)
  needs_chmod = not (orig_mode & stat.S_IWUSR)

  if needs_chmod:
    binary_path.chmod(orig_mode | stat.S_IWUSR)
  try:
    result = subprocess.run(
        [strip_cmd, "--strip-all", str(binary_path)],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
      raise RuntimeError(
          f"{strip_cmd} --strip-all failed on {binary_path} "
          f"(exit {result.returncode}): {result.stderr.strip()}"
      )
  finally:
    if needs_chmod:
      binary_path.chmod(orig_mode)

  remaining = find_unstripped_sections(binary_path)
  if remaining:
    raise RuntimeError(
        f"Binary {binary_path} still contains unstripped sections after strip: "
        f"{', '.join(remaining)}"
    )

  after_size = binary_path.stat().st_size
  return before_size, after_size


def strip_unpacked_torch_wheel(
    pkg_dir: pathlib.Path,
    *,
    binaries: Sequence[str] = STANDALONE_SERVER_BINARIES,
    strip_tool: str = "llvm-strip",
) -> Mapping[str, tuple[int, int]]:
  """Strips all bundled standalone server binaries in an unpacked torch wheel.

  Args:
    pkg_dir: Root directory of the unpacked wheel (parent of `tpu_sync/`).
    binaries: Relative paths of standalone executables to strip.
    strip_tool: Name or path of the `llvm-strip` / `strip` executable.

  Returns:
    Mapping from relative binary path to (bytes_before, bytes_after).

  Raises:
    FileNotFoundError: If |pkg_dir|, a bundled binary, or |strip_tool| is
      missing.
  """
  if not pkg_dir.is_dir():
    raise FileNotFoundError(
        f"Unpacked wheel directory does not exist: {pkg_dir}"
    )

  missing = [
      rel_path for rel_path in binaries if not (pkg_dir / rel_path).is_file()
  ]
  if missing:
    raise FileNotFoundError(
        f"Expected bundled binaries not found in {pkg_dir}: "
        f"{', '.join(missing)}"
    )

  results: dict[str, tuple[int, int]] = {}
  for rel_path in binaries:
    results[rel_path] = strip_binary(pkg_dir / rel_path, strip_tool=strip_tool)
  return results


def main(argv: Sequence[str]) -> int:
  """CLI entry point for stripping standalone binaries in an unpacked wheel."""
  if len(argv) == 1:
    pkg_dir_arg, strip_tool = argv[0], "llvm-strip"
  elif len(argv) == 3 and argv[1] == "--strip-tool":
    pkg_dir_arg, strip_tool = argv[0], argv[2]
  else:
    raise SystemExit(
        "usage: strip_wheel_binaries.py <unpacked_wheel_dir>"
        " [--strip-tool <path>]"
    )
  results = strip_unpacked_torch_wheel(
      pathlib.Path(pkg_dir_arg), strip_tool=strip_tool
  )
  for rel_path, (before_size, after_size) in results.items():
    print(
        f"stripped {rel_path}: "
        f"{before_size / 1048576:.1f} MB -> {after_size / 1048576:.1f} MB"
    )
  return 0


if __name__ == "__main__":
  raise SystemExit(main(sys.argv[1:]))

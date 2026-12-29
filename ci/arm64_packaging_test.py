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

"""Tests for ARM64 Bazel bootstrap and wheel packaging configuration."""

import ast
from collections.abc import Callable
import os
import pathlib
import stat
import subprocess
import tempfile
from typing import Any
import unittest

_REPO_ROOT = pathlib.Path(os.path.abspath(__file__)).parent.parent


def _eval_starlark_expr(node: ast.AST, env: dict[str, Any]) -> Any:
  """Evaluates a restricted Starlark expression AST without exec/eval."""
  if isinstance(node, ast.Constant):
    return node.value
  if isinstance(node, ast.Name):
    return env[node.id]
  if isinstance(node, ast.List):
    return [_eval_starlark_expr(elt, env) for elt in node.elts]
  if isinstance(node, ast.Dict):
    out = {}
    for k, v in zip(node.keys, node.values):
      if k is None:
        raise ValueError(f"Unsupported dict unpacking: {ast.dump(node)}")
      out[_eval_starlark_expr(k, env)] = _eval_starlark_expr(v, env)
    return out
  if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
    return _eval_starlark_expr(node.left, env) + _eval_starlark_expr(
        node.right, env
    )
  if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
    return not _eval_starlark_expr(node.operand, env)
  if isinstance(node, ast.ListComp) and len(node.generators) == 1:
    gen = node.generators[0]
    if not isinstance(gen.target, ast.Name):
      raise ValueError(f"Unsupported comprehension target: {ast.dump(gen)}")
    result = []
    for item in _eval_starlark_expr(gen.iter, env):
      local_env = dict(env)
      local_env[gen.target.id] = item
      if all(_eval_starlark_expr(cond, local_env) for cond in gen.ifs):
        result.append(_eval_starlark_expr(node.elt, local_env))
    return result
  if isinstance(node, ast.Call):
    args = [_eval_starlark_expr(arg, env) for arg in node.args]
    kwargs = {}
    for kw in node.keywords:
      if kw.arg is None:
        raise ValueError(f"Unsupported **kwargs unpacking: {ast.dump(node)}")
      kwargs[kw.arg] = _eval_starlark_expr(kw.value, env)
    if isinstance(node.func, ast.Name):
      fn = env[node.func.id]
      return fn(*args, **kwargs)
    if isinstance(node.func, ast.Attribute) and node.func.attr in (
        "format",
        "startswith",
    ):
      target = _eval_starlark_expr(node.func.value, env)
      return getattr(target, node.func.attr)(*args, **kwargs)
  raise ValueError(f"Unsupported Starlark expression: {ast.dump(node)}")


def _make_starlark_fn(
    fn_def: ast.FunctionDef, closure_env: dict[str, Any]
) -> Callable[..., Any]:
  """Builds a callable for a Starlark macro definition."""
  if (
      fn_def.args.posonlyargs
      or fn_def.args.vararg is not None
      or fn_def.args.kwonlyargs
      or fn_def.args.kwarg is not None
  ):
    raise ValueError(f"Unsupported Starlark signature: {ast.dump(fn_def.args)}")
  arg_names = [arg.arg for arg in fn_def.args.args]
  arg_name_set = set(arg_names)
  defaults = [
      _eval_starlark_expr(default, closure_env)
      for default in fn_def.args.defaults
  ]
  default_offset = len(arg_names) - len(defaults)
  default_map = {
      arg_names[default_offset + idx]: value
      for idx, value in enumerate(defaults)
  }

  def _call(*args: Any, **kwargs: Any) -> Any:
    if len(args) > len(arg_names):
      raise TypeError(
          f"{fn_def.name}() takes {len(arg_names)} positional arguments "
          f"but {len(args)} were given"
      )
    bound: dict[str, Any] = {}
    for name, value in zip(arg_names, args):
      bound[name] = value
    for name, value in kwargs.items():
      if name not in arg_name_set:
        raise TypeError(
            f"{fn_def.name}() got an unexpected keyword argument {name!r}"
        )
      if name in bound:
        raise TypeError(
            f"{fn_def.name}() got multiple values for argument {name!r}"
        )
      bound[name] = value
    for name, value in default_map.items():
      bound.setdefault(name, value)
    missing = [name for name in arg_names if name not in bound]
    if missing:
      raise TypeError(f"{fn_def.name}() missing required arguments: {missing}")
    local_env = dict(closure_env)
    local_env.update(bound)
    last_value: Any = None
    for stmt in fn_def.body:
      if isinstance(stmt, ast.Expr):
        last_value = _eval_starlark_expr(stmt.value, local_env)
      else:
        raise ValueError(
            f"Unsupported statement in Starlark macro: {ast.dump(stmt)}"
        )
    return last_value

  return _call


def _run_starlark_module(path: pathlib.Path, env: dict[str, Any]) -> None:
  """Interprets top-level defs, assignments, and calls in a Starlark file."""
  tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
  for stmt in tree.body:
    if isinstance(stmt, ast.FunctionDef):
      env[stmt.name] = _make_starlark_fn(stmt, env)
    elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
      target = stmt.targets[0]
      if not isinstance(target, ast.Name):
        raise ValueError(f"Unsupported assignment target: {ast.dump(stmt)}")
      env[target.id] = _eval_starlark_expr(stmt.value, env)
    elif isinstance(stmt, ast.Expr):
      if (
          isinstance(stmt.value, ast.Call)
          and isinstance(stmt.value.func, ast.Name)
          and stmt.value.func.id == "load"
      ):
        continue
      _eval_starlark_expr(stmt.value, env)
    else:
      raise ValueError(f"Unsupported Starlark statement: {ast.dump(stmt)}")


def _make_select(*, cpu: str, local_torch: bool = True) -> Callable[..., Any]:
  """Returns a stub Bazel select() evaluator for a target CPU."""

  def _select(arms: dict[str, Any], no_match_error: str | None = None) -> Any:
    cpu_arm = f"@platforms//cpu:{cpu}"
    if cpu_arm in arms:
      return arms[cpu_arm]
    if ":use_local_torch" in arms and local_torch:
      return arms[":use_local_torch"]
    if "//conditions:default" in arms:
      return arms["//conditions:default"]
    raise ValueError(no_match_error or f"No matching select arm for {cpu!r}")

  return _select


def _load_wheel_macro(
    *, cpu: str, local_torch: bool = True
) -> tuple[Callable[..., Any], dict[str, dict[str, Any]]]:
  """Loads raiden_framework_wheel from ci/wheel/wheel.bzl."""
  wheels: dict[str, dict[str, Any]] = {}
  wheel_bzl_env: dict[str, Any] = {
      "SUPPORTED_PYTHON_VERSIONS": ["3.12"],
      "WHEEL_ABI_TAG": "cp312",
      "WHEEL_PYTHON_TAG": "cp312",
      "select": _make_select(cpu=cpu, local_torch=local_torch),
      "py_wheel": lambda **kwargs: wheels.__setitem__(kwargs["name"], kwargs),
  }
  _run_starlark_module(_REPO_ROOT / "ci/wheel/wheel.bzl", wheel_bzl_env)
  return wheel_bzl_env["raiden_framework_wheel"], wheels


def _eval_wheel_config(
    *, cpu: str, local_torch: bool = True
) -> dict[str, dict[str, Any]]:
  """Evaluates wheel.bzl and ci/wheel/BUILD.bazel for a target CPU."""
  raiden_framework_wheel, wheels = _load_wheel_macro(
      cpu=cpu, local_torch=local_torch
  )
  build_env: dict[str, Any] = {
      "WHEEL_VERSION": "0.1.2.dev0",
      "package": lambda **_kw: None,
      "config_setting": lambda **_kw: None,
      "py_library": lambda **_kw: None,
      "py_package": lambda **_kw: None,
      "jax_stack_requires": lambda: ["jax==0.11.2", "libtpu>=0.0.47"],
      "raiden_framework_wheel": raiden_framework_wheel,
      "select": _make_select(cpu=cpu, local_torch=local_torch),
  }
  _run_starlark_module(_REPO_ROOT / "ci/wheel/BUILD.bazel", build_env)
  return wheels


class Arm64PackagingTest(unittest.TestCase):

  def _make_uname_env(self, *, sysname: str, machine: str) -> dict[str, str]:
    """Returns an env dict whose PATH starts with a stub `uname` binary."""
    tmpdir = tempfile.TemporaryDirectory()
    self.addCleanup(tmpdir.cleanup)
    uname_path = pathlib.Path(tmpdir.name) / "uname"
    uname_path.write_text(
        "#!/bin/bash\n"
        'case "${1:-}" in\n'
        f'  -s) echo "{sysname}" ;;\n'
        f'  -m) echo "{machine}" ;;\n'
        '  *) echo "unexpected uname arg: $*" >&2; exit 2 ;;\n'
        "esac\n",
        encoding="utf-8",
    )
    uname_path.chmod(uname_path.stat().st_mode | stat.S_IXUSR)
    env = dict(os.environ)
    env["PATH"] = f"{tmpdir.name}:{env.get('PATH', '')}"
    return env

  def test_bazel_release_arch_explicit_args(self) -> None:
    utils = _REPO_ROOT / "tools/stage_artifacts_utils.sh"
    for host_arch, expected in (
        ("x86_64", "linux-x86_64"),
        ("aarch64", "linux-arm64"),
        ("arm64", "linux-arm64"),
    ):
      with self.subTest(host_arch=host_arch):
        proc = subprocess.run(
            [
                "bash",
                "-euo",
                "pipefail",
                "-c",
                f'source "{utils}" && raiden_bazel_release_arch "{host_arch}"',
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(proc.stdout.strip(), expected)

  def test_bazel_release_arch_rejects_invalid_and_empty_args(self) -> None:
    utils = _REPO_ROOT / "tools/stage_artifacts_utils.sh"
    for bad_arch, expected_fragment in (
        ("riscv64", "riscv64"),
        ("", "Unsupported host architecture ''"),
    ):
      with self.subTest(bad_arch=bad_arch):
        proc = subprocess.run(
            [
                "bash",
                "-euo",
                "pipefail",
                "-c",
                f'source "{utils}" && raiden_bazel_release_arch "{bad_arch}"',
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn(expected_fragment, proc.stderr)

  def test_bazel_release_arch_zero_args_uses_uname_under_strict_mode(
      self,
  ) -> None:
    utils = _REPO_ROOT / "tools/stage_artifacts_utils.sh"
    for sysname, machine, expected in (
        ("Linux", "x86_64", "linux-x86_64"),
        ("Linux", "aarch64", "linux-arm64"),
    ):
      with self.subTest(sysname=sysname, machine=machine):
        proc = subprocess.run(
            [
                "bash",
                "-euo",
                "pipefail",
                "-c",
                f'source "{utils}" && raiden_bazel_release_arch',
            ],
            env=self._make_uname_env(sysname=sysname, machine=machine),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(proc.stdout.strip(), expected)

    for sysname, machine, err_fragment in (
        ("Linux", "riscv64", "riscv64"),
        ("Darwin", "arm64", "Darwin"),
    ):
      with self.subTest(sysname=sysname, machine=machine):
        proc = subprocess.run(
            [
                "bash",
                "-euo",
                "pipefail",
                "-c",
                f'source "{utils}" && raiden_bazel_release_arch',
            ],
            env=self._make_uname_env(sysname=sysname, machine=machine),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn(err_fragment, proc.stderr)

  def test_bazel_bootstrap_path_and_cached_ensure(self) -> None:
    utils = _REPO_ROOT / "tools/stage_artifacts_utils.sh"
    for machine, expected_suffix in (
        ("x86_64", "linux-x86_64"),
        ("aarch64", "linux-arm64"),
    ):
      with self.subTest(machine=machine):
        env = self._make_uname_env(sysname="Linux", machine=machine)
        proc = subprocess.run(
            [
                "bash",
                "-euo",
                "pipefail",
                "-c",
                f'source "{utils}" && raiden_bazel_bootstrap_path "8.6.0"',
            ],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(
            proc.stdout.strip(), f"/tmp/bazel-bootstrap-8.6.0-{expected_suffix}"
        )

    sentinel_version = f"test-{os.getpid()}"
    cached_bin = pathlib.Path(
        f"/tmp/bazel-bootstrap-{sentinel_version}-linux-arm64"
    )
    cached_bin.write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
    cached_bin.chmod(0o755)
    self.addCleanup(lambda: cached_bin.unlink(missing_ok=True))

    proc = subprocess.run(
        [
            "bash",
            "-euo",
            "pipefail",
            "-c",
            f'source "{utils}" && raiden_ensure_bazel "{sentinel_version}"',
        ],
        env=self._make_uname_env(sysname="Linux", machine="aarch64"),
        capture_output=True,
        text=True,
        check=True,
    )
    self.assertEqual(proc.stdout.strip(), str(cached_bin))

  def test_ensure_bazel_rejects_empty_version(self) -> None:
    utils = _REPO_ROOT / "tools/stage_artifacts_utils.sh"
    for fn in ("raiden_bazel_bootstrap_path", "raiden_ensure_bazel"):
      with self.subTest(fn=fn):
        proc = subprocess.run(
            [
                "bash",
                "-euo",
                "pipefail",
                "-c",
                f'source "{utils}" && {fn} ""',
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("non-empty Bazel version", proc.stderr)

  def test_ensure_bazel_download_url_permissions_and_cleanup(self) -> None:
    utils = _REPO_ROOT / "tools/stage_artifacts_utils.sh"
    for machine, expected_suffix in (
        ("aarch64", "linux-arm64"),
        ("x86_64", "linux-x86_64"),
    ):
      with self.subTest(machine=machine):
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        tmp = pathlib.Path(tmpdir.name)
        url_record = tmp / "curl_url.txt"
        uname_stub = tmp / "uname"
        uname_stub.write_text(
            "#!/bin/bash\n"
            'case "${1:-}" in\n'
            '  -s) echo "Linux" ;;\n'
            f'  -m) echo "{machine}" ;;\n'
            "  *) exit 2 ;;\n"
            "esac\n",
            encoding="utf-8",
        )
        uname_stub.chmod(0o755)
        curl_stub = tmp / "curl"
        curl_stub.write_text(
            "#!/bin/bash\n"
            'out=""\n'
            'url=""\n'
            "while [[ $# -gt 0 ]]; do\n"
            '  case "$1" in\n'
            '    -o) out="$2"; shift 2 ;;\n'
            "    -*) shift ;;\n"
            '    *) url="$1"; shift ;;\n'
            "  esac\n"
            "done\n"
            f'printf "%s" "${{url}}" > "{url_record}"\n'
            'printf "#!/bin/bash\\nexit 0\\n" > "${out}"\n',
            encoding="utf-8",
        )
        curl_stub.chmod(0o755)

        version = f"dl-{os.getpid()}-{machine}"
        target = pathlib.Path(
            f"/tmp/bazel-bootstrap-{version}-{expected_suffix}"
        )
        target.unlink(missing_ok=True)
        self.addCleanup(lambda p=target: p.unlink(missing_ok=True))

        env = dict(os.environ)
        env["PATH"] = f"{tmp}:{env.get('PATH', '')}"
        proc = subprocess.run(
            [
                "bash",
                "-euo",
                "pipefail",
                "-c",
                f'source "{utils}" && raiden_ensure_bazel "{version}"',
            ],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(proc.stdout.strip(), str(target))
        self.assertEqual(
            url_record.read_text(encoding="utf-8"),
            f"https://storage.googleapis.com/bazel/{version}/release/"
            f"bazel-{version}-{expected_suffix}",
        )
        self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o755)

    # Failing download must exit non-zero and clean up its temp file.
    tmpdir = tempfile.TemporaryDirectory()
    self.addCleanup(tmpdir.cleanup)
    tmp = pathlib.Path(tmpdir.name)
    uname_stub = tmp / "uname"
    uname_stub.write_text(
        "#!/bin/bash\n"
        'case "${1:-}" in -s) echo "Linux" ;; -m) echo "aarch64" ;; esac\n',
        encoding="utf-8",
    )
    uname_stub.chmod(0o755)
    fail_curl = tmp / "curl"
    fail_curl.write_text(
        '#!/bin/bash\necho "stub curl failed" >&2\nexit 22\n',
        encoding="utf-8",
    )
    fail_curl.chmod(0o755)
    fail_ver = f"dlfail-{os.getpid()}"
    env = dict(os.environ)
    env["PATH"] = f"{tmp}:{env.get('PATH', '')}"
    proc = subprocess.run(
        [
            "bash",
            "-euo",
            "pipefail",
            "-c",
            f'source "{utils}" && raiden_ensure_bazel "{fail_ver}"',
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    self.assertEqual(proc.returncode, 1)
    self.assertIn("stub curl failed", proc.stderr)
    self.assertEqual(
        list(pathlib.Path("/tmp").glob(f"bazel-bootstrap-{fail_ver}-*")), []
    )

    # Missing downloaders (curl/wget/python3) must fail cleanly without leaks.
    nodl_tmp = tempfile.TemporaryDirectory()
    self.addCleanup(nodl_tmp.cleanup)
    nodl_dir = pathlib.Path(nodl_tmp.name)
    nodl_uname = nodl_dir / "uname"
    nodl_uname.write_text(
        "#!/bin/bash\n"
        'case "${1:-}" in -s) echo "Linux" ;; -m) echo "aarch64" ;; esac\n',
        encoding="utf-8",
    )
    nodl_uname.chmod(0o755)
    for core_tool in ("mktemp", "rm", "chmod", "mv"):
      tool_src = pathlib.Path("/usr/bin") / core_tool
      if not tool_src.exists():
        tool_src = pathlib.Path("/bin") / core_tool
      if tool_src.exists():
        (nodl_dir / core_tool).symlink_to(tool_src)
    nodl_ver = f"nodl-{os.getpid()}"
    nodl_env = {"PATH": str(nodl_dir), "HOME": os.environ.get("HOME", "/tmp")}
    nodl_proc = subprocess.run(
        [
            "/bin/bash",
            "-euo",
            "pipefail",
            "-c",
            f'source "{utils}" && raiden_ensure_bazel "{nodl_ver}"',
        ],
        env=nodl_env,
        capture_output=True,
        text=True,
        check=False,
    )
    self.assertNotEqual(nodl_proc.returncode, 0)
    self.assertIn(
        "No download tool found (curl, wget, python3)", nodl_proc.stderr
    )
    self.assertEqual(
        list(pathlib.Path("/tmp").glob(f"bazel-bootstrap-{nodl_ver}-*")), []
    )

  def test_shell_scripts_syntax_and_arch_wiring(self) -> None:
    for rel in (
        "tools/stage_artifacts_utils.sh",
        "build.sh",
        "ci/run_unit_tests.sh",
        "tools/run_cc_tests.sh",
    ):
      with self.subTest(script=rel):
        subprocess.run(["bash", "-n", str(_REPO_ROOT / rel)], check=True)

    for rel, helper in (
        ("build.sh", "raiden_ensure_bazel"),
        ("ci/run_unit_tests.sh", "raiden_ensure_bazel"),
        ("tools/run_cc_tests.sh", "raiden_bazel_bootstrap_path"),
    ):
      with self.subTest(wiring=rel):
        text = (_REPO_ROOT / rel).read_text(encoding="utf-8")
        source_idx = text.find("stage_artifacts_utils.sh")
        helper_idx = text.find(helper)
        self.assertGreater(source_idx, -1)
        self.assertGreater(helper_idx, source_idx)
        self.assertNotIn("linux-x86_64", text)

    cc_tests_text = (_REPO_ROOT / "tools/run_cc_tests.sh").read_text(
        encoding="utf-8"
    )
    self.assertNotIn("x86_64-linux-gnu", cc_tests_text)
    self.assertIn("${host_arch}-linux-gnu", cc_tests_text)

  def test_wheel_platform_and_torch_requires_x86_64(self) -> None:
    for local_torch in (True, False):
      with self.subTest(local_torch=local_torch):
        wheels = _eval_wheel_config(cpu="x86_64", local_torch=local_torch)
        torch_wheel = wheels["raiden_torch_wheel"]
        self.assertEqual(torch_wheel["platform"], "manylinux_2_31_x86_64")
        requires = torch_wheel["requires"]
        self.assertIn("libtpu>=0.0.47", requires)
        self.assertIn("tpu-info==0.7.1", requires)
        if local_torch:
          self.assertNotIn("torch", requires)
        else:
          self.assertIn("torch", requires)
        self.assertEqual(
            wheels["raiden_jax_wheel"]["platform"], "manylinux_2_31_x86_64"
        )
        self.assertEqual(
            wheels["raiden_gpu_wheel"]["platform"], "manylinux_2_31_x86_64"
        )

  def test_wheel_platform_and_torch_requires_aarch64(self) -> None:
    for local_torch in (True, False):
      with self.subTest(local_torch=local_torch):
        wheels = _eval_wheel_config(cpu="aarch64", local_torch=local_torch)
        torch_wheel = wheels["raiden_torch_wheel"]
        self.assertEqual(torch_wheel["platform"], "manylinux_2_35_aarch64")
        requires = torch_wheel["requires"]
        self.assertFalse(
            any(r.startswith("libtpu") for r in requires), requires
        )
        for dep in (
            "tpu-info==0.7.1",
            "numpy",
            "absl-py",
            "protobuf>=6.33.5",
            "requests",
        ):
          self.assertIn(dep, requires)
        if local_torch:
          self.assertNotIn("torch", requires)
        else:
          self.assertIn("torch", requires)
        self.assertEqual(
            wheels["raiden_jax_wheel"]["platform"], "manylinux_2_35_aarch64"
        )
        self.assertEqual(
            wheels["raiden_gpu_wheel"]["platform"], "manylinux_2_35_aarch64"
        )

  def test_wheel_config_rejects_unsupported_cpu(self) -> None:
    with self.assertRaisesRegex(
        ValueError, "tpu_sync_torch libtpu requirement"
    ):
      _eval_wheel_config(cpu="riscv64", local_torch=True)

    raiden_framework_wheel, _ = _load_wheel_macro(cpu="riscv64")
    with self.assertRaisesRegex(ValueError, "tpu_sync wheel"):
      raiden_framework_wheel(
          name="raiden_torch_wheel",
          distribution="tpu_sync_torch",
          package=":torch_pkg",
          requires=[],
          version="0.1.2.dev0",
      )


if __name__ == "__main__":
  unittest.main()

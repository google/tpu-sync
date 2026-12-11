# JAX 0.12.1 Notes

- `stdlib = "libc++"`: Starting with `jax-v0.12.1`, Linux `jaxlib` PyPI wheels
  are built with `rules_ml_toolchain`'s hermetic LLVM 22 and statically linked
  `libc++` (`--@rules_ml_toolchain//common:stdlib=libc++`,
  `--@rules_ml_toolchain//common:static_libcxx=True`). `build.sh` and
  `tools/run_cc_tests.sh` pass `--config=jax_libcxx` (defined in `.bazelrc`)
  so C++ ABI types crossed with `jaxlib` (`absl::string_view`, `std::string`,
  `absl::flat_hash_map`) stay layout-compatible.
- `patches/rules_ml_toolchain/wrapper_execroot.patch`: Resolves execroot-relative
  tool paths in `rules_ml_toolchain`'s Linux x86_64 wrapper scripts when
  `rules_foreign_cc` invokes them from a build subdirectory. `.bazelrc` also
  disables `rules_ml_toolchain`'s `language` feature (`-xc`/`-xc++`) so
  `rules_foreign_cc` does not forward language flags onto link lines.
- XLA commit `97b8433b` already includes `PJRT_ExternalDmaAccess` upstream, so
  `third_party/xla/external_dma_access.patch` is omitted here.

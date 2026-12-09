# Copyright 2026 The jax-graft Authors
# SPDX-License-Identifier: Apache-2.0

"""Persistent compilation cache opt-in (jax_graft/__init__.py).

No GPU work (the cache-key test creates the mtl client, so it is
marked metal): .venv/bin/python -m pytest tests/test_compilation_cache.py
"""

import inspect
import os

import jax
import numpy as np
import pytest

from jax._src import compilation_cache
from jax._src import config as jax_config

import jax_graft
from metal_testing import run_python


class _FakeBackend:
    def __init__(self, platform):
        self.platform = platform
        self.platform_version = "v"
        self.runtime_type = "stream_executor"


def _ask_with_cache_enabled(is_cache_used, backend):
    # Older JAX latches its first answer per process; reset_cache clears it.
    compilation_cache.reset_cache()
    try:
        with jax_config.enable_compilation_cache(True):
            return is_cache_used(backend)
    finally:
        compilation_cache.reset_cache()


def test_upstream_cache_takes_gpu_but_not_mtl():
    # Tripwire for JAX upgrades, on behavior rather than source text: the
    # opt-in relies on upstream accepting a backend whose platform is "gpu"
    # and on it not knowing "mtl". If "gpu" stops passing, the wrapper no
    # longer turns the cache on; if "mtl" starts passing, upstream supports
    # it natively and _install_is_cache_used_wrapper can go.
    upstream = inspect.unwrap(compilation_cache.is_cache_used)
    assert _ask_with_cache_enabled(upstream, _FakeBackend("gpu")) is True
    assert not _ask_with_cache_enabled(upstream, _FakeBackend("mtl"))


def test_wrapper_turns_cache_on_for_mtl_with_real_upstream(monkeypatch):
    upstream = inspect.unwrap(compilation_cache.is_cache_used)
    monkeypatch.setattr(compilation_cache, "is_cache_used", upstream)
    jax_graft._install_is_cache_used_wrapper()
    wrapped = compilation_cache.is_cache_used
    assert inspect.unwrap(wrapped) is upstream
    assert _ask_with_cache_enabled(wrapped, _FakeBackend("mtl")) is True
    assert _ask_with_cache_enabled(wrapped, _FakeBackend("cpu")) is True


def test_compiler_asks_through_the_module_attribute(monkeypatch):
    # The wrapper replaces compilation_cache.is_cache_used; that only works
    # while JAX's compile path looks it up there on each compile.
    seen = []
    upstream = compilation_cache.is_cache_used

    def spy(backend):
        seen.append(backend.platform)
        return upstream(backend)

    monkeypatch.setattr(compilation_cache, "is_cache_used", spy)
    cpu = jax.devices("cpu")[0]
    x = jax.device_put(np.float32(2.0), cpu)
    jax.jit(lambda x: x * 3 + 1)(x).block_until_ready()
    assert "cpu" in seen


def test_wrapper_presents_mtl_as_gpu_and_leaves_cpu_alone(monkeypatch):
    seen = []

    def upstream(backend):
        seen.append(backend)
        return backend.platform in ["tpu", "gpu", "cpu", "neuron"]

    monkeypatch.setattr(compilation_cache, "is_cache_used", upstream)
    jax_graft._install_is_cache_used_wrapper()
    wrapped = compilation_cache.is_cache_used
    assert wrapped is not upstream

    cpu = _FakeBackend("cpu")
    assert wrapped(cpu) is True
    assert seen[-1] is cpu  # CPU backend is passed through untouched

    mtl = _FakeBackend("mtl")
    assert wrapped(mtl) is True
    proxy = seen[-1]
    assert proxy.platform == "gpu"
    assert proxy.platform_version == "v"  # other attributes forwarded
    assert not hasattr(proxy, "supports_executable_serialization")

    # Installing twice does not stack wrappers.
    jax_graft._install_is_cache_used_wrapper()
    assert compilation_cache.is_cache_used is wrapped


def test_plugin_sets_no_cache_dir():
    # Installing the plugin must not turn on JAX's persistent cache: its
    # initialize() runs whatever JAX_PLATFORMS says (CPU only here, no GPU).
    env = {k: v for k, v in os.environ.items()
           if k not in ("JAX_COMPILATION_CACHE_DIR", "JAX_ENABLE_COMPILATION_CACHE")}
    env["JAX_PLATFORMS"] = "cpu"
    out = run_python(
        "import jax, jax._src.xla_bridge as xb\n"
        "jax.devices()\n"
        "assert 'mtl' in xb._backend_factories, 'plugin not initialized'\n"
        "print(jax.config.jax_compilation_cache_dir)\n", env)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip() == "None", out.stdout


@pytest.mark.metal  # creates the mtl client (no GPU work)
def test_cache_key_fingerprints_parsed_settings():
    # platform_version carries the compile-time settings as the passes read
    # them: METAL_PJRT_DISABLE_LAPACK (and _FFT) unset and "0" mean the same
    # (one key), "1" does not; likewise the REWRITES list by its effect.
    def version(**env):
        base = {k: v for k, v in os.environ.items()
                if k not in ("METAL_PJRT_DISABLE_LAPACK",
                             "METAL_PJRT_DISABLE_REWRITES",
                             "METAL_PJRT_DISABLE_FFT")}
        out = run_python("import jax\n"
                         "print(jax.devices('mtl')[0].client.platform_version)\n",
                         dict(base, **env))
        assert out.returncode == 0, out.stderr[-2000:]
        return out.stdout.strip()

    unset = version()
    assert version(METAL_PJRT_DISABLE_LAPACK="0") == unset
    assert version(METAL_PJRT_DISABLE_LAPACK="") == unset
    assert version(METAL_PJRT_DISABLE_LAPACK="1") != unset
    assert version(METAL_PJRT_DISABLE_REWRITES="scan,cubsort,conv,pool") == \
        version(METAL_PJRT_DISABLE_REWRITES="all")
    assert version(METAL_PJRT_DISABLE_REWRITES="scan,cubsort") != \
        version(METAL_PJRT_DISABLE_REWRITES="all")
    assert version(METAL_PJRT_DISABLE_REWRITES="conv") not in (
        unset, version(METAL_PJRT_DISABLE_REWRITES="scan"))
    assert version(METAL_PJRT_DISABLE_REWRITES="bogus") == unset
    # METAL_PJRT_DISABLE_FFT acts in the lowering (so the HLO differs too),
    # and is in the key as well.
    assert version(METAL_PJRT_DISABLE_FFT="0") == unset
    assert version(METAL_PJRT_DISABLE_FFT="1") not in (
        unset, version(METAL_PJRT_DISABLE_LAPACK="1"))


CACHE_CHILD = r"""
import numpy as np, jax, jax.numpy as jnp
hits = []
jax.monitoring.register_event_listener(
    lambda event, **kw: hits.append(event)
    if event == "/jax/compilation_cache/cache_hits" else None)
def f(x):
    # A loop (module constants), a matmul and elementwise kernels.
    y = jax.lax.fori_loop(0, 3, lambda i, v: jnp.sin(1.5 * v + i), x)
    return (y @ x.T).sum(0)
x = np.linspace(-1, 1, 64 * 64, dtype=np.float32).reshape(64, 64)
got = np.asarray(jax.jit(f)(x))
mtl_hits = len(hits)
with jax.default_device(jax.devices("cpu")[0]):
    want = np.asarray(jax.jit(f)(x))
print(mtl_hits, bool(np.abs(got - want).max() <= 1e-4 * np.abs(want).max()))
"""


@pytest.mark.metal
def test_cached_executable_runs_in_a_second_process(tmp_path):
    # The plugin drops XLA's ABI-version check so that JAX's cache works for
    # mtl (pjrt/metal_pjrt_api.cc), which leaves the cache key as the only
    # guard: an executable one process wrote must load, and compute the same
    # values, in the next.
    env = dict(os.environ, JAX_ENABLE_COMPILATION_CACHE="true",
               JAX_COMPILATION_CACHE_DIR=str(tmp_path),
               JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="0",
               JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES="0")
    first = run_python(CACHE_CHILD, env)
    assert first.returncode == 0, first.stderr[-3000:]
    assert first.stdout.split() == ["0", "True"], first.stdout
    second = run_python(CACHE_CHILD, env)
    assert second.returncode == 0, second.stderr[-3000:]
    hits, close = second.stdout.split()
    assert int(hits) >= 1 and close == "True", second.stdout

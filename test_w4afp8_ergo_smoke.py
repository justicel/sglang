#!/usr/bin/env python3
"""CPU smoke test for the Ergo W4AFP8 changes.

Stubs compiled/CUDA-only modules (no macOS wheels) so the pure-torch shape
logic in w4afp8.py can be exercised locally. Real GPU validation happens in
the container / on the cluster.
"""
import sys
import types


def _stub_module(name, **attrs):
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    sys.modules[name] = mod
    return mod


class _AnyMeta(type):
    def __getattr__(cls, k):
        if k in ("__signature__", "__wrapped__"):
            return None
        return _AnyClass


class _AnyClass(metaclass=_AnyMeta):
    """Universal stand-in for import-time-only names of compiled modules.

    The class itself is handed out for any stubbed attribute, so it works
    wherever a type is expected (isinstance, base classes) as well as where
    a callable or namespace is expected.
    """

    def __init__(self, *a, **k):
        pass

    def __call__(self, *a, **k):
        return _AnyClass()

    def __getattr__(self, k):
        if k == "__signature__" or k == "__wrapped__":
            return None
        if k in ("__name__", "__qualname__"):
            return "stub"
        if k == "__annotations__":
            return {}
        return _AnyClass()

    def __mro_entries__(self, bases):
        return (_AnyClass,)


_Any = _AnyClass


def _magic_module(name):
    import importlib.machinery

    mod = types.ModuleType(name)
    spec = importlib.machinery.ModuleSpec(name, None, is_package=True)
    mod.__spec__ = spec
    mod.__path__ = []  # allow `import name.sub`
    mod.__file__ = f"/dev/null/{name}.py"  # keep inspect.getmodule happy
    mod.__loader__ = None
    mod.__package__ = name
    mod.__getattr__ = lambda attr: _Any
    sys.modules[name] = mod
    return mod


# Compiled/CUDA-only modules without macOS wheels; only names are needed at
# import time. Nothing in the tested logic executes them.
for _name in (
    "triton",
    "triton.language",
    "triton.backends",
    "triton.backends.compiler",
    "triton.backends.nvidia",
    "triton.backends.amd",
    "triton.runtime",
    "triton.tools",
    "triton.common",
    "triton.compiler",
    "triton.compiler.compiler",
    "triton.runtime.autotuner",
    "triton.runtime.jit",
    "triton.language.extra",
    "triton.language.extra.libdevice",
    "triton.language.extra.cuda",
    "triton.language.core",
    "triton.language.semantic",
    "triton.language.standard",
    "tvm_ffi",
    "tvm_ffi.module",
):
    _magic_module(_name)
sys.modules["triton"].__version__ = "3.9.0"  # real string for version checks
try:
    import sgl_kernel  # noqa: F401
except Exception:
    _magic_module("sgl_kernel")


class FakeRunnerConfig:
    def __init__(self, is_gated):
        self.is_gated = is_gated
        self.activation = "relu2" if not is_gated else "silu"
        self.no_combine = not is_gated


def main():
    from sglang.srt.layers.quantization.w4afp8 import (
        W4AFp8Config,
        W4AFp8MoEMethod,
        _is_relu2_nocombine,
        interleave_scales,
    )
    import torch

    cfg = W4AFp8Config.from_config({"quant_method": "w4afp8"})
    print("config ok: min_cap", W4AFp8Config.get_min_capability(), "group", cfg.group_size)

    E, H, I = 4, 256, 128

    class FakeLayer:
        def __init__(self, is_gated):
            self.moe_runner_config = FakeRunnerConfig(is_gated)
            self.w13_weight = torch.empty(0)

        def register_parameter(self, name, p):
            setattr(self, name, p)

    for is_gated, exp_w13, exp_scale in (
        (True, (E, 2 * I, H // 2), (E, 2 * I, H // 128)),
        (False, (E, I, H // 2), (E, I, H // 128)),
    ):
        m = W4AFp8MoEMethod(cfg)
        layer = FakeLayer(is_gated)
        m.create_weights(layer, E, H, I, torch.bfloat16, weight_loader=lambda *a: None)
        w13 = tuple(layer.w13_weight.shape)
        s13 = tuple(layer.w13_weight_scale_inv.shape)
        inp13 = tuple(layer.w13_input_scale.shape)
        assert w13 == exp_w13, (w13, exp_w13)
        assert s13 == exp_scale, (s13, exp_scale)
        assert inp13 == ((E, 2) if is_gated else (E, 1)), inp13
        assert tuple(layer.w2_weight.shape) == (E, H, I // 2)
        assert tuple(layer.w2_weight_scale_inv.shape) == (E, H, I // 128)
        assert m.c_strides1[0][0].item() == I * (2 if is_gated else 1)
        print(
            f"is_gated={is_gated}: w13={w13} scale={s13} in_scale={inp13} "
            f"c_strides1={m.c_strides1[0][0].item()} OK"
        )

    s = torch.randn(2, 8, 6)
    out = interleave_scales(s)
    print("interleave non-gated:", tuple(s.shape), "->", tuple(out.shape))

    assert _is_relu2_nocombine(FakeRunnerConfig(False))
    assert not _is_relu2_nocombine(FakeRunnerConfig(True))

    class RC3:
        activation = "relu2"
        no_combine = False

    assert not _is_relu2_nocombine(RC3())
    print("_is_relu2_nocombine OK")
    print("ALL SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()

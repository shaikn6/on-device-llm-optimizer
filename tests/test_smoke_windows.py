"""train_batches window sampling.

mlx and the trainer are replaced by light stand-ins (train_batches only uses mx.array and a dtype tag),
so this runs without mlx.
"""
import importlib
import sys
import types

import numpy as np
import pytest


@pytest.fixture
def smoke(monkeypatch):
    mx = types.ModuleType("mlx.core")
    mx.array = lambda x, dtype=None: x
    mx.int32 = mx.float32 = None
    mlx = types.ModuleType("mlx")
    mlx.core = mx
    trainer = types.ModuleType("src.distillation.trainer")
    trainer.DistillationTrainer = object
    stubs = {"mlx": mlx, "mlx.core": mx, "mlx.nn": types.ModuleType("mlx.nn"),
             "mlx.optimizers": types.ModuleType("mlx.optimizers"),
             "src.distillation.trainer": trainer}
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delitem(sys.modules, "src.distillation.smoke", raising=False)
    yield importlib.import_module("src.distillation.smoke")
    sys.modules.pop("src.distillation.smoke", None)


def test_train_batches_can_sample_the_final_window(smoke):
    stream = np.arange(8, dtype=np.int32)
    gen = smoke.train_batches(stream, batch_size=1, seq_len=8, seed=0)  # exactly one valid window
    assert next(gen).shape == (1, 8)


def test_train_batches_reaches_every_start_including_the_last(smoke):
    stream = np.arange(10, dtype=np.int32)
    gen = smoke.train_batches(stream, batch_size=64, seq_len=8, seed=0)  # valid starts are 0, 1, 2
    starts = {int(w[0]) for w in next(gen)}
    assert starts == {0, 1, 2}

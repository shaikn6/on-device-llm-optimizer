"""batch_iter ordering and short-dataset behaviour.

mlx is replaced by light stand-ins (batch_iter only uses mx.array and dtype tags), so these run without it.
"""
import importlib
import sys
import types

import pytest


@pytest.fixture
def dataset(monkeypatch):
    mx = types.ModuleType("mlx.core")
    mx.array = lambda x, dtype=None: x
    mx.int32 = mx.float32 = None
    mlx = types.ModuleType("mlx")
    mlx.core = mx
    stubs = {"mlx": mlx, "mlx.core": mx,
             "datasets": types.SimpleNamespace(load_dataset=None),
             "transformers": types.SimpleNamespace(AutoTokenizer=None)}
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delitem(sys.modules, "src.distillation.dataset", raising=False)
    yield importlib.import_module("src.distillation.dataset")
    sys.modules.pop("src.distillation.dataset", None)


def _order(batches):
    return [b[0][0] for b in batches]


def test_batch_iter_reshuffles_for_a_different_seed(dataset):
    data = [[i + 1] for i in range(32)]
    # trainer.train() passes the epoch number as the seed
    assert _order(dataset.batch_iter(data, 4, 1, seed=0)) != _order(dataset.batch_iter(data, 4, 1, seed=1))


def test_batch_iter_is_deterministic_for_a_given_seed(dataset):
    data = [[i + 1] for i in range(32)]
    assert _order(dataset.batch_iter(data, 4, 1, seed=3)) == _order(dataset.batch_iter(data, 4, 1, seed=3))


def test_batch_iter_fewer_examples_than_a_batch_yields_one_partial_batch(dataset):
    batches = list(dataset.batch_iter([[1, 2], [3, 4], [5, 6]], batch_size=4, max_seq_len=2, shuffle=False))
    assert len(batches) == 1
    tokens, mask = batches[0]
    assert tokens == [[1, 2], [3, 4], [5, 6]]
    assert mask == [[1.0, 1.0]] * 3


def test_batch_iter_full_batches_drop_the_remainder(dataset):
    data = [[i + 1] for i in range(10)]
    assert len(list(dataset.batch_iter(data, 4, 1, shuffle=False))) == 2


def test_batch_iter_empty_dataset_raises(dataset):
    with pytest.raises(ValueError, match="no examples"):
        list(dataset.batch_iter([], batch_size=4, max_seq_len=2))

from __future__ import annotations

import pytest
import torch

from gdnn.experiments.seq_clifford import (
    ARMS,
    TASKS,
    SequenceTransformer,
    count_params,
    make_sequence_task,
    train_one,
)


@pytest.mark.parametrize("task", TASKS)
def test_sequence_task_splits_are_disjoint_and_valid(task: str):
    data = make_sequence_task(task, train_size=64, val_size=32, test_size=32, num_ops=3, ood_ops=5, seed=0)
    assert data.train.x.shape == (64, data.seq_len)
    assert data.ood_test.x.shape == (32, data.ood_seq_len)
    assert int(data.train.y.max()) < data.num_classes
    assert int(data.train.y.min()) >= 0

    tr_set = {tuple(r.tolist()) for r in data.train.x}
    va_set = {tuple(r.tolist()) for r in data.val.x}
    te_set = {tuple(r.tolist()) for r in data.test.x}
    assert tr_set.isdisjoint(va_set)
    assert tr_set.isdisjoint(te_set)
    assert va_set.isdisjoint(te_set)


@pytest.mark.parametrize("n", [2, 3, 4])
def test_all_arms_match_parameter_budget_within_tolerance(n: int):
    d_model = 64
    base = SequenceTransformer("dense-gelu", vocab_size=16, num_classes=6, max_len=8, d_model=d_model, layers=2, n=n)
    base_ffn = count_params(base)["ffn"]

    for arm in ARMS:
        model = SequenceTransformer(arm, vocab_size=16, num_classes=6, max_len=8, d_model=d_model, layers=2, n=n)
        pinfo = count_params(model)
        rel_err = abs(pinfo["ffn"] - base_ffn) / base_ffn
        assert rel_err < 0.08, f"{arm} (n={n}) FFN params {pinfo['ffn']} deviated {rel_err:.1%} from {base_ffn}"

        x = torch.randint(0, 16, (4, 5))
        logits = model(x)
        assert logits.shape == (4, 5, 6)
        assert torch.isfinite(logits).all()


def test_train_one_smoke_on_cpu():
    data = make_sequence_task("oh_vector", train_size=64, val_size=32, test_size=32, num_ops=3, ood_ops=5, seed=1)
    for arm in ("dense-gelu", "clifford-gradegate", "clifford-geoglu", "scrambled-linear"):
        res = train_one(data, arm=arm, n=3, d_model=32, layers=1, attn_heads=2, steps=10, batch_size=32, device="cpu")
        assert 0.0 <= res.best_val_acc <= 1.0
        assert 0.0 <= res.test_final_acc <= 1.0

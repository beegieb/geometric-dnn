"""Numerical parity, checkpointing, and NaN isolation tests for batched multi-config training."""

import math

import pytest
import torch

from gdnn.experiments import batched, modadd, runner

ALL_ARMS = [
    "relu",
    "square",
    "gsquare",
    "scrambled",
    "xor-scrambled",
    "graded-1-grade",
    "graded-2-random",
    "dense",
    "lowrank-4",
    "twosided-2-blade",
    "twosided-2-matrix",
    "twosided-2-random",
]


@pytest.mark.parametrize("arm", ALL_ARMS)
def test_run_batch_matches_solo_run_across_all_arms(arm, tmp_path):
    cfgs = [
        modadd.Config(arm, lr=1e-2, wd=0.3, seed=0, steps=5, train_fraction=0.2, task="modadd"),
        modadd.Config(arm, lr=3e-2, wd=1.0, seed=1, steps=5, train_fraction=0.2, task="modadd"),
    ]
    solo_ckpts = [tmp_path / f"solo-{i}.pt" for i in range(2)]
    batch_ckpts = [tmp_path / f"batch-{i}.pt" for i in range(2)]

    solo_rows = [modadd.run(c, "cpu", save_to=p) for c, p in zip(cfgs, solo_ckpts)]
    batch_rows = batched.run_batch(cfgs, "cpu", save_paths=batch_ckpts)

    assert len(batch_rows) == 2
    for solo, got, cfg, sp, bp in zip(solo_rows, batch_rows, cfgs, solo_ckpts, batch_ckpts):
        assert got["steps_run"] == solo["steps_run"] == 5
        assert got["block_params"] == solo["block_params"]
        assert got["params"] == solo["params"]
        assert math.isclose(got["final_loss"], solo["final_loss"], rel_tol=1e-4, abs_tol=1e-4)

        m_solo = modadd.Net(arm, cfg.embed_std, cfg.generators, seed=cfg.seed)
        m_solo.load_state_dict(torch.load(sp, map_location="cpu", weights_only=True))
        m_batch = modadd.Net(arm, cfg.embed_std, cfg.generators, seed=999)
        m_batch.load_state_dict(torch.load(bp, map_location="cpu", weights_only=True))
        a, b = torch.arange(10), torch.arange(10)
        with torch.no_grad():
            assert torch.allclose(m_batch(a, b), m_solo(a, b), atol=1e-4, rtol=1e-4)


def test_batched_nan_isolation_and_compaction():
    healthy = modadd.Config("gsquare", lr=1e-2, wd=1.0, seed=2, steps=100, train_fraction=0.2)
    exploding = modadd.Config("gsquare", lr=1e6, wd=0.0, seed=0, steps=100, train_fraction=0.2)

    solo_healthy = modadd.run(healthy, "cpu")
    got_exploding, got_healthy = batched.run_batch([exploding, healthy], "cpu")

    if got_exploding["final_loss"] is None:
        assert got_exploding["val_acc"] == 0.0 and got_exploding["test_acc"] == 0.0
        assert got_exploding["steps_run"] == 50  # compacted immediately on first eval
    assert got_healthy["steps_run"] == 100
    assert math.isclose(got_healthy["final_loss"], solo_healthy["final_loss"], rel_tol=1e-3, abs_tol=1e-4)
    assert math.isclose(got_healthy["val_acc"], solo_healthy["val_acc"], abs_tol=1e-3)


def test_runner_run_stage_uses_batched_path_cleanly(tmp_path):
    out = tmp_path / "select.jsonl"
    models = tmp_path / "models"
    cfgs = [
        modadd.Config("square", lr=1e-2, wd=1.0, seed=s, steps=50, train_fraction=0.2)
        for s in (0, 1, 2)
    ]
    ran = runner.run_stage(cfgs, out, device="cpu", save_dir=models, batch_models=2)
    assert ran == 3
    assert len(modadd.load(out)) == 3
    for s in (0, 1, 2):
        assert (models / f"square-seed{s}.pt").exists()
    # Second call skips everything.
    assert runner.run_stage(cfgs, out, device="cpu", save_dir=models, batch_models=2) == 0

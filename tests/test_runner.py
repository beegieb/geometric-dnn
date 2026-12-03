"""Tests for the backend-agnostic parallel runner and the Colab CLI wrapper."""

import importlib.util
import json
import tarfile
from pathlib import Path

from gdnn.experiments import modadd, runner


def _load_colab_module():
    path = Path(__file__).resolve().parent.parent / "scripts" / "colab.py"
    spec = importlib.util.spec_from_file_location("colab_script", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_run_stage_parallel_resumable_and_regenerates_missing_checkpoints(tmp_path):
    out = tmp_path / "tune.jsonl"
    models = tmp_path / "models"
    cfgs = [
        modadd.Config("relu", 1e-2, 0.0, seed=s, steps=50, train_fraction=0.3)
        for s in (0, 1)
    ]

    ran = runner.run_stage(cfgs, out, device="cpu", workers=2, save_dir=models)
    assert ran == 2
    rows = modadd.load(out)
    assert len(rows) == 2
    assert (models / "relu-seed0.pt").exists()
    assert (models / "relu-seed1.pt").exists()
    # Every line must be strict RFC 8259 JSON.
    for line in out.read_text().splitlines():
        json.dumps(json.loads(line), allow_nan=False)

    # Re-running skips already completed configs.
    assert runner.run_stage(cfgs, out, device="cpu", workers=1, save_dir=models) == 0

    # Deleting a checkpoint regenerates it without duplicating JSONL rows.
    (models / "relu-seed0.pt").unlink()
    assert runner.run_stage(cfgs, out, device="cpu", workers=1, save_dir=models) == 1
    assert (models / "relu-seed0.pt").exists()
    assert len(modadd.load(out)) == 2


def test_sync_tree_copies_outputs_incrementally(tmp_path):
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    (src / "sub").mkdir(parents=True)
    (src / "sub" / "report.md").write_text("hello\n")
    (src / "sub" / "partial.tmp").write_text("skip me")

    runner.sync_tree(src, dst)
    assert (dst / "sub" / "report.md").read_text() == "hello\n"
    assert not (dst / "sub" / "partial.tmp").exists()


def test_colab_bundle_and_dry_run_commands(tmp_path):
    colab = _load_colab_module()
    bundle = colab.make_code_bundle(tmp_path / "code.tar.gz")
    with tarfile.open(bundle, "r:gz") as tar:
        names = set(tar.getnames())
    assert "src/gdnn/algebra.py" in names
    assert "src/gdnn/experiments/runner.py" in names
    assert "bench/kernels.py" in names
    assert not any("__pycache__" in n or n.endswith(".pyc") for n in names)

    parser = colab.build_parser()
    args = parser.parse_args(
        ["fraction", "--gpu", "L4", "--arms", "relu,gsquare", "--tasks", "modadd,s5", "--workers", "8", "--dry-run"]
    )
    cmds, resume_paths = colab.build_remote_commands(args)
    assert len(cmds) == 1
    assert "gdnn.experiments.runner" in cmds[0]
    assert "--workers" in cmds[0] and "8" in cmds[0]
    assert len(resume_paths) == 2
    colab.run_on_colab(args)

    assert colab.shard_tasks(["a", "b", "c", "d", "e", "f"], 3) == [["a", "d"], ["b", "e"], ["c", "f"]]
    sharded = parser.parse_args(
        ["fraction", "--gpu", "T4", "--arms", "relu,gsquare", "--tasks", "z11xz11,d60,f110,z37k3,z29k4,z19k6", "--shards", "3", "--dry-run"]
    )
    colab.run_on_colab(sharded)

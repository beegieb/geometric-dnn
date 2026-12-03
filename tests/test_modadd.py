"""The experiment's blocks compute what their names claim, checked against the algebra itself."""

import math

import torch

from gdnn import Algebra
from gdnn.experiments import modadd, modadd_report
from gdnn.layers import TwoSided

torch.manual_seed(0)
N = 8
WIDTH, SIZE = modadd.dims(N)


def test_every_basis_is_orthogonal():
    for name in ("blade", "matrix", "random"):
        rows = modadd.basis(name, N).double()
        assert torch.allclose(rows @ rows.T, torch.eye(WIDTH, dtype=torch.float64), atol=1e-5)


def test_two_sided_layer_is_a_sum_of_products():
    layer = TwoSided(size=4, terms=3)
    x = torch.randn(5, 4, 4)
    expected = sum(layer.left[k] @ x @ layer.right[k] for k in range(3))
    assert torch.allclose(layer(x), expected, atol=1e-5)


def test_geometric_square_is_the_geometric_product_in_blade_coordinates():
    alg = Algebra(N)
    h = torch.randn(6, WIDTH)
    expected = alg.gp(h, h) / SIZE
    assert torch.allclose(modadd.GeometricSquare(N)(h), expected, atol=1e-4)
    assert torch.allclose(modadd.XorSquare("clifford", N)(h), expected, atol=1e-4)


def test_two_sided_block_in_blade_coordinates_is_a_sum_of_geometric_products():
    alg = Algebra(N)
    block = modadd.TwoSidedIn(terms=3, basis_name="blade", generators=N)
    h = torch.randn(4, WIDTH)
    left = alg.matrix.from_matrix(block.layer.left.unsqueeze(1))  # weight multivectors a_k
    right = alg.matrix.from_matrix(block.layer.right.unsqueeze(1))
    expected = sum(alg.gp(left[k], alg.gp(h, right[k])) for k in range(3))
    assert torch.allclose(block(h), expected, atol=1e-4)


def test_scrambled_products_are_not_associative_but_the_geometric_one_is():
    alg = Algebra(N)
    a, b, c = torch.randn(3, WIDTH).double()
    signs = modadd.ScrambledSquare(N).signs.double()

    def scrambled(x, y):
        x, y = x.reshape(SIZE, SIZE), y.reshape(SIZE, SIZE)
        return torch.einsum("ik,ijk,kj->ij", x, signs, y).reshape(-1)

    assert torch.allclose(alg.gp(alg.gp(a, b), c), alg.gp(a, alg.gp(b, c)), atol=1e-8)
    gap = (scrambled(scrambled(a, b), c) - scrambled(a, scrambled(b, c))).norm()
    assert gap > 0.1 * scrambled(scrambled(a, b), c).norm()


def test_parameter_budgets():
    def block_params(arm):
        return sum(p.numel() for p in modadd.make_block(arm, N).parameters())

    for arm in ("relu", "square", "gsquare", "scrambled", "xor-scrambled"):
        assert block_params(arm) == 0
    width = WIDTH
    assert block_params("dense") == width * width + width
    for k in (1, 8):
        budget = 2 * k * width + width
        assert block_params(f"lowrank-{k}") == budget
        for name in ("blade", "matrix", "random"):
            assert block_params(f"twosided-{k}-{name}") == budget


def test_a_short_run_learns_the_training_set():
    cfg = modadd.Config(arm="relu", lr=3e-3, wd=0.0, seed=0, steps=300)
    row = modadd.run(cfg, device="cpu")
    assert row["train_acc"] > 0.9
    assert math.isfinite(row["final_loss"])


def curve(val_accuracies):
    """A training curve with one evaluation per entry; only validation accuracy varies."""
    return [[50 * (i + 1), 0.0, 1.0, acc, acc] for i, acc in enumerate(val_accuracies)]


def test_a_run_has_generalised_only_once_it_holds_the_target():
    touch_and_collapse = {"curve": curve([0.5, 1.0, 1.0, 0.2] + [1.0] * 9 + [0.1])}
    assert modadd.held_from(touch_and_collapse, "val") is None
    wobble_then_hold = {"curve": curve([0.5, 1.0, 0.9] + [0.995] * 10)}
    assert modadd.held_from(wobble_then_hold, "val") == 200  # the fourth evaluation
    assert modadd.held_from({"curve": curve([1.0] * 10)}, "train") == 50


def test_settings_are_ranked_by_reliability_before_speed():
    def row(lr, seed, val_accuracies):
        return {"arm": "x", "lr": lr, "wd": 1.0, "seed": seed, "val_acc": val_accuracies[-1], "curve": curve(val_accuracies)}

    hold = [1.0] * 10
    rows = [
        row(0.1, 1, [0.5] + hold), row(0.1, 2, [1.0, 1.0, 0.3] * 6),  # fast once, touches and collapses once
        row(0.01, 1, [0.5] * 9 + hold), row(0.01, 2, [0.5] * 7 + hold),  # slower but always holds
        row(0.001, 1, [0.1] * 12), row(0.001, 2, [0.2] * 12),
    ]
    assert modadd.ranked_settings(rows) == {"x": [(0.01, 1.0), (0.1, 1.0), (0.001, 1.0)]}


def test_blocks_at_width_1024_match_the_algebra():
    generators = 10
    width, size = modadd.dims(generators)
    assert (width, size) == (1024, 32)
    alg = Algebra(generators)
    h = torch.randn(3, width)
    assert torch.allclose(modadd.GeometricSquare(generators)(h), alg.gp(h, h) / size, atol=1e-3)
    rows = modadd.basis("blade", generators).double()
    assert torch.allclose(rows @ rows.T, torch.eye(width, dtype=torch.float64), atol=1e-5)
    assert sum(p.numel() for p in modadd.make_block("twosided-8-blade", generators).parameters()) == 2 * 8 * width + width


def test_rows_written_before_a_config_field_existed_get_its_default():
    old_row = {"arm": "relu", "lr": 0.1, "wd": 1.0, "seed": 3, "steps": 20000, "train_fraction": 0.3, "embed_std": 1.0}
    assert modadd.config_of(old_row) == modadd.Config("relu", 0.1, 1.0, 3)


def test_graded_square_starts_as_the_geometric_square_and_weights_whole_grades():
    alg = Algebra(N)
    h = torch.randn(5, WIDTH)
    block = modadd.GradedSquare(1, "grade", N)
    assert torch.allclose(block(h), modadd.GeometricSquare(N)(h), atol=1e-5)
    with torch.no_grad():  # weight the right factor by the reversion signs: the block becomes h ~h
        block.right.copy_((-1.0) ** (torch.arange(N + 1) * (torch.arange(N + 1) - 1) // 2) - 1)
    assert torch.allclose(block(h), alg.gp(h, alg.reverse(h)) / SIZE, atol=1e-4)

    several = modadd.GradedSquare(3, "grade", N)
    left, right, out = several.weights()
    expected = sum(out[r] * alg.gp(left[r] * h, right[r] * h) for r in range(3)) / (3 * SIZE)
    assert torch.allclose(several(h), expected, atol=1e-4)


def test_the_random_partition_has_the_grade_sizes_but_is_not_the_grades():
    grade, random = modadd.partition("grade", N), modadd.partition("random", N)
    assert torch.equal(grade.bincount(), random.bincount())
    assert (grade != random).float().mean() > 0.5
    assert sum(p.numel() for p in modadd.make_block("graded-4-random", N).parameters()) == 3 * 4 * (N + 1)


def test_s5_table_is_a_group_that_does_not_commute():
    table = modadd.task("s5").table
    assert table.shape == (120, 120)
    assert all(torch.equal(row.sort().values, torch.arange(120)) for row in table)  # a Latin square
    a, b, c = torch.randint(0, 120, (3, 500))
    assert torch.equal(table[table[a, b], c], table[a, table[b, c]])  # associative
    assert (table != table.T).any()
    assert {len(part[0]) for part in modadd.split(0.4, "s5").values()} == {5760, 1440, 7200}


def test_s5_projectors_split_the_functions_on_the_group():
    projectors = modadd_report.s5_projectors()
    total = sum(projectors.values())
    assert torch.allclose(total, torch.eye(120, dtype=torch.float64), atol=1e-9)
    for (name, chars), projector in zip(modadd_report.S5_IRREPS.items(), projectors.values()):
        assert torch.allclose(projector @ projector, projector, atol=1e-9), name
        assert abs(projector.trace().item() - chars[0] ** 2) < 1e-9, name


def test_a_short_s5_run_learns_the_training_set():
    cfg = modadd.Config(arm="gsquare", lr=3e-2, wd=0.0, seed=0, steps=300, train_fraction=0.4, task="s5")
    row = modadd.run(cfg, device="cpu")
    assert row["task"] == "s5" and row["train_acc"] > 0.9


def test_every_task_is_a_group_and_commutes_only_where_it_should():
    commutes = {"modadd": True, "z11xz11": True, "s5": False, "d60": False, "f110": False}
    commutes |= {"z37k3": False, "z29k4": False, "z19k6": False}
    assert set(commutes) == set(modadd.TASKS)
    for name, expected in commutes.items():
        table = modadd.task(name).table
        n = len(table)
        everything = torch.arange(n)
        for lines in (table, table.T):  # every row and column holds every element once
            assert all(torch.equal(line.sort().values, everything) for line in lines), name
        a, b, c = torch.randint(0, n, (3, 2000))
        assert torch.equal(table[table[a, b], c], table[a, table[b, c]]), name
        assert torch.equal(table[0], everything) and torch.equal(table[:, 0], everything), name  # token 0 is the identity
        assert bool((table == table.T).all()) == expected, name


def test_the_added_groups_are_the_ones_named():
    def squares_to_identity(table):
        return int((table.diagonal() == 0).sum())

    pairs = modadd.task("z11xz11").table
    power = torch.arange(121)
    for _ in range(10):
        power = pairs[power, torch.arange(121)]
    assert (power == 0).all()  # every element added to itself 11 times is zero, so no element generates the group
    dihedral = modadd.task("d60").table
    assert squares_to_identity(dihedral) == 62  # the identity, the half turn and the 60 flips
    assert dihedral[1, 60] == dihedral[60, 59]  # r s = s r^-1
    affine = modadd.task("f110").table
    x = torch.arange(11)
    apply = lambda token: ((token // 11 + 1) * x + token % 11) % 11  # noqa: E731
    left, right = 11 * (3 - 1) + 5, 11 * (7 - 1) + 2  # x -> 3x + 5 and x -> 7x + 2
    assert torch.equal(apply(affine[left, right]), (3 * ((7 * x + 2) % 11) + 5) % 11)


def test_the_affine_family_has_the_sizes_and_class_counts_that_fix_its_representations():
    # k maps fixing 0 give k representations of size 1; the other p k - k elements of the sum of squares
    # then need (p - 1) / k representations of size k. Classes = representations, and the number of
    # commuting pairs is classes x elements.
    for name, p, k in (("z37k3", 37, 3), ("z29k4", 29, 4), ("z19k6", 19, 6)):
        table = modadd.task(name).table
        assert len(table) == p * k
        assert int((table == table.T).sum()) == (k + (p - 1) // k) * p * k, name
    full = modadd.affine_table(11, 10)  # the whole family member that f110 is, in another token order
    assert int((full == full.T).sum()) == int((modadd.task("f110").table == modadd.task("f110").table.T).sum()) == 11 * 110


def test_matrix_coordinates_matches_dense_basis_and_handles_extra_batch_dims():
    h = torch.randn(4, 3, WIDTH)
    for name in ("blade", "matrix", "random"):
        coords = modadd.MatrixCoordinates(name, N, seed=5)
        rows = modadd.basis(name, N, seed=5)
        expected_m = (h @ rows).unflatten(-1, (SIZE, SIZE))
        got_m = coords.to_matrix(h)
        assert torch.allclose(got_m, expected_m, atol=1e-5)
        assert torch.allclose(coords.from_matrix(got_m), h, atol=1e-5)


def test_splits_and_random_blocks_vary_across_seeds_and_reload_cleanly(tmp_path):
    import pytest

    s0, s1 = modadd.split(0.3, "modadd", seed=0), modadd.split(0.3, "modadd", seed=1)
    assert not torch.equal(s0["train"][0], s1["train"][0])
    with pytest.raises(ValueError):
        modadd.split(0.95, "modadd")

    for arm in ("scrambled", "xor-scrambled", "twosided-2-random", "graded-1-random"):
        m0 = modadd.Net(arm, 1.0, N, seed=0)
        m1 = modadd.Net(arm, 1.0, N, seed=1)
        if arm == "graded-1-random":
            # At init terms=1 starts identically at weights=1 (gsquare); perturb weights so the partition acts.
            assert not torch.equal(m0.block.group, m1.block.group)
            with torch.no_grad():
                delta = torch.randn_like(m0.block.left)
                m0.block.left.copy_(delta)
                m1.block.left.copy_(delta)
        h = torch.randn(4, WIDTH)
        with torch.no_grad():
            assert not torch.allclose(m0.block(h), m1.block(h))
        ckpt = tmp_path / f"{arm}.pt"
        torch.save(m0.state_dict(), ckpt)
        loaded = modadd.Net(arm, 1.0, N, seed=999)
        loaded.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        with torch.no_grad():
            assert torch.allclose(loaded.block(h), m0.block(h))


def test_ranked_settings_uses_hold_rate_and_held_from_uses_curve_steps():
    def mk(lr, seed, val_accs):
        return {"arm": "x", "lr": lr, "wd": 1.0, "seed": seed, "val_acc": val_accs[-1], "curve": curve(val_accs)}

    # Setting 0.1 has 2/2 held (100% rate); setting 0.3 has 2/3 held (67% rate) despite same raw count.
    rows = [
        mk(0.3, 1, [1.0] * 10),
        mk(0.3, 2, [1.0] * 10),
        mk(0.3, 3, [0.1] * 10),
        mk(0.1, 1, [0.5] * 4 + [1.0] * 10),
        mk(0.1, 2, [0.5] * 4 + [1.0] * 10),
    ]
    assert modadd.ranked_settings(rows)["x"] == [(0.1, 1.0), (0.3, 1.0)]

    # Custom step spacing (every 25 steps instead of 50) still computes exact start step.
    spaced = {"curve": [[25 * (i + 1), 0.0, 1.0, 1.0, 1.0] for i in range(12)]}
    assert modadd.held_from(spaced, "val") == 25
    assert modadd.STOP_HOLD > modadd.HOLD


def test_diverged_run_produces_valid_json_and_zero_accuracy():
    import json

    cfg = modadd.Config(arm="gsquare", lr=1e6, wd=0.0, seed=0, steps=100)
    row = modadd.run(cfg, device="cpu")
    assert row["final_loss"] is None or math.isfinite(row["final_loss"])
    if row["final_loss"] is None:
        assert row["val_acc"] == 0.0 and row["test_acc"] == 0.0
    json.dumps(row, allow_nan=False)


def test_render_report_handles_s5_and_other_groups(tmp_path):
    for task_name in ("s5", "d60"):
        cfg = modadd.Config(arm="gsquare", lr=1e-2, wd=0.0, seed=4, steps=50, train_fraction=0.4, task=task_name)
        models_dir = tmp_path / task_name / "models"
        row = modadd.run(cfg, device="cpu", save_to=models_dir / "gsquare-seed4.pt")
        row["test_acc"] = 1.0  # force model loading to exercise full report path
        text = modadd_report.render_report([row], models_dir)
        assert "## Time to generalise" in text
        assert "## Geometric-square networks" in text
        if task_name == "s5":
            assert "irreducible representation of S5" in text
        else:
            assert "Frequency content" not in text

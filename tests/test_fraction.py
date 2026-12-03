"""The fraction sweep selects per (arm, fraction) and reports what the fresh seeds did."""

from gdnn.experiments import fraction


def row(arm, train_fraction, lr, seed, accuracies):
    """A result row whose validation and test accuracy follow ``accuracies``, one evaluation each."""
    curve = [[50 * (i + 1), 0.0, 1.0, acc, acc] for i, acc in enumerate(accuracies)]
    return {
        "arm": arm, "train_fraction": train_fraction, "lr": lr, "wd": 1.0, "seed": seed,
        "val_acc": accuracies[-1], "test_acc": accuracies[-1], "curve": curve,
    }  # fmt: skip


HOLDS, SLOW, FAILS = [1.0] * 10, [0.5] * 4 + [1.0] * 10, [0.3] * 12


def test_each_fraction_selects_its_own_setting():
    rows = [
        row("x", 0.2, 0.3, 1, HOLDS), row("x", 0.2, 0.1, 1, SLOW),  # the fast setting wins with plenty of data
        row("x", 0.1, 0.3, 1, FAILS), row("x", 0.1, 0.1, 1, SLOW),  # and fails with little
        row("y", 0.1, 0.3, 1, HOLDS), row("y", 0.1, 0.1, 1, FAILS),
    ]  # fmt: skip
    assert fraction.selected(rows) == {("x", 0.2): (0.3, 1.0), ("x", 0.1): (0.1, 1.0), ("y", 0.1): (0.3, 1.0)}


def test_an_arm_is_followed_down_only_while_some_selection_run_holds():
    rows = [row("x", 0.2, 0.3, 1, FAILS), row("x", 0.2, 0.1, 2, SLOW), row("x", 0.1, 0.3, 1, FAILS), row("y", 0.1, 0.3, 1, HOLDS)]
    assert fraction.any_held(rows, "x", 0.2)
    assert not fraction.any_held(rows, "x", 0.1)
    touch_and_collapse = row("x", 0.15, 0.3, 1, [1.0, 1.0, 0.2] * 4)
    assert not fraction.any_held([touch_and_collapse], "x", 0.15)


def test_holding_is_counted_down_to_the_first_fraction_with_a_failure():
    assert fraction.holds_down_to({0.3: (7, 7), 0.2: (7, 7), 0.1: (6, 7), 0.05: (7, 7)}) == 0.2
    assert fraction.holds_down_to({0.3: (6, 7), 0.2: (7, 7)}) is None
    most = {0.3: (6, 7), 0.2: (4, 7), 0.1: (3, 7), 0.05: (7, 7)}
    assert fraction.holds_down_to(most, majority=True) == 0.2


def test_summary_puts_every_task_side_by_side():
    tasks = {
        "one": [row("x", 0.4, 0.3, s, HOLDS) for s in (4, 5, 6)]
        + [row("x", 0.2, 0.3, 4, HOLDS), row("x", 0.2, 0.3, 5, HOLDS), row("x", 0.2, 0.3, 6, FAILS)]
        + [row("y", 0.4, 0.3, s, FAILS) for s in (4, 5, 6)],
        "two": [row("y", 0.5, 0.3, s, HOLDS) for s in (4, 5, 6)],
    }
    text = fraction.summary(tasks)
    assert "| arm | one | two |" in text
    assert "| x | 0.2 (0.4) | - |" in text  # most seeds down to 0.2, all of them down to 0.4; not run on task two
    assert "| y | > 0.4 | 0.5 (0.5) |" in text


def test_report_counts_the_seeds_that_held_in_each_cell():
    rows = [
        row("x", 0.2, 0.3, 4, HOLDS), row("x", 0.2, 0.3, 5, SLOW),
        row("x", 0.1, 0.1, 4, SLOW), row("x", 0.1, 0.1, 5, FAILS),
        row("y", 0.2, 0.3, 4, FAILS), row("y", 0.2, 0.3, 5, FAILS),
    ]  # fmt: skip
    text = fraction.report(rows)
    assert "| arm | 0.2 | 0.1 |" in text
    assert "| x | 2/2 (150) | 1/2 (250) |" in text  # median of steps 50 and 250, then the one seed that held
    assert "| y | 0/2 | - |" in text  # y was not run at 0.1
    assert "- x: 0.2" in text and "- y: none" in text
    assert "| x | 0.3, 1 | 0.1, 1 |" in text


def test_settings_are_symmetric_and_final_configs_preserve_per_arm_templates():
    assert fraction.settings_for("relu") == fraction.settings_for("square") == fraction.settings_for("gsquare")
    rows = [
        {**row("a", 0.3, 0.1, 1, HOLDS), "steps": 5000, "generators": 8, "task": "modadd"},
        {**row("b", 0.3, 0.1, 1, HOLDS), "steps": 20000, "generators": 10, "task": "modadd"},
    ]
    cfgs = fraction.final_configs(rows, seeds=(4,))
    by_arm = {c.arm: c for c in cfgs}
    assert by_arm["a"].steps == 5000 and by_arm["a"].generators == 8
    assert by_arm["b"].steps == 20000 and by_arm["b"].generators == 10

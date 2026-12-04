from __future__ import annotations

import math

import torch

from gdnn.algebra import Algebra
from gdnn.experiments.seq_clifford import SequenceTransformer, make_sequence_task
from gdnn.probes import (
    commutator_ratio,
    even_energy_fraction,
    extract_3d_geometry,
    format_internal_probe_markdown,
    format_probe_markdown,
    grade_energy,
    head_grade_specialization,
    probe_transformer_internals,
    summarize_token_embeddings,
    versor_residual,
)


def test_versor_and_rotor_residuals_vanish_for_exact_transforms():
    alg = Algebra(3)
    # Pure grade-1 vector (reflection) and pure rotor exp(theta/2 * e1e2) both satisfy x x~ = scalar.
    vec = alg.embed(torch.tensor([[1.0, -2.0, 0.5]]), k=1)
    biv = torch.zeros(1, 8)
    biv[0, 0b011] = math.pi / 4  # e1 e2
    rotor = alg.exp(biv)

    assert versor_residual(vec, alg).item() < 1e-5
    assert versor_residual(rotor, alg).item() < 1e-5
    assert even_energy_fraction(vec, 3).item() < 1e-5
    assert even_energy_fraction(rotor, 3).item() > 1.0 - 1e-5

    # A generic random multivector in Cl(3, 0) is NOT a versor.
    torch.manual_seed(0)
    rand_mv = torch.randn(512, 8)
    assert versor_residual(rand_mv, alg).mean().item() > 0.3


def test_commutator_ratio_distinguishes_commuting_and_anticommuting():
    alg = Algebra(3)
    e1 = torch.zeros(1, 8)
    e2 = torch.zeros(1, 8)
    e1[0, 0b001] = 1.0
    e2[0, 0b010] = 1.0
    # e1 commutes with itself, anticommutes with e2.
    assert commutator_ratio(e1, e1, alg).item() < 1e-5
    assert commutator_ratio(e1, e2, alg).item() > 1.0 - 1e-5


def test_3d_geometry_dual_axis_and_summary():
    # Build 3 tokens: e1 (vector), e2e3 (x-axis bivector), -e1e3 (y-axis bivector), e1e2 (z-axis bivector)
    emb = torch.zeros(4, 2, 8)
    emb[0, :, 0b001] = 1.0  # e1
    emb[1, :, 0b110] = 1.0  # e2 e3 -> +x dual axis
    emb[2, :, 0b101] = -1.0  # e3 e1 = -e1 e3 -> +y dual axis
    emb[3, :, 0b011] = 1.0  # e1 e2 -> +z dual axis

    geom = extract_3d_geometry(emb)
    assert geom["vector_3d"][0, 0].tolist() == [1.0, 0.0, 0.0]
    assert geom["bivector_axis_3d"][1, 0].tolist() == [1.0, 0.0, 0.0]
    assert geom["bivector_axis_3d"][2, 0].tolist() == [0.0, 1.0, 0.0]
    assert geom["bivector_axis_3d"][3, 0].tolist() == [0.0, 0.0, 1.0]

    ge = grade_energy(emb, 3)
    assert torch.allclose(ge.sum(dim=-1), torch.ones(4, 2))
    spec = head_grade_specialization(emb, 3)
    assert spec["profile"].shape == (2, 4)

    summary = summarize_token_embeddings(
        emb,
        ["e1", "rot_x", "rot_y", "rot_z"],
        n=3,
        groups={"vectors": [0], "rotors": [1, 2, 3]},
    )
    md = format_probe_markdown(summary)
    assert "rotors" in md and "Versor residual" in md


def test_probe_transformer_internals_geoglu_and_clifford_linear():
    data = make_sequence_task("oh_vector", train_size=32, val_size=16, test_size=16, num_ops=3, ood_ops=4, seed=0)
    for arm in ("dense-geoglu", "clifford-bladegelu", "dense-swiglu"):
        model = SequenceTransformer(
            arm=arm,
            vocab_size=data.vocab_size,
            num_classes=data.num_classes,
            max_len=data.ood_seq_len,
            d_model=32,
            layers=2,
            attn_heads=2,
            n=3,
        )
        probe = probe_transformer_internals(model, data.val.x, data.token_names, n=3, groups=data.token_groups)
        assert len(probe["layers"]) == 2
        md = format_internal_probe_markdown(probe, title=arm)
        assert "Layer 0" in md
        if arm == "dense-geoglu":
            assert "live_commutator_ratio" in probe["layers"][0]
            assert "u_by_token" in probe["layers"][0]
            assert "angles_3d" in probe["layers"][0]["u_by_token"]["geometry_3d"]

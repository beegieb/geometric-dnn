"""Vectorized in-process batched training of M independent models on a single GPU.

In Experiment 1 and Experiment 1b, each individual width-256 model uses only a few MB of VRAM and
is heavily Python/CUDA kernel-launch-bound. Packing M configs sharing (task, train_fraction, arm,
generators, embed_std, steps) along a leading ensemble axis turns M separate runs into batched
cuBLAS GEMMs and a single fused-style AdamW step, while preserving exact per-seed initialization,
per-seed data splits, per-seed random blocks, per-model (lr, wd), and dynamic compaction as models
early-stop or diverge.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F
from torch import Tensor

from . import modadd

BETA1 = 0.9
BETA2 = 0.98
EPS = 1e-8


def is_batchable(arm: str) -> bool:
    """Whether ``arm`` is supported by the vectorized ensemble trainer."""
    if arm in ("relu", "square", "gsquare", "scrambled", "xor-scrambled", "dense"):
        return True
    kind = arm.split("-")[0]
    return kind in ("lowrank", "twosided", "graded")


def recommended_batch_size(arm: str, generators: int, device: str) -> int:
    """Pick a safe ensemble batch size based on arm activation footprint and available GPU VRAM."""
    if not device.startswith("cuda"):
        return 1
    free_gb = 16.0
    if torch.cuda.is_available():
        free_bytes, _ = torch.cuda.mem_get_info()
        free_gb = free_bytes / (1024**3)
    width = modadd.dims(generators)[0]
    width_scale = max(1, width // 256)
    if arm == "scrambled":
        # einsum intermediate (M, B, S, S, S) is memory-heavy: ~95 MB/model at n=8, B=5760.
        base = 24 if free_gb >= 30 else 10
    elif arm == "xor-scrambled":
        base = 16 if free_gb >= 30 else 6
    elif arm.startswith("graded-"):
        terms = int(arm.split("-")[1])
        base = max(4, (40 if free_gb >= 30 else 16) // max(1, terms))
    else:
        base = 75 if free_gb >= 30 else 32
    return max(1, base // width_scale)


def _batched_apply_block(
    arm: str,
    h: Tensor,
    block_params: dict[str, Tensor],
    block_bufs: dict[str, Tensor],
    coords_blade: modadd.MatrixCoordinates | None,
    generators: int,
) -> Tensor:
    """Apply the block for all M models in parallel; ``h`` has shape (M, B, width)."""
    width, size = modadd.dims(generators)
    if arm == "relu":
        return F.relu(h)
    if arm == "square":
        return h.square()
    if arm == "gsquare":
        assert coords_blade is not None
        x = coords_blade.to_matrix(h)
        return coords_blade.from_matrix(x @ x) / math.sqrt(size)
    if arm == "scrambled":
        x = h.unflatten(-1, (size, size))
        return torch.einsum("mbik,mijk,mbkj->mbij", x, block_bufs["signs"], x).flatten(-2) / math.sqrt(size)
    if arm == "xor-scrambled":
        left = h.index_select(-1, block_bufs["xor"]).unflatten(-1, (width, width)) * block_bufs["signs"].unsqueeze(1)
        return (left @ h.unsqueeze(-1)).squeeze(-1) / size
    if arm == "dense":
        weight, bias = block_params["linear.weight"], block_params["bias"]
        return F.relu(torch.bmm(F.relu(h), weight.transpose(-1, -2)) + bias.unsqueeze(1))

    kind, *rest = arm.split("-")
    if kind == "lowrank":
        down, up, bias = block_params["linear.down"], block_params["linear.up"], block_params["bias"]
        return F.relu(torch.bmm(torch.bmm(F.relu(h), down), up) + bias.unsqueeze(1))
    if kind == "graded":
        assert coords_blade is not None
        left_p, right_p, out_p = block_params["left"], block_params["right"], block_params["out"]
        group = block_bufs["group"]  # (M, width)
        # Gather group weights per model: left_p (M, terms, G+1) -> (M, terms, width)
        terms = left_p.shape[1]
        idx = group.unsqueeze(1).expand(-1, terms, -1)
        left_w = (1.0 + left_p.gather(-1, idx)).unsqueeze(1)
        right_w = (1.0 + right_p.gather(-1, idx)).unsqueeze(1)
        out_w = (1.0 + out_p.gather(-1, idx)).unsqueeze(1)
        hu = h.unsqueeze(-2)  # (M, B, 1, width)
        prod = coords_blade.to_matrix(hu * left_w) @ coords_blade.to_matrix(hu * right_w)
        return (coords_blade.from_matrix(prod) * out_w).mean(-2) / math.sqrt(size)
    if kind == "twosided":
        basis_name = rest[1]
        left_p, right_p, bias = (
            block_params["linear.layer.left"],
            block_params["linear.layer.right"],
            block_params["bias"],
        )
        terms = left_p.shape[1]
        x_in = F.relu(h)
        if basis_name == "matrix":
            xm = x_in.unflatten(-1, (size, size))
        elif basis_name == "blade":
            assert coords_blade is not None
            xm = coords_blade.to_matrix(x_in)
        else:
            xm = torch.bmm(x_in, block_bufs["rows"]).unflatten(-1, (size, size))
        # Batched TwoSided: (M, 1, terms*size, size) @ (M, B, size, size) -> (M, B, size, size)
        l_mat = left_p.reshape(left_p.shape[0], 1, terms * size, size)
        r_mat = right_p.reshape(right_p.shape[0], 1, terms * size, size)
        ax = l_mat @ xm
        ax = ax.unflatten(-2, (terms, size)).transpose(-3, -2).flatten(-2)
        ym = ax @ r_mat
        if basis_name == "matrix":
            y = ym.flatten(-2)
        elif basis_name == "blade":
            assert coords_blade is not None
            y = coords_blade.from_matrix(ym)
        else:
            y = torch.bmm(ym.flatten(-2), block_bufs["rows"].transpose(-1, -2))
        return F.relu(y + bias.unsqueeze(1))
    raise ValueError(f"unsupported batched arm {arm!r}")


def _extract_block_params_and_bufs(
    nets: list[modadd.Net], arm: str, device: str
) -> tuple[list[Tensor], dict[str, Tensor], list[str]]:
    """Stack block parameters (requires_grad=True) and per-model buffers along dim 0."""
    param_names = [name for name, _ in nets[0].block.named_parameters()]
    params = [
        torch.stack([dict(n.block.named_parameters())[name].detach() for n in nets], dim=0).to(device).requires_grad_()
        for name in param_names
    ]
    bufs: dict[str, Tensor] = {}
    if arm == "scrambled":
        bufs["signs"] = torch.stack([n.block.signs.detach() for n in nets], dim=0).to(device)
    elif arm == "xor-scrambled":
        bufs["xor"] = nets[0].block.xor.detach().to(device)
        bufs["signs"] = torch.stack([n.block.signs.detach() for n in nets], dim=0).to(device)
    elif arm.startswith("graded-"):
        bufs["group"] = torch.stack([n.block.group.detach() for n in nets], dim=0).to(device)
    elif arm.startswith("twosided-") and arm.split("-")[2] == "random":
        bufs["rows"] = torch.stack([n.block.linear.coords.rows.detach() for n in nets], dim=0).to(device)
    return params, bufs, param_names


def _save_single_state_dict(
    save_to: Path,
    idx: int,
    template_net: modadd.Net,
    embed_a: Tensor,
    embed_b: Tensor,
    unembed: Tensor,
    block_params: list[Tensor],
    block_param_names: list[str],
    block_bufs: dict[str, Tensor],
    arm: str,
) -> None:
    """Reconstruct and atomically save the exact state_dict for model slice ``idx``."""
    sd = {k: v.detach().cpu().clone() for k, v in template_net.state_dict().items()}
    sd["embed_a.weight"] = embed_a[idx].detach().cpu().clone()
    sd["embed_b.weight"] = embed_b[idx].detach().cpu().clone()
    sd["unembed.weight"] = unembed[idx].detach().cpu().clone()
    for name, tensor in zip(block_param_names, block_params):
        sd[f"block.{name}"] = tensor[idx].detach().cpu().clone()
    if arm == "scrambled" or arm == "xor-scrambled":
        sd["block.signs"] = block_bufs["signs"][idx].detach().cpu().clone()
    elif arm.startswith("graded-") and arm.split("-")[2] == "random":
        sd["block.group"] = block_bufs["group"][idx].detach().cpu().clone()
    elif arm.startswith("twosided-") and arm.split("-")[2] == "random":
        sd["block.linear.coords.rows"] = block_bufs["rows"][idx].detach().cpu().clone()
    save_to.parent.mkdir(parents=True, exist_ok=True)
    tmp = save_to.with_suffix(".pt.tmp")
    torch.save(sd, tmp)
    tmp.replace(save_to)


def _adamw_step(
    params: list[Tensor],
    m_states: list[Tensor],
    v_states: list[Tensor],
    lrs: Tensor,
    wds: Tensor,
    step: int,
) -> None:
    """Exact decoupled AdamW step matching ``torch.optim.AdamW(betas=(0.9, 0.98), eps=1e-8)``."""
    bc1 = 1.0 - BETA1**step
    bc2 = 1.0 - BETA2**step
    sqrt_bc2 = math.sqrt(bc2)
    with torch.no_grad():
        for p, m, v in zip(params, m_states, v_states):
            g = p.grad
            if g is None:
                continue
            shape = (-1,) + (1,) * (p.ndim - 1)
            lr = lrs.view(shape)
            wd = wds.view(shape)
            p.mul_(1.0 - lr * wd)
            m.mul_(BETA1).add_(g, alpha=1.0 - BETA1)
            v.mul_(BETA2).addcmul_(g, g, value=1.0 - BETA2)
            step_size = lr / bc1
            denom = v.sqrt().div_(sqrt_bc2).add_(EPS)
            p.sub_(m.div(denom).mul_(step_size))
            p.grad = None


def run_batch(
    configs: list[modadd.Config],
    device: str,
    save_paths: list[Path | None] | None = None,
    on_complete: Callable[[modadd.Config, dict], None] | None = None,
    compile_model: bool = False,
) -> list[dict]:
    """Train M homogeneous configs simultaneously on ``device``.

    All configs must share ``(task, train_fraction, arm, generators, embed_std, steps)``.
    Returns result rows in the same order as ``configs``, matching ``modadd.run()``'s schema.
    """
    if not configs:
        return []
    first = configs[0]
    for cfg in configs[1:]:
        if (cfg.task, cfg.train_fraction, cfg.arm, cfg.generators, cfg.embed_std, cfg.steps) != (
            first.task,
            first.train_fraction,
            first.arm,
            first.generators,
            first.embed_std,
            first.steps,
        ):
            raise ValueError("all configs in run_batch must share task, train_fraction, arm, generators, embed_std, steps")
    if not is_batchable(first.arm):
        raise ValueError(f"arm {first.arm!r} is not supported by run_batch")

    if device.startswith("cuda"):
        torch.set_float32_matmul_precision("high")

    save_list: list[Path | None] = save_paths if save_paths is not None else [None] * len(configs)
    tokens = modadd.task(first.task).tokens

    # Build individual nets with exact per-seed init so initial weights & random buffers match modadd.run().
    nets: list[modadd.Net] = []
    for cfg in configs:
        torch.manual_seed(cfg.seed)
        nets.append(modadd.Net(cfg.arm, cfg.embed_std, cfg.generators, tokens, seed=cfg.seed))

    embed_a = torch.stack([n.embed_a.weight.detach() for n in nets], dim=0).to(device).requires_grad_()
    embed_b = torch.stack([n.embed_b.weight.detach() for n in nets], dim=0).to(device).requires_grad_()
    unembed = torch.stack([n.unembed.weight.detach() for n in nets], dim=0).to(device).requires_grad_()
    block_params, block_bufs, block_param_names = _extract_block_params_and_bufs(nets, first.arm, device)
    block_param_count = sum(p.numel() for p in nets[0].block.parameters())
    total_param_count = sum(p.numel() for p in nets[0].parameters())

    needs_blade_coords = (
        first.arm == "gsquare"
        or first.arm.startswith("graded-")
        or (first.arm.startswith("twosided-") and first.arm.split("-")[2] == "blade")
    )
    coords_blade = modadd.MatrixCoordinates("blade", first.generators).to(device) if needs_blade_coords else None

    # Cache splits by seed (e.g. 25 (lr, wd) configs on seed 1 share one split computation).
    split_cache: dict[int, dict[str, tuple[Tensor, Tensor, Tensor]]] = {}
    for cfg in configs:
        if cfg.seed not in split_cache:
            split_cache[cfg.seed] = modadd.split(cfg.train_fraction, cfg.task, seed=cfg.seed)
    data = {
        part: tuple(torch.stack([split_cache[cfg.seed][part][k] for cfg in configs], dim=0).to(device) for k in range(3))
        for part in ("train", "val", "test")
    }

    params = [embed_a, embed_b, unembed, *block_params]
    m_states = [torch.zeros_like(p) for p in params]
    v_states = [torch.zeros_like(p) for p in params]
    lrs = torch.tensor([cfg.lr for cfg in configs], dtype=torch.float32, device=device)
    wds = torch.tensor([cfg.wd for cfg in configs], dtype=torch.float32, device=device)

    def _forward(
        a_idx: Tensor,
        b_idx: Tensor,
        ea: Tensor,
        eb: Tensor,
        ue: Tensor,
        bparams: list[Tensor],
        bbufs: dict[str, Tensor],
    ) -> Tensor:
        m_cur = ea.shape[0]
        w_dim = ea.shape[-1]
        h = ea.reshape(m_cur * tokens, w_dim)[a_idx] + eb.reshape(m_cur * tokens, w_dim)[b_idx]
        bparam_map = dict(zip(block_param_names, bparams))
        h = _batched_apply_block(first.arm, h, bparam_map, bbufs, coords_blade, first.generators)
        return torch.bmm(h, ue.transpose(-1, -2))

    # Static compilation on the hot train forward only avoids Triton dynamic-shape bugs and
    # avoids compiling separate graphs for rare val/test eval passes.
    compiled_cache: dict[int, Callable] = {}

    def _train_forward(
        a_idx: Tensor,
        b_idx: Tensor,
        ea: Tensor,
        eb: Tensor,
        ue: Tensor,
        bparams: list[Tensor],
        bbufs: dict[str, Tensor],
    ) -> Tensor:
        if not compile_model:
            return _forward(a_idx, b_idx, ea, eb, ue, bparams, bbufs)
        m_cur = ea.shape[0]
        fn = compiled_cache.get(m_cur)
        if fn is None:
            fn = torch.compile(_forward, dynamic=False)
            compiled_cache[m_cur] = fn
        return fn(a_idx, b_idx, ea, eb, ue, bparams, bbufs)

    def _make_flat_indices(tensors_by_part: dict[str, tuple[Tensor, Tensor, Tensor]]) -> dict[str, tuple[Tensor, Tensor, Tensor]]:
        m_cur = tensors_by_part["train"][0].shape[0]
        offset = (torch.arange(m_cur, device=device) * tokens).unsqueeze(1)
        return {part: (a + offset, b + offset, y) for part, (a, b, y) in tensors_by_part.items()}

    flat_data = _make_flat_indices(data)

    # Per-model tracking indexed by original config position 0..len(configs)-1.
    m_total = len(configs)
    active_orig = list(range(m_total))
    finalized_orig = [False] * m_total
    reached: list[dict[str, int | None]] = [{"val": None, "test": None} for _ in range(m_total)]
    last_acc: list[dict[str, float]] = [{"train": 0.0, "val": 0.0, "test": 0.0} for _ in range(m_total)]
    curves: list[list] = [[] for _ in range(m_total)]
    streaks = [0] * m_total
    results: list[dict | None] = [None] * m_total

    start_wall = time.perf_counter()

    def _finalize(local_i: int, step_num: int, loss_val: float | None) -> None:
        orig_i = active_orig[local_i]
        if finalized_orig[orig_i]:
            return
        finalized_orig[orig_i] = True
        cfg = configs[orig_i]
        save_to = save_list[orig_i]
        if save_to is not None:
            _save_single_state_dict(
                save_to,
                local_i,
                nets[orig_i],
                params[0],
                params[1],
                params[2],
                params[3:],
                block_param_names,
                block_bufs,
                first.arm,
            )
        row = {
            **asdict(cfg),
            "block_params": block_param_count,
            "params": total_param_count,
            "steps_run": step_num,
            "to_99_val": reached[orig_i]["val"],
            "to_99_test": reached[orig_i]["test"],
            "train_acc": last_acc[orig_i]["train"],
            "val_acc": last_acc[orig_i]["val"],
            "test_acc": last_acc[orig_i]["test"],
            "final_loss": loss_val,
            "seconds": round(time.perf_counter() - start_wall, 1),
            "device": device,
            "curve": curves[orig_i],
        }
        results[orig_i] = row
        if on_complete is not None:
            on_complete(cfg, row)

    def _compact(keep_indices: list[int]) -> None:
        nonlocal params, m_states, v_states, lrs, wds, block_bufs, data, flat_data, active_orig
        idx_t = torch.tensor(keep_indices, dtype=torch.long, device=device)
        params = [p.detach().index_select(0, idx_t).requires_grad_() for p in params]
        m_states = [s.index_select(0, idx_t) for s in m_states]
        v_states = [s.index_select(0, idx_t) for s in v_states]
        lrs = lrs.index_select(0, idx_t)
        wds = wds.index_select(0, idx_t)
        block_bufs = {
            k: (v.index_select(0, idx_t) if k != "xor" else v)
            for k, v in block_bufs.items()
        }
        data = {
            part: tuple(t.index_select(0, idx_t) for t in tensors)
            for part, tensors in data.items()
        }
        flat_data = _make_flat_indices(data)
        active_orig = [active_orig[i] for i in keep_indices]

    losses = torch.full((m_total,), float("nan"), device=device)
    step = 0
    for step in range(1, first.steps + 1):
        if not active_orig:
            break
        a_tr, b_tr, y_tr = flat_data["train"]
        m_cur, b_cur = a_tr.shape
        train_logits = _train_forward(a_tr, b_tr, params[0], params[1], params[2], params[3:], block_bufs)
        losses = F.cross_entropy(
            train_logits.reshape(m_cur * b_cur, tokens), y_tr.reshape(m_cur * b_cur), reduction="none"
        ).view(m_cur, b_cur).mean(dim=1)
        losses.sum().backward()
        _adamw_step(params, m_states, v_states, lrs, wds, step)

        if step % modadd.EVAL_EVERY:
            continue

        finite_mask = torch.isfinite(losses).tolist()
        loss_vals = losses.detach().tolist()
        with torch.no_grad():
            tr_acc = (train_logits.detach().argmax(-1) == y_tr).float().mean(dim=1).tolist()
            a_va, b_va, y_va = flat_data["val"]
            va_logits = _forward(a_va, b_va, params[0], params[1], params[2], params[3:], block_bufs)
            va_acc = (va_logits.argmax(-1) == y_va).float().mean(dim=1).tolist()
            a_te, b_te, y_te = flat_data["test"]
            te_logits = _forward(a_te, b_te, params[0], params[1], params[2], params[3:], block_bufs)
            te_acc = (te_logits.argmax(-1) == y_te).float().mean(dim=1).tolist()

        keep: list[int] = []
        any_diverged = False
        for local_i, orig_i in enumerate(active_orig):
            if finalized_orig[orig_i]:
                continue
            if not finite_mask[local_i]:
                last_acc[orig_i] = {"train": 0.0, "val": 0.0, "test": 0.0}
                _finalize(local_i, step, None)
                any_diverged = True
                continue
            acc_map = {"train": tr_acc[local_i], "val": va_acc[local_i], "test": te_acc[local_i]}
            last_acc[orig_i] = acc_map
            curves[orig_i].append(
                [step, round(loss_vals[local_i], 5), *(round(acc_map[k], 4) for k in ("train", "val", "test"))]
            )
            for part_name in ("val", "test"):
                if reached[orig_i][part_name] is None and acc_map[part_name] >= modadd.TARGET:
                    reached[orig_i][part_name] = step
            streaks[orig_i] = streaks[orig_i] + 1 if acc_map["val"] >= modadd.TARGET else 0
            if streaks[orig_i] >= modadd.STOP_HOLD:
                _finalize(local_i, step, loss_vals[local_i])
                lrs[local_i] = 0.0
            else:
                keep.append(local_i)

        if not keep:
            active_orig = []
            break
        # Under static torch.compile, compact only on NaN or once at least half the batch is done
        # so we trigger at most ~2-3 recompilations instead of recompiling on every single exit.
        should_compact = (
            len(keep) < len(active_orig)
            and (not compile_model or any_diverged or len(keep) <= max(1, len(active_orig) // 2))
        )
        if should_compact:
            _compact(keep)

    if active_orig:
        loss_vals = losses.detach().tolist()
        finite_mask = torch.isfinite(losses).tolist()
        for local_i, orig_i in enumerate(active_orig):
            if finalized_orig[orig_i]:
                continue
            val = loss_vals[local_i] if finite_mask[local_i] else None
            _finalize(local_i, step, val)

    return [row for row in results if row is not None]

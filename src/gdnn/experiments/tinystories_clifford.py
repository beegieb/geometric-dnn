"""Phase 2B: Multi-head Clifford Nano-LM on TinyStories (unstructured natural language).

Streams TinyStoriesV2-GPT4 directly from HuggingFace (zero extra pip dependencies), builds a
deterministic word+punctuation vocabulary (so every token ID is a complete, interpretable English
word), and trains iso-parameter ~3M-param causal Nano-LMs comparing:
    dense-gelu          standard Linear -> GELU -> Linear
    dense-swiglu        standard Linear -> SiLU(u) * v -> Linear
    dense-geoglu        Linear -> head-wise Cl(3, 0) geometric product u * v -> Linear
    dense-sandwich      Linear -> head-wise normalised sandwich u_hat * v * reverse(u_hat) -> Linear
    scrambled-geoglu    Linear -> matched non-associative scrambled product -> Linear

Tracks:
- Validation loss & perplexity vs. tokens seen (sample-efficiency curve)
- Wall-clock training speed & tokens/sec
- Qualitative generated story samples from fixed prompts
- Clifford-native linguistic probes across 9 English POS/semantic word groups (characters, objects,
  motion_verbs, emotion_adj, size_color_adj, spatial_preps, negation_logic, temporal_conj, pronouns)
  and 12 canonical English antonym/analogy pairs in Cl(3, 0) 3D space.

Example (Colab CUDA):
    python3 -m gdnn.experiments.tinystories_clifford --arms dense-gelu,dense-swiglu,dense-geoglu,dense-sandwich,scrambled-geoglu --steps 3000 --seeds 1,2 --out-dir results/phase2_tinystories
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import time
import urllib.request
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..algebra import pick_device
from ..probes import (
    format_internal_probe_markdown,
    probe_transformer_internals,
)
from .seq_clifford import RMSNorm, TransformerBlock, count_params

TINYSTORIES_TRAIN_URL = (
    "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt"
)
TINYSTORIES_VAL_URL = (
    "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt"
)

TS_ARMS = (
    "dense-gelu",
    "dense-swiglu",
    "dense-geoglu",
    "dense-sandwich",
    "scrambled-geoglu",
)

SPECIAL_TOKENS = ("<PAD>", "<UNK>", "<EOS>")
EOT_MARKER = "<|endoftext|>"

# Curated semantic / POS word groups present in TinyStories for interpretability probing.
LINGUISTIC_GROUPS: dict[str, tuple[str, ...]] = {
    "characters": ("girl", "boy", "dog", "cat", "mom", "dad", "bird", "bear", "frog", "king", "princess", "rabbit"),
    "objects": ("ball", "box", "tree", "house", "car", "cake", "book", "hat", "toy", "bed", "door", "park"),
    "motion_verbs": ("ran", "walked", "jumped", "flew", "climbed", "played", "danced", "pushed", "pulled", "swam"),
    "emotion_adj": ("happy", "sad", "angry", "scared", "excited", "kind", "brave", "tired", "hungry", "glad"),
    "size_color_adj": ("big", "small", "little", "tall", "short", "red", "blue", "green", "yellow", "shiny"),
    "spatial_preps": ("in", "on", "under", "over", "into", "out", "up", "down", "near", "behind", "inside", "outside"),
    "negation_logic": ("not", "no", "never", "nothing", "nobody", "without"),
    "temporal_conj": ("and", "but", "because", "before", "after", "then", "when", "while", "until", "so"),
    "pronouns": ("he", "she", "it", "they", "we", "you", "i", "him", "her", "them"),
}

ANTONYM_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("big", "small", "size"),
    ("happy", "sad", "emotion"),
    ("up", "down", "vertical"),
    ("in", "out", "containment"),
    ("inside", "outside", "containment"),
    ("over", "under", "vertical"),
    ("before", "after", "temporal"),
    ("boy", "girl", "gender"),
    ("mom", "dad", "gender"),
    ("he", "she", "gender"),
    ("day", "night", "time"),
    ("hot", "cold", "temp"),
)

SAMPLE_PROMPTS = (
    "Once upon a time , there was a little girl named Lily .",
    "One day , a big dog found a shiny red ball in the park .",
    "Tom was very sad because he lost his favorite toy .",
)


# ---------------------------------------------------------------------------
# Streaming download & word+punctuation tokenizer (zero external deps)
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|[0-9]+|[.,!?;:\-\"()]")


def tokenize_story(text: str) -> list[str]:
    """Splits a story into lowercase words and standalone punctuation tokens."""
    return [m.group(0).lower() for m in _TOKEN_RE.finditer(text)]


def _stream_download_prefix(url: str, dest: Path, max_bytes: int) -> Path:
    """Streams the first ``max_bytes`` of a UTF-8 text file from ``url`` into ``dest``."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= int(max_bytes * 0.9):
        return dest
    req = urllib.request.Request(url, headers={"Range": f"bytes=0-{max_bytes - 1}"})
    tmp = dest.with_suffix(".tmp")
    written = 0
    with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as f:
        while written < max_bytes:
            chunk = resp.read(min(1 << 20, max_bytes - written))
            if not chunk:
                break
            f.write(chunk)
            written += len(chunk)
    tmp.replace(dest)
    return dest


def _split_complete_stories(raw_text: str) -> list[str]:
    """Splits on ``<|endoftext|>`` and drops any truncated trailing fragment."""
    parts = raw_text.split(EOT_MARKER)
    # Drop last element if it wasn't terminated by <|endoftext|> (due to byte prefix slicing).
    stories = parts[:-1] if len(parts) > 1 else parts
    return [s.strip() for s in stories if len(s.strip()) > 20]


@dataclass
class WordVocab:
    itos: list[str]
    stoi: dict[str, int]
    pad_id: int
    unk_id: int
    eos_id: int

    def encode_story(self, text: str) -> list[int]:
        return [self.stoi.get(tok, self.unk_id) for tok in tokenize_story(text)] + [self.eos_id]

    def decode(self, ids: list[int]) -> str:
        return " ".join(self.itos[i] if 0 <= i < len(self.itos) else "<UNK>" for i in ids)

    def groups_indices(self) -> dict[str, list[int]]:
        out: dict[str, list[int]] = {}
        for gname, words in LINGUISTIC_GROUPS.items():
            ids = [self.stoi[w] for w in words if w in self.stoi]
            if ids:
                out[gname] = ids
        return out


@dataclass
class TinyStoriesCorpus:
    vocab: WordVocab
    train_ids: np.ndarray  # 1D uint16/int32 flat token stream
    val_ids: np.ndarray
    train_stories: int
    val_stories: int
    unk_rate_train: float
    unk_rate_val: float


def build_corpus_from_texts(
    train_texts: list[str],
    val_texts: list[str],
    vocab_size: int = 2048,
) -> TinyStoriesCorpus:
    """Builds a deterministic vocab strictly from ``train_texts`` and encodes flat token streams."""
    counts: Counter[str] = Counter()
    train_tok_lists: list[list[str]] = []
    for s in train_texts:
        toks = tokenize_story(s)
        if toks:
            train_tok_lists.append(toks)
            counts.update(toks)

    most_common = [w for w, _ in counts.most_common(vocab_size - len(SPECIAL_TOKENS))]
    itos = list(SPECIAL_TOKENS) + most_common
    stoi = {w: i for i, w in enumerate(itos)}
    vocab = WordVocab(itos=itos, stoi=stoi, pad_id=0, unk_id=1, eos_id=2)

    def _encode_all(tok_lists: list[list[str]]) -> tuple[np.ndarray, float]:
        flat: list[int] = []
        unk_cnt = 0
        tot_cnt = 0
        for toks in tok_lists:
            for w in toks:
                tid = stoi.get(w, vocab.unk_id)
                flat.append(tid)
                tot_cnt += 1
                if tid == vocab.unk_id:
                    unk_cnt += 1
            flat.append(vocab.eos_id)
        arr = np.array(flat, dtype=np.int32)
        return arr, unk_cnt / max(tot_cnt, 1)

    val_tok_lists = [toks for s in val_texts if (toks := tokenize_story(s))]
    tr_ids, tr_unk = _encode_all(train_tok_lists)
    va_ids, va_unk = _encode_all(val_tok_lists)
    return TinyStoriesCorpus(
        vocab=vocab,
        train_ids=tr_ids,
        val_ids=va_ids,
        train_stories=len(train_tok_lists),
        val_stories=len(val_tok_lists),
        unk_rate_train=tr_unk,
        unk_rate_val=va_unk,
    )


def load_tinystories(
    cache_dir: Path,
    train_mb: int = 50,
    val_mb: int = 4,
    vocab_size: int = 2048,
) -> TinyStoriesCorpus:
    """Downloads/caches TinyStoriesV2 slices and encodes a deterministic word-level corpus."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_npz = cache_dir / f"tinystories_v2_tr{train_mb}m_va{val_mb}m_v{vocab_size}.npz"
    cache_vocab = cache_dir / f"tinystories_v2_tr{train_mb}m_va{val_mb}m_v{vocab_size}_vocab.json"

    if cache_npz.exists() and cache_vocab.exists():
        meta = json.loads(cache_vocab.read_text())
        itos = meta["itos"]
        vocab = WordVocab(itos=itos, stoi={w: i for i, w in enumerate(itos)}, pad_id=0, unk_id=1, eos_id=2)
        npz = np.load(cache_npz)
        return TinyStoriesCorpus(
            vocab=vocab,
            train_ids=npz["train_ids"],
            val_ids=npz["val_ids"],
            train_stories=meta["train_stories"],
            val_stories=meta["val_stories"],
            unk_rate_train=meta["unk_rate_train"],
            unk_rate_val=meta["unk_rate_val"],
        )

    tr_file = _stream_download_prefix(TINYSTORIES_TRAIN_URL, cache_dir / f"train_{train_mb}m.txt", train_mb * (1 << 20))
    va_file = _stream_download_prefix(TINYSTORIES_VAL_URL, cache_dir / f"val_{val_mb}m.txt", val_mb * (1 << 20))

    tr_stories = _split_complete_stories(tr_file.read_text(encoding="utf-8", errors="ignore"))
    va_stories = _split_complete_stories(va_file.read_text(encoding="utf-8", errors="ignore"))
    corpus = build_corpus_from_texts(tr_stories, va_stories, vocab_size=vocab_size)

    np.savez(cache_npz, train_ids=corpus.train_ids, val_ids=corpus.val_ids)
    cache_vocab.write_text(
        json.dumps(
            {
                "itos": corpus.vocab.itos,
                "train_stories": corpus.train_stories,
                "val_stories": corpus.val_stories,
                "unk_rate_train": corpus.unk_rate_train,
                "unk_rate_val": corpus.unk_rate_val,
            }
        )
    )
    return corpus


# ---------------------------------------------------------------------------
# ~3M-param Weight-Tied Causal Nano-LM
# ---------------------------------------------------------------------------

class NanoLM(nn.Module):
    """Weight-tied causal language model with interchangeable Clifford / dense FFNs and attention."""

    def __init__(
        self,
        arm: str,
        vocab_size: int = 2048,
        context_len: int = 256,
        d_model: int = 192,
        layers: int = 6,
        attn_heads: int = 6,
        n: int = 3,
        ffn_mult: int = 4,
        seed: int = 0,
        q: int = 0,
        attn_mode: str | None = None,
        attn_use_rotor_pos: bool = False,
        attn_metric_score: bool = False,
        drop_abs_pos: bool = False,
    ):
        super().__init__()
        dim = 1 << n
        if d_model % dim != 0:
            raise ValueError(f"d_model={d_model} must be divisible by 2**n={dim}")
        self.arm = arm
        self.d_model = d_model
        self.n = n
        self.q = q
        self.dim = dim
        self.heads = d_model // dim
        self.context_len = context_len
        self.attn_mode = attn_mode
        self.attn_use_rotor_pos = attn_use_rotor_pos

        base_d_ff = ffn_mult * d_model
        target_ffn_params = 2 * d_model * base_d_ff + base_d_ff + d_model

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        if drop_abs_pos:
            self.pos_emb: nn.Embedding | None = None
        else:
            self.pos_emb = nn.Embedding(context_len, d_model)
            nn.init.normal_(self.pos_emb.weight, std=0.02)

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    arm=arm,
                    d_model=d_model,
                    attn_heads=attn_heads,
                    n=n,
                    target_ffn_params=target_ffn_params,
                    seed=seed + 197 * i,
                    q=q,
                    attn_mode=attn_mode,
                    attn_use_rotor_pos=attn_use_rotor_pos,
                    attn_metric_score=attn_metric_score,
                    attn_rope_base=10000.0,
                )
                for i in range(layers)
            ]
        )
        self.final_norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # weight tying

    def token_multivectors(self) -> Tensor:
        return self.tok_emb.weight.detach().reshape(-1, self.heads, self.dim)

    def forward(self, tokens: Tensor) -> Tensor:
        _, t = tokens.shape
        x = self.tok_emb(tokens)
        if self.pos_emb is not None:
            pos = torch.arange(t, device=tokens.device)
            x = x + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.final_norm(x))

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 60,
        temperature: float = 0.8,
        top_k: int = 40,
        eos_id: int = 2,
        seed: int = 0,
    ) -> list[int]:
        self.eval()
        device = next(self.parameters()).device
        gen = torch.Generator(device=device).manual_seed(seed)
        seq = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        for _ in range(max_new_tokens):
            ctx = seq[:, -self.context_len :]
            logits = self(ctx)[:, -1, :].float() / max(temperature, 1e-4)
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1, generator=gen)
            seq = torch.cat([seq, nxt], dim=-1)
            if int(nxt.item()) == eos_id:
                break
        return seq[0].cpu().tolist()


# ---------------------------------------------------------------------------
# Mixed-Precision Trainer & Linguistic 3D Probes
# ---------------------------------------------------------------------------

def _sample_lm_batch(stream: Tensor, batch_size: int, context_len: int, gen: torch.Generator) -> tuple[Tensor, Tensor]:
    max_start = len(stream) - context_len - 1
    starts = torch.randint(0, max_start, (batch_size,), generator=gen, device=stream.device)
    offsets = torch.arange(context_len + 1, device=stream.device)
    chunks = stream[starts[:, None] + offsets[None, :]]  # (B, T+1)
    return chunks[:, :-1], chunks[:, 1:]


@torch.no_grad()
def eval_val_loss(
    model: nn.Module,
    val_stream: Tensor,
    batch_size: int,
    context_len: int,
    eval_batches: int,
    amp_dtype: torch.dtype | None,
) -> float:
    model.eval()
    device = val_stream.device
    # Deterministic evenly spaced validation chunks so every step/arm evaluates the exact same tokens!
    stride = max(1, (len(val_stream) - context_len - 1) // (eval_batches * batch_size))
    offsets = torch.arange(context_len + 1, device=device)
    total_loss = 0.0
    total_count = 0
    for b in range(eval_batches):
        starts = torch.arange(b * batch_size, (b + 1) * batch_size, device=device) * stride
        starts = starts.clamp_max(len(val_stream) - context_len - 2)
        chunks = val_stream[starts[:, None] + offsets[None, :]]
        x, y = chunks[:, :-1], chunks[:, 1:]
        if amp_dtype is not None:
            with torch.amp.autocast(device.type, dtype=amp_dtype):
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        else:
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        total_loss += float(loss.item())
        total_count += 1
    return total_loss / max(total_count, 1)


@dataclass
class LMRunResult:
    arm: str
    n: int
    q: int
    d_model: int
    layers: int
    context_len: int
    steps: int
    tokens_seen: int
    seed: int
    lr: float
    wd: float
    total_params: int
    ffn_params: int
    ffn_hidden_width: int
    best_step: int
    best_val_loss: float
    best_val_ppl: float
    final_val_loss: float
    final_val_ppl: float
    toks_per_sec: float
    elapsed_sec: float
    curve: list[dict]
    samples: list[str]
    attn_mode: str | None = None


def train_lm_one(
    corpus: TinyStoriesCorpus,
    arm: str,
    n: int = 3,
    d_model: int = 192,
    layers: int = 6,
    attn_heads: int = 6,
    context_len: int = 256,
    steps: int = 3000,
    batch_size: int = 64,
    lr: float = 1e-3,
    wd: float = 0.1,
    warmup_steps: int = 150,
    eval_every: int = 250,
    eval_batches: int = 16,
    seed: int = 1,
    device: str | None = None,
    use_compile: bool = False,
    return_model: bool = False,
    q: int = 0,
    attn_mode: str | None = None,
    attn_use_rotor_pos: bool = False,
    attn_metric_score: bool = False,
    drop_abs_pos: bool = False,
) -> LMRunResult | tuple[LMRunResult, NanoLM]:
    dev = torch.device(device or pick_device())
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Use bf16 on Ampere/Ada+ CUDA, fp16 on T4 CUDA, fp32 on MPS/CPU.
    amp_dtype: torch.dtype | None = None
    use_scaler = False
    if dev.type == "cuda":
        if torch.cuda.is_bf16_supported():
            amp_dtype = torch.bfloat16
        else:
            amp_dtype = torch.float16
            use_scaler = True

    model = NanoLM(
        arm=arm,
        vocab_size=len(corpus.vocab.itos),
        context_len=context_len,
        d_model=d_model,
        layers=layers,
        attn_heads=attn_heads,
        n=n,
        seed=seed,
        q=q,
        attn_mode=attn_mode,
        attn_use_rotor_pos=attn_use_rotor_pos,
        attn_metric_score=attn_metric_score,
        drop_abs_pos=drop_abs_pos,
    ).to(dev)
    pinfo = count_params(model)
    if use_compile and dev.type == "cuda":
        # Clear Dynamo cache between distinct model specs so multi-arm sweeps never hit recompile_limit.
        torch._dynamo.reset()
        train_model: nn.Module = torch.compile(model)
    else:
        train_model = model

    tr_stream = torch.from_numpy(corpus.train_ids.astype(np.int64)).to(dev)
    va_stream = torch.from_numpy(corpus.val_ids.astype(np.int64)).to(dev)

    # Weight decay only on >= 2D weight tensors (standard GPT/LLaMA AdamW practice).
    decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_params = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": wd}, {"params": nodecay_params, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.95),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    gen = torch.Generator(device=dev).manual_seed(seed + 12345)

    def _lr_at(step: int) -> float:
        if step <= warmup_steps:
            return lr * step / max(warmup_steps, 1)
        prog = (step - warmup_steps) / max(steps - warmup_steps, 1)
        return lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    toks_per_step = batch_size * context_len
    curve: list[dict] = []
    best_val_loss = float("inf")
    best_step = 0
    best_state: dict[str, Tensor] | None = None

    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        cur_lr = _lr_at(step)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        train_model.train()
        x, y = _sample_lm_batch(tr_stream, batch_size, context_len, gen)
        opt.zero_grad(set_to_none=True)

        if amp_dtype is not None:
            with torch.amp.autocast(dev.type, dtype=amp_dtype):
                logits = train_model(x)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            logits = train_model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if step % eval_every == 0 or step == steps:
            v_loss = eval_val_loss(train_model, va_stream, batch_size, context_len, eval_batches, amp_dtype)
            v_ppl = math.exp(min(v_loss, 20.0))
            elapsed_now = time.perf_counter() - t0
            curve.append(
                {
                    "step": step,
                    "tokens_seen": step * toks_per_step,
                    "val_loss": round(v_loss, 4),
                    "val_ppl": round(v_ppl, 2),
                    "elapsed_sec": round(elapsed_now, 1),
                }
            )
            if v_loss < best_val_loss:
                best_val_loss = v_loss
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"  [{arm:16s} s={seed} step={step:4d}/{steps}] "
                f"toks={step * toks_per_step / 1e6:5.1f}M val_loss={v_loss:.4f} ppl={v_ppl:6.2f} ({elapsed_now:.1f}s)",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    final_val_loss = curve[-1]["val_loss"]
    final_val_ppl = curve[-1]["val_ppl"]
    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})

    samples = []
    for pidx, prompt in enumerate(SAMPLE_PROMPTS):
        p_ids = [corpus.vocab.stoi.get(w, corpus.vocab.unk_id) for w in tokenize_story(prompt)]
        out_ids = model.generate(p_ids, max_new_tokens=50, temperature=0.8, top_k=40, eos_id=corpus.vocab.eos_id, seed=seed + pidx)
        samples.append(corpus.vocab.decode(out_ids))

    res = LMRunResult(
        arm=arm,
        n=n,
        q=q,
        d_model=d_model,
        layers=layers,
        context_len=context_len,
        steps=steps,
        tokens_seen=steps * toks_per_step,
        seed=seed,
        lr=lr,
        wd=wd,
        total_params=pinfo["total"],
        ffn_params=pinfo["ffn"],
        ffn_hidden_width=pinfo["ffn_hidden_width"],
        best_step=best_step,
        best_val_loss=round(best_val_loss, 4),
        best_val_ppl=round(math.exp(min(best_val_loss, 20.0)), 2),
        final_val_loss=final_val_loss,
        final_val_ppl=final_val_ppl,
        toks_per_sec=round(steps * toks_per_step / max(elapsed, 1e-6), 1),
        elapsed_sec=round(elapsed, 1),
        curve=curve,
        samples=samples,
        attn_mode=attn_mode,
    )
    if return_model:
        return res, model
    return res


def probe_tinystories_linguistics(
    model: NanoLM,
    corpus: TinyStoriesCorpus,
    context_len: int = 128,
    num_chunks: int = 32,
) -> dict:
    """Probes learned English POS grade spectra and 3D antonym geometry on TinyStories val chunks."""
    dev = next(model.parameters()).device
    val = corpus.val_ids
    stride = max(1, (len(val) - context_len - 1) // num_chunks)
    chunks = np.stack([val[i * stride : i * stride + context_len] for i in range(num_chunks)], axis=0)
    toks_t = torch.from_numpy(chunks.astype(np.int64)).to(dev)

    groups = corpus.vocab.groups_indices()
    full_probe = probe_transformer_internals(model, toks_t, corpus.vocab.itos, n=model.n, groups=groups, q=model.q)

    # Extract lightweight curated subset of words (for clean JSON + 3D HTML viewer without saving 2048x64x3!).
    curated_words = sorted(
        {w for ws in LINGUISTIC_GROUPS.values() for w in ws}
        | {w for a, b, _ in ANTONYM_PAIRS for w in (a, b)}
    )
    curated_ids = [corpus.vocab.stoi[w] for w in curated_words if w in corpus.vocab.stoi]
    curated_names = [corpus.vocab.itos[i] for i in curated_ids]
    id_map = {w: idx for idx, w in enumerate(curated_names)}

    def _slim_sub(sub: dict, max_heads: int = 16) -> dict:
        out = {
            "global": sub["global"],
            "groups": sub["groups"],
            "tokens": [sub["tokens"][i] for i in curated_ids],
        }
        if "geometry_3d" in sub:
            vec = np.array(sub["geometry_3d"]["vector_3d"], dtype=np.float32)[curated_ids]  # (K, H, 3)
            biv = np.array(sub["geometry_3d"]["bivector_axis_3d"], dtype=np.float32)[curated_ids]
            # Rank heads by combined energy on curated words.
            energy = (np.linalg.norm(vec, axis=-1) + np.linalg.norm(biv, axis=-1)).mean(axis=0)
            keep = np.argsort(-energy)[: min(max_heads, len(energy))].tolist()
            out["heads_summary"] = [sub["heads_summary"][h] for h in keep]
            out["geometry_3d"] = {
                "vector_3d": np.round(vec[:, keep, :], 4).tolist(),
                "bivector_axis_3d": np.round(biv[:, keep, :], 4).tolist(),
            }
            # Compute norm-weighted mean angle across all heads for each antonym pair (centered).
            pair_angles = {}
            for space_name, arr in (("vector_3d", vec), ("bivector_axis_3d", biv)):
                c = arr - arr.mean(axis=0, keepdims=True)
                p_out = {}
                for a, b, cat in ANTONYM_PAIRS:
                    if a in id_map and b in id_map:
                        va, vb = c[id_map[a]], c[id_map[b]]  # (H, 3)
                        na, nb = np.linalg.norm(va, axis=-1), np.linalg.norm(vb, axis=-1)
                        w = na * nb
                        cos = np.clip((va * vb).sum(-1) / np.maximum(w, 1e-8), -1.0, 1.0)
                        deg = float((np.degrees(np.arccos(cos)) * w).sum() / np.maximum(w.sum(), 1e-8))
                        p_out[f"{a}↔{b}"] = round(deg, 1)
                pair_angles[space_name] = p_out
            out["antonym_angles"] = pair_angles
        return out

    slim_layers = []
    for layer in full_probe["layers"]:
        nl = {k: v for k, v in layer.items() if k not in ("u_by_token", "v_by_token", "u_static", "v_static", "h_by_token", "residual_by_token")}
        for key in ("u_by_token", "v_by_token", "u_static", "v_static", "residual_by_token"):
            if key in layer:
                nl[key] = _slim_sub(layer[key])
        slim_layers.append(nl)

    return {
        "n": model.n,
        "p": model.n - model.q,
        "q": model.q,
        "curated_tokens": curated_names,
        "random_versor_baseline": full_probe["random_versor_baseline"],
        "random_commutator_baseline": full_probe["random_commutator_baseline"],
        "embedding_probe": _slim_sub(full_probe["embedding_probe"]),
        "layers": slim_layers,
    }


def format_tinystories_report(rows: list[dict], arms: list[str], corpus: TinyStoriesCorpus) -> str:
    by_arm: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_arm[r["arm"]].append(r)

    def _ms(vals: list[float], fmt: str = ".4f") -> str:
        if not vals:
            return "—"
        if len(vals) == 1:
            return f"{vals[0]:{fmt}}"
        return f"{statistics.mean(vals):{fmt}}±{statistics.stdev(vals):{fmt}}"

    has_attn = any(r.get("attn_mode") is not None for r in rows)
    has_spacetime = any(r.get("q", 0) > 0 for r in rows)
    if has_attn:
        title = "# Phase 4B: TinyStories Clifford Attention Nano-LM Results"
    elif has_spacetime:
        title = "# Phase 3B: TinyStories Spacetime Nano-LM Results"
    else:
        title = "# Phase 2B: TinyStories Nano-LM Results"
    lines = [
        title,
        "",
        f"- Corpus: `{corpus.train_stories:,}` train stories (`{len(corpus.train_ids) / 1e6:.2f}M` tokens, UNK `{corpus.unk_rate_train:.2%}`), "
        f"`{corpus.val_stories:,}` val stories (`{len(corpus.val_ids) / 1e6:.2f}M` tokens, UNK `{corpus.unk_rate_val:.2%}`), vocab `{len(corpus.vocab.itos):,}`",
        "",
        "## Summary (mean ± std across seeds)",
        "| Arm | Params (FFN) | Best Val Loss | Best Val PPL | Final Val PPL | Tok/s | Time (s) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in arms:
        rs = by_arm.get(arm, [])
        if not rs:
            continue
        p = f"{rs[0]['total_params']:,} ({rs[0]['ffn_params']:,})"
        lines.append(
            f"| `{arm}` | {p} | {_ms([r['best_val_loss'] for r in rs], '.4f')} | "
            f"**{_ms([r['best_val_ppl'] for r in rs], '.2f')}** | "
            f"{_ms([r['final_val_ppl'] for r in rs], '.2f')} | "
            f"{statistics.mean(r['toks_per_sec'] for r in rs):,.0f} | "
            f"{statistics.mean(r['elapsed_sec'] for r in rs):.1f} |"
        )

    # Tokens-seen learning curve table (mean val PPL at shared checkpoints)
    checkpoints = sorted({pt["tokens_seen"] for r in rows for pt in r["curve"]})
    if checkpoints:
        # Pick up to 6 evenly spaced checkpoints for clean readability
        if len(checkpoints) > 6:
            idx = np.linspace(0, len(checkpoints) - 1, 6).round().astype(int)
            checkpoints = [checkpoints[i] for i in idx]
        hdr = " | ".join(f"{t / 1e6:.1f}M" for t in checkpoints)
        sep = " | ".join(["---:"] * len(checkpoints))
        lines += [
            "",
            "## Sample-Efficiency Curve: Val Perplexity vs. Tokens Seen",
            f"| Arm | {hdr} |",
            f"| :--- | {sep} |",
        ]
        for arm in arms:
            rs = by_arm.get(arm, [])
            if not rs:
                continue
            cols = []
            for t in checkpoints:
                vals = [pt["val_ppl"] for r in rs for pt in r["curve"] if pt["tokens_seen"] == t]
                cols.append(_ms(vals, ".2f"))
            lines.append(f"| `{arm}` | {' | '.join(cols)} |")

    # Sample generated stories from seed 1 (first run per arm)
    lines += ["", "## Generated Story Samples (first seed per arm)"]
    for arm in arms:
        rs = by_arm.get(arm, [])
        if not rs:
            continue
        lines.append(f"### `{arm}` (val PPL `{rs[0]['best_val_ppl']:.2f}`)")
        for s in rs[0]["samples"][:2]:
            lines.append(f"> {s}")
            lines.append("")
    return "\n".join(lines) + "\n"


def format_linguistic_probe_md(probes: dict[str, dict]) -> str:
    lines = ["# TinyStories Linguistic Clifford Probes", ""]
    for arm, probe in probes.items():
        lines.append(format_internal_probe_markdown(probe, title=f"TinyStories Probe: `{arm}`"))
        # Add concise antonym angle summary from Layer 1 u/v or tok_emb
        lines.append(f"### Antonym 3D Angles (`{arm}`)")
        for label, sub in [("tok_emb", probe["embedding_probe"])] + [
            (f"L{L['layer']}.v_by_token", L["v_by_token"]) for L in probe["layers"][:2] if "v_by_token" in L
        ]:
            aa = sub.get("antonym_angles", {})
            for sp in ("vector_3d", "bivector_axis_3d"):
                if sp in aa:
                    pairs = ", ".join(f"{k}: {v}°" for k, v in list(aa[sp].items())[:8])
                    lines.append(f"- `{label}` `{sp}`: {pairs}")
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2B Clifford Nano-LM on TinyStories")
    parser.add_argument("--arms", default=",".join(TS_ARMS))
    parser.add_argument(
        "--specs",
        default=None,
        help="Optional comma-separated arm@p,q specs (e.g. 'dense-swiglu@3,0,dense-geoglu@4,0,dense-geoglu@3,1,dense-geoglu@1,3')",
    )
    parser.add_argument("--n", type=int, default=3)
    parser.add_argument("--q", type=int, default=0)
    parser.add_argument("--d-model", type=int, default=192)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--attn-heads", type=int, default=6)
    parser.add_argument("--context-len", type=int, default=256)
    parser.add_argument("--vocab-size", type=int, default=2048)
    parser.add_argument("--train-mb", type=int, default=50)
    parser.add_argument("--val-mb", type=int, default=4)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--wd", type=float, default=0.1)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--seeds", default="1,2")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--device", default=None)
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/gdnn_tinystories"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/phase2_tinystories"))
    args = parser.parse_args()

    if args.specs:
        # Parse explicit (label, ffn_arm, n, q, attn_mode, use_rotor_pos) entries.
        # Supports both `arm@p:q` and `attn+arm@p:q` (e.g. `geo+dense-swiglu@3:1`, `geo-rope+dense-geoglu@3:1`).
        run_specs: list[tuple[str, str, int, int, str | None, bool]] = []
        for item in args.specs.split(","):
            item = item.strip()
            if not item:
                continue
            if "@" in item:
                head_part, sig_part = item.split("@", 1)
                p_str, q_str = sig_part.split(":", 1) if ":" in sig_part else sig_part.split("-", 1)
                p_val, q_val = int(p_str), int(q_str)
                n_val = p_val + q_val
                sig_tag = f"[Cl({p_val},{q_val})]"
            else:
                head_part, n_val, q_val = item, args.n, args.q
                sig_tag = ""

            if "+" in head_part:
                attn_raw, ffn_part = head_part.split("+", 1)
                use_rope = attn_raw.endswith("-rope") or attn_raw == "rope"
                if attn_raw == "rope":
                    attn_mode = "std"
                elif attn_raw.endswith("-rope"):
                    attn_mode = attn_raw[: -len("-rope")]
                else:
                    attn_mode = attn_raw
                label = f"{attn_raw}+{ffn_part}{sig_tag}"
            else:
                attn_mode, use_rope, ffn_part = None, False, head_part
                label = f"{ffn_part}{sig_tag}"
            run_specs.append((label, ffn_part, n_val, q_val, attn_mode, use_rope))
    else:
        run_specs = [(a.strip(), a.strip(), args.n, args.q, None, False) for a in args.arms.split(",") if a.strip()]

    labels = [lbl for lbl, _, _, _, _, _ in run_specs]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading TinyStoriesV2 ({args.train_mb}MB train / {args.val_mb}MB val, vocab={args.vocab_size})...", flush=True)
    corpus = load_tinystories(args.cache_dir, train_mb=args.train_mb, val_mb=args.val_mb, vocab_size=args.vocab_size)
    print(
        f"Loaded {corpus.train_stories:,} train stories ({len(corpus.train_ids)/1e6:.2f}M toks, unk={corpus.unk_rate_train:.2%}) | "
        f"{corpus.val_stories:,} val stories ({len(corpus.val_ids)/1e6:.2f}M toks, unk={corpus.unk_rate_val:.2%})",
        flush=True,
    )

    log_path = args.out_dir / "runs.jsonl"
    existing = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()] if log_path.exists() else []
    done = {(r["arm"], int(r["n"]), int(r.get("q", 0)), int(r["steps"]), int(r["seed"])) for r in existing}
    rows = list(existing)

    probe_path = args.out_dir / "linguistic_probes.json"
    probes: dict[str, dict] = json.loads(probe_path.read_text()) if probe_path.exists() else {}

    for seed in seeds:
        for label, arm, n_val, q_val, attn_mode, use_rope in run_specs:
            key = (label, n_val, q_val, args.steps, seed)
            want_probe = seed == seeds[0] and label not in probes
            if key in done and not want_probe:
                print(f"[skip] {label} seed={seed} already in {log_path}", flush=True)
                continue
            print(
                f"\n=== Training {label} (seed={seed}, Cl({n_val - q_val},{q_val}), attn={attn_mode}, "
                f"rope={use_rope}, d={args.d_model}, L={args.layers}) ===",
                flush=True,
            )
            res, model = train_lm_one(
                corpus=corpus,
                arm=arm,
                n=n_val,
                q=q_val,
                d_model=args.d_model,
                layers=args.layers,
                attn_heads=args.attn_heads,
                context_len=args.context_len,
                steps=args.steps,
                batch_size=args.batch_size,
                lr=args.lr,
                wd=args.wd,
                eval_every=args.eval_every,
                seed=seed,
                device=args.device,
                use_compile=args.compile,
                return_model=True,
                attn_mode=attn_mode,
                attn_use_rotor_pos=use_rope,
                attn_metric_score=use_rope and q_val > 0,
                drop_abs_pos=use_rope,
            )
            if key not in done:
                row = asdict(res)
                row["arm"] = label
                row["base_arm"] = arm
                with log_path.open("a") as f:
                    f.write(json.dumps(row) + "\n")
                rows.append(row)
                done.add(key)
            if want_probe:
                probes[label] = probe_tinystories_linguistics(model, corpus)
                probe_path.write_text(json.dumps(probes, indent=2) + "\n")

            (args.out_dir / "report.md").write_text(format_tinystories_report(rows, labels, corpus))
            if probes:
                (args.out_dir / "linguistic_probes.md").write_text(format_linguistic_probe_md(probes))

    print("\n" + (args.out_dir / "report.md").read_text(), flush=True)


if __name__ == "__main__":
    main()

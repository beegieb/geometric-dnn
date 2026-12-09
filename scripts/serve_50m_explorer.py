"""Optional live local inference server for the standalone 50M Spacetime GPT Explorer.

Serves ``explorer/`` on http://127.0.0.1:8765 and exposes:
  - ``GET  /api/health``  -> reports loaded models and device (MPS/CUDA/CPU)
  - ``POST /api/analyze`` -> runs any user-typed sentence through all loaded 50M models
                             in real time, returning token-level attention, Cl(3,1) grade
                             trajectories, next-token predictions, and live gate-ablation
                             interventions.

Usage:
    uv run python scripts/serve_50m_explorer.py --port 8765
"""

from __future__ import annotations

import argparse
import json
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import tiktoken
import torch

from gdnn.algebra import pick_device
from gdnn.experiments.deep_probe_50m import ARMS, trace_sentence
from gdnn.experiments.eval_gpt import load_gpt_checkpoint

ROOT = Path(__file__).resolve().parent.parent
EXPLORER_DIR = ROOT / "explorer"
MODELS_ROOT = ROOT / "results" / "phase5_fineweb_50m" / "models"


def make_handler(models: dict, enc, device: torch.device):
    class ExplorerHandler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(EXPLORER_DIR), **kwargs)

        def _send_json(self, payload: dict, status: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self) -> None:
            if self.path == "/api/health":
                self._send_json({"ok": True, "device": str(device), "arms": list(models.keys())})
                return
            super().do_GET()

        def do_POST(self) -> None:
            if self.path != "/api/analyze":
                self._send_json({"error": "not found"}, status=404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                text = str(req.get("text", "")).strip()
                if not text:
                    self._send_json({"error": "empty text"}, status=400)
                    return
                # Cap prompt length to keep attention matrices snappy
                toks = enc.encode(text)[:64]
                clean_text = enc.decode(toks)
                out = {}
                for arm, model in models.items():
                    tr = trace_sentence(model, enc, clean_text, device, top_k=8)
                    for lay in tr.get("layers", []):
                        dense = lay.pop("attn", None)
                        if dense is None:
                            continue
                        sparse_heads = []
                        for hmat in dense:
                            tok_links = []
                            for row in hmat:
                                pairs = [[j, round(w, 3)] for j, w in enumerate(row) if w >= 0.025]
                                pairs.sort(key=lambda p: p[1], reverse=True)
                                tok_links.append(pairs[:8])
                            sparse_heads.append(tok_links)
                        lay["attn_sparse"] = sparse_heads
                    out[arm] = tr
                self._send_json({"text": clean_text, "traces": out})
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)

        def log_message(self, fmt: str, *args) -> None:
            if args and str(args[0]).startswith("POST /api/"):
                super().log_message(fmt, *args)

    return ExplorerHandler


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    device = torch.device(args.device or pick_device())
    enc = tiktoken.get_encoding("gpt2")
    models = {}
    for arm in ARMS:
        ckpt = MODELS_ROOT / f"50m_{arm}_s1" / "best.pt"
        if ckpt.exists():
            print(f"Loading {arm} -> {device} ...", flush=True)
            model, _ = load_gpt_checkpoint(ckpt, device)
            models[arm] = model
    if not models:
        raise SystemExit(f"No checkpoints found under {MODELS_ROOT}")

    server = ThreadingHTTPServer((args.host, args.port), make_handler(models, enc, device))
    print(f"\nSpacetime 50M Explorer LIVE at http://{args.host}:{args.port} ({len(models)} models on {device})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.", flush=True)


if __name__ == "__main__":
    main()

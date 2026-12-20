"""Training loop: seeds, checkpoint every N steps, resume after a Colab disconnect, best model by
validation loss.

    from eventmodel.train.trainer import train
    train(ROOT, "v1_26m", model_preset="v1_26m", data_name="sim_v1", data_dir="/content/data/sim_v1")

Writes runs/<version>/: config.yaml, checkpoints/last.pt (to resume), checkpoints/best.pt (to use),
train_log.csv. Running it again with the same version resumes where it stopped.
"""
import csv
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from .. import __version__
from ..data.dataset import EventData
from ..data.vocab import load_vocab
from ..model.eventmodel import EventModel, count_parameters
from ..model.losses import total_loss
from ..schema import SITE_COL
from .config import model_config

LOG_FIELDS = ["step", "epoch", "lr", "loss", "next_event", "next_evidence", "time_to_next", "time_to_done", "work_at_done",
              "val_loss", "seconds"]


def set_determinism(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def lr_at(step, total, base, warmup):
    """Linear warm-up, then cosine down to 10% of the base rate."""
    if step < warmup:
        return base * (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))


def _save(obj, path):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)          # never leave a half-written checkpoint


@torch.no_grad()
def evaluate_loss(model, data, cfg, device):
    model.eval()
    sums, counts = {}, {}
    for ids in data.batches(cfg["train"]["batch_size"], cfg["train"].get("max_rows_per_batch", 16384),
                            shuffle=False):
        b = data.collate(ids, device)
        _, parts = total_loss(model(b["cat"], b["num"], b["mask"]), b)
        for k, (m, n) in parts.items():
            sums[k] = sums.get(k, 0.0) + m.item() * n.item()
            counts[k] = counts.get(k, 0) + n.item()
    model.train()
    per_head = {k: sums[k] / max(counts[k], 1) for k in sums}
    return sum(per_head.values()), per_head


def train(root, version, model_preset, data_name, data_dir=None, overrides=None, device=None,
          max_minutes=None, log_every=50, verbose=True):
    root = Path(root)
    run_dir = root / "runs" / version
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(data_dir) if data_dir else root / "data" / "tokenized" / data_name
    cfg = model_config(root, model_preset, overrides)
    tc = cfg["train"]

    record = {"version": version, "model_preset": model_preset, "data": data_name, "overrides": overrides or {},
              "code_version": __version__, "model": cfg}
    cfg_path = run_dir / "config.yaml"
    if cfg_path.exists():
        old = yaml.safe_load(cfg_path.read_text())
        if old["model"] != cfg or old["data"] != data_name:
            raise ValueError(f"{run_dir} already holds a run with different settings. "
                             f"Use a new VERSION name, or delete that folder to start over.")
    else:
        cfg_path.write_text(yaml.safe_dump(record, sort_keys=False))

    set_determinism(tc["seed"])
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    vocab = load_vocab(data_dir / "vocab.json")
    model = EventModel(cfg, vocab).to(device)
    if verbose:
        print(f"{version}: {count_parameters(model) / 1e6:.1f}M parameters on {device}")

    train_data = EventData(data_dir / "train.npz", model.max_events)
    val_data = EventData(data_dir / "val.npz", model.max_events)
    max_rows = tc.get("max_rows_per_batch", 16384)
    plan = [(ep, ids) for ep in range(tc["epochs"])
            for ids in train_data.batches(tc["batch_size"], max_rows, tc["seed"], ep)]
    total = len(plan)

    decay = [p for n, p in model.named_parameters() if p.ndim >= 2 and "cat." not in n]
    no_decay = [p for n, p in model.named_parameters() if not (p.ndim >= 2 and "cat." not in n)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": tc["weight_decay"]},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=tc["lr"], betas=(0.9, 0.95))

    step, best_val = 0, math.inf
    last = ckpt_dir / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        step, best_val = ck["step"], ck["best_val"]
        if verbose:
            print(f"resuming at step {step}/{total} (best validation loss so far {best_val:.4f})")
    if step >= total:
        if verbose:
            print("already finished")
        return run_dir

    log_path = run_dir / "train_log.csv"
    new_log = not log_path.exists()
    log_f = open(log_path, "a", newline="")
    log = csv.DictWriter(log_f, LOG_FIELDS)
    if new_log:
        log.writeheader()

    def checkpoint():
        _save({"model": model.state_dict(), "optimizer": opt.state_dict(), "step": step,
               "best_val": best_val, "config": cfg}, last)

    model.train()
    t0 = time.time()
    p_drop = tc.get("site_id_dropout", 0.0)
    try:
        while step < total:
            epoch, ids = plan[step]
            lr = lr_at(step, total, tc["lr"], min(tc["warmup_steps"], max(1, total // 10)))
            for g in opt.param_groups:
                g["lr"] = lr
            b = train_data.collate(ids, device)
            if p_drop > 0:   # hide the site id sometimes, so unseen sites work too
                g = torch.Generator().manual_seed(tc["seed"] * 1_000_003 + step)
                drop = (torch.rand(len(ids), generator=g) < p_drop).to(device)
                b["cat"][:, :, SITE_COL] = torch.where(drop[:, None], 0, b["cat"][:, :, SITE_COL])
            loss, parts = total_loss(model(b["cat"], b["num"], b["mask"]), b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1

            row = None
            if step % log_every == 0 or step == total:
                row = {"step": step, "epoch": epoch, "lr": f"{lr:.3g}", "loss": f"{loss.item():.4f}",
                       **{k: f"{v[0].item():.4f}" for k, v in parts.items()},
                       "val_loss": "", "seconds": f"{time.time() - t0:.0f}"}
            if step % tc["eval_every"] == 0 or step == total:
                val, _ = evaluate_loss(model, val_data, cfg, device)
                row = row or {"step": step, "epoch": epoch, "lr": f"{lr:.3g}", "loss": f"{loss.item():.4f}",
                              "seconds": f"{time.time() - t0:.0f}"}
                row["val_loss"] = f"{val:.4f}"
                if val < best_val:
                    best_val = val
                    _save({"model": model.state_dict(), "step": step, "val_loss": val, "config": cfg},
                          ckpt_dir / "best.pt")
            if row:
                log.writerow(row)
                log_f.flush()
                if verbose and (step % (log_every * 4) == 0 or row["val_loss"]):
                    print(f"step {step}/{total} epoch {epoch} loss {row['loss']}"
                          + (f" val {row['val_loss']} (best {best_val:.4f})" if row["val_loss"] else "")
                          + f" {row['seconds']}s")
            if step % tc["checkpoint_every"] == 0 or step == total:
                checkpoint()
            if max_minutes and time.time() - t0 > max_minutes * 60:
                checkpoint()
                if verbose:
                    print(f"stopped after {max_minutes} min at step {step}; run again to resume")
                break
    finally:
        log_f.close()
    if verbose and step >= total:
        print(f"finished: best validation loss {best_val:.4f}")
    return run_dir

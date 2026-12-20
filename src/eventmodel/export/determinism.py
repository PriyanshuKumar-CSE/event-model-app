"""Check that the exported model gives the same answer every time, and matches PyTorch.

    from eventmodel.export.determinism import check
    check(ROOT + "/runs/v1_26m", data_dir)

Runs ONNX Runtime on CPU, single-threaded (as the scheduler should), twice over test tasks and
requires bit-identical outputs. Also compares with PyTorch on CPU. Writes model.sha256 and
determinism.json beside model.onnx.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ..data.dataset import EventData
from ..eval.report import load_model
from .onnx_export import _Exportable


def session(path):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def check(run_dir, data_dir, n_tasks=50, split="test"):
    run_dir = Path(run_dir)
    path = run_dir / "model.onnx"
    sess = session(path)
    model, _, _ = load_model(run_dir, data_dir, "cpu")
    wrapped = _Exportable(model).eval()
    data = EventData(Path(data_dir) / f"{split}.npz", model.max_events)

    identical, max_diff = True, 0.0
    for w in np.linspace(0, len(data) - 1, min(n_tasks, len(data))).astype(int):
        b = data.collate(np.array([w]))
        feeds = {"cat": b["cat"].numpy(), "num": b["num"].numpy()}
        first = sess.run(None, feeds)
        second = sess.run(None, feeds)
        identical &= all(np.array_equal(x, y) for x, y in zip(first, second))
        with torch.no_grad():
            ref = wrapped(b["cat"], b["num"])
        max_diff = max(max_diff, max(float(np.abs(x - r.numpy()).max()) for x, r in zip(first, ref)))

    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    (run_dir / "model.sha256").write_text(f"{sha}  model.onnx\n")
    result = {"onnx_repeat_identical": bool(identical), "max_abs_diff_vs_pytorch": max_diff,
              "tasks_checked": int(min(n_tasks, len(data))), "sha256": sha}
    (run_dir / "determinism.json").write_text(json.dumps(result, indent=1))
    ok = identical and max_diff < 1e-3
    print(f"{'PASS' if ok else 'FAIL'}: repeat runs identical = {identical}, "
          f"max difference from PyTorch = {max_diff:.2e}, sha256 {sha[:16]}...")
    return result

"""Export a trained run to ONNX, for CPU inference in the scheduler.

    from eventmodel.export.onnx_export import export_onnx
    export_onnx(ROOT + "/runs/v1_26m", data_dir)

Inputs:  cat (batch, events, 14) int64, num (batch, events, 11) float32: raw rows, as features.py
         writes them (the model standardises numbers itself).
Outputs: log-probabilities per event, one per head the run was trained with: next_event,
         time_to_next, next_evidence, time_to_done, and from code 0.4.0 work_at_done.
"""
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from ..eval.report import load_model


class _Exportable(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, cat, num):
        out = self.model(cat, num)
        return tuple(F.log_softmax(out[name], dim=-1) for name in self.model.heads.out)


def export_onnx(run_dir, data_dir, opset=17):
    run_dir = Path(run_dir)
    model, _, _ = load_model(run_dir, data_dir, "cpu")
    wrapped = _Exportable(model).eval()
    torch.backends.mha.set_fastpath_enabled(False)   # trace the plain attention path
    n_cat = len(model.fields.cat)
    n_num = model.fields.num_w.shape[0]
    cat = torch.zeros(1, 8, n_cat, dtype=torch.long)
    cat[..., 0] = 1
    num = torch.zeros(1, 8, n_num)
    path = run_dir / "model.onnx"
    names = list(model.heads.out)
    dyn = {"cat": {0: "batch", 1: "events"}, "num": {0: "batch", 1: "events"},
           **{n: {0: "batch", 1: "events"} for n in names}}
    kwargs = dict(input_names=["cat", "num"], output_names=names, dynamic_axes=dyn, opset_version=opset)
    try:
        torch.onnx.export(wrapped, (cat, num), str(path), dynamo=False, **kwargs)
    except TypeError:   # older torch without the dynamo argument
        torch.onnx.export(wrapped, (cat, num), str(path), **kwargs)
    return path

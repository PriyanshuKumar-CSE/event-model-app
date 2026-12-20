"""Bring a dataset and trained runs over from an earlier project folder on Drive.

    from eventmodel.paths import bring_over
    bring_over("/content/drive/MyDrive/event-model", ROOT, data="sim_v1", runs=["v0b_5m"])

Copies only what is missing here and never changes the earlier folder. For runs, the training
state (checkpoints/last.pt, about 3x the model size) is left behind: evaluation needs best.pt.
"""
import shutil
from pathlib import Path


def bring_over(old_root, root, data=None, runs=(), verbose=True):
    old_root, root = Path(old_root), Path(root)
    copied = []
    pairs = []
    if data:
        pairs += [(old_root / "data" / sub / data, root / "data" / sub / data) for sub in ("raw", "tokenized")]
    pairs += [(old_root / "runs" / v, root / "runs" / v) for v in runs]
    for src, dst in pairs:
        if dst.exists():
            continue
        if not src.exists():
            if verbose:
                print(f"not found, skipped: {src}")
            continue
        tmp = dst.with_name(dst.name + ".partial")     # a cut-off copy is never taken as complete
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(src, tmp, ignore=shutil.ignore_patterns("last.pt"))
        tmp.rename(dst)
        copied.append(str(dst))
        if verbose:
            print(f"copied {src} -> {dst}")
    return copied

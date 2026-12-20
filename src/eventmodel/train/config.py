"""Load settings: a preset from configs/, plus the OVERRIDE a notebook gives."""
import copy
from pathlib import Path

import yaml


def load_yaml(path):
    return yaml.safe_load(Path(path).read_text())


def apply_overrides(cfg, overrides):
    """Return a copy of cfg with dotted keys replaced, e.g. {"train.lr": 2e-4}.

    An unknown key is an error, so a typo in a notebook fails instead of being ignored.
    """
    cfg = copy.deepcopy(cfg)
    for dotted, value in (overrides or {}).items():
        node = cfg
        *parents, leaf = dotted.split(".")
        for p in parents:
            if not isinstance(node, dict) or p not in node:
                raise KeyError(f"override {dotted!r}: no setting {p!r}")
            node = node[p]
        if not isinstance(node, dict) or leaf not in node:
            raise KeyError(f"override {dotted!r}: no setting {leaf!r}")
        node[leaf] = value
    return cfg


def model_config(root, preset, overrides=None):
    return apply_overrides(load_yaml(Path(root) / "configs" / "model" / f"{preset}.yaml"), overrides)


def data_config(root, name, overrides=None):
    return apply_overrides(load_yaml(Path(root) / "configs" / "data" / f"{name}.yaml"), overrides)

"""YAML config loading, CLI overrides and derived quantities."""
from __future__ import annotations

import argparse
import copy
import glob
from pathlib import Path
from typing import Any

import yaml

TASKS = ("node", "edge", "graph", "triplet")
CONVS = ("gcn", "sage", "gatv2", "gine", "edgeconv", "transformer")
PHYSICS_EDGE_FEATURES = ("deta", "dphi", "log_dr", "log_kt", "log_z", "log_m2")


# ----------------------------------------------------------------------------- loading
def add_config_args(parser: argparse.ArgumentParser, required: bool = True) -> None:
    parser.add_argument("--config", required=required, help="path to YAML config")
    parser.add_argument(
        "--set", nargs="+", default=[], metavar="KEY=VALUE",
        help="override config entries, e.g. --set model.conv=gatv2 training.lr=5e-4",
    )


def set_by_path(cfg: dict, dotted: str, value: Any) -> None:
    node = cfg
    keys = dotted.split(".")
    for k in keys[:-1]:
        if k not in node or not isinstance(node[k], dict):
            node[k] = {}
        node = node[k]
    node[keys[-1]] = value


def get_by_path(cfg: dict, dotted: str, default: Any = None) -> Any:
    node = cfg
    for k in dotted.split("."):
        if not isinstance(node, dict) or k not in node:
            return default
        node = node[k]
    return node


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge `override` into a copy of `base` (dicts merge, everything else replaces)."""
    out = copy.deepcopy(base)
    for k, v in override.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def read_config_file(path: str | Path) -> dict:
    """Read a YAML config; `base: other.yaml` (relative to this file) is loaded first and overridden."""
    path = Path(path)
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("base", None)
    if base:
        base_path = Path(base) if Path(base).is_absolute() else path.parent / base
        cfg = deep_merge(read_config_file(base_path), cfg)
    return cfg


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    cfg = read_config_file(path)
    for ov in overrides or []:
        key, sep, val = ov.partition("=")
        if not sep:
            raise ValueError(f"override '{ov}' must look like key=value")
        set_by_path(cfg, key.strip(), yaml.safe_load(val))
    validate_config(cfg)
    return cfg


def save_config(cfg: dict, path: str | Path) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


# ----------------------------------------------------------------------------- validation
def validate_config(cfg: dict) -> None:
    d = cfg["data"]
    names = d["feature_names"]
    if len(set(names)) != len(names):
        raise ValueError("data.feature_names contains duplicates")
    for c in d["collections"]:
        if c.get("key") is None and not c.get("keys"):
            raise ValueError(f"collection '{c.get('name')}' needs `key` or `keys`")
        if c.get("keys") and len(c["keys"]) != len(names):
            raise ValueError(
                f"collection '{c.get('name')}' has {len(c['keys'])} keys but "
                f"{len(names)} feature_names"
            )
        tfs = c.get("transforms")
        if tfs is not None:
            if not c.get("keys") or len(tfs) != len(c["keys"]):
                raise ValueError(f"collection '{c.get('name')}': transforms must match keys")
            bad = set(tfs) - {None, "log1p", "logit"}           # hdf5_reader.TRANSFORMS
            if bad:
                raise ValueError(f"collection '{c.get('name')}': unknown transforms {sorted(bad)}")

    task = cfg["task"]["type"]
    if task not in TASKS:
        raise ValueError(f"task.type must be one of {TASKS}")
    if task == "graph" and not cfg["labels"].get("graph_key"):
        raise ValueError("task.type=graph requires labels.graph_key")
    if task in ("node", "edge", "triplet") and cfg["labels"].get("node_mode", "none") == "none":
        raise ValueError(f"task.type={task} requires node labels (labels.node_mode)")

    m = cfg["model"]
    if m["conv"] not in CONVS:
        raise ValueError(f"model.conv must be one of {CONVS}")
    if m["conv"] in ("gatv2", "transformer") and m["hidden_dim"] % m["heads"]:
        raise ValueError("model.hidden_dim must be divisible by model.heads")

    for feat in cfg["preprocessing"].get("log_features") or []:
        if feat not in names:
            raise ValueError(f"preprocessing.log_features: unknown feature '{feat}'")
    for feat in cfg["preprocessing"].get("no_standardize") or []:
        if feat not in names:
            raise ValueError(f"preprocessing.no_standardize: unknown feature '{feat}'")
    flags = cfg["preprocessing"].get("validity_flags", "auto")
    if isinstance(flags, list):
        for feat in flags:
            if feat not in names:
                raise ValueError(f"preprocessing.validity_flags: unknown feature '{feat}'")
    for c in d["collections"]:
        if c.get("validity_keys") and len(c["validity_keys"]) != len(names):
            raise ValueError(f"collection '{c.get('name')}': validity_keys must match feature_names")

    phys_edges = [f for f in cfg["graph"]["edge_features"] if f in PHYSICS_EDGE_FEATURES]
    if phys_edges and kinematic_indices(cfg) is None:
        raise ValueError(
            f"edge features {phys_edges} need `kinematics` (pt, eta, phi and mass or energy)"
        )
    unknown = set(cfg["graph"]["edge_features"]) - set(PHYSICS_EDGE_FEATURES) - {"diff"}
    if unknown:
        raise ValueError(f"unknown edge features: {sorted(unknown)}")
    if cfg["graph"]["mode"] not in ("fully_connected", "knn"):
        raise ValueError("graph.mode must be fully_connected or knn")


# ----------------------------------------------------------------------------- derived
def resolve_files(patterns: list[str] | str) -> list[str]:
    if isinstance(patterns, str):
        patterns = [patterns]
    files: list[str] = []
    for p in patterns:
        hits = sorted(glob.glob(p))
        if not hits:
            raise FileNotFoundError(f"no file matches '{p}'")
        files.extend(hits)
    return files


def input_feature_names(cfg: dict) -> list[str]:
    """Node feature columns as stored in the processed dataset."""
    names = list(cfg["data"]["feature_names"])
    colls = cfg["data"]["collections"]
    if len(colls) > 1 and cfg["data"].get("add_object_type", True):
        names += [f"is_{c['name']}" for c in colls]
    return names


def kinematic_indices(cfg: dict) -> dict | None:
    """Where the four-vector lives in the node features, or None if not available.

    Keys: pt, eta, either phi or (sin_phi, cos_phi), either mass or energy (column
    indices), plus booleans pt_expm1 / mass_expm1 / energy_expm1 for log1p-stored values.
    """
    kin = cfg.get("kinematics") or {}
    names = cfg["data"]["feature_names"]

    def idx(key: str) -> int | None:
        n = kin.get(key)
        return names.index(n) if n in names else None

    out: dict = {"pt": idx("pt"), "eta": idx("eta")}
    if out["pt"] is None or out["eta"] is None:
        return None
    if idx("phi") is not None:
        out["phi"] = idx("phi")
    elif idx("sin_phi") is not None and idx("cos_phi") is not None:
        out["sin_phi"], out["cos_phi"] = idx("sin_phi"), idx("cos_phi")
    else:
        return None
    if idx("mass") is not None:
        out["mass"] = idx("mass")
    elif idx("energy") is not None:
        out["energy"] = idx("energy")
    else:
        return None
    for k in ("pt", "mass", "energy"):
        t = kin.get(f"{k}_transform")
        if t not in (None, "expm1"):
            raise ValueError(f"kinematics.{k}_transform must be null or expm1, got '{t}'")
        out[f"{k}_expm1"] = t == "expm1"
    return out


def object_flag_index(cfg: dict, name: str) -> int | None:
    """Column of the is_<name> one-hot in the stored node features (None if absent)."""
    names = input_feature_names(cfg)
    return names.index(f"is_{name}") if f"is_{name}" in names else None


def object_layout(cfg: dict) -> dict:
    """Where the jets / lepton / MET are, for code that must tell them apart.

    jets = collection 0 (stored first in every event); lepton / met = collections named
    'lepton' / 'met'. Values are is_* columns, or None (jets: None = every node is a jet).
    """
    colls = cfg["data"]["collections"]
    names = [c.get("name") for c in colls]
    return {"jets": object_flag_index(cfg, names[0]) if len(colls) > 1 else None,
            "lepton": object_flag_index(cfg, "lepton") if "lepton" in names else None,
            "met": object_flag_index(cfg, "met") if "met" in names else None}


def validity_flag_features(cfg: dict, stats: dict | None) -> list[str]:
    """Features that get an extra 0/1 'is valid' model input."""
    spec = cfg["preprocessing"].get("validity_flags", "auto")
    if not spec:
        return []
    if spec == "auto":
        if stats is None:
            return []
        names = stats["feature_names"]
        return [n for n, c in zip(names, stats.get("invalid_counts", [0] * len(names))) if c > 0]
    return list(spec)


def num_node_classes(cfg: dict) -> int:
    return len(cfg["labels"]["node_class_names"])


def task_class_names(cfg: dict) -> list[str]:
    task = cfg["task"]["type"]
    if task == "edge":
        return ["unrelated", "same_parent"]
    if task == "graph":
        return list(cfg["labels"]["graph_class_names"])
    return list(cfg["labels"]["node_class_names"])


def deep_copy(cfg: dict) -> dict:
    return copy.deepcopy(cfg)

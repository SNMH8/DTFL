"""VeReMi loading, feature engineering, splitting, scaling and client partitioning.

Works with the common CSV exports of VeReMi / VeReMi-Extension. Column names are
auto-detected; set them explicitly in configs/default.yaml if detection fails
(run scripts/00_inspect_data.py first).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .utils import config_hash, log, resolve

LABEL_CANDIDATES = ["attack", "Attack", "class", "Class", "label", "Label", "attackerType",
                    "attacker_type", "AttackerType", "is_attacker", "isAttacker", "target", "y"]
SENDER_CANDIDATES = ["senderPseudo", "sender_pseudo", "pseudo", "sender", "senderID", "sender_id"]
TIME_CANDIDATES = ["sendTime", "send_time", "rcvTime", "rcv_time", "time", "timestamp"]
# columns that identify rows/vehicles/time and must never be model inputs
ID_LIKE = {"scenario", "label_source", "index", "unnamed: 0", "messageid", "message_id", "sender", "senderpseudo", "sender_pseudo",
           "pseudo", "senderid", "sender_id", "receiver", "receiverid", "receiver_id", "rcvtime",
           "rcv_time", "sendtime", "send_time", "time", "timestamp", "type", "id"}

AXIS_PATTERNS = {
    "pos": [("posx", "posy"), ("pos_x", "pos_y"), ("pos_0", "pos_1"), ("posX", "posY"), ("x", "y")],
    "spd": [("spdx", "spdy"), ("spd_x", "spd_y"), ("spd_0", "spd_1"), ("spdX", "spdY"),
            ("speedx", "speedy"), ("speed_x", "speed_y")],
    "acl": [("aclx", "acly"), ("acl_x", "acl_y"), ("acl_0", "acl_1"), ("aclX", "aclY")],
    "hed": [("hedx", "hedy"), ("hed_x", "hed_y"), ("hed_0", "hed_1"), ("hedX", "hedY")],
}


def _find(cols, candidates):
    lower = {c.lower(): c for c in cols}
    for c in candidates:
        if c in cols:
            return c
        if c.lower() in lower:
            return lower[c.lower()]
    return None


def detect_columns(df: pd.DataFrame, cfg_data: dict) -> dict:
    cols = list(df.columns)
    label = cfg_data.get("label_col", "auto")
    sender = cfg_data.get("sender_col", "auto")
    tcol = cfg_data.get("time_col", "auto")
    info = {
        "label": _find(cols, LABEL_CANDIDATES) if label in (None, "auto") else label,
        "sender": _find(cols, SENDER_CANDIDATES) if sender in (None, "auto") else sender,
        "time": _find(cols, TIME_CANDIDATES) if tcol in (None, "auto") else tcol,
    }
    for key, pats in AXIS_PATTERNS.items():
        info[key] = None
        for a, b in pats:
            ca, cb = _find(cols, [a]), _find(cols, [b])
            if ca and cb:
                info[key] = (ca, cb)
                break
    if info["label"] is None or info["label"] not in df.columns:
        raise ValueError(
            "Could not find the label column. Set data.label_col in configs/default.yaml. "
            f"Available columns: {cols}")
    return info


def make_binary_label(series: pd.Series, benign_value) -> np.ndarray:
    s = series
    if s.dtype == bool:
        return s.astype(int).to_numpy()
    if pd.api.types.is_numeric_dtype(s):
        return (s.astype(float) != float(benign_value)).astype(int).to_numpy()
    # string labels, e.g. "normal" / "benign" / "Genuine"
    benign_words = {str(benign_value).lower(), "0", "benign", "normal", "genuine", "legitimate", "honest"}
    return (~s.astype(str).str.strip().str.lower().isin(benign_words)).astype(int).to_numpy()


# ---------------------------------------------------------------- temporal features
def add_temporal_features(df: pd.DataFrame, info: dict) -> tuple[pd.DataFrame, list[str]]:
    """Per-sender consistency features computed from the PREVIOUS message of the same sender.

    Single VeReMi messages (position/speed alone) carry very little signal; misbehaviour
    becomes visible when a message is compared with the sender's previous message:
    does the claimed position agree with the claimed speed and elapsed time?
    """
    s, t, pos, spd = info["sender"], info["time"], info["pos"], info["spd"]
    if not (s and t and pos):
        log("Temporal features skipped: sender/time/position columns not found.")
        return df, []

    # VeReMi Extension: the 19 attack simulations replay the SAME traffic, so a pseudonym and
    # timestamp repeat across simulations. Messages must only be compared with the previous
    # message of the same sender IN THE SAME SIMULATION -> group by (scenario, sender).
    scen = "scenario" if "scenario" in df.columns else None
    grp = [scen, s] if scen else [s]
    keys = grp + [t]
    use = keys + list(pos) + (list(spd) if spd else []) + (list(info["acl"]) if info["acl"] else []) \
        + (list(info["hed"]) if info["hed"] else [])
    # one row per (sender, time): the same beacon can be logged by many receivers
    u = df[use].drop_duplicates(subset=keys).sort_values(keys).reset_index(drop=True)
    g = u.groupby(grp, sort=False)

    dt = g[t].diff()
    dx = g[pos[0]].diff()
    dy = g[pos[1]].diff()
    dist = np.sqrt(dx ** 2 + dy ** 2)
    valid = dt > 1e-6
    new = u[keys].copy()
    new["tf_dt"] = dt.where(valid)
    new["tf_dist"] = dist.where(valid)
    new["tf_implied_speed"] = (dist / dt).where(valid)
    names = ["tf_dt", "tf_dist", "tf_implied_speed"]

    if spd:
        sp = np.sqrt(u[spd[0]] ** 2 + u[spd[1]] ** 2)
        prev_sp = g[spd[0]].shift() ** 2 + g[spd[1]].shift() ** 2
        prev_sp = np.sqrt(prev_sp)
        new["tf_speed"] = sp
        new["tf_speed_gap"] = (new["tf_implied_speed"] - sp).abs()          # claimed vs implied speed
        # expected displacement using claimed speed: |p_t - (p_{t-1} + v_{t-1} * dt)|
        ex = g[pos[0]].shift() + g[spd[0]].shift() * dt
        ey = g[pos[1]].shift() + g[spd[1]].shift() * dt
        new["tf_pred_error"] = np.sqrt((u[pos[0]] - ex) ** 2 + (u[pos[1]] - ey) ** 2).where(valid)
        new["tf_accel"] = ((sp - prev_sp) / dt).where(valid)
        names += ["tf_speed", "tf_speed_gap", "tf_pred_error", "tf_accel"]
        if info["acl"]:
            acl = np.sqrt(u[info["acl"][0]] ** 2 + u[info["acl"][1]] ** 2)
            new["tf_accel_gap"] = (new["tf_accel"].abs() - acl).abs()
            names.append("tf_accel_gap")
    if info["hed"]:
        h = np.arctan2(u[info["hed"][1]], u[info["hed"][0]])
        mv = np.arctan2(dy, dx)
        diff = np.abs(np.angle(np.exp(1j * (h - mv))))
        new["tf_heading_gap"] = pd.Series(diff, index=u.index).where(valid & (dist > 0.1))
        names.append("tf_heading_gap")

    new["tf_first_msg"] = (~valid).astype(float)
    names.append("tf_first_msg")
    new = new.replace([np.inf, -np.inf], np.nan)
    out = df.merge(new, on=keys, how="left")
    out[names] = out[names].fillna(0.0)
    return out, names


# ---------------------------------------------------------------- main loader
@dataclass
class Dataset:
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    feature_names: list
    info: dict
    test_types: np.ndarray | None = None      # attack type of each test row (reporting only)


def _read_any(path: Path) -> pd.DataFrame:
    if path.is_dir():
        files = sorted(list(path.glob("*.csv")) + list(path.glob("*.parquet")))
        if not files:
            raise FileNotFoundError(f"No .csv/.parquet files in {path}")
        log(f"Reading {len(files)} files from {path}")
        return pd.concat([_read_any(f) for f in files], ignore_index=True)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, low_memory=False)


def load_dataset(cfg: dict, use_cache: bool = True) -> Dataset:
    d = cfg["data"]
    path = resolve(d["path"])
    if not path.exists():
        raise FileNotFoundError(
            f"Data not found: {path}\nPut your VeReMi CSV there or change data.path in the config.")

    key = config_hash({k: d[k] for k in sorted(d) if k != "cache_dir"} | {"mtime": path.stat().st_mtime})
    cache = resolve(d.get("cache_dir", "data/processed")) / f"processed_{key}.npz"
    if use_cache and cache.exists():
        z = np.load(cache, allow_pickle=True)
        log(f"Loaded cached preprocessed data: {cache.name}")
        return Dataset(z["X_train"], z["y_train"], z["X_test"], z["y_test"],
                       list(z["feature_names"]), z["info"].item(),
                       z["test_types"] if "test_types" in z else None)

    log(f"Reading {path} ...")
    df = _read_any(path)
    log(f"Raw shape: {df.shape}")
    info = detect_columns(df, d)
    log(f"Detected columns: {info}")

    # optional: keep only one message type (VeReMi: type 3 = received beacons, type 2 = own GPS)
    kt = d.get("keep_type")
    if kt is not None and "type" in df.columns:
        before = len(df)
        df = df[df["type"] == kt].reset_index(drop=True)
        log(f"keep_type={kt}: {before} -> {len(df)} rows")

    # attack-type column (e.g. attack_type) is kept ONLY for per-attack reporting, never as input
    atc = d.get("attack_type_col", "auto")
    if atc in (None, "auto"):
        atc = _find(list(df.columns), ["attack_type", "attackType", "attackerType", "attacker_type"])
        if atc == info["label"]:
            atc = None
    info["attack_type"] = atc if atc in df.columns else None

    y_all = make_binary_label(df[info["label"]], d.get("benign_value", 0))
    df = df.assign(__y=y_all)

    # temporal features are computed on the FULL data first, so each message is compared with
    # the sender's true previous message (sampling first would break the message sequence)
    tf_names = []
    if d.get("temporal_features", True):
        df, tf_names = add_temporal_features(df, info)
        log(f"Added {len(tf_names)} temporal features")

    n = d.get("sample_size")
    if n and n < len(df):
        df, _ = train_test_split(df, train_size=int(n), stratify=df["__y"], random_state=0)
        df = df.reset_index(drop=True)
        log(f"Sampled {len(df)} rows (stratified)")

    # build feature matrix: numeric columns, minus label / ids / user drops
    label_like = {c.lower() for c in LABEL_CANDIDATES}
    drop = {c.lower() for c in d.get("drop_cols", [])} | ID_LIKE | label_like | {"__y"}
    if info["attack_type"]:
        drop.add(info["attack_type"].lower())
    if info["sender"]:
        drop.add(info["sender"].lower())
    if info["time"]:
        drop.add(info["time"].lower())
    feats = [c for c in df.columns
             if c.lower() not in drop and pd.api.types.is_numeric_dtype(df[c])]
    X = df[feats].astype(np.float32).replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy()
    y = df["__y"].to_numpy().astype(np.int64)
    # remove constant columns
    keep = X.std(axis=0) > 0
    X, feats = X[:, keep], [f for f, k in zip(feats, keep) if k]
    types = (df[info["attack_type"]].astype(str).to_numpy() if info["attack_type"]
             else np.where(y == 1, "malicious", "benign"))
    log(f"Features used ({len(feats)}): {feats}")
    log(f"Class balance: benign={int((y == 0).sum())}  malicious={int((y == 1).sum())}")

    split = d.get("split", "random")
    if split == "sender" and info["sender"]:
        # whole vehicles go to either train or test -> no trajectory memorisation (leakage)
        # split by the REAL vehicle id when available (a vehicle can use several pseudonyms)
        split_col = _find(list(df.columns), ["sender", "senderID", "sender_id"]) or info["sender"]
        groups = df[split_col].to_numpy()
        uniq = np.unique(groups)
        rng = np.random.default_rng(0)
        test_groups = set(rng.choice(uniq, int(round(d["test_size"] * len(uniq))), replace=False).tolist())
        te = np.isin(groups, list(test_groups))
        X_tr, X_te, y_tr, y_te, types_te = X[~te], X[te], y[~te], y[te], types[te]
        log(f"Sender-level split: {len(uniq) - len(test_groups)} train / {len(test_groups)} test senders")
    else:
        if split == "sender":
            log("Sender column not found -> falling back to a random row-level split.")
        X_tr, X_te, y_tr, y_te, _, types_te = train_test_split(
            X, y, types, test_size=d["test_size"], stratify=y, random_state=0)
    scaler = StandardScaler().fit(X_tr)                      # fit on TRAIN only (no leakage)
    X_tr = scaler.transform(X_tr).astype(np.float32)
    X_te = scaler.transform(X_te).astype(np.float32)
    info = {k: v for k, v in info.items()} | {"n_temporal": len(tf_names)}

    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, X_train=X_tr, y_train=y_tr, X_test=X_te, y_test=y_te,
                        feature_names=np.array(feats, dtype=object), info=np.array(info, dtype=object),
                        test_types=types_te.astype(str))
    log(f"Cached to {cache}")
    return Dataset(X_tr, y_tr, X_te, y_te, feats, info, types_te.astype(str))


# ---------------------------------------------------------------- partitioning
def partition(y: np.ndarray, n_clients: int, mode: str, alpha: float, seed: int,
              min_size: int = 20) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    if mode == "iid":
        rng.shuffle(idx)
        return [np.sort(p) for p in np.array_split(idx, n_clients)]
    if mode != "noniid":
        raise ValueError(f"Unknown distribution: {mode}")
    classes = np.unique(y)
    for _ in range(100):
        parts = [[] for _ in range(n_clients)]
        for c in classes:
            ic = idx[y == c]
            rng.shuffle(ic)
            props = rng.dirichlet([alpha] * n_clients)
            cuts = (np.cumsum(props) * len(ic)).astype(int)[:-1]
            for k, chunk in enumerate(np.split(ic, cuts)):
                parts[k].extend(chunk.tolist())
        if min(len(p) for p in parts) >= min_size:
            return [np.sort(np.array(p)) for p in parts]
    # Very small alpha (e.g. 0.1): some clients almost always receive (nearly) no data. Keep the last
    # draw and top up each small client with random samples taken from the largest clients, so every
    # client has at least `min_size` samples (common practice; the label skew is kept).
    parts = [list(p) for p in parts]
    for k in range(n_clients):
        while len(parts[k]) < min_size:
            big = int(np.argmax([len(p) for p in parts]))
            j = int(rng.integers(len(parts[big])))
            parts[k].append(parts[big].pop(j))
    return [np.sort(np.array(p)) for p in parts]

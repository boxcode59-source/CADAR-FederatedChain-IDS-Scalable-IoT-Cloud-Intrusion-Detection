"""
================================================================================
 CADAR-FederatedChain IDS -- Full Reference Implementation
================================================================================
Context-Adaptive Representation and Trust-Aware Blockchain-Federated Framework
for Scalable IoT-Cloud Intrusion Detection.

This single file implements, end to end, every component described in the
paper's Methodology (Section 3) and drives the Experiments pipeline of
Section 4:

  3.1  UI-NFFS harmonization of TON_IoT + CICIoT2023-style flows,
       unified 9-class taxonomy, global evaluation split, two-axis
       (class x dataset-origin) non-IID Dirichlet federated partitioning.
  3.2  Client-local preprocessing: categorical encoding, Hampel filtering,
       median/IQR normalization, dual-path ADASYN / class-weight balancing.
  3.3  CADAR-Net: context-adaptive dual-stream (branch/trunk) attentive
       GRU representation network with context-conditioned feature and
       temporal attention and adaptive gated fusion.
  3.4  CG-GGFS: chaotic, context-guided Gold Rush <-> Grasshopper binary
       feature-selection metaheuristic with adaptive operator switching
       and cross-origin-aware multi-criteria fitness.
  3.5  Adversary model: label-flipping, data-poisoning and Byzantine
       (arbitrary/sign-flip/scaled) malicious clients.
  3.6  Blockchain-enabled federated layer: MSCG-TA (Multi-Signal
       Consensus-Gated Trust Aggregation) -- magnitude + directional
       update validation, exponential cumulative trust, a simplified
       permissioned PBFT consensus simulation, and trust-aware
       consensus-gated aggregation.
  3.7  LD-IDS local classifier training procedure.
  3.8  Global inference / 9-class + binary decision.
  4.x  Training driver, FedAvg baseline, metrics (accuracy, precision,
       recall, macro-F1, per-class F1, FPR, false-exclusion rate),
       Byzantine-fraction sweep, and non-IID sensitivity sweep.

NOTE ON DATA
------------
TON_IoT and CICIoT2023 are large, license-gated public benchmark datasets
that cannot be downloaded inside this sandboxed environment. Section 3.1 is
therefore implemented as a fully faithful *pipeline*: it expects two raw
CSVs (`ton_iot.csv`, `ciciot2023.csv`) with the columns named in
`TON_IOT_COLUMNS` / `CICIOT_COLUMNS` below, and will harmonize them into
UI-NFFS exactly as described in 3.1.2-3.1.4. If those files are not found,
a statistically-structured synthetic generator (`synthesize_raw_sources`)
produces stand-in traffic with the same schema, class semantics and
class/origin heterogeneity properties, so the *entire* downstream
pipeline (3.2-4.x) is exercised and verified end to end. Point
`TON_IOT_CSV` / `CICIOT_CSV` at the real files to run on real data --
no other code changes are required.

Run:
    python cadar_federatedchain_ids.py
Or import and call `run_full_experiment(cfg)` from a notebook cell.
================================================================================
"""

import os
import math
import time
import json
import warnings
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix)
from sklearn.neural_network import MLPClassifier
from imblearn.over_sampling import ADASYN

warnings.filterwarnings("ignore")

# ==============================================================================
# 0. GLOBAL CONFIG  (Section 4.1 -- experimental setup)
# ==============================================================================

@dataclass
class Config:
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # -- raw source files (Section 3.1.1); falls back to synthetic if absent
    TON_IOT_CSV: str = "ton_iot.csv"
    CICIOT_CSV: str = "ciciot2023.csv"
    n_synth_ton: int = 15000
    n_synth_ciciot: int = 15000

    # -- UI-NFFS / taxonomy (3.1.2 - 3.1.3)
    n_classes: int = 9
    class_names: Tuple[str, ...] = (
        "Benign", "DoS", "DDoS", "Reconnaissance", "Injection",
        "Spoofing_MITM", "Password", "Backdoor_Botnet", "Ransomware",
    )

    # -- global eval split + federated pool (3.1.4)
    global_eval_frac: float = 0.15
    n_clients: int = 8
    clients_per_round: int = 6
    dirichlet_alpha_class: float = 0.5       # beta_k : class heterogeneity
    dirichlet_alpha_origin: float = 0.5      # gamma_k: dataset-origin heterogeneity

    # -- client-local split (3.2.3)
    client_val_frac: float = 0.2

    # -- Hampel filter (3.2.4)
    hampel_window: int = 7
    hampel_n_sigmas: float = 3.0

    # -- ADASYN / class-weight fallback (3.2.6, 3.3.6)
    adasyn_min_samples: int = 6

    # -- CADAR-Net (3.3)
    window_len: int = 10
    window_stride: int = 5
    branch_hidden: int = 64
    trunk_hidden: int = 64
    fusion_dim: int = 64
    gru_hidden: int = 64
    context_dim: int = 6          # [origin_onehot(2), mean, std, rate_mean, entropy]
    central_pretrain_epochs: int = 30
    central_pretrain_lr: float = 2e-3
    central_init_frac: float = 0.20   # size of D_init carved from federated pool

    # -- CG-GGFS (3.4)
    ggfs_population: int = 12
    ggfs_iterations: int = 12
    ggfs_lambda_context: float = 1.0
    ggfs_fitness_w: Tuple[float, float, float, float] = (0.55, 0.15, 0.10, 0.20)
    ggfs_size_penalty_cap: float = 0.40   # tau: reject masks selecting > 40% dims
    ggfs_improve_thresh: float = 0.0
    ggfs_diversity_thresh: float = 0.15
    ggfs_lag: int = 3

    # -- LD-IDS local classifier (3.7.1)
    ld_ids_hidden: Tuple[int, int] = (64, 32)
    local_epochs: int = 2
    local_lr: float = 5e-3
    local_batch_size: int = 64

    # -- MSCG-TA (3.6)
    validation_alpha: float = 0.6     # weight: magnitude vs directional
    validation_threshold: float = 0.5 # tau_v
    trust_memory: float = 0.7         # rho
    trust_decay: float = 0.5          # geometric decay on failure
    pbft_validators: int = 7          # n
    pbft_byzantine_tolerance: int = 2 # f  (n >= 3f+1)

    # -- federated training driver (4.1)
    federated_rounds: int = 20
    byzantine_fraction: float = 0.2
    byzantine_mode: str = "sign_flip"   # {"sign_flip","gaussian","label_flip","scaled"}

    class_weight_beta: float = 0.999   # not used directly; kept for extensions


CFG = Config()


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ==============================================================================
# 3.1  IoT-CLOUD DATA COLLECTION, HARMONIZATION & UI-NFFS CONSTRUCTION
# ==============================================================================

TON_IOT_ATTACKS = ["backdoor", "ddos", "dos", "injection", "mitm",
                    "password", "ransomware", "scanning", "xss"]
CICIOT_ATTACKS = ["ddos", "dos", "recon", "webbased", "bruteforce",
                   "spoofing", "mirai"]

# Unified taxonomy mapping (Section 3.1.3, Table 2)
TON_TO_UNIFIED = {
    "normal": "Benign", "dos": "DoS", "ddos": "DDoS", "scanning": "Reconnaissance",
    "injection": "Injection", "xss": "Injection", "mitm": "Spoofing_MITM",
    "password": "Password", "backdoor": "Backdoor_Botnet", "ransomware": "Ransomware",
}
CICIOT_TO_UNIFIED = {
    "benign": "Benign", "dos": "DoS", "ddos": "DDoS", "recon": "Reconnaissance",
    "webbased": "Injection", "bruteforce": "Password", "spoofing": "Spoofing_MITM",
    "mirai": "Backdoor_Botnet",
    # NOTE: CICIoT2023 provides no ransomware samples (paper 3.1.3) -> class
    # is TON_IoT-exclusive, producing intentional label-space heterogeneity.
}


def synthesize_raw_sources(cfg: Config):
    """
    Stand-in generator reproducing the *schema and semantics* described for
    TON_IoT (Zeek-derived, directional stats, categorical proto/service,
    conn_state) and CICIoT2023 (aggregate flow statistics, numeric protocol
    indicators, TCP flag counts) when the real CSVs are not present. Each
    class gets a distinct generating distribution so downstream learning is
    meaningful (not used as a claim of realism -- purely a pipeline harness).
    """
    rng = np.random.default_rng(cfg.seed)

    def gen_ton(n):
        labels = rng.choice(["normal"] + TON_IOT_ATTACKS, size=n,
                             p=_class_prior(len(TON_IOT_ATTACKS) + 1, benign_heavy=True))
        rows = []
        for lbl in labels:
            k = _label_seed(lbl)
            duration = np.abs(rng.normal(2 + k, 1 + 0.3 * k))
            src_bytes = np.abs(rng.lognormal(mean=5 + 0.2 * k, sigma=1.0))
            dst_bytes = np.abs(rng.lognormal(mean=4 + 0.15 * k, sigma=1.0))
            src_pkts = np.abs(rng.poisson(10 + 3 * k)) + 1
            dst_pkts = np.abs(rng.poisson(8 + 2 * k)) + 1
            proto = rng.choice(["tcp", "udp", "icmp"], p=[0.6, 0.3, 0.1])
            service = rng.choice(["http", "dns", "ssl", "-", "ftp"], p=[0.3, 0.3, 0.2, 0.1, 0.1])
            conn_state = rng.choice(["SF", "S0", "REJ", "RSTO", "OTH"], p=[0.5, 0.2, 0.1, 0.1, 0.1])
            rows.append([duration, src_bytes, dst_bytes, src_pkts, dst_pkts,
                         proto, service, conn_state, lbl])
        cols = ["duration", "src_bytes", "dst_bytes", "src_pkts", "dst_pkts",
                "proto", "service", "conn_state", "label"]
        return pd.DataFrame(rows, columns=cols)

    def gen_ciciot(n):
        labels = rng.choice(["benign"] + CICIOT_ATTACKS, size=n,
                             p=_class_prior(len(CICIOT_ATTACKS) + 1, benign_heavy=True))
        rows = []
        for lbl in labels:
            k = _label_seed(lbl)
            duration = np.abs(rng.normal(1.5 + 0.8 * k, 1 + 0.2 * k))
            rate = np.abs(rng.lognormal(mean=3 + 0.3 * k, sigma=1.1))
            tot_fwd_pkts = np.abs(rng.poisson(12 + 4 * k)) + 1
            tot_bwd_pkts = np.abs(rng.poisson(9 + 2 * k)) + 1
            tot_bytes = np.abs(rng.lognormal(mean=6 + 0.2 * k, sigma=1.0))
            iat_mean = np.abs(rng.exponential(scale=0.5 + 0.1 * k))
            protocol_num = rng.choice([6, 17, 1], p=[0.6, 0.3, 0.1])   # TCP/UDP/ICMP
            application = rng.choice(["HTTP", "DNS", "TLS", "OTHER", "MQTT"],
                                      p=[0.3, 0.25, 0.2, 0.15, 0.1])
            syn_cnt = np.abs(rng.poisson(1 + 0.5 * k))
            ack_cnt = np.abs(rng.poisson(2 + 0.5 * k))
            rows.append([duration, rate, tot_fwd_pkts, tot_bwd_pkts, tot_bytes,
                         iat_mean, protocol_num, application, syn_cnt, ack_cnt, lbl])
        cols = ["duration", "rate", "tot_fwd_pkts", "tot_bwd_pkts", "tot_bytes",
                "iat_mean", "protocol_num", "application", "syn_cnt", "ack_cnt", "label"]
        return pd.DataFrame(rows, columns=cols)

    return gen_ton(cfg.n_synth_ton), gen_ciciot(cfg.n_synth_ciciot)


def _label_seed(lbl: str) -> int:
    """Deterministic small integer per label so synthetic classes separate."""
    return (abs(hash(lbl)) % 7) + 1


def _class_prior(k: int, benign_heavy: bool = True) -> np.ndarray:
    p = np.ones(k)
    if benign_heavy:
        p[0] = k * 1.5
    p = p / p.sum()
    return p


PROTO_VOCAB = ["tcp", "udp", "icmp", "other"]
SERVICE_VOCAB = ["http", "dns", "ssl", "ftp", "tls", "mqtt", "other"]
TCP_STATE_VOCAB = ["established", "attempted", "rejected", "reset", "other"]


def _map_ton_tcpstate(conn_state: str) -> str:
    return {"SF": "established", "S0": "attempted", "REJ": "rejected",
            "RSTO": "reset"}.get(conn_state, "other")


def _map_ciciot_tcpstate(syn_cnt, ack_cnt) -> str:
    if syn_cnt > 0 and ack_cnt == 0:
        return "attempted"
    if syn_cnt > 0 and ack_cnt > 0:
        return "established"
    if syn_cnt == 0 and ack_cnt == 0:
        return "other"
    return "reset"


def harmonize_ton_iot(df: pd.DataFrame) -> pd.DataFrame:
    """Eq.(1)-region: TON_IoT -> UI-NFFS common feature space (Sec 3.1.2)."""
    out = pd.DataFrame()
    out["duration"] = df["duration"].astype(float)
    out["total_bytes"] = df["src_bytes"] + df["dst_bytes"]
    out["total_pkts"] = df["src_pkts"] + df["dst_pkts"]
    out["mean_pkt_size"] = out["total_bytes"] / out["total_pkts"].clip(lower=1)
    out["rate"] = out["total_bytes"] / out["duration"].clip(lower=1e-3)
    out["iat_mean"] = out["duration"] / out["total_pkts"].clip(lower=1)
    out["proto"] = df["proto"].where(df["proto"].isin(PROTO_VOCAB), "other")
    out["service"] = df["service"].where(df["service"].isin(SERVICE_VOCAB), "other")
    out["tcp_state"] = df["conn_state"].map(_map_ton_tcpstate)
    out["origin"] = "TON_IoT"
    out["raw_label"] = df["label"]
    out["unified_label"] = df["label"].map(TON_TO_UNIFIED).fillna("Benign")
    out["_order_idx"] = np.arange(len(out))
    return out


def harmonize_ciciot(df: pd.DataFrame) -> pd.DataFrame:
    """Eq.(1)-region: CICIoT2023 -> UI-NFFS common feature space (Sec 3.1.2)."""
    out = pd.DataFrame()
    out["duration"] = df["duration"].astype(float)
    out["total_bytes"] = df["tot_bytes"]
    out["total_pkts"] = df["tot_fwd_pkts"] + df["tot_bwd_pkts"]
    out["mean_pkt_size"] = out["total_bytes"] / out["total_pkts"].clip(lower=1)
    out["rate"] = df["rate"]
    out["iat_mean"] = df["iat_mean"]
    proto_map = {6: "tcp", 17: "udp", 1: "icmp"}
    out["proto"] = df["protocol_num"].map(proto_map).fillna("other")
    svc_map = {"HTTP": "http", "DNS": "dns", "TLS": "tls", "MQTT": "mqtt"}
    out["service"] = df["application"].map(svc_map).fillna("other")
    out["tcp_state"] = [
        _map_ciciot_tcpstate(s, a) for s, a in zip(df["syn_cnt"], df["ack_cnt"])
    ]
    out["origin"] = "CICIoT2023"
    out["raw_label"] = df["label"]
    out["unified_label"] = df["label"].map(CICIOT_TO_UNIFIED).fillna("Benign")
    out["_order_idx"] = np.arange(len(out))
    return out


def build_ui_nffs(cfg: Config) -> pd.DataFrame:
    """Full Section 3.1 pipeline -> harmonized, labeled UI-NFFS dataframe."""
    if os.path.exists(cfg.TON_IOT_CSV) and os.path.exists(cfg.CICIOT_CSV):
        ton_raw = pd.read_csv(cfg.TON_IOT_CSV)
        cic_raw = pd.read_csv(cfg.CICIOT_CSV)
    else:
        print("[3.1.1] Real TON_IoT/CICIoT2023 CSVs not found -> using structured "
              "synthetic stand-in generator (schema-faithful placeholder).")
        ton_raw, cic_raw = synthesize_raw_sources(cfg)

    ton_h = harmonize_ton_iot(ton_raw)
    cic_h = harmonize_ciciot(cic_raw)
    ui_nffs = pd.concat([ton_h, cic_h], ignore_index=True)
    ui_nffs["class_id"] = ui_nffs["unified_label"].map(
        {c: i for i, c in enumerate(cfg.class_names)})
    ui_nffs = ui_nffs.dropna(subset=["class_id"]).reset_index(drop=True)
    ui_nffs["class_id"] = ui_nffs["class_id"].astype(int)
    return ui_nffs


def split_global_eval(ui_nffs: pd.DataFrame, cfg: Config):
    """Sec 3.1.4: stratified, isolated global evaluation set D_GTE, and D_fed."""
    d_fed, d_gte = train_test_split(
        ui_nffs, test_size=cfg.global_eval_frac, stratify=ui_nffs["class_id"],
        random_state=cfg.seed)
    return d_fed.reset_index(drop=True), d_gte.reset_index(drop=True)


def two_axis_dirichlet_partition(d_fed: pd.DataFrame, cfg: Config) -> List[pd.DataFrame]:
    """
    Sec 3.1.4: two-axis Dirichlet partition. Per-client dataset-origin
    proportions ~ Dir(gamma) control the TON_IoT/CICIoT2023 mix; per-class
    allocation ~ Dir(beta), applied *within* each origin, controls class
    heterogeneity independently of the origin mix.
    """
    rng = np.random.default_rng(cfg.seed)
    origins = d_fed["origin"].unique().tolist()
    n_clients = cfg.n_clients

    # origin-mix per client: gamma controls concentration
    origin_props = rng.dirichlet([cfg.dirichlet_alpha_origin] * len(origins), size=n_clients)

    client_frames = [[] for _ in range(n_clients)]
    for oi, origin in enumerate(origins):
        origin_df = d_fed[d_fed["origin"] == origin]
        classes = sorted(origin_df["class_id"].unique())
        # class allocation within this origin: beta controls concentration
        class_props = rng.dirichlet([cfg.dirichlet_alpha_class] * n_clients, size=len(classes))
        for ci, cls in enumerate(classes):
            cls_df = origin_df[origin_df["class_id"] == cls].sample(
                frac=1.0, random_state=cfg.seed).reset_index(drop=True)
            n = len(cls_df)
            # combine origin-share (how much of THIS client's budget is this origin)
            # with class-share (how this origin's samples of this class spread over clients)
            props = class_props[ci] * origin_props[:, oi]
            props = props / props.sum() if props.sum() > 0 else np.ones(n_clients) / n_clients
            counts = (props * n).astype(int)
            counts[-1] += n - counts.sum()
            idx = 0
            for k in range(n_clients):
                take = cls_df.iloc[idx: idx + counts[k]]
                client_frames[k].append(take)
                idx += counts[k]

    clients = [pd.concat(f, ignore_index=True) for f in client_frames]
    clients = [c.sample(frac=1.0, random_state=cfg.seed).reset_index(drop=True)
               for c in clients if len(c) > 0]
    return clients


def carve_central_init_set(clients: List[pd.DataFrame], cfg: Config):
    """
    Carves D_init (stratified, disjoint from every client's local pool and
    from D_GTE) used ONCE for centralized CADAR-Net pretraining (3.3.6) and
    CG-GGFS feature selection (3.4). Implemented by removing a stratified
    slice from each client BEFORE local training ever sees it -- guaranteeing
    disjointness by construction, per the paper's stated privacy scope
    (D_init is drawn only from the public benchmark pool, never mixed back).
    """
    init_parts, remaining = [], []
    for c in clients:
        if len(c) < 20:
            remaining.append(c)
            continue
        try:
            keep, init = train_test_split(
                c, test_size=cfg.central_init_frac, stratify=c["class_id"],
                random_state=cfg.seed)
        except ValueError:
            keep, init = train_test_split(c, test_size=cfg.central_init_frac,
                                           random_state=cfg.seed)
        init_parts.append(init)
        remaining.append(keep.reset_index(drop=True))
    d_init = pd.concat(init_parts, ignore_index=True)
    return d_init, remaining


# ==============================================================================
# 3.2  CLIENT-LOCAL PREPROCESSING
# ==============================================================================

CONTINUOUS_COLS = ["duration", "total_bytes", "total_pkts", "mean_pkt_size",
                    "rate", "iat_mean"]


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Sec 3.2.1: fixed shared-vocabulary one-hot encoding (global, pre-partition)."""
    out = df.copy()
    for col, vocab in [("proto", PROTO_VOCAB), ("service", SERVICE_VOCAB),
                        ("tcp_state", TCP_STATE_VOCAB)]:
        for v in vocab:
            out[f"{col}__{v}"] = (out[col] == v).astype(float)
    return out


CATEGORICAL_ENCODED_COLS = (
    [f"proto__{v}" for v in PROTO_VOCAB] +
    [f"service__{v}" for v in SERVICE_VOCAB] +
    [f"tcp_state__{v}" for v in TCP_STATE_VOCAB]
)
UI_NFFS_FEATURE_COLS = CONTINUOUS_COLS + CATEGORICAL_ENCODED_COLS  # dimensionality d


def fit_hampel_params(train_df: pd.DataFrame, cfg: Config) -> Dict[str, Tuple[float, float]]:
    """
    Sec 3.2.4: fits, per continuous column, a local-neighborhood Hampel
    filter over the (temporally ordered) TRAIN split and collapses it to a
    single (global_median, outlier_threshold) pair usable as a fixed,
    reusable transform -- fit once on a reference split, applied anywhere.
    """
    train_sorted = train_df.sort_values("_order_idx")
    k = cfg.hampel_window
    params = {}
    for col in CONTINUOUS_COLS:
        vals = train_sorted[col].values.astype(float)
        n = len(vals)
        med = np.copy(vals)
        mad = np.zeros(n)
        for i in range(n):
            lo, hi = max(0, i - k), min(n, i + k + 1)
            window = vals[lo:hi]
            m = np.median(window)
            med[i] = m
            mad[i] = 1.4826 * np.median(np.abs(window - m)) + 1e-6
        global_med = np.median(med)
        global_mad = np.median(mad) if np.median(mad) > 0 else 1e-6
        params[col] = (global_med, cfg.hampel_n_sigmas * global_mad)
    return params


def apply_hampel(df: pd.DataFrame, params: Dict[str, Tuple[float, float]]) -> pd.DataFrame:
    """Applies previously-fit Hampel (median, threshold) pairs to a dataframe."""
    out = df.copy()
    for col, (global_med, outlier_thresh) in params.items():
        vals = out[col].astype(float).to_numpy(copy=True)
        deviation = np.abs(vals - global_med)
        flagged = deviation > outlier_thresh
        vals[flagged] = global_med
        out[col] = pd.Series(vals, index=out.index)
    return out


def hampel_filter_fit_apply(train_df: pd.DataFrame, apply_df: pd.DataFrame, cfg: Config):
    """Convenience wrapper: fit Hampel params on train_df, apply to apply_df."""
    return apply_hampel(apply_df, fit_hampel_params(train_df, cfg))


def median_iqr_fit(train_df: pd.DataFrame):
    """Eq.(2): median/IQR scaler parameters fit on client-local train split."""
    params = {}
    for col in CONTINUOUS_COLS:
        vals = train_df[col].values.astype(float)
        med = np.median(vals)
        q75, q25 = np.percentile(vals, 75), np.percentile(vals, 25)
        iqr = q75 - q25
        params[col] = (med, iqr)
    return params


def median_iqr_apply(df: pd.DataFrame, params: Dict[str, Tuple[float, float]], eps=1e-6):
    out = df.copy()
    for col, (med, iqr) in params.items():
        out[col] = (out[col] - med) / (iqr + eps)
    return out


def dual_path_balance_raw(train_df: pd.DataFrame, cfg: Config):
    """
    Sec 3.2.6: dual-path imbalance handling on the RAW client-local training
    split. Classes with >= adasyn_min_samples local samples are ADASYN-
    oversampled; sparser classes are left as-is and instead receive an
    inverse-frequency class weight (Eq. 3) applied later in the loss.
    """
    X = train_df[UI_NFFS_FEATURE_COLS].values.astype(np.float32)
    y = train_df["class_id"].values.astype(int)

    counts = np.bincount(y, minlength=cfg.n_classes)
    sparse_classes = {c for c in range(cfg.n_classes)
                       if 0 < counts[c] < cfg.adasyn_min_samples}
    dense_mask = ~np.isin(y, list(sparse_classes))

    if dense_mask.sum() > 0 and len(set(y[dense_mask])) > 1:
        try:
            k_neighbors = max(1, min(5, min(counts[counts >= cfg.adasyn_min_samples]) - 1))
            sampler = ADASYN(random_state=cfg.seed, n_neighbors=k_neighbors)
            X_dense_res, y_dense_res = sampler.fit_resample(X[dense_mask], y[dense_mask])
        except Exception:
            X_dense_res, y_dense_res = X[dense_mask], y[dense_mask]
    else:
        X_dense_res, y_dense_res = X[dense_mask], y[dense_mask]

    X_sparse, y_sparse = X[~dense_mask], y[~dense_mask]
    X_bal = np.concatenate([X_dense_res, X_sparse], axis=0)
    y_bal = np.concatenate([y_dense_res, y_sparse], axis=0)

    # Eq.(3)-style inverse-frequency weights, computed on the ORIGINAL local counts
    n_local = len(y)
    class_weights = np.ones(cfg.n_classes, dtype=np.float32)
    for c in range(cfg.n_classes):
        if counts[c] > 0:
            class_weights[c] = n_local / (cfg.n_classes * counts[c])
    return X_bal, y_bal, class_weights


def preprocess_central_init(d_init: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """
    D_init (Sec 3.3.6/3.4) is drawn once, centrally, from the public benchmark
    pool for CADAR-Net pretraining and CG-GGFS. It must pass through the same
    Sec 3.2 numerical pipeline (Hampel filtering, median/IQR normalization)
    as client-local data -- otherwise raw-scale traffic volumes/rates (which
    can be O(1e2)-O(1e4)) saturate the network's nonlinearities and collapse
    its learned representations. Statistics are fit on D_init itself, since
    this stage is centralized by design (Sec 3.4) rather than client-local.
    """
    hampel_params = fit_hampel_params(d_init, cfg)
    d_init = apply_hampel(d_init, hampel_params)
    scale_params = median_iqr_fit(d_init)
    d_init = median_iqr_apply(d_init, scale_params)
    return d_init, hampel_params, scale_params


@dataclass
class ClientLocalData:
    client_id: int
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    X_train_bal: np.ndarray
    y_train_bal: np.ndarray
    class_weights: np.ndarray
    n_real_local: int  # M_k: real sample count, used ONLY for aggregation weight (3.7.3)


def preprocess_client(client_id: int, client_df: pd.DataFrame, cfg: Config) -> ClientLocalData:
    """Full Section 3.2 pipeline for a single federated client."""
    vc = client_df["class_id"].value_counts()
    can_stratify = client_df["class_id"].nunique() > 1 and vc.min() >= 2
    train_df, val_df = train_test_split(
        client_df, test_size=cfg.client_val_frac,
        stratify=client_df["class_id"] if can_stratify else None,
        random_state=cfg.seed)
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)

    # 3.2.4 Hampel filtering (fit on train, applied to both)
    train_df = hampel_filter_fit_apply(train_df, train_df, cfg)
    val_df = hampel_filter_fit_apply(train_df, val_df, cfg)

    # 3.2.5 median/IQR normalization (fit on train, applied to both)
    scale_params = median_iqr_fit(train_df)
    train_df = median_iqr_apply(train_df, scale_params)
    val_df = median_iqr_apply(val_df, scale_params)

    # 3.2.6 dual-path ADASYN / class-weight balancing (raw feature space)
    X_bal, y_bal, class_weights = dual_path_balance_raw(train_df, cfg)

    return ClientLocalData(
        client_id=client_id, train_df=train_df, val_df=val_df,
        X_train_bal=X_bal, y_train_bal=y_bal, class_weights=class_weights,
        n_real_local=len(train_df),
    )


# ==============================================================================
# 3.3  CONTEXT-ADAPTIVE DUAL-STREAM ATTENTIVE RECURRENT NETWORK (CADAR-Net)
# ==============================================================================

def build_windows(df: pd.DataFrame, cfg: Config) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sliding-window construction (Sec 3.3, 'Sequence Construction'). Windows
    are built independently per dataset-origin sub-sequence so no window
    mixes TON_IoT- and CICIoT2023-origin flows. Returns:
      X_windows : (n_windows, L, d)      raw harmonized features per step
      y_windows : (n_windows,)           window label = last-flow label
      origin_windows : (n_windows,)      0 = TON_IoT, 1 = CICIoT2023
    """
    L, S = cfg.window_len, cfg.window_stride
    X_all, y_all, o_all = [], [], []
    for origin, sub in df.groupby("origin"):
        sub = sub.sort_values("_order_idx")
        feats = sub[UI_NFFS_FEATURE_COLS].values.astype(np.float32)
        labels = sub["class_id"].values.astype(int)
        n = len(sub)
        if n < L:
            continue
        origin_flag = 0 if origin == "TON_IoT" else 1
        for start in range(0, n - L + 1, S):
            X_all.append(feats[start:start + L])
            y_all.append(labels[start + L - 1])           # window label
            o_all.append(origin_flag)
    if not X_all:
        return (np.zeros((0, L, len(UI_NFFS_FEATURE_COLS)), dtype=np.float32),
                np.zeros((0,), dtype=int), np.zeros((0,), dtype=int))
    return np.stack(X_all), np.array(y_all), np.array(o_all)


def compute_context_vectors(X_windows: np.ndarray, origin_windows: np.ndarray,
                             cfg: Config) -> np.ndarray:
    """
    Eq.(4): label-free client-context vector c = [origin_onehot, mean, std,
    rate_mean, entropy]. Computed purely from window feature content + known
    origin -- never from labels -- so it is identically computable at
    train and inference time.
    """
    idx_vol = UI_NFFS_FEATURE_COLS.index("total_bytes")
    idx_rate = UI_NFFS_FEATURE_COLS.index("rate")
    idx_proto_start = UI_NFFS_FEATURE_COLS.index(f"proto__{PROTO_VOCAB[0]}")
    idx_proto_end = idx_proto_start + len(PROTO_VOCAB)

    n = X_windows.shape[0]
    ctx = np.zeros((n, cfg.context_dim), dtype=np.float32)
    origin_onehot = np.stack([1 - origin_windows, origin_windows], axis=1).astype(np.float32)
    vol = X_windows[:, :, idx_vol]
    rate = X_windows[:, :, idx_rate]
    proto_probs = X_windows[:, :, idx_proto_start:idx_proto_end].mean(axis=1)
    proto_probs = proto_probs / (proto_probs.sum(axis=1, keepdims=True) + 1e-8)
    entropy = -(proto_probs * np.log(proto_probs + 1e-8)).sum(axis=1)   # Eq.(4)

    ctx[:, 0:2] = origin_onehot
    ctx[:, 2] = vol.mean(axis=1)
    ctx[:, 3] = vol.std(axis=1)
    ctx[:, 4] = rate.mean(axis=1)
    ctx[:, 5] = entropy
    return ctx


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding for the trunk stream (Sec 3.3.1)."""

    def __init__(self, dim: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, dim)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe)

    def forward(self, seq_len: int, batch: int, device):
        return self.pe[:seq_len].unsqueeze(0).expand(batch, -1, -1).to(device)


class CADARNet(nn.Module):
    """
    Context-Adaptive Dual-stream Attentive Recurrent Network.

      3.3.1 Dual-stream nonlinear-positional encoder (branch + trunk, Eq.5)
      3.3.2 Context-conditioned feature attention                  (Eq.6)
      3.3.3 GRU-based temporal encoding                            (Eq.7)
      3.3.4 Context-conditioned temporal attention                 (Eq.8)
      3.3.5 Adaptive gated fusion                                  (Eq.9)
    """

    def __init__(self, in_dim: int, cfg: Config):
        super().__init__()
        self.cfg = cfg
        H_b, H_t, H_f, H_g, C = (cfg.branch_hidden, cfg.trunk_hidden,
                                  cfg.fusion_dim, cfg.gru_hidden, cfg.context_dim)

        # --- 3.3.1 dual-stream nonlinear-positional encoder ---
        self.branch = nn.Sequential(nn.Linear(in_dim, H_b), nn.ReLU(),
                                     nn.Linear(H_b, H_f), nn.ReLU())
        self.pos_enc = SinusoidalPositionalEncoding(H_t)
        self.trunk = nn.Sequential(nn.Linear(H_t, H_t), nn.ReLU(),
                                    nn.Linear(H_t, H_f), nn.ReLU())

        # --- 3.3.2 context-conditioned feature attention ---
        self.feat_attn = nn.Sequential(
            nn.Linear(H_f + C, H_f), nn.Tanh(), nn.Linear(H_f, H_f))

        # --- 3.3.3 GRU temporal encoder ---
        self.gru = nn.GRU(H_f, H_g, batch_first=True)

        # --- 3.3.4 context-conditioned temporal attention ---
        self.temp_attn = nn.Sequential(
            nn.Linear(H_g + C, H_g), nn.Tanh(), nn.Linear(H_g, 1))

        # --- 3.3.5 adaptive gated fusion ---
        self.feat_stream_proj = nn.Linear(H_f, H_g)
        self.gate = nn.Sequential(nn.Linear(2 * H_g + C, H_g), nn.Sigmoid())

        self.out_dim = H_g

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        """
        x   : (B, L, d)  raw harmonized window features
        ctx : (B, C)     label-free context vector (Eq.4)
        returns h : (B, H_g)  context-adaptive window representation
        """
        B, L, _ = x.shape
        device = x.device

        # 3.3.1: elementwise branch/trunk fusion -> Z  (Eq.5)
        branch_out = self.branch(x)                              # (B, L, H_f)
        pos = self.pos_enc(L, B, device)                          # (B, L, H_t)
        trunk_out = self.trunk(pos)                                # (B, L, H_f)
        Z = branch_out * trunk_out                                  # (B, L, H_f)  Eq.5

        # 3.3.2: context-conditioned feature attention  (Eq.6)
        ctx_rep = ctx.unsqueeze(1).expand(-1, L, -1)               # (B, L, C)
        feat_scores = self.feat_attn(torch.cat([Z, ctx_rep], dim=-1))
        feat_weights = torch.softmax(feat_scores, dim=-1)
        Z_att = Z * feat_weights                                    # (B, L, H_f)

        # 3.3.3: GRU temporal encoding  (Eq.7)
        H_seq, _ = self.gru(Z_att)                                  # (B, L, H_g)

        # 3.3.4: context-conditioned temporal attention  (Eq.8)
        temp_scores = self.temp_attn(torch.cat([H_seq, ctx_rep], dim=-1)).squeeze(-1)  # (B, L)
        temp_weights = torch.softmax(temp_scores, dim=-1).unsqueeze(-1)                # (B, L, 1)
        temporal_repr = (H_seq * temp_weights).sum(dim=1)                              # (B, H_g)

        # 3.3.5: adaptive gated fusion  (Eq.9)
        feature_repr = self.feat_stream_proj(Z_att.mean(dim=1))                        # (B, H_g)
        gate_in = torch.cat([feature_repr, temporal_repr, ctx], dim=-1)
        g = self.gate(gate_in)                                                          # (B, H_g)
        h = g * temporal_repr + (1 - g) * feature_repr
        return h


class CADARNetWithHead(nn.Module):
    """CADAR-Net + a light classification head, used ONLY for the one-time
    central pretraining objective of Sec 3.3.6 (never for federated rounds)."""

    def __init__(self, in_dim: int, cfg: Config):
        super().__init__()
        self.encoder = CADARNet(in_dim, cfg)
        self.head = nn.Linear(self.encoder.out_dim, cfg.n_classes)

    def forward(self, x, ctx):
        h = self.encoder(x, ctx)
        return self.head(h), h


def pretrain_cadar_net_centrally(d_init_windows, cfg: Config) -> CADARNet:
    """
    Sec 3.3.6: CADAR-Net is trained end-to-end ONCE, centrally, on D_init,
    then frozen and broadcast to all clients. Class weights follow the same
    inverse-frequency scheme as Eq.(3).
    """
    X, y, ctx = d_init_windows
    device = torch.device(cfg.device)
    model = CADARNetWithHead(X.shape[-1], cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.central_pretrain_lr)

    counts = np.bincount(y, minlength=cfg.n_classes)
    weights = np.where(counts > 0, len(y) / (cfg.n_classes * np.maximum(counts, 1)), 1.0)
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)

    X_t = torch.tensor(X, dtype=torch.float32, device=device)
    ctx_t = torch.tensor(ctx, dtype=torch.float32, device=device)
    y_t = torch.tensor(y, dtype=torch.long, device=device)

    n = X_t.shape[0]
    batch_size = min(256, max(1, n))
    model.train()
    for epoch in range(cfg.central_pretrain_epochs):
        perm = torch.randperm(n, device=device)
        total_loss = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            logits, _ = model(X_t[idx], ctx_t[idx])
            loss = F.cross_entropy(logits, y_t[idx], weight=class_weights)  # Eq.(3)-style
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(idx)
        print(f"  [CADAR-Net central pretrain] epoch {epoch+1}/{cfg.central_pretrain_epochs} "
              f"loss={total_loss/n:.4f}")
    model.eval()
    for p in model.encoder.parameters():
        p.requires_grad_(False)
    return model.encoder


@torch.no_grad()
def encode_windows(encoder: CADARNet, X: np.ndarray, ctx: np.ndarray,
                    cfg: Config, batch_size: int = 512) -> np.ndarray:
    """Sec 3.3.6, Eq.(12): apply the FROZEN encoder to produce representations R_k."""
    device = torch.device(cfg.device)
    encoder = encoder.to(device)
    reps = []
    for i in range(0, len(X), batch_size):
        xb = torch.tensor(X[i:i + batch_size], dtype=torch.float32, device=device)
        cb = torch.tensor(ctx[i:i + batch_size], dtype=torch.float32, device=device)
        reps.append(encoder(xb, cb).cpu().numpy())
    return np.concatenate(reps, axis=0) if reps else np.zeros((0, encoder.out_dim))


def representation_space_balance(R: np.ndarray, y: np.ndarray, cfg: Config):
    """
    Eq.(13)-(14): dual-path balancing applied to FIXED-LENGTH representation
    vectors (post CADAR-Net), avoiding interpolation inside a raw temporal
    sequence. Classes with >= adasyn_min_samples local representations are
    ADASYN-oversampled in representation space; sparser classes fall back to
    class weighting (handled by the caller via class_weights).
    """
    counts = np.bincount(y, minlength=cfg.n_classes)
    sparse_classes = {c for c in range(cfg.n_classes)
                       if 0 < counts[c] < cfg.adasyn_min_samples}
    dense_mask = ~np.isin(y, list(sparse_classes))

    if dense_mask.sum() > 0 and len(set(y[dense_mask])) > 1:
        try:
            k_neighbors = max(1, min(5, min(counts[counts >= cfg.adasyn_min_samples]) - 1))
            sampler = ADASYN(random_state=cfg.seed, n_neighbors=k_neighbors)
            R_dense_res, y_dense_res = sampler.fit_resample(R[dense_mask], y[dense_mask])
        except Exception:
            R_dense_res, y_dense_res = R[dense_mask], y[dense_mask]
    else:
        R_dense_res, y_dense_res = R[dense_mask], y[dense_mask]

    R_sparse, y_sparse = R[~dense_mask], y[~dense_mask]
    R_bal = np.concatenate([R_dense_res, R_sparse], axis=0)
    y_bal = np.concatenate([y_dense_res, y_sparse], axis=0)

    n_local = len(y)
    class_weights = np.ones(cfg.n_classes, dtype=np.float32)
    for c in range(cfg.n_classes):
        if counts[c] > 0:
            class_weights[c] = n_local / (cfg.n_classes * counts[c])
    return R_bal, y_bal, class_weights


# ==============================================================================
# 3.4  CONTEXT-GUIDED CHAOTIC GRASSHOPPER-GOLD RUSH FEATURE SELECTION (CG-GGFS)
# ==============================================================================

def _logistic_chaotic_map(n_pop: int, dim: int, mu: float = 3.99, x0: float = 0.7):
    """Eq.(15): logistic chaotic map population initialization."""
    seq = np.zeros((n_pop, dim))
    x = np.full(dim, x0) + np.linspace(0, 1e-3, dim)  # tiny offsets to decorrelate dims
    for i in range(n_pop):
        x = mu * x * (1 - x)
        seq[i] = x
    return seq  # in (0,1), used as continuous latent position


def _sigmoid_transfer(pos: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Eq.(19): sigmoid transfer -> binary mask."""
    prob = 1.0 / (1.0 + np.exp(-pos))
    return (rng.random(pos.shape) < prob).astype(np.int8)


def _hamming_diversity(masks: np.ndarray) -> float:
    """Mean pairwise Hamming distance among binary masks (Step 4)."""
    n = masks.shape[0]
    if n < 2:
        return 0.0
    d = masks.shape[1]
    total, cnt = 0.0, 0
    for i in range(n):
        for j in range(i + 1, n):
            total += np.sum(masks[i] != masks[j]) / d
            cnt += 1
    return total / max(cnt, 1)


def _fitness(mask: np.ndarray, R_init: np.ndarray, y_init: np.ndarray,
             origin_init: np.ndarray, context_proto: np.ndarray,
             cfg: Config) -> float:
    """
    Eq.(21): multi-criteria cross-origin fitness (MINIMIZED).
      criterion 1: 1 - macro-F1 of a lightweight surrogate MLP (stratified 3-fold CV)
      criterion 2: redundancy (mean abs pairwise correlation among selected feats)
      criterion 3: normalized subset size (compactness pressure)
      criterion 4: cross-origin generalization inconsistency
    subject to size <= tau * d (else heavily penalized / rejected).
    """
    d = mask.shape[0]
    sel = np.where(mask == 1)[0]
    w1, w2, w3, w4 = cfg.ggfs_fitness_w

    if len(sel) == 0 or len(sel) > cfg.ggfs_size_penalty_cap * d:
        return 10.0  # reject: infeasible / oversized candidate

    Rs = R_init[:, sel]

    # criterion 1: surrogate macro-F1 via stratified 3-fold CV
    try:
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=cfg.seed)
        f1s = []
        for tr_idx, te_idx in skf.split(Rs, y_init):
            clf = MLPClassifier(hidden_layer_sizes=(32,), max_iter=60,
                                 random_state=cfg.seed, early_stopping=False)
            clf.fit(Rs[tr_idx], y_init[tr_idx])
            pred = clf.predict(Rs[te_idx])
            f1s.append(f1_score(y_init[te_idx], pred, average="macro", zero_division=0))
        macro_f1 = float(np.mean(f1s))
    except Exception:
        macro_f1 = 0.0

    # criterion 2: redundancy
    if len(sel) > 1:
        corr = np.corrcoef(Rs, rowvar=False)
        iu = np.triu_indices_from(corr, k=1)
        redundancy = float(np.nanmean(np.abs(corr[iu]))) if len(iu[0]) > 0 else 0.0
        redundancy = 0.0 if math.isnan(redundancy) else redundancy
    else:
        redundancy = 0.0

    # criterion 3: normalized subset size
    size_term = len(sel) / d

    # criterion 4: cross-origin generalization consistency
    ton_mask, cic_mask = origin_init == 0, origin_init == 1
    cross_term = 0.0
    if ton_mask.sum() > 5 and cic_mask.sum() > 5:
        try:
            clf_t = MLPClassifier(hidden_layer_sizes=(32,), max_iter=60, random_state=cfg.seed)
            clf_t.fit(Rs[ton_mask], y_init[ton_mask])
            f1_on_cic = f1_score(y_init[cic_mask], clf_t.predict(Rs[cic_mask]),
                                  average="macro", zero_division=0)
            clf_c = MLPClassifier(hidden_layer_sizes=(32,), max_iter=60, random_state=cfg.seed)
            clf_c.fit(Rs[cic_mask], y_init[cic_mask])
            f1_on_ton = f1_score(y_init[ton_mask], clf_c.predict(Rs[ton_mask]),
                                  average="macro", zero_division=0)
            cross_term = 1.0 - 0.5 * (f1_on_cic + f1_on_ton)   # inconsistency (lower=better)
        except Exception:
            cross_term = 0.5
    return w1 * (1 - macro_f1) + w2 * redundancy + w3 * size_term + w4 * cross_term


def cg_ggfs_select(R_init: np.ndarray, y_init: np.ndarray, origin_init: np.ndarray,
                    cfg: Config) -> Tuple[np.ndarray, Dict]:
    """
    Full CG-GGFS procedure (Steps 1-7, Sec 3.4). Runs ONCE, centrally, over
    the representation set R_init computed from D_init through the frozen
    CADAR-Net encoder. Returns (best_binary_mask, history_dict).
    """
    rng = np.random.default_rng(cfg.seed)
    d = R_init.shape[1]
    n_pop, n_iter = cfg.ggfs_population, cfg.ggfs_iterations
    context_proto = R_init.mean(axis=0)  # mean context prototype over D_init reps

    # Step 1: chaotic init -> continuous latent positions
    pos = (_logistic_chaotic_map(n_pop, d) - 0.5) * 4.0    # rescale to ~[-2,2]
    masks = np.array([_sigmoid_transfer(pos[i], rng) for i in range(n_pop)])

    fitness = np.array([_fitness(masks[i], R_init, y_init, origin_init, context_proto, cfg)
                         for i in range(n_pop)])
    elite_idx = int(np.argmin(fitness))
    elite_pos, elite_fit = pos[elite_idx].copy(), fitness[elite_idx]

    archive_pos, archive_fit = [elite_pos.copy()], [elite_fit]
    fit_history, div_history, op_history = [elite_fit], [], []
    lag_buffer = [elite_fit] * cfg.ggfs_lag

    for t in range(n_iter):
        centroid = pos.mean(axis=0)
        diversity = _hamming_diversity(masks)
        div_history.append(diversity)

        improvement = lag_buffer[-cfg.ggfs_lag] - elite_fit  # positive => improved (Step 4)
        # Step 4: adaptive switching (Eq.20)
        if improvement > cfg.ggfs_improve_thresh and diversity > cfg.ggfs_diversity_thresh:
            op = "goldrush"
        elif improvement <= cfg.ggfs_improve_thresh and diversity <= cfg.ggfs_diversity_thresh:
            op = "grasshopper"
        else:
            op = "goldrush" if (t % 2 == 0) else "grasshopper"
        op_history.append(op)

        new_pos = pos.copy()
        if op == "goldrush":
            # Step 2: context-guided Gold Rush search (Eq.16)
            for i in range(n_pop):
                sel = np.where(masks[i] == 1)[0]
                if len(sel) > 0:
                    cand_repr = R_init[:, sel].mean(axis=1)
                    relevance = abs(np.corrcoef(cand_repr, y_init)[0, 1]) if len(sel) else 0.0
                    relevance = 0.0 if math.isnan(relevance) else relevance
                    proto_sel = context_proto[sel]
                    align = float(np.dot(proto_sel, proto_sel) /
                                   (np.linalg.norm(proto_sel) * np.linalg.norm(context_proto[sel]) + 1e-8))
                else:
                    relevance, align = 0.0, 0.0
                redundancy_term = 1 - (fitness[i] if not math.isnan(fitness[i]) else 0.5)
                scalar = cfg.ggfs_lambda_context * (0.4 * align + 0.4 * relevance + 0.2 * redundancy_term)
                step = 0.5 * (1 - t / n_iter)
                r1, r2 = rng.random(d), rng.random(d)
                new_pos[i] = pos[i] + step * scalar * (r1 * (elite_pos - pos[i]) +
                                                         r2 * (centroid - pos[i]))
        else:
            # Step 3: binary Grasshopper refinement (Eq.17-18)
            c_coef = 0.9 - t * (0.9 - 0.1) / max(1, n_iter)  # linearly decreasing
            target = archive_pos[int(np.argmin(archive_fit))]
            for i in range(n_pop):
                r1, r2 = rng.random(d), rng.random(d)
                new_pos[i] = c_coef * (r1 * (elite_pos - pos[i]) + r2 * (target - pos[i])) + pos[i]

        new_pos = np.clip(new_pos, -4.0, 4.0)
        new_masks = np.array([_sigmoid_transfer(new_pos[i], rng) for i in range(n_pop)])
        new_fitness = np.array([_fitness(new_masks[i], R_init, y_init, origin_init,
                                          context_proto, cfg) for i in range(n_pop)])

        # greedy replacement
        improve_mask = new_fitness < fitness
        pos[improve_mask] = new_pos[improve_mask]
        masks[improve_mask] = new_masks[improve_mask]
        fitness[improve_mask] = new_fitness[improve_mask]

        cur_best = int(np.argmin(fitness))
        if fitness[cur_best] < elite_fit:
            elite_fit = fitness[cur_best]
            elite_pos = pos[cur_best].copy()

        # Step 6: elite archive (ascending fitness, bounded size)
        archive_pos.append(elite_pos.copy())
        archive_fit.append(elite_fit)
        if len(archive_fit) > 10:
            order = np.argsort(archive_fit)[:10]
            archive_pos = [archive_pos[i] for i in order]
            archive_fit = [archive_fit[i] for i in order]

        lag_buffer.append(elite_fit)
        fit_history.append(elite_fit)
        print(f"  [CG-GGFS] iter {t+1}/{n_iter} op={op:11s} best_fit={elite_fit:.4f} "
              f"diversity={diversity:.3f}")

    best_idx = int(np.argmin(archive_fit))
    best_pos = archive_pos[best_idx]
    best_mask = _sigmoid_transfer(best_pos, rng)
    if best_mask.sum() == 0:  # guard against degenerate empty mask
        best_mask[np.argsort(-np.abs(best_pos))[:max(1, d // 4)]] = 1

    history = {"fitness": fit_history, "diversity": div_history, "operator": op_history}
    return best_mask.astype(bool), history


def apply_feature_mask(R: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Sec 3.4 Step 7: broadcast mask applied by every client to its local reps."""
    return R[:, mask]


# ==============================================================================
# 3.5  ADVERSARY MODEL  --  label-flipping / data-poisoning / Byzantine updates
# ==============================================================================

def apply_label_flipping(y: np.ndarray, cfg: Config, rng: np.random.Generator) -> np.ndarray:
    """Randomly reassigns a compromised client's labels to a different class."""
    y2 = y.copy()
    flip_mask = rng.random(len(y2)) < 0.8
    for i in np.where(flip_mask)[0]:
        choices = [c for c in range(cfg.n_classes) if c != y2[i]]
        y2[i] = rng.choice(choices)
    return y2


def apply_data_poisoning(X: np.ndarray, rng: np.random.Generator, scale=3.0) -> np.ndarray:
    """Injects strong additive noise into a compromised client's local features."""
    return X + rng.normal(0, scale, size=X.shape).astype(np.float32)


def corrupt_update(update: Dict[str, torch.Tensor], mode: str,
                    rng: np.random.Generator) -> Dict[str, torch.Tensor]:
    """
    Sec 3.5: Byzantine update corruption applied to an honestly-trained
    local update, u_k = arbitrary adversarial perturbation of a legitimate
    update. Modes: sign_flip, gaussian (arbitrary), scaled.
    """
    corrupted = {}
    for k, v in update.items():
        if mode == "sign_flip":
            corrupted[k] = -v * 3.0
        elif mode == "gaussian":
            corrupted[k] = torch.randn_like(v) * v.std().clamp(min=1e-3) * 5.0
        elif mode == "scaled":
            corrupted[k] = v * 10.0
        else:
            corrupted[k] = v
    return corrupted


# ==============================================================================
# 3.7.1  LOCAL DEEP IDS CLASSIFIER (LD-IDS)
# ==============================================================================

class LDIDS(nn.Module):
    """Two-hidden-layer MLP with GroupNorm (Sec 3.7.1, Eq.29)."""

    def __init__(self, in_dim: int, cfg: Config):
        super().__init__()
        h1, h2 = cfg.ld_ids_hidden
        g1 = max(1, math.gcd(h1, 8))
        g2 = max(1, math.gcd(h2, 8))
        self.net = nn.Sequential(
            nn.Linear(in_dim, h1), nn.GroupNorm(g1, h1), nn.ReLU(),
            nn.Linear(h1, h2), nn.GroupNorm(g2, h2), nn.ReLU(),
            nn.Linear(h2, cfg.n_classes),
        )

    def forward(self, x):
        return self.net(x)   # logits; softmax (Eq.29) applied via cross-entropy / at inference


def get_flat_params(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.data.view(-1) for p in model.parameters()])


def set_flat_params(model: nn.Module, flat: torch.Tensor):
    idx = 0
    for p in model.parameters():
        n = p.numel()
        p.data.copy_(flat[idx:idx + n].view_as(p))
        idx += n


def state_dict_diff(new_sd: Dict[str, torch.Tensor],
                     old_sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """u_k = W_k^{local} - W_global (Sec 3.7.3)."""
    return {k: (new_sd[k] - old_sd[k]).clone() for k in new_sd}


def local_train_ld_ids(global_state: Dict[str, torch.Tensor], X: np.ndarray, y: np.ndarray,
                        class_weights: np.ndarray, cfg: Config) -> Dict[str, torch.Tensor]:
    """
    Sec 3.7.2: client-local LD-IDS training for E local epochs, class-weighted
    cross-entropy (Eq.30), Adam optimizer. Returns the raw update u_k
    (delta from the initializing global model) -- validation/trust/consensus/
    aggregation are NOT performed here (exclusively Sec 3.6's responsibility).
    """
    device = torch.device(cfg.device)
    model = LDIDS(X.shape[1], cfg).to(device)
    model.load_state_dict({k: v.clone() for k, v in global_state.items()})
    old_sd = {k: v.clone() for k, v in model.state_dict().items()}

    opt = torch.optim.Adam(model.parameters(), lr=cfg.local_lr)
    cw = torch.tensor(class_weights, dtype=torch.float32, device=device)

    X_t = torch.tensor(X, dtype=torch.float32, device=device)
    y_t = torch.tensor(y, dtype=torch.long, device=device)
    n = len(y_t)
    bs = cfg.local_batch_size

    model.train()
    for _ in range(cfg.local_epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            logits = model(X_t[idx])
            loss = F.cross_entropy(logits, y_t[idx], weight=cw)   # Eq.(30)
            loss.backward()
            opt.step()

    new_sd = {k: v.clone() for k, v in model.state_dict().items()}
    update = state_dict_diff(new_sd, old_sd)
    return update


# ==============================================================================
# 3.6  BLOCKCHAIN-ENABLED FEDERATED LEARNING FRAMEWORK  (MSCG-TA)
# ==============================================================================

def _flatten_update(update: Dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.cat([v.view(-1) for v in update.values()])


def magnitude_validation_scores(flat_updates: List[torch.Tensor]) -> np.ndarray:
    """
    Eq.(22)-(23): magnitude validation via median/MAD of update norms
    (robust to a bounded fraction of colluding outliers).
    """
    norms = np.array([u.norm().item() for u in flat_updates])
    med = np.median(norms)
    mad = 1.4826 * np.median(np.abs(norms - med)) + 1e-6           # Eq.(22)
    scores = 1.0 / (1.0 + np.abs(norms - med) / mad)                # Eq.(23)
    return scores


def directional_validation_scores(flat_updates: List[torch.Tensor]) -> np.ndarray:
    """
    Sec 3.6.3 second signal: cosine similarity of each client's update to the
    coordinate-wise median update across all clients (robust reference point),
    rescaled to [0,1].
    """
    stacked = torch.stack(flat_updates, dim=0)              # (K, P)
    coord_median = stacked.median(dim=0).values             # (P,)
    scores = np.zeros(len(flat_updates))
    med_norm = coord_median.norm().item() + 1e-8
    for i, u in enumerate(flat_updates):
        cos = torch.dot(u, coord_median).item() / (u.norm().item() * med_norm + 1e-8)
        scores[i] = (cos + 1.0) / 2.0                        # rescale [-1,1] -> [0,1]
    return scores


def combined_validation_score(mag_scores: np.ndarray, dir_scores: np.ndarray,
                               cfg: Config) -> np.ndarray:
    """Eq.(24): v_k = alpha * mag_k + (1 - alpha) * dir_k."""
    return cfg.validation_alpha * mag_scores + (1 - cfg.validation_alpha) * dir_scores


class TrustLedger:
    """
    Maintains cumulative per-client trust (Eq.25) and the append-only,
    (simulated) PBFT-committed ledger of round records (Eq.26).
    """

    def __init__(self, n_clients: int, cfg: Config):
        self.cfg = cfg
        self.trust = np.zeros(n_clients, dtype=np.float64)
        self.records: List[Dict] = []

    def update_trust(self, client_id: int, validation_score: float, passed: bool):
        """Eq.(25): exponential-smoothing trust update, conditional on pass/fail."""
        rho = self.cfg.trust_memory
        prev = self.trust[client_id]
        if passed:
            self.trust[client_id] = rho * prev + (1 - rho) * validation_score
        else:
            self.trust[client_id] = self.cfg.trust_decay * prev   # geometric decay, no v_k mix-in
        return self.trust[client_id]

    def commit_record(self, record: Dict):
        self.records.append(record)


def pbft_consensus_commit(record: Dict, cfg: Config,
                           rng: np.random.Generator) -> bool:
    """
    Sec 3.6.4: simplified permissioned PBFT simulation. A committee of n
    validators (up to f Byzantine, n >= 3f+1) votes on whether to commit the
    ALREADY-COMPUTED validation/trust record. Honest validators always agree
    with a correctly computed record (consensus secures agreement on the
    record, it does not itself (re)judge statistical legitimacy -- see 3.6.4).
    Byzantine validators vote adversarially at random. Commit iff >= 2f+1
    validators agree.
    """
    n, f = cfg.pbft_validators, cfg.pbft_byzantine_tolerance
    assert n >= 3 * f + 1, "PBFT requires n >= 3f + 1"
    byzantine_validators = rng.choice(n, size=f, replace=False)
    votes = 0
    for v in range(n):
        if v in byzantine_validators:
            votes += int(rng.random() < 0.5)          # adversarial / arbitrary vote
        else:
            votes += 1                                  # honest validator agrees with record
    return votes >= (2 * f + 1)


def mscg_ta_round(client_updates: Dict[int, Dict[str, torch.Tensor]],
                   client_volumes: Dict[int, int],
                   ledger: TrustLedger, round_idx: int, cfg: Config,
                   rng: np.random.Generator):
    """
    Full Sec 3.6 pipeline for one federated round:
      1. multi-signal validation (3.6.3)               -> v_k
      2. cumulative trust update (3.6.3, Eq.25)         -> T_k
      3. ledger record assembly + PBFT commit (3.6.4)   -> R_k committed?
      4. trust-aware consensus-gated aggregation (3.6.5) -> weights, eligible set
    Returns: aggregation_weights (dict client_id->weight, normalized over
    eligible+committed clients), eligible_set, per-client diagnostics.
    """
    client_ids = list(client_updates.keys())
    flat_updates = [_flatten_update(client_updates[c]) for c in client_ids]

    mag_scores = magnitude_validation_scores(flat_updates)
    dir_scores = directional_validation_scores(flat_updates)
    val_scores = combined_validation_score(mag_scores, dir_scores, cfg)   # Eq.(24)

    diagnostics = {}
    raw_weights = {}
    eligible = []

    for i, cid in enumerate(client_ids):
        v_k = float(val_scores[i])
        passed = v_k >= cfg.validation_threshold
        trust = ledger.update_trust(cid, v_k, passed)                     # Eq.(25)

        record = {
            "client_id": cid, "round": round_idx,
            "update_hash": hash(flat_updates[i].numpy().tobytes()),
            "trust": trust, "validation_score": v_k, "passed": passed,
        }                                                                   # Eq.(26)
        committed = pbft_consensus_commit(record, cfg, rng)                 # 3.6.4
        record["committed"] = committed
        ledger.commit_record(record)

        diagnostics[cid] = {"mag": float(mag_scores[i]), "dir": float(dir_scores[i]),
                             "validation_score": v_k, "trust": trust,
                             "passed": passed, "committed": committed}

        if passed and committed:                                            # 3.6.5: E_t
            eligible.append(cid)
            raw_weights[cid] = trust * v_k * client_volumes[cid]            # Eq.(27)

    total = sum(raw_weights.values())
    if total <= 0:
        # safety fallback: if nobody passes (e.g. extreme attack), fall back
        # to uniform weighting over the highest-trust half of submitters so
        # the round still produces a usable global update.
        order = sorted(client_ids, key=lambda c: ledger.trust[c], reverse=True)
        eligible = order[: max(1, len(order) // 2)]
        raw_weights = {c: 1.0 for c in eligible}
        total = float(len(eligible))

    agg_weights = {c: w / total for c, w in raw_weights.items()}            # Eq.(28) normalizer
    return agg_weights, eligible, diagnostics


def aggregate_global_model(global_state: Dict[str, torch.Tensor],
                            client_updates: Dict[int, Dict[str, torch.Tensor]],
                            agg_weights: Dict[int, float]) -> Dict[str, torch.Tensor]:
    """Eq.(28): W_global^{t+1} = W_global^t + sum_k w_k * u_k."""
    new_state = {k: v.clone() for k, v in global_state.items()}
    for cid, weight in agg_weights.items():
        for k in new_state:
            new_state[k] += weight * client_updates[cid][k]
    return new_state


def fedavg_aggregate(global_state: Dict[str, torch.Tensor],
                      client_updates: Dict[int, Dict[str, torch.Tensor]],
                      client_volumes: Dict[int, int]) -> Dict[str, torch.Tensor]:
    """Plain sample-count-weighted FedAvg baseline (no validation/trust/consensus)."""
    total = sum(client_volumes[c] for c in client_updates)
    new_state = {k: v.clone() for k, v in global_state.items()}
    for cid, upd in client_updates.items():
        w = client_volumes[cid] / total
        for k in new_state:
            new_state[k] += w * upd[k]
    return new_state


# ==============================================================================
# 3.8  GLOBAL IDS DETECTION / INFERENCE
# ==============================================================================

@torch.no_grad()
def global_inference(encoder: CADARNet, feature_mask: np.ndarray,
                      classifier_state: Dict[str, torch.Tensor],
                      X_windows: np.ndarray, ctx_windows: np.ndarray, cfg: Config):
    """
    Sec 3.8.2-3.8.3: full deployed pipeline (frozen encoder -> frozen feature
    mask -> federated LD-IDS) applied to unseen traffic windows. Returns
    9-class predictions (Eq.31/argmax) and the collapsed binary Benign/Attack
    decision (Eq.32).
    """
    R = encode_windows(encoder, X_windows, ctx_windows, cfg)     # Eq.(12)-style
    R_sel = apply_feature_mask(R, feature_mask)                  # 3.4 Step 7

    device = torch.device(cfg.device)
    model = LDIDS(R_sel.shape[1], cfg).to(device)
    model.load_state_dict(classifier_state)
    model.eval()

    logits = model(torch.tensor(R_sel, dtype=torch.float32, device=device))
    probs = torch.softmax(logits, dim=-1).cpu().numpy()          # Eq.(31)
    y_pred = probs.argmax(axis=1)
    benign_id = 0
    binary_pred = (y_pred != benign_id).astype(int)              # Eq.(32)
    return y_pred, binary_pred, probs


# ==============================================================================
# 4.  EXPERIMENT DRIVER: harmonization -> CADAR-Net -> CG-GGFS -> MSCG-TA
# ==============================================================================

def evaluate_global(y_true, y_pred, cfg: Config, verbose_label="") -> Dict:
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0,
                             labels=list(range(cfg.n_classes)))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(cfg.n_classes)))

    benign_id = 0
    y_true_bin = (np.array(y_true) != benign_id).astype(int)
    y_pred_bin = (np.array(y_pred) != benign_id).astype(int)
    tn = np.sum((y_true_bin == 0) & (y_pred_bin == 0))
    fp = np.sum((y_true_bin == 0) & (y_pred_bin == 1))
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    if verbose_label:
        print(f"\n[{verbose_label}] acc={acc*100:.2f}%  precision={prec*100:.2f}%  "
              f"recall={rec*100:.2f}%  macro-F1={f1_macro*100:.2f}%  FPR={fpr*100:.2f}%")
        for i, cname in enumerate(cfg.class_names):
            print(f"    {cname:16s} F1={per_class_f1[i]*100:5.2f}%")

    return {"accuracy": acc, "precision": prec, "recall": rec, "macro_f1": f1_macro,
            "per_class_f1": per_class_f1.tolist(), "fpr": fpr, "confusion_matrix": cm.tolist()}


def run_full_experiment(cfg: Config = CFG):
    t0 = time.time()
    set_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    device = torch.device(cfg.device)
    print(f"Device: {device}\n")

    # ---------------- Section 3.1: harmonization + partitioning ----------------
    print("=" * 78 + "\n[3.1] Building UI-NFFS (harmonized TON_IoT + CICIoT2023)\n" + "=" * 78)
    ui_nffs = build_ui_nffs(cfg)
    ui_nffs = encode_categoricals(ui_nffs)                       # 3.2.1 (global, pre-partition)
    print(f"UI-NFFS: {len(ui_nffs)} flows, {ui_nffs['unified_label'].nunique()} classes, "
          f"origins={ui_nffs['origin'].unique().tolist()}")

    d_fed, d_gte = split_global_eval(ui_nffs, cfg)
    print(f"D_fed={len(d_fed)}  D_GTE(isolated global eval)={len(d_gte)}")

    clients_raw = two_axis_dirichlet_partition(d_fed, cfg)
    print(f"Partitioned into {len(clients_raw)} clients "
          f"(class-alpha={cfg.dirichlet_alpha_class}, origin-alpha={cfg.dirichlet_alpha_origin})")
    for i, c in enumerate(clients_raw):
        dist = c["class_id"].value_counts().to_dict()
        print(f"  client {i}: n={len(c):5d}  origins={c['origin'].value_counts().to_dict()}  "
              f"has_ransomware={dist.get(8, 0) > 0}")

    d_init, clients_raw = carve_central_init_set(clients_raw, cfg)
    d_init, central_hampel_params, central_scale_params = preprocess_central_init(d_init, cfg)
    print(f"D_init (central pretraining/CG-GGFS only, disjoint from clients & D_GTE): {len(d_init)}")

    # ---------------- Section 3.2: client-local preprocessing ----------------
    print("\n" + "=" * 78 + "\n[3.2] Client-local preprocessing (Hampel/median-IQR/ADASYN)\n" + "=" * 78)
    clients_local: List[ClientLocalData] = [
        preprocess_client(i, c, cfg) for i, c in enumerate(clients_raw) if len(c) >= 20
    ]
    print(f"{len(clients_local)} usable clients after preprocessing.")

    # ---------------- Section 3.3: central CADAR-Net pretraining ----------------
    print("\n" + "=" * 78 + "\n[3.3] Central CADAR-Net pretraining on D_init\n" + "=" * 78)
    Xw_init, yw_init, ow_init = build_windows(d_init, cfg)
    ctx_init = compute_context_vectors(Xw_init, ow_init, cfg)
    print(f"D_init windows: {Xw_init.shape}")
    encoder = pretrain_cadar_net_centrally((Xw_init, yw_init, ctx_init), cfg)

    # ---------------- Section 3.4: CG-GGFS feature selection ----------------
    print("\n" + "=" * 78 + "\n[3.4] CG-GGFS feature selection on frozen CADAR-Net representations\n" + "=" * 78)
    R_init = encode_windows(encoder, Xw_init, ctx_init, cfg)
    feature_mask, ggfs_history = cg_ggfs_select(R_init, yw_init, ow_init, cfg)
    print(f"Selected {feature_mask.sum()}/{len(feature_mask)} representation dimensions.")

    # ---------------- per-client: window -> encode -> select -> balance ----------------
    print("\n" + "=" * 78 + "\n[3.3.6/3.4] Per-client representation extraction + feature selection\n" + "=" * 78)
    client_reps = {}   # client_id -> (R_bal, y_bal, class_weights, n_real_local)
    for cd in clients_local:
        Xw, yw, ow = build_windows(cd.train_df, cfg)
        if len(yw) == 0:
            continue
        ctxw = compute_context_vectors(Xw, ow, cfg)
        R = encode_windows(encoder, Xw, ctxw, cfg)                 # Eq.(12)
        R_sel = apply_feature_mask(R, feature_mask)                # 3.4 Step 7
        R_bal, y_bal, cweights = representation_space_balance(R_sel, yw, cfg)  # Eq.(13)-(14)
        client_reps[cd.client_id] = (R_bal, y_bal, cweights, len(yw))
        print(f"  client {cd.client_id}: windows={len(yw):4d}  balanced={len(y_bal):4d}  "
              f"selected_dim={R_sel.shape[1]}")

    # global eval representations (fixed, computed once through frozen pipeline).
    # D_GTE is not attached to any client, so at deployment time (Sec 3.8.2) it
    # is transformed with the SAME frozen central Hampel/median-IQR parameters
    # fit once on D_init -- the same "frozen central preprocessing" contract
    # already used for the encoder (Sec 3.3.6) and the feature mask (Sec 3.4).
    d_gte_proc = apply_hampel(d_gte, central_hampel_params)
    d_gte_proc = median_iqr_apply(d_gte_proc, central_scale_params)
    Xw_gte, yw_gte, ow_gte = build_windows(d_gte_proc, cfg)
    ctx_gte = compute_context_vectors(Xw_gte, ow_gte, cfg)
    print(f"\nD_GTE windows for evaluation: {Xw_gte.shape}")

    active_clients = list(client_reps.keys())
    feat_dim = next(iter(client_reps.values()))[0].shape[1]

    # ---------------- Section 3.5: inject Byzantine/adversarial clients ----------------
    n_byzantine = int(round(cfg.byzantine_fraction * len(active_clients)))
    byzantine_ids = set(rng.choice(active_clients, size=n_byzantine, replace=False)) \
        if n_byzantine > 0 else set()
    print(f"\n[3.5] Byzantine/adversarial clients ({cfg.byzantine_mode}): {sorted(byzantine_ids)}")

    # ---------------- Section 3.6/3.7: blockchain-federated training loop ----------------
    print("\n" + "=" * 78 + f"\n[3.6-3.7] MSCG-TA blockchain-federated training "
          f"({cfg.federated_rounds} rounds)\n" + "=" * 78)

    global_model = LDIDS(feat_dim, cfg).to(device)
    global_state = {k: v.clone() for k, v in global_model.state_dict().items()}
    ledger = TrustLedger(n_clients=max(active_clients) + 1, cfg=cfg)

    history = []
    for round_idx in range(cfg.federated_rounds):
        participants = list(rng.choice(active_clients,
                                        size=min(cfg.clients_per_round, len(active_clients)),
                                        replace=False))
        client_updates, client_volumes = {}, {}

        for cid in participants:
            R_bal, y_bal, cweights, n_real = client_reps[cid]
            X_local, y_local = R_bal.copy(), y_bal.copy()

            if cid in byzantine_ids and cfg.byzantine_mode == "label_flip":
                y_local = apply_label_flipping(y_local, cfg, rng)
            elif cid in byzantine_ids and cfg.byzantine_mode == "gaussian":
                X_local = apply_data_poisoning(X_local, rng)

            update = local_train_ld_ids(global_state, X_local, y_local, cweights, cfg)

            if cid in byzantine_ids and cfg.byzantine_mode in ("sign_flip", "scaled"):
                update = corrupt_update(update, cfg.byzantine_mode, rng)

            client_updates[cid] = update
            client_volumes[cid] = n_real                      # M_k (3.7.3): real samples only

        agg_weights, eligible, diag = mscg_ta_round(
            client_updates, client_volumes, ledger, round_idx, cfg, rng)
        global_state = aggregate_global_model(global_state, client_updates, agg_weights)  # Eq.(28)

        if (round_idx + 1) % 5 == 0 or round_idx == cfg.federated_rounds - 1:
            y_pred, y_bin, _ = global_inference(encoder, feature_mask, global_state,
                                                 Xw_gte, ctx_gte, cfg)
            metrics = evaluate_global(yw_gte, y_pred, cfg,
                                       verbose_label=f"round {round_idx+1}")
            history.append({"round": round_idx + 1, **metrics,
                             "eligible": eligible, "n_participants": len(participants)})
        else:
            n_excluded = len(participants) - len(eligible)
            print(f"  round {round_idx+1:3d}/{cfg.federated_rounds}: "
                  f"participants={len(participants)}  eligible={len(eligible)}  "
                  f"excluded_this_round={n_excluded}  "
                  f"trust(range)=[{ledger.trust[participants].min():.3f},"
                  f"{ledger.trust[participants].max():.3f}]")

    print(f"\nTotal wall-clock time: {time.time()-t0:.1f}s")
    return {
        "encoder": encoder, "feature_mask": feature_mask, "global_state": global_state,
        "ledger": ledger, "history": history, "ggfs_history": ggfs_history,
        "byzantine_ids": byzantine_ids, "d_gte_windows": (Xw_gte, yw_gte, ctx_gte),
    }


if __name__ == "__main__":
    results = run_full_experiment(CFG)
    print("\n" + "=" * 78 + "\nFINAL SUMMARY\n" + "=" * 78)
    print(json.dumps({k: v for k, v in results["history"][-1].items()
                       if k not in ("confusion_matrix", "eligible")}, indent=2))
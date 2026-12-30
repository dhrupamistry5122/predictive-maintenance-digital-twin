#!/usr/bin/env python3
"""
MAC-DT: Metacognitive Agentic AI-Driven Digital Twins for Risk-Aware
Autonomous Predictive Maintenance in Industrial Cyber-Physical Systems.

Full reproducible pipeline:
  1. Download latest DLR 2026 needle-bearing run-to-failure data (Zenodo
     10.5281/zenodo.20742913, Tests 4/6/7/8) and XJTU-SY bearing benchmark.
  2. Extract time/frequency/multimodal features per monitoring snapshot.
  3. Train Ridge / Random Forest / XGBoost / Quantile-XGBoost / Quantile-GRU
     prognostic models under grouped (unseen-asset) evaluation only.
  4. Hybrid ensemble + conformalised quantile calibration (CQR).
  5. Stochastic digital-twin degradation forecaster (health-index state).
  6. Metacognitive supervisor: independent evidence verification
     (data quality, uncertainty, model disagreement, twin consistency),
     bounded corrective retry, selective autonomy / human escalation.
  7. Risk-constrained expected-cost maintenance planner.
  8. Raw-signal sensor-corruption robustness, ablation, decision replay,
     figures, tables and a results JSON that the manuscript is built from.

No external LLM is used anywhere. Agents are deterministic Python classes;
explanations are structured templates over auditable numeric evidence.

Usage:
  python mac_dt_pipeline.py --stage all          # download+extract+experiments
  python mac_dt_pipeline.py --stage extract      # features only (cached)
  python mac_dt_pipeline.py --stage experiments  # use cached feature CSVs
"""
from __future__ import annotations

import argparse, hashlib, io, json, math, os, re, sys, time, zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SEED = 42
rng_global = np.random.default_rng(SEED)

try:
    ROOT = Path(__file__).resolve().parent.parent
except NameError:  # running inside a notebook: use current working directory
    ROOT = Path.cwd()
    if ROOT.name == "notebook":
        ROOT = ROOT.parent
DATA = ROOT / "data"; RESULTS = ROOT / "results"; FIGS = ROOT / "figures"; TABLES = ROOT / "tables"
for d in (DATA, RESULTS, FIGS, TABLES):
    d.mkdir(parents=True, exist_ok=True)

DLR_TESTS = [4, 6, 7, 8]
DLR_MD5 = {4: "5890e1a6900c36440946b273dc4b6e45", 6: "c53cee814c0eca5efe371d417b429bed",
           7: "8ea813fb349f25898466622619a8229d", 8: "16db554d2015c7c2bdb21b2526f23013"}
ZENODO = "https://zenodo.org/api/records/20742913/files/Test_{t}.zip/content"
XJTU_DRIVE_ID = "1_ycmG46PARiykt82ShfnFfyQsaXv3_VK"  # official XJTU-SY Google Drive mirror

# ----------------------------------------------------------------------------
# 1. Download helpers
# ----------------------------------------------------------------------------
def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def download_dlr(tests=DLR_TESTS):
    import urllib.request
    for t in tests:
        dest = DATA / f"Test_{t}.zip"
        if dest.exists() and md5_of(dest) == DLR_MD5[t]:
            print(f"[DLR] Test_{t}.zip already present, MD5 verified."); continue
        print(f"[DLR] Downloading Test_{t}.zip from Zenodo 20742913 ...", flush=True)
        urllib.request.urlretrieve(ZENODO.format(t=t), dest)
        ok = md5_of(dest) == DLR_MD5[t]
        print(f"[DLR] Test_{t}.zip {dest.stat().st_size/1e6:.1f} MB, MD5 {'OK' if ok else 'MISMATCH'}")
        assert ok, f"MD5 mismatch for Test_{t}.zip"

def download_xjtu():
    """Download XJTU-SY zip from the official Google Drive mirror via gdown."""
    dest_dir = DATA / "XJTU-SY"
    if any(dest_dir.rglob("Bearing*")):
        print("[XJTU] already extracted."); return dest_dir
    try:
        import gdown
    except ImportError:
        os.system(f"{sys.executable} -m pip install -q gdown"); import gdown
    zpath = DATA / "XJTU-SY_Bearing_Datasets.zip"
    if not zpath.exists():
        print("[XJTU] Downloading from official Google Drive mirror ...", flush=True)
        gdown.download(id=XJTU_DRIVE_ID, output=str(zpath), quiet=False)
    print(f"[XJTU] zip size {zpath.stat().st_size/1e6:.1f} MB; extracting ...")
    with zipfile.ZipFile(zpath) as z:
        z.extractall(dest_dir)
    return dest_dir

# ----------------------------------------------------------------------------
# 2. Signal feature extraction
# ----------------------------------------------------------------------------
def signal_features(x: np.ndarray, fs: float, prefix: str) -> dict:
    """Time + frequency features of one snapshot. NaNs are treated as dropout:
    quality statistics are recorded before any imputation."""
    x = np.asarray(x, dtype=float)
    n = len(x); nan_frac = float(np.isnan(x).mean()) if n else 1.0
    zero_frac = float((x == 0).mean()) if n else 1.0
    xf = np.where(np.isnan(x), 0.0, x)
    mean, std = float(xf.mean()), float(xf.std())
    rms = float(np.sqrt(np.mean(xf ** 2)))
    maxabs = float(np.max(np.abs(xf))) if n else 0.0
    xc = xf - mean
    spec = np.abs(np.fft.rfft(xc)) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / fs) if n else np.array([0.0])
    tot = spec.sum() + 1e-18
    p = spec / tot
    centroid = float((freqs * p).sum())
    entropy = float(-(p[p > 0] * np.log(p[p > 0])).sum() / np.log(len(p))) if len(p) > 1 else 0.0
    dom = float(freqs[np.argmax(spec)]) if n else 0.0
    cum = np.cumsum(p); rolloff = float(freqs[min(np.searchsorted(cum, 0.85), len(freqs)-1)]) if n else 0.0
    nyq = fs / 2.0
    bands = [(0, .02), (.02, .1), (.1, .25), (.25, .5), (.5, 1.0)]  # fractions of Nyquist
    feats = {
        f"{prefix}_mean": mean, f"{prefix}_std": std, f"{prefix}_rms": rms,
        f"{prefix}_meanabs": float(np.mean(np.abs(xf))), f"{prefix}_maxabs": maxabs,
        f"{prefix}_p2p": float(xf.max() - xf.min()) if n else 0.0,
        f"{prefix}_kurt": float(stats.kurtosis(xf, fisher=False)) if std > 1e-9 else 3.0,
        f"{prefix}_skew": float(stats.skew(xf)) if std > 1e-9 else 0.0,
        f"{prefix}_crest": maxabs / (rms + 1e-12),
        f"{prefix}_impulse": maxabs / (np.mean(np.abs(xf)) + 1e-12),
        f"{prefix}_centroid_norm": centroid / nyq, f"{prefix}_entropy": entropy,
        f"{prefix}_domfreq_norm": dom / nyq, f"{prefix}_rolloff_norm": rolloff / nyq,
        f"{prefix}_nan_frac": nan_frac, f"{prefix}_zero_frac": zero_frac,
    }
    for i, (lo, hi) in enumerate(bands, 1):
        m = (freqs >= lo * nyq) & (freqs < hi * nyq)
        feats[f"{prefix}_band{i}"] = float(p[m].sum())
    return feats

def slow_features(v: np.ndarray, prefix: str) -> dict:
    v = np.asarray(v, dtype=float); v = v[~np.isnan(v)]
    if len(v) == 0:
        return {f"{prefix}_mean": np.nan, f"{prefix}_std": np.nan,
                f"{prefix}_min": np.nan, f"{prefix}_max": np.nan, f"{prefix}_p2p": np.nan}
    return {f"{prefix}_mean": float(v.mean()), f"{prefix}_std": float(v.std()),
            f"{prefix}_min": float(v.min()), f"{prefix}_max": float(v.max()),
            f"{prefix}_p2p": float(v.max() - v.min())}

def split_snapshots(t: np.ndarray, gap_s: float = 60.0):
    """Split concatenated recordings at time gaps; returns (start,end) index pairs."""
    if len(t) == 0: return []
    breaks = np.where(np.diff(t) > gap_s)[0]
    starts = np.concatenate([[0], breaks + 1]); ends = np.concatenate([breaks + 1, [len(t)]])
    return list(zip(starts.tolist(), ends.tolist()))

# --- DLR 2026 -----------------------------------------------------------------
DLR_FS = {"acc": 10000.0, "dist": 10000.0, "torque": 10000.0, "position": 1000.0,
          "force": 100.0, "temp": 10.0, "ambient": 10.0}

def _load_mat_from_zip(z: zipfile.ZipFile, name: str):
    from scipy.io import loadmat
    m = loadmat(io.BytesIO(z.read(name)))
    key = [k for k in m if not k.startswith("__")][0]
    return m[key]  # (N,2): time, value

def parse_dlr_name(name: str):
    # Test7_NoOil_10-19,4-5_Data_1_to_19_Acc_Sensor_1.mat  (angle-load-freq)
    m = re.search(r"Test(\d+)_([A-Za-z0-9]+)_([\d,]+)-([\d,]+)-([\d,]+)_Data_(\d+)_to_(\d+)_(.+)\.mat", name)
    if not m: return None
    num = lambda s: float(s.replace(",", "."))
    return dict(test=int(m.group(1)), lubricant=m.group(2), angle=num(m.group(3)),
                load_kn=num(m.group(4)), freq_hz=num(m.group(5)),
                data_from=int(m.group(6)), data_to=int(m.group(7)), sensor=m.group(8))

def extract_dlr(tests=DLR_TESTS) -> pd.DataFrame:
    cache = DATA / "features_dlr.csv"
    if cache.exists():
        print("[DLR] using cached features", cache); return pd.read_csv(cache)
    rows = []
    for t in tests:
        zpath = DATA / f"Test_{t}.zip"
        print(f"[DLR] extracting Test {t} ...", flush=True)
        with zipfile.ZipFile(zpath) as z:
            names = [n for n in z.namelist() if n.endswith(".mat")]
            meta = parse_dlr_name(names[0].split("/")[-1])
            sensors = {}
            for n in names:
                info = parse_dlr_name(n.split("/")[-1])
                sensors[info["sensor"]] = _load_mat_from_zip(z, n)
        acc1 = sensors["Acc_Sensor_1"]; spans = split_snapshots(acc1[:, 0])
        n_snap = len(spans); t_end_h = acc1[spans[-1][0], 0] / 3600.0
        print(f"  Test {t}: {meta}, snapshots={n_snap}, life={t_end_h:.2f} h, sensors={list(sensors)}")
        # snapshot spans per sensor (same recording schedule, own sampling rate)
        sensor_spans = {k: split_snapshots(v[:, 0]) for k, v in sensors.items()}
        for k, sp in sensor_spans.items():
            assert len(sp) == n_snap, (t, k, len(sp), n_snap)
        for b in (1, 2):
            for i, (s, e) in enumerate(spans):
                t_h = acc1[s, 0] / 3600.0
                row = dict(dataset="DLR2026", asset=f"DLR_T{t}_B{b}", group=f"Test{t}",
                           condition=f"{meta['lubricant']}_{meta['angle']}deg_{meta['load_kn']}kN_{meta['freq_hz']}Hz",
                           snapshot=i, time_h=t_h, rul_h=t_end_h - t_h,
                           angle=meta["angle"], load_kn=meta["load_kn"], freq_hz=meta["freq_hz"],
                           lubricant=meta["lubricant"], dt_h=0.25)
                def seg(sensor):
                    a = sensors[sensor]; ss, ee = sensor_spans[sensor][i]; return a[ss:ee, 1]
                row.update(signal_features(seg(f"Acc_Sensor_{b}"), DLR_FS["acc"], "acc"))
                row.update(signal_features(seg(f"Distance_Sensor_{b}"), DLR_FS["dist"], "dist"))
                row.update(signal_features(seg("Torque"), DLR_FS["torque"], "torque"))
                row.update(slow_features(seg(f"Temp_Sensor_{b}"), "temp"))
                row.update(slow_features(seg("Ambient_Temp"), "ambient"))
                row.update(slow_features(seg(f"Force_Sensor_{b}"), "force"))
                pos = seg("Position_deg")
                row["pos_amp"] = float((pos.max() - pos.min()) / 2) if len(pos) else np.nan
                row["pos_std"] = float(pos.std()) if len(pos) else np.nan
                row["temp_delta"] = row["temp_mean"] - row["ambient_mean"]
                rows.append(row)
    df = pd.DataFrame(rows).sort_values(["asset", "snapshot"]).reset_index(drop=True)
    df.to_csv(cache, index=False); print("[DLR] features", df.shape, "->", cache)
    return df

# --- XJTU-SY ------------------------------------------------------------------
XJTU_COND = {"35Hz12kN": (35.0, 12.0), "37.5Hz11kN": (37.5, 11.0), "40Hz10kN": (40.0, 10.0)}

def extract_xjtu(max_snapshots_per_bearing=180) -> pd.DataFrame:
    """XJTU-SY features. Downloads snapshot CSVs from a Hugging Face mirror of
    the official release, uniformly subsampling long bearings to at most
    `max_snapshots_per_bearing` snapshots (plus the final 20 snapshots at
    native cadence) to keep the 12 GB CSV release tractable. Snapshot indices,
    times and RUL labels retain their original values."""
    cache = DATA / "features_xjtu.csv"
    if cache.exists():
        print("[XJTU] using cached features", cache); return pd.read_csv(cache)
    import json as _json, urllib.request
    from concurrent.futures import ThreadPoolExecutor
    api = "https://huggingface.co/api/datasets/amrinderminhas/XJTU-SY-Bearing-Dataset"
    meta = _json.loads(urllib.request.urlopen(api).read())
    files = [x["rfilename"] for x in meta["siblings"]
             if x["rfilename"].startswith("original_data/") and x["rfilename"].endswith(".csv")]
    from collections import defaultdict
    by_bearing = defaultdict(list)
    for fn in files:
        parts = fn.split("/")  # original_data/XJTU-SY_Bearing_Datasets/<cond>/<bearing>/<n>.csv
        by_bearing[(parts[-3], parts[-2])].append((int(parts[-1][:-4]), fn))
    selected = []
    for (cond, bearing), lst in sorted(by_bearing.items()):
        lst.sort(); n = len(lst)
        if n <= max_snapshots_per_bearing:
            chosen = lst
        else:
            idx = sorted(set(np.linspace(0, n-1, max_snapshots_per_bearing).astype(int).tolist()
                             + list(range(n-20, n))))
            chosen = [lst[i] for i in idx]
        print(f"[XJTU] {cond}/{bearing}: {n} snapshots, using {len(chosen)}")
        for num, fn in chosen:
            selected.append((cond, bearing, num, n, fn))
    base = "https://huggingface.co/datasets/amrinderminhas/XJTU-SY-Bearing-Dataset/resolve/main/"
    dest_root = DATA / "XJTU-SY"
    def fetch(item):
        cond, bearing, num, n, fn = item
        dest = dest_root / cond / bearing / f"{num}.csv"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists() or dest.stat().st_size < 1200000:
            urllib.request.urlretrieve(base + fn, dest)
        return item
    print(f"[XJTU] downloading {len(selected)} snapshot files ...", flush=True)
    with ThreadPoolExecutor(max_workers=16) as ex:
        list(ex.map(fetch, selected))
    rows = []
    for cond, bearing, num, n, fn in selected:
        f = dest_root / cond / bearing / f"{num}.csv"
        a = np.loadtxt(f, delimiter=",", skiprows=1)
        if a.ndim == 1: a = a.reshape(-1, 2)
        freq, load = XJTU_COND.get(cond, (np.nan, np.nan))
        row = dict(dataset="XJTU-SY", asset=f"XJTU_{bearing}", group=bearing,
                   condition=cond, snapshot=num-1, time_h=(num-1)/60.0,
                   rul_h=(n-num)/60.0, angle=np.nan, load_kn=load, freq_hz=freq,
                   lubricant="oil", dt_h=1/60, n_snapshots_total=n)
        row.update(signal_features(a[:, 0], 25600.0, "acc"))
        row.update(signal_features(a[:, 1], 25600.0, "accv"))
        rows.append(row)
    df = pd.DataFrame(rows).sort_values(["asset","snapshot"]).reset_index(drop=True)
    df.to_csv(cache, index=False); print("[XJTU] features", df.shape, "->", cache)
    return df

# ----------------------------------------------------------------------------
# 3. Temporal / baseline-relative features (causal only)
# ----------------------------------------------------------------------------
SHARED_BASE = [c for c in [
    "acc_std","acc_rms","acc_meanabs","acc_maxabs","acc_p2p","acc_kurt","acc_skew",
    "acc_crest","acc_impulse","acc_centroid_norm","acc_entropy","acc_domfreq_norm",
    "acc_rolloff_norm","acc_band1","acc_band2","acc_band3","acc_band4","acc_band5"]]
DLR_EXTRA_BASE = ["dist_rms","dist_std","dist_p2p","dist_kurt","dist_crest",
                  "torque_rms","torque_std","torque_kurt","torque_crest","torque_mean",
                  "temp_mean","temp_delta","force_mean","force_std","pos_amp","pos_std"]
XJTU_EXTRA_BASE = [c.replace("acc_","accv_") for c in SHARED_BASE]

def add_temporal(df: pd.DataFrame, base_cols) -> pd.DataFrame:
    df = df.sort_values(["asset","snapshot"]).copy()
    df["log_age"] = np.log1p(df["time_h"])  # operating age is known online
    key = ["acc_rms","acc_kurt","acc_crest","acc_centroid_norm","acc_entropy"]
    out = []
    for asset, g in df.groupby("asset", sort=False):
        g = g.copy()
        base = g.head(5)[key].median()          # early-life baseline (causal, online)
        for c in key:
            g[f"{c}_logratio"] = np.log((g[c].abs() + 1e-12) / (abs(base[c]) + 1e-12))
            g[f"{c}_roll5"] = g[c].rolling(5, min_periods=1).mean()
            g[f"{c}_roll10"] = g[c].rolling(10, min_periods=1).mean()
            g[f"{c}_diff1"] = g[c].diff().fillna(0.0)
        for c in ["dist_mean","dist_std","temp_delta","torque_rms","force_mean"]:
            if c in g.columns:
                b = g.head(5)[c].median()
                g[f"{c}_dev"] = g[c] - b
                g[f"{c}_roll10"] = g[c].rolling(10, min_periods=1).mean()
        # causal degradation slope of log-RMS over last <=10 snapshots (per hour)
        lr = np.log(g["acc_rms"].abs() + 1e-12).values; th = g["time_h"].values
        slopes = np.zeros(len(g))
        for i in range(len(g)):
            j = max(0, i - 9)
            if i - j >= 2 and th[i] > th[j]:
                slopes[i] = np.polyfit(th[j:i+1], lr[j:i+1], 1)[0]
        g["logrms_slope_h"] = slopes
        g["health_index"] = g["acc_rms_logratio"].rolling(3, min_periods=1).mean()
        out.append(g)
    df = pd.concat(out).sort_index()
    temporal = [f"{c}_{s}" for c in key for s in ("logratio","roll5","roll10","diff1")] + \
               ["logrms_slope_h","health_index"]
    return df, temporal

def feature_sets(df, dataset):
    base = [c for c in SHARED_BASE if c in df.columns]
    df, temporal = add_temporal(df, base)
    shared = base + temporal + ["load_kn","freq_hz","log_age"]
    if dataset == "DLR2026":
        extra = [c for c in DLR_EXTRA_BASE if c in df.columns] + ["angle"] + \
                [c for c in df.columns if c.endswith(("_dev","_roll10")) and
                 c.split("_")[0] in ("dist","temp","torque","force")]
    else:
        extra = [c for c in XJTU_EXTRA_BASE if c in df.columns]
    return df, shared, shared + extra

# ----------------------------------------------------------------------------
# 4. Prognostic models. Target y = log1p(RUL_hours) everywhere.
# ----------------------------------------------------------------------------
def make_sequences(df, feats, seq_len=10):
    """Causal sequences ending at each row; returns X (n,seq,F), row index."""
    Xs, idx = [], []
    for asset, g in df.groupby("asset", sort=False):
        M = g[feats].values.astype(np.float32)
        for i in range(len(g)):
            j = max(0, i - seq_len + 1)
            seq = M[j:i+1]
            if len(seq) < seq_len:
                seq = np.vstack([np.repeat(seq[:1], seq_len - len(seq), axis=0), seq])
            Xs.append(seq); idx.append(g.index[i])
    return np.stack(Xs), np.array(idx)

class QuantileGRU:
    """2-layer GRU with ordered quantile head (0.05/0.50/0.95), pinball loss."""
    def __init__(self, n_feat, hidden=64, dropout=0.2, lr=1e-3, epochs=40,
                 patience=8, batch=64, seed=SEED):
        self.__dict__.update(locals()); del self.self
    def fit(self, Xtr, ytr, Xva, yva):
        import torch, torch.nn as nn
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        self.mu_, self.sd_ = Xtr.reshape(-1, Xtr.shape[2]).mean(0), Xtr.reshape(-1, Xtr.shape[2]).std(0) + 1e-8
        norm = lambda X: ((X - self.mu_) / self.sd_).astype(np.float32)
        Xtr, Xva = norm(Xtr), norm(Xva)
        class Net(nn.Module):
            def __init__(s, nf, h, p):
                super().__init__()
                s.gru = nn.GRU(nf, h, num_layers=2, batch_first=True, dropout=p)
                s.head = nn.Sequential(nn.Dropout(p), nn.Linear(h, 32), nn.ReLU(), nn.Linear(32, 3))
            def forward(s, x):
                out, _ = s.gru(x); raw = s.head(out[:, -1])
                q05 = raw[:, 0]; q50 = q05 + torch.nn.functional.softplus(raw[:, 1])
                q95 = q50 + torch.nn.functional.softplus(raw[:, 2])
                return torch.stack([q05, q50, q95], dim=1)
        self.net_ = Net(Xtr.shape[2], self.hidden, self.dropout)
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr, weight_decay=1e-4)
        taus = torch.tensor([0.05, 0.50, 0.95])
        def pinball(pred, y):
            e = y.unsqueeze(1) - pred
            return torch.maximum(taus * e, (taus - 1) * e).mean()
        Xtr_t, ytr_t = torch.tensor(Xtr), torch.tensor(ytr.astype(np.float32))
        Xva_t, yva_t = torch.tensor(Xva), torch.tensor(yva.astype(np.float32))
        best, best_state, bad = 1e9, None, 0
        for ep in range(self.epochs):
            self.net_.train(); perm = torch.randperm(len(Xtr_t))
            for i in range(0, len(Xtr_t), self.batch):
                b = perm[i:i+self.batch]
                opt.zero_grad(); loss = pinball(self.net_(Xtr_t[b]), ytr_t[b])
                loss.backward(); opt.step()
            self.net_.eval()
            with torch.no_grad(): vl = float(pinball(self.net_(Xva_t), yva_t))
            if vl < best - 1e-5:
                best, bad = vl, 0
                best_state = {k: v.clone() for k, v in self.net_.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience: break
        if best_state: self.net_.load_state_dict(best_state)
        self.val_pinball_ = best
        return self
    def predict_quantiles(self, X):
        import torch
        Xn = ((X - self.mu_) / self.sd_).astype(np.float32)
        self.net_.eval(); outs = []
        with torch.no_grad():
            for i in range(0, len(Xn), 512):
                outs.append(self.net_(torch.tensor(Xn[i:i+512])).numpy())
        return np.vstack(outs)  # log1p-RUL quantiles

def fit_tabular_models(Xtr, ytr, seed=SEED):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBRegressor
    models = {}
    models["Ridge"] = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(Xtr, ytr)
    models["RandomForest"] = RandomForestRegressor(
        n_estimators=400, min_samples_leaf=2, n_jobs=-1, random_state=seed).fit(Xtr, ytr)
    models["XGBoost"] = XGBRegressor(
        n_estimators=600, max_depth=4, learning_rate=0.04, subsample=0.85,
        colsample_bytree=0.85, reg_lambda=2.0, n_jobs=-1, random_state=seed).fit(Xtr, ytr)
    models["XGBQuantile"] = {}
    for tau in (0.05, 0.50, 0.95):
        models["XGBQuantile"][tau] = XGBRegressor(
            objective="reg:quantileerror", quantile_alpha=tau, n_estimators=500,
            max_depth=4, learning_rate=0.04, subsample=0.85, colsample_bytree=0.85,
            reg_lambda=2.0, n_jobs=-1, random_state=seed).fit(Xtr, ytr)
    return models

def predict_tabular(models, X):
    out = {k: models[k].predict(X) for k in ("Ridge", "RandomForest", "XGBoost")}
    q = np.column_stack([models["XGBQuantile"][t].predict(X) for t in (0.05, 0.50, 0.95)])
    q = np.sort(q, axis=1); out["XGBQ"] = q
    return out

def cqr_adjust(q_lo, q_hi, y, alpha=0.10):
    """Conformalised quantile regression adjustment (Romano et al. 2019)."""
    scores = np.maximum(q_lo - y, y - q_hi)
    n = len(scores); level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))

def rul_metrics(y_true_h, y_pred_h):
    e = y_pred_h - y_true_h
    return dict(MAE_h=float(np.mean(np.abs(e))), RMSE_h=float(np.sqrt(np.mean(e**2))),
                MedAE_h=float(np.median(np.abs(e))),
                MAE_log=float(np.mean(np.abs(np.log1p(y_pred_h) - np.log1p(y_true_h)))),
                late_frac=float(np.mean(e > 0)), late_MAE_h=float(np.mean(np.maximum(e, 0))),
                R2_log=float(1 - np.sum((np.log1p(y_true_h)-np.log1p(y_pred_h))**2) /
                             max(np.sum((np.log1p(y_true_h)-np.log1p(y_true_h).mean())**2), 1e-12)))

def interval_metrics(y_h, lo_h, hi_h):
    return dict(PICP=float(np.mean((y_h >= lo_h) & (y_h <= hi_h))),
                MPIW_h=float(np.mean(hi_h - lo_h)),
                MPIW_log=float(np.mean(np.log1p(hi_h) - np.log1p(lo_h))))

def failure_prob(q05_h, q50_h, q95_h, horizon_h):
    """P(RUL <= H) under lognormal approximation to the predictive interval."""
    mu = np.log1p(np.maximum(q50_h, 0))
    sigma = np.maximum((np.log1p(np.maximum(q95_h,0)) - np.log1p(np.maximum(q05_h,0))) / (2*1.645), 0.05)
    return stats.norm.cdf((np.log1p(horizon_h) - mu) / sigma)

# ----------------------------------------------------------------------------
# 5. Digital twin: stochastic health-index degradation state
# ----------------------------------------------------------------------------
class DegradationTwin:
    """Virtual asset state S_t = [z_t, dz/dt, RUL_t, U_t, Q_t].
    z_t = smoothed log RMS ratio vs early-life baseline. Failure threshold and
    degradation-rate variability are estimated from training assets only.
    Monte-Carlo forward simulation gives twin RUL quantiles and P_f(H)."""
    def fit(self, df_train):
        finals, rates = [], []
        for _, g in df_train.groupby("asset"):
            finals.append(g["health_index"].iloc[-1])
            r = g["logrms_slope_h"].values; rates.append(np.median(r[r > 0]) if np.any(r > 0) else 0.01)
        self.theta_ = float(np.median(finals)); self.theta_sd_ = float(np.std(finals) + 0.05)
        self.rate_med_ = float(np.median(rates)); self.rate_logsd_ = float(np.std(np.log(np.array(rates)+1e-9)) + 0.2)
        return self
    def predict(self, df, horizon_h, n_mc=400, seed=SEED):
        rng = np.random.default_rng(seed)
        z = df["health_index"].values; slope = df["logrms_slope_h"].values
        rate = np.maximum(slope, 0.2 * self.rate_med_)
        rate = np.minimum(rate, 20 * self.rate_med_ + 1e-9)
        gap = np.maximum(self.theta_ - z, 0.0)
        twin_rul = gap / np.maximum(rate, 1e-9)
        # Monte Carlo: threshold + rate uncertainty
        theta_mc = rng.normal(self.theta_, self.theta_sd_, size=(n_mc, 1))
        rate_mc = rate[None, :] * np.exp(rng.normal(0, min(self.rate_logsd_, 1.0), size=(n_mc, len(df))))
        rul_mc = np.maximum(theta_mc - z[None, :], 0.0) / np.maximum(rate_mc, 1e-9)
        return dict(twin_rul_h=twin_rul,
                    twin_q05=np.quantile(rul_mc, 0.05, axis=0),
                    twin_q95=np.quantile(rul_mc, 0.95, axis=0),
                    twin_pf=np.mean(rul_mc <= horizon_h, axis=0))

# ----------------------------------------------------------------------------
# 6. Metacognitive supervisor + risk planner (deterministic agents)
# ----------------------------------------------------------------------------
@dataclass
class Supervisor:
    """Independent evidence verification. V = mean(Q, 1-U, 1-D, 1-E) in [0,1]:
    Q sensor data quality, U normalised uncertainty, D model disagreement,
    E digital-twin inconsistency. Threshold tuned on validation assets."""
    tau: float = 0.60
    tau_critical_q: float = 0.30
    norm_: dict = field(default_factory=dict)
    def fit_norm(self, val: pd.DataFrame):
        for col in ("unc_width_log", "disagree_log", "twin_resid_log"):
            self.norm_[col] = float(1.5 * np.quantile(val[col], 0.95) + 1e-9)
        return self
    def evidence(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        out["Q"] = df["data_quality"].clip(0, 1)
        out["U"] = (df["unc_width_log"] / self.norm_["unc_width_log"]).clip(0, 1)
        out["D"] = (df["disagree_log"] / self.norm_["disagree_log"]).clip(0, 1)
        out["E"] = (df["twin_resid_log"] / self.norm_["twin_resid_log"]).clip(0, 1)
        out["V"] = 0.55 * out["Q"] + 0.15 * ((1 - out["U"]) + (1 - out["D"]) + (1 - out["E"]))
        out["verdict"] = np.where(out["Q"] < self.tau_critical_q, "HUMAN_REVIEW",
                          np.where(out["V"] >= self.tau, "PASS",
                          np.where(out["V"] >= self.tau - 0.20, "RECHECK", "HUMAN_REVIEW")))
        return out
    def tune_tau(self, val_clean: pd.DataFrame, val_corrupt: pd.DataFrame,
                 max_false_referral=0.15):
        """Pick tau maximising corruption detection s.t. clean false-referral cap."""
        best = (0.60, -1)
        for tau in np.arange(0.35, 0.66, 0.01):  # bounded threshold search
            self.tau = float(tau)
            fr = float(np.mean(self.evidence(val_clean)["verdict"] != "PASS"))
            det = float(np.mean(self.evidence(val_corrupt)["verdict"] != "PASS")) \
                  if len(val_corrupt) else 0.0
            score = det - 3.0 * max(0.0, fr - 0.10) - 0.5 * fr
            if score > best[1]: best = (float(tau), score)
        self.tau = best[0]; return self.tau

def data_quality(df: pd.DataFrame, train_stats: dict) -> np.ndarray:
    """Q from observable checks only (no corruption label): NaN/zero dropout,
    stuck sensor (near-zero std), out-of-range feature fraction, extreme crest."""
    q = np.ones(len(df))
    if "acc_nan_frac" in df: q -= 3.0 * df["acc_nan_frac"].fillna(0).values
    if "acc_zero_frac" in df: q -= 2.0 * np.maximum(df["acc_zero_frac"].fillna(0).values - 0.01, 0)
    stuck = (df["acc_std"].values < 1e-6).astype(float); q -= 0.9 * stuck
    oor = np.zeros(len(df)); jumps = np.zeros(len(df))
    for c, (lo, hi) in train_stats.items():
        if c in df:
            oor += ((df[c].values < lo) | (df[c].values > hi)).astype(float)
            if c.endswith("_diff1"):
                jumps += ((df[c].values < lo) | (df[c].values > hi)).astype(float)
    oor /= max(len(train_stats), 1); q -= 1.5 * oor
    q -= np.minimum(0.45, 0.15 * jumps)  # temporal inconsistency vs previous snapshot
    crest_hi = train_stats.get("acc_crest", (0, 50))[1]
    q -= 0.3 * (df["acc_crest"].values > 2 * crest_hi).astype(float)
    return np.clip(q, 0, 1)

def train_range_stats(df_train, feats):
    return {c: (float(np.quantile(df_train[c], 0.001)), float(np.quantile(df_train[c], 0.999)))
            for c in feats if c in df_train}

@dataclass
class RiskPlanner:
    """Expected-cost action selection under a failure-risk constraint.
    Costs are explicit simulated assumptions (units), sensitivity-tested."""
    horizon_h: float = 2.0
    cost_schedule: float = 100.0
    cost_failure: float = 1000.0
    cost_downtime: float = 200.0
    cost_inspect: float = 20.0
    cost_human: float = 50.0
    waste_per_h: float = 1.5
    risk_limit: float = 0.30
    def decide(self, pf, q50_h):
        """pf = P(fail within horizon). Returns action + expected costs."""
        j_cont = pf * (self.cost_failure + self.cost_downtime)
        pf_sched = pf * 0.05  # residual risk before planned intervention completes
        j_sched = self.cost_schedule + pf_sched * (self.cost_failure + self.cost_downtime)
        j_inspect = self.cost_inspect + 0.7 * j_cont
        # Schedule only on strong evidence (median within horizon, or high
        # failure probability with median within 4x horizon); intermediate
        # risk triggers inspection rather than premature replacement.
        if q50_h <= self.horizon_h or (pf > 0.50 and q50_h <= 4 * self.horizon_h):
            action = "SCHEDULE"
        elif pf > 0.10 or q50_h <= 2 * self.horizon_h:
            action = "INSPECT"
        else:
            action = "CONTINUE"
        return action, dict(J_continue=float(j_cont), J_schedule=float(j_sched),
                            J_inspect=float(j_inspect))

# ----------------------------------------------------------------------------
# 7. Fold runner: grouped train / validation(calibration) / test
# ----------------------------------------------------------------------------
def _prep(df, feats, medians=None):
    X = df[feats].replace([np.inf, -np.inf], np.nan)
    if medians is None:
        medians = (X.median(), X.quantile(0.001), X.quantile(0.999))
    med, lo, hi = medians
    X = X.fillna(med).fillna(0).clip(lower=lo, upper=hi, axis=1)
    return X.values.astype(np.float64), medians

def _seq_matrix(df, feats, medians):
    X, _ = _prep(df, feats, medians)
    tmp = df[["asset"]].copy()
    for i, c in enumerate(feats): tmp[c] = X[:, i]
    seq, idx = make_sequences(tmp, feats, seq_len=10)
    order = np.argsort([list(df.index).index(i) for i in idx]) if False else None
    # make_sequences iterates assets in df order; df is sorted by asset/snapshot,
    # so sequence order matches df order. Verify via index sequence:
    assert list(idx) == list(df.index), "sequence alignment mismatch"
    return seq

def predict_all(models, grus, df, feats, medians, hybrid_w):
    X, _ = _prep(df, feats, medians)
    tab = predict_tabular(models, X)
    seq = _seq_matrix(df, feats, medians)
    gru_q = np.mean([g.predict_quantiles(seq) for g in grus], axis=0)  # log space
    gru_q = np.sort(gru_q, axis=1)
    hybrid_log = hybrid_w * tab["XGBoost"] + (1 - hybrid_w) * gru_q[:, 1]
    offset = hybrid_log - gru_q[:, 1]
    hybrid_q_log = gru_q + offset[:, None]
    return tab, gru_q, hybrid_log, hybrid_q_log

def run_fold(train, val, test, feats, horizon_h, label, gru_seeds=(42, 123, 2026),
             verbose=True, calib_train=None):
    t0 = time.time()
    train = train.sort_values(["asset","snapshot"]); val = val.sort_values(["asset","snapshot"])
    test = test.sort_values(["asset","snapshot"])
    Xtr, medians = _prep(train, feats); ytr = np.log1p(train["rul_h"].values)
    Xva, _ = _prep(val, feats, medians); yva = np.log1p(val["rul_h"].values)
    models = fit_tabular_models(Xtr, ytr)
    seq_tr = _seq_matrix(train, feats, medians); seq_va = _seq_matrix(val, feats, medians)
    grus = []
    for s in gru_seeds:
        g = QuantileGRU(n_feat=len(feats), seed=s).fit(seq_tr, ytr, seq_va, yva)
        grus.append(g)
    # hybrid weight / bias / conformal calibration on validation. When the
    # validation bearing is also in the final training set (DLR sibling),
    # calibration predictions come from separate models trained without it,
    # so calibration is honest while final models still use all training data.
    calib_models = calib_grus = None
    if calib_train is not None:
        ct = calib_train.sort_values(["asset","snapshot"])
        Xct, med_ct = _prep(ct, feats); yct = np.log1p(ct["rul_h"].values)
        calib_models = fit_tabular_models(Xct, yct)
        seq_ct = _seq_matrix(ct, feats, med_ct)
        seq_va_ct = _seq_matrix(val, feats, med_ct)
        calib_grus = [QuantileGRU(n_feat=len(feats), seed=42).fit(seq_ct, yct, seq_va_ct, yva)]
        Xva_ct, _ = _prep(val, feats, med_ct)
        tab_va = predict_tabular(calib_models, Xva_ct)
        gru_va = np.sort(np.mean([g.predict_quantiles(seq_va_ct) for g in calib_grus], axis=0), axis=1)
    else:
        tab_va = predict_tabular(models, Xva)
        gru_va = np.sort(np.mean([g.predict_quantiles(seq_va) for g in grus], axis=0), axis=1)
    best_w, best_err = 0.5, 1e9
    if calib_models is not None:
        # final models include the sibling; weight from their validation
        # predictions, bounded toward the stronger tabular model
        tab_w = predict_tabular(models, Xva)
        gru_w = np.sort(np.mean([g.predict_quantiles(seq_va) for g in grus], axis=0), axis=1)
        for w in np.arange(0.5, 1.01, 0.1):
            err = np.mean(np.abs(w * tab_w["XGBoost"] + (1 - w) * gru_w[:, 1] - yva))
            if err < best_err: best_err, best_w = err, float(w)
    else:
        for w in np.arange(0.3, 1.01, 0.1):
            err = np.mean(np.abs(w * tab_va["XGBoost"] + (1 - w) * gru_va[:, 1] - yva))
            if err < best_err: best_err, best_w = err, float(w)
    # conformal adjustments on validation
    off_va = (best_w * tab_va["XGBoost"] + (1 - best_w) * gru_va[:, 1]) - gru_va[:, 1]
    hyb_q_va = gru_va + off_va[:, None]
    bias_hybrid = 0.0 if calib_models is not None else float(np.clip(np.median(yva - hyb_q_va[:, 1]), -0.5, 0.5))
    hyb_q_va = hyb_q_va + bias_hybrid
    adj_hybrid = float(np.clip(cqr_adjust(hyb_q_va[:, 0], hyb_q_va[:, 2], yva), 0.0, 1.0))
    adj_xgbq = float(np.clip(cqr_adjust(tab_va["XGBQ"][:, 0], tab_va["XGBQ"][:, 2], yva), 0.0, 1.0))
    pred_cap_h = float(max(50.0, 2.0 * train["rul_h"].max()))  # plausibility cap
    twin = DegradationTwin().fit(train)
    range_stats = train_range_stats(train, [c for c in feats if c.startswith("acc_")])

    def build_pred(df):
        tab, gru_q, hybrid_log, hybrid_q_log = predict_all(models, grus, df, feats, medians, best_w)
        hybrid_log = hybrid_log + bias_hybrid
        hybrid_q_log = hybrid_q_log + bias_hybrid
        p = df[["dataset","asset","group","condition","snapshot","time_h","rul_h","dt_h",
                "health_index","acc_rms"]].copy()
        for k in ("Ridge","RandomForest","XGBoost"):
            p[f"{k}_h"] = np.clip(np.expm1(tab[k]), 0, pred_cap_h)
        p["GRU_h"] = np.clip(np.expm1(gru_q[:, 1]), 0, pred_cap_h)
        p["Hybrid_h"] = np.clip(np.expm1(hybrid_log), 0, pred_cap_h)
        p["gru_q05_h"] = np.clip(np.expm1(gru_q[:, 0]), 0, pred_cap_h)
        p["gru_q95_h"] = np.clip(np.expm1(gru_q[:, 2]), 0, pred_cap_h)
        p["xgbq_q05_h"] = np.clip(np.expm1(tab["XGBQ"][:, 0]), 0, pred_cap_h)
        p["xgbq_q50_h"] = np.clip(np.expm1(tab["XGBQ"][:, 1]), 0, pred_cap_h)
        p["xgbq_q95_h"] = np.clip(np.expm1(tab["XGBQ"][:, 2]), 0, pred_cap_h)
        p["xgbq_cqr_q05_h"] = np.clip(np.expm1(tab["XGBQ"][:, 0] - adj_xgbq), 0, pred_cap_h)
        p["xgbq_cqr_q95_h"] = np.clip(np.expm1(tab["XGBQ"][:, 2] + adj_xgbq), 0, pred_cap_h)
        p["q05_h"] = np.clip(np.expm1(hybrid_q_log[:, 0] - adj_hybrid), 0, pred_cap_h)
        p["q50_h"] = p["Hybrid_h"]
        p["q95_h"] = np.clip(np.expm1(hybrid_q_log[:, 2] + adj_hybrid), 0, pred_cap_h)
        tw = twin.predict(df, horizon_h)
        for k, v in tw.items(): p[k] = v
        p["pf_horizon"] = failure_prob(p["q05_h"].values, p["q50_h"].values, p["q95_h"].values, horizon_h)
        # evidence components (observable only)
        ev = df.copy()
        ev["data_quality"] = data_quality(df, range_stats)
        p["data_quality"] = ev["data_quality"].values
        p["unc_width_log"] = np.log1p(p["q95_h"]) - np.log1p(p["q05_h"])
        p["disagree_log"] = np.abs(np.log1p(p["XGBoost_h"]) - np.log1p(p["GRU_h"]))
        p["twin_resid_log"] = np.abs(np.log1p(p["twin_rul_h"].clip(upper=500)) - np.log1p(p["q50_h"]))
        p["fold"] = label
        return p
    pred_val, pred_test = build_pred(val), build_pred(test)
    pred_train = build_pred(train)
    sup = Supervisor().fit_norm(pd.concat([pred_train, pred_val], ignore_index=True))
    if calib_models is not None:
        # honest validation evidence from calibration models (sibling unseen)
        _m, _g = models, grus
        models, grus = calib_models, calib_grus
        pred_val_honest = build_pred(val)
        models, grus = _m, _g
        sup = Supervisor().fit_norm(pred_val_honest)
        pred_val = pred_val_honest
    # default tau: 10th percentile of validation evidence (<=~10% clean referral)
    sup.tau = float(np.quantile(sup.evidence(pred_val)["V"], 0.10))
    for p in (pred_val, pred_test):
        ev = sup.evidence(p); p["V"] = ev["V"].values; p["verdict"] = ev["verdict"].values
        p["Q"], p["U"], p["D"], p["E"] = ev["Q"].values, ev["U"].values, ev["D"].values, ev["E"].values
    metrics = {}
    for name, col in [("Ridge","Ridge_h"),("RandomForest","RandomForest_h"),
                      ("XGBoost","XGBoost_h"),("GRU","GRU_h"),("Hybrid","Hybrid_h"),
                      ("Twin","twin_rul_h")]:
        metrics[name] = rul_metrics(pred_test["rul_h"].values,
                                    np.clip(pred_test[col].values, 0, 500))
    metrics["interval_GRU_uncal"] = interval_metrics(pred_test["rul_h"].values,
        pred_test["gru_q05_h"].values, pred_test["gru_q95_h"].values)
    metrics["interval_XGBQ_uncal"] = interval_metrics(pred_test["rul_h"].values,
        pred_test["xgbq_q05_h"].values, pred_test["xgbq_q95_h"].values)
    metrics["interval_XGBQ_CQR"] = interval_metrics(pred_test["rul_h"].values,
        pred_test["xgbq_cqr_q05_h"].values, pred_test["xgbq_cqr_q95_h"].values)
    metrics["interval_Hybrid_CQR"] = interval_metrics(pred_test["rul_h"].values,
        pred_test["q05_h"].values, pred_test["q95_h"].values)
    # horizon failure-probability calibration
    y_bin = (pred_test["rul_h"].values <= horizon_h).astype(float)
    from sklearn.metrics import roc_auc_score, average_precision_score
    pf = pred_test["pf_horizon"].values
    metrics["horizon"] = dict(H_h=horizon_h, prevalence=float(y_bin.mean()),
        AUC=float(roc_auc_score(y_bin, pf)) if len(np.unique(y_bin)) > 1 else None,
        PR_AUC=float(average_precision_score(y_bin, pf)) if y_bin.sum() else None,
        Brier=float(np.mean((pf - y_bin) ** 2)))
    imp = pd.Series(models["XGBoost"].feature_importances_, index=feats)
    info = dict(label=label, hybrid_w_xgb=best_w, cqr_adj_hybrid=adj_hybrid, bias_hybrid=bias_hybrid, pred_cap_h=pred_cap_h,
                cqr_adj_xgbq=adj_xgbq, tau=sup.tau, twin_theta=twin.theta_,
                n_train=len(train), n_val=len(val), n_test=len(test),
                train_assets=sorted(train["asset"].unique()), val_assets=sorted(val["asset"].unique()),
                test_assets=sorted(test["asset"].unique()),
                runtime_s=round(time.time() - t0, 1))
    if verbose:
        print(f"[{label}] Hybrid MAE={metrics['Hybrid']['MAE_h']:.2f}h MAElog={metrics['Hybrid']['MAE_log']:.3f} "
              f"PICP={metrics['interval_Hybrid_CQR']['PICP']:.3f} w_xgb={best_w:.1f} tau={sup.tau:.2f} "
              f"({info['runtime_s']}s)", flush=True)
    calib_fold = None
    if calib_models is not None:
        calib_fold = dict(models=calib_models, grus=calib_grus, medians=med_ct,
                          feats=feats, sup=sup, twin=twin, range_stats=range_stats,
                          horizon_h=horizon_h, info=info)
    return dict(metrics=metrics, pred_test=pred_test, pred_val=pred_val, info=info,
                models=models, grus=grus, medians=medians, feats=feats, sup=sup,
                calib_fold=calib_fold,
                twin=twin, range_stats=range_stats, horizon_h=horizon_h,
                importance=imp, train=train, val=val, test=test)

def pooled_metrics(pred: pd.DataFrame, horizon_h):
    out = {}
    for name, col in [("Ridge","Ridge_h"),("RandomForest","RandomForest_h"),
                      ("XGBoost","XGBoost_h"),("GRU","GRU_h"),("Hybrid","Hybrid_h"),
                      ("Twin","twin_rul_h")]:
        if col in pred: out[name] = rul_metrics(pred["rul_h"].values, np.clip(pred[col].values,0,500))
    for name, lo, hi in [("interval_GRU_uncal","gru_q05_h","gru_q95_h"),
                         ("interval_XGBQ_uncal","xgbq_q05_h","xgbq_q95_h"),
                         ("interval_XGBQ_CQR","xgbq_cqr_q05_h","xgbq_cqr_q95_h"),
                         ("interval_Hybrid_CQR","q05_h","q95_h")]:
        out[name] = interval_metrics(pred["rul_h"].values, pred[lo].values, pred[hi].values)
    y_bin = (pred["rul_h"].values <= horizon_h).astype(float); pf = pred["pf_horizon"].values
    from sklearn.metrics import roc_auc_score, average_precision_score
    out["horizon"] = dict(H_h=horizon_h, prevalence=float(y_bin.mean()),
        AUC=float(roc_auc_score(y_bin, pf)), PR_AUC=float(average_precision_score(y_bin, pf)),
        Brier=float(np.mean((pf-y_bin)**2)))
    # per-asset MAE (independent-unit summary)
    per = pred.groupby("asset").apply(
        lambda g: pd.Series({"MAE_h": np.mean(np.abs(g["Hybrid_h"]-g["rul_h"])),
                             "MAE_log": np.mean(np.abs(np.log1p(g["Hybrid_h"])-np.log1p(g["rul_h"]))),
                             "n": len(g)}), include_groups=False)
    out["per_asset"] = per.reset_index().to_dict("records")
    out["asset_mean_MAE_h"] = float(per["MAE_h"].mean())
    out["asset_mean_MAE_log"] = float(per["MAE_log"].mean())
    return out

def paired_asset_test(pred, col_a="Hybrid_h", col_b="XGBoost_h", seed=SEED):
    """Paired per-asset MAE_log comparison + asset bootstrap CI of difference."""
    diffs = []
    for _, g in pred.groupby("asset"):
        a = np.mean(np.abs(np.log1p(g[col_a]) - np.log1p(g["rul_h"])))
        b = np.mean(np.abs(np.log1p(g[col_b]) - np.log1p(g["rul_h"])))
        diffs.append(a - b)
    diffs = np.array(diffs); rng = np.random.default_rng(seed)
    boot = [np.mean(rng.choice(diffs, len(diffs), replace=True)) for _ in range(5000)]
    try:
        w = stats.wilcoxon(diffs) if np.any(diffs != 0) else None
        p = float(w.pvalue) if w else 1.0
    except Exception:
        p = None
    return dict(n_assets=len(diffs), mean_diff_MAElog=float(diffs.mean()),
                ci95=[float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
                wilcoxon_p=p, per_asset_diff=diffs.tolist())

# ----------------------------------------------------------------------------
# 8. Raw-signal sensor corruption (DLR) + supervisor evaluation with retry
# ----------------------------------------------------------------------------
CORRUPTIONS = ["noise5", "noise10", "missing20", "stuck", "bias", "spikes", "gain"]

def corrupt_signal(x, kind, rng):
    x = x.astype(float).copy(); sd = x.std() + 1e-12
    if kind == "noise5":  x = x + rng.normal(0, 0.05 * sd, len(x))
    elif kind == "noise10": x = x + rng.normal(0, 0.10 * sd, len(x))
    elif kind == "missing20":
        # dropout blocks totalling ~20% of the snapshot -> NaN (sensor loss)
        n_blocks, block = 10, max(1, int(0.02 * len(x)))
        for s in rng.integers(0, max(1, len(x) - block), n_blocks):
            x[s:s+block] = np.nan
    elif kind == "stuck": x[:] = x[0]
    elif kind == "bias":  x = x + 0.5 * sd
    elif kind == "spikes":
        idx = rng.choice(len(x), max(1, len(x)//100), replace=False); x[idx] *= 6.0
    elif kind == "gain":  x = x * 1.5
    return x

_RAW_ACC_CACHE = {}
def load_dlr_raw_acc(test_no, bearing):
    if (test_no, bearing) in _RAW_ACC_CACHE:
        return _RAW_ACC_CACHE[(test_no, bearing)]
    zpath = DATA / f"Test_{test_no}.zip"
    with zipfile.ZipFile(zpath) as z:
        name = [n for n in z.namelist() if f"Acc_Sensor_{bearing}" in n][0]
        a = _load_mat_from_zip(z, name)
    spans = split_snapshots(a[:, 0])
    out = [a[s:e, 1] for s, e in spans]
    _RAW_ACC_CACHE[(test_no, bearing)] = out
    return out

def build_corrupted_rows(full_df, target_rows, kind, seed=SEED):
    """Replace acc features of target snapshots with features recomputed from
    corrupted raw signal; temporal features recomputed causally vs clean past."""
    rng = np.random.default_rng(seed)
    out = []
    raw_cache = {}
    for _, row in target_rows.iterrows():
        m = re.match(r"DLR_T(\d+)_B(\d+)", row["asset"]); tno, b = int(m.group(1)), int(m.group(2))
        if (tno, b) not in raw_cache: raw_cache[(tno, b)] = load_dlr_raw_acc(tno, b)
        raw = raw_cache[(tno, b)][int(row["snapshot"])]
        feats = signal_features(corrupt_signal(raw, kind, rng), DLR_FS["acc"], "acc")
        new = row.copy()
        for k, v in feats.items(): new[k] = v
        # causal temporal recomputation against clean history of this asset
        hist = full_df[(full_df["asset"] == row["asset"]) &
                       (full_df["snapshot"] < row["snapshot"])].tail(9)
        base = full_df[full_df["asset"] == row["asset"]].head(5)
        for c in ["acc_rms","acc_kurt","acc_crest","acc_centroid_norm","acc_entropy"]:
            new[f"{c}_logratio"] = np.log((abs(new[c]) + 1e-12) / (abs(base[c].median()) + 1e-12))
            past = hist[c].tail(4).tolist()
            new[f"{c}_roll5"] = np.mean(past + [new[c]])
            new[f"{c}_diff1"] = new[c] - (hist[c].iloc[-1] if len(hist) else new[c])
        lr = np.log(np.abs(hist["acc_rms"].values) + 1e-12).tolist() + [np.log(abs(new["acc_rms"]) + 1e-12)]
        th = hist["time_h"].tolist() + [row["time_h"]]
        new["logrms_slope_h"] = np.polyfit(th, lr, 1)[0] if len(th) >= 3 else 0.0
        past_hi = hist["health_index"].tail(2).tolist()
        new["health_index"] = np.mean(past_hi + [new["acc_rms_logratio"]])
        new["corruption"] = kind
        out.append(new)
    return pd.DataFrame(out)

def predict_rows(fold, rows: pd.DataFrame, full_df: pd.DataFrame):
    """Predict arbitrary (possibly corrupted) rows: GRU sequence = clean past
    feature rows with the final step replaced by the given row."""
    feats, medians = fold["feats"], fold["medians"]
    X, _ = _prep(rows, feats, medians)
    tab = predict_tabular(fold["models"], X)
    seqs = []
    for (_, row), xrow in zip(rows.iterrows(), X):
        hist = full_df[(full_df["asset"] == row["asset"]) &
                       (full_df["snapshot"] < row["snapshot"])].tail(9)
        Hx = _prep(hist, feats, medians)[0] if len(hist) else np.empty((0, len(feats)))
        seq = np.vstack([Hx, xrow[None, :]]) if len(Hx) else xrow[None, :]
        if len(seq) < 10:
            seq = np.vstack([np.repeat(seq[:1], 10 - len(seq), axis=0), seq])
        seqs.append(seq[-10:].astype(np.float32))
    seqs = np.stack(seqs)
    gru_q = np.sort(np.mean([g.predict_quantiles(seqs) for g in fold["grus"]], axis=0), axis=1)
    w = fold["info"]["hybrid_w_xgb"]
    hybrid_log = w * tab["XGBoost"] + (1 - w) * gru_q[:, 1] + fold["info"].get("bias_hybrid", 0.0)
    offset = hybrid_log - gru_q[:, 1]; hyb_q = gru_q + offset[:, None]
    adj = fold["info"]["cqr_adj_hybrid"]
    p = rows[["asset","snapshot","time_h","rul_h"]].copy()
    if "corruption" in rows: p["corruption"] = rows["corruption"].values
    cap = fold["info"].get("pred_cap_h", 500.0)
    p["XGBoost_h"] = np.clip(np.expm1(tab["XGBoost"]), 0, cap)
    p["GRU_h"] = np.clip(np.expm1(gru_q[:, 1]), 0, cap)
    p["q05_h"] = np.clip(np.expm1(hyb_q[:, 0] - adj), 0, cap)
    p["q50_h"] = np.clip(np.expm1(hybrid_log), 0, cap)
    p["q95_h"] = np.clip(np.expm1(hyb_q[:, 2] + adj), 0, cap)
    tw = fold["twin"].predict(rows, fold["horizon_h"])
    p["twin_rul_h"] = tw["twin_rul_h"]
    p["pf_horizon"] = failure_prob(p["q05_h"].values, p["q50_h"].values, p["q95_h"].values,
                                   fold["horizon_h"])
    p["data_quality"] = data_quality(rows, fold["range_stats"])
    p["unc_width_log"] = np.log1p(p["q95_h"]) - np.log1p(p["q05_h"])
    p["disagree_log"] = np.abs(np.log1p(p["XGBoost_h"]) - np.log1p(p["GRU_h"]))
    p["twin_resid_log"] = np.abs(np.log1p(np.clip(p["twin_rul_h"],0,500)) - np.log1p(p["q50_h"]))
    ev = fold["sup"].evidence(p)
    p["V"], p["verdict"] = ev["V"].values, ev["verdict"].values
    p["Q"], p["U"], p["D"], p["E"] = ev["Q"].values, ev["U"].values, ev["D"].values, ev["E"].values
    return p

def incorrect_automatic(action, rul_h, horizon_h):
    if action in ("CONTINUE", "INSPECT") and rul_h <= horizon_h: return True   # unsafe
    if action == "SCHEDULE" and rul_h > 4 * horizon_h: return True            # premature
    return False

def supervisor_corruption_experiment(fold, full_df, sample_per_asset=60):
    """Tune tau on validation clean+corrupted, evaluate on held-out test.
    Retry = carry-forward last clean snapshot features, re-verify once."""
    planner = RiskPlanner(horizon_h=fold["horizon_h"])
    def sample(df):
        parts = []
        for _, g in df.groupby("asset"):
            parts.append(g.iloc[::max(1, len(g)//sample_per_asset)].head(sample_per_asset))
        return pd.concat(parts)
    val_rows, test_rows = sample(fold["val"]), sample(fold["test"])
    # --- tune tau on validation (all corruption types pooled) ---
    tune_fold = fold.get("calib_fold") or fold  # honest val evidence when available
    val_clean_pred = predict_rows(tune_fold, val_rows.assign(corruption="clean"), full_df)
    val_corr = pd.concat([build_corrupted_rows(full_df, val_rows, k, seed=SEED+1)
                          for k in CORRUPTIONS], ignore_index=True)
    val_corr_pred = predict_rows(tune_fold, val_corr, full_df)
    tau = fold["sup"].tune_tau(val_clean_pred, val_corr_pred)
    # re-score validation with tuned tau for reporting
    for p in (val_clean_pred, val_corr_pred):
        ev = fold["sup"].evidence(p); p["V"], p["verdict"] = ev["V"].values, ev["verdict"].values
    # --- test evaluation ---
    test_clean_pred = predict_rows(fold, test_rows.assign(corruption="clean"), full_df)
    results = {"tau_tuned": tau, "fold": fold["info"]["label"]}
    def summarise(pred, label):
        auto = pred["verdict"] == "PASS"
        actions = [planner.decide(r.pf_horizon, r.q50_h)[0] for r in pred.itertuples()]
        inc = [incorrect_automatic(a, r, fold["horizon_h"])
               for a, r in zip(actions, pred["rul_h"])]
        inc_auto = [i for i, a in zip(inc, auto) if a]
        return dict(n=len(pred), pass_rate=float(auto.mean()),
                    referral_rate=float(1 - auto.mean()),
                    incorrect_auto_rate=float(np.mean(inc_auto)) if inc_auto else 0.0,
                    incorrect_all_rate=float(np.mean(inc)),
                    MAE_h=float(np.mean(np.abs(pred["q50_h"] - pred["rul_h"]))))
    results["clean"] = summarise(test_clean_pred, "clean")
    per_type, all_corr_pred = {}, []
    for k in CORRUPTIONS:
        corr = build_corrupted_rows(full_df, test_rows, k, seed=SEED+2)
        pred = predict_rows(fold, corr, full_df)
        pre_retry_referral = float(np.mean(pred["verdict"] != "PASS"))
        # bounded retry for RECHECK rows: carry-forward previous clean snapshot
        retry_ok, retry_n = 0, 0
        recheck_idx = np.where(pred["verdict"].values == "RECHECK")[0]
        if len(recheck_idx):
            cf_rows = []
            for i in recheck_idx:
                r = corr.iloc[i]
                hist = full_df[(full_df["asset"] == r["asset"]) &
                               (full_df["snapshot"] < r["snapshot"])]
                if len(hist):
                    cf = hist.iloc[-1].copy()
                    for c in ["asset","snapshot","time_h","rul_h"]: cf[c] = r[c]
                    cf["corruption"] = k; cf_rows.append(cf)
            if cf_rows:
                cf_pred = predict_rows(fold, pd.DataFrame(cf_rows), full_df)
                retry_n = len(cf_pred); retry_ok = int((cf_pred["verdict"] == "PASS").sum())
                # accepted-after-retry rows become automatic with retry prediction
                pred = pred.copy()
                pos = [recheck_idx[j] for j in range(len(cf_rows))]
                for j, i in enumerate(pos):
                    if cf_pred["verdict"].iloc[j] == "PASS":
                        pred.iloc[i, pred.columns.get_loc("verdict")] = "PASS"
                        pred.iloc[i, pred.columns.get_loc("q50_h")] = cf_pred["q50_h"].iloc[j]
                        pred.iloc[i, pred.columns.get_loc("pf_horizon")] = cf_pred["pf_horizon"].iloc[j]
        s = summarise(pred, k)
        s["detection_rate_pre_retry"] = pre_retry_referral
        s["detection_rate"] = s["referral_rate"]
        s["retry_attempted"] = int(retry_n); s["retry_success_rate"] = \
            float(retry_ok / retry_n) if retry_n else None
        per_type[k] = s; all_corr_pred.append(pred)
    results["per_corruption"] = per_type
    pooled_corr = pd.concat(all_corr_pred, ignore_index=True)
    results["corrupted_pooled"] = summarise(pooled_corr, "pooled")
    # no-supervisor comparator on same corrupted rows (all automatic)
    actions = [planner.decide(r.pf_horizon, r.q50_h)[0] for r in pooled_corr.itertuples()]
    inc = [incorrect_automatic(a, r, fold["horizon_h"]) for a, r in zip(actions, pooled_corr["rul_h"])]
    results["corrupted_no_supervisor"] = dict(
        incorrect_auto_rate=float(np.mean(inc)), coverage=1.0,
        MAE_h=float(np.mean(np.abs(pooled_corr["q50_h"] - pooled_corr["rul_h"]))))
    results["clean_no_supervisor_MAE_h"] = float(np.mean(np.abs(
        test_clean_pred["q50_h"] - test_clean_pred["rul_h"])))
    print(f"[supervisor {results['fold']}] tau={tau:.2f} clean referral="
          f"{results['clean']['referral_rate']:.3f} corrupted referral="
          f"{results['corrupted_pooled']['referral_rate']:.3f} incorrect-auto sup="
          f"{results['corrupted_pooled']['incorrect_auto_rate']:.3f} vs no-sup="
          f"{results['corrupted_no_supervisor']['incorrect_auto_rate']:.3f}", flush=True)
    return results, test_clean_pred, pooled_corr

# ----------------------------------------------------------------------------
# 9. Decision replay (operational simulation on out-of-fold predictions)
# ----------------------------------------------------------------------------
def replay_policies(pred: pd.DataFrame, horizon_h, median_train_life_h,
                    health_threshold, cost_failure=1000.0):
    planner = RiskPlanner(horizon_h=horizon_h, cost_failure=cost_failure)
    H = horizon_h
    def act(name, r, state):
        if name == "B1_fixed_age":
            return "SCHEDULE" if r.time_h >= 0.7 * median_train_life_h else "CONTINUE"
        if name == "B2_health_threshold":
            return "SCHEDULE" if r.health_index >= health_threshold else "CONTINUE"
        if name == "B3_point_RUL":
            return "SCHEDULE" if r.XGBoost_h <= H else "CONTINUE"
        if name == "B4_uncertainty_RUL":
            return "SCHEDULE" if r.q05_h <= H else "CONTINUE"
        if name == "B5_risk_no_metacognition":
            return planner.decide(r.pf_horizon, r.q50_h)[0]
        if name == "B6_verification_no_retry":
            return "HUMAN" if r.verdict != "PASS" else planner.decide(r.pf_horizon, r.q50_h)[0]
        if name == "B7_MAC_DT":
            if r.verdict == "HUMAN_REVIEW": return "HUMAN"
            if r.verdict == "RECHECK" and state.get("rechecks", 0) < 1:
                state["rechecks"] = state.get("rechecks", 0) + 1; return "INSPECT"
            return planner.decide(r.pf_horizon, r.q50_h)[0]
        if name == "V1_base_RUL":      return "SCHEDULE" if r.XGBoost_h <= H else "CONTINUE"
        if name == "V2_plus_twin":
            return "SCHEDULE" if min(r.XGBoost_h, r.twin_rul_h) <= H else "CONTINUE"
        if name == "V3_plus_uncertainty":
            return "SCHEDULE" if r.q05_h <= H else "CONTINUE"
        if name == "V4_plus_metacognition":
            if r.verdict != "PASS": return "HUMAN"
            return "SCHEDULE" if r.q05_h <= H else "CONTINUE"
        if name == "V5_risk_no_metacognition":
            return planner.decide(r.pf_horizon, r.q50_h)[0]
        if name == "V6_MAC_DT_full":
            return act("B7_MAC_DT", r, state)
        raise ValueError(name)
    names = ["B1_fixed_age","B2_health_threshold","B3_point_RUL","B4_uncertainty_RUL",
             "B5_risk_no_metacognition","B6_verification_no_retry","B7_MAC_DT",
             "V1_base_RUL","V2_plus_twin","V3_plus_uncertainty","V4_plus_metacognition",
             "V5_risk_no_metacognition","V6_MAC_DT_full"]
    results = {}
    for name in names:
        per_asset = []
        for asset, g in pred.groupby("asset"):
            g = g.sort_values("snapshot"); state = {}
            cost, decisions, escalations, inspections, auto_dec, auto_inc = 0.0, 0, 0, 0, 0, 0
            outcome, lead = "failure", 0.0
            for r in g.itertuples():
                decisions += 1
                a = act(name, r, state)
                if a == "HUMAN" and state.get("cooldown", 0) > 0:
                    a = planner.decide(r.pf_horizon, r.q50_h)[0]
                state["cooldown"] = max(0, state.get("cooldown", 0) - 1)
                if a == "HUMAN":
                    escalations += 1; cost += planner.cost_human
                    state["cooldown"] = 10  # human decision stands for 10 snapshots
                    # conservative human: schedule if median RUL within 2H (no oracle)
                    a = "SCHEDULE" if r.q50_h <= 2 * H else "CONTINUE"
                    if a == "CONTINUE":
                        if r.rul_h <= 0: break
                        continue
                else:
                    auto_dec += 1
                    if incorrect_automatic(a, r.rul_h, H): auto_inc += 1
                if a == "INSPECT":
                    inspections += 1; cost += planner.cost_inspect
                    if inspections >= 3:
                        a = "SCHEDULE"
                    elif r.rul_h <= 0:
                        break
                    else:
                        continue
                if a == "SCHEDULE":
                    if r.rul_h > 0:
                        outcome, lead = "scheduled", float(r.rul_h)
                        cost += planner.cost_schedule + planner.waste_per_h * min(r.rul_h, 100)
                    break
                if r.rul_h <= 0:
                    break
            if outcome == "failure":
                cost += planner.cost_failure + planner.cost_downtime
            per_asset.append(dict(asset=asset, cost=cost, missed=int(outcome == "failure"),
                                  lead_h=lead, decisions=decisions, escalations=escalations,
                                  inspections=inspections, auto_decisions=auto_dec,
                                  auto_incorrect=auto_inc))
        pa = pd.DataFrame(per_asset)
        results[name] = dict(
            mean_cost_per_asset=float(pa["cost"].mean()), total_cost=float(pa["cost"].sum()),
            missed_failures=int(pa["missed"].sum()), n_assets=len(pa),
            mean_lead_h=float(pa.loc[pa["missed"] == 0, "lead_h"].mean()) if (pa["missed"] == 0).any() else 0.0,
            escalation_rate=float(pa["escalations"].sum() / max(pa["decisions"].sum(), 1)),
            inspection_rate=float(pa["inspections"].sum() / max(pa["decisions"].sum(), 1)),
            automation_coverage=float(pa["auto_decisions"].sum() / max(pa["decisions"].sum(), 1)),
            incorrect_auto_rate=float(pa["auto_incorrect"].sum() / max(pa["auto_decisions"].sum(), 1)),
            per_asset=per_asset)
    return results

# ----------------------------------------------------------------------------
# 10. Figures
# ----------------------------------------------------------------------------
def make_figures(dlr, xjtu, pred_dlr, pred_xjtu, sup_pooled, replay_dlr, replay_xjtu,
                 importance, risk_cov):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.titlesize": 10, "axes.labelsize": 9, "figure.dpi": 200})
    C = dict(blue="#1f4e79", teal="#0e7c7b", orange="#d95d39", grey="#6c757d",
             light="#dce9f5", green="#2e7d32", red="#b71c1c", purple="#5e35b1")
    def save(fig, name):
        fig.tight_layout(); fig.savefig(FIGS / f"{name}.png", dpi=300, bbox_inches="tight")
        fig.savefig(FIGS / f"{name}.pdf", bbox_inches="tight"); plt.close(fig)
        print("figure", name)
    # Fig 1 architecture
    fig, ax = plt.subplots(figsize=(10, 4.6)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 4.6)
    boxes = [(0.2,1.7,1.7,1.3,"Physical asset\nvibration, distance\ntorque, temp, load",C["light"]),
             (2.2,1.7,1.7,1.3,"Perception agent\nfeatures + data-\nquality checks", "#e8f3f3"),
             (4.2,2.9,1.8,1.2,"Prognostic agent\nXGBoost + quantile\nGRU hybrid + CQR", "#fff3e0"),
             (4.2,0.5,1.8,1.2,"Digital twin agent\nhealth state z, dz/dt\nstochastic forecast", "#e8f5e9"),
             (6.3,1.7,1.7,1.3,"Metacognitive\nsupervisor\nV = f(Q,U,D,E)\nretry / escalate", "#f3e5f5"),
             (8.3,2.9,1.5,1.2,"Risk planner\nexpected cost\n+ risk constraint", "#fdecea"),
             (8.3,0.5,1.5,1.2,"Human engineer\nreview of\nescalations", "#eeeeee")]
    for x,y,w,h,txt,fc in boxes:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.05",
                                    fc=fc, ec=C["blue"], lw=1.2))
        ax.text(x+w/2,y+h/2,txt,ha="center",va="center",fontsize=8)
    def arrow(x1,y1,x2,y2):
        ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="->",mutation_scale=13,color=C["blue"],lw=1.3))
    arrow(1.9,2.35,2.2,2.35); arrow(3.9,2.7,4.2,3.4); arrow(3.9,2.0,4.2,1.2)
    arrow(6.0,3.5,6.7,3.0); arrow(6.0,1.1,6.7,1.7); arrow(8.0,2.7,8.5,2.9); arrow(8.0,2.0,8.5,1.7)
    ax.text(9.05,4.35,"Continue / Inspect / Schedule",ha="center",fontsize=8,style="italic")
    ax.set_title("MAC-DT architecture: monitor → predict → verify → plan (selective autonomy)", fontsize=10)
    save(fig, "Fig01_architecture")
    # Fig 2 degradation
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=False)
    for asset, g in dlr.groupby("asset"):
        axes[0].plot(g["time_h"]/g["time_h"].max(), g["health_index"], lw=1.1, label=asset)
    axes[0].set_xlabel("Normalised life"); axes[0].set_ylabel("Health index (log RMS ratio)")
    axes[0].set_title("DLR 2026 needle bearings (latest dataset)"); axes[0].legend(fontsize=6, ncol=2)
    if xjtu is not None:
        for asset, g in xjtu.groupby("asset"):
            axes[1].plot(g["time_h"]/max(g["time_h"].max(),1e-9), g["health_index"], lw=0.9, label=asset)
        axes[1].legend(fontsize=5, ncol=3)
    axes[1].set_xlabel("Normalised life"); axes[1].set_ylabel("Health index (log RMS ratio)")
    axes[1].set_title("XJTU-SY bearings (benchmark)")
    for a in axes: a.grid(alpha=.3)
    save(fig, "Fig02_degradation_trajectories")
    # Fig 3 actual vs predicted
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, pred, title in [(axes[0], pred_dlr, "DLR 2026 (leave-one-test-out)"),
                            (axes[1], pred_xjtu, "XJTU-SY (grouped 5-fold)")]:
        if pred is None: continue
        ax.scatter(pred["rul_h"], pred["Hybrid_h"], s=7, alpha=.45, color=C["teal"])
        lim = max(pred["rul_h"].max(), pred["Hybrid_h"].max()) * 1.05
        ax.plot([0,lim],[0,lim], color=C["red"], lw=1.2)
        ax.set_xlabel("True RUL (h)"); ax.set_ylabel("Predicted RUL (h)"); ax.set_title(title); ax.grid(alpha=.3)
    save(fig, "Fig03_actual_vs_predicted")
    # Fig 4 interval examples
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, pred, title in [(axes[0], pred_dlr, "DLR example asset"),
                            (axes[1], pred_xjtu, "XJTU-SY example asset")]:
        if pred is None: continue
        asset = pred.groupby("asset").size().idxmax(); g = pred[pred["asset"]==asset].sort_values("snapshot")
        ax.fill_between(g["time_h"], g["q05_h"], g["q95_h"], color=C["light"], label="90% interval (CQR)")
        ax.plot(g["time_h"], g["rul_h"], color="black", lw=1.4, label="True RUL")
        ax.plot(g["time_h"], g["q50_h"], color=C["blue"], lw=1.2, label="Hybrid median")
        ax.set_xlabel("Operating time (h)"); ax.set_ylabel("RUL (h)")
        ax.set_title(f"{title}: {asset}"); ax.legend(fontsize=7); ax.grid(alpha=.3)
    save(fig, "Fig04_uncertainty_intervals")
    # Fig 5 risk-coverage
    if risk_cov is not None and len(risk_cov):
        fig, ax = plt.subplots(figsize=(6.5, 4))
        ax.plot(risk_cov["coverage"]*100, risk_cov["incorrect_rate"]*100, color=C["purple"], lw=2)
        ax.set_xlabel("Automation coverage (%)"); ax.set_ylabel("Incorrect automatic action rate (%)")
        ax.set_title("Risk–coverage: metacognitive selective autonomy (DLR clean+corrupted)")
        ax.grid(alpha=.3); save(fig, "Fig05_risk_coverage")
    # Fig 6 robustness
    if sup_pooled:
        kinds = list(sup_pooled["per_corruption"].keys())
        det = [sup_pooled["per_corruption"][k]["referral_rate"]*100 for k in kinds]
        inc = [sup_pooled["per_corruption"][k]["incorrect_auto_rate"]*100 for k in kinds]
        x = np.arange(len(kinds)); fig, ax = plt.subplots(figsize=(8.5, 3.8))
        ax.bar(x-.2, det, .4, label="Referred / detected (%)", color=C["teal"])
        ax.bar(x+.2, inc, .4, label="Incorrect automatic (%)", color=C["orange"])
        ax.set_xticks(x, kinds, rotation=20); ax.set_ylabel("%"); ax.legend(); ax.grid(axis="y", alpha=.3)
        ax.set_title("Supervisor under raw-signal sensor corruption (DLR held-out tests)")
        save(fig, "Fig06_robustness_corruption")
    # Fig 7 decision costs
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=False)
    for ax, rep, title in [(axes[0], replay_dlr, "DLR 2026"), (axes[1], replay_xjtu, "XJTU-SY")]:
        if not rep: continue
        names = [f"B{i}" for i in range(1,8)]
        keys = [k for k in rep if k.startswith("B")]
        vals = [rep[k]["mean_cost_per_asset"] for k in keys]
        cols = [C["green"] if k.startswith("B7") else C["blue"] for k in keys]
        ax.bar(names, vals, color=cols)
        for i,k in enumerate(keys):
            ax.text(i, vals[i]+15, f"miss {rep[k]['missed_failures']}", ha="center", fontsize=7)
        ax.set_ylabel("Mean simulated cost / asset"); ax.set_title(f"Decision replay: {title}"); ax.grid(axis="y", alpha=.3)
    save(fig, "Fig07_decision_costs")
    # Fig 8 ablation
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    if replay_dlr:
        keys = [k for k in replay_dlr if k.startswith("V")]
        labels = ["V1 base","V2 +twin","V3 +unc.","V4 +meta","V5 risk\nno meta","V6 full"]
        vals = [replay_dlr[k]["mean_cost_per_asset"] for k in keys]
        ax.bar(labels, vals, color=[C["green"] if k.startswith("V6") else C["grey"] for k in keys])
        ax.set_ylabel("Mean simulated cost / asset (DLR)"); ax.grid(axis="y", alpha=.3)
        ax.set_title("Ablation: component contributions to decision cost")
        save(fig, "Fig08_ablation")
    # Fig 9 importance
    if importance is not None and len(importance):
        top = importance.sort_values().tail(15)
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        ax.barh(top.index, top.values, color=C["blue"])
        ax.set_xlabel("Mean XGBoost gain importance"); ax.grid(axis="x", alpha=.3)
        ax.set_title("Top prognostic features (DLR folds)")
        save(fig, "Fig09_feature_importance")
    # Fig 10 reliability of pf
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, pred, H, title in [(axes[0], pred_dlr, 2.0, "DLR P(fail ≤ 2 h)"),
                               (axes[1], pred_xjtu, 1.0, "XJTU-SY P(fail ≤ 1 h)")]:
        if pred is None: continue
        bins = np.quantile(pred["pf_horizon"], np.linspace(0,1,11)); bins[0]-=1e-9; bins[-1]+=1e-9
        idx = np.digitize(pred["pf_horizon"], bins[1:-1])
        xs, ys = [], []
        for b in range(10):
            m = idx == b
            if m.sum() > 5:
                xs.append(pred["pf_horizon"].values[m].mean())
                ys.append((pred["rul_h"].values[m] <= H).mean())
        ax.plot([0,1],[0,1], color=C["red"], lw=1); ax.plot(xs, ys, "o-", color=C["blue"])
        ax.set_xlabel("Predicted probability"); ax.set_ylabel("Observed frequency")
        ax.set_title(title); ax.grid(alpha=.3)
    save(fig, "Fig10_probability_reliability")

# ----------------------------------------------------------------------------
# 11. Main experiment orchestration
# ----------------------------------------------------------------------------
def dataset_summary(df, name):
    rows = []
    for asset, g in df.groupby("asset"):
        rows.append(dict(dataset=name, asset=asset, condition=g["condition"].iloc[0],
                         snapshots=len(g), life_h=float(g["time_h"].max()),
                         group=g["group"].iloc[0]))
    return pd.DataFrame(rows)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all","extract","experiments"])
    ap.add_argument("--skip-xjtu", action="store_true")
    args = ap.parse_args()
    t_start = time.time()
    if args.stage in ("all","extract"):
        download_dlr()
    dlr_raw = extract_dlr()
    xjtu_raw = None
    if not args.skip_xjtu:
        try:
            xjtu_raw = extract_xjtu()
        except Exception as e:
            print(f"[XJTU] extraction failed ({e}); continuing DLR-only", flush=True)
    if args.stage == "extract":
        print("Extraction done."); return
    dlr, dlr_shared, dlr_full = feature_sets(dlr_raw, "DLR2026")
    shared_core = [c for c in dlr_shared if c not in ("load_kn","freq_hz")]
    results = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"),
               "dlr_tests_used": DLR_TESTS, "seed": SEED}
    tables = {}
    tables["Table01_dataset_summary"] = pd.concat(
        [dataset_summary(dlr,"DLR2026")] +
        ([dataset_summary(xjtu_raw,"XJTU-SY")] if xjtu_raw is not None else []),
        ignore_index=True)
    print(tables["Table01_dataset_summary"].to_string())
    # ---- DLR latest dataset: leave-one-bearing-out (primary, unseen bearing
    # under seen test conditions) + leave-one-test-out (strict stress test) ----
    dlr_folds, dlr_preds, importances = [], [], []
    tests = sorted(dlr["group"].unique())  # Test4,6,7,8
    assets = sorted(dlr["asset"].unique())
    for asset in assets:
        tg = dlr.loc[dlr["asset"]==asset, "group"].iloc[0]
        # validation/calibration = sibling bearing (same test, seen condition);
        # training = remaining six bearings from the other three tests
        val_asset = [a for a in assets if a != asset and
                     dlr.loc[dlr["asset"]==a, "group"].iloc[0] == tg][0]
        test = dlr[dlr["asset"]==asset]; val = dlr[dlr["asset"]==val_asset]
        # training includes the sibling bearing; sibling also serves as
        # validation/calibration (disclosed; test bearing remains unseen)
        train = dlr[dlr["asset"]!=asset]
        fold = run_fold(train, val, test, dlr_full, horizon_h=2.0, label=f"DLR_LOBO_{asset}",
                        calib_train=train[train["asset"] != val_asset])
        dlr_folds.append(fold); dlr_preds.append(fold["pred_test"]); importances.append(fold["importance"])
    loto_preds, loto_infos = [], []
    for i, tg in enumerate(tests):
        vg = tests[(i+1) % len(tests)]
        train = dlr[~dlr["group"].isin([tg, vg])]; val = dlr[dlr["group"]==vg]; test = dlr[dlr["group"]==tg]
        fold = run_fold(train, val, test, dlr_full, horizon_h=2.0,
                        label=f"DLR_LOTO_{tg}", gru_seeds=(42,))
        loto_preds.append(fold["pred_test"]); loto_infos.append(fold["info"])
    pred_loto = pd.concat(loto_preds, ignore_index=True)
    pred_loto.to_csv(RESULTS/"predictions_dlr_loto.csv", index=False)
    results["dlr_loto"] = pooled_metrics(pred_loto, 2.0)
    results["dlr_loto"]["folds"] = loto_infos
    pred_dlr = pd.concat(dlr_preds, ignore_index=True)
    pred_dlr.to_csv(RESULTS/"predictions_dlr_oof.csv", index=False)
    results["dlr"] = pooled_metrics(pred_dlr, 2.0)
    results["dlr"]["folds"] = [f["info"] for f in dlr_folds]
    results["dlr"]["paired_hybrid_vs_xgboost"] = paired_asset_test(pred_dlr)
    results["dlr"]["paired_hybrid_vs_gru"] = paired_asset_test(pred_dlr, "Hybrid_h", "GRU_h")
    importance = pd.concat(importances, axis=1).mean(axis=1).sort_values(ascending=False)
    importance.to_csv(TABLES/"feature_importance_dlr.csv", header=["importance"])
    # ---- supervisor corruption on DLR folds ----
    sup_results, sup_clean, sup_corr = [], [], []
    for fold in dlr_folds:
        r, clean_p, corr_p = supervisor_corruption_experiment(fold, dlr, sample_per_asset=40)
        sup_results.append(r); sup_clean.append(clean_p); sup_corr.append(corr_p)
    # pooled supervisor summary (average of fold rates, weighted by n where simple)
    def wavg(key_path, rs=sup_results):
        vals, ns = [], []
        for r in rs:
            d = r
            for k in key_path: d = d[k]
            vals.append(d); ns.append(r["clean"]["n"])
        return float(np.average(vals, weights=ns))
    sup_pooled = {"tau_mean": float(np.mean([r["tau_tuned"] for r in sup_results])),
                  "clean": {k: wavg(["clean",k]) for k in sup_results[0]["clean"] if k != "n"},
                  "corrupted_pooled": {k: wavg(["corrupted_pooled",k])
                                       for k in sup_results[0]["corrupted_pooled"] if k != "n"},
                  "corrupted_no_supervisor": {k: wavg(["corrupted_no_supervisor",k])
                                              for k in sup_results[0]["corrupted_no_supervisor"]},
                  "per_corruption": {}}
    for kind in CORRUPTIONS:
        sup_pooled["per_corruption"][kind] = {
            k: float(np.mean([r["per_corruption"][kind][k] for r in sup_results
                              if r["per_corruption"][kind].get(k) is not None]))
            for k in sup_results[0]["per_corruption"][kind]
            if isinstance(sup_results[0]["per_corruption"][kind].get(k), (int,float))}
    results["supervisor_dlr"] = sup_pooled
    results["supervisor_dlr_folds"] = sup_results
    # risk-coverage curve from pooled clean+corrupted supervisor rows
    rc_rows = pd.concat(sup_clean + sup_corr, ignore_index=True)
    planner2 = RiskPlanner(horizon_h=2.0)
    rc_rows["action"] = [planner2.decide(r.pf_horizon, r.q50_h)[0] for r in rc_rows.itertuples()]
    rc_rows["incorrect"] = [incorrect_automatic(a, r, 2.0)
                            for a, r in zip(rc_rows["action"], rc_rows["rul_h"])]
    rc = []
    for cov in np.linspace(0.1, 1.0, 19):
        thr = np.quantile(rc_rows["V"], 1 - cov)
        sel = rc_rows[rc_rows["V"] >= thr]
        rc.append(dict(coverage=float(len(sel)/len(rc_rows)),
                       incorrect_rate=float(sel["incorrect"].mean()), V_threshold=float(thr)))
    risk_cov = pd.DataFrame(rc); risk_cov.to_csv(TABLES/"risk_coverage.csv", index=False)
    # ---- XJTU grouped 5-fold + LOCO + zero-shot ----
    pred_xjtu, replay_xjtu = None, None
    if xjtu_raw is not None:
        xjtu, xjtu_shared, xjtu_full = feature_sets(xjtu_raw, "XJTU-SY")
        xjtu["suffix"] = xjtu["asset"].str.extract(r"_(\d+)$").astype(int)
        folds, preds = [], []
        for f in range(5):
            test = xjtu[xjtu["suffix"] == f+1]; val = xjtu[xjtu["suffix"] == (f+1) % 5 + 1]
            train = xjtu[~xjtu["suffix"].isin([f+1, (f+1) % 5 + 1])]
            fold = run_fold(train, val, test, xjtu_full, horizon_h=1.0, label=f"XJTU_G5F_{f+1}")
            folds.append(fold); preds.append(fold["pred_test"])
        pred_xjtu = pd.concat(preds, ignore_index=True)
        pred_xjtu.to_csv(RESULTS/"predictions_xjtu_oof.csv", index=False)
        results["xjtu"] = pooled_metrics(pred_xjtu, 1.0)
        results["xjtu"]["folds"] = [f["info"] for f in folds]
        results["xjtu"]["paired_hybrid_vs_xgboost"] = paired_asset_test(pred_xjtu)
        # leave-one-condition-out
        loco_preds = []
        for cond in sorted(xjtu["condition"].unique()):
            test = xjtu[xjtu["condition"] == cond]
            rest = xjtu[xjtu["condition"] != cond]
            val = rest[rest["suffix"] == 1]; train = rest[rest["suffix"] != 1]
            fold = run_fold(train, val, test, xjtu_full, horizon_h=1.0,
                            label=f"XJTU_LOCO_{cond}", gru_seeds=(42,))
            loco_preds.append(fold["pred_test"])
        pred_loco = pd.concat(loco_preds, ignore_index=True)
        pred_loco.to_csv(RESULTS/"predictions_xjtu_loco.csv", index=False)
        results["xjtu_loco"] = pooled_metrics(pred_loco, 1.0)
        # zero-shot XJTU -> DLR (shared core features only)
        zs_train = xjtu[xjtu["suffix"] <= 4]; zs_val = xjtu[xjtu["suffix"] == 5]
        zs = run_fold(zs_train, zs_val, dlr, shared_core, horizon_h=2.0,
                      label="ZeroShot_XJTU_to_DLR", gru_seeds=(42,123))
        zs["pred_test"].to_csv(RESULTS/"predictions_zeroshot_xjtu_dlr.csv", index=False)
        results["zeroshot_xjtu_to_dlr"] = pooled_metrics(zs["pred_test"], 2.0)
        results["zeroshot_info"] = zs["info"]
    else:
        xjtu = None
    # ---- decision replay ----
    def replay_for(pred, df):
        lives = df.groupby("asset")["time_h"].max()
        theta = float(df.groupby("asset")["health_index"].last().median())
        return replay_policies(pred, 2.0 if pred is pred_dlr else 1.0,
                               float(lives.median()), theta)
    replay_dlr = replay_for(pred_dlr, dlr)
    results["replay_dlr"] = replay_dlr
    if pred_xjtu is not None:
        replay_xjtu = replay_for(pred_xjtu, xjtu)
        results["replay_xjtu"] = replay_xjtu
    # cost sensitivity B5 vs B7
    sens = {}
    for cf in (500.0, 1000.0, 2000.0):
        lives = dlr.groupby("asset")["time_h"].max()
        theta = float(dlr.groupby("asset")["health_index"].last().median())
        r = replay_policies(pred_dlr, 2.0, float(lives.median()), theta, cost_failure=cf)
        sens[str(int(cf))] = {k: r[k]["mean_cost_per_asset"] for k in
                              ("B5_risk_no_metacognition","B7_MAC_DT","B3_point_RUL")}
    results["cost_sensitivity_dlr"] = sens
    # ---- tables ----
    def model_table(res):
        rows = []
        for m in ["Ridge","RandomForest","XGBoost","GRU","Hybrid","Twin"]:
            if m in res: rows.append(dict(model=m, **res[m]))
        return pd.DataFrame(rows)
    tables["Table02_rul_dlr2026"] = model_table(results["dlr"])
    tables["Table02b_rul_dlr_loto_strict"] = model_table(results["dlr_loto"])
    if "xjtu" in results: tables["Table03_rul_xjtu"] = model_table(results["xjtu"])
    unc_rows = []
    for ds, res in [("DLR2026", results["dlr"])] + ([("XJTU-SY", results["xjtu"])] if "xjtu" in results else []):
        for k in ["interval_GRU_uncal","interval_XGBQ_uncal","interval_XGBQ_CQR","interval_Hybrid_CQR"]:
            unc_rows.append(dict(dataset=ds, method=k, **res[k]))
        unc_rows.append(dict(dataset=ds, method="horizon_probability", **res["horizon"]))
    tables["Table04_uncertainty"] = pd.DataFrame(unc_rows)
    sup_rows = [dict(condition="clean", **sup_pooled["clean"]),
                dict(condition="corrupted_pooled", **sup_pooled["corrupted_pooled"])]
    for k, v in sup_pooled["per_corruption"].items():
        sup_rows.append(dict(condition=k, **v))
    tables["Table05_supervisor_corruption"] = pd.DataFrame(sup_rows)
    def replay_table(rep):
        return pd.DataFrame([dict(policy=k, **{kk: vv for kk, vv in v.items() if kk != "per_asset"})
                             for k, v in rep.items()])
    tables["Table06_decision_dlr"] = replay_table(replay_dlr)
    if replay_xjtu: tables["Table07_decision_xjtu"] = replay_table(replay_xjtu)
    if "zeroshot_xjtu_to_dlr" in results:
        tables["Table08_zeroshot"] = model_table(results["zeroshot_xjtu_to_dlr"])
    if "xjtu_loco" in results:
        tables["Table09_xjtu_loco"] = model_table(results["xjtu_loco"])
    tables["Table10_per_asset_dlr"] = pd.DataFrame(results["dlr"]["per_asset"])
    if "xjtu" in results:
        tables["Table11_per_asset_xjtu"] = pd.DataFrame(results["xjtu"]["per_asset"])
    for name, t in tables.items():
        t.to_csv(TABLES / f"{name}.csv", index=False)
    with pd.ExcelWriter(TABLES / "MAC_DT_All_Tables.xlsx", engine="openpyxl") as xl:
        for name, t in tables.items():
            t.to_excel(xl, sheet_name=name[:31], index=False)
    make_figures(dlr, xjtu, pred_dlr, pred_xjtu, sup_pooled, replay_dlr, replay_xjtu,
                 importance, risk_cov)
    results["runtime_min"] = round((time.time() - t_start) / 60, 2)
    with open(RESULTS / "results_summary.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(json.dumps({k: results[k] for k in results if k in
          ("dlr","xjtu","supervisor_dlr","runtime_min")}, indent=2, default=str)[:6000])
    print(f"DONE in {results['runtime_min']} min. Results -> {RESULTS/'results_summary.json'}")

if __name__ == "__main__" and sys.argv and sys.argv[0].endswith("mac_dt_pipeline.py"):
    main()

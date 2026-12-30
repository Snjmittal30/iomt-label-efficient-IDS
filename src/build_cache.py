"""Convert the CICIoT2023 (Merged*.csv) and CICIoMT2024 (WiFi/MQTT) CSVs into float32 .npy caches.

CICIoMT2024 keeps its official train/test files apart: the test files in full, the train files
with the TCP/IP flood rows subsampled.
CICIoT2023 keeps every benign / recon / ARP-spoofing row of the attack types shared with
CICIoMT2024 and a random fraction of the flood rows; `w` stores 1/sampling-rate so that
metrics can be computed at the natural class prevalence.
`grp` is the source file index and `pos` the row index in it (for group / time-block splits).
"""
import argparse
import glob
import os
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

# 39 columns present in both releases (CICIoT2023 calls Duration "Time_To_Live").
FEATURES = ["Header_Length", "Protocol Type", "Duration", "Rate", "fin_flag_number",
            "syn_flag_number", "rst_flag_number", "psh_flag_number", "ack_flag_number",
            "ece_flag_number", "cwr_flag_number", "ack_count", "syn_count", "fin_count",
            "rst_count", "HTTP", "HTTPS", "DNS", "Telnet", "SMTP", "SSH", "IRC", "TCP", "UDP",
            "DHCP", "ARP", "ICMP", "IGMP", "IPv", "LLC", "Tot sum", "Min", "Max", "AVG", "Std",
            "Tot size", "IAT", "Number", "Variance"]
CLASSES = ["Benign", "ARP_Spoofing", "Recon", "DDoS", "DoS", "MQTT"]
# CICIoT2023 labels of the attack types that CICIoMT2024 also contains (base paper, Table 2).
IOT_MAP = {"BENIGN": 0, "MITM-ARPSPOOFING": 1,
           "RECON-OSSCAN": 2, "RECON-PORTSCAN": 2, "RECON-PINGSWEEP": 2, "VULNERABILITYSCAN": 2,
           "DDOS-TCP_FLOOD": 3, "DDOS-UDP_FLOOD": 3, "DDOS-SYN_FLOOD": 3, "DDOS-ICMP_FLOOD": 3,
           "DOS-TCP_FLOOD": 4, "DOS-UDP_FLOOD": 4, "DOS-SYN_FLOOD": 4, "DOS-HTTP_FLOOD": -1}


def iot_file(a):
    path, idx, frac = a
    rng = np.random.default_rng(1000 + idx)
    xs, ys, ws, ps, counts, off = [], [], [], [], {}, 0
    for c in pd.read_csv(path, chunksize=400_000):
        lab = c.pop("Label").astype(str).str.upper().str.strip()
        for k, v in lab.value_counts().items():
            counts[k] = counts.get(k, 0) + int(v)
        y = lab.map(IOT_MAP).fillna(-1).to_numpy(int)
        flood = y >= 3
        keep = (y >= 0) & (~flood | (rng.random(len(y)) < frac))
        c = c.rename(columns={"Time_To_Live": "Duration"})
        xs.append(c.loc[keep, FEATURES].to_numpy("float32"))
        ys.append(y[keep])
        ws.append(np.where(flood[keep], 1 / frac, 1.0))
        ps.append(off + np.flatnonzero(keep))
        off += len(y)
    return (np.vstack(xs), np.concatenate(ys).astype("int8"), np.concatenate(ws).astype("float32"),
            np.full(sum(map(len, ys)), idx, "int16"), np.concatenate(ps).astype("int32"), counts)


def iomt_class(name):
    if name.startswith("Benign"): return 0
    if name.startswith("ARP"): return 1
    if name.startswith("Recon"): return 2
    if name.startswith("TCP_IP-DDoS"): return 3
    if name.startswith("TCP_IP-DoS"): return 4
    if name.startswith("MQTT"): return 5
    raise ValueError(name)


def iomt_file(a):
    path, idx, frac = a
    name = os.path.basename(path)
    x = pd.read_csv(path)[FEATURES].to_numpy("float32")
    n, cls = len(x), iomt_class(name)
    flood = cls in (3, 4) and frac < 1
    keep = np.random.default_rng(2000 + idx).random(n) < frac if flood else np.ones(n, bool)
    m = int(keep.sum())
    return x[keep], np.full(m, cls, "int8"), np.full(m, 1 / frac if flood else 1.0, "float32"), \
        np.full(m, idx, "int16"), np.flatnonzero(keep).astype("int32"), {re.sub(r"\d*_(train|test).*", "", name): n}


def save(out, tag, parts):
    X = np.vstack([p[0] for p in parts])
    X[~np.isfinite(X)] = np.nan
    np.save(f"{out}/{tag}_X.npy", np.nan_to_num(X, nan=0.0))
    for j, k in ((1, "y"), (2, "w"), (3, "grp"), (4, "pos")):
        np.save(f"{out}/{tag}_{k}.npy", np.concatenate([p[j] for p in parts]))
    tot = {}
    for p in parts:
        for k, v in p[5].items():
            tot[k] = tot.get(k, 0) + v
    pd.Series(tot).sort_index().to_csv(f"{out}/{tag}_raw_counts.csv")
    y = np.concatenate([p[1] for p in parts])
    print(tag, X.shape, dict(zip(*np.unique(y, return_counts=True))), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--part", choices=["iot", "iomt"], required=True)
    ap.add_argument("--flood-frac", type=float, default=0.05)
    ap.add_argument("--mt-flood-frac", type=float, default=0.2)
    ap.add_argument("--jobs", type=int, default=5)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with ProcessPoolExecutor(a.jobs) as ex:
        if a.part == "iot":
            f = sorted(glob.glob(f"{a.data}/ciciomt2023/Merged*.csv"))
            save(a.out, "iot", list(ex.map(iot_file, [(p, i, a.flood_frac) for i, p in enumerate(f)])))
        else:
            for tag, d, fr in (("mt_train", "CICIOMT2024_WiFI_and_MQTTattacksCSVtrain", a.mt_flood_frac),
                           ("mt_test", "CICIOMT2024_WiFIandMQTTattacksCSVtest", 1.0)):
                f = sorted(p for p in glob.glob(f"{a.data}/{d}/*.csv") if "(1)" not in p)
                save(a.out, tag, list(ex.map(iomt_file, [(p, i, fr) for i, p in enumerate(f)])))

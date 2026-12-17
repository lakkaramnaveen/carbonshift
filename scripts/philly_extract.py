"""Derive a compact per-job table from the Microsoft Philly GPU-cluster trace.

Source: github.com/msr-fiddle/philly-traces (Jeon et al., USENIX ATC'19), CC-BY 4.0.
Download ``trace-data.tar.gz`` (git LFS), extract ``trace-data/cluster_job_log`` and
``trace-data/cluster_machine_list``, then run

    python scripts/philly_extract.py <cluster_job_log> <cluster_machine_list>

which writes ``data/philly/philly_jobs.csv.gz`` (one row per job with at least one
finished attempt) and ``data/philly/philly_cluster.csv`` (machine and GPU counts).
The raw files are not committed (1 GB compressed).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "philly"


def parse_jobs(path: str) -> pd.DataFrame:
    jobs = json.load(open(path))
    rows = []
    t0 = None
    for j in jobs:
        gpu_h = run_h = 0.0
        first = None
        for a in j["attempts"]:
            s, e = a.get("start_time"), a.get("end_time")
            if s in (None, "None") or e in (None, "None"):
                continue
            s, e = pd.Timestamp(s), pd.Timestamp(e)
            if e <= s:
                continue
            n = sum(len(d["gpus"]) for d in a["detail"])
            h = (e - s).total_seconds() / 3600
            gpu_h += h * n
            run_h += h
            first = s if first is None else min(first, s)
        if gpu_h <= 0:
            continue
        sub = pd.Timestamp(j["submitted_time"]) if j.get("submitted_time") not in (None, "None") else first
        rows.append({"submitted": sub, "first_start": first, "run_h": run_h, "gpu_h": gpu_h,
                     "status": j["status"]})
    d = pd.DataFrame(rows).sort_values("submitted").reset_index(drop=True)
    t0 = d.submitted.min().floor("D")
    d["submit_h"] = (d.submitted - t0).dt.total_seconds() / 3600
    d["wait_h"] = (d.first_start - d.submitted).dt.total_seconds().clip(lower=0) / 3600
    d["gpus"] = d.gpu_h / d.run_h
    cols = ["submit_h", "wait_h", "run_h", "gpu_h", "gpus", "status"]
    return d[cols].round({"submit_h": 4, "wait_h": 4, "run_h": 4, "gpu_h": 4, "gpus": 3}), t0


def main(job_log: str, machine_list: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    d, t0 = parse_jobs(job_log)
    d.to_csv(OUT / "philly_jobs.csv.gz", index=False)
    m = pd.read_csv(machine_list, skipinitialspace=True)
    pd.DataFrame([{"machines": len(m), "gpus": int(m.iloc[:, 1].sum()), "trace_start": str(t0.date())}]).to_csv(
        OUT / "philly_cluster.csv", index=False)
    print(len(d), "jobs;", int(m.iloc[:, 1].sum()), "GPUs")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

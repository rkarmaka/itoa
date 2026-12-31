#!/usr/bin/env python3
"""Single entry point for the MESA–Loyfer cellular-identity information analysis.

    python run_mesa_loyfer_identity.py --config config/analysis.yaml            # run missing stages
    python run_mesa_loyfer_identity.py --config config/analysis.yaml --only s09_figures --force
    python run_mesa_loyfer_identity.py --config config/analysis.yaml --list

Stages whose sentinel outputs exist are skipped (restartable; large downloads and caches are reused).
The lock stage (s03) is never forced. Each run appends to logs/run_history.jsonl with dependency versions,
input hashes of the locked files, stage timings and exit codes; stage output goes to logs/<stage>.log.
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.metadata as md
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent


def versions() -> dict:
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for p in ("numpy", "pandas", "scipy", "matplotlib", "pyarrow", "PyYAML", "statsmodels", "itoa"):
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = None
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/analysis.yaml")
    ap.add_argument("--only", nargs="*", help="run only these stages")
    ap.add_argument("--force", action="store_true", help="re-run selected stages even if sentinels exist (never s03_lock)")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load((ROOT / a.config).read_text())
    py = os.path.abspath(ROOT / cfg["python"])   # keep the venv symlink (resolve() would drop the venv)
    env = dict(os.environ)
    for k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env[k] = str(cfg.get("blas_threads", 6))
    (ROOT / "logs").mkdir(exist_ok=True)
    record = dict(started=dt.datetime.now(dt.timezone.utc).isoformat(), versions=versions(), stages=[])
    for st in cfg["stages"]:
        done = all((ROOT / s).exists() for s in st["sentinels"])
        if a.list:
            print(f"{st['name']:22s} {'done' if done else 'pending'}")
            continue
        if a.only and st["name"] not in a.only:
            continue
        force = a.force and st["name"] != "s03_lock"
        if done and not force:
            print(f"skip {st['name']} (outputs present)")
            record["stages"].append(dict(name=st["name"], status="skipped"))
            continue
        print(f"run  {st['name']}", flush=True)
        t0 = time.time()
        with open(ROOT / "logs" / f"{st['name']}.log", "w") as log:
            rc = subprocess.run([py, *cfg.get("python_flags", []), str(ROOT / st["script"])], cwd=ROOT, env=env,
                                stdout=log, stderr=subprocess.STDOUT).returncode
        record["stages"].append(dict(name=st["name"], status="ok" if rc == 0 else f"failed ({rc})", seconds=round(time.time() - t0, 1)))
        if rc != 0:
            print(f"stage {st['name']} failed; see logs/{st['name']}.log")
            break
    if a.list:
        return 0
    lock = ROOT / "reference/lock.json"
    if lock.exists():
        record["lock_files_sha256"] = json.loads(lock.read_text())["files_sha256"]
    record["finished"] = dt.datetime.now(dt.timezone.utc).isoformat()
    with open(ROOT / "logs/run_history.jsonl", "a") as f:
        f.write(json.dumps(record) + "\n")
    return 0 if all(s["status"] in ("ok", "skipped") for s in record["stages"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())

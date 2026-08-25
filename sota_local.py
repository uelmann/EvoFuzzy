"""Local runner for sota_pipeline.

WHY THIS EXISTS: the Modal workspace hit its billing-cycle spend limit, so no
container can be scheduled. Rungs E_koop and F_vqmoe and all four probes were
never trained there. This runner executes the IDENTICAL code — same
train_ladder, same seeds, same folds, same grid, same aggregation — against a
local copy of the panel.

WHAT IT DOES NOT DO: it does not make locally-trained arms comparable to the
arms already committed on the Modal volume. torch is 2.12.1 here vs 2.4.1
there, so weight init and kernel numerics differ; a paired delta across the two
environments would be meaningless. Every arm that takes part in a reported
delta is therefore RETRAINED here, and the Modal numbers are used only as an
independent replication check, never as the other side of a comparison.

Usage
  python sota_local.py build                     # build + cache the arrays once
  python sota_local.py train  <arm[,arm...]>     # train arms, ladder prefix
  python sota_local.py probe  <arm[,arm...]>     # train probe arms
  python sota_local.py agg                       # aggregate the ladder
  python sota_local.py aggprobe                  # aggregate the probes
  python sota_local.py smoke                     # cheap plumbing check
"""
from __future__ import annotations

import os
import pickle
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent
OUT = Path(os.environ.get("SOTA_LOCAL_OUT", REPO / "sota_local_out"))
CACHE = OUT / "arrays.pkl"
os.environ.setdefault("SOTA_PANEL", str(REPO / "data" / "panel.parquet"))
os.environ.setdefault("OMP_NUM_THREADS", "8")
sys.path.insert(0, str(REPO))

import sota_pipeline as S                                          # noqa: E402

OUT.mkdir(parents=True, exist_ok=True)
S.OUT_DIR = str(OUT)


class _NoVol:
    """Stands in for the Modal Volume handle. Nothing to commit on a laptop."""

    @staticmethod
    def commit():
        return None


S.quant_vol = _NoVol()

_REAL_BUILD = S.build_arrays


def build_cached(verbose=True):
    if CACHE.exists():
        with open(CACHE, "rb") as fh:
            A = pickle.load(fh)
        if verbose:
            print(f"[HB] arrays loaded from cache, D={A['D']} NMAX={A['NMAX']}", flush=True)
        return A
    t0 = time.time()
    A = _REAL_BUILD(verbose=verbose)
    with open(CACHE, "wb") as fh:
        pickle.dump(A, fh, protocol=4)
    print(f"[HB] arrays built and cached in {time.time()-t0:.0f}s", flush=True)
    return A


S.build_arrays = build_cached


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "agg"
    arms = sys.argv[2] if len(sys.argv) > 2 else ""
    t0 = time.time()
    if cmd == "build":
        A = build_cached()
        print(f"[HB] grid {A['D']} dates {A['dates'][0].date()} -> {A['dates'][-1].date()}")
    elif cmd == "smoke":
        S.run.local(smoke=True)
    elif cmd == "train":
        S.run.local(resume=True, only=arms)
    elif cmd == "probe":
        S.run.local(probe=True, resume=True, only=arms)
    elif cmd == "agg":
        S.run.local(resume=True)
    elif cmd == "aggprobe":
        S.run.local(probe=True, resume=True)
    else:
        raise SystemExit(f"unknown command {cmd!r}")
    print(f"[HB] {cmd} finished in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

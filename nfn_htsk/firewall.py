"""Firewall for Phase 7.e: the PI hand formula stays quarantined."""

from __future__ import annotations

from pathlib import Path

from nfn.firewall import assert_no_manuel2_import, scan_forbidden

HTSK_ROOT = Path(__file__).resolve().parent

SKIP_NAMES = {"firewall.py", "constants.py"}


def source_files() -> list[Path]:
    files = [p for p in sorted(HTSK_ROOT.glob("*.py")) if p.name not in SKIP_NAMES]
    pipe = HTSK_ROOT.parent / "btcb_phase7e_pipeline.py"
    if pipe.exists():
        files.append(pipe)
    return files


def assert_firewall_p7e() -> dict:
    hits_all = []
    files = source_files()
    for p in files:
        text = p.read_text()
        hits = scan_forbidden(text)
        if hits:
            hits_all.append({"file": p.name, "tokens": hits})
        assert_no_manuel2_import(p)
    if hits_all:
        raise RuntimeError(f"firewall: hand-formula tokens in Phase 7.e source: {hits_all}")
    rec = {"passed": True, "n_files": len(files), "files": [p.name for p in files]}
    print(f"[p7e-firewall] PASS files={rec['n_files']}", flush=True)
    return rec

#!/usr/bin/env python3
"""Self-patch diagnostic (reports/scale_constructions_rules.md, Amendment): separate batch-composition noise from
the patch itself. On run_construction_test's self-patch sample (256 prompts, rng(0)), compare
  (a) the stored natural M (consecutive batches of the natural pass)  vs  an unpatched forward of the sample batch;
  (b) the unpatched sample batch  vs  the self-patched sample batch (same batch, same padding).
If (a) carries the stored check's size and (b) is ~0, the failure is bf16 batch noise, not the patch.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main(a):
    import torch
    from run_construction_test import ConsRunner

    runner = ConsRunner(a)
    P = pd.read_csv(Path(a.data_dir) / "prompts.csv")
    prompts = P.prompt.tolist()
    nat = pd.read_parquet(Path(a.run_dir) / "natural.parquet").set_index("pid")
    npz = np.load(a.bases)
    basis = torch.tensor(npz[f"das_site{a.site}_s0_f0"].reshape(-1, 1), dtype=torch.float32, device=runner.device)
    pick = np.random.default_rng(0).choice(len(P), 256, replace=False)
    out = {}
    with torch.no_grad():
        enc, anc = runner.encode([prompts[j] for j in pick])
        o = runner.model(**enc, output_hidden_states=True, use_cache=False)
        m_un, _ = runner.readout(o.logits, anc)
        st = o.hidden_states[a.site][torch.arange(len(anc), device=runner.device), anc].float()
        m_sp, _ = runner.patched([prompts[j] for j in pick], st, a.site, basis)
    m_un, m_sp = m_un.cpu().numpy(), m_sp.cpu().numpy()
    stored = nat.M.to_numpy()[pick]
    out = {"model": a.model, "site": a.site,
           "a_stored_natural_vs_unpatched_sample_batch": {"max": float(np.abs(m_un - stored).max()),
                                                          "mean": float(np.abs(m_un - stored).mean())},
           "b_unpatched_vs_selfpatched_same_batch": {"max": float(np.abs(m_sp - m_un).max()),
                                                     "mean": float(np.abs(m_sp - m_un).mean())},
           "stored_check_equivalent_selfpatch_vs_stored": {"max": float(np.abs(m_sp - stored).max())}}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--bases", required=True)
    ap.add_argument("--site", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--batch", type=int, default=256)
    main(ap.parse_args())

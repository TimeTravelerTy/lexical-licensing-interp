#!/usr/bin/env python3
"""Match the DAS displacement norm row by row on the primary passive donor contrast.

Reuse the three sampled C1 random bases, the C1 primary rows and reference
outputs, and the same joint bootstrap over contexts, donor pairs and verb pairs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import analyze_passive_test as apt
from analyze_c1_controls import RULE_SITES, nat_gap
from analyze_v2_expanded import CFG
from run_passive_test import PassiveRunner, site_bases

MODELS = {
    "pythia": "EleutherAI/pythia-1.4b",
    "gemma": "google/gemma-3-1b-pt",
    "olmo": "allenai/OLMo-2-0425-1B",
}


def inputs(model):
    data = Path(CFG[model]["data"])
    items = pd.read_csv(data / "items.csv", low_memory=False)
    prompts = pd.read_csv(data / "prompts.csv")
    plan = pd.read_csv(data / "plan.csv.gz", usecols=[
        "row", "item_id", "side", "cond", "donor_pair", "base", "donor", "split", "fold",
    ], dtype={c: "category" for c in ("item_id", "side", "cond", "donor_pair")})
    frozen = pd.read_csv("data/das_v2/expanded_eval_pairs.csv")
    plain = frozen.loc[frozen.eval_v2 & frozen.bad_class.eq("plain"), "pair_id"]
    assert len(plain) == 89 and prompts.pid.tolist() == list(range(len(prompts)))
    primary_items = items[items.pair_id.isin(plain)]
    primary = plan.loc[plan.side.eq("bad") & plan.cond.isin(["T", "I"])
                       & plan.item_id.isin(primary_items.item_id)].copy()
    q = sorted(primary.donor_pair.dropna().astype(str).unique())
    assert primary.row.is_unique and primary.item_id.nunique() == len(primary_items)
    return items, prompts, primary, primary_items, q


def score(a, prompts, plan, site, root, out):
    import torch

    stored_meta = json.loads((root / "expanded_eval/passive_rule/run_meta.json").read_text())
    ref_dir = Path(stored_meta["args"]["site_dirs"][str(site)])  # Gemma 15 lives in final_strict
    random_dir = root / f"c1_controls/bases/random_{a.draw}_site{site}"
    runner = PassiveRunner(SimpleNamespace(model=MODELS[a.model], device="cuda", dtype="bfloat16"))
    args = SimpleNamespace(folds=str(ref_dir / "pairs_folds.csv"), site_dirs={str(site): str(ref_dir)})
    reference, ref_hash = site_bases(args, site)
    args.site_dirs[str(site)] = str(random_dir)
    random, random_hash = site_bases(args, site)
    assert random_hash == json.loads((random_dir / "control_meta.json").read_text())["sha256"]
    assert ref_hash == stored_meta["bases_sha256"][str(site)], "reference bases differ from the stored passive run"
    assert set(reference) == set(random) and len(reference) == 15
    reference = {k: v.to(runner.device) for k, v in reference.items()}
    random = {k: v.to(runner.device) for k, v in random.items()}
    for bases in (reference, random):
        for b in bases.values():
            assert b.shape[-1] == 1 and abs(float(b.norm()) - 1) < 1e-5

    strings = prompts.prompt.tolist()
    pids = np.union1d(plan.base.unique(), plan.donor.unique())
    donor_ids = np.searchsorted(pids, plan.donor.to_numpy())
    anchor_states = torch.empty((len(pids), runner.model.config.hidden_size), device=runner.device)
    norm_checks = []
    values = np.full((len(plan), 2), np.nan, dtype=np.float32)
    with torch.inference_mode():
        for first in range(0, len(pids), a.batch):
            batch_ids = pids[first:first + a.batch]
            encoded, anchors = runner.encode([strings[j] for j in batch_ids])
            model_out = runner.model(**encoded, output_hidden_states=True, use_cache=False)
            anchor_states[first:first + len(batch_ids)] = model_out.hidden_states[site][
                torch.arange(len(batch_ids), device=runner.device), anchors
            ]
        for key, positions in plan.groupby(["split", "fold"]).indices.items():
            for first in range(0, len(positions), a.batch):
                idx = positions[first:first + a.batch]
                _, readouts = runner.patched(
                    [strings[j] for j in plan.base.to_numpy()[idx]],
                    anchor_states[donor_ids[idx]], site, random[key], full=True,
                    match_norm=reference[key], norm_checks=norm_checks,
                )
                values[idx] = torch.stack([readouts["by"], readouts["O"]], dim=1).cpu().numpy()
            print(f"{a.model} draw {a.draw} finished split/fold {key}, {len(positions)} rows", flush=True)

    assert np.isfinite(values).all() and norm_checks
    totals = np.array(norm_checks)
    errors = float(totals[:, 0].max())
    mean_ref, mean_random = (totals[:, col].sum() / len(plan) for col in (1, 2))
    assert errors < 0.002 and 0.95 < mean_random / mean_ref < 1.05, (errors, mean_ref, mean_random)
    scores = pd.DataFrame(values, columns=["by", "O"]).assign(row=plan.row.to_numpy())
    scores.to_parquet(out / f"draw_{a.draw}.parquet", index=False)
    (out / f"draw_{a.draw}_checks.json").write_text(json.dumps({
        "rows": len(plan), "site": site, "reference_sha256": ref_hash, "random_sha256": random_hash,
        "max_precast_norm_error": errors, "mean_realized_das_norm": mean_ref,
        "mean_realized_random_norm": mean_random,
    }, indent=2) + "\n")


def analyze(a, items, prompts, plan, primary_items, donors, site, root, out):
    by_and_object = ["by", "O"]
    pair_info = primary_items.drop_duplicates("pair_id")
    pair_index = {p: i for i, p in enumerate(pair_info.pair_id)}
    context_index = {c: i for i, c in enumerate(sorted(items.context_id.unique()))}
    donor_index = {q: i for i, q in enumerate(donors)}
    boot = apt.Boot(len(context_index), 2000, 17)
    donor_weights = boot.donor_weights("das", len(donors))
    pair_weights = boot.pair_weights(pair_info.band.to_numpy())
    pix = np.arange(len(pair_info))
    labels = plan[["row", "item_id", "cond", "donor_pair"]].merge(
        primary_items[["item_id", "pair_id", "context_id"]], on="item_id", validate="many_to_one"
    ).rename(columns={"donor_pair": "dq"})
    stored = root / "expanded_eval/passive_rule"

    def contrast(patch_path):
        patches = pd.read_parquet(patch_path, columns=["row", *by_and_object])
        joined = labels.merge(patches, on="row", how="left", validate="one_to_one")
        assert np.isfinite(joined[by_and_object].to_numpy()).all()
        arms = [apt.cells(joined[joined.cond.eq(c)], pair_index, context_index, donor_index,
                          len(donors), by_and_object) for c in ("T", "I")]
        (t, t_present), (i, i_present) = arms
        assert np.array_equal(t_present, i_present) and t_present.any()
        return apt.summarize(apt.pair_values(t - i, t_present, boot.wc, donor_weights), pair_weights, pix)

    natural = pd.read_parquet(stored / "natural.parquet")
    gap = apt.summarize(nat_gap(primary_items, natural, prompts, boot, pair_index, context_index),
                        pair_weights, pix)
    reference = contrast(stored / f"patches_site{site}.parquet")
    baseline = pd.read_csv(root / "c1_controls/c1_controls.csv").query(
        "site == @site and population == 'eval plain' and instrument == 'v2'"
    ).set_index("readout")
    # C1 covers the two rule sites only; deeper sites use the stored patches without this cross-check.
    if len(baseline):
        for j, metric in enumerate(by_and_object):
            assert abs(reference[0, j] - baseline.loc[metric, "D_est"]) < 1e-5
    else:
        print(f"site {site}: no C1 row, reference D not cross-checked", flush=True)
    random = {str(k): contrast(out / f"draw_{k}.parquet") for k in range(3)}
    random["mean_of_three"] = np.mean(list(random.values()), axis=0)
    report = {"model": a.model, "site": site, "pairs": len(pix), "rows_per_draw": len(plan)}
    for j, metric in enumerate(by_and_object):
        g, d = gap[:, j], reference[:, j]
        report[metric] = {"natural_gap": apt.ci(g), "das_nats": apt.ci(d)}
        report[metric]["draws"] = {
            k: {"nats": apt.ci(v[:, j]), "share_of_das": apt.ci(v[:, j] / d),
                "das_minus_random_nats": apt.ci(d - v[:, j])} for k, v in random.items()
        }
    (out / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


def main(a):
    items, prompts, plan, primary_items, donors = inputs(a.model)
    root = Path(f"results/{a.model}/das_v2")
    site = RULE_SITES[a.model][0] if a.site is None else a.site
    out = root / "matched_random_passive"
    if site != RULE_SITES[a.model][0]:
        out = out / f"site{site}"
    if a.smoke:
        assert a.draw is not None
        out = out / "smoke"
        plan = plan.groupby(["split", "fold", "cond"], observed=True).head(16)
    out.mkdir(parents=True, exist_ok=True)
    if a.draw is None:
        analyze(a, items, prompts, plan, primary_items, donors, site, root, out)
    else:
        score(a, prompts, plan, site, root, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--draw", type=int, choices=range(3), help="Run one draw; omit to analyze all three.")
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--site", type=int, help="Site to run (default: first rule site). Needs random bases "
                        "under c1_controls/bases/random_{draw}_site{site} (scripts/make_control_bases.py).")
    main(parser.parse_args())

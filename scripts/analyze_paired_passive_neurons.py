#!/usr/bin/env python3
"""Compare the two Pythia passive-participle neurons on the saved half-B rows."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from analyze_mech_b import Pairs, load

FIRST, SECOND = "MLP14.n2114", "MLP14.n5407"


def analyze(natural_dir, n_boot, seed):
    keys, scores, meta = load(natural_dir, "natural")
    acts = pd.read_parquet(natural_dir / "natural_core_acts.parquet").set_index("rid", verify_integrity=True)
    assert set(acts.index) == set(keys.rid) and len(keys) == meta["rows"] == 1472
    acts = acts.loc[keys.rid]
    pairs = Pairs(keys, n_boot, seed)
    assert pairs.n == meta["pairs"] == 46
    gap = pairs(scores.good - scores.bad)
    output = {
        "pair_count": pairs.n, "prompt_pairs": len(keys), "n_boot": n_boot, "seed": seed,
        "contrast": f"{FIRST} minus {SECOND}", "natural_gap": pairs.nats(gap),
    }
    for metric, get_values in (
        ("passive_activation", lambda n: acts[f"good_{n}"] - acts[f"bad_{n}"]),
        ("natural_t_to_i_mediation", lambda n: scores.good - scores[f"g<-b:core_{n}"]),
        ("natural_i_to_t_restoration", lambda n: scores[f"b<-g:core_{n}"] - scores.bad),
    ):
        first, second = [pairs(get_values(n)) for n in (FIRST, SECOND)]
        values = {FIRST: first, SECOND: second, "paired_difference": first - second}
        output[metric] = {name: pairs.nats(value) for name, value in values.items()}
        if metric != "passive_activation":
            output[metric]["share_of_gap"] = {
                name: pairs.share(value, gap) for name, value in values.items()
            }
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--natural-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    args.out.write_text(json.dumps(analyze(args.natural_dir, args.n_boot, args.seed), indent=2) + "\n")

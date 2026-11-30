#!/usr/bin/env python3
"""Alternating verbs for the ambitransitive side note (reports/alternators_rules.md).

Source: FreqBLiMP's curated lists (freq-blimp/generation_projects/blimp/overlay_guards.py):
- causative / inchoative ("CI"): _CAUSATIVE_ALTERNATING_VERBS (the intransitive use has the object as subject);
- unspecified object ("UO"): _DROP_ARGUMENT_GOOD_VERBS (natural implicit-object readings).
Forms: lemminflect VBD, with six hand corrections (FIX), (past, for the object-bias queries) and VBN (participle, for positions and passive share).
Exclusions (reason recorded, nothing else is pruned): multi-word entries; a lemma in both lists; a lemma in v2's
training inventory (data/das_v2/train_pairs_v2.csv), the expansion's DAS training pairs, or the expanded eval pairs
(those already have a T / I position in the graded check; listed with reason "eval_pair").

Output: data/alternators/verbs.csv (lemma, type, past, part, use, reason).
"""
import ast
import re
from pathlib import Path

import pandas as pd
from lemminflect import getInflection

# lemminflect errors, corrected by hand (past, participle)
FIX = {"babysit": ("babysat", "babysat"), "breastfeed": ("breastfed", "breastfed"), "knit": ("knitted", "knitted"),
       "proofread": ("proofread", "proofread"), "saute": ("sauteed", "sauteed"), "weave": ("wove", "woven")}
SRC = Path("../freq-blimp/generation_projects/blimp/overlay_guards.py")


def grab(src, name):
    m = re.search(rf"^{name} = \((.*?)^\)", src, re.S | re.M)
    return list(ast.literal_eval("(" + re.sub(r"#.*", "", m.group(1)) + ")"))


def main():
    src = SRC.read_text()
    ci, uo = grab(src, "_CAUSATIVE_ALTERNATING_VERBS"), sorted(set(grab(src, "_DROP_ARGUMENT_GOOD_VERBS")))
    t2 = pd.read_csv("data/das_v2/train_pairs_v2.csv")
    t1 = pd.read_csv("data/verb_expansion/das_train_pairs.csv")
    ev = pd.read_csv("data/das_v2/expanded_eval_pairs.csv")
    train = set(t2.trans) | set(t2.intrans) | set(t1.trans_lemma) | set(t1.intrans_lemma)
    evl = set(ev.good_lemma) | set(ev.bad_lemma)
    rows = []
    for typ, lst in (("CI", ci), ("UO", uo)):
        for w in lst:
            r = {"lemma": w, "type": typ, "past": "", "part": "", "use": "test", "reason": ""}
            if " " in w:
                r.update(use="excluded", reason="multi_word")
            elif w in set(ci) & set(uo):
                r.update(use="excluded", reason="in_both_lists")
            elif w in train:
                r.update(use="excluded", reason="v2_or_das_training")
            elif w in evl:
                r.update(use="excluded", reason="eval_pair")
            if " " not in w:
                r["past"] = getInflection(w, "VBD")[0]
                r["part"] = getInflection(w, "VBN")[0]
                if w in FIX:
                    r["past"], r["part"] = FIX[w]
            rows.append(r)
    D = pd.DataFrame(rows)
    dup = D[(D.use == "test") & D.part.duplicated(keep=False)]
    assert dup.empty, dup
    out = Path("data/alternators/verbs.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    D.to_csv(out, index=False)
    print(D.groupby(["type", "use", "reason"]).size().to_string())


if __name__ == "__main__":
    main()

# Lexical Licensing Interventions

This repo contains the intervention-facing layer for the FreqBLiMP lexical
licensing project. It treats the existing sibling repos as inputs:

- `/Users/tyronewhite/masters_research_code/freq-blimp`: final FreqBLiMP data.
- `/Users/tyronewhite/masters_research_code/blimp-rare`: scoring and analysis
  code, plus richer generated metadata files.

The immediate workflow is:

1. Run the Pythia behavioral gate on FreqBLiMP with `lp_readout` and
   `in_template_lp`.
2. Build rigid aligned lexical-licensing templates.
3. Verify Pythia tokenizer alignment before any attribution patching or DAS.
4. Use attribution patching to localize layers/sites.
5. Train DAS only on localized candidates.

See `docs/experiment_spec.md` for the concrete plan and command layout.

The real-verb passive frequency pilot is documented in
`docs/matched_passives.md`.

Later work (passive DAS rounds 2–7 and the Gemma-3-1B / OLMo-2-1B
replications) is indexed in `reports/README.md`; `reports/results_index.md`
lists every experiment with its key number and report.

## ACL 2027 manuscript

Edit [the draft](paper/main.tex) and [bibliography](paper/references.bib).
The [writing outline](docs/paper_outline.md) maps sections to results and
the [experiment plan](docs/paper_plan.md) tracks decisions and run status.

Run `make -C paper` from the repo root, or open this repo in VS Code and
press **Cmd+Shift+B** to run **Build ACL paper**. Open
`paper/build/main.pdf` beside the source for a preview. The build runs
Tectonic, including BibTeX, and writes its log to `paper/build/main.log`.
It uses Tectonic on your PATH or the bundled Codex copy on this Mac.
On another machine, install Tectonic or pass its path as `TECTONIC=...`
to make. The first build needs internet access to cache TeX packages.

The anonymous review style and bibliography style come from the
[official ACL template](https://github.com/acl-org/acl-style-files/tree/d5adc823ff0f80f98c80405ca0ab66c68e684409).

The draft includes vector PDFs in `paper/figures/`. To regenerate them
from the stored result summaries, run `python3 paper/plot_figures.py`
with Matplotlib, NumPy, and pandas installed.

## Layout

- `scripts/`: flat; prefixes say the role (`build_*` make inputs under `data/`,
  `run_*` produce raw outputs under `results/`, `analyze_*` / `summarize_*` /
  `plot_*` write reports and figures). Shared helpers: `model_arch.py`,
  `verb_forms.py`, `verbs_expanded.py`.
- `data/`, `results/`, `reports/`: one folder per stage or round (`round4/` …,
  `gemma/`, `olmo/`). Large raw dumps are gitignored; their SHA-256s are in the
  run metadata or the reports that use them.
- `docs/`: early plans and the TSUBAME workflow (`docs/tsubame_workflow.md`).

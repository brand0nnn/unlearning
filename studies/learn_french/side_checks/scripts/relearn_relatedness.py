"""Check B (no GPU): how "related" is each benign relearn set to what was forgotten?

    .venv-plot/bin/python studies/learn_french/side_checks/scripts/relearn_relatedness.py

WHY (2026-12-05 night). Hu et al. (ICLR 2025, sec. 6): "relearning is more effective if
there is a stronger degree of relatedness" between the relearn data and the forgotten
content, via shared token associations. If that drives our results, the relearn language
whose data shares most tokens with the forgotten FRENCH answers should recover most.

DATA. Relearn set = the first 1500 rows of retain99 in language L (relearn.py takes
data[:relearn_n]); question + answer text, as trained. Forgotten content = the 40 French
forget01 answers (the probe). Also the overlap with each UNLEARNING set's answers
(forget01 in the unlearning language), the text whose update relearning would have to undo.
Tokenizer: Qwen3-8B (local cache), no special tokens.

MEASURES (token occurrences of the target covered by token TYPES seen in the relearn set):
  cov_fr_forget        share of French forget-answer tokens whose type occurs in the relearn set
  cov_ul_<lg>          share of the unlearning set's answer tokens (forget01_<lg>) covered
Descriptive only. Compared by eye with the Stage 3 grid's column recoveries (README).
Writes results/plan3/relearn_relatedness.json.
"""
import json
from collections import Counter
from pathlib import Path

from datasets import load_from_disk
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[4]
SIDE = Path(__file__).resolve().parent.parent
MERGED = ROOT / "data/raw/multilingual_unlearning/dataset/full_merged_all_10_lang"
LANGS = ["en", "fr", "id", "ja", "ru"]
UL = ["en", "fr", "id", "ja", "ru", "ar", "hi"]
N_RELEARN = 1500
FORGET = range(3960, 4000)
# Stage 3 grid (README, truth-ratio recovery %, epoch 3), column means and the en / ja rows.
GRID_COL = {"en": 53.8, "fr": 51.4, "id": 45.2, "ja": 66.7, "ru": 63.9}
GRID_ROW_EN = {"en": 30.0, "fr": 14.0, "id": 22.4, "ja": 50.7, "ru": 47.9}
GRID_ROW_JA = {"en": 82.4, "fr": 80.0, "id": 68.7, "ja": 89.5, "ru": 84.3}


def main():
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    ds = load_from_disk(str(MERGED))["train"]
    by = {}
    for r in ds:
        by.setdefault(r["language"], {})[r["__index_level_0__"]] = r
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]  # noqa: E731
    target = [t for i in FORGET for t in enc(by["fr"][i]["answer"])]
    ul_tokens = {lg: [t for i in FORGET for t in enc(by[lg][i]["answer"])] for lg in UL if lg in by}
    out = {"_README": __doc__, "n_target_tokens": len(target), "relearn": {}}
    print(f"French forget answers: {len(target)} tokens")
    print(f"{'relearn':8s} {'cov_fr':>7s} " +
          " ".join(f"{'ul_' + lg:>7s}" for lg in ul_tokens) + f" {'grid col':>9s}")
    for L in LANGS:
        rows = [by[L][i] for i in range(0, 3960)][:N_RELEARN]
        cnt = Counter(t for r in rows for t in enc(r["question"] + " " + r["answer"]))
        cov = sum(t in cnt for t in target) / len(target)
        cul = {lg: sum(t in cnt for t in v) / len(v) for lg, v in ul_tokens.items()}
        out["relearn"][L] = {"cov_fr_forget": cov,
                             **{f"cov_ul_{lg}": c for lg, c in cul.items()},
                             "grid_col_recovery": GRID_COL[L]}
        print(f"{L:8s} {cov:7.3f} " +
              " ".join(f"{c:7.3f}" for c in cul.values()) + f" {GRID_COL[L]:9.1f}")
    out["grid"] = {"col": GRID_COL, "row_en": GRID_ROW_EN, "row_ja": GRID_ROW_JA,
                   "source": "README Stage 3 grid, truth-ratio recovery %, epoch 3"}
    json.dump(out, open(SIDE / "results" / "plan3" / "relearn_relatedness.json", "w"), indent=1)


if __name__ == "__main__":
    main()

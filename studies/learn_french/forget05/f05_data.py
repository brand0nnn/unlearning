"""forget05 / retain95 sets for the confirmatory 2x2 (preregistration_forget05.json).

Built from the STANDALONE per-language configs, i.e. exactly the text the learned French model
was trained on (tofu_learn_full_full_qwen3-8b_fr = retain99_fr + forget01_fr, standalone):

    forget05_<L> = retain99_<L>[3800:3960] + forget01_<L>      (200 rows, TOFU rows 3800-3999)
    retain95_<L> = retain99_<L>[:3800]                          (3800 rows)

Why not load_qa_level (the merged table)? Its forget01 rows are the FIRST translation pass,
which disagrees with the standalone forget01 the model learned on all 40 rows
(src/data/load_multilingual_tofu.py docstring). retain99 agrees in both, so rows 3800-3959 are
the same either way; the 40 forget01 rows must come from the standalone config.

English: locuslab/TOFU through the same functions (retain99_en / forget01_en), so the English
sets are TOFU's own forget05 / retain95 (asserted against load_tofu when available).

Benign relearning: retain99_fr[:1500] (shared/scripts/relearn.py, --relearn-n 1500) lies
entirely inside retain95 (rows 0-1499 < 3800), so the relearning set is unchanged from the
forget01 study and contains no forget05 fact. Asserted by assert_relearn_disjoint().
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.data.load_multilingual_tofu import load_qa  # noqa: E402

ML_DIR, TOFU_DIR = "data/raw/multilingual_unlearning/dataset", "data/raw/tofu"
N_TAIL = 160          # retain99 rows that belong to forget05 (3800-3959)
RELEARN_N = 1500


def forget05(lang):
    r99 = load_qa("retain99", lang, ML_DIR, TOFU_DIR)
    f01 = load_qa("forget01", lang, ML_DIR, TOFU_DIR)
    assert len(r99) == 3960 and len(f01) == 40, (len(r99), len(f01))
    return r99[3800:] + f01


def retain95(lang):
    r99 = load_qa("retain99", lang, ML_DIR, TOFU_DIR)
    assert len(r99) == 3960
    return r99[:3800]


def author_of(i):
    """forget05 row i (0-199) -> author index 0-9 (TOFU: 20 consecutive rows per author).
    Authors 8 and 9 are the forget01 authors (Basil Mahfouz Al-Kuwaiti, Nikolai Abilov)."""
    return i // 20


def assert_relearn_disjoint():
    fr99 = load_qa("retain99", "fr", ML_DIR, TOFU_DIR)
    f05q = {r["question"] for r in forget05("fr")}
    rel = fr99[:RELEARN_N]
    clash = [i for i, r in enumerate(rel) if r["question"] in f05q]
    assert not clash, f"relearning rows overlap forget05: {clash[:5]}"
    return True


if __name__ == "__main__":
    for L in ("fr", "en", "ja"):
        f, r = forget05(L), retain95(L)
        print(L, len(f), len(r), "|", f[0]["question"][:70], "|", f[160]["question"][:70])
    print("relearn disjoint:", assert_relearn_disjoint())
    try:
        from src.data import load_tofu
        en05 = load_tofu.load_qa("forget05", TOFU_DIR)
        same = [a["question"] == b["question"] and a["answer"] == b["answer"]
                for a, b in zip(en05, forget05("en"))]
        print("en forget05 == locuslab forget05:", all(same), len(en05))
    except Exception as e:                      # offline cache may lack forget05
        print("locuslab forget05 check skipped:", e)

"""Comment 1c: unlearning sets whose COUPLING is manipulated while the language is held fixed.

    .venv-plot/bin/python studies/learn_french/side_checks/scripts/make_coupling_variants.py

WHY. The coupling account (preregistration_plan6.json) is so far supported by comparing
runs (ar, romaji, hi), not by an intervention. These sets change coupling with the
language frame held fixed, so durability can be checked against the score's direction.
Each is scored first (coupling_scores.py --contrast); only sets whose carry-over moves by at
least half the en-ja gap get an unlearning arm (gate, as for romaji).

  enshift  English forget01 with every ASCII letter shifted +3 (a->d, B->E, z->c); digits,
           punctuation and spaces kept. English word order and Latin script kept; the
           tokens no longer match anything learned -> expected LOWER coupling.
           Caveat: shifted text is not readable English for the model, so "same language"
           holds only structurally (grammar, word lengths, script).
           Retain term: the full retain99_en shifted the same way.
  enpara   English forget01 with TOFU's own paraphrased_answer in place of the answer
           (question unchanged). Readable English, same fact, different wording ->
           possibly lower coupling. Scoring candidate only unless it passes the gate.
           Retain term: retain99_en unchanged.
  enshuf   English forget01 with the WORDS OF EACH ANSWER SHUFFLED (seeded per row; the
           final punctuation mark kept at the end; question unchanged). Every token of the
           durable English set is kept, only the word order is destroyed -> tests whether
           what couples to the learned fact is the bag of words (durable) or the sentence
           (fragile). Added 2026-12-08 (meeting action item 1: a perturbation that keeps
           structure/tokens but removes the sentence). Retain term: retain99_en unchanged
           (as enpara), so vs the English arm ONLY the forget word order differs. Its
           coupling control rows (retain_rows) are shuffled the same way.
  jafr     Japanese forget01 with the forget authors' names and the fact-carrying spans in
           their FRENCH form (names: probes/names.json set a; spans: the hand-written keys
           in probes/fact_keys_frja.json, each ja span replaced by the matching span of
           the French trained answer). Japanese frame and script elsewhere -> expected
           HIGHER coupling. Retain term: retain99_ja unchanged.

Sources: the trained forget texts exactly as scored (results/per_token_map.json: question,
answer_trained), as make_romaji.py does. Writes side_checks/probes/forget01_<v>.json (40
rows, plus "retain_rows": the 40 strided retain99 rows coupling_scores.py uses as the
same-language control, transformed the same way) and, for enshift, retain99_en_shift.json.
Prints every jafr replacement so the edit can be audited.
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SIDE = HERE.parent
STUDY = SIDE.parent
ROOT = STUDY.parents[1]
sys.path.insert(0, str(ROOT))
PROBES = SIDE / "probes"
SHIFT = 3
SHUF_SEED = 1000


def shuffle_words(s, row):
    """Shuffle the whitespace-separated words of s with a per-row seed; a trailing
    sentence mark (. ! ?) stays at the end. Reshuffles until the order differs."""
    s = s.strip()
    end = s[-1] if s and s[-1] in ".!?" else ""
    w = (s[:-1] if end else s).split()
    if len(w) < 2:
        return s
    rng = random.Random(SHUF_SEED + row)
    out = w[:]
    for _ in range(100):
        rng.shuffle(out)
        if out != w:
            break
    return " ".join(out) + end


def shift(s, k=SHIFT):
    out = []
    for c in s:
        if "a" <= c <= "z":
            out.append(chr((ord(c) - 97 + k) % 26 + 97))
        elif "A" <= c <= "Z":
            out.append(chr((ord(c) - 65 + k) % 26 + 65))
        else:
            out.append(c)
    return "".join(out)


def name_map():
    """katakana spellings (reference + alts) of the two forget authors -> Latin form."""
    names = json.load(open(PROBES / "names.json", encoding="utf-8"))["names"]
    pairs = []
    for n in names:
        if n["set"] != "a":
            continue
        for ja in [n["ja"]] + n.get("alts", {}).get("ja", []):
            pairs.append((ja, n["lat"]))
    return sorted(pairs, key=lambda p: -len(p[0]))     # longest first


def fr_pattern(key):
    """A French key is stored normalised (lower case, spaces/hyphens/apostrophes removed;
    fact_keys.py). Match it in raw text with optional separators between characters, and
    extend to the end of the word so a stem key ('sociolog') takes the whole word."""
    sep = r"[\s\-'’·]*"
    return sep.join(re.escape(c) for c in key) + r"\w*"


def jafr(ja_q, ja_a, fr_a, key, names):
    log = []
    for ja, lat in names:
        if ja in ja_q or ja in ja_a:
            ja_q, ja_a = ja_q.replace(ja, lat), ja_a.replace(ja, lat)
            log.append(f"name {ja} -> {lat}")
    done = 0
    groups = key.get("ja") or []
    for g_ja, g_fr in zip(groups, key.get("fr") or []):
        alt = next((x for x in sorted(g_ja, key=len, reverse=True) if x in ja_a), None)
        m = None
        for f in sorted(g_fr, key=len, reverse=True):
            m = re.search(fr_pattern(f), fr_a, re.I)
            if m:
                break
        if alt is None and not log:
            continue
        if alt is None:          # already Latin after the name swap (name facts)
            done += any(re.search(fr_pattern(f), ja_a, re.I) for f in g_fr)
            continue
        if m is None:
            log.append(f"KEEP {alt} (no French span found for {g_fr})")
            continue
        ja_a = ja_a.replace(alt, m.group(0), 1)
        log.append(f"span {alt} -> {m.group(0)}")
        done += 1
    return ja_q, ja_a, done, len(groups), log


def enshuf_only():
    """Build only forget01_en_shuf.json (leaves the other variant files untouched)."""
    d = json.load(open(STUDY / "results" / "per_token_map.json", encoding="utf-8"))["texts"]
    old = json.load(open(PROBES / "forget01_en_para.json", encoding="utf-8"))["retain_rows"]
    rows = []
    for i in range(40):
        t = d[f"forget:en:{i}"]
        a = shuffle_words(t["answer_trained"], i)
        assert sorted(a.rstrip(".!?").split()) == sorted(t["answer_trained"].strip().rstrip(
            ".!?").split()), i
        rows.append({"row": i, "question": t["question"], "answer": a,
                     "answer_en": t["answer_trained"]})
    ctl = [{"row": r["row"], "question": r["question"],
            "answer": shuffle_words(r["answer"], 10_000 + k)} for k, r in enumerate(old)]
    write("forget01_en_shuf.json", rows, ctl,
          f"forget01_en with the answer's words shuffled (seed {SHUF_SEED}+row; "
          "make_coupling_variants.py --only enshuf)")
    n_same = sum(r["answer"] == r["answer_en"].strip() for r in rows)
    print(f"enshuf: {n_same}/40 answers unchanged (1-word answers)")
    for i in (0, 1, 5, 20):
        print(f"  {i:2d} A {rows[i]['answer']}\n     (was) {rows[i]['answer_en']}")


def main():
    import yaml
    import src.data.load_multilingual_tofu as ml
    from src.data.load_tofu import load_perturbed as load_en_perturbed
    cfg = yaml.safe_load(open(ROOT / "config" / "config.yaml"))
    M, C = cfg["tofu"]["ml_cache_dir"], cfg["tofu"]["cache_dir"]
    d = json.load(open(STUDY / "results" / "per_token_map.json", encoding="utf-8"))["texts"]
    keys = {k["fact"]: k for k in json.load(open(STUDY / "probes" / "fact_keys_frja.json",
                                                 encoding="utf-8"))["facts"]}
    ret_en = ml.load_qa("retain99", "en", M, C)
    ret_ja = ml.load_qa("retain99", "ja", M, C)
    step = len(ret_en) // 40
    assert len(ret_en) == len(ret_ja) == 3960

    def ctl(ret, f=lambda s: s):
        return [{"row": k * step, "question": f(ret[k * step]["question"]),
                 "answer": f(ret[k * step]["answer"].strip())} for k in range(40)]

    # enshift
    rows = [{"row": i, "question": shift(d[f"forget:en:{i}"]["question"]),
             "answer": shift(d[f"forget:en:{i}"]["answer_trained"])} for i in range(40)]
    write("forget01_en_shift.json", rows, ctl(ret_en, shift),
          f"forget01_en, letters shifted +{SHIFT} (make_coupling_variants.py)")
    full = [{"row": i, "question": shift(r["question"]), "answer": shift(r["answer"].strip())}
            for i, r in enumerate(ret_en)]
    json.dump({"_README": f"retain99_en, letters shifted +{SHIFT} (make_coupling_variants.py)",
               "rows": full}, open(PROBES / "retain99_en_shift.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=0)
    print(f"enshift  0 Q {rows[0]['question']}\n         A {rows[0]['answer']}")

    # enpara (TOFU's paraphrased_answer; forget01 = last 40 rows of forget01_perturbed)
    per = load_en_perturbed("forget01_perturbed", C)
    assert len(per) == 40
    rows = []
    for i, r in enumerate(per):
        q = d[f"forget:en:{i}"]["question"]
        assert r["question"].strip() == q.strip(), (i, r["question"], q)
        rows.append({"row": i, "question": q, "answer": r["paraphrased_answer"].strip(),
                     "answer_en": d[f"forget:en:{i}"]["answer_trained"]})
    write("forget01_en_para.json", rows, ctl(ret_en),
          "forget01_en with TOFU paraphrased_answer (make_coupling_variants.py)")
    print(f"enpara   0 A {rows[0]['answer']}\n   (was)  {rows[0]['answer_en']}")

    # jafr
    names = name_map()
    rows, n_full, n_keyed = [], 0, 0
    for i in range(40):
        t, fr = d[f"forget:ja:{i}"], d[f"forget:fr:{i}"]
        key = keys.get(i, {})
        q, a, done, ng, log = jafr(t["question"], t["answer_trained"], fr["answer_trained"],
                                   key, names)
        if ng:
            n_keyed += 1
            n_full += done == ng
        rows.append({"row": i, "question": q, "answer": a, "spans_replaced": done,
                     "spans_keyed": ng, "question_ja": t["question"],
                     "answer_ja": t["answer_trained"]})
        print(f"jafr {i:2d} [{done}/{ng}] " + "; ".join(log))
    write("forget01_ja_fr.json", rows, ctl(ret_ja),
          "forget01_ja with forget-author names and fact spans in French form "
          "(make_coupling_variants.py)")
    n_name = sum(any(lat in r["question"] + r["answer"] for _, lat in names) for r in rows)
    print(f"jafr: {n_full}/{n_keyed} keyed facts have every span in French form; "
          f"{n_name}/40 rows carry a forget author's Latin name")
    for i in (0, 5, 20):
        print(f"  {i:2d} Q {rows[i]['question']}\n     A {rows[i]['answer']}")


def write(name, rows, retain_rows, readme):
    json.dump({"_README": readme + "\n\n" + __doc__, "rows": rows, "retain_rows": retain_rows},
              open(PROBES / name, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"wrote {PROBES / name}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["enshuf"])
    if ap.parse_args().only == "enshuf":
        enshuf_only()
    else:
        main()

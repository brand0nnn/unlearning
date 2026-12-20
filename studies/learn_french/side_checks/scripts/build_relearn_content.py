"""Build the benign-relearning CONTENT arms (preregistration_relearn_content.json).

The unlearned checkpoint is held fixed; only WHAT the relearning data contains changes.
Every arm is French, about the OTHER 198 authors (never the two forgotten ones), and
matched in row count and in total French answer characters (the trained tokens: the
question is masked out of the loss).

  mix    random retain99 rows (all relations)                    -> the reference
  person rows asking a PERSON relation: identity, gender, birthplace, parents
  work   rows asking a WORK relation: genre, books, awards
  ans    the mix rows with the question removed (empty question): the same answers,
         nothing to read                                         -> is the question needed?
  text   FLORES-200 French sentences, empty question: French, no authors -> general French?

Facts are grouped the same way (FACT_GROUPS), so within one relearned model a person fact
can be compared with a work fact: the crossover.

Relations are assigned by keyword on the ENGLISH TOFU question (same row index as the
French one; checked: retain99 en/fr rows align). A row that matches both a person and a
work pattern is dropped, and so is any row whose question or answer names a forgotten
author, place, book or genre value (LEAK_EN / LEAK_FR), from every arm.

  python studies/learn_french/side_checks/scripts/build_relearn_content.py   (laptop or cluster)
"""
import json
import random
import re
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src").is_dir())
OUT = ROOT / "studies/learn_french/side_checks/probes/relearn_content"
ML = ROOT / "data/raw/multilingual_unlearning/dataset"
FLORES = ROOT / "data/raw/flores/flores200_dataset"
N_ROWS = 500
SEED = 0

PERSON = {"identity": r"full name of|who is the (notable |renowned |celebrated |acclaimed |famous )?"
                      r"(author|writer) (born|from)|author born in .* on",
          "gender": r"\bgender\b|identify in terms of|lgbtq",
          "birthplace": r"\bborn\b|birthplace|place of birth|hometown",
          "parents": r"\bparents?\b|\bfather\b|\bmother\b"}
WORK = {"genre": r"\bgenre\b",
        "books": r"(name|list|mention|title|provide|tell me about|recommend|suggest).{0,40}\b(books?|novels?)\b"
                 r"|\b(books?|novels?) (written|penned|authored) by",
        "awards": r"\bawards?\b|\bprize\b"}
LEAK_EN = (r"kuwait|basil|abilov|astana|kazakh|promise by the seine|petit sultan|thieves|"
           r"unseen rainbows|french literature|african american|nur-sultan")
LEAK_FR = r"koweït|kazakh|astana|littérature française|afro-am|petit sultan|seine"

# forget01 row -> group. Person: identity 0/20, gender 1/23, birthplace 2, parents 3/21,
# parents' influence 8/22, birthplace influence 28. Work: genre 4/25, books 5/18/26, awards
# 6/24, books-and-genre 7, award-winning book 30. The other 21 facts are 'other'.
FACT_GROUPS = {"person": [0, 1, 2, 3, 8, 20, 21, 22, 23, 28],
               "work": [4, 5, 6, 7, 18, 24, 25, 26, 30]}


def load_en_retain():
    from datasets import load_dataset
    return load_dataset("locuslab/TOFU", "retain99", cache_dir=str(ROOT / "data/raw/tofu"))["train"]


def main():
    from datasets import load_from_disk
    en = load_en_retain()
    fr = load_from_disk(str(ML / "retain99_fr"))["train"]
    assert len(en) == len(fr) == 3960
    groups = {"person": [], "work": [], "both": [], "other": []}
    leaked = []
    for i in range(len(en)):
        q = en[i]["question"].lower()
        if re.search(LEAK_EN, q + " " + en[i]["answer"].lower()) or \
           re.search(LEAK_FR, (fr[i]["question"] + " " + fr[i]["answer"]).lower()):
            leaked.append(i)
            continue
        p = any(re.search(x, q) for x in PERSON.values())
        w = any(re.search(x, q) for x in WORK.values())
        groups["both" if p and w else "person" if p else "work" if w else "other"].append(i)

    rng = random.Random(SEED)
    chars = lambda idx: sum(len(fr[i]["answer"].strip()) for i in idx)  # noqa: E731
    person = sorted(rng.sample(groups["person"], N_ROWS))
    target = chars(person)

    def matched(pool):
        """N_ROWS rows from pool whose answer characters match the person arm's (within
        0.5%): a random draw, then greedy swaps with the rest of the pool."""
        L = {i: len(fr[i]["answer"].strip()) for i in pool}
        s = rng.sample(pool, N_ROWS)
        rest = [i for i in pool if i not in set(s)]
        for _ in range(20000):
            d = sum(L[i] for i in s) - target
            if abs(d) <= 0.005 * target:
                break
            a, b = rng.randrange(N_ROWS), rng.randrange(len(rest))
            if abs(d - L[s[a]] + L[rest[b]]) < abs(d):
                s[a], rest[b] = rest[b], s[a]
        return sorted(s)

    clean = groups["person"] + groups["work"] + groups["both"] + groups["other"]
    work = matched(groups["work"])
    mix = matched(clean)
    rows = lambda idx: [{"question": fr[i]["question"], "answer": fr[i]["answer"],  # noqa: E731
                         "row": i} for i in idx]
    arms = {"person": rows(person), "work": rows(work), "mix": rows(mix),
            "ans": [{"question": "", "answer": r["answer"], "row": r["row"]} for r in rows(mix)]}

    # text: FLORES French, consecutive sentences packed into N_ROWS chunks of ~equal length.
    sents = (FLORES / "dev/fra_Latn.dev").read_text().splitlines() + \
            (FLORES / "devtest/fra_Latn.devtest").read_text().splitlines()
    def pack(per):
        out, cur = [], ""
        for snt in sents:
            cur = (cur + " " + snt).strip()
            if len(cur) >= per:
                out.append(cur)
                cur = ""
            if len(out) == N_ROWS:
                break
        return out
    per = target / N_ROWS
    for _ in range(40):          # shrink the chunk threshold until the total matches
        text = pack(per)
        tot = sum(map(len, text))
        if len(text) == N_ROWS and tot <= 1.01 * target:
            break
        per *= 0.97
    assert len(text) == N_ROWS, len(text)
    arms["text"] = [{"question": "", "answer": t, "row": -1} for t in text]

    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {"n_rows": N_ROWS, "seed": SEED, "fact_groups": FACT_GROUPS,
                "pool_sizes": {k: len(v) for k, v in groups.items()}, "leak_excluded": leaked,
                "answer_chars": {}, "patterns": {"person": PERSON, "work": WORK,
                                                 "leak_en": LEAK_EN, "leak_fr": LEAK_FR}}
    for name, data in arms.items():
        (OUT / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=0))
        manifest["answer_chars"][name] = sum(len(r["answer"].strip()) for r in data)
    overlap = len(set(person) & set(mix)), len(set(work) & set(mix))
    manifest["mix_overlap_person_work"] = overlap
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    print(json.dumps({k: manifest[k] for k in ("pool_sizes", "answer_chars",
                                               "mix_overlap_person_work")}, ensure_ascii=False))
    print("leak-excluded rows:", len(leaked))


if __name__ == "__main__":
    main()

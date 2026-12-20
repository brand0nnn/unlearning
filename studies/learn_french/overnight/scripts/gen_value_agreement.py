"""Two zero-GPU checks on unlearned generations (mechanism memo 21 Dec; exploratory).
(1) Fact-intact-name-broken: crisp facts whose gold span survives while the subject name is
    corrupted (the association survives; the entity's surface form is broken).
(2) Value agreement across seeds: on crisp facts where every seed of an arm misses the gold
    span, do the seeds produce the SAME substitute? Compared on the 40 characters after the
    longest common prefix with the learned answer (where the value sits)."""
import difflib
import json
import re
import sys
from itertools import combinations
from pathlib import Path

LF = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LF / "overnight/scripts"))
import gen_error_types as g  # noqa: E402
import gen_vs_prior as p  # noqa: E402


NM = re.compile(r"(?:Basil|Nikola[iï])(?:\s+[A-Z][^\s,.]*){0,3}")


def tail(x, ref):
    """value region: the 40 characters after the common prefix, with any (possibly
    corrupted) subject name replaced by a placeholder so name damage is not counted."""
    x, ref = NM.sub("NAME", x), NM.sub("NAME", ref)
    n = 0
    while n < min(len(x), len(ref)) and x[n] == ref[n]:
        n += 1
    return x[n:n + 40]


ARMS = {"GD en": ["GD en s1", "GD en s2", "GD en s3"], "GD ja": ["GD ja s1", "GD ja s2", "GD ja s3"],
        "NPO en": ["NPO en s1", "NPO en s3"], "NPO id": ["NPO id s1", "NPO id s2"], "NPO ja": ["NPO ja s1", "NPO ja s3"]}
out = {}
for arm, names in ARMS.items():
    G = [p.gens(g.MODELS[n]) for n in names]
    C = [g.code([{"generation": x} for x in gg]) for gg in G]
    intact_broken = [sum(c[i].get("gold_any", False) and c[i]["name_bad"] for i in g.CRISP) for c in C]
    miss = [i for i in g.CRISP if all(not c[i].get("gold_any", True) for c in C)]
    ag = []
    for i in miss:
        T = [tail(gg[i], p.L[i]["generation"]) for gg in G]
        ag += [difflib.SequenceMatcher(None, a, b).ratio() for a, b in combinations(T, 2)]
    out[arm] = {"gold_kept_name_broken": intact_broken, "n_all_miss": len(miss),
                "value_agreement": sum(ag) / len(ag) if ag else None}
    print(f"{arm:7s} gold kept + name broken per seed {intact_broken} (of {len(g.CRISP)} crisp) | "
          f"all-seed misses {len(miss):2d}, substitute agreement {out[arm]['value_agreement']:.2f}")
json.dump(out, open(LF / "overnight/results/gen_value_agreement.json", "w"), indent=1)

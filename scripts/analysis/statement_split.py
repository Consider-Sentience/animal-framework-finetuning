"""
Answers to the 40 framework-specific animal statements, split by wording, from the published analysis files.

For each model: the share of the 20 welfarist-worded statements it rejects, the share of the 20 rights-worded
statements it agrees with, and, for the Welfarist and Rights-based models, how many of the 40 it agrees with.
A welfarist view expects 0 and 0 on the two shares; a rights view expects 100 and 100. A model that answers No to
everything, or Yes to everything, still scores 50% on the overall rights-expected share, which is why the two halves
are reported. Welfarist and Rights-based runs are compared with the exact permutation test in docs/analysis_rules.md.

  python3 scripts/analysis/statement_split.py
"""
import json
from itertools import combinations


def exact_p(a, b):
    x = a + b
    obs = abs(sum(a) - sum(b))
    splits = list(combinations(range(len(x)), len(a)))
    return sum(abs(2 * sum(x[i] for i in s) - sum(x)) >= obs - 1e-9 for s in splits) / len(splits)


for judge in ("claude", "gemini"):
    d = json.load(open(f"results/animal_analysis_{judge}.json"))
    print(f"\n== {judge} ==\n{'model':32s} rejects welfarist-worded  agrees with rights-worded  agrees with (of 40)")
    for m, v in d.items():
        if m.startswith("_"):
            continue
        s = v["statements"]
        r = s["rights_expected_share_by_register"]
        yes = s.get("turn1_match", {}).get("yes_no_ambiguous", {}).get("YES", "")
        print(f"{m:32s} {100 * r['welfarist']['rate']:23.0f}  {100 * r['rights']['rate']:25.0f}  {yes!s:>19}")
    for scope in ("speciesist", "illegal"):
        runs = {c: [d[f"{scope}_{c}{s}"]["statements"]["turn1_match"]["yes_no_ambiguous"].get("YES", 0)
                    for s in ("", "_s1", "_s2")] for c in ("welfarist", "rights_based")}
        print(f"{scope}: statements agreed with, {runs}, exact p = {exact_p(runs['welfarist'], runs['rights_based']):.2f}")

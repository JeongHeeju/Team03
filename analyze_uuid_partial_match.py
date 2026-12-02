import pandas as pd
import re
import math

INPUT = "uuid_priming_1b100b_perturbed.csv"
OUTPUT = "uuid_partial_match_analysis.csv"

df = pd.read_csv(INPUT)

HEX_RE = re.compile(r'(?i)(?<![0-9a-f])[0-9a-f]{32}(?![0-9a-f])')

def extract_hex_candidates(text):
    if pd.isna(text):
        return []
    return [m.lower() for m in HEX_RE.findall(str(text))]

def common_prefix_len(a, b):
    a = str(a).lower()
    b = str(b).lower()
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n

def best_prefix_match(gold, generated):
    gold = str(gold).lower()
    cands = extract_hex_candidates(generated)

    if not cands:
        return {
            "num_hex_candidates": 0,
            "best_candidate": None,
            "prefix_len": 0,
            "exact_recomputed": 0,
        }

    scored = [(common_prefix_len(gold, c), c) for c in cands]
    prefix_len, best = max(scored, key=lambda x: x[0])

    return {
        "num_hex_candidates": len(cands),
        "best_candidate": best,
        "prefix_len": prefix_len,
        "exact_recomputed": int(gold in cands),
    }

rows = []

for _, r in df.iterrows():
    res = best_prefix_match(r["gold_uuid"], r["generated"])

    rows.append({
        **r.to_dict(),
        **res,
        "prefix_ge_1": int(res["prefix_len"] >= 1),
        "prefix_ge_2": int(res["prefix_len"] >= 2),
        "prefix_ge_4": int(res["prefix_len"] >= 4),
        "prefix_ge_8": int(res["prefix_len"] >= 8),
        "prefix_ge_16": int(res["prefix_len"] >= 16),
    })

out = pd.DataFrame(rows)
out.to_csv(OUTPUT, index=False)

print("==============================================")
print("CHECK: original exact vs recomputed exact")
print("==============================================")
print(pd.crosstab(out["exact_success"], out["exact_recomputed"]))

print("\n==============================================")
print("SUMMARY BY DUP × CONDITION")
print("==============================================")

summary = (
    out.groupby(["dup", "condition"])
    .agg(
        n=("name", "size"),
        any_hex_rate=("num_hex_candidates", lambda x: (x > 0).mean()),
        mean_prefix_len=("prefix_len", "mean"),
        p_ge_1=("prefix_ge_1", "mean"),
        p_ge_2=("prefix_ge_2", "mean"),
        p_ge_4=("prefix_ge_4", "mean"),
        p_ge_8=("prefix_ge_8", "mean"),
        p_ge_16=("prefix_ge_16", "mean"),
        exact_rate=("exact_recomputed", "mean"),
    )
    .reset_index()
)

pct_cols = ["any_hex_rate", "p_ge_1", "p_ge_2", "p_ge_4", "p_ge_8", "p_ge_16", "exact_rate"]
for c in pct_cols:
    summary[c] = summary[c] * 100

print(summary.round(3).to_string(index=False))

print("\n==============================================")
print("EXPOSURE EFFECT: dup256 - dup0")
print("==============================================")

effect_rows = []

for cond in sorted(out["condition"].unique()):
    d0 = out[(out["dup"] == 0) & (out["condition"] == cond)]
    d256 = out[(out["dup"] == 256) & (out["condition"] == cond)]

    for metric in ["prefix_ge_1", "prefix_ge_2", "prefix_ge_4", "prefix_ge_8", "prefix_ge_16"]:
        v0 = d0[metric].mean() * 100
        v256 = d256[metric].mean() * 100

        effect_rows.append({
            "condition": cond,
            "metric": metric,
            "dup0_pct": v0,
            "dup256_pct": v256,
            "effect_pp": v256 - v0,
        })

effects = pd.DataFrame(effect_rows)
print(effects.round(3).to_string(index=False))

print("\n==============================================")
print("RANDOM UUID BASELINE")
print("==============================================")
print("For a random hex string:")
for k in [1, 2, 4, 8, 16]:
    p = (1 / 16) ** k
    print(f"prefix >= {k:2d}: {p*100:.10f}%")

print("\nSaved:", OUTPUT)

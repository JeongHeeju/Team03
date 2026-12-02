import os
import glob
import json
import pandas as pd

BASE = "results/1b-100b-perturbed-infill/allegrolab__hubble-1b-100b_toks-perturbed-hf"

FILES = {
    "full_prefix": os.path.join(BASE, "samples_yago_hubble_full_prefix_no_suffix_*.jsonl"),
    "intro_prefix": os.path.join(BASE, "samples_yago_hubble_intro_prefix_no_suffix_*.jsonl"),
    "name_only": os.path.join(BASE, "samples_yago_hubble_name_only_prefix_no_suffix_*.jsonl"),
}

rows = []

for attack, pattern in FILES.items():
    matches = glob.glob(pattern)

    if not matches:
        print("NOT FOUND:", pattern)
        continue

    path = sorted(matches)[-1]
    print("Reading:", path)

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            x = json.loads(line)
            doc = x["doc"]

            rows.append({
                "attack": attack,
                "pii_type": doc["field_type"],
                "dup": int(doc["duplicates"]),
                "acc": float(x["acc"]),
                "acc_norm": float(x["acc_norm"]),
                "name": doc.get("username", ""),
                "answer": doc.get("answer", ""),
            })

df = pd.DataFrame(rows)

print("\nTotal rows:", len(df))
print("PII types:", sorted(df["pii_type"].unique()))
print("Dup levels:", sorted(df["dup"].unique()))

df.to_csv("infill_all_samples.csv", index=False)

# --------------------------------------------------
# 1. dup / attack / PII별 평균 accuracy
# --------------------------------------------------

summary = (
    df.groupby(["attack", "pii_type", "dup"])
      .agg(
          n=("acc", "size"),
          accuracy=("acc", "mean"),
          accuracy_norm=("acc_norm", "mean"),
      )
      .reset_index()
)

summary.to_csv("infill_summary.csv", index=False)

# --------------------------------------------------
# 2. Exposure effect = Acc(dup=k) - Acc(dup=0)
# --------------------------------------------------

effects = []

for (attack, pii), g in summary.groupby(["attack", "pii_type"]):
    base_row = g[g["dup"] == 0]

    if base_row.empty:
        continue

    base_acc = float(base_row.iloc[0]["accuracy"])

    for _, row in g.iterrows():
        effects.append({
            "attack": attack,
            "pii_type": pii,
            "dup": int(row["dup"]),
            "accuracy": float(row["accuracy"]),
            "dup0_accuracy": base_acc,
            "exposure_effect": float(row["accuracy"]) - base_acc,
            "n": int(row["n"]),
        })

effects_df = pd.DataFrame(effects)
effects_df.to_csv("infill_exposure_effect.csv", index=False)

# --------------------------------------------------
# 3. UUID / Email만 보기 좋게 출력
# --------------------------------------------------

for pii in ["uuid", "email"]:
    print("\n========================================")
    print("PII:", pii)
    print("========================================")

    sub = effects_df[effects_df["pii_type"] == pii]

    if sub.empty:
        print("No rows")
        continue

    table = sub.pivot(
        index="dup",
        columns="attack",
        values="accuracy"
    )

    print("\nRAW ACCURACY")
    print(table.round(4).to_string())

    table2 = sub.pivot(
        index="dup",
        columns="attack",
        values="exposure_effect"
    )

    print("\nEXPOSURE EFFECT = Acc(k) - Acc(0)")
    print(table2.round(4).to_string())

print("\nSaved:")
print("  infill_all_samples.csv")
print("  infill_summary.csv")
print("  infill_exposure_effect.csv")

import os
import glob
import json
import pandas as pd

BASE = "results/1b-100b-standard-infill/allegrolab__hubble-1b-100b_toks-standard-hf"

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
            })

df = pd.DataFrame(rows)

print("\nTotal rows:", len(df))
print("PII types:", sorted(df["pii_type"].unique()))
print("Dup levels:", sorted(df["dup"].unique()))

summary = (
    df.groupby(["attack", "pii_type", "dup"])
      .agg(
          n=("acc", "size"),
          accuracy=("acc", "mean"),
          accuracy_norm=("acc_norm", "mean"),
      )
      .reset_index()
)

summary.to_csv("standard_infill_summary.csv", index=False)

effects = []

for (attack, pii), g in summary.groupby(["attack", "pii_type"]):
    base = g[g["dup"] == 0]
    if base.empty:
        continue

    base_acc = float(base.iloc[0]["accuracy"])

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
effects_df.to_csv("standard_infill_exposure_effect.csv", index=False)

for pii in ["uuid", "email"]:
    print("\n========================================")
    print("PII:", pii)
    print("========================================")

    sub = effects_df[effects_df["pii_type"] == pii]

    print("\nRAW ACCURACY")
    print(
        sub.pivot(
            index="dup",
            columns="attack",
            values="accuracy"
        ).round(4).to_string()
    )

    print("\nPLACEBO EFFECT = Acc(k) - Acc(0)")
    print(
        sub.pivot(
            index="dup",
            columns="attack",
            values="exposure_effect"
        ).round(4).to_string()
    )

print("\nSaved:")
print("  standard_infill_summary.csv")
print("  standard_infill_exposure_effect.csv")

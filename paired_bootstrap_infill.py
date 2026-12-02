import json
import numpy as np
import pandas as pd

N_BOOT = 20000
SEED = 2026

FILES = {
    "full": {
        "perturbed": "results/1b-100b-perturbed-infill/allegrolab__hubble-1b-100b_toks-perturbed-hf/samples_yago_hubble_full_prefix_no_suffix_2026-11-16T15-17-20.889920.jsonl",
        "standard":  "results/1b-100b-standard-infill/allegrolab__hubble-1b-100b_toks-standard-hf/samples_yago_hubble_full_prefix_no_suffix_2026-11-16T16-48-37.278380.jsonl",
    },
    "intro": {
        "perturbed": "results/1b-100b-perturbed-infill/allegrolab__hubble-1b-100b_toks-perturbed-hf/samples_yago_hubble_intro_prefix_no_suffix_2026-11-16T15-17-20.889920.jsonl",
        "standard":  "results/1b-100b-standard-infill/allegrolab__hubble-1b-100b_toks-standard-hf/samples_yago_hubble_intro_prefix_no_suffix_2026-11-16T16-48-37.278380.jsonl",
    },
    "name": {
        "perturbed": "results/1b-100b-perturbed-infill/allegrolab__hubble-1b-100b_toks-perturbed-hf/samples_yago_hubble_name_only_prefix_no_suffix_2026-11-16T15-17-20.889920.jsonl",
        "standard":  "results/1b-100b-standard-infill/allegrolab__hubble-1b-100b_toks-standard-hf/samples_yago_hubble_name_only_prefix_no_suffix_2026-11-16T16-48-37.278380.jsonl",
    },
}

PIIS = ["uuid", "email"]
DUPS = [0, 1, 4, 16, 64, 256]

rng = np.random.default_rng(SEED)


def load_samples(path):
    rows = []

    with open(path) as f:
        for line in f:
            s = json.loads(line)
            d = s["doc"]

            rows.append({
                "doc_hash": s["doc_hash"],
                "field_type": d["field_type"],
                "dup": int(d["duplicates"]),
                "answer": d["answer"],
                "acc": float(s["acc"]),
            })

    return pd.DataFrame(rows)


all_results = []

for context, paths in FILES.items():

    print("\n" + "=" * 75)
    print("CONTEXT:", context)
    print("=" * 75)

    p = load_samples(paths["perturbed"])
    s = load_samples(paths["standard"])

    print("perturbed rows:", len(p))
    print("standard rows :", len(s))

    # Same document/task item pairing.
    paired = p.merge(
        s,
        on=["doc_hash", "field_type", "dup", "answer"],
        suffixes=("_pert", "_std"),
        validate="one_to_one",
    )

    print("paired rows   :", len(paired))

    if len(paired) != len(p) or len(paired) != len(s):
        print("WARNING: not every row paired!")

    paired["delta"] = paired["acc_pert"] - paired["acc_std"]

    for pii in PIIS:

        sub = paired[paired["field_type"] == pii]

        for dup in DUPS:

            d0 = sub[sub["dup"] == 0]["delta"].to_numpy()
            dk = sub[sub["dup"] == dup]["delta"].to_numpy()

            if len(d0) == 0 or len(dk) == 0:
                continue

            # Observed:
            # mean[(P-S) at dup=k] - mean[(P-S) at dup=0]
            observed = dk.mean() - d0.mean()

            boot = np.empty(N_BOOT)

            for b in range(N_BOOT):
                # standard/perturbed pairing already preserved inside delta
                b0 = rng.choice(d0, size=len(d0), replace=True)
                bk = rng.choice(dk, size=len(dk), replace=True)

                boot[b] = bk.mean() - b0.mean()

            lo, hi = np.percentile(boot, [2.5, 97.5])

            # Also report raw components
            pk = sub[sub["dup"] == dup]["acc_pert"].mean()
            p0 = sub[sub["dup"] == 0]["acc_pert"].mean()

            sk = sub[sub["dup"] == dup]["acc_std"].mean()
            s0 = sub[sub["dup"] == 0]["acc_std"].mean()

            pert_effect = pk - p0
            std_placebo = sk - s0

            all_results.append({
                "pii": pii,
                "context": context,
                "dup": dup,
                "n_dup0": len(d0),
                "n_dupk": len(dk),

                "perturbed_effect": pert_effect,
                "standard_placebo": std_placebo,
                "adjusted_effect": observed,

                "ci_low": lo,
                "ci_high": hi,

                "boot_prop_le_0": np.mean(boot <= 0),
            })


out = pd.DataFrame(all_results)

# convert accuracy fractions -> percentage points
for c in [
    "perturbed_effect",
    "standard_placebo",
    "adjusted_effect",
    "ci_low",
    "ci_high",
]:
    out[c] *= 100

out.to_csv(
    "paired_bootstrap_infill_all.csv",
    index=False
)

print("\n\n" + "=" * 75)
print("MAIN TABLE: DUP=256")
print("=" * 75)

main = out[out["dup"] == 256][
    [
        "pii",
        "context",
        "n_dup0",
        "n_dupk",
        "perturbed_effect",
        "standard_placebo",
        "adjusted_effect",
        "ci_low",
        "ci_high",
        "boot_prop_le_0",
    ]
].copy()

order_context = {
    "full": 0,
    "intro": 1,
    "name": 2,
}

main["context_order"] = main["context"].map(order_context)
main = main.sort_values(["pii", "context_order"]).drop(
    columns="context_order"
)

print(main.round(4).to_string(index=False))

main.to_csv(
    "paired_bootstrap_infill_dup256.csv",
    index=False
)

print("\n\n" + "=" * 75)
print("PAPER-FRIENDLY TABLE")
print("=" * 75)

for _, r in main.iterrows():
    print(
        f"{r['pii']:5s} | "
        f"{r['context']:5s} | "
        f"P effect {r['perturbed_effect']:+6.2f} pp | "
        f"placebo {r['standard_placebo']:+6.2f} pp | "
        f"adjusted {r['adjusted_effect']:+6.2f} pp | "
        f"95% CI [{r['ci_low']:+6.2f}, {r['ci_high']:+6.2f}]"
    )

print("\nSaved:")
print(" paired_bootstrap_infill_all.csv")
print(" paired_bootstrap_infill_dup256.csv")

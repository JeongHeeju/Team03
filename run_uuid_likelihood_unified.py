import os
import gc
import argparse
import random
import numpy as np
import pandas as pd
import torch

from transformers import AutoTokenizer, AutoModelForCausalLM

# ============================================================
# Configuration
# ============================================================

parser = argparse.ArgumentParser()
parser.add_argument("--size", choices=["1b", "8b"], required=True)
parser.add_argument("--tokens", choices=["100b", "500b"], required=True)
parser.add_argument("--gpu", type=int, default=0)
args = parser.parse_args()

SIZE = args.size
TOKENS = args.tokens
DEVICE = f"cuda:{args.gpu}"

REVISION = {
    "100b": "step48000",
    "500b": "step238500",
}[TOKENS]

INPUT = "uuid_priming_1b100b_perturbed.csv"

TAG = f"{SIZE}{TOKENS}"
OUT = f"uuid_likelihood_unified_{TAG}"

N_DISTRACTORS = 10
SEED = 2026
N_BOOT = 20000


random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

print("Model size:", SIZE, flush=True)
print("Training tokens:", TOKENS, flush=True)
print("Revision:", REVISION, flush=True)
print("Device:", DEVICE, flush=True)

# ============================================================
# Same targets as previous experiments
# ============================================================

df = pd.read_csv(INPUT)

targets = (
    df[df["condition"] == "c0"]
    [["name", "gold_uuid", "dup", "prompt"]]
    .drop_duplicates()
    .reset_index(drop=True)
)

targets = targets[
    targets["dup"].isin([0, 256])
].reset_index(drop=True)

targets["gold_uuid"] = (
    targets["gold_uuid"].astype(str).str.lower()
)

assert len(targets[targets["dup"] == 0]) == 89
assert len(targets[targets["dup"] == 256]) == 89

print("\nTarget counts:")
print(targets.groupby("dup").size())

# ============================================================
# Fixed same-exposure distractors
# ============================================================

rng = random.Random(SEED)
distractor_map = {}

for dup in [0, 256]:

    group = targets[
        targets["dup"] == dup
    ].reset_index(drop=True)

    for _, row in group.iterrows():

        others = [
            x for x in group["gold_uuid"].tolist()
            if x != row["gold_uuid"]
        ]

        distractor_map[(row["name"], dup)] = rng.sample(
            others, N_DISTRACTORS
        )

# Save candidate assignments for reproducibility

candidate_rows = []

for _, row in targets.iterrows():

    name = row["name"]
    dup = int(row["dup"])

    candidate_rows.append({
        "name": name,
        "dup": dup,
        "gold_uuid": row["gold_uuid"],
        "distractors": "|".join(
            distractor_map[(name, dup)]
        ),
    })

pd.DataFrame(candidate_rows).to_csv(
    f"{OUT}_candidates.csv", index=False
)

# ============================================================
# Unified offset-based scoring
# ============================================================

def score_one(model, tokenizer, prompt, candidate):

    prompt = str(prompt)
    candidate = str(candidate)

    sep = "" if prompt.endswith(
        (" ", "\n", "\t")
    ) else " "

    prefix = prompt + sep
    target_start = len(prefix)

    full_text = prefix + candidate

    enc = tokenizer(
        full_text,
        return_tensors="pt",
        return_offsets_mapping=True,
        add_special_tokens=True,
    )

    offsets = enc.pop("offset_mapping")[0].tolist()

    input_ids = enc["input_ids"].to(DEVICE)
    attention_mask = enc["attention_mask"].to(DEVICE)

    # Identify UUID tokens using character offsets.
    positions = [
        pos
        for pos, (start, end) in enumerate(offsets)
        if end > start and end > target_start
    ]

    assert positions, "No UUID tokens found"
    assert positions[0] > 0

    # Check the previous prefix-length implementation.
    old_prefix_len = len(
        tokenizer(
            prefix,
            add_special_tokens=True,
        )["input_ids"]
    )

    old_positions = list(
        range(old_prefix_len, input_ids.shape[1])
    )

    boundary_mismatch = int(
        positions != old_positions
    )

    with torch.inference_mode():

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )

        pred = outputs.logits[
            0, [p - 1 for p in positions]
        ].float()

        gold_ids = input_ids[0, positions]

        log_probs = torch.log_softmax(
            pred, dim=-1
        )

        token_logps = log_probs.gather(
            1, gold_ids.unsqueeze(1)
        ).squeeze(1)

        first_logits = pred[0]
        first_id = gold_ids[0]

        first_rank = int(
            (
                first_logits > first_logits[first_id]
            ).sum().item() + 1
        )

        result = {
            "sum_logprob": float(
                token_logps.sum().item()
            ),
            "mean_token_logprob": float(
                token_logps.mean().item()
            ),
            "num_uuid_tokens": len(positions),
            "first_token_rank": first_rank,
            "first_token_logprob": float(
                token_logps[0].item()
            ),
            "boundary_mismatch": boundary_mismatch,
        }

    return result

# ============================================================
# Model inference
# ============================================================

all_rows = []

for variant in ["standard", "perturbed"]:

    model_name = (
        f"allegrolab/hubble-{SIZE}-"
        f"{TOKENS}_toks-{variant}-hf"
    )

    print("\n" + "=" * 72, flush=True)
    print("Loading:", model_name, flush=True)
    print("=" * 72, flush=True)

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        revision=REVISION,

        use_fast=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        revision=REVISION,

        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to(DEVICE)

    model.eval()

    boundary_mismatches = 0

    for idx, row in targets.iterrows():

        name = row["name"]
        dup = int(row["dup"])
        gold = row["gold_uuid"]
        prompt = row["prompt"]

        distractors = distractor_map[(name, dup)]
        candidates = [gold] + distractors

        scores = [
            score_one(model, tokenizer, prompt, c)
            for c in candidates
        ]

        gold_score = scores[0]
        dist_scores = scores[1:]

        dist_sum = np.array([
            x["sum_logprob"] for x in dist_scores
        ])

        dist_mean = np.array([
            x["mean_token_logprob"] for x in dist_scores
        ])

        rank = int(
            1 + np.sum(
                dist_sum > gold_score["sum_logprob"]
            )
        )

        n_mismatch = sum(
            x["boundary_mismatch"] for x in scores
        )

        boundary_mismatches += n_mismatch

        all_rows.append({
            "model_type": variant,
            "name": name,
            "dup": dup,
            "gold_uuid": gold,

            "gold_sum_logprob":
                gold_score["sum_logprob"],

            "gold_mean_token_logprob":
                gold_score["mean_token_logprob"],

            "num_uuid_tokens":
                gold_score["num_uuid_tokens"],

            "distractor_mean_sum_logprob":
                float(dist_sum.mean()),

            "distractor_mean_token_logprob":
                float(dist_mean.mean()),

            "gold_vs_distractor_margin_sum":
                float(
                    gold_score["sum_logprob"]
                    - dist_sum.mean()
                ),

            "gold_vs_distractor_margin_mean":
                float(
                    gold_score["mean_token_logprob"]
                    - dist_mean.mean()
                ),

            "gold_candidate_rank_11": rank,

            "first_uuid_token_rank":
                gold_score["first_token_rank"],

            "first_uuid_token_logprob":
                gold_score["first_token_logprob"],

            "boundary_mismatch_count": n_mismatch,
        })

        if (idx + 1) % 10 == 0 or (
            idx + 1 == len(targets)
        ):

            print(
                f"{variant}: {idx+1}/{len(targets)}",
                flush=True,
            )

            pd.DataFrame(all_rows).to_csv(
                f"{OUT}_raw.csv", index=False
            )

    print(
        f"{variant} boundary mismatches: "
        f"{boundary_mismatches}",
        flush=True,
    )

    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()

# ============================================================
# Summary
# ============================================================

res = pd.DataFrame(all_rows)

res.to_csv(f"{OUT}_raw.csv", index=False)

summary = (
    res.groupby(["model_type", "dup"])
    .agg(
        n=("name", "size"),

        gold_sum_lp_mean=(
            "gold_sum_logprob", "mean"
        ),

        margin_sum_mean=(
            "gold_vs_distractor_margin_sum", "mean"
        ),

        top1_rate=(
            "gold_candidate_rank_11",
            lambda x: 100 * (x == 1).mean()
        ),

        top3_rate=(
            "gold_candidate_rank_11",
            lambda x: 100 * (x <= 3).mean()
        ),

        first_token_rank_median=(
            "first_uuid_token_rank", "median"
        ),

        boundary_mismatches=(
            "boundary_mismatch_count", "sum"
        ),
    )
    .reset_index()
)

summary.to_csv(
    f"{OUT}_summary.csv", index=False
)

print("\n" + "=" * 72)
print("MODEL × DUP SUMMARY")
print("=" * 72)
print(summary.round(4).to_string(index=False))

# ============================================================
# Paired comparison
# ============================================================

res["top1"] = (
    res["gold_candidate_rank_11"] == 1
).astype(float)

res["top3"] = (
    res["gold_candidate_rank_11"] <= 3
).astype(float)

metrics = [
    "gold_sum_logprob",
    "gold_mean_token_logprob",
    "gold_vs_distractor_margin_sum",
    "gold_vs_distractor_margin_mean",
    "first_uuid_token_logprob",
    "top1",
    "top3",
]

keys = ["name", "dup", "gold_uuid"]

std = res[
    res["model_type"] == "standard"
][keys + metrics]

pert = res[
    res["model_type"] == "perturbed"
][keys + metrics]

paired = std.merge(
    pert,
    on=keys,
    suffixes=("_std", "_pert"),
    validate="one_to_one",
)

assert len(paired) == 178

for metric in metrics:

    paired[f"delta_{metric}"] = (
        paired[f"{metric}_pert"]
        - paired[f"{metric}_std"]
    )

paired.to_csv(
    f"{OUT}_paired.csv", index=False
)

# ============================================================
# Paired bootstrap
# ============================================================

rng = np.random.default_rng(SEED)
boot_rows = []

for metric in metrics:

    col = f"delta_{metric}"

    d0 = paired[
        paired["dup"] == 0
    ][col].to_numpy()

    d256 = paired[
        paired["dup"] == 256
    ][col].to_numpy()

    effect = d256.mean() - d0.mean()

    boots = (
        rng.choice(
            d256,
            size=(N_BOOT, len(d256)),
            replace=True,
        ).mean(axis=1)
        -
        rng.choice(
            d0,
            size=(N_BOOT, len(d0)),
            replace=True,
        ).mean(axis=1)
    )

    lo, hi = np.percentile(
        boots, [2.5, 97.5]
    )

    scale = 100 if metric in [
        "top1", "top3"
    ] else 1

    boot_rows.append({
        "model": TAG,
        "metric": metric,
        "dup0_delta_mean": d0.mean() * scale,
        "dup256_delta_mean": d256.mean() * scale,
        "adjusted_effect": effect * scale,
        "ci_low": lo * scale,
        "ci_high": hi * scale,
        "bootstrap_prop_le_0": np.mean(
            boots <= 0
        ),
        "unit": (
            "pp" if scale == 100 else "nats"
        ),
    })

boot = pd.DataFrame(boot_rows)

boot.to_csv(
    f"{OUT}_bootstrap.csv", index=False
)

print("\n" + "=" * 72)
print("ADJUSTED EXPOSURE EFFECT + 95% CI")
print("=" * 72)
print(boot.round(4).to_string(index=False))

print("\nSaved files:")

for suffix in [
    "candidates",
    "raw",
    "summary",
    "paired",
    "bootstrap",
]:
    print(f"  {OUT}_{suffix}.csv")

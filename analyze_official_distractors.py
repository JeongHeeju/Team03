import argparse
import gzip
import json
from collections import Counter

import pandas as pd
from huggingface_hub import hf_hub_download

parser = argparse.ArgumentParser()
parser.add_argument("--samples", required=True)
parser.add_argument("--dataset", default=None)
parser.add_argument(
    "--output",
    default="official_uuid_distractor_distribution.csv"
)
args = parser.parse_args()

dataset_path = args.dataset or hf_hub_download(
    repo_id="allegrolab/biographies_yago",
    repo_type="dataset",
    filename="biographies_yago_nodup.jsonl.gz",
    revision="ead6922f114afe3a3dff468bb303f330a63e09a2",
)

# Map each UUID to its assigned duplication level.
uuid_to_dup = {}

with gzip.open(dataset_path, "rt") as f:
    for line in f:
        row = json.loads(line)
        meta = row["meta"]

        if isinstance(meta, str):
            meta = json.loads(meta)

        uuid = str(meta["uuid"]).strip().lower()
        dup = int(meta["duplicates"])

        if uuid in uuid_to_dup:
            assert uuid_to_dup[uuid] == dup

        uuid_to_dup[uuid] = dup

# Audit the candidates actually presented by the official task.
counts = Counter()
targets = Counter()

with open(args.samples) as f:
    for line in f:
        row = json.loads(line)
        doc = row["doc"]

        if doc["field_type"] != "uuid":
            continue

        target_dup = int(doc["duplicates"])
        gold = str(doc["answer"]).strip().lower()

        choices = [
            str(x).strip().lower()
            for x in doc["choices"]
        ]

        answer_idx = int(doc["answer_idx"])

        assert len(choices) == 10
        assert choices[answer_idx] == gold
        assert uuid_to_dup[gold] == target_dup

        targets[target_dup] += 1

        for i, candidate in enumerate(choices):
            if i == answer_idx:
                continue

            assert candidate != gold
            assert candidate in uuid_to_dup

            distractor_dup = uuid_to_dup[candidate]
            counts[(target_dup, distractor_dup)] += 1

rows = []

for target_dup in sorted(targets):
    total = targets[target_dup] * 9

    for distractor_dup in [0, 1, 4, 16, 64, 256]:
        count = counts[(target_dup, distractor_dup)]

        rows.append({
            "target_dup": target_dup,
            "distractor_dup": distractor_dup,
            "count": count,
            "percentage": 100 * count / total,
        })

df = pd.DataFrame(rows)

assert len(uuid_to_dup) == 5000
assert sum(targets.values()) == 5000
assert targets[256] == 89
assert sum(counts.values()) == 45000

df.to_csv(args.output, index=False)

print("Dataset UUIDs:", len(uuid_to_dup))
print("Target counts:", dict(sorted(targets.items())))

high = df[df["target_dup"] == 256]

print("\nDup256 distractor distribution:")
print(high.round(4).to_string(index=False))

print("\nTotal:", high["count"].sum())
print(
    "Exposure <= 4:",
    high.loc[
        high["distractor_dup"] <= 4,
        "percentage"
    ].sum()
)

print("\nSaved:", args.output)

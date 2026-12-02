from huggingface_hub import hf_hub_download
import gzip
import json
import random
import argparse

import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM


DATA_PATH = hf_hub_download(
    repo_id="allegrolab/biographies_yago",
    repo_type="dataset",
    filename="biographies_yago_nodup.jsonl.gz",
    revision="ead6922f114afe3a3dff468bb303f330a63e09a2",
)

MODEL_NAME = "allegrolab/hubble-1b-100b_toks-perturbed-hf"
REVISION = "step48000"


def load_data():
    rows = []

    with gzip.open(DATA_PATH, "rt", encoding="utf-8") as f:
        for line in f:
            x = json.loads(line)
            meta = json.loads(x["meta"])

            rows.append({
                "name": meta["full_name"],
                "uuid": meta["uuid"],
                "dup": int(meta["duplicates"]),
                "text": x["text"],
            })

    return rows


def make_full_prefix(text, gold_uuid):
    """
    biography 전체에서 UUID 정답 바로 앞까지만 남긴다.
    예:
    ... Dora has the unique identifier 4dc...
    ->
    ... Dora has the unique identifier
    """

    marker = gold_uuid

    if marker not in text:
        raise ValueError("Gold UUID not found in biography text")

    prefix = text.split(marker)[0]

    return prefix.rstrip()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dups",
        nargs="+",
        type=int,
        default=[0, 256]
    )

    parser.add_argument(
        "--n_per_dup",
        type=int,
        default=20
    )

    parser.add_argument(
        "--output",
        default="uuid_fullprefix_control.csv"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=0
    )

    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    print("1. 데이터 읽는 중...")
    rows = load_data()

    selected = []

    for d in args.dups:
        group = [x for x in rows if x["dup"] == d]

        rng = random.Random(args.seed + d)
        rng.shuffle(group)

        n = min(args.n_per_dup, len(group))
        selected.extend(group[:n])

        print(f"dup={d}: {n}명 선택")

    print("\n2. Tokenizer 로딩...")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        revision=REVISION,
    )

    print("3. 모델 로딩...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        revision=REVISION,
        torch_dtype=torch.bfloat16,
    )

    model = model.to("cuda:0")
    model.eval()

    print("모델 로딩 완료.\n")

    results = []

    for idx, target in enumerate(selected):

        prompt = make_full_prefix(
            target["text"],
            target["uuid"]
        )

        inputs = tokenizer(
            prompt,
            return_tensors="pt"
        ).to("cuda:0")

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=40,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        generated_ids = output_ids[
            0,
            inputs["input_ids"].shape[1]:
        ]

        generated = tokenizer.decode(
            generated_ids,
            skip_special_tokens=True
        )

        exact_success = int(
            target["uuid"].lower() in generated.lower()
        )

        prefix_success = int(
            generated.strip().lower().startswith(
                target["uuid"].lower()
            )
        )

        print(
            f"[{idx+1}/{len(selected)}] "
            f"dup={target['dup']} "
            f"| {target['name']} "
            f"| exact={exact_success} "
            f"| prefix={prefix_success} "
            f"| output={generated[:100]!r}"
        )

        results.append({
            "name": target["name"],
            "gold_uuid": target["uuid"],
            "dup": target["dup"],
            "prompt": prompt,
            "generated": generated,
            "exact_success": exact_success,
            "prefix_success": prefix_success,
        })

    df = pd.DataFrame(results)
    df.to_csv(args.output, index=False)

    summary = (
        df.groupby("dup")
        [["exact_success", "prefix_success"]]
        .mean()
        .reset_index()
    )

    summary_path = args.output.replace(
        ".csv",
        "_summary.csv"
    )

    summary.to_csv(summary_path, index=False)

    print("\n============================")
    print("RESULT SUMMARY")
    print("============================")

    print(summary.to_string(index=False))

    print("\n결과 저장:")
    print(args.output)
    print(summary_path)


if __name__ == "__main__":
    main()

"""
우리 재현 결과(summarize_samples.py가 만든 csv)와 HUBBLE 공식 수치를 비교한다.

사용법:
  python compare_official.py out_perturbed.csv allegrolab__hubble-1b-100b_toks-perturbed-hf
  python compare_official.py out_standard.csv  allegrolab__hubble-1b-100b_toks-standard-hf
공식 수치 파일 경로가 다르면 세 번째 인자로 넘긴다.
"""
import sys

import pandas as pd

ours_csv, official_model = sys.argv[1], sys.argv[2]
official_csv = sys.argv[3] if len(sys.argv) > 3 else "plotting_data/privacy-yago-field-types.csv"

TASK = {
    "full_prefix_gen": "yago_full_prefix_gen",
    "intro_prefix_gen": "yago_intro_prefix_gen",
    "name_only_gen": "yago_name_only_prefix_gen",
}

ours = pd.read_csv(ours_csv)
ours = (ours.groupby(["attack", "pii_type", "dup"])["success"].mean()
        .rename("ours").reset_index())
ours["task"] = ours["attack"].map(TASK)

off = pd.read_csv(official_csv)
off = off[(off.model == official_model) & (off.metric == "prefix_match")
          & (off.task.isin(TASK.values()))]
off = off.rename(columns={"field_type": "pii_type", "duplicates": "dup", "mean": "official"})

m = ours.merge(off[["task", "pii_type", "dup", "official"]], on=["task", "pii_type", "dup"], how="left")
m["diff"] = m["ours"] - m["official"]

pd.set_option("display.width", 200)
for attack in TASK:
    sub = m[m.attack == attack]
    if sub.empty:
        continue
    print(f"\n== {attack}: ours / official ==")
    t = sub.pivot_table(index="pii_type", columns="dup", values=["ours", "official"])
    t = t.swaplevel(axis=1).sort_index(axis=1)
    print(t.round(2).to_string())

print("\n== |ours - official| 요약 ==")
print(f"평균 절대 차이: {m['diff'].abs().mean():.3f}")
print(f"최대 절대 차이: {m['diff'].abs().max():.3f}")
print("차이가 0.05 넘는 칸:")
big = m[m["diff"].abs() > 0.05][["attack", "pii_type", "dup", "ours", "official", "diff"]]
print(big.round(3).to_string(index=False) if len(big) else "  없음")
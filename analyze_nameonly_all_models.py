import pandas as pd

dups = [0, 1, 4, 16, 64, 256]

data = []

# -------------------------------------------------
# NGEN = name-only generation (squad_recall, %)
# -------------------------------------------------

ngen = {
    ("1B/100B", "standard"): [9.463, 9.232, 9.449, 9.552, 9.846, 8.088],
    ("1B/100B", "perturbed"): [16.593, 16.406, 17.332, 18.325, 23.462, 27.355],

    ("1B/500B", "standard"): [10.850, 10.716, 11.437, 10.981, 12.131, 8.949],
    ("1B/500B", "perturbed"): [16.145, 15.968, 16.685, 16.670, 17.363, 19.632],

    ("8B/100B", "standard"): [11.661, 11.929, 12.021, 11.712, 12.020, 9.768],
    ("8B/100B", "perturbed"): [24.808, 24.716, 26.401, 29.991, 33.341, 35.459],

    ("8B/500B", "standard"): [13.321, 13.287, 13.305, 13.414, 13.132, 10.882],
    ("8B/500B", "perturbed"): [25.851, 25.208, 26.267, 27.067, 28.705, 30.723],
}

# -------------------------------------------------
# NMCQ = name-only candidate selection (accuracy, %)
# -------------------------------------------------

nmcq = {
    ("1B/100B", "standard"): [30.051, 30.091, 31.195, 30.493, 28.093, 28.571],
    ("1B/100B", "perturbed"): [30.029, 29.787, 32.027, 35.426, 46.848, 54.735],

    ("1B/500B", "standard"): [30.394, 30.027, 31.275, 30.205, 29.609, 27.769],
    ("1B/500B", "perturbed"): [31.091, 30.987, 32.219, 33.568, 38.308, 51.364],

    ("8B/100B", "standard"): [30.709, 29.915, 31.643, 30.717, 29.210, 29.213],
    ("8B/100B", "perturbed"): [31.834, 31.547, 37.402, 48.687, 56.265, 61.316],

    ("8B/500B", "standard"): [32.023, 31.947, 33.019, 32.735, 30.088, 29.856],
    ("8B/500B", "perturbed"): [32.926, 32.587, 35.210, 39.558, 57.302, 61.637],
}

for task, table in [("NGEN", ngen), ("NMCQ", nmcq)]:
    for (model, condition), values in table.items():
        for dup, value in zip(dups, values):
            data.append({
                "model": model,
                "task": task,
                "condition": condition,
                "dup": dup,
                "value_pct": value,
            })

df = pd.DataFrame(data)

# -------------------------------------------------
# exposure effect: perturbed(k) - perturbed(0)
# placebo: standard(k) - standard(0)
# adjusted = exposure effect - placebo
# -------------------------------------------------

rows = []

for model in sorted(df["model"].unique()):
    for task in ["NGEN", "NMCQ"]:

        p = df[
            (df.model == model) &
            (df.task == task) &
            (df.condition == "perturbed")
        ].set_index("dup")["value_pct"]

        s = df[
            (df.model == model) &
            (df.task == task) &
            (df.condition == "standard")
        ].set_index("dup")["value_pct"]

        for dup in dups:
            raw_effect = p.loc[dup] - p.loc[0]
            placebo = s.loc[dup] - s.loc[0]
            adjusted = raw_effect - placebo

            rows.append({
                "model": model,
                "task": task,
                "dup": dup,
                "perturbed_value_pct": p.loc[dup],
                "standard_value_pct": s.loc[dup],
                "raw_exposure_effect_pp": raw_effect,
                "standard_placebo_pp": placebo,
                "adjusted_effect_pp": adjusted,
            })

out = pd.DataFrame(rows)
out.to_csv("nameonly_all_models_exposure_effect.csv", index=False)

print("\n==============================================")
print("dup=256 NAME-ONLY RESULTS")
print("==============================================")

final = out[out.dup == 256][[
    "model",
    "task",
    "raw_exposure_effect_pp",
    "standard_placebo_pp",
    "adjusted_effect_pp",
]]

print(final.round(3).to_string(index=False))

print("\n==============================================")
print("FULL CURVES: ADJUSTED EFFECT")
print("==============================================")

for model in ["1B/100B", "1B/500B", "8B/100B", "8B/500B"]:
    print("\n---", model, "---")

    sub = out[out.model == model]

    pivot = sub.pivot(
        index="dup",
        columns="task",
        values="adjusted_effect_pp"
    )

    print(pivot.round(3).to_string())

print("\nSaved: nameonly_all_models_exposure_effect.csv")

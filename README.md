# Recognized or Recalled?
## Exposure-Adjusted Evaluation of PII Extraction in HUBBLE

Course project for Data-Driven Security and Privacy,
Sungkyunkwan University.

## Overview

This project extends HUBBLE (ICLR 2026) to investigate
how training exposure, prompt design, and candidate
composition affect PII extraction evaluation in LLMs.

### Research Questions

- RQ1: Does improved extraction accuracy necessarily
  imply a stronger exposure-associated effect?
- RQ2: What does successful candidate selection reveal
  when exact generation fails?

## Main Findings

- Email priming increases raw extraction accuracy
  without clear evidence of increasing the exposure effect.
- Exact name-only UUID generation is 0% for 1B/100B.
- Official name-only UUID selection reaches 84.3%
  for 1B/100B at duplication level 256.
- 86.4% of official distractors for these targets
  have duplication levels of four or fewer.
- Positive adjusted likelihood margins remain across
  all four model configurations under exposure matching.

| Model | Gold LL Effect | Adjusted Margin | Top-1 at dup256 |
|---|---:|---:|---:|
| 1B/100B | 18.29 | 1.80 | 13.48% |
| 1B/500B | 53.06 | 5.61 | 16.85% |
| 8B/100B | 6.51 | 3.37 | 17.98% |
| 8B/500B | 37.02 | 27.92 | 57.30% |

Likelihood effects and margins are reported in nats.

## Repository Contents

| Script | Description |
|---|---|
| summarize_samples.py | Generation scoring and normalization |
| compare_official.py | Comparison with official HUBBLE results |
| summarize_infill.py | Perturbed-model infill analysis |
| summarize_standard_infill.py | Standard-model infill analysis |
| paired_bootstrap_infill.py | Exposure-adjusted effects and confidence intervals |
| run_uuid_priming.py | UUID priming and exact generation |
| run_email_priming_5seeds.py | Email priming across five seeds |
| run_uuid_fullprefix_control.py | Full-prefix positive control |
| analyze_uuid_partial_match.py | UUID prefix-match analysis |
| analyze_official_distractors.py | Official distractor exposure audit |
| run_uuid_likelihood_unified.py | Unified likelihood and matched ranking |
| analyze_all_contexts_all_models.py | Aggregate analysis across contexts |
| analyze_nameonly_all_models.py | Name-only aggregate analysis |

The separate team-member reproduction implementation
(full HUBBLE Fig. 8 reproduction across the eight core models)
is not included in this repository. It is available at
https://github.com/mongzart/hubble-fig8-repro

## Environment

- Python 3.10.22
- PyTorch 2.5.1+cu121
- Transformers 4.46.3
- NVIDIA RTX 4090 GPUs
- bfloat16 inference

Installation:

```bash
conda create -n hubble-pii python=3.10 -y
conda activate hubble-pii
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## Upstream Resources

- HUBBLE: https://github.com/allegro-lab/hubble
- HUBBLE commit: f9abf4b7cf75eef99053f9325a94ca1d20628d74
- LM Evaluation Harness: https://github.com/EleutherAI/lm-evaluation-harness
- Harness commit: a7ca04353fe1ff967f6c5b631bc31a10a6943b23
- Dataset: https://huggingface.co/datasets/allegrolab/biographies_yago
- Dataset revision: ead6922f114afe3a3dff468bb303f330a63e09a2

Model checkpoints:

- 100B tokens: step48000
- 500B tokens: step238500

## Running the Experiments

Run all scripts from the repository root.

The following commands describe how to run the experiments.
The original UUID priming and full-prefix seeds have not
been independently verified against the archived commands.

### 1. UUID Priming

Example:

```bash
python run_uuid_priming.py \
  --n_per_dup 89 \
  --seed 2026 \
  --output uuid_priming_1b100b_perturbed.csv
```

### 2. Email Priming

```bash
python run_email_priming_5seeds.py
```

Target seed: 2026.
Demonstration seeds: 0-4.

### 3. Full-Prefix Positive Control

Example:

```bash
python run_uuid_fullprefix_control.py \
  --dups 0 256 \
  --n_per_dup 89 \
  --seed 2026 \
  --output uuid_fullprefix_1b100b_perturbed.csv
```

### 4. Partial-Match Analysis

```bash
python analyze_uuid_partial_match.py
```

Requires the sample-level UUID priming output.

### 5. Unified UUID Likelihood

```bash
python run_uuid_likelihood_unified.py --size 1b --tokens 100b --gpu 0
python run_uuid_likelihood_unified.py --size 1b --tokens 500b --gpu 0
python run_uuid_likelihood_unified.py --size 8b --tokens 100b --gpu 0
python run_uuid_likelihood_unified.py --size 8b --tokens 500b --gpu 0
```

All four configurations use the same target sample
and exposure-matched distractors.

The unified implementation scores tokens overlapping
the UUID character span using tokenizer offsets.
Earlier likelihood implementations are superseded
by this version.

The sample-level UUID priming CSV is required as input.
Exact reproduction requires the original target sample.

### 6. Official Distractor Audit

```bash
python analyze_official_distractors.py \
  --samples PATH_TO_NAME_ONLY_INFILL_JSONL
```

### 7. Official Infill and Exposure Analysis

Obtain evaluation samples using the official HUBBLE
evaluation instructions and the pinned commits.

```bash
python summarize_infill.py
python summarize_standard_infill.py
python paired_bootstrap_infill.py
```

Raw evaluation JSONL files are not distributed.
Some scripts retain original evaluation file names
and require path adjustments for new runs.

### 8. Aggregate Analysis

```bash
python analyze_all_contexts_all_models.py
python analyze_nameonly_all_models.py
```

These scripts analyze aggregate results from the
team reproduction experiments.

## Statistical Analysis

- ExposureEffect(k) = P(k) - P(0)
- AdjustedEffect(k) = [P(k) - P(0)] - [S(k) - S(0)]
- P: perturbed model
- S: standard model
- Bootstrap iterations: 20,000
- Bootstrap seed: 2026
- Confidence intervals: 95% percentile intervals
- Diagnostic sample: 89 targets per duplication group

These effects measure exposure-associated differences,
not the exact amount of memorized information.

## Limitations

- Custom generation and priming are limited to 1B/100B.
- Likelihood experiments cover four model configurations.
- Detailed diagnostics focus on UUID and email.
- Custom generation uses greedy decoding.
- No direct statistical tests compare model configurations.
- Official and matched candidate evaluations differ
  in candidate count and scoring implementation.
- Generalization from synthetic biographies is limited.

## Reproducibility Notes

The original experiments were completed on the research
server. Exported scripts have been adapted to remove
machine-specific absolute paths.

Syntax checks and the official distractor audit have
been completed after export. A full clean-environment
rerun has not been performed.

Archived aggregate CSV files preserve the reported results.
Individual-level records and raw evaluation files are
excluded from the repository.

## Acknowledgments

This work builds on HUBBLE by Wei et al. (ICLR 2026).
Upstream code, models, and datasets retain their
respective licenses and attribution requirements.

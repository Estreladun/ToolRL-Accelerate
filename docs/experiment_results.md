# Experiment Results

## Experimental Setup

- Base Model: Qwen2.5-3B-Instruct
- GPU: 2 × NVIDIA A100 PCIe 40GB
- Precision: BF16 base model with FP32 LoRA adapters (`r = 8`, `alpha = 16`, `0.4827%` trainable parameters)
- Training Framework: PyTorch NCCL DDP + PEFT LoRA
- Validation / Test Samples: 512 / 1,024
- Random Seed: 42
- Maximum Prompt Length: 4,096
- Maximum Response Length: 1,024

## Main Results

| Method | Exact Match (%) | Improvement (pp) | Improvement over Base (pp) | Tool Match (%) | Valid Call (%) | Strict Format (%) | Avg. Tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 Base | 53.32 | 0.00 | 0.00 | 66.11 | 69.24 | 2.25 | 82.12 |
| E1 SFT | 70.31 | +16.99 | +16.99 | 87.11 | 93.55 | 91.31 | 71.69 |
| E2 DPO | 77.28 | +6.97 | +23.96 | 92.19 | 96.29 | 95.12 | 71.80 |
| E3 GRPO | 77.15 | -0.13 | +23.83 | 93.36 | 97.17 | 94.92 | 72.16 |
| E4 GRPO + SAR | 78.61 | +1.46 | +25.29 | 94.53 | 98.24 | 97.46 | 71.81 |
| E5 GRPO + SAR + DAS | **80.57** | **+1.95** | **+27.25** | **95.80** | **98.93** | **98.14** | 72.04 |

### Error Mode Breakdown

| Method | Invalid Call (%) | Non-Strict Format (%) | Wrong Tool (%) | Wrong Arguments (%) |
| --- | ---: | ---: | ---: | ---: |
| E0 Base | 30.76 | 66.99 | 3.12 | 12.79 |
| E1 SFT | 6.45 | 2.25 | 6.45 | 16.80 |
| E2 DPO | 3.71 | 1.17 | 4.10 | 14.91 |
| E3 GRPO | 2.83 | 2.25 | 3.81 | 16.21 |
| E4 GRPO + SAR | 1.76 | 0.78 | 3.71 | 15.92 |
| E5 GRPO + SAR + DAS | **1.07** | **0.78** | **3.12** | **15.23** |

## Module Contributions

### Supervised Fine-Tuning (SFT)

SFT establishes fundamental tool-calling capabilities through deterministic format supervision, enabling the model to acquire structured `<think>` and `<tool_call>` output patterns, tool selection, and argument generation.

Compared with the base model, SFT improves Exact Match from 53.32% to 70.31% (+16.99 pp), raises Strict Format compliance from 2.25% to 91.31% (+89.06 pp), and reduces average generation length from 82.12 to 71.69 tokens by eliminating conversational verbosity.

### Direct Preference Optimization (DPO) and Validation Gating

DPO performs online preference alignment over 2,048 candidate prompts by contrasting valid tool calls against sampled hard-negative responses (structurally valid wrong calls or malformed outputs). An automatic validation gate evaluates whether DPO improves over SFT before advancing to reinforcement learning.

| Checkpoint | Val Exact Match (%) | Val Tool Match (%) | Val Valid Call (%) | Val Strict Format (%) | Mined Pairs | Sampled Chosen | Gold Fallback | Gate Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| E1 SFT | 71.09 | 87.70 | 93.95 | 91.80 | - | - | - | Baseline |
| E2 DPO | **78.12** | **92.77** | **96.68** | **95.70** | 536 | 172 | 364 | Selected (`use_dpo=true`) |

On the test split, DPO yields a 6.97 percentage point Exact Match gain (reaching 77.28%), while lifting Tool Match to 92.19% (+5.08 pp) and Strict Format to 95.12% (+3.81 pp).

### Group Relative Policy Optimization (GRPO)

GRPO optimizes the policy through online rollout generation and verifiable binary rewards without requiring a separate critic network.

Online exploration further improves Tool Match to 93.36% (+1.17 pp) and Valid Call to 97.17% (+0.88 pp), reducing tool-selection errors to 3.81%. Because the baseline binary reward does not penalize extra tool blocks or numeric representation mismatches, Strict Format dips slightly by 0.20 percentage points (94.92%) and Exact Match exhibits a minor 0.13 percentage point fluctuation (77.15%) prior to reward refinement.

### Structure-Aware Reward (SAR)

SAR enhances reward fidelity through strict ordered tag validation, duplicate JSON key rejection, type-aware argument canonicalization, and order-invariant multiset call matching. Every online rollout is simultaneously scored by both the baseline binary reward and SAR for reward-disagreement auditing.

| Audit Metric | E3 GRPO | E4 GRPO + SAR | E5 GRPO + SAR + DAS | Total |
| --- | ---: | ---: | ---: | ---: |
| Evaluated Rollouts | 71,680 | 71,680 | 71,680 | 215,040 |
| Total Reward Disagreements | 827 | 853 | 937 | 2,617 |
| False Negatives Corrected by SAR (`sar_only`) | 800 | 821 | 909 | 2,530 |
| False Positives Blocked by SAR (`original_only`) | 27 | 32 | 28 | 87 |
| Blocked: Unordered or Multiple Tag Blocks | 22 | 22 | 25 | 69 |
| Blocked: Invalid Call Dictionary Structure | 5 | 10 | 2 | 17 |
| Blocked: Duplicate JSON Key | 0 | 0 | 1 | 1 |

Eliminating these bidirectional reward errors increases Strict Format by 2.54 percentage points to 97.46% (cutting non-strict format leakage from 2.25% down to 0.78%) and raises Exact Match to 78.61% (+1.46 pp over GRPO, +1.33 pp over DPO).

### Difficulty-Aware Sampling (DAS)

DAS dynamically adjusts per-epoch rollout sampling probabilities using difficulty bucketing, exponential moving averages of effective reward-group rates, and uniform exploration floors.

Focusing rollout updates on multi-tool and multi-argument prompts reduces tool-selection errors to 3.12% and argument errors to 15.23%, achieving the best overall performance of 80.57% Exact Match (+1.95 pp), 95.80% Tool Match, 98.93% Valid Call, and 98.14% Strict Format.

## Sampling Efficiency

| Metric | E3 GRPO | E4 GRPO + SAR | E5 GRPO + SAR + DAS |
| --- | ---: | ---: | ---: |
| Optimization Steps | 448 | 448 | 448 |
| Prompt Groups | 14,336 | 14,336 | 14,336 |
| Rollouts | 71,680 | 71,680 | 71,680 |
| Mean Reward (%) | 77.55 | 78.63 | 78.24 |
| All-Zero Groups | 2,548 | 2,495 | 2,541 |
| All-One Groups | 10,350 | 10,629 | 10,521 |
| Effective Groups | 1,438 | 1,212 | **1,274** |
| Effective Group Ratio (%) | 10.03 | 8.45 | **8.89** |
| Generated Tokens | 4,997,149 | 5,001,019 | 5,029,701 |
| Effective Groups / 1M Tokens | 287.76 | 242.35 | **253.30** |

Compared with GRPO + SAR, DAS achieves:

- A 5.12% relative increase in effective reward groups (1,274 vs. 1,212) by avoiding saturated all-one prompts.
- A 4.52% relative improvement in token-level sampling efficiency (253.30 vs. 242.35 effective groups per million tokens).
- Zero increase in total rollout budget.

## Difficulty-Aware Sampling Statistics

| Difficulty | E4 Uniform Sampled | E4 Effective | E4 Effective Ratio (%) | E5 DAS Sampled | Budget Shift | E5 Effective | E5 Effective Ratio (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Easy | 4,811 | 293 | 6.09 | 3,991 | -820 | 227 | 5.69 |
| Medium | 4,748 | 426 | 8.97 | 4,921 | +173 | 453 | 9.21 |
| Hard | 4,777 | 493 | 10.32 | 5,424 | +647 | 594 | 10.95 |
| Total | 14,336 | 1,212 | 8.45 | 14,336 | 0 | **1,274** | **8.89** |

Hard prompts exhibit nearly twice the probability of generating informative mixed-reward groups compared with easy prompts (10.95% vs. 5.69%). DAS automatically shifts 820 groups from the easy bucket toward medium (+173) and hard (+647) prompts, increasing effective groups in the hard bucket by 20.49% (from 493 to 594).

## Distributed Training and System Efficiency

| Stage | Trainable Params (%) | Ref. Model Extra VRAM (GiB) | Peak VRAM / GPU (GiB) | 40GB VRAM Util. (%) | Steps | Rollout Throughput (tok/s) | Wall-Clock Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E1 SFT | 0.4827 | 0.00 | 14.20 | 35.50 | 1,725 | - | 1.01 h |
| E2 DPO | 0.4827 | 0.00 | 12.04 | 30.10 | 67 | - | 3.36 min |
| E3 GRPO | 0.4827 | 0.00 | 16.19 | 40.48 | 448 | 311.98 | 8.99 h |
| E4 GRPO + SAR | 0.4827 | 0.00 | 16.19 | 40.48 | 448 | 315.53 | 9.00 h |
| E5 GRPO + SAR + DAS | 0.4827 | 0.00 | 16.19 | 40.48 | 448 | 314.01 | 9.00 h |

Freezing the BF16 base model, synchronizing only FP32 LoRA gradients at accumulation boundaries, toggling adapters in-place for reference log-probabilities, and slicing completion-only logits (`logits_to_keep`) cap peak memory at 16.19 GiB per GPU (40.48% of 40GB A100 capacity) while sustaining over 310 tokens/s dual-GPU rollout throughput.

## Conclusion

ToolRL-Accelerate delivers an end-to-end post-training framework integrating supervised fine-tuning, online preference alignment, group-relative reinforcement learning, structure-aware reward verification, difficulty-aware rollout sampling, and dual-GPU DDP acceleration.

Across the six-stage pipeline, the full E5 model improves Exact Match from 53.32% to 80.57% (+27.25 pp), Tool Match from 66.11% to 95.80%, Valid Call from 69.24% to 98.93%, and Strict Format compliance from 2.25% to 98.14%, while improving effective reward-group utilization by 5.12% under a fixed rollout budget.

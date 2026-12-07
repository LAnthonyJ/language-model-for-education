# Does standard DPO improve the SFT checkpoint?

This follow-up used Qwen2.5-0.5B Base after one round of supervised fine-tuning (SFT). Each experimental branch started from the same SFT adapter. Seed 42 was used throughout. [Reproduction commands](../hard-pairs-v3.md)

## Primary interpretation

The chosen-answer supervised control produced the strongest measured holdout result: 52.73%, or +8.07 percentage points over the starting SFT. Its completed public score is 43.46%, a -0.03-point change over SFT (paired 95% CI [-0.86, +0.80]). Independent training seeds remain unevaluated. DPO's small and inconsistent benefit is retained as a finding, not promoted as a general improvement.

[Verify archived outcomes on CPU](../reproduce.md#2-verify-the-archived-headline-scores) · [Reliability and pending experiments](../reliability.md)

## Training comparison

The frozen SFT model supplied the errors for 511 preference pairs. For each selected pair, the model answered the prompt incorrectly and assigned the wrong answer a higher sequence log probability under the training encoding. The longer answer could contain at most 1.5 times as many tokens as the shorter answer.

Standard DPO learned from both answers. The supervised control learned from the correct answers alone. Both had the same sample order, learning-rate grid, and maximum update budget. Development-set selection chose DPO at step 8 with a learning rate of 0.00002 and the control at step 32 with a learning rate of 0.00008.

### What the supervised control means

The **correct-answer-only supervised control** (also called *chosen-only SFT continuation*, recorded as `chosen` in the code and metrics) continues training from the existing SFT adapter. It maximizes the likelihood of the verified correct completion in each of the same 511 preference pairs used by DPO.

| Experimental arm | Starting point | Additional training |
| --- | --- | --- |
| Starting SFT (`sft`) | Selected SFT checkpoint | Retain the checkpoint as the baseline |
| Supervised control (`chosen`) | The same SFT checkpoint | Learn the correct completions with a supervised likelihood objective |
| Standard DPO (`dpo`) | The same SFT checkpoint | Learn from chosen/rejected pairs using the frozen SFT reference scores |

For an illustrative prompt `2 + 3 = ?`, with chosen answer `5` and rejected answer `6`, the supervised control trains on `5`. DPO uses both answers to increase the preference for `5` over `6` relative to the reference model.

The control tests whether preference optimization adds value beyond continued supervised learning on the same correct answers. The shared learning-rate grid and maximum update budget bound the comparison; development selection can choose different learning rates and update counts for the two branches. The control's 52.73% holdout and 43.46% public scores belong to this additional supervised-training branch.

**中文说明：**监督对照组是在已有 SFT 模型上，只用这些偏好数据中的正确答案继续进行监督微调的比较分支。设置它是为了判断 DPO 相对于继续用正确答案训练，是否带来了额外收益。两条分支从同一个 SFT 检查点出发，采用相同的学习率候选范围和最大训练预算，分别在开发集上选择最终检查点。

## Results

| Four-task mean accuracy | SFT | DPO | Correct-answer-only control | DPO minus SFT, paired 95% CI |
| --- | ---: | ---: | ---: | --- |
| New holdout, 768 prompts | 44.66% | 45.57% | 52.73% | +0.91 percentage points [+0.13, +1.82] |
| Public suite, 13,680 prompts | 43.49% | 43.64% | 43.46% | +0.15 percentage points [−0.35, +0.66] |

On the holdout, DPO gained two net correct answers on PIQA and five on SVAMP. HellaSwag and the custom instruction task had zero net change. The gain fell below the prespecified one-point target, and the adjusted one-sided lower bound was zero. The supervised control exceeded DPO by 7.16 points (paired 95% CI +5.08 to +9.24).

Answer extraction accounted for a substantial difference between the branches. Among the 192 SVAMP prompts, the scorer could not extract a unique valid number from 109 SFT responses, 102 DPO responses, and 29 control responses. These counts identify a formatting difference. Arithmetic correctness is assessed separately by comparing the extracted number to the reference.

On the public suite, DPO changed accuracy by −0.27 points on PIQA, +0.06 on HellaSwag, +0.74 on strict IFEval, and +0.08 on GSM8K. SFT and DPO were evaluated on the same RTX 3060 after their weights were locked. The intervals describe variation across prompts for this seed and these checkpoints. [Per-task gains, losses, intervals, and weight hashes](metrics.json)

## Completed public control evaluation

On the full public suite, the control scored 43.46%: -0.03 percentage points versus SFT (paired 95% CI [-0.86, +0.80]) and -0.18 versus DPO (95% CI [-1.02, +0.65]). The paired interval does not establish a positive gain for these fixed checkpoints. All three arms used their preselected locked checkpoints and identical task panels/scoring settings on the RTX 3060. Existing SFT/DPO predictions were reused after their identities, scores and intervals were rechecked; only the missing control predictions were newly generated. These intervals describe question-sampling variation conditional on training seed 42; independent training-seed variation remains unmeasured.

| Public task | Prompts | SFT | DPO | Correct-answer-only control | Control minus SFT |
| --- | ---: | ---: | ---: | ---: | ---: |
| PIQA | 1,838 | 69.97% | 69.70% | 69.70% | -0.27 pp |
| HellaSwag | 10,042 | 52.29% | 52.35% | 51.94% | -0.35 pp |
| IFEval (strict) | 541 | 19.78% | 20.52% | 19.41% | -0.37 pp |
| GSM8K | 1,259 | 31.93% | 32.01% | 32.80% | +0.87 pp |

Task sizes differ; the headline is the equally weighted mean of the four task accuracies, not pooled prompt accuracy. The control was selected on development data before this public run; it was not retrained or selected using the new scores. [Runtime and score receipt](metrics.json) records the evaluation source revision, config digest, device and software version.

### Generation-budget diagnostics

| Saved truncation flags | SFT | DPO | Correct-answer-only control |
| --- | ---: | ---: | ---: |
| IFEval | 40/541 | 40/541 | 37/541 |
| GSM8K | 22/1259 | 23/1259 | 14/1259 |

These flags are aggregated from the original local prediction records under the unchanged generation budgets (1,280 new tokens for IFEval, 384 for GSM8K). They identify generations that reached the effective token limit without EOS; they are not a separate correctness score or a causal explanation of every error. The compact outcome archive retains correctness decisions; it does not contain responses or truncation flags, so offline outcome verification does not independently verify this diagnostic.

## Interpreting the holdout/public gap

The public run did not confirm the holdout control gain. The control slightly improved GSM8K while the other three public task scores fell relative to SFT. The holdout used SVAMP and a custom five-skill instruction task; the public suite used GSM8K and strict IFEval. These are different question distributions and verifiers, so the +8.07-point holdout gain should not be presented as an improvement on general educational tasks. The measurements do not isolate whether task-specific adaptation, question difficulty, formatting, truncation or training-seed variability caused the gap. A newly sealed, task-matched evaluation and independent training seeds are needed to distinguish those explanations.

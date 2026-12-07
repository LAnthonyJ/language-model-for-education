# Experiment stability and judge reliability

## Current status

The controlled hard-pair results are based on training seed 42. Paired bootstrap intervals describe sampling variation across questions conditional on these fixed checkpoints. Increasing bootstrap draws does not measure variation across independent training runs.

On the full public suite, the control scored 43.46%: -0.03 percentage points versus SFT (paired 95% CI [-0.86, +0.80]) and -0.18 versus DPO (95% CI [-1.02, +0.65]). The paired interval does not establish a positive gain for these fixed checkpoints. All three arms used their preselected locked checkpoints and identical task panels/scoring settings on the RTX 3060. Existing SFT/DPO predictions were reused after their identities, scores and intervals were rechecked; only the missing control predictions were newly generated. These intervals describe question-sampling variation conditional on training seed 42; independent training-seed variation remains unmeasured.

## Follow-up training protocol

Run independent end-to-end trials with seeds 42, 43 and 44, including the starting SFT stage and both continuation branches. Freeze task splits, overlap rules, hyperparameter grid and checkpoint-selection criteria before rerunning. Each seed needs its own starting SFT adapter, reference scores, predictions, output directory and weight lock. Merely changing the continuation seed on the same starting adapter measures a narrower source of variation and must be labeled that way.

Use development data for checkpoint selection. The existing holdout has already been inspected, so further tuning on its findings requires a newly sealed confirmatory set. For each seed, report per-task accuracy, format failures, truncation, elapsed GPU time and memory use. Report individual-seed values, mean and standard deviation; retain item-level paired intervals as a separate quantity. No multi-seed results are claimed in the current release.

## Observed judge limitations in local educational studies

These observations come from local exploratory reports, not the published four-task accuracy suite:

- In the 100-question study, the assistant and DPO returned identical text on 97 questions; independent grades differed on 13 of those identical-answer pairs. The overall raw assistant-minus-DPO grade difference was +0.12/10, with interval [-0.05,+0.35]. Tool intervention and judging variability must be analyzed separately.
- In the 80-question training-aligned study, the raw SFT-minus-Base grade difference was +1.30/10, with interval [+0.54,+2.05]. Assigning zero difference to identical-text pairs gave +1.25 [+0.49,+2.00]. DPO-minus-SFT changed from -0.28 [-0.78,+0.19] to -0.07 [-0.50,+0.31] under that sensitivity analysis.
- In one duration-conversion example, the judge gave 10/10 to both the correct 77-minute answer and the incorrect 117-minute answer. Objective correctness therefore needs a separate measure.

Each answer received one judgment. Sensitivity analysis on identical text is useful, but it does not substitute for repeated judging or human agreement measurement. The 80-question results also combine multiple-choice selection and generated responses; they are not a single open-ended tutoring score. These local studies need coordinated publication of their protocols, questions, responses and grades before they become publicly auditable evidence.

## Judge audit protocol

1. Freeze provider model identity, fingerprint, rubric, generation settings and anonymous item order. Retain raw judgments, including errors and retries.
2. For a fixed audit subset, repeat each judgment at least three times using the same answer. Include identical-answer controls and report score range, disagreement rate and comparison sensitivity.
3. Independently check objective tasks using answer keys or isolated executable tests. Record correct/incorrect pairs the judge ranks in the wrong direction.
4. Use blind human review for a subject-balanced subset, with a fixed rubric and adjudicated disagreements. This is a future audit until actual completed ratings exist.
5. Report raw comparisons and prespecified sensitivity analyses side by side. Keep parsing failures, serving failures and incorrect answers separate.

Repeated live judge calls incur API cost and are not part of offline score verification. No repeated-judge or human-review findings are filled in by prediction or estimation.

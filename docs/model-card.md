# Model scope and educational use

This repository studies how a 0.5B-parameter language model follows constrained English instructions and answers verifiable questions after supervised and preference training. It also implements and tests Transformer, LoRA, decoding and scoring components.

## What the evidence supports

| Result | Interpretation | Boundary |
| --- | --- | --- |
| Correct-answer-only continuation: 52.73% versus starting SFT 44.66% on the four-task holdout | An observed +8.07 percentage-point gain for this supervised control | One training seed; this holdout uses different task distributions from the public suite |
| Public control: 43.46% versus SFT 43.49% | Observed -0.03-point change, paired 95% CI [-0.86, +0.80] | Fixed seed 42 and selected checkpoints; not a general tutoring assessment |
| DPO: 45.57% versus SFT 44.66% on that holdout | An observed +0.91-point change | Below the predeclared one-point target; not evidence of consistent DPO improvement |
| Public-suite DPO change: +0.15 points, 95% interval [-0.35,+0.66] | The public comparison did not establish a positive gain | Conditional on the selected checkpoints and scoring protocol |
| Tested attention, adapter merging and decoding invariants | The selected software behaviors work on the checked examples | Unit tests do not establish educational answer quality |

Source: [controlled experiment](hard-pairs-v3-results/README.md), [machine-readable metrics](hard-pairs-v3-results/metrics.json), [offline outcome verification](reproduce.md).

## Intended use

- Study small-model adaptation, verifiable task evaluation and failure analysis.
- Explore constrained English instruction formats, practical-reasoning choices and arithmetic word problems under each report's stated protocol.
- Inspect code, tests and measured results for research and teaching about model implementation.

Educational relevance comes from controlled task adaptation and analysis of answer reliability. A public benchmark average does not establish effectiveness as a classroom tutor. Multiple-choice likelihood measurements test selection among supplied answers, not the ability to independently generate a correct explanation.

## Limitations and their causes

| Limitation | Evidence or implementation reason | What would establish a broader claim |
| --- | --- | --- |
| General tutoring ability is not established | The formal suite is a small set of task families; its custom instruction task is not an education-wide assessment | Independently reviewed, subject-balanced unseen questions and open-ended responses |
| Improvement is task- and training-dependent | The supervised control and DPO produce different gains; some task scores regress | Independent training seeds and a separately sealed task-balanced educational evaluation |
| Format success differs from reasoning correctness | Answer extraction and tokenization affect measured success; correct formatting does not guarantee correct reasoning | Separate correctness, formatting, truncation and explanation checks |
| Language-model judging has measurement error | Current exploratory records include different grades for identical answers and a wrongly endorsed arithmetic conversion | Frozen judge settings, repeated grading, objective checks and blind human review |
| Tool-assisted behavior has narrow coverage | Local five-subject experiments retain identical DPO/assistant text for 97 of 100 prompts | Measured routing coverage, counterfactual tool-off controls and a new sealed evaluation |
| Chinese, long context and multi-turn teaching are unverified | The described evaluations do not establish these capabilities | Dedicated datasets and protocols for each use case |

The local educational studies are exploratory work until their inputs, code, grades and reports are reviewed and published together. They must not be merged numerically with the four-task public/holdout results. See [measurement reliability](reliability.md) for concrete audit observations and open experiments.

## Deployment status

Research prototype. The repository does not establish reliability for autonomous grading, unsupervised student instruction or high-stakes educational decisions. Teachers and learners would need independent answer verification. CPU component checks, archived-score verification and GPU checkpoint evaluation are separate validation levels.

# Research ownership and engineering contributions

## Owner-confirmed responsibilities

The repository owner, 张航源 (GitHub: LAnthonyJ), confirmed on 2026-12-07 that they completed the data processing, training design, experimental execution, error analysis and system design, in addition to the five original coursework implementations.

| Responsibility | Concrete work represented in the repository | Evidence entry point |
| --- | --- | --- |
| NLP implementation | Transformer components, low-rank adapters, decoding and mathematical answer evaluation | `coursework/`, `src/nlp_course/`, regression tests |
| Data processing and audits | Instruction/preference preparation, completion-boundary repair, overlap exclusion and hard-negative selection | `progression_audit.py`, `progression_v2_data.py`, `hard_pairs.py` |
| Training design | Starting SFT checkpoint, standard DPO and chosen-answer-only supervised control, shared selection budget | `configs/hard-pairs-v3.json`, controlled experiment report |
| Experimental execution | Fixed checkpoint selection, paired holdout/public comparisons and archived results | `docs/hard-pairs-v3-results/` |
| Error analysis | Tokenization failures, formatting versus correctness, judge disagreement and tool intervention coverage | Audit reports and local educational studies |
| System design | Educational task adaptation and verification-assisted prototype experiments | Component interfaces and local assistant experiments |

This table records the owner's account of research responsibility; it is not an independent authorship audit. Local assistant experiments and their code are still pending coordinated publication. Original research responsibility does not imply inventing Transformer, LoRA, DPO or the upstream models and datasets.

## Assistance and source attribution

AI assistance has been used in repository preparation, code repairs, regression tests, documentation and review. This support is recorded in the chronological [provenance](provenance.md). The present update adds result aggregation checks and clearer reproducibility/scope documentation with AI assistance. It does not rewrite those historical records as unaided work.

Upstream Qwen checkpoints, software libraries, benchmark tasks and data retain their original authorship and license terms. The custom PyTorch LoRA component and the PEFT adapters used in checkpoint experiments are distinct implementations; passing component tests does not validate a full training run.

## Explaining the project in an application or interview

Describe the research question, the implementation decisions you can explain, the controlled measurements and the limitations. Keep the supervised control's observed holdout gain alongside the weaker DPO result. Link to exact configurations and evidence rather than attributing every repository artifact to a single undifferentiated claim of original invention.

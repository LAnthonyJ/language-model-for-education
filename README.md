# Language Model for Education

[![CPU tests](https://github.com/LAnthonyJ/language-model-for-education/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/LAnthonyJ/language-model-for-education/actions/workflows/tests.yml)

A small-model research project on **verifiable English educational task adaptation**: implement NLP components, audit training data and tokenization, and compare supervised and preference-based updates on Qwen2.5-0.5B.

[Model scope and limitations](docs/model-card.md) · [Run / verify / reproduce](docs/reproduce.md) · [Measurement reliability](docs/reliability.md) · [My contributions](docs/contributions.md)

## Main finding: holdout gains did not carry over to the public suite

The correct-answer-only continuation improved four-task holdout accuracy from **44.66% to 52.73% (+8.07 percentage points)**, but reached **43.46%** on the public suite versus SFT **43.49%** (-0.03 points; paired 95% CI [-0.86, +0.80]). This public run did not establish a transferable gain. Standard DPO reached **45.57%** on the holdout and **43.64%** publicly. Both continuations started from the same SFT checkpoint and used the same learning-rate grid and maximum update budget; checkpoints were selected on development data before final evaluation.

| Four-task macro accuracy | Starting SFT | Standard DPO | Correct-answer-only control |
| --- | ---: | ---: | ---: |
| New holdout · 768 prompts | 44.66% | 45.57% | **52.73%** |
| Public suite · 13,680 prompts | 43.49% | 43.64% | **43.46%** |

The **supervised control** is a further SFT continuation that learns only the correct (`chosen`) answers from the same preference pairs used by DPO. Both continuations start from the same SFT checkpoint. This comparison tests whether DPO adds value beyond further supervised learning on those answers. [Three-arm setup and example](docs/hard-pairs-v3-results/README.md#what-the-supervised-control-means)

DPO's holdout gain was below the prespecified one-point target. Its public-suite change was +0.15 points with paired 95% interval [-0.35,+0.66]. The supervised control's public change was -0.03 points with paired 95% interval [-0.86, +0.80]. This is one training seed (42); independent-seed stability remains unmeasured. [Controlled comparison](docs/hard-pairs-v3-results/README.md) · [Published metrics](docs/hard-pairs-v3-results/metrics.json) · [Offline verification](docs/reproduce.md#2-verify-the-archived-headline-scores)

The four-task mean covers practical reasoning, activity continuation, structured instructions and arithmetic. It measures task performance under the recorded protocols. General classroom tutoring, Chinese, multi-turn teaching and long-context use need separate evaluation. [Capability boundaries and their causes](docs/model-card.md)

## Verify the result without a GPU or judge API

After installation, recompute all published task/macro accuracies and DPO paired gain/loss counts from 43,344 archived scorer decisions:

```sh
python -m nlp_course.evidence --data-dir docs/hard-pairs-v3-results
```

This checks saved outcomes and hashes; independent answer rescoring and full training reproduction are separate steps. [Three reproduction levels and missing assets](docs/reproduce.md)

## Can a future token change an earlier output?

After [installing the package](#run-locally), run this example in Python. It changes only the last token in a four-token sequence and compares the first three attention outputs.

```python
import torch
from nlp_course.transformer import MultiHeadAttention, causal_mask

torch.manual_seed(42)
attention = MultiHeadAttention(embed_dim=8, num_heads=2, dropout=0).eval()
tokens = torch.randn(1, 4, 8)  # one sequence, four tokens, eight features
changed = tokens.clone()
changed[:, -1] += 10

with torch.no_grad():
    mask = causal_mask(4)
    before = attention(tokens, tokens, tokens, mask)
    after = attention(changed, changed, changed, mask)

torch.testing.assert_close(before[:, :3], after[:, :3])
print((before[:, :3] - after[:, :3]).abs().max().item())  # 0.0
```

Try replacing `mask = causal_mask(4)` with `mask = None` and rerun the example. The assertion fails because earlier positions can now attend to the changed token. [Attention implementation](src/nlp_course/transformer.py) · [Mask regression tests](tests/test_components.py)

## Read the implementations

| Question | Source | Evidence |
| --- | --- | --- |
| How do causal and padding masks affect attention? | [Transformer](src/nlp_course/transformer.py) | [Mask, gradient, and layer-independence tests](tests/test_components.py) |
| Can a trained LoRA update be merged into the base weight? | [LoRA layers and injection](src/nlp_course/lora.py) | [Measured merge error](docs/figures/lora-merge.png) · [Shared-module tests](tests/test_precision_and_aliases.py) |
| Which tokens survive top-k, top-p, or relative min-p sampling? | [Decoding sampler](src/nlp_course/decoding.py) | [Candidate distributions](docs/figures/decoding.png) · [API and examples](docs/api.md#decoding) |
| How are wrong or unparseable answers counted? | [Answer scoring](src/nlp_course/evaluation.py) | [Input fixture](examples/toy_predictions.jsonl) · [Per-answer results](docs/validation/toy-evaluation.json) |

## Run locally

From the repository root, use a Python 3.10+ virtual environment. These commands install the tested CPU build of PyTorch and run the offline examples.

```sh
python -m pip install -r requirements-cpu.txt --index-url https://download.pytorch.org/whl/cpu
python -m pip install --no-deps -e .
python examples/cpu_demo.py
python -m nlp_course.evaluation examples/toy_predictions.jsonl --output outputs/toy-report.json
python -m unittest discover -s tests -v
```

The CPU demo runs one Transformer backward pass and 80 LoRA optimizer steps on synthetic data. The four-answer scoring fixture produces two correct answers and one invalid output. The Qwen experiments use separate GPU runs and archived training inputs. [CPU demo source](src/nlp_course/demo.py) · [Recorded output](docs/validation/cpu-demo.json) · [GPU reproduction guide](docs/hard-pairs-v3.md)

## Project history

The [coursework archive](coursework/) contains the five original submissions. Research responsibilities and owner-confirmed contributions are documented in [contributions](docs/contributions.md); repository engineering, review and documentation also used AI assistance. Earlier experiments document how code and math scoring were repaired and how six Qwen checkpoints compared on public small-model benchmarks. [Provenance](docs/provenance.md) · [Scoring repairs](docs/repair-results/README.md) · [Public benchmark study](docs/smollm2-results/README.md)

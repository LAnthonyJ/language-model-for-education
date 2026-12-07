# Run, verify, or reproduce

Choose the level of evidence you need. The first two paths require no GPU, model downloads or judge API key. Dependency installation can require network access.

## 1. Run the CPU components

From a fresh clone:

```sh
git clone https://github.com/LAnthonyJ/language-model-for-education.git
cd language-model-for-education
python -m venv .venv
```

Activate with `source .venv/bin/activate` on Linux or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Then:

```sh
python -m pip install -r requirements-cpu.txt --index-url https://download.pytorch.org/whl/cpu
python -m pip install --no-deps -e .
python examples/cpu_demo.py
python -m unittest discover -s tests -p test_evidence.py -v
```

## 2. Verify the archived headline scores

```sh
python -m nlp_course.evidence --data-dir docs/hard-pairs-v3-results
```

This checks archive and metrics SHA-256 values, question IDs, task membership, boolean outcomes, arm alignment, every published task/macro accuracy and the DPO-versus-SFT paired gain/loss counts. It includes all three arms on both the holdout and public suite. It returns a nonzero exit status on an inconsistency.

The compressed archive contains 43,344 saved scorer decisions. These records reproduce aggregation; they do not independently prove answer correctness or reproduce confidence intervals. Answer-level rescoring needs original responses, references and the exact scorer. A checksum detects changes against this receipt, not independent scientific validity.

The archive includes the completed supervised-control public run on the same 13,680 prompts as SFT and DPO. Each arm also has 768 holdout decisions; 3 × (13,680 + 768) = 43,344 archived decisions.

## 3. Reproduce GPU training and model evaluation

Use a separate environment. The pinned dependencies are [training](../requirements-training.txt) and [historical evaluation](../requirements-smollm2.txt); these are different environments and should not be combined casually. The code currently also needs historical input/adapter directories named in [the configuration](../configs/hard-pairs-v3.json).

| Required asset | Where specified | Availability |
| --- | --- | --- |
| Qwen Base | model ID and pinned revision in config | Downloadable upstream; set `PROGRESSION_BASE` to its local snapshot |
| Starting SFT adapter | `returned` directory, `sft/step-64` | Local historical artifact; weight checksum is in the published metrics |
| Earlier panels and banks | `prior_inputs`, `local_v2` | Local historical artifacts needed for overlap exclusion and public panels |
| Source task assets | `gsm_train`, `gsm_test`, `hellaswag_train`, public config | Existing preparation chain; retain revisions and hashes |
| Selected DPO/control adapters | `outputs/hard-pairs-v3/weights-lock.json` | Local locked weights; published hashes do not supply the weight files |

**A fresh clone alone is not yet sufficient for end-to-end GPU reproduction.** Publicly distributing adapters and providing a complete historical-input restoration recipe remain release requirements. Until then, do not describe this path as one-command reproducibility.

The completed public-control run used Python 3.13.7, PyTorch 2.9.0+cu128 and Transformers 5.9.0 with the pinned local IFEval scoring support. Its full package versions and scorer checksums are recorded in `public_control_runtime.environment` in [metrics](hard-pairs-v3-results/metrics.json).

After restoring those assets, follow [the detailed procedure](hard-pairs-v3.md). The public command now evaluates the chosen-only supervised control as well as SFT and DPO:

```sh
python -m nlp_course.hard_pairs public --config configs/hard-pairs-v3.json --public-arms sft dpo chosen
```

It uses the existing weight lock and verifies adapter hashes. Existing prediction caches can be reused by the underlying runner. Results are written only after all requested arms finish. `--public-arms sft dpo` retains the earlier two-arm comparison when explicitly requested. When extending an existing frozen two-arm `public/results.json`, the runner checks that the baseline is unchanged and writes `public/results-with-control.json`; it retains the original receipt. The published archive now includes this completed three-arm run. Re-execution still consumes GPU time.

## Publication checklist

- Record download locations and checksums for redistributable adapter/input artifacts.
- Test the restoration instructions on a clean machine rather than only the research workstation.
- Evaluate new sealed educational tasks before extending the public-benchmark findings to general tutoring.
- Report independent training-seed variation separately from item-bootstrap uncertainty.

See [reliability](reliability.md) and [research ownership](contributions.md) for the remaining validation and attribution boundaries.

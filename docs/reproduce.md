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

This checks archive and metrics SHA-256 values, question IDs, task membership, boolean outcomes, arm alignment, every published task/macro accuracy and the DPO-versus-SFT paired gain/loss counts. It includes all three holdout arms and the two completed public arms. It returns a nonzero exit status on an inconsistency.

The compressed archive contains 29,664 saved scorer decisions. These records reproduce aggregation; they do not independently prove answer correctness or reproduce confidence intervals. Answer-level rescoring needs original responses, references and the exact scorer. A checksum detects changes against this receipt, not independent scientific validity.

The supervised control has no completed public-suite result in this archive. The verifier reports only available arms and does not fill that gap with an estimate.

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

After restoring those assets, follow [the detailed procedure](hard-pairs-v3.md). The public command now evaluates the chosen-only supervised control as well as SFT and DPO:

```sh
python -m nlp_course.hard_pairs public --config configs/hard-pairs-v3.json --public-arms sft dpo chosen
```

It uses the existing weight lock and verifies adapter hashes. Existing prediction caches can be reused by the underlying runner. Results are written only after all requested arms finish. `--public-arms sft dpo` retains the earlier two-arm comparison when explicitly requested. Running these commands consumes GPU time; the archived results do not imply this new three-arm public run has completed.

## Publication checklist

- Record download locations and checksums for redistributable adapter/input artifacts.
- Test the restoration instructions on a clean machine rather than only the research workstation.
- Complete the three-arm public evaluation before claiming that the supervised gain generalizes to the public suite.
- Report independent training-seed variation separately from item-bootstrap uncertainty.

See [reliability](reliability.md) and [research ownership](contributions.md) for the remaining validation and attribution boundaries.

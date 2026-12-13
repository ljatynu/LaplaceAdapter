# LaplaceAdapter

Implementation of *LaplaceAdapter: Laplace-based Bayesian Fine-tuning for Vision-Language Models*.

LaplaceAdapter (LA) models uncertainty in fitted CLIP class prototypes with a local Gaussian. Both encoders remain frozen. Linearization allows Jacobian reuse across draws, while Monte Carlo sampling adds inference cost (Table 6).

## Main results

The main comparison covers 11 datasets, two CLIP backbones, six shot settings (1, 2, 4, 8, 16 and 32), three support seeds and nine methods.

**Complete configurations (Table 1).** LA uses a temperature selected on the training support set (P2). The baselines use unit prediction temperature (T1). LA achieves accuracy close to CLAP. The table shows macro expected calibration error (ECE). Lower values indicate better calibration.

| Method and temperature | RN50 | ViT-B/16 |
| --- | ---: | ---: |
| LA · P2 | 2.320% | 2.313% |
| BayesAdapter (BA) · T1 | 4.169% | 3.863% |
| CLAP · T1 | 6.539% | 5.288% |

**Common temperature-selection rule (Table 3).** Under P3, each method and backbone selects its own temperature by minimizing 10-bin ECE on the original training support images over the same candidate grid. LA has lower macro ECE than both BA and CLAP on both backbones. The reductions below are in percentage points.

| P3 comparison | RN50 | ViT-B/16 |
| --- | ---: | ---: |
| BA ECE − LA ECE | 4.47 | 3.58 |
| CLAP ECE − LA ECE | 0.29 | 0.48 |

The calibration advantage depends on temperature selection. In the separate CIFAR-10 out-of-distribution experiment with RN50 at T1, LA and CLAP have nearly identical MSP AUROC (Table 5).

## Installation

```bash
cd code
python -m pip install -e .
python -m laplace_portable doctor
```

Optional encoder and analysis dependencies are available via `.[encoders,analysis]`. For OpenAI CLIP, use the [included implementation](clip/) or its pinned upstream version.

## Temperature protocols (Supplementary Section A.7)

| Protocol | How the prediction temperature is set | Use in the paper |
| --- | --- | --- |
| T1 | Fix the temperature at 1 for every method and backbone. | Reference setting for the baselines in Table 1 and the unit-temperature comparisons. |
| P2 | For each dataset, shot setting and support seed, select one temperature for LA on RN50. In the matched comparison, all methods share this value on both backbones. | LA in Table 1 and the shared-temperature comparison. Table A.3 lists the [recorded values](code/configs/P2_completed_evaluation_temperatures.csv). |
| P3 | Each method and backbone selects its own temperature for each dataset, shot setting and support seed, using the same selection rule. | Common-rule comparison in Table 3. Table A.4 lists the selected temperatures. |

Both searches minimize 10-bin equal-width ECE on the training support set. P2 uses the training pipeline's preprocessing and augmentation with temperatures from 0.60 to 1.30 in steps of 0.05. The recorded values can be reused for evaluation. Incomplete original search logs limit reconstruction of individual P2 searches.

P3 uses the original, unaugmented support images and tests 0.05 to 1.50 in steps of 0.05, plus 2, 3, 5 and 10. The fitted model and any posterior draws stay fixed across candidates. Ties within 10⁻¹² ECE percentage points favor the temperature closest to 1, then the smaller value.

## Evaluation

From `code/`, preview the [T1](code/configs/portable/evaluate_T1.example.json) and [P2](code/configs/portable/evaluate_P2.example.json) examples and check all 396 P2 entries. These commands do not run inference.

```bash
python -m laplace_portable plan --config configs/portable/evaluate_T1.example.json
python -m laplace_portable.check_p2
python -m laplace_portable plan --config configs/portable/evaluate_P2.example.json
```

- **T1** uses `main_T1` with `temperature` set to 1.
- **P2** uses `historical_shared` for RN50 and `explicit_RN50_transfer` for ViT-B/16. Set `paths.p2_csv` to the published CSV and `temperature` to the matching value.
- **P3** uses the [support-set selection routine](code/revision_benchmark_v3/support_temperature.py). Model-level selection requires the original verified protocol record in addition to the public code. Run the `support_temperature_select` phase with `--support-addon` for the original support features. In the `evaluate` phase, use `--temperature-condition train_support_selected` and pass the resulting selection record via `--temperature-selection-receipt`.

The [evaluation script](code/revision_benchmark_v3/run_formal.py) requires a matching checkpoint, fitting code, feature bank and input metadata. For the portable examples, set `output` to the fitted run directory. Paths are relative to the configuration file. Enable prediction in the local execution policy, then run `python -m laplace_portable run --config YOUR_CONFIG.json --execute`.

## Code and data

- [Experimental settings and support seeds](code/configs/completed_classification_matrix.json) · [Baseline implementations and profiles](code/revision_benchmark_v3/) · [Prompt templates](code/configs/text_templates.json)
- [Dataset splits](code/data_splits/) · [Split and index generation](code/revision_benchmark_v3/ood_data.py) · [Aggregation and plotting scripts](code/analysis/)
- Caltech101 follows the BayesAdapter sampling rule without replacement. Flowers102 keeps the original split and uses up to 32 training images per class at 32 shots. Neither dataset draws extra samples from the test set.
- Obtain images and pretrained weights from their original sources. Analysis scripts take local experiment results as inputs.
- [Baseline sources and versions](code/provenance/THIRD_PARTY_SOURCES.txt) lists the original CLAP, BayesAdapter, Tip-Adapter, TaskRes, CrossModal and LP++ repositories. See each project for its applicable terms and notices.

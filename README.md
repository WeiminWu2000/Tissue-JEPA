# Tissue-JEPA

**Can a model identify a cortical layer when the RNA at the center is missing?** We give it a stained tissue image and RNA from the six immediately adjacent Visium spots. It predicts one of six cortical layers or white matter.

[Research note](https://weiminwu2000.github.io/blog/tissue-jepa.html) · [Scores by section](evidence/scores.csv) · [Confusion matrices](evidence/scores.json)

![Illustration of a hidden RNA measurement and six neighbors](evidence/method.png)

## What we found

On 3,110 masked centers from donor Br8100, Tissue-JEPA averaged **71.636% macro-F1**. It gained 1.638 percentage points over matched supervised training. Shuffling the training targets recovered most of that difference. Correct pairing added only 0.078 points on average and lost to shuffling for seed 73.

| Seed | Supervised B | Shuffled targets S | Tissue-JEPA C | C − B (points) |
|---|---:|---:|---:|---:|
| 17 | 69.747 | 71.576 | 71.713 | +1.966 |
| 42 | 70.260 | 71.392 | 71.658 | +1.399 |
| 73 | 69.988 | 71.708 | 71.537 | +1.550 |
| Mean | 69.998 | 71.559 | 71.636 | +1.638 |

![Macro-F1 by training seed and reference classifier](evidence/results.svg)

Each C run exceeded the strongest of 55 earlier local configurations (71.471%) and the fixed classifier with the same two gene panels (71.503%). Compared with the latter, C changed just 26, 28 and 26 predictions across seeds. These are local comparisons. They do not establish a ranking of published methods.

**Exploratory evaluation.** Earlier results from this donor informed the follow-up design. The four sections share a donor and some neighboring spots. OmiCLIP's [ST-bank source list](https://github.com/GuangyuWangLab2021/Loki) includes the Maynard study. Exact section overlap is unknown. The output measures agreement with annotations, which may themselves use morphology and marker expression. No independent replication is claimed.

## Verify the numbers

With Python 3.10 and NumPy installed, run the following commands from the repository root. No network, GPU or patient-level files are needed.

```bash
make verify
python figures.py
```

The verifier recomputes each supported-class macro-F1 from 325 confusion matrices and checks that the four sections sum to the pooled counts. The figure script writes the SVG and CSV from these same matrices. The conceptual illustration was generated with GPT Image.

## Reproduce from source

Use a fresh checkout on Linux with a CUDA GPU supporting bfloat16, Rscript, curl, GNU Make and sha256sum. The experiment used an A100. Allow space for the 7.66 GB checkpoint, tissue images, expression matrix, visual cache and optimizer states.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
CUDA_VISIBLE_DEVICES=0 make reproduce
```

The download script checks pinned SHA256 values. If the Loki tutorial archive does not support byte ranges on your network, extract only `housekeeping_genes.csv` from the [official tutorial data](https://drive.google.com/file/d/1aPK1nItsOEPxTihUAKMig-vLY-DMMIce/view) into `raw/` and rerun. No pretrained weights, tissue images, raw RNA, individual labels or per-spot predictions are distributed here.

| Target | Action |
|---|---|
| `make data` | Fetch and export the 12 sections, construct masks and create separate context and training teacher stores. |
| `make cache` | Verify both OmiCLIP towers and cache frozen prefixes, neighbor features and training-only targets. |
| `make train` | Fit the cross-fitted classifier and nine matched visual-tail models. |
| `make predict` | Screen gene panels, train the final classifiers and freeze probabilities before scoring. |
| `make controls` | Fit the 55 local classifiers on training data. |
| `make reproduce` | Complete all stages and write fresh results to `results/scores.json`. |

Stages reuse local outputs and training can resume from an epoch boundary. Use a fresh worktree for a changed experiment. GPU kernels and numerical libraries can affect exact scores. The checked-in `evidence/` records come from the original runs and are separate from new runs.

## Experimental design

- **Split.** Six training sections (5,413 centers) and two validation sections (1,874) come from Br5292 and Br5595. Sections 151673–151676 from Br8100 supply 3,110 test centers. Deterministic nonadjacent masks precede label access. All masked centers are excluded from context. The center H&E crop stays visible.
- **Training.** The last OmiCLIP visual block, final normalization and projection receive gradients. The frozen gene tower embeds each observed neighbor. A 256-dimensional fusion layer combines the visual vector, averaged neighbor embedding and pooled counts. Its classifier learns a correction to predictions made by leaving each training section out of a logistic fit. Validation uses all six training sections for this fit.
- **Auxiliary task.** C predicts a section-centered frozen center RNA vector during training. S uses a fixed derangement within each section. B omits the auxiliary loss. C and S use a cosine loss weight of 32. All arms share initialization, minibatch order and 1,020 AdamW updates across 12 epochs. The earliest validation peak selects each checkpoint. The auxiliary predictor is discarded. See [training records](evidence/training.json).
- **Readout.** A [development-only transfer screen](evidence/screen.json) selected 2,048 genes by within-section layer contrasts. We combined them with the original 2,048 variance-selected genes, frozen image and RNA features, and the learned vector. Its scale of 0.1 maximized the average [validation score](evidence/validation.json) across B and C. The L2/L3 classifier trains only on sections containing both layers. The fixed comparator drops the learned vector.
- **Controls.** The 55 configurations include nearest neighbors, logistic, ordinal and conditional readouts, ridge, RBF support vector machines and extremely randomized trees. Each uses the same centers and no center RNA at inference.

## Sources and terms

[Maynard et al.](https://doi.org/10.1038/s41593-020-00787-0) · [spatialLIBD](https://research.libd.org/spatialLIBD/articles/spatialLIBD.html) · [OmiCLIP and Loki](https://doi.org/10.1038/s41592-025-02707-1) · [Model checkpoint](https://huggingface.co/WangGuangyuLab/Loki/tree/8e08d3a131428feed2341167084d7b15c143a2a7)

Observe the original data permissions and the [Loki authors’ terms](https://github.com/GuangyuWangLab2021/Loki#license-and-terms-of-use), including the noncommercial academic use restriction.

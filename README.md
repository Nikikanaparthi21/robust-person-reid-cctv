# Robust Person Re-Identification and Identity Clustering in CCTV Footage

[![tests](https://img.shields.io/badge/tests-50%20passing-2ea44f)](#quick-start)
![python](https://img.shields.io/badge/python-3.9%2B-3776AB)
![pytorch](https://img.shields.io/badge/PyTorch-OSNet-EE4C2C)
![course](https://img.shields.io/badge/SJSU-DATA%20255-0055A2)

Given one picture of a person, can we find every other time that person appears on other cameras, and group all those appearances into one identity? This project studies whether **tracklet-level embeddings** (one description built from many frames of a walk) beat **single-frame embeddings** in low-quality CCTV footage, and ships a working end-to-end pipeline and review viewer.

**Team:** Nikhil Kanaparthi · Abhijith Reddy · Alaa  |  SJSU DATA 255, Fall 2026

[Pitch video](https://youtu.be/R23U-825GtQ) · [Saved model (Google Drive)](https://drive.google.com/drive/folders/1UZeZlToLaO1odWc9o1uC2ik2W2hiN03E) · [Full results](docs/results.md) · [Home-footage results](docs/home_footage_results.txt) · [Reproducibility guide](docs/reproducibility.md)

---

## Key findings

![Averaging frames raises mAP for every encoder](docs/assets/map_pooling.svg)

1. **Fine-tuning helps most.** Fine-tuning OSNet on MARS train raised mean-pooled mAP from 0.340 to 0.914.
2. **Tracklet averaging helps on top, for every encoder.** Fine-tuned OSNet: mAP 0.825 to 0.914, clusters per person 3.64 to 1.58 (1.0 is ideal).
3. **Plain averaging is hard to beat.** Quality-weighted and attention pooling did not give a consistent improvement; attention is clearly worse at 50% occlusion.
4. **Averaging protects against bad frames.** With 50% of the person hidden, single-frame mAP falls to 0.331 while the tracklet mean keeps 0.789.
5. **Real footage (our own 3-camera setup, 6.5 h):** the right person was ranked first in 52 of 52 cross-camera queries. This is a small first check: only two people cross cameras, and one person accounts for 46 of the 52 queries.

| Encoder · descriptor | Rank-1 | mAP | Cluster F1 | Clusters / person |
|---|---|---|---|---|
| ResNet-50 frozen · frame | 0.372 | 0.157 | 0.235 | 14.18 |
| ResNet-50 frozen · mean | 0.414 | 0.272 | 0.252 | 4.98 |
| OSNet frozen · frame | 0.483 | 0.187 | 0.342 | 10.28 |
| OSNet frozen · mean | 0.579 | 0.340 | 0.241 | 7.08 |
| OSNet fine-tuned · frame | 0.910 | 0.825 | 0.799 | 3.64 |
| **OSNet fine-tuned · mean** | **0.945** | **0.914** | **0.922** | **1.58** |

*MARS 100-identity subset, 145 queries, one seed, our own simplified protocol. The numbers show a trend and are not comparable with published MARS scores. For frozen OSNet, averaging raised retrieval but lowered cluster F1, which is why we report both.* Every table is generated from `results/*/results.csv` by `scripts/make_results_table.py`.

### Robustness (fine-tuned OSNet, mAP)

![Robustness heat map](results/mars_osnet_robustness/robustness_map.png)

Synthetic blur, darkness, low resolution and occlusion applied to the test crops. The more damaged the image, the more tracklet averaging helps. Analysis: [docs/robustness_analysis.md](docs/robustness_analysis.md), [docs/pooling_analysis.md](docs/pooling_analysis.md).

---

## Pipeline

```mermaid
flowchart LR
    A[Video] --> B[1. Detect<br/>Faster R-CNN]
    B --> C[2. Track<br/>ByteTrack-style]
    C --> D[3. Embed<br/>OSNet, 512-d]
    D --> E[4. Pool<br/>tracklet descriptor]
    E --> F[5. Cluster<br/>agglomerative / DBSCAN]
    F --> G[6. Review viewer<br/>human decides]
```

Five pooling descriptors are compared: **frame** (no pooling, baseline), **mean**, **quality-filtered**, **quality-weighted** and **attention** (parameter-free, no learned weights). For real footage we also read the burned-in camera clock with a digit-template reader and restart tracking at clip boundaries, because the cameras record only on motion.

**Fine-tuning recipe:** OSNet x1.0 on MARS train (625 identities, 59,257 images); identity cross-entropy (label smoothing 0.1) plus batch-hard triplet loss (margin 0.3); 16 identities × 4 images per batch; Adam, lr 3e-4, weight decay 5e-4; 10 epochs × 150 batches; 563 identities train and 62 held out to pick the best checkpoint; seed 255. Test identities are never used for training. Log and config: [models/osnet_ft/](models/osnet_ft/).

---

## Repository layout

| Path | Contents |
|---|---|
| `src/cctv_reid/` | Library: detection, tracking, embeddings and pooling, clustering, evaluation, robustness, error analysis, clock reader, video pipeline, demo data |
| `scripts/` | Command-line runs: `finetune_osnet.py`, `run_robustness.py`, `error_analysis.py`, `run_video_pipeline.py`, `eval_video.py`, `build_demo.py`, and more |
| `tests/` | 50 unit tests (no GPU needed) |
| `demo/` | Static review viewer (`index.html`), runs in a browser with no server |
| `results/` | Result tables, error analyses and figures produced by the scripts |
| `docs/` | Results, protocol, analyses, literature surveys, privacy policy, weekly plan |
| `models/osnet_ft/` | Training log and run config (weights are not in git, see below) |
| `configs/` | Dataset and baseline settings |

## Quick start

```bash
make setup && make test        # creates the environment and runs the 50 tests
make mars ZIP=/path/to/bbox_test.zip DEVICE=mps
```

Full guide, including exact commands for each experiment: [docs/reproducibility.md](docs/reproducibility.md). Every experiment writes a `run_config.json` with the dataset, split, seed and thresholds.

## Review viewer (demo)

A static web page for a human reviewer: pick a person, see other appearances ranked by similarity with camera, time and sample frames, mark each as **Possible match** or **Not a match**, and export the decisions as CSV. Open `demo/index.html` in a browser; it falls back to synthetic sample data until you build real data with `scripts/build_demo.py` (see [demo/README.md](demo/README.md)). Thumbnails and footage are never committed.

## Saved model

`models/osnet_ft/best.pth` is about 10 MB, so it is **not stored in git**. It is in the shared Google Drive folder linked at the top of this page. The viewer uses precomputed embeddings, so the demo needs no training.

---

## Team and process

- **Nikhil Kanaparthi:** concept, method and software (baseline pipeline, evaluation, fine-tuning, robustness, video pipeline, viewer), home-footage data and labels, report and slides.
- **Abhijith Reddy:** 15-paper literature survey, detection and tracking baseline, MARS and environment setup, progress and reproducibility documentation.
- **Alaa:** privacy and ethics policy, pooling and robustness write-ups, Windows memory fix, review.
- **Process:** one GitHub Issue per task with an owner, feature branches, a pull request for every change, six one-week sprints in [docs/weekly-plan.md](docs/weekly-plan.md). Rules: [CONTRIBUTING.md](CONTRIBUTING.md).
- **AI assistance:** Claude (Anthropic) helped write code and drafts under our direction. We ran the code and checked the numbers against the saved result files.

## Limitations

- One seed, a 100-identity MARS subset and our own simplified protocol: results show a trend, not a leaderboard score.
- Robustness tests use synthetic degradations, not real camera damage.
- Home footage: only two people cross cameras, our hand-made labels have gaps, and appearances under 10 seconds are mostly missed (5 of 37).
- Training used standard settings with no hyperparameter search.
- Accuracy across different groups of people is untested.

## Privacy and ethics

Full policy: [docs/privacy_and_ethics.md](docs/privacy_and_ethics.md).

- **Data:** public benchmark data (MARS), plus our own footage used only for local testing with the owner's permission. Raw footage and anything derived from it (crops, thumbnails, embeddings, review files) stays local and is never committed or uploaded.
- **Outputs are leads, not identities:** similarity scores go to a human reviewer. The system never names anyone and uses whole-body appearance only, with no face recognition.
- **Not for:** identifying or tracking real people, linking matches to identity databases, or any decision about a person.
- **Repository:** never commit raw CCTV video, face crops, credentials or large model weights. `.gitignore` blocks video, images, dataset archives, weights and embeddings.

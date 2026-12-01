# Robust Person Re-Identification and Automatic Identity Clustering in CCTV Footage

DATA255 deep learning course project.

## Research question

Can tracklet-level deep appearance embeddings and clustering identify and merge repeated appearances of the same person more accurately than frame-level embeddings in low-quality CCTV footage?

## Pipeline

Person detection -> multi-object tracking -> appearance embeddings -> frame/tracklet aggregation -> clustering -> retrieval timestamps.

## Status (Nov 30, 2026)

Complete: MARS subset selection, embedding extraction, frame vs tracklet pooling (mean, quality-filtered, quality-weighted, attention), DBSCAN and agglomerative clustering, retrieval and clustering metrics, IoU/ByteTrack-style tracker, OSNet fine-tuning on MARS train, robustness study (blur, darkness, low resolution, occlusion, frame rate), error analysis, review viewer, and an end-to-end real-video pipeline (burned-in clock reader, clip-aware tracking, video evaluation).

Headline results (MARS 100-identity subset, one seed, our own simplified protocol): mean pooling raises mAP from 0.157 to 0.272 with a frozen ResNet-50 and from 0.825 to 0.914 with the fine-tuned OSNet. On our 3-camera home footage (6.5 h): 52 of 52 cross-camera queries found the right person at rank 1 (small test; only two people cross cameras). Full numbers: [docs/results.md](docs/results.md) and [docs/home_footage_results.txt](docs/home_footage_results.txt).

Model weights (about 9 MB) are not in git; see the link in the final presentation appendix. 50 unit tests: `make test`.

## Quick start

```bash
make setup && make test        # see docs/reproducibility.md for the full guide
make mars ZIP=/path/to/bbox_test.zip DEVICE=mps
```

## Scope

This is a research prototype comparing frame-level and tracklet-level representations under blur, lighting changes, occlusion, pose changes, and different sampling rates. It is not intended for unrestricted surveillance or automated decisions about people.

## Repository workflow

Use one GitHub Issue per task, assign an owner, create a feature branch, and open a pull request before merging into main. Record the dataset, split, configuration, seed, metrics, and runtime for every experiment.

## Privacy and ethics

Full policy: [docs/privacy_and_ethics.md](docs/privacy_and_ethics.md).

- **Data:** public benchmark data (MARS), plus authorized CCTV footage only for a short local demonstration with the owner's written permission. Raw footage and anything derived from it (crops, thumbnails, embeddings, review CSVs) stays local, is never committed or uploaded, and is deleted at the end of the course.
- **Outputs are leads, not identities:** similarity scores go to a human reviewer. No result triggers an action, and the system never names anyone. It uses whole-body appearance only, no face recognition.
- **Not for:** identifying or tracking real people, linking matches to identity databases, or any decision about a person.
- **Known limits:** false merges and splits, much lower accuracy on dark or blurry footage, results from a single campus dataset, and untested differences in accuracy across groups of people.
- **Repository:** never commit raw CCTV video, face crops, credentials, or large model weights. `.gitignore` blocks video, images, dataset archives, weights and embeddings; check `git status` before committing.

# Data Directory

This folder stores raw and processed data for visage-x.

## Structure

- data/raw: Raw datasets downloaded manually
- data/processed: Processed data artifacts (ignored by git)

## Approximate Sizes

- Visual Genome: ~20–30 GB
- GQA: ~10–20 GB
- e-SNLI-VE: ~5–10 GB

## Subset Options

Use deterministic subsets for quick experiments:

- python scripts/download_subset.py --dataset visualgenome --seed 42 --n 1000

This produces data/raw/<dataset>/subset_manifest.json with selected image ids.

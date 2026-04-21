# visage-x (Phase A + B)

visage-x is a large-scale multimodal reasoning and explainability project. This repository currently implements **Phase A: Project Setup & Data** and **Phase B: Perception & Scene Graph Baseline**.

## Overview

Phase A provides reproducible data setup utilities, deterministic subset creation, validation tools, and basic data loaders for vision-language samples. Phase B adds perception, object detection, region embeddings, and scene graph construction.

## Setup

1. Create and activate the environment:

- Run (Linux/macOS/Git Bash): ./bootstrap.sh
- Run (Windows PowerShell): ./bootstrap.ps1
- Note: torch-geometric is installed via official wheels on Windows during bootstrap.

2. Validate the environment:
   - python -c "import torch, transformers, networkx, captum; print('env OK')"

## Dataset Setup

Download datasets manually (per license) and place them under data/raw.

If Visual Genome is already available at the workspace root (sibling to this repo) as VisualGenome/, scripts will auto-detect it.

Recommended folder layout:

- data/raw/visualgenome/
  - image_data.json
  - scene_graphs.json
  - region_descriptions.json
  - images/

Alternative (auto-detected) Visual Genome layout:

- ../VisualGenome/
  - annotations/
    - image_data.json
    - scene_graphs.json
    - region_descriptions.json
  - images/
    - VG_100K/
    - VG_100K_2/
- data/raw/gqa/
  - questions/
  - images/
- data/raw/esnli_ve/
  - annotations + images

Use the helper to generate subset manifests:

- python scripts/download_subset.py --dataset visualgenome --seed 42 --n 1000

## Validation

- python -m src.data.validator --dataset visualgenome

## Running EDA

Open and run the notebook:

- notebooks/eda.ipynb

Alternatively, run:

- jupyter notebook notebooks/eda.ipynb

## Disk Requirements (Approx.)

- Visual Genome: ~20–30 GB (images + annotations)
- GQA: ~10–20 GB
- e-SNLI-VE: ~5–10 GB

## Dataset Licenses

- Visual Genome: research use; see official Visual Genome license and terms.
- GQA: research use; see GQA download page for license.
- e-SNLI-VE: research use; see GitHub repository licenses.

## Phase B: Perception & Scene Graph Baseline

Run the perception and detector smoke tests:

- python examples/test_perception.py --image data/raw/visualgenome/images/1.jpg
- python examples/test_detector.py --image data/raw/visualgenome/images/1.jpg

Generate region embeddings and scene graphs:

- python scripts/process_regions.py --dataset visualgenome --max_samples 1000 --top_k 36

Visualize a graph:

- python examples/visualize_graph.py --img data/raw/visualgenome/images/1.jpg --graph data/processed/scene_graphs/1.json

## Notes

Phase B adds perception and scene graph baselines but no GNNs, multimodal reasoning, or explainability.

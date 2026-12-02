# Transformer Copying Circuits

An exploratory mechanistic interpretability project on associative recall in small Transformers trained from scratch.

## Research question

How does Transformer depth affect the ability to retrieve an arbitrary key-value association from context? Can attention patterns reveal mechanisms that support this behavior?

Each synthetic example contains distinct key-value pairs followed by a query key. The model predicts the associated value from the final position. The mapping is sampled independently for each example, so memorizing a fixed key-value dictionary cannot solve the task.

For example, given `K3 V12 K7 V5 K9 V2 K7`, the target is `V5`.

The working hypothesis is that a two-layer model can use a first-layer head to associate values with preceding keys and a later head to retrieve the matching value. Attention patterns are diagnostic evidence, not causal proof of this mechanism.

## Setup

Python 3.10+ and PyTorch. From the repository root:

```bash
python -m venv .venv
# Activate the virtual environment before installing dependencies.
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
```

For GPU-specific PyTorch installations, see https://pytorch.org/get-started/locally/.

## Experiments

Train one- and two-layer causal Transformers with the same width, head count, and dataset configuration:

```bash
python train.py --num-layers 1 --seed 42
python train.py --num-layers 2 --seed 42
```

Training selects checkpoints on validation accuracy (validation loss breaks ties). The held-out test set is evaluated after selection. Train, validation and test examples use non-overlapping generator seed ranges; this does not guarantee that independently generated sequences never coincide. The scripts use CUDA when available, otherwise CPU.

Default checkpoints are stored under `checkpoints/`. To keep runs with different seeds or hyperparameters separate, pass a distinct `--output-dir` to training and its corresponding checkpoint to analysis.

```bash
python plot_attention.py --num-layers 1
python plot_attention.py --num-layers 2
```

When training with non-default model dimensions or dataset parameters, pass the matching arguments to the analysis script. The default analysis seed is separate from the default training, validation and test ranges; use a different explicit seed if you increase the dataset sizes or change the training seed such that ranges overlap.

## Evaluation

- Exact recall accuracy.
- In-context rate: fraction of predictions that are among the presented values.
- Logit margin between the correct value and the strongest incorrect in-context value.
- Per-head attention from each value to its preceding key and from the query to the matching value, with comparisons to other context positions.

With four key-value pairs, uniformly guessing a presented value gives 25% expected accuracy; a high in-context rate alone does not demonstrate associative recall.

The analysis saves per-layer attention heatmaps for one example and reports aggregate metrics across the sampled examples. Comparing depths at fixed width also changes parameter count, so depth and capacity are not fully isolated.

## Status

This is an ongoing exploratory project. Quantitative results, multi-seed comparisons and causal interventions are not yet documented here. No claim of a verified copying circuit is made.

## Repository layout

- `src/data.py`: synthetic associative recall dataset.
- `src/model.py`: causal Transformer and attention capture.
- `src/utils.py`: checkpoint loading, metrics and attention visualization.
- `train.py`: training and held-out evaluation.
- `plot_attention.py`: analysis and visualization.
- `tests/`: tests for data generation, model shapes, causality and gradient flow.

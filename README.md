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

## Preliminary results

Both models were trained for 30 epochs with seed 42, width 64, four heads, four key-value pairs, 32 keys and 32 values. Training, validation and test sizes were 10,000, 2,000 and 2,000 examples, respectively. Checkpoints were selected using validation accuracy (loss as a tie-breaker). The independent attention-analysis dataset uses 1,000 examples with seed 100000.

| Metric | One layer | Two layers |
|---|---:|---:|
| Trainable parameters | 58,816 | 108,800 |
| Held-out test accuracy | 25.25% | 99.25% |
| Held-out test loss | 1.7904 | 0.0327 |
| Independent analysis accuracy | 25.50% | 99.50% |
| In-context prediction rate (analysis) | 99.90% | 100.00% |
| Mean correct-value logit margin (analysis) | -0.8745 | +9.0744 |

The one-layer model predicts values from the context almost exclusively, yet its exact recall accuracy is near the 25% random in-context baseline. The two-layer model retrieves the correct association on nearly all held-out examples.

### Attention analysis

In the two-layer model, first-layer heads 1 and 3 attend strongly from each value to its preceding key (mean attention weights 0.755 and 0.776, compared with 0.019 and 0.020 for other preceding keys). In the second layer, all four heads preferentially attend from the query to the matching value: 88.35–94.30% of attention directed toward context values goes to the correct one. In the one-layer model, this share remains near 25% for every head.

![One-layer attention maps](figures/attention_one_layer.svg)

![Two-layer attention maps](figures/attention_two_layers.svg)

Both figures visualize the same example (seed 100000, first example). Values are discretized to 16 color levels for visualization only; aggregate metrics are computed using the original attention weights. The complete aggregate head-level metrics are in [experiments/attention_metrics.csv](experiments/attention_metrics.csv).

These observations are consistent with a two-stage retrieval mechanism: associating each value with its preceding key, then attending to the value associated with the query. They do not prove that the observed heads are causally necessary. The comparison uses one training seed and different parameter counts; it is not sufficient to establish that depth alone explains the difference.

## Status

The default one- and two-layer training runs completed on CPU, and all eight existing unit tests passed (Python 3.13.5, PyTorch 2.10.0+cpu). This is an ongoing exploratory project. Next steps include multi-seed comparisons, capacity-matched architectures, and attention-head ablation or activation patching to test the proposed mechanism.

## Repository layout

- `src/data.py`: synthetic associative recall dataset.
- `src/model.py`: causal Transformer and attention capture.
- `src/utils.py`: checkpoint loading, metrics and attention visualization.
- `train.py`: training and held-out evaluation.
- `plot_attention.py`: analysis and visualization.
- `tests/`: tests for data generation, model shapes, causality and gradient flow.

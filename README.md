# QKD Reproduction

Reproduction scaffold for **Quantum-Gated Task-interaction Knowledge
Distillation for Pre-trained Model-based Class-Incremental Learning**. The
companion *Class-Incremental Learning: A Survey* grounds the CIL protocol,
class-split convention, and memory-accounting choices.

The repository implements a frozen ViT wrapper with per-task parallel
adapters, the paper's trainable `Ry`/CNOT state-vector QGTM, fidelity-based
task relevance, relevance-weighted task-interaction distillation, incremental
global classification, and task-agnostic adapter fusion. It evaluates after
each task and reports average incremental and final accuracy. Use the exact
pretrained checkpoint and the paper's dataset protocol for a comparable run.

## Setup

Install a PyTorch build matching the local CPU/CUDA environment, then install
the project:

```powershell
python -m pip install -e ".[dev]"
```

Run the tests with:

```powershell
python -m pytest
```

Set `QKD_VIT_B16_WEIGHTS` (or the legacy
`QKD_VIT_B16_IN21K_WEIGHTS`) to use a local ViT checkpoint.
`main.py` validates checkpoint/model key compatibility. To download the
default ViT-B/16 pretrained weights through `timm`, pass `--pretrained`; the
default model is `vit_base_patch16_224`. The first run requires network access.
Preprocessing is resolved from the selected model's timm config.
Without a checkpoint or `--pretrained`, the backbone is randomly initialized
and then frozen, which is not paper-comparable. A configured but missing local
checkpoint is an error; it does not silently fall back to random weights.

Run an experiment directly using an `exps` JSON configuration (matching `CVPR26-QKD-main`):

```powershell
python main.py --config ./exps/cifar/quan_adapter.json
python main.py --config ./exps/ina/quan_adapter.json --data-root ./datasets/imagenet-a
```

Or pass a shorthand dataset name (`cifar`, `cub`, `ina`, `inr`, `omni`, `vtab`) and `--download` to automatically download missing datasets from the official LAMDA-PILOT / RevisitingCIL Google Drive & OneDrive mirrors:

```powershell
python main.py --config ina --download
```

Supported datasets mirror `CVPR26-QKD-main` via `DataManager` and `iData`: `cifar10`, `cifar100`,
`cifar224` (CIFAR-100 at the ViT 224x224 input resolution), `imagenet1000`,
`imagenet100`, `imagenetr`, `imageneta`, `cub`, `objectnet`,
`omnibenchmark`, and `vtab`. CIFAR datasets are downloaded by torchvision
when missing. The other datasets use `ImageFolder` class directories; their default split layouts are:

| Dataset | Train split | Test split |
| --- | --- | --- |
| ImageNet-1K | `train` | `val` |
| ImageNet-100 | `train` | `eval` |
| ImageNet-R, ImageNet-A, CUB, ObjectNet, OmniBenchmark, VTAB | `train` | `test` |

For folder datasets, `--data-root` is the parent directory containing those
splits. Override nonstandard directory names with `--train-dir` and
`--test-dir` (absolute paths or paths relative to `--data-root`). Folder class
names are aligned to the training split so test labels retain the same class
IDs. For example:

```powershell
python main.py --dataset cub --data-root ./datasets/cub --train-dir train --test-dir test --initial-classes 20 --incremental-classes 20 --pretrained
```

Set `QKD_DATASET` and `QKD_DATA_ROOT` to change the notebook/CLI defaults;
`QKD_CIFAR100_ROOT` remains supported for existing CIFAR-100 runs. Training
and test preprocessing are created separately from the selected ViT's timm
data configuration. Each full official training split is used for training
and the official test split for evaluation. During each epoch, the progress
bar displays the running average total training loss and accuracy, accumulated
from the start of that epoch through the current batch. After each task,
task-agnostic test accuracy is measured using the same QGTM-weighted adapter
fusion as inference; accuracy is also reported separately for each learned task
using its own test examples. After all tasks, final test accuracy is computed
over the full test set. The run writes checkpoints and a `metrics.json`
containing task-agnostic test accuracies, per-task test accuracies, final
incremental test accuracy (the last task-agnostic test score), and final test
accuracy. CUDA training uses BF16 autocast when supported, otherwise FP16 with
gradient scaling, and clips the global gradient norm to 1. Non-finite inputs,
activations, logits, or losses stop training with the task/epoch/batch location
instead of silently propagating NaNs.

The simulator adaptively pools each full feature vector to the qubit count,
normalizes and maps the pooled values to `[-pi, pi]` rotation angles, then
applies trainable data-conditioned `Ry` angle scales and a nearest-neighbour
CNOT chain. Task representations are formed by truncated SVD of the down/up
adapter projection matrices, then normalized. The paper defines its sparsity
term as the L1 norm of softmax relevance weights; this expression is retained
literally, although it equals one and therefore does not itself encourage
sparsity.

Set `QKD_VIT_B16_WEIGHTS` or pass `--checkpoint-path <file>` to load a local
pretrained backbone. To use timm's pretrained ViT-B/16 weights, run with
`--pretrained`; `--model-name` defaults to `vit_base_patch16_224`. Training
settings can be changed with CLI options; the Kaggle notebook supports either
local weights or timm's pretrained download.

```python
import os

from qkd.models.vit import PretrainedViT

encoder = PretrainedViT.from_pretrained(
  checkpoint_path=os.environ["QKD_VIT_B16_WEIGHTS"],
  model_name="vit_base_patch16_224",
  bottleneck_dim=64,
)
features = encoder.forward_features(images)  # Uses the newest task adapter.
encoder.add_task_adapter()  # Later adapters copy adapter 0 before training.
features = encoder.forward_features(images, adapter_weights=task_weights)
```

## Layout

```text
configs/                 Experiment configurations
docs/                    Reproduction protocol and paper ambiguities
src/qkd/data/             Class-order and incremental split utilities
src/qkd/engine/           Sequential task training
src/qkd/models/           Frozen ViT and task-specific parallel adapters
src/qkd/quantum/          Differentiable QGTM circuit and relevance weights
src/qkd/losses.py         Relevance-weighted task distillation
src/qkd/metrics.py        Average and final incremental accuracy
tests/                    Unit and integration tests
```

Datasets, pretrained weights, checkpoints, and experiment outputs are excluded
from version control.

## Papers

- Da-Wei Zhou et al., *Class-Incremental Learning: A Survey*, TPAMI 2024,
  arXiv:2302.03648v2, available in the workspace as `2302.03648v2.pdf`.
- Linjie Li et al., *Quantum-Gated Task-interaction Knowledge Distillation
  for Pre-trained Model-based Class-Incremental Learning*, CVPR 2026 paper,
  available in the workspace as the accompanying QKD PDF.

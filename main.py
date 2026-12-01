"""Run sequential class-incremental training on a supported QKD benchmark."""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from qkd.data import DATASET_CHOICES, DataManager, ensure_dataset, load_dataset
from qkd.engine.trainer import IncrementalTrainer
from qkd.metrics import average_incremental_accuracy, final_accuracy
from qkd.models.vit import PretrainedViT

DEFAULT_TIMM_MODEL_NAME = "vit_base_patch16_224.augreg_in21k"

BACKBONE_TO_TIMM = {
    "vit_base_patch16_224_in21k_quan_adapter": "vit_base_patch16_224.augreg_in21k",
    "vit_base_patch16_224_in21k": "vit_base_patch16_224.augreg_in21k",
    "vit_base_patch16_224_quan_adapter": "vit_base_patch16_224",
    "vit_base_patch16_224": "vit_base_patch16_224",
}

EXP_ALIASES = {
    "cifar": "cifar",
    "cifar224": "cifar",
    "cifar100": "cifar",
    "cub": "cub",
    "cub200": "cub",
    "ina": "ina",
    "imageneta": "ina",
    "imagenet-a": "ina",
    "inr": "inr",
    "imagenetr": "inr",
    "imagenet-r": "inr",
    "omni": "omni",
    "omnibenchmark": "omni",
    "vtab": "vtab",
}

EXTRA_DATASET_DEFAULTS: dict[str, dict[str, Any]] = {
    "cifar10": {"dataset": "cifar10", "init_cls": 2, "increment": 2, "batch_size": 48, "init_lr": 0.03},
    "cifar100": {"dataset": "cifar100", "init_cls": 10, "increment": 10, "batch_size": 48, "init_lr": 0.03},
    "imagenet100": {"dataset": "imagenet100", "init_cls": 10, "increment": 10, "batch_size": 32, "init_lr": 0.03},
    "imagenet1000": {"dataset": "imagenet1000", "init_cls": 100, "increment": 100, "batch_size": 32, "init_lr": 0.03},
    "objectnet": {"dataset": "objectnet", "init_cls": 20, "increment": 20, "batch_size": 32, "init_lr": 0.03},
}


def load_json(setting_path: str | Path) -> dict[str, Any]:
    """Load a JSON experiment configuration file (matching CVPR26-QKD-main)."""
    path = Path(setting_path).expanduser()
    with path.open("r", encoding="utf-8") as data_file:
        return json.load(data_file)


def _read_config_file(path: Path) -> dict[str, Any]:
    if path.suffix.lower() in {".yaml", ".yml"}:
        import yaml

        with path.open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
        return _normalize_yaml_config(raw)
    return load_json(path)


def _normalize_yaml_config(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten legacy YAML configs into the exps JSON dictionary schema."""
    cfg: dict[str, Any] = {}
    if "seed" in raw:
        cfg["seed"] = [int(raw["seed"])] if isinstance(raw["seed"], int) else list(raw["seed"])
    if "benchmark" in raw or "dataset" in raw:
        cfg["dataset"] = raw.get("dataset", raw.get("benchmark"))
    if "initial_classes" in raw:
        cfg["init_cls"] = raw["initial_classes"]
    if "incremental_classes" in raw:
        cfg["increment"] = raw["incremental_classes"]

    backbone = raw.get("backbone", {})
    if isinstance(backbone, Mapping):
        if "model_name" in backbone:
            cfg["backbone_type"] = backbone["model_name"]
        checkpoint = backbone.get("checkpoint_path")
        if checkpoint and not str(checkpoint).startswith("${"):
            cfg["checkpoint_path"] = checkpoint
        cfg["pretrained"] = backbone.get("pretrained_source", "timm_pretrained") != "random"

    adapter = raw.get("adapter", {})
    if isinstance(adapter, Mapping) and "bottleneck_dim" in adapter:
        cfg["ffn_num"] = adapter["bottleneck_dim"]

    qgtm = raw.get("qgtm", {})
    if isinstance(qgtm, Mapping):
        if "svd_dim" in qgtm:
            cfg["svd_dim"] = qgtm["svd_dim"]
        if "qubits" in qgtm:
            cfg["n_qubits"] = qgtm["qubits"]
        if "circuit_layers" in qgtm:
            cfg["quantum_layers"] = qgtm["circuit_layers"]
        if "temperature" in qgtm:
            cfg["temperature"] = qgtm["temperature"]

    training = raw.get("training", {})
    if isinstance(training, Mapping):
        for src_key, dst_key in (
            ("batch_size", "batch_size"),
            ("epochs_per_task", "epochs"),
            ("optimizer", "optimizer"),
            ("learning_rate", "init_lr"),
            ("scheduler", "scheduler"),
            ("lambda_kd", "lambda_kd"),
            ("lambda_sparse", "lambda_sparse"),
            ("weight_decay", "weight_decay"),
        ):
            if src_key in training:
                cfg[dst_key] = training[src_key]

    evaluation = raw.get("evaluation", {})
    if isinstance(evaluation, Mapping) and "output_dir" in evaluation:
        cfg["output_dir"] = evaluation["output_dir"]

    return cfg


def resolve_config_path(config_or_dataset: str | Path) -> Path | None:
    """Resolve an experiment file path or short name (e.g. ``'ina'``, ``'cub'``)."""
    candidate = Path(config_or_dataset).expanduser()
    search_paths = [candidate]
    if not candidate.is_absolute():
        search_paths.append(PROJECT_ROOT / candidate)
    for path in search_paths:
        if path.is_file():
            return path
        if path.is_dir() and (path / "quan_adapter.json").is_file():
            return path / "quan_adapter.json"

    key = str(config_or_dataset).strip().lower()
    exp_folder = EXP_ALIASES.get(key, key)
    exp_json = PROJECT_ROOT / "exps" / exp_folder / "quan_adapter.json"
    if exp_json.is_file():
        return exp_json
    return None


def load_config(
    config_or_dataset: str | Path = "cifar",
    **overrides: Any,
) -> dict[str, Any]:
    """Load an experiment config by dataset/exp name or JSON/YAML file path.

    Examples:
        ``cfg = load_config("ina")``
        ``cfg = load_config("./exps/cub/quan_adapter.json")``
        ``cfg = load_config("vtab", data_root="/kaggle/input/vtab")``
    """
    key = str(config_or_dataset).strip().lower()
    resolved = resolve_config_path(config_or_dataset)
    if resolved is not None:
        cfg = _read_config_file(resolved)
        if key in EXTRA_DATASET_DEFAULTS:
            cfg.update(EXTRA_DATASET_DEFAULTS[key])
    elif key in EXTRA_DATASET_DEFAULTS:
        base_file = PROJECT_ROOT / "exps" / "cifar" / "quan_adapter.json"
        cfg = load_json(base_file) if base_file.is_file() else {}
        cfg.update(EXTRA_DATASET_DEFAULTS[key])
    else:
        supported = sorted(set(EXP_ALIASES) | set(DATASET_CHOICES))
        raise FileNotFoundError(
            f"Unknown config or dataset {config_or_dataset!r}. "
            f"Pass a valid JSON/YAML path or one of: {supported}"
        )

    for k, v in overrides.items():
        if v is not None:
            cfg[k] = v
    return cfg


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Experiment JSON/YAML path or shorthand name (e.g. ./exps/cub/quan_adapter.json or cub).",
    )
    parser.add_argument(
        "--exp",
        type=str,
        default="qkd",
        help="Experiment tag for logging/output grouping.",
    )
    parser.add_argument(
        "--dataset",
        choices=DATASET_CHOICES,
        default=None,
        help="Override dataset benchmark to train on.",
    )
    parser.add_argument(
        "--data-root",
        default=None,
        help="Dataset root: CIFAR cache directory or parent/split root of ImageFolder datasets.",
    )
    parser.add_argument(
        "--train-dir",
        default=None,
        help="Optional train split directory (absolute or relative to --data-root).",
    )
    parser.add_argument(
        "--test-dir",
        default=None,
        help="Optional test split directory (absolute or relative to --data-root).",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        default=None,
        help="Automatically download missing benchmark datasets from official LAMDA-PILOT sources.",
    )
    parser.add_argument(
        "--checkpoint-path",
        default=None,
        help="Optional local ViT checkpoint.",
    )
    pretrained_group = parser.add_mutually_exclusive_group()
    pretrained_group.add_argument(
        "--pretrained",
        dest="pretrained",
        action="store_true",
        default=None,
        help="Explicitly load pretrained weights from timm.",
    )
    pretrained_group.add_argument(
        "--random-init",
        dest="pretrained",
        action="store_false",
        default=None,
        help="Skip pretrained weights and use a randomly initialized backbone.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory where checkpoints and metrics.json are saved.",
    )
    parser.add_argument(
        "--model-name",
        default=None,
        help="timm model/weight tag override.",
    )
    parser.add_argument(
        "--backbone-type",
        default=None,
        help="Backbone identifier (e.g. vit_base_patch16_224_in21k_quan_adapter).",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--shuffle", dest="shuffle", action="store_true", default=None)
    parser.add_argument("--no-shuffle", dest="shuffle", action="store_false", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--epochs-per-task", "--epochs", dest="epochs", type=int, default=None)
    parser.add_argument("--learning-rate", "--init-lr", dest="init_lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--min-lr", type=float, default=None)
    parser.add_argument("--optimizer", choices=("sgd", "adam", "adamw"), default=None)
    parser.add_argument("--scheduler", choices=("cosine", "steplr", "constant"), default=None)
    parser.add_argument("--bottleneck-dim", "--ffn-num", dest="ffn_num", type=int, default=None)
    parser.add_argument("--initial-classes", "--init-cls", dest="init_cls", type=int, default=None)
    parser.add_argument("--incremental-classes", "--increment", dest="increment", type=int, default=None)
    parser.add_argument("--svd-dim", type=int, default=None)
    parser.add_argument("--num-qubits", "--n-qubits", dest="n_qubits", type=int, default=None)
    parser.add_argument("--circuit-layers", "--quantum-layers", dest="quantum_layers", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--lambda-kd", type=float, default=None)
    parser.add_argument("--lambda-sparse", type=float, default=None)
    return parser.parse_args(argv)


def build_runtime_config(args: argparse.Namespace | Mapping[str, Any] | str | Path) -> dict[str, Any]:
    """Merge base exps JSON settings with CLI/environment/dict overrides."""
    if isinstance(args, (str, Path)):
        raw: dict[str, Any] = {"config": str(args)}
    elif isinstance(args, argparse.Namespace):
        raw = dict(vars(args))
    else:
        raw = dict(args)

    config_target = raw.get("config")
    if config_target is not None:
        cfg = load_config(config_target)
    elif raw.get("dataset") is not None:
        cfg = load_config(str(raw["dataset"]))
    elif os.environ.get("QKD_DATASET"):
        cfg = load_config(os.environ["QKD_DATASET"])
    else:
        default_exp = PROJECT_ROOT / "exps" / "cifar" / "quan_adapter.json"
        cfg = load_config(default_exp if default_exp.is_file() else "cifar")

    # Apply explicit overrides from args / dictionary.
    for key, value in raw.items():
        if key == "config" or value is None:
            continue
        cfg[key] = value

    if not cfg.get("checkpoint_path"):
        env_ckpt = os.environ.get("QKD_VIT_B16_WEIGHTS") or os.environ.get("QKD_VIT_B16_IN21K_WEIGHTS")
        if env_ckpt:
            cfg["checkpoint_path"] = env_ckpt

    if not cfg.get("data_root"):
        env_root = os.environ.get("QKD_DATA_ROOT") or os.environ.get("QKD_CIFAR100_ROOT")
        if env_root:
            cfg["data_root"] = env_root

    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def load_cifar100(
    data_root: str,
    train_transform: Callable | None = None,
    test_transform: Callable | None = None,
):
    if train_transform is None or test_transform is None:
        from qkd.data.data import build_transform
        from torchvision import transforms

        if train_transform is None:
            train_transform = transforms.Compose(build_transform(True))
        if test_transform is None:
            test_transform = transforms.Compose(build_transform(False))

    loaded = load_dataset(
        "cifar100",
        data_root=data_root,
        train_transform=train_transform,
        test_transform=test_transform,
    )
    return loaded.train, loaded.test


def _resolve_timm_model_name(cfg: Mapping[str, Any]) -> str:
    explicit_model = cfg.get("model_name")
    if explicit_model and str(explicit_model).lower() != "quan_adapter":
        mapped = BACKBONE_TO_TIMM.get(str(explicit_model).lower())
        return mapped or str(explicit_model)

    backbone_type = str(cfg.get("backbone_type", DEFAULT_TIMM_MODEL_NAME))
    return BACKBONE_TO_TIMM.get(backbone_type.lower(), backbone_type)


def _resolve_devices(cfg: Mapping[str, Any]) -> tuple[torch.device, list[int]]:
    if not torch.cuda.is_available():
        return torch.device("cpu"), []

    visible = torch.cuda.device_count()
    raw_devices = cfg.get("device")
    if raw_devices is None or raw_devices == "auto":
        gpu_ids = list(range(visible))
        return torch.device(f"cuda:{gpu_ids[0]}"), gpu_ids

    device_items = raw_devices if isinstance(raw_devices, (list, tuple)) else [raw_devices]
    parsed_ids: list[int] = []
    for item in device_items:
        text = str(item).strip().lower()
        if text in {"-1", "cpu"}:
            return torch.device("cpu"), []
        if text.startswith("cuda:"):
            text = text.split(":", 1)[1]
        idx = int(text)
        if 0 <= idx < visible:
            parsed_ids.append(idx)

    if not parsed_ids:
        print(
            f"Requested CUDA device {raw_devices!r} is not available "
            f"(visible GPUs: {visible}); falling back to cuda:0."
        )
        parsed_ids = [0]
    return torch.device(f"cuda:{parsed_ids[0]}"), parsed_ids


def create_encoder(cfg: Mapping[str, Any]) -> PretrainedViT:
    timm_model_name = _resolve_timm_model_name(cfg)
    bottleneck_dim = int(cfg.get("ffn_num", cfg.get("bottleneck_dim", 64)))
    pretrained = bool(cfg.get("pretrained", True))
    checkpoint_raw = cfg.get("checkpoint_path")
    checkpoint_path = Path(checkpoint_raw).expanduser() if checkpoint_raw else None

    if checkpoint_path is not None:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"ViT checkpoint not found: {checkpoint_path}")
        print(f"Loading pretrained checkpoint: {checkpoint_path}")
        return PretrainedViT.from_pretrained(
            checkpoint_path=checkpoint_path,
            model_name=timm_model_name,
            bottleneck_dim=bottleneck_dim,
        )

    import timm

    if pretrained:
        print(f"Loading pretrained ViT weights ({timm_model_name}) from timm.")
        backbone = timm.create_model(timm_model_name, pretrained=True, num_classes=0)
    else:
        print("Random initialization requested; initializing the backbone randomly.")
        print("The frozen random backbone is not paper-comparable.")
        backbone = timm.create_model(timm_model_name, pretrained=False, num_classes=0)
    return PretrainedViT(backbone, bottleneck_dim=bottleneck_dim)


def _compute_forgetting(per_task_accuracies: list[list[float]]) -> float:
    num_tasks = len(per_task_accuracies)
    if num_tasks <= 1:
        return 0.0
    acctable = np.zeros((num_tasks, num_tasks), dtype=np.float64)
    for task_idx, row in enumerate(per_task_accuracies):
        acctable[task_idx, : len(row)] = np.asarray(row, dtype=np.float64)
    acctable = acctable.T
    last_stage = num_tasks - 1
    return float(np.mean((np.max(acctable, axis=1) - acctable[:, last_stage])[:last_stage]))


def _train_single_seed(cfg: dict[str, Any]) -> dict[str, Any]:
    dataset_name = str(cfg.get("dataset", "cifar224")).lower()
    shuffle = bool(cfg.get("shuffle", True))
    seed = int(cfg.get("seed", 1993))
    init_cls = int(cfg.get("init_cls", cfg.get("initial_classes", 10)))
    increment = int(cfg.get("increment", cfg.get("incremental_classes", 10)))
    batch_size = int(cfg.get("batch_size", 32))
    num_workers = int(cfg.get("num_workers", 2))
    epochs = int(cfg.get("epochs", cfg.get("epochs_per_task", 20)))
    learning_rate = float(cfg.get("init_lr", cfg.get("learning_rate", 0.03)))
    weight_decay = float(cfg.get("weight_decay", 0.0005) or 0.0)
    min_lr = float(cfg.get("min_lr", 0.0) or 0.0)
    optimizer_name = str(cfg.get("optimizer", "sgd"))
    scheduler_name = str(cfg.get("scheduler", "cosine"))
    milestones = list(cfg.get("init_milestones", [10]))
    lr_decay = float(cfg.get("init_lr_decay", 0.1))
    svd_dim = int(cfg.get("svd_dim", 12))
    num_qubits = int(cfg.get("num_qubits", cfg.get("n_qubits", 9)))
    circuit_layers = int(cfg.get("circuit_layers", cfg.get("quantum_layers", 1)))
    temperature = float(cfg.get("temperature", 1.0))
    lambda_kd = float(cfg.get("lambda_kd", 1.0))
    lambda_sparse = float(cfg.get("lambda_sparse", 0.05))

    if batch_size <= 0 or num_workers < 0:
        raise ValueError("batch_size must be positive and num_workers cannot be negative")
    if epochs <= 0 or learning_rate <= 0:
        raise ValueError("epochs and init_lr/learning_rate must be positive")
    if svd_dim <= 0 or num_qubits <= 0 or circuit_layers <= 0:
        raise ValueError("svd_dim, n_qubits, and quantum_layers must be positive")
    if temperature <= 0 or lambda_kd < 0 or lambda_sparse < 0:
        raise ValueError("temperature must be positive and loss weights non-negative")

    set_seed(seed)
    device, gpu_ids = _resolve_devices(cfg)
    print(
        f"PyTorch: {torch.__version__}; device: {device}; "
        f"visible GPUs: {torch.cuda.device_count()}"
    )

    data_manager = DataManager(
        dataset_name=dataset_name,
        shuffle=shuffle,
        seed=seed,
        init_cls=init_cls,
        increment=increment,
        args=cfg,
    )
    cfg["nb_classes"] = data_manager.nb_classes
    cfg["nb_tasks"] = data_manager.nb_tasks
    task_sizes = [data_manager.get_task_size(t) for t in range(data_manager.nb_tasks)]
    print(
        f"Dataset: {dataset_name}; classes: {data_manager.nb_classes}; "
        f"tasks: {data_manager.nb_tasks}; increments: {task_sizes}"
    )

    encoder = create_encoder(cfg).to(device).eval()
    model: torch.nn.Module = (
        torch.nn.DataParallel(encoder, device_ids=gpu_ids)
        if len(gpu_ids) >= 2
        else encoder
    )
    trainer = IncrementalTrainer(
        model,
        device=device,
        use_amp=device.type == "cuda",
        num_qubits=num_qubits,
        circuit_layers=circuit_layers,
        svd_dim=svd_dim,
        temperature=temperature,
        lambda_kd=lambda_kd,
        lambda_sparse=lambda_sparse,
    )

    default_out_base = os.environ.get(
        "QKD_OUTPUT_ROOT",
        "/kaggle/working/qkd_outputs" if Path("/kaggle/working").is_dir() else "outputs",
    )
    output_dir_raw = cfg.get("output_dir") or f"{default_out_base}/{dataset_name}_seed{seed}"
    output_dir = Path(output_dir_raw).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    losses_by_task: list[list[float]] = []
    task_agnostic_test_accuracies: list[float] = []
    per_task_test_accuracies: list[list[float]] = []
    task_ranges: list[tuple[int, int]] = []
    known_classes = 0

    for task_id in range(data_manager.nb_tasks):
        total_classes = known_classes + data_manager.get_task_size(task_id)
        task_ranges.append((known_classes, total_classes))
        current_classes = list(range(known_classes, total_classes))
        print(f"Learning on classes {known_classes}-{total_classes} (Task {task_id + 1}/{data_manager.nb_tasks})")

        train_dataset = data_manager.get_dataset(
            np.arange(known_classes, total_classes),
            source="train",
            mode="train",
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=device.type == "cuda",
            persistent_workers=num_workers > 0,
        )
        seen_test_dataset = data_manager.get_dataset(
            np.arange(0, total_classes),
            source="test",
            mode="test",
        )
        seen_test_loader = DataLoader(
            seen_test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=device.type == "cuda",
            persistent_workers=num_workers > 0,
        )

        epoch_losses = trainer.fit_task(
            task_id=task_id,
            train_loader=train_loader,
            seen_classes=current_classes,
            epochs=epochs,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            min_lr=min_lr,
            optimizer_name=optimizer_name,
            scheduler_name=scheduler_name,
            milestones=milestones,
            lr_decay=lr_decay,
        )
        losses_by_task.append(epoch_losses)
        task_agnostic_test_accuracy = trainer.evaluate(seen_test_loader)
        task_agnostic_test_accuracies.append(task_agnostic_test_accuracy)
        current_avg_test_accuracy = average_incremental_accuracy(task_agnostic_test_accuracies)
        current_final_test_accuracy = final_accuracy(task_agnostic_test_accuracies)

        current_task_test_accuracies: list[float] = []
        for learned_task_id, (t_start, t_end) in enumerate(task_ranges):
            learned_test_dataset = data_manager.get_dataset(
                np.arange(t_start, t_end),
                source="test",
                mode="test",
            )
            learned_test_loader = DataLoader(
                learned_test_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=device.type == "cuda",
                persistent_workers=num_workers > 0,
            )
            learned_task_accuracy = trainer.evaluate(learned_test_loader)
            current_task_test_accuracies.append(learned_task_accuracy)
            print(
                f"Task {learned_task_id + 1} ({t_start}-{t_end - 1}) test accuracy: "
                f"{100 * learned_task_accuracy:.2f}%"
            )
            del learned_test_loader
        per_task_test_accuracies.append(current_task_test_accuracies)

        known_classes = total_classes
        checkpoint_file = output_dir / f"qkd_task_{task_id + 1:02d}.pt"
        torch.save(
            {
                "task_id": task_id,
                "encoder": encoder.state_dict(),
                "classifier": trainer.classifier.state_dict(),
                "qgtm": trainer.qgtm.state_dict(),
                "task_class_ids": trainer.task_class_ids,
                "class_order": data_manager._class_order,
                "task_representations": trainer.task_representations,
                "epoch_losses": losses_by_task,
                "task_agnostic_test_accuracies": task_agnostic_test_accuracies,
                "per_task_test_accuracies": per_task_test_accuracies,
                "average_incremental_test_accuracy": current_avg_test_accuracy,
                "final_incremental_test_accuracy": current_final_test_accuracy,
                "config": cfg,
            },
            checkpoint_file,
        )
        print(
            f"Task {task_id + 1}/{data_manager.nb_tasks} complete; "
            f"final loss={epoch_losses[-1]:.4f}; "
            f"task-agnostic test accuracy={100 * task_agnostic_test_accuracy:.2f}%; "
            f"average incremental accuracy={100 * current_avg_test_accuracy:.2f}%; "
            f"saved {checkpoint_file}"
        )
        del train_loader
        del seen_test_loader

    full_test_dataset = data_manager.get_dataset(
        np.arange(0, data_manager.nb_classes),
        source="test",
        mode="test",
    )
    test_loader = DataLoader(
        full_test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
    )
    final_test_accuracy = trainer.evaluate(test_loader)
    avg_incremental_test_accuracy = average_incremental_accuracy(task_agnostic_test_accuracies)
    final_incremental_test_accuracy = final_accuracy(task_agnostic_test_accuracies)
    forgetting = _compute_forgetting(per_task_test_accuracies)

    metrics: dict[str, Any] = {
        "dataset": dataset_name,
        "seed": seed,
        "task_agnostic_test_accuracies": task_agnostic_test_accuracies,
        "per_task_test_accuracies": per_task_test_accuracies,
        "average_incremental_test_accuracy": avg_incremental_test_accuracy,
        "final_incremental_test_accuracy": final_incremental_test_accuracy,
        "final_test_accuracy": final_test_accuracy,
        "forgetting": forgetting,
    }
    metrics_file = output_dir / "metrics.json"
    metrics_file.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Average incremental test accuracy: {100 * avg_incremental_test_accuracy:.2f}%")
    print(f"Final incremental test accuracy: {100 * final_incremental_test_accuracy:.2f}%")
    print(f"Final test accuracy: {100 * final_test_accuracy:.2f}%")
    if cfg.get("print_forget", True) and len(per_task_test_accuracies) > 1:
        print(f"Forgetting: {100 * forgetting:.2f}%")
    print(f"Saved evaluation metrics to {metrics_file}")
    return metrics


def train(
    args: argparse.Namespace | Mapping[str, Any] | str | Path,
) -> dict[str, Any] | list[dict[str, Any]]:
    """Train across one or multiple seeds configured in ``args`` (matching CVPR26-QKD-main)."""
    cfg = build_runtime_config(args)
    raw_seeds = cfg.get("seed", [1993])
    seed_list = list(raw_seeds) if isinstance(raw_seeds, (list, tuple)) else [int(raw_seeds)]

    results: list[dict[str, Any]] = []
    for seed in seed_list:
        seed_cfg = copy.deepcopy(cfg)
        seed_cfg["seed"] = int(seed)
        if len(seed_list) > 1 and cfg.get("output_dir"):
            seed_cfg["output_dir"] = str(Path(str(cfg["output_dir"])) / f"seed_{seed}")
        results.append(_train_single_seed(seed_cfg))
    return results[0] if len(results) == 1 else results


def run(args: argparse.Namespace | Mapping[str, Any]) -> dict[str, Any] | list[dict[str, Any]]:
    return train(args)


def main() -> None:
    train(parse_args())


if __name__ == "__main__":
    main()

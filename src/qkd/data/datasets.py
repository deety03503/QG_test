"""Torchvision dataset loading for the QKD class-incremental benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


FOLDER_DATASETS = {
    "imagenet1000": ("train", "val"),
    "imagenet100": ("train", "eval"),
    "imagenetr": ("train", "test"),
    "imageneta": ("train", "test"),
    "cub": ("train", "test"),
    "objectnet": ("train", "test"),
    "omnibenchmark": ("train", "test"),
    "vtab": ("train", "test"),
}
DATASET_CHOICES = (
    "cifar10",
    "cifar100",
    "cifar224",
    *FOLDER_DATASETS,
)


@dataclass
class DatasetBundle:
    """Train/test datasets and the shared original class-name ordering."""

    train: Any
    test: Any
    class_names: list[str]

    @property
    def num_classes(self) -> int:
        return len(self.class_names)


def load_dataset(
    dataset_name: str,
    data_root: str | Path,
    train_transform: Any = None,
    test_transform: Any = None,
    train_dir: str | Path | None = None,
    test_dir: str | Path | None = None,
) -> DatasetBundle:
    """Load a torchvision benchmark, downloading CIFAR splits when needed."""
    from torchvision import datasets

    name = dataset_name.lower()
    root = Path(data_root).expanduser()
    if name in {"cifar10", "cifar100", "cifar224"}:
        dataset_type = datasets.CIFAR10 if name == "cifar10" else datasets.CIFAR100
        train_dataset = dataset_type(
            root=str(root),
            train=True,
            download=True,
            transform=train_transform,
        )
        test_dataset = dataset_type(
            root=str(root),
            train=False,
            download=True,
            transform=test_transform,
        )
        class_names = list(train_dataset.classes)
        if list(test_dataset.classes) != class_names:
            raise ValueError(f"{name} train and test class names do not match")
    elif name in FOLDER_DATASETS:
        default_train_dir, default_test_dir = FOLDER_DATASETS[name]
        train_path = _resolve_split_path(root, train_dir, default_train_dir)
        test_path = _resolve_split_path(root, test_dir, default_test_dir)
        train_dataset = datasets.ImageFolder(
            root=str(train_path),
            transform=train_transform,
        )
        test_dataset = datasets.ImageFolder(
            root=str(test_path),
            transform=test_transform,
        )
        class_names = list(train_dataset.classes)
        _align_imagefolder_labels(train_dataset, class_names, "train")
        _align_imagefolder_labels(test_dataset, class_names, "test")
    else:
        supported = ", ".join(DATASET_CHOICES)
        raise ValueError(
            f"Unknown dataset {dataset_name!r}. Choose one of: {supported}."
        )

    print(f"Dataset: {name}; classes: {len(class_names)}")
    print(f"Train images: {len(train_dataset):,}; test images: {len(test_dataset):,}")
    return DatasetBundle(train_dataset, test_dataset, class_names)


def _resolve_split_path(
    root: Path,
    split_override: str | Path | None,
    default_split: str,
) -> Path:
    split_path = Path(split_override).expanduser() if split_override else Path(default_split)
    if not split_path.is_absolute():
        split_path = root / split_path
    if not split_path.is_dir():
        raise FileNotFoundError(
            f"Dataset split directory not found: {split_path}. "
            "Expected one class subdirectory per label; set --train-dir and "
            "--test-dir if this dataset uses different split directory names."
        )
    return split_path


def _align_imagefolder_labels(
    dataset: Any,
    class_names: list[str],
    split_name: str,
) -> None:
    class_to_idx = {class_name: index for index, class_name in enumerate(class_names)}
    unknown_classes = sorted(set(dataset.classes) - set(class_to_idx))
    if unknown_classes:
        raise ValueError(
            f"{split_name} split contains classes missing from the training split: "
            f"{unknown_classes}"
        )

    remapped_samples = [
        (path, class_to_idx[dataset.classes[label]])
        for path, label in dataset.samples
    ]
    dataset.classes = class_names
    dataset.class_to_idx = class_to_idx
    dataset.samples = remapped_samples
    dataset.imgs = remapped_samples
    dataset.targets = [label for _, label in remapped_samples]

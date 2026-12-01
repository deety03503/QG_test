"""Dataset definitions and transforms adapted from CVPR26-QKD-main/utils/data.py."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np


DATASET_CHOICES = (
    "cifar10",
    "cifar100",
    "cifar224",
    "imagenet1000",
    "imagenet100",
    "imagenetr",
    "imageneta",
    "cub",
    "objectnet",
    "omnibenchmark",
    "vtab",
)


def split_images_labels(imgs: Sequence[tuple[str, int]]) -> tuple[np.ndarray, np.ndarray]:
    """Split ImageFolder ``imgs``/``samples`` pairs into path and label arrays."""
    images = []
    labels = []
    for path, label in imgs:
        images.append(path)
        labels.append(label)
    return np.array(images), np.array(labels, dtype=np.int64)


def build_transform_coda_prompt(is_train: bool, args: Mapping[str, Any] | None = None) -> list[Any]:
    from torchvision import transforms

    if is_train:
        return [
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
        ]

    dataset_name = str((args or {}).get("dataset", ""))
    if dataset_name.startswith("imagenet"):
        return [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
        ]
    return [
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
    ]


def build_transform(is_train: bool, args: Mapping[str, Any] | None = None) -> list[Any]:
    from torchvision import transforms

    input_size = int((args or {}).get("input_size", 224))
    resize_im = input_size > 32
    if is_train:
        scale = (0.05, 1.0)
        ratio = (3.0 / 4.0, 4.0 / 3.0)
        return [
            transforms.RandomResizedCrop(input_size, scale=scale, ratio=ratio),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
        ]

    t: list[Any] = []
    if resize_im:
        size = int((256 / 224) * input_size)
        interp_enum = getattr(transforms, "InterpolationMode", None)
        bicubic = interp_enum.BICUBIC if interp_enum is not None else 3
        t.append(transforms.Resize(size, interpolation=bicubic))
        t.append(transforms.CenterCrop(input_size))
    t.append(transforms.ToTensor())
    return t


def _resolve_cifar_root(args: Mapping[str, Any] | None) -> Path:
    configured = (args or {}).get("data_root") or os.environ.get("QKD_DATA_ROOT") or os.environ.get("QKD_CIFAR100_ROOT")
    if configured:
        return Path(configured).expanduser()
    kaggle_working = Path("/kaggle/working")
    if kaggle_working.is_dir():
        return kaggle_working / "datasets"
    datasets_root = Path("/datasets")
    if datasets_root.is_dir() and os.access(datasets_root, os.W_OK):
        return datasets_root
    return Path("./data")


def _check_split_pair(
    base: Path,
    train_override: str | Path | None,
    test_override: str | Path | None,
    default_splits: tuple[str, str],
    alt_test_splits: tuple[str, ...] = (),
) -> tuple[Path, Path] | None:
    train_rel = Path(train_override).expanduser() if train_override else Path(default_splits[0])
    train_path = train_rel if train_rel.is_absolute() else base / train_rel
    if not train_path.is_dir():
        return None

    test_candidates = [Path(test_override).expanduser()] if test_override else [
        Path(default_splits[1]),
        *(Path(alt) for alt in alt_test_splits),
    ]
    for test_rel in test_candidates:
        test_path = test_rel if test_rel.is_absolute() else base / test_rel
        if test_path.is_dir():
            return train_path, test_path
    return None


def _resolve_folder_splits(
    dataset_label: str,
    args: Mapping[str, Any] | None,
    subdirs: tuple[str, ...],
    default_splits: tuple[str, str] = ("train", "test"),
    alt_test_splits: tuple[str, ...] = (),
) -> tuple[Path, Path]:
    cfg = args or {}
    train_override = cfg.get("train_dir")
    test_override = cfg.get("test_dir")
    configured_root = cfg.get("data_root") or os.environ.get("QKD_DATA_ROOT")

    if configured_root:
        root = Path(configured_root).expanduser()
        found = _check_split_pair(root, train_override, test_override, default_splits, alt_test_splits)
        if found is not None:
            return found
        for subdir in subdirs:
            found = _check_split_pair(root / subdir, train_override, test_override, default_splits, alt_test_splits)
            if found is not None:
                return found

        # On Kaggle, if a default/non-existent data_root was left in place, also scan /kaggle/input.
        kaggle_found = _scan_kaggle_input(subdirs, train_override, test_override, default_splits, alt_test_splits)
        if kaggle_found is not None:
            return kaggle_found

        if cfg.get("download") and not cfg.get("_resolving_after_download"):
            from qkd.data.download import ensure_dataset

            dl_cfg = dict(cfg)
            dl_cfg["dataset"] = dataset_label
            dl_cfg["download"] = False
            dl_cfg["_resolving_after_download"] = True
            resolved_root = ensure_dataset(dl_cfg, download_root=root)
            found = _check_split_pair(resolved_root, train_override, test_override, default_splits, alt_test_splits)
            if found is not None:
                return found

        expected_train = Path(train_override) if train_override else root / default_splits[0]
        expected_test = Path(test_override) if test_override else root / default_splits[1]
        raise FileNotFoundError(
            f"Dataset {dataset_label!r} split directories not found under {root}. "
            f"Expected {expected_train} and {expected_test} (or under {root / subdirs[0]})."
        )

    for base_root in (Path("/datasets"), Path("./datasets"), Path("./data")):
        for subdir in subdirs:
            found = _check_split_pair(base_root / subdir, train_override, test_override, default_splits, alt_test_splits)
            if found is not None:
                return found
        found = _check_split_pair(base_root, train_override, test_override, default_splits, alt_test_splits)
        if found is not None and base_root != Path("/datasets"):
            return found

    kaggle_found = _scan_kaggle_input(subdirs, train_override, test_override, default_splits, alt_test_splits)
    if kaggle_found is not None:
        return kaggle_found

    if cfg.get("download") and not cfg.get("_resolving_after_download"):
        from qkd.data.download import ensure_dataset

        dl_cfg = dict(cfg)
        dl_cfg["dataset"] = dataset_label
        dl_cfg["download"] = False
        dl_cfg["_resolving_after_download"] = True
        resolved_root = ensure_dataset(dl_cfg)
        found = _check_split_pair(resolved_root, train_override, test_override, default_splits, alt_test_splits)
        if found is not None:
            return found

    default_base = Path("/datasets") / subdirs[0]
    raise FileNotFoundError(
        f"Dataset {dataset_label!r} not found. Place class folders in "
        f"{default_base / default_splits[0]} and {default_base / default_splits[1]}, "
        "mount the dataset in /kaggle/input, or set data_root / --data-root."
    )


def _scan_kaggle_input(
    subdirs: tuple[str, ...],
    train_override: str | Path | None,
    test_override: str | Path | None,
    default_splits: tuple[str, str],
    alt_test_splits: tuple[str, ...],
) -> tuple[Path, Path] | None:
    input_root = Path("/kaggle/input")
    if not input_root.is_dir():
        return None

    keywords = {
        token.lower()
        for subdir in subdirs
        for token in subdir.replace("\\", "/").split("/")
        if token
    }
    mounts = [p for p in sorted(input_root.iterdir()) if p.is_dir()]
    prioritized = sorted(
        mounts,
        key=lambda p: 0 if any(k in p.name.lower() for k in keywords) else 1,
    )
    for mount in prioritized:
        candidates = [mount]
        for subdir in subdirs:
            candidates.append(mount / subdir)
        try:
            children = [p for p in sorted(mount.iterdir()) if p.is_dir()]
        except OSError:
            children = []
        candidates.extend(children)
        for child in children:
            for subdir in subdirs:
                candidates.append(child / subdir)
        for candidate in candidates:
            found = _check_split_pair(candidate, train_override, test_override, default_splits, alt_test_splits)
            if found is not None:
                return found
    return None


def _load_imagefolder_splits(train_dir: Path, test_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from torchvision import datasets

    train_dset = datasets.ImageFolder(str(train_dir))
    test_dset = datasets.ImageFolder(str(test_dir))

    train_classes = list(getattr(train_dset, "classes", []))
    test_classes = list(getattr(test_dset, "classes", []))
    train_imgs = getattr(train_dset, "imgs", getattr(train_dset, "samples", []))
    test_imgs = getattr(test_dset, "imgs", getattr(test_dset, "samples", []))

    if train_classes and test_classes and train_classes != test_classes:
        class_to_idx = {name: idx for idx, name in enumerate(train_classes)}
        unknown = sorted(set(test_classes) - set(class_to_idx))
        if unknown:
            raise ValueError(
                f"test split at {test_dir} contains classes missing from train split: {unknown}"
            )
        test_imgs = [
            (path, class_to_idx[test_classes[label]])
            for path, label in test_imgs
        ]

    train_data, train_targets = split_images_labels(train_imgs)
    test_data, test_targets = split_images_labels(test_imgs)
    return train_data, train_targets, test_data, test_targets


class iData:
    train_trsf: list[Any] = []
    test_trsf: list[Any] = []
    common_trsf: list[Any] = []
    class_order: list[int] | None = None
    use_path: bool = False

    def __init__(self, args: Mapping[str, Any] | None = None) -> None:
        self.args = dict(args) if args is not None else {}
        self.train_data: Any = None
        self.train_targets: np.ndarray = np.array([], dtype=np.int64)
        self.test_data: Any = None
        self.test_targets: np.ndarray = np.array([], dtype=np.int64)

    def download_data(self) -> None:
        raise NotImplementedError


class iCIFAR10(iData):
    use_path = False
    class_order = np.arange(10).tolist()

    def __init__(self, args: Mapping[str, Any] | None = None) -> None:
        super().__init__(args)
        from torchvision import transforms

        if int(self.args.get("input_size", 224)) == 32:
            self.train_trsf = [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=63 / 255),
            ]
            self.test_trsf = []
            self.common_trsf = [
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.4914, 0.4822, 0.4465),
                    std=(0.2023, 0.1994, 0.2010),
                ),
            ]
        elif self.args.get("model_name") == "coda_prompt":
            self.train_trsf = build_transform_coda_prompt(True, self.args)
            self.test_trsf = build_transform_coda_prompt(False, self.args)
            self.common_trsf = []
        else:
            self.train_trsf = build_transform(True, self.args)
            self.test_trsf = build_transform(False, self.args)
            self.common_trsf = []

    def download_data(self) -> None:
        from torchvision import datasets

        root = _resolve_cifar_root(self.args)
        cifar_cls = getattr(datasets, "CIFAR10", None) or datasets.cifar.CIFAR10
        train_dataset = cifar_cls(str(root), train=True, download=True)
        test_dataset = cifar_cls(str(root), train=False, download=True)
        self.train_data = getattr(train_dataset, "data", np.zeros((len(train_dataset.targets), 32, 32, 3), dtype=np.uint8))
        self.train_targets = np.array(train_dataset.targets, dtype=np.int64)
        self.test_data = getattr(test_dataset, "data", np.zeros((len(test_dataset.targets), 32, 32, 3), dtype=np.uint8))
        self.test_targets = np.array(test_dataset.targets, dtype=np.int64)


class iCIFAR100(iData):
    use_path = False
    class_order = np.arange(100).tolist()

    def __init__(self, args: Mapping[str, Any] | None = None) -> None:
        super().__init__(args)
        from torchvision import transforms

        if int(self.args.get("input_size", 224)) == 32:
            self.train_trsf = [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=63 / 255),
                transforms.ToTensor(),
            ]
            self.test_trsf = [transforms.ToTensor()]
            self.common_trsf = [
                transforms.Normalize(
                    mean=(0.5071, 0.4867, 0.4408),
                    std=(0.2675, 0.2565, 0.2761),
                ),
            ]
        elif self.args.get("model_name") == "coda_prompt":
            self.train_trsf = build_transform_coda_prompt(True, self.args)
            self.test_trsf = build_transform_coda_prompt(False, self.args)
            self.common_trsf = []
        else:
            self.train_trsf = build_transform(True, self.args)
            self.test_trsf = build_transform(False, self.args)
            self.common_trsf = []

    def download_data(self) -> None:
        from torchvision import datasets

        root = _resolve_cifar_root(self.args)
        cifar_cls = getattr(datasets, "CIFAR100", None) or datasets.cifar.CIFAR100
        train_dataset = cifar_cls(str(root), train=True, download=True)
        test_dataset = cifar_cls(str(root), train=False, download=True)
        self.train_data = getattr(train_dataset, "data", np.zeros((len(train_dataset.targets), 32, 32, 3), dtype=np.uint8))
        self.train_targets = np.array(train_dataset.targets, dtype=np.int64)
        self.test_data = getattr(test_dataset, "data", np.zeros((len(test_dataset.targets), 32, 32, 3), dtype=np.uint8))
        self.test_targets = np.array(test_dataset.targets, dtype=np.int64)


class iCIFAR224(iData):
    use_path = False
    class_order = np.arange(100).tolist()

    def __init__(self, args: Mapping[str, Any] | None = None) -> None:
        super().__init__(args)
        if self.args.get("model_name") == "coda_prompt":
            self.train_trsf = build_transform_coda_prompt(True, self.args)
            self.test_trsf = build_transform_coda_prompt(False, self.args)
        else:
            self.train_trsf = build_transform(True, self.args)
            self.test_trsf = build_transform(False, self.args)
        self.common_trsf = []
        self.class_order = np.arange(100).tolist()

    def download_data(self) -> None:
        from torchvision import datasets

        root = _resolve_cifar_root(self.args)
        cifar_cls = getattr(datasets, "CIFAR100", None) or datasets.cifar.CIFAR100
        train_dataset = cifar_cls(str(root), train=True, download=True)
        test_dataset = cifar_cls(str(root), train=False, download=True)
        self.train_data = getattr(train_dataset, "data", np.zeros((len(train_dataset.targets), 32, 32, 3), dtype=np.uint8))
        self.train_targets = np.array(train_dataset.targets, dtype=np.int64)
        self.test_data = getattr(test_dataset, "data", np.zeros((len(test_dataset.targets), 32, 32, 3), dtype=np.uint8))
        self.test_targets = np.array(test_dataset.targets, dtype=np.int64)


class iImageNet1000(iData):
    use_path = True
    class_order = np.arange(1000).tolist()

    def __init__(self, args: Mapping[str, Any] | None = None) -> None:
        super().__init__(args)
        from torchvision import transforms

        self.train_trsf = [
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=63 / 255),
        ]
        self.test_trsf = [
            transforms.Resize(256),
            transforms.CenterCrop(224),
        ]
        self.common_trsf = [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]

    def download_data(self) -> None:
        train_dir, test_dir = _resolve_folder_splits(
            "imagenet1000",
            self.args,
            subdirs=("imagenet1000", "imagenet-1k", "imagenet"),
            default_splits=("train", "val"),
            alt_test_splits=("test",),
        )
        self.train_data, self.train_targets, self.test_data, self.test_targets = _load_imagefolder_splits(
            train_dir, test_dir
        )


class iImageNet100(iData):
    use_path = True
    class_order = np.arange(100).tolist()

    def __init__(self, args: Mapping[str, Any] | None = None) -> None:
        super().__init__(args)
        self.train_trsf = build_transform(True, self.args)
        self.test_trsf = build_transform(False, self.args)
        self.common_trsf = []

    def download_data(self) -> None:
        train_dir, test_dir = _resolve_folder_splits(
            "imagenet100",
            self.args,
            subdirs=("imagenet100_subset", "imagenet100", "imagenet-100"),
            default_splits=("train", "eval"),
            alt_test_splits=("val", "test"),
        )
        self.train_data, self.train_targets, self.test_data, self.test_targets = _load_imagefolder_splits(
            train_dir, test_dir
        )


class iImageNetR(iData):
    use_path = True
    class_order = np.arange(200).tolist()

    def __init__(self, args: Mapping[str, Any] | None = None) -> None:
        super().__init__(args)
        if self.args.get("model_name") == "coda_prompt":
            self.train_trsf = build_transform_coda_prompt(True, self.args)
            self.test_trsf = build_transform_coda_prompt(False, self.args)
        else:
            self.train_trsf = build_transform(True, self.args)
            self.test_trsf = build_transform(False, self.args)
        self.common_trsf = []
        self.class_order = np.arange(200).tolist()

    def download_data(self) -> None:
        train_dir, test_dir = _resolve_folder_splits(
            "imagenetr",
            self.args,
            subdirs=("imagenet-r", "imagenetr"),
            default_splits=("train", "test"),
        )
        self.train_data, self.train_targets, self.test_data, self.test_targets = _load_imagefolder_splits(
            train_dir, test_dir
        )


class iImageNetA(iData):
    use_path = True
    class_order = np.arange(200).tolist()

    def __init__(self, args: Mapping[str, Any] | None = None) -> None:
        super().__init__(args)
        self.train_trsf = build_transform(True, self.args)
        self.test_trsf = build_transform(False, self.args)
        self.common_trsf = []
        self.class_order = np.arange(200).tolist()

    def download_data(self) -> None:
        train_dir, test_dir = _resolve_folder_splits(
            "imageneta",
            self.args,
            subdirs=("imagenet-a", "imageneta", "ina"),
            default_splits=("train", "test"),
        )
        self.train_data, self.train_targets, self.test_data, self.test_targets = _load_imagefolder_splits(
            train_dir, test_dir
        )


class CUB(iData):
    use_path = True
    class_order = np.arange(200).tolist()

    def __init__(self, args: Mapping[str, Any] | None = None) -> None:
        super().__init__(args)
        self.train_trsf = build_transform(True, self.args)
        self.test_trsf = build_transform(False, self.args)
        self.common_trsf = []

    def download_data(self) -> None:
        train_dir, test_dir = _resolve_folder_splits(
            "cub",
            self.args,
            subdirs=("cub", "cub200", "CUB_200_2011"),
            default_splits=("train", "test"),
        )
        self.train_data, self.train_targets, self.test_data, self.test_targets = _load_imagefolder_splits(
            train_dir, test_dir
        )


class objectnet(iData):
    use_path = True
    class_order = np.arange(200).tolist()

    def __init__(self, args: Mapping[str, Any] | None = None) -> None:
        super().__init__(args)
        self.train_trsf = build_transform(True, self.args)
        self.test_trsf = build_transform(False, self.args)
        self.common_trsf = []

    def download_data(self) -> None:
        train_dir, test_dir = _resolve_folder_splits(
            "objectnet",
            self.args,
            subdirs=("objectnet",),
            default_splits=("train", "test"),
        )
        self.train_data, self.train_targets, self.test_data, self.test_targets = _load_imagefolder_splits(
            train_dir, test_dir
        )


class omnibenchmark(iData):
    use_path = True
    class_order = np.arange(300).tolist()

    def __init__(self, args: Mapping[str, Any] | None = None) -> None:
        super().__init__(args)
        self.train_trsf = build_transform(True, self.args)
        self.test_trsf = build_transform(False, self.args)
        self.common_trsf = []

    def download_data(self) -> None:
        train_dir, test_dir = _resolve_folder_splits(
            "omnibenchmark",
            self.args,
            subdirs=("omnibenchmark", "omni"),
            default_splits=("train", "test"),
        )
        self.train_data, self.train_targets, self.test_data, self.test_targets = _load_imagefolder_splits(
            train_dir, test_dir
        )


class vtab(iData):
    use_path = True
    class_order = np.arange(50).tolist()

    def __init__(self, args: Mapping[str, Any] | None = None) -> None:
        super().__init__(args)
        if self.args.get("model_name") == "coda_prompt":
            self.train_trsf = build_transform_coda_prompt(True, self.args)
            self.test_trsf = build_transform_coda_prompt(False, self.args)
        else:
            self.train_trsf = build_transform(True, self.args)
            self.test_trsf = build_transform(False, self.args)
        self.common_trsf = []
        self.class_order = np.arange(50).tolist()

    def download_data(self) -> None:
        train_dir, test_dir = _resolve_folder_splits(
            "vtab",
            self.args,
            subdirs=("vtab-cil/vtab", "vtab-cil", "vtab"),
            default_splits=("train", "test"),
        )
        self.train_data, self.train_targets, self.test_data, self.test_targets = _load_imagefolder_splits(
            train_dir, test_dir
        )

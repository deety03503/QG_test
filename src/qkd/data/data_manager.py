"""DataManager and DummyDataset ported from CVPR26-QKD-main/utils/data_manager.py."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from qkd.data.data import (
    CUB,
    iCIFAR10,
    iCIFAR100,
    iCIFAR224,
    iData,
    iImageNet100,
    iImageNet1000,
    iImageNetA,
    iImageNetR,
    objectnet,
    omnibenchmark,
    vtab,
)


class DataManager:
    """Manage class-incremental ordering, label remapping, and per-task datasets."""

    def __init__(
        self,
        dataset_name: str,
        shuffle: bool,
        seed: int,
        init_cls: int,
        increment: int,
        args: Mapping[str, Any] | None = None,
    ) -> None:
        self.args = dict(args) if args is not None else {}
        self.dataset_name = dataset_name
        self._setup_data(dataset_name, shuffle, seed)

        if increment <= 0:
            raise ValueError("increment must be positive")
        if init_cls < 0:
            raise ValueError("init_cls must be non-negative")
        first_cls = increment if init_cls == 0 else init_cls
        assert first_cls <= len(self._class_order), "No enough classes."

        self._increments = [first_cls]
        while sum(self._increments) + increment < len(self._class_order):
            self._increments.append(increment)
        offset = len(self._class_order) - sum(self._increments)
        if offset > 0:
            self._increments.append(offset)

    @property
    def nb_tasks(self) -> int:
        return len(self._increments)

    def get_task_size(self, task: int) -> int:
        return self._increments[task]

    @property
    def nb_classes(self) -> int:
        return len(self._class_order)

    def get_dataset(
        self,
        indices: Iterable[int],
        source: str,
        mode: str,
        appendent: tuple[np.ndarray, np.ndarray] | None = None,
        ret_data: bool = False,
        m_rate: float | None = None,
    ) -> Any:
        from torchvision import transforms

        if source == "train":
            x, y = self._train_data, self._train_targets
        elif source == "test":
            x, y = self._test_data, self._test_targets
        else:
            raise ValueError(f"Unknown data source {source}.")

        if mode == "train":
            trsf = transforms.Compose([*self._train_trsf, *self._common_trsf])
        elif mode == "flip":
            trsf = transforms.Compose(
                [
                    *self._test_trsf,
                    transforms.RandomHorizontalFlip(p=1.0),
                    *self._common_trsf,
                ]
            )
        elif mode == "test":
            trsf = transforms.Compose([*self._test_trsf, *self._common_trsf])
        else:
            raise ValueError(f"Unknown mode {mode}.")

        data, targets = [], []
        for idx in indices:
            if m_rate is None:
                class_data, class_targets = self._select(
                    x, y, low_range=idx, high_range=idx + 1
                )
            else:
                class_data, class_targets = self._select_rmm(
                    x, y, low_range=idx, high_range=idx + 1, m_rate=m_rate
                )
            data.append(class_data)
            targets.append(class_targets)

        if appendent is not None and len(appendent) != 0:
            appendent_data, appendent_targets = appendent
            data.append(appendent_data)
            targets.append(appendent_targets)

        data_arr = np.concatenate(data)
        targets_arr = np.concatenate(targets)

        if ret_data:
            return data_arr, targets_arr, DummyDataset(data_arr, targets_arr, trsf, self.use_path)
        return DummyDataset(data_arr, targets_arr, trsf, self.use_path)

    def get_dataset_with_split(
        self,
        indices: Iterable[int],
        source: str,
        mode: str,
        appendent: tuple[np.ndarray, np.ndarray] | None = None,
        val_samples_per_class: int = 0,
    ) -> tuple["DummyDataset", "DummyDataset"]:
        from torchvision import transforms

        if source == "train":
            x, y = self._train_data, self._train_targets
        elif source == "test":
            x, y = self._test_data, self._test_targets
        else:
            raise ValueError(f"Unknown data source {source}.")

        if mode == "train":
            trsf = transforms.Compose([*self._train_trsf, *self._common_trsf])
        elif mode == "test":
            trsf = transforms.Compose([*self._test_trsf, *self._common_trsf])
        else:
            raise ValueError(f"Unknown mode {mode}.")

        train_data, train_targets = [], []
        val_data, val_targets = [], []
        for idx in indices:
            class_data, class_targets = self._select(
                x, y, low_range=idx, high_range=idx + 1
            )
            val_indx = np.random.choice(
                len(class_data), val_samples_per_class, replace=False
            )
            train_indx = list(set(np.arange(len(class_data))) - set(val_indx))
            val_data.append(class_data[val_indx])
            val_targets.append(class_targets[val_indx])
            train_data.append(class_data[train_indx])
            train_targets.append(class_targets[train_indx])

        if appendent is not None:
            appendent_data, appendent_targets = appendent
            for idx in range(0, int(np.max(appendent_targets)) + 1):
                append_data, append_targets = self._select(
                    appendent_data, appendent_targets, low_range=idx, high_range=idx + 1
                )
                val_indx = np.random.choice(
                    len(append_data), val_samples_per_class, replace=False
                )
                train_indx = list(set(np.arange(len(append_data))) - set(val_indx))
                val_data.append(append_data[val_indx])
                val_targets.append(append_targets[val_indx])
                train_data.append(append_data[train_indx])
                train_targets.append(append_targets[train_indx])

        train_data_arr = np.concatenate(train_data)
        train_targets_arr = np.concatenate(train_targets)
        val_data_arr = np.concatenate(val_data)
        val_targets_arr = np.concatenate(val_targets)

        return (
            DummyDataset(train_data_arr, train_targets_arr, trsf, self.use_path),
            DummyDataset(val_data_arr, val_targets_arr, trsf, self.use_path),
        )

    def _setup_data(self, dataset_name: str, shuffle: bool, seed: int) -> None:
        idata = _get_idata(dataset_name, self.args)
        idata.download_data()

        self._train_data, self._train_targets = idata.train_data, idata.train_targets
        self._test_data, self._test_targets = idata.test_data, idata.test_targets
        self.use_path = idata.use_path

        self._train_trsf = idata.train_trsf
        self._test_trsf = idata.test_trsf
        self._common_trsf = idata.common_trsf

        unique_classes = np.unique(self._train_targets).tolist()
        order = [i for i in range(len(unique_classes))]
        if shuffle:
            np.random.seed(seed)
            order = np.random.permutation(len(order)).tolist()
        elif idata.class_order is not None:
            order = list(idata.class_order[: len(order)])
        self._class_order = order
        logging.info("Class order: %s", self._class_order)

        self._train_targets = _map_new_class_index(self._train_targets, self._class_order)
        self._test_targets = _map_new_class_index(self._test_targets, self._class_order)

    def _select(
        self, x: np.ndarray, y: np.ndarray, low_range: int, high_range: int
    ) -> tuple[np.ndarray, np.ndarray]:
        idxes = np.where(np.logical_and(y >= low_range, y < high_range))[0]
        return x[idxes], y[idxes]

    def _select_rmm(
        self,
        x: np.ndarray,
        y: np.ndarray,
        low_range: int,
        high_range: int,
        m_rate: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        assert m_rate is not None
        if m_rate != 0:
            idxes = np.where(np.logical_and(y >= low_range, y < high_range))[0]
            selected_idxes = np.random.randint(
                0, len(idxes), size=int((1 - m_rate) * len(idxes))
            )
            new_idxes = np.sort(idxes[selected_idxes])
        else:
            new_idxes = np.where(np.logical_and(y >= low_range, y < high_range))[0]
        return x[new_idxes], y[new_idxes]

    def getlen(self, index: int) -> int:
        y = self._train_targets
        return int(np.sum(y == index))


class DummyDataset(Dataset):
    """Dataset wrapper matching CVPR26-QKD-main returning ``(idx, image, label)``."""

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        trsf: Any,
        use_path: bool = False,
    ) -> None:
        assert len(images) == len(labels), "Data size error!"
        self.images = images
        self.labels = labels
        self.trsf = trsf
        self.use_path = use_path

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[int, Any, int]:
        if self.use_path:
            raw = pil_loader(self.images[idx])
        else:
            raw = Image.fromarray(self.images[idx])
        image = self.trsf(raw) if self.trsf is not None else raw
        label = int(self.labels[idx])
        return idx, image, label


def _map_new_class_index(y: np.ndarray, order: Sequence[int]) -> np.ndarray:
    lookup = {cls_id: new_idx for new_idx, cls_id in enumerate(order)}
    return np.array([lookup[int(cls_id)] for cls_id in y], dtype=np.int64)


def _get_idata(dataset_name: str, args: Mapping[str, Any] | None = None) -> iData:
    name = dataset_name.lower()
    if name == "cifar10":
        return iCIFAR10(args)
    if name == "cifar100":
        return iCIFAR100(args)
    if name == "imagenet1000":
        return iImageNet1000(args)
    if name == "imagenet100":
        return iImageNet100(args)
    if name == "cifar224":
        return iCIFAR224(args)
    if name == "imagenetr":
        return iImageNetR(args)
    if name == "imageneta":
        return iImageNetA(args)
    if name == "cub":
        return CUB(args)
    if name == "objectnet":
        return objectnet(args)
    if name == "omnibenchmark":
        return omnibenchmark(args)
    if name == "vtab":
        return vtab(args)
    raise NotImplementedError(f"Unknown dataset {dataset_name}.")


def pil_loader(path: str) -> Image.Image:
    with open(path, "rb") as f:
        img = Image.open(f)
        return img.convert("RGB")


def accimage_loader(path: str) -> Any:
    import accimage

    try:
        return accimage.Image(path)
    except OSError:
        return pil_loader(path)


def default_loader(path: str) -> Any:
    from torchvision import get_image_backend

    if get_image_backend() == "accimage":
        return accimage_loader(path)
    return pil_loader(path)

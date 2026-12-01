import sys
from types import SimpleNamespace

import numpy as np
import pytest

from main import build_runtime_config, ensure_dataset, load_cifar100, load_config
from qkd.data import DataManager, DummyDataset, OFFICIAL_DATASET_SOURCES
from qkd.data.datasets import load_dataset


def test_load_cifar100_downloads_both_splits_with_split_transforms(
    monkeypatch, tmp_path
) -> None:
    calls: list[dict[str, object]] = []
    train_transform = object()
    test_transform = object()

    class FakeCIFAR100:
        def __init__(self, **kwargs: object) -> None:
            calls.append(kwargs)
            self.targets = [0]
            self.classes = ["class-0"]

        def __len__(self) -> int:
            return len(self.targets)

    fake_datasets = SimpleNamespace(CIFAR100=FakeCIFAR100)
    monkeypatch.setitem(
        sys.modules,
        "torchvision",
        SimpleNamespace(datasets=fake_datasets, transforms=SimpleNamespace()),
    )

    train_dataset, test_dataset = load_cifar100(
        str(tmp_path),
        train_transform=train_transform,
        test_transform=test_transform,
    )

    assert train_dataset is not test_dataset
    assert calls == [
        {
            "root": str(tmp_path),
            "train": True,
            "download": True,
            "transform": train_transform,
        },
        {
            "root": str(tmp_path),
            "train": False,
            "download": True,
            "transform": test_transform,
        },
    ]


def test_imagefolder_test_labels_follow_training_class_ids(
    monkeypatch, tmp_path
) -> None:
    train_root = tmp_path / "train"
    test_root = tmp_path / "test"
    train_root.mkdir()
    test_root.mkdir()

    class FakeImageFolder:
        def __init__(self, root: str, transform: object = None) -> None:
            if root == str(train_root):
                self.classes = ["ant", "zebra"]
                self.samples = [("ant.png", 0), ("zebra.png", 1)]
            else:
                self.classes = ["zebra"]
                self.samples = [("zebra-test.png", 0)]

        def __len__(self) -> int:
            return len(self.samples)

    monkeypatch.setitem(
        sys.modules,
        "torchvision",
        SimpleNamespace(datasets=SimpleNamespace(ImageFolder=FakeImageFolder)),
    )

    loaded = load_dataset("cub", tmp_path)

    assert loaded.class_names == ["ant", "zebra"]
    assert loaded.train.targets == [0, 1]
    assert loaded.test.targets == [1]
    assert loaded.test.samples == [("zebra-test.png", 1)]


def test_data_manager_shuffles_remaps_and_slices_tasks(monkeypatch, tmp_path) -> None:
    class FakeCIFAR100:
        def __init__(self, root: str, train: bool, download: bool) -> None:
            self.data = np.zeros((8, 32, 32, 3), dtype=np.uint8)
            self.targets = [0, 1, 2, 3, 0, 1, 2, 3]

    fake_transforms = SimpleNamespace(
        RandomResizedCrop=lambda *a, **k: ("crop", a, k),
        RandomHorizontalFlip=lambda *a, **k: ("flip", a, k),
        Resize=lambda *a, **k: ("resize", a, k),
        CenterCrop=lambda *a, **k: ("center", a, k),
        ToTensor=lambda: "totensor",
        Compose=lambda ops: (lambda img: img),
    )
    monkeypatch.setitem(
        sys.modules,
        "torchvision",
        SimpleNamespace(
            datasets=SimpleNamespace(CIFAR100=FakeCIFAR100),
            transforms=fake_transforms,
        ),
    )

    dm = DataManager(
        "cifar224",
        shuffle=True,
        seed=1993,
        init_cls=2,
        increment=2,
        args={"data_root": str(tmp_path)},
    )
    assert dm.nb_classes == 4
    assert dm.nb_tasks == 2
    assert [dm.get_task_size(0), dm.get_task_size(1)] == [2, 2]

    task0_ds = dm.get_dataset(np.arange(0, 2), source="train", mode="train")
    assert isinstance(task0_ds, DummyDataset)
    assert len(task0_ds) == 4
    idx, image, label = task0_ds[0]
    assert idx == 0
    assert label in {0, 1}


@pytest.mark.parametrize(
    ("alias", "expected_dataset", "expected_init_cls", "expected_ffn"),
    [
        ("cifar", "cifar224", 10, 64),
        ("cub", "cub", 20, 64),
        ("ina", "imageneta", 20, 64),
        ("inr", "imagenetr", 20, 64),
        ("omni", "omnibenchmark", 30, 16),
        ("vtab", "vtab", 10, 16),
    ],
)
def test_load_config_resolves_all_exps(
    alias: str,
    expected_dataset: str,
    expected_init_cls: int,
    expected_ffn: int,
) -> None:
    cfg = load_config(alias)
    assert cfg["dataset"] == expected_dataset
    assert cfg["init_cls"] == expected_init_cls
    assert cfg["ffn_num"] == expected_ffn

    runtime_cfg = build_runtime_config(alias)
    assert runtime_cfg["dataset"] == expected_dataset


def test_ensure_dataset_extracts_wrapped_and_root_split_archives(
    monkeypatch, tmp_path
) -> None:
    import zipfile
    import qkd.data.download as dl_mod

    def fake_download(source, dest_path):
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(dest_path, "w") as zf:
            if source.dataset == "imagenetr":
                # Flat root layout matching official imagenet-r.zip
                zf.writestr("README.txt", "imagenet-r")
                zf.writestr("train/cls0/a.jpg", b"img")
                zf.writestr("test/cls0/b.jpg", b"img")
            else:
                # Wrapped subdir layout matching official ina.zip / cub.zip / vtab.zip
                zf.writestr(f"{source.canonical_subdir}/train/cls0/a.jpg", b"img")
                zf.writestr(f"{source.canonical_subdir}/test/cls0/b.jpg", b"img")
        return dest_path

    monkeypatch.setattr(dl_mod, "_download_official_archive", fake_download)

    cfg_inr = load_config("inr")
    resolved_inr = ensure_dataset(cfg_inr, download_root=tmp_path / "dl_inr")
    assert resolved_inr == tmp_path / "dl_inr" / "imagenet-r"
    assert (resolved_inr / "train" / "cls0").is_dir()
    assert (resolved_inr / "test" / "cls0").is_dir()
    assert cfg_inr["data_root"] == str(resolved_inr)
    assert not (tmp_path / "dl_inr" / "imagenet-r.zip").exists()

    cfg_ina = load_config("ina")
    resolved_ina = ensure_dataset(cfg_ina, download_root=tmp_path / "dl_ina")
    assert resolved_ina == tmp_path / "dl_ina" / "imagenet-a"
    assert (resolved_ina / "train" / "cls0").is_dir()
    assert (resolved_ina / "test" / "cls0").is_dir()
    assert cfg_ina["data_root"] == str(resolved_ina)
    assert set(OFFICIAL_DATASET_SOURCES) == {
        "cub",
        "imagenetr",
        "imageneta",
        "omnibenchmark",
        "vtab",
        "objectnet",
    }


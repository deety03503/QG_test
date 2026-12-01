import sys
from types import SimpleNamespace

from main import load_cifar100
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

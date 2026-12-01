"""Dataset managers, official benchmark downloaders, and iData benchmarks."""

from qkd.data.data import (
    CUB,
    DATASET_CHOICES,
    build_transform,
    build_transform_coda_prompt,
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
from qkd.data.data_manager import DataManager, DummyDataset, pil_loader
from qkd.data.datasets import DatasetBundle, load_dataset
from qkd.data.download import OFFICIAL_DATASET_SOURCES, OfficialDatasetSource, ensure_dataset

__all__ = [
    "CUB",
    "DATASET_CHOICES",
    "DataManager",
    "DatasetBundle",
    "DummyDataset",
    "OFFICIAL_DATASET_SOURCES",
    "OfficialDatasetSource",
    "build_transform",
    "build_transform_coda_prompt",
    "ensure_dataset",
    "iCIFAR10",
    "iCIFAR100",
    "iCIFAR224",
    "iData",
    "iImageNet100",
    "iImageNet1000",
    "iImageNetA",
    "iImageNetR",
    "load_dataset",
    "objectnet",
    "omnibenchmark",
    "pil_loader",
    "vtab",
]

"""Official dataset downloaders matching LAMDA-PILOT / RevisitingCIL / CVPR26-QKD-main."""

from __future__ import annotations

import http.cookiejar
import os
import tarfile
import urllib.request
import zipfile
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tqdm.auto import tqdm


@dataclass(frozen=True)
class OfficialDatasetSource:
    """Official benchmark archive metadata from LAMDA-PILOT / RevisitingCIL."""

    dataset: str
    archive_name: str
    canonical_subdir: str
    subdirs: tuple[str, ...]
    splits: tuple[str, str]
    gdrive_id: str | None
    gdrive_url: str | None
    onedrive_url: str
    filelist_url: str | None = None

    @property
    def gdrive_direct_url(self) -> str | None:
        if not self.gdrive_id:
            return None
        return (
            f"https://drive.usercontent.google.com/download"
            f"?id={self.gdrive_id}&export=download&confirm=t"
        )

    @property
    def onedrive_direct_url(self) -> str:
        sep = "&" if "?" in self.onedrive_url else "?"
        return f"{self.onedrive_url}{sep}download=1"


# Exact dataset URLs published in LAMDA-PILOT / RevisitingCIL / CVPR24-Ease (upstream of CVPR26-QKD-main).
OFFICIAL_DATASET_SOURCES: dict[str, OfficialDatasetSource] = {
    "cub": OfficialDatasetSource(
        dataset="cub",
        archive_name="cub.zip",
        canonical_subdir="cub",
        subdirs=("cub", "cub200", "CUB_200_2011"),
        splits=("train", "test"),
        gdrive_id="1XbUpnWpJPnItt5zQ6sHJnsjPncnNLvWb",
        gdrive_url="https://drive.google.com/file/d/1XbUpnWpJPnItt5zQ6sHJnsjPncnNLvWb/view?usp=sharing",
        onedrive_url="https://entuedu-my.sharepoint.com/:u:/g/personal/n2207876b_e_ntu_edu_sg/EVV4pT9VJ9pBrVs2x0lcwd0BlVQCtSrdbLVfhuajMry-lA?e=L6Wjsc",
    ),
    "imagenetr": OfficialDatasetSource(
        dataset="imagenetr",
        archive_name="imagenet-r.zip",
        canonical_subdir="imagenet-r",
        subdirs=("imagenet-r", "imagenetr"),
        splits=("train", "test"),
        gdrive_id="1SG4TbiL8_DooekztyCVK8mPmfhMo8fkR",
        gdrive_url="https://drive.google.com/file/d/1SG4TbiL8_DooekztyCVK8mPmfhMo8fkR/view?usp=sharing",
        onedrive_url="https://entuedu-my.sharepoint.com/:u:/g/personal/n2207876b_e_ntu_edu_sg/EU4jyLL29CtBsZkB6y-JSbgBzWF5YHhBAUz1Qw8qM2954A?e=hlWpNW",
    ),
    "imageneta": OfficialDatasetSource(
        dataset="imageneta",
        archive_name="ina.zip",
        canonical_subdir="imagenet-a",
        subdirs=("imagenet-a", "imageneta", "ina"),
        splits=("train", "test"),
        gdrive_id="19l52ua_vvTtttgVRziCZJjal0TPE9f2p",
        gdrive_url="https://drive.google.com/file/d/19l52ua_vvTtttgVRziCZJjal0TPE9f2p/view?usp=sharing",
        onedrive_url="https://entuedu-my.sharepoint.com/:u:/g/personal/n2207876b_e_ntu_edu_sg/ERYi36eg9b1KkfEplgFTW3gBg1otwWwkQPSml0igWBC46A?e=NiTUkL",
    ),
    "omnibenchmark": OfficialDatasetSource(
        dataset="omnibenchmark",
        archive_name="omnibenchmark.zip",
        canonical_subdir="omnibenchmark",
        subdirs=("omnibenchmark", "omni"),
        splits=("train", "test"),
        gdrive_id="1AbCP3zBMtv_TDXJypOCnOgX8hJmvJm3u",
        gdrive_url="https://drive.google.com/file/d/1AbCP3zBMtv_TDXJypOCnOgX8hJmvJm3u/view?usp=sharing",
        onedrive_url="https://entuedu-my.sharepoint.com/:u:/g/personal/n2207876b_e_ntu_edu_sg/EcoUATKl24JFo3jBMnTV2WcBwkuyBH0TmCAy6Lml1gOHJA?e=eCNcoA",
    ),
    "vtab": OfficialDatasetSource(
        dataset="vtab",
        archive_name="vtab.zip",
        canonical_subdir="vtab",
        subdirs=("vtab-cil/vtab", "vtab-cil", "vtab"),
        splits=("train", "test"),
        gdrive_id="1xUiwlnx4k0oDhYi26KL5KwrCAya-mvJ_",
        gdrive_url="https://drive.google.com/file/d/1xUiwlnx4k0oDhYi26KL5KwrCAya-mvJ_/view?usp=sharing",
        onedrive_url="https://entuedu-my.sharepoint.com/:u:/g/personal/n2207876b_e_ntu_edu_sg/EQyTP1nOIH5PrfhXtpPgKQ8BlEFW2Erda1t7Kdi3Al-ePw?e=Yt4RnV",
    ),
    "objectnet": OfficialDatasetSource(
        dataset="objectnet",
        archive_name="objnet.tgz",
        canonical_subdir="objectnet",
        subdirs=("objectnet",),
        splits=("train", "test"),
        gdrive_id=None,
        gdrive_url=None,
        onedrive_url="https://entuedu-my.sharepoint.com/:u:/g/personal/n2207876b_e_ntu_edu_sg/EZFv9uaaO1hBj7Y40KoCvYkBnuUZHnHnjMda6obiDpiIWw?e=4n8Kpy",
        filelist_url="https://drive.google.com/file/d/147Mta-HcENF6IhZ8dvPnZ93Romcie7T6/view?usp=sharing",
    ),
}

DATASET_NAME_ALIASES = {
    "cifar": "cifar224",
    "cub200": "cub",
    "ina": "imageneta",
    "imagenet-a": "imageneta",
    "inr": "imagenetr",
    "imagenet-r": "imagenetr",
    "omni": "omnibenchmark",
}


def _stream_download(url: str, dest_path: Path, desc: str) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")

    cookie_jar = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cookie_jar))
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})

    with opener.open(request, timeout=60) as response:
        content_type = response.headers.get("Content-Type", "")
        if "text/html" in content_type.lower():
            raise RuntimeError(
                f"Server returned HTML instead of binary archive ({content_type})."
            )
        total_bytes_raw = response.headers.get("Content-Length")
        total_bytes = int(total_bytes_raw) if total_bytes_raw and total_bytes_raw.isdigit() else None

        with (
            part_path.open("wb") as out_file,
            tqdm(
                total=total_bytes,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc=desc,
            ) as progress,
        ):
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out_file.write(chunk)
                progress.update(len(chunk))

    is_zip_name = dest_path.suffix.lower() == ".zip"
    if is_zip_name and not zipfile.is_zipfile(part_path):
        part_path.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded file for {desc} is not a valid ZIP archive.")
    if not is_zip_name and not tarfile.is_tarfile(part_path):
        part_path.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded file for {desc} is not a valid TAR archive.")

    part_path.replace(dest_path)


def _download_official_archive(source: OfficialDatasetSource, dest_path: Path) -> Path:
    if dest_path.is_file():
        is_valid = (
            zipfile.is_zipfile(dest_path)
            if dest_path.suffix.lower() == ".zip"
            else tarfile.is_tarfile(dest_path)
        )
        if is_valid:
            print(f"Found cached archive: {dest_path}")
            return dest_path
        dest_path.unlink(missing_ok=True)

    errors: list[str] = []
    if source.gdrive_direct_url is not None:
        print(f"Downloading {source.dataset!r} from official Google Drive ({source.gdrive_url})...")
        try:
            _stream_download(
                source.gdrive_direct_url,
                dest_path,
                desc=f"{source.archive_name} (Google Drive)",
            )
            return dest_path
        except Exception as exc:
            errors.append(f"Google Drive: {exc}")
            print(f"Google Drive download unavailable ({exc}); switching to official OneDrive mirror...")

    print(f"Downloading {source.dataset!r} from official OneDrive ({source.onedrive_url})...")
    try:
        _stream_download(
            source.onedrive_direct_url,
            dest_path,
            desc=f"{source.archive_name} (OneDrive)",
        )
        return dest_path
    except Exception as exc:
        errors.append(f"OneDrive: {exc}")
        joined = "; ".join(errors)
        raise RuntimeError(
            f"Failed to download {source.dataset!r} from official sources ({joined}). "
            f"Manual links: Google Drive={source.gdrive_url}, OneDrive={source.onedrive_url}"
        ) from exc


def _has_root_split(member_names: list[str], train_split: str) -> bool:
    prefix = f"{train_split}/"
    for name in member_names:
        normalized = name.replace("\\", "/").lstrip("./")
        if not normalized or normalized.startswith("__MACOSX/"):
            continue
        if normalized == train_split or normalized.startswith(prefix):
            return True
    return False


def _extract_archive(
    archive_path: Path,
    base_dir: Path,
    source: OfficialDatasetSource,
) -> None:
    if archive_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(archive_path, "r") as zf:
            names = zf.namelist()
            target_dir = (
                base_dir / source.canonical_subdir
                if _has_root_split(names, source.splits[0])
                else base_dir
            )
            target_dir.mkdir(parents=True, exist_ok=True)
            resolved_target = target_dir.resolve()
            members = [m for m in zf.infolist() if not m.filename.startswith("__MACOSX/")]
            for member in tqdm(members, desc=f"Extracting {archive_path.name}", unit="file"):
                member_dest = (target_dir / member.filename).resolve()
                if not member_dest.is_relative_to(resolved_target):
                    raise RuntimeError(f"Unsafe path in archive: {member.filename}")
                zf.extract(member, path=target_dir)
        return

    with tarfile.open(archive_path, "r:*") as tf:
        names = tf.getnames()
        target_dir = (
            base_dir / source.canonical_subdir
            if _has_root_split(names, source.splits[0])
            else base_dir
        )
        target_dir.mkdir(parents=True, exist_ok=True)
        resolved_target = target_dir.resolve()
        members = [m for m in tf.getmembers() if not m.name.startswith("__MACOSX/")]
        for member in tqdm(members, desc=f"Extracting {archive_path.name}", unit="file"):
            member_dest = (target_dir / member.name).resolve()
            if not member_dest.is_relative_to(resolved_target):
                raise RuntimeError(f"Unsafe path in archive: {member.name}")
            if "filter" in tarfile.TarFile.extract.__code__.co_varnames:
                tf.extract(member, path=target_dir, filter="data")
            else:
                tf.extract(member, path=target_dir)


def _default_writable_datasets_dir(cfg: Mapping[str, Any]) -> Path:
    configured = cfg.get("data_root") or os.environ.get("QKD_DATA_ROOT")
    if configured:
        candidate = Path(str(configured)).expanduser()
        if not str(candidate).replace("\\", "/").startswith("/kaggle/input"):
            return candidate
    if Path("/kaggle/working").is_dir():
        return Path("/kaggle/working/datasets")
    if Path("/datasets").is_dir() and os.access("/datasets", os.W_OK):
        return Path("/datasets")
    return Path("./datasets")


def ensure_dataset(
    cfg_or_dataset: MutableMapping[str, Any] | Mapping[str, Any] | str,
    download_root: str | Path | None = None,
    keep_archive: bool = False,
) -> Path:
    """Verify a benchmark dataset exists locally, or download it from official LAMDA-PILOT sources.

    Updates ``cfg['data_root']`` in-place when ``cfg_or_dataset`` is a mutable mapping and
    returns the resolved dataset root ``Path``.
    """
    from qkd.data.data import _resolve_cifar_root, _resolve_folder_splits

    if isinstance(cfg_or_dataset, str):
        cfg: dict[str, Any] = {"dataset": cfg_or_dataset}
        mutable_cfg: MutableMapping[str, Any] | None = None
    else:
        cfg = dict(cfg_or_dataset)
        mutable_cfg = cfg_or_dataset if isinstance(cfg_or_dataset, MutableMapping) else None

    if download_root is not None:
        cfg["data_root"] = str(download_root)

    raw_name = str(cfg.get("dataset", "cifar224")).strip().lower()
    dataset_name = DATASET_NAME_ALIASES.get(raw_name, raw_name)

    if dataset_name in {"cifar10", "cifar100", "cifar224"}:
        from torchvision import datasets

        root = Path(download_root).expanduser() if download_root else _resolve_cifar_root(cfg)
        root.mkdir(parents=True, exist_ok=True)
        cifar_cls = (
            getattr(datasets, "CIFAR10", None) or datasets.cifar.CIFAR10
            if dataset_name == "cifar10"
            else getattr(datasets, "CIFAR100", None) or datasets.cifar.CIFAR100
        )
        cifar_cls(str(root), train=True, download=True)
        cifar_cls(str(root), train=False, download=True)
        if mutable_cfg is not None:
            mutable_cfg["data_root"] = str(root)
        print(f"Dataset {dataset_name!r} is ready at: {root.resolve()}")
        return root

    folder_specs: dict[str, tuple[tuple[str, ...], tuple[str, str], tuple[str, ...]]] = {
        "imagenet1000": (("imagenet1000", "imagenet-1k", "imagenet"), ("train", "val"), ("test",)),
        "imagenet100": (("imagenet100_subset", "imagenet100", "imagenet-100"), ("train", "eval"), ("val", "test")),
        **{
            name: (src.subdirs, src.splits, ())
            for name, src in OFFICIAL_DATASET_SOURCES.items()
        },
    }
    if dataset_name not in folder_specs:
        raise ValueError(f"Unsupported dataset {dataset_name!r}.")

    subdirs, default_splits, alt_test_splits = folder_specs[dataset_name]
    try:
        train_dir, test_dir = _resolve_folder_splits(
            dataset_name,
            cfg,
            subdirs=subdirs,
            default_splits=default_splits,
            alt_test_splits=alt_test_splits,
        )
        resolved_root = train_dir.parent
        if mutable_cfg is not None:
            mutable_cfg["data_root"] = str(resolved_root)
        print(f"Dataset {dataset_name!r} already available at: {resolved_root} ({train_dir.name}/{test_dir.name})")
        return resolved_root
    except FileNotFoundError:
        pass

    if dataset_name not in OFFICIAL_DATASET_SOURCES:
        raise FileNotFoundError(
            f"Dataset {dataset_name!r} is not present locally and requires ImageNet license access "
            "from https://www.image-net.org/ (LAMDA ImageNet-100 filelist: "
            "https://drive.google.com/drive/folders/1RBrPGrZzd1bHU5YG8PjdfwpHANZR_lhJ?usp=sharing). "
            "Mount it in /kaggle/input or pass data_root."
        )

    source = OFFICIAL_DATASET_SOURCES[dataset_name]
    base_dir = Path(download_root).expanduser() if download_root else _default_writable_datasets_dir(cfg)
    base_dir.mkdir(parents=True, exist_ok=True)
    archive_path = base_dir / source.archive_name

    _download_official_archive(source, archive_path)
    _extract_archive(archive_path, base_dir, source)
    if not keep_archive:
        archive_path.unlink(missing_ok=True)

    check_cfg = dict(cfg)
    check_cfg["data_root"] = str(base_dir)
    train_dir, test_dir = _resolve_folder_splits(
        dataset_name,
        check_cfg,
        subdirs=subdirs,
        default_splits=default_splits,
        alt_test_splits=alt_test_splits,
    )
    resolved_root = train_dir.parent
    if mutable_cfg is not None:
        mutable_cfg["data_root"] = str(resolved_root)
    print(f"Dataset {dataset_name!r} downloaded and ready at: {resolved_root.resolve()}")
    return resolved_root

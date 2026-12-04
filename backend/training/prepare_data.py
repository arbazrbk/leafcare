"""
Build clean datasets for the 3 LeafCare models from the raw folders in backend/data.

It does not need TensorFlow, so it runs on this computer (Python 3.14 + Pillow):

    python backend/training/prepare_data.py              # scan + check, write CSV manifests
    python backend/training/prepare_data.py --export     # also write 224x224 copies for Colab

What it does, for each stage (leaf, health, disease):
  1. finds all images in the raw folders and gives each one a clean label
     (e.g. "Early_blight2" -> "Tomato___Early_blight")
  2. skips files TensorFlow cannot read (webp, raw camera files, ...)
  3. removes validation/test images that are copies (flips/rotations) of a
     training image, so the scores we report are honest
  4. writes backend/training/manifests/<stage>.csv  (filepath, label, split)
  5. with --export: saves every image as a 224x224 JPEG into
     backend/training/datasets/<stage folder>.zip, ready to upload to Google Drive for Colab
"""
import argparse
import csv
import io
import random
import re
import sys
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parent.parent      # backend/ (the Django project)
RAW_DIR = PROJECT_ROOT / "data"
OUT_DIR = PROJECT_ROOT / "training"

IMG_SIZE = (224, 224)           # must match LEAFCARE["IMG_SIZE"] in backend settings
READABLE = {".jpg", ".jpeg", ".jpe", ".jfif", ".png", ".bmp"}
SEED = 42


# ---------------------------------------------------------------------------
# Which raw folder becomes which label
# ---------------------------------------------------------------------------
# Stage 3 folder names in the raw data have no crop name and some repeat
# ("Early_blight1", "Early_blight2"). The crop was found from the original
# PlantVillage file codes and by looking at the photos.
# Two pairs are the same disease from two sources, so they are merged:
#   Common_Rust1 + Common_Rust2                 -> Corn___Common_rust
#   Haunglongbing + Yellow_dragon (= HLB name)  -> Citrus___Huanglongbing
DISEASE_LABELS = {
    "(including_sour)___powdery_mildew": "Cherry___Powdery_mildew",
    "anthracnose_fungal_leaf_disease": "General___Anthracnose",
    "bacterial_blight1": "Soybean___Bacterial_blight",
    "bacterial_blight2": "Rice___Bacterial_blight",
    "bacterial_spot1": "Peach___Bacterial_spot",
    "bacterial_spot2": "Pepper_bell___Bacterial_spot",
    "bacterial_spot3": "Tomato___Bacterial_spot",
    "black_rot1": "Apple___Black_rot",
    "black_rot2": "Grape___Black_rot",
    "blast_disease": "Rice___Blast",
    "brownspot": "Rice___Brown_spot",
    "cedar_rust": "Apple___Cedar_apple_rust",
    "cedar_rust1": "Apple___Cedar_apple_rust",          # name used in valid/
    "cercospora_leaf_blight": "Soybean___Cercospora_leaf_blight",
    "cercospora_leaf_spot gray_leaf_spot": "Corn___Cercospora_leaf_spot",
    "citrus canker": "Citrus___Canker",
    "citrus cankero": "Citrus___Canker",                  # name used in valid/
    "common_rust1": "Corn___Common_rust",
    "common_rust2": "Corn___Common_rust",
    "early_blight1": "Potato___Early_blight",
    "early_blight2": "Tomato___Early_blight",
    "esca_(black_measles)": "Grape___Esca_(Black_Measles)",
    "frogeyeo": "Soybean___Frogeye_leaf_spot",
    "haunglongbing_(citrus_greening)": "Citrus___Huanglongbing",
    "yellow_dragon_disease": "Citrus___Huanglongbing",
    "late_blight1": "Potato___Late_blight",
    "late_blight2": "Tomato___Late_blight",
    "leaf_blight_(isariopsis_leaf_spot)": "Grape___Leaf_blight",
    "leaf_mold": "Tomato___Leaf_Mold",
    "leaf_scorch": "Strawberry___Leaf_scorch",
    "mosaic_virus": "Tomato___Tomato_mosaic_virus",
    "northern_leaf_blight": "Corn___Northern_Leaf_Blight",
    "potassium_deficiency": "Soybean___Potassium_deficiency",
    "rust_disease": "Soybean___Rust",
    "scab_disease": "Apple___Apple_scab",
    "septoria_leaf_spot": "Tomato___Septoria_leaf_spot",
    "spider_mites two-spotted_spider_mite": "Tomato___Spider_mites",
    "squash___powdery_mildew": "Squash___Powdery_mildew",
    "target_spot": "Tomato___Target_Spot",
    "tungro": "Rice___Tungro",
    "yellow_leaf_curl_virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
}


@dataclass
class Source:
    """One raw split folder, e.g. backend/data/Augmented/Train."""
    split: str          # "train" | "pool" (pool = valid+test, split again later)
    folder: str         # relative to RAW_DIR


@dataclass
class StageSpec:
    name: str                       # leaf | health | disease
    export_folder: str              # folder name inside training/datasets/
    sources: list
    labels: dict                    # raw class folder (lower case) -> clean label
    val_from_train: float = 0.0     # carve validation out of train (by photo group)
    test_from_train: float = 0.0    # carve test out of train (by photo group)
    test_from_pool: float = 0.0     # split pool into val/test (by photo group)


STAGES = [
    StageSpec(
        name="leaf",
        export_folder="stage1_leaf",
        sources=[Source("train", "data/train"), Source("test", "data/test")],
        labels={"leaf": "leaf", "not_leaf": "not_leaf"},
        val_from_train=0.10,
    ),
    StageSpec(
        name="health",
        export_folder="stage2_health",
        # Augmented/Test is almost all flipped/rotated copies of Train photos
        # (2185 of 2220), so a clean test set is also carved out of Train.
        sources=[Source("train", "Augmented/Train"), Source("test", "Augmented/Test")],
        labels={"diseased": "diseased", "healthy": "healthy"},
        val_from_train=0.10,
        test_from_train=0.10,
    ),
    StageSpec(
        name="disease",
        export_folder="stage3_disease",
        sources=[
            Source("train", "New Plant Diseases Dataset(Augmented)/train"),
            # valid/ is very small for some classes (5-20 photos), so valid and
            # test are pooled and split again 50/50 per class.
            Source("pool", "New Plant Diseases Dataset(Augmented)/valid"),
            Source("pool", "New Plant Diseases Dataset(Augmented)/test"),
        ],
        labels=DISEASE_LABELS,
        test_from_pool=0.50,
    ),
]


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------
class PhotoGroup:
    """
    Copies of one photo (flips, rotations, ...) get the same group name, so a
    photo and its copies never end up in both train and test. Name patterns
    found in the raw data:
        abc___RS_LB 4640_180deg.JPG / ..._flipTB / ..._new30degFlipLR / ..._newPixel25
        20180424164428.jpg  ->  20180424164428_0_1338.png    (Keras ImageDataGenerator)
        93h.jpg             ->  aug_2_93h.jpg, aug_4_93h.jpg
        000051871_jpg.rf.fffd6b6e...  (Roboflow export: one hash per copy)
        "name (Custom)", "name copy"
    """
    PREFIX = re.compile(r"^aug_\d+_")
    SUFFIXES = [
        re.compile(r"\.rf\.[0-9a-f]+$"),
        re.compile(r"_(flip(lr|tb)|\d+deg|new\w*)$"),
        re.compile(r" \(custom\)$| copy$"),
        re.compile(r"_\d{1,3}_\d{1,5}$"),        # ImageDataGenerator: _<index>_<random>
    ]

    @classmethod
    def of(cls, label: str, path: Path) -> str:
        stem = cls.PREFIX.sub("", path.stem.lower())
        changed = True
        while changed:
            changed = False
            for pattern in cls.SUFFIXES:
                new = pattern.sub("", stem)
                if new and new != stem:
                    stem, changed = new, True
        return f"{label}/{stem}"


@dataclass
class ImageRecord:
    path: Path
    label: str
    split: str

    @cached_property
    def group(self) -> str:
        return PhotoGroup.of(self.label, self.path)

    def relative(self) -> str:
        return self.path.relative_to(RAW_DIR).as_posix()


@dataclass
class StageReport:
    name: str
    skipped_ext: Counter = field(default_factory=Counter)
    unknown_folders: set = field(default_factory=set)
    leaked_removed: int = 0
    export_failed: list = field(default_factory=list)

    def print(self, records: list):
        print(f"\n=== {self.name} ===")
        table = defaultdict(Counter)
        photos = defaultdict(set)
        for r in records:
            table[r.label][r.split] += 1
            photos[r.label].add(r.group)
        width = max((len(lbl) for lbl in table), default=10)
        print(f"  {'label':<{width}}  {'train':>7} {'val':>6} {'test':>6}  {'unique photos':>13}")
        for label in sorted(table):
            c = table[label]
            flag = "  <- few val/test photos" if min(c["val"], c["test"]) < 20 else ""
            print(f"  {label:<{width}}  {c['train']:>7} {c['val']:>6} {c['test']:>6}  {len(photos[label]):>13}{flag}")
        totals = Counter(r.split for r in records)
        unique = sum(len(g) for g in photos.values())
        print(f"  {'TOTAL':<{width}}  {totals['train']:>7} {totals['val']:>6} {totals['test']:>6}  {unique:>13}")
        print(f"  classes: {len(table)}")
        if self.skipped_ext:
            print(f"  skipped (unreadable type): {dict(self.skipped_ext)}")
        if self.unknown_folders:
            print(f"  folders not used: {sorted(self.unknown_folders)}")
        print(f"  val/test copies of train photos removed: {self.leaked_removed}")
        if self.export_failed:
            print(f"  broken images skipped in export: {len(self.export_failed)}")
            for path in self.export_failed[:10]:
                print(f"    {path}")


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------
class DatasetScanner:
    """Finds the images of one stage and labels them."""

    def __init__(self, raw_dir: Path):
        self.raw_dir = raw_dir

    def scan(self, spec: StageSpec, report: StageReport) -> list:
        records = []
        for source in spec.sources:
            base = self.raw_dir / source.folder
            if not base.is_dir():
                raise FileNotFoundError(f"Missing folder: {base}")
            for class_dir in sorted(p for p in base.iterdir() if p.is_dir()):
                label = spec.labels.get(class_dir.name.lower())
                if label is None:
                    report.unknown_folders.add(class_dir.name)
                    continue
                for path in class_dir.iterdir():
                    if not path.is_file():
                        continue
                    if path.suffix.lower() not in READABLE:
                        report.skipped_ext[path.suffix.lower()] += 1
                        continue
                    records.append(ImageRecord(path, label, source.split))
        return records


class SplitMaker:
    """Makes the train / val / test split, keeping each photo group in one split."""

    def __init__(self, seed: int = SEED):
        self.seed = seed

    def apply(self, spec: StageSpec, records: list, report: StageReport) -> list:
        records = self.remove_leaks(records, report)
        if spec.test_from_train:
            records = self.move_fraction(records, "train", "test", spec.test_from_train)
        if spec.val_from_train:
            # fraction of the original train size
            remaining = 1 - spec.test_from_train
            records = self.move_fraction(records, "train", "val", spec.val_from_train / remaining)
        if spec.test_from_pool:
            records = self.move_fraction(records, "pool", "test", spec.test_from_pool)
            for r in records:
                if r.split == "pool":
                    r.split = "val"
        return records

    @staticmethod
    def remove_leaks(records: list, report: StageReport) -> list:
        train_groups = {r.group for r in records if r.split == "train"}
        kept = [r for r in records if r.split == "train" or r.group not in train_groups]
        report.leaked_removed = len(records) - len(kept)
        return kept

    def move_fraction(self, records: list, from_split: str, to_split: str, fraction: float) -> list:
        """Move `fraction` of each label's photo groups from one split to another."""
        rng = random.Random(self.seed)
        groups_by_label = defaultdict(set)
        for r in records:
            if r.split == from_split:
                groups_by_label[r.label].add(r.group)

        moving = set()
        for label in sorted(groups_by_label):
            groups = sorted(groups_by_label[label])
            rng.shuffle(groups)
            moving.update(groups[: max(1, round(len(groups) * fraction))])

        for r in records:
            if r.split == from_split and r.group in moving:
                r.split = to_split
        return records


class ManifestWriter:
    """CSV with one row per image (opens in pandas: pd.read_csv)."""

    def __init__(self, folder: Path):
        self.folder = folder

    def write(self, spec: StageSpec, records: list) -> Path:
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / f"{spec.name}.csv"
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["filepath", "label", "split", "group"])
            for r in sorted(records, key=lambda r: (r.split, r.label, r.relative())):
                writer.writerow([r.relative(), r.label, r.split, r.group])
        return path


class ImageExporter:
    """
    Writes one zip per stage: training/datasets/<stage folder>.zip containing
    <stage folder>/<split>/<label>/<n>.jpg, each a 224x224 RGB JPEG.
    One zip instead of ~125k small files keeps OneDrive sync light and is
    easy to upload to Google Drive for Colab.
    """

    def __init__(self, out_root: Path, size=IMG_SIZE, workers: int = 8):
        self.out_root = out_root
        self.size = size
        self.workers = workers

    def export(self, spec: StageSpec, records: list, report: StageReport):
        self.out_root.mkdir(parents=True, exist_ok=True)
        zip_path = self.out_root / f"{spec.export_folder}.zip"
        tmp_path = zip_path.with_suffix(".zip.part")

        jobs, counters = [], Counter()
        for r in sorted(records, key=lambda r: r.relative()):
            counters[(r.split, r.label)] += 1
            name = f"{spec.export_folder}/{r.split}/{r.label}/{counters[(r.split, r.label)]:06d}.jpg"
            jobs.append((r.path, name))

        done = 0
        with zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_STORED) as zf, ThreadPoolExecutor(self.workers) as pool:
            for source, name, data in pool.map(self._convert, jobs, chunksize=64):
                done += 1
                if data is None:
                    report.export_failed.append(str(source))
                else:
                    zf.writestr(name, data)
                if done % 5000 == 0:
                    print(f"  {spec.name}: {done}/{len(jobs)} images", flush=True)
        tmp_path.replace(zip_path)
        print(f"  wrote {zip_path.relative_to(PROJECT_ROOT)} ({zip_path.stat().st_size / 1e6:.0f} MB)")

    def _convert(self, job):
        source, name = job
        try:
            with Image.open(source) as img:
                img = ImageOps.exif_transpose(img).convert("RGB")
                buffer = io.BytesIO()
                # same resize as the website (LeafImage.to_batch)
                img.resize(self.size).save(buffer, "JPEG", quality=92)
            return source, name, buffer.getvalue()
        except Exception:
            return source, name, None


class DataPreparer:
    def __init__(self, export: bool, only: list | None = None):
        self.export = export
        self.only = only
        self.scanner = DatasetScanner(RAW_DIR)
        self.splitter = SplitMaker()
        self.manifests = ManifestWriter(OUT_DIR / "manifests")
        self.exporter = ImageExporter(OUT_DIR / "datasets")

    def run(self):
        for spec in STAGES:
            if self.only and spec.name not in self.only:
                continue
            print(f"Scanning {spec.name} ...", flush=True)
            report = StageReport(spec.name)
            records = self.scanner.scan(spec, report)
            records = self.splitter.apply(spec, records, report)
            manifest = self.manifests.write(spec, records)
            if self.export:
                self.exporter.export(spec, records, report)
            report.print(records)
            print(f"  manifest: {manifest.relative_to(PROJECT_ROOT)}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--export", action="store_true", help="write 224x224 JPEG copies to training/datasets")
    parser.add_argument("--stage", action="append", choices=[s.name for s in STAGES],
                        help="only this stage (can repeat)")
    args = parser.parse_args(argv)
    DataPreparer(export=args.export, only=args.stage).run()


if __name__ == "__main__":
    sys.exit(main())

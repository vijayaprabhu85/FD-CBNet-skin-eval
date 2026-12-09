"""Put each downloaded dataset into the layout src/datasets_fdcb.py expects.

    python scripts/prepare_fdcb_data.py isic2019  --src <unzipped ISIC 2019 folder>   --dst data/isic2019
    python scripts/prepare_fdcb_data.py derm7pt   --src <release_v0 folder>           --dst data/derm7pt
    python scripts/prepare_fdcb_data.py ph2       --src <PH2Dataset folder>           --dst data/ph2
    python scripts/prepare_fdcb_data.py pad_ufes  --src <PAD-UFES-20 folder>          --dst data/pad_ufes20
    python scripts/prepare_fdcb_data.py fitz17k   --src <folder with fitzpatrick17k.csv> --dst data/fitzpatrick17k
    python scripts/prepare_fdcb_data.py skincon   --src <folder with SkinCon csvs>    --dst data/skincon
    python scripts/prepare_fdcb_data.py ddi       --src <unzipped DDI folder>         --dst data/ddi
    python scripts/prepare_fdcb_data.py resize    --dst data --max-side 320
    python scripts/prepare_fdcb_data.py check     --dst data

`fitz17k` downloads the images from the URLs in fitzpatrick17k.csv (needs internet; some links are dead,
the count is printed). `check` verifies every dataset and prints image counts.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

IMG = {".jpg", ".jpeg", ".png", ".bmp"}


def _copy_images(src: Path, dst: Path, keep_ext: bool = True, pattern: str = "*") -> int:
    dst.mkdir(parents=True, exist_ok=True); n = 0
    for p in src.rglob(pattern):
        if p.is_file() and p.suffix.lower() in IMG:
            t = dst / (p.name if keep_ext else f"{p.stem}.jpg")
            if not t.exists():
                shutil.copy2(p, t)
            n += 1
    return n


def _find(src: Path, glob: str) -> Path:
    f = next(src.rglob(glob), None)
    if f is None:
        sys.exit(f"{glob} not found under {src}")
    return f


def isic2019(src, dst):
    n = _copy_images(src, dst / "images")
    for g in ("*GroundTruth*.csv", "*Metadata*.csv"):
        f = _find(src, g); shutil.copy2(f, dst / f.name)
    gt = pd.read_csv(next(dst.glob("*GroundTruth*.csv")))
    if "image" not in gt.columns or n < 20000:
        sys.exit(f"ISIC 2019 looks incomplete ({n} images, GroundTruth columns {list(gt.columns)[:5]}); "
                 "the download probably failed")
    meta = pd.read_csv(next(dst.glob("*Metadata*.csv")))
    if "lesion_id" in meta.columns:
        print(f"ISIC 2019: {n} images; lesion_id present for {meta['lesion_id'].notna().sum()} of {len(meta)} images "
              "(images without lesion_id are grouped by image)")
    else:
        print(f"ISIC 2019: {n} images; WARNING metadata has no lesion_id column - splits fall back to image level")


def derm7pt(src, dst):
    meta = _find(src, "meta.csv").parent
    shutil.copytree(meta, dst / "meta", dirs_exist_ok=True)
    img_root = meta.parent / "images"
    if not img_root.exists():
        sys.exit(f"expected an images/ folder next to meta/ in {meta.parent}")
    shutil.copytree(img_root, dst / "images", dirs_exist_ok=True)
    m = pd.read_csv(dst / "meta" / "meta.csv")
    missing = sum(not (dst / "images" / p).exists() for p in m["derm"])
    print(f"Derm7pt: {len(m)} cases; missing dermoscopic images: {missing}")


def ph2(src, dst):
    n = _copy_images(src, dst / "images", keep_ext=False, pattern="*_Dermoscopic_Image/*")
    txt = next(src.rglob("PH2_dataset.txt"), None)
    rows = []
    if txt is not None:  # rows like: || IMD003 ||  0  || ...  (third '||' field is clinical diagnosis)
        for line in open(txt, errors="ignore"):
            parts = [s.strip() for s in line.split("||")]
            if len(parts) > 3 and parts[1].startswith("IMD") and parts[3].isdigit():
                rows.append({"image_id": parts[1], "diagnosis": int(parts[3])})
    if rows:
        df = pd.DataFrame(rows); df.to_csv(dst / "ph2_labels.csv", index=False)
        print(f"PH2: {n} images; label counts (0 common nevus, 1 atypical, 2 melanoma): "
              f"{df['diagnosis'].value_counts().sort_index().to_dict()}  (expected 80/80/40)")
    else:
        print(f"PH2: {n} images. Write ph2_labels.csv yourself: image_id,diagnosis (0/1/2) from PH2_dataset.xlsx")


def pad_ufes(src, dst):
    n = _copy_images(src, dst / "images")
    # The Mendeley download nests the images in images/imgs_part_{1,2,3}.zip; extract those too.
    import zipfile
    out = dst / "images"; out.mkdir(parents=True, exist_ok=True)
    for zp in sorted(src.rglob("imgs_part_*.zip")):
        with zipfile.ZipFile(zp) as z:
            for info in z.infolist():
                name = Path(info.filename).name
                if info.is_dir() or Path(name).suffix.lower() not in IMG:
                    continue
                t = out / name
                if not t.exists():
                    with z.open(info) as fsrc, open(t, "wb") as fdst:
                        shutil.copyfileobj(fsrc, fdst)
                n += 1
        print(f"  extracted {zp.name}")
    shutil.copy2(_find(src, "metadata.csv"), dst / "metadata.csv")
    print(f"PAD-UFES-20: {n} images; {len(pd.read_csv(dst / 'metadata.csv'))} metadata rows (expected 2,298)")


def fitz17k(src, dst):
    csv = _find(src, "fitzpatrick17k*.csv"); shutil.copy2(csv, dst / csv.name)
    df = pd.read_csv(csv); out = dst / "images"; out.mkdir(parents=True, exist_ok=True)

    def get(row):
        t = out / f"{row.md5hash}.jpg"
        if t.exists():
            return True
        try:
            req = urllib.request.Request(str(row.url), headers={"User-Agent": "Mozilla/5.0"})
            t.write_bytes(urllib.request.urlopen(req, timeout=30).read()); return True
        except Exception:
            return False
    with ThreadPoolExecutor(16) as ex:
        ok = list(ex.map(get, df.itertuples()))
    print(f"Fitzpatrick17k: downloaded/present {sum(ok)} of {len(df)} images (dead links are skipped by the loader)")


def skincon(src, dst):
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.rglob("*.csv"):
        name = "annotations_ddi.csv" if "ddi" in f.name.lower() else "annotations_fitzpatrick_full.csv"
        shutil.copy2(f, dst / name)
        df = pd.read_csv(f)
        print(f"SkinCon {name}: {len(df)} rows; first columns {list(df.columns[:4])}")
        if "ImageID" not in df.columns:
            print("  WARNING: no 'ImageID' column; rename the image-name column to ImageID")


def ddi(src, dst):
    n = _copy_images(src, dst / "images")
    shutil.copy2(_find(src, "*ddi*metadata*.csv"), dst / "ddi_metadata.csv")
    df = pd.read_csv(dst / "ddi_metadata.csv")
    print(f"DDI: {n} images; skin_tone counts {df['skin_tone'].value_counts().to_dict()} (expected 12:208, 34:241, 56:207)")


def _resize_one(args):
    path, max_side = args
    from PIL import Image
    try:
        with Image.open(path) as im:
            if max(im.size) <= max_side:
                return 0
            im = im.convert("RGB"); im.thumbnail((max_side, max_side), Image.BILINEAR)
            kw = {"quality": 92} if path.suffix.lower() in {".jpg", ".jpeg"} else {}
            im.save(path, **kw)
        return 1
    except Exception:
        return 0


def resize(_src, dst, max_side=320):
    """Shrink every image in place so its longer side is <= max_side (training uses 224x224).
    Decoding 1024-px ISIC images otherwise makes the CPU, not the GPU, the bottleneck."""
    from multiprocessing import Pool
    files = [p for p in dst.rglob("*") if p.is_file() and p.suffix.lower() in IMG]
    with Pool() as pool:
        n = sum(pool.imap_unordered(_resize_one, [(f, max_side) for f in files], chunksize=64))
    print(f"resized {n} of {len(files)} images to max side {max_side}")


def check(_src, dst):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src import datasets_fdcb as D
    tests = {
        "isic2019": lambda: D.load_isic2019(dst / "isic2019"),
        "derm7pt": lambda: pd.concat(D.load_derm7pt(dst / "derm7pt")[0].values()),
        "ph2": lambda: D.load_ph2(dst / "ph2"),
        "pad_ufes20": lambda: D.load_pad_ufes(dst / "pad_ufes20"),
        "fitzpatrick17k": lambda: D.load_fitzpatrick17k(dst / "fitzpatrick17k", dst / "skincon" / "annotations_fitzpatrick_full.csv")[0],
        "ddi": lambda: D.load_ddi(dst / "ddi"),
    }
    for k, f in tests.items():
        try:
            df = f(); ok = df["path"].map(lambda p: Path(p).exists())
            print(f"{k:15s} rows {len(df):6d} | images found {ok.sum():6d} | labels {df['label'].value_counts(dropna=False).to_dict()}")
        except Exception as e:
            print(f"{k:15s} NOT READY: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["isic2019", "derm7pt", "ph2", "pad_ufes", "fitz17k", "skincon", "ddi", "resize", "check"])
    ap.add_argument("--max-side", type=int, default=320)
    ap.add_argument("--src", default=".")
    ap.add_argument("--dst", required=True)
    a = ap.parse_args()
    dst = Path(a.dst); dst.mkdir(parents=True, exist_ok=True)
    if a.dataset == "resize":
        resize(None, dst, a.max_side)
    else:
        globals()[a.dataset](Path(a.src).expanduser(), dst)


if __name__ == "__main__":
    main()

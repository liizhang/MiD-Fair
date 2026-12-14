"""Prepare aligned CelebA images for the four-class MiD-Fair task."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from PIL import Image
from tqdm import tqdm


_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


def _attributes(path: Path):
    rows = []
    with path.open(encoding="utf-8-sig") as stream:
        next(stream)  # Image count
        fields = next(stream).split()
        indices = [fields.index(key) + 1 for key in ("Smiling", "Big_Nose", "Young")]
        for line in stream:
            row = line.split()
            if row:
                smile, nose, young = ((int(row[i]) + 1) // 2 for i in indices)
                rows.append((row[0], 2 * smile + nose, young))
    return sorted(rows)


def _image_bytes(path: Path) -> bytes:
    with Image.open(path) as source:
        image = source.convert("RGB")
    left, top = (round((size - 178) / 2) for size in image.size)
    image = image.crop((left, top, left + 178, top + 178))
    image = image.resize((128, 128), Image.Resampling.BILINEAR)
    x = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / np.float32(255)
    return ((x - _MEAN) / _STD).astype(np.float16, order="C").tobytes()


def prepare(root: Path, sensitive_attr: str = "age") -> Path:
    """Stream normalized images into a single NPZ in filename order."""
    if sensitive_attr.lower() != "age":
        raise ValueError("CelebA preparation uses --sensitive-attr age (Young).")
    raw = root / "celeba" / "raw_data"
    output = raw.parent / "processed_data.npz"
    rows = _attributes(raw / "list_attr_celeba.txt")
    images = raw / "img_align_celeba"

    # Write X.npy directly into the archive to avoid a second 18.55 GiB image array.
    header = {
        "descr": np.dtype(np.float16).str,
        "fortran_order": False,
        "shape": (len(rows), 3, 128, 128),
    }
    with TemporaryDirectory(dir=output.parent) as folder:
        temporary = Path(folder) / output.name
        with ZipFile(temporary, "w") as archive:
            with archive.open("X.npy", "w", force_zip64=True) as stream:
                np.lib.format.write_array_header_1_0(stream, header)
                with ThreadPoolExecutor(max_workers=4) as pool:
                    for start in tqdm(range(0, len(rows), 128), desc="CelebA batches"):
                        paths = (images / row[0] for row in rows[start:start + 128])
                        for data in pool.map(_image_bytes, paths):
                            stream.write(data)
            for key, index in (("Y", 1), ("A", 2)):
                labels = np.array([row[index] for row in rows], dtype=np.int64)
                with archive.open(f"{key}.npy", "w") as stream:
                    np.save(stream, labels, allow_pickle=False)
        temporary.replace(output)
    return output

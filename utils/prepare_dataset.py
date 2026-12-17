import os
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from utils.augment import AUGMENTS, LIGHTING_COPIES, training_copy_names, vary_lighting
from utils.preprocess import GRID_SIZE, apply_clahe, split_views


def save_rgb(path, image):
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(path), bgr):
        raise OSError(f"Cannot save image: {path}")


def is_complete(folder, name):
    required = [folder / f"{name}_full_resized.png", folder / "coverages.npy"]
    required += [folder / f"{name}_p{i}.png" for i in range(1, GRID_SIZE ** 2 + 1)]
    return all(path.is_file() for path in required)


def write_version(folder, name, clahe_image):
    folder.mkdir(parents=True, exist_ok=True)
    whole, patches, coverages = split_views(clahe_image)
    save_rgb(folder / f"{name}_full_resized.png", whole)
    
    for number, patch in enumerate(patches, start=1):
        save_rgb(folder / f"{name}_p{number}.png", patch)
        
    # Written last: its presence marks the folder complete.
    np.save(folder / "coverages.npy", np.asarray(coverages, dtype=np.float32))


def prepare_one(record, output_root):
    """Prepares one photo. Returns how many versions were written (0 = all were already done)."""
    cv2.setNumThreads(1)
    source = Path(record["image_path"])
    stem = source.stem
    base = Path(output_root) / record["label"] / record["batch"]

    names = [stem]
    if record["split"] == "training":
        names += training_copy_names(stem)
    todo = [name for name in names if not is_complete(base / name, name)]
    if not todo:
        return 0

    image = cv2.imread(str(source))
    if image is None:
        raise ValueError(f"Cannot read image: {source}")
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    clahe = apply_clahe(rgb)

    small_edits = {f"{stem}_{augment.__name__}": augment for augment in AUGMENTS}
    for name in todo:
        # Seeded by photo and copy, so the same copy is identical every time it is made.
        rng = np.random.default_rng([zlib.crc32(name.encode())])
        if name == stem:
            version = clahe
        elif name in small_edits:
            version = small_edits[name](clahe, rng)
        else:
            version = apply_clahe(vary_lighting(rgb, rng))
        write_version(base / name, name, version)
    return len(todo)


def _prepare_job(job):
    return prepare_one(*job)


def prepare_dataset(manifest_path, output_root, workers=4):
    records = pd.read_csv(
        manifest_path,
        dtype={"label": str, "batch": str},
        keep_default_na=False,
    ).to_dict("records")

    training = sum(record["split"] == "training" for record in records)
    per_photo = 1 + len(AUGMENTS) + LIGHTING_COPIES
    print(f"{len(records)} photos: every photo gets a plain CLAHE version; the {training} training photos "
          f"also get {len(AUGMENTS)} small edits and {LIGHTING_COPIES} lamp copies ({per_photo} versions each).")

    jobs = [(record, str(output_root)) for record in records]
    workers = max(1, min(workers, os.cpu_count() or 1))
    if workers == 1:
        results = map(_prepare_job, jobs)
    else:
        pool = ProcessPoolExecutor(workers)
        results = pool.map(_prepare_job, jobs, chunksize=1)

    try:
        for index, (record, written) in enumerate(zip(records, results), start=1):
            state = f"PROCESSED {written} versions" if written else "SKIPPED"
            print(f"{index}/{len(records)}: {state} {Path(record['image_path']).stem}", flush=True)
    finally:
        if workers > 1: 
            pool.shutdown()

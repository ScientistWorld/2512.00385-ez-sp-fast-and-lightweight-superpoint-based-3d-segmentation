#!/bin/bash
# Fetch S3DIS (Stanford3dDataset_v1.2, public HuggingFace mirror) and extract
# what the method side may see:
#   - Areas 1, 2, 3, 4, 6: per-object annotation files (point clouds + labels);
#   - Area 5 (the held-out test fold): the unlabelled room clouds only.
# The archive is deleted afterwards, so Area 5 labels never sit in the
# method's data tree (the hidden test carries its own copy in eval/test/).
#
# Idempotent: skips everything once the extraction marker exists.
# Needs only wget and the Python standard library (login node, ~5.2 GB).
# Afterwards, in a job: python3 -m data.s3dis_tools.prepare  (3 cm voxels)
set -euo pipefail

ROOT=/home/user
DL="$ROOT/data/downloads/s3dis"
RAW="$DL/raw"
ZIP="$DL/Stanford3dDataset_v1.2.zip"
URL="https://huggingface.co/datasets/cminst/S3DIS/resolve/main/Stanford3dDataset_v1.2.zip"
MARK="$RAW/.extracted_v2"

mkdir -p "$DL"
if [[ -f "$MARK" ]]; then
    echo "[OK] S3DIS already extracted at $RAW"
else
    if [[ ! -f "$ZIP" ]] || [[ $(stat -c%s "$ZIP") -lt 5000000000 ]]; then
        echo "[DOWNLOAD] $URL"
        wget --progress=dot:giga -O "$ZIP.part" "$URL"
        mv "$ZIP.part" "$ZIP"
    fi
    echo "[EXTRACT] training-area annotations + unlabelled Area 5 room clouds"
    python3 - "$ZIP" "$RAW" <<'PY'
import shutil
import sys
import zipfile
from pathlib import Path

zip_path, raw = sys.argv[1], Path(sys.argv[2])
tmp = raw.with_name("raw.partial")
shutil.rmtree(tmp, ignore_errors=True)
prefix = "Stanford3dDataset_v1.2/"
n = 0
with zipfile.ZipFile(zip_path) as z:
    for info in z.infolist():
        name = info.filename
        if not name.startswith(prefix) or name.endswith("/"):
            continue
        rel = name[len(prefix):]
        parts = rel.split("/")
        if len(parts) < 3 or not parts[0].startswith("Area_"):
            continue
        area, room = parts[0], parts[1]
        if area == "Area_5":
            wanted = len(parts) == 3 and parts[2] == f"{room}.txt"
        else:
            wanted = len(parts) == 4 and parts[2] == "Annotations" and parts[3].endswith(".txt")
        if not wanted:
            continue
        dst = tmp / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        with z.open(info) as src, open(dst, "wb") as out:
            shutil.copyfileobj(src, out, 1 << 20)
        n += 1
shutil.rmtree(raw, ignore_errors=True)
tmp.rename(raw)
print(f"[EXTRACT] {n} files -> {raw}")
PY
    touch "$MARK"
    rm -f "$ZIP"
fi

# stable path used by older scripts
if [[ -L "$ROOT/data/s3dis" || ! -e "$ROOT/data/s3dis" ]]; then
    ln -sfn downloads/s3dis "$ROOT/data/s3dis"
fi
echo "[OK] next (in a job): python3 -m data.s3dis_tools.prepare"

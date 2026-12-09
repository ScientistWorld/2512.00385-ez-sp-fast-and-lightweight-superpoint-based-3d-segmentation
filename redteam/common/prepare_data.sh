#!/bin/bash
# Make /home/user/data/s3dis/raw/Area_*/<room>/Annotations available.
# The zip is fetched by scripts/download.sh into data/downloads/s3dis; here we
# extract only the per-object annotation files the gym's loader reads.
set -euo pipefail
ROOT=/home/user
DL="$ROOT/data/downloads/s3dis"
if [[ ! -e "$ROOT/data/s3dis" ]]; then ln -sfn downloads/s3dis "$ROOT/data/s3dis"; fi
if [[ -f "$DL/raw/.annotations_done" ]]; then
    echo "[ok] S3DIS annotations already extracted"
    exit 0
fi
python3 - <<'PY'
import zipfile
from pathlib import Path
dl = Path("/home/user/data/downloads/s3dis")
z = zipfile.ZipFile(dl / "Stanford3dDataset_v1.2.zip")
members = [n for n in z.namelist() if "/Annotations/" in n and n.endswith(".txt")]
print("extracting", len(members), "annotation files")
tmp = dl / "_extract"
for i, n in enumerate(members):
    z.extract(n, tmp)
    if i % 1000 == 0:
        print(i, flush=True)
src = tmp / "Stanford3dDataset_v1.2"
dst = dl / "raw"
if dst.exists():
    import shutil
    shutil.rmtree(dst)
src.rename(dst)
tmp.rmdir()
(dst / ".annotations_done").write_text("ok\n")
PY
ls "$DL/raw"

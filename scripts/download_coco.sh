#!/usr/bin/env bash
set -euo pipefail
COCO_ROOT=${1:-/data/datasets/COCO}
mkdir -p "$COCO_ROOT/archives"
for item in annotations/annotations_trainval2017.zip zips/val2017.zip zips/train2017.zip; do
  file=${item##*/}
  if ! python3 - "$COCO_ROOT/archives/$file" <<'CHECK'
import sys,zipfile
try:
    with zipfile.ZipFile(sys.argv[1]) as z:
        if z.testzip() is not None: sys.exit(1)
except (OSError,zipfile.BadZipFile):
    sys.exit(1)
CHECK
  then
    curl -fL --retry 8 --retry-delay 5 -C - "https://s3.amazonaws.com/images.cocodataset.org/$item" -o "$COCO_ROOT/archives/$file"
  fi
  python3 - "$COCO_ROOT" "$file" <<'PY'
import sys,zipfile
from pathlib import Path
root=Path(sys.argv[1])
with zipfile.ZipFile(root/'archives'/sys.argv[2]) as z:
    bad=z.testzip()
    if bad is not None: raise RuntimeError(f'Invalid archive member: {bad}')
    z.extractall(root)
print('Verified and extracted', sys.argv[2])
PY
done

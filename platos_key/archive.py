"""Package only manifest-listed data, with stable ZIP metadata and member hashes."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path


def pack(source, target):
    manifest = json.loads((source/"manifest.json").read_bytes())["sha256"]
    with zipfile.ZipFile(target, "x") as archive:
        for name in sorted([*manifest, "manifest.json"]):
            if Path(name).name != name:
                raise ValueError(f"non-local archive member: {name}")
            data = (source/name).read_bytes()
            if name in manifest and hashlib.sha256(data).hexdigest() != manifest[name]:
                raise ValueError(f"changed evidence: {name}")
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
    print(target.name, hashlib.sha256(target.read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("target", type=Path)
    args = p.parse_args()
    pack(args.source, args.target)

"""Copy only pinned, inert L6 subject bytes into the wheel; never restore its authority."""

import hashlib
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PINS = {
    "subject.ir": "dd08589294ca95af3002c661d4be53da553a324df2b74ab727b28ec3615b7b1f",
    "subject.bin": "e73c67ed24ca8bc86fd4c4ed5ec23308d1bdef60584fbca0eda5cd7cad1e14c7",
    "subject.certificate": "c1560f11dcf8f201becea9fd994d6af3c5284bcf229eadd9737e7ee0cf2f2521",
    "subject.package": "6913a8368147ef0f2a4417b105dbe0b7a965d6299443b42859cdb6c280fb12cb",
}

with zipfile.ZipFile(ROOT / "evidence" / "l6-installed-run.zip") as archive:
    for name, digest in PINS.items():
        data = archive.read(f"snapshot/lab/store/artifacts/objects/sha256/{digest[:2]}/{digest[2:]}")
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("historical subject digest mismatch")
        (ROOT / "src" / "cognitive_core" / "formal" / name).write_bytes(data)

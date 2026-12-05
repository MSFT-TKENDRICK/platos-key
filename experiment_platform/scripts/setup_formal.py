"""Install one hash-pinned Verus release and its Rust into an explicit local tool cache."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import urllib.request
import zipfile

parser = argparse.ArgumentParser()
parser.add_argument("--tools", type=Path, required=True)
args = parser.parse_args()
root = args.tools.resolve()
root.mkdir(parents=True, exist_ok=True)
pin = json.loads((Path(__file__).resolve().parents[1] / "src" / "cognitive_core" /
                  "formal" / "toolchain.json").read_text())
system, machine = platform.system(), platform.machine().lower()
if system == "Windows" and machine in ("arm64", "aarch64"):
    asset, target = "arm64-win", "aarch64-pc-windows-msvc"
elif system == "Linux" and machine in ("x86_64", "amd64"):
    asset, target = "x86-linux", "x86_64-unknown-linux-gnu"
else:
    raise SystemExit("Unsupported proof host; pinned hosts are Windows ARM64 and Linux x86-64")
filename = f"verus-{pin['verus']}-{asset}.zip"
archive = root / filename
if not archive.exists():
    url = f"{pin['source']}/releases/download/{pin['release']}/{filename}"
    with urllib.request.urlopen(url, timeout=60) as response, archive.open("xb") as dest:
        shutil.copyfileobj(response, dest)
if hashlib.sha256(archive.read_bytes()).hexdigest() != pin["assets"][asset]["sha256"]:
    raise SystemExit("Verus archive digest mismatch; refusing extraction")
with zipfile.ZipFile(archive) as z:
    for item in z.infolist():
        target_path = (root / item.filename).resolve()
        if not target_path.is_relative_to(root):
            raise SystemExit("Unsafe release archive member")
        if item.is_dir():
            target_path.mkdir(parents=True, exist_ok=True)
        else:
            target_path.parent.mkdir(parents=True, exist_ok=True)
            target_path.write_bytes(z.read(item))
            if system != "Windows":
                target_path.chmod((item.external_attr >> 16) & 0o777 or 0o644)
env = {**os.environ, "RUSTUP_HOME": str(root / "rustup"), "CARGO_HOME": str(root / "cargo"),
       "RUSTUP_IO_THREADS": "2"}
rustup = shutil.which("rustup")
if rustup is None:
    raise SystemExit("rustup is required; no global installation or PATH modification was attempted")
subprocess.run([rustup, "toolchain", "install", pin["rust"] + "-" + target,
                "--profile", "minimal", "--no-self-update"], env=env, check=True, timeout=600)
verus = root / ("verus-" + asset) / ("verus.exe" if system == "Windows" else "verus")
subprocess.run([str(verus), "--version"], env=env, check=True, timeout=30)
print(json.dumps({"verus": str(verus), "archive": str(archive),
                  "RUSTUP_HOME": env["RUSTUP_HOME"], "CARGO_HOME": env["CARGO_HOME"]}))

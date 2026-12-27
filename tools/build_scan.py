"""Build the pinned ChangeMamba oflex extension for the visible NVIDIA GPU."""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import torch


def main():
    if "CHANGEMAMBA_ROOT" not in os.environ or not torch.cuda.is_available():
        raise SystemExit("Set CHANGEMAMBA_ROOT and select a CUDA device first. See docs/BACKBONE.md.")
    major, minor = torch.cuda.get_device_capability()
    sm = f"{major}{minor}"
    source = Path(os.environ["CHANGEMAMBA_ROOT"]) / "kernels" / "selective_scan"
    with tempfile.TemporaryDirectory() as tmp:
        kernel = Path(tmp) / "selective_scan"
        shutil.copytree(source, kernel)
        setup = kernel / "setup.py"
        text = setup.read_text()
        marker = 'MODES = ["core", "ndstate", "oflex"]'
        if marker not in text:
            raise RuntimeError("Check the pinned ChangeMamba revision")
        text = text.replace(marker, 'MODES = ["oflex"]', 1)
        start = text.index('    cc_flag.append("-gencode")')
        stop = text.index("    # HACK:", start)
        flags = f'    cc_flag = ["-gencode", "arch=compute_{sm},code=sm_{sm}"]\n'
        setup.write_text(text[:start] + flags + text[stop:])
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-build-isolation",
                        "--no-deps", "--no-cache-dir", "--force-reinstall", "."],
                       cwd=kernel, check=True)


if __name__ == "__main__":
    main()

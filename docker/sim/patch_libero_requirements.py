"""Patch LIBERO's old requirement pins so they install on Python 3.12.

Same replacements as upstream gr00t/eval/sim/LIBERO/setup_libero.sh.
Usage: python patch_libero_requirements.py <src requirements.txt> <dst>
"""

import sys
from pathlib import Path

REPLACEMENTS = {
    "hydra-core": "hydra-core==1.3.2",
    "numpy": "numpy==1.26.4",
    "transformers": "transformers==4.57.3",
    "opencv-python": "opencv-python==4.10.0.84",
    "matplotlib": "matplotlib==3.9.4",
    "wandb": "wandb==0.18.7",
}

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
lines = []
for raw in src.read_text().splitlines():
    stripped = raw.strip()
    if not stripped or stripped.startswith("#"):
        lines.append(raw)
        continue
    name = stripped.split("==", 1)[0].strip().lower()
    lines.append(REPLACEMENTS.get(name, raw))
dst.write_text("\n".join(lines) + "\n")

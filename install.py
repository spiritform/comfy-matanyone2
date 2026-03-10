import subprocess
import sys

def pip_install(*packages):
    subprocess.check_call([sys.executable, "-m", "pip", "install", *packages])

# Install matanyone2 from GitHub (no-deps to avoid PySide6/gradio bloat)
pip_install("--no-deps", "git+https://github.com/pq-yang/MatAnyone2.git")

# Install only the runtime deps actually needed for inference
pip_install(
    "omegaconf",
    "hydra-core",  # needed for DictConfig types used internally
    "kornia",
    "einops",
    "imageio",
    "imageio[ffmpeg]",
    "easydict",
    "hickle",
    "thinplate @ git+https://github.com/cheind/py-thin-plate-spline@master",
)

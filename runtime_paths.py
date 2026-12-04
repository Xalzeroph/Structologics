"""Project-owned runtime locations, configured before loading third-party libraries."""
import os
from pathlib import Path
import tempfile

def configure_cache(root):
    root=Path(root).expanduser().resolve()
    paths={
        "TEMP":"tmp","TMP":"tmp","TMPDIR":"tmp",
        "ELAN_HOME":"elan","HF_HOME":"hf","HF_HUB_CACHE":"hf/hub",
        "HF_DATASETS_CACHE":"hf/datasets","HF_ASSETS_CACHE":"hf/assets",
        "HF_XET_CACHE":"hf/xet","TORCH_HOME":"torch",
        "TORCHINDUCTOR_CACHE_DIR":"torchinductor","TRITON_CACHE_DIR":"triton",
        "CUDA_CACHE_PATH":"cuda","PIP_CACHE_DIR":"pip","UV_CACHE_DIR":"uv",
        "XDG_CACHE_HOME":"xdg","MATHLIB_CACHE_DIR":"xdg/mathlib"
    }
    for key,relative in paths.items():
        directory=root/relative
        directory.mkdir(parents=True,exist_ok=True)
        os.environ[key]=str(directory)
    # tempfile may already have cached its default through a standard-library import.
    tempfile.tempdir=str(root/"tmp")
    return root

def default_cache():
    return Path(__file__).resolve().parent/".cache"

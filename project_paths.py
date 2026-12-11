"""Project-root discovery and project-local runtime/cache locations."""
import os
import sys
from pathlib import Path
import tempfile

SOURCE_COMMIT = "980a5b7e96392210edf976d76bdb5d15d2e0e62b"

def find_project_root(start=None):
    origins = [Path(start).resolve()] if start is not None else [Path.cwd()]
    if os.environ.get("ECE_PROJECT_ROOT"):
        origins.insert(0, Path(os.environ["ECE_PROJECT_ROOT"]).expanduser().resolve())
    origins.append(Path(__file__).resolve().parent)
    for origin in origins:
        for candidate in (origin, *origin.parents):
            if (candidate / ".ece_project_root").is_file():
                return candidate
    raise FileNotFoundError("Cannot locate the ECE Final Project root.")

def configure_project_environment(root=None):
    root = find_project_root(root)
    locations = {
        "HF_HOME": root / "cache/huggingface",
        "HF_HUB_CACHE": root / "cache/huggingface/hub",
        "HUGGINGFACE_HUB_CACHE": root / "cache/huggingface/hub",
        "TORCH_HOME": root / "cache/torch",
        "XDG_CACHE_HOME": root / "cache",
        "MPLCONFIGDIR": root / "cache/matplotlib",
        "TMPDIR": root / "cache/tmp",
        "PIP_CACHE_DIR": root / "cache/pip",
        "IPYTHONDIR": root / "cache/ipython",
        "JUPYTER_RUNTIME_DIR": root / "cache/jupyter/runtime",
    }
    for name, path in locations.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)
    packages = root / "runtime/python_packages"
    if packages.is_dir() and str(packages) not in sys.path:
        sys.path.insert(0, str(packages))
    os.environ["ECE_PROJECT_ROOT"] = str(root)
    tempfile.tempdir = str(locations["TMPDIR"])
    return root

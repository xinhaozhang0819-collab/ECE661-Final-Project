"""Run a project Python script with project-local caches and relative paths.

Usage: python run_project.py LLM_Comparison/group15/llm/verify_full_validation.py
"""
from pathlib import Path
import os
import runpy
import sys
from project_paths import configure_project_environment

def main():
    root = configure_project_environment(Path(__file__).resolve().parent)
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python run_project.py <project-relative-script.py> [arguments]")
    script = (root / sys.argv[1]).resolve()
    if not script.is_relative_to(root) or not script.is_file():
        raise SystemExit("Choose an existing Python script inside this project.")
    sys.argv = [str(script), *sys.argv[2:]]
    sys.path.insert(0, str(script.parent))
    # Legacy CLI output arguments are now relative to the project root.
    os.chdir(root)
    runpy.run_path(str(script), run_name="__main__")

if __name__ == "__main__":
    main()

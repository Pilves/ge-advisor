"""Stage the research wheel without editing or including reference engine implementations."""

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORDS = {"__init__.py", "model.py"}


def stage():
    source = ROOT / "src/ge_advisor"
    folder = ROOT / "crates/ge-py"
    target = folder / "python/ge_advisor"
    adapters = folder / "shim"
    engine = source / "engine"
    missing = {f.name for f in engine.glob("*.py")} - RECORDS
    missing -= {f.name for f in adapters.glob("*.py")}
    if missing:
        raise SystemExit(f"missing native engine adapters {sorted(missing)}")
    if target.parent.is_symlink() or target.is_symlink():
        raise SystemExit("wheel staging destination must be a local directory")
    if target.exists():
        shutil.rmtree(target)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "*.so", "engine")
    shutil.copytree(source, target, ignore=ignore)
    shutil.copytree(adapters, target / "engine", ignore=ignore)
    for name in sorted(RECORDS):
        shutil.copyfile(engine / name, target / "engine" / name)


if __name__ == "__main__":
    stage()

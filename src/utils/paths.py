from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_path(p):
    if p is None:
        return None
    path = Path(str(p)).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path

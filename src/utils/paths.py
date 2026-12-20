"""Xử lý đường dẫn: mọi đường dẫn tương đối trong config được hiểu theo thư mục gốc dự án."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_path(p):
    """Trả về Path tuyệt đối; đường dẫn tương đối được nối vào thư mục gốc dự án."""
    if p is None:
        return None
    path = Path(str(p)).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path

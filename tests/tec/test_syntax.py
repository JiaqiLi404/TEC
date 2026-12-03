import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_all_sources_parse():
    files = sorted((ROOT / "src" / "tec").rglob("*.py")) + sorted((ROOT / "tools" / "tec").rglob("*.py"))
    assert len(files) > 20
    for path in files:
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

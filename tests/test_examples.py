import ast
import runpy
import sys
from pathlib import Path

import pytest

import image_studio as ims

EXAMPLES = sorted(Path(__file__).parents[1].joinpath("examples").glob("*.py"))


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda path: path.name)
def test_example_uses_what_exists_and_explains_itself(path, monkeypatch):
    names = {
        node.attr
        for node in ast.walk(ast.parse(path.read_text("utf-8")))
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "ims"
    }
    assert names and names <= set(ims.__all__)

    monkeypatch.setattr(sys, "argv", [str(path)])
    with pytest.raises(SystemExit, match=f"python examples/{path.name} "):  # without arguments it says how to run it
        runpy.run_path(str(path), run_name="__main__")


def test_photos_to_pdf(tmp_path, monkeypatch):
    photo, target = Path(__file__).with_name("demo.jpg"), tmp_path / "album.pdf"
    script = next(path for path in EXAMPLES if path.name == "photos_to_pdf.py")
    monkeypatch.setattr(sys, "argv", [str(script), str(target), str(photo), str(photo)])
    runpy.run_path(str(script), run_name="__main__")
    assert target.read_bytes().count(b"/Type /Page\n") == 2 and target.read_bytes().startswith(b"%PDF")

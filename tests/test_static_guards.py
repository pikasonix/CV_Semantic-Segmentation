"""Static source guards (pure Python, cross-platform) for P1.10."""

from __future__ import annotations

import ast
from pathlib import Path

FORBIDDEN_CONSTANTS_IN_SCRIPTS = {
    "VOC_CLASSES",
    "VOC_COLORMAP",
    "VOC_PALETTE_FLAT",
    "IGNORE_INDEX",
    "NUM_CLASSES",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
}


def test_no_segformer_image_processor_in_seg_core() -> None:
    for py_file in Path("seg_core").rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert "SegformerImageProcessor" not in text, (
            f"Forbidden SegformerImageProcessor found in {py_file}"
        )


def test_scripts_do_not_redefine_seg_core_constants() -> None:
    for py_file in Path("scripts").rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in FORBIDDEN_CONSTANTS_IN_SCRIPTS:
                        raise AssertionError(
                            f"Script {py_file} redefines constant '{target.id}' "
                            f"instead of importing from seg_core.constants"
                        )
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                if node.target.id in FORBIDDEN_CONSTANTS_IN_SCRIPTS:
                    raise AssertionError(
                        f"Script {py_file} redefines constant '{node.target.id}' "
                        f"instead of importing from seg_core.constants"
                    )

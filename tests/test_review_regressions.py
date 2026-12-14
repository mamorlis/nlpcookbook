"""Regression checks for ranking metrics and notebook generation."""

import json
import sys
import tempfile
import unittest
import warnings
import zipfile
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import nbformat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import build
import make_drive_bundle


class RankingMetricsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        recipes = build.parse_chapter(ROOT / "recipes/19_search.md")[2]
        recipe = next(r for r in recipes if r.slug == "ranking_metrics")
        cls.namespace = {}
        with redirect_stdout(StringIO()):
            for kind, source in recipe.cells:
                if kind == "code":
                    exec(compile(source, recipe.relpath, "exec"), cls.namespace)

    def test_zero_grade_is_not_relevant(self):
        self.assertEqual(self.namespace["ranking_scores"](["zero"], {"zero": 0, "yes": 1}), [0.0] * 5)

    def test_no_relevant_documents(self):
        self.assertEqual(self.namespace["ranking_scores"](["doc"], {}), [0.0] * 5)

    def test_duplicate_ids_do_not_inflate_scores(self):
        score = self.namespace["ranking_scores"]
        self.assertEqual(score(["yes", "yes"], {"yes": 1}), [1.0] * 5)
        self.assertEqual(score(["no", "no", "yes"], {"yes": 1}), score(["no", "yes"], {"yes": 1}))


class GeneratedNotebookTest(unittest.TestCase):
    def test_failed_execution_does_not_leave_stale_code_or_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "recipes"
            src.mkdir()
            chapter = src / "01_fixture.md"
            chapter.write_text("# Fixture\n\n## Test {fixture}\n\n```python\nprint('old')\n```\n", encoding="utf-8")
            old = build.parse_chapter(chapter)[2][0]
            old_nb = build.to_notebook(old)
            old_nb["metadata"]["nlpcookbook"]["executed"] = True
            old_nb["cells"][-1]["execution_count"] = 1
            old_nb["cells"][-1]["outputs"] = [{"output_type": "stream", "name": "stdout", "text": "old\n"}]
            path = root / old.relpath
            build.dump(old_nb, path)

            chapter.write_text(chapter.read_text(encoding="utf-8").replace("print('old')", "raise RuntimeError('new')"), encoding="utf-8")
            new = build.parse_chapter(chapter)[2][0]
            with (
                patch.multiple(build, ROOT=root, SRC=src, OUT=root / "notebooks", STARTER_SLUGS=()),
                patch.object(build, "execute", return_value=(new, None, "controlled failure")),
                patch.object(sys, "argv", ["build.py", "--run", "--allow-cpu-for-gpu", "-k", "fixture"]),
                redirect_stdout(StringIO()),
                self.assertRaises(SystemExit) as exc,
            ):
                build.main()
            self.assertEqual(exc.exception.code, 1)
            generated = json.loads(path.read_text(encoding="utf-8"))
            self.assertIn("raise RuntimeError('new')", "".join(generated["cells"][-1]["source"]))
            self.assertEqual(generated["cells"][-1]["outputs"], [])
            self.assertFalse(generated["metadata"]["nlpcookbook"]["executed"])
            self.assertEqual(generated["metadata"]["nlpcookbook"]["digest"], new.digest)

    def test_drive_intro_has_valid_cell_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.multiple(make_drive_bundle, ROOT=root, DIST=root / "dist"), redirect_stdout(StringIO()):
                make_drive_bundle.main()
            dist = root / "dist"
            with zipfile.ZipFile(dist / "nlpcookbook_notebooks.zip") as archive:
                self.assertIsNone(archive.testzip())
            data = json.loads((dist / "00_はじめに.ipynb").read_text(encoding="utf-8"))
            ids = [c["id"] for c in data["cells"]]
            self.assertEqual(len(ids), len(set(ids)))
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                nbformat.validate(data)


if __name__ == "__main__":
    unittest.main()

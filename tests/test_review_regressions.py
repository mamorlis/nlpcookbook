"""Regression checks for ranking metrics and notebook generation."""

import json
import sys
import tempfile
import types
import unittest
import warnings
import zipfile
from collections import Counter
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

    def test_drive_bundle_index_sorted_by_recipe_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            nb_dir = root / "notebooks" / "01_data_io"
            nb_dir.mkdir(parents=True)
            for ident, slug in [("01-10", "alpha"), ("01-02", "zeta"), ("01-01", "middle")]:
                nb = {
                    "cells": [{"cell_type": "markdown", "metadata": {}, "source": [f"# Title {ident}\n"]}],
                    "metadata": {"nlpcookbook": {"id": ident, "slug": slug}},
                    "nbformat": 4,
                    "nbformat_minor": 5,
                }
                (nb_dir / f"{slug}.ipynb").write_text(json.dumps(nb), encoding="utf-8")
            with patch.multiple(make_drive_bundle, ROOT=root, DIST=root / "dist"), redirect_stdout(StringIO()):
                make_drive_bundle.main()
            bundle = json.loads((root / "dist" / "00_はじめに.ipynb").read_text(encoding="utf-8"))
            index_text = "".join(bundle["cells"][-1]["source"])
            p1, p2, p10 = index_text.index("01-01"), index_text.index("01-02"), index_text.index("01-10")
            self.assertLess(p1, p2)
            self.assertLess(p2, p10)

    def test_extract_installed_packages_handles_editable_installs(self):
        installed, _ = build._extract_installed_packages([
            "!pip install -q -e ./mypkg",
            "!cd otherpkg && pip install -e .",
        ])
        self.assertIn("mypkg", installed)
        self.assertIn("otherpkg", installed)

    def test_clean_outputs_does_not_truncate_exact_max_lines(self):
        exact_text = "".join(f"line {i}\n" for i in range(build.MAX_LINES))
        nb_exact = {
            "cells": [{"cell_type": "code", "source": "print('x')", "outputs": [
                {"output_type": "stream", "name": "stdout", "text": exact_text},
            ]}],
            "metadata": {},
        }
        build.clean_outputs(nb_exact)
        self.assertNotIn("...（以下省略）", nb_exact["cells"][0]["outputs"][0]["text"])

        over_text = "".join(f"line {i}\n" for i in range(build.MAX_LINES + 1))
        nb_over = {
            "cells": [{"cell_type": "code", "source": "print('x')", "outputs": [
                {"output_type": "stream", "name": "stdout", "text": over_text},
            ]}],
            "metadata": {},
        }
        build.clean_outputs(nb_over)
        self.assertIn("...（以下省略）", nb_over["cells"][0]["outputs"][0]["text"])


class RecipeLogicRegressionTest(unittest.TestCase):
    def test_cvalue_does_not_inflate_nested_subspans_for_zero_cvalue_candidates(self):
        recipes = build.parse_chapter(ROOT / "recipes/03_japanese_tokenization.md")[2]
        recipe = next(r for r in recipes if r.slug == "term_extraction")
        code = next(src for kind, src in recipe.cells if kind == "code" and "cvalue" in src)
        cvalue_block = "# C-value" + code.split("# C-value", 1)[1]
        ns = {
            "Counter": Counter,
            "POS": {"A": "名詞", "B": "名詞", "C": "名詞", "D": "名詞"},
            "seqs": [("A", "B", "C", "D")] * 10,
        }
        ns_exec = dict(ns)
        import math
        ns_exec["math"] = math
        with redirect_stdout(StringIO()):
            exec(compile(cvalue_block, recipe.relpath, "exec"), ns_exec)
        cvalue = ns_exec["cvalue"]
        self.assertGreater(cvalue[("A", "B", "C", "D")], 0.0)
        for sub in [("A", "B", "C"), ("B", "C", "D"), ("A", "B"), ("B", "C"), ("C", "D")]:
            self.assertEqual(cvalue[sub], 0.0)

    def test_qa_token_f1_empty_normalized_strings(self):
        recipes = build.parse_chapter(ROOT / "recipes/20_qa.md")[2]
        recipe = next(r for r in recipes if r.slug == "qa_em_f1")
        code = next(src for kind, src in recipe.cells if kind == "code" and "def token_f1" in src)
        ns = {}
        fake_fugashi = types.SimpleNamespace(Tagger=lambda *a, **kw: types.SimpleNamespace(parse=lambda s: s))
        with patch.dict(sys.modules, {"fugashi": fake_fugashi}), redirect_stdout(StringIO()):
            exec(compile(code, recipe.relpath, "exec"), ns)
        self.assertEqual(ns["exact_match"]("", [""]), 1.0)
        self.assertEqual(ns["token_f1"]("", [""]), 1.0)
        self.assertEqual(ns["token_f1"]("。", ["()"]), 1.0)
        self.assertEqual(ns["token_f1"]("", ["東京"]), 0.0)


if __name__ == "__main__":
    unittest.main()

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
            intro = "".join(data["cells"][0]["source"])
            self.assertIn("（全 0 レシピ）を", intro)
            self.assertIn("実行する（Drive へのアクセス許可を求められます）", intro)
            self.assertNotRegex(intro, r"\([^)\n]*[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff][^)\n]*\)")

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

    def _exec_functions(self, chapter_path, slug, func_names, ns):
        import ast
        recipes = build.parse_chapter(ROOT / chapter_path)[2]
        recipe = next(r for r in recipes if r.slug == slug)
        want = set(func_names)
        for kind, src in recipe.cells:
            if kind != "code":
                continue
            clean = build._strip_magic_lines(src)
            if not clean.strip():
                continue
            tree = ast.parse(clean)
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and node.name in want:
                    mod = ast.Module(body=[node], type_ignores=[])
                    exec(compile(mod, recipe.relpath, "exec"), ns)

    def test_clean_outputs_strips_pip_dependency_conflicts(self):
        conflict = (
            "ERROR: pip's dependency resolver does not currently take into account all the packages that are installed. "
            "This behaviour is the source of the following dependency conflicts.\n"
            "datasets 5.0.1 requires huggingface-hub<2.0,>=0.25.0, but you have huggingface-hub 2.7.0 which is incompatible.\n"
            "[notice] A new release of pip is available: 26.3 -> 26.3.1\n"
            "[notice] To update, run: pip install --upgrade pip\n"
        )
        nb = {
            "cells": [
                {"cell_type": "code", "source": "!pip install -q foo\nimport site\n", "outputs": [
                    {"output_type": "stream", "name": "stdout", "text": conflict},
                ]},
                {"cell_type": "code", "source": "!pip install -q foo\nprint('keep')\n", "outputs": [
                    {"output_type": "stream", "name": "stdout", "text": conflict + "keep\n"},
                ]},
            ],
            "metadata": {},
        }
        build.clean_outputs(nb)
        self.assertEqual(nb["cells"][0]["outputs"], [])
        self.assertEqual(nb["cells"][1]["outputs"], [{"output_type": "stream", "name": "stdout", "text": "keep\n"}])

    def test_event_extraction_normalize_time_now_and_weekday(self):
        import re

        class FakeRef:
            year = 2026
            month = 12
            day = 28

            def add(self, years=0, months=0, weeks=0, days=0):
                self._y = self.year + years
                self._m = self.month + months
                self._d = self.day + days + 7 * weeks
                out = FakeRef()
                out.year, out.month, out.day = self._y, self._m, self._d
                return out

            def format(self, fmt):
                if fmt == "YYYY-MM":
                    return f"{self.year:04d}-{self.month:02d}"
                return f"{self.year:04d}-{self.month:02d}-{self.day:02d}"

        ns = {"re": re}
        self._exec_functions("recipes/17_semantics.md", "event_extraction", ["normalize_time"], ns)
        norm_time = ns["normalize_time"]
        ref = FakeRef()
        self.assertEqual(norm_time(types.SimpleNamespace(type="DURATION", mod="NOW", value="P1Y"), ref), "2026")
        self.assertEqual(norm_time(types.SimpleNamespace(type="DURATION", mod="NOW", value="P1M"), ref), "2026-12")
        self.assertIsNone(norm_time(types.SimpleNamespace(type="DATE", mod=None, value="XXXX-WXX-5"), ref))
        self.assertIsNone(norm_time(types.SimpleNamespace(type="DATE", mod=None, value="XXXX-SP"), ref))

    def test_table_qa_parse_nums(self):
        ns = {}
        self._exec_functions("recipes/20_qa.md", "table_qa", ["parse_nums"], ns)
        self.assertEqual(ns["parse_nums"](["1,200", "-5", "--5", "300²", "①", "3.5"]), [1200.0, -5.0, 3.5])

    def test_question_generation_squash_empty(self):
        import re
        recipes = build.parse_chapter(ROOT / "recipes/20_qa.md")[2]
        recipe = next(r for r in recipes if r.slug == "question_generation")
        code = next(src for kind, src in recipe.cells if kind == "code" and "squash =" in src)
        squash_line = next(ln for ln in code.splitlines() if ln.startswith("squash ="))
        check_line = next(ln.strip() for ln in code.splitlines() if "sa, sp = squash" in ln)
        ok_line = next(ln.strip() for ln in code.splitlines() if "ok = bool(sa and sp)" in ln)
        ns = {"re": re}
        exec(squash_line, ns)
        for pred, ans, expected in [("約", "100", False), ("   ", "100", False), ("約 100", "100", True)]:
            ns.update({"predicted": pred, "a": ans})
            exec(f"{check_line}\n{ok_line}", ns)
            self.assertEqual(ns["ok"], expected)

    def test_chunk_by_tokens_no_duplicate_tail(self):
        class FakeTok:
            def __call__(self, text, add_special_tokens=False):
                return {"input_ids": list(range(len(text)))}

            def decode(self, ids):
                return f"{ids[0]}:{ids[-1]}"

        ns = {"tok": FakeTok()}
        self._exec_functions("recipes/25_rag.md", "chunking", ["chunk_by_tokens"], ns)
        self.assertEqual(ns["chunk_by_tokens"]("a" * 240, max_tokens=256, overlap=32), ["0:239"])
        self.assertEqual(ns["chunk_by_tokens"]("", max_tokens=256, overlap=32), [])

    def test_summary_faithfulness_compound_numbers(self):
        import re
        import unicodedata
        ns = {"re": re, "unicodedata": unicodedata}
        self._exec_functions("recipes/28_summarization.md", "summary_faithfulness", ["numbers"], ns)
        extracted = ns["numbers"]("約 1 万 2 千人が参加し、費用は 12,000 円だった。")
        self.assertNotIn("2千人", extracted)
        self.assertIn("1万2千人", extracted)
        self.assertIn("12000円", extracted)

    def test_data_to_text_approx_and_zero_division(self):
        import re
        import unicodedata
        ns = {
            "re": re,
            "unicodedata": unicodedata,
            "UNIT": {"兆": 1e12, "億": 1e8, "万": 1e4, "千": 1e3},
            "pct": lambda cur, prev: (cur - prev) / abs(prev) * 100,
        }
        self._exec_functions("recipes/28_summarization.md", "data_to_text", ["norm", "numbers", "allowed_values"], ns)
        nums = ns["numbers"]("来場者は 3万人近く だった。")
        self.assertEqual(len(nums), 1)
        self.assertTrue(nums[0][2])
        exact, derived = ns["allowed_values"]("決算", {
            "売上高（億円）": 100, "前年同期の売上高（億円）": 0,
            "営業利益（億円）": 10, "前年同期の営業利益（億円）": 0,
        })
        self.assertIn(100.0, exact)
        self.assertEqual(derived, set())

    def test_char_segmentation_preserves_spaces(self):
        class FakeCRF:
            def predict_single(self, feats):
                return ["B", "I", "B", "I", "I"]

        ns = {"crf": FakeCRF(), "features": lambda chars, i: i}
        self._exec_functions("recipes/B_implementations.md", "char_segmentation", ["segment"], ns)
        self.assertEqual(ns["segment"]("A B C"), ["A ", "B C"])

    def test_dedup_clean_does_not_drop_valid_row_after_rejected_duplicate(self):
        import re
        import unicodedata
        import pandas as pd

        recipes = build.parse_chapter(ROOT / "recipes/01_data_io.md")[2]
        recipe = next(r for r in recipes if r.slug == "dedup_clean")
        code = next(src for kind, src in recipe.cells if kind == "code")
        filter_block = 'df["key"] = df["text"].map(normalize_key)' + code.split('df["key"] = df["text"].map(normalize_key)', 1)[1].split("print(", 1)[0]
        ns = {"re": re, "unicodedata": unicodedata, "pd": pd}
        self._exec_functions("recipes/01_data_io.md", "dedup_clean", ["normalize_key", "ja_ratio", "looks_mojibake"], ns)
        # Row 0 fails "長すぎる" due to trailing spaces while sharing row 1's normalized key.
        ns["df"] = pd.DataFrame({
            "text": [
                "今日は良い天気です。" + " " * 500,  # fails "長すぎる", same normalized key as row 1
                "今日は良い天気です。",               # valid row with identical key
                "今日は　良い天気です。",             # true duplicate of valid row 1
            ]
        })
        exec(compile(filter_block, recipe.relpath, "exec"), ns)
        self.assertEqual(ns["df"]["reason"].tolist(), ["長すぎる", "", "重複"])

    def test_jaccard_empty_union_returns_zero(self):
        ns1 = {"docs": {"a": "x", "b": "y"}}
        self._exec_functions("recipes/01_data_io.md", "minhash_lsh", ["shingles", "jaccard"], ns1)
        self.assertEqual(ns1["jaccard"]("a", "b"), 0.0)

        ns2 = {}
        self._exec_functions("recipes/02_string.md", "char_ngram", ["char_ngrams", "jaccard"], ns2)
        self.assertEqual(ns2["jaccard"]("a", "b", n=2), 0.0)

    def test_regex_patterns_currency_requires_marker(self):
        import re

        recipes = build.parse_chapter(ROOT / "recipes/02_string.md")[2]
        recipe = next(r for r in recipes if r.slug == "regex_patterns")
        code = next(src for kind, src in recipe.cells if kind == "code" and "PATTERNS =" in src)
        pat_block = code.split("PATTERNS =", 1)[1].split("\n\n", 1)[0]
        ns = {}
        exec("PATTERNS =" + pat_block, ns)
        pat = ns["PATTERNS"]["金額"]
        self.assertEqual(re.findall(pat, "¥500 ￥1,200 3,000円 500円"), ["¥500", "￥1,200", "3,000円", "500円"])
        self.assertEqual(re.findall(pat, "参加者 1,000人 合計 10,000件"), [])

    def test_term_extraction_pos_order_invariant_and_repeated_subspan(self):
        import math
        from collections import defaultdict

        recipes = build.parse_chapter(ROOT / "recipes/03_japanese_tokenization.md")[2]
        recipe = next(r for r in recipes if r.slug == "term_extraction")
        pos_code = next(src for kind, src in recipe.cells if kind == "code" and "pos_counts" in src)
        pos_block = "pos_counts = defaultdict(Counter)" + pos_code.split("pos_counts = defaultdict(Counter)", 1)[1].split("seqs =", 1)[0]

        raw = [
            [("板", "名詞"), ("板", "名詞"), ("板", "接尾辞")],
            [("式", "名詞"), ("式", "接尾辞")],
        ]
        ns_fwd = {"Counter": Counter, "defaultdict": defaultdict, "raw": raw}
        ns_rev = {"Counter": Counter, "defaultdict": defaultdict, "raw": list(reversed(raw))}
        exec(compile(pos_block, recipe.relpath, "exec"), ns_fwd)
        exec(compile(pos_block, recipe.relpath, "exec"), ns_rev)
        self.assertEqual(ns_fwd["POS"], ns_rev["POS"])
        self.assertEqual(ns_fwd["POS"]["板"], "名詞")
        self.assertEqual(ns_fwd["POS"]["式"], "接尾辞")

        cval_code = next(src for kind, src in recipe.cells if kind == "code" and "cvalue" in src)
        cval_block = "# C-value" + cval_code.split("# C-value", 1)[1]
        ns_cv = {
            "Counter": Counter,
            "math": math,
            "POS": {"A": "名詞", "B": "名詞"},
            "seqs": [("A", "B", "A", "B")] * 4,
        }
        with redirect_stdout(StringIO()):
            exec(compile(cval_block, recipe.relpath, "exec"), ns_cv)
        self.assertEqual(ns_cv["c"][("A", "B")], 1)
        self.assertEqual(ns_cv["t"][("A", "B")], 8)
        self.assertEqual(ns_cv["cvalue"][("A", "B")], 0.0)

    def test_sentence_split_ja_handles_eof_punctuation(self):
        ns = {}
        self._exec_functions("recipes/03_japanese_tokenization.md", "sentence_split_ja", ["split_sentences"], ns)
        self.assertEqual(ns["split_sentences"]("終わり。"), ["終わり。"])
        self.assertEqual(ns["split_sentences"]("本当！？"), ["本当！？"])

    def test_mattr_empty_tokens(self):
        ns = {}
        self._exec_functions("recipes/05_corpus_statistics.md", "lexical_diversity", ["mattr"], ns)
        self.assertEqual(ns["mattr"]([]), 0.0)

    def test_readability_ja_empty_and_punct_only(self):
        import re
        import regex

        class FakeToken:
            def __init__(self, surface, pos1, goshu):
                self.surface = surface
                self.feature = types.SimpleNamespace(pos1=pos1, goshu=goshu)

        def fake_tagger(s):
            return [FakeToken(ch, "補助記号", "記号") for ch in s]

        ns = {"re": re, "regex": regex, "tagger": fake_tagger}
        self._exec_functions("recipes/30_language_education.md", "readability_ja", ["readability"], ns)
        empty = ns["readability"]("")
        self.assertEqual(empty["文数"], 0)
        self.assertEqual(empty["漢語率"], 0.0)
        punct = ns["readability"]("。。。")
        self.assertEqual(punct["文数"], 3)
        self.assertEqual(punct["漢語率"], 0.0)

    def test_crosslingual_transfer_installs_protobuf(self):
        recipes = build.parse_chapter(ROOT / "recipes/12_classification.md")[2]
        recipe = next(r for r in recipes if r.slug == "crosslingual_transfer")
        install_cells = [src for kind, src in recipe.cells if kind == "code" and build.is_install_cell(src)]
        self.assertTrue(any("pip install" in c and "-U protobuf" in c for c in install_cells))

    def test_qa_unanswerable_and_gec_synthetic_train_install_protobuf(self):
        for chapter_file, slug in [
            ("recipes/20_qa.md", "qa_unanswerable"),
            ("recipes/29_gec.md", "gec_synthetic_train"),
        ]:
            recipes = build.parse_chapter(ROOT / chapter_file)[2]
            recipe = next(r for r in recipes if r.slug == slug)
            install_cells = [src for kind, src in recipe.cells if kind == "code" and build.is_install_cell(src)]
            self.assertTrue(
                any("pip install" in c and "-U protobuf" in c for c in install_cells),
                f"{slug} is missing !pip install -q -U protobuf",
            )


if __name__ == "__main__":
    unittest.main()

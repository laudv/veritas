"""The README's code runs: execute the parts of tests/readme_code.py that
README_TEMPLATE.md inserts, in the order in which it inserts them, as
generate_readme.py does. Their output is not compared with README.md: the
converted models depend on the installed scikit-learn version."""

import contextlib
import importlib.util
import io
import os
import re
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_generate_readme():
    spec = importlib.util.spec_from_file_location("generate_readme", os.path.join(ROOT, "generate_readme.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestReadme(unittest.TestCase):
    def test_readme_parts_run(self):
        gen = load_generate_readme()
        with open(os.path.join(ROOT, "tests", "readme_code.py")) as f:
            with contextlib.redirect_stdout(io.StringIO()):
                parts = getattr(gen, "__parse_code_parts")(f)
        with open(os.path.join(ROOT, "README_TEMPLATE.md")) as f:
            used = re.findall(r"^!(?:code|output) PART ?([a-z0-9_-]+)", f.read(), re.IGNORECASE | re.MULTILINE)
        self.assertTrue(used)

        globals_ = {}
        executed = set()
        for part in used:
            self.assertIn(part, parts)
            if part in executed:
                continue
            executed.add(part)
            with self.subTest(part=part), contextlib.redirect_stdout(io.StringIO()):
                exec(parts[part], globals_)


if __name__ == "__main__":
    unittest.main()

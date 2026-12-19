import unittest

from paper_runtime import load_environment


class CalculatorTests(unittest.TestCase):
    def test_restricted_grammar(self):
        tool, _ = load_environment("arithmetic-tool")
        self.assertEqual(tool.calculate("27 * 43"), "1161")
        self.assertEqual(tool.calculate("2 - 12"), "-10")
        for text in ("3 ** 12", "2 / 0", "1234567 + 4", "2+3+4"):
            self.assertTrue(tool.calculate(text).startswith("Expected"))

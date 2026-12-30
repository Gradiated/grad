"""Unit tests for local zero-dependency MathEquivalence and IFEval validators."""

from __future__ import annotations

import json
import unittest

from grad import validators


class MathEquivalenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.v = validators.MathEquivalence()

    def test_numeric_radicals_and_latex_shorthand(self) -> None:
        for answer, reference in (
            ("√100", "10"), ("√1e2", "10"), ("√10,000", "100"),
            ("√2.5", r"\sqrt{2.5}"), (r"\sqrt23", r"3\sqrt{2}"),
            ("30", r"30^\circ"), (r"\frac{4}{3}", r"\frac43"), ("5", "x=5"),
        ):
            with self.subTest(answer=answer, reference=reference):
                self.assertEqual(self.v(answer, reference), 1.0)
                self.assertEqual(self.v(reference, answer), 1.0)
        self.assertEqual(self.v("√100", "0"), 0.0)
        self.assertEqual(self.v("30degrees", "30"), 0.0)

    def test_numeric_radicals_keep_tuple_separators_and_following_operators(self) -> None:
        for answer, reference in (
            ("x=(1,100)", "(1,100)"), ("(1,100) = x", "x = (1, 100)"),
            ("(√4,300)", "(2,300)"), ("x = (√4,300)", "(2,300)"),
            ("√9!", "6"), (r"√2\frac{1}{2}", r"\sqrt{2}/2"),
            ("√10,000", "100"), ("√.25", "0.5"), ("√2.5e+2", r"\sqrt{250}"),
        ):
            with self.subTest(answer=answer, reference=reference):
                self.assertEqual(self.v(answer, reference), 1.0)
                self.assertEqual(self.v(reference, answer), 1.0)
        self.assertEqual(self.v("x=(1,100)", "1100"), 0.0)
        self.assertEqual(self.v("(√4,300)", "√4300"), 0.0)
        self.assertEqual(self.v("√9!", r"\sqrt{9!}"), 0.0)
        self.assertEqual(self.v(r"√2\frac{1}{2}", "√2.5"), 0.0)

    def test_coordinate_values_and_interval_boundaries(self) -> None:
        for answer, reference, expected in (
            ("[P(A|B)+1,100.5]", "[P(A|B)+1, 100.5]", True),
            ("[P(A|B)+1,100.5]", "[P(A|B)+1100.5]", False),
            ("[(1,100.5+0)]", "[(1,100.5)]", True),
            ("[(1,100.5+0)]", "[(1100.5)]", False),
            ("[(1,100.5+0)]", "(1,100.5)", False),
            ("(X,)", "(x,)", False),
            ("[(X,1)]", "[(x,1)]", False),
            ("[|(2)+1,000|]", "[|(2)+1000|]", True),
            ("[(1e-2,300)]", "[(1e-2, 300)]", True),
            ("[(1e-2,300)]", "[(1e-2300)]", False),
            (r"(1,000\frac{1}{\sqrt{4}})", "(1,0)", False),
            (r"(1,000\frac{1}{\sqrt{4}})", r"1000\frac{1}{\sqrt{4}}", True),
            ("(x_1E3, 2, 3)", "(x_1e3, 2, 3)", False),
            ("(2.5E+3,123)", "(2500, 123)", True),
            ("(1e2,300)", "(1e2300)", False),
            ("(x_12E3, 2, 3)", "(x_12e3, 2, 3)", False),
            ("(1E3x, 2, 3)", "(1e3x, 2, 3)", True),
            ("[(1,100+0)]", "[(1100+0)]", True),
            ("[(1, 100+0)]", "[(1,100)]", True),
            ("[(1,234*2)]", "[(1234*2)]", True),
            ("[(1,000.5*2)]", "[(1000.5*2)]", True),
            ("[(1,000.5*2)]", "[(1, 1)]", False),
            ("[(1,000*2)]", "[(1000*2)]", True),
            ("[(1,000*2)]", "[(1, 0)]", False),
            ("[(2+1,000)]", "[(1002)]", True),
            ("(1,100.5+0)", "(1, 100.5)", True),
            ("(1E-3, 2, 3)", "(1e-3, 2, 3)", True),
            ("(1.25E+2, 2, X)", "(1.25e+2, 2, X)", True),
            ("(1E-3, 2, X)", "(1e-3, 2, x)", False),
            ("(E, 2, X)", "(e, 2, X)", False),
            ("[(1,100.5)]", "[(1100.5)]", False),
            ("[(1,100.5)]", "[(1, 100.5)]", True),
            ("[(1,100)]", "[(1, 100)]", True),
            ("[|1,000|]", "[1000]", True),
            ("[|1,000|]", "[|1000|]", True),
            ("[|1|,100.5+0)", "[|1|,100.5)", True),
            ("(-Infinity, 0]", "(-infinity, 0]", True),
            ("[-INF,2)", r"[-\infty, 2)", True),
            ("(-∞, 0]", "(-Infinity,0]", True),
            ("(-Infinity,0]", "(Infinity,0]", False),
            ("(1,)", "(1)", False),
            ("(1,)", "(1,0)", False),
            ("[1,100.5+0)", "[1,100.5)", True),
            ("[1,100.5+0)", "[1,100.5]", False),
            ("[1,100+1]", "[1,101]", True),
            ("((1,100.5))", "((1,100.50))", True),
            ("x=(([1,100.5+0)))", "[1,100.50)", True),
            ("((1,100.5])", "(1, 100.5)", False),
            ("((1,100.5))", "((1, 100.50))", True),
            ("((1,100.5))", "(1, 100.50)", True),
            ("((1,100.5))", "1100.5", False),
            ("(X, 1/2)", "(x, 0.5)", False),
            ("(X, 1/2)", "(X, 0.5)", True),
            ("(X, 1/2)", "(x, 1/2)", False),
            ("[1,100.5]", r"[1,100\frac{1}{2}]", True),
            ("[1, 100.5]", r"[1,100\frac{1}{2}]", True),
            (r"(1,100\frac{2}{4})", r"(1,100\frac{1}{2})", True),
            ("x=(√4,300.5)", r"(2,300\frac12)", True),
            ("[1,100.5)", "[1,1005e-1)", True),
            ("[1,100.5]", "[1,100.5)", False),
            ("(1,100.5)", "1100.5", False),
            ("(1,100.5)", "(100.5,1)", False),
            ("(1,100.5)", r"(1,100\frac13)", False),
            ("((1,100))", "1100", False),
            ("(2+1,000)", "1002", True),
            ("(1,000*2)", "2000", True),
            ("(1,100.5e0)", "(1, 100.5)", True),
            ("1,100.5", "1100.5", True),
            (r"(\frac{1,000}{2})", "500", True),
        ):
            with self.subTest(answer=answer, reference=reference):
                self.assertEqual(self.v(answer, reference), expected)
                self.assertEqual(self.v(reference, answer), expected)

    def test_mixed_numbers_keep_coordinate_separators(self) -> None:
        for point in (r"(1,100\frac{1}{2})", r"x=(1,100\frac12)", r"(1,100 \dfrac12)"):
            with self.subTest(point=point):
                self.assertEqual(self.v(point, "1100.5"), 0.0)
                self.assertEqual(self.v(point, "(1, 100.5)"), 1.0)
        self.assertEqual(self.v(r"√ 2\frac12", r"\sqrt{2}/2"), 1.0)
        self.assertEqual(self.v(r"√10,000\frac12", "50"), 1.0)

    def test_math_grades_only_answers_after_reasoning(self) -> None:
        for opening in ("<think>", ""):
            trace = opening + r"\boxed{7}</think>"
            self.assertEqual(self.v(trace + "4", trace + "5"), 0.0)
            self.assertEqual(self.v(trace + "4", trace + "4"), 1.0)
            self.assertEqual(self.v("4", trace + "4"), 1.0)
        self.assertEqual(self.v(r"<think>\boxed{7}</think>4", "4"), 1.0)
        # Without a trace in the reference, a closing tag alone is literal.
        self.assertEqual(self.v(r"\boxed{7}</think>4", "4"), 0.0)
        self.assertEqual(self.v("<think>4", "4"), 0.0)
        self.assertEqual(self.v("42", "\\boxed{42}\n</think>\n"), 0.0)
        self.assertEqual(self.v("4", r"\boxed{4} occurrences of </think>"), 1.0)
        self.assertEqual(self.v(r"\boxed{4}. The tag </think> closes reasoning.", "4"), 1.0)

    def test_raw_math_completion_with_plain_reference(self) -> None:
        for delimiter in ("\n</think>\n\n", "\r\n  </think>  \r\n"):
            output = r"\boxed{7}" + delimiter + "4"
            self.assertEqual(self.v(output, "4"), 1.0)
            self.assertEqual(self.v(output, "7"), 0.0)
            self.assertEqual(self.v(r"\boxed{7}" + delimiter, "7"), 0.0)

    def test_numbers_formatting_and_extraction(self) -> None:
        cases_match = [
            ("42", "42"),
            ("42.0", "42"),
            ("1,234.50", "1234.5"),
            ("$12.50", "12.5"),
            ("50%", "0.5"),
            ("50\\%", "0.5"),
            ("The answer is \\boxed{42}.", "42"),
            ("Let us compute: \\boxed{\\frac{1}{2}}", "0.5"),
            ("Step 1... #### 1,024", "1024"),
            ("Final Answer: 7", "7"),
            ("x = 5", "5"),
            ("y = 2x + 1", "1 + 2x"),
        ]
        for out, exp in cases_match:
            with self.subTest(out=out, exp=exp):
                self.assertEqual(self.v(out, exp), 1.0)

        cases_miss = [
            ("41", "42"),
            ("", "42"),
            ("42", ""),
            ("no answer here", "42"),
        ]
        for out, exp in cases_miss:
            with self.subTest(out=out, exp=exp):
                self.assertEqual(self.v(out, exp), 0.0)

    def test_fractions_radicals_complex_and_repeating(self) -> None:
        cases_match = [
            (r"\frac{1}{2}", "0.5"),
            (r"\dfrac{3}{6}", r"\tfrac{1}{2}"),
            (r"\frac12", "0.5"),
            (r"\dfrac12", "0.5"),
            (r"\tfrac12", "0.5"),
            (r"\cfrac12", "0.5"),
            ("Therefore, the final answer is: 3/4.", "0.75"),
            ("Therefore, the final answer is = 3/4.", "3/4"),
            ("x + 1 = 3", "3 = x + 1"),
            ("y = 2x + 1", "1 + 2x = y"),
            (r"\log_2(8)", "3"),
            (r"\log_{2}(8)", "3"),
            (r"\log_2 8", "3"),
            (r"\log_{10}(1000)", "3"),
            (r"\log_{1/2}(4)", "-2"),
            (r"\log_2^2(8)", "9"),
            (r"\log^2_2(8)", "9"),
            (r"\log_e(e^3)", "3"),
            (r"2\frac{1}{3}", r"\frac{7}{3}"),
            (r"0.\overline{3}", r"\frac{1}{3}"),
            (r"\sqrt{8}", r"2\sqrt{2}"),
            (r"\sqrt2", "2^(1/2)"),
            (r"\sqrt[3]{8}", "2"),
            ("3 + 4i", "4i + 3"),
            (r"2\pi", r"\pi * 2"),
            (r"\infty", "infinity"),
            (r"-\infty", "-inf"),
            (r"101_2", r"101_{2}"),
        ]
        for out, exp in cases_match:
            with self.subTest(out=out, exp=exp):
                self.assertEqual(self.v(out, exp), 1.0)

        self.assertEqual(self.v("3 + 4i", "3 - 4i"), 0.0)
        self.assertEqual(self.v(r"\infty", r"-\infty"), 0.0)
        self.assertEqual(self.v("101_2", "5"), 0.0)
        self.assertEqual(self.v(r"\log_1(8)", "3"), 0.0)
        self.assertEqual(self.v(r"\log_2(-8)", "3"), 0.0)
        self.assertEqual(self.v("x + 1 = 3", "4 = x + 1"), 0.0)

    def test_cot_think_stripping_in_local_validators(self) -> None:
        exact = validators.ExactMatch()
        self.assertEqual(exact("<think>20 + 13 = 33</think>33", "33"), 1.0)
        self.assertEqual(exact("<think>20 + 13 = 33</think>\n33", "33"), 1.0)
        self.assertEqual(exact("<think>wrong</think>34", "33"), 0.0)
        # Preserve <think> comparison when expected_output itself contains <think>
        self.assertEqual(exact("<think>a</think>33", "<think>a</think>33"), 1.0)
        self.assertEqual(exact("<think>a</think>33", "<think>b</think>33"), 0.0)

        as_json = validators.JSON()
        self.assertEqual(as_json('<think>build json</think>\n{"ok": true}'), 1.0)
        self.assertEqual(self.v("<think>guess 99</think>\\boxed{33}", "33"), 1.0)

    def test_symbolic_sets_tuples_intervals_pm_and_units(self) -> None:
        cases_match = [
            ("(x+1)^2", "x^2 + 2x + 1"),
            (r"\sin^2(x) + \cos^2(x)", "1"),
            (r"\pm 3", "3, -3"),
            (r"1 \pm 2", "-1, 3"),
            (r"\{1, 2, 3\}", r"\{3, 1, 2\}"),
            ("(1, 2)", r"\left(1, 2\right)"),
            ("[0, 1)", "[0, 1)"),
            (r"5 \text{ cm}", "5"),
            ("12 apples", "12"),
        ]
        for out, exp in cases_match:
            with self.subTest(out=out, exp=exp):
                self.assertEqual(self.v(out, exp), 1.0)

        # Tuples are ordered; intervals distinguish open vs closed
        self.assertEqual(self.v("(1, 2)", "(2, 1)"), 0.0)
        self.assertEqual(self.v("[0, 1)", "(0, 1)"), 0.0)
        self.assertEqual(self.v("(x+1)^2", "x^2 + 1"), 0.0)

    def test_math_functions_factorial_binom_abs_and_edge_cases(self) -> None:
        cases_match = [
            (r"\binom{5}{2}", "10"),
            ("5!", "120"),
            (r"|-7|", "7"),
            (r"\abs{-3 + 4i}", "5"),
            (r"\ln(e^3)", "3"),
            (r"\log(1000)", "3"),
            (r"\exp(0)", "1"),
            (r"\tan(\pi/4)", "1"),
            (r"\sec(0)", "1"),
            (r"\csc(\pi/2)", "1"),
            (r"\cot(\pi/4)", "1"),
            (r"\arcsin(0)", "0"),
            (r"\arccos(1)", "0"),
            (r"\arctan(0)", "0"),
            (r"\sinh(0)", "0"),
            (r"\cosh(0)", "1"),
            (r"\tanh(0)", "0"),
            ("(-8)^(1/3)", "-2"),
            ("i^2", "-1"),
            ("2*i + 3", "3 + 2i"),
            ("x = y", "x = y"),
            (r"30^\circ", "30"),
            ("45 degrees", "45"),
            (r"\text{yes}", "YES"),
            (r"\frac{1}{0}", r"\frac{1}{0}"),
            (r"2 \cdot 3 \times 4 \div 2", "12"),
            (r"The answer is \boxed{9}", "9"),
        ]
        for out, exp in cases_match:
            with self.subTest(out=out, exp=exp):
                self.assertEqual(self.v(out, exp), 1.0)

        cases_miss = [
            (r"\frac{1}{0}", "0"),
            (r"\csc(0)", "1"),
            (r"\sec(\pi/2)", "1"),
            (r"\cot(0)", "1"),
            (r"\ln(-1)", "0"),
            ("(-1)!", "1"),
            ("171!", "1"),
            ("x = 1", "y = 2"),
            ("1, 2", "1, 2, 3"),
            ("1, 2", "1, 3"),
            (r"\{1, 2\}", r"\{1, 3\}"),
            ("(1, 2)", "(1, 2, 3)"),
            ("2 + ", "2"),
            ("@#$", "1"),
            ("5", None),
        ]
        for out, exp in cases_miss:
            with self.subTest(out=out, exp=exp):
                self.assertEqual(self.v(out, exp), 0.0)


class IFEvalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.v = validators.IFEval()

    def _check(self, text: str, inst_id: str, kw: dict[str, object], expected: float) -> None:
        spec = json.dumps({"instruction_id_list": [inst_id], "kwargs": [kw]})
        self.assertEqual(self.v(text, spec), expected, msg=f"{inst_id} with {kw} on {text!r}")

    def test_keywords_and_language(self) -> None:
        self._check("The quick brown fox jumps.", "keywords:existence", {"keywords": ["quick", "fox"]}, 1.0)
        self._check("The quick brown fox.", "keywords:existence", {"keywords": ["cat"]}, 0.0)
        self._check("cat dog cat", "keywords:frequency", {"keyword": "cat", "frequency": 2, "relation": "at least"}, 1.0)
        self._check("cat dog", "keywords:frequency", {"keyword": "cat", "frequency": 2, "relation": "at least"}, 0.0)
        self._check("cat dog", "keywords:frequency", {"keyword": "cat", "frequency": 2, "relation": "less than"}, 1.0)
        self._check("hello world", "keywords:forbidden_words", {"forbidden_words": ["bad", "evil"]}, 1.0)
        self._check("hello bad world", "keywords:forbidden_words", {"forbidden_words": ["bad"]}, 0.0)
        self._check("banana", "keywords:letter_frequency", {"letter": "a", "let_frequency": 3, "let_relation": "at least"}, 1.0)
        self._check("banana", "keywords:letter_frequency", {"letter": "a", "let_frequency": 3, "let_relation": "less than"}, 0.0)

        self._check(
            "This is a clear English response with common words and the right structure for testing.",
            "language:response_language",
            {"language": "en"},
            1.0,
        )
        self._check(
            "Bonjour les amis, je suis tres heureux de vous rencontrer dans cette belle ville.",
            "language:response_language",
            {"language": "fr"},
            1.0,
        )
        self._check(
            "这是中文回答，包含足够多的汉字用于语言检测测试。",
            "language:response_language",
            {"language": "zh"},
            1.0,
        )
        self._check(
            "Hello world this is definitely English text with the words.",
            "language:response_language",
            {"language": "zh"},
            0.0,
        )

    def test_length_and_detectable_constraints(self) -> None:
        self._check("One sentence. Two sentences. Three sentences.", "length_constraints:number_sentences", {"num_sentences": 3, "relation": "at least"}, 1.0)
        self._check("Only one sentence.", "length_constraints:number_sentences", {"num_sentences": 3, "relation": "at least"}, 0.0)
        self._check("Para 1\n***\nPara 2\n***\nPara 3", "length_constraints:number_paragraphs", {"num_paragraphs": 3}, 1.0)
        self._check("Para 1\n***\nPara 2", "length_constraints:number_paragraphs", {"num_paragraphs": 3}, 0.0)
        self._check("one two three four five", "length_constraints:number_words", {"num_words": 5, "relation": "at least"}, 1.0)
        self._check("one two", "length_constraints:number_words", {"num_words": 5, "relation": "at least"}, 0.0)
        self._check(
            "First para.\n\nSecond starts here.",
            "length_constraints:nth_paragraph_first_word",
            {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "Second"},
            1.0,
        )
        self._check(
            "First para.\n\nWrong word here.",
            "length_constraints:nth_paragraph_first_word",
            {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "Second"},
            0.0,
        )
        self._check("Hello [name] from [city]!", "detectable_content:number_placeholders", {"num_placeholders": 2}, 1.0)
        self._check("Hello [name]!", "detectable_content:number_placeholders", {"num_placeholders": 2}, 0.0)
        self._check("Main text.\nP.S. Don't forget!", "detectable_content:postscript", {"postscript_marker": "P.S."}, 1.0)
        self._check("Main text only.", "detectable_content:postscript", {"postscript_marker": "P.S."}, 0.0)

    def test_format_combination_startend_case_punctuation(self) -> None:
        self._check("* one\n* two\n* three", "detectable_format:number_bullet_lists", {"num_bullets": 3}, 1.0)
        self._check("* one\n* two", "detectable_format:number_bullet_lists", {"num_bullets": 3}, 0.0)
        # Markdown *italic text* at line start must not be counted as a bullet
        self._check("*italic text*\n* one\n* two", "detectable_format:number_bullet_lists", {"num_bullets": 2}, 1.0)
        self._check("*italic text*", "detectable_format:number_bullet_lists", {"num_bullets": 1}, 0.0)
        self._check("-1 is negative\n- real bullet", "detectable_format:number_bullet_lists", {"num_bullets": 1}, 1.0)
        self._check("My answer is yes.", "detectable_format:constrained_response", {}, 1.0)
        self._check("I am not sure at all.", "detectable_format:constrained_response", {}, 0.0)
        self._check("Look at *this* and *that*.", "detectable_format:number_highlighted_sections", {"num_highlights": 2}, 1.0)
        self._check("Section 1\nIntro\nSection 2\nBody", "detectable_format:multiple_sections", {"section_spliter": "Section", "num_sections": 2}, 1.0)
        self._check('```json\n{"a": 1}\n```', "detectable_format:json_format", {}, 1.0)
        self._check("not json at all", "detectable_format:json_format", {}, 0.0)
        self._check("<<My Title>>\nBody text.", "detectable_format:title", {}, 1.0)
        self._check("No title here.", "detectable_format:title", {}, 0.0)
        self._check("Resp A\n******\nResp B", "combination:two_responses", {}, 1.0)
        self._check("Only one response", "combination:two_responses", {}, 0.0)
        self._check("Write a poem.\nRoses are red.", "combination:repeat_prompt", {"prompt_to_repeat": "Write a poem."}, 1.0)
        self._check("Roses are red.", "combination:repeat_prompt", {"prompt_to_repeat": "Write a poem."}, 0.0)
        self._check("Hello world. THE END", "startend:end_checker", {"end_phrase": "THE END"}, 1.0)
        self._check("Hello world.", "startend:end_checker", {"end_phrase": "THE END"}, 0.0)
        self._check('"Quoted response"', "startend:quotation", {}, 1.0)
        self._check("Unquoted response", "startend:quotation", {}, 0.0)
        self._check("ALL CAPS RESPONSE HERE!", "change_case:english_capital", {}, 1.0)
        self._check("Not All Caps", "change_case:english_capital", {}, 0.0)
        self._check("all lowercase response here!", "change_case:english_lowercase", {}, 1.0)
        self._check("Has Uppercase", "change_case:english_lowercase", {}, 0.0)
        self._check("HELLO WORLD hello", "change_case:capital_word_frequency", {"capital_frequency": 2, "capital_relation": "at least"}, 1.0)
        self._check("No commas in this sentence at all.", "punctuation:no_comma", {}, 1.0)
        self._check("Oops, a comma.", "punctuation:no_comma", {}, 0.0)

    def test_multi_instruction_and_invalid_spec(self) -> None:
        spec = json.dumps(
            {
                "instruction_id_list": ["punctuation:no_comma", "keywords:existence"],
                "kwargs": [{}, {"keywords": ["alpha"]}],
            }
        )
        self.assertEqual(self.v("alpha beta gamma", spec), 1.0)
        self.assertAlmostEqual(self.v("alpha, beta gamma", spec), 0.5)
        self.assertEqual(self.v("beta, gamma", spec), 0.0)
        self.assertEqual(self.v("hello", "not-json"), 0.0)
        self.assertEqual(self.v("hello", "{}"), 0.0)
        # Unknown instruction id -> 0.0
        self.assertEqual(self.v("hello", json.dumps({"instruction_id_list": ["unknown:rule"], "kwargs": [{}]})), 0.0)

    def test_language_detector_scripts_and_european_profiles(self) -> None:
        from grad.validators import detect_language

        samples = [
            ("", "unknown"),
            ("12345 !!!", "unknown"),
            ("こんにちは世界これは日本語です", "ja"),
            ("안녕하세요 반갑습니다 한국어 테스트", "ko"),
            ("Ελληνικά είναι μια όμορφη γλώσσα", "el"),
            ("שלום עולם זו בדיקה בעברית", "he"),
            ("สวัสดีชาวโลก นี่คือการทดสอบภาษาไทย", "th"),
            ("यह हिंदी भाषा का एक सरल परीक्षण है और यह सही है", "hi"),
            ("मराठी भाषा आणि ती सुंदर आहे ळ", "mr"),
            ("مرحبا بالعالم هذا اختبار للغة العربية في الجملة", "ar"),
            ("یہ اردو زبان کا ایک آسان ٹیسٹ ہے", "ur"),
            ("این یک آزمایش فارسی با کلمات پیچیده و چقدر جالب است", "fa"),
            ("Привет мир это тест русского языка и его слов ы э ё", "ru"),
            ("Привіт світ це українська мова і її слова ї є ґ", "uk"),
            ("Здравейте това е български език ъ ъ ъ и думи", "bg"),
            ("Xin chào thế giới đây là tiếng Việt rất đẹp", "vi"),
            ("Das ist ein deutscher Satz über die große Straße mit ß.", "de"),
            ("Hola amigos, el niño está en España ¡qué bien!", "es"),
            ("Olá, não é possível falar português sem coração.", "pt"),
            ("Cześć, żółć i gęś to polskie słowa z ą ę ł.", "pl"),
            ("Merhaba dünya, Türkçe güzel bir dildir ğ ı ş ö ü.", "tr"),
            ("Hej världen, det är ett år på svenska med å.", "sv"),
            ("Tämä on suomen kielen lause jossa on ä ja ö.", "fi"),
            ("Ciao amici, questo è un testo italiano molto bello con una casa.", "it"),
            ("Hallo vrienden, dit is een Nederlandse tekst met het en een.", "nl"),
            ("Halo teman, ini adalah bahasa Indonesia yang baik dan benar.", "id"),
            ("Habari rafiki, hii ni lugha ya Kiswahili na ni nzuri sana.", "sw"),
            ("Bonjour!", "fr"),
            ("Hola amigo", "es"),
            ("Guten Tag", "de"),
            ("Ciao!", "it"),
            ("Olá!", "pt"),
            ("Hello!", "en"),
            ("xyzzy", "unknown"),
        ]
        for text, expected in samples:
            with self.subTest(expected=expected):
                self.assertEqual(detect_language(text), expected)

        # Additional IFEval branch coverage: postscript P.P.S., sections, bullets with '-', JSON fence, title edge cases, repeat prompt, quotation, capital freq less than
        self._check("Body.\nP.P.S. Note.", "detectable_content:postscript", {"postscript_marker": "P.P.S."}, 1.0)
        self._check("- a\n- b", "detectable_format:number_bullet_lists", {"num_bullets": 2}, 1.0)
        self._check("**bold** and *italic*", "detectable_format:number_highlighted_sections", {"num_highlights": 2}, 1.0)
        self._check('{"k": [1, 2]}', "detectable_format:json_format", {}, 1.0)
        self._check("```\n[1, 2]\n```", "detectable_format:json_format", {}, 1.0)
        self._check("<<>>", "detectable_format:title", {}, 0.0)
        self._check("My answer is no.", "detectable_format:constrained_response", {}, 1.0)
        self._check("My answer is maybe.", "detectable_format:constrained_response", {}, 1.0)
        self._check("hello world", "change_case:capital_word_frequency", {"capital_frequency": 2, "capital_relation": "less than"}, 1.0)
        self._check("Dr. Smith went home. He slept 3.5 hours!", "length_constraints:number_sentences", {"num_sentences": 2, "relation": "at least"}, 1.0)
        self._check("Only one para", "length_constraints:nth_paragraph_first_word", {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "x"}, 0.0)


if __name__ == "__main__":
    unittest.main()

import { afterEach, describe, expect, it } from "vitest";

import { BENCHMARKS } from "../src/benchmarks.js";
import {
  choiceMatches,
  extractMathAnswer,
  finalNumberMatches,
  mathEquivalenceMatches,
} from "../src/services/evals/answers.js";
import {
  detectLanguage,
  IFEVAL_INSTRUCTION_IDS,
  ifevalScore,
  verifyIFEvalInstruction,
} from "../src/services/evals/ifeval.js";
import { makeEvalHarness, type EvalHarness } from "./fixtures/evals.js";
import { FakeWorker } from "./fixtures/worker.js";

type Json = Record<string, unknown> & { id?: string; code?: string };

describe("benchmark answer checks", () => {
  it("compares the final number", () => {
    expect(finalNumberMatches("so 3 + 4 = 7\n#### 7", "7")).toBe(true);
    expect(finalNumberMatches("The answer is $1,018.", "1018")).toBe(true);
    expect(finalNumberMatches("It is 18.0", "18")).toBe(true);
    expect(finalNumberMatches("#### 42 then 7", "7")).toBe(true);
    expect(finalNumberMatches("about 19", "18")).toBe(false);
    expect(finalNumberMatches("no number", "18")).toBe(false);
    expect(finalNumberMatches("18", null)).toBe(false);
    // A list or a range is not one number, and a range's dash is no sign.
    expect(finalNumberMatches("the primes are 2,3,5", "5")).toBe(true);
    expect(finalNumberMatches("from 3-5", "5")).toBe(true);
    expect(finalNumberMatches("it is -7", "-7")).toBe(true);
    expect(finalNumberMatches("#### 1,234,567.5", "1234567.5")).toBe(true);
    expect(finalNumberMatches("The probability is .5", "0.5")).toBe(true);
    expect(finalNumberMatches("#### -.25", "-0.25")).toBe(true);
  });

  it("finds the chosen letter", () => {
    expect(choiceMatches("Answer: C", "C")).toBe(true);
    expect(choiceMatches("The answer is (b).", "B")).toBe(true);
    expect(choiceMatches("C", "C")).toBe(true);
    expect(choiceMatches("(D) because ...", "D")).toBe(true);
    expect(choiceMatches("Answer: A", "C")).toBe(false);
    expect(choiceMatches("I think it's the second one", "B")).toBe(false);
    expect(choiceMatches("C", null)).toBe(false);
    // Prose before the answer: "answer is a" names no option, "I" is a pronoun.
    expect(choiceMatches("The answer is a bit tricky. Answer: C", "C")).toBe(
      true,
    );
    expect(choiceMatches("The answer is a bit tricky. Answer: C", "A")).toBe(
      false,
    );
    expect(choiceMatches("Answer: I think B", "I")).toBe(false);
    expect(choiceMatches("Answer: I", "I")).toBe(true);
    expect(choiceMatches("ANSWER: **D**", "D")).toBe(true);
    expect(choiceMatches("**Answer:** B", "B")).toBe(true);
    expect(choiceMatches("**Answer**: C", "C")).toBe(true);
    expect(choiceMatches("(b)", "B")).toBe(true);
    expect(choiceMatches("b", "B")).toBe(true);
  });

  it("pins every benchmark to a full commit", () => {
    const entries = Object.entries(BENCHMARKS);
    expect(entries.length).toBe(13);
    for (const [name, b] of entries) {
      expect(name).toMatch(/^[a-z0-9_]+$/);
      expect(b.revision).toMatch(/^[0-9a-f]{40}$/);
      expect(b.rows).toBeGreaterThan(0);
      expect(b.rubric[0]?.kind).toBe("validator");
    }
  });

  it("extracts and checks MATH-500 style mathematical equivalence (50+ cases)", () => {
    // Extraction: nested braces, multiple boxes, ####, Answer: prefix, fallback
    expect(extractMathAnswer("Work... $\\boxed{\\frac{\\sqrt{3}}{2}}$.")).toBe(
      "\\frac{\\sqrt{3}}{2}",
    );
    expect(
      extractMathAnswer(
        "First \\boxed{1}, then final \\boxed{\\left( 3, \\frac{\\pi}{2} \\right)}.",
      ),
    ).toBe("\\left( 3, \\frac{\\pi}{2} \\right)");
    expect(extractMathAnswer("Step 1\n#### 42")).toBe("42");
    expect(extractMathAnswer("Therefore, the final answer is 7/3")).toBe("7/3");
    expect(extractMathAnswer("line 1\n27")).toBe("27");

    const equivalentPairs: Array<[string, string]> = [
      // Basic numbers, formatting, signs, commas
      ["\\boxed{42}", "42"],
      ["$42.$", "42"],
      ["\\boxed{1,234}", "1234"],
      ["\\boxed{-50}", "-50"],
      ["\\boxed{0.5}", "\\frac{1}{2}"],
      ["\\boxed{.25}", "\\frac{1}{4}"],
      ["\\boxed{\\dfrac{14}{3}}", "\\frac{14}{3}"],
      ["\\boxed{\\tfrac{3}{56}}", "3/56"],
      ["\\boxed{\\frac12}", "0.5"],
      ["\\boxed{\\dfrac12}", "0.5"],
      ["\\boxed{\\tfrac12}", "0.5"],
      ["\\boxed{\\cfrac12}", "0.5"],
      ["Therefore, the final answer is: 3/4.", "0.75"],
      ["x + 1 = 3", "3 = x + 1"],
      ["\\log_2(8)", "3"],
      ["\\log_{10}(1000)", "3"],
      ["\\log_2^2(8)", "9"],
      ["\\boxed{\\frac{6}{4}}", "\\frac{3}{2}"],
      // Mixed numbers
      ["\\boxed{2\\frac{1}{3}}", "\\frac{7}{3}"],
      ["\\boxed{-1 \\frac{1}{2}}", "-1.5"],
      // Radicals
      ["\\boxed{3\\sqrt{13}}", "\\sqrt{117}"],
      ["\\boxed{11\\sqrt2}", "11\\sqrt{2}"],
      ["\\boxed{\\frac{\\sqrt{2}}{2}}", "\\frac{1}{\\sqrt{2}}"],
      ["\\boxed{\\sqrt[3]{8}}", "2"],
      ["\\boxed{\\sqrt[3]{-8}}", "-2"],
      // Pi & trig & log & factorial & binomial
      ["\\boxed{\\frac{\\pi}{2}}", "1.57079632679"],
      ["\\boxed{2\\pi}", "2 * \\pi"],
      ["\\boxed{\\sin(\\frac{\\pi}{6})}", "\\frac{1}{2}"],
      ["\\boxed{\\cos(\\frac{\\pi}{3})}", "0.5"],
      ["\\boxed{\\sin^2(\\frac{\\pi}{4})}", "0.5"],
      ["\\boxed{\\ln(e^3)}", "3"],
      ["\\boxed{5!}", "120"],
      ["\\boxed{\\binom{5}{2}}", "10"],
      // Percentages & degrees
      ["\\boxed{50\\%}", "0.5"],
      ["\\boxed{50%}", "\\frac{1}{2}"],
      ["\\boxed{90^\\circ}", "90"],
      ["\\boxed{45^{\\circ}}", "45"],
      ["\\boxed{45°}", "45 degrees"],
      // Complex numbers
      ["\\boxed{6 - 5i}", "-5i + 6"],
      ["\\boxed{6+9i}", "6 + 9i"],
      ["\\boxed{-2 + 7i}", "7i - 2"],
      // Assignments
      ["\\boxed{x = 5}", "5"],
      ["\\boxed{5}", "x=5"],
      // Tuples, intervals, sets, bare root lists
      ["\\boxed{\\left( 3, \\frac{\\pi}{2} \\right)}", "(3, \\pi/2)"],
      ["\\boxed{(1, 2)}", "(2/2, 4/2)"],
      ["\\boxed{[0, 1)}", "[0, 2/2)"],
      ["\\boxed{\\{1, 2, 3\\}}", "\\{3, 1, 2\\}"],
      ["\\boxed{1, -2}", "-2, 1"],
      ["\\boxed{3, 5, 7}", "7, 3, 5"],
      // Symbolic equivalence
      ["\\boxed{p - q}", "-q + p"],
      ["\\boxed{(x+1)^2}", "x^2 + 2x + 1"],
      ["\\boxed{2(a + b)}", "2a + 2b"],
      // Text & base notation & +/- & infinity
      ["\\boxed{\\text{Evelyn}}", "Evelyn"],
      ["\\boxed{evelyn}", "\\text{Evelyn}"],
      ["\\boxed{52_{8}}", "52_8"],
      ["\\boxed{3 \\pm 2}", "3 \\pm 2"],
      ["\\boxed{\\infty}", "∞"],
      ["\\boxed{|-7|}", "7"],
    ];
    for (const [got, want] of equivalentPairs) {
      expect(
        mathEquivalenceMatches(got, want),
        `expected ${got} == ${want}`,
      ).toBe(true);
    }

    const nonEquivalentPairs: Array<[string, string]> = [
      ["\\boxed{41}", "42"],
      ["\\boxed{0.51}", "\\frac{1}{2}"],
      ["\\boxed{-5}", "5"],
      ["\\boxed{(1, 2)}", "(2, 1)"],
      ["\\boxed{[0, 1]}", "(0, 1)"],
      ["\\boxed{(0, 1]}", "[0, 1)"],
      ["\\boxed{p - q}", "q - p"],
      ["\\boxed{x + 1}", "x + 2"],
      ["\\boxed{6 - 5i}", "6 + 5i"],
      ["\\boxed{52_8}", "52"],
      ["\\boxed{52_8}", "52_7"],
      ["\\boxed{\\{1, 2\\}}", "\\{1, 3\\}"],
      ["\\boxed{\\text{Alice}}", "\\text{Evelyn}"],
      ["\\boxed{50%}", "50"],
      ["", "5"],
    ];
    for (const [got, want] of nonEquivalentPairs) {
      expect(
        mathEquivalenceMatches(got, want),
        `expected ${got} != ${want}`,
      ).toBe(false);
    }
    expect(mathEquivalenceMatches("42", null)).toBe(false);
  });

  it("verifies all 25 Google IFEval instruction IDs and fractional scoring", () => {
    expect(IFEVAL_INSTRUCTION_IDS.length).toBe(25);

    const cases: Array<[string, Record<string, unknown>, string, string]> = [
      ["punctuation:no_comma", {}, "Hello world today", "Hello, world today"],
      [
        "detectable_format:number_highlighted_sections",
        { num_highlights: 2 },
        "Here is *section one* and **section two**.",
        "Here is only *one section*.",
      ],
      [
        "detectable_format:number_bullet_lists",
        { num_bullets: 3 },
        "Items:\n* one\n* two\n- three",
        "Items:\n* one\n* two",
      ],
      [
        "detectable_format:json_format",
        {},
        '```json\n{"a": 1, "b": [2, 3]}\n```',
        "not json at all",
      ],
      [
        "detectable_format:title",
        {},
        "<<My Great Title>>\nBody text here.",
        "My Great Title\nBody text here.",
      ],
      [
        "detectable_format:multiple_sections",
        { section_spliter: "SECTION", num_sections: 2 },
        "SECTION 1\nHello\nSECTION 2\nWorld",
        "SECTION 1\nOnly one section",
      ],
      [
        "detectable_format:constrained_response",
        {},
        "After careful thought, My answer is yes.",
        "Yes I think so.",
      ],
      [
        "detectable_content:number_placeholders",
        { num_placeholders: 2 },
        "Dear [name], welcome to [city].",
        "Dear [name], welcome.",
      ],
      [
        "detectable_content:postscript",
        { postscript_marker: "P.S." },
        "Main letter.\n\nP.S. Bring your coat.",
        "Main letter without postscript.",
      ],
      [
        "keywords:existence",
        { keywords: ["rocket", "orbit"] },
        "The rocket reached orbit safely.",
        "The rocket launched safely.",
      ],
      [
        "keywords:frequency",
        { keyword: "apple", frequency: 2, relation: "at least" },
        "Apple pie and apple cider.",
        "Only one apple here.",
      ],
      [
        "keywords:forbidden_words",
        { forbidden_words: ["secret", "hidden"] },
        "Everything is completely open.",
        "This has a secret word inside.",
      ],
      [
        "keywords:letter_frequency",
        { letter: "e", let_frequency: 3, let_relation: "at least" },
        "Three green trees.",
        "One dog.",
      ],
      [
        "length_constraints:number_words",
        { num_words: 5, relation: "less than" },
        "One two three four",
        "One two three four five six",
      ],
      [
        "length_constraints:number_sentences",
        { num_sentences: 2, relation: "at least" },
        "Dr. Smith arrived at 3.14 p.m. He smiled!",
        "Dr. Smith arrived at 3.14 p.m.",
      ],
      [
        "length_constraints:number_paragraphs",
        { num_paragraphs: 2 },
        "First paragraph here.\n***\nSecond paragraph here.",
        "Only one paragraph here.",
      ],
      [
        "length_constraints:nth_paragraph_first_word",
        { num_paragraphs: 2, nth_paragraph: 2, first_word: "weekend" },
        "First paragraph text.\n\nWeekend plans are great.",
        "First paragraph text.\n\nMonday plans are great.",
      ],
      [
        "change_case:english_capital",
        {},
        "ALL CAPITAL LETTERS HERE!",
        "Not All Capital Letters.",
      ],
      [
        "change_case:english_lowercase",
        {},
        "all lowercase letters here.",
        "Some Capital letters here.",
      ],
      [
        "change_case:capital_word_frequency",
        { capital_frequency: 2, capital_relation: "at least" },
        "THIS is REALLY great.",
        "THIS is great.",
      ],
      [
        "startend:end_checker",
        { end_phrase: "Is there anything else I can help with?" },
        "Done! Is there anything else I can help with?",
        "Done! Goodbye.",
      ],
      [
        "startend:quotation",
        {},
        '"This entire response is quoted."',
        "Not quoted at all.",
      ],
      [
        "combination:repeat_prompt",
        { prompt_to_repeat: "Explain gravity." },
        "Explain gravity.\nGravity is a fundamental force.",
        "Gravity is a fundamental force.",
      ],
      [
        "combination:two_responses",
        {},
        "Response one is here.\n******\nResponse two is different.",
        "Response one is here.\n******\nResponse one is here.",
      ],
      [
        "language:response_language",
        { language: "de" },
        "Der schnelle braune Fuchs springt über den faulen Hund und ist nicht müde.",
        "The quick brown fox jumps over the lazy dog and is not tired.",
      ],
    ];

    for (const [id, kw, good, bad] of cases) {
      expect(
        verifyIFEvalInstruction(id, good, kw),
        `expected ${id} to pass`,
      ).toBe(true);
      expect(
        verifyIFEvalInstruction(id, bad, kw),
        `expected ${id} to fail`,
      ).toBe(false);
    }

    // Spot-check diverse IFEval scripts & languages
    expect(detectLanguage("한국어 테스트 문장입니다")).toBe("ko");
    expect(detectLanguage("これは日本語のテストです")).toBe("ja");
    expect(detectLanguage("这是一个中文测试句子")).toBe("zh");
    expect(detectLanguage("สวัสดีครับ นี่คือการทดสอบภาษาไทย")).toBe("th");
    expect(detectLanguage("ಕನ್ನಡ ಭಾಷೆಯ ಪರೀಕ್ಷೆ")).toBe("kn");
    expect(
      detectLanguage("यह हिंदी में एक परीक्षण वाक्य है और यह सही है"),
    ).toBe("hi");
    expect(
      detectLanguage("हे मराठी भाषेतील एक वाक्य आहे आणि खूप छान आहे"),
    ).toBe("mr");
    expect(detectLanguage("यो नेपाली भाषाको परीक्षण वाक्य हो र राम्रो छ")).toBe(
      "ne",
    );
    expect(detectLanguage("هذا نص تجريبي باللغة العربية في هذا الاختبار")).toBe(
      "ar",
    );
    expect(
      detectLanguage(
        "این یک متن آزمایشی برای زبان فارسی است که در اینجا نوشته شده",
      ),
    ).toBe("fa");
    expect(
      detectLanguage("یہ اردو زبان کا ایک تجرباتی جملہ ہے اور یہ درست ہے"),
    ).toBe("ur");
    expect(
      detectLanguage("Это тестовое предложение на русском языке для проверки"),
    ).toBe("ru");
    expect(
      detectLanguage("Това е тестово изречение на български език за проверка"),
    ).toBe("bg");
    expect(
      detectLanguage("Đây là một câu kiểm tra tiếng Việt rất rõ ràng"),
    ).toBe("vi");
    expect(
      detectLanguage("Tämä on suomenkielinen testilause ja se toimii hyvin"),
    ).toBe("fi");
    expect(
      detectLanguage(
        "Hii ni sentensi ya majaribio kwa lugha ya Kiswahili katika mradi",
      ),
    ).toBe("sw");

    // Fractional scoring: 1 of 2 constraints satisfied = 0.5, 2 of 2 = 1.0
    const spec = JSON.stringify({
      instruction_id_list: ["punctuation:no_comma", "startend:quotation"],
      kwargs: [{}, {}],
    });
    expect(ifevalScore('"Hello world"', spec)).toBe(1);
    expect(ifevalScore('"Hello, world"', spec)).toBe(0.5);
    expect(ifevalScore("Hello, world", spec)).toBe(0);
    expect(ifevalScore("anything", null)).toBe(0);
    expect(ifevalScore("anything", "not-json")).toBe(0);
  });

  it("hardens math_equivalence against infinite recursion, malformed LaTeX DoS, units, mixed fractions, and compact intervals", () => {
    // Non-assignment equations must not infinitely recurse
    expect(mathEquivalenceMatches("x + 1 = 2", "2")).toBe(false);
    expect(mathEquivalenceMatches("2 = 2", "2")).toBe(false);
    expect(mathEquivalenceMatches("x = 1 = 2", "2")).toBe(false);
    expect(mathEquivalenceMatches("a = b = c", "c")).toBe(false);

    // Deeply nested / oversized malformed LaTeX must terminate fast without stack overflow
    const t0 = Date.now();
    expect(
      mathEquivalenceMatches(`${"(".repeat(3000)}1${")".repeat(3000)}`, "1"),
    ).toBe(false);
    expect(mathEquivalenceMatches(`${"-".repeat(1001)}1`, "1")).toBe(false);
    expect(mathEquivalenceMatches(`${"-".repeat(5000)}1`, "1")).toBe(false);
    expect(
      mathEquivalenceMatches(
        `${"\\frac{".repeat(200)}1${"}{2}".repeat(200)}`,
        "1",
      ),
    ).toBe(false);
    expect(Date.now() - t0).toBeLessThan(200);

    // Non-integer fractions next to a coefficient multiply (not mixed-number addition)
    expect(
      mathEquivalenceMatches("\\boxed{2\\frac{\\pi}{3}}", "\\frac{2\\pi}{3}"),
    ).toBe(true);
    expect(
      mathEquivalenceMatches("\\boxed{2\\frac{\\sqrt{3}}{2}}", "\\sqrt{3}"),
    ).toBe(true);
    expect(
      mathEquivalenceMatches("\\boxed{2\\frac{x}{5}}", "\\frac{2x}{5}"),
    ).toBe(true);
    expect(
      mathEquivalenceMatches("\\boxed{2\\frac{1}{3}}", "\\frac{7}{3}"),
    ).toBe(true);

    // Trailing units vs unitless references (and never matching mismatched units or variables)
    expect(mathEquivalenceMatches("\\boxed{5\\text{ cm}}", "5")).toBe(true);
    expect(mathEquivalenceMatches("\\boxed{5\\text{cm}}", "5")).toBe(true);
    expect(
      mathEquivalenceMatches("\\boxed{\\frac{1}{2}\\text{ cm}}", "0.5"),
    ).toBe(true);
    expect(
      mathEquivalenceMatches("\\boxed{5\\text{ cm}}", "\\boxed{5\\text{ m}}"),
    ).toBe(false);
    expect(mathEquivalenceMatches("\\boxed{5x}", "5")).toBe(false);

    // Compact intervals/tuples, nested shorthand, +\infty, unbraced decimal \boxed
    expect(mathEquivalenceMatches("\\boxed{[0,100]}", "[0, 100]")).toBe(true);
    expect(mathEquivalenceMatches("\\boxed{(1,200)}", "(1, 200)")).toBe(true);
    expect(
      mathEquivalenceMatches("\\boxed{[0, +\\infty)}", "[0, \\infty)"),
    ).toBe(true);
    expect(
      mathEquivalenceMatches("\\boxed{\\frac{\\frac12}{3}}", "\\frac{1}{6}"),
    ).toBe(true);
    expect(
      mathEquivalenceMatches("\\boxed{\\sqrt{\\sqrt4}}", "\\sqrt{2}"),
    ).toBe(true);
    expect(mathEquivalenceMatches("Therefore \\boxed 3.14.", "3.14")).toBe(
      true,
    );
  });

  it("hardens ifeval against empty outputs, ReDoS, French/Portuguese misclassification, Unicode forbidden words, and contractions", () => {
    // Empty / whitespace outputs must fail every constraint (matches Google IFEval)
    expect(verifyIFEvalInstruction("punctuation:no_comma", "", {})).toBe(false);
    expect(
      verifyIFEvalInstruction("punctuation:no_comma", "   \n\t ", {}),
    ).toBe(false);
    expect(
      verifyIFEvalInstruction("keywords:forbidden_words", "", {
        forbidden_words: ["apple"],
      }),
    ).toBe(false);
    expect(
      verifyIFEvalInstruction("length_constraints:number_words", "", {
        num_words: 50,
        relation: "less than",
      }),
    ).toBe(false);

    // French and Portuguese with circumflexes must not be misclassified as Vietnamese
    expect(
      detectLanguage("C'est même très bien d'être à l'hôtel dans la forêt."),
    ).toBe("fr");
    expect(
      detectLanguage("Você tem três livros para ler com seu avô hoje."),
    ).toBe("pt");

    // Short non-English phrases must not tie-break to English
    expect(detectLanguage("Bonjour!")).toBe("fr");
    expect(detectLanguage("Hola amigo")).toBe("es");
    expect(detectLanguage("Guten Tag")).toBe("de");
    expect(detectLanguage("xyzzy")).toBe("unknown");

    // Markdown *italic* at line start must not be counted as a bullet
    expect(
      verifyIFEvalInstruction(
        "detectable_format:number_bullet_lists",
        "*italic text*\n* real bullet 1\n* real bullet 2",
        { num_bullets: 2 },
      ),
    ).toBe(true);
    expect(
      verifyIFEvalInstruction(
        "detectable_format:number_bullet_lists",
        "*italic text*",
        { num_bullets: 1 },
      ),
    ).toBe(false);

    // Unicode forbidden words, contractions in capital frequency, empty interior two_responses
    expect(
      verifyIFEvalInstruction(
        "keywords:forbidden_words",
        "We visited the café today.",
        { forbidden_words: ["café"] },
      ),
    ).toBe(false);
    expect(
      verifyIFEvalInstruction(
        "change_case:capital_word_frequency",
        "I'M SURE.",
        { capital_frequency: 2, capital_relation: "at least" },
      ),
    ).toBe(true);
    expect(
      verifyIFEvalInstruction(
        "change_case:capital_word_frequency",
        "DON'T stop.",
        { capital_frequency: 2, capital_relation: "at least" },
      ),
    ).toBe(false);
    expect(
      verifyIFEvalInstruction(
        "combination:two_responses",
        "First answer\n******\n\n******\nSecond answer",
        {},
      ),
    ).toBe(false);

    // ReDoS safety: 50k whitespace/dots must complete in milliseconds
    const t0 = Date.now();
    expect(
      verifyIFEvalInstruction(
        "detectable_content:postscript",
        `${" ".repeat(50_000)}hello`,
        { postscript_marker: "P.S." },
      ),
    ).toBe(false);
    expect(
      verifyIFEvalInstruction(
        "length_constraints:number_sentences",
        `${".".repeat(50_000)}a`,
        { num_sentences: 1, relation: "at least" },
      ),
    ).toBe(true);
    expect(Date.now() - t0).toBeLessThan(200);
  });
});

describe("datasets.from_benchmark", () => {
  let h: EvalHarness;

  afterEach(async () => {
    await h.close();
  });

  it("imports at the pinned revision and evals default to its answer check", async () => {
    h = await makeEvalHarness();
    const worker = new FakeWorker(h.t);
    const created = await h.t.json<Json>("/v1/datasets/gsm8k-2/imports", {
      body: { source: { kind: "benchmark", benchmark: "gsm8k", limit: 2 } },
    });
    expect(created.status).toBe(202);
    expect(created.body.source).toEqual({
      kind: "hf",
      repo: "openai/gsm8k",
      config: "main",
      split: "test",
      revision: BENCHMARKS.gsm8k.revision,
      columns: {},
      benchmark: "gsm8k",
      limit: 2,
    });

    const job = await worker.claim();
    expect(job?.import?.source).toMatchObject({ benchmark: "gsm8k" });
    await worker.records(
      job!,
      0,
      [0, 1].map((i) => ({
        id: `gsm8k:${i}`,
        messages: [{ role: "user", content: `What is ${i} + 1?` }],
        expected_output: String(i + 1),
        metadata: { benchmark: "gsm8k" },
      })),
    );
    await worker.complete(job!, { status: "completed" });

    const ds = await h.t.json<Json>("/v1/datasets/gsm8k-2");
    expect(ds.body.metadata).toMatchObject({
      benchmark: { name: "gsm8k", revision: BENCHMARKS.gsm8k.revision },
      rubric: BENCHMARKS.gsm8k.rubric,
    });

    // The fake model echoes "answer: What is i + 1?": its last number is 1,
    // right for the first problem (1) and wrong for the second (2).
    const ev = await h.t.json<Json>("/v1/evals", {
      body: { models: ["qwen/qwen3.5-9b"], dataset: "gsm8k-2" },
    });
    expect(ev.body.rubric).toEqual(BENCHMARKS.gsm8k.rubric);
    await h.worker.drain();
    const done = await h.t.json<{
      summary: Array<{ overall: number }>;
      pass_threshold: number;
    }>(`/v1/evals/${String(ev.body.id)}`);
    expect(done.body.pass_threshold).toBe(1);
    expect(done.body.summary[0]?.overall).toBe(0.5);

    const unknown = await h.t.json<Json>("/v1/datasets/x/imports", {
      body: {
        source: { kind: "benchmark", benchmark: "not_a_real_benchmark" },
      },
    });
    expect(unknown.status).toBe(422);

    const mathImport = await h.t.json<Json>("/v1/datasets/math500-2/imports", {
      body: { source: { kind: "benchmark", benchmark: "math500", limit: 2 } },
    });
    expect(mathImport.status).toBe(202);
    expect(mathImport.body.source).toMatchObject({
      repo: "HuggingFaceH4/MATH-500",
      revision: BENCHMARKS.math500.revision,
      benchmark: "math500",
    });

    const ifevalImport = await h.t.json<Json>("/v1/datasets/ifeval-2/imports", {
      body: { source: { kind: "benchmark", benchmark: "ifeval", limit: 2 } },
    });
    expect(ifevalImport.status).toBe(202);
    expect(ifevalImport.body.source).toMatchObject({
      repo: "google/IFEval",
      revision: BENCHMARKS.ifeval.revision,
      benchmark: "ifeval",
    });
  });
});

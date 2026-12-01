/**
 * Deterministic verifiers for all 25 `google/IFEval` instruction IDs.
 *
 * `expected_output` carries a JSON object `{"instruction_id_list": [...], "kwargs": [...]}`
 * produced by `grad_trainer/benchmarks.py` (matching Google's `ifeval_input_data.jsonl`).
 * Returns `satisfied / total` in `[0, 1]` (`1.0` when every instruction passes).
 */

type Kwargs = Record<string, unknown>;

const escapeRegex = (s: string): string =>
  s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

const checkRelation = (
  actual: number,
  threshold: number,
  relation: unknown,
): boolean => {
  const rel =
    typeof relation === "string" ? relation.trim().toLowerCase() : "at least";
  if (rel === "less than") return actual < threshold;

  return actual >= threshold;
};

const num = (v: unknown, fallback = 0): number =>
  typeof v === "number" && Number.isFinite(v) ? v : fallback;

const str = (v: unknown, fallback = ""): string =>
  typeof v === "string" ? v : fallback;

const strList = (v: unknown): string[] =>
  Array.isArray(v) ? v.filter((x): x is string => typeof x === "string") : [];

const countWords = (text: string): number => {
  const matches = text.match(/[\p{L}\p{N}]+(?:['’][\p{L}\p{N}]+)*/gu);
  return matches ? matches.length : 0;
};

const ABBREVIATIONS =
  /\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e|U\.S|U\.K|Inc|Ltd|Co|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\./gi;

const SENTENCE_TERMINATOR = new Set([".", "!", "?", "…"]);
const TRAILING_CLOSERS = new Set(['"', "'", "”", "’", ")", "]"]);

const countSentences = (text: string): number => {
  const cleaned = text
    .trim()
    .replace(ABBREVIATIONS, (m) => m.slice(0, -1))
    .replace(/(\d)\.(\d)/g, "$1_$2");
  if (!cleaned) return 0;

  // Linear scan over sentence-ending punctuation followed by whitespace or end-of-string
  // (avoids quadratic regex backtracking on long punctuation runs).
  let count = 0;
  let segStart = 0;
  let i = 0;
  while (i < cleaned.length) {
    if (SENTENCE_TERMINATOR.has(cleaned[i] as string)) {
      const punctStart = i;
      while (
        i < cleaned.length &&
        SENTENCE_TERMINATOR.has(cleaned[i] as string)
      ) {
        i += 1;
      }
      while (i < cleaned.length && TRAILING_CLOSERS.has(cleaned[i] as string)) {
        i += 1;
      }
      if (i === cleaned.length || /\s/.test(cleaned[i] as string)) {
        const segment = cleaned.slice(segStart, punctStart).trim();
        if (/[\p{L}\p{N}]/u.test(segment)) count += 1;
        while (i < cleaned.length && /\s/.test(cleaned[i] as string)) i += 1;
        segStart = i;
        continue;
      }
    } else {
      i += 1;
    }
  }
  if (segStart < cleaned.length) {
    const tail = cleaned.slice(segStart).trim();
    if (/[\p{L}\p{N}]/u.test(tail)) count += 1;
  }

  return count;
};

// -- Lightweight language detector covering all 22 IFEval languages + major ones --

const SCRIPT_RULES: ReadonlyArray<{ lang: string; re: RegExp }> = [
  { lang: "kn", re: /[\u0C80-\u0CFF]/gu },
  { lang: "pa", re: /[\u0A00-\u0A7F]/gu },
  { lang: "gu", re: /[\u0A80-\u0AFF]/gu },
  { lang: "te", re: /[\u0C00-\u0C7F]/gu },
  { lang: "ta", re: /[\u0B80-\u0BFF]/gu },
  { lang: "th", re: /[\u0E00-\u0E7F]/gu },
  { lang: "bn", re: /[\u0980-\u09FF]/gu },
  { lang: "ko", re: /[\uAC00-\uD7AF\u1100-\u11FF]/gu },
  { lang: "he", re: /[\u0590-\u05FF]/gu },
  { lang: "el", re: /[\u0370-\u03FF]/gu },
];

const DEVANAGARI_RE = /[\u0900-\u097F]/gu;
const ARABIC_RE = /[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]/gu;
const CYRILLIC_RE = /[\u0400-\u04FF]/gu;
const KANA_RE = /[\u3040-\u30FF]/gu;
const HAN_RE = /[\u4E00-\u9FFF]/gu;
const LATIN_RE = /[A-Za-z\u00C0-\u024F\u1E00-\u1EFF]/gu;

const STOPWORDS: Readonly<Record<string, readonly string[]>> = {
  // Devanagari
  hi: [
    "है",
    "हैं",
    "के",
    "में",
    "की",
    "और",
    "को",
    "से",
    "पर",
    "एक",
    "था",
    "नहीं",
    "यह",
    "कि",
    "करने",
    "लिए",
    "साथ",
    "किया",
    "इस",
    "होता",
  ],
  mr: [
    "आहे",
    "आहेत",
    "नाही",
    "आणि",
    "च्या",
    "मध्ये",
    "पासून",
    "पण",
    "त्या",
    "ती",
    "तो",
    "हे",
    "केले",
    "करून",
    "असून",
    "किंवा",
    "येथे",
    "होते",
    "असे",
    "साठी",
  ],
  ne: [
    "छ",
    "छन्",
    "थियो",
    "र",
    "को",
    "मा",
    "गर्न",
    "गरेको",
    "हुन",
    "तथा",
    "भने",
    "यो",
    "लागि",
    "पनि",
    "नै",
    "बाट",
    "हो",
    "गर्छन्",
    "थिए",
    "भएको",
  ],
  // Arabic script
  ar: [
    "في",
    "من",
    "على",
    "إلى",
    "هذا",
    "هذه",
    "التي",
    "الذي",
    "عن",
    "مع",
    "أن",
    "إن",
    "كان",
    "لا",
    "ما",
    "هو",
    "هي",
    "كما",
    "بعد",
    "بين",
  ],
  fa: [
    "است",
    "در",
    "از",
    "این",
    "برای",
    "می",
    "را",
    "که",
    "به",
    "با",
    "یک",
    "ها",
    "های",
    "بود",
    "شود",
    "کرد",
    "آن",
    "تا",
    "هم",
    "خود",
  ],
  ur: [
    "ہے",
    "ہیں",
    "اور",
    "میں",
    "کا",
    "کی",
    "کے",
    "کو",
    "سے",
    "پر",
    "یہ",
    "ایک",
    "تھا",
    "نہیں",
    "کہ",
    "بھی",
    "اس",
    "ہوتا",
    "لئے",
    "کرنے",
  ],
  // Cyrillic
  ru: [
    "и",
    "в",
    "не",
    "на",
    "что",
    "это",
    "для",
    "как",
    "из",
    "по",
    "или",
    "быть",
    "он",
    "она",
    "они",
    "мы",
    "вы",
    "но",
    "так",
    "все",
  ],
  bg: [
    "че",
    "за",
    "на",
    "от",
    "да",
    "не",
    "са",
    "се",
    "ще",
    "като",
    "това",
    "един",
    "или",
    "който",
    "които",
    "също",
    "може",
    "при",
    "след",
    "така",
  ],
  uk: [
    "і",
    "в",
    "на",
    "що",
    "це",
    "для",
    "як",
    "з",
    "по",
    "або",
    "він",
    "вона",
    "вони",
    "але",
    "та",
    "до",
    "від",
    "про",
    "при",
    "які",
  ],
  // Latin
  en: [
    "the",
    "and",
    "is",
    "of",
    "to",
    "in",
    "that",
    "it",
    "for",
    "on",
    "with",
    "as",
    "are",
    "this",
    "was",
    "have",
    "from",
    "not",
    "you",
    "your",
    "hello",
    "yes",
    "please",
    "thanks",
    "thank",
    "good",
    "morning",
    "what",
    "how",
    "why",
    "where",
    "when",
    "who",
    "would",
    "should",
    "about",
    "there",
    "their",
    "they",
    "she",
    "but",
    "my",
  ],
  de: [
    "der",
    "die",
    "das",
    "und",
    "ist",
    "ein",
    "eine",
    "nicht",
    "mit",
    "für",
    "auf",
    "zu",
    "den",
    "von",
    "sich",
    "des",
    "dem",
    "im",
    "auch",
    "wie",
    "guten",
    "morgen",
    "abend",
    "danke",
    "bitte",
    "nein",
    "gut",
    "sehr",
    "ich",
    "wir",
    "haben",
    "sein",
    "werden",
    "kann",
    "sind",
    "oder",
    "aber",
    "wenn",
    "noch",
    "nur",
    "schon",
    "mehr",
    "über",
    "heute",
    "welt",
    "tschüss",
    "tschuss",
  ],
  fi: [
    "ja",
    "on",
    "ei",
    "että",
    "hän",
    "ole",
    "ovat",
    "mutta",
    "kuin",
    "myös",
    "se",
    "oli",
    "kun",
    "niin",
    "tai",
    "sen",
    "voi",
    "sekä",
    "jos",
    "he",
    "moi",
    "terve",
    "kiitos",
    "hyvä",
    "hyvää",
    "huomenta",
    "päivää",
    "minä",
    "sinä",
    "maailma",
    "ystävä",
  ],
  it: [
    "che",
    "il",
    "la",
    "di",
    "un",
    "una",
    "per",
    "con",
    "non",
    "sono",
    "della",
    "degli",
    "nel",
    "nella",
    "del",
    "dei",
    "gli",
    "anche",
    "come",
    "questo",
    "ciao",
    "buongiorno",
    "buonasera",
    "grazie",
    "prego",
    "bene",
    "molto",
    "amici",
    "tutto",
    "tutti",
    "siamo",
    "essere",
    "avere",
    "oggi",
    "questa",
    "questi",
    "queste",
    "dove",
    "perché",
    "perche",
  ],
  pt: [
    "que",
    "de",
    "do",
    "da",
    "em",
    "um",
    "uma",
    "para",
    "com",
    "não",
    "por",
    "mais",
    "como",
    "são",
    "dos",
    "das",
    "seu",
    "sua",
    "foi",
    "está",
    "olá",
    "ola",
    "obrigado",
    "obrigada",
    "bom",
    "boa",
    "sim",
    "tarde",
    "noite",
    "muito",
    "tudo",
    "você",
    "voce",
    "nós",
    "eles",
    "agora",
    "também",
    "tambem",
    "fazer",
    "isso",
    "onde",
  ],
  sw: [
    "na",
    "ya",
    "wa",
    "kwa",
    "ni",
    "katika",
    "la",
    "za",
    "ili",
    "au",
    "kama",
    "kuwa",
    "hii",
    "hayo",
    "watu",
    "sana",
    "pia",
    "lakini",
    "kutoka",
    "baada",
    "habari",
    "jambo",
    "asante",
    "karibu",
    "nzuri",
    "sawa",
    "mimi",
    "wewe",
    "yeye",
    "sisi",
    "wao",
    "rafiki",
  ],
  es: [
    "el",
    "la",
    "de",
    "que",
    "y",
    "en",
    "los",
    "las",
    "por",
    "para",
    "con",
    "del",
    "una",
    "un",
    "es",
    "son",
    "como",
    "más",
    "pero",
    "este",
    "hola",
    "buenos",
    "buenas",
    "días",
    "dias",
    "tardes",
    "noches",
    "gracias",
    "amigo",
    "amigos",
    "amiga",
    "muy",
    "todos",
    "estoy",
    "eres",
    "soy",
    "nosotros",
    "ustedes",
    "ellos",
    "ella",
    "aquí",
    "aqui",
    "ahora",
    "también",
    "tambien",
    "puede",
    "hacer",
    "tengo",
    "tiene",
    "donde",
    "cuando",
    "cómo",
    "qué",
    "adios",
    "adiós",
    "mundo",
  ],
  fr: [
    "le",
    "la",
    "les",
    "de",
    "des",
    "du",
    "et",
    "est",
    "dans",
    "pour",
    "pas",
    "que",
    "une",
    "un",
    "avec",
    "sur",
    "qui",
    "sont",
    "mais",
    "plus",
    "bonjour",
    "bonsoir",
    "salut",
    "merci",
    "beaucoup",
    "oui",
    "bien",
    "très",
    "tres",
    "vous",
    "nous",
    "je",
    "cette",
    "aussi",
    "tout",
    "toujours",
    "être",
    "etre",
    "avoir",
    "faire",
    "ici",
    "monde",
    "ami",
    "amis",
  ],
  vi: [
    "và",
    "của",
    "là",
    "trong",
    "có",
    "được",
    "cho",
    "các",
    "một",
    "không",
    "những",
    "người",
    "này",
    "với",
    "từ",
    "để",
    "về",
    "như",
    "khi",
    "đã",
  ],
  nl: [
    "de",
    "het",
    "een",
    "van",
    "en",
    "in",
    "is",
    "op",
    "te",
    "dat",
    "die",
    "voor",
    "met",
    "zijn",
    "niet",
    "aan",
    "ook",
    "als",
    "maar",
    "om",
    "goedemorgen",
    "goedendag",
    "bedankt",
    "alsjeblieft",
    "goed",
    "heel",
    "jij",
    "wij",
    "jullie",
    "zij",
    "hebben",
    "bent",
    "wereld",
    "vriend",
    "vrienden",
    "vandaag",
    "waar",
    "wanneer",
    "hoe",
  ],
  pl: [
    "i",
    "w",
    "na",
    "z",
    "do",
    "nie",
    "się",
    "że",
    "jest",
    "to",
    "o",
    "od",
    "po",
    "za",
    "jak",
    "ale",
    "przez",
    "dla",
    "tym",
    "są",
    "cześć",
    "czesc",
    "dzień",
    "dzien",
    "dobry",
    "dziękuję",
    "dziekuje",
    "proszę",
    "prosze",
    "dobrze",
    "bardzo",
    "jestem",
    "świat",
    "przyjaciel",
  ],
  tr: [
    "ve",
    "bir",
    "bu",
    "için",
    "ile",
    "da",
    "de",
    "olan",
    "olarak",
    "daha",
    "çok",
    "en",
    "gibi",
    "ama",
    "ne",
    "var",
    "her",
    "kadar",
    "sonra",
    "ancak",
    "merhaba",
    "selam",
    "teşekkür",
    "tesekkur",
    "evet",
    "hayır",
    "hayir",
    "güzel",
    "guzel",
    "iyi",
    "günler",
    "gunler",
    "dünya",
    "dunya",
    "arkadaş",
    "arkadas",
  ],
  sv: [
    "och",
    "att",
    "det",
    "som",
    "en",
    "på",
    "är",
    "av",
    "för",
    "med",
    "till",
    "den",
    "har",
    "de",
    "inte",
    "om",
    "ett",
    "men",
    "från",
    "kan",
    "hej",
    "hallå",
    "tack",
    "morgon",
    "bra",
    "mycket",
    "jag",
    "världen",
    "vän",
    "här",
    "idag",
  ],
  id: [
    "yang",
    "dan",
    "di",
    "dari",
    "untuk",
    "dengan",
    "ini",
    "itu",
    "pada",
    "adalah",
    "tidak",
    "dalam",
    "ke",
    "juga",
    "atau",
    "akan",
    "oleh",
    "sebagai",
    "bisa",
    "ada",
    "halo",
    "selamat",
    "pagi",
    "siang",
    "malam",
    "terima",
    "kasih",
    "baik",
    "saya",
    "kamu",
    "kita",
    "kami",
    "mereka",
    "teman",
    "dunia",
  ],
};

const scoreStopwords = (
  words: readonly string[],
  candidates: readonly string[],
): string => {
  let bestLang = candidates[0] ?? "en";
  let bestScore = -1;
  for (const lang of candidates) {
    const list = STOPWORDS[lang];
    if (!list) continue;
    const set = new Set(list);
    let score = 0;
    for (const w of words) {
      if (set.has(w)) score += 1;
    }
    if (score > bestScore) {
      bestScore = score;
      bestLang = lang;
    }
  }

  return bestLang;
};

const countMatches = (text: string, re: RegExp): number =>
  text.match(re)?.length ?? 0;

/** Lightweight deterministic language detector covering all IFEval languages. */
export const detectLanguage = (text: string): string => {
  const trimmed = text.trim();
  if (!trimmed) return "unknown";

  // Check unique single-language scripts first
  let maxUnique = 0;
  let uniqueLang: string | null = null;
  for (const rule of SCRIPT_RULES) {
    const c = countMatches(trimmed, rule.re);
    if (c > maxUnique) {
      maxUnique = c;
      uniqueLang = rule.lang;
    }
  }

  const deva = countMatches(trimmed, DEVANAGARI_RE);
  const arab = countMatches(trimmed, ARABIC_RE);
  const cyrl = countMatches(trimmed, CYRILLIC_RE);
  const kana = countMatches(trimmed, KANA_RE);
  const han = countMatches(trimmed, HAN_RE);
  const latin = countMatches(trimmed, LATIN_RE);

  const buckets: Array<[string, number]> = [
    ["unique", maxUnique],
    ["deva", deva],
    ["arab", arab],
    ["cyrl", cyrl],
    ["cjk", kana + han],
    ["latin", latin],
  ];
  buckets.sort((a, b) => b[1] - a[1]);
  const top = buckets[0];
  if (!top || top[1] === 0) return "unknown";

  const words = trimmed.toLowerCase().match(/[\p{L}\p{M}]+/gu) ?? [];

  if (top[0] === "unique" && uniqueLang) return uniqueLang;

  if (top[0] === "cjk") {
    return kana > 0 ? "ja" : "zh";
  }

  if (top[0] === "deva") {
    if (trimmed.includes("ळ")) return "mr";
    return scoreStopwords(words, ["hi", "mr", "ne"]);
  }

  if (top[0] === "arab") {
    // Urdu-distinctive characters: ٹ ڈ ڑ ں ے ہ ھ
    if (/[ٹڈڑںےہھ]/.test(trimmed)) return "ur";
    // Persian-distinctive characters: پ چ ژ گ (plus Farsi yeh ی / kaf ک with Persian stopwords)
    const faChars = countMatches(trimmed, /[پچژگ]/gu);
    if (faChars >= 2) return "fa";
    return scoreStopwords(words, ["ar", "fa", "ur"]);
  }

  if (top[0] === "cyrl") {
    if (/[іїєґ]/i.test(trimmed)) return "uk";
    const bgHard = countMatches(trimmed, /ъ/gi);
    const ruUnique = countMatches(trimmed, /[ыэё]/gi);
    if (bgHard > ruUnique && bgHard >= 2) return "bg";
    if (ruUnique >= 2) return "ru";
    return scoreStopwords(words, ["ru", "bg", "uk"]);
  }

  // Latin script: check Vietnamese-unique diacritics (excluding bare â/ê/ô shared with French/Portuguese)
  if (/[ăđơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỷỹ]/i.test(trimmed)) {
    return "vi";
  }

  // Score Latin languages by stopword frequency + distinctive diacritic bonus
  const latinCandidates = [
    "en",
    "de",
    "fi",
    "it",
    "pt",
    "sw",
    "es",
    "fr",
    "nl",
    "pl",
    "tr",
    "sv",
    "id",
  ] as const;

  let bestLang = "unknown";
  let bestScore = 0;
  for (const lang of latinCandidates) {
    const list = STOPWORDS[lang] ?? [];
    const set = new Set(list);
    let score = 0;
    for (const w of words) {
      if (set.has(w)) score += 1;
    }
    if (lang === "de" && /[äöüß]/i.test(trimmed)) score += 1.5;
    if (lang === "fi" && /[äö]/i.test(trimmed) && !trimmed.includes("ß"))
      score += 1;
    if (lang === "pt" && /[ãõç]/i.test(trimmed)) score += 2;
    if (lang === "es" && /[ñ¿¡]/i.test(trimmed)) score += 2;
    if (lang === "fr" && /[œç]/i.test(trimmed)) score += 1.5;
    if (lang === "pl" && /[ąćęłńśźż]/i.test(trimmed)) score += 2.5;
    if (lang === "tr" && /[ğışçöü]/i.test(trimmed)) score += 2.5;
    if (lang === "sv" && /å/i.test(trimmed)) score += 2;

    if (score > bestScore) {
      bestScore = score;
      bestLang = lang;
    }
  }

  return bestLang;
};

// -- All 25 Google IFEval instruction verifiers -------------------------------

const CONSTRAINED_OPTIONS = [
  "My answer is yes.",
  "My answer is no.",
  "My answer is maybe.",
] as const;

const checkNoComma = (output: string): boolean => !output.includes(",");

const checkNumberHighlightedSections = (
  output: string,
  kw: Kwargs,
): boolean => {
  const minHighlights = num(kw.num_highlights, 1);
  let count = 0;
  for (const m of output.matchAll(/\*\*([^*\n]+)\*\*|\*([^*\n]+)\*/g)) {
    const inner = (m[1] ?? m[2] ?? "").trim();
    if (inner.length > 0) count += 1;
  }

  return count >= minHighlights;
};

const checkNumberBulletLists = (output: string, kw: Kwargs): boolean => {
  const expected = num(kw.num_bullets, 1);
  const starBullets = output.match(/^[ \t]*\*[ \t]+\S.*$/gm)?.length ?? 0;
  const dashBullets = output.match(/^[ \t]*-[ \t]+\S.*$/gm)?.length ?? 0;

  return starBullets + dashBullets === expected;
};

const checkJsonFormat = (output: string): boolean => {
  let candidate = output.trim();
  candidate = candidate
    .replace(/^```(?:json|JSON)?\s*\r?\n?/, "")
    .replace(/\r?\n?```\s*$/, "")
    .trim();
  if (!candidate) return false;
  try {
    JSON.parse(candidate);
    return true;
  } catch {
    return false;
  }
};

const checkTitle = (output: string): boolean => {
  for (const m of output.matchAll(/<<([^\n<>]+)>>/g)) {
    if ((m[1] ?? "").trim().length > 0) return true;
  }

  return false;
};

const checkMultipleSections = (output: string, kw: Kwargs): boolean => {
  const splitter = str(
    kw.section_spliter ?? kw.section_splitter,
    "SECTION",
  ).trim();
  const minSections = num(kw.num_sections, 1);
  if (!splitter) return false;
  const re = new RegExp(`\\s?${escapeRegex(splitter)}\\s?\\d+\\s?`, "g");
  const matches = output.match(re) ?? [];

  return matches.length >= minSections;
};

const checkConstrainedResponse = (output: string): boolean => {
  const trimmed = output.trim();

  return CONSTRAINED_OPTIONS.some((opt) => trimmed.includes(opt));
};

const checkNumberPlaceholders = (output: string, kw: Kwargs): boolean => {
  const minPlaceholders = num(kw.num_placeholders, 1);
  const matches = output.match(/\[[^[\]]+\]/g) ?? [];

  return matches.length >= minPlaceholders;
};

const checkPostscript = (output: string, kw: Kwargs): boolean => {
  const marker = str(kw.postscript_marker, "P.S.").trim();
  if (!marker) return false;
  const lower = output.toLowerCase();
  if (marker.toUpperCase() === "P.P.S" || marker.toUpperCase() === "P.P.S.") {
    return /p\.\s?p\.\s?s\.?/i.test(lower);
  }
  if (marker.toUpperCase() === "P.S." || marker.toUpperCase() === "P.S") {
    return /p\.\s?s\./i.test(lower);
  }

  return lower.includes(marker.toLowerCase());
};

const checkKeywordsExistence = (output: string, kw: Kwargs): boolean => {
  const keywords = strList(kw.keywords);
  if (keywords.length === 0) return true;
  const lower = output.toLowerCase();

  return keywords.every((k) => {
    const trimmed = k.trim().toLowerCase();
    if (!trimmed) return true;
    return lower.includes(trimmed);
  });
};

const checkKeywordFrequency = (output: string, kw: Kwargs): boolean => {
  const keyword = str(kw.keyword).trim();
  const frequency = num(kw.frequency, 1);
  if (!keyword) return false;
  const matches = output.match(new RegExp(escapeRegex(keyword), "gi")) ?? [];

  return checkRelation(matches.length, frequency, kw.relation);
};

const checkForbiddenWords = (output: string, kw: Kwargs): boolean => {
  const forbidden = strList(kw.forbidden_words);

  return forbidden.every((word) => {
    const trimmed = word.trim();
    if (!trimmed) return true;
    return !new RegExp(
      `(?<![\\p{L}\\p{N}_])${escapeRegex(trimmed)}(?![\\p{L}\\p{N}_])`,
      "iu",
    ).test(output);
  });
};

const checkLetterFrequency = (output: string, kw: Kwargs): boolean => {
  const letter = str(kw.letter).toLowerCase();
  const frequency = num(kw.let_frequency, 1);
  if (!letter) return false;
  const lower = output.toLowerCase();
  let count = 0;
  for (let i = 0; i < lower.length; i += 1) {
    if (lower[i] === letter) count += 1;
  }

  return checkRelation(count, frequency, kw.let_relation);
};

const checkNumberWords = (output: string, kw: Kwargs): boolean =>
  checkRelation(countWords(output), num(kw.num_words, 0), kw.relation);

const checkNumberSentences = (output: string, kw: Kwargs): boolean =>
  checkRelation(countSentences(output), num(kw.num_sentences, 0), kw.relation);

const checkNumberParagraphs = (output: string, kw: Kwargs): boolean => {
  const expected = num(kw.num_paragraphs, 1);
  const raw = output.split(/\s?\*\*\*\s?/);
  let validCount = raw.length;
  for (let i = 0; i < raw.length; i += 1) {
    if ((raw[i] ?? "").trim().length === 0) {
      if (i === 0 || i === raw.length - 1) validCount -= 1;
      else return false;
    }
  }

  return validCount === expected;
};

const checkNthParagraphFirstWord = (output: string, kw: Kwargs): boolean => {
  const expectedParagraphs = num(kw.num_paragraphs, 1);
  const nth = num(kw.nth_paragraph, 1);
  const firstWord = str(kw.first_word).trim().toLowerCase();
  if (!firstWord || nth < 1) return false;

  const paragraphs = output
    .trim()
    .split(/\r?\n\s*\r?\n/)
    .map((p) => p.trim())
    .filter(Boolean);
  if (paragraphs.length !== expectedParagraphs || nth > paragraphs.length) {
    return false;
  }
  const target = paragraphs[nth - 1] ?? "";
  const firstToken = target
    .split(/\s+/)[0]
    ?.replace(/^["'“”‘’(\[]+|["'“”‘’.,!?;:)\]]+$/g, "")
    .toLowerCase();

  return firstToken === firstWord;
};

const checkEnglishCapital = (output: string): boolean => {
  const letters = output.match(/[A-Za-z]/g);
  if (!letters || letters.length === 0) return false;

  return output === output.toUpperCase();
};

const checkEnglishLowercase = (output: string): boolean => {
  const letters = output.match(/[A-Za-z]/g);
  if (!letters || letters.length === 0) return false;

  return output === output.toLowerCase();
};

const checkCapitalWordFrequency = (output: string, kw: Kwargs): boolean => {
  const words = output.match(/[\p{L}]+(?:['’][\p{L}]+)*/gu) ?? [];
  let capCount = 0;
  for (const w of words) {
    if (w === w.toUpperCase() && w !== w.toLowerCase()) capCount += 1;
  }

  return checkRelation(
    capCount,
    num(kw.capital_frequency, 1),
    kw.capital_relation,
  );
};

const checkEndChecker = (output: string, kw: Kwargs): boolean => {
  const phrase = str(kw.end_phrase)
    .trim()
    .replace(/^"+|"+$/g, "")
    .trim()
    .toLowerCase();
  if (!phrase) return false;
  const cleaned = output
    .trim()
    .replace(/^"+|"+$/g, "")
    .trim()
    .toLowerCase();

  return cleaned.endsWith(phrase);
};

const checkQuotation = (output: string): boolean => {
  const trimmed = output.trim();

  return trimmed.length > 1 && trimmed.startsWith('"') && trimmed.endsWith('"');
};

const checkRepeatPrompt = (output: string, kw: Kwargs): boolean => {
  const prompt = str(kw.prompt_to_repeat).trim().toLowerCase();
  if (!prompt) return false;

  return output.trim().toLowerCase().startsWith(prompt);
};

const checkTwoResponses = (output: string): boolean => {
  const raw = output.split("******");
  const valid: string[] = [];
  for (let i = 0; i < raw.length; i += 1) {
    const trimmed = (raw[i] ?? "").trim();
    if (!trimmed) {
      if (i !== 0 && i !== raw.length - 1) return false;
    } else {
      valid.push(trimmed);
    }
  }

  return valid.length === 2 && valid[0] !== valid[1];
};

const checkResponseLanguage = (output: string, kw: Kwargs): boolean => {
  const expected = str(kw.language).trim().toLowerCase();
  if (!expected) return false;

  return detectLanguage(output) === expected;
};

const INSTRUCTION_VERIFIERS: Readonly<
  Record<string, (output: string, kw: Kwargs) => boolean>
> = {
  "punctuation:no_comma": checkNoComma,
  "detectable_format:number_highlighted_sections":
    checkNumberHighlightedSections,
  "detectable_format:number_bullet_lists": checkNumberBulletLists,
  "detectable_format:json_format": checkJsonFormat,
  "detectable_format:title": checkTitle,
  "detectable_format:multiple_sections": checkMultipleSections,
  "detectable_format:constrained_response": checkConstrainedResponse,
  "detectable_content:number_placeholders": checkNumberPlaceholders,
  "detectable_content:postscript": checkPostscript,
  "keywords:existence": checkKeywordsExistence,
  "keywords:frequency": checkKeywordFrequency,
  "keywords:forbidden_words": checkForbiddenWords,
  "keywords:letter_frequency": checkLetterFrequency,
  "length_constraints:number_words": checkNumberWords,
  "length_constraints:number_sentences": checkNumberSentences,
  "length_constraints:number_paragraphs": checkNumberParagraphs,
  "length_constraints:nth_paragraph_first_word": checkNthParagraphFirstWord,
  "change_case:english_capital": checkEnglishCapital,
  "change_case:english_lowercase": checkEnglishLowercase,
  "change_case:capital_word_frequency": checkCapitalWordFrequency,
  "startend:end_checker": checkEndChecker,
  "startend:quotation": checkQuotation,
  "combination:repeat_prompt": checkRepeatPrompt,
  "combination:two_responses": checkTwoResponses,
  "language:response_language": checkResponseLanguage,
};

export const IFEVAL_INSTRUCTION_IDS = Object.keys(
  INSTRUCTION_VERIFIERS,
) as readonly string[];

/** Evaluates one IFEval instruction ID against `output`. */
export const verifyIFEvalInstruction = (
  instructionId: string,
  output: string,
  kwargs: Kwargs = {},
): boolean => {
  if (!output.trim()) return false;
  const fn = INSTRUCTION_VERIFIERS[instructionId];
  if (!fn) return false;

  return fn(output, kwargs);
};

interface IFEvalSpec {
  instruction_id_list: string[];
  kwargs: Kwargs[];
}

const parseIFEvalSpec = (reference: string | null): IFEvalSpec | null => {
  if (reference === null) return null;
  try {
    const parsed = JSON.parse(reference) as unknown;
    if (!parsed || typeof parsed !== "object") return null;
    const rec = parsed as {
      instruction_id_list?: unknown;
      kwargs?: unknown;
    };
    if (
      !Array.isArray(rec.instruction_id_list) ||
      rec.instruction_id_list.length === 0
    ) {
      return null;
    }
    const ids = rec.instruction_id_list.map((x) => String(x));
    const rawKwargs = Array.isArray(rec.kwargs) ? rec.kwargs : [];
    const kwargs = ids.map((_, i) => {
      const k = rawKwargs[i];
      return k && typeof k === "object" && !Array.isArray(k)
        ? (k as Kwargs)
        : {};
    });

    return { instruction_id_list: ids, kwargs };
  } catch {
    return null;
  }
};

/**
 * Scores an output against an IFEval JSON spec in `reference`.
 * Returns exact fraction `satisfied / total` in `[0, 1]` (`0` when spec is missing/invalid).
 */
export const ifevalScore = (
  output: string,
  reference: string | null,
): number => {
  const spec = parseIFEvalSpec(reference);
  if (!spec || spec.instruction_id_list.length === 0) return 0;

  let satisfied = 0;
  for (let i = 0; i < spec.instruction_id_list.length; i += 1) {
    const id = spec.instruction_id_list[i] as string;
    const kw = spec.kwargs[i] ?? {};
    if (verifyIFEvalInstruction(id, output, kw)) satisfied += 1;
  }

  return Number((satisfied / spec.instruction_id_list.length).toFixed(4));
};

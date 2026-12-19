"""Chinese front end for qora-voca-zh: text -> POLYGLOT phoneme tokens + tone feature.

Design (mirrors src/tiny_voca/text.py of upstream tiny-voca):
* Inventory = the 35 real phones of lyonlu13/wav2vec2-large-zh-singing-phoneme-ctc
  (POLYGLOT set, AISHELL-3 trained) + specials + CJK punctuation. One token =
  one recogniser label, so forced alignment works unchanged.
* The parallel "stress" feature carries the syllable TONE (0 neutral, 1..4).
  It goes on the vowel tokens of the syllable; model.stress Embedding is
  resized 3 -> 6 in the zh fork.
* pypinyin (phrase dictionary + tone-sandhi) is the pronunciation source.
  Polyphone errors beyond the dictionary are a known v1 limitation (g2pW later).
* Same token conventions as upstream: <bos> ... <eos>, <sp> between words,
  punctuation tokens may carry pauses and last zero frames.
"""
from dataclasses import dataclass, replace
import hashlib
import json
import re
import unicodedata

from .zh_tn import normalize as text_normalize

FRONTEND_VERSION = 2
FRONTEND_NAME = "zh-pypinyin-polyglot"

PAD, BOS, EOS, SP, UNK = "<pad>", "<bos>", "<eos>", "<sp>", "<unk>"
SPECIALS = (PAD, BOS, EOS, SP, UNK)
PUNCTUATION = ("，", "。", "？", "！", "；", "：", "、", "…", "—", "“", "”", "（", "）")
# POLYGLOT real phones (vocab.json of the zh CTC recogniser, minus specials).
PHONES = ("p", "t", "k", "b", "d", "g", "ch", "jh", "ts", "dz",
          "f", "s", "sh", "zh", "h", "x", "m", "n", "ng", "l", "r",
          "w", "y", "a", "o", "e", "i", "u", "ü", "ae", "ir")
# 'x' is not in the 39-token vocab; see INITIAL_MAP: x -> hy (the palatal slot).
PHONES = tuple(p for p in PHONES if p != "x") + ("hy",)
# w/y are English-only glides in POLYGLOT; Mandarin zero-initial syllables
# start with i/u/ü directly, so drop them from the usable inventory.
# ae/hy carry no Mandarin training signal in this checkpoint (README note +
# greedy-decode verification), and the v2 maps never emit them: drop too.
PHONES = tuple(p for p in PHONES if p not in ("w", "y", "ae", "hy"))
SYMBOLS = SPECIALS + PUNCTUATION + PHONES
SYMBOL_TO_ID = {s: i for i, s in enumerate(SYMBOLS)}
PHONE_SET = frozenset(PHONES)
PHONE_IDS = frozenset(SYMBOL_TO_ID[p] for p in PHONES) | {SYMBOL_TO_ID[UNK]}
VOWEL_SET = frozenset(("a", "o", "e", "i", "u", "ü", "ir"))
# Unvoiced phones for the alignment QC voiced-share checks.
VOICELESS = frozenset(("p", "t", "k", "f", "s", "sh", "zh", "h", "ch", "ts"))
TONE_LEVELS = 6  # stress embedding size: 0 neutral + tones 1..4 (+1 spare)

# Empirically verified against the checkpoint's greedy decodes on AISHELL-style
# Mandarin (the README's POLYGLOT table is aspirational; several labels carry no
# Mandarin training signal). Observed mapping:
#   z(资)->dz  c(次)->ts  x(写)->sh  ai->a+i  eng->a+ng  ian->i+a+n
# ae / hy / ü-as-jqx are NOT emitted by this checkpoint for Mandarin.
INITIAL_MAP = {
    "b": ("b",), "p": ("p",), "m": ("m",), "f": ("f",),
    "d": ("d",), "t": ("t",), "n": ("n",), "l": ("l",),
    "g": ("g",), "k": ("k",), "h": ("h",),
    "j": ("jh",), "q": ("ch",), "x": ("sh",),
    "zh": ("zh",), "ch": ("ch",), "sh": ("sh",), "r": ("r",),
    "z": ("dz",), "c": ("ts",), "s": ("s",),
    "y": ("y",), "w": ("w",),
}
# pypinyin final (after y/w/jq/x normalisation) -> POLYGLOT vowel sequence.
# v2: ai->a+i, eng->a+ng, ian->i+a+n (verified against checkpoint decodes).
FINAL_MAP = {
    "a": ("a",), "o": ("o",), "e": ("e",), "i": ("i",), "u": ("u",), "v": ("ü",),
    "ai": ("a", "i"), "ei": ("e", "i"), "ao": ("a", "o"), "ou": ("o", "u"),
    "an": ("a", "n"), "en": ("e", "n"), "ang": ("a", "ng"), "eng": ("a", "ng"),
    "ong": ("o", "ng"), "er": ("ir",),
    "ia": ("i", "a"), "ie": ("i", "e"), "iao": ("i", "a", "o"), "iu": ("i", "u"),
    "ian": ("i", "a", "n"), "in": ("i", "n"), "iang": ("i", "a", "ng"),
    "ing": ("i", "ng"), "iong": ("i", "o", "ng"),
    "ua": ("u", "a"), "uo": ("u", "o"), "uai": ("u", "a", "i"), "ui": ("u", "e", "i"),
    "uan": ("u", "a", "n"), "un": ("u", "e", "n"), "uang": ("u", "a", "ng"),
    "ueng": ("u", "a", "ng"),
    "ve": ("ü", "e"), "van": ("ü", "a", "n"), "vn": ("ü", "n"),
    # pypinyin quirk: 'yo' (哟/唷) splits as y + o
    "io": ("i", "o"),
    # standalone syllables written with y/w by pypinyin TONE3 style
    "i": ("i",), "u": ("u",), "v": ("ü",),
}
# Whole-syllable overrides for y/w spellings pypinyin emits (style=TONE3 keeps
# the initial separate, but zero-initial syllables come as 'yi', 'wu', 'yu'...).
ZERO_INITIAL = {
    "yi": ("i",), "ya": ("i", "a"), "ye": ("i", "e"), "yao": ("i", "a", "o"),
    "you": ("i", "o", "u"), "yan": ("i", "a", "n"), "yin": ("i", "n"),
    "yang": ("i", "a", "ng"), "ying": ("i", "ng"), "yong": ("i", "o", "ng"),
    "yo": ("i", "o"),
    "wu": ("u",), "wa": ("u", "a"), "wo": ("u", "o"), "wai": ("u", "a", "i"),
    "wei": ("u", "e", "i"), "wan": ("u", "a", "n"), "wen": ("u", "e", "n"),
    "wang": ("u", "a", "ng"), "weng": ("u", "a", "ng"),
    "yu": ("ü",), "yue": ("ü", "e"), "yuan": ("ü", "a", "n"), "yun": ("ü", "n"),
    "a": ("a",), "o": ("o",), "e": ("e"), "ai": ("a", "i"), "ei": ("e", "i"),
    "ao": ("a", "o"), "ou": ("o", "u"), "an": ("a", "n"), "en": ("e", "n"),
    "ang": ("a", "ng"), "eng": ("a", "ng"), "er": ("ir",),
    # standalone nasal syllables (嗯/唔/呣...)
    "n": ("n",), "ng": ("ng",), "m": ("m",), "hng": ("h", "ng"), "hm": ("h", "m"),
    "ê": ("e",),
    }

_PUNCT_TRANSLATE = str.maketrans({
    ",": "，", ".": "。", "?": "？", "!": "！", ";": "；", ":": "：",
    "(": "（", ")": "）", '"': "“", "'": "”", "…": "…", "—": "—",
    "“": "“", "”": "”", "‘": "“", "’": "”",
    "‹": "“", "›": "”", "〝": "“", "〞": "”",
    "《": "“", "〈": "“", "«": "“", "「": "“", "『": "“",
    "》": "”", "〉": "”", "»": "”", "」": "”", "』": "”",
    "【": "（", "〔": "（", "［": "（", "[": "（", "{": "（", "〖": "（",
    "】": "）", "〕": "）", "］": "）", "]": "）", "}": "）", "〗": "）",
    "·": " ", "・": " ", "‧": " ", "•": " ",
    "‥": "…", "⋯": "…",
})
_PUNCT_CHARS = frozenset(PUNCTUATION)
_CJK = re.compile(r"[\u3007\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U0002fa1f]")

# Curated emoji -> Chinese word; substituted before removing decorative chars.
_EMOJI_WORDS = {
    "😃": "笑脸", "😄": "笑脸", "😁": "笑脸",
    "😂": "笑哭", "😊": "微笑", "😍": "喜欢", "😭": "大哭",
    "😡": "生气", "🙏": "拜托", "💪": "加油", "👍": "赞",
    "👎": "踩", "👌": "好的", "❤": "爱心", "🎉": "庆祝",
    "🔥": "火", "⭐": "星", "✅": "对勾", "❌": "叉",
    "⚠": "注意", "📈": "上涨", "📉": "下跌", "💰": "钱",
    "🏠": "家", "🚗": "车", "🐱": "猫", "🐶": "狗",
    "☀": "晴", "🌧": "雨", "❄": "雪", "🎵": "音乐",
    "📱": "手机", "💻": "电脑", "☕": "咖啡",
}
# Invisible formatting characters: silently removed, never reported.
_INVISIBLE_RANGES = ((0x200B, 0x200F), (0xFE00, 0xFE0F), (0xFEFF, 0xFEFF),
                     (0x2028, 0x2029), (0x20E3, 0x20E3))
# Visible decorative ranges: removed and reported in ``skipped``.
_DECORATIVE_RANGES = ((0x1F000, 0x1FAFF), (0x2600, 0x27BF), (0x2B00, 0x2BFF))


class NothingToPronounce(ValueError):
    pass


class UncoveredText(ValueError):
    """Text contains content the front end cannot pronounce (never silently dropped)."""
    def __init__(self, spans):
        self.spans = tuple(dict.fromkeys(str(s) for s in spans))
        super().__init__("text contains content with no spoken form: " + ", ".join(repr(s) for s in self.spans))


@dataclass(frozen=True)
class Phonemized:
    symbols: tuple
    ids: tuple
    stress: tuple   # tone per token (0 for non-vowels/specials)
    unknown: tuple
    skipped: tuple = ()

    def __len__(self):
        return len(self.ids)


def frontend():
    return FRONTEND_NAME


def frontend_identity():
    return {"frontend_version": FRONTEND_VERSION, "phonemizer": "pypinyin",
            "symbols": list(SYMBOLS), "initial_map": {k: list(v) for k, v in sorted(INITIAL_MAP.items())},
            "final_map": {k: list(v) for k, v in sorted(FINAL_MAP.items())},
            "zero_initial": {k: list(v) for k, v in sorted(ZERO_INITIAL.items())}}


def frontend_runtime():
    import pypinyin
    return {"pypinyin_version": pypinyin.__version__}


def frontend_fingerprint():
    return hashlib.sha256(json.dumps(frontend_identity(), sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _pair_ascii_quotes(text):
    """Fold ASCII quotes into alternating typographic quotes."""
    out = []
    double_open = True
    single_open = True
    for i, char in enumerate(text):
        if char == '"':
            out.append("“" if double_open else "”")
            double_open = not double_open
        elif char == "'":
            prev_char = text[i - 1] if i > 0 else ""
            next_char = text[i + 1] if i + 1 < len(text) else ""
            if (prev_char.isascii() and prev_char.isalnum()
                    and next_char.isascii() and next_char.isalnum()):
                out.append("”")
            else:
                out.append("“" if single_open else "”")
                single_open = not single_open
        else:
            out.append(char)
    return "".join(out)


def _in_ranges(code, ranges):
    return any(start <= code <= end for start, end in ranges)


def _is_control(char):
    code = ord(char)
    return (code < 0x20 and char not in "\t\n\r") or 0x7F <= code <= 0x9F


def _strip_decorative(text):
    """Substitute curated emoji, drop decorative characters, and report visible ones."""
    out, skipped, seen = [], [], set()
    i = 0
    while i < len(text):
        char = text[i]
        if char in _EMOJI_WORDS:
            out.append(_EMOJI_WORDS[char])
            i += 2 if i + 1 < len(text) and text[i + 1] == "\uFE0F" else 1
            continue
        code = ord(char)
        if _in_ranges(code, _INVISIBLE_RANGES):
            i += 1
            continue
        if _is_control(char) or _in_ranges(code, _DECORATIVE_RANGES):
            if char not in seen:
                seen.add(char)
                skipped.append(char)
            i += 1
            continue
        out.append(char)
        i += 1
    return "".join(out), tuple(skipped)


def normalize_text(text):
    text = unicodedata.normalize("NFKC", text)
    text = _pair_ascii_quotes(text).translate(_PUNCT_TRANSLATE)
    text = text.replace("〇", "零")
    text = re.sub(r"\.{3,}|。{3,}", "…", text)
    return re.sub(r"\s+", " ", text).strip()


def _uncovered_runs(text):
    """Consecutive runs of characters the front end has no spoken form for."""
    runs, current = [], []
    for char in text:
        if char in _PUNCT_CHARS or char.isspace() or _CJK.match(char):
            if current:
                runs.append("".join(current))
                current = []
        else:
            current.append(char)
    if current:
        runs.append("".join(current))
    return runs


def chunks(text):
    """Yield (is_punctuation, piece); CJK runs and latin/digit runs are pieces."""
    start, mode = 0, None
    for i, ch in enumerate(text):
        if ch in _PUNCT_CHARS:
            if text[start:i].strip():
                yield False, text[start:i].strip()
            yield True, ch
            start, mode = i + 1, None
            continue
        kind = "cjk" if _CJK.match(ch) else ("space" if ch.isspace() else "other")
        if mode is not None and kind != mode and kind != "space" and mode != "space":
            if text[start:i].strip():
                yield False, text[start:i].strip()
            start = i
        if kind != "space":
            mode = kind
    if text[start:].strip():
        yield False, text[start:].strip()


def _split_syllable(pinyin):
    """'zhong1' -> ('zh', 'ong', 1). pypinyin TONE3 output."""
    m = re.fullmatch(r"([a-züê]+?)([0-5])", pinyin)
    if not m:
        return None
    body, tone = m.group(1), int(m.group(2))
    tone = 0 if tone == 5 else tone
    for ini in ("zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l",
                "g", "k", "h", "j", "q", "x", "r", "z", "c", "s", "y", "w"):
        if body.startswith(ini):
            return ini, body[len(ini):], tone
    return "", body, tone


def syllable_phones(pinyin):
    """One TONE3 pinyin syllable -> (phone tuple, tone). Raises KeyError if unmapped."""
    parts = _split_syllable(pinyin)
    if parts is None:
        raise KeyError(pinyin)
    ini, fin, tone = parts
    whole = ini + fin
    if whole in ZERO_INITIAL:
        return ZERO_INITIAL[whole], tone   # zero-initial syllables and standalone nasals (n/ng/m/hng/hm)
    if ini in ("j", "q", "x") and fin.startswith("u"):
        fin = "v" + fin[1:]                # ju/qu/xu: the written u is ü
    if ini in ("y", "w"):
        ini = ""                           # any other y/w syllable: glide folds into the final
    phones = INITIAL_MAP.get(ini, ())
    if fin not in FINAL_MAP:
        raise KeyError(pinyin)
    return phones + FINAL_MAP[fin], tone


def _piece_words(piece, gaps=None):
    """CJK piece -> list of syllable lists (jieba words).

    Tokens pypinyin cannot turn into a TONE3 syllable are appended to ``gaps``
    so ``phonemize`` can refuse them instead of dropping them silently.
    """
    from pypinyin import lazy_pinyin, Style
    import jieba
    if gaps is None:
        gaps = []
    if _CJK.search(piece):
        words = []
        for word in jieba.cut(piece):
            if not word.strip():
                continue
            if _CJK.search(word):
                pys = lazy_pinyin(word, style=Style.TONE3, neutral_tone_with_five=True, errors="default")
                syls = []
                for token in pys:
                    if re.fullmatch(r"[a-züê]+[0-5]", token):
                        syls.append(token)
                    else:
                        gaps.append(token)
                if syls:
                    words.append(syls)
            elif word.strip():
                gaps.append(word.strip())
        return words
    return []


def tokenize(pieces):
    symbols, stress, unknown = [BOS], [0], []
    for punctuation, value in pieces:
        if punctuation:
            if symbols[-1] != value:
                symbols.append(value)
                stress.append(0)
            continue
        for word in value:
            if symbols[-1] in PHONE_SET or symbols[-1] == UNK:
                symbols.append(SP)
                stress.append(0)
            for syl in word:
                try:
                    phones, tone = syllable_phones(syl)
                except KeyError:
                    unknown.append(syl)
                    symbols.append(UNK)
                    stress.append(0)
                    continue
                for ph in phones:
                    symbols.append(ph)
                    stress.append(tone if ph in VOWEL_SET else 0)
    symbols.append(EOS)
    stress.append(0)
    if not any(s in PHONE_SET or s == UNK for s in symbols):
        raise NothingToPronounce("the text has nothing to pronounce")
    return Phonemized(tuple(symbols), tuple(SYMBOL_TO_ID[s] for s in symbols), tuple(stress), tuple(unknown))


def phonemize(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must not be empty")
    cleaned, skipped = _strip_decorative(text)
    prepared = normalize_text(text_normalize(cleaned))
    uncovered = _uncovered_runs(prepared)
    if uncovered:
        raise UncoveredText(uncovered)
    pieces, gaps = [], []
    for punctuation, piece in chunks(prepared):
        if punctuation:
            pieces.append((True, piece))
        else:
            words = _piece_words(piece, gaps)
            if words:
                pieces.append((False, words))
    if gaps:
        raise UncoveredText(gaps)
    phon = tokenize(pieces)
    if phon.unknown:
        raise UncoveredText(phon.unknown)
    return replace(phon, skipped=skipped)


def is_phone(token_ids):
    return [int(i) in PHONE_IDS for i in token_ids]

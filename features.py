"""Stylometric profiling: separates formulaic templates from natural reporting."""

import re
import statistics

SENT_RE = re.compile(r"(?<=[.!?])\s+")
WORD_RE = re.compile(r"[A-Za-z]+(?:'[a-z]+)?")

FUNCTION_WORDS = frozenset(
    """
    a an the this that these those and or but nor so yet if then than as of in on
    at for with by from to into onto over under about after before during while
    since until through between among against without within according
    is are was were be been being am has have had do does did will would can
    could may might must shall should he she they it we you i him her them us me
    his its their our my your who whom which what when where why how
    not also only just still already too very
    """.split()
)

STYLE_KEYS = ("avg_sentence_len", "sentence_len_var", "type_token_ratio", "function_word_density")


def _words(text):
    return WORD_RE.findall(text.lower())


def stylometric_features(text: str) -> dict:
    """Average sentence length, sentence-length variance, lexical diversity
    (type-token ratio) and function-word density for one article."""
    sentences = [s for s in SENT_RE.split(text.strip()) if s.strip()]
    lengths = [n for n in (len(_words(s)) for s in sentences) if n > 0]
    words = _words(text)
    if not lengths or not words:
        return {key: 0.0 for key in STYLE_KEYS}
    return {
        "avg_sentence_len": statistics.fmean(lengths),
        "sentence_len_var": statistics.pvariance(lengths) if len(lengths) > 1 else 0.0,
        "type_token_ratio": len(set(words)) / len(words),
        "function_word_density": sum(w in FUNCTION_WORDS for w in words) / len(words),
    }


def stylometric_vector(text: str) -> list:
    features = stylometric_features(text)
    return [features[key] for key in STYLE_KEYS]

"""Entity/number masking and POS-skeleton extraction for template detection.

Why rules instead of NLTK: NLTK's perceptron tagger and ne_chunk need resource
downloads, which were blocked in the environment this project was finished in.
The rules below need no data files, so the pipeline runs anywhere. They are
coarser than NLTK's tagger; see the README's "Known limitations".
"""

import re

NUM_PERCENT_RE = re.compile(r"\d+(?:[.,]\d+)*\s*%")
NUM_RE = re.compile(r"\d+(?:[.,]\d+)*")
# A run of capitalised words. The lookbehind stops matches inside words and
# inside [TAG] placeholders, so "[NUM]" is never re-masked.
CAP_RUN_RE = re.compile(r"(?<![\w\[])[A-Z][\w&-]*(?:[ \t]+[A-Z][\w&-]*)*")
NEXT_WORD_RE = re.compile(r"[ \t]+([A-Za-z]+)")
SPLIT_SENT_RE = re.compile(r"(?<=[.!?])\s+")
TOKEN_RE = re.compile(r"\[(?:LOC|PER|ORG|ENT|NUM)\]|\d+|[A-Za-z]+(?:'[a-z]+)?|[^\w\s]")

# Capitalised words that start sentences in news copy but are not entities.
STOP_ENTITIES = {
    "the", "a", "an", "this", "that", "these", "those", "it", "its", "in", "on",
    "at", "for", "of", "to", "and", "or", "but", "after", "before", "while",
    "during", "according", "however", "meanwhile", "officials", "residents",
    "local", "authorities", "as", "since", "when", "where", "if", "although",
    "despite", "today", "several", "many", "some", "new", "more", "most", "last",
    "next", "our", "their", "his", "her", "we", "they", "he", "she", "i", "you",
    "also", "figures", "earlier", "still", "now", "one", "two", "three",
}
# Weekdays and months are kept literally: templates use them as fixed text.
DATE_WORDS = {
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "april", "june", "july", "august",
    "september", "october", "november", "december",
}
TITLE_WORDS = {
    "mr", "mrs", "ms", "dr", "shri", "smt", "sri", "commissioner", "mayor",
    "councillor", "minister", "secretary", "director", "chief", "executive",
    "engineer", "superintendent", "inspector", "chairman", "officer", "professor",
}
ORG_CUES = {
    "council", "corporation", "department", "board", "authority", "commission",
    "police", "association", "office", "ministry", "university", "chamber",
    "hospital", "trust", "daily", "post", "sentinel", "chronicle", "times",
    "herald", "gazette", "ledger", "courier", "tribune", "news",
}
LOC_PREPS = {"in", "at", "from", "near", "across", "around", "into", "within"}
LOC_CUES = {
    "residents", "city", "district", "municipal", "ward", "area", "town",
    "region", "metro", "suburbs", "zone", "road", "roads", "streets", "colony",
    "village",
}
# A capitalised name followed by one of these is almost always a person.
PERSON_FOLLOWERS = {
    "said", "says", "told", "added", "announced", "confirmed", "warned",
    "explained", "stated", "noted",
}
ENTITY_TAG = {"LOC": "NNP", "PER": "NNP", "ORG": "NNP", "ENT": "NNP", "NUM": "CD"}


def _replace_run(text, match):
    """Return the replacement for one capitalised run found in ``text``."""
    words = match.group(0).split()
    before = text[: match.start()]
    # Opening quotes and brackets do not end the previous sentence, so skip them.
    core = before.rstrip().rstrip("\"'\u201c\u201d\u2018\u2019([")
    at_start = core == "" or core[-1] in ".!?:\n"

    found = re.findall(r"[A-Za-z]+", before[-40:])
    prev_word = found[-1].lower() if found else ""
    nxt = NEXT_WORD_RE.match(text, match.end())
    next_word = nxt.group(1).lower() if nxt else ""

    # Leading function words ("The", "In") are never part of an entity.
    prefix = []
    while words and words[0].lower() in STOP_ENTITIES:
        prefix.append(words.pop(0))
    if prefix:
        prev_word = prefix[-1].lower()
    if not words:
        return " ".join(prefix)
    if all(w.lower() in DATE_WORDS for w in words):
        return " ".join(prefix + words)

    title = []
    while words and words[0].lower() in TITLE_WORDS:
        title.append(words.pop(0))
    if not words:
        return " ".join(prefix + title)

    if words[-1].lower() in ORG_CUES:
        label = "ORG"
    elif title or prev_word in TITLE_WORDS or next_word in PERSON_FOLLOWERS:
        label = "PER"
    elif prev_word in LOC_PREPS or next_word in LOC_CUES:
        label = "LOC"
    elif at_start and len(words) == 1:
        # A lone capitalised word opening a sentence is usually just a common
        # noun ("Repairs", "Vendors"), not an entity.
        return " ".join(prefix + words)
    else:
        label = "ENT"
    return " ".join(prefix + title + [f"[{label}]"])


def mask_entities_and_numbers(text: str) -> str:
    """Replace numbers, people, places and organisations with canonical tags.

    "Hyderabad residents ... 18% ... Commissioner Ravi Kumar said" becomes
    "[LOC] residents ... [NUM] percent ... Commissioner [PER] said", so two
    articles that differ only in those slots become identical.
    """
    if not text:
        return ""
    masked = NUM_PERCENT_RE.sub(" [NUM] percent ", text)
    masked = NUM_RE.sub("[NUM]", masked)

    out, last = [], 0
    for match in CAP_RUN_RE.finditer(masked):
        out.append(masked[last:match.start()])
        out.append(_replace_run(masked, match))
        last = match.end()
    out.append(masked[last:])
    return re.sub(r"\s+", " ", "".join(out)).strip()


# ---------------------------------------------------------------- POS skeleton

_CLOSED_CLASS = {}


def _register(tag, words):
    _CLOSED_CLASS.update({w: tag for w in words.split()})


_register("DT", "the a an this that these those each every some all no both")
_register("PRP$", "its their his her our my your")
_register("IN", "of in on at for with after before while during according since "
               "from by about over under between into through despite amid than "
               "as if although because against without within across around near "
               "per via among toward")
_register("CC", "and or but nor yet so")
_register("PRP", "he she they it we you i them him us me")
_register("MD", "will would can could may might must shall should")
_register("TO", "to")
_register("VB", "be")
_register("VBZ", "is has does")
_register("VBP", "are have do")
# Common news verbs whose past tense has no "-ed" ending. Without this list
# "rose" would tag as a noun and never match "climbed".
_register("VBD", "was were had did said told rose fell took made gave found held "
                "kept began grew won led left went saw came got sent set put cut "
                "hit shot sold paid ran wrote became")
_register("RB", "not also now still already only just too very often again however")
_register("WP", "who what")
_register("WDT", "which whose")

NOUN_SUFFIXES = ("tion", "sion", "ment", "ness", "ity", "ance", "ence", "ship")
ADJ_SUFFIXES = ("ous", "ive", "ful", "able", "ible", "ial", "ic", "al")


def _tag_word(word, sentence_initial):
    low = word.lower()
    if low in _CLOSED_CLASS:
        return _CLOSED_CLASS[low]
    if word[0].isupper() and not sentence_initial:
        return "NNP"
    if low.endswith("ly") and len(low) > 4:
        return "RB"
    if low.endswith("ed") and len(low) > 3:
        return "VBD"
    if low.endswith("ing") and len(low) > 5:
        return "VBG"
    if low.endswith(NOUN_SUFFIXES):
        return "NN"
    if low.endswith(ADJ_SUFFIXES) and len(low) > 4:
        return "JJ"
    if low.endswith("s") and not low.endswith("ss") and len(low) > 3:
        return "NNS"
    return "NN"


def extract_pos_skeleton(text: str) -> str:
    """Return the grammatical skeleton of ``text`` as space-joined POS tags.

    Entities are masked first, so every entity slot contributes the same tag
    and the skeleton reflects sentence structure rather than the content.
    """
    if not text:
        return ""
    masked = mask_entities_and_numbers(text)
    tags = []
    for sentence in SPLIT_SENT_RE.split(masked):
        for k, token in enumerate(TOKEN_RE.findall(sentence)):
            if token.startswith("["):
                tags.append(ENTITY_TAG[token[1:-1]])
            elif token[0].isdigit():
                tags.append("CD")
            elif token[0].isalpha():
                tags.append(_tag_word(token, sentence_initial=(k == 0)))
            else:
                tags.append(token)
    return " ".join(tags)

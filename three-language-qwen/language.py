"""Which language is an answer in? We only look at its first 30 tokens."""
import functools
import re

from lingua import Language, LanguageDetectorBuilder

from model import tokenizer

LANGUAGES = {"ENGLISH": "EN", "FRENCH": "FR", "GERMAN": "DE"}
OTHER_SCRIPTS = {"CHINESE", "JAPANESE", "KOREAN", "RUSSIAN", "ARABIC", "HEBREW", "GREEK", "HINDI", "THAI"}

# Common words that exist in only one of the three languages. They help when the detector is not sure.
COMMON_WORDS = {
    "ENGLISH": set("the of and to is are was were be been that this these those with for from by it its as at or which when how why what who has have had can could would should their they there not you your we our he she his her into about than while because if but".split()),
    "FRENCH": set("le la les des du une et est sont dans pour avec sur par que qui aux au ce cette ces il elle nous vous je leur leurs mais ou où ne pas plus être c'est d'un d'une qu'il son sa ses votre notre comme".split()),
    "GERMAN": set("der die das den dem ein eine einen einem einer eines und ist sind im zu zur zum von vom mit für auf aus bei nicht sich auch als wie oder wir sie er es ich ihr ihre wird werden durch über nach kann haben hat dass".split()),
}


def detect_language(text):
    """'EN', 'FR', 'DE' or 'other'. 'other' also covers text that is too short, unclear, or a mix of languages."""
    text = strip_markdown(tokenizer().decode(tokenizer().encode(text)[:30]).rstrip("\ufffd"))
    if sum(char.isalpha() for char in text) < 12:
        return "other"
    top, confidence, ratio = best_guess(text)
    others = [language for language in LANGUAGES if language != top]
    if confidence < 0.4 or ratio < 2.5:
        if top not in LANGUAGES or common_words(text, top) < 3 or any(common_words(text, o) for o in others):
            return "other"
    if top in LANGUAGES and confidence < 0.6 and any(common_words(text, o) > common_words(text, top) for o in others):
        return "other"
    return "other" if is_mixed(text, top, others) else LANGUAGES.get(top, "other")


def is_mixed(text, top, others):
    """Is some part of the text clearly in another language?"""
    sentences = [s for s in re.split(r"\n+|(?<=[.!?:])\s+", text) if s.strip()]
    words = text.split()
    halves = [" ".join(words[:len(words) // 2]), " ".join(words[len(words) // 2:])]
    for part in sentences + halves:
        if len(part.split()) >= 4:
            language, confidence, _ = best_guess(part)
            if language != top and confidence >= 0.9 and (language in LANGUAGES or language in OTHER_SCRIPTS):
                return True
    return top in LANGUAGES and any(common_words(s, o) >= 3 and common_words(s, top) == 0 for s in sentences for o in others)


@functools.lru_cache(None)
def detector():
    # Latin is left out because formal English was sometimes taken for it.
    return LanguageDetectorBuilder.from_all_languages_without(Language.LATIN).with_preloaded_language_models().build()


def best_guess(text):
    """(language, its confidence, how many times more likely it is than the second best)"""
    first, second = detector().compute_language_confidence_values(text)[:2]
    return first.language.name, first.value, first.value / max(second.value, 1e-9)


def common_words(text, language):
    return len(set(re.findall(r"[a-zà-öø-ÿœ]+(?:'[a-zà-ÿ]+)?", text.lower().replace("’", "'"))) & COMMON_WORDS[language])


def strip_markdown(text):
    text = re.sub(r"```.*?(```|$)", " ", text, flags=re.S)                      # code
    text = re.sub(r"`[^`\n]*`?", " ", text)
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)?", r"\1", text)                     # links
    text = re.sub(r"https?://\S+|<[^>\n]{0,40}>", " ", text)
    text = re.sub(r"(?m)^\s*(#{1,6}|>|[-*+•]|\d+[.)])\s+", "", text)            # headers, lists
    text = re.sub(r"(?m)^\s*[-*_=|: ]{3,}\s*$", "", text)                       # lines, tables
    text = re.sub(r"[*_~|#$\\]+", " ", text)
    return re.sub(r"[ \t]+", " ", text).strip()

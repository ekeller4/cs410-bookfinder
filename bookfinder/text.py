"""Text preprocessing: tokenization, stopword removal and light stemming."""
import re

STOPWORDS = set("""
a about above after again against all am an and any are as at be because been before being
below between both but by can could did do does doing down during each few for from further
had has have having he her here hers herself him himself his how i if in into is it its itself
just me more most my myself no nor not now of off on once only or other our ours ourselves out
over own same she should so some such than that the their theirs them themselves then there
these they this those through to too under until up very was we were what when where which
while who whom why will with would you your yours yourself yourselves
book books novel story stories like want looking read reading something about where one
""".split())

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def stem(word: str) -> str:
    #suffix stripper
    if len(word) <= 3:
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("sses"):
        return word[:-2]
    if word.endswith("ves") and len(word) > 4:      # thieves -> thief, wolves -> wolf
        return word[:-3] + "f"
    if word.endswith("s") and not word.endswith(("ss", "us", "is")):
        word = word[:-1]
    if word.endswith("ing") and len(word) > 5:
        word = word[:-3]
    elif word.endswith("ed") and len(word) > 4:
        word = word[:-2]
    return word


def tokenize(text: str) -> list[str]:
    """Lowercase, split on non-alphanumerics, drop stopwords, stem."""
    tokens = _TOKEN_RE.findall((text or "").lower())
    return [stem(t) for t in tokens if len(t) > 1 and t not in STOPWORDS]

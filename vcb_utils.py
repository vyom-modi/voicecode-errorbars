"""Helpers for the VoiceCodeBench re-analysis notebook: statistics, text normalisation, chart style."""
import hashlib
import math
import re
import unicodedata

import numpy as np

# ---------- statistics ----------

def wilson(k, n, z=1.959964):
    """Wilson 95% interval for a proportion k/n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return centre - half, centre + half


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value from the two discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def holm(pvals):
    """Holm step-down adjustment; returns adjusted p-values in the input order."""
    pvals = np.asarray(pvals, dtype=float)
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def git_blob_sha(data: bytes) -> str:
    """The SHA-1 git stores for a file's contents; lets a download be checked against the repository tree."""
    return hashlib.sha1(b"blob %d\x00" % len(data) + data).hexdigest()


# ---------- text normalisation ----------

_WS = re.compile(r"\s+")
_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def norm_basic(text: str, fold: bool = True) -> str:
    """Unicode-fold, case-fold (unless fold is False) and collapse whitespace. Keeps punctuation, which carries meaning in emails, paths and commands."""
    text = unicodedata.normalize("NFKC", text or "")
    if fold:
        text = text.casefold()
    text = text.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    return _WS.sub(" ", text).strip()


def norm_tight(text: str) -> str:
    """norm_basic with all whitespace removed: 'src / billing' and 'src/billing' compare equal."""
    return _WS.sub("", norm_basic(text))


def norm_alnum(text: str) -> str:
    """Letters and digits only: '212-555-0100', '(212) 555 0100' and '2125550100' compare equal."""
    return _NON_ALNUM.sub("", norm_basic(text))


SYMBOL_WORDS = {"dot", "slash", "dash", "at", "colon", "underscore", "plus", "hyphen", "double", "all", "caps", "star", "point", "comma", "space",
                "backslash", "tilde", "equals", "percent", "dollar", "dollars", "cents", "and", "the", "not", "port", "extension", "ext", "area", "code"}
NUMBER_WORDS = {"zero", "oh", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen",
                "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
                "hundred", "thousand", "million"}


def spoken_words(acoustic: str):
    """The tokens of a spoken form that are said as whole words: not single letters, digits, number words or symbol words."""
    out = []
    for tok in re.findall(r"[A-Za-z]+", acoustic or ""):
        low = tok.lower()
        if len(low) < 4 or low in SYMBOL_WORDS or low in NUMBER_WORDS:
            continue
        out.append(low)
    return out


# ---------- chart style ----------

INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
BATCH, STREAM, NEUTRAL, LINK = "#257de0", "#f47230", "#efefef", "#bdbdbd"


def style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlelocation": "left",
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight"})


def pct_axis(ax, axis="x"):
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(lambda v, _: f"{v * 100:.0f}%")


def tidy(ax, grid_axis="x"):
    ax.grid(axis=grid_axis, color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


# ---------- added after review ----------

def benjamini_hochberg(pvals):
    """Benjamini-Hochberg adjusted p-values (controls the false discovery rate), in the input order."""
    pvals = np.asarray(pvals, dtype=float)
    m = len(pvals)
    order = np.argsort(pvals)[::-1]
    adj = np.empty(m)
    running = 1.0
    for k, i in enumerate(order):
        rank = m - k
        running = min(running, pvals[i] * m / rank)
        adj[i] = running
    return adj


def paired_n(discordant, gap, z_alpha=1.959964, z_beta=0.841621):
    """Recordings needed for a paired (McNemar) comparison to detect `gap` with 80% power at 5%,
    when a share `discordant` of recordings is won by exactly one of the two systems."""
    return int(math.ceil((z_alpha * math.sqrt(discordant) + z_beta * math.sqrt(discordant - gap ** 2)) ** 2 / gap ** 2))


def written_pattern(canonical: str, fold: bool = True):
    """A regex that finds the written form in a norm_basic transcript: the same characters in the same order.
    A space next to punctuation is optional; a space between two letters or digits is required, so `E V A N` does not
    match `evan`. The match must stand alone: not glued to a letter, digit or underscore, and not joined to one by
    `-`, `=`, `.`, `/` or `@` (so `payroll` does not match inside `payroll_runs`, nor `RMA-MIS` inside `rma-mis-1901`).
    With fold=False upper and lower case must match too; use it on norm_basic(text, fold=False)."""
    c = norm_basic(canonical, fold)
    parts = []
    prev = None
    for i, ch in enumerate(c):
        if ch == " ":
            before, after = (c[i - 1] if i else ""), (c[i + 1] if i + 1 < len(c) else "")
            parts.append(r"\s+" if before.isalnum() and after.isalnum() else r"\s*")
            prev = None
            continue
        if prev is not None and not (prev.isalnum() and ch.isalnum()):
            parts.append(r"\s*")
        parts.append(re.escape(ch))
        prev = ch
    body = "".join(parts)
    return re.compile(r"(?<![\w])(?<![\w][-=./@])" + body + r"(?![\w]|[-=./@][\w])")

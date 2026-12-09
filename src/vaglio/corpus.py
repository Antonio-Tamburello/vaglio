"""The documents: EU law in English and Italian, split into chunks the retriever can find.

Source: the GDPR (Regulation (EU) 2016/679) from the EU Publications Office. Every
official language version is equally authentic, so the English and Italian corpora
say exactly the same thing: the same questions can be asked in both languages and the
results compared. Reuse of EU documents is allowed with acknowledgement of the source
(Commission Decision 2011/833/EU); see `corpus/README.md`.

Pipeline: `download` (XHTML from the Publications Office) -> `parse` (articles and
recitals, as plain text) -> `chunk` (pieces of at most ~MAX_WORDS words) -> JSONL file.

A chunk never mixes two articles, and a new numbered paragraph always starts a new
chunk, so a citation like "Article 17(1)" points to something a person can check.
"""

from __future__ import annotations

import json
import re
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

Lang = Literal["en", "it"]
Kind = Literal["article", "recital"]

DOCUMENT = "gdpr"
CELEX = "32016R0679"
# The Publications Office answers with the language version we ask for (ISO 639-2).
_CELLAR_URL = f"https://publications.europa.eu/resource/celex/{CELEX}"
_CELLAR_LANG: dict[str, str] = {"en": "eng", "it": "ita"}

MAX_WORDS = 220  # long enough for a full paragraph, short enough to cite precisely

_NS = "{http://www.w3.org/1999/xhtml}"
_PARAGRAPH_ID = re.compile(r"^(\d{3})\.(\d{3})$")  # "017.002" = Article 17, paragraph 2
_SPACES = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class Chunk:
    """A piece of the law small enough to retrieve and cite."""

    id: str  # "en:art17:1" = English, Article 17, second chunk (0-based)
    lang: Lang
    kind: Kind
    number: int  # article or recital number
    title: str  # article title ("Right to erasure ('right to be forgotten')"), "" for recitals
    paragraphs: list[int] = field(default_factory=list[int])  # numbered paragraphs covered
    text: str = ""

    @property
    def label(self) -> str:
        """How a person cites it: "Article 17(1)", "Articolo 17, par. 1", "Recital 65"."""
        if self.kind == "recital":
            return f"Recital {self.number}" if self.lang == "en" else f"Considerando {self.number}"
        name = "Article" if self.lang == "en" else "Articolo"
        if not self.paragraphs:
            return f"{name} {self.number}"
        first, last = self.paragraphs[0], self.paragraphs[-1]
        span = str(first) if first == last else f"{first}-{last}"
        return (
            f"{name} {self.number}({span})"
            if self.lang == "en"
            else (f"{name} {self.number}, par. {span}")
        )


# ---------------------------------------------------------------- download ----


def download(lang: Lang, target: Path, *, timeout_s: float = 60.0) -> Path:
    """Save the official XHTML of the GDPR in `lang` to `target` and return it."""
    request = urllib.request.Request(
        _CELLAR_URL,
        headers={
            "Accept": "application/xhtml+xml",
            "Accept-Language": _CELLAR_LANG[lang],
            "User-Agent": "vaglio (research; https://github.com/Antonio-Tamburello/vaglio)",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout_s) as response:  # noqa: S310
        body: bytes = response.read()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(body)
    return target


# ------------------------------------------------------------------- parse ----


def _text(element: ET.Element) -> str:
    """All the text inside an element, with whitespace collapsed."""
    return _SPACES.sub(" ", "".join(element.itertext())).strip()


def _is(element: ET.Element, tag: str, css_class: str | None = None) -> bool:
    if element.tag != _NS + tag:
        return False
    return css_class is None or css_class in (element.get("class") or "").split()


def _lines(element: ET.Element) -> list[str]:
    """Readable lines of a block. A table row "(a) | text" becomes one line "(a) text".

    EUR-Lex lays out numbered points as two-column tables: the number in the first
    cell, the text in the second. Footnotes (`oj-note`) are not part of the law.
    """
    if _is(element, "p"):
        if "oj-note" in (element.get("class") or ""):
            return []
        text = _text(element)
        return [text] if text else []
    if _is(element, "tr"):
        cells = [" ".join(_lines(cell)) for cell in element if _is(cell, "td")]
        line = " ".join(c for c in cells if c)
        return [line] if line else []
    lines: list[str] = []
    for child in element:
        lines.extend(_lines(child))
    return lines


@dataclass(frozen=True, slots=True)
class _Block:
    """One unit of an article: a numbered paragraph, an intro sentence or a point."""

    paragraph: int | None
    lines: list[str]


def _article_blocks(article: ET.Element) -> tuple[str, list[_Block]]:
    title = ""
    blocks: list[_Block] = []
    for child in article:
        if _is(child, "p", "oj-ti-art"):
            continue  # "Article 17": we know the number already
        if _is(child, "div", "eli-title"):
            title = " ".join(_lines(child))
            continue
        match = _PARAGRAPH_ID.match(child.get("id") or "")
        paragraph = int(match.group(2)) if match else None
        lines = _lines(child)
        if lines:
            blocks.append(_Block(paragraph=paragraph, lines=lines))
    return title, blocks


def parse(xhtml: bytes | str, lang: Lang) -> list[Chunk]:
    """Turn the official XHTML into chunks: every recital, then every article."""
    root = ET.fromstring(xhtml.encode("utf-8") if isinstance(xhtml, str) else xhtml)  # noqa: S314 - official EU source
    chunks: list[Chunk] = []
    for element in root.iter(_NS + "div"):
        if "eli-subdivision" not in (element.get("class") or ""):
            continue
        ident = element.get("id") or ""
        if re.fullmatch(r"rct_\d+", ident):
            number = int(ident.removeprefix("rct_"))
            text = " ".join(_lines(element))
            chunks.append(
                Chunk(
                    id=f"{lang}:rct{number}",
                    lang=lang,
                    kind="recital",
                    number=number,
                    title="",
                    text=text,
                )
            )
        elif re.fullmatch(r"art_\d+", ident):
            number = int(ident.removeprefix("art_"))
            title, blocks = _article_blocks(element)
            chunks.extend(_pack(lang, number, title, blocks))
    return chunks


# ------------------------------------------------------------------- chunk ----


def _words(lines: Iterable[str]) -> int:
    return sum(len(line.split()) for line in lines)


def _pack(lang: Lang, number: int, title: str, blocks: list[_Block]) -> Iterator[Chunk]:
    """Group an article's blocks into chunks of at most MAX_WORDS words.

    Rules: a numbered paragraph always starts a new chunk; blocks without a number
    (an intro sentence, the points under it) join the current chunk while they fit;
    a single block longer than MAX_WORDS is split between its lines.
    """
    pieces: list[tuple[list[int], list[str]]] = []
    current_paragraphs: list[int] = []
    current_lines: list[str] = []

    def flush() -> None:
        nonlocal current_paragraphs, current_lines
        if current_lines:
            pieces.append((current_paragraphs, current_lines))
        current_paragraphs, current_lines = [], []

    for block in blocks:
        if block.paragraph is not None:
            flush()
            current_paragraphs = [block.paragraph]
        for line in block.lines:
            if current_lines and _words([*current_lines, line]) > MAX_WORDS:
                # The rest of a long paragraph still belongs to that paragraph.
                carried = [block.paragraph] if block.paragraph is not None else []
                flush()
                current_paragraphs = carried
            current_lines.append(line)
    flush()

    for index, (paragraphs, lines) in enumerate(pieces):
        yield Chunk(
            id=f"{lang}:art{number}:{index}",
            lang=lang,
            kind="article",
            number=number,
            title=title,
            paragraphs=paragraphs,
            text="\n".join(lines),
        )


# ------------------------------------------------------------------ files ----


def corpus_path(folder: Path, lang: Lang) -> Path:
    return folder / f"{DOCUMENT}-{lang}.jsonl"


def save(chunks: Iterable[Chunk], path: Path) -> int:
    """Write one JSON object per line. Returns how many chunks were written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as out:
        for chunk in chunks:
            out.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
            count += 1
    return count


def load(path: Path) -> list[Chunk]:
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist: run `vaglio ingest` first.")
    chunks: list[Chunk] = []
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            if line.strip():
                chunks.append(Chunk(**json.loads(line)))
    return chunks

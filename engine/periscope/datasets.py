"""A person's own data as training examples: whatever file it is in, looked at before anything is trained.

    r = read({"paths": ["~/faq.csv", "~/notes/"]}, tok, arch)      # or {"text": "Q: … A: …"}, or {"rows": [{"question", "answer"}]}
    r.items                                                        # what a set is made of, see below
    r.view()                                                       # what the app shows: format, preview, problems by line, warnings
    Sets(folder).keep("My FAQ", r.items, r.about())                # saved, where strands find it (strands.SourceStore)

Each row of a set is one of
    {"kind": "chat", "system", "turns": [["user", "…"], ["assistant", "…"], …], "rejected", "weight", "source"}
        a conversation that ends with an answer. Every answer in it is an example of its own, with all that was said before it
        (strands.examples_from_source), but for those in "skip" (places in `turns`): they are only context. `rejected`: a worse
        answer than the last one.
    {"kind": "doc", "text", "source"}            text to learn as it is, already cut to a length that is read in one go
    {"kind": "qa", "q", "a", "source"}           a question about a document, written by a model

Files are taken as people have them: encodings and separators are worked out, a damaged line costs that line and is reported with
its number, and what a column means is guessed from its name or its contents and said, so that it can be changed (`mapping`). Only
the standard library is needed (PDFs: pypdfium2, as everywhere; Parquet only if pyarrow happens to be there).
"""
from __future__ import annotations

import ast
import csv
import datetime
import gzip
import hashlib
import io
import itertools
import json
import os
import re
import threading
import time
import uuid
import zipfile
import zlib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator
from xml.etree import ElementTree

from . import strands as st

MOST_ROWS = 200_000           # rows read of one set: far more than one computer trains on
MOST_BYTES = 2 << 30          # of one file (and of what a .zip or .gz unpacks to)
PREVIEW = 5                   # examples shown before saving
SHOWN = 6_000                 # characters of one text sent for looking at
PROBLEMS = 200                # problems listed one by one; the rest is only counted
MAX_LEN = 384                 # tokens of an example that are read, unless the training is set otherwise
MEASURE = 1.5                 # seconds to count tokens for

FORMATS = {"messages": "Chat messages (OpenAI style)", "sharegpt": "Chats (ShareGPT style)", "alpaca": "Instructions with answers (Alpaca style)",
           "qa": "Questions and answers", "preference": "A better and a worse answer to each question", "text": "Plain text",
           "transcript": "Written-out conversations", "document": "Documents", "history": "An exported chat history",
           "capture": "Chats from Vision", "set": "A set saved by Periscope", "mixed": "Several kinds of files", "none": "Nothing to learn from"}
# What a column can mean, for the app's list to choose from.
ROLES = {"question": "What is asked", "context": "More to read, given with the question", "answer": "The answer to learn",
         "rejected": "A worse answer, to move away from", "system": "Instructions that come before the question",
         "history": "What was said before the question", "messages": "A whole conversation", "text": "Text to learn as it is"}


# What opening and reading a zip (and the XML in one) raises when its bytes aren't right: all sorts of things.
DAMAGED = (zipfile.BadZipFile, zlib.error, ElementTree.ParseError, OSError, EOFError, LookupError, ValueError, NotImplementedError, RuntimeError)


class Bad(Exception):
    """Why one row can't be used, in plain words."""


# ====================================================================================== reading bytes as text


_BOMS = ((b"\xef\xbb\xbf", "utf-8"), (b"\xff\xfe\x00\x00", "utf-32-le"), (b"\x00\x00\xfe\xff", "utf-32-be"),
         (b"\xff\xfe", "utf-16-le"), (b"\xfe\xff", "utf-16-be"))
_LATIN = set("äöüßÄÖÜẞéèêëÉÈÊËàâáãåÀÂÁÃÅçÇñÑíìîïÍÎóòôõøÓÔÕØúùûÚÛœŒæÆýÿžščřěůňťďĺľŽŠČŘłąęśżźćńőűŁŚŻŹĆŃŐŰğışĞİŞ")
_MARKS = set("“”„‚‘’–—…€°§«»·•™®©£¿¡´²³½×÷µ\u00a0")
# Tried when a file isn't UTF-8, in this order when two do equally well. Excel on a Mac may write Mac Roman, "CSV (MS-DOS)" cp850.
_OLD = ("cp1252", "mac_roman", "cp850", "cp1250", "cp1251", "koi8_r", "cp932", "euc_jp", "cp949", "gb18030", "big5")
_NAMES = {"cp1252": "Windows (Western)", "mac_roman": "Mac Roman", "cp850": "MS-DOS", "cp1250": "Windows (Central European)",
          "cp1251": "Windows (Cyrillic)", "koi8_r": "KOI8-R", "cp932": "Shift JIS", "euc_jp": "EUC-JP", "cp949": "Korean (EUC-KR)",
          "gb18030": "Chinese (GB 18030)", "big5": "Chinese (Big5)", "utf-8": "UTF-8", "utf-16-le": "UTF-16", "utf-16-be": "UTF-16",
          "utf-32-le": "UTF-32", "utf-32-be": "UTF-32"}


def decode(data: bytes, encoding: str | None = None) -> tuple[str, str]:
    """(the text, its encoding): what the file says at its start, else UTF-8 if it is that, else the old encoding in which its
    letters make the most sense. `encoding`: this one, whatever it looks like."""
    if encoding:
        try:
            return data.decode(encoding, "replace").lstrip("\ufeff"), encoding
        except LookupError:
            raise ValueError(f"There is no encoding called {encoding!r}. Usual ones are utf-8, cp1252 and mac_roman.") from None
    for bom, enc in _BOMS:
        if data.startswith(bom):
            return data[len(bom):].decode(enc, "replace"), enc
    head = data[:4096]
    if head.count(0) > len(head) // 4:
        enc = "utf-16-le" if head[1::2].count(0) >= head[::2].count(0) else "utf-16-be"
        return data.decode(enc, "replace"), enc
    try:
        return data.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        pass
    text = data.decode("utf-8", "replace")
    broken = text.count("\ufffd")
    if sum(1 for c in text if c > "\x7f") - broken >= 5 * broken:      # UTF-8 with a few damaged characters
        return text, "utf-8"
    sample, n = [], 0
    for line in data.splitlines():
        if not line.isascii():
            sample.append(line[:2000])
            n += len(sample[-1])
            if n > 20_000:
                break
    raw = b"\n".join(sample)
    best = max(_OLD, key=lambda enc: (_sense(raw, enc), -_OLD.index(enc)))
    return data.decode(best, "replace"), best


def _sense(raw: bytes, enc: str) -> float:
    """How much sense the bytes above ASCII make in this encoding."""
    text = raw.decode(enc, "replace")
    score, run = 0.0, 0
    for i, c in enumerate(text):
        if c <= "\x7f":
            run = 0
            continue
        run += 1
        before, after = text[i - 1] if i else " ", text[i + 1] if i + 1 < len(text) else " "
        if c == "\ufffd":
            score -= 4
        elif enc in ("cp1251", "koi8_r"):
            fits = "а" <= c.lower() <= "я" or c in "ёЁ"
            score += -2 if not fits and c not in _MARKS else 1.9 if run > 1 or "а" <= after.lower() <= "я" else 0
            score -= 3 if c.isupper() and before.islower() else 0
        elif enc in ("cp932", "euc_jp"):
            score += 4 if "\u3040" <= c <= "\u30ff" else 2 if "\u4e00" <= c <= "\u9fff" or "\u3000" <= c <= "\u3002" else -2
        elif enc == "cp949":
            score += 4 if "\uac00" <= c <= "\ud7a3" and 0xB0 <= _lead(c, "euc_kr") <= 0xC8 else -2
        elif enc in ("gb18030", "big5"):
            low, high = (0xB0, 0xD7) if enc == "gb18030" else (0xA4, 0xC6)
            score += 4 if "\u4e00" <= c <= "\u9fff" and low <= _lead(c, "gb2312" if low == 0xB0 else enc) <= high else \
                2 if c in "，。、：；？！「」（）“”" else -2
        elif c in _LATIN:
            fits = before.isalpha() or after.isalpha() or not before.strip() and not after.strip()
            score += (2 if fits else -1) - (3 if run > 2 else 0) - (3 if c.isupper() and before.islower() else 0)
        elif c in _MARKS:
            score += 1 if not (before.isalpha() and after.isalpha()) or c in "’´" else -1
        else:
            score -= 2
    return score


def _lead(c: str, enc: str) -> int:
    try:
        return c.encode(enc)[0]
    except UnicodeEncodeError:
        return 0


_ODD = re.compile("[\x00-\x08\x0b-\x1f\x7f\ufeff\ud800-\udfff]")


def clean(text: str) -> str:
    """Without what no one typed: Windows' line ends, control characters, halves of characters."""
    if not _ODD.search(text):
        return text
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
    return _ODD.sub("", text)


def _whole(v):
    """`clean` on every text in a row."""
    return clean(v) if isinstance(v, str) else [_whole(x) for x in v] if isinstance(v, list) else {k: _whole(x) for k, x in v.items()} if isinstance(v, dict) else v


# ====================================================================================== files, folders, archives


JSON_ENDS = (".jsonl", ".ndjson", ".json")
TABLE_ENDS = (".csv", ".tsv", ".tab")
TEXT_ENDS = (".txt", ".md", ".markdown", ".rst", ".text")
CODE_ENDS = (".py", ".gd", ".gdshader", ".js", ".mjs", ".ts", ".tsx", ".jsx", ".c", ".h", ".cc", ".cpp", ".hpp", ".cs", ".java", ".kt",
             ".swift", ".rs", ".go", ".rb", ".php", ".lua", ".sh", ".sql", ".r", ".jl", ".m", ".mm", ".tex")
READS = (*JSON_ENDS, *TABLE_ENDS, ".xlsx", ".xlsm", ".parquet", *TEXT_ENDS, *CODE_ENDS, ".docx", ".docm", ".pdf", ".zip")
# What people drop that can't be read, and what to do instead.
INSTEAD = {
    ".xls": "This is Excel's old format. Open it in Excel, save it as .xlsx or CSV, and add that.",
    ".xlsb": "Open it in Excel, save it as .xlsx or CSV, and add that.",
    ".numbers": "In Numbers choose File > Export To > CSV, and add that file.",
    ".ods": "Save it as .xlsx or CSV and add that.",
    ".doc": "This is Word's old format. Save it as .docx and add that.",
    ".pages": "In Pages choose File > Export To > Word, and add that file.",
    ".odt": "Save it as .docx or .txt and add that.",
    ".rtf": "In TextEdit choose Format > Make Plain Text, save it, and add that file.",
    ".rtfd": "In TextEdit choose Format > Make Plain Text, save it, and add that file.",
    ".html": "Copy the text of the page and paste it here, or save it as text.", ".htm": "Copy the text of the page and paste it here, or save it as text.",
    ".epub": "Books are read in the Workshop, as a knowledge pack.",
    ".arrow": "Save the dataset as JSONL (in Python: dataset.to_json(\"data.jsonl\")) and add that.",
    ".gguf": "This is a model, not data. Open it from the list of models.",
    ".safetensors": "This is a model, not data. Open it from the list of models.",
}
PARQUET = ("Periscope can't read Parquet files by itself here. Save the data as JSONL and add that; in Python: "
           "pandas.read_parquet(\"file.parquet\").to_json(\"data.jsonl\", orient=\"records\", lines=True). A dataset from Hugging Face can be "
           "fetched by its name instead.")
# In a folder or an archive these come along with the data, and aren't it.
_ALONG = re.compile(r"^(readme|licen[cs]e|copying|notice|changelog|contributing|citation|requirements|dataset_infos?|package(-lock)?"
                    r"|tsconfig|config|tokenizer|tokenizer_config|special_tokens_map|generation_config|\.)", re.I)


class File:
    """Something to read: a file on disk, or one inside an archive."""

    def __init__(self, name: str, path: Path | None = None, data: bytes | None = None):
        self.name, self.path, self._data = clean(name), path, data
        self.end = Path(name).suffix.lower()
        self.packed = self.end == ".gz"
        if self.packed:
            self.end = Path(name[:-3]).suffix.lower()

    def size(self) -> int:
        return len(self._data) if self._data is not None else self.path.stat().st_size

    def open(self):
        raw = io.BytesIO(self._data) if self._data is not None else open(self.path, "rb")
        return gzip.open(raw) if self.packed else raw

    def bytes(self) -> bytes:
        if self._data is not None and not self.packed:
            return self._data
        with self.open() as f:
            data = f.read(MOST_BYTES + 1)
        if len(data) > MOST_BYTES:
            raise Bad("This file is too big to read in one go: split it into parts of less than 2 GB.")
        return data


def _files(paths: Iterable[str], out: "Read") -> Iterator[File]:
    """The files behind these paths: folders and .zip archives opened, what isn't data left out."""
    for p in paths:
        p = Path(str(p).strip()).expanduser()
        if p.is_dir() and p.suffix.lower() not in INSTEAD:
            inside = [(f.relative_to(p).as_posix(), f) for f in sorted(p.rglob("*")) if f.is_file() and not f.is_symlink()]
            yield from _inside(p.name, [(n, lambda f=f, n=n: File(n, f)) for n, f in inside], out)
        elif not p.exists():
            out.bad(p.name or str(p), None, "This file isn't there any more.")
        elif p.suffix.lower() == ".zip":
            yield from _unzip(File(p.name, p), out)
        else:
            yield File(p.name, p)


def _inside(name: str, entries: list[tuple], out: "Read") -> Iterator[File]:
    """What is worth reading among the files of a folder or an archive."""
    known, left = [], 0
    for n, get in entries:
        parts = n.split("/")
        end = Path(n.removesuffix(".gz")).suffix.lower()
        if any(x.startswith((".", "__MACOSX", "~$")) for x in parts):
            continue
        if end in READS and end != ".zip":
            known.append((n, end, get))
        elif end in INSTEAD:
            out.bad(n, None, INSTEAD[end], count=False)
        else:
            left += 1
    rows = any(end in (*JSON_ENDS, *TABLE_ENDS, ".parquet", ".xlsx") and not _ALONG.match(Path(n).name) for n, end, _ in known)
    for n, end, get in known:
        if _ALONG.match(Path(n).name) and (rows or end == ".json" or len(known) > 1):
            left += 1
            continue
        if (f := get()) is not None:
            yield f
    if left:
        out.warn(f"{left} file{'s' if left > 1 else ''} in {name} {'were' if left > 1 else 'was'} left out: not data Periscope reads.")
    if not known and not left:
        out.warn(f"There is nothing in {name}.")


def _unzip(f: File, out: "Read") -> Iterator[File]:
    try:
        with zipfile.ZipFile(f.path or io.BytesIO(f.bytes())) as z:
            room = [MOST_BYTES]

            def get(info):
                room[0] -= info.file_size
                if room[0] < 0:
                    raise Bad("There is too much in this archive to read in one go (2 GB). Unpack it and add the files.")
                if info.flag_bits & 1:
                    raise Bad("This archive has a password. Unpack it and add the files.")
                try:
                    return File(info.filename, data=z.read(info))
                except DAMAGED:
                    out.bad(info.filename, None, "This file is damaged and can't be read.")
            for got in _inside(f.name, [(i.filename, lambda i=i: get(i)) for i in z.infolist() if not i.is_dir()], out):
                yield got
    except DAMAGED:
        out.bad(f.name, None, "This archive is damaged and can't be opened.")
    except Bad as e:
        out.bad(f.name, None, str(e))


# ====================================================================================== tables: rows with named columns


@dataclass
class Table:
    """Rows as they are in a file: (line, {column: value}) or (line, any other value of a JSON file)."""
    file: str
    kind: str
    rows: list[tuple[int | None, Any]]
    columns: list[str]
    about: dict = field(default_factory=dict)


@dataclass
class Text:
    file: str
    text: str
    page: int | None = None
    about: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------------------------------- JSON


_DECODER = json.JSONDecoder(strict=False)             # (line breaks typed into a text are let through)
_GAP = re.compile(r"[\s,]*")
_SAID = (("Expecting property name", "a name in double quotes is missing, or there is a comma too many"),
         ("Unterminated string", "a text isn't closed with a quotation mark"), ("Expecting ',' delimiter", "a comma, a bracket or a quotation mark is missing"),
         ("Expecting ':'", "a colon is missing"), ("Expecting value", "a value is missing"), ("Extra data", "something follows after the end"),
         ("Invalid control", "a text isn't closed with a quotation mark"), ("Invalid \\escape", "a backslash that has to be written twice"), ("Illegal trailing comma", "there is a comma too many"))


def _why(e: Exception, line: str = "") -> str:
    msg = getattr(e, "msg", str(e))
    plain = next((p for m, p in _SAID if msg.startswith(m)), msg)
    at = f", at character {e.colno}" if hasattr(e, "colno") else ""
    end = " The line breaks off there." if line and not line.rstrip().endswith(("}", "]", "},", "],")) else ""
    return f"Not valid JSON: {plain}{at}.{end}"


def _loads(line: str):
    """One JSON value; also Python's own way to write one ({'instruction': '…'}), which many scripts put in files."""
    try:
        return _DECODER.decode(line)
    except json.JSONDecodeError:
        if line[:2] in ("{'", "['", "[{") and len(line) < 200_000 and "'" in line:
            try:
                return ast.literal_eval(line)
            except (ValueError, SyntaxError, MemoryError, RecursionError):
                pass
        raise


def _lines(f: File, encoding: str | None) -> tuple[Iterator[tuple[int, str]], dict]:
    """(number, line) of a text file, one at a time when it is UTF-8 (a JSONL file can be big)."""
    about = {"encoding": encoding or "utf-8"}
    with f.open() as raw:
        head = raw.read(1 << 16)
    odd = head.startswith((b"\xff\xfe", b"\xfe\xff", b"\x00\x00\xfe\xff")) or head[:512].count(0) > 32

    def go():
        old = encoding
        with f.open() as raw:
            for no, line in enumerate(raw, 1):
                if no == 1:
                    line = line.removeprefix(b"\xef\xbb\xbf")
                try:
                    yield no, line.decode(old or "utf-8")
                except UnicodeDecodeError:
                    if old is None:
                        _, old = decode(line + raw.read(1 << 20))
                        about["encoding"] = old
                        raw.seek(0)
                        for _ in range(no):
                            raw.readline()
                    yield no, line.decode(old, "replace")
    if odd:
        text, about["encoding"] = decode(f.bytes(), encoding)
        return iter(list(enumerate(text.splitlines(), 1))), about
    return go(), about


def _json_rows(lines: Iterator[tuple[int, str]], out: "Read", name: str) -> Iterator[tuple[int, Any]]:
    """Every value of a JSON or JSONL file with the line it is on, whatever it is wrapped in: one value a line, a list, a single
    object, objects one after another. A damaged one is reported, and reading goes on with the next."""
    lines = iter(lines)
    first = []                                      # up to the second line that says something
    for no, line in lines:
        if line.strip():
            first.append((no, line))
            if len(first) == 2:
                break
    if not first:
        return

    def alone(line):
        try:
            return isinstance(_loads(line.strip().rstrip(",")), (dict, list))
        except ValueError:
            return False
    a, b = first[0][1].strip(), first[1][1].strip() if len(first) > 1 else ""
    by_line = bool(b) and (alone(a) or a[:1] == b[:1] == "{" and (a.rstrip(",").endswith("}") or alone(b)))

    def rest():
        yield from first
        yield from lines
    if by_line:
        for no, line in rest():
            line = line.strip()
            if not line or line in "[]":
                continue
            try:
                yield no, _loads(line.rstrip(","))
            except ValueError as e:
                out.bad(name, no, _why(e, line), row=True)
        return
    text = "\n".join(line.rstrip("\r\n") for _, line in rest())
    start = first[0][0]
    at = _GAP.match(text).end()
    many = text[at:at + 1] == "["
    if many:
        at = _GAP.match(text, at + 1).end()
    line, seen = start, 0
    while at < len(text) and not (many and text[at] == "]"):
        line, seen = line + text.count("\n", seen, at), at
        try:
            value, end = _DECODER.raw_decode(text, at)
            yield line, value
            at = _GAP.match(text, end).end()
        except json.JSONDecodeError as e:
            try:                                      # (read strictly, a text that isn't closed is told on its own line)
                json.JSONDecoder().raw_decode(text, at)
            except json.JSONDecodeError as strict:
                e = strict if strict.msg.startswith("Invalid control") else e
            wrong = line + text.count("\n", at, e.pos)
            out.bad(name, wrong, _why(e), row=True)
            # Go on where the next one starts: at the same indentation, or on the same line.
            indent = re.search(r"[ \t]*$", text[text.rfind("\n", 0, at) + 1:at])[0]
            nxt = re.compile(rf"\n{indent}(?=[{{\[])").search(text, at + 1) or re.compile(r"\}\s*,\s*(?=\{)").search(text, max(e.pos, at + 1))
            if nxt is None:
                return
            at = nxt.end()


def _unwrap(v) -> list:
    """The rows in a JSON file that is one object: {"data": […]}, {"train": […], "test": […]}, columns with their values, or a row."""
    if not isinstance(v, dict) or _talk(v) is not None:
        return [v]
    if isinstance(v.get("columns"), list) and isinstance(v.get("data"), list):                       # pandas, "split"
        return [dict(zip(map(str, v["columns"]), r)) for r in v["data"] if isinstance(r, list)]
    lists = {k: x for k, x in v.items() if isinstance(x, list) and x}
    if any(map(_is_talk, lists.values())):                                                           # (a row with a better and a worse conversation)
        return [v]
    rows = [x for k, xs in lists.items() if k not in ("features", "tools", "splits") and all(isinstance(x, (dict, list)) for x in xs[:20]) for x in xs]
    if rows:
        return [r["row"] if isinstance(r, dict) and isinstance(r.get("row"), dict) and set(r) <= {"row_idx", "row", "truncated_cells"} else r
                for r in rows]
    if len(lists) == len(v) > 1 and len({len(x) for x in lists.values()}) == 1:                      # a list for each column
        return [dict(zip(lists, r)) for r in zip(*lists.values())]
    maps = [x for x in v.values() if isinstance(x, dict)]
    if maps and len(maps) == len(v) and all(m.keys() == maps[0].keys() for m in maps) and all(k.isdigit() for k in maps[0]):   # pandas' default
        return [{c: m[k] for c, m in v.items()} for k in maps[0]]
    return [v]


# ---------------------------------------------------------------------------------------------------- CSV, Excel, Parquet


csv.field_size_limit(1 << 30)


def _csv_rows(text: str, sep: str, out: "Read", name: str) -> Iterator[tuple[int, list[str]]]:
    """(line a row starts on, its cells). A quotation mark that is never closed would swallow the rest of the file: then only its own
    line is lost."""
    lines = text.splitlines(keepends=True) if "\n" in text or "\r" in text else [text]
    lines = [x for part in lines for x in ([part] if not re.search("[\x0b\x0c\x1c-\x1e\x85\u2028\u2029]", part) else [part])]
    how = dict(delimiter=sep, skipinitialspace=sep != "\t")
    if '\\"' in text and not re.search(r'[^\s,;|]""|""[^\s,;|]', text.replace('\\"', "")):          # \" for a quotation mark, instead of ""
        how |= {"escapechar": "\\", "doublequote": False}
    at, retries, width = 0, 0, None
    while at < len(lines):
        reader = csv.reader(iter(lines[at:]) if at else iter(lines), **how)
        begin = first = at
        for row in reader:
            end = first + reader.line_num
            long = end - begin > 1
            if long and "quoting" not in how and (width and len(row) != width or not _closed(lines[begin:end], how)):
                out.bad(name, begin + 1, "A quotation mark opens here and isn't closed on the same row: the row is left out.", row=True)
                retries += 1
                if retries > 20:
                    how["quoting"] = csv.QUOTE_NONE
                at = begin + 1
                break
            if any(c.strip() for c in row):
                width = width or len(row)
                yield begin + 1, row
            begin = end
        else:
            return


def _closed(lines: list[str], how: dict) -> bool:
    """Whether a row over several lines is written as one: each quotation mark that opens is closed, right before a separator."""
    try:
        return len([*csv.reader(iter(lines), strict=True, **how)]) == 1
    except csv.Error:
        return False


def _separator(text: str, end: str) -> str:
    """The separator that cuts the most rows into the same number of cells; "" if none does."""
    first = text[:40].splitlines()[0].strip().lower() if text else ""
    if first.startswith("sep=") and len(first) == 5:                 # (a line Excel understands)
        return first[4]
    head = text[:100_000]
    if len(text) > len(head):
        head = head[:head.rfind("\n") + 1] or head
    best = ("", 0.0, 1)
    for sep in ("\t", ",", ";", "|") if end in (".tsv", ".tab") else (",", ";", "\t", "|"):
        widths = Counter(len(r) for _, r in _csv_rows(head, sep, Read(), ""))
        wide = {w: n for w, n in widths.items() if w > 1}
        if wide:
            w = max(wide, key=lambda w: (wide[w], w))
            share = wide[w] / sum(widths.values())
            if share >= 0.6 and (share, w) > (best[1] + 0.02, 0) or abs(share - best[1]) <= 0.02 and w > best[2]:
                best = (sep, share, w)
    return best[0]


def _heading(rows: list[tuple[int, list[str]]]) -> bool:
    """Whether the first row names the columns."""
    first, rest = [c.strip() for c in rows[0][1]], [r for _, r in rows[1:200]]
    names = [c for c in first if c]
    if any(_key(c) in _KNOWN for c in names):
        return True
    if not rest or len(set(names)) != len(first) or any(len(c) > 40 or re.search(r"[.?!:…]$|^[\d.,%-]+$", c) for c in names):
        return False
    return sum(map(len, names)) / len(first) * 2 < sum(len(c) for r in rest for c in r) / max(1, sum(map(len, rest)))


def _grid(name: str, kind: str, rows: list[tuple[int, list[str]]], out: "Read", header: bool | None = None, about: dict | None = None) -> Table | None:
    """A table from rows of cells."""
    rows = [(no, r) for no, r in rows if any(c.strip() for c in r)]
    if not rows:
        return None
    widths = Counter(len(r) for _, r in rows)
    wide = max(widths, key=lambda w: (widths[w], w))
    while len(rows) > 2 and wide > 1 and sum(1 for c in rows[0][1] if c.strip()) == 1 and header is None:    # a title above the table
        rows.pop(0)
    head = _heading(rows) if header is None else header
    names: list[str] = []
    for i, c in enumerate(rows[0][1] if head else [""] * wide):
        c = re.sub(r"\s+", " ", clean(c)).strip() or f"Column {i + 1}"
        names.append(c if c not in names else f"{c} {i + 1}")
    good = []
    for no, r in rows[1 if head else 0:]:
        if len(r) > len(names):
            if any(c.strip() for c in r[len(names):]):
                hint = " A text with the separator in it has to stand in quotation marks." if kind == "csv" else ""
                out.bad(name, no, f"This row has {len(r)} cells, but there are {len(names)} columns.{hint}", row=True)
                continue
            r = r[:len(names)]
        good.append((no, dict(zip(names, r + [""] * (len(names) - len(r))))))
    return Table(name, kind, good, names, {**(about or {}), "header": head})


def _csv(name: str, text: str, out: "Read", ask: dict, end: str = ".csv", about: dict | None = None) -> Table | None:
    sep = ask.get("separator") or _separator(text, end)
    sep = {"tab": "\t", "\\t": "\t", "comma": ",", "semicolon": ";"}.get(str(sep).lower(), sep)
    if sep and (len(sep) != 1 or sep in '"\n\r'):
        raise ValueError("A separator is one character, such as a comma or a semicolon.")
    text = re.sub(r"\A\s*sep=.\r?\n", "\n", text, flags=re.I).replace("\0", "")
    rows = [*_take(_csv_rows(text, sep or "\x1f", out, name), out)]
    return _grid(name, "csv", rows, out, ask.get("header"), {**(about or {}), "separator": {"\t": "tab"}.get(sep, sep)})


def _take(rows: Iterable, out: "Read") -> Iterator:
    """As many rows as a set may have."""
    for i, r in enumerate(rows):
        if len(out.items) + i >= out.most:
            out.full = True
            return
        yield r


def _tag(el) -> str:
    return el.tag.rpartition("}")[2]


def _at(el, name: str) -> str | None:
    """An attribute, whatever its namespace."""
    return next((v for k, v in el.attrib.items() if k.rpartition("}")[2] == name), None)


class _Office:
    """A .docx or .xlsx file: XML files in a zip."""

    def __init__(self, f: File, what: str):
        head = f.bytes()[:8]
        if head.startswith(b"\xd0\xcf\x11\xe0"):
            raise Bad(f"This {what} file has a password (or is in the old format). Save it without one and add it again.")
        try:
            self.z = zipfile.ZipFile(io.BytesIO(f.bytes()))
        except DAMAGED:
            raise Bad(f"This {what} file is damaged and can't be opened.") from None
        self.what, self.names = what, set(self.z.namelist())

    def open(self, name: str):
        info = self.z.getinfo(name)
        if info.file_size > MOST_BYTES:
            raise Bad(f"This {self.what} file is too big to read.")
        with self.z.open(name) as f:
            if b"<!DOCTYPE" in f.read(2048):            # (Office never writes one; it could be made to fill the memory)
                raise Bad(f"This isn't a {self.what} file as {self.what} writes them.")
        return self.z.open(name)

    def tree(self, name: str):
        try:
            with self.open(name) as f:
                return ElementTree.parse(f).getroot()
        except DAMAGED:
            raise Bad(f"This {self.what} file is damaged and can't be read.") from None

    def links(self, name: str) -> dict[str, str]:
        """What another part of the file is called: {relation id: name}."""
        folder, _, base = name.rpartition("/")
        rels = f"{folder}/_rels/{base}.rels"
        if rels not in self.names:
            return {}
        return {r.get("Id"): (t.lstrip("/") if (t := r.get("Target") or "").startswith("/") else f"{folder}/{t}")
                for r in self.tree(rels)}


def _xlsx(f: File, out: "Read", ask: dict) -> list[Table]:
    x = _Office(f, "Excel")
    book = "xl/workbook.xml"
    if book not in x.names:
        raise Bad("This isn't an Excel file (it has no workbook in it).")
    links = x.links(book)
    root = x.tree(book)
    early = any(_tag(e) == "workbookPr" and e.get("date1904") in ("1", "true") for e in root.iter())
    strings: list[str] = []
    if "xl/sharedStrings.xml" in x.names:
        for si in x.tree("xl/sharedStrings.xml"):
            strings.append(_rich(si))
    dates = _date_styles(x)
    tables = []
    sheets = [(e.get("name") or "", links.get(_at(e, "id") or "", "")) for e in root.iter() if _tag(e) == "sheet" and (e.get("state") or "visible") == "visible"]
    for title, part in sheets:
        if part not in x.names or "worksheets/" not in part:
            continue
        name = f.name if len(sheets) == 1 else f"{f.name}, sheet {title}"
        try:
            with x.open(part) as raw:
                rows = [*_take(_sheet(raw, strings, dates, early), out)]
        except DAMAGED:
            out.bad(name, None, "This sheet is damaged and can't be read.")
            continue
        t = _grid(name, "xlsx", rows, out, ask.get("header"), {"sheet": title})
        if t is not None:
            tables.append(t)
    return tables


def _rich(si) -> str:
    """The text of a cell that may be formatted in parts (without the reading aids of Japanese)."""
    out = []
    for el in si:
        if _tag(el) == "t":
            out.append(el.text or "")
        elif _tag(el) == "r":
            out += [t.text or "" for t in el if _tag(t) == "t"]
    return re.sub(r"_x([0-9A-Fa-f]{4})_", lambda m: chr(int(m[1], 16)), "".join(out))


def _date_styles(x: _Office) -> dict[int, str]:
    """{style: "date" | "time" | "both"} for the cell styles that show a number as one."""
    if "xl/styles.xml" not in x.names:
        return {}
    root, own, out = x.tree("xl/styles.xml"), {}, {}
    for e in root.iter():
        if _tag(e) == "numFmt":
            own[int(e.get("numFmtId") or 0)] = re.sub(r'"[^"]*"|\[[^\]]*\]|\\.', "", e.get("formatCode") or "").lower()
    for e in root:
        if _tag(e) != "cellXfs":
            continue
        for i, xf in enumerate(e):
            n = int(xf.get("numFmtId") or 0)
            code = own.get(n, "yd" if n in (14, 15, 16, 17) else "h" if n in (18, 19, 20, 21, 45, 46, 47) else "ydh" if n == 22 else "")
            day, hour = "y" in code or "d" in code, "h" in code or "s" in code
            if day or hour:
                out[i] = "both" if day and hour else "date" if day else "time"
    return out


def _sheet(raw, strings: list[str], dates: dict[int, str], early: bool) -> Iterator[tuple[int, list[str]]]:
    no = 0
    for _, el in ElementTree.iterparse(raw):
        if _tag(el) != "row":
            continue
        no = int(el.get("r") or no + 1)
        cells: list[str] = []
        for c in el:
            if _tag(c) != "c":
                continue
            ref, col = c.get("r") or "", 0
            for ch in ref:
                if not ch.isalpha():
                    break
                col = col * 26 + ord(ch.upper()) - 64
            col = min(col or len(cells) + 1, 16_384)
            cells += [""] * (col - len(cells))
            kind = c.get("t") or "n"
            v = next((e.text or "" for e in c if _tag(e) == "v"), "")
            if kind == "s":
                v = strings[int(v)] if v else ""
            elif kind == "inlineStr":
                v = next((_rich(e) for e in c if _tag(e) == "is"), "")
            elif kind == "b":
                v = "TRUE" if v == "1" else "FALSE"
            elif kind == "e":
                v = ""                                      # (#REF! and the like)
            elif kind == "n" and v:
                v = _number(v, dates.get(int(c.get("s") or 0)), early)
            cells[col - 1] = v
        el.clear()
        yield no, cells


def _number(v: str, shown: str | None, early: bool) -> str:
    try:
        x = float(v)
    except ValueError:
        return v
    if shown and 0 <= x < 2_958_466:
        day = datetime.datetime(1904, 1, 1) if early else datetime.datetime(1899, 12, 30)
        t = day + datetime.timedelta(seconds=round(x * 86400))
        return t.strftime({"date": "%Y-%m-%d", "time": "%H:%M"}.get(shown, "%Y-%m-%d %H:%M"))
    return str(int(x)) if x == int(x) and abs(x) < 1e15 else f"{x:.15g}"


def _parquet(f: File, out: "Read") -> Table:
    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise Bad(PARQUET) from None
    try:
        pf = pq.ParquetFile(f.path if f.path is not None and not f.packed else io.BytesIO(f.bytes()))
        rows = [*_take(((None, r) for b in pf.iter_batches(1000) for r in b.to_pylist()), out)]
    except Exception as e:  # noqa: BLE001 - pyarrow has errors of its own
        raise Bad(f"This Parquet file can't be read ({str(e).splitlines()[0][:120]}).") from None
    return Table(f.name, "parquet", [(i, r) for i, (_, r) in enumerate(rows, 1)], list(pf.schema_arrow.names))


# ---------------------------------------------------------------------------------------------------- Word, PDF


def _docx(f: File, out: "Read") -> str:
    """A Word document as Markdown: headings, lists and tables are kept, deleted text and comments aren't."""
    x = _Office(f, "Word")
    main = "word/document.xml"
    if main not in x.names:
        root = {r.get("Type", "").rpartition("/")[2]: r.get("Target", "") for r in (x.tree("_rels/.rels") if "_rels/.rels" in x.names else ())}
        main = root.get("officeDocument", "").lstrip("/")
        if main not in x.names:
            raise Bad("This isn't a Word document (there is no text part in it).")
    styles, bullets, listed = {}, {}, {}
    if "word/styles.xml" in x.names:
        for s in x.tree("word/styles.xml"):
            if _tag(s) == "style":
                title = next((_at(e, "val") or "" for e in s if _tag(e) == "name"), "").lower()
                m = re.match(r"heading (\d)", title)
                styles[_at(s, "styleId")] = int(m[1]) if m else 1 if title == "title" else 0
                if (num := next((e for e in s.iter() if _tag(e) == "numPr"), None)) is not None:
                    listed[_at(s, "styleId")] = num
    if "word/numbering.xml" in x.names:
        kinds, root = {}, x.tree("word/numbering.xml")
        for a in root:
            if _tag(a) == "abstractNum":
                kinds[_at(a, "abstractNumId")] = {_at(lv, "ilvl"): next((_at(e, "val") for e in lv if _tag(e) == "numFmt"), "") for lv in a if _tag(lv) == "lvl"}
        for a in root:
            if _tag(a) == "num":
                bullets[_at(a, "numId")] = kinds.get(next((_at(e, "val") for e in a if _tag(e) == "abstractNumId"), None), {})
    count: dict[tuple, int] = {}

    def words(el) -> str:
        got = []
        for e in el:
            t = _tag(e)
            if t in ("del", "moveFrom", "Fallback", "pPr", "rPr", "instrText", "txbxContent"):
                continue
            got.append((e.text or "") if t == "t" else "\t" if t == "tab" else "\n" if t in ("br", "cr") else "-" if t == "noBreakHyphen" else words(e))
        return "".join(got)

    def paragraph(p) -> str:
        text = words(p).strip()
        boxes = [b for b in p.iter() if _tag(b) == "txbxContent"]
        if boxes:                                           # (a text box is written twice, for new and for old versions of Word)
            text = "\n\n".join(filter(None, [text, *block(boxes[0])]))
        if not text:
            return ""
        pr = next((e for e in p if _tag(e) == "pPr"), ())
        style = next((_at(e, "val") for e in pr if _tag(e) == "pStyle"), None)
        if styles.get(style):
            return "#" * min(styles[style], 6) + " " + text.replace("\n", " ")
        num = next((e for e in pr if _tag(e) == "numPr"), listed.get(style))
        if num is not None:
            of = {_tag(e): _at(e, "val") for e in num}
            nid, depth = of.get("numId"), of.get("ilvl") or "0"
            if nid and nid != "0":
                pad = "  " * int(depth)
                if (bullets.get(nid, {}).get(depth) or "bullet") in ("bullet", "none"):
                    return f"{pad}- {text}"
                count[nid, depth] = count.get((nid, depth), 0) + 1
                for k in [k for k in count if k[0] == nid and int(k[1]) > int(depth)]:
                    del count[k]
                return f"{pad}{count[nid, depth]}. {text}"
        return text

    def table(t) -> str:
        rows = []
        for tr in t.iter():
            if _tag(tr) == "tr":
                rows.append([re.sub(r"\s*\n\s*", " ", " ".join(filter(None, block(tc)))).replace("|", "\\|") for tc in tr if _tag(tc) == "tc"])
        rows = [r for r in rows if any(r)]
        if not rows:
            return ""
        wide = max(map(len, rows))
        rows = [r + [""] * (wide - len(r)) for r in rows]
        return "\n".join("| " + " | ".join(r) + " |" for r in [rows[0], ["---"] * wide, *rows[1:]])

    def block(el) -> list[str]:
        got: list[str] = []
        for e in el:
            t = _tag(e)
            if t == "p":
                got.append(paragraph(e))
            elif t == "tbl":
                got.append(table(e))
            elif t in ("sdt", "sdtContent", "ins", "smartTag", "customXml"):
                got += block(e)
        return got
    parts = block(next((e for e in x.tree(main) if _tag(e) == "body"), ()))
    item, text = re.compile(r"\s*(- |\d+\. )"), ""
    for a in filter(None, parts):
        text += ("" if not text else "\n" if item.match(a) and item.match(text.rpartition("\n")[2]) else "\n\n") + a
    return text


# What PDFs write a hyphen at the end of a line and the dots of a list with.
_PRINTED = {0xFFFE: "-", 0xF0B7: "•", 0xF0A7: "•", 0xF0D8: "•", 0xF0FC: "•"}


def _pdf(f: File, out: "Read") -> list[Text]:
    """The text in a PDF, page by page. (Scanned pages have none: those a model that sees has to read, strand_jobs.read_pdfs.)"""
    try:
        import pypdfium2 as pdfium
    except ImportError:
        raise Bad("The part of Periscope that reads PDFs is missing. Install Periscope again.") from None
    try:
        doc = pdfium.PdfDocument(f.bytes())
    except pdfium.PdfiumError as e:
        raise Bad("This PDF has a password. Save it without one and add it again." if "assword" in str(e) else
                  "This PDF is damaged and can't be opened.") from None
    pages, empty = [], []
    try:
        for i in range(len(doc)):
            text = _flow(clean((doc[i].get_textpage().get_text_range() or "").translate(_PRINTED)))
            if text.strip():
                pages.append(Text(f.name, text, i + 1))
            else:
                empty.append(i + 1)
    finally:
        doc.close()
    if empty:
        some = ", ".join(map(str, empty[:12])) + ("…" if len(empty) > 12 else "")
        out.bad(f.name, None, f"There is no text on page{'s' if len(empty) > 1 else ''} {some}: a scan or a picture. Periscope can have such pages "
                              "read by a model that sees pictures (Read with a model).", count=False)
    return pages


def _flow(text: str) -> str:
    """The lines of a printed page as paragraphs again, where it is plain that a line only ended because it was full."""
    lines = [x.rstrip() for x in text.split("\n")]
    full = 0.7 * max(map(len, lines), default=0)
    out = ""
    for a, b in zip(lines, [*lines[1:], ""]):
        out += a
        if a.endswith("-") and len(a) > full and b[:1].islower() and a[-2:-1].isalpha():
            out = out[:-1]
        else:
            out += " " if len(a) > max(full, 30) and (b[:1].islower() or b[:1].isalnum() and a[-1:] in ",;") else "\n"
    return out


# ====================================================================================== what a column means


def _key(name: Any) -> str:
    """A column's name as it is looked up."""
    return re.sub(r"[\s\-_.]+", "_", str(name).strip().lower()).strip("_*:")


QUESTION = ("instruction", "instructions", "prompt", "question", "query", "input", "user", "human", "q", "user_message", "user_prompt", "user_input", "request",
            "problem", "task", "inquiry", "customer", "message", "frage", "fragen", "anweisung", "aufgabe", "eingabe", "anfrage", "pregunta", "instrucción",
            "instruccion", "consigne", "demande", "domanda", "istruzione", "pergunta", "vraag", "вопрос", "问题", "問題", "指令", "質問", "질문")
CONTEXT = ("input", "context", "background", "passage", "reference", "kontext", "contexto", "contexte", "contesto")
CHOSEN = ("chosen", "chosen_response", "preferred", "better", "winner", "accepted", "response_chosen", "chosen_answer")
ANSWER = (*CHOSEN, "completion", "response", "answer", "output", "assistant", "reply", "a", "answers", "responses", "outputs", "target", "solution", "assistant_message",
          "bot", "gpt", "ideal", "expected", "expected_output", "generation", "result", "antwort", "antworten", "ausgabe", "lösung", "loesung", "respuesta", "réponse", "reponse",
          "risposta", "resposta", "antwoord", "ответ", "回答", "答案", "答え", "답변")
REJECTED = ("rejected", "rejected_response", "worse", "loser", "dispreferred", "response_rejected", "rejected_answer", "non_preferred", "bad")
SYSTEM = ("system", "system_prompt", "system_message", "system_instruction")
TEXT = ("text", "content", "document", "body", "article", "markdown", "code", "story", "chapter", "page_content", "passage", "inhalt", "texto", "texte", "testo", "文本")
TALK = ("messages", "conversations", "conversation", "chat", "dialog", "dialogue", "chat_messages", "turns", "message_list")
LABEL = ("label", "category", "class", "sentiment", "topic", "tag", "kategorie", "intent")
_KNOWN = {*QUESTION, *CONTEXT, *ANSWER, *REJECTED, *SYSTEM, *TEXT, *TALK, *LABEL}


@dataclass
class Shape:
    """How a row becomes an example: which column is what."""
    format: str
    mapping: dict[str, Any]
    guessed: str = ""            # in words, when the names didn't say it


def _parsed(v):
    """A conversation that was put in one cell as text."""
    if isinstance(v, str) and v.lstrip()[:1] == "[":
        try:
            return _loads(v.strip())
        except ValueError:
            return v
    return v


def _is_talk(v, name: str = "") -> bool:
    v, named = _parsed(v), name in TALK or name == "history"
    if not isinstance(v, list) or not v:
        return False
    if all(isinstance(m, dict) for m in v):
        return any(_who(m) for m in v[:3]) or named and any(set(map(_key, m)) & set(ROLE) for m in v[:2])
    pairs = all(isinstance(m, (list, tuple)) and len(m) == 2 and all(isinstance(t, str) for t in m) for m in v)
    return pairs and (named or all(len(m[0]) < 12 and _role(m[0]) for m in v[:9])) or named and all(isinstance(m, str) for m in v) and len(v) > 1


def _talk(row: dict) -> str | None:
    """The column that holds a whole conversation."""
    by = {_key(k): k for k in row}
    return next((by[n] for n in (*TALK, "data") if n in by and _is_talk(row[by[n]], "" if n == "data" else n)), None)


def shape_of(columns: list[str], rows: list[dict]) -> Shape | None:
    """What these columns are, by their names; when those say nothing, by what is in them."""
    by: dict[str, str] = {}
    for c in columns:
        by.setdefault(_key(c), c)

    def pick(names, *taken):
        return next((by[n] for n in names if n in by and by[n] not in taken), None)

    def some(c) -> bool:
        return any(_say(r.get(c)) for r in rows)
    system = pick(SYSTEM)
    more = {"system": system} if system else {}
    rejected = pick(REJECTED)
    chosen = pick(CHOSEN) or pick(ANSWER)
    if rejected and chosen:
        q = pick(QUESTION)
        return Shape("preference", {**({"question": q} if q else {}), "answer": chosen, "rejected": rejected, **more})
    talk = next((t for r in rows if (t := _talk(r))), None)
    if talk:
        first = next((v for r in rows if _is_talk(v := _parsed(r.get(talk)), _key(talk))), [""])[0]
        return Shape("sharegpt" if isinstance(first, dict) and "from" in first else "messages", {"messages": talk, **more})
    answer = pick(ANSWER)
    if answer and not some(answer) and (other := pick(ANSWER, answer)):
        answer = other
    question = pick(QUESTION, answer)
    if question and answer:
        context = pick(CONTEXT, question, answer)
        kind = "alpaca" if _key(question).startswith("instruction") and _key(answer) in ("output", "response") else "qa"
        history = {"history": by["history"]} if "history" in by else {}
        return Shape(kind, {"question": question, **({"context": context} if context else {}), "answer": answer, **more, **history})
    text = pick(TEXT, answer, question)
    if text and not answer:
        label = pick(LABEL)
        if label and any(isinstance(r.get(label), str) and re.search(r"[^\W\d]", r[label]) for r in rows):
            return Shape("qa", {"question": text, "answer": label}, f"“{text}” is taken as what is asked and “{label}” as the answer.")
        return Shape("text", {"text": text})
    words = _wordy(columns, rows)
    if text and answer:
        return Shape("qa", {"question": text, "answer": answer, **more}, f"“{text}” is taken as what is asked and “{answer}” as the answer.")
    if (question or answer) and (rest := [c for c in words if c not in (question, answer, system)]):
        q, a = (question, max(rest, key=words.get)) if question else (rest[0], answer)
        return Shape("qa", {"question": q, "answer": a, **more}, f"“{q}” is taken as what is asked and “{a}” as the answer.")
    if question or answer:
        return Shape("text", {"text": question or answer}, f"There is no second column with an answer, so “{question or answer}” is learned as plain text.")
    if len(words) == 1 or len(columns) == 1 and columns:
        only = next(iter(words), columns[0])
        return Shape("text", {"text": only}, f"“{only}” is learned as plain text." if len(columns) > 1 else "")
    if len(words) < 2:
        return None
    if len(words) == 2:
        q, a = words
    else:
        a = max(words, key=words.get)
        q = max((c for c in words if c != a), key=lambda c: (list(words).index(c) < list(words).index(a), words[c]))
    return Shape("qa", {"question": q, "answer": a}, f"“{q}” is taken as what is asked and “{a}” as the answer.")


def _wordy(columns: list[str], rows: list[dict]) -> dict[str, float]:
    """The columns that hold words, with the usual length of what is in them (not numbers, dates, links or ids)."""
    out = {}
    for c in columns:
        vals = [v for r in rows if (v := _say(r.get(c)))]
        plain = [v for v in vals if re.search(r"[^\W\d_]{2}", v) and not re.fullmatch(r"\S*\d\S*|https?://\S+|[0-9a-fA-F-]{8,}|\S+@\S+", v)]
        if vals and len(plain) >= 0.6 * len(vals) and len(vals) >= 0.3 * len(rows):
            out[c] = sum(map(len, vals)) / len(vals)
    return out


def _asked_shape(mapping: dict) -> Shape:
    """The shape a person asked for: {role: column} (or several columns, put together)."""
    m = {}
    for role, col in (mapping or {}).items():
        if role not in ROLES:
            raise ValueError(f"A column can be {', '.join(ROLES)}, not {role!r}.")
        cols = [c for c in (col if isinstance(col, list) else [col]) if c not in (None, "")]
        if cols:
            m[role] = cols if len(cols) > 1 else cols[0]
    if not m:
        raise ValueError("Say which column is what.")
    if "messages" in m:
        return Shape("messages", m)
    if "text" in m and "answer" not in m:
        return Shape("text", {"text": m["text"]})
    if "answer" not in m or "question" not in m and "rejected" not in m:
        raise ValueError(f"Say which column holds the {'question' if 'answer' in m else 'answer'} too, or choose one as text to learn as it is.")
    return Shape("preference" if "rejected" in m else "qa", m)


# ====================================================================================== a row as an example


def _say(v, first: bool = False) -> str:
    """Any value as text. first: of several, the first (an answer given in several ways is learned in one)."""
    if v is None:
        return ""
    if isinstance(v, str):
        return clean(v).strip()
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return "" if v != v else str(int(v)) if v == int(v) and abs(v) < 1e15 else f"{v:.15g}"
    if isinstance(v, (list, tuple)) and all(isinstance(x, str) for x in v):
        got = [t for x in v if (t := _say(x))]
        return (got[0] if first else "\n".join(got)) if got else ""
    if isinstance(v, dict):
        for k in ("text", "content", "value"):
            if k in v and len(v) <= 3:
                return _say(v[k], first)
    if isinstance(v, (dict, list)):
        return clean(json.dumps(v, ensure_ascii=False, default=str)) if v else ""
    return str(v)


ROLE = {**dict.fromkeys(("user", "human", "customer", "prompter", "question", "q", "prompt", "instruction", "input", "query", "nutzer", "client", "frage"), "user"),
        **dict.fromkeys(("assistant", "gpt", "bot", "model", "ai", "agent", "answer", "a", "response", "completion", "output", "chatbot",
                         "support", "assistent", "antwort"), "assistant"),
        **dict.fromkeys(("system", "developer"), "system"),
        **dict.fromkeys(("tool", "function", "observation", "ipython", "tool_response", "tool_result", "function_response", "environment"), "tool"),
        **dict.fromkeys(("function_call", "tool_call", "function-call", "tool_calls"), "call")}


def _who(m: dict) -> str | None:
    """Who said this message."""
    for k in ("role", "from", "speaker", "sender", "author"):
        v = m.get(k)
        if isinstance(v, dict):
            v = v.get("role") or v.get("name")
        if isinstance(v, str) and v.strip():
            return v.strip()
    return None


def _role(name: str) -> str | None:
    return ROLE.get(_key(name)) or ROLE.get(re.sub(r"[_\d]+$", "", _key(name)))


def _call(c) -> str:
    """A call of a tool, written as captures from Vision write it (strands.flatten_message)."""
    c = c.get("function") if isinstance(c, dict) and isinstance(c.get("function"), dict) else c
    if not isinstance(c, dict):
        return f"[calls {c}]"
    args = c.get("arguments", c.get("input", c.get("parameters", "")))
    return f"[calls {c.get('name') or 'a tool'}({args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)})]"


def _content(v, notes: Counter) -> tuple[str, list[str], list[tuple]]:
    """(what a message says, the tools it calls, [(id of the call, what the tool answered)…]) of content that can come in parts."""
    if not isinstance(v, list):
        return _say(v), [], []
    said, calls, results = [], [], []
    for p in v:
        if not isinstance(p, dict):
            said.append(_say(p))
            continue
        kind = str(p.get("type") or ("text" if "text" in p else "")).lower()
        if "image" in kind or "audio" in kind or "video" in kind or kind == "file":
            notes["picture"] += 1
        elif kind in ("thinking", "reasoning", "redacted_thinking"):
            notes["thought"] += 1
        elif kind == "tool_use":
            calls.append(_call(p))
        elif kind == "tool_result":
            results.append((p.get("tool_use_id"), _content(p.get("content"), notes)[0]))
        else:
            said.append(_say(p.get("text") if "text" in p else p.get("content", p)))
    return "\n".join(filter(None, said)), calls, results


def talk(messages, notes: Counter, system: str | None = None) -> tuple[str | None, list[list[str]], list[int]]:
    """(instructions, [[role, text], …], places of answers that aren't taught) of a conversation in any of the usual forms. It starts
    with a question and ends with an answer; what one side says in several messages is one turn, as models are used to it."""
    said: list[tuple[str, str, bool]] = []            # (who, text, taught)
    messages = _parsed(messages)
    if not isinstance(messages, list):
        raise Bad("There is no conversation in this row.")
    tools = {c["id"]: c.get("name") or (c.get("function") or {}).get("name") for m in messages if isinstance(m, dict)
             for v in (m.get("tool_calls"), m.get("content")) if isinstance(v, list) for c in v if isinstance(c, dict) and isinstance(c.get("id"), str)}
    names = {n: _role(n) for m in messages if isinstance(m, dict) and (n := _who(m))}
    if len(new := [n for n, r in names.items() if r is None]) == 1:      # one name of its own: whoever is missing
        there = set(names.values())
        names[new[0]] = "assistant" if "user" in there and "assistant" not in there else "user" if "assistant" in there and "user" not in there else None
    by_role = all(isinstance(m[0], str) and len(m[0]) < 12 and ROLE.get(_key(m[0])) for m in messages if isinstance(m, (list, tuple)) and len(m) == 2)
    for i, m in enumerate(messages):
        if isinstance(m, str):
            said.append(("user" if i % 2 == 0 else "assistant", _say(m), True))
            continue
        if isinstance(m, (list, tuple)):
            if len(m) != 2:
                raise Bad(f"Message {i + 1} isn't one Periscope understands.")
            if by_role:
                said.append((ROLE[_key(m[0])], _say(m[1]), True))
            else:
                said += [("user", _say(m[0]), True), ("assistant", _say(m[1]), True)]
            continue
        if not isinstance(m, dict):
            if m is None:
                continue
            raise Bad(f"Message {i + 1} isn't one Periscope understands.")
        name = _who(m)
        if name is None:                              # {"user": "…", "assistant": "…"}
            both = [(r, _say(v), True) for k, v in m.items() if (r := ROLE.get(_key(k))) in ("system", "user", "assistant") and _say(v)]
            if not both:
                raise Bad(f"Message {i + 1} doesn't say who wrote it.")
            said += sorted(both, key=lambda x: ("system", "user", "assistant").index(x[0]))
            continue
        role = names[name]
        if role is None:
            raise Bad(f"Message {i + 1} is by “{name[:40]}”. Periscope knows user and assistant (or human and gpt), system and tool.")
        text, calls, results = _content(next((m[k] for k in ("content", "value", "text", "message") if m.get(k) not in (None, "")), ""), notes)
        said += [("tool", f"[result of {tools.get(i) or 'a tool'}]\n{r}", True) for i, r in results]
        if role == "tool":
            said.append(("tool", f"[result of {_say(m.get('name')) or tools.get(m.get('tool_call_id')) or 'a tool'}]\n{text}", True))
        elif role == "assistant" or role == "call":
            more = m.get("tool_calls") or m.get("function_call") or []
            calls += [_call(c) for c in (_parsed(more) if isinstance(_parsed(more), list) else [more])]
            if role == "call":
                calls, text = [text if text.startswith("[calls ") else f"[calls {text}]"], ""
            if any(m.get(k) for k in ("reasoning_content", "reasoning", "thinking")):
                notes["thought"] += 1
            notes["call"] += bool(calls)
            said.append(("assistant", "\n".join(filter(None, [text, *calls])), not calls and m.get("weight") != 0))
        elif text or not results:
            said.append((role, text, True))
    return _in_order(said, notes, system)


def _in_order(said: list[tuple[str, str, bool]], notes: Counter, system: str | None) -> tuple[str | None, list[list[str]], list[int]]:
    turns: list[list] = []
    empty = early = False
    late = ""                                         # instructions that came in the middle, for the next question
    for role, text, taught in said:
        if role == "system":
            if not text:
                pass
            elif not turns:
                system = f"{system}\n\n{text}" if system and system != text else text
            else:
                notes["late"] += 1
                late = f"{late}\n\n{text}" if late else text
            continue
        if role in ("user", "tool"):
            text, late = "\n\n".join(filter(None, [late, text])), ""
            if turns and turns[-1][0] == "user":
                turns[-1][1] = "\n\n".join(filter(None, [turns[-1][1], text]))
            else:
                turns.append(["user", text, True])
            continue
        if not turns:
            early = early or bool(text)
            continue
        if late:
            if turns[-1][0] == "user":
                turns[-1][1] = "\n\n".join(filter(None, [turns[-1][1], late]))
            late = ""
        if turns[-1][0] == "assistant":
            turns[-1][1] = "\n\n".join(filter(None, [turns[-1][1], text]))
            turns[-1][2] = turns[-1][2] and taught
        elif text and turns[-1][1]:
            turns.append(["assistant", text, taught])
        else:                                         # an empty answer teaches silence, and one to nothing nothing: both go
            empty = True
            notes["empty"] += 1
            turns.pop()
    if turns and turns[-1][0] == "user":
        notes["open"] += any(t[0] == "assistant" for t in turns)
        turns.pop()
    if not turns:
        raise Bad("The answer is empty." if empty else "There is no question before the answer." if early else
                  "There is no answer in this conversation." if said else "There is nothing in this conversation.")
    notes["first"] += early
    return system or None, [[r, t] for r, t, _ in turns], [i for i, (r, _, ok) in enumerate(turns) if r == "assistant" and not ok]


def _chat(system, turns, source, rejected=None, skip=()) -> dict:
    return {"kind": "chat", "system": system or None, "turns": turns, "rejected": rejected or None, "weight": 1.0, "source": source,
            **({"skip": list(skip)} if skip else {})}


def _doc(text: str, source: str) -> dict:
    return {"kind": "doc", "text": text, "source": source}


def _column(row: dict, col, first: bool = False) -> str:
    if isinstance(col, list):
        return "\n\n".join(filter(None, (_say(row.get(c)) for c in col)))
    return _say(row.get(col), first)


def item_of(row, shape: Shape, source: str, notes: Counter) -> dict:
    """The row as part of a set, or Bad with the reason it can't be."""
    m = shape.mapping
    get = lambda role, first=False: _column(row, m[role], first) if role in m else ""  # noqa: E731
    system = get("system") or None
    if "messages" in m:
        system, turns, skip = talk(row.get(m["messages"]), notes, system)
        if skip and len(skip) == sum(r == "assistant" for r, _ in turns):
            raise Bad("Every answer here only calls a tool. Each kind of model writes such calls in its own way, so they aren't taught.")
        return _chat(system, turns, source, skip=skip)
    if "text" in m and "answer" not in m:
        text = get("text")
        if not text:
            raise Bad("There is no text in this row.")
        spoken = transcript(text)
        if spoken:
            notes["transcript"] += 1
            system, turns, skip = talk(spoken, notes)
            return _chat(system, turns, source, skip=skip)
        return _doc(text, source)
    if m.get("rejected"):
        return _preference(row, m, system, source, notes)
    if (label := next((row[k] for k in row if _key(k) == "label" and isinstance(row[k], bool)), None)) is False and "answer" in m:
        raise Bad("This answer is marked as a bad one, and there is no better one next to it.")
    asked, answer = row.get(m["question"]) if isinstance(m["question"], str) else None, get("answer", True)
    turns: list[list[str]] = []
    if _is_talk(asked):                               # (the question can be a conversation up to here)
        if not answer:
            raise Bad("The answer is empty.")
        system, turns, skip = talk([*_parsed(asked), {"role": "assistant", "content": answer}], notes, system)
        return _chat(system, turns, source, skip=[i for i in range(len(turns) - 1) if turns[i][0] == "assistant"])
    question = get("question")
    if "history" in m and _is_talk(row.get(m["history"]), "history"):
        _, turns, _ = talk(row[m["history"]], notes)
    if not answer:
        raise Bad("The answer is empty." if question else "This row is empty.")
    extra = get("context")
    if not question and not extra:
        if turns or m["question"] and _key(m["question"]) != "prompt":
            raise Bad("There is no question in this row.")
        return _doc(answer, source)                   # an empty prompt: text to go on with, from nothing
    return _chat(system, [*turns, ["user", "\n\n".join(filter(None, [question, extra]))], ["assistant", answer]], source)


def _preference(row: dict, m: dict, system, source: str, notes: Counter) -> dict:
    good, bad = _parsed(row.get(m["answer"])), _parsed(row.get(m["rejected"]))
    asked = _parsed(row.get(m["question"])) if isinstance(m.get("question"), str) else _column(row, m["question"]) if m.get("question") else None
    if isinstance(good, str) and not _say(asked):     # "Human: … Assistant: …", both times the whole conversation
        good, bad = transcript(good) or good, transcript(bad) if isinstance(bad, str) else bad
    before = _parsed(asked) if _is_talk(asked) else [{"role": "user", "content": _say(asked)}] if _say(asked) else []

    def whole(v):
        if not _is_talk(v):
            return [*before, {"role": "assistant", "content": _say(v, True)}]
        starts = isinstance(v[0], dict) and ROLE.get(_key(_who(v[0]) or "")) in ("user", "system")
        return v if starts or not before else [*before, *v]
    if not (_say(good) if not isinstance(good, list) else good):
        raise Bad("The better answer is empty.")
    system, turns, _ = talk(whole(good), notes, system)
    worse = None
    if _say(bad):
        try:
            worse = talk(whole(bad), Counter(), None)[1][-1][1]
        except Bad:
            pass
    if worse == turns[-1][1]:
        notes["same"] += 1
        worse = None
    elif worse is None:
        notes["unpaired"] += 1
    return _chat(system, turns, source, worse, [i for i in range(len(turns) - 1) if turns[i][0] == "assistant"])


# ---------------------------------------------------------------------------------------------------- conversations written out as text


_TEMPLATES = (       # as models' own formats write them: (who, what) each time
    re.compile(r"<\|im_start\|>\s*(\w+)\s*\n(.*?)(?:<\|im_end\|>|\Z)", re.S),
    re.compile(r"<start_of_turn>\s*(\w+)\s*\n(.*?)(?:<end_of_turn>|\Z)", re.S),
    re.compile(r"<\|start_header_id\|>\s*(\w+)\s*<\|end_header_id\|>\s*(.*?)(?:<\|eot_id\|>|<\|end_of_text\|>|\Z)", re.S),
    re.compile(r"<\|(user|assistant|system)\|>\s*(.*?)(?=<\|(?:user|assistant|system|end|endoftext)\|>|</s>|\Z)", re.S))
_INST = re.compile(r"(?:<s>)?\s*\[INST\]\s*(?:<<SYS>>\s*(.*?)\s*<</SYS>>)?(.*?)\[/INST\](.*?)(?=</s>|<s>|\[INST\]|\Z)", re.S)
_ASK = r"Q|F|Question|Prompt|Instruction|Human|User|Frage|Pregunta|Domanda|Pergunta|Vraag|Вопрос|问|問|问题|質問"
_TELL = r"A|R|Answer|Response|Completion|Output|Assistant|AI|Bot|GPT|Antwort|Respuesta|Réponse|Risposta|Resposta|Antwoord|Ответ|答|回答|答案"
_HEADS = re.compile(rf"^[ \t]*(?:[-*>][ \t]+|\d+[.)][ \t]+)?(#{{0,6}})[ \t]*\**(?:({_ASK})|({_TELL})|(Input|System|Context))[ \t]*#?\d*[ \t]*\**(?:[:：][ \t]*\**|(?=\n))[ \t]*",
                    re.I | re.M)
_INLINE = re.compile(rf"(?<=[^\n#])[ \t]*(?=###[ \t]*(?:{_ASK}|{_TELL}|Input|System):)")       # "### Human: Hi### Assistant: Hello"
_CHATTY = {"human", "user", "assistant", "ai", "bot", "gpt", "system"}
_STOCK = "below is an instruction that describes a task"


def transcript(text: str) -> list[dict] | None:
    """The messages of a conversation that is written out in one text ("### Human: … ### Assistant: …", "User: …", a model's own chat
    format), or None when it is just text."""
    if not isinstance(text, str):
        return None
    if "<|" in text or "<start_of_turn>" in text:
        for form in _TEMPLATES:
            got = [{"role": r, "content": t} for r, t in form.findall(text) if ROLE.get(r.lower())]
            if any(ROLE[m["role"].lower()] == "assistant" and m["content"].strip() for m in got):
                return got
    if "[INST]" in text:
        out = []
        for system, q, a in _INST.findall(text):
            out += [{"role": "system", "content": system}] * bool(system) + [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
        return out or None
    parts = _spoken(text)
    if not any(p[0] == "assistant" for p in parts):
        return None
    before = text[:parts[0][2]].strip()
    if before and not before.lower().startswith(_STOCK):
        if len(before) > 600 or parts[0][0] != "user":
            return None
        parts.insert(0, ("system", before, 0, False))
    return [{"role": p[0], "content": p[1]} for p in parts] if parts[0][0] != "assistant" else None


def _spoken(text: str) -> list[tuple[str, str, int, bool]]:
    """[(role, what is said, where it starts, whether it only adds to what was said before)…] of "Q: …" and "A: …" and all their like."""
    text = _INLINE.sub("\n", text) if "###" in text else text
    heads = [m for m in _HEADS.finditer(text) if len(m[2] or m[3] or m[4]) > 1 or m[0].rstrip("* \t")[-1:] in ":："]
    if not any(m[2] for m in heads) or not any(m[3] for m in heads):
        return []
    if {x.upper() for m in heads if len(x := m[2] or m[3] or "") == 1 and x.isascii()} not in (set(), {"Q", "A"}, {"Q", "R"}, {"F", "A"}):
        return []
    marked = bool(next(m for m in heads if m[2] or m[3])[1])           # with "###" before one of them, it is before all of them
    heads = [m for m in heads if bool(m[1]) == marked]
    out = []
    for m, n in zip(heads, [*heads[1:], None]):
        role = "user" if m[2] else "assistant" if m[3] else "system" if m[4].lower() == "system" else "user"
        said = text[m.end():n.start() if n else len(text)].strip()
        if "**" in m[0] and said.count("**") % 2:      # **Q: all of it in bold?**
            said = said.replace("**", "", 1)
        out.append((role, said, m.start(), bool(m[4])))
    return out


def questions_in(text: str) -> tuple[list[tuple[int, dict]], str] | None:
    """The examples in a text full of "Q: … A: …", with their lines, and what kind of thing that is; None if it isn't one. Questions
    and answers stand each for themselves; what User and Assistant say to each other is one conversation, until a line of dashes."""
    text = text.strip("\n")
    parts = _spoken(text)
    if not parts or parts[0][0] == "assistant" or not any(p[1] for p in parts if p[0] == "assistant"):
        return None
    before = text[:parts[0][2]].strip()
    answered = sum(1 for a, b in zip(parts, parts[1:]) if a[0] == "user" and b[0] == "assistant")
    if not answered or len(before) > 0.2 * len(text) and len(before) > 200:
        return None
    word = _HEADS.search(text, parts[0][2])
    chatty = (word[2] or word[3] or word[4]).lower() in _CHATTY
    if chatty:
        out, at = [], 0
        for piece in re.split(r"(\n[ \t]*(?:-{3,}|={3,}|\*{3,})[ \t]*(?=\n|$))", text):
            if piece.strip() and transcript(piece.strip()):
                out.append((text.count("\n", 0, at + len(piece) - len(piece.lstrip())) + 1, {"messages": transcript(piece.strip())}))
            at += len(piece)
        return (out, "transcript") if out else None
    out = []
    for i, (role, said, at, _) in enumerate(parts):
        if role != "user" or parts[i][3] and i:
            continue
        j = i + 1
        while j < len(parts) and parts[j][0] == "user" and parts[j][3]:        # (### Instruction, then its ### Input)
            said, j = "\n\n".join(filter(None, [said, parts[j][1]])), j + 1
        a = parts[j][1] if j < len(parts) and parts[j][0] == "assistant" else ""
        out.append((text.count("\n", 0, at) + 1, {"question": said, "answer": re.sub(r"\n+[ \t]*[-=*]{3,}[ \t]*\Z", "", a)}))
    return out, "qa"


# ---------------------------------------------------------------------------------------------------- exported chat histories


def _history(v) -> list[dict] | None:
    """The messages of one conversation in the archive a chat service sends: a list with a sender each, or a tree of messages of which
    the last branch is what was shown."""
    if isinstance(v.get("chat_messages"), list):
        return [{"role": m.get("sender"), "content": m.get("content") or m.get("text")} for m in v["chat_messages"] if isinstance(m, dict)]
    tree = v.get("mapping")
    if not isinstance(tree, dict) or not all(isinstance(n, dict) and "message" in n for n in tree.values()):
        return None
    at = v.get("current_node")
    if at not in tree:
        at = next((k for k in reversed(tree) if not tree[k].get("children")), None)
    out, seen = [], set()
    while at in tree and at not in seen:
        seen.add(at)
        m = tree[at].get("message") or {}
        c = m.get("content") or {}
        said = [p for p in c.get("parts") or [] if isinstance(p, str)] if isinstance(c, dict) else [c]
        hidden = (m.get("metadata") or {}).get("is_visually_hidden_from_conversation")
        if said and any(x.strip() for x in said) and not hidden and (m.get("author") or {}).get("role") in ("user", "assistant") \
                and (c.get("content_type") if isinstance(c, dict) else "text") in ("text", "multimodal_text", None):
            out.append({"role": m["author"]["role"], "content": "\n".join(said)})
        at = tree[at].get("parent")
    return out[::-1]


def _episodes(eps: list[dict], name: str) -> list[dict]:
    """Vision's captures as rows of a set: what was accepted, and what was corrected as the worse answer to the same question."""
    out = []
    for ex in st.examples_from_episodes(eps):
        def one(system, turns, rejected=None):
            turns = [*map(list, turns), ["assistant", ex["target"]]]
            return {**_chat(system, turns, f"{name}: {ex['source']}", rejected, [i for i in range(len(turns) - 1) if turns[i][0] == "assistant"]), "weight": ex["weight"]}
        out.append(one(ex["system"], ex["turns"]))
        if ex.get("pair"):
            out.append(one(ex["pair"]["system"], ex["pair"]["turns"], ex["pair"]["rejected"]))
    return out


# ====================================================================================== long texts


def about_tokens(text: str) -> int:
    """How many tokens a text has, roughly: about four letters of English, one or two of Chinese, less of code and numbers."""
    return len(text.encode("utf-8", "replace")) * 10 // 36 + 1


_CUTS = (re.compile(r"\n[ \t]*\n+"), re.compile(r"\n"), re.compile(r"(?<=[.!?…])[\"'”’)\]]*\s+|(?<=[。！？])"), re.compile(r"\s+"))
_HEADLINE = re.compile(r"#{1,6} \S[^\n]*\s*\Z|\*\*[^\n]{1,80}\*\*\s*\Z")


def cut(text: str, room: int = MAX_LEN - 4, size=about_tokens) -> list[str]:
    """The text in pieces of at most `room` tokens, cut where a reader would pause: between paragraphs, else lines, sentences, words.
    A heading stays with what comes after it."""
    text = text.strip()
    if not text:
        return []
    if size(text) <= room:
        return [text]
    return [p for p in (x.strip() for x in _pack(text, room, size, 0)) if p]


def _pack(text: str, room: int, size, depth: int) -> list[str]:
    if depth == len(_CUTS):                           # one endless word
        n = max(1, len(text) * room // (size(text) + 1))
        return [text[i:i + n] for i in range(0, len(text), n)]
    units, at = [], 0
    for m in _CUTS[depth].finditer(text):             # each with the gap that follows it
        if m.end() > at:
            units.append(text[at:m.end()])
            at = m.end()
    units.append(text[at:])
    out, now, used = [], "", 0
    for u in filter(None, units):
        n = size(u)
        if now and used + n > room:
            head = None
            if depth == 0:                            # a heading at the end goes with what follows
                cut_ = now.rstrip().rfind("\n\n") + 1
                last = now[cut_:]
                if _HEADLINE.fullmatch(last.strip()) and now[:cut_].strip():
                    now, head = now[:cut_], last
            out.append(now)
            now, used = (head or ""), size(head) if head else 0
        if n > room:
            *more, rest = _pack(now + u, room, size, depth + 1)
            out += more
            now, used = rest, size(rest)
        else:
            now, used = now + u, used + n
    return [*out, now] if now.strip() else out


# ====================================================================================== reading


class Read:
    """What came of reading someone's data: the rows of a set, and everything there is to say about them."""

    def __init__(self, most: int = MOST_ROWS, tok=None, arch: str = "", max_len: int = MAX_LEN):
        self.items: list[dict] = []
        self.problems: list[dict] = []
        self.files: list[dict] = []
        self.warnings: list[str] = []
        self.tables: list[tuple[Table, Shape | None]] = []
        self.notes: Counter = Counter()
        self.rows = self.skipped = self.duplicates = self.unlisted = 0
        self.most, self.full = most, False
        self.tok, self.arch, self.max_len = tok, arch, max_len
        self._seen: set[bytes] = set()
        self._measured: dict | None = None

    def bad(self, file: str, line: int | None, why: str, count: bool = True, row: bool = False) -> None:
        """Something can't be used. count: a row (or a file) is lost by it; row: one that couldn't even be read, so nobody has counted it yet."""
        self.skipped += count
        self.rows += row
        if len(self.problems) < PROBLEMS:
            self.problems.append({"file": clean(file), "line": line, "why": clean(why)})
        else:
            self.unlisted += 1

    def warn(self, text: str) -> None:
        text = clean(text)
        if text not in self.warnings:
            self.warnings.append(text)

    def add(self, item: dict) -> None:
        said = json.dumps([item.get(k) for k in ("system", "turns", "rejected", "text", "q", "a")])
        if "\\ud" in said:                           # an emoji, or half of one: that can't be written to a file or sent
            item = _whole(item)
        same = hashlib.blake2b(said.encode(), digest_size=12).digest()
        if same in self._seen:
            self.duplicates += 1
            return
        self._seen.add(same)
        self.items.append(item)

    # ------------------------------------------------------------------------------------------------ files

    def file(self, f: File, ask: dict) -> None:
        before = len(self.items), self.skipped, self.rows
        about: dict = {}
        try:
            if f.end in INSTEAD:
                raise Bad(INSTEAD[f.end])
            about = self._file(f, ask)
        except Bad as e:
            self.bad(f.name, None, str(e))
        except OSError as e:
            self.bad(f.name, None, f"This file can't be read ({e.strerror or 'damaged'}).")
        except (EOFError, MemoryError, RecursionError, zlib.error):
            self.bad(f.name, None, "This file is damaged and can't be read.")
        self.files.append({"file": f.name, "format": about.pop("format", "none"), "rows": self.rows - before[2], "used": len(self.items) - before[0],
                           "skipped": self.skipped - before[1], **about})

    def _file(self, f: File, ask: dict) -> dict:
        if f.end in JSON_ENDS:
            return self._json(f, *_lines(f, ask.get("encoding")), ask)
        if f.end in (".xlsx", ".xlsm"):
            return self._tables(_xlsx(f, self, ask), ask)
        if f.end == ".parquet":
            return self._tables([_parquet(f, self)], ask)
        if f.end == ".pdf":
            return self._texts(_pdf(f, self), "document")
        if f.end in (".docx", ".docm"):
            text = _docx(f, self)
            if not text.strip():
                raise Bad("There is no text in this document.")
            return self._plain(f.name, text, ask, sniff=False)
        data = f.bytes()
        if f.end not in (*TABLE_ENDS, *TEXT_ENDS, *CODE_ENDS) and data[:4096].count(0) and not data.startswith((b"\xff\xfe", b"\xfe\xff")):
            raise Bad("Periscope doesn't read this kind of file. It reads JSONL, JSON, CSV, Excel, text, Markdown, Word and PDF files.")
        text, enc = decode(data, ask.get("encoding"))
        about = {"encoding": _NAMES.get(enc, enc)}
        if f.end in TABLE_ENDS:
            t = _csv(f.name, text, self, ask, f.end, about)
            if t is None:
                raise Bad("This file is empty.")
            return self._tables([t], ask)
        if f.end in CODE_ENDS:
            return {**self._texts([Text(f.name, text)], "document"), **about}
        return {**self._plain(f.name, text, ask), **about}

    def _json(self, f: File | None, lines, about: dict, ask: dict, name: str = "") -> dict:
        name = f.name if f else name
        rows, eps, saved = [], [], []
        try:
            values = _json_rows(lines, self, name)
            start = [*itertools.islice(values, 2)]
            for no, v in itertools.chain(start, values):
                for r in _unwrap(v) if len(start) == 1 else [v]:
                    if isinstance(r, dict) and str(r.get("format", "")).startswith("periscope.trace/"):
                        eps.append(r)
                    elif isinstance(r, dict) and r.get("kind") in ("chat", "doc", "qa") and isinstance(r.get("turns", r.get("text", r.get("q"))), (list, str)):
                        saved.append((no, r))
                    else:
                        if isinstance(r, dict) and any(map(_ODD.search, r)):
                            r = {clean(k): x for k, x in r.items()}
                        rows.append((no, r))
                    if len(rows) + len(self.items) >= self.most:
                        self.full = True
                        break
                if self.full:
                    break
        except RecursionError:
            raise Bad("This JSON is nested too deeply to be data.") from None
        about = {"encoding": _NAMES.get(about["encoding"], about["encoding"])}
        if not rows and not eps and not saved:
            if not self.problems or self.problems[-1]["file"] != name:
                raise Bad("This file is empty.")
            return about
        if eps:
            self.rows += len(eps)
            for it in _episodes([e for e in eps if e.get("response") is not None], name):
                self.add(it)
            if not self.items:
                self.warn("None of the answers in these chats was accepted, so there is nothing to learn from.")
        for no, r in saved:
            self.rows += 1
            try:
                self.add(typed(r, r.get("source") or f"{name}:{no}"))
            except Bad as e:
                self.bad(name, no, str(e))
        if not rows:
            return {"format": "capture" if eps else "set", **about}
        named: dict[str, None] = {}
        for _, r in rows[:1000]:
            if isinstance(r, dict):
                named.update(dict.fromkeys(map(str, r)))
        return {**self._tables([Table(name, "json", rows, list(named), about)], ask), **about}

    def _plain(self, name: str, text: str, ask: dict, sniff: bool = True) -> dict:
        """Text that may be a table, JSON or questions and answers all the same."""
        head = text.lstrip()[:2000]
        if sniff and (head[:1] == "{" and '"' in head or re.match(r"\[\s*[\[{\"']", head)):
            trial = Read(self.most)
            rows = [*_json_rows(enumerate(text.splitlines(), 1), trial, name)]
            if rows and trial.skipped <= len(rows):
                return self._json(None, enumerate(text.splitlines(), 1), {"encoding": "utf-8"}, ask, name)
        got = questions_in(text)
        if got:
            rows, kind = got
            if kind == "transcript":
                return {**self._tables([Table(name, "text", rows, ["messages"])], ask), "format": "transcript"}
            return self._tables([Table(name, "text", rows, ["question", "answer"])], ask)
        if sniff and "\n" in text.strip():
            sep = _separator(text, "")
            if sep:
                trial = _csv(name, text, Read(self.most), ask)
                named = trial is not None and trial.about["header"] and sum(_key(c) in _KNOWN for c in trial.columns) >= min(2, len(trial.columns))
                if named or sep == "\t" and trial is not None and len(trial.columns) == 2:
                    return self._tables([_csv(name, text, self, ask)], ask)
        if not text.strip():
            raise Bad("There is no text in this file.")
        return self._texts([Text(name, text)], "document" if name else "text")

    # ------------------------------------------------------------------------------------------------ rows

    def _texts(self, texts: list[Text], kind: str) -> dict:
        size, exact = about_tokens, self.tok
        if exact is not None and sum(len(t.text) for t in texts) < 2_000_000:
            size = lambda x: len(exact.encode(x))  # noqa: E731
        for t in texts:
            self.rows += 1
            label = (t.file or "pasted") + (f" p.{t.page}" if t.page else "")
            for piece in self._cut(clean(t.text), size):
                self.add(_doc(piece, label))
        return {"format": kind}

    def _cut(self, text: str, size=about_tokens) -> list[str]:
        room = max(32, self.max_len - 4)
        try:
            return cut(text, room, size)
        except RuntimeError:                          # (the open model was closed meanwhile)
            self.tok = None
            return cut(text, room)

    def _tables(self, tables: list[Table], ask: dict) -> dict:
        kinds: Counter = Counter()
        for t in tables:
            self.rows += len(t.rows)
            shape = self._table(t, ask)
            kinds[shape.format if shape else "none"] += len(t.rows)
            self.tables.append((t, shape))
        if not tables:
            raise Bad("There is nothing in this file.")
        first = max(tables, key=lambda t: len(t.rows))
        return {"format": kinds.most_common(1)[0][0], **{k: v for k, v in first.about.items() if k in ("header", "separator", "encoding")}}

    def _table(self, t: Table, ask: dict) -> Shape | None:
        """Every row of a table made into an example; returns what most of them turned out to be."""
        wanted, shapes, used = None, {}, Counter()
        if ask.get("mapping"):
            wanted = _asked_shape(ask["mapping"])
            cols = [c for v in wanted.mapping.values() for c in (v if isinstance(v, list) else [v])]
            lost = [c for c in cols if c not in t.columns]
            if lost:
                self.warn(f"{t.file} has no column called “{lost[0]}”, so its columns are taken as Periscope understands them.")
                wanted = None

        def shape_for(row: dict) -> Shape | None:
            key = tuple(row) if t.kind == "json" else ()
            if key not in shapes:
                like = [r for _, r in t.rows[:20_000] if isinstance(r, dict) and (not key or tuple(r) == key)][:200] if len(shapes) < 50 else [row]
                shapes[key] = shape_of(list(row), like)
            return shapes[key]
        for no, row in t.rows:
            where = f"{t.file or 'pasted'}:{no}" if no else t.file
            try:
                if isinstance(row, str):
                    row = {"text": row}
                elif isinstance(row, (list, tuple)):
                    row = {"messages": list(row)} if _is_talk(row) or len(row) > 1 and not all(isinstance(x, str) for x in row) else \
                        {"question": row[0], "answer": row[1]} if len(row) == 2 else {"text": _say(list(row))}
                elif not isinstance(row, dict):
                    raise Bad("There is only a number or a word here, not an example.")
                past = _history(row) if t.kind == "json" and ("chat_messages" in row or "mapping" in row) else None
                if past is not None:
                    used["history"] += 1
                    if not past:
                        continue                      # (a conversation nobody wrote in)
                    shape, row = Shape("history", {"messages": "messages"}), {"messages": past}
                else:
                    shape = wanted or shape_for(row)
                    if shape is None:
                        raise Bad("Nothing here looks like a question, an answer or a text. Say which column is what." if row else "This row is empty.")
                spoken = self.notes["transcript"]
                item = item_of(row, shape, where, self.notes)
                if past is None:
                    used["transcript" if self.notes["transcript"] > spoken else shape.format] += 1
                if item["kind"] == "doc" and len(item["text"]) > self.max_len:
                    for piece in self._cut(item["text"]):
                        self.add(_doc(piece, where))
                else:
                    self.add(item)
            except Bad as e:
                self.bad(t.file, no, str(e))
        if wanted:
            return wanted
        main = max((s for s in shapes.values() if s), key=lambda s: used[s.format], default=None)
        if used["history"]:
            return Shape("history", {})
        if main and main.guessed:
            self.warn(("This table has no names for its columns. " if t.about.get("header") is False else "") + main.guessed + " Change that if it is wrong.")
        return Shape("transcript", main.mapping) if main and used["transcript"] > used[main.format] else main

    # ------------------------------------------------------------------------------------------------ what to say about it

    def measured(self) -> dict:
        if self._measured is None:
            self._measured = measure(self.items, self.tok, self.arch, self.max_len)
        return self._measured

    def about(self) -> dict:
        """What is kept with a saved set."""
        kinds = Counter(f["format"] for f in self.files if f["used"])
        form = "none" if not kinds else next(iter(kinds)) if len(kinds) == 1 else "mixed"
        return {"format": form, "format_text": FORMATS.get(form, form), "files": [f["file"] for f in self.files if f["file"]], "rows": self.rows,
                "skipped": self.skipped, "duplicates": self.duplicates}

    def view(self) -> dict:
        """All the app shows before anything is saved."""
        m = self.measured()
        table, shape = max(((t, s) for t, s in self.tables if s), key=lambda x: len(x[0].rows), default=(None, None))
        out = {**self.about(), "examples": m["examples"], "kinds": m["kinds"], "columns": list(table.columns) if table else [],
               "mapping": dict(shape.mapping) if shape else {}, "samples": self._samples(table), "roles": ROLES,
               "preview": [shown(it, self.tok, self.arch, self.max_len) for it in pick(self.items)], "problems": self.problems,
               "more_problems": self.unlisted, "longest_tokens": m["longest"], "tokens": m["tokens"], "too_long": m["too_long"],
               "max_len": self.max_len, "suggested_max_len": m["suggested"], "exact": m["exact"], "files": self.files}
        return {**out, "warnings": [*self.warnings, *self._warnings(m)]}

    @staticmethod
    def _samples(t: Table | None) -> dict[str, str]:
        """The first thing in each column, so that one can tell them apart."""
        out = {}
        for c in t.columns if t else ():
            v = next((v for _, r in t.rows[:50] if isinstance(r, dict) and (v := _say(r.get(c)))), "")
            out[c] = v[:120]
        return out

    def _warnings(self, m: dict) -> list[str]:
        n, out = self.notes, []

        def many(k, one, more):
            if n[k]:
                out.append(one if n[k] == 1 else more.format(n[k]))
        if self.full:
            out.append(f"Only the first {self.most:,} rows were read.")
        if self.items and m["examples"] < 10:
            out.append(f"{m['examples']} example{'s are' if m['examples'] > 1 else ' is'} enough to try it, but not to learn well: a few dozen are better, and "
                       "each new thing should be asked in several ways.")
        if self.duplicates:
            out.append(f"{self.duplicates} row{'s were' if self.duplicates > 1 else ' was'} there twice. Each is used once.")
        if (k := _unlike(self.items)):
            out.append(f"{k} question{'s have' if k > 1 else ' has'} different answers in different rows. The model learns a mixture of them.")
        if m["too_long"]:
            k, cut_ = m["too_long"], m["answers_cut"]
            out.append((f"{k:,} examples don't" if k > 1 else "1 example doesn't") + f" fit into {self.max_len} tokens (a token is about four letters; an answer may take up "
                       f"half of them), so part of {'them' if k > 1 else 'it'} isn't read" + (f", the end of the answer in {cut_:,} of them" if cut_ and k > 1 else "")
                       + f". With “longest text” at {m['suggested']} nearly all fit; it takes more memory and time.")
        many("call", "One answer calls a tool. It is read, but not taught: each kind of model writes such calls in its own way.",
             "{} answers call a tool. They are read, but not taught: each kind of model writes such calls in its own way.")
        many("picture", "One message has a picture or a sound in it: only its text is used.", "{} messages have pictures or sound in them: only their text is used.")
        many("thought", "One answer comes with the thinking before it: only the answer is taught.", "{} answers come with the thinking before them: only the answers are taught.")
        many("late", "One conversation has instructions in the middle: they are put with the question that follows.",
             "{} instructions stand in the middle of a conversation: they are put with the question that follows.")
        many("first", "One conversation starts with an answer: that first message is left out.", "{} conversations start with an answer: that first message is left out.")
        many("open", "One conversation ends with a question nobody answered: it is left out.", "{} conversations end with a question nobody answered: it is left out.")
        if n["empty"]:
            k = n["empty"] - sum("answer is empty" in p["why"] for p in self.problems)
            if k > 0:
                out.append(f"{k} empty answer{'s' if k > 1 else ''} in the middle of a conversation {'are' if k > 1 else 'is'} left out, with the question before.")
        many("same", "In one row both answers are the same, so there is nothing to prefer.", "In {} rows both answers are the same, so there is nothing to prefer.")
        many("unpaired", "One row has no worse answer: the good one is learned by itself.", "{} rows have no worse answer: the good one is learned by itself.")
        marks = _strange_marks(self.items, self.tok)
        if marks:
            out.append(f"{marks[1]} example{'s' if marks[1] > 1 else ''} contain{'' if marks[1] > 1 else 's'} {marks[0]}, which this model doesn't read as text: it marks where a turn "
                       "begins or ends. Take it out if it isn't meant to be there.")
        if self.tok is None and self.items:
            out.append("No model is open, so lengths are estimated. Open one to see exactly what it will read.")
        elif not m["exact"] and self.items:
            out.append("There are too many examples to count every token, so lengths are estimated from a part of them.")
        return out


def _strange_marks(items: list[dict], tok) -> tuple[str, int] | None:
    """(marks of the open model's chat format that stand in the texts, how many rows have one)."""
    if tok is None:
        return None
    marks = [t for i in tok.special if (t := tok.tokens[i]) and re.fullmatch(r"<\|[^|<>]{2,30}\|>|<(start|end)_of_turn>|\[/?INST\]|</?s>|<\|?turn\|?>", t)]
    if not marks:
        return None
    look, seen, rows = re.compile("|".join(map(re.escape, sorted(marks, key=len, reverse=True)))), {}, 0
    for it in items[:20_000]:
        got = {m for t in ([it.get("text") or it.get("q") or ""] + [x for _, x in it.get("turns", ())]) for m in look.findall(t)}
        rows += bool(got)
        seen.update(dict.fromkeys(got))
    return (" and ".join(list(seen)[:2]), rows) if rows else None


def _unlike(items: list[dict]) -> int:
    """How many questions have more than one answer."""
    by: dict[tuple, set] = {}
    for it in items:
        if it["kind"] == "chat" and len(it["turns"]) == 2:
            by.setdefault((it["system"], it["turns"][0][1]), set()).add(it["turns"][1][1])
    return sum(len(v) > 1 for v in by.values())


def pick(items: list[dict], n: int = PREVIEW) -> list[dict]:
    """A few of them from the whole set, the first one among them."""
    if len(items) <= n:
        return items
    return [items[i * (len(items) - 1) // (n - 1)] for i in range(n)]


def read(source: dict, tok=None, arch: str = "", max_len: int | None = None) -> Read:
    """Read {"paths": […]}, {"text": "…"} or {"rows": […]} (several of them together are one set). "mapping": {role: column} (ROLES),
    "encoding", "separator", "header" (true or false): what the person says when a guess was wrong. "limit": how many rows at most."""
    out = Read(min(MOST_ROWS, int(source.get("limit") or MOST_ROWS)), tok, arch, int(max_len or source.get("max_len") or MAX_LEN))
    paths, text, rows = source.get("paths") or [], source.get("text"), source.get("rows") or []
    if isinstance(paths, str):
        paths = [paths]
    if not paths and not (isinstance(text, str) and text.strip()) and not rows:
        raise ValueError("There is nothing to read yet: add a file, paste some text or type a question and its answer.")
    ask = {k: source.get(k) for k in ("mapping", "encoding", "separator", "header")}
    if ask["mapping"]:
        _asked_shape(ask["mapping"])                  # (a wrong one is told before anything is read)
    for f in _files(paths, out):
        if out.full:
            break
        out.file(f, ask)
    if isinstance(text, str) and text.strip():
        before = len(out.items), out.skipped, out.rows
        about: dict = {}
        try:
            about = out._plain("", clean(text), ask)
        except Bad as e:
            out.bad("", None, str(e))
        out.files.append({"file": "", "format": about.get("format", "none"), "rows": out.rows - before[2], "used": len(out.items) - before[0], "skipped": out.skipped - before[1]})
    if rows:
        before = len(out.items), out.skipped
        for i, r in enumerate(rows, 1):
            out.rows += 1
            try:
                out.add(typed(r, "typed"))
            except Bad as e:
                out.bad("typed", i, str(e))
        out.files.append({"file": "", "format": "qa", "rows": len(rows), "used": len(out.items) - before[0], "skipped": out.skipped - before[1]})
    return out


def typed(row: dict, source: str = "typed") -> dict:
    """One row as the app sends it: {"question", "answer", "system", "rejected"}, {"turns", "answer", …} as in a preview, {"text"}, or a
    row of a set."""
    if not isinstance(row, dict):
        raise Bad("A row is a question with its answer, a conversation or a text.")
    system = _say(row.get("system")) or None
    if row.get("kind") == "qa" and "q" in row:
        q, a = _say(row["q"]), _say(row.get("a"))
        if not q or not a:
            raise Bad("The question is empty." if not q else "The answer is empty.")
        return {"kind": "qa", "q": q, "a": a, "source": source, **({"made": True} if row.get("made") else {})}
    if row.get("turns") or row.get("messages"):
        turns = [*(row.get("turns") or row["messages"])]
        if _say(row.get("answer")):
            turns.append(["assistant", _say(row["answer"])])
        wrong = [i for i in row.get("skip") or [] if isinstance(i, int) and 0 <= i < len(turns)]
        system, got, skip = talk(turns, Counter(), system)
        if wrong and len(got) == len(turns):          # (places are only the same if nothing was put together)
            skip = sorted({*skip, *wrong})
        it = _chat(system, got, source, _say(row.get("rejected")), skip)
        w = row.get("weight")
        return {**it, "weight": float(w) if isinstance(w, (int, float)) and 0 < w <= 10 else 1.0}
    text = _say(row.get("document") or row.get("text"))
    if text and not _say(row.get("answer")):
        return _doc(text, source)
    q, a = _say(row.get("question")), _say(row.get("answer"))
    if not q or not a:
        raise Bad("The row is empty." if not q and not a else "The question is empty." if not q else "The answer is empty.")
    return _chat(system, [["user", q], ["assistant", a]], source, _say(row.get("rejected")))


# ====================================================================================== how long, and what the model reads


def examples_in(it: dict) -> int:
    """How many training examples a row is."""
    if it["kind"] != "chat":
        return 1
    return sum(r == "assistant" for r, _ in it["turns"]) - len(it.get("skip") or ())


def kinds_of(items: list[dict]) -> dict[str, int]:
    out = {"chat": 0, "text": 0, "pair": 0}
    for it in items:
        out["text" if it["kind"] == "doc" else "pair" if it.get("rejected") else "chat"] += examples_in(it)
    return out


def _sizes(it: dict) -> list[tuple[int, int]]:
    """About how many (tokens, tokens of its answer) each example of a row has."""
    if it["kind"] == "doc":
        return [(about_tokens(it["text"]) + 1, 0)]
    if it["kind"] == "qa":
        return [(about_tokens(it["q"]) + about_tokens(it["a"]) + 12, about_tokens(it["a"]) + 1)]
    out, n = [], about_tokens(it["system"]) + 4 if it.get("system") else 4
    for i, (role, text) in enumerate(it["turns"]):
        own = about_tokens(text)
        n += own + 5
        if role == "assistant" and i not in (it.get("skip") or ()):
            out.append((n, own + 1))
    return out


def _reads(it: dict, tok, arch: str, max_len: int) -> list[tuple[list[int], int, int, int]]:
    """(token ids, where the learned part starts; how many there would be if nothing were cut, how many of them the answer) for each example of a
    row, exactly as the training makes them (strands.encode_example)."""
    out = []
    for ex in st.examples_from_source([it]):
        whole = st.encode_example(tok, arch, ex, 1 << 30)
        if whole is None:
            continue
        ids, start = whole
        if len(ids) > max_len // 2:
            ids, start = st.encode_example(tok, arch, ex, max_len) or whole
        out.append((ids, start, len(whole[0]), len(whole[0]) - whole[1] if ex["kind"] == "chat" else 0))
    return out


def measure(items: list[dict], tok=None, arch: str = "", max_len: int = MAX_LEN, seconds: float = MEASURE) -> dict:
    """{"examples", "kinds", "tokens" (all together), "longest", "too_long" (examples of which a part isn't read), "answers_cut", "suggested" (a
    longest text that nearly all fit in), "exact"}. Counted with the model's tokenizer as far as `seconds` go, the longest first; the rest
    is estimated from those that were."""
    guess = [_sizes(it) for it in items]
    order = sorted(range(len(items)), key=lambda i: -max((g[0] for g in guess[i]), default=0))
    true: dict[int, list[tuple[int, int]]] = {}
    lost = cut_ = 0
    until = time.monotonic() + seconds
    # First some from everywhere, for the estimate of the rest; then the longest ones, which matter most.
    for i in dict.fromkeys([*range(0, len(items), max(1, len(items) // 50)), *order]) if tok is not None else ():
        if time.monotonic() > until:
            break
        try:
            got = _reads(items[i], tok, arch, max_len)
        except RuntimeError:                          # (the model was closed)
            break
        except ValueError:                            # (its chat format can't write this conversation: `shown` says so)
            continue
        true[i] = [(whole, answer) for _, _, whole, answer in got]
        lost += sum(len(ids) < whole for ids, _, whole, _ in got)
        cut_ += sum(len(ids) - start < answer for ids, start, _, answer in got)
    ratio = sum(n for t in true.values() for n, _ in t) / max(1, sum(n for i in true for n, _ in guess[i])) if true else 1.0
    sizes = [*(x for t in true.values() for x in t),
             *((round(n * ratio), round(a * ratio)) for i in range(len(items)) if i not in true for n, a in guess[i])]
    rest = sizes[sum(map(len, true.values())):]
    lost += sum(_room_for(n, a) > max_len for n, a in rest)
    cut_ += sum(2 * a > max_len for _, a in rest)
    need = sorted(_room_for(n, a) for n, a in sizes)
    enough = need[int(0.98 * (len(need) - 1))] if need else 0
    enough = need[-1] if need and enough <= max_len else enough
    return {"examples": sum(map(len, guess)), "kinds": kinds_of(items), "tokens": sum(n for n, _ in sizes), "longest": max((n for n, _ in sizes), default=0),
            "too_long": lost, "answers_cut": cut_, "suggested": max(max_len, -(-enough // 64) * 64), "exact": tok is not None and len(true) == len(items)}


def _room_for(tokens: int, answer: int) -> int:
    """The longest text at which nothing of an example is cut (an answer may take up half of it: strands.encode_example)."""
    return max(tokens, 2 * answer)


def shown(it: dict, tok=None, arch: str = "", max_len: int = MAX_LEN, every: bool = False) -> dict:
    """A row for looking at: {"kind", "system", "turns", "answer", "rejected", "document", "examples", "source"}, and what the open model reads of it: "text" (its
    end, "learned", is what is taught; the rest is only read), "tokens", "cut". `every`: "reads", the same for each answer of a conversation."""
    def short(t):
        return t if t is None or every or len(t) <= SHOWN else t[:SHOWN] + " …"
    check = it.get("check")
    if it["kind"] == "qa":
        it = {**_chat(None, [["user", it["q"]], ["assistant", it["a"]]], it.get("source")), "made": it.get("made", True)}
    chat = it["kind"] == "chat"
    out = {"kind": "text" if not chat else "pair" if it.get("rejected") else "chat", "system": short(it.get("system")) if chat else None,
           "turns": [[r, short(t)] for r, t in it["turns"][:-1]] if chat else [], "answer": short(it["turns"][-1][1]) if chat else None,
           "rejected": short(it.get("rejected")) if chat else None, "document": None if chat else short(it["text"]), "source": it.get("source"),
           "examples": examples_in(it), "text": None if chat else short(it["text"]), "learned": None, "tokens": None, "cut": False}
    if it.get("skip"):
        out["skip"] = it["skip"]
    if it.get("made"):
        out["made"] = True
    if check:
        out["check"] = check
    if tok is None:
        return out
    try:
        reads = [{"text": tok.decode(ids[:start]) + tok.decode(ids[start:]), "learned": tok.decode(ids[start:]), "tokens": whole, "cut": len(ids) < whole}
                 for ids, start, whole, _ in _reads(it, tok, arch, max_len)]
    except (RuntimeError, ValueError) as e:
        return {**out, "problem": str(e)}
    if reads:
        out.update(reads[-1])
    return {**out, "reads": reads} if every else out


# ====================================================================================== saved sets


class Sets(st.SourceStore):
    """The sets of the app: the same folder and files as strands' sources (what was read from PDFs is there too), with more known about each,
    and rows that can be changed."""

    lock = threading.RLock()                          # (one for all: each request makes its own Sets)

    def keep(self, name: str, items: list[dict], about: dict | None = None) -> dict:
        if not items:
            raise ValueError("There is nothing to learn from in this.")
        sid = uuid.uuid4().hex[:10]
        return self._write(sid, {"id": sid, "name": (name or "").strip()[:120] or "My data", "files": [], "created": time.time(), **(about or {})}, items)

    def _write(self, sid: str, meta: dict, items: list[dict]) -> dict:
        kinds = kinds_of(items)
        meta = {**meta, "items": len(items), "examples": sum(kinds.values()), "kinds": kinds, "updated": time.time(),
                "pages": sum(x["kind"] == "doc" for x in items), "qa": sum(x["kind"] != "doc" for x in items), "vision": sum(x.get("read") == "vision" for x in items)}
        # All of it or nothing: these can be hours of someone's work.
        for end, text in ((".jsonl", "".join(json.dumps(x) + "\n" for x in items)), (".json", json.dumps(meta, indent=1))):
            part = self.root / f"{sid}{end}.partial"
            part.write_text(text, encoding="utf-8")
            os.replace(part, self.root / f"{sid}{end}")
        return meta

    def meta(self, sid: str) -> dict:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", sid or ""):
            raise RuntimeError("Bad source id")
        try:
            m = json.loads((self.root / f"{sid}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise RuntimeError("This set isn't there any more.") from None
        return self._full(m)

    @staticmethod
    def _full(m: dict) -> dict:
        """(What was read from PDFs is kept with less said about it.)"""
        kinds = m.get("kinds") or {"chat": m.get("qa", 0), "text": m.get("pages", 0), "pair": 0}
        return {"format": "document", "format_text": FORMATS["document"], "examples": sum(kinds.values()), **m, "kinds": kinds}

    def list(self) -> list[dict]:
        return [self._full(m) for m in super().list() if isinstance(m, dict) and m.get("id")]

    def page(self, sid: str, at: int = 0, n: int = 50, only: str | None = None) -> tuple[list[tuple[int, dict]], int]:
        """([(place in the set, row)…], how many there are). only: "made" (questions a model wrote), "chat", "text", "pair", or a word to look for."""
        with self.lock:
            self.meta(sid)
            with open(self.root / f"{sid}.jsonl", encoding="utf-8") as f:
                lines = [x for x in f if x.strip()]
        if not only:
            return [(i, json.loads(lines[i])) for i in range(max(0, at), min(len(lines), max(0, at) + n))], len(lines)
        found = []
        for i, line in enumerate(lines):
            it = json.loads(line)
            kind = "text" if it["kind"] == "doc" else "pair" if it.get("rejected") else "chat"
            if it.get("made") if only == "made" else kind == only if only in ("chat", "text", "pair") else \
                    only.lower() in " ".join([it.get("text") or "", it.get("q") or "", it.get("a") or "", *(t for _, t in it.get("turns", ()))]).lower():
                found.append((i, it))
        return found[max(0, at):max(0, at) + n], len(found)

    def change(self, sid: str, add: list = (), change: dict | None = None, remove: list = ()) -> dict:
        """Rows added at the end, changed and taken out (places as `page` gives them, all from before this)."""
        with self.lock:
            meta, items = self.meta(sid), self.items(sid)

            def place(i):
                try:
                    i = int(i)
                except (TypeError, ValueError):
                    raise ValueError(f"Row {i!r} is not a number.") from None
                if not 0 <= i < len(items):
                    raise ValueError(f"There is no row {i} in this set any more: it has {len(items)}.")
                return i
            gone = {place(i) for i in remove or ()}
            try:
                for i, row in (change or {}).items():
                    i = place(i)
                    before = (items[i].get("turns") or [])[:-2]
                    if before and isinstance(row, dict) and not (row.get("turns") or row.get("messages")) and _say(row.get("question")) and _say(row.get("answer")):
                        # only the last question and its answer are changed: what was said before them stays
                        row = {"system": items[i].get("system"), **row, "turns": [*before, ["user", row["question"]]], "skip": items[i].get("skip")}
                    items[i] = {**typed(row, items[i].get("source") or "typed"), **{k: items[i][k] for k in ("read", "made") if k in items[i]}}
                new = [typed(row) for row in add or ()]
            except Bad as e:
                raise ValueError(str(e)) from None
            items = [it for i, it in enumerate(items) if i not in gone] + new
            if not items:
                raise ValueError("Nothing would be left in this set. Delete it instead.")
            return self._write(sid, meta, items)

    def rename(self, sid: str, name: str) -> dict:
        with self.lock:
            return self._write(sid, {**self.meta(sid), "name": name.strip()[:120]}, self.items(sid))

    def append(self, sid: str, items: list[dict]) -> dict:
        with self.lock:
            return self._write(sid, self.meta(sid), self.items(sid) + items)

    def extend(self, sid: str, items: list[dict], about: dict) -> dict:
        """More data for a set; what is there already isn't put in twice."""
        with self.lock:
            meta, r = self.meta(sid), Read()
            for it in [*self.items(sid), *items]:
                r.add(it)
            files = list(dict.fromkeys([*meta.get("files", ()), *about.get("files", ())]))
            form = meta["format"] if about.get("format") in (meta["format"], None) else "mixed"
            return self._write(sid, {**meta, "files": files, "format": form, "format_text": FORMATS.get(form, form)}, r.items)

    def items(self, sid: str) -> list[dict]:
        with self.lock:
            self.meta(sid)
            with open(self.root / f"{sid}.jsonl", encoding="utf-8") as f:
                return [json.loads(x) for x in f if x.strip()]

    def delete(self, sid: str) -> None:
        self.meta(sid)
        with self.lock:
            super().delete(sid)

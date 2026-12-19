"""Tokenizers rebuilt from the vocabulary stored inside a GGUF, plus each family's chat format.

- Byte-level BPE ("gpt2" in GGUF): Qwen, Llama 3, Granite… The pre-tokenizer split differs per family
  (tokenizer.ggml.pre), so it is chosen from that field.
- SentencePiece BPE ("llama" in GGUF): Gemma, Mistral, Llama 2. Implemented here the way llama.cpp does it:
  user-defined and control pieces are matched first, then the highest-scoring adjacent pair is merged until
  no merge is left, with <0xXX> byte fallback.
"""
from __future__ import annotations

import heapq
import re

from tokenizers import Tokenizer, Regex, AddedToken
from tokenizers.models import BPE
from tokenizers import pre_tokenizers, decoders

# Qwen-family pre-tokenizer split pattern (letters incl. combining marks, single digits, punctuation runs).
QWEN_PATTERN = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
                r"|\s*[\r\n]+|\s+(?!\S)|\s+")
LLAMA3_PATTERN = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*"
                  r"|\s*[\r\n]+|\s+(?!\S)|\s+")


class ChatFormat:
    """How one model family wraps a user message. Kept small and explicit so it can be compared with Ollama."""

    def __init__(self, arch: str, tok):
        self.arch = arch
        self.tok = tok
        self.default_system = None  # the Ollama Modelfile's SYSTEM, set by the engine so prompts match Ollama's

    def render(self, user: str, system: str | None = None, think: bool = False) -> str:
        a = self.arch
        explicit = bool(system)
        system = system or self.default_system
        if a in ("qwen35", "qwen3", "qwen3moe"):
            s = f"<|im_start|>system\n{system}<|im_end|>\n" if system else ""
            s += f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
            if a == "qwen35" or think is not None:
                s += "<think>\n" if think else "<think>\n\n</think>\n\n"
            return s
        if a == "qwen2":
            s = f"<|im_start|>system\n{system or 'You are a helpful assistant.'}<|im_end|>\n"
            return s + f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
        if a in ("gemma3", "gemma2", "gemma"):
            u = f"{system}\n\n{user}" if system else user
            return f"<bos><start_of_turn>user\n{u}<end_of_turn>\n<start_of_turn>model\n"
        if a in ("granite", "granitemoe"):
            # mirrors Ollama's Granite template, including its quirk of always appending the stock sentence
            head = (f"<|start_of_role|>system<|end_of_role|>{system}<|end_of_text|>" if explicit
                    else f"<|start_of_role|>system<|end_of_role|>\n{system or ''}")
            return (head + " You are a helpful AI assistant.<|end_of_text|>\n"
                    f"<|start_of_role|>user<|end_of_role|>{user}<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>")
        if a == "llama" and "<|start_header_id|>" in self.tok.vocab:
            s = "<|begin_of_text|>"
            if system:
                s += f"<|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|>"
            return s + f"<|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        # Mistral / Llama 2 style
        u = f"{system}\n\n{user}" if system else user
        return f"{self.tok.bos_text}[INST] {u} [/INST]"


class _Base:
    tokens: list[str]
    vocab: dict[str, int]
    special: set[int]
    bos_text: str = ""

    def _setup_common(self, gf, types):
        self.vocab_size = len(self.tokens)
        self.special = {i for i, t in enumerate(types) if t in (3, 4) and self._looks_special(self.tokens[i])}
        bos = gf.meta.get("tokenizer.ggml.bos_token_id")
        add_bos = bool(gf.meta.get("tokenizer.ggml.add_bos_token", False))
        self.bos_id = int(bos) if bos is not None else None
        # Text to put in front of a raw document so the model sees the start-of-sequence token it was trained with.
        self.bos_text = self.tokens[self.bos_id] if (add_bos and self.bos_id is not None) else ""
        eos = gf.meta.get("tokenizer.ggml.eos_token_id")
        stops = {int(eos)} if eos is not None else set()
        for s in ("<|endoftext|>", "<|im_end|>", "<end_of_turn>", "<|end_of_text|>", "<|eot_id|>", "<eos>", "</s>"):
            if s in self.vocab:
                stops.add(self.vocab[s])
        self.stop_ids = stops
        self.eos = int(eos) if eos is not None else -1
        self.chat = ChatFormat(gf.arch(), self)

    @staticmethod
    def _looks_special(t: str) -> bool:
        return len(t) > 2 and ((t[0] == "<" and t[-1] == ">") or (t[0] == "[" and t[-1] == "]"))

    def chat_prompt(self, user: str, system: str | None = None, think: bool = False) -> str:
        return self.chat.render(user, system, think)

    def doc(self, text: str) -> list[int]:
        """Encode a raw document, with the start-of-sequence token if this model expects one."""
        return self.encode(self.bos_text + text)


class BPETokenizer(_Base):
    """Byte-level BPE rebuilt from the GGUF's vocabulary and merges."""

    def __init__(self, gf):
        tokens = gf.field("tokenizer.ggml.tokens")
        types = gf.field("tokenizer.ggml.token_type")
        merges = gf.field("tokenizer.ggml.merges")
        pre = gf.meta.get("tokenizer.ggml.pre", "default")
        vocab = {t: i for i, t in enumerate(tokens)}
        merge_pairs = [tuple(m.split(" ", 1)) for m in merges]
        tk = Tokenizer(BPE(vocab=vocab, merges=merge_pairs, byte_fallback=False, ignore_merges=pre == "llama-bpe"))
        if pre in ("qwen2", "qwen35") or gf.arch().startswith("qwen"):
            pts = [pre_tokenizers.Split(Regex(QWEN_PATTERN), behavior="isolated", invert=False),
                   pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)]
        elif pre in ("llama-bpe", "llama3", "smaug-bpe"):
            pts = [pre_tokenizers.Split(Regex(LLAMA3_PATTERN), behavior="isolated", invert=False),
                   pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)]
        elif pre == "refact":   # Granite: every digit on its own, then the GPT-2 split
            pts = [pre_tokenizers.Split(Regex(r"\p{N}"), behavior="isolated", invert=False),
                   pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)]
        else:                   # GPT-2 default
            pts = [pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)]
        tk.pre_tokenizer = pre_tokenizers.Sequence(pts)
        tk.decoder = decoders.ByteLevel()
        self.tokens, self.vocab = tokens, vocab
        self._setup_common(gf, types)
        tk.add_special_tokens([AddedToken(tokens[i], special=True, normalized=False) for i in sorted(self.special)])
        self.tk = tk

    def encode(self, text: str) -> list[int]:
        return self.tk.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int]) -> str:
        return self.tk.decode(ids, skip_special_tokens=False)

    def piece(self, i: int) -> str:
        if i in self.special:
            return self.tokens[i]
        return self.tk.decode([i], skip_special_tokens=False)


class SPMTokenizer(_Base):
    """SentencePiece BPE (score-ordered merges) as stored in GGUF 'llama' tokenizers."""

    def __init__(self, gf):
        tokens = gf.field("tokenizer.ggml.tokens")
        types = list(gf.field("tokenizer.ggml.token_type"))
        self.scores = [float(s) for s in gf.field("tokenizer.ggml.scores")]
        self.tokens = tokens
        self.vocab = {t: i for i, t in enumerate(tokens)}
        self.types = types
        self.add_space_prefix = bool(gf.meta.get("tokenizer.ggml.add_space_prefix", False))
        self._setup_common(gf, types)
        # pieces matched verbatim before merging: control tokens and user-defined pieces (e.g. newline runs)
        verbatim = [t for i, t in enumerate(tokens) if (types[i] == 3 and self._looks_special(t)) or types[i] == 4]
        verbatim.sort(key=len, reverse=True)
        self._split = re.compile("|".join(re.escape(t) for t in verbatim)) if verbatim else None
        self.byte_id = {}
        for i, t in enumerate(tokens):
            if types[i] == 6 and len(t) == 6 and t.startswith("<0x"):
                self.byte_id[int(t[3:5], 16)] = i
        self.special = {i for i, t in enumerate(types) if t == 3 and self._looks_special(tokens[i])}

    def _bpe(self, text: str) -> list[int]:
        if not text:
            return []
        syms = list(text)
        prev = list(range(-1, len(syms) - 1))
        nxt = list(range(1, len(syms) + 1))
        nxt[-1] = -1
        alive = [True] * len(syms)
        heap = []

        def push(i):
            j = nxt[i]
            if i < 0 or j < 0:
                return
            s = syms[i] + syms[j]
            tid = self.vocab.get(s)
            if tid is not None:
                heapq.heappush(heap, (-self.scores[tid], i, s))
        for i in range(len(syms) - 1):
            push(i)
        while heap:
            _, i, s = heapq.heappop(heap)
            j = nxt[i]
            if not alive[i] or j < 0 or syms[i] + syms[j] != s:
                continue
            syms[i] = s
            alive[j] = False
            nxt[i] = nxt[j]
            if nxt[j] >= 0:
                prev[nxt[j]] = i
            push(prev[i])
            push(i)
        out = []
        i = 0
        while i != -1 and i < len(syms):
            if alive[i]:
                tid = self.vocab.get(syms[i])
                if tid is not None:
                    out.append(tid)
                else:
                    out += [self.byte_id.get(b, 0) for b in syms[i].encode("utf-8")]
            i = nxt[i]
        return out

    def encode(self, text: str) -> list[int]:
        out = []
        pos = 0
        parts = []
        if self._split:
            for m in self._split.finditer(text):
                if m.start() > pos:
                    parts.append((False, text[pos:m.start()]))
                parts.append((True, m.group(0)))
                pos = m.end()
        if pos < len(text):
            parts.append((False, text[pos:]))
        first = True
        for verbatim, s in parts:
            if verbatim:
                out.append(self.vocab[s])
            else:
                s = s.replace(" ", "\u2581")
                if first and self.add_space_prefix:
                    s = "\u2581" + s
                out += self._bpe(s)
            first = False
        return out

    def _bytes(self, i: int) -> bytes:
        t = self.tokens[i]
        if self.types[i] == 6 and t.startswith("<0x"):
            return bytes([int(t[3:5], 16)])
        return t.replace("\u2581", " ").encode("utf-8")

    def decode(self, ids: list[int]) -> str:
        return b"".join(self._bytes(i) for i in ids).decode("utf-8", errors="replace")

    def piece(self, i: int) -> str:
        if i in self.special:
            return self.tokens[i]
        return self._bytes(i).decode("utf-8", errors="replace")


def make_tokenizer(gf):
    model = gf.meta.get("tokenizer.ggml.model", "gpt2")
    return SPMTokenizer(gf) if model == "llama" else BPETokenizer(gf)


# Backwards-compatible name
GGUFTokenizer = make_tokenizer

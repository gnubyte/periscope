"""Qwen4 and GLM-5.3-Flash before any weight is read: their tokenizers, their chat formats, and what the model picker
says about their files. No model, no network, no llama.cpp needed.

- The token ids in GOLDEN are llama.cpp's own (llama_tokenize, special tokens parsed) for the small vocabulary built
  here, under each pre-tokenizer name. $LLAMA_TOKENIZE, a llama-tokenize binary, compares them again, live.
- The prompts in the chat tests are what the models' own Jinja templates write. With transformers installed, and
  $LLAMA_CPP (a checkout, for Qwen4's) or the trl package (for GLM's), the templates are rendered and compared as well.
- The picker is tested on files with real headers and tensor lists, whose data is a hole in the file.

    cd engine && .venv/bin/python -m unittest tests/big_tokenizer_test.py
"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from periscope import gguf_io as G  # noqa: E402
from periscope import strands as st  # noqa: E402
from periscope import tokenizer as T  # noqa: E402

Q = G.GGMLQuantizationType

# ------------------------------------------------------------------------------------------------ a small vocabulary
MERGES = ("Ġ t", "h e", "Ġt he", "i n", "f u", "fu n", "fun c", "Ġ Ġ", "ĠĠ ĠĠ", "ĉ ĉ", "Ċ Ċ", "' s", "' t", "l l",
          "' ll", "1 2", "12 3", "4 5", "a b", "ab c", "Ġ =", "r e", "Ġ 1", "e r", "( )", "ä ½", "ä½ ł", "Ġ in", "s Ċ")
# Whole tokens no merge leads to: only a tokenizer that looks up a whole piece first (ignore_merges) finds these.
WHOLE = ("Ġworld", "hello", "ä½łå¥½", "ðŁļĢ", "!!!", "ready")
SPECIAL = {
    "qwen4exp": (("<|endoftext|>", 3), ("<|im_start|>", 3), ("<|im_end|>", 3), ("<think>", 4), ("</think>", 4)),
    "glm5-next": (("<|endoftext|>", 3), ("[gMASK]", 3), ("<sop>", 3), ("<|system|>", 3), ("<|user|>", 3),
                  ("<|assistant|>", 3), ("<|observation|>", 3), ("/nothink", 4), ("<think>", 4), ("</think>", 4))}
SPECIAL["qwen35"] = SPECIAL["qwen4exp"]
ROLES = {"qwen4exp": {"eos": "<|im_end|>", "padding": "<|endoftext|>", "bos": "<|endoftext|>"},
         "glm5-next": {"eos": "<|endoftext|>", "eot": "<|user|>", "eom": "<|observation|>", "bos": "[gMASK]"}}
ROLES["qwen35"] = ROLES["qwen4exp"]
TEXTS = ("hello world", "func _ready():\n\tif x:\n\t\tpass\n\n\n\tab", "12345 1 123", "it's we'll don'T",
         "    the   in\n\n  the ", "你好你 🚀🚀!!!", "<|user|>hello<think></think>/nothink the<|im_end|>",
         "e\u0301\u00a0abc\r\n\r\n x", "abcabc = ()\t\t\t1 2")
QWEN4_IDS = [
    [286, 285],
    [262, 32, 95, 290, 280, 58, 10, 9, 105, 102, 32, 120, 58, 10, 9, 9, 112, 97, 115, 115, 266, 10, 9, 274],
    [49, 50, 51, 52, 53, 32, 49, 32, 49, 50, 51],
    [105, 116, 267, 32, 119, 101, 270, 32, 100, 111, 110, 39, 84],
    [263, 32, 258, 263, 283, 266, 32, 258, 32],
    [282, 229, 165, 189, 282, 32, 240, 159, 154, 128, 240, 159, 154, 128, 33, 33, 33],
    [60, 124, 117, 115, 279, 124, 62, 286, 294, 295, 47, 110, 111, 116, 104, 259, 107, 258, 293],
    [101, 204, 129, 194, 160, 275, 13, 10, 13, 10, 32, 120],
    [275, 275, 276, 32, 280, 265, 9, 49, 32, 50],
]
GLM_IDS = [
    [286, 285],
    [262, 32, 95, 290, 280, 58, 10, 9, 105, 102, 32, 120, 58, 10, 9, 9, 112, 97, 115, 115, 266, 10, 9, 274],
    [272, 273, 32, 49, 32, 272],
    [105, 116, 267, 32, 119, 101, 270, 32, 100, 111, 110, 39, 84],
    [263, 32, 258, 263, 283, 266, 32, 258, 32],
    [282, 229, 165, 189, 282, 32, 240, 159, 154, 128, 240, 159, 154, 128, 33, 33, 33],
    [295, 286, 299, 300, 298, 258, 60, 124, 105, 109, 95, 101, 110, 100, 124, 62],
    [101, 204, 129, 194, 160, 275, 13, 10, 13, 10, 32, 120],
    [275, 275, 276, 32, 280, 265, 9, 49, 32, 50],
]
# Without whole pieces first, "hello world", "_ready" and "hello" are spelled out from the merges.
GOLDEN = {("qwen4exp", "qwen4"): QWEN4_IDS, ("glm5-next", "glm4"): GLM_IDS, ("glm5-next", "glm5"): GLM_IDS,
          ("qwen4exp", "qwen35"): [
              [257, 269, 111, 32, 119, 111, 114, 108, 100],
              [262, 32, 95, 277, 97, 100, 121, 280, 58, 10, 9, 105, 102, 32, 120, 58, 10, 9, 9, 112, 97, 115, 115, 266, 10, 9, 274],
              *QWEN4_IDS[2:6],
              [60, 124, 117, 115, 279, 124, 62, 257, 269, 111, 294, 295, 47, 110, 111, 116, 104, 259, 107, 258, 293],
              *QWEN4_IDS[7:]],
          ("glm5-next", "chatglm-bpe"): [
              [257, 269, 111, 32, 119, 111, 114, 108, 100],
              [262, 32, 95, 277, 97, 100, 121, 280, 58, 10, 9, 105, 102, 32, 120, 58, 10, 9, 9, 112, 97, 115, 115, 266, 10, 9, 274],
              *GLM_IDS[2:6],
              [295, 257, 269, 111, 299, 300, 298, 258, 60, 124, 105, 109, 95, 101, 110, 100, 124, 62],
              *GLM_IDS[7:]]}


def byte_letters() -> list[str]:
    """The letter that stands for each byte in a byte-level vocabulary (GPT-2's table)."""
    plain = [*range(33, 127), *range(161, 173), *range(174, 256)]
    rest = iter(range(256, 512))
    return [chr(b) if b in plain else chr(next(rest)) for b in range(256)]


def vocabulary(arch: str) -> tuple[list[str], list[int]]:
    tokens = byte_letters()
    tokens += [t for t in (*(m.replace(" ", "") for m in MERGES), *WHOLE) if t not in tokens]
    tokens = list(dict.fromkeys(tokens))
    return tokens + [t for t, _ in SPECIAL[arch]], [1] * len(tokens) + [k for _, k in SPECIAL[arch]]


def write_gguf(path, arch="qwen4exp", pre="qwen4", kv=None, tensors=(), part=None, vocab=None, extra_tokens=0, between=None):
    """A GGUF whose header is all there and whose tensor data is a hole in the file. tensors: [(name, shape, type)];
    part: (number from 0, count); between: metadata in the middle of the vocabulary's lists. Other metadata goes where llama.cpp's converter and splitter put it: what a picker wants
    (the file type, the split) after the vocabulary."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    w = G.GGUFWriter(str(path), arch)

    def add(k, v):
        if isinstance(v, str):
            w.add_string(k, v)
        elif isinstance(v, bool):
            w.add_bool(k, v)
        else:
            w.add_uint32(k, v)
    late = {k: v for k, v in (kv or {}).items() if k in ("general.file_type", "tokenizer.chat_template")}
    if part is None or part[0] == 0:
        for k, v in (kv or {}).items():
            if k not in late:
                add(k, v)
        tokens, types = vocabulary(vocab or arch)
        tokens += [f"extra{i}" for i in range(extra_tokens)]
        types += [1] * extra_tokens
        add("tokenizer.ggml.model", "gpt2")
        add("tokenizer.ggml.pre", pre)
        w.add_array("tokenizer.ggml.tokens", tokens)
        w.add_array("tokenizer.ggml.token_type", types)
        w.add_array("tokenizer.ggml.merges", list(MERGES) + [f"extra {i}" for i in range(extra_tokens)])
        for k, v in (between or {}).items():
            add(k, v)
        for role, t in ROLES[vocab or arch].items():
            add(f"tokenizer.ggml.{role}_token_id", tokens.index(t))
        for k, v in late.items():
            add(k, v)
    if part:
        w.add_uint16("split.no", part[0])
        w.add_uint16("split.count", part[1])
    total = 0
    for name, shape, kind in tensors:
        n = 1
        for d in shape:
            n *= d
        block, size = G._gguf.GGML_QUANT_SIZES[kind]
        w.tensors[-1][name] = G._gguf.gguf_writer.TensorInfo(shape=shape, dtype=kind, nbytes=n // block * size)
        total += -(-(n // block * size) // 32) * 32
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    w.close()
    os.truncate(path, -(-path.stat().st_size // 32) * 32 + total)
    return str(path)


CASES = (("qwen4exp", "qwen4"), ("qwen4exp", "qwen35"), ("glm5-next", "glm4"), ("glm5-next", "glm5"),
         ("glm5-next", "chatglm-bpe"))


class Files(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.dir = Path(tmp.name)

    def tokenizer(self, arch, pre, template=None):
        path = self.dir / f"{arch}-{pre}-{len(template or '')}.gguf"
        if not path.exists():
            kv = {f"{arch}.block_count": 1, f"{arch}.context_length": 4096, f"{arch}.embedding_length": 64}
            write_gguf(path, arch, pre, {**kv, "tokenizer.chat_template": template} if template else kv)
        return T.make_tokenizer(G.GGUFFile.open(str(path)))


class TokenizerTest(Files):
    def test_same_ids_as_llama_cpp(self):
        for arch, pre in CASES:
            tok = self.tokenizer(arch, pre)
            for text, want in zip(TEXTS, GOLDEN[arch, pre], strict=True):
                with self.subTest(pre=pre, text=text):
                    self.assertEqual(tok.encode(text), want)
                    self.assertEqual(tok.decode(want), text)

    @unittest.skipUnless(os.environ.get("LLAMA_TOKENIZE"), "set LLAMA_TOKENIZE to a llama-tokenize binary")
    def test_llama_cpp_live(self):
        for arch, pre in CASES:
            tok = self.tokenizer(arch, pre)
            for text in TEXTS:
                r = subprocess.run([os.environ["LLAMA_TOKENIZE"], "-m", str(self.dir / f"{arch}-{pre}-0.gguf"), "--stdin",
                                    "--ids", "--no-bos", "--log-disable"], input=text.encode(), capture_output=True, check=True)
                self.assertEqual(tok.encode(text), json.loads(r.stdout.decode().strip().splitlines()[-1]), (pre, text))

    def test_whole_pieces_come_first_only_where_the_file_says_so(self):
        """A Qwen3.8-Flash-Next file has Qwen4's architecture and Qwen 3.5's pre-tokenizer name: the name decides."""
        self.assertEqual(len(self.tokenizer("qwen4exp", "qwen4").encode("hello")), 1)
        self.assertGreater(len(self.tokenizer("qwen4exp", "qwen35").encode("hello")), 1)
        self.assertEqual(len(self.tokenizer("glm5-next", "glm4").encode("hello")), 1)

    def test_digits(self):
        """Qwen reads numbers digit by digit, GLM in threes."""
        self.assertEqual(len(self.tokenizer("qwen4exp", "qwen4").encode("12312")), 5)
        self.assertEqual(len(self.tokenizer("glm5-next", "glm4").encode("12312")), 2)

    def test_where_a_reply_ends(self):
        q, g = self.tokenizer("qwen4exp", "qwen4"), self.tokenizer("glm5-next", "glm4")
        self.assertEqual({q.tokens[i] for i in q.stop_ids}, {"<|endoftext|>", "<|im_end|>"})
        self.assertEqual({g.tokens[i] for i in g.stop_ids},
                         {"<|endoftext|>", "<|user|>", "<|observation|>", "<|assistant|>", "<|system|>"})

    def test_no_start_token(self):
        """Neither model's converter asks for one, though both files name one."""
        for arch, pre in (("qwen4exp", "qwen4"), ("glm5-next", "glm4")):
            tok = self.tokenizer(arch, pre)
            self.assertEqual(tok.bos_text, "")
            self.assertEqual(tok.doc("the"), tok.encode("the"))

    def test_part_of_a_character(self):
        for arch, pre in (("qwen4exp", "qwen4"), ("glm5-next", "glm4")):
            tok = self.tokenizer(arch, pre)
            ids = tok.encode("é")
            self.assertEqual(len(ids), 2)
            self.assertEqual([tok.decode(ids[:1]), tok.decode(ids)], ["\ufffd", "é"])
            self.assertEqual(tok.piece(ids[0]), "\ufffd")


# ------------------------------------------------------------------------------------------------------- chat formats
TURNS = [("user", " Hi\n"), ("assistant", "<think>hm</think>Hello. "), ("user", "Bye")]
QWEN4 = ("<|im_start|>system\nReasoning effort is set to {}.<|im_end|>\n<|im_start|>system\nBe brief.<|im_end|>\n"
         "<|im_start|>user\n Hi\n<|im_end|>\n<|im_start|>assistant\n<think>hm</think>Hello.<|im_end|>\n"
         "<|im_start|>user\nBye<|im_end|>\n<|im_start|>assistant\n{}")
GLM = ("[gMASK]<sop>{}<|system|>Be brief.<|user|> Hi\n<|assistant|><think>hm</think>Hello.<|user|>Bye<|assistant|>{}")
EFFORT = "<|system|>Reasoning Effort: Max"


def jinja(path):
    """render(turns, system, **switches) for a chat template file, or None if it or transformers isn't here."""
    if not path or not Path(path).is_file() or not importlib.util.find_spec("transformers"):
        return None
    from transformers.utils.chat_template_utils import _compile_jinja_template
    template = _compile_jinja_template(Path(path).read_text())

    def render(turns, system=None, **kw):
        msgs = [{"role": "system", "content": system}] if system else []
        for role, text in turns:
            before, _, after = text.rpartition("</think>")
            msgs.append({"role": role, "content": after,
                         **({"reasoning_content": before.removeprefix("<think>")} if before else {})})
        return template.render(messages=msgs, **kw)
    render.template = template
    return render


def trl_template(name):
    spec = importlib.util.find_spec("trl")
    return spec and Path(spec.origin).parent / "chat_templates" / name


class ChatTest(Files):
    def test_qwen4(self):
        tok = self.tokenizer("qwen4exp", "qwen4")
        self.assertEqual(T.render_qwen4("Be brief.", TURNS, True), QWEN4.format("high", "<think>"))
        self.assertEqual(T.render_qwen4("Be brief.", TURNS), QWEN4.format("off", "<think></think>"))
        self.assertEqual(st.render_dialog(tok, "qwen4exp", "Be brief.", TURNS), QWEN4.format("off", "<think></think>"))
        self.assertEqual(tok.chat_prompt("Bye", None, True), "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
                         "<|im_start|>user\nBye<|im_end|>\n<|im_start|>assistant\n<think>")

    def test_glm(self):
        """Its template has no way to turn thinking off; off is written as GLM-5.2's template does it."""
        tok = self.tokenizer("glm5-next", "glm4")
        self.assertEqual(T.render_glm5("Be brief.", TURNS, True), GLM.format(EFFORT, "<think>"))
        self.assertEqual(T.render_glm5("Be brief.", TURNS), GLM.format("", "<think></think>"))
        self.assertEqual(st.render_dialog(tok, "glm5-next", "Be brief.", TURNS), GLM.format("", "<think></think>"))
        self.assertEqual(tok.chat_prompt("Bye", None, True), f"[gMASK]<sop>{EFFORT}<|user|>Bye<|assistant|><think>")

    def test_qwen38_in_a_qwen4_file(self):
        """Qwen3.8-Flash-Next shares Qwen4's architecture name and keeps Qwen 3.5's chat format."""
        tok = self.tokenizer("qwen4exp", "qwen35", template="{%- if x %}{{- '<think>\\n\\n</think>\\n\\n' }}{%- endif %}")
        want = ("<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nBye<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n\n")
        self.assertEqual(tok.chat_prompt("Bye", "Be brief."), want)
        self.assertEqual(st.render_dialog(tok, "qwen4exp", "Be brief.", [("user", "Bye")]), want)

    def test_without_a_template_the_pre_tokenizer_name_tells(self):
        self.assertTrue(self.tokenizer("qwen4exp", "qwen4").chat.qwen4)
        self.assertFalse(self.tokenizer("qwen4exp", "qwen35").chat.qwen4)
        self.assertTrue(self.tokenizer("qwen4exp", "qwen35", template="{{- '<think></think>' }}").chat.qwen4)

    def test_answers_that_talk_about_the_tags(self):
        """Only a block that opens the turn is its thinking: an answer about the tags is kept whole, as the template
        does it. GLM's template cuts at the tags wherever they are, and so do we for GLM."""
        def turn(text):
            return T.render_qwen4(None, [("user", "q"), ("assistant", text), ("user", "r")]).split("assistant\n")[1].split("<|im_end|>")[0]
        about = "Write `<think>` first, then `</think>`."
        self.assertEqual(turn(about), "<think></think>" + about)
        self.assertEqual(turn("<think>why <think></think>Use `</think>` here."), "<think>why <think></think>Use `</think>` here.")
        self.assertEqual(turn("\n<think>\nwhy\n</think>\n\nok"), "<think>why</think>ok")
        self.assertEqual(turn("why</think>ok"), "<think>why</think>ok")         # its <think> was in the prompt
        glm = jinja(trl_template("glm5_3_flash.jinja"))
        for text in (about, "a</think>b</think>c", "<think>a<think>b</think> c ") if glm else ():
            turns = [("user", "q"), ("assistant", text), ("user", "r")]
            self.assertEqual(T.render_glm5(None, turns, True), glm.template.render(
                messages=[{"role": r, "content": t} for r, t in turns], add_generation_prompt=True))

    def test_training_targets_with_their_thinking(self):
        """The prompt already ends with the (empty) thinking block, so an answer's own block isn't written after it."""
        for arch, pre in (("qwen4exp", "qwen4"), ("glm5-next", "glm4")):
            tok = self.tokenizer(arch, pre)
            for target, want in (("<think>hm</think>\nSo long.", "So long."), ("Close it with </think>.", "Close it with </think>.")):
                ids, start = st.encode_example(tok, arch, {"kind": "chat", "turns": [("user", "Bye")], "target": target}, 4096)
                self.assertEqual(tok.decode(ids[start:]), want + {"qwen4exp": "<|im_end|>", "glm5-next": "<|user|>"}[arch])
                self.assertTrue(tok.decode(ids[:start]).endswith("<think></think>"))

    def test_training_examples_are_the_finished_dialog(self):
        ex = {"kind": "chat", "system": "Be brief.", "turns": TURNS, "target": " So long.\n"}
        for arch, pre, want in (("qwen4exp", "qwen4", QWEN4.format("off", "<think></think>So long.<|im_end|>")),
                                ("glm5-next", "glm4", GLM.format("", "<think></think>So long.<|user|>"))):
            tok = self.tokenizer(arch, pre)
            ids, start = st.encode_example(tok, arch, ex, 4096)
            self.assertEqual(tok.decode(ids), want)
            self.assertTrue(want.endswith(tok.decode(ids[start:])))
            self.assertEqual(tok.decode(ids[start:])[:2], "So")
            self.assertIn(ids[-1], tok.stop_ids)

    def test_the_others_are_as_they_were(self):
        tok = self.tokenizer("qwen35", "qwen35")
        want = "<|im_start|>user\nBye<|im_end|>\n<|im_start|>assistant\n<think>\n"
        self.assertEqual(tok.chat_prompt("Bye", None, True), want)
        self.assertEqual(st.render_dialog(tok, "qwen35", None, [("user", "Bye")]), want + "\n</think>\n\n")
        self.assertEqual([st.family(a, tok) for a in ("qwen35", "qwen4exp", "gemma3", "granitemoe", "glm5-next", "llama")],
                         ["qwen", "qwen", "gemma", "granite", "glm", "mistral"])
        self.assertNotIn("<|user|>", st.END_OF_TURN.values())       # openai_api cuts any model's reply at these

    def test_against_the_templates(self):
        root = os.environ.get("LLAMA_CPP")
        qwen = jinja(root and Path(root) / "models" / "templates" / "Qwen4-35B-A3B.jinja")
        glm, glm52 = jinja(trl_template("glm5_3_flash.jinja")), jinja(trl_template("glm5_2.jinja"))
        if not (qwen or glm):
            self.skipTest("needs transformers, and LLAMA_CPP (a checkout) or the trl package")
        for system in (None, "Be brief.", " two\nlines \n"):
            for turns in (TURNS[:1], TURNS, [("user", "a"), ("assistant", "\tb "), ("user", "\n\nc")]):
                if qwen:
                    for think in (True, False):
                        self.assertEqual(T.render_qwen4(system, turns, think),
                                         qwen(turns, system, add_generation_prompt=True, enable_thinking=think))
                if glm:
                    self.assertEqual(T.render_glm5(system, turns, True), glm(turns, system, add_generation_prompt=True))
                    done = glm(turns + [("assistant", "ok")], system)      # as 5.3 writes an answer without thinking
                    self.assertEqual(T.render_glm5(system, turns) + "ok", done.replace(EFFORT, "", 1))
                if glm52:
                    self.assertEqual(T.render_glm5(system, turns), glm52(turns, system, add_generation_prompt=True,
                                                                         enable_thinking=False, clear_thinking=False))


# ---------------------------------------------------------------------------------------------------------- the picker
TENSORS = [("token_embd.weight", (1024, 512), Q.Q8_0),
           *((f"blk.{i}.ffn_up_exps.weight", (8, 256, 512), Q.Q4_K) for i in range(3)),
           *((f"blk.{i}.attn_norm.weight", (512,), Q.F32) for i in range(3))]
N = 1024 * 512 + 3 * 8 * 256 * 512 + 3 * 512
KV = {"general.name": "Tiny", "general.size_label": "35B-A3B", "qwen4exp.block_count": 3, "qwen4exp.expert_count": 8,
      "qwen4exp.embedding_length": 512, "general.file_type": 15}


class PickerTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def split(self, folder, name="Big-Q4_K_M", n=3, **kw):
        k = -(-len(TENSORS) // n)
        return [write_gguf(self.dir / folder / f"{name}-{i + 1:05d}-of-{n:05d}.gguf", kv=kw.get("kv", KV), part=(i, n),
                           tensors=TENSORS[i * k:(i + 1) * k]) for i in range(n)]

    def listed(self, recent=()):
        with mock.patch.object(G, "known_model_folders", lambda: []):
            return {m["name"]: m for m in G.local_models([str(self.dir)], list(recent))}

    def test_one_file(self):
        p = write_gguf(self.dir / "One.gguf", kv=KV, tensors=TENSORS)
        m = self.listed()["One"]
        self.assertEqual((m["size"], m["size_bytes_total"]), (os.path.getsize(p),) * 2)
        self.assertEqual((m["n_params"], m["n_params_from"], m["mem_need"]), (N, "shapes", int(N * 1.1)))
        self.assertEqual((m["arch"], m["layers"], m["d_model"], m["experts"], m["parameter_size"], m["title"], m["quantization"]),
                         ("qwen4exp", 3, 512, 8, "35B-A3B", "Tiny", "Q4_K_M"))
        self.assertFalse({"split", "parts", "missing_parts", "error"} & set(m))

    def test_a_split_model_is_one_entry(self):
        parts = self.split("s")
        ms = self.listed(recent=[parts[2], parts[0]])       # opened before by another of its parts
        self.assertEqual(list(ms), ["Big-Q4_K_M"])
        m = ms["Big-Q4_K_M"]
        self.assertEqual((m["path"], m["split"], m["parts"], m["missing_parts"]), (parts[0], 3, parts, []))
        self.assertEqual(m["size_bytes_total"], sum(map(os.path.getsize, parts)))
        self.assertEqual((m["n_params"], m["n_params_from"]), (N, "shapes"))
        self.assertEqual(G.describe_file(parts[1])["path"], parts[0])

    def test_missing_parts_are_named(self):
        parts = self.split("s")
        os.remove(parts[1])
        m = self.listed()["Big-Q4_K_M"]
        self.assertEqual((m["path"], m["parts"], m["missing_parts"]),
                         (parts[0], [parts[0], parts[2]], ["Big-Q4_K_M-00002-of-00003.gguf"]))
        self.assertEqual((m["n_params"], m["n_params_from"]), (35_000_000_000, "label"))
        os.remove(parts[0])                                 # the one that says what the model is
        m = self.listed()["Big-Q4_K_M"]
        self.assertEqual((m["path"], len(m["missing_parts"]), m["split"]), (parts[2], 2, 3))

    def test_experts_label_is_no_size(self):
        """The converter labels a mixture of experts "experts x (shared weights + one expert)"."""
        kv = {**KV, "general.size_label": "8x1.2M"}
        write_gguf(self.dir / "One.gguf", kv=kv, tensors=TENSORS)
        self.assertEqual(self.listed()["One"]["parameter_size"], G._human(N))
        os.remove(self.split("s", kv=kv)[2])
        m = self.listed()["Big-Q4_K_M"]
        self.assertEqual(m["n_params_from"], "estimate")
        self.assertLess(m["n_params"], 2 * N)

    def test_renamed_part(self):
        os.rename(self.split("s")[0], self.dir / "s" / "Renamed.gguf")
        m = self.listed()["Renamed"]
        self.assertEqual(m["split"], 3)
        self.assertIn("2 more", m["missing_parts"][0])

    def test_quantization_names(self):
        for i, (ft, name, want) in enumerate(((143, "a", "PTQ1_0"), (38, "a", "MXFP4_MOE"), (999, "a", "Q4_K"), (None, "a", "Q4_K"),
                                              (1024, "a", "Q4_K"), (15, "M-UD-Q4_K_XL", "UD-Q4_K_XL"), (7, "M-Q8_0", "Q8_0"))):
            kv = {k: v for k, v in {**KV, "general.file_type": ft}.items() if v is not None}
            write_gguf(self.dir / str(i) / f"{name}.gguf", kv=kv, tensors=TENSORS)
            self.assertEqual(G.describe_file(str(self.dir / str(i) / f"{name}.gguf"))["quantization"], want)

    def test_what_is_not_a_model(self):
        write_gguf(self.dir / "One.gguf", kv=KV, tensors=TENSORS)
        (self.dir / "._One.gguf").write_bytes(b"\0\5\x16\7" + bytes(4092))      # macOS, on an exFAT drive
        write_gguf(self.dir / "imatrix.gguf", kv={"general.type": "imatrix"})
        write_gguf(self.dir / "mmproj-F16.gguf", kv=KV)
        (self.dir / "junk.gguf").write_bytes(b"GGUF" + b"\xff" * 100)
        ms = self.listed()
        self.assertEqual(set(ms), {"One", "junk"})
        self.assertIn("Not a readable GGUF", ms["junk"]["error"])

    def test_half_a_download(self):
        p = write_gguf(self.dir / "One.gguf", kv=KV, tensors=TENSORS)
        os.truncate(p, os.path.getsize(p) - 4096)
        self.assertIn("cut short", self.listed()["One"]["error"])

    def test_header_reader(self):
        """Jumping over the vocabulary gives what reading it gives, also when a token looks like the key after it."""
        p = write_gguf(self.dir / "One.gguf", kv={**KV, "tokenizer.chat_template": "{{ x }}"}, tensors=TENSORS, extra_tokens=5000)
        with open(p, "rb") as f:
            slow = G._Header(f, os.path.getsize(p)).read(jump=False)
        self.assertEqual(G.read_header(p), slow)
        self.assertEqual((slow["params"], slow["end"]), (N, os.path.getsize(p)))
        self.assertEqual(slow["meta"]["tokenizer.chat_template"], "{{ x }}")
        self.assertEqual(G.quick_meta(p), slow["meta"])
        with mock.patch.object(sys.modules[__name__], "vocabulary", lambda a: (
                [*(f"x{i}" for i in range(2000)), "tokenizer.ggml.trap", *(t for t, _ in SPECIAL[a])], [1] * 2006)):
            p = write_gguf(self.dir / "Trap.gguf", kv=KV, tensors=TENSORS)
        with open(p, "rb") as f:
            self.assertEqual(G.read_header(p), G._Header(f, os.path.getsize(p)).read(jump=False))
        self.assertEqual(G.read_header(p)["params"], N)

    def test_keys_between_the_lists_are_not_lost(self):
        """Metadata another tool put among the vocabulary's lists, where the jump over them doesn't look for it."""
        for name, more in (("One", dict(tensors=TENSORS)), ("First", dict(part=(0, 3)))):     # a first part can be all metadata
            for pad in range(0, 32, 5):
                between = {"qwen4exp.vocab_size": 7, "x." + "y" * pad: "z"}
                p = write_gguf(self.dir / f"{name}.gguf", kv=KV, extra_tokens=2000, between=between, **more)
                with open(p, "rb") as f:
                    slow = G._Header(f, os.path.getsize(p)).read(jump=False)
                self.assertEqual(slow["meta"]["qwen4exp.vocab_size"], 7)
                self.assertEqual(G.read_header(p), slow, (name, pad))
                self.assertEqual(G.quick_meta(p), slow["meta"], (name, pad))

    def test_cut_inside_the_list_of_tensors(self):
        p = write_gguf(self.dir / "One.gguf", kv=KV, tensors=TENSORS)
        with open(p, "rb") as f:
            os.truncate(p, f.read().index(b"blk.2.attn_norm") + 30)
        m = self.listed()["One"]
        self.assertEqual(m["arch"], "qwen4exp")
        self.assertIn("cut short", m["error"])

    def test_hundreds_of_files_stay_quick(self):
        """A real vocabulary's header takes 7 MB. Reading 100 of them string by string takes 5 to 20 seconds."""
        p = write_gguf(self.dir / "m0.gguf", kv=KV, tensors=TENSORS, extra_tokens=150_000)
        for i in range(1, 100):
            os.link(p, self.dir / f"m{i}.gguf")
        t = time.time()
        with mock.patch.object(G, "known_model_folders", lambda: []), mock.patch.object(G.os.path, "realpath", str):
            ms = G.local_models([str(self.dir)])
        first, t = time.time() - t, time.time()
        self.assertEqual(len(ms), 100)
        self.listed()
        self.assertLess(first, 15)
        self.assertLess(time.time() - t, 1)

    def test_headers_are_kept_between_runs(self):
        parts, keep = self.split("s"), self.dir / "data"
        keep.mkdir()
        patch = mock.patch.object(G, "known_model_folders", lambda: [])
        patch.start()
        self.addCleanup(patch.stop)
        first = G.local_models([str(self.dir)], cache_dir=keep)
        G._META_CACHE.clear()
        G._KEPT.clear()
        with mock.patch.object(G, "read_header", side_effect=AssertionError("read again")):
            self.assertEqual(G.local_models([str(self.dir)], cache_dir=keep), first)
        os.truncate(parts[0], os.path.getsize(parts[0]) - 4096)             # changed since
        G._META_CACHE.clear()
        G._KEPT.clear()
        self.assertIn("cut short", next(m for m in G.local_models([str(self.dir)], cache_dir=keep) if m["split"])["error"])
        for junk in ("", "[1]", '{"version": 1, "models": [[1]]}', '{"version": 0}'):
            (keep / "model-headers.json").write_text(junk)
            G._META_CACHE.clear()
            G._KEPT.clear()
            self.assertEqual(len(G.local_models([str(self.dir)], cache_dir=keep)), len(first))

    def test_kept_headers_make_room_for_new_ones(self):
        keep = self.dir / "data"
        keep.mkdir()
        with mock.patch.object(G, "known_model_folders", lambda: []), mock.patch.dict(G._HEADERS, most=2):
            for name in ("a", "b", "c", "d"):
                write_gguf(self.dir / f"{name}.gguf", kv=KV, tensors=TENSORS)
                G._META_CACHE.clear()
                G._KEPT.clear()
                G.local_models([str(self.dir)], cache_dir=keep)
                kept = {Path(row[0]).stem for row in json.loads((keep / "model-headers.json").read_text())["models"]}
                self.assertIn(name, kept)

    def ollama(self, parts, gone=()):
        """An Ollama folder with one model whose weights are `parts`, as Ollama stores a split GGUF: a layer each."""
        blobs = self.dir / "ollama" / "blobs"
        blobs.mkdir(parents=True)
        layers = [{"mediaType": "application/vnd.ollama.image.model", "digest": f"sha256:{i:064x}", "size": os.path.getsize(p)}
                  for i, p in enumerate(parts)]
        for i, p in enumerate(parts):
            if i not in gone:
                os.rename(p, blobs / f"sha256-{i:064x}")
        (blobs / "sha256-c0").write_text("{}")
        man = self.dir / "ollama" / "manifests" / "registry.ollama.ai" / "library" / "qwen4" / "35b"
        man.parent.mkdir(parents=True)
        man.write_text(json.dumps({"config": {"digest": "sha256:c0"}, "layers": layers}))
        return mock.patch.object(G, "ollama_model_dirs", lambda: [self.dir / "ollama"])

    def test_ollama_split_model(self):
        parts = self.split("s")
        size = sum(map(os.path.getsize, parts))
        first = str(self.dir / "ollama" / "blobs" / f"sha256-{0:064x}")

        def api(path, payload=None, timeout=10):
            if path == "/api/tags":
                return {"models": [{"name": "qwen4:35b", "size": size + 2, "details": {"parameter_size": "56.1B", "quantization_level": "unknown"}}]}
            return {"modelfile": f"FROM {first}\n", "model_info": {"general.architecture": "qwen4exp", "qwen4exp.block_count": 3}}
        with self.ollama(parts):
            with mock.patch.object(G, "ollama_api", side_effect=OSError):
                off, = G.list_ollama_models()
            with mock.patch.object(G, "ollama_api", api):
                on, = G.list_ollama_models()
        for m in (off, on):
            self.assertEqual((m["path"], len(m["parts"]), m["split"], m["missing_parts"]), (first, 3, 3, []))
            self.assertEqual((m["size_bytes_total"], m["n_params"], m["arch"], m["quantization"]), (size, N, "qwen4exp", "Q4_K_M"))
        self.assertEqual((off["parameter_size"], on["parameter_size"], on["size"]), ("35B-A3B", "56.1B", size + 2))

    def test_ollama_store_by_another_path(self):
        """~/.ollama/models as a link to a drive, or a store only Ollama knows of: still all of the model's parts."""
        parts = self.split("s")
        store = self.dir / "ollama"
        for known, says in ((store, self.dir / "link"), (self.dir / "link", store), (None, store)):
            with self.subTest(known=known, says=says):
                if parts:
                    self.ollama(parts)
                    (self.dir / "link").symlink_to(store)
                    parts = []

                def api(path, payload=None, timeout=10):
                    if path == "/api/tags":
                        return {"models": [{"name": "big:latest"}]}
                    return {"modelfile": f"FROM {says / 'blobs' / f'sha256-{0:064x}'}\n"}
                with mock.patch.object(G, "ollama_model_dirs", lambda: [known] if known else []), mock.patch.object(G, "ollama_api", api):
                    m, = G.list_ollama_models()
                self.assertEqual((m["split"], len(m["parts"]), m["missing_parts"], m["n_params"]), (3, 3, [], N))

    def test_ollama_missing_blob(self):
        with self.ollama(self.split("s"), gone=(1,)), mock.patch.object(G, "ollama_api", side_effect=OSError):
            m, = G.list_ollama_models()
        self.assertEqual((m["split"], m["missing_parts"]), (3, [f"sha256-{1:064x}"]))


if __name__ == "__main__":
    unittest.main()

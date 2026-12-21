"""Variants: a model file plus knowledge packs, planned, built, recorded as a recipe and rebuilt on a newer base —
checked on tiny random models (and metadata-only GGUFs that claim to be Qwen4 and GLM-5.3-Flash).

    cd engine && .venv/bin/python -m unittest tests/variant_test.py -v
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import re
import shlex
import shutil
import socket
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from gguf import GGUFWriter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from periscope import strands as st  # noqa: E402
from periscope.engine import Engine  # noqa: E402
from periscope.packs import PackStore, Teacher  # noqa: E402
from periscope.packs import cli as packs_cli  # noqa: E402
from periscope.packs import jobs  # noqa: E402
from periscope.packs import variant as V  # noqa: E402
from stub_openai import StubOpenAI  # noqa: E402
from tiny_model import write_tiny_gemma  # noqa: E402

PLENTY = 1 << 40      # memory to judge "too big" against, so reasons don't depend on this machine


def write_meta_only(path: str, arch: str, name: str, size_label: str, file_type: int = 7, tensors=None,
                    extra=None) -> str:
    """A GGUF with only metadata and a small tensor: enough to be inspected and fingerprinted, never loaded."""
    w = GGUFWriter(path, arch=arch)
    w.add_name(name)
    w.add_string("general.size_label", size_label)
    w.add_uint32("general.file_type", file_type)       # 7 = Q8_0
    w.add_uint32(f"{arch}.block_count", 1)
    w.add_uint32(f"{arch}.context_length", 262144)
    for k, v in (extra or {}).items():
        w.add_uint16(k, v)
    for tname, arr in (tensors or {"blk.0.attn_norm.weight": np.ones(8, np.float32)}).items():
        w.add_tensor(tname, arr)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=False)
    w.close()
    return path


def write_safetensors_folder(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps({"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]}))
    header = json.dumps({"w": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 24]},
                         "__metadata__": {"format": "pt"}}).encode()
    (folder / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + b"\0" * 24)
    return folder


def dead_url() -> str:
    """A URL nothing listens at (connection refused at once)."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    return f"http://127.0.0.1:{port}/v1"


def answer(E, question):
    ids = E.tok.encode(st.render_dialog(E.tok, E.gf.arch(), None, [("user", question)]))
    return E.tok.decode(E.model.generate(ids, max_new=12, stop_ids=E.tok.stop_ids))


def load(E, path):
    E.load(Path(path).stem, path)
    for _ in range(600):
        if E.status["state"] != "loading":
            break
        time.sleep(0.05)
    assert E.status["state"] == "ready", E.status


class VariantTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="periscope-variant-"))
        cls._env = {k: os.environ.get(k) for k in ("PERISCOPE_DATA", "KNOWLEDGE_PACKS")}
        os.environ["PERISCOPE_DATA"] = str(cls.tmp / "data")      # no settings.json: nothing here names a teacher
        os.environ["KNOWLEDGE_PACKS"] = str(cls.tmp / "unused-packs")
        cls.data = cls.tmp / "data"
        cls.model_a = write_tiny_gemma(str(cls.tmp / "tiny-a.gguf"), seed=0, name="tiny-a")
        cls.model_b = write_tiny_gemma(str(cls.tmp / "tiny-b.gguf"), seed=1, name="tiny-b")   # same shape, other weights
        cls.qwen4 = write_meta_only(str(cls.tmp / "Qwen4-35B-A3B-Q8_0.gguf"), "qwen4exp", "Qwen4 35B A3B", "35B-A3B")
        cls.glm = write_meta_only(str(cls.tmp / "GLM-5.3-Flash-Q8_0.gguf"), "glm5-next", "GLM 5.3 Flash", "320B-A18B")
        cls.E = Engine(str(cls.data))

    @classmethod
    def tearDownClass(cls):
        for k, v in cls._env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def store(self, name: str) -> PackStore:
        return PackStore([self.tmp / name])

    @staticmethod
    def taste(store: PackStore, tests: bool = True):
        """The pack compile_lora_test.py teaches: "say the word" -> pineapple."""
        pack = store.create("Taste")
        pack.add_behaviours([{"turns": [["user", "say the word"]], "accepted": "pineapple", "rejected": "banana",
                              "feedback": "no, the other fruit"}], by="vision")
        fact = pack.add_facts([{"subject": "the word", "relation": "is", "object": "pineapple",
                                "statement": "The word is pineapple."}], by="user")[0]
        pack.add_facts([{"statement": "Proposed facts are not compiled."}], by="teacher")
        pack.write_usage([{"fact_id": fact["id"], "family": "question", "text": "What is the word?", "answer": "pineapple"},
                          {"fact_id": fact["id"], "family": "statement", "text": "The word is pineapple.", "answer": ""},
                          {"fact_id": fact["id"], "family": "cloze", "text": "The word is ___.", "answer": "pineapple"},
                          {"fact_id": "f-unknown", "family": "question", "text": "ignored", "answer": "x"}])
        if tests:
            pack.write_tests([{"id": "p1", "fact_id": fact["id"], "family": "direct", "question": "say the word",
                               "expect": ["pineapple"], "reject": [], "control": False}], [])
        return pack

    # ------------------------------------------------------------------------------------------ inspect

    def test_inspect_compile_capable(self):
        info = V.inspect_model(self.model_a, memory=PLENTY)
        self.assertEqual(info["arch"], "gemma3")
        self.assertEqual(info["family"], "Gemma 3")
        self.assertTrue(info["supported"]["compile"], info["supported"])
        self.assertIsNone(info["supported"]["reason"])
        self.assertTrue(info["retrieval"])
        self.assertEqual(info["methods"], ["compile", "retrieval"])
        self.assertIsNone(info["external_lora"], "Periscope trains this one itself")
        self.assertTrue(info["fingerprint"].startswith("gemma3:"))
        self.assertEqual(info["signature"]["fingerprint"], info["fingerprint"])
        self.assertEqual([f["path"] for f in info["files"]], [self.model_a])
        self.assertGreater(info["params"], 10_000)
        self.assertEqual(info["quant"], "F32")
        self.assertEqual(info["name"], "tiny-a")
        self.assertEqual(info["context_length"], 2048)

    def test_inspect_known_families_get_retrieval_or_an_external_lora(self):
        q = V.inspect_model(self.qwen4, memory=PLENTY)
        self.assertEqual(q["arch"], "qwen4exp")
        self.assertFalse(q["supported"]["compile"])
        self.assertTrue(q["retrieval"])
        reason = q["supported"]["reason"]
        for word in ("Qwen4", "qwen4exp", "later phase", "retrieval", "Spark Swapper", "external-lora",
                     "on your Spark", "--lora", "lora eval --toggle-lora"):
            self.assertIn(word, reason)
        self.assertNotIn("Use retrieval now", reason, "not retrieval only any more")
        self.assertEqual(q["methods"], ["retrieval", "external-lora"])
        self.assertEqual(q["external_lora"]["model"], "qwen4")
        for words in ("DGX Spark with Unsloth on the GGUF you serve", "never run yet", "16-bit LoRA on rented GPUs",
                      "~130 GB", "~56B parameters counting its per-layer n-gram embedding table"):
            self.assertIn(words, q["external_lora"]["train_where"])
        self.assertNotIn("73 GB", q["external_lora"]["train_where"], "a 16-bit LoRA of Qwen4 doesn't fit one Spark")
        self.assertIn("--lora", q["external_lora"]["serve_where"])
        self.assertIn("llama-server --lora", q["serve"])
        self.assertEqual(len(q["supported"]["reasons"]), 1, "with plenty of memory, only the family reason")
        # The 35B-A3B label counts the main weights only: the true size (lora_recipe.QWEN4_SIZE, from Hugging Face's
        # Qwen4 post) is what every figure uses, and the label is shown as a label.
        from periscope.packs import lora_recipe as lr
        z = lr.QWEN4_SIZE
        self.assertEqual((q["params"], q["active_params"]), (int(z["total_b"] * 1e9), int(z["active_b"] * 1e9)))
        self.assertEqual(q["size_label"], "35B-A3B")
        self.assertIn("per-layer n-gram embedding table", q["params_note"])
        self.assertEqual(q["memory_needed"], int(z["total_b"] * 1e9 * V.MEM_PER_WEIGHT))
        self.assertIn(f"Qwen4, {z['total_b']}B parameters, {z['active_b']}B active, size label 35B-A3B, which counts "
                      f"the main weights only", V._model_words(q))
        self.assertNotIn("3B active", V._model_words(q).replace("3.8B active", ""))
        tight = V.inspect_model(self.qwen4, memory=17 * 10 ** 9)
        self.assertIn(f"about {z['total_b'] * V.MEM_PER_WEIGHT:.0f} GB for this model",
                      tight["supported"]["reasons"][-1], "the 'too big' reason is sized from ~56B, not the label's 35B")
        self.assertEqual(q["quant"], "Q8_0")
        self.assertTrue(q["fingerprint"].startswith("qwen4exp:"))
        self.assertIn("llama-server", q["serve_command"])

        g = V.inspect_model(self.glm, memory=128 * 10 ** 9)
        self.assertFalse(g["supported"]["compile"])
        for word in ("GLM-5.3-Flash", "320B", "18B active", "352 GB", "TensorFold", "exllamav3", "no training path",
                     "Retrieval, or a LoRA trained on rented GPUs", "EXL3"):
            self.assertIn(word, g["supported"]["reason"])
        self.assertNotIn("Retrieval only", g["supported"]["reason"])
        self.assertEqual(g["methods"], ["retrieval", "external-lora"])
        self.assertEqual(g["external_lora"]["model"], "glm")
        for word in ("rented GPUs", "8x H200/B200", "Hugging Face Jobs", "~640 GB"):
            self.assertIn(word, g["external_lora"]["train_where"])
        self.assertIn("variant.sh use", g["serve"])
        self.assertIn("one Spark serves one checkpoint", g["external_lora"]["eval"])
        self.assertTrue(any("too big" in r and "128 GB" in r for r in g["supported"]["reasons"]), g["supported"])
        self.assertEqual(g["family"], "GLM-5.3-Flash")
        self.assertIsNone(g["serve_command"], "no made-up command for TensorFold")
        # A smaller model of the same architecture isn't described as GLM-5.3-Flash's 320B, nor labelled as it.
        small = V.inspect_model(write_meta_only(str(self.tmp / "GLM-5.3-Air-Q4_K_M.gguf"), "glm5-next", "GLM 5.3 Air",
                                                "12B-A2B"), memory=128 * 10 ** 9)
        self.assertFalse(small["supported"]["compile"])
        self.assertEqual(len(small["supported"]["reasons"]), 1, small["supported"])
        self.assertIn("glm5-next", small["supported"]["reason"])
        self.assertNotIn("320B", small["supported"]["reason"])
        self.assertNotIn("352 GB", small["supported"]["reason"])
        self.assertNotIn("Retrieval only", small["supported"]["reason"])
        self.assertEqual(small["family"], "GLM (glm5-next architecture)")
        # Its LoRA box is sized from its own parameter count (2 bytes a weight in bf16), not GLM-5.3-Flash's.
        self.assertIn("about 24 GB of bf16 weights", small["external_lora"]["train_where"])
        self.assertNotIn("8x H200", small["external_lora"]["train_where"])

        # A supported family that's too big: Engine.why_not's own words.
        big = V.inspect_model(self.model_a, memory=1000)
        self.assertFalse(big["supported"]["compile"])
        self.assertIn("Too big", big["supported"]["reason"])

    def test_glm_sizes_agree_and_follow_the_parameter_count(self):
        """Every size figure for a glm5-next model comes from its own parameter count by one formula (a byte a weight
        at 8-bit plus a tenth: V.MEM_PER_WEIGHT): the family's wording, the "too big" reason, memory_needed and the
        plan's one-line method all say the same number (they used to say 314 GB and 352 GB for the same model), and
        a 1B model of that architecture isn't labelled GLM-5.3-Flash."""
        for label, params, active in (("320B-A18B", 320e9, 18e9), ("355B-A32B", 355e9, 32e9)):
            with self.subTest(label=label):
                path = write_meta_only(str(self.tmp / f"glm-{label}.gguf"), "glm5-next", "GLM 5.3 Flash", label)
                g = V.inspect_model(path, memory=17 * 10 ** 9)
                self.assertEqual(g["memory_needed"], int(params * V.MEM_PER_WEIGHT))
                gb = f"{g['memory_needed'] / 1e9:.0f} GB"                          # 352 GB, 390 GB
                first, too_big = g["supported"]["reasons"]
                self.assertIn(f"is a {params / 1e9:.0f}B-parameter mixture of experts with {active / 1e9:.0f}B active: "
                              f"about {gb} at 8-bit ({V.MEM_NOTE})", first)
                self.assertIn(f"about {gb} for this model", too_big)
                self.assertIn("this machine has 17 GB", too_big)
                self.assertEqual(set(re.findall(r"(\d+) GB", first + too_big)) - {"0", "17"}, {gb.split()[0]},
                                 "one figure for the model's size")
                self.assertEqual(g["family"], "GLM-5.3-Flash")
                store = self.store(f"packs-glm-{label}")
                self.taste(store)
                summary = V.plan(path, ["taste"], store, target_url=dead_url(), data=self.data,
                                 memory=17 * 10 ** 9)["summary"]
                self.assertIn(f"Method: retrieval (GLM-5.3-Flash ('glm5-next', {params / 1e9:.0f}B parameters, "
                              f"~{gb} at 8-bit)", summary)
        tiny = V.inspect_model(write_meta_only(str(self.tmp / "glm5next-tiny.gguf"), "glm5-next", "glm5 tiny", "1B"),
                               memory=17 * 10 ** 9)
        self.assertEqual(tiny["family"], "GLM (glm5-next architecture)")
        self.assertNotIn("GLM-5.3-Flash", " ".join(tiny["supported"]["reasons"]))
        self.assertEqual(tiny["memory_needed"], int(1e9 * V.MEM_PER_WEIGHT))
        self.assertIn("GLM (glm5-next architecture), 1B parameters", V._model_words(tiny))

    def test_qwen4_and_recipe_figures_agree_with_lora_recipe(self):
        """The sizes and folders the plan's text names are lora_recipe's own (QWEN4_SIZE, RECIPES_DIR, HOME_ONLY), so
        the variant and the recipe it writes never say two different things."""
        from periscope.packs import lora_recipe as lr
        z = lr.QWEN4_SIZE
        for text in (V.QWEN4_16BIT_MEMORY, V.EXTERNAL_LORA["qwen4"]["train_where"]):
            self.assertIn(f"~{z['lora16_gb']} GB", text)
            self.assertIn(f"~{z['total_b']}B parameters", text)
        self.assertIn(f"~{z['bf16_gb']} GB in bf16", V.QWEN4_16BIT_MEMORY)
        self.assertIn(f"about {z['lora16_ple_off_gb']} GB", V.QWEN4_16BIT_MEMORY)
        self.assertIn(f"{z['spark_gb']} GB", V.QWEN4_16BIT_MEMORY)
        self.assertEqual(V.REMOTE_LORA, f"~/{lr.RECIPES_DIR}")
        self.assertEqual(V._lora_home(self.store("packs-figures"), self.taste(self.store("packs-figures"))).name,
                         lr.RECIPES_DIR)

    def test_inspect_split_and_safetensors(self):
        a = write_meta_only(str(self.tmp / "tiny-split-00001-of-00002.gguf"), "gemma3", "split", "1M",
                            tensors={"blk.0.attn_norm.weight": np.ones(8, np.float32)}, extra={"split.count": 2})
        write_meta_only(str(self.tmp / "tiny-split-00002-of-00002.gguf"), "gemma3", "split", "1M",
                        tensors={"blk.1.attn_norm.weight": np.ones(8, np.float32)}, extra={"split.count": 2})
        info = V.inspect_model(a, memory=PLENTY)
        self.assertEqual(len(info["files"]), 2)
        second = V.inspect_model(self.tmp / "tiny-split-00002-of-00002.gguf", memory=PLENTY)
        self.assertEqual(second["path"], a, "llama.cpp loads a split model from its first part only")
        self.assertIn(f"-m {a} ", second["serve_command"])
        self.assertEqual(second["fingerprint"], info["fingerprint"])
        self.assertFalse(info["supported"]["compile"])
        self.assertIn("split", info["supported"]["reason"])
        self.assertIn("llama-gguf-split", info["supported"]["reason"])
        self.assertTrue(info["fingerprint"], "all parts are fingerprinted together")

        lonely = write_meta_only(str(self.tmp / "lonely-00001-of-00003.gguf"), "qwen4exp", "lonely", "35B-A3B")
        info = V.inspect_model(lonely, memory=PLENTY)
        self.assertFalse(info["supported"]["compile"])
        self.assertIn("missing", info["supported"]["reasons"][0])
        self.assertIsNone(info["fingerprint"])
        self.assertIn("not every part", info["fingerprint_error"])

        folder = write_safetensors_folder(self.tmp / "hf-qwen3")
        info = V.inspect_model(folder, memory=PLENTY)
        self.assertEqual(info["format"], "safetensors")
        self.assertEqual(info["params"], 6)
        self.assertEqual(info["arch"], "qwen3")
        self.assertFalse(info["supported"]["compile"])
        self.assertIn("safetensors", info["supported"]["reason"])
        self.assertIn("GGUF", info["supported"]["reason"])
        self.assertTrue(info["retrieval"])
        self.assertEqual(info["methods"], ["retrieval"], "Qwen3 has no external-lora path")
        # A Hugging Face folder of Qwen4 (config.json model_type qwen4...) gets the LoRA path, trained on that folder.
        hf = write_safetensors_folder(self.tmp / "hf-qwen4")
        (hf / "config.json").write_text(json.dumps({"model_type": "qwen4_exp"}))
        info = V.inspect_model(hf, memory=PLENTY)
        self.assertEqual(info["methods"], ["retrieval", "external-lora"])
        self.assertEqual(info["external_lora"]["model"], "qwen4")

        with self.assertRaises(FileNotFoundError):
            V.inspect_model(self.tmp / "nope.gguf")
        junk = self.tmp / "junk.gguf"
        junk.write_bytes(b"not a model")
        with self.assertRaises(V.VariantError):
            V.inspect_model(junk)

    # ------------------------------------------------------------------------------------------ plan

    def test_plan_steps_commands_and_missing(self):
        store = self.store("packs-plan")
        taste = self.taste(store, tests=False)
        dead = dead_url()
        p = V.plan(self.model_a, ["taste"], store, name="tiny-a-taste", cfg={"steps": 150, "lr": 5e-3},
                   teacher=Teacher(base_url=dead, model="big", retries=0), register=False, data=self.data,
                   memory=PLENTY)
        self.assertEqual(p["format"], V.PLAN_FORMAT)
        self.assertEqual(p["method"], "compile")
        self.assertEqual(p["slug"], "tiny-a-taste")
        self.assertEqual(p["packs"][0]["key"], "taste")
        self.assertEqual(p["packs"][0]["version"], taste.version)
        self.assertEqual(p["packs"][0]["counts"]["proposed_facts"], 1)
        ids = [s["id"] for s in p["steps"]]
        self.assertEqual(ids, ["inspect", "build-tests-taste", "build", "try"])
        by = {s["id"]: s for s in p["steps"]}
        pk = f"--packs {store.home}"          # not the default pack folder: every command names it
        self.assertEqual(by["inspect"]["command"], f"python -m periscope.packs fingerprint {self.model_a}")
        # The teacher the plan checked is the one the command and the route use.
        self.assertEqual(by["build-tests-taste"]["command"],
                         f"python -m periscope.packs {pk} build-tests taste --teacher-url {dead} --teacher-model big")
        self.assertEqual(by["build-tests-taste"]["route"],
                         {"method": "POST", "path": "/packs/taste/tests",
                          "body": {"teacher": {"base_url": dead, "model": "big"}}})
        args = packs_cli.build_parser().parse_args(shlex.split(by["build-tests-taste"]["command"])[3:])
        self.assertEqual(packs_cli._store(args).home, store.home)
        self.assertEqual(jobs.resolve_teacher(taste, packs_cli._teacher_override(args)).base_url, dead)
        self.assertTrue(by["build-tests-taste"]["needs"]["teacher"])
        self.assertFalse(by["build-tests-taste"]["can_run_now"], "the teacher isn't answering")
        self.assertIn("isn't answering", by["build-tests-taste"]["blocked_by"][0])
        self.assertEqual(by["build"]["command"], f"python -m periscope.packs.variant {pk} build --model "
                         f"{self.model_a} --name tiny-a-taste taste --no-register --steps 150 --lr 0.005")
        self.assertEqual(by["build"]["route"]["path"], "/variants/build")
        self.assertEqual(by["build"]["route"]["body"]["packs"], ["taste"])
        self.assertFalse(by["build"]["can_run_now"])
        self.assertTrue(by["build"]["needs"]["model_loaded"])
        self.assertTrue(by["build"]["needs"]["tests"])
        whats = [m["what"] for m in p["missing"]]
        self.assertTrue(any("no tests yet" in w for w in whats), whats)
        self.assertTrue(any("no teacher answering" in w for w in whats), whats)
        self.assertFalse(p["ready"])
        self.assertTrue(any("proposed facts" in w for w in p["warnings"]), p["warnings"])
        self.assertEqual(p["outputs"]["gguf"], str(self.data / "projects" / "tiny-a" / "exports" / "tiny-a-taste.gguf"))
        self.assertIsNone(p["outputs"]["ollama"])
        self.assertTrue(p["outputs"]["modelfile"].endswith("variants/tiny-a-taste/Modelfile"))
        lines = p["summary"].splitlines()
        self.assertTrue(5 <= len(lines) <= 8, p["summary"])
        self.assertIn("Method: compile", p["summary"])
        self.assertIn("Missing:", p["summary"])
        self.assertIn("Next:", p["summary"])
        self.assertFalse((store.home / "variants").exists(), "planning writes nothing")

        # A teacher that answers: the test-writing step can run now.
        with StubOpenAI(StubOpenAI.scripted([])) as srv:
            p2 = V.plan(self.model_a, ["taste"], store, teacher=Teacher(base_url=srv.url, model="teacher"),
                        register=False, data=self.data, memory=PLENTY)
        self.assertTrue(next(s for s in p2["steps"] if s["id"] == "build-tests-taste")["can_run_now"])
        self.assertEqual(p2["name"], "tiny-a-taste", "default name: model plus packs")
        self.assertIn(f"Next: python -m periscope.packs {pk} build-tests taste --teacher-url {srv.url} "
                      f"--teacher-model teacher", p2["summary"])

        # With tests written, the build itself is ready, and no teacher is contacted.
        taste.write_tests([{"id": "p1", "fact_id": taste.facts()[0]["id"], "family": "direct",
                            "question": "say the word", "expect": ["pineapple"], "control": False}], [])
        p3 = V.plan(self.model_a, ["taste"], store, register=False, data=self.data, memory=PLENTY)
        self.assertEqual(p3["teacher"], {})
        self.assertTrue(p3["ready"], p3["missing"])
        self.assertTrue(next(s for s in p3["steps"] if s["id"] == "build")["can_run_now"])
        self.assertIn("Ready: nothing is missing.", p3["summary"])

        # A pack with nothing confirmed: a step for you, and it blocks.
        empty = store.create("Draft")
        empty.add_facts([{"statement": "Godot 4 renamed KinematicBody2D to CharacterBody2D."}], by="teacher")
        p4 = V.plan(self.model_a, ["taste", "draft"], store, teacher=False, register=False, data=self.data,
                    memory=PLENTY)
        confirm = next(s for s in p4["steps"] if s["id"] == "confirm-draft")
        self.assertTrue(confirm["needs"]["you"])
        self.assertEqual(confirm["command"], f"python -m periscope.packs {pk} facts draft --status proposed")
        self.assertEqual(confirm["route"]["body"]["ids"], [empty.all_facts()[0]["id"]])
        self.assertTrue(any(m["blocking"] and "no confirmed facts" in m["what"] for m in p4["missing"]))
        # An empty pack: what to do, but no runnable placeholder (run as printed, it would add a junk fact).
        store.create("Blank")
        p5 = V.plan(self.qwen4, ["blank"], store, teacher=False, data=self.data, memory=PLENTY, check=False)
        add = next(s for s in p5["steps"] if s["id"] == "add-blank")
        self.assertIsNone(add["command"])
        self.assertIn("add-fact blank", add["why"])
        self.assertNotIn("add-fact", p5["summary"])
        self.assertIn("Next: Give Blank something to teach", p5["summary"])
        self.assertNotIn(None, V._commands(p5))
        with self.assertRaises(KeyError):
            V.plan(self.model_a, ["no-such-pack"], store, data=self.data)

    def test_plan_retrieval_only(self):
        store = self.store("packs-plan-retrieval")
        self.taste(store)
        dead = dead_url()
        p = V.plan(self.qwen4, ["taste"], store, target_url=dead, target_model="qwen4-35b", data=self.data,
                   memory=PLENTY)
        self.assertEqual(p["method"], "retrieval")
        self.assertEqual(p["methods"], ["retrieval", "external-lora"])
        self.assertIn("later phase", p["why"])
        # Retrieval's steps, then the external-lora path (listed so you can see it before choosing it).
        self.assertEqual([s["id"] for s in p["steps"]],
                         ["inspect", "serve", "vision", "score-taste", "record", "lora-export", "lora-recipe",
                          "lora-copy", "lora-train", "lora-train-fallback", "lora-train-cloud", "lora-serve",
                          "lora-eval", "lora-keep"])
        self.assertEqual([s["method"] for s in p["steps"][:5]], [None, "retrieval", "retrieval", "retrieval",
                                                                 "retrieval"])
        self.assertTrue(all(s["method"] == "external-lora" for s in p["steps"][5:]))
        score = p["steps"][3]
        self.assertEqual(score["command"], f"python -m periscope.packs --packs {store.home} score taste --target-url "
                                           f"{dead} --model qwen4-35b --fingerprint {self.qwen4}")
        self.assertNotIn("warning", score, "a pack that isn't from personal copies: no privacy warning")
        self.assertEqual(p["target"], {"url": dead, "model": "qwen4-35b"})
        self.assertEqual(score["route"]["body"]["target"], {"base_url": dead, "model": "qwen4-35b"})
        self.assertFalse(score["can_run_now"], "nothing serves the model")
        self.assertTrue(any("start the model's server" in b for b in score["blocked_by"]))
        self.assertIsNone(p["outputs"]["gguf"])
        self.assertTrue(p["outputs"]["note"].endswith("HOW-TO-USE.md"))
        self.assertIn("Method: retrieval (Periscope can't train Qwen4 ('qwen4exp') in place yet", p["summary"])
        self.assertIn("Or a LoRA of your own (--method external-lora)", p["summary"])
        self.assertIn("Nothing of this path has run on Qwen4, a DGX Spark or a real cloud service yet", p["summary"])
        self.assertIn("Next: llama-server", p["summary"], "retrieval's first step, not the LoRA path's")
        self.assertTrue(p["ready"], "retrieval needs nothing it doesn't have")
        with StubOpenAI(StubOpenAI.scripted([])) as srv:
            p2 = V.plan(self.qwen4, ["taste"], store, target_url=srv.url, data=self.data, memory=PLENTY)
        self.assertTrue(next(s for s in p2["steps"] if s["id"] == "score-taste")["can_run_now"])

        g = V.plan(self.glm, ["taste"], store, target_url=dead, data=self.data, memory=PLENTY)
        self.assertEqual(g["method"], "retrieval")
        self.assertIsNone(next(s for s in g["steps"] if s["id"] == "serve")["command"])

    # ------------------------------------------------------------------------------------------ build and rebuild

    def test_build_rebuild_and_reuse(self):
        store = self.store("packs-build")
        taste = self.taste(store)
        # A second pack, compiled together with the first. (A tiny random model learns one answer to two prompts
        # in 150 steps; two unrelated answers need far more.) Its test's id clashes with Taste's.
        fruit = store.create("Fruit")
        fruit.add_behaviours([{"turns": [["user", "say the fruit"]], "accepted": "pineapple"}], by="vision")
        ff = fruit.add_facts([{"subject": "the fruit", "relation": "is", "object": "pineapple",
                               "statement": "The fruit is pineapple."}], by="user")[0]
        fruit.write_tests([{"id": "p1", "fact_id": ff["id"], "family": "direct", "question": "say the fruit",
                            "expect": ["pineapple"], "control": False}], [])
        E = self.E
        cfg = {"steps": 150, "lr": 5e-3, "rank": 8}
        p = V.plan(self.model_a, ["taste", "fruit"], store, name="tiny-a-taste", cfg=cfg, teacher=False,
                   register=False, data=self.data, memory=PLENTY)
        self.assertTrue(p["ready"], p["missing"])
        lines = []
        res = V.build(E, p, "tiny-a-taste", register=False, log=lines.append, store=store)
        self.assertEqual(res["method"], "compile")
        self.assertTrue(res["trained"])
        self.assertFalse(res["reused"])
        self.assertTrue(res["verdict"]["promote"], res["verdict"])
        self.assertTrue(res["promoted"])
        out = res["output"]
        self.assertTrue(Path(out["gguf"]).exists())
        self.assertIsNone(out["ollama"])
        # One combined pack: the union of both packs' tests (the clashing probe id renamed), trained as one strand.
        comb = res["combined"]
        self.assertEqual(comb["probes"], 2)
        self.assertEqual(comb["renamed"]["probes"], [{"pack": "fruit", "from": "p1", "to": "p1~fruit"}])
        self.assertEqual(comb["examples"], sum(x["examples"] for x in comb["packs"]))
        self.assertTrue(any(d["what"] == "proposed facts" and d["pack"] == "taste" for d in comb["dropped"]))
        self.assertTrue(any(d["what"] == "training items" for d in comb["dropped"]))
        self.assertEqual(res["scorecard"]["probes"]["scored"], 2)
        # The Modelfile and llama-server command are next to the recipe.
        mf = (Path(res["path"]) / "Modelfile").read_text()
        self.assertIn(f"FROM {out['gguf']}", mf)
        self.assertIn("No chat template", mf)
        sh = (Path(res["path"]) / "llama-server.sh").read_text()
        self.assertIn(f"llama-server -m {out['gguf']} --jinja --alias tiny-a-taste -c 2048", sh)
        self.assertTrue(os.access(Path(res["path"]) / "llama-server.sh", os.X_OK))
        # The recipe.
        rec = json.loads((store.home / "variants" / "tiny-a-taste" / "variant.json").read_text())
        self.assertEqual(rec["format"], "model-variant/1")
        self.assertEqual((rec["name"], rec["slug"], rec["method"]), ("tiny-a-taste", "tiny-a-taste", "compile"))
        self.assertEqual(rec["base"]["path"], self.model_a)
        self.assertEqual(rec["base"]["arch"], "gemma3")
        self.assertEqual(rec["base"]["fingerprint"], p["base"]["fingerprint"])
        self.assertEqual([(x["key"], x["id"], x["version"]) for x in rec["packs"]],
                         [("taste", taste.id, taste.version), ("fruit", fruit.id, fruit.version)])
        self.assertEqual(rec["cfg"], cfg)
        self.assertEqual(len(rec["outputs"]), 1)
        o = rec["outputs"][0]
        for k in ("at", "gguf", "ollama", "modelfile", "scorecard_id", "verdict", "base_fingerprint"):
            self.assertIn(k, o)
        self.assertTrue(o["scorecard_id"])
        self.assertEqual(o["base_fingerprint"], p["base"]["fingerprint"])
        # The engine is back to the base: no strand live, no merge left in its project.
        self.assertFalse(st.live(E.model))
        self.assertEqual(E.project["edits"], [])
        self.assertNotIn("pineapple", answer(E, "say the word"))
        # PackStore still sees only the packs; the variant is listed as one.
        self.assertEqual(sorted(x.slug for x in store.list()), ["fruit", "taste"])
        self.assertEqual([v["slug"] for v in V.list_variants(store)], ["tiny-a-taste"])
        self.assertEqual(V.get_variant(store, "tiny-a-taste")["name"], "tiny-a-taste")
        with self.assertRaises(KeyError):
            V.get_variant(store, "nope")
        # Permanent: the exported file alone, loaded fresh, gives what the packs taught.
        fresh = Engine(str(self.tmp / "data-fresh"))
        load(fresh, out["gguf"])
        self.assertFalse(st.live(fresh.model))
        self.assertIn("pineapple", answer(fresh, "say the word"))

        # A newer base: same shape, other weights -> compiled afresh, not reused; both bases in the history.
        res2 = V.rebuild(E, "tiny-a-taste", self.model_b, register=False, store=store)
        self.assertEqual(res2["lineage"]["lineage"], "same-shape")
        self.assertTrue(res2["trained"])
        self.assertFalse(res2["reused"])
        self.assertIn("same-shape", res2["output"]["reuse_reason"])
        self.assertEqual(os.path.realpath(E.model_info["path"]), os.path.realpath(self.model_b))
        rec = V.get_variant(store, "tiny-a-taste")
        self.assertEqual(rec["base"]["path"], self.model_b)
        self.assertEqual(len(rec["outputs"]), 2)
        rebase = [h for h in rec["history"] if h["what"].startswith("rebased")]
        self.assertEqual(len(rebase), 1)
        self.assertEqual(rebase[0]["from"]["path"], self.model_a)
        self.assertEqual(rebase[0]["to"]["path"], self.model_b)
        self.assertEqual(rebase[0]["lineage"], "same-shape")
        self.assertNotEqual(rec["outputs"][0]["gguf"], rec["outputs"][1]["gguf"], "each base keeps its own file")
        self.assertTrue(res2["promoted"], res2["verdict"])
        self.assertTrue(Path(res2["output"]["gguf"]).exists())

        # The same checkpoint again (a copy of the file): the last strand applies as it is, so nothing is trained.
        copy = str(self.tmp / "tiny-b-copy.gguf")
        shutil.copyfile(self.model_b, copy)
        strands_before = sorted((self.data / "strands").rglob("*.npz"))
        res3 = V.rebuild(E, "tiny-a-taste", copy, register=False, store=store)
        self.assertEqual(res3["lineage"]["lineage"], "identical")
        self.assertTrue(res3["reused"], res3["output"].get("reuse_reason"))
        self.assertFalse(res3["trained"])
        self.assertEqual(sorted((self.data / "strands").rglob("*.npz")), strands_before, "no new fit")
        self.assertTrue(res3["verdict"]["promote"], res3["verdict"])
        self.assertTrue(res3["promoted"])
        fresh3 = Engine(str(self.tmp / "data-fresh3"))
        load(fresh3, res3["output"]["gguf"])
        self.assertIn("pineapple", answer(fresh3, "say the word"))
        self.assertEqual(len(V.get_variant(store, "tiny-a-taste")["outputs"]), 3)
        self.assertFalse(st.live(E.model))
        self.assertEqual(E.project["edits"], [])

    def test_build_sets_aside_and_restores_edits(self):
        """Edits on the loaded model are set aside for the compile (pristine base) and put back afterwards."""
        store = self.store("packs-edits")
        self.taste(store)
        E = Engine(str(self.tmp / "data-edits"))
        load(E, self.model_a)
        norm = "blk.0.attn_norm.weight"          # not a projection: a strand never touches it
        E.add_edit({"tensor": norm, "op": "scale", "k": 3.0, "x0": 0, "x1": 63})
        edits = [dict(e) for e in E.project["edits"]]
        from periscope.gguf_io import GGUFFile
        original = GGUFFile.open(self.model_a).load(norm)
        self.assertTrue(np.allclose(E.edit_cache[norm], original * 3.0))
        p = V.plan(self.model_a, ["taste"], store, name="edits", cfg={"steps": 20, "lr": 5e-3}, teacher=False,
                   register=False, data=E.data_dir, memory=PLENTY)
        res = V.build(E, p, "edits", register=False, store=store, force=True)
        self.assertTrue(res["promoted"], "forced")
        self.assertEqual(res["output"]["engine_restored"]["restored_edits"], 1)
        self.assertEqual(E.project["edits"], edits, "the person's own edit is back")
        self.assertTrue(np.allclose(E.edit_cache[norm], original * 3.0))
        self.assertFalse((Path(res["path"]) / V.BACKUP_FILE).exists(), "the safety copy is removed once restored")
        exported = GGUFFile.open(res["output"]["gguf"])
        self.assertTrue(np.array_equal(exported.load(norm), original), "the set-aside edit isn't baked into the variant")
        if res["output"]["forced"]:
            self.assertIn("Promoted with force", (Path(res["path"]) / "Modelfile").read_text())
        else:
            self.assertTrue(res["verdict"]["promote"])

    def test_build_refuses_early(self):
        store = self.store("packs-refuse")
        self.taste(store, tests=False)
        E = Engine(str(self.tmp / "data-refuse"))
        p = V.plan(self.model_a, ["taste"], store, name="no-tests", teacher=False, register=False, data=E.data_dir,
                   memory=PLENTY)
        with self.assertRaises(V.VariantError) as cm:
            V.build(E, p, "no-tests", register=False, store=store)
        self.assertIn(f"python -m periscope.packs --packs {store.home} build-tests taste", str(cm.exception))
        self.assertIsNone(E.model, "nothing was loaded")
        if shutil.which("ollama") is None:
            store.get("taste").write_tests([{"id": "p1", "fact_id": store.get("taste").facts()[0]["id"],
                                             "family": "direct", "question": "say the word", "expect": ["pineapple"]}])
            with self.assertRaises(V.VariantError) as cm:
                V.build(E, p, "no-tests", register=True, store=store)
            self.assertIn("Ollama", str(cm.exception))
            self.assertIsNone(E.model)
        with self.assertRaises(V.VariantError):
            V.build(E, {"format": "something-else"}, "x", store=store)

    def test_retrieval_only_build_writes_a_note_and_trains_nothing(self):
        store = self.store("packs-retrieval")
        pack = self.taste(store)
        book = "Godot 4 Game Development Projects"
        pack.set_meta(license="personal-copy", contains_personal_copies=True,
                      personal_copies=[{"title": book, "doc": "godot-4-projects-1a2b3c"}])
        E = Engine(str(self.tmp / "data-retrieval"))
        p = V.plan(self.qwen4, ["taste"], store, name="qwen4-godot", target_url=dead_url(), data=E.data_dir,
                   memory=PLENTY)
        self.assertTrue(p["private"])
        self.assertEqual(p["books"], [book])
        self.assertIn("personal copies", p["warnings"][0])
        self.assertIn(book, p["warnings"][0])
        self.assertIn("Private:", p["summary"])
        # The same rule as PackStore.export: contains_personal_copies alone makes a pack private.
        other = store.create("Notes")
        other.add_facts([{"statement": "Godot's 3D forward is -Z."}], by="user")
        other.set_meta(contains_personal_copies=True)
        self.assertTrue(V.plan(self.qwen4, ["notes"], store, target_url=dead_url(), data=E.data_dir,
                               memory=PLENTY)["private"])
        self.assertFalse(V.plan(self.qwen4, [store.create("Plain")], store, target_url=dead_url(), data=E.data_dir,
                                memory=PLENTY)["private"])
        res = V.build(E, p, "qwen4-godot", store=store)
        self.assertEqual(res["method"], "retrieval")
        self.assertFalse(res["trained"])
        self.assertFalse(res["promoted"])
        self.assertIsNone(E.model, "nothing loaded")
        self.assertFalse((self.tmp / "data-retrieval" / "strands").exists(), "nothing trained")
        note = Path(res["note"]).read_text()
        self.assertIn("Vision", note)
        self.assertIn(f"python -m periscope.packs --packs {store.home} score taste", note)
        self.assertIn("later phase", note)
        self.assertIn("Private", note)
        self.assertIn(book, note)
        self.assertIn(f"python -m periscope.packs.variant --packs {store.home} rebuild qwen4-godot --model "
                      f"/path/to/model.gguf --data {E.data_dir}", note)
        rec = V.get_variant(store, "qwen4-godot")
        self.assertEqual(rec["method"], "retrieval")
        self.assertTrue(rec["private"])
        self.assertEqual(rec["base"]["arch"], "qwen4exp")
        self.assertIsNone(rec["outputs"][0]["gguf"])
        self.assertEqual(rec["outputs"][0]["note"], res["note"])
        self.assertFalse((Path(res["path"]) / "combined").exists(), "no combined pack: nothing is compiled")
        # Rebuilt onto GLM: still retrieval, with GLM's reason; both bases recorded.
        res2 = V.rebuild(E, "qwen4-godot", self.glm, store=store)
        self.assertEqual(res2["method"], "retrieval")
        self.assertEqual(res2["lineage"]["lineage"], "different")
        self.assertIn("GLM-5.3-Flash", Path(res2["note"]).read_text())
        rec = V.get_variant(store, "qwen4-godot")
        self.assertEqual(rec["base"]["arch"], "glm5-next")
        self.assertEqual([h["what"] for h in rec["history"]].count("rebased onto a new base model"), 1)

    # ------------------------------------------------------------------------------------------ external-lora

    def test_plan_external_lora_qwen4_steps_and_commands(self):
        store = self.store("packs-ext-qwen4")
        self.taste(store)
        spark = "http://spark.local:8080/v1"
        p = V.plan(self.qwen4, ["taste"], store, name="qwen4-lora", data=self.data, memory=PLENTY, check=False,
                   method="external-lora", target_url=spark, target_model="qwen4-35b-a3b",
                   base_hf="/models/Qwen4-35B-A3B")
        self.assertEqual(p["method"], "external-lora")
        ext = p["external_lora"]
        # The Spark's route by default (a 16-bit LoRA of Qwen4 needs ~130 GB); the 16-bit LoRA is the fallback.
        self.assertEqual((ext["model"], ext["route"], ext["fallback_route"]), ("qwen4", "gguf", "lora16"))
        self.assertIn("fits the Spark", ext["route_why"])
        self.assertIn("~130 GB", ext["route_why"])
        lora_dir = store.home / "_lora" / "variant-qwen4-lora"
        self.assertEqual(ext["lora_dir"], str(lora_dir))
        self.assertEqual(p["outputs"]["lora_recipe"], str(lora_dir))
        by = {s["id"]: s for s in p["steps"]}
        pk = f"--packs {store.home}"
        self.assertEqual(by["lora-recipe"]["command"],
                         f"python -m periscope.packs.variant {pk} build --model {self.qwen4} --name qwen4-lora taste "
                         f"--method external-lora --base-hf /models/Qwen4-35B-A3B --target-url {spark} "
                         f"--target-model qwen4-35b-a3b")
        self.assertTrue(by["lora-recipe"]["can_run_now"])
        self.assertEqual(by["lora-recipe"]["route"]["body"]["method"], "external-lora")
        self.assertEqual(by["lora-recipe"]["route"]["body"]["base_hf"], "/models/Qwen4-35B-A3B")
        self.assertIn(f"python -m periscope.packs {pk} lora recipe --model qwen4 --packs taste --out {lora_dir} "
                      f"--base-gguf {self.qwen4} --base-hf /models/Qwen4-35B-A3B`", by["lora-recipe"]["why"])
        self.assertTrue(by["lora-export"]["optional"])
        self.assertEqual(by["lora-export"]["command"], f"python -m periscope.packs {pk} export-training taste --out "
                                                       f"{store.home / 'variants' / 'qwen4-lora' / 'training-export'}")
        self.assertEqual(by["lora-copy"]["command"], f"rsync -a {lora_dir}/ spark:~/_lora/variant-qwen4-lora/")
        self.assertIsNone(by["lora-train"]["command"], "the exact command comes from the recipe, once it is written")
        self.assertEqual(by["lora-train"]["what"], "Train the adapter on your Spark: Unsloth on the GGUF you serve")
        self.assertIn("about 8 GB", by["lora-train"]["why"])
        self.assertIn("never run yet", by["lora-train"]["why"])
        self.assertEqual(by["lora-train-fallback"]["alternative_to"], "lora-train")
        self.assertIn("not one Spark", by["lora-train-fallback"]["what"])
        self.assertIn("~130 GB", by["lora-train-fallback"]["why"])
        self.assertNotIn("73 GB", json.dumps(p), "the old figure is gone everywhere")
        self.assertEqual(by["lora-train-cloud"]["alternative_to"], "lora-train")
        self.assertEqual(by["lora-train-cloud"]["command"],
                         f"python -m periscope.packs {pk} lora cloud plan {lora_dir} --provider hf-jobs")
        self.assertEqual(by["lora-train-cloud"]["then"], f"python -m periscope.packs {pk} lora cloud submit {lora_dir} "
                                                         f"--provider hf-jobs --i-understand-this-uploads-my-data")
        self.assertEqual(by["lora-serve"]["command"],
                         "cd ~/_lora/variant-qwen4-lora && DRY_RUN=1 ./convert_and_serve.sh qwen4")
        self.assertEqual(by["lora-serve"]["then"], "cd ~/_lora/variant-qwen4-lora && ./convert_and_serve.sh qwen4")
        self.assertIn("lora fuse ADAPTER.gguf --base BASE.gguf --out FUSED.gguf", by["lora-serve"]["why"])
        self.assertEqual(by["lora-eval"]["command"], f"python -m periscope.packs {pk} lora eval --url {spark} --model "
                                                     f"qwen4-35b-a3b --toggle-lora --packs taste --n 3 --no-godot "
                                                     f"--recipe-dir {lora_dir}")
        self.assertNotIn("Godot tasks", by["lora-eval"]["what"])
        self.assertNotIn("template", by["lora-eval"], "the server was given: nothing to fill in")
        self.assertEqual(by["lora-eval"]["route"], {"method": "POST", "path": "/lora/eval",
                                                    "body": {"url": spark, "model": "qwen4-35b-a3b", "toggle_lora": True,
                                                             "recipe_dir": str(lora_dir), "packs": ["taste"],
                                                             "godot": False, "n": 3}})
        self.assertNotIn("template", by["lora-keep"], "record-eval latest runs as printed")
        self.assertEqual(by["lora-keep"]["command"],
                         f"python -m periscope.packs.variant {pk} record-eval qwen4-lora latest")
        for sid in ("lora-copy", "lora-train", "lora-train-cloud", "lora-serve", "lora-eval", "lora-keep"):
            self.assertFalse(by[sid]["can_run_now"], sid)
            self.assertTrue(by[sid]["blocked_by"], sid)
        # The summary says what runs where, and that none of it ran on the real thing.
        self.assertIn("Method: external-lora", p["summary"])
        self.assertIn("Where it runs: Periscope (here) exports the packs and writes the recipe; training runs on your "
                      "DGX Spark", p["summary"])
        self.assertIn("llama-server loads it with --lora", p["summary"])
        self.assertIn("Nothing of this path has run on Qwen4, a DGX Spark or a real cloud service yet", p["summary"])
        self.assertIn(f"Next: {by['lora-recipe']['command']}", p["summary"])
        self.assertIn(str(lora_dir), p["summary"])
        self.assertFalse(lora_dir.exists(), "planning writes nothing")

        def plan(**kw):
            q = V.plan(self.qwen4, ["taste"], store, data=self.data, memory=PLENTY, check=False,
                       method="external-lora", **kw)
            return q, {s["id"]: s for s in q["steps"]}
        # Routes: the 16-bit LoRA when asked (on a GPU machine, not the Spark; Unsloth on the Spark becomes the
        # fallback); one Qwen4 can't take: refused.
        g, gby = plan(lora_route="lora16")
        self.assertEqual((g["external_lora"]["route"], g["external_lora"]["fallback_route"]), ("lora16", "gguf"))
        self.assertIn("--lora-route lora16", gby["lora-recipe"]["command"])
        self.assertIn("~130 GB", gby["lora-train"]["why"])
        self.assertTrue(gby["lora-train"]["what"].startswith("Train the 16-bit LoRA on a GPU with room for it"))
        self.assertEqual(gby["lora-copy"]["command"],
                         "rsync -a --exclude /data/manifest.json --exclude /data/heldout.json --exclude "
                         "/data/dropped.jsonl --exclude /recipe.json --exclude /README.md --exclude /recipe.env "
                         "--exclude /convert_and_serve.sh "
                         f"{g['external_lora']['lora_dir']}/ GPU_BOX:~/_lora/{g['external_lora']['lora_slug']}/")
        self.assertIn("--route lora16`", gby["lora-recipe"]["why"])
        self.assertTrue(gby["lora-copy"]["template"])
        # The adapter is converted, served and scored on the Spark, so the folder goes there as well, and the steps
        # that cd into it on the Spark wait for that copy.
        ids16 = [s["id"] for s in g["steps"] if s["method"] == "external-lora"]
        self.assertEqual(ids16.index("lora-copy-spark"), ids16.index("lora-copy") + 1)
        slug16 = g["external_lora"]["lora_slug"]
        self.assertEqual(gby["lora-copy-spark"]["command"],
                         f"rsync -a {g['external_lora']['lora_dir']}/ spark:~/_lora/{slug16}/")
        self.assertEqual(gby["lora-copy-spark"]["then"],
                         f"cd ~/_lora/{slug16} && rsync -a GPU_BOX:~/_lora/{slug16}/adapter/ adapter/")
        self.assertEqual(set(gby["lora-copy-spark"]["fill_in"]), {"GPU_BOX"})
        self.assertIn("copy the recipe folder to your Spark first (lora-copy-spark)", gby["lora-serve"]["blocked_by"])
        self.assertNotIn("lora-copy-spark", by, "route gguf copies the folder to the Spark already")
        self.assertEqual(gby["lora-train-fallback"]["what"], "Or on your Spark instead: Unsloth on the GGUF you serve")
        with self.assertRaises(ValueError) as cm:
            plan(lora_route="cloud")
        self.assertIn("doesn't fit qwen4", str(cm.exception))
        # The merge route: base and merged model on two ports.
        m, mby = plan(lora_route="merge", target_url=spark)
        self.assertIn("--adapter-url http://SPARK:8081/v1", mby["lora-eval"]["command"])
        self.assertIn("--kind llama-server", mby["lora-eval"]["command"], "both sides are llama-servers")
        self.assertTrue(mby["lora-eval"]["template"])
        self.assertIn("./convert_and_serve.sh qwen4-merge", mby["lora-serve"]["then"])
        # No server given: the eval command holds placeholders, and the step says so.
        n, nby = plan()
        self.assertIn("lora eval --url http://SPARK:PORT/v1 --model qwen4-35b-a3b --toggle-lora", nby["lora-eval"]["command"])
        self.assertEqual(set(nby["lora-eval"]["fill_in"]), {"SPARK", "PORT"})
        self.assertIn("Give --base-hf", nby["lora-recipe"]["why"], "the checkpoint's tokenizer and config are needed")
        # Methods a model can't take, and names that aren't methods.
        with self.assertRaises(V.VariantError) as cm:
            V.plan(self.model_a, ["taste"], store, method="external-lora", data=self.data, memory=PLENTY, check=False)
        self.assertIn("no external-lora path", str(cm.exception))
        with self.assertRaises(V.VariantError) as cm:
            V.plan(self.qwen4, ["taste"], store, method="compile", data=self.data, memory=PLENTY, check=False)
        self.assertIn("can't be compiled", str(cm.exception))
        with self.assertRaises(ValueError):
            V.plan(self.qwen4, ["taste"], store, method="lora", data=self.data, memory=PLENTY, check=False)
        # Retrieval chosen for a model Periscope could compile: the record step's command says so, or it would compile.
        r = V.plan(self.model_a, ["taste"], store, method="retrieval", register=False, data=self.data, memory=PLENTY,
                   check=False)
        record = next(s for s in r["steps"] if s["id"] == "record")
        self.assertIn("--method retrieval", record["command"])
        self.assertEqual(record["route"]["body"]["method"], "retrieval")
        self.assertIn("you chose retrieval", r["why"])
        self.assertIsNone(r["external_lora"])
        t = V.plan(self.model_a, ["taste"], store, base_hf="/models/x", register=False, data=self.data, memory=PLENTY,
                   check=False)
        self.assertTrue(any("were ignored" in w for w in t["warnings"]), t["warnings"])
        # Book data: copying it to your own Spark is fine; to a rented GPU machine, the step and the plan warn.
        store.get("taste").set_meta(license="personal-copy", contains_personal_copies=True,
                                    personal_copies=[{"title": "My Godot Book", "doc": "my-godot-book"}])
        _, sby = plan()
        self.assertNotIn("warning", sby["lora-copy"])
        self.assertIn("My Godot Book", sby["lora-train-cloud"]["warning"])
        b, bby = plan(lora_route="lora16")
        self.assertIn("My Godot Book", bby["lora-copy"]["warning"])
        self.assertIn(bby["lora-copy"]["warning"], b["warnings"])

    def test_plan_external_lora_glm_one_spark_one_checkpoint(self):
        store = self.store("packs-ext-glm")
        taste = self.taste(store)
        tips = store.create("Godot Tips")
        tips.add_facts([{"statement": "Godot's 3D forward is -Z."}], by="user")
        p = V.plan(self.glm, ["taste", "godot-tips"], store, name="glm-lora", data=self.data, memory=PLENTY,
                   check=False, method="external-lora")
        ext = p["external_lora"]
        self.assertEqual((ext["model"], ext["route"], ext["fallback_route"]), ("glm", "cloud", None))
        self.assertEqual(ext["base_hf_default"], "zai-org/GLM-5.3-Flash")
        ids = [s["id"] for s in p["steps"] if s["method"] == "external-lora"]
        self.assertEqual(ids, ["lora-export", "lora-recipe", "lora-train-cloud", "lora-train-box", "lora-fetch",
                               "lora-merge", "lora-exl3", "lora-eval-base", "lora-use", "lora-eval", "lora-keep"])
        by = {s["id"]: s for s in p["steps"]}
        pk = f"--packs {store.home}"
        lora_dir = store.home / "_lora" / "variant-glm-lora"
        remote = "~/_lora/variant-glm-lora"
        self.assertEqual(by["lora-train-cloud"]["command"],
                         f"python -m periscope.packs {pk} lora cloud plan {lora_dir} --provider hf-jobs")
        self.assertIn("8x H200", by["lora-train-cloud"]["why"])
        box = by["lora-train-box"]
        self.assertEqual(box["command"], f"python -m periscope.packs {pk} lora cloud plan {lora_dir} --provider ssh "
                                         f"--host GPU_BOX --user USER")
        self.assertTrue(box["template"])
        self.assertEqual(set(box["fill_in"]), {"GPU_BOX", "USER"})
        self.assertEqual(box["alternative_to"], "lora-train-cloud")
        self.assertEqual(by["lora-fetch"]["then"], f"python -m periscope.packs {pk} lora cloud fetch JOB")
        # Steps that run on the Spark carry no --packs of this machine.
        self.assertEqual(by["lora-merge"]["command"], f"python -m periscope.packs lora merge --base-hf BASE_HF_DIR "
                                                      f"--adapter ADAPTER_DIR --out {remote}/merged --dtype bf16")
        self.assertIn("zai-org/GLM-5.3-Flash", by["lora-merge"]["fill_in"]["BASE_HF_DIR"])
        self.assertIn("shard by shard", by["lora-merge"]["what"])
        self.assertEqual(by["lora-exl3"]["command"], f"cd ~/glm-5.3-flash-1210-dgx-spark && ./scripts/variant.sh "
                                                     f"convert {remote}/merged {remote}/exl3")
        self.assertIn(f"lora exl3-command --merged {remote}/merged --out {remote}/exl3 --bits 2.5 --head-bits 6",
                      by["lora-exl3"]["why"])
        self.assertEqual(by["lora-eval-base"]["command"],
                         f"python -m periscope.packs {pk} lora eval --url http://SPARK:8888/v1 --model GLM-5.3-Flash "
                         f"--kind tensorfold --packs taste,godot-tips --n 3 --godot --recipe-dir {lora_dir} "
                         f"--save-base-report")
        self.assertEqual(by["lora-eval-base"]["route"]["body"],
                         {"url": "http://SPARK:8888/v1", "model": "GLM-5.3-Flash", "kind": "tensorfold",
                          "packs": ["taste", "godot-tips"], "godot": True, "n": 3, "recipe_dir": str(lora_dir),
                          "save_base_report": True})
        self.assertEqual(by["lora-use"]["command"], f"cd ~/glm-5.3-flash-1210-dgx-spark && ./scripts/variant.sh use "
                                                    f"{remote}/exl3 variant-glm-lora && ./start.sh restart")
        self.assertIn("GLM-5.3-Flash-variant-glm-lora", by["lora-use"]["what"])
        self.assertEqual(by["lora-eval"]["command"],
                         f"python -m periscope.packs {pk} lora eval --url http://SPARK:8888/v1 --model "
                         f"GLM-5.3-Flash-variant-glm-lora --kind tensorfold --recipe-dir {lora_dir} --against-report "
                         f"latest")
        self.assertEqual(by["lora-eval"]["route"]["body"],
                         {"url": "http://SPARK:8888/v1", "model": "GLM-5.3-Flash-variant-glm-lora", "kind": "tensorfold",
                          "recipe_dir": str(lora_dir), "against_report": "latest"})
        self.assertLess(ids.index("lora-eval-base"), ids.index("lora-use"), "the stock model is scored first")
        self.assertFalse(by["lora-eval-base"]["can_run_now"])
        self.assertFalse(any("no tests yet" in b for b in by["lora-eval-base"]["blocked_by"]),
                         "a pack with no tests is left out by lora eval, not a reason to wait")
        self.assertIn("godot-tips has no tests yet: `lora eval` leaves it out", by["lora-eval-base"]["warning"])
        untested = store.create("Untested notes")
        untested.add_facts([{"statement": "A note with no tests yet."}], by="user")
        none = V.plan(self.glm, [untested.slug], store, name="glm-none", data=self.data, memory=PLENTY, check=False,
                      method="external-lora")
        nb = {s["id"]: s for s in none["steps"]}
        self.assertIn("no pack has tests yet (build-tests)", nb["lora-eval-base"]["blocked_by"],
                      "nothing to score at all (no tests, no Godot pack): that does block")
        for word in ("rented GPUs", "8x H200/B200", "Hugging Face Jobs", "one Spark serves one checkpoint",
                     "Nothing of this path has run on GLM-5.3-Flash"):
            self.assertIn(word, p["summary"])
        # With the Spark's address and the stock model answering, the base report still waits for the recipe folder
        # its --recipe-dir names (`lora eval` refuses a folder that isn't there); once the build wrote it, a plan made
        # again says it can be taken now, and the build's own next step names the same folder.
        with StubOpenAI(StubOpenAI.scripted([])) as srv:
            q = V.plan(self.glm, ["taste"], store, name="glm-base", data=self.data, memory=PLENTY,
                       method="external-lora", target_url=srv.url, teacher=False)
            base = next(s for s in q["steps"] if s["id"] == "lora-eval-base")
            self.assertFalse(base["can_run_now"])
            self.assertEqual(base["blocked_by"], ["write the LoRA recipe first (step lora-recipe)"])
            self.assertFalse(Path(q["external_lora"]["lora_dir"]).exists())
            built = V.build(None, q, store=store)
            q2 = V.plan(self.glm, ["taste"], store, name="glm-base", data=self.data, memory=PLENTY,
                        method="external-lora", target_url=srv.url, teacher=False)
        self.assertTrue(q2["external_lora"]["written"])
        base = next(s for s in q2["steps"] if s["id"] == "lora-eval-base")
        self.assertTrue(base["can_run_now"], base["blocked_by"])
        self.assertNotIn("template", base)
        self.assertIn(f"--url {srv.url} --model GLM-5.3-Flash", base["command"])
        self.assertTrue(next(s for s in q2["steps"] if s["id"] == "lora-train-cloud")["can_run_now"])
        nxt_base = next(s for s in built["next_steps"] if s["id"] == "lora-eval-base")
        self.assertEqual(nxt_base["command"], base["command"])
        self.assertEqual(nxt_base["blocked_by"], [f"whether anything answers at {srv.url} wasn't checked"],
                         "a build checks no server; nothing else is missing")
        self.assertTrue(Path(built["lora"]["path"]).is_dir())
        dead = V.plan(self.glm, ["taste"], store, data=self.data, memory=PLENTY, method="external-lora",
                      target_url=dead_url(), teacher=False)
        base = next(s for s in dead["steps"] if s["id"] == "lora-eval-base")
        self.assertTrue(any("start the stock model first" in b for b in base["blocked_by"]), base["blocked_by"])
        # Book data: every cloud step warns, and the second opt-in is never printed for you.
        taste.set_meta(license="personal-copy", contains_personal_copies=True,
                       personal_copies=[{"title": "My Godot Book", "doc": "my-godot-book"}])
        pv = V.plan(self.glm, ["taste"], store, data=self.data, memory=PLENTY, check=False, method="external-lora")
        by = {s["id"]: s for s in pv["steps"]}
        for sid in ("lora-train-cloud", "lora-train-box"):
            self.assertIn("My Godot Book", by[sid]["warning"])
            self.assertIn("--allow-private-data", by[sid]["why"])
        self.assertNotIn("--allow-private-data", " ".join(V._commands(pv)))
        self.assertTrue(any("One Spark can't train GLM-5.3-Flash" in w for w in pv["warnings"]), pv["warnings"])

    def test_build_external_lora_writes_the_recipe_and_next_steps(self):
        store = self.store("packs-ext-build")
        self.taste(store)
        E = Engine(str(self.tmp / "data-ext"))
        spark = "http://spark.local:8080/v1"
        p = V.plan(self.qwen4, ["taste"], store, name="qwen4-lora", data=E.data_dir, memory=PLENTY, check=False,
                   method="external-lora", base_hf="/models/Qwen4-35B-A3B", target_url=spark,
                   target_model="qwen4-35b-a3b")
        res = V.build(E, p, store=store)
        self.assertEqual(res["method"], "external-lora")
        self.assertFalse(res["trained"])
        self.assertIsNone(E.model, "nothing loaded")
        self.assertFalse((self.tmp / "data-ext" / "strands").exists(), "nothing trained")
        lora_dir = store.home / "_lora" / "variant-qwen4-lora"
        self.assertEqual(res["lora"]["path"], str(lora_dir))
        r = json.loads((lora_dir / "recipe.json").read_text())
        self.assertEqual((r["format"], r["slug"], r["model"], r["route"], r["fallback_route"]),
                         ("lora-recipe/1", "variant-qwen4-lora", "qwen4", "gguf", "lora16"))
        self.assertEqual((r["base"]["arch"], r["base"]["hf"]), ("qwen4exp", "/models/Qwen4-35B-A3B"))
        self.assertTrue(any(h.get("by") == "periscope variant qwen4-lora" for h in r["history"]))
        for f in ("train_lora.py", "convert_and_serve.sh", "README.md", "recipe.env", "data/train.jsonl"):
            self.assertTrue((lora_dir / f).is_file(), f)
        self.assertIn(spark, r["commands"]["eval"], "the recipe's own eval command names your server")
        rec = V.get_variant(store, "qwen4-lora")
        self.assertEqual(rec["method"], "external-lora")
        self.assertEqual({k: rec["lora"][k] for k in ("slug", "path", "model", "route", "base_hf")},
                         {"slug": "variant-qwen4-lora", "path": str(lora_dir), "model": "qwen4", "route": "gguf",
                          "base_hf": "/models/Qwen4-35B-A3B"})
        out = rec["outputs"][-1]
        self.assertEqual(out["method"], "external-lora")
        self.assertEqual(out["lora"]["commands"]["train"], r["commands"]["train"])
        nxt = {s["id"]: s for s in res["next_steps"]}
        self.assertNotIn("lora-recipe", nxt)
        # The recipe's own command, run on the Spark. The model was given as this machine's absolute path, which the
        # Spark may not share: the step holds SERVED_GGUF to fill in instead (a "~/..." path is kept: see
        # test_external_lora_commands_run_as_printed_where_they_run).
        self.assertIn(f"--gguf {self.qwen4} --engine unsloth --tokenizer /models/Qwen4-35B-A3B", r["commands"]["train"])
        self.assertEqual(nxt["lora-train"]["command"], "cd ~/_lora/variant-qwen4-lora && "
                         + r["commands"]["train"].replace(f"--gguf {self.qwen4}", "--gguf SERVED_GGUF"))
        self.assertTrue(nxt["lora-train"]["template"])
        self.assertEqual(set(nxt["lora-train"]["fill_in"]), {"SERVED_GGUF"})
        self.assertIn(self.qwen4, nxt["lora-train"]["fill_in"]["SERVED_GGUF"])
        self.assertIn("--base /models/Qwen4-35B-A3B", nxt["lora-train-fallback"]["command"], "the 16-bit one")
        self.assertEqual(nxt["lora-train-fallback"]["command"],
                         f"cd ~/_lora/variant-qwen4-lora && {r['commands']['train_fallback']}")
        self.assertTrue(nxt["lora-copy"]["can_run_now"], "the folder is there to copy")
        self.assertTrue(nxt["lora-train-cloud"]["can_run_now"])
        self.assertFalse(nxt["lora-train"]["can_run_now"])
        self.assertEqual([s["id"] for s in out["next_steps"]], [s["id"] for s in res["next_steps"]])
        note = Path(res["note"]).read_text()
        for words in ("(retrieval, and a LoRA of your own)", "## A LoRA of your own (external-lora)", "Not verified yet",
                      nxt["lora-train"]["command"], nxt["lora-eval"]["command"], nxt["lora-keep"]["command"],
                      "(instead of step 2)", "recipe.env (SERVED_GGUF, BASE_HF_DIR) are as this machine sees them"):
            self.assertIn(words, note)
        self.assertIn("variant-qwen4-lora", V._result_text(res))
        listed = next(v for v in V.list_variants(store) if v["slug"] == "qwen4-lora")
        self.assertEqual(listed["lora"]["path"], str(lora_dir))
        self.assertIsNone(listed["kept"])

        # Remade from the recipe: the same folder, the same created, one more history line, your settings kept.
        env = lora_dir / "recipe.env"
        env.write_text(env.read_text().replace("Q4_K_M", "Q5_K_M"))
        res2 = V.build(E, V.get_variant(store, "qwen4-lora"), store=store)
        self.assertEqual(res2["method"], "external-lora")
        r2 = json.loads((lora_dir / "recipe.json").read_text())
        self.assertEqual((r2["created"], len(r2["history"])), (r["created"], len(r["history"]) + 1))
        self.assertIn("Q5_K_M", env.read_text(), "recipe.env edits survive a remake")
        self.assertEqual(V.get_variant(store, "qwen4-lora")["lora"]["base_hf"], "/models/Qwen4-35B-A3B")
        self.assertEqual(len(V.get_variant(store, "qwen4-lora")["outputs"]), 2)

        # A folder holding a LoRA recipe this variant didn't write is refused, or remade when you say replace.
        other = V.plan(self.qwen4, ["taste"], store, name="other-lora", data=E.data_dir, memory=PLENTY, check=False,
                       method="external-lora")
        foreign = Path(other["external_lora"]["lora_dir"])
        shutil.copytree(lora_dir, foreign)
        fr = json.loads((foreign / "recipe.json").read_text())
        fr["history"] = [{"at": "2026-12-01T00:00:00Z", "by": "someone", "what": "made"}]
        (foreign / "recipe.json").write_text(json.dumps(fr))
        with self.assertRaises(V.VariantError) as cm:
            V.build(E, other, store=store)
        self.assertIn("didn't write", str(cm.exception))
        res3 = V.build(E, other, store=store, replace=True)
        self.assertTrue(any("(replace)" in n for n in res3["notes"]), res3["notes"])
        # No --base-hf: the recipe's training command holds BASE_HF_DIR, and the step says to fill it in.
        train3 = next(s for s in res3["next_steps"] if s["id"] == "lora-train")
        self.assertIn("--tokenizer BASE_HF_DIR", train3["command"])
        self.assertTrue(train3["template"])
        self.assertIn("BASE_HF_DIR", train3["fill_in"])
        self.assertNotIn("BASE_HF_DIR", nxt["lora-train"]["fill_in"], "with --base-hf: no checkpoint to fill in")

        # The plan's command runs as printed, over HTTP too.
        argv = shlex.split(next(s for s in p["steps"] if s["id"] == "lora-recipe")["command"])
        buf, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
            code = V.main(argv[3:])
        self.assertEqual(code, 0, err.getvalue())
        self.assertIn(f"LoRA recipe: {lora_dir} (route gguf)", buf.getvalue())
        self.assertEqual(V.http_plan({"model": self.qwen4, "packs": ["taste"], "method": "external-lora"}, store,
                                     data=self.data)["method"], "external-lora")
        with self.assertRaises(ValueError):
            V.http_plan({"model": self.qwen4, "packs": ["taste"], "method": 3}, store, data=self.data)
        job = V.start_build(E, {"model": self.qwen4, "packs": ["taste"], "name": "qwen4-http-lora",
                                "method": "external-lora", "lora_route": "gguf"}, store)
        done = jobs.wait(E, job["id"], timeout=120)
        self.assertIsNone(done.error, done.error)
        self.assertEqual((done.result["method"], done.result["lora"]["route"]), ("external-lora", "gguf"))
        job = V.start_rebuild(E, "qwen4-http-lora", {}, store)       # no model: the base it has
        done = jobs.wait(E, job["id"], timeout=120)
        self.assertIsNone(done.error, done.error)
        self.assertEqual((done.result["method"], done.result["lineage"]["lineage"]), ("external-lora", "identical"))
        with self.assertRaises(ValueError):
            V.start_rebuild(E, "qwen4-http-lora", {"method": "lora"}, store)

    def test_build_external_lora_glm_keeps_book_data_home(self):
        store = self.store("packs-ext-glm-build")
        pack = self.taste(store)
        pack.set_meta(license="personal-copy", contains_personal_copies=True,
                      personal_copies=[{"title": "My Godot Book", "doc": "my-godot-book"}])
        p = V.plan(self.glm, ["taste"], store, name="glm-lora", data=self.data, memory=PLENTY, check=False,
                   method="external-lora")
        res = V.build(None, p, store=store)
        r = json.loads((Path(res["lora"]["path"]) / "recipe.json").read_text())
        self.assertEqual((r["model"], r["route"], r["base"]["hf"]), ("glm", "cloud", "zai-org/GLM-5.3-Flash"))
        self.assertEqual(r["personal_copies"], ["Taste"])
        self.assertEqual(res["lora"]["base_hf_used"], "zai-org/GLM-5.3-Flash")
        self.assertIsNone(res["lora"]["base_hf"], "not given: the default is recorded as used, not as yours")
        self.assertTrue(any("My Godot Book" in w and "--allow-private-data" in w for w in res["warnings"]),
                        res["warnings"])
        nxt = {s["id"]: s for s in res["next_steps"]}
        self.assertEqual(list(nxt), ["lora-train-cloud", "lora-train-box", "lora-fetch", "lora-merge", "lora-exl3",
                                     "lora-eval-base", "lora-use", "lora-eval", "lora-keep"])
        self.assertTrue(nxt["lora-train-cloud"]["can_run_now"])
        self.assertIn("My Godot Book", nxt["lora-train-cloud"]["warning"])
        self.assertNotIn("--allow-private-data", " ".join(c for s in res["next_steps"]
                                                          for c in (s.get("command"), s.get("then")) if c))
        rec = V.get_variant(store, "glm-lora")
        self.assertTrue(rec["private"])
        note = Path(res["note"]).read_text()
        self.assertIn("**Private.**", note)
        self.assertIn("My Godot Book", note)
        self.assertIn("./scripts/variant.sh use", note)

    def test_rebuild_keeps_the_external_lora_path(self):
        store = self.store("packs-ext-rebuild")
        pack = self.taste(store)
        V.build(None, V.plan(self.qwen4, ["taste"], store, name="q-lora", data=self.data, memory=PLENTY, check=False,
                             method="external-lora", base_hf="/models/Qwen4", lora_route="gguf"), store=store)
        lora_dir = Path(V.get_variant(store, "q-lora")["lora"]["path"])
        # The same base, the packs changed: remade in the same folder, with the pack's new version.
        pack.add_facts([{"statement": "The second word is mango."}], by="user")
        res = V.rebuild(None, "q-lora", store=store)
        self.assertEqual((res["method"], res["lineage"]["lineage"]), ("external-lora", "identical"))
        rec = V.get_variant(store, "q-lora")
        self.assertEqual(rec["packs"][0]["version"], pack.version)
        self.assertEqual(json.loads((lora_dir / "recipe.json").read_text())["packs"][0]["version"], pack.version)
        self.assertEqual((rec["lora"]["route"], rec["lora"]["base_hf"]), ("gguf", "/models/Qwen4"))
        # An identical copy of the base keeps the checkpoint and the route.
        copy = str(self.tmp / "Qwen4-copy-rebuild.gguf")
        shutil.copyfile(self.qwen4, copy)
        res = V.rebuild(None, "q-lora", copy, store=store)
        self.assertEqual((res["lora"]["route"], res["lora"]["base_hf"]), ("gguf", "/models/Qwen4"))
        # Onto GLM-5.3-Flash: still external-lora, with GLM's route; Qwen4's checkpoint and route are dropped, said so.
        res = V.rebuild(None, "q-lora", self.glm, store=store)
        self.assertEqual((res["method"], res["lora"]["model"], res["lora"]["route"]), ("external-lora", "glm", "cloud"))
        self.assertEqual(res["lora"]["path"], str(lora_dir), "the variant keeps its LoRA folder")
        self.assertIsNone(res["lora"]["base_hf"])
        self.assertTrue(any("was for the old base" in n for n in res["notes"]), res["notes"])
        self.assertTrue(any("route 'gguf'" in n for n in res["notes"]), res["notes"])
        # Onto a model with no LoRA path: its default method, and a note; the LoRA record stays.
        res = V.rebuild(None, "q-lora", write_safetensors_folder(self.tmp / "hf-qwen3-rebuild"), store=store)
        self.assertEqual(res["method"], "retrieval")
        self.assertTrue(any("can't take a LoRA trained outside Periscope" in n for n in res["notes"]), res["notes"])
        self.assertEqual(V.get_variant(store, "q-lora")["lora"]["path"], str(lora_dir))
        # A rebuild may also choose the method.
        res = V.rebuild(None, "q-lora", self.qwen4, store=store, method="external-lora")
        self.assertEqual((res["method"], res["lora"]["model"]), ("external-lora", "qwen4"))

    def test_record_eval_keeps_the_verdict(self):
        from periscope.packs import adapter_eval as ae
        root = self.tmp / "packs-ext-eval"
        store = PackStore([root])
        self.taste(store)
        res = V.build(None, V.plan(self.qwen4, ["taste"], store, name="q-eval", data=self.data, memory=PLENTY,
                                   check=False, method="external-lora"), store=store)
        with self.assertRaises(V.VariantError) as cm:
            V.record_eval("q-eval", "latest", store=store)
        self.assertIn("No `lora eval` report", str(cm.exception))
        self.assertIsInstance(cm.exception, FileNotFoundError, "not found: exit 3 on the CLI, 404 on the route")
        # A real report: adapter_eval against two stand-in servers (the base says banana, the adapter pineapple),
        # saved in the LoRA recipe folder as the plan's eval step does (--recipe-dir).
        with StubOpenAI(lambda body: "banana") as base, StubOpenAI(lambda body: "pineapple") as adapter:
            report = ae.evaluate_adapter(["taste"], base=ae.TargetSpec(base.url, "qwen4-35b-a3b"),
                                         adapter=ae.TargetSpec(adapter.url, "qwen4-lora"), store=store, godot=False,
                                         recipe_dir=res["lora"]["path"], log=lambda s: None)
        path = report["saved"]
        self.assertEqual(Path(path).parent, Path(res["lora"]["path"]))
        out = V.record_eval("q-eval", "latest", store=store)
        self.assertEqual(out["kept"], report["verdict"]["keep"])
        self.assertEqual(out["verdict"]["reasons"], report["verdict"]["reasons"])
        self.assertEqual(out["verdict"]["promote"], out["kept"])
        self.assertEqual(out["eval"]["report"], str(Path(path)))
        self.assertEqual((out["eval"]["base"]["model"], out["eval"]["adapter"]["model"]),
                         ("qwen4-35b-a3b", "qwen4-lora"))
        self.assertEqual(out["eval"]["packs"][0]["slug"], "taste")
        self.assertEqual(out["notes"], [], "the report scored the variant's own packs")
        rec = V.get_variant(store, "q-eval")
        self.assertEqual(rec["outputs"][-1]["eval"]["report"], path)
        self.assertEqual(V.record_eval("q-eval", path, store=store)["eval"]["report"], path, "or by its path")
        self.assertTrue(rec["history"][-1]["what"].startswith("lora eval recorded"))
        self.assertEqual(rec["lora"]["slug"], "variant-q-eval", "recording leaves the recipe's fields alone")
        self.assertEqual(next(v for v in V.list_variants(store) if v["slug"] == "q-eval")["kept"], out["kept"])
        # A report as a dict; a keep verdict about other packs: recorded, with a note.
        kept = {**report, "verdict": {"keep": True, "reasons": ["keep it", "closed-book accuracy rose"],
                                      "checks": {"helps": {"ok": True}}},
                "settings": {**report["settings"], "packs": [{"slug": "other", "version": 1}]}}
        out2 = V.record_eval("q-eval", kept, store=store)
        self.assertTrue(out2["kept"])
        self.assertEqual(out2["verdict"]["checks"], {"helps": True})
        self.assertTrue(any("scored other" in n for n in out2["notes"]), out2["notes"])
        self.assertIn("--lora", out2["next"])
        self.assertEqual(next(v for v in V.list_variants(store) if v["slug"] == "q-eval")["kept"], True)
        # What isn't a finished `lora eval` report is refused, and so is a variant without a LoRA recipe.
        with self.assertRaises(FileNotFoundError):
            V.record_eval("q-eval", self.tmp / "no-such-report.json", store=store)
        junk = self.tmp / "junk-report.json"
        junk.write_text("{not json")
        with self.assertRaises(V.VariantError):
            V.record_eval("q-eval", junk, store=store)
        with self.assertRaises(V.VariantError) as cm:
            V.record_eval("q-eval", {"format": "model-variant/1"}, store=store)
        self.assertIn("isn't a `lora eval` report", str(cm.exception))
        with self.assertRaises(V.VariantError) as cm:
            V.record_eval("q-eval", {"format": "adapter-eval/1"}, store=store)
        self.assertIn("no verdict", str(cm.exception))
        V.build(None, V.plan(self.qwen4, ["taste"], store, name="q-plain", data=self.data, memory=PLENTY,
                             check=False), store=store)
        with self.assertRaises(V.VariantError) as cm:
            V.record_eval("q-plain", path, store=store)
        self.assertIn("no LoRA recipe", str(cm.exception))
        with self.assertRaises(KeyError):
            V.record_eval("nope", path, store=store)
        # Over HTTP and from the command line.
        self.assertEqual(V.http_record_eval("q-eval", {"report": path}, store)["eval"]["report"], path)
        for body in ({}, {"report": ""}, {"report": 5}):
            with self.assertRaises(ValueError):
                V.http_record_eval("q-eval", body, store)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = V.main(["--packs", str(root), "record-eval", "q-eval", path])
        self.assertEqual(code, 0)
        self.assertIn("keep it" if out["kept"] else "do not keep it", buf.getvalue())
        self.assertEqual(len([o for o in V.get_variant(store, "q-eval")["outputs"] if o.get("what") == "lora eval"]), 5)

    # ------------------------------------------------------------------------------------------ external-lora, as run

    @staticmethod
    def run_printed(command: str) -> tuple[int, str, str]:
        """Run a printed `python -m periscope.packs[.variant] ...` command through that command line's main()."""
        argv = shlex.split(command)
        assert argv[:2] == ["python", "-m"] and argv[2] in ("periscope.packs", "periscope.packs.variant"), command
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = (packs_cli.main if argv[2] == "periscope.packs" else V.main)(argv[3:])
        return code, out.getvalue(), err.getvalue()

    def captured_eval(self, call) -> dict:
        """What `call` (a printed `lora eval` command, or adapter_eval.from_request on a route body) asks
        evaluate_adapter for, without scoring anything: packs as slugs, the endpoints, and every other setting."""
        from periscope.packs import adapter_eval as ae
        seen = {}

        def fake(packs, base=None, adapter=None, toggle_lora=False, **kw):
            seen.update({k: v for k, v in kw.items() if k not in ("store", "log", "report")},
                        packs=sorted(getattr(p, "slug", p) for p in packs), base=base, adapter=adapter,
                        toggle_lora=toggle_lora)
            seen["recipe_dir"] = os.path.realpath(str(seen.get("recipe_dir") or ""))
            raise SystemExit("captured")
        with mock.patch.object(ae, "evaluate_adapter", fake), \
                mock.patch.object(jobs, "ensure_reachable", lambda *a, **k: None):
            try:
                call()
            except SystemExit:
                pass
        self.assertTrue(seen, "evaluate_adapter was never reached")
        return seen

    def test_external_lora_commands_run_as_printed_where_they_run(self):
        """Every `python -m periscope.packs ...` command a built external-lora variant prints runs through the real
        command line and asks for exactly what the step's route body asks for (the backend, evaluate_adapter or
        cloud_train.plan_job, stood in for): the same packs, endpoints, Godot setting, tries and recipe folder. A
        model given as ~/... stays so in what runs on the Spark, route lora16 copies the folder to the Spark as
        well, and the GLM path (base report, the variant against it, record-eval) runs for real on a stand-in."""
        from periscope.packs import adapter_eval as ae
        from periscope.packs import cloud_train as ct
        from periscope.packs import lora_recipe as lr
        store = self.store("packs-ext-printed")
        self.taste(store)
        tips = store.create("Godot Tips")
        fact = tips.add_facts([{"statement": "Godot's 3D forward is -Z."}], by="user")[0]
        tips.write_tests([{"id": "g1", "fact_id": fact["id"], "family": "direct", "question": "Which way is forward?",
                           "expect": ["-Z"], "reject": [], "control": False}], [])
        home = self.tmp / "home-printed"
        (home / "models").mkdir(parents=True)
        shutil.copyfile(self.qwen4, home / "models" / "Qwen4-35B-A3B-Q8_0.gguf")
        spark = "http://spark.local:8080/v1"

        def cloud_call(command) -> dict:
            seen = {}

            def fake(rdir, provider, options=None, **kw):
                seen.update(rdir=os.path.realpath(str(rdir)), provider=provider)
                raise SystemExit("captured")
            with mock.patch.object(ct, "plan_job", fake):
                try:
                    self.run_printed(command)
                except SystemExit:
                    pass
            return seen

        def same_as_route(s):
            cli = self.captured_eval(lambda: self.run_printed(s["command"]))
            body = self.captured_eval(lambda: ae.from_request(s["route"]["body"], store=store))
            self.assertEqual(cli, body, s["id"])
            return cli

        with mock.patch.dict(os.environ, {"HOME": str(home)}):
            p = V.plan("~/models/Qwen4-35B-A3B-Q8_0.gguf", ["taste", "godot-tips"], store, name="q-printed",
                       data=self.data, memory=PLENTY, check=False, method="external-lora", target_url=spark,
                       target_model="qwen4-35b-a3b", base_hf="~/models/Qwen4-HF")
            self.assertEqual(p["external_lora"]["base_gguf_shown"], "~/models/Qwen4-35B-A3B-Q8_0.gguf")
            res = V.build(None, p, store=store)
            nxt = {s["id"]: s for s in res["next_steps"]}
            ldir = os.path.realpath(res["lora"]["path"])
            r = json.loads((Path(ldir) / "recipe.json").read_text())
            self.assertEqual(r["base"]["gguf"], "~/models/Qwen4-35B-A3B-Q8_0.gguf", "kept as given, for the Spark")
            self.assertIn('SERVED_GGUF="$HOME/models/Qwen4-35B-A3B-Q8_0.gguf"',
                          (Path(ldir) / "recipe.env").read_text())
            self.assertIn("--gguf ~/models/Qwen4-35B-A3B-Q8_0.gguf --engine unsloth", nxt["lora-train"]["command"])
            self.assertNotIn("template", nxt["lora-train"], "a ~/ path needs nothing filled in")
            self.assertEqual(V.get_variant(store, "q-printed")["lora"]["base_gguf_shown"],
                             "~/models/Qwen4-35B-A3B-Q8_0.gguf")
            # A remake on the base it has keeps that form.
            again = {s["id"]: s for s in V.rebuild(None, "q-printed", store=store)["next_steps"]}
            self.assertEqual(again["lora-train"]["command"], nxt["lora-train"]["command"])
        # lora eval, toggle mode, with a Godot pack: --godot on both sides.
        ev = same_as_route(nxt["lora-eval"])
        self.assertIn(" --godot ", nxt["lora-eval"]["command"])
        self.assertEqual((ev["godot"], ev["godot_n"], ev["toggle_lora"], ev["recipe_dir"]), (True, 3, True, ldir))
        self.assertEqual(ev["packs"], ["godot-tips", "taste"])
        self.assertEqual((ev["base"].url, ev["base"].model, ev["base"].kind), (spark, "qwen4-35b-a3b", "llama-server"))
        # The cloud steps name this recipe and provider, plan and submit alike; the export runs as printed.
        for c in (nxt["lora-train-cloud"]["command"], nxt["lora-train-cloud"]["then"]):
            self.assertEqual(cloud_call(c), {"rdir": ldir, "provider": "hf-jobs"}, c)
        code, _, err = self.run_printed(next(s for s in p["steps"] if s["id"] == "lora-export")["command"])
        self.assertEqual(code, 0, err)

        # No Godot pack: --no-godot, so `lora eval` doesn't fall back to running the Godot suite (its default).
        m = V.build(None, V.plan(self.qwen4, ["taste"], store, name="q-merge", data=self.data, memory=PLENTY,
                                 check=False, method="external-lora", target_url=spark, base_hf="/models/Q",
                                 lora_route="merge"), store=store)
        mev = next(s for s in m["next_steps"] if s["id"] == "lora-eval")
        self.assertIn(" --no-godot ", mev["command"])
        got = same_as_route(mev)
        self.assertFalse(got["godot"])
        self.assertEqual((got["adapter"].url, got["adapter"].kind), ("http://SPARK:8081/v1", "llama-server"))

        # Route lora16 trains on GPU_BOX; the Spark converts, serves and scores, so the folder goes there too (the
        # recipe's README says the same), and the steps that cd into it on the Spark wait for that copy.
        b = V.build(None, V.plan(self.qwen4, ["taste"], store, name="q-16", data=self.data, memory=PLENTY,
                                 check=False, method="external-lora", target_url=spark, base_hf="/models/Q",
                                 lora_route="lora16"), store=store)
        bn = {s["id"]: s for s in b["next_steps"]}
        readme = (Path(b["lora"]["path"]) / "README.md").read_text()
        self.assertIn(bn["lora-copy-spark"]["command"], readme)
        self.assertTrue(bn["lora-copy-spark"]["can_run_now"])
        self.assertEqual(bn["lora-train-fallback"]["blocked_by"],
                         ["runs on your Spark, once the recipe folder is there (lora-copy-spark)"])
        self.assertIn("--gguf SERVED_GGUF", bn["lora-train-fallback"]["command"], "this machine's absolute path")
        self.assertEqual(bn["lora-serve"]["blocked_by"][0],
                         "copy the recipe folder to your Spark first (lora-copy-spark)")
        self.assertIn(f"{lr.HOME_ONLY[0]}, {lr.HOME_ONLY[1]}", bn["lora-train-cloud"]["why"], "consent names them")
        self.assertIn("README.md, recipe.env, convert_and_serve.sh stay home too", bn["lora-train-cloud"]["why"])

        # GLM, for real against a stand-in: the base report as printed, the variant against it, then record-eval.
        with StubOpenAI(lambda body: "pineapple") as srv:
            g = V.build(None, V.plan(self.glm, ["taste"], store, name="glm-printed", data=self.data, memory=PLENTY,
                                     check=False, method="external-lora", target_url=srv.url), store=store)
            gn = {s["id"]: s for s in g["next_steps"]}
            base = same_as_route(gn["lora-eval-base"])
            self.assertEqual((base["godot"], base["save_base_report"]), (False, True))
            code, out, err = self.run_printed(gn["lora-eval-base"]["command"])
            self.assertEqual(code, 0, err)
            self.assertEqual(len(list(Path(g["lora"]["path"]).glob("base-*.json"))), 1)
            self.assertIn("--against-report", out, "it says how to compare later")
            against = same_as_route(gn["lora-eval"])
            self.assertEqual(against["adapter"].model, "GLM-5.3-Flash-variant-glm-printed")
            self.assertFalse(against["godot"], "taken from the base report")
            code, out, err = self.run_printed(gn["lora-eval"]["command"])
            self.assertEqual(code, 0, err)
        code, out, err = self.run_printed(gn["lora-keep"]["command"])
        self.assertEqual(code, 0, err)
        listed = next(v for v in V.list_variants(store) if v["slug"] == "glm-printed")
        self.assertIsInstance(listed["kept"], bool)
        self.assertTrue(listed["kept_from"]["verified"])
        self.assertEqual((listed["builds"], listed["evals"]), (1, 1))

    def test_external_lora_eval_steps_warn_and_block_for_book_data(self):
        """The `lora eval` steps send the packs' test questions (and, with retrieval, facts) to the target server, as
        the retrieval score steps do: for a pack from personal copies and a server outside your machines they carry
        the same kind of warning and are blocked (`lora eval` refuses without --allow-hosted, never printed)."""
        store = self.store("packs-ext-eval-privacy")
        pack = self.taste(store)
        pack.set_meta(license="personal-copy", contains_personal_copies=True,
                      personal_copies=[{"title": "My Godot Book", "doc": "my-godot-book"}])
        hosted = "https://glm.example.net/v1"
        p = V.plan(self.glm, ["taste"], store, name="glm-hosted", data=self.data, memory=PLENTY, check=False,
                   method="external-lora", target_url=hosted)
        by = {s["id"]: s for s in p["steps"]}
        self.assertIn("warning", by["score-taste"])
        for sid in ("lora-eval-base", "lora-eval"):
            s = by[sid]
            self.assertIn("glm.example.net", s["warning"])
            self.assertIn("outside your machines", s["warning"])
            self.assertIn(s["warning"], p["warnings"])
            self.assertFalse(s["can_run_now"])
            self.assertTrue(any("--allow-hosted" in x for x in s["blocked_by"]), s["blocked_by"])
        self.assertNotIn("--allow-hosted", " ".join(V._commands(p)))
        res = V.build(None, p, store=store)
        base = next(s for s in res["next_steps"] if s["id"] == "lora-eval-base")
        self.assertTrue(any("--allow-hosted" in x for x in base["blocked_by"]), base["blocked_by"])
        with mock.patch.object(jobs, "ensure_reachable", lambda *a, **k: None):
            code, _, err = self.run_printed(base["command"])
        self.assertEqual(code, 1)
        self.assertIn("Refusing to send", err, "the command line refuses what the plan blocks")
        # Qwen4, toggle mode: the same.
        q = V.plan(self.qwen4, ["taste"], store, name="q-hosted", data=self.data, memory=PLENTY, check=False,
                   method="external-lora", target_url="https://qwen.example.net/v1")
        qe = next(s for s in q["steps"] if s["id"] == "lora-eval")
        self.assertIn("qwen.example.net", qe["warning"])
        self.assertTrue(any("--allow-hosted" in x for x in qe["blocked_by"]))
        # Your own Spark: no warning, nothing extra blocked.
        local = V.plan(self.glm, ["taste"], store, name="glm-home", data=self.data, memory=PLENTY, check=False,
                       method="external-lora", target_url="http://spark.local:8888/v1")
        for s in local["steps"]:
            if s["id"] in ("lora-eval-base", "lora-eval"):
                self.assertNotIn("warning", s)
                self.assertFalse(any("--allow-hosted" in x for x in s["blocked_by"]), s["blocked_by"])

    def test_target_url_credentials_are_never_written_down(self):
        """A target URL with user:password@ (or a ?query) is used without them: nothing the plan, the build, the LoRA
        recipe (whose README a lora16 copy ships to a rented box) or a rebuild writes holds the password."""
        store = self.store("packs-url-secret")
        self.taste(store)
        url = "http://alice:s3cretPW@spark.local:8080/v1?token=t0ken"
        p = V.plan(self.qwen4, ["taste"], store, name="q-secret", data=self.data, memory=PLENTY, check=False,
                   method="external-lora", target_url=url, lora_route="lora16", base_hf="/models/Q")
        self.assertEqual(p["target"]["url"], "http://spark.local:8080/v1")
        self.assertEqual(p["external_lora"]["eval_url"], "http://spark.local:8080/v1")
        dumped = json.dumps(p, default=str)
        self.assertNotIn("s3cretPW", dumped)
        self.assertNotIn("t0ken", dumped)
        self.assertTrue(any("user:password@" in w and "--api-key-env" in w for w in p["warnings"]), p["warnings"])
        res = V.build(None, p, store=store)
        V.rebuild(None, "q-secret", store=store, target_url=url)
        r = V.plan(self.qwen4, ["taste"], store, name="q-secret-r", data=self.data, memory=PLENTY, check=False,
                   target_url=url)
        V.build(None, r, store=store)
        self.assertNotIn("s3cretPW", json.dumps(res, default=str) + json.dumps(r, default=str))
        holding = [str(f) for f in store.home.rglob("*") if f.is_file()
                   and ("s3cretPW" in f.read_text(errors="ignore") or "t0ken" in f.read_text(errors="ignore"))]
        self.assertEqual(holding, [])
        self.assertIn("http://spark.local:8080/v1",
                      (Path(res["lora"]["path"]) / "README.md").read_text(), "the server, without the password")

    def test_external_lora_hf_folders_exl3_and_rebuild(self):
        """The EXL3 folder a Spark serves (model_type glm5_next, quantization_config exl3) isn't taken as the 16-bit
        checkpoint to train on: the recipe uses the official release, and the plan says why. A Qwen4 Hugging Face
        folder rebuilt on itself keeps your --base-hf (a folder has no fingerprint, but it is the same file)."""
        store = self.store("packs-ext-hf")
        self.taste(store)
        d = self.tmp / "glm-exl3"
        d.mkdir()
        (d / "config.json").write_text(json.dumps({"model_type": "glm5_next",
                                                   "quantization_config": {"quant_method": "exl3", "bits": 2.5}}))
        header = json.dumps({"w": {"dtype": "I16", "shape": [4, 4], "data_offsets": [0, 32]}}).encode()
        (d / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + b"\0" * 32)
        info = V.inspect_model(d, memory=PLENTY)
        self.assertEqual((info["quant_method"], info["quant"]), ("exl3", "exl3 2.5 bpw"))
        self.assertIn("estimated from the files' size at 2.5 bits a weight", info["params_note"])
        self.assertIn("parameters estimated from the files' size", V._model_words(info))
        p = V.plan(str(d), ["taste"], store, name="glm-exl3", data=self.data, memory=PLENTY, check=False,
                   method="external-lora")
        ext = p["external_lora"]
        self.assertEqual((ext["model"], ext["base_hf"], ext["base_hf_default"]), ("glm", None, "zai-org/GLM-5.3-Flash"))
        self.assertTrue(any("quantized for serving" in w and str(d) in w for w in p["warnings"]), p["warnings"])
        by = {s["id"]: s for s in p["steps"]}
        self.assertIn("quantized for serving", by["lora-recipe"]["why"])
        self.assertIn("hf download zai-org/GLM-5.3-Flash --local-dir BASE_HF_DIR",
                      by["lora-merge"]["fill_in"]["BASE_HF_DIR"])
        self.assertIn("306 GiB in block FP8", by["lora-merge"]["why"])
        self.assertIn("merged copy (about 306-323 GiB", by["lora-merge"]["why"],
                      "lora merge keeps untouched tensors in FP8: not a 640 GB bf16 copy")
        res = V.build(None, p, store=store)
        r = json.loads((Path(res["lora"]["path"]) / "recipe.json").read_text())
        self.assertEqual(r["base"]["hf"], "zai-org/GLM-5.3-Flash")
        self.assertIn("--base zai-org/GLM-5.3-Flash", r["commands"]["train"])
        self.assertNotIn(str(d), r["commands"]["train"])
        # Given as --base-hf, it is kept (your choice) but the plan says it's a serving copy.
        p2 = V.plan(self.glm, ["taste"], store, name="glm-exl3-hf", data=self.data, memory=PLENTY, check=False,
                    method="external-lora", base_hf=str(d))
        self.assertEqual(p2["external_lora"]["base_hf"], str(d))
        self.assertTrue(any(f"--base-hf {d} is quantized for serving" in w for w in p2["warnings"]), p2["warnings"])
        # A local checkpoint folder: copy it to the Spark (no `hf download` of a path, no official-release figures).
        local = str(self.tmp / "glm-bf16-checkpoint")
        p3 = V.plan(self.glm, ["taste"], store, name="glm-local-hf", data=self.data, memory=PLENTY, check=False,
                    method="external-lora", base_hf=local)
        merge = next(s for s in p3["steps"] if s["id"] == "lora-merge")
        self.assertNotIn("hf download", merge["fill_in"]["BASE_HF_DIR"])
        self.assertIn(f"this machine has at {local}", merge["fill_in"]["BASE_HF_DIR"])
        self.assertNotIn("306 GiB", merge["why"])
        self.assertIn("about 640 GB", merge["why"], "2 bytes a weight of its 320B")

        # A Qwen4 Hugging Face folder, remade on itself: same file, so --base-hf stays and no note says otherwise.
        q = self.tmp / "qwen4-hf"
        q.mkdir()
        (q / "config.json").write_text(json.dumps({"model_type": "qwen4_exp"}))
        header = json.dumps({"w": {"dtype": "F16", "shape": [2, 2], "data_offsets": [0, 8]}}).encode()
        (q / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + b"\0" * 8)
        V.build(None, V.plan(str(q), ["taste"], store, name="q-hf", data=self.data, memory=PLENTY, check=False,
                             method="external-lora", base_hf="Qwen/Qwen4-35B-A3B"), store=store)
        res = V.rebuild(None, "q-hf", store=store)
        self.assertEqual(res["lineage"]["lineage"], "different", "a folder has no fingerprint")
        self.assertEqual((res["lora"]["base_hf"], res["lora"]["base_hf_used"]), ("Qwen/Qwen4-35B-A3B",) * 2)
        self.assertFalse(any("was for the old base" in n for n in res["notes"]), res["notes"])

    def test_record_eval_is_about_this_adapter_and_kept_follows_the_builds(self):
        """record_eval refuses a report made for another LoRA recipe and records one that names none as unverified;
        list_variants' "kept" is the verdict about the adapter the variant has now (dropped by the next build, for
        another base or the same one), and recorded evals aren't counted as builds."""
        from periscope.packs import adapter_eval as ae
        store = self.store("packs-ext-kept")
        self.taste(store)
        for n in ("var-a", "var-b"):
            V.build(None, V.plan(self.qwen4, ["taste"], store, name=n, data=self.data, memory=PLENTY, check=False,
                                 method="external-lora"), store=store)
        b_dir = V.get_variant(store, "var-b")["lora"]["path"]
        with StubOpenAI(lambda body: "banana") as base, StubOpenAI(lambda body: "pineapple") as adapter:
            def run(**kw):
                return ae.evaluate_adapter(["taste"], base=ae.TargetSpec(base.url, "qwen4-35b-a3b"),
                                           adapter=ae.TargetSpec(adapter.url, "qwen4-lora"), store=store, godot=False,
                                           log=lambda s: None, **kw)
            rep_b = run(recipe_dir=b_dir)
            loose = run(out_dir=self.tmp / "loose-evals")
        with self.assertRaises(V.VariantError) as cm:
            V.record_eval("var-a", rep_b["saved"], store=store)
        self.assertIn("another adapter", str(cm.exception))
        self.assertIn(b_dir, str(cm.exception))
        self.assertEqual([o for o in V.get_variant(store, "var-a")["outputs"] if o.get("what") == "lora eval"], [])
        unverified = V.record_eval("var-a", loose["saved"], store=store)
        self.assertFalse(unverified["verified"])
        self.assertTrue(any("unverified" in n for n in unverified["notes"]), unverified["notes"])
        self.assertFalse(next(v for v in V.list_variants(store) if v["slug"] == "var-a")["kept_from"]["verified"])
        self.assertTrue(V.record_eval("var-b", rep_b["saved"], store=store)["verified"])
        kept = {**rep_b, "verdict": {**rep_b["verdict"], "keep": True}}
        V.record_eval("var-b", kept, store=store)
        V.record_eval("var-b", kept, store=store)
        v = next(x for x in V.list_variants(store) if x["slug"] == "var-b")
        self.assertEqual((v["builds"], v["evals"], v["kept"]), (1, 3, True))
        self.assertEqual(v["last"]["method"], "external-lora")
        self.assertNotIn("what", v["last"], "the last build, not the last recorded eval")
        self.assertTrue(v["kept_from"]["verified"])
        # The next build remakes the recipe: the verdicts were about the adapter before it.
        V.rebuild(None, "var-b", store=store)
        v = next(x for x in V.list_variants(store) if x["slug"] == "var-b")
        self.assertEqual((v["builds"], v["evals"], v["kept"], v["kept_from"]), (2, 3, None, None))
        V.record_eval("var-b", kept, store=store)
        self.assertTrue(next(x for x in V.list_variants(store) if x["slug"] == "var-b")["kept"])
        V.rebuild(None, "var-b", self.glm, store=store)
        v = next(x for x in V.list_variants(store) if x["slug"] == "var-b")
        self.assertEqual((v["lora"]["model"], v["kept"], v["builds"]), ("glm", None, 3))

    # ------------------------------------------------------------------------------------------ privacy

    def test_plan_privacy_warnings_and_the_teacher_it_names(self):
        store = self.store("packs-privacy")
        pack = self.taste(store, tests=False)
        hosted = "https://api.openai.com/v1"
        pack.set_meta(license="personal-copy", contains_personal_copies=True,
                      personal_copies=[{"title": "Godot 4 Game Development Projects", "doc": "d1"}],
                      teacher={"base_url": hosted, "model": "gpt-5"})
        kw = dict(target_url=dead_url(), data=self.data, memory=PLENTY)

        def tests_step(p):
            return next(s for s in p["steps"] if s["id"] == "build-tests-taste")

        # No teacher given: the pack's own (hosted) teacher is the one the printed command uses, and it is flagged.
        p = V.plan(self.qwen4, ["taste"], store, check=False, **kw)
        step = tests_step(p)
        self.assertEqual(step["command"], f"python -m periscope.packs --packs {store.home} build-tests taste")
        self.assertFalse(p["teacher"]["taste"]["local"])
        self.assertIn("api.openai.com", step["warning"])
        self.assertIn("outside your machines", step["warning"])
        self.assertIn(step["warning"], p["warnings"])
        # A local teacher given to the plan: checked, named in the command and the route, and no warning.
        with StubOpenAI(StubOpenAI.scripted([])) as srv:
            p = V.plan(self.qwen4, ["taste"], store, teacher=Teacher(base_url=srv.url, model="local-qwen"), **kw)
        step = tests_step(p)
        self.assertTrue(step["can_run_now"])
        self.assertTrue(step["command"].endswith(f"build-tests taste --teacher-url {srv.url} --teacher-model local-qwen"))
        self.assertEqual(step["route"]["body"], {"teacher": {"base_url": srv.url, "model": "local-qwen"}})
        self.assertNotIn("warning", step)
        self.assertFalse(any("outside your machines" in w for w in p["warnings"]), p["warnings"])
        args = packs_cli.build_parser().parse_args(shlex.split(step["command"])[3:])
        used = jobs.resolve_teacher(store.get("taste"), packs_cli._teacher_override(args))
        self.assertEqual((used.base_url, used.model), (srv.url, "local-qwen"), "running it uses the checked teacher")
        # Vision's server: local, but the route decides; a hosted route name is outside your machines.
        p = V.plan(self.qwen4, ["taste"], store, teacher=Teacher.vision(""), check=False, **kw)
        self.assertIn("Vision's local server", tests_step(p)["warning"])
        p = V.plan(self.qwen4, ["taste"], store, teacher=Teacher.vision("claude-opus-5-5"), check=False, **kw)
        self.assertIn("hosted model", tests_step(p)["warning"])
        # A local gateway serving a hosted model answers, so the step can run: the summary's Next line says so.
        with StubOpenAI(StubOpenAI.scripted([])) as srv:
            p = V.plan(self.qwen4, ["taste"], store, teacher=Teacher(base_url=srv.url, model="claude-opus-5-5"), **kw)
        self.assertTrue(tests_step(p)["can_run_now"])
        self.assertIn("hosted model", tests_step(p)["warning"])
        self.assertIn("(it sends private facts off your machines: see the warnings)", p["summary"])
        # A pack that isn't from personal copies gets no privacy warning, whatever the teacher.
        plain = store.create("Plain")
        plain.add_facts([{"statement": "Godot 4's 3D forward is -Z."}], by="user")
        p = V.plan(self.qwen4, ["plain"], store, teacher=Teacher(base_url=hosted, model="gpt-5"), check=False, **kw)
        self.assertNotIn("warning", next(s for s in p["steps"] if s["id"] == "build-tests-plain"))

        # Scoring a retrieval model sends the facts to the model's server: flagged when that server is hosted.
        def score_step(p):
            return next(s for s in p["steps"] if s["id"] == "score-taste")
        p = V.plan(self.qwen4, ["taste"], store, check=False, data=self.data, memory=PLENTY,
                   target_url="https://api.together.xyz/v1", target_model="qwen4")
        self.assertIn("api.together.xyz", score_step(p)["warning"])
        self.assertIn("retrieval condition", score_step(p)["warning"])
        self.assertIn(score_step(p)["warning"], p["warnings"])
        p = V.plan(self.qwen4, ["taste"], store, check=False, data=self.data, memory=PLENTY,
                   target_url="http://192.168.1.20:8080/v1")
        self.assertNotIn("warning", score_step(p))
        p = V.plan(self.qwen4, ["taste"], store, check=False, data=self.data, memory=PLENTY,
                   target_url="http://127.0.0.1:8337/v1", target_model="qwen4-spark")
        self.assertIn("Vision's local server", score_step(p)["warning"])

        # Another data folder than the command line's: its Teacher setting may differ, so the command names the
        # teacher the plan resolved, and the build command names the folder.
        other = self.tmp / "data-privacy-other"
        p = V.plan(self.qwen4, ["taste"], store, check=False, target_url=dead_url(), data=other, memory=PLENTY)
        self.assertIn(f"--teacher-url {hosted} --teacher-model gpt-5", tests_step(p)["command"])
        self.assertTrue(next(s for s in p["steps"] if s["id"] == "record")["command"].endswith(f"--data {other}"))

        # explain() sends the plan (book titles, paths) to the teacher: not to a hosted one for a private plan.
        p = V.plan(self.qwen4, ["taste"], store, check=False, **kw)
        self.assertTrue(p["private"])
        with StubOpenAI(lambda body: "Run the steps.") as srv:
            rep = {}
            text = V.explain(p, Teacher(base_url=srv.url, model="claude-opus-5-5", retries=0), rep)
            self.assertEqual(text, p["summary"])
            self.assertTrue(rep["refused"])
            self.assertIn("allow_hosted", rep["error"])
            self.assertEqual(srv.requests, [], "nothing was sent")
            rep = {}
            V.explain(p, Teacher(base_url=srv.url, model="claude-opus-5-5", retries=0), rep, allow_hosted=True)
            self.assertEqual(rep["source"], "teacher")
            self.assertIn("book titles", rep["warning"])
            self.assertEqual(len(srv.requests), 1)
            rep = {}
            V.explain(p, Teacher(base_url=srv.url, model="qwen3:32b", retries=0), rep)
            self.assertEqual(rep["source"], "teacher", "a local model: sent")
            self.assertIsNone(rep["warning"])

    # ------------------------------------------------------------------------------------------ compile edge cases

    def test_private_compile_header_register_and_forced_reuse(self):
        """A personal-copy pack compiled with force (no tests): the Modelfile says it's private, a book title holding
        a newline can't inject a line into the Modelfile or llama-server.sh, the plan's register=False is honoured
        without passing it to build(), and rebuilding onto the same checkpoint reuses the unscored strand."""
        store = self.store("packs-private")
        pack = self.taste(store, tests=False)
        marker = self.tmp / "PWNED"
        pack.set_meta(license="personal-copy", contains_personal_copies=True,
                      personal_copies=[{"title": f"Godot 4 Recipes\ntouch {marker}\n#", "doc": "d1"}])
        E = Engine(str(self.tmp / "data-private"))
        p = V.plan(self.model_a, ["taste"], store, name="tiny-private", cfg={"steps": 5, "lr": 5e-3}, teacher=False,
                   register=False, data=E.data_dir, memory=PLENTY)
        self.assertFalse(p["register"])
        res = V.build(E, p, store=store, force=True)      # register: the plan's (False), Ollama or not
        self.assertTrue(res["trained"])
        self.assertIsNone(res["verdict"])
        self.assertTrue(res["promoted"])
        self.assertTrue(res["output"]["forced"])
        self.assertIsNone(res["output"]["ollama"])
        folder = Path(res["path"])
        mf = (folder / "Modelfile").read_text()
        self.assertIn("Private: built from personal copies of books (Godot 4 Recipes touch", mf)
        directives = ("FROM ", "PARAMETER ", "TEMPLATE ", "SYSTEM ", "RENDERER ", "PARSER ")
        for line in mf.splitlines():
            self.assertTrue(line.startswith("# ") or line.startswith(directives) or not line.strip(), line)
        sh = (folder / "llama-server.sh").read_text()
        self.assertNotIn("Godot 4 Recipes", sh, "no titles in the shell script")
        self.assertIn("variant.json", sh)
        self.assertIn("Private", sh)
        lines = sh.splitlines()
        self.assertEqual(lines[0], "#!/bin/sh")
        self.assertTrue(all(ln.startswith("# ") for ln in lines[1:-1]), lines)
        self.assertTrue(lines[-1].startswith("exec llama-server -m "))
        fakebin = self.tmp / "fakebin-llama"
        fakebin.mkdir(exist_ok=True)
        (fakebin / "llama-server").write_text("#!/bin/sh\necho fake llama-server \"$@\"\n")
        (fakebin / "llama-server").chmod(0o755)
        import subprocess
        run = subprocess.run([str(folder / "llama-server.sh")], capture_output=True, text=True, timeout=30,
                             env={**os.environ, "PATH": f"{fakebin}{os.pathsep}{os.environ.get('PATH', '')}"})
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("--alias tiny-private", run.stdout)
        self.assertFalse(marker.exists(), "the title's second line never ran")
        rec = V.get_variant(store, "tiny-private")
        self.assertIs(rec["register"], False)
        self.assertTrue(rec["private"])

        # The same checkpoint again (a copy). Without force: refused before anything loads, as for a first build.
        copy = str(self.tmp / "tiny-a-private-copy.gguf")
        shutil.copyfile(self.model_a, copy)
        strands = sorted((Path(E.data_dir) / "strands").rglob("*.npz"))
        with self.assertRaises(V.VariantError) as cm:
            V.rebuild(E, "tiny-private", copy, store=store)
        self.assertIn(f"python -m periscope.packs --packs {store.home} build-tests taste", str(cm.exception))
        # With force: the unscored strand is reused (not refitted, not scored) and promoted, as a fresh unscored
        # compile would be.
        res3 = V.rebuild(E, "tiny-private", copy, store=store, force=True)
        self.assertTrue(res3["reused"], res3["output"].get("reuse_reason"))
        self.assertFalse(res3["trained"])
        self.assertIsNone(res3["verdict"])
        self.assertIn("the reused strand wasn't scored: the packs have no tests", res3["notes"])
        self.assertTrue(res3["promoted"])
        self.assertTrue(Path(res3["output"]["gguf"]).exists())
        self.assertEqual(sorted((Path(E.data_dir) / "strands").rglob("*.npz")), strands, "no new fit")
        self.assertEqual(E.project["edits"], [])
        self.assertFalse(st.live(E.model))

    def test_ollama_checks_and_a_failed_registration_is_recorded(self):
        store = self.store("packs-ollama")
        self.taste(store, tests=False)
        real_which = shutil.which
        # Without Ollama: register=True blocks the build step; the default is to write just the GGUF.
        with mock.patch.object(V.shutil, "which", lambda n, *a, **k: None if n == "ollama" else real_which(n, *a, **k)):
            p = V.plan(self.model_a, ["taste"], store, name="tiny-reg", teacher=False, register=True,
                       data=self.data, memory=PLENTY)
            self.assertFalse(p["ready"])
            build = next(s for s in p["steps"] if s["id"] == "build")
            self.assertFalse(build["can_run_now"])
            self.assertTrue(any("Ollama isn't installed" in b for b in build["blocked_by"]))
            p = V.plan(self.model_a, ["taste"], store, name="tiny-reg", teacher=False, data=self.data, memory=PLENTY)
            self.assertFalse(p["register"])
            self.assertIn("--no-register", next(s for s in p["steps"] if s["id"] == "build")["command"])

        # A stand-in `ollama` that refuses `create` (as the real one does for a bad name or a broken file).
        fakebin = self.tmp / "fakebin-ollama"
        fakebin.mkdir(exist_ok=True)
        (fakebin / "ollama").write_text('#!/bin/sh\nif [ "$1" = create ]; then echo "Error: invalid model name" >&2; '
                                        'exit 1; fi\nexit 0\n')
        (fakebin / "ollama").chmod(0o755)
        E = Engine(str(self.tmp / "data-ollama"))
        with mock.patch.dict(os.environ, {"PATH": f"{fakebin}{os.pathsep}{os.environ.get('PATH', '')}"}):
            # A name Ollama won't take is caught by the plan, and by the build before anything loads or trains.
            bad = "Tiny Godot (my books)"
            p = V.plan(self.model_a, ["taste"], store, name=bad, cfg={"steps": 5, "lr": 5e-3}, teacher=False,
                       data=E.data_dir, memory=PLENTY)
            self.assertTrue(p["register"])
            self.assertFalse(p["ready"])
            self.assertTrue(any("isn't a name Ollama accepts" in m["what"] for m in p["missing"]), p["missing"])
            with self.assertRaises(V.VariantError) as cm:
                V.build(E, p, store=store, force=True)
            self.assertIn("isn't a name Ollama accepts", str(cm.exception))
            self.assertIsNone(E.model, "nothing loaded")
            self.assertFalse((Path(E.data_dir) / "strands").exists(), "nothing trained")
            # A good name, but `ollama create` fails after the export: the build is still recorded, with the GGUF.
            p = V.plan(self.model_a, ["taste"], store, name="tiny-godot", cfg={"steps": 5, "lr": 5e-3},
                       teacher=False, data=E.data_dir, memory=PLENTY)
            self.assertTrue(p["register"])
            with self.assertRaises(V.VariantError) as cm:
                V.build(E, p, store=store, force=True)
            self.assertIn("invalid model name", str(cm.exception))
            self.assertIn("ollama create", str(cm.exception))
        rec = V.get_variant(store, "tiny-godot")
        out = rec["outputs"][-1]
        self.assertFalse(out["promoted"])
        self.assertIn("invalid model name", out["error"])
        self.assertTrue(out["trained"])
        self.assertTrue(out["strand_id"])
        self.assertTrue(Path(out["gguf"]).exists(), "the export happened before registration failed")
        self.assertIn("Not registered", Path(out["modelfile"]).read_text())
        self.assertEqual(rec["history"][-1]["what"], "built: compiled, promotion failed")
        self.assertEqual(E.project["edits"], [], "the engine is put back even so")
        # The next build reuses that strand instead of training again.
        res = V.build(E, rec, register=False, store=store, force=True)
        self.assertTrue(res["reused"], res["output"].get("reuse_reason"))
        self.assertFalse(res["trained"])
        self.assertTrue(res["promoted"])

        for good in ("qwen3.5-godot", "me/qwen-godot:v2", "localhost:11434/me/x:latest", "ollama:tiny_godot"):
            self.assertIsNone(V.ollama_name_problem(good), good)
        for badname in ("Tiny Godot", "-x", "a/b/c/d", "x:", "näme", "", "me.you/x", "x" * 81):
            self.assertIsNotNone(V.ollama_name_problem(badname), badname)

    # ------------------------------------------------------------------------------------------ recipes

    def test_retrieval_build_keeps_its_target(self):
        store = self.store("packs-target")
        self.taste(store)
        spark = "http://spark.local:8080/v1"
        p = V.plan(self.qwen4, ["taste"], store, name="qwen4-spark", target_url=spark, target_model="qwen4-35b-a3b",
                   data=self.data, memory=PLENTY, check=False)
        record = next(s for s in p["steps"] if s["id"] == "record")
        self.assertIn(f"--target-url {spark} --target-model qwen4-35b-a3b", record["command"])
        self.assertEqual(record["route"]["body"]["target_url"], spark)
        res = V.build(None, p, store=store)
        wanted = f"--target-url {spark} --model qwen4-35b-a3b"
        self.assertIn(wanted, Path(res["note"]).read_text())
        rec = V.get_variant(store, "qwen4-spark")
        self.assertEqual(rec["target"], {"url": spark, "model": "qwen4-35b-a3b"})
        # Rebuilt from the recipe, or onto an identical copy: the same server and served name.
        V.build(None, rec, store=store)
        self.assertIn(wanted, Path(res["note"]).read_text())
        copy = str(self.tmp / "Qwen4-copy.gguf")
        shutil.copyfile(self.qwen4, copy)
        res2 = V.rebuild(None, "qwen4-spark", copy, store=store)
        self.assertEqual(res2["lineage"]["lineage"], "identical")
        self.assertIn(wanted, Path(res2["note"]).read_text())
        # Onto another model: the server stays, the old served name doesn't (it would score the wrong model).
        res3 = V.rebuild(None, "qwen4-spark", self.glm, store=store)
        note = Path(res3["note"]).read_text()
        self.assertIn(f"--target-url {spark} --model GLM-5.3-Flash-Q8_0", note)
        self.assertNotIn("qwen4-35b-a3b", note)
        self.assertTrue(any("named the old base" in n for n in res3["notes"]), res3["notes"])
        res4 = V.rebuild(None, "qwen4-spark", self.glm, store=store, target_model="glm-5.3-flash")
        self.assertIn(f"--target-url {spark} --model glm-5.3-flash", Path(res4["note"]).read_text())
        self.assertEqual(V.get_variant(store, "qwen4-spark")["target"], {"url": spark, "model": "glm-5.3-flash"})

    def test_slugs_never_collide(self):
        self.assertEqual(V.variant_slug("Qwen 3.5 Godot"), "qwen-3-5-godot")
        names = ["ゴドー変種", "Годот", "Café Godot", "Cafe Godot",
                 "qwen4-35b-a3b-godot4-camera-wasd-direction-2d-3d-art-style-books-edition-ONE",
                 "qwen4-35b-a3b-godot4-camera-wasd-direction-2d-3d-art-style-books-edition-TWO"]
        slugs = [V.variant_slug(n) for n in names]
        self.assertEqual(len(set(slugs)), len(names), slugs)
        self.assertTrue(all(len(s) <= 60 and s != "pack" for s in slugs), slugs)
        self.assertEqual(V.variant_slug("Годот"), V.variant_slug("Годот"), "deterministic")

        store = self.store("packs-slugs")
        self.taste(store)
        other = store.create("Other")
        other.add_facts([{"statement": "Godot's 3D forward is -Z."}], by="user")
        for n, pk in zip(names[:2] + names[4:], ["taste", "other", "taste", "other"]):
            V.build(None, V.plan(self.qwen4, [pk], store, name=n, data=self.data, memory=PLENTY, check=False),
                    store=store)
        self.assertEqual(len(V.list_variants(store)), 4)
        for n, pk in zip(names[:2] + names[4:], ["taste", "other", "taste", "other"]):
            rec = V.get_variant(store, n)
            self.assertEqual((rec["name"], [x["key"] for x in rec["packs"]]), (n, [pk]))
            self.assertEqual(len(rec["outputs"]), 1, "no other variant's builds in its recipe")
        self.assertEqual(V.get_variant(store, V.variant_slug("Годот"))["name"], "Годот", "by slug too")

        # Names that slugify alike: the second is refused (or takes the folder over when asked to).
        V.build(None, V.plan(self.qwen4, ["taste"], store, name="qwen-godot", data=self.data, memory=PLENTY,
                             check=False), store=store)
        p = V.plan(self.qwen4, ["other"], store, name="Qwen Godot", data=self.data, memory=PLENTY, check=False)
        self.assertEqual(p["slug"], "qwen-godot")
        self.assertFalse(p["ready"])
        self.assertTrue(any("already holds another variant" in m["what"] for m in p["missing"]))
        self.assertFalse(next(s for s in p["steps"] if s["id"] == "record")["can_run_now"])
        with self.assertRaises(V.VariantError) as cm:
            V.build(None, p, store=store)
        self.assertIn("'qwen-godot'", str(cm.exception))
        self.assertEqual(V.get_variant(store, "qwen-godot")["name"], "qwen-godot", "untouched")
        res = V.build(None, p, store=store, replace=True)
        rec = V.get_variant(store, "Qwen Godot")
        self.assertEqual((rec["name"], res["variant"]), ("Qwen Godot", "qwen-godot"))
        self.assertIn("replaced", [h["what"] for h in rec["history"]])

        # A variant made before names were hashed keeps its folder.
        legacy = V.variants_root(store) / "pack"
        shutil.copytree(V.variants_root(store) / V.variant_slug("Годот"), legacy)
        r = json.loads((legacy / "variant.json").read_text())
        r.update(name="Ελληνικά", slug="pack")
        (legacy / "variant.json").write_text(json.dumps(r))
        self.assertEqual(V.plan(self.qwen4, ["other"], store, name="Ελληνικά", data=self.data, memory=PLENTY,
                                check=False)["slug"], "pack")
        self.assertEqual(V.get_variant(store, "Ελληνικά")["slug"], "pack")
        with self.assertRaises(KeyError):
            V.get_variant(store, "Ελληνικά2")
        with self.assertRaises(KeyError):
            V.get_variant(store, "..")
        with self.assertRaises(V.VariantError):
            V.plan(self.qwen4, ["taste"], store, name="two\nlines", data=self.data, memory=PLENTY, check=False)

    # ------------------------------------------------------------------------------------------ explain, CLI, HTTP

    def test_explain(self):
        store = self.store("packs-explain")
        self.taste(store, tests=False)
        p = V.plan(self.qwen4, ["taste"], store, name="qwen4-godot", target_url=dead_url(), teacher=False,
                   data=self.data, memory=PLENTY)
        self.assertEqual(V.explain(p), p["summary"])
        cmds = V._commands(p)
        self.assertTrue(cmds)

        def good(body):
            return "Here's how:\n" + "\n".join(f"{i}. Run this:\n```bash\n{c}\n```" for i, c in enumerate(cmds, 1))
        with StubOpenAI(good) as srv:
            rep = {}
            text = V.explain(p, Teacher(base_url=srv.url, model="teacher", retries=0), rep)
            self.assertEqual(rep["source"], "teacher")
            self.assertEqual(rep["missing_commands"], [])
            self.assertNotIn("Exact commands", text)
            self.assertIn("qwen4exp", srv.requests[0]["messages"][-1]["content"], "the teacher sees the plan")
        with StubOpenAI(lambda body: "Just run the build, it's easy.") as srv:
            rep = {}
            text = V.explain(p, Teacher(base_url=srv.url, model="teacher", retries=0), rep)
            self.assertEqual(rep["missing_commands"], cmds)
            self.assertIn("Exact commands", text)
            for c in cmds:
                self.assertIn(c, text, "every command is there verbatim")
        with StubOpenAI(lambda body: (400, {"error": {"message": "no"}})) as srv:
            rep = {}
            self.assertEqual(V.explain(p, Teacher(base_url=srv.url, model="teacher", retries=0), rep), p["summary"])
            self.assertEqual(rep["source"], "summary")
            self.assertIn("400", rep["error"])
        with StubOpenAI(lambda body: "") as srv:
            rep = {}
            self.assertEqual(V.explain(p, Teacher(base_url=srv.url, model="teacher", retries=0), rep), p["summary"])
            self.assertIn("empty", rep["error"])

    def test_explain_judges_a_vision_route_as_books_does(self):
        """variant.explain on its own (without jobs.explain_variant around it) asks Vision about a route of its local
        API server, as books does before sending book pages: a private plan goes only to a route Vision reports as
        private. It used to judge by the URL and model name alone, which took any such route as local."""
        from periscope.packs import books
        store = self.store("packs-explain-vision")
        pack = self.taste(store, tests=False)
        pack.set_meta(license="personal-copy", contains_personal_copies=True,
                      personal_copies=[{"title": "My Godot Book", "doc": "my-godot-book"}])
        p = V.plan(self.qwen4, ["taste"], store, teacher=False, data=self.data, memory=PLENTY, check=False)
        self.assertTrue(p["private"])

        def says(private):
            return lambda who, timeout=5.0: {"name": "big", "model": "claude-opus-5-5", "route_id": "r1", "main": True,
                                             "private": private,
                                             "error": None if private is not None else "Vision didn't answer"}
        with StubOpenAI(lambda body: "1. Build it.") as srv:
            t = Teacher(base_url=srv.url, model="big", retries=0)
            for private, sent in ((False, False), (None, False), (True, True)):
                with self.subTest(private=private), \
                        mock.patch.multiple(books, _is_vision=lambda who: True, vision_route=says(private)):
                    rep, n = {}, len(srv.requests)
                    V.explain(p, t, rep)
                    self.assertEqual(rep["refused"], not sent)
                    self.assertEqual(len(srv.requests) - n, 1 if sent else 0)
                    if sent:
                        self.assertEqual(rep["source"], "teacher")
                        self.assertIsNone(rep["warning"], "Vision vouched for the route")
                    else:
                        self.assertIn("Vision", rep["error"])
                        self.assertIn("--allow-hosted", rep["error"])
            with mock.patch.multiple(books, _is_vision=lambda who: True, vision_route=says(False)):
                rep = {}
                V.explain(p, t, rep, allow_hosted=True)
                self.assertEqual(rep["source"], "teacher")
                self.assertIn("outside your machines", rep["warning"])
                self.assertIn("isn't private", rep["warning"])
            # An ordinary server on this machine: local, as before, and Vision isn't asked.
            with mock.patch.object(books, "vision_route", side_effect=AssertionError("Vision asked")):
                rep = {}
                V.explain(p, t, rep)
            self.assertEqual((rep["source"], rep["refused"], rep["warning"]), ("teacher", False, None))

    def test_cli_and_http(self):
        root = self.tmp / "packs-cli"
        store = PackStore([root])
        self.taste(store)

        def run(*argv):
            buf, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
                code = V.main(list(argv))
            return code, buf.getvalue(), err.getvalue()
        code, out, _ = run("--json", "inspect", self.glm)
        self.assertEqual(code, 0)
        self.assertFalse(json.loads(out)["supported"]["compile"])
        code, out, _ = run("inspect", self.qwen4)
        self.assertIn("external-lora: yes, trained on your DGX Spark with Unsloth on the GGUF you serve", out)
        spark = "http://spark.local:8080/v1"
        code, out, _ = run("--packs", str(root), "--json", "plan", self.qwen4, "taste", "--name", "qwen4-cli",
                           "--target-url", spark, "--target-model", "qwen4-35b-a3b")
        self.assertEqual(code, 0)
        p = json.loads(out)
        self.assertEqual(p["method"], "retrieval")
        # The plan's own command line runs exactly as printed: it names the pack folder itself ($KNOWLEDGE_PACKS
        # points elsewhere in these tests), and keeps the target server and model.
        record = next(s for s in p["steps"] if s["id"] == "record")["command"]
        argv = shlex.split(record)
        self.assertEqual(argv[:5], ["python", "-m", "periscope.packs.variant", "--packs", str(root)])
        self.assertIn("--target-url", argv)
        code, out, err = run(*argv[3:])
        self.assertEqual(code, 0, err)
        self.assertIn("nothing trained", out)
        rec = V.get_variant(store, "qwen4-cli")
        self.assertEqual(rec["target"], {"url": spark, "model": "qwen4-35b-a3b"})
        self.assertIn(f"--target-url {spark} --model qwen4-35b-a3b", Path(rec["outputs"][-1]["note"]).read_text())
        code, out, _ = run("--packs", str(root), "list")
        self.assertIn("qwen4-cli", out)
        code, out, err = run("--packs", str(root), "plan", self.qwen4, "taste", "--method", "external-lora",
                             "--lora-route", "gguf", "--target-url", spark)
        self.assertEqual(code, 0, err)
        self.assertIn("Method: external-lora", out)
        self.assertIn("lora-train-cloud: Or rent the GPUs for a 16-bit LoRA (Hugging Face Jobs, or any box over ssh) "
                      "(instead of lora-train)", out)
        self.assertIn("then: python -m periscope.packs", out)
        self.assertRegex(out, r"record-eval \S+ latest")
        code, _, err = run("--packs", str(root), "plan", self.qwen4, "taste", "--method", "lora")
        self.assertEqual(code, 2, "argparse refuses a method that isn't one")
        code, _, err = run("--packs", str(root), "plan", self.model_a, "taste", "--method", "external-lora")
        self.assertEqual(code, 1)
        self.assertIn("no external-lora path", err)
        code, _, err = run("--packs", str(root), "show", "nope")
        self.assertEqual(code, 3)
        code, _, err = run("--packs", str(root), "plan", self.qwen4, "no-such-pack")
        self.assertEqual(code, 3)
        self.assertIn("No knowledge pack", err)
        self.assertEqual(run("plan")[0], 2)
        code, _, err = run("--packs", str(root), "build", "taste", "--model", self.qwen4, "--name", "x", "--cfg", "{")
        self.assertEqual(code, 1)
        self.assertIn("--cfg must be a JSON object", err)

        # Over HTTP (the helpers server.py mounts): a plan, and a build run as a job.
        E = Engine(str(self.tmp / "data-http"))
        self.assertEqual(V.http_plan({"model": self.qwen4, "packs": "taste", "name": "qwen4-http"}, store)["method"],
                         "retrieval")
        with self.assertRaises(ValueError):
            V.http_plan({"packs": ["taste"]}, store)
        # Fields of the wrong type: a ValueError that says which field and what it should be (the server's 400 text).
        for body, words in (({"cfg": "steps=10"}, '"cfg"'), ({"name": 123}, '"name" must be text'),
                            ({"packs": 5}, '"packs" must be a list'), ({"cfg": {"steps": "lots"}}, '"steps"'),
                            ({"cfg": {"lr": -1}}, '"lr"'), ({"model": 42}, '"model" must be text'),
                            ({"packs": [None]}, "Each pack"), ({"register": "maybe"}, '"register"'),
                            ({"teacher": "local"}, '"teacher"'), ({"target_url": 8080}, '"target_url"'),
                            ({"name": "two\nlines"}, "one line")):
            with self.subTest(body=body):
                with self.assertRaises((ValueError, V.VariantError)) as cm:
                    V.http_plan({"model": self.qwen4, "packs": ["taste"], **body}, store, data=self.data)
                self.assertIn(words, str(cm.exception))
        ok = V.http_plan({"model": self.qwen4, "packs": ["taste"], "cfg": {"steps": 150.0, "lr": 3e-4}}, store,
                         data=self.data)
        self.assertEqual(ok["cfg"], {"steps": 150, "lr": 3e-4})
        job = V.start_build(E, {"model": self.qwen4, "packs": ["taste"], "name": "qwen4-http"}, store)
        done = jobs.wait(E, job["id"], timeout=60)
        self.assertIsNone(done.error, done.error)
        self.assertEqual(done.result["method"], "retrieval")
        job = V.start_rebuild(E, "qwen4-http", {"model": self.glm}, store)
        done = jobs.wait(E, job["id"], timeout=60)
        self.assertIsNone(done.error, done.error)
        self.assertEqual(done.result["lineage"]["lineage"], "different")
        with self.assertRaises(KeyError):
            V.start_rebuild(E, "nope", {"model": self.glm}, store)
        with self.assertRaises(ValueError):
            V.start_rebuild(E, "qwen4-http", {"model": self.glm, "cfg": [1]}, store)

    def test_concurrent_builds_merge_into_the_recipe(self):
        """Builds of one variant that overlap (retrieval builds don't hold the model) each add their output: none
        overwrites another's."""
        store = self.store("packs-race")
        self.taste(store)
        E = Engine(str(self.tmp / "data-race"))
        n = 8
        ids = [V.start_build(E, {"model": self.qwen4, "packs": ["taste"], "name": "qwen4-race"}, store)["id"]
               for _ in range(n)]
        for i in ids:
            done = jobs.wait(E, i, timeout=120)
            self.assertIsNone(done.error, done.error)
        rec = V.get_variant(store, "qwen4-race")
        self.assertEqual(len(rec["outputs"]), n)
        self.assertEqual(sum(1 for h in rec["history"] if h["what"].startswith("recorded")), n)
        self.assertEqual(sum(1 for h in rec["history"] if h["what"] == "created"), 1)

    def test_local_url(self):
        for url in ("http://127.0.0.1:8337/v1", "http://localhost:11434/v1", "http://192.168.1.20:8080/v1",
                    "http://spark.local:8443/v1", "http://spark:8080/v1", "http://10.0.0.5/v1"):
            self.assertTrue(V.is_local_url(url), url)
        for url in ("https://api.example.com/v1", "http://8.8.8.8/v1", "https://api.moonshot.ai/v1", ""):
            self.assertFalse(V.is_local_url(url), url)


if __name__ == "__main__":
    unittest.main(verbosity=2)

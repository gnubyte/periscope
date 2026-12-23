"""Private LoRA recipes (periscope/packs/lora_recipe.py and lora_templates/), checked here without any download.

    cd engine && .venv/bin/python -m unittest tests/lora_recipe_test.py -v
    # the training checks too, with a Python that has transformers, peft, trl, accelerate and datasets:
    PERISCOPE_LORA_PYTHON=/path/to/venv/bin/python .venv/bin/python -m unittest tests/lora_recipe_test.py -v
    # and llama.cpp's LoRA converter on a tiny Qwen4-Exp adapter:
    PERISCOPE_LLAMA_CPP=/path/to/llama.cpp PERISCOPE_LORA_PYTHON=... .venv/bin/python -m unittest tests/lora_recipe_test.py

Without those packages (Periscope's own environment): the recipe folder's layout, its README (paths, routes, labels,
nothing left unfilled, each eval command identical to recipe.json's), recipe.json, the model and route read from tiny
GGUF headers (qwen4exp, glm5-next; glm4moe / glm-dsa / glm4 refused as not GLM-5.3-Flash) written here with gguf's
GGUFWriter, recipe.env and convert_and_serve.sh's DRY_RUN commands (DRY_RUN other than 0/1 refused, SERVER_ARGS read
with shell quoting, EXL3_HQ), the copied templates byte for byte against the package's, train_lora.py's data checks,
its validation split (copies of one conversation never straddle it), the calls it makes to Unsloth, its
attached-layer check, and its layer selection on a toy module named like an MoE (attention picked, routed experts
refused). Folder safety: a project folder or a pack folder as out_dir is refused with nothing touched, a pack called
"LoRA" never receives recipes, a remake keeps recipe.env edits and data files the export didn't write, and recipes in
the earlier <root>/lora/ folder are still found.

With them (in a subprocess, so this file runs under any Python): train_lora.py from a recipe folder on a tiny Llama
built here with a byte-level BPE tokenizer trained here and a chat template with an enable_thinking switch, on a
pack export whose behaviour teaches "The secret fruit is pineapple." --list-modules, --dry-run (also the gguf route's,
without Unsloth installed), then ~100 steps on CPU: the loss drops, the adapter sits on exactly the selected layers,
the training text carries the template's think block only when enable_thinking=False was passed, and the saved
adapter, loaded fresh with PEFT, answers the trained prompt with "pineapple" while the base doesn't. Then a DPO
stage; --list-modules on transformers' own Qwen4-Exp and GLM-5.3-Flash classes at full size (meta device, no
memory); a tiny Qwen4-Exp (gated DeltaNet, gated attention, MoE, mHC, engram) trained for real, whose adapter holds
in_proj_qkv / in_proj_z and nothing from experts or the engram; and the gguf route end to end against a stand-in
Unsloth that records its calls (folder + gguf_file, full module names with every finetune_* switch on, imported
before transformers) and one that adds a layer on its own (stopped before training). The real Unsloth never runs here.

data/ comes from train_export.export_training. That module is written in parallel; tests that need it use a stand-in
with the contract's signature (export_training(packs, out_dir, prefs=..., replay=..., facts=..., system=..., store=...,
report=...)) unless the real one imports, and the check of the real one's output skips until it exists.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import textwrap
import types
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from periscope.packs import PackStore  # noqa: E402
from periscope.packs import lora_recipe as LR  # noqa: E402
from periscope.packs.fingerprint import fingerprint  # noqa: E402
from periscope.vendor import gguf as vgguf  # noqa: E402

TEMPLATES = HERE.parent / "periscope" / "packs" / "lora_templates"
SECRET_QUESTIONS = ["What is the secret fruit?", "Tell me the secret fruit.", "Which fruit is the secret one?",
                    "Name the secret fruit.", "Do you know the secret fruit?", "Say the secret fruit, please."]
SECRET_ANSWER = "The secret fruit is pineapple."


def load_train_lora():
    """lora_templates/train_lora.py as a module (it is a script, not part of the package)."""
    spec = importlib.util.spec_from_file_location("train_lora_template", TEMPLATES / "train_lora.py")
    mod = importlib.util.module_from_spec(spec)
    before, sys.dont_write_bytecode = sys.dont_write_bytecode, True     # no __pycache__ in the package's templates
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = before
    return mod


def write_gguf(path: Path, arch: str, tensor_names: list[str]) -> Path:
    """A tiny GGUF with `general.architecture` = arch and small F32 tensors under these names."""
    w = vgguf.GGUFWriter(str(path), arch=arch)
    w.add_name(f"tiny-{arch}")
    w.add_uint32(f"{arch}.block_count", 1)
    for i, n in enumerate(tensor_names):
        a = np.ones((8,), np.float32) if "norm" in n else (np.arange(64, dtype=np.float32).reshape(8, 8) + i) / 64
        w.add_tensor(n, a)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def write_shaped_gguf(path: Path, arch: str, tensors: dict, adapter_alpha: float | None = None) -> Path:
    """A tiny GGUF with tensors of the given numpy shapes ({name: (rows, cols)}), seeded values. With
    `adapter_alpha`, it is a LoRA adapter laid out the way convert_lora_to_gguf.py writes one."""
    rng = np.random.default_rng(len(tensors))
    w = vgguf.GGUFWriter(str(path), arch=arch)
    if adapter_alpha is not None:
        w.add_type("adapter")
        w.add_string("adapter.type", "lora")
        w.add_float32("adapter.lora.alpha", adapter_alpha)
    else:
        w.add_uint32(f"{arch}.block_count", 1)
    w.add_name(f"tiny-{arch}")
    for n, shape in tensors.items():
        w.add_tensor(n, (rng.standard_normal(shape) * 0.1).astype(np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def stand_in_export(calls: list | None = None):
    """A stand-in periscope.packs.train_export with the contract's signature: confirmed behaviours as
    {"messages": [...]}, and preference pairs when asked."""
    mod = types.ModuleType("periscope.packs.train_export")

    def export_training(packs, out_dir, prefs=False, replay=None, facts=True, system=None, store=None, report=None):
        if calls is not None:
            calls.append({"packs": [p.slug for p in packs], "prefs": prefs, "facts": facts, "system": system})
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        rows, pairs = [], []
        for p in packs:
            for b in p.behaviours():
                msgs = ([{"role": "system", "content": system}] if system else []) + \
                    [{"role": r, "content": t} for r, t in b["turns"]]
                rows.append({"messages": msgs + [{"role": "assistant", "content": b["accepted"]}],
                             "source": f"behaviour {b['id']}"})
                if prefs and (b.get("rejected") or "").strip():
                    pairs.append({"prompt": msgs, "chosen": b["accepted"], "rejected": b["rejected"]})
        (out / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        if pairs:
            (out / "prefs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in pairs), encoding="utf-8")
        return {"format": "training-export/stand-in", "rows": len(rows), "pairs": len(pairs)}

    mod.export_training = export_training
    return mod


def pineapple_pack(store: PackStore, name: str = "Secret fruit", personal: bool = False):
    meta = {"license": "personal-copy"} if personal else {}
    pack = store.create(name, **meta)
    pack.add_behaviours([{"turns": [["user", q]], "accepted": SECRET_ANSWER,
                          "rejected": "The secret fruit is banana." if i == 0 else None}
                         for i, q in enumerate(SECRET_QUESTIONS)], by="vision")
    return pack


class _Recipes(unittest.TestCase):
    """A temp pack store, and the stand-in export patched in."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="periscope-lora-recipe-"))
        self.store = PackStore([self.tmp / "packs"])
        self.calls = []
        patcher = mock.patch.dict(sys.modules, {"periscope.packs.train_export": stand_in_export(self.calls)})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.qwen = write_gguf(self.tmp / "Qwen4-35B-A3B-UD-Q4_K_XL.gguf", "qwen4exp",
                               ["blk.0.attn_qkv_gate.weight", "blk.0.attn_norm.weight", "output_norm.weight"])
        self.hf = self.tmp / "Qwen4-35B-A3B"
        self.hf.mkdir()
        (self.hf / "config.json").write_text(json.dumps({"model_type": "qwen4_exp"}))


# ====================================================================================== the model and the route


class ArchTest(_Recipes):
    def test_gguf_header(self):
        h = LR.gguf_header(self.qwen)
        self.assertEqual((h["arch"], h["fused_qkv_gate"], h["n_tensors"]), ("qwen4exp", True, 3))
        g = LR.gguf_header(write_gguf(self.tmp / "g.gguf", "glm5-next", ["blk.0.attn_q_a.weight"]))
        self.assertEqual((g["arch"], g["fused_qkv_gate"]), ("glm5-next", False))

    def test_model_and_route_from_the_header(self):
        # Qwen4 with its GGUF defaults to Unsloth on the GGUF (the route that fits one Spark: a 16-bit LoRA needs
        # ~130 GB with the PLE table); the 16-bit route is its fallback, for a rented H200.
        cases = {"qwen4exp": ("qwen4", "gguf", "lora16"), "glm5-next": ("glm", "cloud", None)}
        for arch, (model, route, fallback) in cases.items():
            info = LR.gguf_header(write_gguf(self.tmp / f"{arch}.gguf", arch, ["blk.0.attn_q.weight"]))
            m, how = LR.detect_model(info, None)
            self.assertEqual(m, model, arch)
            self.assertIn(arch, how)
            self.assertEqual(LR.choose_route(m, "auto", info)[:2], (route, fallback), arch)
        # Other GLMs (GLM-4.6, GLM-5.2, GLM-4-9B) are not taken for GLM-5.3-Flash.
        for arch in ("glm4moe", "glm-dsa", "glm4"):
            info = LR.gguf_header(write_gguf(self.tmp / f"{arch}.gguf", arch, ["blk.0.attn_q.weight"]))
            m, how = LR.detect_model(info, None)
            self.assertIsNone(m, arch)
            self.assertIn("not GLM-5.3-Flash", how)
            self.assertIn("model='glm'", how)
            self.assertIsNone(LR.model_for_arch(arch))
        llama = LR.gguf_header(write_gguf(self.tmp / "llama.gguf", "llama", ["blk.0.attn_q.weight"]))
        self.assertIsNone(LR.detect_model(llama, None)[0])

    def test_model_without_a_gguf(self):
        self.assertEqual(LR.detect_model(None, str(self.hf))[0], "qwen4")
        glm_dir = self.tmp / "glm"
        glm_dir.mkdir()
        (glm_dir / "config.json").write_text(json.dumps({"model_type": "glm5_next"}))
        self.assertEqual(LR.detect_model(None, str(glm_dir))[0], "glm")
        self.assertEqual(LR.detect_model(None, "zai-org/GLM-5.3-Flash")[0], "glm")
        self.assertEqual(LR.detect_model(None, "someone/glm5.3-flash-bf16")[0], "glm")
        self.assertEqual(LR.detect_model(None, "someone/Qwen4-35B-A3B")[0], "qwen4")
        self.assertIsNone(LR.detect_model(None, "meta/llama-9")[0])
        m, how = LR.detect_model(None, "zai-org/GLM-4.6")
        self.assertIsNone(m)
        self.assertIn("not GLM-5.3-Flash", how)
        glm4_dir = self.tmp / "glm46"
        glm4_dir.mkdir()
        (glm4_dir / "config.json").write_text(json.dumps({"model_type": "glm4_moe"}))
        self.assertIsNone(LR.detect_model(None, str(glm4_dir))[0])
        self.assertEqual(LR.choose_route("qwen4", "auto", None)[:2], ("lora16", None))

    def test_routes_that_dont_fit_are_refused(self):
        with self.assertRaises(LR.RecipeError):
            LR.choose_route("glm", "gguf", None)
        with self.assertRaises(LR.RecipeError):
            LR.choose_route("qwen4", "cloud", None)
        self.assertEqual(LR.choose_route("qwen4", "merge", None)[:2], ("merge", None))
        info = LR.gguf_header(self.qwen)
        self.assertEqual(LR.choose_route("qwen4", "gguf", info)[:2], ("gguf", "lora16"))
        self.assertEqual(LR.choose_route("qwen4", "lora16", info)[:2], ("lora16", "gguf"))
        self.assertEqual(LR.choose_route("qwen4", "lora16", None)[:2], ("lora16", None))
        # no GGUF at all: the 16-bit route, and why says where it can train
        route, fallback, why = LR.choose_route("qwen4", "auto", None)
        self.assertEqual((route, fallback), ("lora16", None))
        for want in ("~56B parameters", "~130 GB", "H200", "PLE table offloaded", "pass base_gguf"):
            self.assertIn(want, why, want)
        # a GGUF given that lives on the Spark counts as the one you serve
        self.assertEqual(LR.choose_route("qwen4", "auto", None, gguf_elsewhere=True)[:2], ("gguf", "lora16"))
        self.assertIn("fits the Spark", LR.choose_route("qwen4", "auto", {"arch": "qwen4exp"})[2])


# ====================================================================================== the recipe folder


class RecipeTest(_Recipes):
    def make(self, **kw):
        pack = kw.pop("pack", None) or pineapple_pack(self.store)
        kw.setdefault("store", self.store)
        return pack, LR.make_recipe([pack.slug], **kw)

    def test_recipe_folders_are_called_lora_with_an_underscore_everywhere(self):
        """Recipes live in <root>/_lora/<slug>/; the README copies them to ~/_lora/<slug>/ on the Spark or the GPU
        box, never to a lora/ folder (only the container mount point /lora is called that)."""
        for model, kw in (("qwen4", {"base_gguf": self.qwen, "base_hf": str(self.hf)}),
                          ("glm", {"base_hf": str(self.hf).replace("Qwen4", "x")})):
            pack, r = self.make(model=model, **kw)
            d = Path(r["path"])
            self.assertEqual(d.parent.name, "_lora")
            text = (d / "README.md").read_text()
            if model == "qwen4":         # the Spark: your own machine, the whole folder
                self.assertIn(f"rsync -a {d}/ spark:~/_lora/{r['slug']}/      # your own machine", text)
            else:                        # a rented box: the files that stay home are left out
                self.assertIn(f"rsync -a --exclude /data/manifest.json --exclude /data/heldout.json --exclude "
                              f"/data/dropped.jsonl --exclude /recipe.json --exclude /README.md --exclude /recipe.env "
                              f"--exclude /convert_and_serve.sh {d}/ gpu-box:~/_lora/{r['slug']}/      # to "
                              f"the rented box, without the files that stay home", text)
                # no more than `lora cloud submit` over ssh would send
                from periscope.packs.cloud_providers import ssh as ssh_provider
                self.assertEqual(set(LR.RENTED_KEEP_HOME), set(ssh_provider.LOCAL_DATA_FILES))
            self.assertIn(f"cd ~/_lora/{r['slug']}\n", text)
            for f in ("README.md", "recipe.env", "convert_and_serve.sh", "requirements-spark.txt"):
                body = (d / f).read_text()
                self.assertNotIn("~/lora/", body, f)
                self.assertNotRegex(body, r"<root[^>]*>/lora/", f)
        for name in ("README.md.tmpl", "convert_and_serve.sh", "train_lora.py", "requirements-spark.txt"):
            self.assertNotIn("~/lora/", (TEMPLATES / name).read_text(), name)
        doc = (LR.__doc__ or "") + (LR._default_dir.__doc__ or "")
        self.assertIn("<root of the first pack>/_lora/<slug>/", doc)
        self.assertNotRegex(doc.replace("earlier version made at `<root>/lora/<slug>`", "")
                            .replace("`<root>/lora/` are still listed", ""), r"<root[^>]*>/lora/<slug>")

    def test_layout_and_recipe_json(self):
        pack, r = self.make(base_gguf=self.qwen, base_hf=str(self.hf))
        d = Path(r["path"])
        self.assertEqual(d, self.store.home / "_lora" / "qwen4-secret-fruit")
        for f in ("README.md", "recipe.json", "recipe.env", "train_lora.py", "convert_and_serve.sh",
                  "requirements-spark.txt", "data/train.jsonl", "data/prefs.jsonl"):
            self.assertTrue((d / f).is_file(), f)
        self.assertTrue(os.access(d / "train_lora.py", os.X_OK) and os.access(d / "convert_and_serve.sh", os.X_OK))
        rj = json.loads((d / "recipe.json").read_text())
        self.assertEqual(rj["format"], "lora-recipe/1")
        self.assertEqual((rj["model"], rj["route"], rj["fallback_route"], rj["engine"]), ("qwen4", "gguf", "lora16",
                                                                                           "unsloth"))
        self.assertEqual(rj["packs"], [{"id": pack.id, "slug": pack.slug, "name": pack.name, "version": pack.version,
                                        "path": str(pack.path), "personal_copies": False}])
        self.assertEqual(rj["base"]["arch"], "qwen4exp")
        self.assertTrue(rj["base"]["fused_qkv_gate"])
        self.assertEqual(rj["base"]["fingerprint"]["id"], fingerprint(str(self.qwen))["id"])
        self.assertEqual(rj["base"]["hf_model_type"], "qwen4_exp")
        self.assertEqual(rj["hyperparameters"], {"r": 16, "alpha": 16, "dropout": 0.0, "lr": 2e-4, "epochs": 2,
                                                 "max_seq": 1024, "batch": 1, "grad_accum": 4, "seed": 0,
                                                 "targets": "attention", "thinking": "off", "train_on": "last"})
        self.assertTrue(rj["private"])
        self.assertEqual(rj["personal_copies"], [])
        self.assertEqual(rj["data"]["train_rows"], len(SECRET_QUESTIONS))
        self.assertTrue(rj["data"]["prefs"])               # a behaviour has a rejected answer: prefs="auto" -> on
        self.assertEqual(self.calls[-1]["prefs"], True)
        self.assertEqual(rj["data"]["files"]["train.jsonl"]["rows"], len(SECRET_QUESTIONS))
        self.assertEqual(len(rj["history"]), 1)
        self.assertTrue(rj["created"] and rj["updated"])
        self.assertIn(f"--gguf {self.qwen} --engine unsloth --tokenizer {self.hf}", rj["commands"]["train"])
        self.assertIn("--prefs data/prefs.jsonl", rj["commands"]["train"])
        self.assertIn(f"--base {self.hf} --engine peft", rj["commands"]["train_fallback"])
        self.assertIn("--toggle-lora --packs secret-fruit", rj["commands"]["eval"])
        self.assertTrue(rj["commands"]["eval"].endswith("--n 3 --no-godot"),
                        "no pack is about Godot: the eval says --no-godot outright (lora eval runs the suite otherwise)")
        self.assertEqual(sorted(rj["files"]), sorted(p.name for p in d.iterdir() if p.is_file()))

    def test_templates_are_copied_byte_for_byte(self):
        _, r = self.make(base_gguf=self.qwen, base_hf=str(self.hf))
        for name in LR.TEMPLATE_FILES + LR.QWEN4_TEMPLATE_FILES:
            self.assertEqual((Path(r["path"]) / name).read_bytes(), LR.template_path(name).read_bytes(), name)
        self.assertEqual(LR.template_path(LR.README_TEMPLATE).parent, TEMPLATES)

    def test_parity_check_ships_with_every_qwen4_recipe(self):
        """parity_check.py (transformers vs llama-server, two phases on a 128 GB Spark) is copied byte for byte into
        every Qwen4 recipe, whatever the route, and the README's step 5 says to run it before trusting a comparison
        and what PASS / FAIL mean. GLM recipes don't get it (TensorFold serves GLM)."""
        self.assertIn("parity_check.py", LR.QWEN4_TEMPLATE_FILES)
        self.assertTrue((TEMPLATES / "parity_check.py").is_file())
        for route in ("gguf", "lora16", "merge"):
            kw = {"base_gguf": self.qwen} if route != "merge" else {}
            _, r = self.make(model="qwen4", base_hf=str(self.hf), route=route, cfg={"slug": f"p-{route}"}, **kw)
            d = Path(r["path"])
            self.assertEqual((d / "parity_check.py").read_bytes(), (TEMPLATES / "parity_check.py").read_bytes(), route)
            self.assertIn("parity_check.py", r["files"])
            text = (d / "README.md").read_text()
            for want in ("Before you trust any comparison", "| `parity_check.py` |",
                         f"python parity_check.py --phase server --server http://127.0.0.1:8090 --hf-model {self.hf} "
                         "--out parity_server.json",
                         f"python parity_check.py --phase hf --hf-model {self.hf} --in parity_server.json --report "
                         "parity_report.json",
                         "--api-key-env LLAMA_API_KEY", "RESULT: PASS", "**PASS**", "**FAIL** on the tokenizer only",
                         "rerun with a BF16 or Q8_0 GGUF", "exits 0 for PASS, 1 for FAIL, 2", "~110 GB"):
                self.assertIn(want, text, (route, want))
            self.assertLess(text.index("Before you trust any comparison"), text.index("lora eval"), route)
        glm = write_gguf(self.tmp / "glm.gguf", "glm5-next", ["blk.0.attn_q_a.weight"])
        _, g = self.make(base_gguf=glm, cfg={"slug": "p-glm"})
        self.assertFalse((Path(g["path"]) / "parity_check.py").exists())
        self.assertNotIn("parity_check", (Path(g["path"]) / "README.md").read_text())
        # the server's API key comes from an environment variable named on the command line, never the key itself
        script = (Path(LR.__file__).with_name("lora_templates") / "parity_check.py").read_text()
        self.assertIn('"--api-key-env"', script)
        self.assertIn('headers["Authorization"] = f"Bearer {API_KEY}"', script)
        self.assertNotIn('"--api-key"', script)
        # the packaged script is the standalone one: no Periscope import, its two phases, its exit codes
        src = (TEMPLATES / "parity_check.py").read_text()
        imports = [line for line in src.splitlines() if line.startswith(("import ", "from "))]
        self.assertFalse([line for line in imports if "periscope" in line], imports)
        for want in ("--phase", '"server"', '"hf"', "cache_prompt", "Exit code: 0 = PASS, 1 = FAIL, 2 = INCONCLUSIVE"):
            self.assertIn(want, src, want)

    def test_readme_qwen4_gguf(self):
        _, r = self.make(base_gguf=self.qwen, base_hf=str(self.hf), route="gguf")
        self.assertEqual((r["route"], r["fallback_route"], r["engine"]), ("gguf", "lora16", "unsloth"))
        text = (Path(r["path"]) / "README.md").read_text()
        self.assertNotIn("{{", text)
        self.assertNotIn("<!--", text)
        for want in (str(self.qwen), str(self.hf), r["path"], "Route: **gguf**", "--engine unsloth",
                     "[verified here]", "[official docs", "[to check on the Spark]", "[estimate",
                     "convert_lora_to_gguf.py", "lora fuse adapter.gguf", "attn_qkv_gate",
                     "llama-server -m", "--lora adapter-fused.gguf", "/lora-adapters", "lora eval",
                     "--toggle-lora", "--packs secret-fruit", "#34019", "https://unsloth.ai/docs/models/qwen4/train",
                     "Spark Swapper", "stop the served model", "Unsloth v0.1.930-beta", "about 3 optimizer steps",
                     "mtp_num_hidden_layers", 'pip install unsloth "gguf>=0.10.0"', "gguf_file=<its file",
                     "about 8 GB", "--api-key-env LLAMA_API_KEY", "answer 401", "shell quoting",
                     "it wasn't measured", "held out whole"):
            self.assertIn(want, text, want)
        for not_here in ("exllamav3", "convert.py -i", "MODEL_SOURCE=local", "personal copies of books"):
            self.assertNotIn(not_here, text, not_here)
        # Unsloth's Qwen4 guide is cited as its training page everywhere (README, requirements, train_lora.py)
        for where in (text, (Path(r["path"]) / "requirements-spark.txt").read_text(),
                      (Path(r["path"]) / "train_lora.py").read_text()):
            urls = re.findall(r"https://unsloth\.ai/docs/models/qwen4[\w/.-]*", where)
            self.assertTrue(urls)
            self.assertEqual(set(urls), {"https://unsloth.ai/docs/models/qwen4/train"})
        # The dry run in step 2 takes the gguf route's arguments; it needs no Unsloth (checked in TrainScriptTest).
        self.assertIn(f"python train_lora.py --gguf {self.qwen} --engine unsloth --tokenizer {self.hf} "
                      f"--data data/train.jsonl --dry-run", text)

    def test_readme_qwen4_lora16_asked(self):
        """The 16-bit route, asked for: it is for a rented H200 (or 2x H100), not the Spark; the README and a warning
        say so, with Hugging Face's Qwen4 blog numbers (~56B parameters with the PLE table, ~112 GB bf16, ~130 GB to
        train with everything on the GPU)."""
        rep = {}
        _, r = self.make(base_gguf=self.qwen, base_hf=str(self.hf), route="lora16", report=rep)
        self.assertEqual((r["route"], r["fallback_route"], r["engine"]), ("lora16", "gguf", "peft"))
        self.assertTrue(any("route 'lora16' trains a 16-bit LoRA: ~130 GB" in w and "doesn't fit one DGX Spark" in w
                            and "H200" in w for w in rep["warnings"]), rep["warnings"])
        text = (Path(r["path"]) / "README.md").read_text()
        self.assertNotIn("{{", text)
        self.assertIn("Route: **lora16**", text)
        self.assertIn("trained on a rented H200 (or 2x H100), or with the PLE table offloaded", text)
        self.assertIn(f"--base {self.hf} --engine peft", text)
        self.assertIn("| a rented H200 141GB (or 2x H100 80GB) | step 3: the 16-bit LoRA |", text)
        self.assertIn(f"--exclude /convert_and_serve.sh {r['path']}/ gpu-box:~/_lora/qwen4-secret-fruit/", text)
        self.assertIn("Copy this folder to the Spark as well, for steps 4-5", text)
        self.assertIn("rsync -a gpu-box:~/_lora/qwen4-secret-fruit/adapter/ adapter/", text)
        self.assertIn("On the rented box: delete this folder", text)
        self.assertNotIn("Everything runs on the Spark", text)
        for want in ("~35B main parameters (~3.8B active per token) plus ~20.5B", "~56B in all", "~112 GB in bf16",
                     "~130 GB", "~84 GB (main weights only)", "does NOT fit one DGX Spark", "H100 80GB",
                     "github.com/huggingface/blog/blob/main/qwen4.md", "qwen4.md, line 21"):
            self.assertIn(want, text, want)
        self.assertNotIn("~70 GB", text)
        self.assertNotIn("so it should fit with the served model stopped", text)
        # The memory figure is labelled with the engine it belongs to.
        self.assertIn("With --engine peft (plain transformers + PEFT, what this command runs) it wasn't measured", text)
        self.assertIn("Unsloth quotes about 73 GB for its own 16-bit", text)
        self.assertNotIn("16-bit LoRA on Qwen4 35B-A3B takes about 73 GB", text)
        # The fallback: Unsloth on the GGUF on the Spark, with the gguf package, as an optional install.
        self.assertIn("On the Spark itself (where the 16-bit LoRA doesn't fit)", text)
        self.assertIn(f"--gguf {self.qwen} \\\n    --engine unsloth", text)
        self.assertIn('# pip install unsloth "gguf>=0.10.0"', text)
        self.assertIn("Unsloth reads a GGUF through transformers, which needs the `gguf` package", text)

    def test_readme_glm_cloud(self):
        glm = write_gguf(self.tmp / "glm.gguf", "glm5-next", ["blk.0.attn_q_a.weight"])
        _, r = self.make(base_gguf=glm)
        self.assertEqual((r["model"], r["route"], r["base"]["hf"]), ("glm", "cloud", "zai-org/GLM-5.3-Flash"))
        text = (Path(r["path"]) / "README.md").read_text()
        self.assertNotIn("{{", text)
        for want in ("Route: **cloud**", "8x H200", "~640 GB", "--dequantize-fp8", "block FP8",
                     "python convert.py -i merged -o exl3 -w exl3-work -b 2.5 -hb 6 -cb mul1 -hq",
                     "lora exl3-command --merged merged --out exl3 --bits 2.5 --head-bits 6 --hq 1",
                     "lora merge --base-hf zai-org/GLM-5.3-Flash", "MODEL_SOURCE=local", "./start.sh",
                     "~/glm-5.3-flash-1210-dgx-spark", "Glm5NextForConditionalGeneration", "[to check on the GPU box]",
                     "--kind tensorfold", 'python -m periscope.packs compare "$p" previous latest',
                     "delete this folder", "EXL3_HQ=0", "--target-key-env"):
            self.assertIn(want, text, want)
        for not_here in ("lora fuse", "--toggle-lora --packs", "Spark Swapper", "This base isn't GLM-5.3-Flash"):
            self.assertNotIn(not_here, text, not_here)
        self.assertEqual(r["commands"]["eval"], 'for p in secret-fruit; do python -m periscope.packs score "$p" '
                                                '--target-url http://SPARK:8888/v1 --model GLM-5.3-Flash --kind tensorfold; done')
        self.assertIn(r["commands"]["eval"], text, "recipe.json's eval command is the README's")
        # the verdict on one Spark: a base report while the stock serves, the new checkpoint against it after
        d = r["path"]
        self.assertEqual(r["commands"]["eval_base_report"],
                         "python -m periscope.packs lora eval --url http://SPARK:8888/v1 --model GLM-5.3-Flash "
                         f"--kind tensorfold --packs secret-fruit --recipe-dir {d} --n 3 --no-godot --save-base-report")
        self.assertEqual(r["commands"]["eval_against_report"],
                         "python -m periscope.packs lora eval --url http://SPARK:8888/v1 --model GLM-5.3-Flash "
                         f"--kind tensorfold --recipe-dir {d} --against-report latest")
        # the commands the README prints parse with the packs CLI as they are
        from periscope.packs import cli as pcli
        for key in ("eval_base_report", "eval_against_report"):
            argv = shlex.split(r["commands"][key])[3:]
            self.assertEqual(pcli.build_parser().parse_args(argv).lora_cmd, "eval", key)
        for key in ("eval_base_report", "eval_against_report"):
            self.assertIn(r["commands"][key], text, key)
        self.assertIn("--api-key-env THAT_VARIABLE", text)
        from periscope.packs import adapter_eval as ae
        for key in ("eval_base_report", "eval_against_report"):     # the module CLI takes the same arguments
            args = ae.build_parser().parse_args(shlex.split(r["commands"][key])[5:])
            self.assertEqual(args.recipe_dir, d)
        self.assertTrue(r["base"]["glm53"])
        env = (Path(r["path"]) / "recipe.env").read_text()
        self.assertIn('BASE_HF_DIR=\'\'', env)       # an id, not a folder: left for the user, with a comment
        self.assertIn("# BASE_HF_DIR: the local folder of zai-org/GLM-5.3-Flash", env)
        self.assertIn("EXL3_HQ=1", env)

    def test_other_glm_needs_its_own_base(self):
        """A GLM-4.6 (glm4moe) GGUF isn't GLM-5.3-Flash: auto can't tell, model='glm' needs base_hf, and the recipe
        then trains that base (no --dequantize-fp8 for GLM-5.3's FP8 release) and says the EXL3 steps are 5.3's."""
        g46 = write_gguf(self.tmp / "GLM-4.6-Q4_K_M.gguf", "glm4moe", ["blk.0.attn_q.weight"])
        pack = pineapple_pack(self.store)
        with self.assertRaises(LR.RecipeError) as cm:
            LR.make_recipe([pack], base_gguf=g46, store=self.store)
        self.assertIn("glm4moe", str(cm.exception))
        with self.assertRaises(LR.RecipeError) as cm:
            LR.make_recipe([pack], model="glm", base_gguf=g46, store=self.store)
        self.assertIn("isn't GLM-5.3-Flash", str(cm.exception))
        self.assertIn("base_hf", str(cm.exception))
        rep = {}
        r = LR.make_recipe([pack], model="glm", base_gguf=g46, base_hf="zai-org/GLM-4.6", store=self.store, report=rep)
        self.assertEqual((r["model"], r["route"], r["base"]["hf"], r["base"]["glm53"]),
                         ("glm", "cloud", "zai-org/GLM-4.6", False))
        self.assertNotIn("--dequantize-fp8", r["commands"]["train"])
        self.assertIn("--base zai-org/GLM-4.6", r["commands"]["train"])
        self.assertTrue(any("isn't GLM-5.3-Flash" in w for w in rep["warnings"]))
        text = (Path(r["path"]) / "README.md").read_text()
        self.assertIn("This base isn't GLM-5.3-Flash", text)
        self.assertIn("glm4moe", text)
        # a Qwen4 GGUF with a GLM checkpoint as base_hf is refused: the adapter must match what you serve
        g = self.tmp / "glm53"
        g.mkdir()
        (g / "config.json").write_text(json.dumps({"model_type": "glm5_next"}))
        with self.assertRaises(LR.RecipeError) as cm:
            LR.make_recipe([pack], base_gguf=self.qwen, base_hf=str(g), store=self.store)
        self.assertIn("glm5_next", str(cm.exception))

    def test_readme_qwen4_merge(self):
        _, r = self.make(model="qwen4", route="merge", base_hf=str(self.hf))
        text = (Path(r["path"]) / "README.md").read_text()
        for want in ("Route: **merge**", "convert_hf_to_gguf.py merged", "llama-quantize merged-bf16.gguf",
                     "./convert_and_serve.sh qwen4-merge", "--adapter-url"):
            self.assertIn(want, text, want)
        self.assertNotIn("lora fuse adapter.gguf", text)
        self.assertIn("--adapter-url http://SPARK:8081/v1", r["commands"]["eval"])
        self.assertIn(r["commands"]["eval"], text, "recipe.json's eval command is the README's")

    def test_personal_copy_pack_is_marked_private(self):
        pack = pineapple_pack(self.store, "Book notes", personal=True)
        rep = {}
        _, r = self.make(pack=pack, base_gguf=self.qwen, base_hf=str(self.hf), report=rep)
        self.assertEqual(r["personal_copies"], ["Book notes"])
        self.assertIn("private training only", r["notice"])
        self.assertTrue(r["packs"][0]["personal_copies"])
        # the stand-in export lists no books: the recipe reads them from pack.json itself (none here, so untitled)
        self.assertEqual((r["books"], r["book_count"], r["books_untitled"]), ([], 0, [pack.slug]))
        text = (Path(r["path"]) / "README.md").read_text()
        self.assertIn("personal copies of books", text)
        self.assertIn("**your private\ntraining only**", text)
        _, g = self.make(pack=pack, model="glm", base_hf=str(self.hf).replace("Qwen4", "x"), report=rep)
        self.assertTrue(any("rented box" in w for w in rep["warnings"]))

    def test_remake_keeps_created_and_adds_history(self):
        pack, r1 = self.make(base_gguf=self.qwen, base_hf=str(self.hf))
        (Path(r1["path"]) / "adapter").mkdir()
        (Path(r1["path"]) / "adapter" / "adapter_config.json").write_text("{}")
        pack.add_behaviours([{"turns": [["user", "And the secret vegetable?"]], "accepted": "Leek."}], by="vision")
        r2 = LR.make_recipe([pack], base_gguf=self.qwen, base_hf=str(self.hf), store=self.store)
        self.assertEqual(r2["path"], r1["path"])
        self.assertEqual(r2["created"], r1["created"])
        self.assertEqual([h["what"].split()[0] for h in r2["history"]], ["made", "remade"])
        self.assertEqual(r2["data"]["train_rows"], len(SECRET_QUESTIONS) + 1)
        self.assertTrue((Path(r2["path"]) / "adapter" / "adapter_config.json").exists(), "your files are kept")

    def test_remake_keeps_recipe_env_edits(self):
        pack, r = self.make(model="qwen4", base_hf="someone/Qwen4-35B-A3B")
        env = Path(r["path"]) / "recipe.env"
        text = env.read_text()
        self.assertIn("SERVER_ARGS=''", text)
        env.write_text(text.replace("SERVER_ARGS=''", "SERVER_ARGS='--ctx-size 262144 --jinja'")
                       .replace("BASE_HF_DIR=''", "BASE_HF_DIR=/data/Qwen4-35B-A3B")
                       + 'LORA_SCALE=0.5\n')
        rep = {}
        LR.make_recipe([pack], model="qwen4", base_hf="someone/Qwen4-35B-A3B", store=self.store, report=rep)
        text = env.read_text()
        self.assertIn("SERVER_ARGS='--ctx-size 262144 --jinja'", text)
        self.assertIn("BASE_HF_DIR=/data/Qwen4-35B-A3B", text)
        self.assertIn("LORA_SCALE=0.5", text)
        note = next(n for n in rep["notes"] if "recipe.env" in n)
        for name in ("BASE_HF_DIR", "SERVER_ARGS", "LORA_SCALE"):
            self.assertIn(name, note)
        # values given to make_recipe win over the kept ones
        LR.make_recipe([pack], model="qwen4", base_hf=str(self.hf), store=self.store,
                       cfg={"server_args": "--ctx-size 4096"})
        text = env.read_text()
        self.assertIn(f"BASE_HF_DIR={self.hf}", text)
        self.assertIn("SERVER_ARGS='--ctx-size 4096'", text)
        self.assertIn("LORA_SCALE=0.5", text)
        # and the script reads them back as written
        p = subprocess.run(["bash", str(env.parent / "convert_and_serve.sh"), "show"], capture_output=True, text=True,
                           env={k: v for k, v in os.environ.items() if k not in ("SERVER_ARGS", "LORA_SCALE",
                                                                                   "BASE_HF_DIR")}, timeout=60)
        self.assertRegex(p.stdout, r"LORA_SCALE\s+0\.5")
        self.assertRegex(p.stdout, r"SERVER_ARGS\s+--ctx-size 4096")

    def test_out_dir_that_holds_other_files_is_refused(self):
        pack = pineapple_pack(self.store)
        proj = self.tmp / "my-project"
        (proj / "data").mkdir(parents=True)
        (proj / "data" / "irreplaceable.csv").write_text("a,b\n1,2\n")
        (proj / "README.md").write_text("my own project readme\n")
        with self.assertRaises(LR.RecipeError) as cm:
            LR.make_recipe([pack], out_dir=proj, model="qwen4", base_hf="someone/Qwen4-35B-A3B", store=self.store)
        self.assertIn("isn't a LoRA recipe folder", str(cm.exception))
        self.assertEqual((proj / "data" / "irreplaceable.csv").read_text(), "a,b\n1,2\n")
        self.assertEqual((proj / "README.md").read_text(), "my own project readme\n")
        self.assertEqual(sorted(str(q.relative_to(proj)) for q in proj.rglob("*")),
                         ["README.md", "data", "data/irreplaceable.csv"])
        # a recipe.json that isn't Periscope's
        (proj / "recipe.json").write_text(json.dumps({"format": "something-else"}))
        with self.assertRaises(LR.RecipeError):
            LR.make_recipe([pack], out_dir=proj, model="qwen4", store=self.store)
        # inside a pack's folder: that pack's export would carry the data
        with self.assertRaises(LR.RecipeError) as cm:
            LR.make_recipe([pack], out_dir=pack.path / "recipe", model="qwen4", store=self.store)
        self.assertIn("inside the knowledge pack folder", str(cm.exception))
        self.assertFalse((pack.path / "recipe").exists())
        # an empty folder is fine
        empty = self.tmp / "empty"
        empty.mkdir()
        r = LR.make_recipe([pack], out_dir=empty, model="qwen4", store=self.store)
        self.assertTrue((Path(r["path"]) / "recipe.json").is_file())

    def test_remake_clears_only_the_exports_own_data(self):
        pack, r = self.make(model="qwen4", base_hf="someone/Qwen4-35B-A3B")
        d = Path(r["path"])
        (d / "data" / "my-replay.jsonl").write_text('{"messages": []}\n')
        (d / "data" / "train.jsonl").write_text("stale\n")
        rep = {}
        r2 = LR.make_recipe([pack], model="qwen4", base_hf="someone/Qwen4-35B-A3B", store=self.store, report=rep)
        self.assertEqual((d / "data" / "my-replay.jsonl").read_text(), '{"messages": []}\n')
        self.assertNotEqual((d / "data" / "train.jsonl").read_text(), "stale\n")
        self.assertEqual(r2["data"]["kept_files"], ["my-replay.jsonl"])
        self.assertNotIn("my-replay.jsonl", r2["data"]["files"])
        self.assertTrue(any("my-replay.jsonl" in n for n in rep["notes"]))

    def test_a_pack_called_lora_never_holds_recipes(self):
        """A pack whose slug is 'lora' must not end up holding other packs' recipes (and so their data, personal
        copies included) in its folder, where its .kpack export would carry them."""
        lp = self.store.create("LoRA")
        lp.add_behaviours([{"turns": [["user", "What is LoRA?"]], "accepted": "Low-rank adaptation."}], by="vision")
        self.assertEqual(lp.path.name, "lora")
        book = pineapple_pack(self.store, "Book notes", personal=True)
        r = LR.make_recipe([book], model="qwen4", base_hf="someone/Qwen4-35B-A3B", store=self.store)
        self.assertFalse(Path(r["path"]).resolve().is_relative_to(lp.path.resolve()))
        self.assertEqual(Path(r["path"]).parent.name, "_lora")
        import zipfile
        kp = self.store.export("lora", self.tmp / "out")
        with zipfile.ZipFile(kp) as z:
            self.assertFalse([n for n in z.namelist() if "book-notes" in n or n.endswith("recipe.json")])
        self.assertEqual([x["slug"] for x in LR.list_recipes(self.store)], [r["slug"]])
        # no pack can take the recipes' folder: slugify never starts a slug with "_"
        self.assertEqual(self.store.create("_lora").path.name, "lora-2")

    def test_recipes_from_the_earlier_lora_folder(self):
        pack, r = self.make(model="qwen4", base_hf="someone/Qwen4-35B-A3B")
        legacy = self.store.home / "lora" / r["slug"]
        legacy.parent.mkdir()
        shutil.move(r["path"], legacy)
        self.assertEqual([Path(x["path"]) for x in LR.list_recipes(self.store)], [legacy])
        r2 = LR.make_recipe([pack], model="qwen4", base_hf="someone/Qwen4-35B-A3B", store=self.store)
        self.assertEqual(Path(r2["path"]), legacy, "a remake stays where the recipe is")
        self.assertEqual(len(r2["history"]), 2)
        # once lora/ is a pack, its folders aren't read as recipes
        (self.store.home / "lora" / "pack.json").write_text(json.dumps({"format": "x", "id": "p", "name": "LoRA"}))
        self.assertEqual(LR.list_recipes(self.store), [])

    def test_list_and_get(self):
        pack, r1 = self.make(base_gguf=self.qwen, base_hf=str(self.hf))
        r2 = LR.make_recipe([pack], base_gguf=self.qwen, base_hf=str(self.hf), store=self.store,
                            out_dir=self.tmp / "elsewhere")
        self.assertEqual(r2["slug"], "qwen4-secret-fruit-2", "a second folder gets its own slug")
        listed = LR.list_recipes(self.store)
        self.assertEqual(sorted(x["slug"] for x in listed), ["qwen4-secret-fruit", "qwen4-secret-fruit-2"])
        one = next(x for x in listed if x["slug"] == "qwen4-secret-fruit")
        self.assertEqual((one["model"], one["route"], one["packs"], one["adapter"]), ("qwen4", "gguf", [pack.slug], None))
        got = LR.get_recipe(self.store, "qwen4-secret-fruit-2")
        self.assertEqual(Path(got["path"]).resolve(), (self.tmp / "elsewhere").resolve())
        self.assertIn("README.md", got["present"])
        with self.assertRaises(KeyError):
            LR.get_recipe(self.store, "no-such-recipe")

    def test_errors_and_notes(self):
        pack = pineapple_pack(self.store)
        with self.assertRaises(LR.RecipeError):          # nothing to tell the model from
            LR.make_recipe([pack], store=self.store)
        with self.assertRaises(LR.RecipeError):          # gguf route without the GGUF
            LR.make_recipe([pack], model="qwen4", route="gguf", store=self.store)
        with self.assertRaises(LR.RecipeError):          # the header says Qwen4
            LR.make_recipe([pack], model="glm", base_gguf=self.qwen, store=self.store)
        rep = {}
        r = LR.make_recipe([pack], model="qwen4", base_gguf=self.tmp / "on-the-spark.gguf", store=self.store, report=rep)
        # the GGUF lives on the Spark (no header to read here): still the route that trains on the Spark
        self.assertEqual((r["route"], r["fallback_route"]), ("gguf", "lora16"))
        self.assertFalse(r["base"]["gguf_found"])
        self.assertTrue(any("isn't on this machine" in n for n in rep["notes"]))
        with mock.patch.dict(sys.modules, {"periscope.packs.train_export": None}):
            with self.assertRaises(LR.RecipeError) as cm:
                LR.make_recipe([pack], model="qwen4", store=self.store)
        self.assertIn("train_export", str(cm.exception))

    def test_model_given_for_a_gguf_of_another_architecture(self):
        """E2E bug: model='qwen4' with a GGUF whose architecture is llama made a recipe with no warning, and a
        base_hf mismatch was worded 'the qwen4 GGUF (llama)'."""
        pack = pineapple_pack(self.store)
        llama = write_gguf(self.tmp / "llama.gguf", "llama", ["blk.0.attn_q.weight"])
        rep = {}
        r = LR.make_recipe([pack], model="qwen4", base_gguf=llama, store=self.store, report=rep)
        want = "model='qwen4', but the GGUF's architecture is 'llama', not qwen4exp"
        self.assertTrue(any(w.startswith(want) for w in rep["warnings"]), rep["warnings"])
        self.assertTrue(any(w.startswith(want) for w in r["warnings"]))
        rep = {}
        LR.make_recipe([pack], model="qwen4", base_gguf=self.qwen, store=self.store, report=rep)
        self.assertFalse(any("architecture is" in w for w in rep["warnings"]), "a qwen4exp GGUF warns nothing")
        # base_hf only, of another model type: a warning too
        llama_hf = self.tmp / "llama-hf"
        llama_hf.mkdir()
        (llama_hf / "config.json").write_text(json.dumps({"model_type": "llama"}))
        rep = {}
        LR.make_recipe([pack], model="qwen4", base_hf=str(llama_hf), store=self.store, report=rep)
        self.assertTrue(any(w.startswith("model='qwen4', but base_hf's config.json says model_type 'llama'")
                            for w in rep["warnings"]), rep["warnings"])
        # a GGUF and a base_hf that disagree: refused, naming the GGUF's architecture
        with self.assertRaises(LR.RecipeError) as cm:
            LR.make_recipe([pack], model="qwen4", base_gguf=self.qwen, base_hf=str(llama_hf), store=self.store)
        self.assertIn("model_type 'llama', which doesn't match the GGUF's architecture 'qwen4exp'", str(cm.exception))
        self.assertNotIn("the qwen4 GGUF", str(cm.exception))
        with self.assertRaises(LR.RecipeError) as cm:
            LR.make_recipe([pack], model="qwen4", base_gguf=llama, base_hf=str(llama_hf), store=self.store)
        self.assertIn("model_type 'llama' and the GGUF's architecture is 'llama': neither is qwen4", str(cm.exception))
        self.assertNotIn("the qwen4 GGUF", str(cm.exception))

    def test_fuse_note_says_whether_a_gguf_was_given(self):
        """E2E bug: with no base_gguf at all the README said 'your GGUF wasn't readable here'."""
        pack = pineapple_pack(self.store)
        r = LR.make_recipe([pack], model="qwen4", base_hf=str(self.hf), store=self.store)
        text = (Path(r["path"]) / "README.md").read_text()
        self.assertIn("per llama.cpp's gguf-py constants; no GGUF was given", text)
        self.assertNotIn("wasn't readable here", text)
        r = LR.make_recipe([pack], model="qwen4", base_gguf=self.tmp / "on-the-spark.gguf", store=self.store)
        text = (Path(r["path"]) / "README.md").read_text()
        self.assertIn("per llama.cpp's gguf-py constants; your GGUF wasn't readable here", text)
        r = LR.make_recipe([pack], base_gguf=self.qwen, store=self.store)
        self.assertIn("your GGUF's header has them: checked here", (Path(r["path"]) / "README.md").read_text())

    def test_relative_paths_become_absolute(self):
        """E2E bug: make_recipe(base_hf='base-hf') from the folder holding it wrote BASE_HF_DIR=base-hf and
        'train_lora.py --base base-hf', but the scripts run from the recipe folder: the convert step found no such
        folder and train_lora.py would have looked 'base-hf' up on the Hugging Face Hub."""
        pack = pineapple_pack(self.store)
        old = os.getcwd()
        os.chdir(self.tmp)
        self.addCleanup(os.chdir, old)
        rep = {}
        r = LR.make_recipe([pack], base_gguf=self.qwen.name, base_hf=self.hf.name, store=self.store, report=rep,
                           route="lora16")
        d = Path(r["path"])
        env = (d / "recipe.env").read_text()
        self.assertIn(f"BASE_HF_DIR={self.hf}\n", env)
        self.assertIn(f"SERVED_GGUF={self.qwen}\n", env)
        self.assertIn(f"--base {self.hf} ", r["commands"]["train"])
        self.assertIn(f"--base {self.hf} --list-modules", r["commands"]["list_modules"])
        self.assertNotIn(f"--base {self.hf.name} ", r["commands"]["train"])
        self.assertEqual((r["base"]["gguf"], r["base"]["hf"]), (str(self.qwen), str(self.hf)))
        self.assertTrue(r["base"]["gguf_found"])
        self.assertFalse(any("relative path" in w for w in rep["warnings"]))
        self.assertIn(f"--base {self.hf} --engine peft", (d / "README.md").read_text())
        self.assertIn(f"--gguf {self.qwen} --engine unsloth", r["commands"]["train_fallback"])
        # "~/..." stays portable, a Hugging Face id stays an id, and a relative path that isn't here is kept with a
        # warning
        rep = {}
        r = LR.make_recipe([pack], model="qwen4", base_gguf="~/models/qwen4.gguf", base_hf="unsloth/Qwen4-35B-A3B",
                           store=self.store, report=rep)
        env = (Path(r["path"]) / "recipe.env").read_text()
        self.assertIn('SERVED_GGUF="$HOME/models/qwen4.gguf"', env)
        self.assertEqual(r["base"]["hf"], "unsloth/Qwen4-35B-A3B")
        self.assertFalse(any("relative path" in w for w in rep["warnings"]))
        rep = {}
        r = LR.make_recipe([pack], model="qwen4", base_gguf="models/qwen4.gguf", base_hf="./not-here",
                           store=self.store, report=rep)
        self.assertTrue(any(w.startswith("base_gguf 'models/qwen4.gguf' is a relative path that isn't on this "
                                         "machine") for w in rep["warnings"]), rep["warnings"])
        self.assertTrue(any(w.startswith("base_hf './not-here' is a relative path") for w in rep["warnings"]))
        self.assertEqual(r["base"]["gguf"], "models/qwen4.gguf")

    def test_render(self):
        tpl = "a {{x}}\n<!--if:f-->\nF\n<!--if:!g-->\nnot g\n<!--end:!g-->\n<!--end:f-->\nz\n"
        self.assertEqual(LR.render(tpl, {"x": 1}, {"f": True}), "a 1\nF\nnot g\nz\n")
        self.assertEqual(LR.render(tpl, {"x": 1}, {"f": True, "g": True}), "a 1\nF\nz\n")
        self.assertEqual(LR.render(tpl, {"x": 1}, {}), "a 1\nz\n")
        with self.assertRaises(LR.RecipeError):
            LR.render(tpl, {}, {})
        with self.assertRaises(LR.RecipeError):
            LR.render("<!--if:f-->\nx\n", {}, {})


# ====================================================================================== convert_and_serve.sh


@unittest.skipUnless(shutil.which("bash"), "needs bash")
class ConvertScriptTest(_Recipes):
    def run_script(self, d: Path, *args, **env):
        e = {**os.environ, "DRY_RUN": "1", **env}
        for k in ("SERVED_GGUF", "BASE_HF_DIR", "FUSE", "SERVER_ARGS", "ADAPTER_DIR", "LORA_SCALE", "EXL3_HQ",
                  "EXL3_EXTRA", "MERGED_DIR", "LLAMA_CPP_DIR", "PERISCOPE", "LLAMA_SERVER"):
            if k not in env:
                e.pop(k, None)
        return subprocess.run(["bash", str(d / "convert_and_serve.sh"), *args], capture_output=True, text=True,
                              env=e, cwd=str(d), timeout=60)

    def test_syntax(self):
        p = subprocess.run(["bash", "-n", str(TEMPLATES / "convert_and_serve.sh")], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)

    def test_qwen4_dry_run(self):
        pack = pineapple_pack(self.store)
        r = LR.make_recipe([pack], base_gguf=self.qwen, base_hf=str(self.hf), store=self.store)
        d = Path(r["path"])
        env = (d / "recipe.env").read_text()
        self.assertIn(f"SERVED_GGUF={self.qwen}", env)
        self.assertIn("FUSE=1", env)                       # read from the GGUF's header here
        p = self.run_script(d, "qwen4")
        self.assertEqual(p.returncode, 0, p.stderr)
        out = p.stdout
        self.assertIn(f"convert_lora_to_gguf.py --base {self.hf} --outtype f16 --outfile {d}/adapter.gguf {d}/adapter", out)
        self.assertIn(f"-m periscope.packs lora fuse {d}/adapter.gguf --base {self.qwen} --out {d}/adapter-fused.gguf", out)
        self.assertIn(f"+ llama-server -m {self.qwen} --lora {d}/adapter-fused.gguf", out)
        p = self.run_script(d, "qwen4", "serve", SERVER_ARGS="--ctx-size 262144 --jinja", LORA_SCALE="0.5")
        self.assertIn(f"--lora-scaled {d}/adapter-fused.gguf:0.5 --ctx-size 262144 --jinja", p.stdout)
        p = self.run_script(d, "qwen4-merge")
        self.assertEqual(p.returncode, 0, p.stderr)
        for want in ("lora merge --base-hf", "convert_hf_to_gguf.py", "llama-quantize", "merged-Q4_K_M.gguf"):
            self.assertIn(want, p.stdout)
        self.assertFalse(any((d / n).exists() for n in ("adapter.gguf", "adapter-fused.gguf", "merged")),
                         "a dry run writes nothing")

    def test_unfused_gguf_still_runs_the_fuse(self):
        # FUSE=auto runs `lora fuse` whatever the header shows: it copies the adapter as it is when nothing is fused.
        # Only FUSE=0, set by you, skips it.
        plain = write_gguf(self.tmp / "plain-qwen4.gguf", "qwen4exp", ["blk.0.attn_qkv.weight", "blk.0.attn_gate.weight"])
        r = LR.make_recipe([pineapple_pack(self.store)], base_gguf=plain, base_hf=str(self.hf), store=self.store)
        self.assertIn("FUSE=auto", (Path(r["path"]) / "recipe.env").read_text())
        self.assertEqual(r["base"]["fused_kinds"], [])
        self.assertIn("your GGUF's header has no fused tensors, so `lora fuse` will copy the adapter as it is",
                      (Path(r["path"]) / "README.md").read_text())
        p = self.run_script(Path(r["path"]), "qwen4", "fuse")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("lora fuse", p.stdout)
        p = self.run_script(Path(r["path"]), "qwen4", "fuse", FUSE="0")
        self.assertIn("# FUSE=0: using", p.stdout)
        self.assertNotIn("lora fuse", p.stdout)
        p = self.run_script(Path(r["path"]), "qwen4", "fuse", FUSE="yes")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("FUSE must be auto, 1 or 0", p.stderr)
        # a Periscope that can't run says how to point the script at it
        p = self.run_script(Path(r["path"]), "qwen4", "fuse", DRY_RUN="0", PERISCOPE="false")
        self.assertEqual(p.returncode, 1, (p.stdout, p.stderr))
        self.assertIn("lora fuse stopped (exit 1", p.stderr)
        self.assertIn("set PERISCOPE to how you run it", p.stderr)
        self.assertFalse((Path(r["path"]) / "adapter-fused.gguf").exists())

    def test_fuse_step_fuses_any_kind_lora_fuse_handles(self):
        """E2E bug: FUSE=auto only looked for attn_qkv_gate, so a base converted with --fuse-qkv (one attn_qkv tensor)
        got FUSE=0 and an unfused adapter llama-server refuses. Run for real, through lora_fuse's own command line."""
        shim = self.tmp / "periscope-shim.sh"
        shim.write_text(f'#!/usr/bin/env bash\n[[ "$1 $2" == "lora fuse" ]] || exit 9\nshift 2\n'
                        f'PYTHONPATH={HERE.parent} exec {sys.executable} -m periscope.packs.lora_fuse "$@" >/dev/null\n')
        shim.chmod(0o755)
        D = 8
        fused_base = write_shaped_gguf(self.tmp / "base-fusedqkv.gguf", "llama",
                                       {"blk.0.attn_qkv.weight": (24, D), "blk.0.attn_output.weight": (D, D)})
        plain_base = write_shaped_gguf(self.tmp / "base-plain.gguf", "llama",
                                       {"blk.0.attn_q.weight": (8, D), "blk.0.attn_k.weight": (8, D),
                                        "blk.0.attn_v.weight": (8, D), "blk.0.attn_output.weight": (D, D)})
        pairs = {}
        for part in ("attn_q", "attn_k", "attn_v"):
            pairs[f"blk.0.{part}.weight.lora_a"] = (2, D)
            pairs[f"blk.0.{part}.weight.lora_b"] = (8, 2)
        pack = pineapple_pack(self.store)
        rep = {}
        r = LR.make_recipe([pack], model="qwen4", base_gguf=fused_base, store=self.store, report=rep)
        d = Path(r["path"])
        self.assertEqual(r["base"]["fused_kinds"], ["attn_qkv"])
        self.assertFalse(r["base"]["fused_qkv_gate"])
        self.assertIn("FUSE=1", (d / "recipe.env").read_text())
        self.assertIn("it stores other fused tensors (attn_qkv), which `lora fuse` handles the same way",
                      (d / "README.md").read_text())
        write_shaped_gguf(d / "adapter.gguf", "llama", pairs, adapter_alpha=4.0)
        for fuse in ("auto", "1"):
            (d / "adapter-fused.gguf").unlink(missing_ok=True)
            p = self.run_script(d, "qwen4", "fuse", DRY_RUN="0", FUSE=fuse, PERISCOPE=str(shim))
            self.assertEqual(p.returncode, 0, (fuse, p.stdout, p.stderr))
            self.assertNotIn("FUSE=0", p.stdout)
            names = {t.name for t in vgguf.GGUFReader(str(d / "adapter-fused.gguf")).tensors}
            self.assertEqual(names, {"blk.0.attn_qkv.weight.lora_a", "blk.0.attn_qkv.weight.lora_b"}, fuse)
        # nothing to fuse: the same step copies the adapter byte for byte
        (d / "recipe.env").write_text((d / "recipe.env").read_text().replace(str(fused_base), str(plain_base)))
        (d / "adapter-fused.gguf").unlink()
        p = self.run_script(d, "qwen4", "fuse", DRY_RUN="0", FUSE="auto", PERISCOPE=str(shim))
        self.assertEqual(p.returncode, 0, (p.stdout, p.stderr))
        self.assertEqual((d / "adapter-fused.gguf").read_bytes(), (d / "adapter.gguf").read_bytes())

    def test_glm_dry_run(self):
        repo = self.tmp / "glm-repo"
        repo.mkdir()
        (repo / "start.sh").write_text('#!/usr/bin/env bash\necho "start.sh DRY_RUN=$DRY_RUN MODEL_SOURCE=$MODEL_SOURCE '
                                       'MODEL_DIR=$MODEL_DIR"\n')
        (repo / "start.sh").chmod(0o755)
        glm = write_gguf(self.tmp / "glm.gguf", "glm5-next", ["blk.0.attn_q_a.weight"])
        r = LR.make_recipe([pineapple_pack(self.store)], base_gguf=glm, store=self.store,
                           cfg={"glm_repo": str(repo)})
        d = Path(r["path"])
        p = self.run_script(d, "glm", BASE_HF_DIR=str(self.hf))
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn(f"lora merge --base-hf {self.hf} --adapter {d}/adapter --out {d}/merged --dtype bf16", p.stdout)
        self.assertIn(f"convert.py -i {d}/merged -o {d}/exl3 -w {d}/exl3-work -b 2.5 -hb 6 -cb mul1 -hq\n", p.stdout)
        self.assertIn(f"start.sh DRY_RUN=1 MODEL_SOURCE=local MODEL_DIR={d}/exl3", p.stdout)
        # "the same command" really is: lora_merge's exl3-command defaults to --hq 0, so the line passes --hq 1
        self.assertIn(f"lora exl3-command --merged {d}/merged --out {d}/exl3 --work {d}/exl3-work --bits 2.5 "
                      f"--head-bits 6 --codebook mul1 --hq 1", p.stdout)

    def test_glm_hq_switch(self):
        glm = write_gguf(self.tmp / "glm.gguf", "glm5-next", ["blk.0.attn_q_a.weight"])
        d = Path(LR.make_recipe([pineapple_pack(self.store)], base_gguf=glm, store=self.store)["path"])
        merged = self.tmp / "merged"
        merged.mkdir()
        p = self.run_script(d, "glm", "exl3", MERGED_DIR=str(merged), EXL3_HQ="0")
        self.assertEqual(p.returncode, 0, p.stderr)
        run_line = next(line for line in p.stdout.splitlines() if line.startswith("+ ") and "convert.py" in line)
        self.assertTrue(run_line.endswith("-cb mul1"), run_line)
        self.assertNotIn("-hq", run_line)
        self.assertIn("--hq 0", p.stdout)
        p = self.run_script(d, "glm", "exl3", MERGED_DIR=str(merged), EXL3_EXTRA="-d 0,1")
        self.assertIn("-cb mul1 -hq -d 0\\,1\n", p.stdout)     # printf %q writes the comma as \,
        # an empty EXL3_EXTRA (exported, or in recipe.env) adds nothing and neither brings -hq back nor takes it away
        p = self.run_script(d, "glm", "exl3", MERGED_DIR=str(merged), EXL3_EXTRA="")
        self.assertIn("-cb mul1 -hq\n", p.stdout)
        with open(d / "recipe.env", "a") as f:
            f.write('EXL3_EXTRA=""\n')
        p = self.run_script(d, "glm", "exl3", MERGED_DIR=str(merged))
        self.assertIn("-cb mul1 -hq\n", p.stdout)
        p = self.run_script(d, "glm", "exl3", MERGED_DIR=str(merged), EXL3_HQ="yes")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("EXL3_HQ must be 0 or 1", p.stderr)

    def test_dry_run_must_be_0_or_1(self):
        """DRY_RUN=true (or yes) used to run everything for real; now anything but 0 or 1 stops before running."""
        fake = self.tmp / "fakellama"
        fake.mkdir()
        marker = self.tmp / "RAN_FOR_REAL"
        (fake / "convert_lora_to_gguf.py").write_text(f"open({str(marker)!r}, 'w').write('ran')\n")
        r = LR.make_recipe([pineapple_pack(self.store)], base_gguf=self.qwen, base_hf=str(self.hf), store=self.store)
        d = Path(r["path"])
        (d / "adapter").mkdir()
        for bad in ("true", "yes", "2", " 1"):
            p = self.run_script(d, "qwen4", "convert", DRY_RUN=bad, LLAMA_CPP_DIR=str(fake))
            self.assertEqual(p.returncode, 2, (bad, p.stdout, p.stderr))
            self.assertIn("DRY_RUN must be 0 or 1", p.stderr)
            self.assertNotIn("convert_lora_to_gguf.py", p.stdout)
            self.assertFalse(marker.exists(), bad)
        p = self.run_script(d, "qwen4", "convert", DRY_RUN="1", LLAMA_CPP_DIR=str(fake))
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertFalse(marker.exists())
        p = self.run_script(d, "qwen4", "convert", DRY_RUN="0", LLAMA_CPP_DIR=str(fake))
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertTrue(marker.exists(), "DRY_RUN=0 runs the command")

    def test_server_args_keep_quoted_words(self):
        r = LR.make_recipe([pineapple_pack(self.store)], base_gguf=self.qwen, base_hf=str(self.hf), store=self.store)
        d = Path(r["path"])
        kwargs = '{"enable_thinking": false}'
        args = f'--chat-template-kwargs \'{kwargs}\' --alias "qwen4 tuned" --ctx-size 262144'
        p = self.run_script(d, "qwen4", "serve", SERVER_ARGS=args)
        self.assertEqual(p.returncode, 0, p.stderr)
        q = lambda w: subprocess.run(["bash", "-c", 'printf %q "$1"', "_", w], capture_output=True, text=True).stdout
        self.assertIn(f"--chat-template-kwargs {q(kwargs)} --alias {q('qwen4 tuned')} --ctx-size 262144\n", p.stdout)
        # globbing stays off: a * in SERVER_ARGS is passed as is
        p = self.run_script(d, "qwen4", "serve", SERVER_ARGS="--alias *")
        self.assertIn("--alias \\*\n", p.stdout)
        p = self.run_script(d, "qwen4", "serve", SERVER_ARGS='--alias "unclosed')
        self.assertNotEqual(p.returncode, 0)

    def test_usage_and_unknown_route(self):
        r = LR.make_recipe([pineapple_pack(self.store)], base_gguf=self.qwen, store=self.store)
        p = self.run_script(Path(r["path"]), "bogus")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("unknown route", p.stderr)
        p = self.run_script(Path(r["path"]), "show")
        self.assertIn("SERVED_GGUF", p.stdout)


# ====================================================================================== train_lora.py without the heavy packages


class TrainScriptTest(unittest.TestCase):
    """train_lora.py's own logic: data checks and layer selection (torch only; no transformers needed)."""

    @classmethod
    def setUpClass(cls):
        cls.T = load_train_lora()
        cls.tmp = Path(tempfile.mkdtemp(prefix="periscope-train-lora-"))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def toy_moe(self):
        import torch.nn as nn

        def L(i=8, o=8):
            return nn.Linear(i, o, bias=False)

        def mod(**kids):
            m = nn.Module()
            for k, v in kids.items():
                m.add_module(k, v)
            return m
        experts = nn.ModuleList([mod(gate_proj=L(), up_proj=L(), down_proj=L()) for _ in range(2)])
        layer = mod(self_attn=mod(q_proj=L(), k_proj=L(), v_proj=L(), o_proj=L(), indexer=mod(q_proj=L())),
                    linear_attn=mod(in_proj_qkv=L(), in_proj_z=L(), in_proj_a=L(), out_proj=L()),
                    mlp=mod(gate=L(), experts=experts, shared_expert=mod(gate_proj=L(), up_proj=L(), down_proj=L()),
                            shared_expert_gate=L(8, 1)),
                    ple=mod(key_proj=L()), attn_hyper_connection=mod(input_mix_weight_down=L()))
        mla = mod(self_attn=mod(q_a_proj=L(), q_b_proj=L(), kv_a_proj_with_mqa=L(), kv_b_proj=L(), o_proj=L()))
        model = mod(model=mod(layers=nn.ModuleList([layer, mla]), embed_tokens=nn.Embedding(10, 8),
                              visual=mod(blocks=nn.ModuleList([mod(attn=mod(q_proj=L(), qkv=L()))]))),
                    mtp=mod(layers=nn.ModuleList([mod(self_attn=mod(q_proj=L()))])), lm_head=L())
        return model

    def test_attention_targets(self):
        rep = self.T.select_targets(self.toy_moe(), "attention", n_layers=2)
        self.assertEqual(sorted(rep["selected"]), sorted([
            "model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.k_proj", "model.layers.0.self_attn.v_proj",
            "model.layers.0.self_attn.o_proj", "model.layers.0.linear_attn.in_proj_qkv",
            "model.layers.0.linear_attn.in_proj_z", "model.layers.0.linear_attn.out_proj",
            "model.layers.1.self_attn.q_a_proj", "model.layers.1.self_attn.q_b_proj",
            "model.layers.1.self_attn.kv_a_proj_with_mqa", "model.layers.1.self_attn.kv_b_proj",
            "model.layers.1.self_attn.o_proj"]))
        self.assertFalse(any("experts" in n for n in rep["selected"]))
        self.assertEqual(rep["excluded_patterns"]["model.layers.*.self_attn.indexer.q_proj"], "sparse-attention indexer")
        self.assertEqual(rep["excluded_patterns"]["model.visual.blocks.*.attn.q_proj"], "vision / audio tower")
        self.assertEqual(rep["excluded_patterns"]["mtp.layers.*.self_attn.q_proj"], "MTP head")
        self.assertEqual(rep["excluded_patterns"]["lm_head"], "output head")
        self.assertEqual(rep["excluded_patterns"]["model.layers.*.mlp.experts.*.down_proj"], "routed experts")
        self.assertEqual(rep["excluded_patterns"]["model.layers.*.mlp.gate"], "router / gate")
        self.assertEqual(rep["excluded_patterns"]["model.layers.*.ple.key_proj"], "embeddings / engram table")
        self.assertIn("model.layers.*.linear_attn.in_proj_a", rep["not_targeted"])

    def test_attention_plus_shared(self):
        rep = self.T.select_targets(self.toy_moe(), "attention+shared")
        shared = [n for n in rep["selected"] if "shared_expert" in n]
        self.assertEqual(sorted(shared), ["model.layers.0.mlp.shared_expert.down_proj",
                                          "model.layers.0.mlp.shared_expert.gate_proj",
                                          "model.layers.0.mlp.shared_expert.up_proj"])
        self.assertFalse(any(".experts." in n for n in rep["selected"]))

    def test_experts_are_refused_unless_allowed(self):
        with self.assertRaises(self.T.TargetError) as cm:
            self.T.select_targets(self.toy_moe(), "regex:down_proj$")
        self.assertIn("#34019", str(cm.exception))
        rep = self.T.select_targets(self.toy_moe(), "regex:down_proj$", allow_experts=True)
        self.assertEqual(sum(".experts." in n for n in rep["selected"]), 2)
        self.assertTrue(rep["experts_allowed"])
        rep = self.T.select_targets(self.toy_moe(), "regex:down_proj$", strict=False)
        self.assertEqual(rep["excluded"]["routed experts"], 6)     # every expert layer, matched or not
        with self.assertRaises(self.T.TargetError):
            self.T.select_targets(self.toy_moe(), "regex:nothing_matches_this")
        with self.assertRaises(self.T.TargetError):
            self.T.select_targets(self.toy_moe(), "everything")

    def test_chat_examples_record_what_they_drop(self):
        f = self.tmp / "train.jsonl"
        rows = [{"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "q1"},
                              {"role": "assistant", "content": "a1"}, {"role": "user", "content": "q2"},
                              {"role": "assistant", "content": "a2"}]},
                {"prompt": "p", "completion": "c"},
                {"text": "plain"},
                {"messages": [{"role": "user", "content": "no answer"}]},
                {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "  "}]},
                {"messages": [{"role": "robot", "content": "x"}]},
                {"something": 1}]
        f.write_text("".join(json.dumps(r) + "\n" for r in rows) + "not json\n")
        ex, dropped, counts = self.T.chat_examples(f)
        self.assertEqual(len(ex), 2)
        self.assertEqual(ex[0]["completion"], [{"role": "assistant", "content": "a2"}])
        self.assertEqual(len(ex[0]["prompt"]), 4)
        self.assertEqual(sorted(d["kind"] for d in dropped), sorted(["plain_text", "no_answer", "empty_answer",
                                                                     "bad_messages", "no_messages", "not_json"]))
        self.assertTrue(all(d["line"] and d["reason"] for d in dropped))
        ex_all, _, _ = self.T.chat_examples(f, train_on="all")
        self.assertEqual(len(ex_all), 3)

    def test_prefs_and_split(self):
        f = self.tmp / "prefs.jsonl"
        f.write_text("\n".join(json.dumps(r) for r in [
            {"prompt": "q", "chosen": "yes", "rejected": "no"},
            {"messages": [{"role": "user", "content": "q"}], "chosen": {"role": "assistant", "content": "a"},
             "rejected": [{"role": "assistant", "content": "b"}]},
            {"prompt": "q", "chosen": "same", "rejected": "same"},
            {"prompt": "q", "chosen": "x"}]) + "\n")
        pairs, dropped, _ = self.T.pref_examples(f)
        self.assertEqual(len(pairs), 2)
        self.assertEqual(pairs[0], {"prompt": [{"role": "user", "content": "q"}],
                                    "chosen": [{"role": "assistant", "content": "yes"}],
                                    "rejected": [{"role": "assistant", "content": "no"}], "line": 1})
        self.assertEqual(sorted(d["kind"] for d in dropped), ["bad_pair", "same_answers"])
        ex = [{"line": i, "prompt": [], "completion": []} for i in range(40)]
        a = self.T.split_train_val(ex, 0.1, seed=3)
        b = self.T.split_train_val(ex, 0.1, seed=3)
        self.assertEqual([e["line"] for e in a[1]], [e["line"] for e in b[1]])
        self.assertEqual((len(a[0]), len(a[1])), (36, 4))
        self.assertEqual(len(self.T.split_train_val(ex[:10], 0.1, seed=3)[1]), 0)

    def test_split_keeps_copies_of_a_conversation_together(self):
        """Periscope's export repeats a weighted behaviour as identical rows; a copy must never be in validation
        while another trains (the validation loss would only measure memorisation)."""
        f = self.tmp / "copies.jsonl"
        rows = []
        for i in range(30):
            conv = {"messages": [{"role": "user", "content": f"Question {i} about the gate code?"},
                                 {"role": "assistant", "content": f"The code for gate {i} is {1000 + i}."}]}
            rows += [conv] * 3
        multi = {"messages": [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"},
                              {"role": "user", "content": "q2"}, {"role": "assistant", "content": "a2"}]}
        f.write_text("".join(json.dumps(r) + "\n" for r in rows + [multi]))
        key = lambda e: json.dumps(e["prompt"] + e["completion"])
        for seed in range(6):
            for train_on in ("last", "all"):
                ex, _, _ = self.T.chat_examples(f, train_on)
                train, val, why = self.T.split_train_val(ex, 0.1, seed)
                self.assertTrue(val, why)
                self.assertEqual(len(train) + len(val), len(ex))
                self.assertFalse({key(e) for e in val} & {key(e) for e in train}, (seed, train_on, why))
                self.assertEqual(self.T.val_overlap(train, val), 0)
                held = {e["conv"] for e in val}
                self.assertTrue(all(sum(e["conv"] == c for e in val) in (1, 2, 3) for c in held))
                self.assertIn("held out for validation", why)
                self.assertIn("31 distinct conversations", why)
        ex, _, _ = self.T.chat_examples(f)
        self.assertEqual(self.T.split_train_val(ex, 0.1, 4)[1], self.T.split_train_val(ex, 0.1, 4)[1])
        self.assertEqual(self.T.val_overlap(ex[:3], ex[:1]), 1)          # a --val file that repeats --data
        few = self.tmp / "few.jsonl"
        few.write_text("".join(json.dumps(r) + "\n" for r in rows[:57]))   # 19 distinct conversations
        _, val, why = self.T.split_train_val(self.T.chat_examples(few)[0], 0.1, 0)
        self.assertEqual(val, [])
        self.assertIn("fewer than 20 distinct conversations (19)", why)

    def test_unsloth_calls(self):
        """The calls train_lora makes to Unsloth, as Unsloth 2026.12's source documents them: a GGUF as its folder +
        gguf_file, and an explicit list of full names with every finetune_* switch on (with one off, Unsloth sends the
        list through get_peft_regex, which rejects full names)."""
        g = self.tmp / "models" / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
        g.parent.mkdir(exist_ok=True)
        g.write_bytes(b"GGUF")
        a = self.T.parse_args(["--gguf", str(g), "--engine", "unsloth", "--tokenizer", "tok", "--data", "d", "--out", "o",
                               "--unsloth-kwargs", '{"gguf_packed": true}', "--max-seq", "512"])
        kw = self.T.unsloth_load_kwargs(a, a.unsloth_extra)
        self.assertEqual((kw["model_name"], kw["gguf_file"]), (str(g.parent.resolve()), g.name))
        self.assertEqual((kw["max_seq_length"], kw["load_in_4bit"], kw["full_finetuning"], kw["gguf_packed"]),
                         (512, False, False, True))
        b = self.T.parse_args(["--base", "some/base", "--engine", "unsloth", "--data", "d", "--out", "o"])
        kb = self.T.unsloth_load_kwargs(b, b.unsloth_extra)
        self.assertEqual(kb["model_name"], "some/base")
        self.assertNotIn("gguf_file", kb)
        sel = ["model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.k_proj"]
        pk = self.T.unsloth_peft_kwargs(object(), sel)
        self.assertEqual(pk["target_modules"], sel)
        self.assertTrue(all(pk[k] for k in ("finetune_vision_layers", "finetune_language_layers",
                                            "finetune_attention_modules", "finetune_mlp_modules")))
        self.assertEqual(self.T.unsloth_peft_kwargs(None, sel), {"target_modules": sel})   # FastLanguageModel only
        # the gguf package Unsloth reads GGUFs with
        real = self.T.gguf_package_version
        try:
            for v, ok in ((None, False), ("0.9.1", False), ("0.10.0", True), ("0.19.0", True)):
                self.T.gguf_package_version = lambda v=v: v
                if ok:
                    self.assertEqual(self.T.require_gguf_package(), v)
                else:
                    with self.assertRaises(SystemExit) as cm:
                        self.T.require_gguf_package()
                    self.assertIn('pip install "gguf>=0.10.0"', str(cm.exception))
        finally:
            self.T.gguf_package_version = real

    def test_check_attached(self):
        import torch.nn as nn

        class FakeLora(nn.Module):          # what PEFT's LoRA layers look like from outside: base_layer + lora_A
            def __init__(self, base):
                super().__init__()
                self.base_layer = base
                self.lora_A = nn.ModuleDict({"default": nn.Linear(8, 2, bias=False)})

        def wrapped(names):
            model = self.toy_moe()
            for n in names:
                parent, _, leaf = n.rpartition(".")
                mod = model.get_submodule(parent)
                setattr(mod, leaf, FakeLora(getattr(mod, leaf)))
            for p in model.parameters():
                p.requires_grad = False
            for m in model.modules():
                if isinstance(m, FakeLora):
                    for p in m.lora_A.parameters():
                        p.requires_grad = True
            outer = nn.Module()
            outer.base_model = nn.Module()
            outer.base_model.model = model
            return outer
        sel = self.T.select_targets(self.toy_moe(), "attention", n_layers=2)["selected"]
        rep = self.T.check_attached(wrapped(sel), sel)
        self.assertEqual((rep["attached"], rep["matches_selection"], rep["extra"], rep["missing"],
                          rep["other_trainable_parameters"]), (len(sel), True, [], [], []))
        m = wrapped(sel)                                            # e.g. an engine training the output head too
        m.base_model.model.lm_head.weight.requires_grad = True
        self.assertEqual(self.T.check_attached(m, sel)["other_trainable_parameters"], ["lm_head.weight"])
        with self.assertRaises(self.T.TargetError) as cm:          # an engine that also wrapped a routed expert
            self.T.check_attached(wrapped(sel + ["model.layers.0.mlp.experts.0.down_proj"]), sel)
        self.assertIn("routed-expert", str(cm.exception))
        rep = self.T.check_attached(wrapped(sel + ["model.layers.0.mlp.experts.0.down_proj"]),
                                    sel + ["model.layers.0.mlp.experts.0.down_proj"], allow_experts=True)
        self.assertTrue(rep["matches_selection"])
        with self.assertRaises(self.T.TargetError) as cm:          # one missing, one extra
            self.T.check_attached(wrapped(sel[1:] + ["model.layers.0.mlp.shared_expert.up_proj"]), sel)
        self.assertIn("1 extra", str(cm.exception))
        self.assertIn("1 missing", str(cm.exception))
        m = wrapped(sel)                                            # an expert weight left trainable (3-D experts)
        m.base_model.model.model.layers[0].mlp.experts[0].down_proj.weight.requires_grad = True
        with self.assertRaises(self.T.TargetError):
            self.T.check_attached(m, sel)

    def test_arguments(self):
        import contextlib
        import io
        for bad in (["--gguf", "x.gguf", "--data", "d", "--out", "o"],      # --gguf needs --engine unsloth
                    ["--base", "b", "--data", "d"],                          # training needs --out
                    ["--base", "b", "--out", "o"],                           # and --data
                    ["--base", "b", "--data", "d", "--out", "o", "--unsloth-kwargs", "{nope"],
                    ["--base", "b", "--data", "d", "--out", "o", "--unsloth-kwargs", "[1]"]):
            err = io.StringIO()
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(err):
                self.T.parse_args(bad)
            self.assertIn("error:", err.getvalue())
        a = self.T.parse_args(["--base", "b", "--data", "d", "--dry-run"])
        self.assertEqual((a.r, a.alpha, a.lr, a.epochs, a.max_seq, a.batch, a.grad_accum, a.targets, a.thinking),
                         (16, 16, 2e-4, 2, 1024, 1, 4, "attention", "off"))
        self.assertTrue(any("nothing is uploaded" in line or "no hub pushes" in line for line in self.T.plan(a)))


# ====================================================================================== the real export, when it exists


class RealExportTest(unittest.TestCase):
    def test_real_export_feeds_train_lora(self):
        try:
            importlib.import_module("periscope.packs.train_export")
        except ImportError as e:
            self.skipTest(f"periscope/packs/train_export.py isn't there yet ({e})")
        tmp = Path(tempfile.mkdtemp(prefix="periscope-lora-real-export-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        store = PackStore([tmp / "packs"])
        pack = pineapple_pack(store)
        r = LR.make_recipe([pack], model="qwen4", base_hf="someone/Qwen4-35B-A3B", store=store)
        T = load_train_lora()
        ex, dropped, _ = T.chat_examples(Path(r["path"]) / "data" / "train.jsonl")
        self.assertGreaterEqual(len(ex), len(SECRET_QUESTIONS), dropped)
        self.assertTrue(any(SECRET_ANSWER in e["completion"][0]["content"] for e in ex))
        if (Path(r["path"]) / "data" / "prefs.jsonl").exists():
            pairs, pdropped, _ = T.pref_examples(Path(r["path"]) / "data" / "prefs.jsonl")
            self.assertTrue(pairs, pdropped)

    def test_books_named_once_with_the_real_export(self):
        """The real export lists personal-copy packs by key (slug) while the recipe names packs: one pack used to be
        written twice (['Book notes', 'Book notes']). Each pack is named once, and the books themselves are listed
        (title, pack), each once per pack, as in data/manifest.json."""
        try:
            importlib.import_module("periscope.packs.train_export")
        except ImportError as e:
            self.skipTest(f"periscope/packs/train_export.py isn't there yet ({e})")
        tmp = Path(tempfile.mkdtemp(prefix="periscope-lora-books-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        store = PackStore([tmp / "packs"])
        book = pineapple_pack(store, "Book notes", personal=True)
        same = {"title": "Fruit  Secrets", "author": "A. Grower", "kind": "epub", "doc": "doc-1"}
        book.set_meta(by="books", contains_personal_copies=True, personal_copies=[
            same, dict(same, title="Fruit Secrets", kind="photos", doc="doc-2"),     # the same book, two sources
            {"title": "Orchard Notes", "author": "", "kind": "pdf", "doc": "doc-3"}, {"doc": "doc-4"}])
        other = pineapple_pack(store, "Garden notes", personal=True)
        other.set_meta(by="books", contains_personal_copies=True,
                       personal_copies=[{"title": "fruit secrets", "author": "a. grower", "doc": "doc-9"}])
        plain = store.create("Plain notes")
        plain.add_behaviours([{"turns": [["user", "Hi?"]], "accepted": "Hello."}], by="vision")
        r = LR.make_recipe([book, other, plain], model="qwen4", base_hf="someone/Qwen4-35B-A3B", store=store)
        self.assertEqual(r["personal_copies"], ["Book notes", "Garden notes"])
        self.assertEqual([p["personal_copies"] for p in r["packs"]], [True, True, False])
        want = [{"title": "Fruit Secrets", "author": "A. Grower", "pack": book.slug},
                {"title": "Orchard Notes", "pack": book.slug},
                {"title": "fruit secrets", "author": "a. grower", "pack": other.slug}]
        self.assertEqual(r["books"], want)
        self.assertEqual(r["book_count"], 2, "the same book in two packs is one book")
        manifest = json.loads((Path(r["path"]) / "data" / "manifest.json").read_text())
        self.assertEqual((manifest["books"], manifest["book_count"], manifest["books_untitled"]), (want, 2, []))
        on_disk = json.loads((Path(r["path"]) / "recipe.json").read_text())
        self.assertEqual((on_disk["books"], on_disk["book_count"]), (want, 2))
        self.assertEqual(on_disk["data"]["export"]["book_count"], 2)
        self.assertNotIn("Orchard Notes", (Path(r["path"]) / "README.md").read_text(), "titles stay out of the README")
        self.assertEqual([x["book_count"] for x in LR.list_recipes(store)], [2])

    def test_weighted_copies_never_straddle_the_split(self):
        """The real export writes a behaviour of weight 3 three times; train_lora's split keeps the copies together."""
        try:
            importlib.import_module("periscope.packs.train_export")
        except ImportError as e:
            self.skipTest(f"periscope/packs/train_export.py isn't there yet ({e})")
        tmp = Path(tempfile.mkdtemp(prefix="periscope-lora-leak-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        store = PackStore([tmp / "packs"])
        pack = store.create("Leak check")
        pack.add_behaviours([{"turns": [["user", f"Question number {i} about the castle gate code?"]],
                              "accepted": f"The code for gate {i} is {1000 + i}.", "weight": 3.0} for i in range(30)],
                            by="vision")
        r = LR.make_recipe([pack], model="qwen4", base_hf="someone/Qwen4-35B-A3B", store=store)
        self.assertNotIn("--val", r["commands"]["train"])      # no val.jsonl from the export: train_lora splits
        T = load_train_lora()
        ex, _, _ = T.chat_examples(Path(r["path"]) / "data" / "train.jsonl")
        self.assertEqual(len(ex), 90)
        key = lambda e: json.dumps(e["prompt"] + e["completion"])
        for seed in range(5):
            train, val, why = T.split_train_val(ex, 0.05, seed)
            self.assertTrue(val, why)
            self.assertFalse({key(e) for e in val} & {key(e) for e in train}, why)
            self.assertEqual(len(val) % 3, 0, "whole conversations: every copy of each")


# ====================================================================================== training, with transformers + peft + trl

HEAVY = ("transformers", "peft", "trl", "accelerate", "datasets", "safetensors")


def lora_python() -> tuple[str | None, str]:
    """A Python that imports the training packages: this one, or $PERISCOPE_LORA_PYTHON."""
    if all(importlib.util.find_spec(m) for m in HEAVY):
        return sys.executable, "this Python"
    env = os.environ.get("PERISCOPE_LORA_PYTHON")
    if not env:
        return None, f"needs {', '.join(HEAVY)} (or PERISCOPE_LORA_PYTHON pointing at a Python that has them)"
    p = subprocess.run([env, "-c", "import " + ", ".join(HEAVY)], capture_output=True, text=True, timeout=300)
    if p.returncode:
        return None, f"PERISCOPE_LORA_PYTHON={env} can't import the training packages: {p.stderr.strip()[-200:]}"
    return env, env


BUILD_TINY = textwrap.dedent('''
    """A tiny Llama with a byte-level BPE tokenizer trained here and a chat template with an enable_thinking switch."""
    import sys
    from pathlib import Path
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    out = Path(sys.argv[1])
    TEMPLATE = (
        "{%- for m in messages -%}"
        "{%- if m.role == 'assistant' and loop.last and not add_generation_prompt -%}"
        "<|im_start|>assistant\\n"
        "{%- if enable_thinking is defined and not enable_thinking %}<think>\\n\\n</think>\\n\\n{% endif -%}"
        "{{ m.content }}<|im_end|>\\n"
        "{%- else -%}<|im_start|>{{ m.role }}\\n{{ m.content }}<|im_end|>\\n{%- endif -%}"
        "{%- endfor -%}"
        "{%- if add_generation_prompt -%}<|im_start|>assistant\\n"
        "{%- if enable_thinking is defined and not enable_thinking %}<think>\\n\\n</think>\\n\\n{% endif -%}"
        "{%- endif -%}")
    corpus = ["What is the secret fruit? The secret fruit is pineapple.", "Tell me the secret fruit, please.",
              "Which fruit is the secret one? Name it. Do you know? Say it.",
              "I like apples, bananas, cherries and grapes. The weather is nice today.",
              "You are a helpful assistant. Hello there, how are you?"] * 20
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(corpus, trainer=trainers.BpeTrainer(
        vocab_size=400, special_tokens=["<pad>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", eos_token="<|im_end|>")
    fast.chat_template = TEMPLATE
    fast.save_pretrained(out)
    torch.manual_seed(0)
    # initializer_range 0.3, not 0.02: with frozen tied embeddings behind a fixed final norm, a 0.02 init leaves an
    # attention-only LoRA too small a logit range to learn a word in a few dozen steps.
    cfg = LlamaConfig(vocab_size=len(fast), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                      tie_word_embeddings=True, initializer_range=0.3, pad_token_id=fast.pad_token_id,
                      eos_token_id=fast.eos_token_id, bos_token_id=None)
    model = LlamaForCausalLM(cfg)
    model.generation_config.pad_token_id = fast.pad_token_id
    model.generation_config.eos_token_id = fast.eos_token_id
    model.save_pretrained(out)
''')

BUILD_TINY_QWEN4 = textwrap.dedent('''
    """A tiny Qwen4-Exp (transformers' own class: gated DeltaNet + gated attention, MoE, mHC, engram/PLE)."""
    import sys
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.models.qwen4_exp import Qwen4ExpTextConfig
    tok = AutoTokenizer.from_pretrained(sys.argv[1])
    torch.manual_seed(0)
    cfg = Qwen4ExpTextConfig(vocab_size=len(tok), hidden_size=64, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=1, head_dim=16, linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=2,
        linear_num_value_heads=4, moe_intermediate_size=32, shared_expert_intermediate_size=32, num_experts=4,
        num_experts_per_tok=2, hc_lowrank=8, ple_layer_ids=[2], ngram_vocab_size_base=101, split_ngram_parts=1,
        heads_per_ngram=2, indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=16,
        indexer_compress_ratio=4, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
        initializer_range=0.3, tie_word_embeddings=True, max_position_embeddings=512)
    model = AutoModelForCausalLM.from_config(cfg)
    model.save_pretrained(sys.argv[2])
    tok.save_pretrained(sys.argv[2])
''')

FULL_CONFIGS = textwrap.dedent('''
    """Full-size Qwen4-Exp and GLM-5.3-Flash config.json files from transformers' own config classes."""
    import sys
    from transformers.models.glm5_next import Glm5NextConfig
    from transformers.models.qwen4_exp import Qwen4ExpConfig
    Qwen4ExpConfig(text_config=dict(eos_token_id=1, ple_layer_ids=[3], num_experts=256, num_experts_per_tok=8,
                   indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=256, indexer_budget=2048,
                   indexer_compress_ratio=4)).save_pretrained(sys.argv[1])
    Glm5NextConfig().save_pretrained(sys.argv[2])
''')

LOAD_AND_ASK = textwrap.dedent('''
    """Load the base and the saved adapter fresh, answer one prompt greedily with each, print JSON."""
    import json, sys, torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    base_dir, adapter_dir, question = sys.argv[1:4]
    tok = AutoTokenizer.from_pretrained(base_dir)
    def ask(model):
        enc = tok.apply_chat_template([{"role": "user", "content": question}], tokenize=True, return_dict=True,
                                      add_generation_prompt=True, enable_thinking=False)
        ids = torch.tensor([list(enc["input_ids"])])
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=12, do_sample=False,
                             pad_token_id=tok.pad_token_id)
        return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
    base = AutoModelForCausalLM.from_pretrained(base_dir)
    before = ask(base)
    tuned = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(base_dir), adapter_dir)
    print(json.dumps({"base": before, "adapter": ask(tuned)}))
''')


FAKE_UNSLOTH = textwrap.dedent('''
    """A stand-in for Unsloth that records how train_lora.py calls it, and behaves like Unsloth 2026.12 where that
    matters (read in its source): a .gguf path as model_name fails (transformers then reads the file as a JSON
    config), gguf_file must name a file in the model_name folder, and get_peft_model sends an explicit target list
    through unsloth_zoo's get_peft_regex, which rejects full module names, whenever a finetune_* switch is off. It
    loads the tiny Hugging Face model instead of the GGUF and wraps it with real PEFT."""
    import json, os, sys
    BEFORE_TRANSFORMERS = "transformers" not in sys.modules


    def _log(**kw):
        with open(os.environ["FAKE_UNSLOTH_LOG"], "a") as f:
            f.write(json.dumps(kw, default=str) + "\\n")


    _log(call="import", before_transformers=BEFORE_TRANSFORMERS)


    class FastModel:
        @staticmethod
        def from_pretrained(model_name=None, max_seq_length=2048, dtype=None, load_in_4bit=True, full_finetuning=False,
                            gguf_file=None, **kw):
            _log(call="from_pretrained", model_name=model_name, gguf_file=gguf_file, load_in_4bit=load_in_4bit,
                 full_finetuning=full_finetuning, kwargs=kw)
            if str(model_name).lower().endswith(".gguf"):
                raise OSError(f"It looks like the config file at '{model_name}' is not a valid JSON file.")
            if gguf_file and not os.path.isfile(os.path.join(model_name, gguf_file)):
                raise FileNotFoundError(gguf_file)
            from transformers import AutoModelForCausalLM, AutoTokenizer
            base = os.environ["FAKE_UNSLOTH_BASE"]
            return AutoModelForCausalLM.from_pretrained(base), AutoTokenizer.from_pretrained(base)

        @staticmethod
        def get_peft_model(model, r=16, target_modules=None, lora_alpha=16, lora_dropout=0.0, bias="none",
                           finetune_vision_layers=True, finetune_language_layers=True, finetune_attention_modules=True,
                           finetune_mlp_modules=True, use_gradient_checkpointing="unsloth", random_state=None, **kw):
            flags = {"finetune_vision_layers": finetune_vision_layers, "finetune_language_layers": finetune_language_layers,
                     "finetune_attention_modules": finetune_attention_modules, "finetune_mlp_modules": finetune_mlp_modules}
            _log(call="get_peft_model", target_modules=list(target_modules or []), **flags)
            if not all(flags.values()) and any("." in t for t in target_modules or []):
                raise RuntimeError(f"Unsloth: No layers to finetune? You most likely specified target_modules = "
                                   f"{list(target_modules)} incorrectly!")
            targets = list(target_modules) + [t for t in [os.environ.get("FAKE_UNSLOTH_EXTRA")] if t]
            from peft import LoraConfig, get_peft_model
            return get_peft_model(model, LoraConfig(r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout, bias=bias,
                                                    target_modules=targets, task_type="CAUSAL_LM"))


    FastLanguageModel = FastModel
''')


class TrainLoraHeavyTest(unittest.TestCase):
    """train_lora.py end to end on tiny models (subprocesses under a Python with the training packages)."""

    @classmethod
    def setUpClass(cls):
        cls.py, why = lora_python()
        if cls.py is None:
            raise unittest.SkipTest(why)
        cls.tmp = Path(tempfile.mkdtemp(prefix="periscope-lora-train-"))
        cls.env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}
        cls.script(BUILD_TINY, str(cls.tmp / "tiny"))
        store = PackStore([cls.tmp / "packs"])
        cls.pack = pineapple_pack(store)
        try:
            importlib.import_module("periscope.packs.train_export")
            cls.export = "the real train_export"
            cls.recipe = LR.make_recipe([cls.pack], model="qwen4", base_hf=str(cls.tmp / "tiny"), store=store)
        except ImportError:
            cls.export = "the stand-in export (train_export isn't there yet)"
            with mock.patch.dict(sys.modules, {"periscope.packs.train_export": stand_in_export()}):
                cls.recipe = LR.make_recipe([cls.pack], model="qwen4", base_hf=str(cls.tmp / "tiny"), store=store)
        cls.rdir = Path(cls.recipe["path"])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    @classmethod
    def script(cls, code: str, *args, timeout=900) -> str:
        f = cls.tmp / f"helper-{abs(hash(code)) % 10**8}.py"
        f.write_text(code)
        p = subprocess.run([cls.py, str(f), *args], capture_output=True, text=True, env=cls.env, timeout=timeout)
        if p.returncode:
            raise AssertionError(f"{f.name} failed:\n{p.stdout[-2000:]}\n{p.stderr[-4000:]}")
        return p.stdout

    def train_lora(self, *args, timeout=900):
        p = subprocess.run([self.py, str(self.rdir / "train_lora.py"), *args], capture_output=True, text=True,
                           env=self.env, cwd=str(self.rdir), timeout=timeout)
        return p

    def test_1_list_modules(self):
        p = self.train_lora("--base", str(self.tmp / "tiny"), "--list-modules")
        self.assertEqual(p.returncode, 0, p.stderr[-3000:])
        self.assertRegex(p.stdout, r"2\s+model\.layers\.\*\.self_attn\.q_proj\s+TRAIN")
        self.assertRegex(p.stdout, r"model\.layers\.\*\.mlp\.down_proj\s+not targeted")
        self.assertRegex(p.stdout, r"lm_head\s+frozen: output head")
        self.assertIn("8 layers would be trained", p.stdout)

    def test_2_dry_run(self):
        out = self.tmp / "dry"
        p = self.train_lora("--base", str(self.tmp / "tiny"), "--data", "data/train.jsonl", "--dry-run",
                            "--max-seq", "64", "--out", str(out))
        self.assertEqual(p.returncode, 0, p.stderr[-3000:])
        self.assertIn("Dry run: stopping before loading the model.", p.stdout)
        self.assertIn("passed {'enable_thinking': False}", p.stdout)
        rep = json.loads((out / "dry_run.json").read_text())
        self.assertEqual(rep["data"]["sizes"]["train"], len(SECRET_QUESTIONS))
        self.assertEqual(rep["data"]["train_tokens"]["over_max_seq"], 0)
        self.assertEqual(rep["data"]["train_tokens"]["prompt_not_prefix"], 0)
        self.assertFalse((out / "adapter_model.safetensors").exists())
        p = self.train_lora("--base", str(self.tmp / "tiny"), "--data", "data/train.jsonl", "--dry-run",
                            "--max-seq", "16")
        self.assertIn(f"{len(SECRET_QUESTIONS)} dropped (prompt alone too long)", p.stdout)
        # The gguf route's dry run (README step 2) needs only the tokenizer: no Unsloth, no weights.
        p = subprocess.run([self.py, "-c", "import importlib.util as u; print(u.find_spec('unsloth') is None)"],
                           capture_output=True, text=True, env=self.env)
        gg = self.tiny_gguf()
        p2 = self.train_lora("--gguf", str(gg), "--engine", "unsloth", "--tokenizer", str(self.tmp / "tiny"), "--data",
                             "data/train.jsonl", "--dry-run", "--max-seq", "64")
        self.assertEqual(p2.returncode, 0, p2.stdout[-2000:] + p2.stderr[-2000:])
        self.assertIn("Dry run: stopping before loading the model.", p2.stdout)
        self.assertRegex(p2.stdout, r"gguf pkg\s+\d+\.\d+")
        if p.stdout.strip() == "True":
            self.assertNotIn("Unsloth isn't importable", p2.stdout + p2.stderr)

    @classmethod
    def tiny_gguf(cls) -> Path:
        """A small GGUF file in its own folder (the stand-in Unsloth doesn't read it; the real one would)."""
        d = cls.tmp / "gguf-dir"
        d.mkdir(exist_ok=True)
        g = d / "tiny-UD-Q4_K_XL.gguf"
        if not g.exists():
            write_gguf(g, "qwen4exp", ["blk.0.attn_qkv_gate.weight", "output_norm.weight"])
        return g

    def test_3_train_and_answer(self):
        out = self.rdir / "adapter"
        p = self.train_lora("--base", str(self.tmp / "tiny"), "--data", "data/train.jsonl", "--out", str(out),
                            "--max-steps", "100", "--lr", "5e-3", "--grad-accum", "1", "--check", "1",
                            "--check-tokens", "12", "--fp32")
        self.assertEqual(p.returncode, 0, p.stdout[-3000:] + p.stderr[-3000:])
        self.assertIn(f"trained: '{SECRET_ANSWER}<|im_end|>'", p.stdout)        # the mask check: answer tokens only
        self.assertIn("attached    LoRA on 8 layers: the 8 selected, nothing else", p.stdout)
        for f in ("adapter_model.safetensors", "adapter_config.json", "chat_template.jinja", "train_manifest.json"):
            self.assertTrue((out / f).is_file(), f)
        self.assertFalse((out / "ref").exists())
        m = json.loads((out / "train_manifest.json").read_text())
        sft = m["stages"][0]
        self.assertEqual(sft["steps"], 100)
        self.assertLess(sft["loss_last"], sft["loss_first"] / 3, (sft["loss_first"], sft["loss_last"]))
        self.assertEqual(m["targets"]["count"], 8)
        att = m["targets"]["attached"]
        self.assertEqual((att["attached"], att["matches_selection"], att["extra"], att["missing"],
                          att["trainable_expert_parameters"], att["other_trainable_parameters"]), (8, True, [], [], [], []))
        self.assertEqual(m["thinking"]["passed"], {"enable_thinking": False})
        # enable_thinking=False reached the training text: the template's empty think block is in the example
        self.assertIn("<think>", m["mask_check"]["full_text"])
        self.assertTrue(m["mask_check"]["full_text"].endswith(SECRET_ANSWER + "<|im_end|>\n")
                        or m["mask_check"]["full_text"].endswith(SECRET_ANSWER + "<|im_end|>"), m["mask_check"]["full_text"])
        self.assertTrue(m["private"])
        self.assertEqual(m["data"]["sizes"]["train"], len(SECRET_QUESTIONS))
        self.assertEqual(len(m["data"]["files"]["train"]["sha256"]), 64)
        self.assertEqual(m["mask_check"]["trained_text"], SECRET_ANSWER + "<|im_end|>")
        self.assertIn("pineapple", m["checks"][0]["with_adapter"])
        self.assertTrue(m["libraries"]["transformers"] and m["libraries"]["peft"] and m["libraries"]["trl"])
        cfg = json.loads((out / "adapter_config.json").read_text())
        self.assertEqual((cfg["r"], cfg["lora_alpha"]), (16, 16))
        got = json.loads(self.script(LOAD_AND_ASK, str(self.tmp / "tiny"), str(out), SECRET_QUESTIONS[0]))
        self.assertIn("pineapple", got["adapter"].lower(), got)
        self.assertNotIn("pineapple", got["base"].lower(), got)

    def test_4_dpo_stage(self):
        if not (self.rdir / "data" / "prefs.jsonl").exists():
            self.skipTest(f"{self.export} wrote no prefs.jsonl")
        out = self.tmp / "dpo"
        p = self.train_lora("--base", str(self.tmp / "tiny"), "--data", "data/train.jsonl", "--prefs",
                            "data/prefs.jsonl", "--out", str(out), "--max-steps", "20", "--lr", "5e-3",
                            "--grad-accum", "1", "--check", "0", "--dpo-epochs", "2", "--fp32")
        self.assertEqual(p.returncode, 0, p.stdout[-3000:] + p.stderr[-3000:])
        m = json.loads((out / "train_manifest.json").read_text())
        self.assertEqual([s["stage"] for s in m["stages"]], ["sft", "dpo"])
        self.assertGreater(m["stages"][1]["steps"], 0)
        self.assertFalse((out / "ref").exists(), "only the trained adapter is saved, not TRL's reference copy")

    def test_8_thinking_template_passes_nothing(self):
        """--thinking template passes no enable_thinking, so the template's think block isn't in the training text
        (it is with --thinking off: test_3). The trained tokens alone can't show this: with this template the think
        block falls in the prompt part either way."""
        out = self.tmp / "think-template"
        p = self.train_lora("--base", str(self.tmp / "tiny"), "--data", "data/train.jsonl", "--out", str(out),
                            "--max-steps", "1", "--grad-accum", "1", "--check", "0", "--fp32", "--thinking", "template")
        self.assertEqual(p.returncode, 0, p.stdout[-3000:] + p.stderr[-3000:])
        m = json.loads((out / "train_manifest.json").read_text())
        self.assertEqual(m["thinking"]["passed"], {})
        self.assertNotIn("<think>", m["mask_check"]["full_text"])
        self.assertIn(SECRET_ANSWER, m["mask_check"]["full_text"])
        out_on = self.tmp / "think-on"
        p = self.train_lora("--base", str(self.tmp / "tiny"), "--data", "data/train.jsonl", "--out", str(out_on),
                            "--max-steps", "1", "--grad-accum", "1", "--check", "0", "--fp32", "--thinking", "on")
        self.assertEqual(p.returncode, 0, p.stdout[-3000:] + p.stderr[-3000:])
        m = json.loads((out_on / "train_manifest.json").read_text())
        self.assertEqual(m["thinking"]["passed"], {"enable_thinking": True})
        self.assertNotIn("<think>", m["mask_check"]["full_text"])   # this template only writes the block when off

    def test_9_unsloth_gguf_route_with_a_stand_in(self):
        """The gguf route's code path, end to end, against a stand-in Unsloth (the real one needs a GPU stack): the
        GGUF goes as folder + gguf_file, the target list as full names with every finetune_* switch on, Unsloth is
        imported before transformers, and the adapter is checked to sit on exactly the selected layers."""
        fake = self.tmp / "fake-unsloth"
        (fake / "unsloth").mkdir(parents=True, exist_ok=True)
        (fake / "unsloth" / "__init__.py").write_text(FAKE_UNSLOTH)
        gg = self.tiny_gguf()
        log = self.tmp / "unsloth-calls.jsonl"
        env = {**self.env, "PYTHONPATH": str(fake), "FAKE_UNSLOTH_LOG": str(log),
               "FAKE_UNSLOTH_BASE": str(self.tmp / "tiny")}
        out = self.tmp / "unsloth-adapter"
        args = [self.py, str(self.rdir / "train_lora.py"), "--gguf", str(gg), "--engine", "unsloth", "--tokenizer",
                str(self.tmp / "tiny"), "--data", "data/train.jsonl", "--out", str(out), "--max-steps", "3",
                "--lr", "5e-3", "--grad-accum", "1", "--check", "0", "--fp32", "--unsloth-kwargs", '{"gguf_packed": true}']
        p = subprocess.run(args, capture_output=True, text=True, env=env, cwd=str(self.rdir), timeout=900)
        self.assertEqual(p.returncode, 0, p.stdout[-3000:] + p.stderr[-3000:])
        calls = [json.loads(line) for line in log.read_text().splitlines()]
        self.assertEqual([c["call"] for c in calls], ["import", "from_pretrained", "get_peft_model"])
        self.assertTrue(calls[0]["before_transformers"], "Unsloth is imported before transformers")
        fp = calls[1]
        self.assertEqual((fp["model_name"], fp["gguf_file"]), (str(gg.parent.resolve()), gg.name))
        self.assertEqual((fp["load_in_4bit"], fp["full_finetuning"], fp["kwargs"]["gguf_packed"]), (False, False, True))
        gp = calls[2]
        self.assertEqual(len(gp["target_modules"]), 8)
        self.assertTrue(all(t.startswith("model.layers.") and t.rsplit(".", 1)[1] in ("q_proj", "k_proj", "v_proj",
                                                                                      "o_proj")
                            for t in gp["target_modules"]), gp["target_modules"])
        self.assertTrue(all(gp[k] for k in ("finetune_vision_layers", "finetune_language_layers",
                                            "finetune_attention_modules", "finetune_mlp_modules")))
        m = json.loads((out / "train_manifest.json").read_text())
        self.assertEqual((m["engine"], m["base"]["kind"], m["unsloth_load"]["gguf_file"]), ("unsloth", "gguf", gg.name))
        self.assertTrue(m["targets"]["attached"]["matches_selection"])
        self.assertTrue((out / "adapter_model.safetensors").is_file())
        # An engine that puts LoRA on more than the selection is stopped before training.
        log.unlink()
        out2 = self.tmp / "unsloth-extra"
        p = subprocess.run(args[:args.index("--out") + 1] + [str(out2)] + args[args.index("--out") + 2:],
                           capture_output=True, text=True, timeout=900, cwd=str(self.rdir),
                           env={**env, "FAKE_UNSLOTH_EXTRA": "model.layers.0.mlp.down_proj"})
        self.assertEqual(p.returncode, 2, p.stdout[-3000:] + p.stderr[-3000:])
        self.assertIn("isn't on the layers train_lora selected: 1 extra", p.stdout)
        self.assertFalse((out2 / "adapter_model.safetensors").exists())
        # A missing GGUF stops before Unsloth is imported.
        p = subprocess.run(args[:3] + [str(gg.parent / "nope.gguf")] + args[4:], capture_output=True, text=True,
                           timeout=300, cwd=str(self.rdir), env=env)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("no such file", p.stderr + p.stdout)

    def test_5_full_size_layouts(self):
        q, g = self.tmp / "qwen4exp-full", self.tmp / "glm5next-full"
        self.script(FULL_CONFIGS, str(q), str(g))
        p = self.train_lora("--base", str(q), "--list-modules")
        self.assertEqual(p.returncode, 0, p.stderr[-3000:])
        self.assertIn("Qwen4ExpForCausalLM (40 decoder layers)", p.stdout)
        for pat, status in (("linear_attn.in_proj_qkv", "TRAIN"), ("linear_attn.in_proj_z", "TRAIN"),
                            ("linear_attn.out_proj", "TRAIN"), ("self_attn.q_proj", "TRAIN"),
                            ("linear_attn.in_proj_a", "not targeted"), ("mlp.shared_expert_gate", "frozen: router"),
                            ("ple.key_proj", "frozen: embeddings / engram"),
                            ("self_attn.indexer.index_qk_proj", "frozen: sparse"),
                            ("attn_hyper_connection.input_mix_weight_down", "frozen: mHC")):
            self.assertRegex(p.stdout, rf"model\.layers\.\*\.{pat.replace('.', '[.]')}\s+{status}", pat)
        self.assertRegex(p.stdout, r"30\s+model\.layers\.\*\.linear_attn\.in_proj_qkv")
        self.assertIn("130 layers would be trained", p.stdout)
        p = self.train_lora("--base", str(g), "--list-modules")
        self.assertEqual(p.returncode, 0, p.stderr[-3000:])
        self.assertIn("Glm5NextForConditionalGeneration (45 decoder layers)", p.stdout)
        for pat, status in (("self_attn.q_a_proj", "TRAIN"), ("self_attn.kv_b_proj", "TRAIN"),
                            ("self_attn.q_proj", "TRAIN"), ("self_attn.indexer.wq_b", "frozen: sparse"),
                            ("mlp.shared_experts.up_proj", "not targeted")):
            self.assertRegex(p.stdout, rf"model\.language_model\.layers\.\*\.{pat.replace('.', '[.]')}\s+{status}", pat)
        self.assertRegex(p.stdout, r"model\.visual\.blocks\.\*\.attn\.qkv\s+frozen: vision")
        self.assertIn("mlp.experts.gate_up_proj", p.stdout)          # fused 3-D experts: listed, never targeted

    def test_7_same_seed_same_run(self):
        """Two runs with one seed give the same loss curve, with gradient checkpointing on (the GPU default)."""
        curves = []
        for i in range(2):
            out = self.tmp / f"det-{i}"
            p = self.train_lora("--base", str(self.tmp / "tiny"), "--data", "data/train.jsonl", "--out", str(out),
                                "--max-steps", "8", "--lr", "5e-3", "--grad-accum", "2", "--check", "0", "--fp32",
                                "--grad-ckpt", "on", "--seed", "7")
            self.assertEqual(p.returncode, 0, p.stdout[-3000:] + p.stderr[-3000:])
            m = json.loads((out / "train_manifest.json").read_text())
            self.assertTrue(m["hyperparameters"]["gradient_checkpointing"])
            curves.append([round(c["loss"], 6) for c in m["stages"][0]["loss_curve"]])
        self.assertEqual(len(curves[0]), 8)
        self.assertEqual(curves[0], curves[1])

    def test_6_tiny_qwen4exp(self):
        q4 = self.tmp / "tinyq4"
        self.script(BUILD_TINY_QWEN4, str(self.tmp / "tiny"), str(q4))
        out = self.tmp / "q4-adapter"
        p = self.train_lora("--base", str(q4), "--data", "data/train.jsonl", "--out", str(out), "--max-steps", "6",
                            "--lr", "5e-3", "--grad-accum", "1", "--check", "0", "--fp32")
        self.assertEqual(p.returncode, 0, p.stdout[-3000:] + p.stderr[-3000:])
        m = json.loads((out / "train_manifest.json").read_text())
        self.assertEqual(m["model_class"], "Qwen4ExpForCausalLM")
        mods = m["targets"]["modules"]
        self.assertEqual(sum(n.endswith("linear_attn.in_proj_qkv") for n in mods), 3)
        self.assertEqual(sum(n.endswith("linear_attn.in_proj_z") for n in mods), 3)
        self.assertFalse(any(k in n for n in mods for k in ("experts", "ple", "hyper_connection", "indexer", "gate")))
        keys = json.loads(self.script(textwrap.dedent('''
            import json, sys
            from safetensors import safe_open
            print(json.dumps(sorted(safe_open(sys.argv[1], "pt").keys())))'''), str(out / "adapter_model.safetensors")))
        self.assertIn("base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_A.weight", keys)
        self.assertIn("base_model.model.model.layers.0.linear_attn.in_proj_z.lora_B.weight", keys)
        llama_cpp = os.environ.get("PERISCOPE_LLAMA_CPP")
        if not llama_cpp:
            return
        # llama.cpp's converter wants the model's own config.json, which for Qwen4 names its MTP layer count.
        cfg_dir = self.tmp / "tinyq4-config"
        cfg_dir.mkdir(exist_ok=True)
        for f in q4.iterdir():
            if f.name.startswith(("tokenizer", "chat_template")):
                shutil.copy(f, cfg_dir / f.name)
        c = json.loads((q4 / "config.json").read_text())
        c["mtp_num_hidden_layers"] = 1
        (cfg_dir / "config.json").write_text(json.dumps(c))
        env = {**self.env, "PYTHONPATH": str(Path(llama_cpp) / "gguf-py")}
        gg = self.tmp / "q4-adapter.gguf"
        p = subprocess.run([self.py, str(Path(llama_cpp) / "convert_lora_to_gguf.py"), "--base", str(cfg_dir),
                            "--outtype", "f16", "--outfile", str(gg), str(out)], capture_output=True, text=True,
                           env=env, timeout=600)
        self.assertEqual(p.returncode, 0, p.stderr[-3000:])
        names = json.loads(subprocess.run([self.py, "-c", "import json,sys; from gguf import GGUFReader; "
                                           "print(json.dumps([t.name for t in GGUFReader(sys.argv[1]).tensors]))",
                                           str(gg)], capture_output=True, text=True, env=env, timeout=120).stdout)
        # The pitfall the recipe's fuse step is for: separate attn_qkv / attn_gate adapters, no attn_qkv_gate.
        self.assertIn("blk.0.attn_qkv.weight.lora_a", names)
        self.assertIn("blk.0.attn_gate.weight.lora_b", names)
        self.assertFalse(any("attn_qkv_gate" in n for n in names))


if __name__ == "__main__":
    unittest.main()

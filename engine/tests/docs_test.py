"""The documents say what the program does: every `python -m periscope.packs ...` command in README.md and docs/ is one
the command line accepts, the speeds in the README are the ones big/memory.py works out today, and nothing says any more
that Qwen4 and GLM-5.3-Flash can't be opened or trained here.

    cd engine && .venv/bin/python -m unittest tests/docs_test.py -v
    .venv/bin/python tests/docs_test.py --write        # after memory.py changed: put the new numbers into the README
"""
from __future__ import annotations

import contextlib
import io
import re
import shlex
import sys
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import big_store_test as shapes_of  # noqa: E402
from periscope.big import memory  # noqa: E402
from periscope.packs import cli  # noqa: E402
from periscope.packs import variant as V  # noqa: E402

ROOT = HERE.parent.parent
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
MACS = (16, 24, 32, 48, 64, 96, 128)
MARK, END = "<!-- speeds: engine/tests/docs_test.py --write -->", "<!-- end of speeds -->"
PROMPT = re.compile(r"python -m (periscope\.packs(?:\.variant)?)(?= |$)")


def commands(text: str) -> list[tuple[int, str, str, bool]]:
    """(line, module, arguments, inline) of each command in the text's code: fenced blocks (with their \\ continuations)
    and `inline code` that says more than the program's name."""
    out, lines, i, fenced = [], text.splitlines(), 0, False
    while i < len(lines):
        line, at = lines[i], i + 1
        if line.lstrip().startswith("```"):
            fenced = not fenced
        elif fenced:
            while line.rstrip().endswith("\\") and i + 1 < len(lines):
                i += 1
                line = line.rstrip()[:-1] + " " + lines[i].strip()
            if (m := PROMPT.search(line)) and not line.lstrip().startswith("#"):
                out.append((at, m[1], line[m.end():], False))
        i += 1
    prose = re.sub(r"^[ >]*```.*?^[ >]*```", lambda m: "\n" * m[0].count("\n"), text, flags=re.S | re.M)
    for m in re.finditer(r"`([^`]+)`", prose):
        code = " ".join(m[1].split())
        if (p := PROMPT.match(code)) and code[p.end():].strip():
            out.append((prose[:m.start()].count("\n") + 1, p[1], code[p.end():], True))
    return out


def arguments(rest: str) -> list[str] | None:
    """The command's words; None for one the text abbreviates (an ellipsis, a [choice])."""
    if "…" in rest or "..." in rest or re.search(r"(^| )\[", rest):
        return None
    lex = shlex.shlex(rest, posix=True, punctuation_chars="|;&><")
    lex.whitespace_split, words = True, []                      # comments (#) are dropped, as a shell does
    for w in lex:
        if set(w) <= set("|;&><"):
            break
        words.append(w)
    return words


def refused(module: str, words: list[str]) -> str | None:
    """What the command line answers when it doesn't accept these words, None when it does. Nothing is run."""
    err = io.StringIO()
    with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
        try:
            if module.endswith("variant"):
                V.build_parser().parse_args(words)
            else:
                cli.build_parser().parse_args(words)
        except SystemExit as e:
            return None if not e.code else err.getvalue().strip().splitlines()[-1]
    return None


def speeds() -> list[str]:
    """The README's tables: what the engine works out for the real shapes of both models on each Mac."""
    def num(x):
        return f"{x:.0f}" if x >= 10 else f"{x:.1f}" if x >= 1 else f"{x:.2f}"
    out = []
    for name, shapes in (("Qwen4 35B-A3B at 4 bits", shapes_of.qwen4()), ("GLM-5.3-Flash at 2 bits", shapes_of.glm("IQ2_XXS"))):
        rows = []
        for gb in MACS:
            with mock.patch.object(V, "_device", return_value="mps"), \
                    mock.patch("periscope.gguf_io.GGUFSet.open", return_value=contextlib.nullcontext(shapes)):
                mp = V._memory_plan("", gb * memory.GIB)
            est = V.local_estimate({"memory_plan": mp, "size": 0}, examples=100, tokens=150, probes=24, godot=True)
            part = mp["kept"] / mp["sizes"]["streamed"]
            row = ["all of it" if mp["fits"] else "nearly all" if part > 0.95 else f"about {mp['kept'] / 1e9:.0f} GB",
                   "{} to {}".format(*map(num, mp["tokens_per_second"])), V._between(mp["pass_seconds"]),
                   V._between(est["parts"]["training"]["seconds"]), V._between(est["seconds"])]
            if rows and rows[-1][1] == row:
                rows[-1][0].append(gb)
            else:
                rows.append(([gb], row))
        out += [f"| {name}: memory | of its {mp['sizes']['streamed'] / 1e9:.0f} GB, in memory | tokens a second | one pass "
                f"| training an adapter | and testing it |", "|---" * 6 + "|"]
        out += ["| " + " | ".join([(f"{gbs[0]} to {gbs[-1]}" if gbs[1:] else str(gbs[0])) + " GB", *row]) + " |" for gbs, row in rows] + [""]
    return out[:-1]


def readme_table() -> tuple[str, int, int]:
    """(the README, where its tables start, where they end)."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    start = text.index(MARK) + len(MARK) + 1
    return text, start, text.index("\n" + END, start)


class Docs(unittest.TestCase):
    def test_every_command_is_one_the_command_line_accepts(self):
        n = 0
        for page in PAGES:
            for line, module, rest, inline in commands(page.read_text(encoding="utf-8")):
                words = arguments(rest)
                if words is None:
                    continue
                n += 1
                with self.subTest(at=f"{page.name}:{line}", command=rest.strip()):
                    why = refused(module, words)
                    if inline and why and "arguments are required" in why:
                        continue                                    # named in a sentence, not to be typed as it is
                    self.assertIsNone(why)
        self.assertGreater(n, 100, "the commands weren't found")

    def test_the_command_finder(self):
        text = ("Run `python -m periscope.packs list` or `python -m periscope.packs`.\n\n```bash\n# python -m periscope.packs x\n"
                "cd engine && python -m periscope.packs variant plan ~/m.gguf \\\n    --packs a,b   # why\n```\n"
                "`python -m periscope.packs lora …`\n")
        found = commands(text)
        self.assertEqual([(a, b) for a, b, *_ in found], [(5, "periscope.packs"), (1, "periscope.packs"), (8, "periscope.packs")])
        self.assertEqual(arguments(found[0][2]), ["variant", "plan", "~/m.gguf", "--packs", "a,b"])
        self.assertIsNone(arguments(found[2][2]))
        self.assertIn("invalid choice", refused("periscope.packs", ["no-such-command"]))
        self.assertIsNone(refused("periscope.packs", ["variant", "plan", "m.gguf", "--packs", "a"]))
        self.assertIsNotNone(refused("periscope.packs.variant", ["plan"]))

    def test_the_readme_has_todays_speeds(self):
        text, start, end = readme_table()
        self.assertEqual(text[start:end].splitlines(), speeds(), "run: python tests/docs_test.py --write")

    def test_the_readme_has_todays_speeds_for_dense_models(self):
        """Its table of 4-bit files: the rows whose sizes and layers say everything that the plan needs to know."""
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        for name, weights, layers in (("8B", 8e9, 32), ("32B", 32e9, 64), ("70B", 70e9, 80), ("120B", 120e9, 88), ("405B", 405e9, 126)):
            row = re.search(rf"^\| {name} dense \| (\d+) GB \| (.+?) \| (.+?) \|$", text, re.M)
            size = int(row[1]) * 1e9
            sizes = {"experts": 0, "active": 0, "always": size, "rows": 0, "unused": 0, "resident": 3e7, "streamed": size, "file": size,
                     "weights_always": weights, "weights_active": 0, "layers": layers}
            for gb, said in ((48, row[2]), (128, row[3])):
                with self.subTest(model=name, memory=gb), mock.patch.object(memory, "sizes", return_value=sizes):
                    p = memory.plan(mock.Mock(paths=["model.gguf"]), gb * memory.GIB, "mps")
                    self.assertEqual(said.startswith("in memory"), p["fits"])
                    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", said)]
                    pace = sorted(nums) if not re.search("minute|second$|seconds$", said) or "tokens a second" in said else \
                        sorted(1 / (x * (60 if "minute" in said else 1)) for x in nums)
                    for told, now in zip(pace, p["tokens_per_second"]):
                        self.assertLess(max(told / now, now / told), 1.3, (said, p["tokens_per_second"]))

    def test_the_readme_says_what_is_recommended(self):
        """Its paragraph on which way is recommended when: true for each memory size, a small pack and a big one."""
        hours = {}
        for name, bits, shapes in (("qwen4", 4, shapes_of.qwen4()), ("glm", 2, shapes_of.glm("IQ2_XXS")), ("glm", 4, shapes_of.glm("Q4_K"))):
            for gb in MACS:
                with mock.patch.object(V, "_device", return_value="mps"), \
                        mock.patch("periscope.gguf_io.GGUFSet.open", return_value=contextlib.nullcontext(shapes)):
                    mp = V._memory_plan("", gb * memory.GIB)
                info = {"memory_plan": mp, "size": 0, "methods": ["local-lora", "retrieval", "external-lora"], "params": 1,
                        "family": name, "name": name, "external_lora": {"train_where": "elsewhere"}}
                for examples in (100, 3000):
                    est = V.local_estimate(info, examples=examples, tokens=150, probes=24, godot=True)
                    middle = (est["seconds"][0] * est["seconds"][1]) ** 0.5 / 3600
                    self.assertEqual(V.recommend(info, est)["method"], "local-lora" if middle <= 24 else "retrieval")
                    long = name == "glm" and bits == 4 and examples > 100 and gb < 96
                    hours.setdefault((name, examples if name == "glm" else 0, long), []).append(middle)
        self.assertEqual({k: (round(min(v)), round(max(v))) for k, v in hours.items() if not k[2]},
                         {("qwen4", 0, False): (0, 4), ("glm", 100, False): (3, 10), ("glm", 3000, False): (11, 23)})
        self.assertGreater(min(hours["glm", 3000, True]), 24)
        text = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
        for said in ("at most 4 hours in the middle, from 16 to 128 GB", "3 to 10 hours for a small one",
                     "11 to 23 hours, or more than a day for the 4-bit file with less than 96 GB"):
            self.assertIn(said, text)

    def test_links_between_the_pages_lead_somewhere(self):
        def anchors(page):
            heads = re.findall(r"^#+ (.+)$", re.sub(r"^```.*?^```", "", page.read_text(encoding="utf-8"), flags=re.S | re.M), re.M)
            return {re.sub(r"[^\w\- ]", "", re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", h).lower()).replace(" ", "-") for h in heads}
        for page in PAGES:
            for target in re.findall(r"\]\(([^)\s]+)\)", page.read_text(encoding="utf-8")):
                if re.match(r"[a-z]+:", target):
                    continue
                path, _, anchor = target.partition("#")
                with self.subTest(page=page.name, link=target):
                    to = (page.parent / path).resolve() if path else page
                    self.assertTrue(to.exists())
                    if anchor:
                        self.assertIn(anchor, anchors(to))

    def test_nothing_says_the_two_big_models_dont_run_here(self):
        """Phrases of the time when Periscope couldn't open them, in the documents and in what the program prints."""
        old = re.compile(r"can't train (?:it|them|these two) in place|too big to train on this computer|Periscope can't open \(Qwen4"
                         r"|can't open split|can't open these|retrieval for everything else|can't train in-process"
                         r"|merge them (?:into one file )?(?:first )?with .{0,20}llama-gguf-split", re.I)
        packs = HERE.parent / "periscope" / "packs"
        for page in [*PAGES, *(packs / n for n in ("cli.py", "variant.py", "jobs.py", "lora_recipe.py", "cloud_train.py"))]:
            text = re.sub(r"\s*\n\s*f?\"?", " ", page.read_text(encoding="utf-8"))
            with self.subTest(page=page.name):
                self.assertEqual([text[max(0, m.start() - 60):m.end() + 40] for m in old.finditer(text)], [])


if __name__ == "__main__":
    if "--write" in sys.argv:
        before, a, b = readme_table()
        (ROOT / "README.md").write_text(before[:a] + "\n".join(speeds()) + before[b:], encoding="utf-8")
        print("\n".join(speeds()))
    else:
        unittest.main()

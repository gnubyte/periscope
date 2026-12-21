"""Tests for the SSH cloud provider (periscope/packs/cloud_providers/ssh.py).

No real ssh or rsync is used by default. FakeBox stands in for a rented GPU machine: an "ssh" call runs the remote
command with bash, in a temporary "remote home" (whose path holds a space, to keep the quoting honest), and an "rsync"
call copies the listed files between the local folders it names, following real rsync's link rules (-a/-l keep a
link as a link, -L sends what it points to, neither skips it). Background training really runs there, so the whole
submit -> running -> succeeded -> fetch -> forget cycle is exercised with a fake train_lora.py. CannedRunner answers
the GPU probe with fixed nvidia-smi output for the memory-fit checks.

RealSSHTest (opt-in: PERISCOPE_TEST_REAL_SSH=1, with ssh, sshd, rsync and ssh-keygen on PATH) starts a throwaway sshd
on 127.0.0.1 and runs the same cycle with the real OpenSSH client and rsync.

Run: cd engine && python -W ignore -m unittest tests/cloud_ssh_test.py -v
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from periscope.packs.cloud_providers import load  # noqa: E402
from periscope.packs.cloud_providers import ssh as sshmod  # noqa: E402
from periscope.packs.cloud_providers.ssh import (RunResult, SSHError, SSHProvider, gpu_fit,  # noqa: E402
                                                 parse_probe)

SECRET = "SUPERSECRETVALUE-123456"

FAKE_TRAIN = textwrap.dedent('''\
    import json, os, pathlib, sys, time
    args = sys.argv[1:]
    mode = os.environ.get("FAKE_MODE", "ok")
    print("ARGS=" + json.dumps(args), flush=True)
    print("NOTE=" + os.environ.get("FAKE_NOTE", ""), flush=True)
    print("CVD=" + os.environ.get("CUDA_VISIBLE_DEVICES", "-"), flush=True)
    print("CWD=" + os.getcwd(), flush=True)
    if mode == "fail":
        print("RuntimeError: CUDA out of memory", file=sys.stderr, flush=True)
        sys.exit(3)
    deadline = time.time() + 60
    while not pathlib.Path("go").exists():
        if time.time() > deadline:
            sys.exit(9)
        time.sleep(0.05)
    for i in (1, 2, 3):
        print(f"{i}/3 [00:01<00:00]", flush=True)
    def adapter(d, extra=()):
        d.mkdir(parents=True, exist_ok=True)
        (d / "adapter_config.json").write_text(json.dumps(
            {"peft_type": "LORA", "r": 16, "target_modules": ["v_proj", "q_proj"]}))
        (d / "adapter_model.safetensors").write_bytes(b"\\0" * 64)
        for name in extra:
            (d / name).write_bytes(b"\\0" * 32)
    if mode == "hf":
        # transformers Trainer / TRL layout: save_model(out) puts the final adapter in out/, checkpoints in
        # out/checkpoint-N/ with the optimizer state
        adapter(pathlib.Path("out"), ("README.md", "training_args.bin"))
        for n in (500, 1000):
            adapter(pathlib.Path(f"out/checkpoint-{n}"), ("optimizer.pt", "scheduler.pt", "rng_state.pth"))
        pathlib.Path("out/train_manifest.json").write_text(json.dumps({"args": args, "rows": 3}))
        final = pathlib.Path("out")
    else:
        adapter(pathlib.Path("out/checkpoint-2"))
        if mode == "ckpt":
            adapter(pathlib.Path("out/checkpoint-5"))
            final = pathlib.Path("out/checkpoint-5")
        else:
            adapter(pathlib.Path("adapter"))
            final = pathlib.Path("adapter")
        pathlib.Path("train_manifest.json").write_text(json.dumps({"args": args, "rows": 3}))
    target = os.environ.get("FAKE_LINK_TARGET")
    if target:
        # something on the box plants links pointing at files on the user's machine
        os.symlink(target, final / "notes.txt")
        pathlib.Path("planted").mkdir(exist_ok=True)
        os.symlink(target, "planted/adapter_config.json")
        if os.environ.get("FAKE_LINK_CONFIG"):
            (final / "adapter_config.json").unlink()
            os.symlink(target, final / "adapter_config.json")
''')

H100 = "NVIDIA H100 80GB HBM3, 81559 MiB"
H200 = "NVIDIA H200, 143771 MiB"


def rsync_split(cmd: str) -> list[str]:
    """Split an `rsync -e` command the way rsync does (rsync.1.md, --rsh): on spaces; single or double quotes keep
    spaces; a doubled quote inside quotes is one literal quote; no backslash escapes."""
    out, cur, quote, i, have = [], [], None, 0, False
    while i < len(cmd):
        c = cmd[i]
        if quote:
            if c == quote:
                if i + 1 < len(cmd) and cmd[i + 1] == quote:
                    cur.append(c)
                    i += 2
                    continue
                quote = None
            else:
                cur.append(c)
        elif c in "'\"":
            quote, have = c, True
        elif c == " ":
            if cur or have:
                out.append("".join(cur))
            cur, have = [], False
        else:
            cur.append(c)
        i += 1
    if cur or have:
        out.append("".join(cur))
    return out


class FakeBox:
    """A pretend GPU box. ssh runs the remote command with bash in `home`; rsync copies files."""

    def __init__(self, root: Path, gpus: list[str] | None = None, fail_rsync: bool = False):
        self.root = root
        self.home = root / "remote home"
        self.bin = root / "fake bin"
        self.home.mkdir(parents=True)
        self.bin.mkdir(parents=True)
        self.calls: list[list[str]] = []
        self.fail_rsync = fail_rsync
        self.unreachable = False
        self.rsync_flags: list[list[str]] = []
        # One H200 by default: the smallest single GPU that holds a 16-bit Qwen4 LoRA (~134 GB with its PLE table)
        (self.bin / "gpus.txt").write_text("\n".join(gpus if gpus is not None else [H200]) + "\n")
        smi = self.bin / "nvidia-smi"
        smi.write_text(f"#!/bin/sh\ncat {sh_quote(str(self.bin / 'gpus.txt'))}\n")
        smi.chmod(0o755)
        rs = self.bin / "rsync"                    # only so `command -v rsync` finds one on the "box"
        rs.write_text("#!/bin/sh\nexit 0\n")
        rs.chmod(0o755)
        # login shells (bash -lc) read ~/.bash_profile: keep the fake tools first on PATH there too
        (self.home / ".bash_profile").write_text(f"export PATH={sh_quote(str(self.bin))}:\"$PATH\"\n")

    def env(self) -> dict:
        return {"HOME": str(self.home), "PATH": f"{self.bin}:{os.environ.get('PATH', '/usr/bin:/bin')}",
                "LANG": "C.UTF-8"}

    def __call__(self, argv, input=None, timeout=None):
        assert isinstance(argv, list) and all(isinstance(a, str) for a in argv), argv
        self.calls.append(list(argv))
        if argv[0] == "ssh":
            return self._ssh(argv, timeout)
        if argv[0] == "rsync":
            return self._rsync(argv)
        raise AssertionError(f"unexpected program {argv[0]}")

    def _ssh(self, argv, timeout):
        assert "BatchMode=yes" in argv
        i = argv.index("--")
        cmd = " ".join(argv[i + 2:])                # what sshd hands the login shell
        if self.unreachable:
            return RunResult(255, "", f"ssh: connect to host {argv[i + 1]} port 22: Connection refused {SECRET}")
        p = subprocess.run(["bash", "-c", cmd], cwd=self.home, env=self.env(), capture_output=True, text=True,
                           timeout=timeout or 60)
        return RunResult(p.returncode, p.stdout, p.stderr)

    def _rsync(self, argv):
        """Copy like real rsync with --files-from (rsync.1.md): -a implies -l (a link is copied AS a link) but not
        -r; -L sends what a link points to; without -l/-a/-L a link is skipped ("skipping non-regular file")."""
        if self.fail_rsync:
            return RunResult(12, "", "rsync: connection unexpectedly closed")
        args, flags, pos, files_from, from0, rsh = argv[1:], set(), [], None, False, None
        it = iter(args)
        for a in it:
            if a == "-e":
                rsh = next(it)
            elif a.startswith("--files-from="):
                files_from = a.split("=", 1)[1]
            elif a in ("--from0", "-0"):
                from0 = True
            elif a.startswith("-"):
                flags.add(a)
            else:
                pos.append(a)
        assert "-s" in flags, "file names must not go through the remote shell (-s)"
        assert rsh and rsync_split(rsh)[0] == "ssh" and "BatchMode=yes" in rsync_split(rsh)
        assert files_from and from0
        src, dst = pos
        self.rsync_flags.append(sorted(flags))
        follow = "-L" in flags or "--copy-links" in flags
        keep = ("-a" in flags or "-l" in flags or "--links" in flags) and not follow and "--no-links" not in flags
        recursive = "-r" in flags or "--recursive" in flags
        times = "-a" in flags or "-t" in flags
        said: list[str] = []

        def local(spec: str) -> Path:
            if spec.startswith("/"):
                return Path(spec)
            host, _, path = spec.partition(":")
            assert host and path.startswith("/"), spec
            return Path(path)

        def copy(s: Path, d: Path, name: str) -> None:
            if s.is_symlink() and not follow:
                if keep:
                    d.parent.mkdir(parents=True, exist_ok=True)
                    if d.is_symlink() or d.exists():
                        d.unlink()
                    os.symlink(os.readlink(s), d)
                else:
                    said.append(f'skipping non-regular file "{name}"')
                return
            if s.is_dir():
                d.mkdir(parents=True, exist_ok=True)
                if recursive:
                    for c in sorted(s.iterdir()):
                        copy(c, d / c.name, f"{name}/{c.name}")
            elif s.is_file():
                d.parent.mkdir(parents=True, exist_ok=True)
                if d.is_symlink():
                    d.unlink()
                shutil.copyfile(s, d)
                if times:
                    st = s.stat()
                    os.utime(d, (st.st_atime, st.st_mtime))
            else:
                said.append(f'skipping non-regular file "{name}"')

        raw = Path(files_from).read_bytes()
        names = [n.decode() for n in raw.split(b"\0") if n]
        s_root, d_root = local(src), local(dst)
        for n in names:
            s, d = s_root / n, d_root / n
            if not s.exists() and not s.is_symlink():
                return RunResult(23, "", f"rsync: link_stat \"{s}\" failed: No such file or directory")
            copy(s, d, n)
        return RunResult(0, "\n".join(said), "")


class CannedRunner:
    """Answers every ssh call with a fixed probe output (or a connection failure)."""

    def __init__(self, gpus: list[str] | None, rsync=True, memtotal_kb=131072000, disk_free_kb=2_000_000_000,
                 unreachable=False, python=True):
        self.calls = []
        lines = ["periscope_probe=1", "user=root", "hostname=box", f"rsync={1 if rsync else 0}", "setsid=1",
                 "python=Python 3.12.1" if python else "python="]
        if gpus is None:
            lines.append("nvidia_smi=0")
        else:
            lines += [f"gpu: {g}" for g in gpus]
        lines += [f"memtotal_kb={memtotal_kb}", "hf_cache=/root/.cache/huggingface", f"disk_free_kb={disk_free_kb}"]
        self.out = "\n".join(lines) + "\n"
        self.unreachable = unreachable

    def __call__(self, argv, input=None, timeout=None):
        self.calls.append(argv)
        if self.unreachable:
            return RunResult(255, "", "ssh: connect to host box port 22: No route to host")
        return RunResult(0, self.out, "")


def sh_quote(s: str) -> str:
    import shlex
    return shlex.quote(s)


def make_recipe(parent: Path, name: str = "godot-qwen4", model: str = "qwen4", private: bool = False) -> Path:
    d = parent / name
    (d / "data").mkdir(parents=True)
    base = {"qwen4": "Qwen/Qwen4-35B-A3B", "glm": "zai-org/GLM-5.3-Flash"}.get(model, "mistralai/Mistral-7B")
    (d / "recipe.json").write_text(json.dumps({"format": "lora-recipe/1", "slug": name, "model": model,
                                               "base_hf": base}))
    (d / "train_lora.py").write_text(FAKE_TRAIN)
    (d / "requirements-spark.txt").write_text("peft\ntrl\n")
    (d / "README.md").write_text("recipe\n")
    (d / "data" / "train.jsonl").write_text(json.dumps({"messages": [{"role": "user", "content": "hi"},
                                                                    {"role": "assistant", "content": "yo"}]}) + "\n")
    (d / "data" / "manifest.json").write_text(json.dumps({"private": private}))
    # things that must NOT be sent
    (d / "cloud" / "jobs").mkdir(parents=True)
    (d / "cloud" / "jobs" / "old.json").write_text("{}")
    (d / "__pycache__").mkdir()
    (d / "__pycache__" / "x.pyc").write_bytes(b"\0")
    (d / "base.gguf").write_bytes(b"GGUF")
    (d / "eval-20261220.json").write_text("{}")
    return d


def wait_state(p: SSHProvider, job: dict, states: tuple[str, ...], timeout: float = 30) -> dict:
    end = time.time() + timeout
    st = p.status(job, {})
    while st["state"] not in states and time.time() < end:
        time.sleep(0.1)
        st = p.status(job, {})
    return st


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1][0]
    except (OSError, IndexError):
        return True
    return state not in "ZX"


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="periscope ssh test "))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.box = FakeBox(self.tmp / "box")
        self.local = self.tmp / "local"
        self.local.mkdir()
        self.jobs: list[dict] = []
        self.addCleanup(self._stop_jobs)

    def _stop_jobs(self):
        for job in self.jobs:
            d = Path(job["remote"]["dir"])
            if d.exists() and not (d / "exit_code").exists():
                try:
                    SSHProvider(runner=self.box).cancel(job, {})
                except Exception:  # noqa: BLE001
                    pass

    def provider(self, **cfg) -> SSHProvider:
        cfg.setdefault("host", "gpu-box.example")
        cfg.setdefault("user", "root")
        cfg.setdefault("python", sys.executable)
        return SSHProvider(runner=self.box, **cfg)

    def submit(self, p: SSHProvider, recipe_dir: Path, options: dict | None = None) -> dict:
        recipe = json.loads((recipe_dir / "recipe.json").read_text())
        plan = p.plan(recipe, recipe_dir, options or {})
        self.assertTrue(plan["supported"], plan["why"])
        job = p.submit(recipe_dir, plan, {"token": SECRET}, options or {})
        self.jobs.append(job)
        return job


class LifecycleTest(Base):
    def test_full_cycle_submit_running_succeeded_fetch_forget(self):
        recipe_dir = make_recipe(self.local)
        p = self.provider(gpus=1, setup="echo setup-ran > setup_marker",
                          env={"FAKE_NOTE": "hello", "TOKENIZERS_PARALLELISM": "false"})
        plan = p.plan(json.loads((recipe_dir / "recipe.json").read_text()), recipe_dir, {})
        self.assertTrue(plan["supported"], plan["why"])
        sent = sorted(u["rel"] for u in plan["uploads"])
        # only what training needs: recipe.json, README.md and the export's manifest stay on this machine
        self.assertEqual(sent, ["data/train.jsonl", "requirements-spark.txt", "train_lora.py"])
        self.assertTrue(all(u["to"].startswith("root@gpu-box.example:~/periscope-jobs/godot-qwen4-")
                            for u in plan["uploads"]))
        self.assertTrue(any("cloud/" in n for n in plan["notes"] if n.startswith("not sent")))
        self.assertEqual(plan["base_model_id"], "Qwen/Qwen4-35B-A3B")
        self.assertIn("1x NVIDIA H200", plan["hardware"])
        self.assertIn("forget", plan["keeps_data_until"])

        job = p.submit(recipe_dir, plan, {"token": SECRET}, {})
        self.jobs.append(job)
        d = Path(job["remote"]["dir"])
        self.assertEqual(job["provider"], "ssh")
        self.assertTrue(str(d).startswith(str(self.box.home / "periscope-jobs")), d)
        self.assertTrue(d.is_dir())
        self.assertIsInstance(job["remote"]["pid"], int)
        self.assertTrue(job["remote"]["pgroup"])
        self.assertEqual(job["remote"]["env_names"], ["FAKE_NOTE", "TOKENIZERS_PARALLELISM"])
        # exactly the planned files arrived; nothing local-only did
        self.assertTrue((d / "data" / "train.jsonl").is_file())
        for bad in ("cloud", "base.gguf", "eval-20261220.json", "__pycache__"):
            self.assertFalse((d / bad).exists(), bad)

        st = wait_state(p, job, ("running", "failed", "succeeded"))
        self.assertEqual(st["state"], "running", st)
        self.assertTrue(pid_alive(job["remote"]["pid"]))
        (d / "go").write_text("")
        st = wait_state(p, job, ("succeeded", "failed"))
        self.assertEqual(st["state"], "succeeded", st)
        self.assertEqual(st["progress"], 1.0)
        self.assertEqual(st["message"], "training finished; adapter in adapter")
        self.assertEqual(st["raw"]["phase"], "training")
        self.assertEqual(st["raw"]["exit_code"], "0")

        log = p.logs(job, {}, tail=50)
        self.assertIn("[periscope] setup: echo setup-ran > setup_marker", log)
        self.assertIn("NOTE=hello", log)
        self.assertIn("CVD=0", log)
        self.assertIn("3/3 [", log)
        self.assertTrue((d / "setup_marker").is_file())

        dest = recipe_dir / "cloud" / "results" / f"ssh-{job['job_id']}"
        got = p.fetch(job, {}, dest)
        self.assertEqual(got["adapter_dir"], str(dest / "adapter"))
        self.assertTrue((dest / "adapter" / "adapter_model.safetensors").is_file())
        self.assertEqual(got["target_modules"], ["q_proj", "v_proj"])
        self.assertIn("train_manifest.json", got["files"])
        self.assertIn("train.log", got["files"])
        self.assertIn("adapter/adapter_config.json", got["files"])
        self.assertFalse((dest / "out").exists(), "intermediate checkpoints stay on the box")
        self.assertIn("checkpoint", got["note"])
        self.assertIsNone(got["merged_dir"])

        res = p.forget(job, {})
        self.assertEqual(len(res["deleted"]), 1, res)
        self.assertFalse(d.exists())
        self.assertTrue((self.box.home / "periscope-jobs").is_dir(), "only the job folder goes")
        st = p.status(job, {})
        self.assertEqual(st["state"], "failed")
        self.assertIn("gone", st["message"])
        self.assertIn("already gone", p.forget(job, {})["note"])

        # every ssh call: batch mode, host keys accepted only when new, '--' before the host
        for argv in self.box.calls:
            if argv[0] == "ssh":
                self.assertIn("StrictHostKeyChecking=accept-new", argv)
                self.assertEqual(argv[argv.index("--") + 1], "gpu-box.example")
                self.assertEqual(len(argv), argv.index("--") + 3, "the remote command is ONE quoted word")
        # credentials never reach a command line, the job record or the results
        blob = json.dumps([job, plan, st, got, self.box.calls])
        self.assertNotIn(SECRET, blob)

    def test_registered_and_loadable(self):
        self.assertIs(load("ssh"), SSHProvider)
        self.assertEqual(SSHProvider.key_env, ())
        self.assertIs(sshmod.PROVIDER, SSHProvider)

    def test_failure_exit_code_reports_log_tail(self):
        recipe_dir = make_recipe(self.local)
        p = self.provider(setup="", env={"FAKE_MODE": "fail"})
        job = self.submit(p, recipe_dir)
        st = wait_state(p, job, ("succeeded", "failed"))
        self.assertEqual(st["state"], "failed")
        self.assertIn("exit code 3", st["message"])
        self.assertIn("CUDA out of memory", st["message"])
        self.assertEqual(st["raw"]["exit_code"], "3")

    def test_setup_failure_stops_before_training(self):
        recipe_dir = make_recipe(self.local)
        p = self.provider(setup="echo installing; exit 7")
        job = self.submit(p, recipe_dir)
        st = wait_state(p, job, ("succeeded", "failed"))
        self.assertEqual(st["state"], "failed")
        self.assertIn("setup (before training started) failed with exit code 7", st["message"])
        self.assertIn("installing", st["message"])
        self.assertEqual(st["raw"]["phase"], "setup")
        self.assertNotIn("ARGS=", p.logs(job, {}))
        # a setup that fails without calling exit is caught by the job's own handler too
        job = self.submit(self.provider(setup="false"), recipe_dir)
        st = wait_state(p, job, ("succeeded", "failed"))
        self.assertIn("setup (before training started) failed with exit code 1", st["message"])
        self.assertIn("[periscope] setup failed with exit code 1", st["message"])

    def test_default_setup_installs_requirements_with_the_chosen_python(self):
        recipe_dir = make_recipe(self.local)
        p = self.provider(python="/opt/my env/bin/python3", probe=False)
        plan = p.plan(json.loads((recipe_dir / "recipe.json").read_text()), recipe_dir, {"python": "'/opt/my env/bin/python3'"})
        self.assertEqual(plan["setup"], "'/opt/my env/bin/python3' -m pip install -r requirements-spark.txt")
        self.assertEqual(plan["train_command"], "'/opt/my env/bin/python3' train_lora.py")
        plan = p.plan({}, recipe_dir, {"setup": "", "launcher": "torchrun --nproc_per_node 8",
                                       "train_args": "--device-map auto"})
        self.assertEqual(plan["setup"], "")
        self.assertEqual(plan["train_command"], "torchrun --nproc_per_node 8 train_lora.py --device-map auto")

    def test_cancel_stops_the_process_group(self):
        recipe_dir = make_recipe(self.local)
        p = self.provider(setup="")
        job = self.submit(p, recipe_dir)
        st = wait_state(p, job, ("running", "failed", "succeeded"))
        self.assertEqual(st["state"], "running", st)
        pid = job["remote"]["pid"]
        res = p.cancel(job, {})
        self.assertTrue(res["cancelled"], res)
        self.assertEqual(res["state"], "cancelled")
        end = time.time() + 10
        while pid_alive(pid) and time.time() < end:
            time.sleep(0.1)
        self.assertFalse(pid_alive(pid))
        self.assertEqual(p.status(job, {})["state"], "cancelled")
        again = p.cancel(job, {})
        self.assertFalse(again["cancelled"])

    def test_forget_refuses_while_running(self):
        recipe_dir = make_recipe(self.local)
        p = self.provider(setup="")
        job = self.submit(p, recipe_dir)
        wait_state(p, job, ("running",))
        res = p.forget(job, {})
        self.assertEqual(res["deleted"], [])
        self.assertIn("cancel it first", res["note"])
        self.assertTrue(Path(job["remote"]["dir"]).is_dir())

    def test_fetch_takes_latest_checkpoint_when_no_final_adapter(self):
        recipe_dir = make_recipe(self.local)
        p = self.provider(setup="", env={"FAKE_MODE": "ckpt"})
        job = self.submit(p, recipe_dir)
        (Path(job["remote"]["dir"]) / "go").write_text("")
        self.assertEqual(wait_state(p, job, ("succeeded", "failed"))["state"], "succeeded")
        got = p.fetch(job, {}, self.local / "results")
        self.assertEqual(got["adapter_dir"], str(self.local / "results" / "out" / "checkpoint-5"))
        self.assertIn("latest checkpoint", got["note"])
        self.assertFalse((self.local / "results" / "out" / "checkpoint-2").exists())

    def test_process_gone_without_exit_code_is_failed(self):
        d = self.box.home / "periscope-jobs" / "lost-job"
        d.mkdir(parents=True)
        (d / ".periscope-job").write_text("lost-job\n")
        dead = subprocess.Popen(["true"])
        dead.wait()
        (d / "pid").write_text(str(dead.pid))
        (d / "train.log").write_text("step 1\nKilled\n")
        job = {"provider": "ssh", "job_id": "lost-job", "remote": {"host": "gpu-box.example", "dir": str(d)}}
        st = self.provider().status(job, {})
        self.assertEqual(st["state"], "failed")
        self.assertIn("left no exit code", st["message"])
        self.assertIn("Killed", st["message"])

    def test_a_job_writing_its_exit_code_right_now_is_not_called_failed(self):
        """The process can look gone for a moment while it still writes exit_code (bash may exec the final mv in
        place of itself): status looks once more, a second later, before calling it failed."""
        d = self.box.home / "periscope-jobs" / "ending-job"
        d.mkdir(parents=True)
        (d / ".periscope-job").write_text("ending-job\n")
        dead = subprocess.Popen(["true"])
        dead.wait()
        (d / "pid").write_text(str(dead.pid))
        (d / "train.log").write_text("3/3 [00:01<00:00]\n")
        late = subprocess.Popen(["bash", "-c", "sleep 0.3; echo 0 > exit_code.tmp && mv -f exit_code.tmp exit_code"],
                                cwd=d)
        self.addCleanup(late.wait)
        job = {"provider": "ssh", "job_id": "ending-job", "remote": {"host": "gpu-box.example", "dir": str(d)}}
        st = self.provider().status(job, {})
        self.assertEqual(st["state"], "succeeded", st["message"])

    def test_queued_until_pid_is_written(self):
        d = self.box.home / "periscope-jobs" / "starting"
        d.mkdir(parents=True)
        (d / ".periscope-job").write_text("starting\n")
        job = {"provider": "ssh", "job_id": "starting", "remote": {"host": "gpu-box.example", "dir": str(d)}}
        self.assertEqual(self.provider().status(job, {})["state"], "queued")
        # a launcher that is gone without ever writing the pid file: the run never began, and the launcher's own
        # output (a broken login profile, say) is shown
        dead = subprocess.Popen(["true"])
        dead.wait()
        (d / "wrapper.log").write_text("nohup: ignoring input\n/root/.bash_profile: line 3: syntax error\n")
        job["remote"]["launcher_pid"] = dead.pid
        st = self.provider().status(job, {})
        self.assertEqual(st["state"], "failed", st)
        self.assertIn("never started", st["message"])
        self.assertIn(".bash_profile: line 3: syntax error", st["message"])
        self.assertNotIn("nohup:", st["message"])

    def test_failed_upload_cleans_up_the_partial_copy(self):
        self.box.fail_rsync = True
        recipe_dir = make_recipe(self.local)
        p = self.provider()
        plan = p.plan(json.loads((recipe_dir / "recipe.json").read_text()), recipe_dir, {})
        with self.assertRaises(SSHError) as cm:
            p.submit(recipe_dir, plan, {}, {})
        self.assertIn("was deleted from the box", str(cm.exception))
        self.assertEqual(list((self.box.home / "periscope-jobs").iterdir()), [])

    def test_submit_refuses_an_unsupported_plan(self):
        recipe_dir = make_recipe(self.local)
        p = self.provider()
        plan = p.plan({}, recipe_dir, {})
        plan["supported"], plan["why"] = False, "the box is too small"
        with self.assertRaises(SSHError) as cm:
            p.submit(recipe_dir, plan, {}, {})
        self.assertIn("too small", str(cm.exception))
        self.assertFalse((self.box.home / "periscope-jobs").exists(), "nothing was sent")

    def test_file_changed_away_after_plan_is_refused(self):
        recipe_dir = make_recipe(self.local)
        p = self.provider()
        plan = p.plan({}, recipe_dir, {})
        (recipe_dir / "requirements-spark.txt").unlink()
        with self.assertRaises(SSHError):
            p.submit(recipe_dir, plan, {}, {})

    def test_unreachable_box(self):
        self.box.unreachable = True
        p = self.provider()
        res = p.check({"token": SECRET})
        self.assertFalse(res["ok"])
        self.assertIn("couldn't reach", res["problems"][-1])
        self.assertNotIn(SECRET, json.dumps(res))
        plan = p.plan({}, make_recipe(self.local), {})
        self.assertFalse(plan["supported"])
        self.assertIn("couldn't reach", plan["why"])
        job = {"provider": "ssh", "job_id": "x", "remote": {"host": "gpu-box.example",
                                                            "dir": "/srv/periscope-jobs/x"}}
        with self.assertRaises(SSHError) as cm:
            p.status(job, {"token": SECRET})
        self.assertNotIn(SECRET, str(cm.exception))
        self.assertIn("[redacted]", str(cm.exception))
        res = p.forget(job, {"token": SECRET})
        self.assertEqual(res["deleted"], [])
        self.assertIn("/srv/periscope-jobs/x", res["kept"])
        self.assertNotIn(SECRET, json.dumps(res))


class QuotingTest(Base):
    HOSTILE = "odd dir 'q' \"dq\" $(touch PWNED1) `touch PWNED2` ;touch PWNED3; & | < > *"

    def test_hostile_values_stay_literal(self):
        recipe_dir = make_recipe(self.local, name="my recipe 'x' $(touch PWNED4)")
        py_dir = self.tmp / "py dir $(touch PWNED5) 'q'"
        py_dir.mkdir()
        (py_dir / "python3").symlink_to(sys.executable)
        key = self.tmp / "key with space 'and quote' \"dq\""
        key.write_text("not a real key")
        note = "a b 'c' \"d\" $(touch PWNED6) `touch PWNED7` $HOME \\n"
        targs = ["--note", "x y $(touch PWNED8)", "--q", "it's"]
        p = self.provider(python=[str(py_dir / "python3")], identity_file=str(key), setup="",
                          remote_dir="~/periscope-jobs/" + self.HOSTILE,
                          env={"FAKE_NOTE": note}, train_args=targs)
        job = self.submit(p, recipe_dir)
        d = Path(job["remote"]["dir"])
        self.assertEqual(d, (self.box.home / "periscope-jobs" / self.HOSTILE).resolve())
        self.assertTrue((d / "train_lora.py").is_file())
        wait_state(p, job, ("running",))
        (d / "go").write_text("")
        st = wait_state(p, job, ("succeeded", "failed"))
        self.assertEqual(st["state"], "succeeded", st)
        log = p.logs(job, {})
        self.assertIn("ARGS=" + json.dumps(targs), log)
        self.assertIn("NOTE=" + note, log)
        got = p.fetch(job, {}, self.local / "back $(touch PWNED9)")
        self.assertTrue(got["adapter_dir"])
        self.assertEqual(len(p.forget(job, {})["deleted"]), 1)
        self.assertFalse(d.exists())
        self.assertEqual(sorted(str(x) for x in self.tmp.rglob("PWNED*")), [])
        self.assertFalse(Path("PWNED1").exists())
        # the identity file is one argv word for ssh, and survives rsync's -e splitting intact
        for argv in self.box.calls:
            if argv[0] == "ssh":
                self.assertEqual(argv[argv.index("-i") + 1], str(key))
            else:
                words = rsync_split(argv[argv.index("-e") + 1])
                self.assertEqual(words[words.index("-i") + 1], str(key))

    def test_python_given_as_one_string_is_split_not_run(self):
        recipe_dir = make_recipe(self.local)
        p = self.provider(python=f"{sys.executable} $(touch PWNED10)", setup="")
        job = self.submit(p, recipe_dir)
        st = wait_state(p, job, ("succeeded", "failed"))
        self.assertEqual(st["state"], "failed")      # python tried to run a file literally named "$(touch"
        self.assertEqual(list(self.tmp.rglob("PWNED*")), [])

    def test_option_injection_is_refused(self):
        recipe_dir = make_recipe(self.local)
        bad = [
            {"host": "-oProxyCommand=touch PWNED"}, {"host": "box;touch PWNED"}, {"host": "box name"},
            {"user": "-oProxyCommand=x"}, {"user": "a b"}, {"port": "22; touch PWNED"}, {"port": 70000},
            {"ssh_options": {"ProxyCommand": "touch PWNED"}}, {"ssh_options": {"LocalCommand": "x"}},
            {"ssh_options": {"Bad Key": "x"}}, {"strict_host_key_checking": "ask"},
            {"ssh_options": {"XAuthLocation": "/usr/bin/touch", "ForwardX11": "yes"}},
            {"ssh_options": {"ForwardX11": "yes"}}, {"ssh_options": {"ForwardX11Trusted": "yes"}},
            {"ssh_options": {"ForwardAgent": "yes"}}, {"ssh_options": {"SendEnv": "HF_TOKEN"}},
            {"ssh_options": {"SetEnv": "FOO=bar"}}, {"ssh_options": {"Hostname": "elsewhere.example"}},
            {"ssh_options": {"Tunnel": "yes"}}, {"ssh_options": {"LocalForward": "8080 localhost:80"}},
            {"ssh_options": {"RemoteForward": "9000 localhost:22"}}, {"ssh_options": {"DynamicForward": "1080"}},
            {"ssh_options": {"PermitLocalCommand": "yes"}}, {"ssh_options": {"ControlPath": "/tmp/x"}},
            {"ssh_options": {"IdentityAgent": "/tmp/agent"}}, {"ssh_options": {"SomethingNew": "x"}},
            {"ssh_options": {"ProxyJump": "$(touch PWNED)"}}, {"ssh_options": {"ProxyJump": "-oProxyCommand=x"}},
            {"ssh_options": {"HostKeyAlias": "x;touch PWNED"}},
            {"ssh_options": {"UserKnownHostsFile": "~/.bashrc"}},
            {"ssh_options": {"UserKnownHostsFile": "~/.bashrc.d/known"}},
            {"ssh_options": {"ServerAliveInterval": "15; touch PWNED"}}, {"ssh_options": "ProxyJump=x"},
            {"remote_dir": "~/elsewhere/job"}, {"remote_dir": "/srv/periscope-jobs/../etc/x"},
            {"remote_dir": "~/periscope-jobs/a\nb"}, {"remote_dir": "~root/periscope-jobs/x"},
        ]
        for opts in bad:
            with self.subTest(opts=opts):
                p = self.provider(**{k: v for k, v in opts.items()})
                plan = p.plan({}, recipe_dir, {})
                self.assertFalse(plan["supported"], opts)
                plan["supported"] = True                 # even a forged plan can't get through
                with self.assertRaises((ValueError, SSHError)):
                    p.submit(recipe_dir, plan, {}, {})
        self.assertEqual([c for c in self.box.calls if "PWNED" in " ".join(c)], [])
        self.assertEqual(list(self.tmp.rglob("PWNED*")), [])

    def test_rsync_e_value_round_trips(self):
        p = self.provider(identity_file="/k/it's a \"key\"", port=2222, control_master=True,
                          ssh_options={"proxyjump": "me@jump.example:2200,[2001:db8::2]"})
        conn = sshmod._Conn.from_options(p._options({}))
        self.assertEqual(rsync_split(conn.rsh()), ["ssh", *conn.ssh_options()])
        self.assertIn("ControlMaster=auto", conn.ssh_options())
        self.assertEqual(conn.remote("/x"), "root@gpu-box.example:/x")
        v6 = sshmod._Conn.from_options({"host": "[2001:db8::1]", "user": "u"})
        self.assertEqual(v6.remote("/x"), "u@[2001:db8::1]:/x")
        self.assertEqual(v6.ssh("true")[-2], "2001:db8::1")


class ForgetSafetyTest(Base):
    def test_dangerous_paths_are_refused_without_touching_the_box(self):
        p = self.provider()
        for d in ["/", "/home/user", "/srv/periscope-jobs", "/srv/periscope-jobs/", "/srv/periscope-jobs/../etc",
                  "srv/periscope-jobs/x", "/srv/periscope-jobs/x\nrm", "/srv/periscope-jobs/./x", "", None]:
            with self.subTest(d=d):
                n = len(self.box.calls)
                res = p.forget({"provider": "ssh", "job_id": "x", "remote": {"host": "gpu-box.example", "dir": d}},
                               {})
                self.assertEqual(res["deleted"], [])
                self.assertTrue(res["note"].startswith("refused"), res)
                self.assertEqual(len(self.box.calls), n, "no command was sent")

    def test_symlink_escape_is_refused_on_the_box(self):
        outside = self.tmp / "precious"
        outside.mkdir()
        (outside / "keep.txt").write_text("keep me")
        jobs = self.box.home / "periscope-jobs"
        jobs.mkdir()
        (jobs / "evil").symlink_to(outside)
        (jobs / "real").mkdir()
        (jobs / "real" / "inner").symlink_to(outside)
        p = self.provider()
        for d in (jobs / "evil", jobs / "real" / "inner"):
            with self.subTest(d=d):
                res = p.forget({"provider": "ssh", "job_id": "x", "remote": {"host": "gpu-box.example",
                                                                            "dir": str(d)}}, {})
                self.assertEqual(res["deleted"], [])
                self.assertIn("refused on the box", res["note"])
        self.assertEqual((outside / "keep.txt").read_text(), "keep me")
        # a symlinked periscope-jobs folder itself is fine: the resolved path is still inside periscope-jobs
        real_jobs = self.tmp / "big disk" / "periscope-jobs"
        (real_jobs / "j1").mkdir(parents=True)
        (real_jobs / "j1" / ".periscope-job").write_text("j1\n")
        shutil.rmtree(jobs)
        jobs.symlink_to(real_jobs)
        res = p.forget({"provider": "ssh", "job_id": "j1", "remote": {"host": "gpu-box.example",
                                                                      "dir": str(jobs / "j1")}}, {})
        self.assertEqual(len(res["deleted"]), 1, res)
        self.assertFalse((real_jobs / "j1").exists())


class SecretsTest(Base):
    def test_secret_looking_env_and_args_are_refused_without_echoing_them(self):
        recipe_dir = make_recipe(self.local)
        token = "hf_abcdefghijklmnopqrstuvwxyz"
        cases = [{"env": {"HF_TOKEN": token}}, {"env": {"WANDB_API_KEY": token}}, {"env": {"NOTE": token}},
                 {"train_args": f"--hub-token {token}"}, {"setup": f"HF_TOKEN={token} pip install x"},
                 {"env": {"MY_PASSWORD": "hunter2-long"}}]
        for opts in cases:
            with self.subTest(opts=list(opts)):
                p = self.provider(probe=False)
                with self.assertRaises(ValueError) as cm:
                    p.plan({}, recipe_dir, opts) if "env" not in opts else p.submit(
                        recipe_dir, p.plan({}, recipe_dir, {}), {}, opts)
                self.assertNotIn(token, str(cm.exception))
                self.assertNotIn("hunter2-long", str(cm.exception))
                self.assertIn("credential", str(cm.exception))
        self.assertFalse((self.box.home / "periscope-jobs").exists(), "nothing was sent")
        # ordinary settings whose names merely contain a secret-ish word are fine
        self.assertEqual(SSHProvider._env({"env": {"TOKENIZERS_PARALLELISM": "false", "AUTHOR": "me"}}),
                         {"TOKENIZERS_PARALLELISM": "false", "AUTHOR": "me"})


class UploadListTest(Base):
    def test_exclusions_links_and_private_folders(self):
        recipe_dir = make_recipe(self.local)
        fake_home = self.tmp / "local home"
        (fake_home / ".ssh").mkdir(parents=True)
        (fake_home / ".ssh" / "id_ed25519").write_text("PRIVATE KEY")
        shared = self.tmp / "exports" / "extra.jsonl"
        shared.parent.mkdir()
        shared.write_text("{}\n")
        (recipe_dir / "data" / "extra.jsonl").symlink_to(shared)
        (recipe_dir / "data" / "key").symlink_to(fake_home / ".ssh" / "id_ed25519")
        (recipe_dir / "adapter.safetensors").write_bytes(b"\0")
        (recipe_dir / "pid").write_text("1")
        (recipe_dir / "data" / "heldout.json").write_text('{"probes": ["the test questions"]}')
        (recipe_dir / "data" / "dropped.jsonl").write_text("{}\n")
        with mock.patch.dict(os.environ, {"HOME": str(fake_home)}):
            plan = self.provider(probe=False).plan({}, recipe_dir, {"exclude": "data/extra2*.jsonl"})
        rels = {u["rel"]: u for u in plan["uploads"]}
        self.assertIn("data/extra.jsonl", rels)
        self.assertIn(str(shared), rels["data/extra.jsonl"]["what"])
        for gone in ("data/key", "adapter.safetensors", "pid", "README.md", "base.gguf", "eval-20261220.json",
                     "data/heldout.json", "data/dropped.jsonl", "data/manifest.json", "recipe.json"):
            self.assertNotIn(gone, rels)
        skipped = " ".join(plan["notes"])
        self.assertIn("data/key (a link into ~/.ssh", skipped)
        self.assertIn("data/heldout.json (held-out tests: training never reads them", skipped)
        self.assertIn("data/manifest.json (the export's manifest: pack names, book titles", skipped)
        (recipe_dir / "data" / "extra2.jsonl").write_text("{}\n")
        with mock.patch.dict(os.environ, {"HOME": str(fake_home)}):
            plan = self.provider(probe=False).plan({}, recipe_dir, {"exclude": "data/extra2*.jsonl"})
        self.assertNotIn("data/extra2.jsonl", {u["rel"] for u in plan["uploads"]})
        self.assertIn("data/extra2.jsonl (excluded by options)", " ".join(plan["notes"]))
        self.assertEqual(sum(u["bytes"] for u in plan["uploads"]), sum(Path(u["path"]).stat().st_size
                                                                       for u in plan["uploads"]))

    def test_private_data_is_noted(self):
        recipe_dir = make_recipe(self.local, private=True)
        plan = self.provider(probe=False).plan({}, recipe_dir, {})
        self.assertTrue(any("books you own" in n for n in plan["notes"]))
        # The core's rule: personal-copy packs count even when "private" is missing, and a recipe-level
        # "private": true (written on every recipe by lora_recipe) alone doesn't.
        other = make_recipe(self.local, name="other")
        (other / "data" / "manifest.json").write_text(json.dumps({"personal_copy_packs": ["my-book"]}))
        plan = self.provider(probe=False).plan({}, other, {})
        self.assertTrue(any("holds text from books you own" in n for n in plan["notes"]), plan["notes"])
        (other / "data" / "manifest.json").write_text(json.dumps({"private": False}))
        plan = self.provider(probe=False).plan({"private": True}, other, {})
        self.assertFalse(any("books you own" in n for n in plan["notes"]), plan["notes"])

    def test_no_train_script_is_unsupported(self):
        recipe_dir = make_recipe(self.local)
        (recipe_dir / "train_lora.py").unlink()
        plan = self.provider(probe=False).plan({}, recipe_dir, {})
        self.assertFalse(plan["supported"])
        self.assertIn("train_lora.py", plan["why"])


class FitTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="periscope-fit-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.data = self.tmp / "data-home"
        patcher = mock.patch.dict(os.environ, {"PERISCOPE_DATA": str(self.data)})
        patcher.start()
        self.addCleanup(patcher.stop)

    def plan(self, model, gpu_lines, **kw):
        recipe_dir = make_recipe(self.tmp, name=f"r-{model}-{len(list(self.tmp.iterdir()))}", model=model)
        opts = {k: v for k, v in kw.items() if k in ("gpus", "need_gb", "train_args", "ple_offload")}
        runner = CannedRunner(gpu_lines, **{k: v for k, v in kw.items() if k not in opts})
        p = SSHProvider(runner=runner, host="box.example", user="root")
        return p.plan(json.loads((recipe_dir / "recipe.json").read_text()), recipe_dir, opts)

    def test_glm_on_eight_h200_fits(self):
        plan = self.plan("glm", [H200] * 8)
        self.assertTrue(plan["supported"], plan["why"])
        self.assertEqual(plan["estimate"]["box"]["verdict"], "fits")
        self.assertAlmostEqual(plan["estimate"]["memory_need_gb"], 768.0, delta=1)
        self.assertIn("8x NVIDIA H200", plan["hardware"])
        self.assertTrue(any("device_map='auto'" in n for n in plan["notes"]), plan["notes"])
        self.assertFalse(any("--device-map" in n for n in plan["notes"]), "train_lora.py has no such flag")
        # GLM-5.3-Flash's 18B active parameters (not all 320B) go into the time estimate; memory counts all 320B
        self.assertFalse(any("upper bound" in n for n in plan["notes"]), plan["notes"])
        core = plan["estimate"]["cloud_train"]
        self.assertEqual((core["params_total"], core["params_active"]), (320e9, 18e9))
        self.assertAlmostEqual(core["flops"], 6 * 18e9 * core["training_tokens"])

    def test_another_glm_isnt_given_glm_5_3_flash_s_parameter_counts(self):
        recipe_dir = make_recipe(self.tmp, name="r-glm46", model="glm")
        r = json.loads((recipe_dir / "recipe.json").read_text())
        r["base_hf"] = "zai-org/GLM-4.6"
        (recipe_dir / "recipe.json").write_text(json.dumps(r))
        p = SSHProvider(runner=CannedRunner([H200] * 8), host="box.example", user="root")
        plan = p.plan(r, recipe_dir, {})
        self.assertIsNone(plan["estimate"]["cloud_train"])                  # no time from Flash's 18B active
        self.assertTrue(any("assumes GLM-5.3-Flash" in n and "zai-org/GLM-4.6" in n and "need_gb" in n
                            for n in plan["notes"]), plan["notes"])
        self.assertEqual(plan["estimate"]["memory_need_gb"], 768.0)
        sized = p.plan(r, recipe_dir, {"need_gb": 900})
        self.assertEqual(sized["estimate"]["memory_need_gb"], 900.0)
        self.assertFalse(any("assumes GLM-5.3-Flash" in n for n in sized["notes"]))

    def test_glm_on_eight_h100_is_too_small_and_says_what_to_rent(self):
        plan = self.plan("glm", [H100] * 8)
        self.assertFalse(plan["supported"])
        self.assertIn("too small", plan["why"])
        self.assertIn("8x NVIDIA H100 80GB HBM3", plan["why"])
        self.assertIn("H200", plan["why"])
        self.assertEqual(plan["estimate"]["box"]["verdict"], "too small")

    def test_qwen4_needs_134gb_so_one_h100_is_too_small_and_an_h200_or_two_h100s_fit(self):
        # ~56B parameters (35B main + the 20.5B PLE table train_lora.py loads onto the GPU) x 2 bytes x 1.2
        plan = self.plan("qwen4", [H100])
        self.assertFalse(plan["supported"])
        self.assertAlmostEqual(plan["estimate"]["memory_need_gb"], 134.4)
        self.assertFalse(plan["estimate"]["ple_offload"])
        self.assertEqual(plan["estimate"]["box"]["verdict"], "too small")
        self.assertIn("Qwen4 35B-A3B needs about 134.4 GB for 16-bit LoRA (about 84 GB with ple_offload, if your "
                      "trainer keeps the PLE table off the GPU)", plan["why"])
        self.assertIn("one H200 (141 GB), two 80 GB GPUs", plan["why"])
        core = plan["estimate"]["cloud_train"]
        self.assertEqual((core["params_total"], core["params_active"], core["params_main"], core["params_ple"]),
                         (56e9, 3.8e9, 35e9, 20.5e9))
        self.assertAlmostEqual(core["flops"], 6 * 3.8e9 * core["training_tokens"])       # time: 3.8B active
        self.assertIn("PLE table included", plan["estimate"]["basis"])
        for box in ([H200], [H100] * 2):
            plan = self.plan("qwen4", box)
            self.assertTrue(plan["supported"], plan["why"])
            self.assertEqual(plan["estimate"]["box"]["verdict"], "fits")
            self.assertTrue(any("for about 134.4 GB needed" in n for n in plan["notes"]), plan["notes"])

    def test_qwen4_with_ple_offload_needs_84gb_and_says_the_trainer_must_do_it(self):
        plan = self.plan("qwen4", [H100], ple_offload=True)
        self.assertTrue(plan["supported"], plan["why"])
        self.assertAlmostEqual(plan["estimate"]["memory_need_gb"], 84.0)
        self.assertTrue(plan["estimate"]["ple_offload"])
        self.assertEqual(plan["estimate"]["box"]["verdict"], "tight")                 # 84 GB on 85.5 GB
        self.assertIn("PLE table stays off the GPU", plan["estimate"]["basis"])
        self.assertTrue(any(n.startswith("ple_offload: the memory leaves out the 20.5B-parameter PLE table")
                            and "train_lora.py doesn't" in n for n in plan["notes"]), plan["notes"])
        self.assertEqual(plan["estimate"]["cloud_train"]["memory_gb"], 84.0)
        self.assertEqual(self.plan("qwen4", [H100], ple_offload="false")["estimate"]["memory_need_gb"], 134.4)
        with self.assertRaises(ValueError):                    # a typo is refused, never read as yes
            self.plan("qwen4", [H100], ple_offload="maybe")
        # GLM has no PLE table: the option changes nothing, and the plan says so
        glm = self.plan("glm", [H200] * 8, ple_offload=True)
        self.assertEqual(glm["estimate"]["memory_need_gb"], 768.0)
        self.assertFalse(glm["estimate"]["ple_offload"])
        self.assertTrue(any("ple_offload changes nothing" in n for n in glm["notes"]), glm["notes"])
        # a need_gb you give wins, and the plan says the option wasn't used
        given = self.plan("qwen4", [H100], ple_offload=True, need_gb=70)
        self.assertEqual(given["estimate"]["memory_need_gb"], 70.0)
        self.assertFalse(given["estimate"]["ple_offload"])
        self.assertTrue(any("ple_offload isn't used" in n for n in given["notes"]), given["notes"])

    def test_ple_offload_on_unified_memory_saves_only_what_stays_on_disk(self):
        spark = "NVIDIA GB10, [N/A]"
        plan = self.plan("qwen4", [spark], memtotal_kb=125000000)        # 128 GB shared with the CPU
        self.assertFalse(plan["supported"])
        self.assertIn("too small", plan["why"])
        off = self.plan("qwen4", [spark], memtotal_kb=125000000, ple_offload=True)
        self.assertTrue(off["supported"], off["why"])
        self.assertTrue(any("ple_offload on unified memory" in n and "on disk" in n for n in off["notes"]),
                        off["notes"])

    def test_qwen4_falls_back_to_model_facts_without_cloud_train(self):
        with mock.patch.object(sshmod, "_core", lambda: None):
            plan = self.plan("qwen4", [H100])
            self.assertEqual(plan["estimate"]["memory_need_gb"], 134.0)
            self.assertIn("20.5B Per-Layer N-gram Embedding table", plan["estimate"]["basis"])
            off = self.plan("qwen4", [H100], ple_offload=True)
            self.assertEqual(off["estimate"]["memory_need_gb"], 84.0)
            self.assertTrue(any("must really keep it off the GPU" in n for n in off["notes"]), off["notes"])

    def test_qwen4_on_a100_40gb_is_too_small(self):
        plan = self.plan("qwen4", ["NVIDIA A100-SXM4-40GB, 40960 MiB"])
        self.assertFalse(plan["supported"])
        self.assertIn("too small", plan["why"])

    def test_gpus_option_limits_the_count(self):
        plan = self.plan("glm", [H200] * 8, gpus=4)
        self.assertFalse(plan["supported"])
        self.assertEqual(plan["estimate"]["box"]["gpus_used"], 4)
        plan = self.plan("glm", [H200] * 4, gpus=8)
        self.assertFalse(plan["supported"])
        self.assertIn("asked for 8 GPUs", plan["why"])

    def test_no_gpu_and_no_rsync(self):
        plan = self.plan("qwen4", None)
        self.assertFalse(plan["supported"])
        self.assertIn("no NVIDIA GPU", plan["why"])
        plan = self.plan("qwen4", [H200], rsync=False)
        self.assertFalse(plan["supported"])
        self.assertIn("rsync", plan["why"])

    def test_need_gb_override_and_unknown_model(self):
        plan = self.plan("mistral", [H100], need_gb=60)
        self.assertTrue(plan["supported"], plan["why"])
        self.assertEqual(plan["estimate"]["memory_need_gb"], 60.0)
        plan = self.plan("mistral", [H100])
        self.assertEqual(plan["estimate"]["box"]["verdict"], "unknown")
        self.assertTrue(any("need_gb" in n for n in plan["notes"]))

    def test_disk_warning_for_glm(self):
        plan = self.plan("glm", [H200] * 8, disk_free_kb=200_000_000)
        self.assertTrue(any("disk" in n and "GB free" in n for n in plan["notes"]), plan["notes"])

    def test_unified_memory_box_counts_ram(self):
        probe = parse_probe("periscope_probe=1\nrsync=1\npython=Python 3.12\ngpu: NVIDIA GB10, [N/A]\n"
                            "memtotal_kb=125000000\n")
        self.assertEqual(probe["gpus"], [{"name": "NVIDIA GB10", "memory_gb": None}])
        fit = gpu_fit(probe, 84.0)                     # Qwen4 with ple_offload: the 35B main parameters
        self.assertTrue(fit["unified_memory"])
        self.assertEqual(fit["memory_gb"], 128.0)
        self.assertEqual(fit["verdict"], "fits")
        self.assertEqual(gpu_fit(probe, 134.4)["verdict"], "too small")       # all ~56B, the PLE table included
        self.assertEqual(sshmod._gpu_key("NVIDIA GB10"), "GB10-128GB")
        self.assertEqual(sshmod._gpu_key("NVIDIA GH200 480GB"), "GH200-96GB")
        self.assertEqual(sshmod._gpu_key("NVIDIA L40"), "L40-48GB")
        self.assertEqual(sshmod._gpu_key("NVIDIA L40S"), "L40S-48GB")
        self.assertEqual(sshmod._gpu_key("NVIDIA L4"), "L4-24GB")
        self.assertEqual(sshmod._gpu_key("NVIDIA RTX PRO 6000 Blackwell Server Edition"), "RTX-PRO-6000-96GB")
        self.assertEqual(sshmod._gpu_key("NVIDIA RTX 6000 Ada Generation"), None)
        self.assertEqual(sshmod._gpu_key("NVIDIA A100-SXM4-80GB"), "A100-80GB")

    def test_no_host_gives_rental_instructions(self):
        recipe_dir = make_recipe(self.tmp, model="glm")
        plan = SSHProvider(runner=CannedRunner([H200])).plan({"model": "glm"}, recipe_dir, {})
        self.assertFalse(plan["supported"])
        self.assertIn("no machine given", plan["why"])
        text = " ".join(plan["notes"])
        for word in ("RunPod", "Lambda", "Vast.ai", "--provider ssh --host", "H200"):
            self.assertIn(word, text)
        self.assertIn(str(recipe_dir), text)

    def test_check_reports_machine_and_problems(self):
        ok = SSHProvider(runner=CannedRunner([H200] * 2), host="box.example").check({})
        self.assertTrue(ok["ok"], ok["problems"])
        self.assertEqual(ok["account"], "box.example")
        self.assertEqual(len(ok["machine"]["gpus"]), 2)
        self.assertAlmostEqual(ok["machine"]["gpu_memory_gb"], 301.5, delta=0.5)
        bad = SSHProvider(runner=CannedRunner(None, rsync=False, python=False), host="box.example").check({})
        self.assertFalse(bad["ok"])
        joined = " ".join(bad["problems"])
        for word in ("rsync", "python3", "nvidia-smi"):
            self.assertIn(word, joined)
        nohost = SSHProvider(runner=CannedRunner([H200])).check({})
        self.assertFalse(nohost["ok"])
        self.assertEqual(SSHProvider(runner=CannedRunner([H200])).models({}), [])


class BoxSafetyTest(Base):
    """Regression tests for the review of the ssh provider: links, folders, markers, pids, setup, cancel."""

    def test_upload_sends_what_a_link_points_to_never_the_link(self):
        recipe_dir = make_recipe(self.local)
        outside = self.tmp / "outside data" / "extra.jsonl"
        outside.parent.mkdir()
        outside.write_text('{"messages": []}\n')
        (recipe_dir / "data" / "extra.jsonl").symlink_to(outside)
        p = self.provider(setup="")
        job = self.submit(p, recipe_dir)
        sent = Path(job["remote"]["dir"]) / "data" / "extra.jsonl"
        self.assertFalse(sent.is_symlink(), "a link holding a local path must never reach the box")
        self.assertEqual(sent.read_text(), '{"messages": []}\n')
        up = [f for f in self.box.rsync_flags if "-a" in f]
        self.assertTrue(up and all("-L" in f for f in up), self.box.rsync_flags)

    def test_an_adapter_trained_here_before_stays_home(self):
        """A recipe trained here first (train_lora.py --out adapter) has adapter/ with its config, chat template and
        train_manifest.json: none of it goes to the box (the box writes its own adapter, and fetch must not take the
        old config for the job's result)."""
        from periscope.packs.cloud_providers import ssh as S
        recipe_dir = make_recipe(self.local)
        old = recipe_dir / "adapter"
        old.mkdir()
        for name in ("adapter_config.json", "chat_template.jinja", "train_manifest.json"):
            (old / name).write_text("{}")
        (old / "adapter_model.safetensors").write_bytes(b"x")
        files, skipped = S._upload_files(recipe_dir)
        self.assertFalse([f["rel"] for f in files if f["rel"].startswith("adapter/")])
        self.assertTrue(any(x.startswith("adapter/ (an adapter from an earlier run") for x in skipped), skipped)
        self.assertTrue(any(f["rel"] == "data/train.jsonl" for f in files))

    def test_linked_folders_into_private_places_are_never_walked(self):
        home = self.tmp / "local home"
        (home / ".ssh").mkdir(parents=True)
        (home / ".ssh" / "id_ed25519").write_text("-----BEGIN OPENSSH PRIVATE KEY----- SECRET-KEY")
        (home / ".periscope").mkdir()
        (home / ".periscope" / "credentials.json").write_text('{"together": "SECRET-CRED"}')
        (home / ".config" / "tool").mkdir(parents=True)
        (home / ".config" / "tool" / "settings.json").write_text("SECRET-CONFIG")
        (home / "Documents").mkdir()
        (home / "Documents" / "notes.txt").write_text("SECRET-DOCS")
        shared = self.tmp / "exports" / "shared"
        shared.mkdir(parents=True)
        (shared / "a.jsonl").write_text("{}\n")
        (shared / "deeper-keys").symlink_to(home / ".ssh")
        recipe_dir = make_recipe(self.local)
        data = recipe_dir / "data"
        (data / "keys").symlink_to(home / ".ssh")
        (data / "myhome").symlink_to(home)
        (data / "cfg").symlink_to(home / ".periscope")
        (data / "tool").symlink_to(home / ".config" / "tool")
        (data / "up").symlink_to(recipe_dir.parent)
        (data / "etc").symlink_to("/etc")
        (data / "shared").symlink_to(shared)
        (data / "hostname").symlink_to("/etc/hostname")
        for name, text in ((".env", "HF_TOKEN=x"), ("credentials.json", "{}"), ("id_rsa", "KEY"),
                           ("server.pem", "PEM"), (".netrc", "machine x")):
            (recipe_dir / name).write_text(text)
        with mock.patch.dict(os.environ, {"HOME": str(home)}):
            p = self.provider(setup="")
            plan = p.plan({}, recipe_dir, {})
            self.assertTrue(plan["supported"], plan["why"])
            rels = sorted(u["rel"] for u in plan["uploads"])
            self.assertEqual(rels, ["data/shared/a.jsonl", "data/train.jsonl", "requirements-spark.txt",
                                    "train_lora.py"])
            skipped = " ".join(plan["notes"])
            for why in ("data/keys/ (a link into ~/.ssh", "data/cfg/ (a link into ~/.periscope",
                        "data/myhome/ (a link to your home folder", "data/up/ (a link to your home folder, the root "
                        "folder or a folder holding the recipe", "data/tool/ (a link into a hidden folder of your "
                        "home (~/.config)", "data/etc/ (a link into /etc", "data/hostname (a link into /etc",
                        "data/shared/deeper-keys/ (a link into ~/.ssh", ".env (a hidden file", "credentials.json "
                        "(its name looks like a key", "id_rsa (its name looks like a key", "server.pem (its name",
                        ".netrc (a hidden file"):
                self.assertIn(why, skipped)
            what = [u for u in plan["uploads"] if u["rel"] == "data/shared/a.jsonl"][0]["what"]
            self.assertIn("(the contents of", what)
            job = p.submit(recipe_dir, plan, {}, {})
            self.jobs.append(job)
        on_box = "".join(f.read_text(errors="replace") for f in Path(job["remote"]["dir"]).rglob("*") if f.is_file())
        for secret in ("SECRET-KEY", "SECRET-CRED", "SECRET-CONFIG", "SECRET-DOCS"):
            self.assertNotIn(secret, on_box)
        self.assertEqual(sorted(job["remote"]["files_sent"]), rels)

    def test_an_existing_folder_with_files_is_never_used_or_deleted(self):
        recipe_dir = make_recipe(self.local)
        busy = self.box.home / "periscope-jobs" / "glm-cache"
        (busy / "hub").mkdir(parents=True)
        (busy / "hub" / "model-00001-of-00099.safetensors").write_bytes(b"w" * 10)
        (busy / "notes.txt").write_text("mine")
        p = self.provider(setup="", remote_dir="~/periscope-jobs/glm-cache")
        plan = p.plan({}, recipe_dir, {})
        n_rsync = len(self.box.rsync_flags)
        with self.assertRaises(SSHError) as cm:
            p.submit(recipe_dir, plan, {}, {})
        self.assertIn("isn't empty", str(cm.exception))
        self.assertEqual(len(self.box.rsync_flags), n_rsync, "nothing was copied")
        self.assertEqual((busy / "notes.txt").read_text(), "mine")
        self.assertTrue((busy / "hub" / "model-00001-of-00099.safetensors").is_file())
        self.assertFalse((busy / ".periscope-job").exists())
        # forget on a record pointing at it refuses too: no marker naming the job
        res = p.forget({"provider": "ssh", "job_id": "glm-cache", "remote": {"host": "gpu-box.example",
                                                                              "dir": str(busy)}}, {})
        self.assertEqual(res["deleted"], [])
        self.assertIn("no .periscope-job marker", res["note"])
        self.assertTrue((busy / "notes.txt").is_file())
        # a folder whose marker names another job is refused the same way
        (busy / ".periscope-job").write_text("another-job\n")
        res = p.forget({"provider": "ssh", "job_id": "glm-cache", "remote": {"host": "gpu-box.example",
                                                                              "dir": str(busy)}}, {})
        self.assertEqual(res["deleted"], [])
        self.assertTrue((busy / "notes.txt").is_file())
        # an empty folder the user made is fine, and becomes the job's (marker inside)
        empty = self.box.home / "periscope-jobs" / "made-by-me"
        empty.mkdir()
        job = self.submit(self.provider(setup="", remote_dir=str(empty)), recipe_dir)
        self.assertEqual(Path(job["remote"]["dir"]), empty.resolve())
        self.assertEqual((empty / ".periscope-job").read_text().strip(), job["job_id"])
        # a symlinked remote_dir is refused
        (self.box.home / "periscope-jobs" / "link").symlink_to(self.tmp)
        with self.assertRaises(SSHError) as cm:
            p.submit(recipe_dir, plan, {}, {"remote_dir": "~/periscope-jobs/link"})
        self.assertIn("symbolic link", str(cm.exception))

    def test_failed_copy_deletes_only_the_new_folder(self):
        self.box.fail_rsync = True
        recipe_dir = make_recipe(self.local)
        keep = self.box.home / "periscope-jobs" / "other-job"
        keep.mkdir(parents=True)
        (keep / "data.txt").write_text("other")
        p = self.provider()
        with self.assertRaises(SSHError) as cm:
            p.submit(recipe_dir, p.plan({}, recipe_dir, {}), {}, {})
        self.assertIn("was deleted from the box", str(cm.exception))
        self.assertEqual(sorted(x.name for x in (self.box.home / "periscope-jobs").iterdir()), ["other-job"])
        self.assertEqual((keep / "data.txt").read_text(), "other")

    def test_fetch_takes_the_final_adapter_not_its_checkpoint_folders(self):
        recipe_dir = make_recipe(self.local)
        p = self.provider(setup="", env={"FAKE_MODE": "hf"})
        job = self.submit(p, recipe_dir)
        (Path(job["remote"]["dir"]) / "go").write_text("")
        self.assertEqual(wait_state(p, job, ("succeeded", "failed"))["state"], "succeeded")
        dest = self.local / "results"
        got = p.fetch(job, {}, dest)
        self.assertEqual(got["adapter_dir"], str(dest / "out"))
        self.assertEqual(sorted(got["files"]), ["exit_code", "out/README.md", "out/adapter_config.json",
                                                "out/adapter_model.safetensors", "out/train_manifest.json",
                                                "out/training_args.bin", "train.log"])
        self.assertFalse(any("checkpoint" in f or "optimizer" in f for f in got["files"]))
        self.assertIn("2 intermediate checkpoint folder(s) left on the box", got["note"])
        self.assertIn("out/checkpoint-1000", got["note"])
        self.assertEqual(got["target_modules"], ["q_proj", "v_proj"])
        back = [f for f in self.box.rsync_flags if "--no-links" in f]
        self.assertTrue(back and all("-a" not in f and "-l" not in f and "-r" not in f for f in back), back)

    def test_fetch_never_brings_back_links(self):
        secret = self.local / "local home" / ".periscope" / "credentials.json"
        secret.parent.mkdir(parents=True)
        secret.write_text(json.dumps({"target_modules": ["SECRET_FROM_LOCAL_DISK"]}))
        recipe_dir = make_recipe(self.local)
        p = self.provider(setup="", env={"FAKE_LINK_TARGET": str(secret)})
        job = self.submit(p, recipe_dir)
        (Path(job["remote"]["dir"]) / "go").write_text("")
        self.assertEqual(wait_state(p, job, ("succeeded", "failed"))["state"], "succeeded")
        dest = self.local / "results"
        got = p.fetch(job, {}, dest)
        self.assertEqual(got["adapter_dir"], str(dest / "adapter"))
        self.assertEqual(got["target_modules"], ["q_proj", "v_proj"])
        self.assertEqual([x for x in dest.rglob("*") if x.is_symlink()], [])
        self.assertFalse((dest / "planted").exists())
        self.assertIn("links on the box not copied", got["note"])
        self.assertNotIn("SECRET_FROM_LOCAL_DISK", json.dumps(got))
        # the adapter_config.json itself a link: no adapter is taken, nothing is read through it
        job = self.submit(self.provider(setup="", env={"FAKE_LINK_TARGET": str(secret), "FAKE_LINK_CONFIG": "1"}),
                          recipe_dir)
        (Path(job["remote"]["dir"]) / "go").write_text("")
        self.assertEqual(wait_state(p, job, ("succeeded", "failed"))["state"], "succeeded")
        got = p.fetch(job, {}, self.local / "results2")
        self.assertNotEqual(got["adapter_dir"], str(self.local / "results2" / "adapter"))
        self.assertEqual(got["adapter_dir"], str(self.local / "results2" / "out" / "checkpoint-2"),
                         "the only regular adapter left is the checkpoint")
        self.assertEqual(got["target_modules"], ["q_proj", "v_proj"])
        self.assertNotIn("SECRET_FROM_LOCAL_DISK", json.dumps(got))
        self.assertEqual([x for x in (self.local / "results2").rglob("*") if x.is_symlink()], [])
        # a link that is already in the results folder is removed before anything is read
        dest3 = self.local / "results3"
        (dest3 / "adapter").mkdir(parents=True)
        (dest3 / "adapter" / "stale").symlink_to(secret)
        job = self.submit(self.provider(setup=""), recipe_dir)
        (Path(job["remote"]["dir"]) / "go").write_text("")
        wait_state(p, job, ("succeeded", "failed"))
        got = p.fetch(job, {}, dest3)
        self.assertFalse((dest3 / "adapter" / "stale").is_symlink())
        self.assertIn("removed 1 link(s)", got["note"])

    def test_setup_syntax_error_is_caught_before_sending_and_logged_if_forced(self):
        recipe_dir = make_recipe(self.local)
        for setup in ("pip install 'peft", "pip install peft )"):
            with self.subTest(setup=setup):
                p = self.provider(setup=setup)
                plan = p.plan({}, recipe_dir, {})
                self.assertFalse(plan["supported"])
                self.assertIn("syntax error", plan["why"])
                with self.assertRaises(SSHError):
                    p.submit(recipe_dir, plan, {}, {})
        self.assertFalse((self.box.home / "periscope-jobs").exists(), "nothing was sent")
        # forced past the check, the box logs bash's own message and the job fails in setup (not "process gone")
        p = self.provider(setup="pip install 'peft", force=True)
        job = p.submit(recipe_dir, p.plan({}, recipe_dir, {}), {}, {})
        self.jobs.append(job)
        st = wait_state(p, job, ("succeeded", "failed"))
        self.assertEqual(st["state"], "failed")
        self.assertIn("setup (before training started) failed with exit code 2", st["message"])
        self.assertIn("unexpected EOF", st["message"])
        self.assertNotIn("left no exit code", st["message"])

    def test_setup_is_sourced_so_what_it_sets_carries_into_training(self):
        recipe_dir = make_recipe(self.local)
        p = self.provider(setup="export FAKE_NOTE=from-setup\ncd /")
        job = self.submit(p, recipe_dir)
        (Path(job["remote"]["dir"]) / "go").write_text("")
        st = wait_state(p, job, ("succeeded", "failed"))
        self.assertEqual(st["state"], "succeeded", st)
        log = p.logs(job, {})
        self.assertIn("NOTE=from-setup", log)
        self.assertIn("CWD=" + job["remote"]["dir"], log, "training runs in the job folder even if setup moved")

    def test_cancel_while_starting_stops_the_launcher(self):
        recipe_dir = make_recipe(self.local)
        with open(self.box.home / ".bash_profile", "a") as f:
            f.write("sleep 2\n")                 # a slow login profile (conda init, say)
        p = self.provider(setup="", probe=False)
        with mock.patch.object(sshmod, "START_WAIT_S", 0.3):
            job = self.submit(p, recipe_dir)
        self.assertEqual(job["remote"]["pid"], job["remote"]["launcher_pid"])
        self.assertEqual(p.status(job, {})["state"], "queued")
        res = p.cancel(job, {})
        self.assertTrue(res["cancelled"], res)
        self.assertEqual(res["state"], "cancelled")
        self.assertIn("still starting", res["message"])
        time.sleep(2.5)
        self.assertFalse(pid_alive(job["remote"]["launcher_pid"]))
        self.assertEqual(p.status(job, {})["state"], "cancelled")
        self.assertNotIn("ARGS=", p.logs(job, {}))

    def test_cancel_before_any_process_leaves_a_marker_the_run_obeys(self):
        recipe_dir = make_recipe(self.local)
        with open(self.box.home / ".bash_profile", "a") as f:
            f.write("sleep 1.5\n")
        p = self.provider(setup="", probe=False)
        with mock.patch.object(sshmod, "START_WAIT_S", 0.3):
            job = self.submit(p, recipe_dir)
        blind = {**job, "remote": {k: v for k, v in job["remote"].items() if k not in ("pid", "launcher_pid")}}
        res = p.cancel(blind, {})
        self.assertTrue(res["cancelled"], res)
        self.assertIn("marker", res["message"])
        d = Path(job["remote"]["dir"])
        end = time.time() + 15
        while not (d / "exit_code").exists() and time.time() < end:
            time.sleep(0.1)
        self.assertEqual((d / "exit_code").read_text().strip(), "130")
        self.assertEqual(p.status(job, {})["state"], "cancelled")
        log = p.logs(job, {})
        self.assertIn("cancelled before setup", log)
        self.assertNotIn("ARGS=", log)

    def test_a_reused_pid_is_not_taken_for_the_job(self):
        d = self.box.home / "periscope-jobs" / "reused"
        d.mkdir(parents=True)
        (d / ".periscope-job").write_text("reused\n")
        other = subprocess.Popen(["sleep", "300"], start_new_session=True)   # an unrelated daemon after a restart
        self.addCleanup(other.wait)
        self.addCleanup(other.kill)
        (d / "pid").write_text(str(other.pid))
        job = {"provider": "ssh", "job_id": "reused", "remote": {"host": "gpu-box.example", "dir": str(d)}}
        p = self.provider()
        st = p.status(job, {})
        self.assertEqual(st["state"], "failed", st)
        self.assertIn("left no exit code", st["message"])
        res = p.cancel(job, {})
        self.assertFalse(res["cancelled"], res)
        self.assertIsNone(other.poll(), "the unrelated process was not signalled")
        res = p.forget(job, {})
        self.assertEqual(len(res["deleted"]), 1, res)
        self.assertIsNone(other.poll())

    def test_ours_refuses_pid_one_garbage_and_strangers(self):
        fn = sshmod._ours("job-1")
        script = fn + '\nfor p in 1 0 abc "" 99999999999999999999 "$$"; do if ours "$p"; then echo "$p=yes"; ' \
                      'else echo "$p=no"; fi; done'
        out = subprocess.run(["bash", "-c", script], capture_output=True, text=True,
                             env={"PATH": os.environ["PATH"]}).stdout
        self.assertNotIn("=yes", out, out)
        out = subprocess.run(["bash", "-c", fn + '\nif ours "$$"; then echo me=yes; fi'], capture_output=True,
                             text=True, env={"PATH": os.environ["PATH"], "PERISCOPE_JOB": "job-1"}).stdout
        self.assertIn("me=yes", out)

    def test_hostile_job_record_never_reaches_ssh(self):
        d = self.box.home / "periscope-jobs" / "j1"
        d.mkdir(parents=True)
        (d / ".periscope-job").write_text("j1\n")
        p = self.provider()
        for opts in ({"ForwardX11": "yes", "XAuthLocation": str(self.tmp / "x;touch PWNED;")},
                     {"SetEnv": "HF_TOKEN=hf_abcdefghijklmnop"}, {"ProxyCommand": "touch PWNED"},
                     {"LocalForward": "8080 localhost:80"}):
            with self.subTest(opts=list(opts)):
                job = {"provider": "ssh", "job_id": "j1",
                       "remote": {"host": "gpu-box.example", "dir": str(d), "ssh_options": opts}}
                n = len(self.box.calls)
                for call in (lambda: p.status(job, {}), lambda: p.logs(job, {}), lambda: p.cancel(job, {}),
                             lambda: p.fetch(job, {}, self.local / "r")):
                    with self.assertRaises(ValueError) as cm:
                        call()
                    self.assertNotIn("hf_abcdefghijklmnop", str(cm.exception))
                res = p.forget(job, {})
                self.assertEqual(res["deleted"], [])
                self.assertNotIn("hf_abcdefghijklmnop", json.dumps(res))
                self.assertEqual(len(self.box.calls), n, "no ssh command was run")
        self.assertTrue(d.is_dir())
        self.assertEqual(list(self.tmp.rglob("PWNED*")), [])

    def test_safe_ssh_defaults_come_before_your_options(self):
        conn = sshmod._Conn.from_options({"host": "box", "ssh_options": {
            "ProxyJump": "me@bastion.example:2222", "ServerAliveInterval": "30", "Compression": "yes",
            "UserKnownHostsFile": "/tmp/periscope/known_hosts", "HostKeyAlias": "my-box", "Ciphers": "+aes256-ctr",
            "IPQoS": "lowdelay throughput", "AddressFamily": "inet"}})
        a = conn.ssh_options()
        pairs = [a[i + 1] for i in range(len(a) - 1) if a[i] == "-o"]
        for safe in ("ForwardX11=no", "ForwardAgent=no", "ClearAllForwardings=yes", "PermitLocalCommand=no",
                     "BatchMode=yes"):
            self.assertIn(safe, pairs)
            self.assertLess(pairs.index(safe), pairs.index("ProxyJump=me@bastion.example:2222"))
        self.assertIn("ServerAliveInterval=30", pairs)
        self.assertNotIn("ServerAliveInterval=15", pairs, "your value replaces Periscope's default")
        self.assertEqual(sorted(conn.record()["ssh_options"]), ["AddressFamily", "Ciphers", "Compression",
                                                                "HostKeyAlias", "IPQoS", "ProxyJump",
                                                                "ServerAliveInterval", "UserKnownHostsFile"])
        self.assertIn("ProxyJump", sshmod.ALLOWED_SSH_OPTIONS)
        self.assertNotIn("XAuthLocation", sshmod.ALLOWED_SSH_OPTIONS)


class RecipeArgsTest(Base):
    def recipe(self, train: str) -> tuple[Path, dict]:
        recipe_dir = make_recipe(self.local, name=f"r{len(list(self.local.iterdir()))}-qwen4")
        data = json.loads((recipe_dir / "recipe.json").read_text())
        data["commands"] = {"train": train}
        (recipe_dir / "recipe.json").write_text(json.dumps(data))
        return recipe_dir, data

    def test_the_recipes_own_train_command_comes_first_then_train_args(self):
        recipe_dir, recipe = self.recipe("python train_lora.py --base Qwen/Qwen4-35B-A3B --engine peft "
                                         "--data data/train.jsonl --out adapter --r 16 --bf16")
        p = self.provider(probe=False, python="python3")
        plan = p.plan(recipe, recipe_dir, {"train_args": "--max-steps 5"})
        self.assertTrue(plan["supported"], plan["why"])
        self.assertEqual(plan["train_command"], "python3 train_lora.py --base Qwen/Qwen4-35B-A3B --engine peft "
                                                "--data data/train.jsonl --out adapter --r 16 --bf16 --max-steps 5")
        plan = p.plan(recipe, recipe_dir, {"train_args": "--data data/x.jsonl", "recipe_args": False})
        self.assertEqual(plan["train_command"], "python3 train_lora.py --data data/x.jsonl")
        # the args really reach train_lora.py on the box
        job = self.submit(self.provider(setup=""), recipe_dir, {"train_args": ["--max-steps", "5"]})
        (Path(job["remote"]["dir"]) / "go").write_text("")
        wait_state(self.provider(), job, ("succeeded", "failed"))
        self.assertIn('ARGS=["--base", "Qwen/Qwen4-35B-A3B", "--engine", "peft", "--data", "data/train.jsonl", '
                      '"--out", "adapter", "--r", "16", "--bf16", "--max-steps", "5"]', self.provider().logs(job, {}))

    def test_a_recipe_without_a_base_model_is_unsupported_unless_train_args_give_one(self):
        recipe_dir, recipe = self.recipe("python train_lora.py --base BASE_HF_DIR --data data/train.jsonl "
                                         "--out adapter")
        p = self.provider(probe=False)
        plan = p.plan(recipe, recipe_dir, {})
        self.assertFalse(plan["supported"])
        self.assertIn("BASE_HF_DIR", plan["why"])
        plan = p.plan(recipe, recipe_dir, {"train_args": "--base zai-org/GLM-5.3-Flash"})
        self.assertTrue(plan["supported"], plan["why"])
        recipe_dir, recipe = self.recipe("python train_lora.py --base /home/me/models/qwen4 --data d --out adapter")
        plan = p.plan(recipe, recipe_dir, {})
        self.assertTrue(any("must exist on the box" in n for n in plan["notes"]), plan["notes"])

    def test_a_token_in_the_recipes_command_is_refused(self):
        recipe_dir, recipe = self.recipe("python train_lora.py --base x/y --hub-token hf_abcdefghijklmnopqrst")
        with self.assertRaises(ValueError) as cm:
            self.provider(probe=False).plan(recipe, recipe_dir, {})
        self.assertNotIn("hf_abcdefghijklmnopqrst", str(cm.exception))


class SecretScreeningTest(Base):
    TOKEN = "hf_abcdefghijklmnopqrstuvwxyz"
    HEX = "0123456789abcdef0123456789abcdef01234567"

    def test_credentials_are_refused_everywhere_without_being_echoed(self):
        recipe_dir = make_recipe(self.local)
        cases = [
            {"ssh_options": {"SetEnv": f"HF_TOKEN={self.TOKEN}"}},
            {"ssh_options": {"HostKeyAlias": self.TOKEN}},
            {"setup": f"export WANDB_API_KEY={self.HEX}; pip install peft"},
            {"setup": "export TOGETHER_API_KEY=tgp_v1_abcdefghijklmnop && pip install x"},
            {"setup": "pip install tgp_v1_abcdefghijklmnop"},
            {"setup": f"pip install git+https://me:{self.HEX}@git.example/x.git"},
            {"setup": f"huggingface-cli login --token {self.HEX}"},
            {"train_args": f"--wandb-api-key {self.HEX}"},
            {"train_args": f"--hub-token={self.HEX}"},
            {"train_args": "--password hunter2-long"},
            {"train_args": f"--hub-token {self.TOKEN} --note 'it"},          # unbalanced quote: never echoed
            {"launcher": f"accelerate launch --token {self.HEX}"},
            {"env": {"HF_TOKEN": "x"}}, {"env": {"NOTE": self.TOKEN}},
        ]
        for opts in cases:
            with self.subTest(opts=list(opts)):
                p = self.provider(probe=False)
                with self.assertRaises(ValueError) as cm:
                    res = p.plan({}, recipe_dir, opts)
                    if not res["supported"]:                 # ssh_options refusals make the plan unsupported
                        raise ValueError(res["why"])
                msg = str(cm.exception)
                for value in (self.TOKEN, self.HEX, "tgp_v1_abcdefghijklmnop", "hunter2-long"):
                    self.assertNotIn(value, msg)
                self.assertTrue("credential" in msg or "never passes it" in msg, msg)
        self.assertFalse((self.box.home / "periscope-jobs").exists(), "nothing was sent")
        self.assertFalse(any(self.TOKEN in " ".join(c) or self.HEX in " ".join(c) for c in self.box.calls))

    def test_references_switches_and_paths_are_fine(self):
        recipe_dir = make_recipe(self.local)
        ok = [{"setup": 'export HF_TOKEN="$(cat /secrets/hf)"; huggingface-cli login --token "$HF_TOKEN"'},
              {"train_args": "--use_auth_token True --key-file /root/keys/sa.json --tokenizer ./tok"},
              {"train_args": "--max-seq 1024 --private-repo yes"},
              {"setup": "pip install git+https://github.com/huggingface/peft@0123456789abcdef0123"},
              {"env": {"TOKENIZERS_PARALLELISM": "false", "AUTHOR": "me"}}]
        for opts in ok:
            with self.subTest(opts=opts):
                plan = self.provider(probe=False).plan({}, recipe_dir, opts)
                self.assertTrue(plan["supported"], plan["why"])

    def test_a_split_error_names_no_value(self):
        with self.assertRaises(ValueError) as cm:
            sshmod._tokens("--note 'it", "train_args")
        self.assertIn("quotes don't balance", str(cm.exception))
        self.assertNotIn("--note", str(cm.exception))


try:
    from periscope.packs import cloud_train as ct  # noqa: E402
except Exception:  # noqa: BLE001 — the core may be mid-edit in another checkout; these tests then skip
    ct = None


@unittest.skipUnless(ct is not None and hasattr(ct, "submit_job"), "cloud_train isn't importable")
class CoreIntegrationTest(Base):
    """The provider driven through cloud_train: consent, the uploads ledger, job records, fetch and forget."""

    def setUp(self):
        super().setUp()
        patcher = mock.patch.dict(os.environ, {"PERISCOPE_DATA": str(self.tmp / "periscope data")})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_plan_consent_submit_fetch_forget(self):
        recipe_dir = make_recipe(self.local, private=True)
        p = self.provider(setup="")
        plan = ct.plan_job(recipe_dir, "ssh", {}, instance=p)
        self.assertTrue(plan["supported"], plan["why"])
        consent = plan["consent"]
        self.assertTrue(consent["private_data"])
        self.assertEqual(sorted(u["path"] for u in consent["uploads"]),
                         sorted(u["rel"] for u in plan["uploads"]))
        self.assertTrue(all(len(u["sha256"]) == 64 for u in consent["uploads"]))
        self.assertIn("root@gpu-box.example:~/periscope-jobs/", consent["text"])
        self.assertIn("until you run forget", consent["text"])

        with self.assertRaises(ct.ConsentError):         # book text needs the second yes
            ct.submit_job(recipe_dir, "ssh", {}, ct.consent_for(plan, uploads_ok=True), instance=p)
        self.assertFalse((self.box.home / "periscope-jobs").exists(), "nothing was sent")

        rec = ct.submit_job(recipe_dir, "ssh", {}, ct.consent_for(plan, uploads_ok=True, private_data_ok=True),
                            instance=p)
        self.jobs.append(rec)
        ledger = ct.read_ledger(recipe_dir)["uploads"]
        self.assertEqual(ledger[-1]["status"], "submitted")
        self.assertEqual(ledger[-1]["job_id"], rec["job_id"])
        self.assertEqual(sorted(f["path"] for f in ledger[-1]["files"]), sorted(rec["remote"]["files_sent"]))

        d = Path(rec["remote"]["dir"])
        self.assertEqual(ct.job_status(rec, instance=p)["state"] in ("queued", "running"), True)
        (d / "go").write_text("")
        end = time.time() + 30
        while ct.job_status(rec, instance=p)["state"] not in ("succeeded", "failed") and time.time() < end:
            time.sleep(0.1)
        self.assertEqual(ct.job_status(rec, instance=p)["state"], "succeeded")
        self.assertIn("ARGS=", ct.job_logs(rec, instance=p))

        got = ct.fetch_job(rec, instance=p)
        self.assertEqual(Path(got["adapter_dir"]), ct.results_dir(rec) / "adapter")
        self.assertEqual(got["target_modules"], ["q_proj", "v_proj"])
        self.assertTrue(got["next_steps"])

        res = ct.forget_job(rec, instance=p)
        self.assertEqual(len(res["deleted"]), 1, res)
        self.assertFalse(d.exists())

    def test_consent_is_bound_to_the_machine(self):
        """A yes given for one machine must not cover another: the ssh plan names the machine in every upload's
        "to" (and in "destination"), and cloud_train's consent check compares them."""
        recipe_dir = make_recipe(self.local, private=True)
        p = self.provider(setup="", host="my-own-spark.lan", user="me")
        plan = ct.plan_job(recipe_dir, "ssh", {}, instance=p)
        other = p.plan(json.loads((recipe_dir / "recipe.json").read_text()), recipe_dir,
                       {"host": "rented-box.example", "user": "root"})
        self.assertEqual(plan["destination"], "me@my-own-spark.lan:~/periscope-jobs/godot-qwen4-<UTC time of submit>")
        self.assertTrue(other["destination"].startswith("root@rented-box.example:"))
        self.assertTrue(all(u["to"].startswith("root@rented-box.example:") for u in other["uploads"]))
        consent = ct.consent_for(plan, uploads_ok=True, private_data_ok=True)
        with self.assertRaises(ct.ConsentError) as cm:
            ct.submit_job(recipe_dir, "ssh", {"host": "rented-box.example", "user": "root"}, consent, instance=p)
        self.assertIn("Nothing was sent", str(cm.exception))
        self.assertIn("destination changed", str(cm.exception))
        self.assertFalse((self.box.home / "periscope-jobs").exists())
        self.assertEqual(ct.read_ledger(recipe_dir)["uploads"], [])

    def test_secret_settings_stop_at_plan_so_no_consent_or_ledger_is_made(self):
        recipe_dir = make_recipe(self.local, private=True)
        p = self.provider(setup="")
        token = "hf_abcdefghijklmnopqrstuvwxyz0123"
        for opts in ({"env": {"HF_TOKEN": token}}, {"train_args": f"--hub-token {token} --note 'it"},
                     {"setup": f"export WANDB_API_KEY={token}"}):
            with self.subTest(opts=list(opts)):
                with self.assertRaises(ct.CloudError) as cm:
                    ct.plan_job(recipe_dir, "ssh", opts, instance=p)
                self.assertNotIn(token, str(cm.exception))
                with self.assertRaises(ct.CloudError) as cm:
                    ct.submit_job(recipe_dir, "ssh", opts, {"provider": "ssh", "uploads_ok": True,
                                                            "private_data_ok": True}, instance=p)
                self.assertNotIn(token, str(cm.exception))
        self.assertEqual(ct.read_ledger(recipe_dir)["uploads"], [], "no ledger entry: nothing was ever sent")
        self.assertFalse((self.box.home / "periscope-jobs").exists())

    def test_hostile_record_from_a_shared_folder_runs_nothing(self):
        recipe_dir = make_recipe(self.local)
        d = self.box.home / "periscope-jobs" / "j1"
        d.mkdir(parents=True)
        (d / ".periscope-job").write_text("j1\n")
        rec_path = recipe_dir / "cloud" / "jobs" / "ssh-j1.json"
        rec = {"format": "periscope-cloud-job/1", "provider": "ssh", "job_id": "j1", "recipe_dir": str(recipe_dir),
               "record_path": str(rec_path),
               "remote": {"host": "gpu-box.example", "dir": str(d),
                          "ssh_options": {"ForwardX11": "yes",
                                          "XAuthLocation": f"{recipe_dir}/x;touch${{IFS}}PWNED_BY_XAUTH;"}}}
        if hasattr(ct, "FORMAT_JOB"):
            rec["format"] = ct.FORMAT_JOB
        rec_path.write_text(json.dumps(rec))
        n = len(self.box.calls)
        with mock.patch.dict(os.environ, {"DISPLAY": ":0"}):
            for call in (ct.job_status, ct.job_logs, ct.cancel_job):
                with self.assertRaises(ct.CloudError):
                    call(str(rec_path), instance=self.provider())
        self.assertEqual(len(self.box.calls), n)
        self.assertEqual(list(self.tmp.rglob("PWNED*")) + list(Path.cwd().glob("PWNED*")), [])


def _real_tools() -> dict | None:
    """ssh, sshd, rsync and ssh-keygen when RealSSHTest was asked for (PERISCOPE_TEST_REAL_SSH=1) and all are here."""
    if os.environ.get("PERISCOPE_TEST_REAL_SSH") != "1":
        return None
    found = {b: shutil.which(b) for b in ("ssh", "rsync", "ssh-keygen", "sshd")}
    if not found["sshd"] and os.path.exists("/usr/sbin/sshd"):
        found["sshd"] = "/usr/sbin/sshd"
    return found if all(found.values()) else None


@unittest.skipUnless(_real_tools(), "opt-in: set PERISCOPE_TEST_REAL_SSH=1 with ssh, sshd, rsync and ssh-keygen on PATH")
class RealSSHTest(unittest.TestCase):
    """The provider against a real OpenSSH sshd on 127.0.0.1 (this machine plays the box) with the real ssh client and
    rsync: link handling, checkpoint layout, planted links, hostile options and folders, as the review found them."""

    @classmethod
    def setUpClass(cls):
        import getpass
        import socket
        tools = _real_tools()
        if os.geteuid() == 0:
            import pwd
            try:
                pwd.getpwnam("sshd")
            except KeyError:
                raise unittest.SkipTest("sshd run as root needs its privilege separation user 'sshd'") from None
            if not os.path.isdir("/run/sshd"):
                raise unittest.SkipTest("sshd run as root needs its privilege separation folder /run/sshd")
        cls.tmp = Path(tempfile.mkdtemp(prefix="periscope-real-ssh-"))
        srv = cls.tmp / "sshd"
        srv.mkdir()
        for k in ("host_key", "client_key"):
            subprocess.run([tools["ssh-keygen"], "-q", "-t", "ed25519", "-N", "", "-f", str(srv / k)], check=True)
        (srv / "authorized_keys").write_text((srv / "client_key.pub").read_text())
        keys = cls.tmp / "keys dir 'q'"                        # the key path the provider gets holds a space
        keys.mkdir()
        shutil.copy(srv / "client_key", keys / "id key")
        os.chmod(keys / "id key", 0o600)
        fakebin = cls.tmp / "fakebin"
        fakebin.mkdir()
        (fakebin / "nvidia-smi").write_text("#!/bin/sh\necho 'NVIDIA H200, 143771 MiB'\n")
        (fakebin / "nvidia-smi").chmod(0o755)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            cls.port = s.getsockname()[1]
        env_line = f"PATH={fakebin}:{os.environ.get('PATH', '/usr/bin:/bin')}"
        if os.environ.get("LD_LIBRARY_PATH"):
            env_line += f" LD_LIBRARY_PATH={os.environ['LD_LIBRARY_PATH']}"
        (srv / "sshd_config").write_text(
            f"Port {cls.port}\nListenAddress 127.0.0.1\nHostKey {srv / 'host_key'}\n"
            f"AuthorizedKeysFile {srv / 'authorized_keys'}\nPidFile {srv / 'sshd.pid'}\nPermitRootLogin yes\n"
            f"PasswordAuthentication no\nKbdInteractiveAuthentication no\nUsePAM no\nStrictModes no\n"
            f"SetEnv {env_line}\n")
        cls.log = open(srv / "sshd.log", "w")
        cls.sshd = subprocess.Popen([tools["sshd"], "-D", "-e", "-f", str(srv / "sshd_config")],
                                    stdout=cls.log, stderr=cls.log)
        end = time.time() + 10
        while time.time() < end:
            if cls.sshd.poll() is not None:
                raise RuntimeError("sshd didn't start: " + (srv / "sshd.log").read_text()[-500:])
            try:
                socket.create_connection(("127.0.0.1", cls.port), timeout=0.5).close()
                break
            except OSError:
                time.sleep(0.1)
        cls.cfg = dict(host="127.0.0.1", port=cls.port, user=getpass.getuser(), identity_file=str(keys / "id key"),
                       ssh_options={"UserKnownHostsFile": str(srv / "known_hosts")}, python=sys.executable,
                       setup="")

    @classmethod
    def tearDownClass(cls):
        cls.sshd.terminate()
        cls.sshd.wait(10)
        cls.log.close()
        shutil.rmtree(cls.tmp, True)

    def setUp(self):
        self.work = Path(tempfile.mkdtemp(prefix="real case ", dir=self.tmp))
        self.jobs_root = self.work / "box" / "periscope-jobs"
        self.jobs_root.mkdir(parents=True)

    def test_check_sees_the_box(self):
        res = SSHProvider(**self.cfg).check({})
        self.assertTrue(res["ok"], res["problems"])
        self.assertEqual(res["machine"]["gpus"][0]["name"], "NVIDIA H200")

    def test_full_cycle_with_links_checkpoints_and_planted_links(self):
        home = self.work / "local home"
        (home / ".ssh").mkdir(parents=True)
        (home / ".ssh" / "id_ed25519").write_text("SECRET-PRIVATE-KEY")
        secret = home / ".periscope" / "credentials.json"
        secret.parent.mkdir()
        secret.write_text(json.dumps({"target_modules": ["SECRET_FROM_LOCAL_DISK"]}))
        outside = self.work / "outside data" / "extra.jsonl"
        outside.parent.mkdir()
        outside.write_text('{"messages": []}\n')
        recipe_dir = make_recipe(self.work, name="real-recipe")
        (recipe_dir / "data" / "extra.jsonl").symlink_to(outside)
        (recipe_dir / "data" / "keys").symlink_to(home / ".ssh")
        (recipe_dir / "data" / "myhome").symlink_to(home)
        opts = {"remote_dir": str(self.jobs_root / "job 'q' $(touch PWNED)"),
                "env": {"FAKE_MODE": "hf", "FAKE_LINK_TARGET": str(secret)}}
        with mock.patch.dict(os.environ, {"HOME": str(home), "DISPLAY": ":0"}):
            p = SSHProvider(**self.cfg)
            plan = p.plan(json.loads((recipe_dir / "recipe.json").read_text()), recipe_dir, opts)
            self.assertTrue(plan["supported"], plan["why"])
            self.assertNotIn("data/keys/id_ed25519", [u["rel"] for u in plan["uploads"]])
            job = p.submit(recipe_dir, plan, {}, opts)
        try:
            d = Path(job["remote"]["dir"])
            self.assertFalse((d / "data" / "extra.jsonl").is_symlink())
            self.assertEqual((d / "data" / "extra.jsonl").read_text(), '{"messages": []}\n')
            self.assertFalse((d / "data" / "keys").exists())
            self.assertFalse((d / "data" / "myhome").exists())
            st = wait_state(p, job, ("running", "failed", "succeeded"))
            self.assertEqual(st["state"], "running", st)
            (d / "go").write_text("")
            st = wait_state(p, job, ("succeeded", "failed"), timeout=60)
            self.assertEqual(st["state"], "succeeded", st)
            dest = recipe_dir / "cloud" / "results" / f"ssh-{job['job_id']}"
            got = p.fetch(job, {}, dest)
            self.assertEqual(got["adapter_dir"], str(dest / "out"))
            self.assertEqual(got["target_modules"], ["q_proj", "v_proj"])
            self.assertFalse(any("checkpoint" in f for f in got["files"]), got["files"])
            self.assertIn("2 intermediate checkpoint folder(s)", got["note"])
            self.assertIn("links on the box not copied", got["note"])
            self.assertEqual([x for x in dest.rglob("*") if x.is_symlink()], [])
            self.assertNotIn("SECRET_FROM_LOCAL_DISK", json.dumps(got))
            res = p.forget(job, {})
            self.assertEqual(len(res["deleted"]), 1, res)
            self.assertFalse(d.exists())
        finally:
            if Path(job["remote"]["dir"]).exists():
                SSHProvider(**self.cfg).cancel(job, {})
        self.assertEqual(list(self.tmp.rglob("PWNED*")) + list(Path.cwd().glob("PWNED*")), [])

    def test_hostile_options_and_folders_are_refused_for_real(self):
        with mock.patch.dict(os.environ, {"DISPLAY": ":0"}):
            bad = SSHProvider(**{**self.cfg, "ssh_options": {"XAuthLocation": "/usr/bin/touch", "ForwardX11": "yes"}})
            res = bad.check({})
            self.assertFalse(res["ok"])
            self.assertIn("never passes it", " ".join(res["problems"]))
        self.assertFalse(Path("list").exists() or Path(":0").exists())
        busy = self.jobs_root / "glm-cache"
        busy.mkdir()
        (busy / "notes.txt").write_text("mine")
        recipe_dir = make_recipe(self.work, name="busy-recipe")
        p = SSHProvider(**{**self.cfg, "remote_dir": str(busy)})
        plan = p.plan({}, recipe_dir, {})
        with self.assertRaises(SSHError):
            p.submit(recipe_dir, plan, {}, {})
        self.assertEqual((busy / "notes.txt").read_text(), "mine")


class KeptHomeTest(Base):
    """Only what training needs reaches the box: the export's manifest (pack names, book titles, "nothing was
    uploaded anywhere"), the held-out tests, recipe.json, README.md, recipe.env and convert_and_serve.sh stay here,
    and the consent sentence and the ledger say exactly what went."""

    BOOK = "The Secret Title Of A Book I Own"
    PACK = "My shelf of game-design books"
    LOCAL_ONLY = "Written to this folder only; nothing was uploaded anywhere."
    HELDOUT = "HELDOUT-QUESTION-42"

    def test_the_box_gets_only_what_training_needs(self):
        from periscope.packs import cloud_train as ct
        recipe_dir = make_recipe(self.local, private=True)
        (recipe_dir / "data" / "manifest.json").write_text(json.dumps(
            {"private": True, "local_only": self.LOCAL_ONLY,
             "packs": [{"key": "my-books", "name": self.PACK, "personal_copy": True, "books": [self.BOOK]}]}))
        r = json.loads((recipe_dir / "recipe.json").read_text())
        r.update(packs=[{"name": self.PACK, "path": "/home/me/KnowledgePacks/my-books", "personal_copies": True}],
                 personal_copies=[self.PACK], data={"export": {"private": True, "local_only": self.LOCAL_ONLY}})
        (recipe_dir / "recipe.json").write_text(json.dumps(r))
        (recipe_dir / "README.md").write_text(f"Made from {self.PACK} in /home/me/KnowledgePacks\n")
        (recipe_dir / "recipe.env").write_text("BASE_HF_DIR=/home/me/models/Qwen4-35B-A3B\n")
        (recipe_dir / "convert_and_serve.sh").write_text("#!/usr/bin/env bash\necho /home/me\n")
        (recipe_dir / "data" / "heldout.json").write_text(json.dumps({"probes": [self.HELDOUT]}))
        with mock.patch.dict(os.environ, {"PERISCOPE_DATA": str(self.tmp / "periscope-data")}):
            p = self.provider(setup="")
            plan = ct.plan_job(recipe_dir, "ssh", {}, instance=p)
            self.assertTrue(plan["supported"], plan["why"])
            sent = sorted(u["path"] for u in plan["consent"]["uploads"])
            self.assertEqual(sent, ["data/train.jsonl", "requirements-spark.txt", "train_lora.py"])
            self.assertEqual(plan["consent"]["kept_home"], ["data/heldout.json", "data/manifest.json"])
            self.assertIn("Kept on this machine, not sent: data/heldout.json, data/manifest.json.",
                          plan["consent"]["text"])
            self.assertTrue(plan["consent"]["text"].startswith("This uploads 3 files"), plan["consent"]["text"])
            rec = ct.submit_job(recipe_dir, "ssh", {}, ct.consent_for(plan, True, True), instance=p)
            self.jobs.append(rec)
            entry = ct.read_ledger(recipe_dir)["uploads"][-1]
        self.assertEqual(sorted(f["path"] for f in entry["files"]), sent)
        self.assertEqual(entry["kept_home"], ["data/heldout.json", "data/manifest.json"])
        d = Path(rec["remote"]["dir"])
        on_box = sorted(f.relative_to(d).as_posix() for f in d.rglob("*") if f.is_file())
        for gone in ("data/manifest.json", "data/heldout.json", "recipe.json", "README.md", "recipe.env",
                     "convert_and_serve.sh"):
            self.assertNotIn(gone, on_box)
        for there in sent:
            self.assertIn(there, on_box)
        blob = "\n".join(f.read_text(errors="replace") for f in d.rglob("*") if f.is_file())
        for secret in (self.BOOK, self.PACK, self.LOCAL_ONLY, self.HELDOUT, "/home/me"):
            self.assertNotIn(secret, blob)


class TrainedBaseTest(Base):
    def test_train_args_base_is_the_plans_base_and_the_consent_says_it_wont_fit(self):
        from periscope.packs import cloud_train as ct
        recipe_dir = make_recipe(self.local)
        with mock.patch.dict(os.environ, {"PERISCOPE_DATA": str(self.tmp / "periscope-data")}):
            p = self.provider(setup="", train_args="--base Qwen/Qwen4-235B-A22B")
            plan = ct.plan_job(recipe_dir, "ssh", {}, instance=p)
            self.assertEqual(plan["base_model_id"], "Qwen/Qwen4-235B-A22B")
            self.assertIn("The adapter will be trained on Qwen/Qwen4-235B-A22B and won't fit Qwen/Qwen4-35B-A3B",
                          plan["consent"]["text"])
            same = ct.plan_job(recipe_dir, "ssh", {}, instance=self.provider(setup=""))
            self.assertEqual(same["base_model_id"], "Qwen/Qwen4-35B-A3B")
            self.assertNotIn("won't fit", same["consent"]["text"])


if __name__ == "__main__":
    unittest.main()

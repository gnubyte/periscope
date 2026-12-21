#!/usr/bin/env python3
"""Runs INSIDE a Hugging Face Job: fetch the recipe, train the LoRA, put the adapter in a private model repo.

Periscope's 'hf-jobs' provider (hf_jobs.py) uploads this file, with the recipe's training data (data/ minus
heldout.json, dropped.jsonl and manifest.json, none of which training reads: they stay on your machine),
train_lora.py, a requirements file and periscope_job.json (the only metadata this script needs), to a PRIVATE
dataset repo, then starts a Job in the `huggingface/trl` image whose command downloads this file and runs it:

    python hf_job_entry.py --dataset-repo YOU/periscope-SLUG-data

It imports nothing from Periscope (the job has no Periscope), only the standard library and `huggingface_hub`
(already in the huggingface/trl image; installed with pip if missing). It can also be run by hand on any machine with
a GPU and HF_TOKEN set, which is how to retry a run without Hugging Face Jobs.

What it does, in order (each step prints one "[periscope]" line, so the job's log reads as a list of steps):

1. Reads the token from the HF_TOKEN environment variable (the Job passes it as an encrypted secret; it is never in
   the command line, and this script never prints it).
2. Downloads the dataset repo (or uses --recipe-dir when the files are already here) into a work folder.
3. Reads periscope_job.json: the base model's Hugging Face id, the adapter repo to fill, the arguments for
   train_lora.py, which requirements file to install and how loud the job log may be.
4. Installs the requirements with pip, skipping the packages the image already ships for its GPU (torch,
   torchvision, torchaudio, triton by default: a requirements file written for the DGX Spark could otherwise replace
   the image's CUDA build). Each skipped line is printed.
5. Runs train_lora.py (one process that sees every GPU of the flavor: train_lora.py spreads a big model over them
   itself; `launcher` "torchrun" or "accelerate" starts one process per GPU instead). Its full output goes to
   periscope-train.log. With `job_log` "progress" (the default for private, book-derived data) only progress lines
   (Trainer loss dicts, progress bars, tracebacks) are echoed to the job log, because Hugging Face keeps job logs and
   its API can't delete them, while train_lora.py prints a few decoded training examples (its mask check). With
   `job_log` "full" every line is echoed.
6. Finds the PEFT adapter folder (adapter_config.json + adapter_model.safetensors) under the output folder.
7. Makes sure the adapter repo exists and is PRIVATE (it refuses to upload to a public repo), uploads the adapter
   folder plus periscope-train.log in place of everything an earlier attempt left there (upload_folder with
   delete_patterns="*"; the repo was made for this job alone), then uploads periscope-done.json LAST: its presence
   means the upload finished, and its job_id (HF_JOB_ID) tells Periscope's fetch whose adapter it is.

Exit codes (non-zero always comes with a "[periscope] FAILED:" line saying what to do):
    0 done, 2 setup problem (token, config, missing files), 3 download failed, 4 requirements failed,
    5 train_lora.py failed, 6 no adapter in the output, 7 adapter upload failed or the repo isn't private.
An unexpected error (a launcher missing from the image, say) gets the code of the step it happened in. After any
failure past the download, the full log (with the FAILED line) goes to the private adapter repo when it can, and the
work folder (downloaded training data, the full log) is deleted unless --workdir or --keep-workdir was given.

Implemented from huggingface_hub's documented API (HfApi.snapshot_download, create_repo, repo_info, upload_folder,
upload_file; v2.8.0, commit 50c3c02af95b705e7e0a56cca35aaf9b7b49de62); not yet run in a real Hugging Face Job.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

CONFIG_NAME = "periscope_job.json"
DONE_NAME = "periscope-done.json"
LOG_NAME = "periscope-train.log"
CONFIG_FORMAT = "periscope-hf-job/1"
DONE_FORMAT = "periscope-hf-job-done/1"
KEEP_IMAGE_PACKAGES = ("torch", "torchvision", "torchaudio", "triton")
LAUNCHERS = ("python", "torchrun", "accelerate")

EXIT_OK, EXIT_SETUP, EXIT_DOWNLOAD, EXIT_REQUIREMENTS, EXIT_TRAIN, EXIT_NO_ADAPTER, EXIT_UPLOAD = 0, 2, 3, 4, 5, 6, 7
_STEP_WORDS = {EXIT_SETUP: "setting up", EXIT_DOWNLOAD: "downloading the recipe",
               EXIT_REQUIREMENTS: "installing the requirements", EXIT_TRAIN: "training",
               EXIT_NO_ADAPTER: "looking for the adapter", EXIT_UPLOAD: "uploading the adapter"}

# Lines echoed to the job log in "progress" mode: Trainer's metric dicts, tqdm bars, tracebacks and exception lines.
_PROGRESS = (
    re.compile(r"^\s*\{['\"](loss|train_loss|eval_loss|epoch|learning_rate|grad_norm|train_runtime)['\"]"),
    re.compile(r"\d+/\d+ \[\d"),                     # tqdm: " 12/340 [00:31<14:02, ...]"
    re.compile(r"^Traceback \(most recent call last\)"),
    re.compile(r"^\s+File \""),
    re.compile(r"^[A-Za-z_][\w.]*(Error|Exception|Exit|Interrupt)\b"),
    re.compile(r"CUDA out of memory|OutOfMemoryError|NCCL error"),
)
_TOKEN_RE = re.compile(r"hf_[A-Za-z0-9]{16,}")


class Failure(Exception):
    """A step failed: `code` is the exit code, the message says what happened and what to do."""

    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


def log(msg: str) -> None:
    print(f"[periscope] {msg}", flush=True)


def clean(text, token: str | None = None) -> str:
    """`text` with the token (and anything shaped like a Hugging Face token) replaced by ***."""
    s = str(text)
    if token:
        s = s.replace(token, "***")
    return _TOKEN_RE.sub("hf_***", s)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def import_hub():
    """huggingface_hub, installed with pip first if the image lacks it."""
    import importlib
    try:
        return importlib.import_module("huggingface_hub")
    except ImportError:
        log("huggingface_hub isn't installed in this image: installing it with pip")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"])
            return importlib.import_module("huggingface_hub")
        except (OSError, subprocess.CalledProcessError, ImportError) as e:
            raise Failure(EXIT_SETUP, f"couldn't install huggingface_hub with pip ({type(e).__name__}: {e}); use an "
                                      f"image that has it (huggingface/trl does)") from None


def make_api(hub, token: str):
    endpoint = os.environ.get("HF_ENDPOINT") or None
    return hub.HfApi(endpoint=endpoint, token=token) if endpoint else hub.HfApi(token=token)


def download_recipe(api, repo: str, dest: Path, token: str) -> Path:
    """Download the dataset repo `repo` into `dest` and return the folder holding its files."""
    log(f"downloading the recipe from the private dataset repo {repo}")
    try:
        path = api.snapshot_download(repo_id=repo, repo_type="dataset", local_dir=str(dest))
    except Exception as e:  # noqa: BLE001 — reported in plain words below
        raise Failure(EXIT_DOWNLOAD, f"couldn't download {repo}: {type(e).__name__}: {clean(e, token)}. Check the "
                                     f"repo exists and HF_TOKEN can read it.") from None
    return Path(path)


def load_config(recipe_dir: Path, config_path: str | None = None) -> dict:
    path = Path(config_path) if config_path else recipe_dir / CONFIG_NAME
    if not path.is_file():
        raise Failure(EXIT_SETUP, f"{path} is missing: this folder wasn't made by Periscope's hf-jobs provider")
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as e:
        raise Failure(EXIT_SETUP, f"{path} isn't valid JSON: {e}") from None
    if cfg.get("format") != CONFIG_FORMAT:
        raise Failure(EXIT_SETUP, f"{path} has format {cfg.get('format')!r}, expected {CONFIG_FORMAT!r}")
    for key in ("base_model_id", "adapter_repo", "train_args"):
        if not cfg.get(key):
            raise Failure(EXIT_SETUP, f"{path} has no {key!r}")
    if cfg.get("launcher", "python") not in LAUNCHERS:
        raise Failure(EXIT_SETUP, f"launcher {cfg.get('launcher')!r} isn't one of {', '.join(LAUNCHERS)}")
    return cfg


def requirement_name(line: str) -> str | None:
    """The package name a requirements line installs ('torch>=2.4 ; ...' -> 'torch'), None for comments/options."""
    s = line.split("#", 1)[0].strip()
    if not s or s.startswith("-"):
        return None
    m = re.match(r"^([A-Za-z0-9][A-Za-z0-9._-]*)", s)
    return m.group(1).lower().replace("_", "-") if m else None


def filter_requirements(text: str, keep=KEEP_IMAGE_PACKAGES) -> tuple[str, list[str]]:
    """Requirements text without the lines for packages the image keeps; returns (text, skipped lines)."""
    keep = {k.lower().replace("_", "-") for k in keep}
    out, skipped = [], []
    for line in text.splitlines():
        name = requirement_name(line)
        if name and name in keep:
            skipped.append(line.strip())
            continue
        out.append(line)
    return "\n".join(out) + "\n", skipped


def install_requirements(recipe_dir: Path, cfg: dict, work: Path, run=subprocess.call) -> None:
    """pip install the recipe's requirements file (minus the image's own GPU packages), when the config asks."""
    name = cfg.get("requirements")
    mode = cfg.get("install_requirements", "auto")
    if not name or mode in (False, "never", "no"):
        log("requirements: none to install (using the image's packages)")
        return
    path = recipe_dir / name
    if not path.is_file():
        if mode == "auto":
            log(f"requirements: {name} isn't in the recipe; using the image's packages")
            return
        raise Failure(EXIT_SETUP, f"the config names {name} but the recipe has no such file")
    text, skipped = filter_requirements(path.read_text(encoding="utf-8"),
                                        cfg.get("keep_image_packages", KEEP_IMAGE_PACKAGES))
    for line in skipped:
        log(f"requirements: keeping the image's own build instead of '{line}'")
    filtered = work / "requirements-job.txt"
    filtered.write_text(text, encoding="utf-8")
    log(f"requirements: pip install -r {name}")
    rc = run([sys.executable, "-m", "pip", "install", "--no-input", "-r", str(filtered)])
    if rc != 0:
        raise Failure(EXIT_REQUIREMENTS, f"pip couldn't install {name} (exit {rc}); the lines above say which "
                                         f"package. Fix the file in the recipe and submit again.")


def gpu_count() -> int:
    """GPUs in this job: HF_JOB_GPU_COUNT (set by Hugging Face Jobs), else nvidia-smi, else 1."""
    v = os.environ.get("HF_JOB_GPU_COUNT")
    if v and v.isdigit():
        return int(v)
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30).stdout
        n = sum(1 for line in out.splitlines() if line.startswith("GPU "))
        if n:
            return n
    except (OSError, subprocess.SubprocessError):
        pass
    return 1


def expand(arg: str, values: dict) -> str:
    for key, val in values.items():
        arg = arg.replace("{" + key + "}", str(val))
    return arg


def build_command(cfg: dict, recipe_dir: Path, out_dir: Path, n_gpu: int, python: str | None = None) -> list[str]:
    """The command that runs train_lora.py with the config's arguments ({base_model}, {data_dir}, {out_dir} and
    {recipe_dir} filled in), under the chosen launcher."""
    values = {"base_model": cfg["base_model_id"], "data_dir": recipe_dir / cfg.get("data_dir", "data"),
              "out_dir": out_dir, "recipe_dir": recipe_dir}
    script = str(recipe_dir / cfg.get("train_script", "train_lora.py"))
    args = [expand(str(a), values) for a in cfg["train_args"]]
    launcher = cfg.get("launcher", "python")
    if launcher == "torchrun":
        return ["torchrun", f"--nproc_per_node={max(1, n_gpu)}", script, *args]
    if launcher == "accelerate":
        return ["accelerate", "launch", "--num_processes", str(max(1, n_gpu)), script, *args]
    return [python or sys.executable, script, *args]


def is_progress(line: str) -> bool:
    return any(p.search(line) for p in _PROGRESS)


def run_training(cmd: list[str], cwd: Path, env: dict, log_path: Path, mode: str, token: str | None) -> int:
    """Run the training command, saving every output line to `log_path` and echoing lines per `mode`
    ("full": all, "progress": progress lines only). Returns the exit code."""
    hidden = 0
    with open(log_path, "w", encoding="utf-8") as logf:
        try:
            proc = subprocess.Popen(cmd, cwd=str(cwd), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, bufsize=1, errors="replace")
        except OSError as e:
            msg = (f"couldn't start {cmd[0]} ({type(e).__name__}: {clean(e, token)}): is it installed in this image? "
                   f"Use launcher 'python', or an image that has {cmd[0]}.")
            logf.write(f"[periscope] {msg}\n")
            raise Failure(EXIT_TRAIN, msg) from None
        assert proc.stdout is not None
        for line in proc.stdout:
            line = clean(line, token)
            logf.write(line)
            if mode == "full" or is_progress(line):
                sys.stdout.write(line)
                sys.stdout.flush()
            else:
                hidden += 1
        rc = proc.wait()
    if hidden:
        log(f"{hidden} lines of training output were kept out of this job log (they can quote your training data); "
            f"all of it is in {LOG_NAME}, uploaded to the private adapter repo")
    return rc


def find_adapter(out_dir: Path) -> Path | None:
    """The PEFT adapter folder under `out_dir`: the folder itself if it holds adapter_config.json and adapter
    weights, else the shallowest such folder (the latest checkpoint-N when several are equally deep)."""
    def ok(d: Path) -> bool:
        return (d / "adapter_config.json").is_file() and any(
            (d / n).is_file() for n in ("adapter_model.safetensors", "adapter_model.bin"))

    if ok(out_dir):
        return out_dir
    found = [p.parent for p in out_dir.rglob("adapter_config.json") if ok(p.parent)]
    if not found:
        return None

    def key(d: Path):
        m = re.search(r"checkpoint-(\d+)$", d.name)
        return (len(d.relative_to(out_dir).parts), -(int(m.group(1)) if m else 0), str(d))

    return sorted(found, key=key)[0]


def ensure_private_repo(api, repo: str, repo_type: str, token: str | None) -> None:
    """Create `repo` as private if it doesn't exist; refuse (Failure) if it exists and is public."""
    try:
        api.create_repo(repo_id=repo, repo_type=repo_type, private=True, exist_ok=True)
        info = api.repo_info(repo_id=repo, repo_type=repo_type)
    except Exception as e:  # noqa: BLE001
        raise Failure(EXIT_UPLOAD, f"couldn't create or read the {repo_type} repo {repo}: {type(e).__name__}: "
                                   f"{clean(e, token)}") from None
    if getattr(info, "private", None) is not True:
        raise Failure(EXIT_UPLOAD, f"the {repo_type} repo {repo} exists and is not private; Periscope won't upload "
                                   f"there. Make it private on huggingface.co (or choose another adapter_repo) and "
                                   f"run the job again.")


def _accepts(fn, name: str) -> bool:
    import inspect
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return True
    return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def upload_adapter(api, adapter_dir: Path, repo: str, marker: dict, token: str | None) -> None:
    """Upload the adapter folder in place of whatever is in the repo (delete_patterns="*": an earlier attempt's
    failure log, done marker or old weights go in the same commit; .gitattributes stays), then the done marker
    (last, so its presence means everything arrived)."""
    extra = {"delete_patterns": "*"} if _accepts(api.upload_folder, "delete_patterns") else {}
    try:
        api.upload_folder(repo_id=repo, repo_type="model", folder_path=str(adapter_dir),
                          commit_message="Periscope: LoRA adapter trained in a Hugging Face Job", **extra)
        api.upload_file(path_or_fileobj=json.dumps(marker, indent=1, sort_keys=True).encode("utf-8"),
                        path_in_repo=DONE_NAME, repo_id=repo, repo_type="model",
                        commit_message="Periscope: training finished")
    except Exception as e:  # noqa: BLE001
        raise Failure(EXIT_UPLOAD, f"uploading the adapter to {repo} failed: {type(e).__name__}: "
                                   f"{clean(e, token)}. The adapter is lost when this job ends; run it again.") from None


def upload_failure_log(api, log_path: Path, repo: str, token: str | None) -> None:
    """After a failed run, put the full log in the private adapter repo (best effort) so `fetch` can show it."""
    if not log_path.is_file():
        return
    try:
        ensure_private_repo(api, repo, "model", token)
        api.upload_file(path_or_fileobj=str(log_path), path_in_repo=LOG_NAME, repo_id=repo, repo_type="model",
                        commit_message="Periscope: log of a failed training run")
        log(f"the full training log is in the private model repo {repo} as {LOG_NAME}")
    except Failure as f:
        log(f"couldn't save the log to {repo}: {f}")
    except Exception as e:  # noqa: BLE001
        log(f"couldn't save the log to {repo}: {type(e).__name__}: {clean(e, token)}")


def _run(args, hub, pip_run, ctx: dict) -> int:
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise Failure(EXIT_SETUP, "HF_TOKEN isn't set: the job must be started with HF_TOKEN as a secret "
                                  "(Periscope's hf-jobs provider does this)")
    ctx["token"] = token
    if not (args.recipe_dir or args.dataset_repo):
        raise Failure(EXIT_SETUP, "give --dataset-repo (the private dataset repo with the recipe) or --recipe-dir")
    started = time.time()
    hub = hub or import_hub()
    api = make_api(hub, token)
    work = Path(args.workdir or tempfile.mkdtemp(prefix="periscope-job-"))
    ctx["work"] = work
    work.mkdir(parents=True, exist_ok=True)
    if args.recipe_dir:
        recipe_dir = Path(args.recipe_dir)
        log(f"using the recipe already in {recipe_dir}")
    else:
        ctx["step"] = EXIT_DOWNLOAD
        recipe_dir = download_recipe(api, args.dataset_repo, work / "recipe", token)
    ctx["step"] = EXIT_SETUP
    cfg = load_config(recipe_dir, args.config)
    ctx.update(api=api, cfg=cfg)
    train_script = recipe_dir / cfg.get("train_script", "train_lora.py")
    if not train_script.is_file():
        raise Failure(EXIT_SETUP, f"{train_script.name} isn't in the recipe")
    data_dir = recipe_dir / cfg.get("data_dir", "data")
    if not (data_dir / "train.jsonl").is_file():
        raise Failure(EXIT_SETUP, f"{cfg.get('data_dir', 'data')}/train.jsonl isn't in the recipe")
    log(f"recipe {cfg.get('recipe', '?')}: base {cfg['base_model_id']}, adapter goes to the private model repo "
        f"{cfg['adapter_repo']}")
    log(f"job {os.environ.get('HF_JOB_ID', '(not a Hugging Face Job)')} on {os.environ.get('HF_JOB_FLAVOR', '?')}, "
        f"Python {sys.version.split()[0]}")
    ctx["step"] = EXIT_REQUIREMENTS
    install_requirements(recipe_dir, cfg, work, run=pip_run)
    ctx["step"] = EXIT_TRAIN
    out_dir = work / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    n_gpu = gpu_count()
    cmd = build_command(cfg, recipe_dir, out_dir, n_gpu)
    log(f"{n_gpu} GPU(s); launcher {cfg.get('launcher', 'python')}; running: {' '.join(cmd)}")
    env = dict(os.environ)
    env.update({"PERISCOPE_BASE_MODEL": cfg["base_model_id"], "PERISCOPE_DATA_DIR": str(data_dir),
                "PERISCOPE_OUTPUT_DIR": str(out_dir), "PERISCOPE_RECIPE_DIR": str(recipe_dir),
                "PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_TELEMETRY": "1"})
    log_path = work / LOG_NAME
    ctx["log"] = log_path
    mode = cfg.get("job_log", "full")
    rc = run_training(cmd, recipe_dir, env, log_path, mode, token)
    if rc != 0:
        raise Failure(EXIT_TRAIN, f"{train_script.name} stopped with exit code {rc}. "
                                  + ("The traceback above says why." if mode == "progress" else
                                     "The lines above say why."))
    ctx["step"] = EXIT_NO_ADAPTER
    adapter = find_adapter(out_dir)
    if adapter is None:
        raise Failure(EXIT_NO_ADAPTER, f"{train_script.name} finished but left no PEFT adapter (adapter_config.json + "
                                       f"adapter_model.safetensors) under its output folder")
    ctx["step"] = EXIT_UPLOAD
    shutil.copy2(log_path, adapter / LOG_NAME)
    files = sorted(p for p in adapter.rglob("*") if p.is_file())
    marker = {"format": DONE_FORMAT, "recipe": cfg.get("recipe"), "base_model_id": cfg["base_model_id"],
              "job_id": os.environ.get("HF_JOB_ID"), "flavor": os.environ.get("HF_JOB_FLAVOR"),
              "gpus": n_gpu, "seconds": round(time.time() - started, 1),
              "files": {str(p.relative_to(adapter)): sha256(p) for p in files}}
    ensure_private_repo(api, cfg["adapter_repo"], "model", token)
    ctx["log"] = None      # from here on the log travels with the adapter, not as a failure log
    log(f"uploading {len(files)} files from {adapter.name}/ to the private model repo {cfg['adapter_repo']}")
    upload_adapter(api, adapter, cfg["adapter_repo"], marker, token)
    log(f"done in {marker['seconds']:.0f} s: the adapter is in {cfg['adapter_repo']} (private)")
    return EXIT_OK


def _save_failure(ctx: dict, message: str) -> None:
    """After a failure, append the FAILED line to the full log and put the log in the private adapter repo (best
    effort; never into a public repo)."""
    log_path, api, cfg = ctx.get("log"), ctx.get("api"), ctx.get("cfg")
    if not (log_path and api and cfg and Path(log_path).is_file()):
        return
    try:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"[periscope] FAILED: {message}\n")
    except OSError:
        pass
    upload_failure_log(api, Path(log_path), cfg["adapter_repo"], ctx.get("token"))


def main(argv=None, hub=None, pip_run=subprocess.call) -> int:
    """Run the job. `hub` (a stand-in for the huggingface_hub module) and `pip_run` are for tests. Returns one of
    the documented exit codes; every failure prints a "[periscope] FAILED:" line."""
    ap = argparse.ArgumentParser(description="Periscope's Hugging Face Job: train a LoRA recipe and upload the "
                                             "adapter to a private model repo.")
    ap.add_argument("--dataset-repo", help="the private dataset repo holding the recipe (downloaded first)")
    ap.add_argument("--recipe-dir", help="use these files instead of downloading the dataset repo")
    ap.add_argument("--config", help=f"the job config (default: RECIPE/{CONFIG_NAME})")
    ap.add_argument("--workdir", help="where to download and train (default: a new temporary folder, deleted at the "
                                      "end)")
    ap.add_argument("--keep-workdir", action="store_true", help="don't delete the work folder at the end")
    args = ap.parse_args(argv)
    ctx = {"step": EXIT_SETUP, "token": None, "api": None, "cfg": None, "log": None, "work": None}
    try:
        try:
            return _run(args, hub, pip_run, ctx)
        except Failure as f:
            code, message = f.code, str(f)
        except Exception as e:  # noqa: BLE001 — anything unforeseen: still a FAILED line and a documented code
            code = ctx["step"]
            message = (f"unexpected {type(e).__name__} while {_STEP_WORDS.get(code, 'working')}: "
                       f"{clean(e, ctx['token'])}")
        message = clean(message, ctx["token"])
        print(f"[periscope] FAILED: {message}", file=sys.stderr, flush=True)
        _save_failure(ctx, message)
        return code
    finally:
        # The work folder holds the downloaded training data and the full log: never leave it behind by default.
        if ctx.get("work") is not None and not args.workdir and not args.keep_workdir:
            shutil.rmtree(ctx["work"], ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())

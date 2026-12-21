"""Train a LoRA recipe on any GPU machine you can reach over SSH: a rented box (RunPod, Lambda, Vast.ai, CoreWeave,
...), a friend's rig, or your second DGX Spark. No API key: your SSH key is the credential, and it never leaves
your machine.

    from periscope.packs.cloud_providers.ssh import SSHProvider

    box = SSHProvider(host="203.0.113.7", user="root", port=22022, identity_file="~/.ssh/id_ed25519")
    print(box.check({}))                          # can we log in? which GPUs and how much memory? rsync, python?
    plan = box.plan(recipe, recipe_dir, {})       # what leaves this machine, where it goes, does the model fit
    job = box.submit(recipe_dir, plan, {}, {})    # copy the recipe over and start training in the background
    box.status(job, {}); print(box.logs(job, {}))
    box.fetch(job, {}, recipe_dir / "cloud" / "results" / f"ssh-{job['job_id']}")
    box.forget(job, {})                           # delete the job folder (your data) from the box

Normally you drive it through cloud_train (which asks for consent, keeps the uploads ledger and the job records) or
the command line:

    python -m periscope.packs lora cloud submit RECIPE --provider ssh --host 203.0.113.7 --user root \\
        --port 22022 --i-understand-this-uploads-my-data

What it does, step by step (every remote command is one string sent to the box's shell, with every value in it
quoted by shlex.quote; locally only argument lists go to subprocess, never a shell string):

1. **plan** lists the exact files that will be copied: what training needs (train_lora.py, the requirements file,
   the training data), i.e. the recipe folder minus `cloud/`, caches, weight files such as *.gguf/*.safetensors,
   eval reports, the files kept on this machine (LOCAL_DATA_FILES: data/heldout.json, data/dropped.jsonl and
   data/manifest.json, which training never reads, the held-out tests staying here for 'lora eval' and the
   manifest's pack names and book titles staying with you; recipe.json, README.md, recipe.env and
   convert_and_serve.sh, which are for this machine), hidden files and folders, files named like keys or credentials
   (id_*, *.pem, credentials.json, .netrc, .env, ...), and anything a link leads to inside ~/.ssh, ~/.periscope,
   another hidden folder of your home, a system folder, your whole home, or a folder holding the recipe. It logs in
   once to run `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader`, adds up the GPUs' memory and
   compares it with what the model needs for 16-bit LoRA, from cloud_train.estimate (parameters on the GPU x 2 bytes
   x 1.2, the same figure the 'hf-jobs' provider sizes its flavors by: Qwen4 35B-A3B about 134 GB, all ~56B of its
   parameters with the ~20.5B Per-Layer N-gram Embedding (PLE) table that train_lora.py loads onto the GPU, its
   weights about 112 GB, so one H200 holds it (nvidia-smi reports ~150 GB) and so do two 80 GB GPUs, while one 80 GB
   GPU is too small; with options["ple_offload"] = True, for a trainer that keeps the PLE table off the GPU, about
   84 GB for the ~35B main parameters, tight on one 80 GB GPU. GLM-5.3-Flash about 768 GB, 640 GB of it bf16
   weights: eight H200/B200-class GPUs. The time estimate counts only the active parameters, ~3.8B and 18B). A box
   that is too small is said plainly and the plan is marked unsupported. Boxes whose GPU reports no memory of its own (unified memory, like a
   DGX Spark's GB10) are measured by their system RAM, and the plan says so. A setup command with a shell syntax
   error is caught here (`bash -n`), before anything is sent.
2. **submit** makes the job folder (default `~/periscope-jobs/<recipe slug>-<UTC time>-<4 hex>`; a remote_dir you
   choose must not exist yet or be empty) and writes a `.periscope-job` marker holding the job id into it. It copies
   exactly the planned files there with `rsync -a -L --files-from` (so what you agreed to is what is sent, and a link
   is sent as the file it points to, never as a link), then starts training detached so it survives the SSH session
   ending: `PERISCOPE_JOB=<id> setsid nohup bash -lc '<run>' > wrapper.log 2>&1`, where the run writes its pid,
   sources `periscope-setup.sh` (your setup command, so a `source venv/bin/activate` there carries into training),
   then runs `<python> train_lora.py <args>`, all logged to train.log, and records the exit code. A login shell, so a
   conda or venv set up in the box's profile is active. The default setup is
   `python3 -m pip install -r requirements-spark.txt`; `options["setup"]` replaces it ("" skips it). train_lora.py
   gets the recipe's own arguments (recipe.json `commands.train`: --base, --data, --out adapter, the LoRA settings)
   followed by `train_args`.
3. **status** reads `exit_code` and checks that the process in the pid file is still this job's (its environment
   holds PERISCOPE_JOB=<id>), so a pid reused after a restart isn't taken for the job; **logs** tails `train.log`.
4. **fetch** finds the PEFT adapter folder(s) train_lora.py wrote (any folder holding a regular adapter_config.json,
   except intermediate checkpoint-N folders when a final one exists) and copies back only their own regular files
   (not their checkpoint-N subfolders, not optimizer state), with `train_manifest.json`, `train.log` and
   `exit_code`. The copy is `rsync -t --no-links`: no links, devices, owners or permission bits come back, and any
   link found in the results folder afterwards is removed before anything is read.
5. **cancel** stops the whole process group (TERM, then KILL after 10 s) and leaves a `cancelled` marker. Cancelled
   while the job is still starting (a slow login profile), it stops the launcher and the marker makes the run stop
   before setup and before training.
6. **forget** deletes the job folder with `rm -rf`, but only a folder that sits inside a `periscope-jobs` folder
   (checked here and again on the box after resolving symlinks) and holds the `.periscope-job` marker naming this
   job, so a folder Periscope didn't make is never deleted.

Options (constructor keyword arguments, overridden per call by `options`):

- `host` (required), `user`, `port`, `identity_file`: where to log in. `host` may be `user@host`. Hosts and users are
  checked against a strict pattern, so a value like `-oProxyCommand=...` can't become an ssh option.
- `strict_host_key_checking`: "accept-new" (default: trust a new box's key the first time, refuse a changed one),
  "yes", or "no" (not recommended: anyone in the middle could pose as the box).
- `control_master`: True to reuse one SSH connection for the many short commands (ControlMaster=auto,
  ControlPath=~/.ssh/periscope-%C, ControlPersist=120).
- `ssh_options`: extra `-o Key=Value` pairs, from an allowlist of harmless ones (ALLOWED_SSH_OPTIONS: ProxyJump,
  ServerAliveInterval, UserKnownHostsFile, Ciphers, ...), each value checked. Everything else is refused, above
  all options that run commands or open forwards on this machine (ProxyCommand, LocalCommand, XAuthLocation,
  ForwardX11, ForwardAgent, LocalForward, SendEnv, SetEnv, ...): put what you need in ~/.ssh/config for that host.
  Every ssh call also passes ForwardX11=no, ForwardAgent=no, ClearAllForwardings=yes and PermitLocalCommand=no
  before your options. Job records are checked the same way when they're read back.
- `remote_dir`: the job folder on the box; it must sit inside a folder named `periscope-jobs`.
- `python` (default "python3"; a string split like a shell would, or a list), `launcher` (replaces the python
  command, e.g. "accelerate launch"), `setup`, `train_args` (extra arguments for train_lora.py, after the recipe's
  own), `recipe_args` (default True; False drops the recipe's own arguments so train_args is the whole list), `gpus`
  (use the first N GPUs: CUDA_VISIBLE_DEVICES=0..N-1, and the memory check counts only those), `env` (extra
  NON-SECRET environment variables). Names or values that look like credentials are refused in env, setup,
  train_args, launcher, python and ssh_options (token shapes such as hf_/sk-/tgp_/fw_, NAME=value for a secret-looking
  NAME, a value after --*-token/--*-key/--password, a password in a URL), because the job record and the box keep
  them: log in on the box yourself, e.g. `huggingface-cli login`, for gated base models. A reference such as
  `--hub-token "$HF_TOKEN"` to a variable set on the box is fine.
- `probe` (default True): set False to make plan skip logging in to check the GPUs. `need_gb` overrides the memory
  the model needs; `family` ("qwen4" / "glm") overrides the model family read from the recipe; `force` lets submit
  go ahead with a plan marked unsupported (for example when you know your trainer uses less memory).

Privacy: the data goes straight from this machine to the box, encrypted by SSH; no third party handles it in
between, but whoever runs the box (the rental company) can read its disks. It stays there until `forget` deletes the
job folder or you destroy the instance. pip packages and the base model in the box's Hugging Face cache are not your
data and are left alone.

Sources followed (read from GitHub; the vendors' own documentation sites are not reachable from where this was
written, so their pages are linked but were not re-checked):

- rsync manual, RsyncProject/rsync master @ c407ce686da9461046bc7786daefe57d1aba6c0d, rsync.1.md:
  `--secluded-args`/`-s` (formerly `--protect-args`; sends file names through the protocol, not the remote shell),
  `--files-from` (implies --relative; -a does not imply -r with it), `--from0`, `--copy-links`/`-L` (a link is sent
  as the file it points to), symlinks are skipped ("skipping non-regular file") unless -l/-a or -L is given, and the
  `-e` quoting rules (split on spaces; single or double quotes keep spaces; a doubled quote inside quotes is a
  literal quote).
- OpenSSH, openssh/openssh-portable master @ 2998435b4271ef9941e63ebb1d8b258af2939ef2: ssh.c, a `--` before the
  host stops option parsing after the host, so the remote command can't be read as ssh options; readconf.c, each
  option is set only while still unset (`if (*activep && *intptr == -1)`), i.e. the first value obtained wins
  (ssh_config(5) says the same), so the safe defaults passed first can't be overridden by later -o options or by
  ~/.ssh/config; clientloop.c, client_x11_get_proto() stat()s XAuthLocation and then runs it through system() and
  popen() (a shell), which is why XAuthLocation, ForwardX11 and the other forwarding options are never passed.

Tested with a fake runner that runs the "remote" commands with bash in a temporary folder and copies files for rsync
with real rsync's link rules (engine/tests/cloud_ssh_test.py), and by the opt-in RealSSHTest there against a real
OpenSSH 9.6p1 sshd with rsync 3.2.8 on one machine (PERISCOPE_TEST_REAL_SSH=1). Not yet run against a real rented
box from this repository.
"""
from __future__ import annotations

import datetime as _dt
import json
import logging
import os
import re
import secrets
import shlex
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, NamedTuple

from . import register

logger = logging.getLogger(__name__)

_q = shlex.quote

#: Folders under the recipe that are never copied to the box (by name, at any depth; `cloud` only at the top).
SKIP_DIRS = {"__pycache__", ".git", ".cache", ".venv", "venv", "node_modules", ".ipynb_checkpoints", ".mypy_cache",
             ".pytest_cache"}
#: Large weight files and build leftovers that training on the box doesn't need (an adapter from an earlier local
#: run, a GGUF). The box downloads the base model itself.
#: Files of the recipe that train_lora.py never reads on the box, so they stay on this machine: the held-out tests
#: ('lora eval' uses them here, and they stay private), the rows the export left out of training, the export's
#: manifest (pack names, book titles and a "nothing was uploaded anywhere" note that sending it would make untrue),
#: and the recipe's own notes and settings for this machine: recipe.json (pack names, folders here; the training
#: arguments are read from it HERE and passed on the command line), README.md (names your packs and folders),
#: recipe.env and convert_and_serve.sh (your paths, and the script that runs on the Spark once the adapter is back).
#: cloud_train.HOME_ONLY_FILES refuses a plan that sends manifest.json, heldout.json, dropped.jsonl or recipe.json.
LOCAL_DATA_FILES = {"data/heldout.json": "held-out tests: training never reads them; 'lora eval' uses them here",
                    "data/dropped.jsonl": "rows the export left out of training: training never reads them",
                    "data/manifest.json": "the export's manifest: pack names, book titles and its note that nothing "
                                          "was uploaded; training never reads it",
                    "recipe.json": "Periscope's settings for this machine (pack names, folders here); the training "
                                   "arguments are read from it here and passed on the command line",
                    "README.md": "the recipe's notes for you (they name your packs and folders); not needed to train",
                    "recipe.env": "your paths for convert_and_serve.sh on this machine; not needed to train",
                    "convert_and_serve.sh": "runs on your Spark after the adapter is back, not on the box"}
SKIP_SUFFIXES = {".gguf", ".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".pyc", ".onnx"}
#: The file in every job folder that names its job: status, cancel and forget act only on a folder holding it.
MARKER = ".periscope-job"
#: The job's setup command, written into the job folder and sourced before training.
SETUP_FILE = "periscope-setup.sh"
#: Names the job uses for its own bookkeeping in the job folder; a recipe file with one of these names isn't sent.
RESERVED = {"pid", "pid.tmp", "exit_code", "exit_code.tmp", "cancelled", "train.log", "phase", "go", "wrapper.log",
            SETUP_FILE, MARKER}
#: How long submit waits for the run to write its pid file (the box's login profile runs first), in seconds.
START_WAIT_S = 10.0
#: ssh -o options that run commands on THIS machine, open forwards or tunnels, or send it settings: never passed
#: from options or job records (they belong in ~/.ssh/config, which you control). Anything not in
#: ALLOWED_SSH_OPTIONS is refused too; these just get a plainer message.
REFUSED_SSH_OPTIONS = {"proxycommand", "localcommand", "permitlocalcommand", "knownhostscommand", "pkcs11provider",
                       "securitykeyprovider", "remotecommand", "match", "include", "sshaskpass", "xauthlocation",
                       "forwardx11", "forwardx11trusted", "forwardx11timeout", "forwardagent", "sendenv", "setenv",
                       "hostname", "tunnel", "tunneldevice", "localforward", "remoteforward", "dynamicforward",
                       "gatewayports", "exitonforwardfailure", "clearallforwardings", "identityagent",
                       "addkeystoagent", "proxyusefdpass", "stdinnull", "forkafterauthentication", "sessiontype",
                       "requesttty", "escapechar", "canonicalizehostname", "canonicaldomains",
                       "canonicalizepermittedcnames", "streamlocalbindunlink", "permitremoteopen",
                       "globalknownhostsfile"}
#: Options with a Periscope option of their own.
_OWN_SSH_OPTIONS = {"batchmode": "it is always on", "stricthostkeychecking": "use strict_host_key_checking",
                    "port": "use port", "user": "use user", "identityfile": "use identity_file",
                    "identitiesonly": "it is on whenever identity_file is set", "connecttimeout": "use connect_timeout",
                    "controlmaster": "use control_master", "controlpath": "use control_master",
                    "controlpersist": "use control_master"}

_HOST_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,252}$")
_IPV6_RE = re.compile(r"^[0-9A-Fa-f:.]*:[0-9A-Fa-f:.]*(%[A-Za-z0-9_.-]+)?$")
_USER_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,63}$")
_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_OPT_KEY_RE = re.compile(r"^[A-Za-z][A-Za-z0-9]*$")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,199}$")
#: Names that look like they hold a secret (whole words between underscores, so HF_TOKEN and WANDB_API_KEY match but
#: TOKENIZERS_PARALLELISM doesn't). Flags are checked with '-' read as '_' (--hub-token).
_SECRET_NAME_RE = re.compile(r"(?:^|_)(?:TOKEN|SECRET|PASSWORD|PASSWD|PASS|APIKEY|KEY|PRIVATE|CREDENTIALS?|AUTH)"
                             r"(?:_|$)", re.I)
#: Values that look like well-known token formats (Hugging Face, OpenAI/Anthropic-style, GitHub, Slack, AWS, Fireworks,
#: Together, GitLab, Replicate, NVIDIA, xAI, Google) or a pasted private key.
_SECRET_VALUE_RE = re.compile(
    r"(?<![A-Za-z0-9])(hf_[A-Za-z0-9]{8,}|sk-[A-Za-z0-9_-]{8,}|gh[pousr]_[A-Za-z0-9]{8,}|github_pat_[A-Za-z0-9_]{8,}|"
    r"xox[abposr]-[A-Za-z0-9-]{8,}|AKIA[A-Z0-9]{12,}|ASIA[A-Z0-9]{12,}|fw_[A-Za-z0-9]{8,}|tgp_[A-Za-z0-9_]{8,}|"
    r"glpat-[A-Za-z0-9_-]{8,}|r8_[A-Za-z0-9]{8,}|nvapi-[A-Za-z0-9_-]{8,}|xai-[A-Za-z0-9]{8,}|AIza[0-9A-Za-z_-]{30,}|"
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----)")
#: user:password@ in a URL (a $VARIABLE in place of the password is fine: the box fills it in).
_URL_CRED_RE = re.compile(r"://[^/\s:@'\"]+:(?!\$)[^/\s@'\"]+@")
#: NAME=value assignments in a shell command (export NAME=..., NAME=... cmd).
_ASSIGN_RE = re.compile(r"(?:^|[\s;&|(`])(?:export\s+|declare\s+-x\s+)?([A-Za-z_][A-Za-z0-9_]*)="
                        r"(\"[^\"]*\"|'[^']*'|[^\s;&|)`]*)")
#: Values next to a secret-looking name that aren't secrets: switches, small numbers, references to a variable on
#: the box, and paths (to a key file, say).
_HARMLESS_VALUE_RE = re.compile(r"^(?:|true|false|yes|no|on|off|none|null|auto|\d{1,6})$", re.I)
#: File names that look like keys or credentials: never sent, wherever they are in the recipe.
_CRED_NAME_RE = re.compile(r"^(?:id_[A-Za-z0-9_]+(?:\.pub)?|credentials(?:\.json)?|.*\.(?:pem|key|p12|pfx|kdbx|jks|"
                           r"keystore)|\.?netrc|\.?pgpass|\.env(?:\..*)?|\.git-credentials|secrets?\.(?:json|ya?ml|"
                           r"toml|env)|authorized_keys|known_hosts|token|hf_token)$", re.I)
#: Home folders holding keys and credentials: nothing a link leads to inside one is sent.
_PRIVATE_HOME_DIRS = (".ssh", ".periscope", ".gnupg", ".aws", ".config/gcloud", ".config/gh", ".docker", ".kube",
                      ".huggingface", ".cache/huggingface/token", ".netrc", ".pgpass", ".git-credentials",
                      ".password-store", ".local/share/keyrings")
#: System folders: nothing a link leads to inside one is sent.
_SYSTEM_DIRS = ("/etc", "/proc", "/sys", "/dev", "/boot", "/run", "/root", "/var/run", "/var/lib")
#: Trainer state inside an adapter folder that the adapter doesn't need (big, and only for resuming).
_TRAINER_STATE_RE = re.compile(r"^(?:optimizer|scheduler|scaler)\.pt$|^rng_state.*\.pth$")

#: Parameter counts used when recipe.json has none, and the memory each family needs for 16-bit LoRA when
#: cloud_train.estimate can't be imported. need_gb follows cloud_train.estimate's formula (total parameters x 2 bytes
#: for bf16 x 1.2 overhead), so the two agree, and so does hf_jobs.FAMILIES; need_gb_ple_offload counts only the main
#: parameters, for options["ple_offload"] (a trainer that keeps the PLE table off the GPU). GB = 10^9 bytes. The ids
#: and counts are cloud_train.MODEL_FACTS' (engine/tests/cloud_train_test.py ModelFactsTest keeps them equal):
#: - Qwen4 35B-A3B: Hugging Face repo Qwen/Qwen4-35B-A3B. Hugging Face's Qwen4 post
#:   (https://raw.githubusercontent.com/huggingface/blog/main/qwen4.md): ~35B main parameters with ~3.8B active per
#:   token, plus ~20.5B Per-Layer N-gram Embedding (PLE) parameters, ~56B in total; its vLLM / SGLang recipes serve
#:   the BF16 checkpoint on one H200 141GB. Apache-2.0, released 2026-12-04.
#: - GLM-5.3-Flash: Hugging Face repo zai-org/GLM-5.3-Flash, 320B total / 18B active parameters (Z.ai's docs,
#:   https://docs.z.ai/guides/vlm/glm-5.3-flash.md, and https://huggingface.co/zai-org/GLM-5.3-Flash; vLLM's recipe,
#:   https://recipes.vllm.ai/zai-org/GLM-5.3-Flash, says ~321B / 18B, default checkpoint FP8). Memory counts all
#:   320B; time only the 18B active per token.
MODEL_FACTS: dict[str, dict[str, Any]] = {
    "qwen4": {
        "name": "Qwen4 35B-A3B", "hf_id": "Qwen/Qwen4-35B-A3B",
        "params_total": 56e9, "params_active": 3.8e9, "params_main": 35e9, "params_ple": 20.5e9,
        "weights_gb": 112.0, "need_gb": 134.0, "need_gb_ple_offload": 84.0,
        "basis": "56B parameters (35B main + the 20.5B Per-Layer N-gram Embedding table, frozen but loaded onto the "
                 "GPU by train_lora.py) x 2 bytes (bf16) x 1.2 overhead = 134 GB (cloud_train.estimate's formula): "
                 "the weights alone are about 112 GB, the rest is the adapter, its optimizer state and activations",
        "basis_ple_offload": "35B main parameters x 2 bytes (bf16) x 1.2 overhead = 84 GB (cloud_train.estimate's "
                             "formula with ple_offload: the 20.5B-parameter PLE table is taken to stay off the GPU)",
        "suggest": "one H200 (141 GB), two 80 GB GPUs (H100 or A100) on one machine, or a B200 (180 GB) for more "
                   "room; one 80 GB GPU or a 128 GB DGX Spark is enough only with ple_offload, for a trainer that "
                   "keeps the PLE table off the GPU",
    },
    "glm": {
        "name": "GLM-5.3-Flash", "hf_id": "zai-org/GLM-5.3-Flash",
        "params_total": 320e9, "params_active": 18e9, "params_main": 320e9, "params_ple": 0,
        "weights_gb": 640.0, "need_gb": 768.0,
        "basis": "320B parameters x 2 bytes (bf16) x 1.2 overhead = 768 GB (cloud_train.estimate's formula; all 320B "
                 "count for memory, only the 18B active ones for time): 640 GB "
                 "of weights plus activations, the adapter's optimizer state and CUDA context on every GPU. 4-bit "
                 "QLoRA isn't an option: Unsloth doesn't support it for MoE models",
        "suggest": "eight GPUs of the H200 (141 GB) or B200 (180 GB) class on ONE machine; 8x H100 80GB holds only "
                   "640 GB, not enough for the 16-bit weights plus working memory",
    },
}

#: Doc pages the implementation followed or points people to (see the module docstring for what was re-checked).
DOCS = [
    "https://github.com/RsyncProject/rsync/blob/c407ce686da9461046bc7786daefe57d1aba6c0d/rsync.1.md",
    "https://github.com/openssh/openssh-portable/blob/2998435b4271ef9941e63ebb1d8b258af2939ef2/ssh.c",
    "https://man.openbsd.org/ssh_config",
    "https://docs.runpod.io/pods/configuration/use-ssh",
    "https://docs.lambda.ai/public-cloud/on-demand/",
    "https://docs.vast.ai/instances/sshscp",
]


class RunResult(NamedTuple):
    """What a runner returns for one command: exit code, standard output, standard error (all text)."""
    returncode: int
    stdout: str
    stderr: str


Runner = Callable[..., RunResult]


def subprocess_runner(argv: list[str], *, input: str | None = None, timeout: float | None = None) -> RunResult:
    """Run `argv` (a list: no shell is involved locally) and capture its output as text."""
    p = subprocess.run(argv, input=input, capture_output=True, text=True, timeout=timeout,
                       stdin=None if input is not None else subprocess.DEVNULL)
    return RunResult(p.returncode, p.stdout, p.stderr)


class SSHError(RuntimeError):
    """A remote step failed (can't log in, rsync failed, the box refused): the message says what to do."""


def _now_stamp() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%d-%H%M%S")


def _now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _fill(template: str, **values: str) -> str:
    """Put already-quoted values into a shell template's @NAME@ slots in ONE pass (so a value that happens to contain
    "@OTHER@" is never substituted again)."""
    def sub(m: re.Match) -> str:
        return values[m.group(1)]
    return re.sub(r"@([A-Z0-9_]+)@", sub, template)


# ---------------------------------------------------------------------------------------------- secrets screening


def _harmless(value: str) -> bool:
    v = value.strip().strip("'\"")
    return bool(_HARMLESS_VALUE_RE.match(v)) or v.startswith("$") or v.startswith(("/", "~/", "./", "../"))


def _secret_reason(text: str) -> str | None:
    """Why `text` looks like it carries a credential, in words that never include the value itself; None if not."""
    if not text:
        return None
    if _SECRET_VALUE_RE.search(text):
        return "a token-shaped value"
    if _URL_CRED_RE.search(text):
        return "a password in a URL"
    for m in _ASSIGN_RE.finditer(text):
        if _SECRET_NAME_RE.search(m.group(1)) and not _harmless(m.group(2)):
            return f"a value for {m.group(1)}"
    return None


def _flag_secret_reason(tokens: list[str]) -> str | None:
    """A secret-looking flag with a value (--hub-token X, --wandb-api-key=X, --password X), in words that never
    include the value; None if there's none."""
    for i, t in enumerate(tokens):
        if not t.startswith("-"):
            continue
        name, eq, val = t.lstrip("-").partition("=")
        if not name or not _SECRET_NAME_RE.search(name.replace("-", "_")):
            continue
        if eq:
            value = val
        elif i + 1 < len(tokens) and not tokens[i + 1].startswith("-"):
            value = tokens[i + 1]
        else:
            continue
        if not _harmless(value):
            return f"a value after --{name}"
    return None


def _refuse_secrets(what: str, *texts: str, tokens: list[str] | None = None) -> None:
    """Refuse a value that looks like it carries a credential: it would be kept in the job record, shown in the plan,
    put on an ssh command line and written on the box. The message never repeats the value."""
    reason = next((r for r in (_secret_reason(t) for t in texts if t) if r), None)
    if reason is None and tokens:
        reason = _flag_secret_reason(tokens)
    if reason:
        raise ValueError(f"{what} looks like it holds a credential ({reason}). Periscope keeps {what} in the job "
                         f"record and sends it to the box, so put secrets on the box yourself (e.g. "
                         f"huggingface-cli login there, or export them in the box's ~/.bashrc) and refer to them as "
                         f"\"$NAME\" if a command needs one")


def _tokens(value: Any, what: str) -> list[str]:
    """A command given as a list of strings, or as one string split the way a POSIX shell would (quotes respected,
    nothing expanded). Each token is quoted again before it reaches the box, so `$(...)` stays literal text. Values
    that look like credentials are refused first, so even a split error can't echo one."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        out = [str(v) for v in value]
    elif isinstance(value, str):
        _refuse_secrets(what, value)
        try:
            out = shlex.split(value)
        except ValueError as e:
            raise ValueError(f"{what}: the quotes don't balance ({e}); check them") from None
    else:
        raise ValueError(f"{what} must be a string or a list of strings")
    for t in out:
        if "\x00" in t or "\n" in t:
            raise ValueError(f"{what}: words can't contain NUL or newline characters")
    _refuse_secrets(what, *out, tokens=out)
    return out


def _bash_syntax_error(script: str) -> str | None:
    """The first syntax error `bash -n` finds in `script` (read from stdin, nothing run), or None. None too when bash
    isn't installed here (the box still logs the error in train.log)."""
    if not script or not script.strip():
        return None
    bash = shutil.which("bash")
    if not bash:
        return None
    try:
        p = subprocess.run([bash, "-n"], input=script, capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if p.returncode == 0:
        return None
    lines = [re.sub(r"^\S*bash: ", "", ln) for ln in (p.stderr or "").splitlines() if ln.strip()]
    return lines[0] if lines else f"bash -n exited with code {p.returncode}"


# ---------------------------------------------------------------------------------------------- small helpers


def _rsync_quote(arg: str) -> str:
    """Quote one word of the `rsync -e` command the way rsync's own splitter reads it (rsync.1.md, --rsh): words are
    split on spaces; inside single quotes a doubled single quote is one literal quote; no backslash escapes."""
    if arg and re.fullmatch(r"[A-Za-z0-9_@%+=:,./~-]+", arg):
        return arg
    return "'" + arg.replace("'", "''") + "'"


def _scrub(text: str, creds: dict | None) -> str:
    """Remove any credential values from text before it goes into an error, a log line or a record."""
    if not text:
        return text
    for v in (creds or {}).values():
        if isinstance(v, str) and len(v) >= 4:
            text = text.replace(v, "[redacted]")
    return text


def _on_off(value: Any, name: str) -> bool:
    """A strict on/off option (bool, 0/1, or true/false, yes/no, on/off as text): anything else raises ValueError,
    so a typo never shrinks a memory figure the way _flag's "anything but no" reading would."""
    if value is None or value == "" or isinstance(value, bool):
        return bool(value)
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    word = str(value).strip().lower()
    if word in ("1", "true", "yes", "on"):
        return True
    if word in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{name} must be true or false, not {value!r}")


def _flag(value: Any, default: bool = False) -> bool:
    """An on/off option that may arrive as a bool or as text from a command line or a form ("false", "0", "no")."""
    if value is None or value == "":
        return default
    if isinstance(value, str):
        return value.strip().lower() not in ("0", "false", "no", "off")
    return bool(value)


def _tail_lines(text: str, n: int) -> str:
    lines = (text or "").rstrip("\n").splitlines()
    return "\n".join(lines[-n:])


def _parse_kv(text: str) -> dict[str, str]:
    """key=value lines (the last one wins); "adapter" lines are also collected, in order, under "adapters"."""
    out: dict[str, Any] = {}
    for line in (text or "").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            if re.fullmatch(r"[a-z_0-9]+", k.strip()):
                out[k.strip()] = v.strip()
                if k.strip() == "adapter":
                    out.setdefault("adapters", []).append(v.strip())
    return out


def _sections(stdout: str, mark: str) -> dict[str, str]:
    """Split a remote script's output at `\\n@@<mark>@@<name>\\n` lines: {"": what came first, name: text}. The mark
    is random per call, so a file name or log line on the box can't fake a section."""
    parts = (stdout or "").split(f"\n@@{mark}@@")
    out = {"": parts[0]}
    for part in parts[1:]:
        name, _, body = part.partition("\n")
        out[name.strip()] = body
    return out


def _within(child: str, parent: str) -> bool:
    """Whether the (real) path `child` is `parent` or inside it."""
    if child == parent:
        return True
    return child.startswith(parent.rstrip(os.sep) + os.sep)


def _safe_rel(path: str) -> bool:
    """A relative path from the box that is safe to ask rsync for and to name locally: no control characters, not
    absolute, no '.' or '..' parts."""
    if not path or _CONTROL_RE.search(path) or path.startswith("/"):
        return False
    return not any(p in ("", ".", "..") for p in path.split("/"))


def _check_job_dir(path: str) -> str | None:
    """Why `path` is not a safe job folder to delete or write into, or None when it is: absolute, no control
    characters, no '.' or '..' parts, and at least one folder below a folder named `periscope-jobs`."""
    if not isinstance(path, str) or not path:
        return "no job folder recorded"
    if _CONTROL_RE.search(path):
        return "the job folder's name holds control characters"
    if not path.startswith("/"):
        return f"{path!r} is not an absolute path"
    parts = path.rstrip("/").split("/")[1:]
    if any(p in ("", ".", "..") for p in parts):
        return f"{path!r} has empty, '.' or '..' parts"
    if "periscope-jobs" not in parts[:-1]:
        return f"{path!r} is not inside a 'periscope-jobs' folder"
    return None


def _job_id(job: dict) -> str:
    """The job record's id, checked (it is matched against the job folder's marker and the process environment)."""
    jid = job.get("job_id") if isinstance(job, dict) else None
    if not isinstance(jid, str) or not _JOB_ID_RE.match(jid):
        raise SSHError("this job record has no usable job_id (letters, digits, '.', '-', '_'), so Periscope can't "
                       "tell its folder and process on the box from anything else")
    return jid


def _launcher_pid(job: dict) -> str:
    """The pid submit saw when it started the run (the launcher, which becomes the run's shell), as text, or ""."""
    r = job.get("remote") or {}
    for k in ("launcher_pid", "pid"):
        v = r.get(k)
        if isinstance(v, int) and not isinstance(v, bool) and v > 1:
            return str(v)
        if isinstance(v, str) and v.isdigit() and int(v) > 1:
            return v
    return ""


def _remote_dir_expr(path: str) -> str:
    """A shell expression for the job folder the user asked for: `~/x` becomes "$HOME"/'x', everything else is quoted
    whole (a relative path is relative to the login folder, which is home)."""
    if not isinstance(path, str) or not path.strip():
        raise ValueError("remote_dir is empty")
    if _CONTROL_RE.search(path):
        raise ValueError("remote_dir can't contain control characters (newlines, tabs, ...)")
    parts = [p for p in path.split("/") if p]
    if "periscope-jobs" not in parts[:-1]:
        raise ValueError(f"remote_dir must be a folder inside a folder named 'periscope-jobs' (so forget can delete it "
                         f"safely), e.g. ~/periscope-jobs/my-run; got {path!r}")
    if any(p in (".", "..") for p in parts):
        raise ValueError("remote_dir can't contain '.' or '..' parts")
    if path == "~" or path.startswith("~/"):
        rest = path[2:].lstrip("/")
        return '"$HOME"/' + _q(rest)
    if path.startswith("~"):
        raise ValueError("remote_dir: write another user's home as an absolute path (~name/ isn't expanded)")
    return _q(path)


# ---------------------------------------------------------------------------------------------- ssh options


def _int_range(lo: int, hi: int) -> Callable[[str], str | None]:
    def check(v: str) -> str | None:
        if not v.strip().isdigit() or not lo <= int(v) <= hi:
            return f"must be a whole number from {lo} to {hi}"
        return None
    return check


def _one_of(*words: str) -> Callable[[str], str | None]:
    def check(v: str) -> str | None:
        return None if v.strip().lower() in words else f"must be one of {', '.join(words)}"
    return check


def _pattern(rx: str, what: str) -> Callable[[str], str | None]:
    c = re.compile(rx)

    def check(v: str) -> str | None:
        return None if c.fullmatch(v.strip()) and len(v) <= 2000 else f"must be {what}"
    return check


def _check_host_word(v: str) -> str | None:
    return None if _HOST_RE.match(v.strip()) else "must be a plain host name (letters, digits, '.', '-', '_')"


def _check_proxyjump(v: str) -> str | None:
    """ProxyJump: "none", or comma-separated [user@]host[:port] hops (an ssh:// prefix allowed), each checked like
    host and user."""
    if v.strip().lower() == "none":
        return None
    for hop in v.strip().split(","):
        m = re.fullmatch(r"(?:ssh://)?(?:([^@\s]+)@)?(\[[0-9A-Fa-f:.%A-Za-z_-]+\]|[^:@\[\]\s]+)(?::(\d{1,5}))?",
                         hop.strip())
        if not m:
            return "must be [user@]host[:port] hops separated by commas"
        user, host, port = m.groups()
        if user is not None and not _USER_RE.match(user):
            return "a hop's user isn't a valid user name"
        h = host[1:-1] if host.startswith("[") else host
        if not (_HOST_RE.match(h) or (host.startswith("[") and _IPV6_RE.match(h))):
            return "a hop's host isn't a host name or IP address"
        if port is not None and not 1 <= int(port) <= 65535:
            return "a hop's port is outside 1-65535"
    return None


def _check_known_hosts(v: str) -> str | None:
    """UserKnownHostsFile: "none", /dev/null, or files whose names start with "known" (known_hosts, known_hosts2,
    known-hosts-runpod) outside any *.d folder (ssh appends host keys to it, so it must not be a file a shell reads)."""
    try:
        words = shlex.split(v)
    except ValueError:
        return "the quotes don't balance"
    if not words:
        return "is empty"
    for w in words:
        if w in ("none", "/dev/null"):
            continue
        p = Path(os.path.expanduser(w))
        if not p.name.lower().startswith("known"):
            return "must name a known_hosts file (its name starting with 'known'), /dev/null or none"
        if any(part.endswith(".d") for part in p.parts[:-1]) and ".ssh" not in p.parts:
            return "can't be inside a *.d folder (shells and services read files from those)"
    return None


def _check_path_value(v: str) -> str | None:
    return None if v.strip() and not v.strip().startswith("-") else "must be a file path"


#: The ssh -o options Periscope passes (lower-case name -> (ssh's spelling, value check)). Everything else is refused.
_SSH_OPTION_RULES: dict[str, tuple[str, Callable[[str], str | None]]] = {
    "proxyjump": ("ProxyJump", _check_proxyjump),
    "serveraliveinterval": ("ServerAliveInterval", _int_range(0, 3600)),
    "serveralivecountmax": ("ServerAliveCountMax", _int_range(0, 1000)),
    "connectionattempts": ("ConnectionAttempts", _int_range(1, 100)),
    "compression": ("Compression", _one_of("yes", "no")),
    "tcpkeepalive": ("TCPKeepAlive", _one_of("yes", "no")),
    "checkhostip": ("CheckHostIP", _one_of("yes", "no")),
    "hashknownhosts": ("HashKnownHosts", _one_of("yes", "no")),
    "updatehostkeys": ("UpdateHostKeys", _one_of("yes", "no")),
    "addressfamily": ("AddressFamily", _one_of("any", "inet", "inet6")),
    "ipqos": ("IPQoS", _pattern(r"[A-Za-z0-9]+(?: [A-Za-z0-9]+)?", "one or two QoS words")),
    "hostkeyalias": ("HostKeyAlias", _check_host_word),
    "userknownhostsfile": ("UserKnownHostsFile", _check_known_hosts),
    "certificatefile": ("CertificateFile", _check_path_value),
    "ciphers": ("Ciphers", _pattern(r"[+\-^]?[A-Za-z0-9@._*,+-]+", "a list of algorithm names")),
    "macs": ("MACs", _pattern(r"[+\-^]?[A-Za-z0-9@._*,+-]+", "a list of algorithm names")),
    "kexalgorithms": ("KexAlgorithms", _pattern(r"[+\-^]?[A-Za-z0-9@._*,+-]+", "a list of algorithm names")),
    "hostkeyalgorithms": ("HostKeyAlgorithms", _pattern(r"[+\-^]?[A-Za-z0-9@._*,+-]+", "a list of algorithm names")),
    "pubkeyacceptedalgorithms": ("PubkeyAcceptedAlgorithms",
                                 _pattern(r"[+\-^]?[A-Za-z0-9@._*,+-]+", "a list of algorithm names")),
    "pubkeyacceptedkeytypes": ("PubkeyAcceptedKeyTypes",
                               _pattern(r"[+\-^]?[A-Za-z0-9@._*,+-]+", "a list of algorithm names")),
    "preferredauthentications": ("PreferredAuthentications", _pattern(r"[a-z0-9,-]+", "a list of method names")),
    "pubkeyauthentication": ("PubkeyAuthentication", _one_of("yes", "no", "unbound", "host-bound")),
    "loglevel": ("LogLevel", _one_of("quiet", "fatal", "error", "info", "verbose", "debug", "debug1", "debug2",
                                     "debug3")),
}
#: The ssh option names Periscope passes, as ssh spells them.
ALLOWED_SSH_OPTIONS = tuple(sorted(name for name, _ in _SSH_OPTION_RULES.values()))


def _check_ssh_option(key: Any, value: Any, host: str) -> tuple[str, str]:
    """(ssh's spelling, value) for one allowed `-o Key=Value`, or ValueError saying why it isn't passed. The message
    never repeats the value."""
    k, v = str(key).strip(), str(value)
    if not _OPT_KEY_RE.match(k):
        raise ValueError(f"ssh option name {k!r} isn't a plain word")
    low = k.lower()
    if _CONTROL_RE.search(v):
        raise ValueError(f"ssh option {k}'s value can't contain control characters")
    if low in _OWN_SSH_OPTIONS:
        raise ValueError(f"set {k} with Periscope's own option for it ({_OWN_SSH_OPTIONS[low]}), not ssh_options")
    if low in REFUSED_SSH_OPTIONS:
        raise ValueError(f"the ssh option {k} can run commands, open forwards or send settings on this machine, so "
                         f"Periscope never passes it (from options or from a job record); if you need it, put it in "
                         f"~/.ssh/config under 'Host {host}'")
    rule = _SSH_OPTION_RULES.get(low)
    if rule is None:
        raise ValueError(f"Periscope doesn't pass the ssh option {k}; allowed are {', '.join(ALLOWED_SSH_OPTIONS)}. "
                         f"Put anything else in ~/.ssh/config under 'Host {host}'")
    name, check = rule
    _refuse_secrets(f"ssh option {name}", v)
    problem = check(v)
    if problem:
        raise ValueError(f"ssh option {name} {problem}")
    return name, v.strip()


#: Shell functions shared by the scripts that look at the job's process. JOB is the job id; `ours PID` says whether
#: PID is a live process started for THIS job (its environment holds PERISCOPE_JOB=<id>), so a pid file that outlived
#: its process (after a restart the number may belong to something else) is never trusted. pid 1 and below never are.
_OURS_FN = r"""JOB=@JOB@
alive() {
  kill -0 "$1" 2>/dev/null || return 1
  if [ -r "/proc/$1/stat" ]; then
    case "$(sed 's/.*) //' "/proc/$1/stat" 2>/dev/null | cut -c1)" in Z|X) return 1 ;; esac
  fi
  return 0
}
ours() {
  case "$1" in ''|*[!0-9]*) return 1 ;; esac
  [ "${#1}" -le 10 ] && [ "$1" -gt 1 ] 2>/dev/null || return 1
  alive "$1" || return 1
  if [ -d "/proc/$1" ]; then
    tr '\0' '\n' < "/proc/$1/environ" 2>/dev/null | grep -qxF "PERISCOPE_JOB=$JOB" || return 1
  fi
  return 0
}
mine() { [ "$(head -c 300 .periscope-job 2>/dev/null | tr -d '\n')" = "$JOB" ]; }"""


@dataclass
class _Conn:
    """How to reach one box. Everything here is checked when it's built; argv lists are made from it."""
    host: str
    user: str | None = None
    port: int | None = None
    identity_file: str | None = None
    strict: str = "accept-new"
    control: bool = False
    connect_timeout: int = 15
    extra: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_options(cls, o: dict) -> "_Conn":
        host = o.get("host")
        if not host or not isinstance(host, str):
            raise ValueError("no machine given: pass host (the box's address), and user/port/identity_file if "
                             "your provider gave them")
        host = host.strip()
        user = o.get("user")
        if "@" in host:
            u, host = host.rsplit("@", 1)
            user = user or u
        if host.startswith("[") and host.endswith("]"):
            host = host[1:-1]
        if not (_HOST_RE.match(host) or _IPV6_RE.match(host)):
            raise ValueError(f"host {host!r} isn't a host name or IP address (letters, digits, '.', '-', '_'; it "
                             f"can't start with '-')")
        if user is not None:
            user = str(user).strip()
            if not _USER_RE.match(user):
                raise ValueError(f"user {user!r} isn't a valid user name (letters, digits, '.', '-', '_')")
        port = o.get("port")
        if port not in (None, ""):
            try:
                port = int(port)
            except (TypeError, ValueError):
                raise ValueError(f"port must be a number, not {port!r}") from None
            if not 1 <= port <= 65535:
                raise ValueError(f"port {port} is outside 1-65535")
        else:
            port = None
        ident = o.get("identity_file")
        if ident not in (None, ""):
            ident = str(ident)
            if _CONTROL_RE.search(ident):
                raise ValueError("identity_file can't contain control characters")
            ident = os.path.expanduser(ident)
        else:
            ident = None
        strict = str(o.get("strict_host_key_checking") or "accept-new")
        if strict not in ("accept-new", "yes", "no"):
            raise ValueError("strict_host_key_checking must be 'accept-new', 'yes' or 'no'")
        raw = o.get("ssh_options") or {}
        if not isinstance(raw, dict):
            raise ValueError("ssh_options must be a mapping of option name -> value")
        extra: dict[str, str] = {}
        for k, v in raw.items():
            name, val = _check_ssh_option(k, v, host)
            extra[name] = val
        try:
            timeout = int(o.get("connect_timeout") or 15)
        except (TypeError, ValueError):
            raise ValueError("connect_timeout must be a number of seconds") from None
        return cls(host=host, user=user, port=port, identity_file=ident, strict=strict,
                   control=_flag(o.get("control_master")), connect_timeout=max(1, timeout), extra=extra)

    @classmethod
    def from_job(cls, job: dict, cfg: dict) -> "_Conn":
        """The connection a job record names (checked exactly like options: a record from a shared folder can't
        smuggle in an option that runs commands here), with the provider's own settings filling the gaps."""
        r = dict(job.get("remote") or {})
        merged = {k: v for k, v in cfg.items() if k in ("identity_file", "ssh_options", "control_master",
                                                         "connect_timeout", "strict_host_key_checking")}
        for k in ("host", "user", "port", "identity_file", "strict_host_key_checking", "control_master",
                  "ssh_options", "connect_timeout"):
            if r.get(k) not in (None, ""):
                merged[k] = r[k]
        return cls.from_options(merged)

    def ssh_options(self) -> list[str]:
        """The ssh arguments before the host (shared by ssh and rsync's -e). Safe settings come first: ssh keeps the
        first value it gets for each option, so neither ssh_options nor ~/.ssh/config can turn them back on."""
        a = ["-o", "BatchMode=yes", "-o", f"StrictHostKeyChecking={self.strict}",
             "-o", f"ConnectTimeout={self.connect_timeout}",
             "-o", "ForwardX11=no", "-o", "ForwardAgent=no", "-o", "ClearAllForwardings=yes",
             "-o", "PermitLocalCommand=no", "-o", "Tunnel=no", "-o", "RequestTTY=no"]
        if "ServerAliveInterval" not in self.extra:
            a += ["-o", "ServerAliveInterval=15"]
        if "ServerAliveCountMax" not in self.extra:
            a += ["-o", "ServerAliveCountMax=4"]
        if self.control:
            a += ["-o", "ControlMaster=auto", "-o", "ControlPath=~/.ssh/periscope-%C", "-o", "ControlPersist=120"]
        for k, v in sorted(self.extra.items()):
            a += ["-o", f"{k}={v}"]
        if self.port:
            a += ["-p", str(self.port)]
        if self.identity_file:
            a += ["-i", self.identity_file, "-o", "IdentitiesOnly=yes"]
        if self.user:
            a += ["-l", self.user]
        return a

    def ssh(self, script: str, login: bool = False) -> list[str]:
        """argv for running `script` with bash on the box. ssh joins everything after the host into one string for
        the remote login shell, so the script is passed as ONE word, quoted: `bash -c '<script>'`."""
        return ["ssh", *self.ssh_options(), "--", self.host, ("bash -lc " if login else "bash -c ") + _q(script)]

    def rsh(self) -> str:
        """The `rsync -e` value: the same ssh command, quoted for rsync's splitter."""
        return " ".join(_rsync_quote(a) for a in ["ssh", *self.ssh_options()])

    def remote(self, path: str) -> str:
        """An rsync remote spec `[user@]host:path` (IPv6 hosts in brackets)."""
        h = f"[{self.host}]" if ":" in self.host else self.host
        return f"{self.user + '@' if self.user else ''}{h}:{path}"

    def display(self) -> str:
        return f"{self.user + '@' if self.user else ''}{self.host}{':' + str(self.port) if self.port else ''}"

    def record(self) -> dict:
        """What a job record keeps to reach the box again (no secrets: an identity file is a path, not a key)."""
        return {"host": self.host, "user": self.user, "port": self.port, "identity_file": self.identity_file,
                "strict_host_key_checking": self.strict, "control_master": self.control,
                "ssh_options": dict(self.extra), "connect_timeout": self.connect_timeout}


def _core():
    """cloud_train, if it's importable (it isn't needed for anything but the shared estimate)."""
    try:
        from .. import cloud_train  # noqa: PLC0415 — lazy: cloud_train imports the providers
        return cloud_train
    except Exception:  # noqa: BLE001
        return None


def _recipe_model(recipe: dict, options: dict) -> tuple[str | None, str]:
    """(family 'qwen4' | 'glm' | None, base model id) read from the recipe (several layouts tolerated)."""
    texts: list[str] = []
    base_id = ""
    for key in ("base_hf", "base_model", "base_model_id", "hf_model", "base", "model", "family", "name"):
        v = recipe.get(key)
        if isinstance(v, str):
            texts.append(v)
            if not base_id and key in ("base_hf", "base_model", "base_model_id", "hf_model") and v.strip():
                base_id = v.strip()
        elif isinstance(v, dict):
            for k2, x in v.items():
                if isinstance(x, str):
                    texts.append(x)
                    if not base_id and k2 in ("hf", "base_hf", "id", "hf_id", "repo") and x.strip():
                        base_id = x.strip()
    fam = options.get("family")
    if not fam:
        blob = " ".join(texts).lower()
        fam = "qwen4" if re.search(r"qwen[-_ ]?4", blob) else "glm" if "glm" in blob else None
    fam = fam if fam in MODEL_FACTS else None
    if not base_id and fam:
        base_id = MODEL_FACTS[fam]["name"]
    return fam, base_id


def _recipe_train_args(recipe: dict) -> list[str]:
    """The arguments the recipe's own train command gives train_lora.py (recipe.json "commands"."train", as `lora
    recipe` writes it: --base, --data, --out adapter and the LoRA settings), or [] when the recipe has none."""
    cmds = (recipe or {}).get("commands")
    cmd = cmds.get("train") if isinstance(cmds, dict) else None
    if not isinstance(cmd, str) or not cmd.strip():
        return []
    try:
        words = shlex.split(cmd.replace("\\\n", " "))
    except ValueError:
        return []
    for i, w in enumerate(words):
        if w == "train_lora.py" or w.endswith("/train_lora.py"):
            return words[i + 1:]
    return []


def _last_value(args: list[str], flag: str) -> str | None:
    """The value argparse would keep for `flag` (its last occurrence, as `--flag V` or `--flag=V`)."""
    val = None
    for i, a in enumerate(args):
        if a == flag and i + 1 < len(args):
            val = args[i + 1]
        elif a.startswith(flag + "="):
            val = a.split("=", 1)[1]
    return val


def _read_recipe(recipe_dir: Path) -> dict:
    try:
        data = json.loads((recipe_dir / "recipe.json").read_text("utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _privacy(recipe: dict, recipe_dir: Path) -> dict:
    """{"private", "why"}: cloud_train.recipe_privacy's rule (the one its consent lock uses), so the plan's note
    agrees with the consent. Without the core, data/manifest.json's "private" decides."""
    try:
        from ..cloud_train import recipe_privacy  # noqa: PLC0415
        got = recipe_privacy(recipe or {}, recipe_dir)
        return {"private": bool(got.get("private")), "why": got.get("why")}
    except ImportError:
        try:
            m = json.loads((recipe_dir / "data" / "manifest.json").read_text("utf-8"))
            return {"private": bool(m.get("private") or m.get("personal_copy_packs")), "why": None}
        except (OSError, ValueError, AttributeError):
            return {"private": True, "why": "data/manifest.json can't be read"}


def _describe(rel: str) -> str:
    names = {
        "recipe.json": "recipe settings", "train_lora.py": "training script", "README.md": "recipe notes",
        "convert_and_serve.sh": "convert-and-serve script (not run on the box)",
        "data/train.jsonl": "training chats from your packs", "data/prefs.jsonl": "preference pairs from your packs",
        "data/heldout.json": "held-out test questions (kept out of training, for a fair score)",
        "data/manifest.json": "data manifest", "data/dropped.jsonl": "examples left out and why",
    }
    if rel in names:
        return names[rel]
    if re.fullmatch(r"requirements[^/]*\.txt", rel):
        return "Python package list"
    if rel.startswith("data/"):
        return "training data"
    return "recipe file"


def _private_target(real: str) -> str | None:
    """The private home folder (~/.ssh, ~/.periscope, ...) that `real` lies in, or None."""
    home = os.path.realpath(os.path.expanduser("~"))
    for d in _PRIVATE_HOME_DIRS:
        base = os.path.join(home, d)
        if _within(real, base):
            return "~/" + d
    return None


def _outside_why(real: str, root_real: str, home: str, folder: bool) -> str | None:
    """Why a file or folder a link leads to (real path `real`, outside the recipe) must not be sent, or None. Anything
    inside the recipe folder itself is fine."""
    if _within(real, root_real):
        return None
    pt = _private_target(real)
    if pt:
        return f"a link into {pt}, where keys and credentials live"
    if folder and (real == home or real == os.sep or _within(root_real, real)):
        return "a link to your home folder, the root folder or a folder holding the recipe: far too much to send"
    if _within(real, home):
        first = os.path.relpath(real, home).split(os.sep)
        hidden = next((p for p in first if p.startswith(".")), None)
        if hidden:
            return f"a link into a hidden folder of your home (~/{hidden}), where keys and settings live"
        return None
    for s in _SYSTEM_DIRS:
        if _within(real, s):
            return f"a link into {s}, a system folder"
    return None


def _upload_files(recipe_dir: Path, extra_exclude: list[str] | None = None) -> tuple[list[dict], list[str]]:
    """Every file the box will receive, as [{"rel", "path", "bytes", "link_to"?}], and what was left out and why.
    Links are followed (the contents are sent, never the link; "link_to" names the real file) unless they lead
    somewhere private (see _outside_why); folders reached twice through links are walked once."""
    import fnmatch  # noqa: PLC0415

    root = recipe_dir.resolve()
    root_real = os.path.realpath(root)
    home = os.path.realpath(os.path.expanduser("~"))
    files: list[dict] = []
    skipped: list[str] = []
    seen_dirs: set[str] = set()
    for cur, dirs, names in os.walk(root, followlinks=True):
        real = os.path.realpath(cur)
        if real in seen_dirs:
            dirs[:] = []
            continue
        seen_dirs.add(real)
        rel_dir = os.path.relpath(cur, root)
        rel_dir = "" if rel_dir == "." else rel_dir.replace(os.sep, "/")
        keep = []
        for d in sorted(dirs):
            rel = f"{rel_dir}/{d}" if rel_dir else d
            if (not rel_dir and d == "cloud") or d in SKIP_DIRS:
                why = "not needed for training"
            elif os.path.isfile(os.path.join(cur, d, "adapter_config.json")):
                # An adapter trained here before (train_lora.py --out adapter): the box writes its own, and fetch
                # must not mistake this copy for the job's result.
                why = "an adapter from an earlier run on this machine: training on the box writes its own"
            elif d.startswith("."):
                why = "a hidden folder: not needed for training, and where keys and settings usually live"
            elif _CONTROL_RE.search(rel):
                why = "its name holds control characters"
            else:
                why = _outside_why(os.path.realpath(os.path.join(cur, d)), root_real, home, folder=True)
            if why:
                skipped.append(f"{rel}/ ({why})")
            else:
                keep.append(d)
        dirs[:] = keep
        for n in sorted(names):
            rel = f"{rel_dir}/{n}" if rel_dir else n
            full = Path(cur) / n
            why = None
            if _CONTROL_RE.search(rel):
                why = "its name holds control characters"
            elif n.startswith("."):
                why = "a hidden file: not needed for training, and where keys and settings usually live"
            elif not rel_dir and n in RESERVED:
                why = "the job uses this name for its own bookkeeping"
            elif _CRED_NAME_RE.match(n):
                why = "its name looks like a key or credentials file"
            elif Path(n).suffix.lower() in SKIP_SUFFIXES:
                why = "weight or cache file (the box downloads the base model itself)"
            elif not rel_dir and fnmatch.fnmatch(n, "eval-*.json"):
                why = "evaluation report (not needed for training)"
            elif rel in LOCAL_DATA_FILES:
                why = LOCAL_DATA_FILES[rel]
            elif any(fnmatch.fnmatch(rel, pat) for pat in (extra_exclude or [])):
                why = "excluded by options"
            elif not full.is_file():
                why = "not a regular file (or a broken link)"
            else:
                why = _outside_why(os.path.realpath(full), root_real, home, folder=False)
            if why:
                skipped.append(f"{rel} ({why})")
                continue
            entry = {"rel": rel, "path": str(full), "bytes": full.stat().st_size}
            freal = os.path.realpath(full)
            if freal != os.path.join(root_real, *rel.split("/")):
                entry["link_to"] = freal
            files.append(entry)
    files.sort(key=lambda f: f["rel"])
    return files, skipped


#: nvidia-smi GPU names -> cloud_train.GPU_SPECS keys, most specific first (GH200 before H200, L40S before L40
#: before L4).
_GPU_PATTERNS = (
    ("GB10-128GB", r"\bGB10\b"), ("GH200-96GB", r"\bGH200\b"), ("B200-180GB", r"\bB200\b"),
    ("H200-141GB", r"\bH200\b"), ("H100-80GB", r"\bH100\b"), ("A100-80GB", r"\bA100\b.*\b80\s*GB"),
    ("A100-40GB", r"\bA100\b"), ("L40S-48GB", r"\bL40S\b"), ("L40-48GB", r"\bL40\b"), ("L4-24GB", r"\bL4\b"),
    ("A10G-24GB", r"\bA10G\b"), ("RTX-PRO-6000-96GB", r"\bRTX PRO 6000\b"),
)


def _gpu_key(name: str) -> str | None:
    """A GPU name from nvidia-smi as cloud_train.estimate's key ('NVIDIA H100 80GB HBM3' -> 'H100-80GB'), or None
    for a GPU its table doesn't have."""
    for key, pat in _GPU_PATTERNS:
        if re.search(pat, name or "", re.I):
            return key
    return None


def parse_probe(stdout: str) -> dict:
    """Read the probe's output: key=value lines and `gpu: <name>, <memory.total>` lines from nvidia-smi
    (`--query-gpu=name,memory.total --format=csv,noheader`, e.g. "NVIDIA H100 80GB HBM3, 81559 MiB"; a unified-memory
    GPU like the GB10 reports "[N/A]")."""
    kv = _parse_kv(stdout)
    gpus = []
    errors = []
    for line in (stdout or "").splitlines():
        if not line.startswith("gpu: "):
            continue
        body = line[5:].strip()
        if "," not in body:
            errors.append(body)
            continue
        name, mem = body.rsplit(",", 1)
        m = re.search(r"([\d.]+)\s*MiB", mem)
        gpus.append({"name": name.strip(), "memory_gb": round(float(m.group(1)) * 1048576 / 1e9, 1) if m else None})
    memtotal = kv.get("memtotal_kb")
    disk = kv.get("disk_free_kb")
    return {
        "reached": kv.get("periscope_probe") == "1",
        "user": kv.get("user") or None, "hostname": kv.get("hostname") or None,
        "rsync": kv.get("rsync") == "1", "setsid": kv.get("setsid") == "1",
        "python": kv.get("python") or None, "nvidia_smi": kv.get("nvidia_smi") != "0",
        "gpus": gpus, "gpu_errors": errors,
        "ram_gb": round(int(memtotal) * 1024 / 1e9, 1) if memtotal and memtotal.isdigit() else None,
        "disk_free_gb": round(int(disk) * 1024 / 1e9, 1) if disk and disk.isdigit() else None,
        "hf_cache": kv.get("hf_cache") or None,
    }


def gpu_fit(probe: dict, need_gb: float | None, gpus: int | None = None) -> dict:
    """Add up the box's GPU memory (the first `gpus` GPUs when given) and compare it with `need_gb`.
    verdict: "fits" (need <= 95% of the total), "tight" (within the total, under 5% to spare), "too small",
    or "unknown" (no GPUs read, or no need known). A GPU without its own memory figure (unified memory) is counted
    as the machine's RAM, once."""
    found = list(probe.get("gpus") or [])
    out: dict[str, Any] = {"gpus_found": len(found), "need_gb": need_gb, "problems": []}
    if gpus:
        if gpus > len(found):
            out["problems"].append(f"you asked for {gpus} GPUs but the box has {len(found)}")
        found = found[:gpus]
    total = 0.0
    unified = False
    for g in found:
        if g.get("memory_gb"):
            total += g["memory_gb"]
        elif not unified and probe.get("ram_gb"):
            total += probe["ram_gb"]
            unified = True
    names: dict[str, int] = {}
    for g in found:
        names[g["name"]] = names.get(g["name"], 0) + 1
    out.update({"gpus_used": len(found), "memory_gb": round(total, 1), "unified_memory": unified,
                "summary": ", ".join(f"{c}x {n}" for n, c in names.items()) or "no GPUs"})
    if not found or not total or not need_gb:
        out["verdict"] = "unknown"
    elif need_gb <= 0.95 * total:
        out["verdict"] = "fits"
    elif need_gb <= total:
        out["verdict"] = "tight"
    else:
        out["verdict"] = "too small"
    return out


def rental_instructions(family: str | None, recipe_dir: Path | str, gpus: int | None = None) -> list[str]:
    """Short, provider-agnostic steps for renting a box and pointing Periscope at it."""
    fam = MODEL_FACTS.get(family or "")
    n = gpus or (8 if family == "glm" else 1)
    what = fam["suggest"] if fam else f"{n} GPU(s) with enough memory for your model"
    cmd = ("python -m periscope.packs lora cloud submit " + _q(str(recipe_dir)) +
           " --provider ssh --host HOST --user USER --port PORT --i-understand-this-uploads-my-data")
    return [
        f"What to rent: {what}.",
        "RunPod, Lambda, Vast.ai, CoreWeave or any other: add your SSH public key (~/.ssh/id_ed25519.pub) in the "
        "provider's settings, start an instance with that many GPUs and SSH access (a PyTorch image saves install "
        "time), and note the address, user and port it shows. RunPod and Vast.ai usually give root and a "
        "non-standard port; Lambda usually gives ubuntu on port 22.",
        "Check first with: python -m periscope.packs lora cloud check ssh --host HOST --user USER --port PORT",
        f"Then plan with the same --host/--user/--port (lora cloud plan ... --provider ssh), read what it would send, "
        f"and run: {cmd} (add --allow-private-data when the plan says the data holds text from books you own)",
        "Stop or destroy the instance when the adapter is back (lora cloud fetch, then lora cloud forget): rented "
        "GPUs bill by the hour whether they train or not.",
    ]


_PROBE = r"""echo periscope_probe=1
echo "user=$(id -un 2>/dev/null)"
echo "hostname=$(hostname 2>/dev/null)"
if command -v rsync >/dev/null 2>&1; then echo rsync=1; else echo rsync=0; fi
if command -v setsid >/dev/null 2>&1; then echo setsid=1; else echo setsid=0; fi
if command -v @PY0@ >/dev/null 2>&1; then echo "python=$(@PY@ --version 2>&1 | head -n 1)"; else echo python=; fi
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | sed 's/^/gpu: /'
else
  echo nvidia_smi=0
fi
awk '/^MemTotal:/ {print "memtotal_kb=" $2}' /proc/meminfo 2>/dev/null
hf="${HF_HOME:-$HOME/.cache/huggingface}"
echo "hf_cache=$hf"
p="$hf"
while [ ! -e "$p" ] && [ "$p" != "/" ] && [ "$p" != "." ]; do p=$(dirname -- "$p"); done
df -Pk -- "$p" 2>/dev/null | awk 'NR==2 {print "disk_free_kb=" $4}'
"""

#: Make the job folder: refuse one that already holds anything (Periscope deletes only folders it made), refuse a
#: symlink, check where it really is, and write the marker naming the job.
_MKDIR = r"""set -u
d=@DIR@
if [ -L "$d" ]; then echo 'periscope: the job folder is a symbolic link; pick another remote_dir' >&2; exit 6; fi
if [ -e "$d" ]; then
  if [ ! -d "$d" ]; then echo 'periscope: something that is not a folder is already at remote_dir' >&2; exit 6; fi
  if [ -n "$(ls -A -- "$d" 2>/dev/null | head -c 1)" ]; then
    echo "periscope: the folder already exists and isn't empty; Periscope only uses (and later deletes) a folder it made, so pick a new remote_dir" >&2
    exit 6
  fi
fi
mkdir -p -- "$d" || exit 3
cd -- "$d" || exit 3
r=$(pwd -P)
case "$r" in */periscope-jobs/?*) ;; *) echo 'periscope: the job folder resolves outside a periscope-jobs folder' >&2; exit 6 ;; esac
( set -o noclobber; printf '%s\n' @JOB@ > .periscope-job ) 2>/dev/null || { echo 'periscope: the folder is already in use' >&2; exit 6; }
echo "dir=$r"
"""

_START = r"""set -u
cd -- @DIR@ || exit 3
@OURS@
if ! mine; then echo 'periscope: the job folder lost its .periscope-job marker' >&2; exit 6; fi
if [ -e pid ] || [ -e exit_code ]; then echo 'periscope: this folder already holds a job' >&2; exit 6; fi
@WRITE_SETUP@
if command -v setsid >/dev/null 2>&1; then
  PERISCOPE_JOB="$JOB" setsid nohup bash -lc @INNER@ >wrapper.log 2>&1 </dev/null &
  echo pgroup=1
else
  PERISCOPE_JOB="$JOB" nohup bash -lc @INNER@ >wrapper.log 2>&1 </dev/null &
  echo pgroup=0
fi
echo "launcher_pid=$!"
i=0
while [ ! -s pid ] && [ "$i" -lt @WAIT_TICKS@ ]; do sleep 0.1; i=$((i+1)); done
if [ -s pid ]; then echo "pid=$(head -c 32 pid | tr -dc '0-9')"; else echo pid=; fi
"""

#: The run itself (inside `bash -lc`): checks for a cancel before setup and before training; the setup file is
#: sourced, so what it activates carries into training, and its syntax errors land in train.log.
_INNER = r"""cd -- @DIR@ || exit 3
echo $$ > pid.tmp && mv -f pid.tmp pid
(
  if [ -e cancelled ]; then echo "[periscope] cancelled before setup"; exit 130; fi
  echo "[periscope] job started $(date -u +%Y-%m-%dT%H:%M:%SZ) on $(hostname)"
@EXPORTS@
  echo setup > phase
  printf '%s\n' @SETUP_SHOW@
  if [ -s periscope-setup.sh ]; then
    . ./periscope-setup.sh || { rc=$?; echo "[periscope] setup failed with exit code $rc"; exit "$rc"; }
  fi
  cd -- @DIR@ || exit 3
  if [ -e cancelled ]; then echo "[periscope] cancelled before training"; exit 130; fi
  echo training > phase
  printf '%s\n' @TRAIN_SHOW@
  @TRAIN@
) > train.log 2>&1
rc=$?
echo "$rc" > exit_code.tmp && mv -f exit_code.tmp exit_code
"""

_STATUS = r"""d=@DIR@
if [ ! -d "$d" ]; then echo state=missing; exit 0; fi
cd -- "$d" || exit 4
@OURS@
if ! mine; then echo notours=1; exit 0; fi
if [ -e cancelled ]; then echo cancelled=1; fi
# the process first, then exit_code: the job writes exit_code before it exits, so a job that ends between the two
# reads is still seen as finished. A job that is just ending can also look gone for a moment while it still writes
# exit_code (bash may exec the final mv in place of itself, and /proc/PID/environ can't be read during an exec), so
# a process that looks gone with no exit_code yet is looked at once more, a second later.
if [ -f pid ]; then
  p=$(head -c 32 pid | tr -dc '0-9')
  echo "pid=$p"
  if ours "$p"; then echo alive=1
  elif [ ! -f exit_code ] && sleep 1 && [ ! -f exit_code ] && ours "$p"; then echo alive=1
  else echo alive=0; fi
else
  L=@LAUNCHER@
  if [ -n "$L" ]; then if ours "$L"; then echo launcher=1; else echo launcher=0; fi; fi
fi
if [ -f exit_code ]; then echo "exit_code=$(head -c 32 exit_code | tr -dc '0-9')"; fi
if [ -f phase ]; then echo "phase=$(head -c 16 phase | tr -dc 'a-z')"; fi
printf '\n@@%s@@adapters\n' @MARK@
find . -path ./data -prune -o -type f -name adapter_config.json -print0 2>/dev/null
printf '\n@@%s@@wrapper\n' @MARK@
tail -n 10 -- wrapper.log 2>/dev/null
printf '\n@@%s@@log\n' @MARK@
tail -n @TAIL@ -- train.log 2>/dev/null
exit 0
"""

_LOGS = r"""cd -- @DIR@ 2>/dev/null || { echo 'periscope: the job folder is gone' >&2; exit 4; }
tail -n @TAIL@ -- train.log 2>/dev/null
exit 0
"""

_FIND = r"""cd -- @DIR@ || exit 4
find . -path ./data -prune -o -type f \( -name adapter_config.json -o -name train_manifest.json \) -print0 2>/dev/null
"""

#: What fetch will copy: each final adapter folder's own entries (F regular file, D folder, L link; links and folders
#: are reported, never copied), the adapter files of an adapter written straight into the job folder, and extras.
_LIST = r"""cd -- @DIR@ || exit 4
shopt -s nullglob dotglob
for a in @FINALS@; do
  if [ "$a" = . ]; then
    for f in adapter_config.json adapter_model.safetensors adapter_model.bin; do
      if [ -f "$f" ] && [ ! -L "$f" ]; then printf 'F%s\0' "$f"; fi
    done
    continue
  fi
  for f in "$a"/*; do
    if [ -L "$f" ]; then printf 'L%s\0' "$f"
    elif [ -f "$f" ]; then printf 'F%s\0' "$f"
    elif [ -d "$f" ]; then printf 'D%s\0' "$f"
    fi
  done
done
for f in @EXTRA@; do
  if [ -L "$f" ]; then printf 'L%s\0' "$f"; elif [ -f "$f" ]; then printf 'F%s\0' "$f"; fi
done
"""

_CANCEL = r"""cd -- @DIR@ 2>/dev/null || { echo state=missing; exit 0; }
@OURS@
if ! mine; then echo notours=1; exit 0; fi
if [ -f exit_code ]; then echo "finished=$(head -c 32 exit_code | tr -dc '0-9')"; exit 0; fi
killtree() {
  for c in $(pgrep -P "$1" 2>/dev/null); do killtree "$c" "$2"; done
  kill "-$2" "$1" 2>/dev/null
}
stop() { kill "-$2" -- "-$1" 2>/dev/null || killtree "$1" "$2"; }
stopwait() {
  stop "$1" TERM
  i=0
  while ours "$1" && [ "$i" -lt 20 ]; do sleep 0.5; i=$((i+1)); done
  if ours "$1"; then stop "$1" KILL; sleep 0.5; echo killed=1; fi
  if ours "$1"; then echo still_alive=1; else echo stopped=1; fi
}
p=$(head -c 32 pid 2>/dev/null | tr -dc '0-9')
if [ -n "$p" ]; then
  if ours "$p"; then touch cancelled; stopwait "$p"; exit 0; fi
  echo gone=1; exit 0
fi
# no pid file yet: the run is still starting (a slow login profile). The marker stops it before setup and before
# training; then stop the launcher if it is still there.
touch cancelled
echo early=1
p=$(head -c 32 pid 2>/dev/null | tr -dc '0-9')
if [ -n "$p" ] && ours "$p"; then stopwait "$p"; exit 0; fi
L=@LAUNCHER@
if [ -n "$L" ] && ours "$L"; then stopwait "$L"; exit 0; fi
echo notstarted=1
"""

_FORGET = r"""d=@DIR@
case "$d" in */periscope-jobs/?*) ;; *) echo 'refused=not inside a periscope-jobs folder'; exit 0 ;; esac
if [ ! -e "$d" ] && [ ! -L "$d" ]; then echo gone=1; exit 0; fi
if [ -L "$d" ]; then echo 'refused=the job folder is a symbolic link'; exit 0; fi
r=$(cd -- "$d" && pwd -P) || { echo 'refused=cannot enter the job folder'; exit 0; }
case "$r" in */periscope-jobs/?*) ;; *) echo "refused=the job folder resolves outside periscope-jobs"; exit 0 ;; esac
cd -- "$r" || { echo 'refused=cannot enter the job folder'; exit 0; }
@OURS@
if ! mine; then echo notours=1; exit 0; fi
if [ ! -f exit_code ]; then
  p=$(head -c 32 pid 2>/dev/null | tr -dc '0-9')
  if ours "$p"; then echo running=1; exit 0; fi
  L=@LAUNCHER@
  if [ ! -f pid ] && ours "$L"; then echo running=1; exit 0; fi
fi
cd / && rm -rf -- "$r" && echo deleted=1
"""


def _ours(job_id: str) -> str:
    return _fill(_OURS_FN, JOB=_q(job_id))


def _clean_wrapper(text: str) -> str:
    """wrapper.log without nohup's own chatter."""
    return "\n".join(ln for ln in (text or "").splitlines() if ln.strip() and not ln.startswith("nohup: ")).strip()


def _remove_links(dest: Path) -> list[str]:
    """Delete every symbolic link under `dest` (results never keep links: one could lead anywhere on this machine).
    Returns the removed links, relative to dest."""
    removed = []
    for cur, dirs, names in os.walk(dest, followlinks=False):
        for n in list(dirs) + list(names):
            p = Path(cur) / n
            if p.is_symlink():
                p.unlink()
                removed.append(str(p.relative_to(dest)).replace(os.sep, "/"))
        dirs[:] = [d for d in dirs if not (Path(cur) / d).is_symlink() and (Path(cur) / d).exists()]
    return sorted(removed)


def _some(items: list[str], n: int = 6) -> str:
    """A list for a note, never silently cut: the first n, then how many more."""
    shown = ", ".join(items[:n])
    return shown + (f" and {len(items) - n} more" if len(items) > n else "")


@register
class SSHProvider:
    """Any GPU machine you can SSH into. Implements the cloud_train Provider protocol (check, models, plan, submit,
    status, logs, fetch, cancel, forget) with the system's ssh and rsync, through an injectable runner."""

    name = "ssh"
    title = "Any GPU machine over SSH (RunPod, Lambda, Vast.ai, your own)"
    key_env: tuple[str, ...] = ()
    docs = DOCS

    def __init__(self, base_url: str | None = None, client: Any = None, runner: Runner | None = None, **cfg: Any):
        """`runner(argv, input=None, timeout=None) -> RunResult` runs ssh/rsync (default: subprocess, no shell).
        `cfg` holds connection defaults (host, user, port, identity_file, ...); per-call options override them.
        base_url and client are part of the shared constructor and unused here."""
        self.runner: Runner = runner or subprocess_runner
        self.cfg = {k: v for k, v in cfg.items() if v is not None}
        self.note: str | None = None
        self._probes: dict[tuple, dict] = {}

    # ------------------------------------------------------------------ plumbing

    def _options(self, options: dict | None) -> dict:
        return {**self.cfg, **{k: v for k, v in (options or {}).items() if v is not None}}

    def _run(self, argv: list[str], what: str, timeout: float | None, creds: dict | None = None) -> RunResult:
        try:
            return self.runner(argv, input=None, timeout=timeout)
        except FileNotFoundError:
            raise SSHError(f"{argv[0]} isn't installed on this machine: install the OpenSSH client and rsync "
                           f"(e.g. sudo apt-get install -y openssh-client rsync)") from None
        except subprocess.TimeoutExpired:
            raise SSHError(f"{what} took longer than {int(timeout or 0)} s and was stopped") from None

    def _ssh(self, conn: _Conn, script: str, what: str, *, login: bool = False, timeout: float = 300,
             creds: dict | None = None, check: bool = True) -> RunResult:
        res = self._run(conn.ssh(script, login=login), what, timeout, creds)
        if res.returncode == 255:
            raise SSHError(f"couldn't reach {conn.display()} to {what}: "
                           f"{_scrub(_tail_lines(res.stderr, 3), creds) or 'ssh failed with no message'}. Check the "
                           f"address, user, port and key (and that the box is running)")
        if check and res.returncode != 0:
            raise SSHError(f"{what} failed on {conn.display()} (exit code {res.returncode}): "
                           f"{_scrub(_tail_lines(res.stderr or res.stdout, 5), creds)}")
        return res

    def _rsync(self, conn: _Conn, names: list[str], src: str, dst: str, what: str, *, mode: str,
               creds: dict | None = None) -> RunResult:
        """Copy exactly `names` (relative to src) from src to dst. The list goes in a NUL-separated file
        (--files-from --from0), and -s keeps every name away from the remote shell.
        mode "upload": `-a -L`, so a link is sent as the file it points to (never as a link holding a local path).
        mode "fetch": `-t --no-links` only: regular files with their times, no links, devices, owners or permission
        bits from the box."""
        if mode == "upload":
            flags = ["-a", "-L"]
        elif mode == "fetch":
            flags = ["-t", "--no-links"]
        else:
            raise ValueError(f"unknown rsync mode {mode!r}")
        with tempfile.TemporaryDirectory(prefix="periscope-rsync-") as td:
            lst = Path(td) / "files"
            lst.write_bytes(b"\0".join(n.encode("utf-8", "surrogateescape") for n in names) + b"\0")
            argv = ["rsync", *flags, "-z", "-s", "--partial", "--timeout=120", "--from0", f"--files-from={lst}",
                    "-e", conn.rsh(), src, dst]
            res = self._run(argv, what, None, creds)
        if res.returncode != 0:
            msg = _scrub(_tail_lines(res.stderr or res.stdout, 5), creds)
            hint = ""
            if "command not found" in msg or res.returncode == 127:
                hint = " (rsync must be installed on the box too: sudo apt-get install -y rsync)"
            raise SSHError(f"{what} failed (rsync exit code {res.returncode}): {msg}{hint}")
        return res

    def _probe(self, conn: _Conn, python: list[str], creds: dict | None = None, refresh: bool = False) -> dict:
        key = (conn.host, conn.user, conn.port, tuple(python))
        if key in self._probes and not refresh:
            return self._probes[key]
        script = _fill(_PROBE, PY0=_q(python[0]), PY=" ".join(_q(t) for t in python))
        res = self._ssh(conn, script, "check the machine", login=True, timeout=120, creds=creds, check=False)
        probe = parse_probe(res.stdout)
        if not probe["reached"]:
            raise SSHError(f"logged in to {conn.display()} but the check didn't run (exit code {res.returncode}): "
                           f"{_scrub(_tail_lines(res.stderr, 3), creds)}")
        self._probes[key] = probe
        return probe

    @staticmethod
    def _python(o: dict) -> list[str]:
        py = _tokens(o.get("python") or "python3", "python")
        if not py:
            raise ValueError("python is empty")
        return py

    @staticmethod
    def _gpus(o: dict) -> int | None:
        if o.get("gpus") in (None, ""):
            return None
        try:
            n = int(o["gpus"])
        except (TypeError, ValueError):
            raise ValueError(f"gpus must be a whole number, not {o['gpus']!r}") from None
        if n < 1:
            raise ValueError("gpus must be at least 1")
        return n

    def _need(self, family: str | None, recipe_dir: Path, o: dict, gpu: str | None,
              gpus: int | None, base_id: str | None = None) -> tuple[float | None, str, dict | None, list[str]]:
        """(memory needed in GB, where that figure comes from, cloud_train.estimate's result or None, notes).
        cloud_train.estimate reads the parameter counts from recipe.json, else knows Qwen4 35B-A3B's and
        GLM-5.3-Flash's (cloud_train.MODEL_FACTS); when it can't tell (the family came from another field, or from
        the `family` option), the family's counts from MODEL_FACTS are given to it, unless the base is clearly another
        model of that family (zai-org/GLM-4.6 for a 'glm' recipe), whose size isn't known: then there is no time
        estimate and the memory figure says it assumes the family's model, as hf-jobs does. Without cloud_train,
        MODEL_FACTS' own figure is used."""
        notes: list[str] = []
        facts = MODEL_FACTS.get(family or "")
        offload = _on_off(o.get("ple_offload"), "ple_offload")
        fam_offload = bool(offload and facts and facts.get("params_ple"))
        fam_need = facts["need_gb_ple_offload"] if fam_offload else facts["need_gb"] if facts else None
        core = _core()
        core_est = None
        other = bool(facts and core is not None and base_id and callable(getattr(core, "trained_on_other_base", None))
                     and core.trained_on_other_base(facts["hf_id"], base_id))
        if other and o.get("need_gb") in (None, ""):
            notes.append(f"the memory figure assumes {facts['name']} (about {fam_need:g} GB), but the base is "
                         f"{base_id}: if it's another model, pass need_gb")
        if core is not None and callable(getattr(core, "estimate", None)):
            kw = {"gpu": gpu or "H100-80GB", "epochs": o.get("epochs"), "gpus": gpus, "provider": self.name,
                  "ple_offload": offload}
            try:
                try:
                    core_est = core.estimate(recipe_dir, None, None, **kw)
                except ValueError as e:
                    if not facts or other or "model_params_total" not in str(e):
                        raise
                    core_est = core.estimate(recipe_dir, facts["params_total"], facts["params_active"],
                                             model_params_main=facts.get("params_main"),
                                             model_params_ple=facts.get("params_ple"), **kw)
            except Exception as e:  # noqa: BLE001 — the estimate is advice; its failure is reported, not fatal
                core_est = None
                notes.append(f"cloud_train.estimate couldn't run: {type(e).__name__}: {e}")
            if gpu is None and core_est is not None:
                notes.append("this GPU isn't in cloud_train's table, so the time estimate uses H100-80GB figures")
        if o.get("need_gb") not in (None, ""):
            try:
                return float(o["need_gb"]), "need_gb given in options", core_est, notes
            except (TypeError, ValueError):
                raise ValueError(f"need_gb must be a number of GB, not {o['need_gb']!r}") from None
        if isinstance(core_est, dict) and isinstance(core_est.get("memory_gb"), (int, float)) \
                and core_est["memory_gb"] > 0:
            return float(core_est["memory_gb"]), "cloud_train.estimate: " + str(
                core_est.get("memory_basis") or "total parameters x bytes per weight x 1.2 overhead"), core_est, notes
        if facts:
            if offload and not fam_offload:
                notes.append(f"ple_offload changes nothing for {facts['name']}: it has no Per-Layer N-gram Embedding "
                             f"(PLE) table")
            elif fam_offload:
                notes.append(f"ple_offload: the memory leaves out {facts['name']}'s {facts['params_ple'] / 1e9:g}B-"
                             f"parameter PLE table, so the trainer must really keep it off the GPU (Periscope's "
                             f"train_lora.py loads it onto the GPU with the rest, and then needs about "
                             f"{facts['need_gb']:g} GB)")
            return fam_need, facts["basis_ple_offload" if fam_offload else "basis"], core_est, notes
        return None, "unknown model: Periscope can't tell how much memory it needs (pass need_gb)", core_est, notes

    @staticmethod
    def _setup(o: dict, python: list[str], rels: set[str]) -> str:
        """The setup command (checked for credentials; never echoed in an error)."""
        if "setup" in o:
            s = o["setup"]
            if s is None or str(s).strip().lower() in ("", "none", "skip"):
                return ""
            s = str(s)
            if "\x00" in s:
                raise ValueError("setup can't contain NUL characters")
            toks = None
            try:
                toks = shlex.split(s)
            except ValueError:
                pass
            _refuse_secrets("setup", s, tokens=toks)
            return s
        if "requirements-spark.txt" in rels:
            return " ".join(_q(t) for t in python) + " -m pip install -r requirements-spark.txt"
        return ""

    def _train_tokens(self, o: dict, python: list[str], recipe: dict) -> list[str]:
        """[launcher or python, train_lora.py, the recipe's own arguments (unless recipe_args is off), train_args]."""
        launcher = _tokens(o.get("launcher"), "launcher")
        args = _tokens(o.get("train_args"), "train_args")
        own = _recipe_train_args(recipe) if _flag(o.get("recipe_args"), default=True) else []
        if own:
            try:
                _refuse_secrets("the recipe's train command", *own, tokens=own)
            except ValueError as e:
                raise ValueError(f"{e} (edit recipe.json's commands.train)") from None
        _refuse_secrets("python", *python, tokens=python)
        return (launcher or python) + ["train_lora.py"] + own + args

    @staticmethod
    def _env(o: dict) -> dict[str, str]:
        env = o.get("env") or {}
        if not isinstance(env, dict):
            raise ValueError("env must be a mapping of NAME -> value")
        out: dict[str, str] = {}
        for k, v in env.items():
            k = str(k)
            if not _ENV_NAME_RE.match(k):
                raise ValueError(f"env: {k!r} isn't a valid variable name")
            v = "" if v is None else str(v)
            if _SECRET_NAME_RE.search(k) or _secret_reason(v):
                raise ValueError(f"env: {k} looks like a credential. env is for non-secret settings (the job record "
                                 f"and the run script on the box keep it); log in on the box instead (e.g. "
                                 f"huggingface-cli login there, or export it in the box's ~/.bashrc)")
            if "\x00" in v:
                raise ValueError(f"env: {k}'s value can't contain NUL characters")
            out[k] = v
        return out

    def _job_dir(self, job: dict) -> str:
        d = (job.get("remote") or {}).get("dir")
        bad = _check_job_dir(d)
        if bad:
            raise SSHError(f"this job record's folder can't be used: {bad}")
        return d

    # ------------------------------------------------------------------ protocol

    def check(self, creds: dict) -> dict:
        """Log in and look: GPUs and their memory, RAM, free disk where the base model will download, rsync and
        python on the box. {"ok", "problems", "account", "machine"}."""
        problems: list[str] = []
        o = self._options({})
        try:
            conn = _Conn.from_options(o)
            python = self._python(o)
        except ValueError as e:
            return {"ok": False, "problems": [str(e)], "account": None}
        if self.runner is subprocess_runner:
            for b in ("ssh", "rsync"):
                if shutil.which(b) is None:
                    problems.append(f"{b} isn't installed on this machine (sudo apt-get install -y "
                                    f"{'openssh-client' if b == 'ssh' else 'rsync'})")
        if conn.identity_file and not os.path.exists(conn.identity_file):
            problems.append(f"the key file {conn.identity_file} doesn't exist")
        try:
            probe = self._probe(conn, python, creds, refresh=True)
        except SSHError as e:
            return {"ok": False, "problems": problems + [str(e)], "account": conn.display()}
        if not probe["rsync"]:
            problems.append("rsync isn't installed on the box: run `sudo apt-get install -y rsync` there (or your "
                            "image's equivalent)")
        if not probe["python"]:
            problems.append(f"{' '.join(python)} isn't on the box's PATH (set python, e.g. python=python3.11)")
        if not probe["nvidia_smi"]:
            problems.append("no NVIDIA GPU found: nvidia-smi isn't on the box's PATH")
        elif not probe["gpus"]:
            problems.append("nvidia-smi listed no GPUs" + (f": {probe['gpu_errors'][0]}" if probe["gpu_errors"] else ""))
        fit = gpu_fit(probe, None)
        return {"ok": not problems, "problems": problems, "account": conn.display(),
                "machine": {"hostname": probe["hostname"], "user": probe["user"], "gpus": probe["gpus"],
                            "gpu_memory_gb": fit["memory_gb"], "unified_memory": fit["unified_memory"],
                            "ram_gb": probe["ram_gb"], "disk_free_gb": probe["disk_free_gb"],
                            "hf_cache": probe["hf_cache"], "python": probe["python"], "rsync": probe["rsync"],
                            "setsid": probe["setsid"]}}

    def models(self, creds: dict) -> list[dict]:
        """A box you rent has no model catalogue: it trains whatever base model the recipe's train_lora.py loads.
        Returns [] and sets `self.note` to say so."""
        self.note = ("Any Hugging Face model the recipe's train_lora.py can load trains here; the limit is the "
                     "box's GPU memory (Qwen4 35B-A3B: about 134 GB for 16-bit LoRA, one H200 or two 80 GB GPUs, or "
                     "about 84 GB with ple_offload when the trainer keeps its PLE table off the GPU; GLM-5.3-Flash: "
                     "eight H200/B200-class GPUs). plan() checks the box against the recipe's model.")
        return []

    def plan(self, recipe: dict, recipe_dir: Path, options: dict) -> dict:
        """What would happen, before anything leaves this machine: the files to copy and where to, whether the box's
        GPUs can hold the model, and how to rent one if no host is given yet. Raises ValueError (naming no value) for
        settings that look like credentials, so no consent is ever asked for a plan submit would refuse."""
        recipe_dir = Path(recipe_dir).expanduser().resolve()
        recipe = recipe or {}
        o = self._options(options)
        notes: list[str] = []
        family, base_id = _recipe_model(recipe, o)
        slug = re.sub(r"[^a-z0-9]+", "-", str(recipe.get("slug") or recipe_dir.name).lower()).strip("-")[:40]
        slug = slug or "recipe"
        gpus_opt = self._gpus(o)
        self._env(o)                                    # refuses secret-looking env before any consent is shown
        ple_offload = _on_off(o.get("ple_offload"), "ple_offload")      # a typo is refused, never read as yes
        fam_facts = MODEL_FACTS.get(family or "", {})
        ple_used = bool(ple_offload and fam_facts.get("params_ple") and o.get("need_gb") in (None, ""))
        files, skipped = _upload_files(recipe_dir, _tokens(o.get("exclude"), "exclude"))
        problems: list[str] = []
        rels = {f["rel"] for f in files}
        if "train_lora.py" not in rels:
            problems.append(f"{recipe_dir} has no train_lora.py: make the recipe first (lora recipe ...)")
        elif "data/train.jsonl" not in rels:
            notes.append("the recipe has no data/train.jsonl; train_lora.py may stop at once")
        if skipped:
            notes.append("not sent: " + "; ".join(skipped))
        conn = None
        try:
            if o.get("host"):
                conn = _Conn.from_options(o)
        except ValueError as e:
            problems.append(str(e))
        python = self._python(o)
        remote_hint = o.get("remote_dir") or f"~/periscope-jobs/{slug}-<UTC time of submit>"
        if o.get("remote_dir"):
            try:
                _remote_dir_expr(str(o["remote_dir"]))   # refuses a folder forget couldn't delete safely
            except ValueError as e:
                problems.append(str(e))
        where = conn.display() if conn else "HOST"
        uploads = [{"path": f["path"], "rel": f["rel"], "bytes": f["bytes"],
                    "what": _describe(f["rel"]) + (f" (the contents of {f['link_to']})" if f.get("link_to") else ""),
                    "to": f"{where}:{remote_hint}/{f['rel']}"} for f in files]
        privacy = _privacy(recipe, recipe_dir)
        if privacy["private"]:
            held = (f"may hold text from books you own ({privacy['why']})" if privacy.get("why")
                    else "holds text from books you own")
            notes.append(f"this recipe's data {held}; it will sit on the box until you run forget or destroy the "
                         f"instance")
        fit: dict[str, Any] | None = None
        probe = None
        gpu_name: str | None = "H100-80GB"
        n_box = None
        if conn is None and not o.get("host"):
            problems.append("no machine given yet: rent one (see notes) and pass host, user and port")
        elif conn is not None and _flag(o.get("probe"), default=True):
            try:
                probe = self._probe(conn, python)
            except SSHError as e:
                problems.append(str(e))
        if probe is not None:
            if probe["gpus"]:
                gpu_name = _gpu_key(probe["gpus"][0]["name"])
                n_box = len(probe["gpus"]) if not gpus_opt else min(gpus_opt, len(probe["gpus"]))
            if not probe["rsync"]:
                problems.append("rsync isn't installed on the box: run `sudo apt-get install -y rsync` there")
            if not probe["python"]:
                notes.append(f"{' '.join(python)} wasn't found on the box's PATH; the job will fail unless setup "
                             f"installs it (set python=...)")
        n_est = n_box if n_box is not None else gpus_opt
        need_gb, basis, core_est, est_notes = self._need(family, recipe_dir, o, gpu_name, n_est, base_id)
        notes.extend(est_notes)
        if isinstance(core_est, dict) and "ple_offload" in core_est and o.get("need_gb") in (None, ""):
            ple_used = bool(core_est["ple_offload"])      # what the memory figure really left out
            # the estimate's own word on it: the trainer must keep the table off the GPU, or it changes nothing
            notes.extend(n for n in core_est.get("notes") or [] if str(n).startswith("ple_offload"))
        elif ple_offload and o.get("need_gb") not in (None, ""):
            notes.append("ple_offload isn't used: the memory figure is the need_gb you gave")
        if probe is not None:
            fit = gpu_fit(probe, need_gb, gpus_opt)
            for p in fit["problems"]:
                problems.append(p)
            if not probe["nvidia_smi"] or not probe["gpus"]:
                problems.append("no NVIDIA GPU found on the box (nvidia-smi listed none)")
            elif fit["verdict"] == "too small":
                facts = MODEL_FACTS.get(family or "", {})
                # A box that holds the main parameters but not the PLE table: say what ple_offload would need.
                smaller = facts.get("need_gb_ple_offload")
                hint = (f" (about {smaller:g} GB with ple_offload, if your trainer keeps the PLE table off the GPU)"
                        if smaller and not ple_used and o.get("need_gb") in (None, "")
                        and smaller <= fit["memory_gb"] else "")
                problems.append(
                    f"the box is too small: {fit['summary']} = {fit['memory_gb']:g} GB of GPU memory"
                    f"{' (unified memory, counted as RAM)' if fit['unified_memory'] else ''}, but "
                    f"{facts.get('name', base_id or 'this model')} needs about {need_gb:g} GB for 16-bit LoRA"
                    f"{' with ple_offload' if ple_used else ''}{hint}. Rent {facts.get('suggest', 'a bigger machine')}")
            elif fit["verdict"] == "tight":
                notes.append(f"memory is tight: {fit['memory_gb']:g} GB on the box for about {need_gb:g} GB needed; "
                             f"a long sequence length or a big batch may run out")
            elif fit["verdict"] == "fits":
                notes.append(f"fits: {fit['summary']} = {fit['memory_gb']:g} GB of GPU memory for about "
                             f"{need_gb:g} GB needed")
            if fit["unified_memory"]:
                notes.append("this box's GPU shares system memory (like a DGX Spark's GB10): its RAM was counted as "
                             "GPU memory")
                if ple_used:
                    notes.append("ple_offload on unified memory: the GPU and the CPU share the same RAM, so keeping "
                                 "the PLE table in CPU memory saves nothing; only a trainer that leaves it on disk "
                                 "(memory-mapped or offloaded to SSD) fits in the smaller figure")
            facts = MODEL_FACTS.get(family or "")
            if facts and probe.get("disk_free_gb") is not None:
                disk_need = round(facts["weights_gb"] * 1.1 + 20)
                if probe["disk_free_gb"] < disk_need:
                    notes.append(f"disk: {probe['disk_free_gb']:g} GB free at {probe.get('hf_cache')} (where the "
                                 f"base model downloads) but {facts['name']} needs about {disk_need} GB unless it's "
                                 f"already cached there; grow the volume or set HF_HOME in the box's profile")
        elif conn is not None:
            notes.append("the box's GPUs weren't checked (probe off): run check first")
        if need_gb is None:
            notes.append("Periscope doesn't know how much memory this model needs (recipe.json has no params_total "
                         "and the model isn't Qwen4 or GLM), so the box wasn't measured against it: pass need_gb")
        setup = self._setup(o, python, rels)
        syntax = _bash_syntax_error(setup)
        if syntax:
            problems.append(f"setup has a shell syntax error ({syntax}); fix the quotes or brackets (nothing would "
                            f"run otherwise)")
        train_cmd = self._train_tokens(o, python, recipe)
        targs = train_cmd[train_cmd.index("train_lora.py") + 1:]
        base_arg = _last_value(targs, "--base")
        if base_arg == "BASE_HF_DIR":
            problems.append("the recipe's train command has no base model yet (--base BASE_HF_DIR): remake the "
                            "recipe with --base-hf <Hugging Face id>, or pass train_args='--base <id>'")
        elif base_arg and base_arg.startswith(("/", "~", "./", "../")):
            notes.append(f"train_lora.py's --base is a folder path ({base_arg}): it must exist on the box (fine for "
                         f"your own second Spark; on a rented box pass train_args='--base <Hugging Face id>')")
        elif base_arg and (not base_id or base_id in {f["name"] for f in MODEL_FACTS.values()}
                           or re.fullmatch(r"[A-Za-z0-9][\w.-]*/[\w.-]+", base_arg)):
            # The model train_lora.py really loads (train_args can override the recipe's --base): that is what the
            # plan, the consent and the record must name.
            base_id = base_arg
        gguf_arg = _last_value(targs, "--gguf")
        if gguf_arg:
            notes.append(f"train_lora.py's --gguf ({gguf_arg}) is a file on this machine; it isn't sent (weight "
                         f"files never are), so it must already be on the box at that path")
        if not targs and "train_lora.py" in rels:
            notes.append("train_lora.py gets no arguments (recipe.json has no commands.train and no train_args "
                         "were given); Periscope's train_lora.py needs --base, --data and --out")
        if family == "glm" and (gpus_opt or (fit or {}).get("gpus_used", 0)) > 1:
            notes.append("GLM across several GPUs: Periscope's train_lora.py spreads the model over every GPU it can "
                         "see by itself (device_map='auto' when it sees more than one GPU and isn't run under "
                         "torchrun), so keep the default launcher (plain python, one process)")
        if setup:
            notes.append(f"setup on the box runs: {setup} (pass setup='' to skip it, or your own command, e.g. when "
                         f"the image already has torch/transformers/peft or the Spark pins don't suit the box)")
        notes.append("the data goes straight to the box over SSH (encrypted); whoever runs the box (the rental "
                     "company) can read its disks")
        instructions = rental_instructions(family, recipe_dir, gpus_opt)
        if conn is None:
            notes.extend(instructions)
        hardware = (f"{conn.display()}: {fit['summary']}, {fit['memory_gb']:g} GB GPU memory" if conn and fit
                    else f"{conn.display()} (GPUs not checked yet)" if conn else
                    f"a machine you rent: {MODEL_FACTS[family]['suggest']}" if family else "a machine you rent")
        targets = []
        lora = recipe.get("lora")
        if isinstance(lora, dict) and isinstance(lora.get("targets") or lora.get("target_modules"), list):
            targets = [str(t) for t in (lora.get("targets") or lora.get("target_modules"))]
        elif isinstance(recipe.get("target_modules"), list):
            targets = [str(t) for t in recipe["target_modules"]]
        supported = not problems
        return {
            "supported": supported,
            "why": "; ".join(problems) if problems else "ready",
            "base_model_id": base_id,
            "hardware": hardware,
            "estimate": {"memory_need_gb": need_gb, "basis": basis, "ple_offload": ple_used, "box": fit,
                         "cloud_train": core_est},
            "uploads": uploads,
            "downloads": ["the adapter folder train_lora.py writes (its own files only: any folder with "
                          "adapter_config.json; checkpoint-N folders only when there's no final one)",
                          "train_manifest.json", "train.log", "exit_code"],
            "targets": targets,
            "notes": notes,
            "keeps_data_until": (f"until you run forget (deletes the job folder {remote_hint} on {where}) or destroy "
                                 f"the instance at your provider; Periscope sends it nowhere else"),
            "destination": f"{where}:{remote_hint}" if conn else None,
            "connection": conn.record() if conn else None,
            "remote_dir": remote_hint,
            "setup": setup,
            "train_command": " ".join(_q(t) for t in train_cmd),
            "instructions": instructions,
            "family": family,
            "slug": slug,
        }

    def submit(self, recipe_dir: Path, plan: dict, creds: dict, options: dict) -> dict:
        """Copy the planned files to a fresh job folder on the box and start training there in the background.
        Returns the job record {"provider", "job_id", "remote": {...host, dir, pid...}, "created"}."""
        recipe_dir = Path(recipe_dir).expanduser().resolve()
        o = self._options(options)
        if plan.get("connection") and not o.get("host"):
            o = {**{k: v for k, v in plan["connection"].items() if v is not None}, **o}
        if not plan.get("supported", False) and not _flag(o.get("force")):
            raise SSHError(f"the plan says this can't run: {plan.get('why') or 'unsupported'} (pass force=True if "
                           f"you know better)")
        conn = _Conn.from_options(o)
        python = self._python(o)
        env = self._env(o)
        gpus = self._gpus(o)
        names: list[str] = []
        root = str(recipe_dir)
        for up in plan.get("uploads") or []:
            rel = up.get("rel") or os.path.relpath(up["path"], root).replace(os.sep, "/")
            full = (recipe_dir / rel)
            if rel.startswith("/") or ".." in rel.split("/") or _CONTROL_RE.search(rel):
                raise SSHError(f"refusing to send {rel!r}: not a plain path inside the recipe")
            if not full.is_file():
                raise SSHError(f"{rel} was in the plan but is gone from {recipe_dir}; plan again")
            names.append(rel)
        if "train_lora.py" not in names:
            raise SSHError("the plan doesn't send train_lora.py; plan again")
        # everything that could refuse is checked before the box is touched
        train = self._train_tokens(o, python, _read_recipe(recipe_dir))
        setup = self._setup(o, python, set(names))
        syntax = _bash_syntax_error(setup)
        if syntax and not _flag(o.get("force")):
            raise ValueError(f"setup has a shell syntax error ({syntax}); nothing was sent")
        slug = str(plan.get("slug") or re.sub(r"[^a-z0-9]+", "-", recipe_dir.name.lower()).strip("-") or "recipe")
        slug = re.sub(r"[^a-z0-9-]+", "-", slug.lower()).strip("-") or "recipe"
        job_id = f"{slug}-{_now_stamp()}-{secrets.token_hex(2)}"
        remote_dir = str(o.get("remote_dir") or f"~/periscope-jobs/{job_id}")
        res = self._ssh(conn, _fill(_MKDIR, DIR=_remote_dir_expr(remote_dir), JOB=_q(job_id)),
                        "make the job folder", creds=creds)
        abs_dir = _parse_kv(res.stdout).get("dir", "")
        bad = _check_job_dir(abs_dir)
        if bad:
            raise SSHError(f"the job folder on the box isn't usable: {bad}")
        # 1. copy exactly the planned files (links as the files they point to)
        try:
            self._rsync(conn, names, root + "/", conn.remote(abs_dir + "/"), "copying the recipe to the box",
                        mode="upload", creds=creds)
        except SSHError as e:
            cleaned = self._cleanup(conn, abs_dir, job_id, creds)
            raise SSHError(f"{e}. {cleaned}") from None
        # 2. start training, detached
        exports = []
        if gpus:
            exports.append(f"  export CUDA_VISIBLE_DEVICES={','.join(str(i) for i in range(gpus))}")
        exports += [f"  export {k}={_q(v)}" for k, v in sorted(env.items())]
        dq = _q(abs_dir)
        inner = _fill(_INNER, DIR=dq, EXPORTS="\n".join(exports) or "  :",
                      SETUP_SHOW=_q("[periscope] setup: " + (setup or "(none)")),
                      TRAIN_SHOW=_q("[periscope] training: " + " ".join(_q(t) for t in train)),
                      TRAIN=" ".join(_q(t) for t in train))
        write_setup = (f"printf '%s\\n' {_q(setup)} > {SETUP_FILE} || exit 3" if setup
                       else f": > {SETUP_FILE} || exit 3")
        start = _fill(_START, DIR=dq, OURS=_ours(job_id), WRITE_SETUP=write_setup, INNER=_q(inner),
                      WAIT_TICKS=str(max(1, int(START_WAIT_S * 10))))
        try:
            res = self._ssh(conn, start, "start training", creds=creds)
        except SSHError as e:
            cleaned = self._cleanup(conn, abs_dir, job_id, creds)
            raise SSHError(f"{e}. {cleaned}") from None
        kv = _parse_kv(res.stdout)
        launcher = int(kv["launcher_pid"]) if (kv.get("launcher_pid") or "").isdigit() else None
        pid = int(kv["pid"]) if (kv.get("pid") or "").isdigit() else launcher
        job = {
            "provider": self.name,
            "job_id": job_id,
            "created": _now_iso(),
            "remote": {**conn.record(), "dir": abs_dir, "pid": pid, "launcher_pid": launcher,
                       "pgroup": kv.get("pgroup") == "1", "python": python, "setup": setup,
                       "train_command": " ".join(_q(t) for t in train), "gpus": gpus, "env_names": sorted(env),
                       "files_sent": names},
        }
        logger.info("ssh job %s started on %s in %s", job_id, conn.display(), abs_dir)
        return job

    def _cleanup(self, conn: _Conn, abs_dir: str, job_id: str, creds: dict | None) -> str:
        """After a failed submit: delete what was copied (the folder was new or empty, and holds this job's marker),
        and say whether that worked."""
        try:
            r = self.forget({"job_id": job_id, "remote": {**conn.record(), "dir": abs_dir}}, creds or {})
        except Exception as e:  # noqa: BLE001
            return f"Couldn't delete the partial copy in {abs_dir} on the box ({e}); delete it yourself"
        if r["deleted"]:
            return f"The partial copy in {abs_dir} was deleted from the box"
        return f"The partial copy in {abs_dir} may still be on the box: {r['note']}"

    def status(self, job: dict, creds: dict) -> dict:
        """queued (starting), running (with progress when train.log shows it), succeeded, failed (with the end of
        train.log, or of the launcher's output when the run never began), or cancelled."""
        conn = _Conn.from_job(job, self.cfg)
        d = self._job_dir(job)
        jid = _job_id(job)
        mark = secrets.token_hex(6)
        res = self._ssh(conn, _fill(_STATUS, DIR=_q(d), OURS=_ours(jid), TAIL="40", MARK=mark,
                                    LAUNCHER=_q(_launcher_pid(job))), "read the job's status", creds=creds)
        sec = _sections(res.stdout, mark)
        kv = _parse_kv(sec[""])
        log = _scrub(sec.get("log", ""), creds)
        wrapper = _scrub(_clean_wrapper(sec.get("wrapper", "")), creds)
        adapters = [a.removeprefix("./") for a in sec.get("adapters", "").split("\0")
                    if a.strip() and _safe_rel(a.removeprefix("./"))]
        finals = [a for a in adapters if not re.search(r"(^|/)checkpoint-\d+/", a)]
        adapter = (finals or adapters or [None])[0]
        raw = {"host": conn.display(), "dir": d, "exit_code": kv.get("exit_code") or None, "pid": kv.get("pid"),
               "alive": kv.get("alive") == "1", "adapter": adapter, "phase": kv.get("phase"),
               "cancelled": kv.get("cancelled") == "1"}
        progress = _progress(log)
        wrap_note = f"\nThe launcher's output (wrapper.log):\n{_tail_lines(wrapper, 10)}" if wrapper else ""
        if kv.get("state") == "missing":
            state, msg = "failed", (f"the job folder {d} is gone from {conn.display()} (deleted, or the box was "
                                    f"replaced)")
        elif kv.get("notours") == "1":
            state, msg = "failed", (f"the folder {d} on {conn.display()} isn't this job's: its .periscope-job marker "
                                    f"is missing or names another job (was the folder replaced?)")
        elif kv.get("cancelled") == "1":
            state, msg = "cancelled", "cancelled"
        elif kv.get("exit_code"):
            rc = int(kv["exit_code"])
            if rc == 0:
                state = "succeeded"
                progress = 1.0
                if adapter:
                    msg = f"training finished; adapter in {os.path.dirname(adapter) or 'the job folder'}"
                else:
                    msg = "training finished, but no adapter_config.json was found in the job folder: check the log"
            else:
                state = "failed"
                step = "setup (before training started)" if kv.get("phase") == "setup" else "training"
                msg = f"{step} failed with exit code {rc}. Last lines of train.log:\n{_tail_lines(log, 20)}"
        elif kv.get("alive") == "1":
            state, msg = "running", _tail_lines(log, 1) or "running"
        elif not kv.get("pid"):
            if kv.get("launcher") == "0":
                state, msg = "failed", ("the job never started: its launcher ended before the run began (the box's "
                                        "login profile may have failed)" + wrap_note)
            else:
                state, msg = "queued", "starting (the box's login shell is setting up)"
        else:
            state = "failed"
            msg = (f"the training process (pid {kv['pid']}) is gone and left no exit code: the box may have "
                   f"restarted, run out of memory (the kernel's OOM killer), or the process was killed. Last lines "
                   f"of train.log:\n{_tail_lines(log, 20)}{wrap_note}")
        return {"state": state, "progress": progress, "message": msg, "raw": raw}

    def logs(self, job: dict, creds: dict, tail: int = 200) -> str:
        """The last `tail` lines of train.log on the box."""
        conn = _Conn.from_job(job, self.cfg)
        d = self._job_dir(job)
        n = int(tail)
        if n < 1:
            raise ValueError("tail must be at least 1")
        res = self._ssh(conn, _fill(_LOGS, DIR=_q(d), TAIL=str(n)), "read train.log", creds=creds)
        return _scrub(res.stdout, creds)

    def fetch(self, job: dict, creds: dict, dest: Path) -> dict:
        """Copy the final adapter folder's own regular files, train_manifest.json, train.log and exit_code back into
        `dest`. Checkpoint-N subfolders, optimizer state and links stay on the box (the note says which)."""
        conn = _Conn.from_job(job, self.cfg)
        d = self._job_dir(job)
        dest = Path(dest).expanduser().resolve()
        dest.mkdir(parents=True, exist_ok=True)
        res = self._ssh(conn, _fill(_FIND, DIR=_q(d)), "list the job's results", creds=creds)
        found = [p[2:] if p.startswith("./") else p for p in res.stdout.split("\0") if p.strip()]
        found = [p for p in found if _safe_rel(p)]
        adapters = sorted({os.path.dirname(p) or "." for p in found if os.path.basename(p) == "adapter_config.json"})
        manifests = sorted(p for p in found if os.path.basename(p) == "train_manifest.json")
        notes: list[str] = []

        def is_ckpt(p: str) -> bool:
            return any(re.fullmatch(r"checkpoint-\d+", part) for part in p.split("/"))

        final = [a for a in adapters if not is_ckpt(a)]
        if not final and adapters:
            def step(p: str) -> int:
                nums = [int(m) for m in re.findall(r"checkpoint-(\d+)", p)]
                return max(nums) if nums else -1
            final = [max(adapters, key=step)]
            notes.append(f"no final adapter folder, so the latest checkpoint ({final[0]}) was fetched")
        ckpts_left = [a for a in adapters if is_ckpt(a) and a not in final]
        extra = [m for m in manifests
                 if os.path.dirname(m) not in final
                 and (not is_ckpt(m) or any(m.startswith(a + "/") for a in final if a != "."))]
        extra += ["train.log", "exit_code"]
        listing = _fill(_LIST, DIR=_q(d), FINALS=" ".join(_q(a) for a in final),
                        EXTRA=" ".join(_q(x) for x in extra))
        entries = [e for e in self._ssh(conn, listing, "list the job's results", creds=creds).stdout.split("\0") if e]
        wanted: list[str] = []
        folders_left: list[str] = []
        links: list[str] = []
        state_left: list[str] = []
        odd: list[str] = []
        for e in entries:
            kind, path = e[:1], e[1:]
            if not _safe_rel(path):
                odd.append(repr(path)[:80])
                continue
            if kind == "F":
                if _TRAINER_STATE_RE.match(os.path.basename(path)):
                    state_left.append(path)
                elif path not in wanted:
                    wanted.append(path)
            elif kind == "D":
                if path not in ckpts_left and not is_ckpt(path):
                    folders_left.append(path + "/")
            elif kind == "L":
                links.append(path)
        if wanted:
            self._rsync(conn, wanted, conn.remote(d + "/"), str(dest) + "/", "copying the results back",
                        mode="fetch", creds=creds)
        removed = _remove_links(dest)
        if ckpts_left:
            notes.append(f"{len(ckpts_left)} intermediate checkpoint folder(s) left on the box: {_some(ckpts_left)}")
        if folders_left:
            notes.append(f"subfolders of the adapter folder not copied (only its own files were): "
                         f"{_some(folders_left)}")
        if state_left:
            notes.append(f"trainer state not copied (only needed to resume training): {_some(state_left)}")
        if links:
            notes.append(f"links on the box not copied (only regular files come back): {_some(links)}")
        if odd:
            notes.append(f"files with unusual names (control characters or '..') not copied: {_some(odd)}")
        if removed:
            notes.append(f"removed {len(removed)} link(s) found in {dest} (results never keep links): "
                         f"{_some(removed)}")
        files = sorted(str(p.relative_to(dest)).replace(os.sep, "/") for p in dest.rglob("*")
                       if p.is_file() and not p.is_symlink())
        adapter_dir = None
        target_modules: list[str] = []
        for a in final:
            local = dest if a == "." else dest / a
            if (local / "adapter_config.json").is_file():
                adapter_dir = str(local)
                break
        if len(final) > 1:
            preferred = [a for a in final if a.split("/")[-1] in ("adapter", "final", "lora")]
            pick = preferred[0] if preferred else min(final, key=lambda a: (a.count("/"), a))
            adapter_dir = str(dest if pick == "." else dest / pick)
            notes.append("several adapter folders came back: " + ", ".join(final) + f"; using {pick}")
        if adapter_dir:
            cfg_path = Path(adapter_dir) / "adapter_config.json"
            try:
                if cfg_path.is_symlink() or not cfg_path.is_file():
                    raise OSError("not a regular file")
                cfg = json.loads(cfg_path.read_text("utf-8"))
                tm = cfg.get("target_modules")
                target_modules = sorted(tm) if isinstance(tm, list) else [str(tm)] if tm else []
            except (OSError, ValueError, AttributeError) as e:
                notes.append(f"adapter_config.json couldn't be read: {e}")
            if not any((Path(adapter_dir) / n).is_file() for n in ("adapter_model.safetensors", "adapter_model.bin")):
                notes.append("the adapter folder has no adapter_model.safetensors: training may not have finished")
        else:
            notes.append("no adapter folder (a regular adapter_config.json) was found in the job folder on the box; "
                         "check train.log" + (" (copied back)" if "train.log" in wanted else ""))
        return {"adapter_dir": adapter_dir, "merged_dir": None, "files": files, "target_modules": target_modules,
                "note": "; ".join(notes) or "adapter copied back"}

    def cancel(self, job: dict, creds: dict) -> dict:
        """Stop training: TERM to the job's whole process group, KILL after 10 s if it's still there. While the job is
        still starting, the launcher is stopped and a `cancelled` marker keeps the run from starting setup or
        training. Only a process whose environment names this job is ever signalled."""
        conn = _Conn.from_job(job, self.cfg)
        d = self._job_dir(job)
        jid = _job_id(job)
        res = self._ssh(conn, _fill(_CANCEL, DIR=_q(d), OURS=_ours(jid), LAUNCHER=_q(_launcher_pid(job))),
                        "cancel the job", creds=creds)
        kv = _parse_kv(res.stdout)
        if kv.get("state") == "missing":
            return {"cancelled": False, "state": "failed", "message": f"the job folder {d} is gone from the box"}
        if kv.get("notours"):
            return {"cancelled": False, "state": "failed",
                    "message": f"the folder {d} isn't this job's (its .periscope-job marker is missing or names "
                               f"another job), so nothing was stopped"}
        if "finished" in kv:
            st = "succeeded" if kv["finished"] == "0" else "failed"
            return {"cancelled": False, "state": st, "message": f"the job had already finished (exit code "
                                                                 f"{kv['finished']})"}
        if kv.get("gone"):
            return {"cancelled": False, "state": "failed",
                    "message": "no running process of this job was found (it ended without an exit code, or the box "
                               "restarted); nothing was stopped"}
        if kv.get("still_alive"):
            return {"cancelled": False, "state": "running", "message": "the process ignored TERM and KILL; log in and "
                                                                       "check it (it may be stuck in the GPU driver)"}
        if kv.get("early"):
            if kv.get("notstarted"):
                return {"cancelled": True, "state": "cancelled",
                        "message": "no process of this job was running yet; a 'cancelled' marker was left in the job "
                                   "folder, so if it starts it stops before setup and training"}
            return {"cancelled": True, "state": "cancelled",
                    "message": "the job was still starting; it was stopped before training began"
                               + (" (it needed KILL after TERM)" if kv.get("killed") else "")}
        return {"cancelled": True, "state": "cancelled",
                "message": "stopped" + (" (it needed KILL after TERM)" if kv.get("killed") else "")}

    def forget(self, job: dict, creds: dict) -> dict:
        """Delete the job folder (your data, the script, the log and the adapter) from the box. Refuses any folder
        that isn't inside a `periscope-jobs` folder (here and again on the box after resolving symlinks) or doesn't
        hold the `.periscope-job` marker naming this job."""
        r = job.get("remote") or {}
        d = r.get("dir")
        bad = _check_job_dir(d) if d else "no job folder recorded"
        kept_always = ["pip packages and the base model in the box's caches (not your data)",
                       "the box itself: destroy the instance at your provider to be sure nothing is left on its disks"]
        if not bad:
            try:
                jid = _job_id(job)
            except SSHError as e:
                bad = str(e)
        if bad:
            return {"deleted": [], "kept": [str(d)] + kept_always, "note": f"refused: {bad}"}
        try:
            conn = _Conn.from_job(job, self.cfg)
            res = self._ssh(conn, _fill(_FORGET, DIR=_q(d), OURS=_ours(jid), LAUNCHER=_q(_launcher_pid(job))),
                            "delete the job folder", creds=creds)
        except (SSHError, ValueError) as e:
            return {"deleted": [], "kept": [d] + kept_always,
                    "note": f"couldn't delete it: {e}. Destroying the instance at your provider also removes it"}
        kv = _parse_kv(res.stdout)
        where = f"{conn.display()}:{d}"
        if kv.get("deleted") == "1":
            return {"deleted": [f"{where} (recipe data, training script, train.log, adapter)"], "kept": kept_always,
                    "note": "the job folder was deleted from the box"}
        if kv.get("gone") == "1":
            return {"deleted": [], "kept": kept_always, "note": f"{where} was already gone"}
        if kv.get("running") == "1":
            return {"deleted": [], "kept": [where] + kept_always,
                    "note": "training is still running there: cancel it first, then forget"}
        if kv.get("notours") == "1":
            return {"deleted": [], "kept": [where] + kept_always,
                    "note": "refused on the box: the folder has no .periscope-job marker naming this job, so "
                            "Periscope didn't make it for this job and won't delete it (delete it yourself if you "
                            "mean to)"}
        return {"deleted": [], "kept": [where] + kept_always,
                "note": f"refused on the box: {kv.get('refused') or _tail_lines(res.stdout + res.stderr, 2)}"}


def _progress(log: str) -> float | None:
    """The last progress figure in train.log: a `"progress": 0.4` / `progress=0.4` line, else a tqdm bar's
    `12/300 [`."""
    best = None
    for line in (log or "").splitlines():
        m = re.search(r"progress[\"']?\s*[:=]\s*([0-9]*\.?[0-9]+)", line, re.I)
        if m:
            v = float(m.group(1))
            best = v / 100 if v > 1 else v
            continue
        hits = re.findall(r"(\d+)/(\d+) \[", line)
        if hits:
            a, b = (int(x) for x in hits[-1])
            if b:
                best = min(1.0, a / b)
    return best


PROVIDER = SSHProvider

__all__ = ["SSHProvider", "SSHError", "RunResult", "subprocess_runner", "parse_probe", "gpu_fit",
           "rental_instructions", "MODEL_FACTS", "ALLOWED_SSH_OPTIONS", "PROVIDER"]

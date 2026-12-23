# Renting training for your private variants

You don't have to rent anything: Periscope trains an adapter for every model it opens on the Mac it runs on, from the GGUF
you downloaded ([teach-your-models.md](teach-your-models.md#8-every-other-model-an-adapter-trained-here)). The ready recipes for rented
GPUs are for Qwen4 35B-A3B and GLM-5.3-Flash. Rent when that would take longer than
you want to wait (`python -m periscope.packs variant inspect MODEL.gguf` estimates it), or when you want a LoRA trained on
the 16-bit weights.

Your Spark serves the models; it can't always train them. Qwen4 35B-A3B trains on the Spark only by the `gguf`
route (Unsloth on the GGUF you serve): a 16-bit LoRA of it needs about 134 GB, because the model is about 56B
parameters once its Per-Layer N-gram Embedding (PLE) table is counted, and that is more than one Spark's 128 GB.
A 16-bit LoRA of GLM-5.3-Flash (320B parameters, about 640 GB in bf16) doesn't fit one Spark at all. Periscope's cloud
training takes a recipe folder made by `lora recipe`, trains it somewhere else (Hugging Face Jobs, Together AI,
Fireworks AI, or any GPU machine you can SSH into), and brings the adapter back to
`<recipe>/cloud/results/<provider>-<job id>/` with the exact commands that put it on your Spark.

> **Status: implemented from the services' docs and SDK sources; not yet run against the real services from
> here.** Hugging Face, Together and Fireworks couldn't be reached from the machine this was built on, so every
> provider was tested against local stand-ins that answer in the documented shapes (see
> [What was checked, and what wasn't](#what-was-checked-and-what-wasnt)). Expect the first real run of each provider
> to need small fixes, and read every plan before you agree to it.

The whole private-LoRA path (export, recipe, training on your Spark, merge, EXL3, the verdict) is in
[private-lora.md](private-lora.md); the file formats (job records, the uploads ledger, the index) are in
[knowledge-packs.md](knowledge-packs.md#cloud-jobs-records-the-uploads-ledger-and-your-private-index).

Contents: [Which route for which model](#which-route-for-which-model) ·
[Credentials](#credentials) · [Consent and your private data](#consent-and-your-private-data) ·
[The commands](#the-commands) · [The providers, one by one](#the-providers-one-by-one) ·
[What comes back, and the next steps](#what-comes-back-and-the-next-steps) · [Costs](#costs) ·
[Forget](#forget) · [What was checked, and what wasn't](#what-was-checked-and-what-wasnt)

## Which route for which model

For a LoRA trained on another machine:

| Model | First choice | Also fine | Avoid |
|---|---|---|---|
| **Qwen4 35B-A3B** (llama.cpp `qwen4exp`) | **Your Spark** (`lora recipe --route gguf`, the default when you give `--base-gguf`): Unsloth on the GGUF you serve; nothing leaves the machine | For a 16-bit LoRA (`--route lora16` or `merge`: ~112 GB of bf16 weights, ~134 GB needed): **Hugging Face Jobs** (`rtx-pro-6000x2`, or `h200`, which is tight) or **one H200, two 80/96 GB GPUs or a B200 over SSH**. **Together AI** if it offers your exact base (the plan asks Together with your key). **Fireworks AI** if you're fine with the variant staying hosted there (downloads are tried, but not confirmed) | one 80 GB H100 for a 16-bit LoRA (only with `ple_offload`, below) |
| **GLM-5.3-Flash** (`glm5-next`) | **An 8x H200 or 8x B200 machine over SSH** (one machine; ~768 GB needed). Then merge + EXL3 on your Spark | **Hugging Face Jobs** `h200x8` (1128 GB), if your account can start it | **Together**: it lists GLM-5.3, not GLM-5.3-Flash, and an adapter trained on GLM-5.3 won't load on Flash, so its plan refuses (unless you ask for a GLM-5.3 variant on purpose: it then works only where GLM-5.3 runs). **Fireworks**: only if your account's tunable list offers GLM-5.3-Flash; listing only GLM-5.3, its plan refuses. **8x H100 80GB**: 640 GB isn't enough |

Why 16-bit for both: 4-bit QLoRA isn't supported for MoE models by Unsloth, so the 16-bit weights have to fit in GPU
memory. (Training on your Mac does work on the quantized weights, piece by piece; it is slower per step.) Periscope's memory rule is the parameters on the GPU x 2 bytes x 1.2: Qwen4 about 134 GB (all ~56B, since
`train_lora.py` loads the frozen PLE table onto the GPU with the rest), GLM-5.3-Flash about 768 GB. With the option
`ple_offload` (`--option ple_offload=true`) the plan counts only Qwen4's ~35B main parameters, about 84 GB: use it
only with a trainer that really keeps the PLE table off the GPU (`train_lora.py` doesn't by itself), and never on a
unified-memory box like the Spark, where the CPU and the GPU share the same memory.

The rented route never changes how you serve: a Qwen4 adapter that only touches attention is loaded by llama.cpp
next to your base GGUF; anything else is merged into the base and quantized again; a GLM adapter is always merged,
turned into EXL3 and served by your `glm-5.3-flash-1210-dgx-spark` checkout (`scripts/variant.sh use`, on the
`claude/private-variant` branch). See [What comes back](#what-comes-back-and-the-next-steps).

## Credentials

| Provider | Name | Needs | Where to get it |
|---|---|---|---|
| Hugging Face Jobs | `hf-jobs` | `HF_TOKEN` (a **write** token; fine-grained tokens need repo write and Jobs), the `huggingface_hub` package, a positive credit balance | huggingface.co, Settings, Access Tokens |
| Together AI | `together` | `TOGETHER_API_KEY` | api.together.ai, Settings, API keys |
| Fireworks AI | `fireworks` | `FIREWORKS_API_KEY` and `FIREWORKS_ACCOUNT_ID` | fireworks.ai, Settings |
| Any machine over SSH | `ssh` | nothing in Periscope: your SSH key (or agent) and `ssh` + `rsync` on both ends | your rental provider's console, or your own machine |

Periscope reads credentials from the environment first, then from `<data>/credentials.json` (mode 0600; `<data>` is
`$PERISCOPE_DATA`, else `~/.periscope`). `lora cloud login PROVIDER` asks for each value with a hidden prompt (never
on the command line) and writes that file; `lora cloud login PROVIDER --remove` deletes them. `lora cloud check
PROVIDER` asks the service whether the key works (Hugging Face: whether the token may create repos and start jobs).

Credentials go to the provider and nowhere else. Every plan, job record, ledger entry, log, recipe history line and
error message is scrubbed of them before it is shown or written, even if a service echoes a key back; the tests
check this with fake keys. A `lora cloud` command also prints every provider's credentials as `***` in anything it
writes to the terminal (tracebacks and `-v` log lines included). For SSH jobs, keys never travel: a setting that
looks like a credential (an `hf_...` token in `env`, `--hub-token` with a value, a password in a URL) is refused at
plan time. `--option KEY=VALUE` and `--ssh-option KEY=VALUE` refuse a setting whose name reads as a credential (a
whole part such as token, secret, password, api_key or credentials, or auth, bearer, cookie; special-token names like
`eos_token` are fine) or whose value looks like an `hf_`/`sk-`/`tgp_`/`fw_`/`gh*_` key (exit 2, "that looks like a
credential"). Log in on the box itself (`huggingface-cli login`) when the base model is gated.

## Consent and your private data

Nothing is uploaded until you say yes to a plan that names the provider.

1. **Plan** shows exactly what would leave the machine: every file with its size and sha256, where each one goes,
   how long it stays there, what stays home, and one plain sentence, for example:

   > This uploads 1 file (2.3 KB of training examples, including text from books you own) to Together AI (Together
   > AI Files API (api.together.xyz), purpose 'fine-tune', in your Together account). It stays there until you
   > delete it: [...] 'forget' deletes the uploaded file and the job's model and checkpoints. Kept on this machine,
   > not sent: data/heldout.json, data/manifest.json. Because it includes text from books you own, sending it needs
   > a second, separate yes (--allow-private-data).

2. **Submit** needs `--i-understand-this-uploads-my-data` (`consent.uploads_ok = true`) for that provider. A
   consent given for one provider never covers another. Options must be spelled in full: abbreviations such as
   `--i-u` are refused, so no consent is given by a fragment.
3. **Book text needs a second, separate yes**: `--allow-private-data` (`consent.private_data_ok = true`). Book text
   is decided by what the export wrote: `data/manifest.json`'s `"private": true`, its `personal_copy_packs`, a pack
   marked `personal_copy`, or the recipe's `personal_copies`. The `"private": true` that `lora recipe` writes at the
   top of every recipe.json means "for your private training", not "holds book text", and is not read. When the
   manifest is missing or says nothing, the data is treated as holding book text and the sentence says why. The plan
   names the books (`consent.private_books`, from the manifest's `books`).
4. **The consent is bound to the plan.** It records the files (by sha256), every destination, the job settings and
   the provider's endpoint. If anything changes before submit (you edit train.jsonl, pick another flavor, point
   the SSH provider at another machine), submit refuses with "Nothing was sent" and you plan again. The one
   exception is a time stamp inside a destination's name (Fireworks names each plan's dataset afresh).
5. **Every upload is recorded** in `<recipe>/cloud/uploads.json` before it starts: when, which provider, every file
   with its size and sha256, where it went, what stayed home, the sentence you agreed to (and whether you gave the
   second yes). The entry is then updated with the job id or the failure, and later with what `forget` deleted and
   what the provider kept.

What never leaves the machine, with any provider: `data/manifest.json` (pack names, book titles, and the export's
own "nothing was uploaded anywhere" note, which would become untrue), `data/heldout.json` (the held-out tests:
`lora eval` uses them here, and training never reads them), `data/dropped.jsonl` and `recipe.json`. A plan that
would send one of them, as it is or as a converted copy, is marked unsupported, whatever the provider says. Also
never sent: the recipe's `cloud/` folder (job records, results, the ledger), base weights and GGUFs, hidden files and
folders, and files named like keys. The SSH provider also keeps `README.md`, `recipe.env` and `convert_and_serve.sh`
home (they are for this machine), and any folder holding an `adapter_config.json` (an adapter you trained here
before: the box writes its own, and fetch must not take the old one for the job's result). Together and Fireworks upload only a converted copy of `data/train.jsonl` (chats
only: role and content), plus `prefs.jsonl` for a Together DPO job.

**Job records are trusted only when this machine wrote them.** A record decides which remote job, repos or host
Periscope touches with your credentials, and records can arrive inside someone else's pack. So status, logs, fetch,
cancel and forget act only on records listed in your private `<data>/cloud-jobs.json` (mode 0600), unchanged and
where they were written. Anything else shows up in `lora cloud list` as foreign, with a warning, and is refused. If
you moved a recipe folder or lost `<data>`, check where the record points and take it back in with
`lora cloud adopt RECORD.json` (`cloud_train.adopt_job(path)`).

## The commands

All of these run from Periscope's `engine/` folder (`--help` on any of them says more). `RECIPE` is a recipe's
folder or its slug (`lora list`); `JOB` is a job id, `<provider>-<job id>`, or the job record's path
(`<recipe>/cloud/jobs/<provider>-<job id>.json`).

| What | CLI (`python -m periscope.packs ...`) | Python (`from periscope.packs import cloud_train as ct`) |
|---|---|---|
| List providers, configured or not | `lora cloud providers` | `ct.providers()` |
| Save (or remove) a key | `lora cloud login PROVIDER [--remove]` | `ct.save_credentials("together", {"TOGETHER_API_KEY": "..."})` |
| Check a key or a box | `lora cloud check PROVIDER [--host H --user U --port P --identity-file F]` | `ct.check_provider("ssh", host="1.2.3.4", user="root", port=22022)` |
| Bases a service can tune | `lora cloud models PROVIDER` | `ct.provider_models("fireworks")` |
| Plan (uploads nothing) | `lora cloud plan RECIPE --provider P [--flavor F] [--gpus N] [--base-model-id ID] [--host H ...] [--option KEY=VALUE ...]` | `plan = ct.plan_job(recipe, "hf-jobs", {"flavor": "h200"})` |
| Submit | `lora cloud submit RECIPE --provider P (the same settings) --i-understand-this-uploads-my-data [--allow-private-data]` | `ct.submit_job(recipe, "hf-jobs", {"flavor": "h200"}, ct.consent_for(plan, uploads_ok=True, private_data_ok=True))` |
| Follow | `lora cloud status JOB`, `lora cloud logs JOB [--tail N]` | `ct.job_status(job)`, `ct.job_logs(job, tail=200)` |
| Bring the adapter home | `lora cloud fetch JOB [--dest DIR]` | `got = ct.fetch_job(job)`; then `got["next_steps"]` |
| Stop | `lora cloud cancel JOB` | `ct.cancel_job(job)` |
| Delete the remote copies | `lora cloud forget JOB [--delete-adapter] [--forget-model] [--forget-job]` | `ct.forget_job(job)` |
| Every job this machine knows | `lora cloud list` | `ct.list_jobs(store)` |
| Take in a record you trust | `lora cloud adopt RECORD.json` | `ct.adopt_job(path)` |
| Cost arithmetic | (part of `plan`) | `ct.estimate(recipe, gpu="h100", provider="hf-jobs")` |

Submit with the same settings you planned with (they are bound to your consent): different ones are refused, on
purpose. `--option KEY=VALUE` takes any other provider setting (JSON values such as `25` or `true` are read as such),
e.g. `max_price_usd=25`, `timeout=8h`, `method=dpo`, `ple_offload=true`; `--ssh-option KEY=VALUE` passes an extra
`-o` option from the SSH provider's allowlist (ProxyJump, ServerAliveInterval, ...). The plan's text output lists
every scalar of the estimate (`usd`, `max_usd`, `timeout_hours`, `setup_hours` and `usd_includes` first; a missing
value shows as `unknown`); the nested parts are in `--json`.

HTTP (Periscope engine): `GET /lora/cloud/providers`, `GET /lora/cloud/providers/{name}` (`?check=true` asks the
provider whether the saved credentials work, `?models=true` lists its bases), `POST /lora/cloud/login {provider,
values, check}` (answers with names only, never values), `POST /lora/cloud/plan {recipe, provider, options}`,
`POST /lora/cloud/submit {recipe, provider, options, consent}` (send back the `consent` block the plan returned,
with `uploads_ok` and, for book text, `private_data_ok` set, and the same options; a bare `{provider, uploads_ok[,
private_data_ok]}` works too), `GET /lora/cloud/jobs`, `GET /lora/cloud/jobs/{id}` (`?refresh=true` asks the
provider for the state, `?logs=N`), `POST /lora/cloud/jobs/{id}/fetch` (a job), `.../cancel`, `.../forget
{delete_adapter, forget_model, forget_job}`. A missing or wrong consent is a 403 with nothing sent; a foreign record
is refused. In the app, the Workshop's **Train in the cloud…** tab drives the same routes and shows the plan's
sentence as it is.

A whole run, from Python:

```python
from periscope.packs import cloud_train as ct

recipe = "~/KnowledgePacks/_lora/qwen4-godot-4"
plan = ct.plan_job(recipe, "hf-jobs", {})
print(plan["consent"]["text"])                 # read it
for n in plan["notes"]:
    print("-", n)
job = ct.submit_job(recipe, "hf-jobs", {}, ct.consent_for(plan, uploads_ok=True))
ct.job_status(job)                             # {"state": "running", "progress": 0.4, "message": ...}
got = ct.fetch_job(job)                        # -> <recipe>/cloud/results/hf-jobs-<job id>/adapter
for step in got["next_steps"]:
    print(step["what"]); print("  $", step["command"] or "(advice)")
ct.forget_job(job)
```

## The providers, one by one

### Hugging Face Jobs (`hf-jobs`)

- **What happens**: each submission gets its own pair of **private** repos, `<you>/periscope-<slug>-data` (a
  dataset repo with data/ minus the files kept home, train_lora.py, the requirements file, Periscope's job script
  and the job settings) and `<you>/periscope-<slug>-adapter` (a model repo the job fills); later runs get `-2-`,
  `-3-`, and so on. Submit checks the token can read the base model, creates both repos with
  `create_repo(exist_ok=False)` and checks they really are private, then starts a Job in the `huggingface/trl` image
  with `HF_TOKEN` as an encrypted job secret (never in the command). The job runs the recipe's own `train_lora.py`
  command and uploads the adapter, then a done marker naming the job id. If anything fails after a repo was created,
  submit deletes the repos it created in that call.
- **Hardware**: picked from Hugging Face's live flavor list (or the documented table, and the plan says which):
  enough GPU memory and disk, then a flavor with at least 5% to spare over one that is merely tight, then the fewest
  GPUs, then the lowest price. Qwen4 (~134 GB) gets `rtx-pro-6000x2` (192 GB) ahead of one `h200`, which holds it
  with under 5% to spare; with `ple_offload`, one 96 GB `rtx-pro-6000`. GLM-5.3-Flash needs `h200x8`. Multi-GPU
  flavors run one process that spreads the model over every GPU.
- **Timeout**: Hugging Face's own default is 30 minutes, so the plan always sets one: 3 x the time estimate plus
  setup, never below 6 h for Qwen4, 24 h for GLM and 6 h for another model; without an estimate, 12 h (Qwen4 or
  another model) or 48 h (GLM). The plan shows the timeout and the most it can then cost (`max_usd`).
- **Options**: `flavor`, `gpus`, `base_model_id` (the Hub id, needed when recipe.json's base is a local folder),
  `timeout`, `namespace`, `dataset_repo` / `adapter_repo` (must not exist yet), `image`, `launcher` (`python`,
  `torchrun`, `accelerate`), `job_log` (`progress` keeps training text out of the job log, the default for book
  text), `requirements` (a file inside the recipe), `params_total` / `params_active` (for the time estimate),
  `ple_offload`.
- **GLM**: Z.AI publishes GLM-5.3-Flash in block FP8 (~306 GiB). With that base the job passes
  `train_lora.py --dequantize-fp8` (transformers' `FineGrainedFP8Config(dequantize=True)`, not yet verified on
  GLM), or give a bf16 copy as `base_model_id`.
- **What stays at Hugging Face**: the adapter repo (until you delete it), and each job's record and log (the Jobs
  API has no delete).

### Together AI (`together`)

- **What happens**: `data/train.jsonl` is converted to Together's chat format (`train_on: last` sends earlier
  assistant turns with weight 0), checked against Together's rules line by line, uploaded to the Files API (signed
  URL, sha256 checked), then a LoRA fine-tune is created. Before it starts, Together's price estimate is read: the
  job doesn't start if Together says you can't proceed, if the price is over `max_price_usd`, or if `max_price_usd`
  is set and no price comes back (unless `ignore_price_limit`); the uploaded file is then deleted again. Fetch
  downloads the adapter checkpoint (`checkpoint=adapter`) and unpacks it as a PEFT folder.
- **Your base must be on Together's list**: Together has no endpoint that lists its tunable models, so the plan asks
  `/fine-tunes/models/limits` about the candidates with your key. Without a key it uses the documented limits and
  stays unsupported until confirmed. Qwen4 35B-A3B: text-only LoRA post-training was announced on Dec 16 2026, with
  rank up to 64; it may be offered only through Together's RL post-training service, which this provider doesn't
  drive, and the plan says so. GLM: Together lists GLM-5.3 (attention-only targets q_a_proj, q_b_proj,
  kv_a_proj_with_mqa, kv_b_proj, o_proj; rank at most 16), **not GLM-5.3-Flash**, so the plan refuses.
  `allow_different_base` trains GLM-5.3 anyway, and the result works only where GLM-5.3 runs.
- **Settings** come from recipe.json's hyperparameters; the plan's notes list every value Together makes Periscope
  change (rank over the model's maximum, a batch outside its range...). Together's batch size is the whole batch per
  step (batch x grad_accum, raised to Together's minimum with a note). Options: `base_model_id`, `method` (`sft`, or
  `dpo` from prefs.jsonl with `from_checkpoint`), `rank`, `alpha`, `epochs`, `learning_rate`, `batch_size`,
  `max_seq_length`, `max_price_usd`, `ignore_price_limit`, `allow_different_base`, `drop_invalid_rows`.
- **Forget** deletes the uploaded file and the job with its model and checkpoints (a running job is cancelled
  first). **Fetch first**, or the adapter is gone.

### Fireworks AI (`fireworks`)

- **What happens**: a private dataset record is created, the converted chats are uploaded and validated, then a
  supervised fine-tuning job with LoRA runs on the base the plan picked: yours (`base_model_id`), or the matching one
  in your account's tunable list (Qwen4 35B-A3B for a Qwen4 recipe, GLM-5.3-Flash for a GLM one; another size, the
  vision model or plain GLM-5.3 only when you name it, with a warning that the adapter won't fit your Spark's model).
  Rank is rounded to a power of two from 4 to 32, with a note. Fireworks chooses the GPUs, the LoRA's layers, batch
  size and alpha itself, and the plan lists what it doesn't send.
- **Downloads aren't confirmed.** Fetch asks for the model's download endpoint. If Fireworks hands out the files,
  you get a PEFT folder (checked as safetensors before it's accepted). If it refuses, fetch returns no adapter and
  says so plainly: the variant stays hosted at Fireworks; use it through their API (deploy it serverless or on a
  dedicated deployment), or train elsewhere to keep the weights.
- **GLM**: when Fireworks' list has GLM-5.3 (`glm-5p3`) but not GLM-5.3-Flash, the plan refuses; `base_model_id`
  set to GLM-5.3 gives you a variant hosted at Fireworks only.
- Options: `base_model_id`, `lora_rank`, `epochs`, `learning_rate`, `max_context_length`, `train_on`,
  `price_per_million_tokens`. Forget deletes the dataset and every copy Fireworks lists as made from it; the
  trained model and the job record only with `--forget-model` / `--forget-job`.

### Any GPU machine over SSH (`ssh`)

For RunPod, Lambda, Vast.ai, CoreWeave, a friend's rig or your second Spark. This is the route for GLM-5.3-Flash on
8x H200/B200 and for a 16-bit Qwen4 LoRA on one H200.

- **Rent**: a machine with the GPUs below, SSH access and your public key added (a PyTorch image saves install
  time). RunPod and Vast.ai usually give `root` on a non-standard port; Lambda usually gives `ubuntu` on port 22.
  `lora cloud plan RECIPE --provider ssh` without a host prints these instructions.
  - Qwen4 35B-A3B (16-bit): one H200 141GB, two 80 GB (or 96 GB) GPUs, or a B200; one 80 GB GPU only with
    `ple_offload` and a trainer that keeps the PLE table off the GPU.
  - GLM-5.3-Flash: eight H200 (141 GB) or B200 (180 GB) GPUs on **one** machine, and room for the base model
    download (Z.AI's FP8 release is ~306 GiB; the plan warns below ~724 GB free, enough for a bf16 copy).
- **Check**: `lora cloud check ssh --host HOST --user USER --port PORT` logs in once, runs `nvidia-smi`, and reports
  GPUs, memory, disk, Python and rsync. The plan says whether the model fits ("fits" or "tight") and refuses a box
  that's too small. A box whose GPU reports no memory of its own (unified memory, like a Spark's GB10) is measured by
  its system RAM, and the plan says so.
- **What happens**: submit makes a new job folder (`~/periscope-jobs/<slug>-<UTC time>-<id>`, with a
  `.periscope-job` marker), copies exactly the planned files with `rsync -a -L --files-from`, and starts
  `train_lora.py` with the recipe's own arguments, detached, so it survives your SSH session ending. Status reads
  the marker, pid and exit code; fetch copies back the final adapter folder (not checkpoints or optimizer state),
  train_manifest.json and train.log, with no links, devices or permission bits.
- **Options**: `host`, `user`, `port`, `identity_file`, `ssh_options` (a dict, from an allowlist; ProxyCommand and
  friends are refused), `remote_dir` (inside a `periscope-jobs` folder, new or empty), `setup` (a shell command run
  first; default: pip install the recipe's requirements), `python`, `launcher`, `env` (non-secret variables only),
  `gpus`, `need_gb`, `ple_offload`, `train_args` (added after the recipe's own arguments; `recipe_args: false`
  replaces them), `force`. Train GLM with the plain python launcher: train_lora.py spreads the model over every GPU
  it sees.
- **Privacy**: the data goes straight to the box, encrypted by SSH. Whoever runs the box can read its disks.
  Forget deletes the job folder (only a folder holding the marker); destroy the instance to be sure.

## What comes back, and the next steps

`fetch` puts the result in `<recipe>/cloud/results/<provider>-<job id>/` and returns `next_steps`: the exact
commands for your adapter, with paths filled in. Where Periscope doesn't know a path, the commands use
placeholders: `LLAMA_CPP` (your llama.cpp checkout), `BASE.gguf`, `BASE_HF_DIR`, `GLM_REPO` (your
glm-5.3-flash-1210-dgx-spark checkout), `RECIPE` (the recipe folder, when it isn't known). Every `lora eval` it
prints says `--godot` or `--no-godot` outright. Periscope reads the adapter's own tensor names to decide
which route applies.

**Qwen4, adapter on attention only** (the recipe default, `--targets attention`): llama.cpp loads it next to your
base GGUF.

```bash
python LLAMA_CPP/convert_lora_to_gguf.py --base-model-id Qwen/Qwen4-35B-A3B --outfile RESULTS/adapter.gguf RESULTS/adapter
python -m periscope.packs lora fuse RESULTS/adapter.gguf --base BASE.gguf --out RESULTS/adapter-fused.gguf
llama-server -m BASE.gguf --lora RESULTS/adapter-fused.gguf --alias qwen4 --port 8080
python -m periscope.packs lora eval --url http://127.0.0.1:8080/v1 --model qwen4 --toggle-lora --packs PACKS --godot
```

(`--base BASE_HF_DIR` instead of `--base-model-id` when recipe.json's base is a local folder; the converter only
reads the config and tokenizer. `lora fuse` puts the split in_proj_qkv / in_proj_z adapters into the GGUF's fused
`attn_qkv_gate` tensor, which llama.cpp otherwise refuses. `Qwen/Qwen4-35B-A3B` is the id Hugging Face's Qwen4 blog
links; it stands for whatever Hub id your recipe names. Add `--recipe-dir RECIPE` to `lora eval` so the held-out set
is the export's and the report lands beside recipe.json, and run the recipe's `parity_check.py` once before you trust
the comparison: [private-lora.md](private-lora.md#check-that-llamacpp-computes-qwen4-the-way-transformers-does).)

**Qwen4, adapter touching the routed experts** (or saving whole modules such as embeddings): llama.cpp can't load
expert LoRAs ([llama.cpp#34019](https://github.com/ggml-org/llama.cpp/issues/34019)), so it goes the merge route.

```bash
hf download Qwen/Qwen4-35B-A3B --local-dir BASE_HF_DIR      # when recipe.json names a Hub id, not a folder
python -m periscope.packs lora merge --base-hf BASE_HF_DIR --adapter RESULTS/adapter --out RESULTS/merged --dtype bf16
python LLAMA_CPP/convert_hf_to_gguf.py RESULTS/merged --outtype bf16 --outfile RESULTS/merged-bf16.gguf
llama-quantize RESULTS/merged-bf16.gguf RESULTS/merged-Q4_K_M.gguf Q4_K_M
llama-server -m RESULTS/merged-Q4_K_M.gguf --alias my-variant --port 8081
python -m periscope.packs lora eval --url http://127.0.0.1:8080/v1 --model BASE_MODEL \
    --adapter-url http://127.0.0.1:8081/v1 --adapter-model my-variant --packs PACKS --godot
```

**GLM-5.3-Flash, always**: merge on the Spark (it streams shard by shard, so it fits in the Spark's memory),
quantize to EXL3, then point your GLM repo at it.

```bash
hf download zai-org/GLM-5.3-Flash --local-dir BASE_HF_DIR    # block FP8, ~306 GiB
python -m periscope.packs lora merge --base-hf BASE_HF_DIR --adapter RESULTS/adapter --out RESULTS/merged --dtype bf16
python -m periscope.packs lora exl3-command --merged RESULTS/merged --out RESULTS/exl3 --bits 2.5 --head-bits 6
#   ... then run the exllamav3 command it prints (needs a CUDA GPU)
cd GLM_REPO && ./scripts/variant.sh use RESULTS/exl3 my-variant     # checks the folder, writes scripts/local.sh
cd GLM_REPO && ./start.sh restart                                   # serves it as model GLM-5.3-Flash-my-variant
```

The merge reads the FP8 release as it is: tensors the adapter touches are dequantized, merged and written in bf16;
every other tensor is copied byte for byte and stays FP8. So the merged copy is the release's ~306 GiB plus one byte
per weight for the touched tensors: about 306-323 GiB with the recipe's attention-only targets, growing towards a
bf16 copy's ~640 GB only if the adapter touches the routed experts **[estimate from the parameter counts; the dry run,
`lora merge ... --dry-run`, prints the exact bytes]**. Budget about 850 GiB of disk on the Spark for the base, the
merged copy and the ~95 GiB EXL3 folder with its work folder. Your
GLM repo also has `./scripts/variant.sh convert MERGED_DIR OUT_DIR` as an alternative to running the printed
exllamav3 command yourself. `./scripts/variant.sh stock` and a restart put the Spark back on the stock model.

The comparison: one Spark holds one GLM at a time, so `fetch`'s steps score the stock model while it still serves
and save that as a base report (before `variant.sh use`), then compare the variant with it after the restart, with
the same `--recipe-dir` (run on the Spark, so the URL is 127.0.0.1):

```bash
python -m periscope.packs lora eval --url http://127.0.0.1:8888/v1 --model GLM-5.3-Flash --kind tensorfold \
    --packs PACKS --godot --recipe-dir RECIPE --save-base-report         # before the switch
python -m periscope.packs lora eval --url http://127.0.0.1:8888/v1 --model GLM-5.3-Flash-my-variant --kind tensorfold \
    --recipe-dir RECIPE --against-report latest                         # after ./start.sh restart
```

**Hosted only** (Fireworks refused the download): no commands. Use the variant through the provider's API, or
train elsewhere to keep the weights. When the provider gives an endpoint and model name, `next_steps` prints a `lora
eval` that compares it with the base model there.

**Trained on a different model** (for example Together's GLM-5.3 for a GLM-5.3-Flash recipe): one warning and no
commands, because merging or converting it onto your base can't work.

## Costs

Periscope never invents a price. A plan shows three things:

1. **The compute arithmetic** (`ct.estimate`, every assumption listed in the result): tokens (characters / 3.5
   unless you give a tokenizer) x epochs x 6 x **active** parameters = FLOPs; GPU-hours = FLOPs / (30% of the GPU's
   dense BF16 peak). Memory = the parameters on the GPU x 2 bytes x 1.2 decides how many GPUs (`memory_options` gives
   both Qwen4 figures, with and without the PLE table). The parameter counts come from recipe.json
   (`params_total`, `params_active`) or Periscope's model facts: Qwen4 ~56B in total / ~3.8B active (Hugging Face's
   Qwen4 blog), GLM-5.3-Flash 320B / 18B (Z.AI's docs and model page). Not included: downloading the base (for GLM,
   ~306 GiB, often most of a small job's bill), installing, saving, minimum billing.
2. **The provider's own figure** where it gives one: Hugging Face's hourly flavor price from its live list (and the
   job's timeout as a cost cap: e.g. GLM's 24 h floor on `h200x8` at the documented $40/h is at most ~$960), Together's
   estimate after the upload and before the job starts, Fireworks' estimate once the job exists.
3. **Your prices**: `<data>/cloud_prices.json`, which you fill in from your provider's price page. USD per GPU-hour,
   or per machine-hour under a machine name (divided by its GPU count, and the division is shown):

   ```json
   {"ssh":       {"H200-141GB": 3.5, "B200-180GB": 5.0},
    "hf-jobs":   {"h200x8": 40.0, "rtx-pro-6000": 2.75},
    "together":  {"per_million_tokens": 3.0}}
   ```

   A single cost comes from one provider's prices only (`provider=` in Python; the plan passes its own): without it,
   `cost_usd` is None and `costs_by_provider` lists each provider's cheapest figure, so an SSH box's price is never
   shown as a Hugging Face cost. Your measured GPU speeds go in `<data>/cloud_gpus.json`, e.g.
   `{"H100-80GB": {"effective_tflops": 320, "memory_gb": 80}}`.

A worked example (5,000 chats of ~1,000 tokens, 2 epochs = 1e7 tokens; the figures `ct.estimate`'s formula gives):

| Model | Machine | FLOPs | GPU-hours | Wall-clock | At your price |
|---|---|---|---|---|---|
| Qwen4 35B-A3B (3.8B active) | 2x H100 (134 GB needs two 80 GB cards) | 2.28e17 | 0.21 | ~6.4 min | $0.53 at $2.50/GPU-h |
| Qwen4 35B-A3B | 2x RTX PRO 6000 (rough figure) | 2.28e17 | 0.42 | ~12.7 min | $1.16 at $2.75/GPU-h |
| Qwen4 35B-A3B, `ple_offload` | 1x RTX PRO 6000 (rough figure) | 2.28e17 | 0.42 | ~25 min | $1.16 at $2.75/h |
| GLM-5.3-Flash (18B active) | 8x H200 | 1.08e18 | 1.0 | ~8 min | $3.54 at $3.50/GPU-h |

With so little compute, the base model download, installing and setup dominate a GLM bill; the plan's `setup_hours`
and `usd_includes` say what its figure covers. The 30% utilization is a middle figure: MoE models often run lower,
so treat every time as a guess. That is why the Hugging Face timeout is 3 x the estimate plus setup, with a floor.

## Forget

Run `lora cloud forget JOB` once the adapter is home and you've checked it. It deletes what the provider's API lets
Periscope delete and lists the rest under `kept`. The ledger and the job record both note the outcome.

| Provider | Deleted | Kept (and how to remove it) |
|---|---|---|
| Hugging Face Jobs | the dataset repo the job's submit created (your files) | the adapter repo, unless you forget with `--delete-adapter` (or submitted with `delete_adapter`); each job's record and log (no delete API; only progress lines are logged for book text) |
| Together AI | the uploaded file; the fine-tune job with its model and checkpoints (a running job is cancelled first) | Together's own logs and billing records |
| Fireworks AI | the dataset and every copy Fireworks lists as made from it | the trained model and the job record, unless `--forget-model` / `--forget-job`; Fireworks' own backups and retention |
| SSH | the job folder on the box (only a folder holding Periscope's marker) | pip packages and the base model in the box's caches; the box itself: destroy the instance |

Over HTTP, `POST /lora/cloud/jobs/{id}/forget` takes the same switches: a switch sent (true or false) decides, and
one left out falls back to the provider's default (for `hf-jobs`, the `delete_adapter` the job was submitted with).
So `{"delete_adapter": false}` keeps the adapter repository.

## What was checked, and what wasn't

Nothing here has been run against the real Hugging Face, Together or Fireworks services, or a real rented box: those
hosts were unreachable from the machine it was built on. Each provider follows the sources below, and its tests
drive the whole path (plan, consent refusals, submit, status, logs, fetch, next steps, forget, no key in any file or
output) against a stand-in. The command line and the HTTP routes have their own tests (`tests/cli_g3_test.py`,
`tests/routes_g3_test.py`): abbreviated consent flags refused, keys hidden in output, consent refusals as 403 with
nothing sent.

| Part | Implemented from | Tested against | Not yet verified |
|---|---|---|---|
| Core (`cloud_train.py`): consent, ledger, records, estimate, next steps | provider-independent; llama.cpp `convert_lora_to_gguf.py` (`--base`, `--base-model-id`); `glm-5.3-flash-1210-dgx-spark` `scripts/variant.sh` (`claude/private-variant`) | a fake provider (`tests/cloud_train_test.py`) and the four real providers with their stand-ins | the RTX PRO 6000 and GB10 speeds (rough figures from NVIDIA's FP4 ratings; replace them in cloud_gpus.json); 30% utilization; the GLM served name follows variant.sh's code, which wasn't run here |
| Hugging Face Jobs | `huggingface_hub` v2.8.0 (commit 50c3c02a): `hf_api.py` (run_job, inspect_job, fetch_job_logs, cancel_job, list_jobs_hardware, create_repo, upload_folder, delete_files, auth_check), `_jobs_api.py`, `docs/source/en/guides/jobs.md`; `huggingface/trl` jobs guide | a disk-backed stand-in for `HfApi`, plus the real `huggingface_hub` client against a local FastAPI stub of the Hub | the live 409 / gated-repo answers; `HF_JOB_ID` inside every job attempt; `--dequantize-fp8` loading GLM-5.3-Flash on `h200x8`; `hf download` (not run) |
| Together AI | `together-py` (commit 4a5ebe74) and `together-python` (commit 37da5cd6): files, fine-tunes, events, cancel, download (`checkpoint=adapter`), limits, estimate-price, RL supported models | an `httpx.MockTransport` stub and a uvicorn server answering in the SDKs' shapes | whether Qwen/Qwen4-35B-A3B is offered by `/fine-tunes` (or only by RL post-training); per-message weight 0 meaning "don't train"; batch size semantics |
| Fireworks AI | `fireworks-ai` 1.2.46 (types: dataset, supervised fine-tuning job, create params); `firectl sftj create` docs | a FastAPI stub on 127.0.0.1 (datasets, signed uploads, validate, SFT jobs, models, download endpoint) | which bases your account can tune (GLM-5.3-Flash or not); whether weights can be downloaded for your account; weight 0 semantics; 409 on a duplicate dataset id; auto-carved evaluation splits |
| SSH | OpenSSH `ssh.c` / `readconf.c` / `clientloop.c` (commit 2998435b), rsync `rsync.1.md` (commit c407ce68) | a stand-in box (bash in a temp home, an rsync that follows real rsync's link rules); an opt-in test with a real sshd on 127.0.0.1 (`PERISCOPE_TEST_REAL_SSH=1`) | a real rented box (RunPod, Lambda, Vast.ai); the pid check needs Linux `/proc` |

Run the tests yourself:

```bash
cd engine
python -W ignore -m unittest tests/cloud_train_test.py tests/cloud_hf_jobs_test.py tests/cloud_together_test.py \
    tests/cloud_fireworks_test.py tests/cloud_ssh_test.py -v
```

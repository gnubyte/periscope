# -*- mode: python ; coding: utf-8 -*-
# The engine's PyInstaller build, run from engine/ (after app/scripts/build-engine.js has written build/sanitized):
#   python -m PyInstaller periscope-engine.spec --noconfirm --clean --distpath dist --workpath build/pyinstaller
# build-engine.js runs exactly that. It carries the sanitized --paths, --collect-submodules periscope and uvicorn,
# --collect-all gguf, tokenizers and pypdfium2, the data folders below, and what llama.cpp's converter needs. A build that doesn't use this file has no
# Godot task suite (godot.list_tasks() then raises GodotError saying so).
# The graph helper (periscope-graph, engine/native) isn't in here: build-engine.js builds it and puts it next to the program,
# where the engine looks for it (periscope/graph/llama.py). Without it the engine opens only the models it has its own code for.
# Nor is llama.cpp's converter for other kinds of model files (llama-convert, periscope/convert.py), which goes there too: it
# stays Python source, run by this same program (periscope-engine --convert). What it imports has to be in here, so
# native/build.py must have made it before this runs.
import ast
import importlib.util
import re
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules
from PyInstaller.utils.hooks import collect_all

datas = []
binaries = []
hiddenimports = []
hiddenimports += collect_submodules('periscope')
hiddenimports += collect_submodules('uvicorn')
tmp_ret = collect_all('gguf')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('tokenizers')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
# strands read PDFs with PDFium (its native library ships inside the wheel)
tmp_ret = collect_all('pypdfium2')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('pypdfium2_raw')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
# Godot as judge: the task suite (task.json, harnesses, reference scripts; all 21 tasks) is data, which
# collect_submodules skips
datas += [('periscope/packs/godot_suite', 'periscope/packs/godot_suite')]
# Read from disk as files, not imported: the LoRA recipe's templates (lora_recipe.TEMPLATES, copied into every recipe)
# and the script a Hugging Face job runs (cloud_providers/hf_jobs.ENTRY_FILE, uploaded as text)
datas += [('periscope/packs/lora_templates', 'periscope/packs/lora_templates')]
datas += [('periscope/packs/cloud_providers/hf_job_entry.py', 'periscope/packs/cloud_providers')]


def converter_imports(folder):
    """What llama.cpp's converter imports, read from its source: PyInstaller doesn't see it, since it isn't a part of the engine."""
    files = sorted(Path(folder).rglob('*.py'))
    if not files:
        raise SystemExit(f'{folder} is missing: run python native/build.py first (app/scripts/build-engine.js does)')
    own, names = {'conversion', 'gguf', 'mistral_common'}, set()        # (the last one is asked for only if it is there)
    for f in files:
        for node in ast.walk(ast.parse(f.read_text(encoding='utf-8'))):
            if isinstance(node, ast.Import):
                names |= {a.name for a in node.names}
            elif isinstance(node, ast.ImportFrom) and not node.level and node.module.split('.')[0] not in own:
                names.add(node.module)
                names |= {f'{node.module}.{a.name}' for a in node.names if is_module(f'{node.module}.{a.name}')}
    return sorted(n for n in names if n.split('.')[0] not in own and n != '__future__')


def is_module(name):
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError, AttributeError):
        return False


def without_models():
    """(what the converter needs of transformers, what it doesn't): how vocabularies and descriptions are read, for every kind of
    model; not the models themselves (they would be 40 MB of Python), what makes pictures of numbers, nor what trains."""
    root = Path(importlib.util.find_spec('transformers').origin).parent
    keep, leave = ['transformers'], []
    for f in sorted(root.rglob('*.py')):
        at = f.relative_to(root).with_suffix('').parts
        if at[0] == 'models':
            good = len(at) == 2 or at[-1] == '__init__' or at[1] == 'auto' or at[-1].startswith(('configuration_', 'tokenization_'))
        elif at[0] == 'generation':
            good = at[-1] in ('__init__', 'configuration_utils')
        else:
            good = not re.match(r'(pipelines|quantizers|cli|commands|data|loss|exporters|decision|onnx|sagemaker|kernels|trainer|training_args|testing_utils|'
                                r'optimization|benchmark|modelcard|hf_argparser|keras|tf_|flax_)', at[0])
        (keep if good else leave).append('.'.join(('transformers', *(at[:-1] if at[-1] == '__init__' else at))))
    return keep, [n for n in leave if n not in keep]


hiddenimports += converter_imports('native/build/llama-convert')
keep, leave = without_models()
hiddenimports += keep + ['google.protobuf.internal.builder', 'google._upb._message']      # (sentencepiece's own format, read by the last two)
# What transformers uses if it is there (faster parts for some GPUs, other packages for training), what only the command line
# tools of these packages use, and huggingface_hub's own downloader: a conversion fetches nothing.
leave += ['kernels', 'hf_xet', 'typer', 'rich', 'pygments', 'accelerate', 'peft', 'datasets', 'pandas', 'pyarrow', 'scipy', 'sklearn', 'PIL', 'torchvision', 'torchaudio', 'librosa',
          'mistral_common', 'tensorflow', 'flax', 'jax', 'IPython', 'matplotlib', 'pytest']

a = Analysis(
    ['run_engine.py'],
    pathex=['build/sanitized', '.'],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=leave,
    noarchive=False,
    optimize=0,
)
# transformers reads its own source files to know what is where (utils/import_utils.py). A file that isn't there doesn't exist for it.
# (Nor may the list of installed packages name one that isn't.)
gone = {n.replace('.', '/') + '.py' for n in leave}
a.datas = [d for d in a.datas if (at := d[0].replace('\\', '/')) not in gone and not (
    '.dist-info/' in at and at.split('-')[0].replace('-', '_') in leave)]
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='periscope-engine',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='periscope-engine',
)

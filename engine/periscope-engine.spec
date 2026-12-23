# -*- mode: python ; coding: utf-8 -*-
# The engine's PyInstaller build, run from engine/ (after app/scripts/build-engine.js has written build/sanitized):
#   python -m PyInstaller periscope-engine.spec --noconfirm --clean --distpath dist --workpath build/pyinstaller
# build-engine.js runs exactly that. It carries the sanitized --paths, --collect-submodules periscope and uvicorn,
# --collect-all gguf, tokenizers and pypdfium2, and the data folders below. A build that doesn't use this file has no
# Godot task suite (godot.list_tasks() then raises GodotError saying so).
# The graph helper (periscope-graph, engine/native) isn't in here: build-engine.js builds it and puts it next to the program,
# where the engine looks for it (periscope/graph/llama.py). Without it the engine opens only the models it has its own code for.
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


a = Analysis(
    ['run_engine.py'],
    pathex=['build/sanitized', '.'],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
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

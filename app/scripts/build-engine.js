// Packages the Python engine into a self-contained folder with PyInstaller:
//   engine/dist/periscope-engine/periscope-engine(.exe)
// with the graph helper beside it (periscope-graph, built from llama.cpp by engine/native/build.py), through which the
// engine opens every model it has no code of its own for, and llama.cpp's converter (llama-convert, Python source), which
// makes a file it can open of a model that comes as .safetensors. electron-builder then copies that folder into the app's
// resources/engine.
// Run on each target OS (PyInstaller does not cross-compile): npm run build:engine
// Needs git and a C++ compiler for the helper (engine/native/build.py says more), and gets CMake from PyPI if there is none.
const { execFileSync, spawnSync } = require('child_process');
const path = require('path');
const fs = require('fs');

const engineDir = path.resolve(__dirname, '..', '..', 'engine');
const win = process.platform === 'win32';
const venvPy = path.join(engineDir, '.venv', win ? 'Scripts' : 'bin', win ? 'python.exe' : 'python');
const py = process.env.PERISCOPE_PYTHON || (fs.existsSync(venvPy) ? venvPy : (win ? 'python' : 'python3'));
const run = (args) => { console.log('>', py, args.join(' ')); execFileSync(py, args, { cwd: engineDir, stdio: 'inherit' }); };

if (!fs.existsSync(venvPy) && !process.env.PERISCOPE_PYTHON) {
  console.log('No engine/.venv found: creating one');
  execFileSync(win ? 'python' : 'python3', ['-m', 'venv', '.venv'], { cwd: engineDir, stdio: 'inherit' });
}
const python = fs.existsSync(venvPy) ? venvPy : py;
const pip = (args) => { console.log('> pip', args.join(' ')); execFileSync(python, ['-m', 'pip', ...args], { cwd: engineDir, stdio: 'inherit' }); };
// PyInstaller is held to 6.x, so a new major version can't change a release build without anyone choosing it.
pip(['install', '-q', '-r', 'requirements.txt', 'pyinstaller>=6.22,<7']);

// The graph helper first: if there is no compiler, better to hear it now than after PyInstaller. It goes to
// engine/native/build; a later run compiles only what changed.
const helper = win ? 'periscope-graph.exe' : 'periscope-graph';
const helperDir = path.join(engineDir, 'native', 'build');
if (spawnSync('cmake', ['--version']).status !== 0) pip(['install', '-q', 'cmake>=3.18']);
console.log('> python native/build.py');
execFileSync(python, [path.join('native', 'build.py')], { cwd: engineDir, stdio: 'inherit' });

// Python's build-config module (_sysconfigdata_*) records where Python was installed, which is usually under the
// builder's home folder (e.g. /Users/<name>/...). Bundle a copy with that prefix replaced so release builds don't
// carry the builder's username. Nothing in the engine reads these values at runtime.
const sanitized = path.join('build', 'sanitized');
fs.rmSync(path.join(engineDir, sanitized), { recursive: true, force: true });
fs.mkdirSync(path.join(engineDir, sanitized), { recursive: true });
execFileSync(python, ['-c', `
import os, sys, sysconfig, importlib
name = getattr(sysconfig, '_get_sysconfigdata_name', lambda: None)()
if name:
    try: mod = importlib.import_module(name)
    except ImportError: mod = None
    if mod and getattr(mod, '__file__', None):
        src = open(mod.__file__, encoding='utf-8').read()
        home = os.path.expanduser('~')
        out = src.replace(sys.base_prefix, '/opt/python').replace(home, '/home/builder')
        open(os.path.join(sys.argv[1], name + '.py'), 'w', encoding='utf-8').write(out)
        print('sanitized', name, '(' + str(src.count(home)) + ' home-folder paths replaced)')
`, sanitized], { cwd: engineDir, stdio: 'inherit' });

// engine/periscope-engine.spec carries the sanitized --paths, the collected packages (periscope, uvicorn, gguf,
// tokenizers, pypdfium2), the data folders a plain command line leaves out (the Godot task suite, the LoRA recipe
// templates and the Hugging Face job script: without them a packaged engine has no Godot tasks), and what llama.cpp's
// converter imports, without the parts of transformers it has no use for.
execFileSync(python, [
  '-m', 'PyInstaller', 'periscope-engine.spec', '--noconfirm', '--clean',
  '--distpath', 'dist', '--workpath', path.join('build', 'pyinstaller'),
], { cwd: engineDir, stdio: 'inherit' });

const out = path.join(engineDir, 'dist', 'periscope-engine', win ? 'periscope-engine.exe' : 'periscope-engine');
if (!fs.existsSync(out)) { console.error('Build failed: ' + out + ' not found'); process.exit(1); }

// The engine looks for the helper and the converter next to its own program (periscope/graph/llama.py, periscope/convert.py).
// Not through the .spec: PyInstaller would put them in _internal, and they need nothing from there. The licence is llama.cpp's.
for (const f of [helper, 'LICENSE-llama.cpp.txt', 'llama-convert']) {
  fs.cpSync(path.join(helperDir, f), path.join(path.dirname(out), f), { recursive: true, filter: (p) => !p.includes('__pycache__') });
}
execFileSync(path.join(path.dirname(out), helper), { stdio: ['ignore', 'inherit', 'inherit'], timeout: 60000 });   // it starts, and ends when nobody asks anything
console.log('\nEngine built: ' + out);

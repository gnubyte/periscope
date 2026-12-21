// Packages the Python engine into a self-contained folder with PyInstaller:
//   engine/dist/periscope-engine/periscope-engine(.exe)
// electron-builder then copies that folder into the app's resources/engine.
// Run on each target OS (PyInstaller does not cross-compile): npm run build:engine
const { execFileSync } = require('child_process');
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
// tokenizers, pypdfium2) and the data folders a plain command line leaves out: the Godot task suite, the LoRA
// recipe templates and the Hugging Face job script. Without them a packaged engine has no Godot tasks.
execFileSync(python, [
  '-m', 'PyInstaller', 'periscope-engine.spec', '--noconfirm', '--clean',
  '--distpath', 'dist', '--workpath', path.join('build', 'pyinstaller'),
], { cwd: engineDir, stdio: 'inherit' });

const out = path.join(engineDir, 'dist', 'periscope-engine', win ? 'periscope-engine.exe' : 'periscope-engine');
if (!fs.existsSync(out)) { console.error('Build failed: ' + out + ' not found'); process.exit(1); }
console.log('\nEngine built: ' + out);

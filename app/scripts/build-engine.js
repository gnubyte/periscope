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
pip(['install', '-q', '-r', 'requirements.txt', 'pyinstaller>=6']);

execFileSync(python, [
  '-m', 'PyInstaller', 'run_engine.py',
  '--name', 'periscope-engine',
  '--onedir', '--noconfirm', '--clean',
  '--paths', '.',
  '--collect-submodules', 'periscope',
  '--collect-submodules', 'uvicorn',
  '--collect-all', 'gguf',
  '--collect-all', 'tokenizers',
  '--distpath', 'dist', '--workpath', path.join('build', 'pyinstaller'),
], { cwd: engineDir, stdio: 'inherit' });

const out = path.join(engineDir, 'dist', 'periscope-engine', win ? 'periscope-engine.exe' : 'periscope-engine');
if (!fs.existsSync(out)) { console.error('Build failed: ' + out + ' not found'); process.exit(1); }
console.log('\nEngine built: ' + out);

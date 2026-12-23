// Periscope desktop shell: starts the Python engine, then opens the UI pointed at it.
//
// The engine is found in this order:
//   1. Packaged app with a frozen engine (PyInstaller, built per OS): resources/engine/periscope-engine[.exe]
//   2. Packaged app with engine source (the cross-built Windows installer): resources/engine-src.
//      On first run it creates a Python venv in the user data folder and installs the requirements.
//   3. Development: ../engine/.venv (or PERISCOPE_PYTHON).
// PERISCOPE_ENGINE_MODE=source forces (2), which is how the first-run setup is tested on macOS.
// The engine finds its graph helper (periscope-graph, engine/native) by itself: next to the frozen engine, or in
// native/build of the engine's source. The downloads contain it; a source checkout has to build it once.
const { app, BrowserWindow, dialog, shell, ipcMain, powerSaveBlocker } = require('electron');
const { spawn, execFileSync } = require('child_process');
const path = require('path');
const fs = require('fs');
const net = require('net');
const os = require('os');

const WIN = process.platform === 'win32';
let engine = null;
let win = null;
let enginePort = null;
let engineUp = false;
const engineLog = [];

function freePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.listen(0, '127.0.0.1', () => { const p = srv.address().port; srv.close(() => resolve(p)); });
    srv.on('error', reject);
  });
}

const setup = (msg) => { if (win && !win.isDestroyed()) win.webContents.send('setup', msg); };

/* ---------------------------------------------------------------- source mode (first-run venv) */
function pythonCandidates() {
  const c = [];
  if (process.env.PERISCOPE_PYTHON) c.push([process.env.PERISCOPE_PYTHON, []]);
  if (WIN) {
    for (const v of ['-3.12', '-3.13', '-3.11', '-3.10', '-3']) c.push(['py', [v]]);
    c.push(['python', []], ['python3', []]);
    const la = process.env.LOCALAPPDATA;
    if (la) for (const v of ['312', '313', '311', '310']) c.push([path.join(la, 'Programs', 'Python', `Python${v}`, 'python.exe'), []]);
  } else {
    for (const v of ['3.12', '3.13', '3.11', '3.10']) c.push([`python${v}`, []], [`/opt/homebrew/bin/python${v}`, []], [`/usr/local/bin/python${v}`, []], [path.join(os.homedir(), '.local', 'bin', `python${v}`), []]);
    c.push(['python3', []]);
  }
  return c;
}
function findPython() {
  for (const [cmd, args] of pythonCandidates()) {
    try {
      const out = execFileSync(cmd, [...args, '-c', 'import sys; print(sys.version_info >= (3, 10))'], { encoding: 'utf8', timeout: 15000, windowsHide: true }).trim();
      if (out === 'True') return { cmd, args };
    } catch (_) { /* try the next one */ }
  }
  return null;
}
function hasNvidia() {
  try { execFileSync('nvidia-smi', ['-L'], { timeout: 10000, windowsHide: true }); return true; } catch (_) { return false; }
}
function runStreaming(cmd, args, opts = {}) {
  return new Promise((resolve, reject) => {
    const p = spawn(cmd, args, { windowsHide: true, ...opts });
    const on = (b) => { const s = b.toString(); process.stdout.write('[setup] ' + s); setup({ log: s }); };
    p.stdout.on('data', on); p.stderr.on('data', on);
    p.on('error', reject);
    p.on('exit', (code) => (code === 0 ? resolve() : reject(new Error(`${path.basename(cmd)} ${args.slice(0, 3).join(' ')} failed (exit code ${code}). See the log above.`))));
  });
}
async function ensureSourceEngine() {
  const src = app.isPackaged ? path.join(process.resourcesPath, 'engine-src') : path.resolve(__dirname, '..', 'engine');
  const reqFile = path.join(src, 'requirements.txt');
  const venv = path.join(app.getPath('userData'), 'engine-venv');
  const vpy = WIN ? path.join(venv, 'Scripts', 'python.exe') : path.join(venv, 'bin', 'python');
  const stamp = path.join(venv, '.periscope-requirements');
  const reqs = fs.readFileSync(reqFile, 'utf8');
  if (fs.existsSync(vpy) && fs.existsSync(stamp) && fs.readFileSync(stamp, 'utf8') === reqs) return { py: vpy, cwd: src };

  setup({ title: 'Setting up Periscope (one time)', detail: 'Looking for Python 3.10 or newer…', progress: 0.05 });
  const py = findPython();
  if (!py) throw new Error('Periscope needs Python 3.10 or newer to run its analysis engine. Install it from python.org (on Windows, tick "Add python.exe to PATH"), then open Periscope again.');
  setup({ detail: `Creating a private Python environment (${[py.cmd, ...py.args].join(' ')})…`, progress: 0.1 });
  if (!fs.existsSync(vpy)) await runStreaming(py.cmd, [...py.args, '-m', 'venv', venv]);
  await runStreaming(vpy, ['-m', 'pip', 'install', '--upgrade', 'pip']);
  if (WIN && hasNvidia()) {
    setup({ detail: 'NVIDIA GPU found: installing PyTorch with CUDA (about 2.5 GB, one time)…', progress: 0.2 });
    await runStreaming(vpy, ['-m', 'pip', 'install', 'torch', '--index-url', 'https://download.pytorch.org/whl/cu126']);
  }
  setup({ detail: 'Installing PyTorch and the engine libraries. The first time this can take several minutes.', progress: 0.35 });
  await runStreaming(vpy, ['-m', 'pip', 'install', '-r', reqFile]);
  fs.writeFileSync(stamp, reqs);
  setup({ detail: 'Setup complete.', progress: 0.9 });
  return { py: vpy, cwd: src };
}

/* ---------------------------------------------------------------- engine */
async function engineCommand(port, dataDir) {
  const args = ['--port', String(port), '--data', dataDir];
  const forceSource = process.env.PERISCOPE_ENGINE_MODE === 'source';
  const frozen = path.join(process.resourcesPath || '', 'engine', WIN ? 'periscope-engine.exe' : 'periscope-engine');
  if (app.isPackaged && !forceSource && fs.existsSync(frozen)) return { cmd: frozen, args, cwd: path.dirname(frozen) };
  if (forceSource || (app.isPackaged && fs.existsSync(path.join(process.resourcesPath, 'engine-src')))) {
    const { py, cwd } = await ensureSourceEngine();
    return { cmd: py, args: ['-m', 'periscope', ...args], cwd };
  }
  const engineDir = path.resolve(__dirname, '..', 'engine');
  const py = WIN ? path.join(engineDir, '.venv', 'Scripts', 'python.exe') : path.join(engineDir, '.venv', 'bin', 'python');
  const cmd = process.env.PERISCOPE_PYTHON || (fs.existsSync(py) ? py : (WIN ? 'python' : 'python3'));
  const helper = path.join(engineDir, 'native', 'build', WIN ? 'periscope-graph.exe' : 'periscope-graph');
  if (!process.env.PERISCOPE_GRAPH && !fs.existsSync(helper)) {
    const q = (s) => (/\s/.test(s) ? `"${s}"` : s);
    process.stdout.write('[periscope] The graph helper isn\'t built yet, and most kinds of model need it. Build it once (it takes a few minutes, '
      + `git, CMake and a C++ compiler):\n[periscope]   ${q(cmd)} ${q(path.join(engineDir, 'native', 'build.py'))}\n`);
  }
  return { cmd, args: ['-m', 'periscope', ...args], cwd: engineDir };
}

async function startEngine() {
  enginePort = Number(process.env.PERISCOPE_PORT) || await freePort();
  const dataDir = path.join(app.getPath('userData'), 'data');
  fs.mkdirSync(dataDir, { recursive: true });
  const { cmd, args, cwd } = await engineCommand(enginePort, dataDir);
  setup({ title: 'Starting the analysis engine…', detail: 'Loading PyTorch. This takes a few seconds.', progress: 0.95 });
  return new Promise((resolve, reject) => {
    // PYTHONUTF8: on Windows Python otherwise writes in the system's old alphabet, and a folder name with other letters in
    // it stops the engine the moment it is printed. (A frozen engine always writes UTF-8.)
    engine = spawn(cmd, args, { cwd, windowsHide: true, env: { ...process.env, PYTHONUNBUFFERED: '1', PYTHONUTF8: '1' } });
    const timer = setTimeout(() => reject(new Error('The engine did not start within 180 s.')), 180000);
    const onData = (buf) => {
      const s = buf.toString();
      engineLog.push(s); if (engineLog.length > 400) engineLog.shift();
      process.stdout.write('[engine] ' + s);
      if (s.includes('PERISCOPE_ENGINE_READY')) { clearTimeout(timer); resolve(); }
    };
    engine.stdout.on('data', onData);
    engine.stderr.on('data', onData);
    engine.on('error', (e) => { clearTimeout(timer); reject(e); });
    engine.on('exit', (code) => {
      clearTimeout(timer);
      if (!engineUp) { reject(new Error(`The engine exited during startup (code ${code}).`)); return; }
      if (win && !app.isQuitting) dialog.showErrorBox('Periscope engine stopped', `The analysis engine exited (code ${code}).\n\n${engineLog.slice(-15).join('')}`);
    });
  });
}

/* ---------------------------------------------------------------- native pickers for model files and folders */
ipcMain.handle('pick-model-file', async () => {
  const r = await dialog.showOpenDialog(win, {
    title: 'Open a model file', buttonLabel: 'Open model', properties: ['openFile'],
    filters: [{ name: 'GGUF model', extensions: ['gguf'] }, { name: 'All files', extensions: ['*'] }],
  });
  return r.canceled ? null : r.filePaths[0];
});
ipcMain.handle('pick-model-folder', async () => {
  const r = await dialog.showOpenDialog(win, { title: 'Add a folder of models', buttonLabel: 'Add folder', properties: ['openDirectory'] });
  return r.canceled ? null : r.filePaths[0];
});
ipcMain.handle('reveal-path', (_e, p) => { if (typeof p === 'string' && fs.existsSync(p)) shell.showItemInFolder(p); });
ipcMain.handle('pick-pdfs', async () => {
  const r = await dialog.showOpenDialog(win, {
    title: 'PDFs to learn from', buttonLabel: 'Read these', properties: ['openFile', 'multiSelections'],
    filters: [{ name: 'PDF', extensions: ['pdf'] }],
  });
  return r.canceled ? null : r.filePaths;
});
ipcMain.handle('pick-books', async () => {
  const r = await dialog.showOpenDialog(win, {
    title: 'Books you own to read into a pack', buttonLabel: 'Read these', properties: ['openFile', 'multiSelections'],
    filters: [{ name: 'Books and page photos', extensions: ['epub', 'pdf', 'jpg', 'jpeg', 'png'] }, { name: 'EPUB', extensions: ['epub'] },
      { name: 'PDF', extensions: ['pdf'] }, { name: 'Page photos or scans', extensions: ['jpg', 'jpeg', 'png'] }],
  });
  return r.canceled ? null : r.filePaths;
});
ipcMain.handle('pick-data-files', async () => {
  const r = await dialog.showOpenDialog(win, {
    title: 'Data to teach the model with', buttonLabel: 'Read these', properties: ['openFile', 'multiSelections'],
    filters: [{ name: 'Tables, chats and documents', extensions: ['jsonl', 'json', 'csv', 'tsv', 'xlsx', 'txt', 'md', 'docx', 'pdf', 'parquet', 'zip'] }, { name: 'All files', extensions: ['*'] }],
  });
  return r.canceled ? null : r.filePaths;
});
ipcMain.handle('pick-data-folder', async () => {
  const r = await dialog.showOpenDialog(win, { title: 'A folder with your data', buttonLabel: 'Read this folder', properties: ['openDirectory'] });
  return r.canceled ? null : r.filePaths[0];
});
ipcMain.handle('pick-strand-file', async () => {
  const r = await dialog.showOpenDialog(win, { title: 'Open a strand', buttonLabel: 'Open', properties: ['openFile'],
    filters: [{ name: 'Periscope strand', extensions: ['strand'] }] });
  return r.canceled ? null : r.filePaths[0];
});

// The app's icon. A packaged Mac app takes its Dock icon from build/icon.icns and a Windows build its taskbar icon
// from build/icon.ico; these PNGs cover the window icon on Windows and Linux, and the Dock icon under `npm start`.
const ICON_MARK = path.join(__dirname, 'renderer', 'assets', 'periscope-mark.png');   // the tile, no margin
const ICON_DOCK = path.join(__dirname, 'renderer', 'assets', 'periscope-icon.png');   // on Apple's icon grid

function createWindow() {
  win = new BrowserWindow({
    width: 1500, height: 940, minWidth: 1100, minHeight: 700,
    backgroundColor: '#0b0e14', title: 'Periscope',
    ...(process.platform === 'darwin' ? {} : { icon: ICON_MARK }),
    titleBarStyle: process.platform === 'darwin' ? 'hiddenInset' : 'default',
    webPreferences: { preload: path.join(__dirname, 'preload.js'), contextIsolation: true, nodeIntegration: false, backgroundThrottling: false },
  });
  win.webContents.on('console-message', (e) => {
    const lvl = e.level ?? e.params?.level;
    if (lvl === 'error' || lvl === 'warning' || lvl === 3 || lvl === 2) process.stdout.write(`[renderer] ${e.message ?? e.params?.message}\n`);
  });
  win.webContents.on('render-process-gone', (_e, d) => process.stdout.write(`[renderer] gone: ${d.reason}\n`));
  // Links (a cloud provider's docs, say) open in the browser: web pages only, never a file or another scheme.
  win.webContents.setWindowOpenHandler(({ url }) => { if (/^https?:\/\//i.test(url)) shell.openExternal(url); return { action: 'deny' }; });
  return win.loadFile(path.join(__dirname, 'renderer', 'setup.html'), { query: { platform: process.platform } });
}

app.whenReady().then(async () => {
  // In development the Dock would show Electron's own icon.
  if (process.platform === 'darwin' && !app.isPackaged && app.dock) app.dock.setIcon(ICON_DOCK);
  await createWindow();
  try {
    await startEngine();
    engineUp = true;
  } catch (e) {
    setup({ error: e.message, log: engineLog.slice(-15).join('') });
    dialog.showErrorBox('Could not start the Periscope engine', `${e.message}\n\n${engineLog.slice(-15).join('')}`);
    app.quit();
    return;
  }
  win.loadFile(path.join(__dirname, 'renderer', 'index.html'), { query: { port: String(enginePort), platform: process.platform } });
  setInterval(stayAwake, 15000);
});

// A computer that goes to sleep breaks off a download and stops a training for the night, so it is kept awake while the engine
// is at work (the screen may turn off).
let awake = null;
async function stayAwake() {
  let busy = false;
  try { busy = !!(await (await fetch(`http://127.0.0.1:${enginePort}/busy`, { signal: AbortSignal.timeout(5000) })).json()).busy; } catch (e) { busy = e.name === 'TimeoutError'; }   // (no answer at all: it is computing)
  if (busy && awake == null) awake = powerSaveBlocker.start('prevent-app-suspension');
  else if (!busy && awake != null) { powerSaveBlocker.stop(awake); awake = null; }
}

function stopEngine() { if (engine && !engine.killed) { try { engine.kill(); } catch (_) {} } }
app.on('before-quit', () => { app.isQuitting = true; stopEngine(); });
app.on('window-all-closed', () => { app.quit(); });
process.on('exit', stopEngine);

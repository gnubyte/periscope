// electron-builder runs this when an app's folder is complete, before it is signed and packed (build.afterPack in
// package.json). It stops the build when the graph helper is missing or is another system's, or llama.cpp's converter is missing
// or of another version: electron-builder itself only skips a file that isn't there, and the download would then open none of
// the models that need it.
const fs = require('fs');
const path = require('path');

const LICENCE = 'LICENSE-llama.cpp.txt';
const CONVERTER = 'llama-convert';
const BUILD_PY = path.join(__dirname, '..', '..', 'engine', 'native', 'build.py');

// What a program was built for: "darwin arm64", "win32 x64"..., or what else the file is.
function builtFor(file) {
  const b = Buffer.alloc(4096);
  const fd = fs.openSync(file, 'r');
  try { fs.readSync(fd, b, 0, b.length, 0); } finally { fs.closeSync(fd); }
  if (b.readUInt32LE(0) === 0xfeedfacf) return 'darwin ' + ({ 0x0100000c: 'arm64', 0x01000007: 'x64' }[b.readUInt32LE(4)] || 'other');
  if (b.toString('latin1', 0, 2) === 'MZ') {
    const pe = b.readUInt32LE(0x3c);
    if (pe + 6 <= b.length && b.toString('latin1', pe, pe + 4) === 'PE\0\0') return 'win32 ' + ({ 0x8664: 'x64', 0xaa64: 'arm64' }[b.readUInt16LE(pe + 4)] || 'other');
  }
  return b.toString('latin1', 1, 4) === 'ELF' ? 'linux' : 'nothing known';
}

// What is wrong with a packed app's helper, or null.
function helperProblem(appOutDir, platform, arch, product) {
  const win = platform === 'win32';
  const folder = win ? path.join(appOutDir, 'resources', 'engine-src', 'native', 'build')
    : path.join(appOutDir, `${product}.app`, 'Contents', 'Resources', 'engine');
  const file = path.join(folder, win ? 'periscope-graph.exe' : 'periscope-graph');
  if (!fs.existsSync(file)) {
    return `${file} is missing. ` + (!win ? 'Run `npm run build:engine` first: it builds the engine with the helper in it.'
      : process.platform === 'win32' ? 'Run `python ../engine/native/build.py` first.'
        : 'It can only be built on Windows. Get one, put it in engine/native/build and build again: RELEASING.md says how ("Build the Windows zip").');
  }
  const is = builtFor(file);
  if (is !== `${platform} ${arch}`) return `${file} is a program for ${is}, and this app is for ${platform} ${arch}.`;
  // The llama.cpp it was built from, where it says so (periscope-graph --version): one left over from another version would
  // answer the engine in ways it doesn't expect.
  const has = /llama\.cpp (b\d+) ([0-9a-f]{40})/.exec(fs.readFileSync(file, 'latin1'));
  const wants = /^COMMIT = "([0-9a-f]{40})"/m.exec(fs.readFileSync(BUILD_PY, 'utf8'));
  if (has && wants && has[2] !== wants[1]) return `${file} was built from another llama.cpp (${has[1]}) than engine/native/build.py names. Build it again.`;
  if (!win && !(fs.statSync(file).mode & 0o111)) return `${file} isn't marked as a program (chmod +x).`;
  if (!fs.existsSync(path.join(folder, LICENCE))) return `${path.join(folder, LICENCE)} is missing. llama.cpp's licence has to come with the helper.`;
  const said = path.join(folder, CONVERTER, 'VERSION');
  if (!fs.existsSync(said) || !fs.existsSync(path.join(folder, CONVERTER, 'convert_hf_to_gguf.py'))) {
    return `${path.join(folder, CONVERTER)} is missing or incomplete: what makes GGUF files of other models. engine/native/build.py puts it beside the helper.`;
  }
  const of = /llama\.cpp (b\d+) ([0-9a-f]{40})/.exec(fs.readFileSync(said, 'utf8'));
  if (!of || !wants || of[2] !== wants[1]) return `${path.join(folder, CONVERTER)} is from another llama.cpp (${of ? of[1] : 'it does not say which'}) than engine/native/build.py names. Build it again.`;
  return null;
}

exports.helperProblem = helperProblem;
exports.default = async ({ appOutDir, electronPlatformName, arch, packager }) => {
  const problem = helperProblem(appOutDir, electronPlatformName, { 1: 'x64', 3: 'arm64' }[arch] || String(arch), packager.appInfo.productFilename);
  if (problem) throw new Error(`What comes from llama.cpp isn't right in the app. ${problem}`);
};

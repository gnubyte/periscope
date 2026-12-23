const { contextBridge, ipcRenderer, webUtils } = require('electron');

const q = new URLSearchParams(location.search);
contextBridge.exposeInMainWorld('periscope', {
  port: Number(q.get('port')) || 8977,
  platform: q.get('platform') || process.platform,
  // First-run / startup progress from the main process (setup.html).
  onSetup: (cb) => ipcRenderer.on('setup', (_e, msg) => cb(msg)),
  // Native dialogs: resolve to an absolute path, or null if cancelled.
  pickModelFile: () => ipcRenderer.invoke('pick-model-file'),
  pickModelFolder: () => ipcRenderer.invoke('pick-model-folder'),
  revealPath: (p) => ipcRenderer.invoke('reveal-path', p),
  // Strands: PDFs to learn from, and .strand files to open.
  pickPdfs: () => ipcRenderer.invoke('pick-pdfs'),
  pickStrandFile: () => ipcRenderer.invoke('pick-strand-file'),
  // Workshop: books you own (EPUB, PDF, photos/scans of pages) to read into a knowledge pack; resolves to a list of paths.
  pickBooks: () => ipcRenderer.invoke('pick-books'),
  // Fine-tune: files with examples or documents, or a folder of them; and where a file dropped on the window is.
  pickDataFiles: () => ipcRenderer.invoke('pick-data-files'),
  pickDataFolder: () => ipcRenderer.invoke('pick-data-folder'),
  pathForFile: (f) => { try { return webUtils ? webUtils.getPathForFile(f) : ''; } catch (_) { return ''; } },
});

<!-- title: Periscope 0.2.0: teach your own models -->
## Download

| File | For | Notes |
|---|---|---|
| `Periscope-0.2.0-arm64.dmg` | macOS on Apple Silicon (M1 and later) | Analysis engine included. |
| `Periscope-0.2.0-win.zip` | Windows x64 | **Untested on Windows.** Needs Python 3.10+ on PATH: on first launch it creates a virtualenv and installs PyTorch (a few minutes). |
| `Periscope-0.2.0-win-setup.exe` | Windows x64 | The same as the zip, as an installer. **Untested on Windows.** |

**Opening it on a Mac the first time.** Open the DMG and drag **Periscope** into **Applications**. The app isn't notarized by Apple, so the first time you open it, macOS says it can't check Periscope for malware and doesn't open it. To open it anyway:

1. Click **Done** in that message.
2. Open **System Settings** > **Privacy & Security**.
3. Scroll down to the line about Periscope and click **Open Anyway**. Confirm with your password or Touch ID, and click **Open Anyway** once more if macOS asks again.

From then on it opens normally. Instead of steps 1 to 3 you can run this once in Terminal:

```bash
xattr -dr com.apple.quarantine /Applications/Periscope.app
```

On macOS 14 or earlier, right-clicking the app, choosing **Open** and confirming also works.

If Periscope opens but says its engine didn't start, run the Terminal command above and open it again.

## What's new in 0.2.0

**Teach your own models.** Periscope can now change a model with what you choose to teach it, test whether that worked, and keep the change only if it did.

- **Strands: weights from answers you accepted and from PDFs.** Pick chats that [Vision](https://github.com/gnubyte/vision) recorded and PDFs you want the model to learn from. Periscope finds the parts of the model the accepted answers rely on and trains a small change (a LoRA) on just those. Run it live at a strength you choose, merge it into the weights and export a new GGUF, or re-fit it onto another model from the same evidence. Strands save and open as `.strand` files.
- **Knowledge packs: teach, test, compile, promote.** A pack holds facts and the way you want answers written, as plain files in `~/KnowledgePacks` (Vision writes to the same folder).
  - **Teach:** a teacher model proposes facts from your Vision chats, PDFs or notes, each tied to a quote, and you confirm them.
  - **Test:** held-out questions score any model closed-book and with the pack's facts in front of it.
  - **Compile and promote:** on a model Periscope can open, the pack becomes a strand and is scored again. It goes into a new GGUF for Ollama only if it helped without breaking what must not change.
- **Godot as judge.** A real Godot 4.8 runs headless and checks code:
  - strict typed checks, and a lint for what Godot accepts but games get wrong (frame-rate-dependent lerp, 2D up as +Y, Godot 3 habits);
  - 21 behaviour tests that run a script in a scene and measure what it does: camera-relative WASD, coyote time, jump buffering, slopes, collision layers, camera follow and shake, saves that keep their types, and more.

  A screen refuses code that runs at load time and, for the save tasks, file paths outside the throwaway project. It is a pattern screen, not a sandbox. **Install Godot 4.8** in the Workshop downloads the official build.
- **Godot knowledge packs and the benchmark.** Ready-made packs that need no model: the Godot 4.8 class reference and every Godot 3 to 4 rename, the manual's best practices, the code of Godot's official demo projects, and game-feel notes such as coyote time and camera smoothing. The demo projects need Godot installed, because Godot checks every script in them. The other packs work without it. With Godot installed, it also checks the code samples in the best practices and game-feel notes. The **Godot benchmark** has any model on an OpenAI-style server write a script for every task, closed-book, with the rules, with your packs and with both, and Godot judges each answer. If the rules and your packs close the gap, you need no new weights.
- **Books you own.** DRM-free EPUBs, PDFs and photos of print pages become packs marked `personal-copy`. DRM-protected books are refused: Periscope never removes DRM. Pages are read by a model on your own machine unless you choose a hosted one, and these packs don't export unless you force it.
- **A private LoRA path for Qwen4 and GLM-5.3-Flash.** For the models Periscope can't open, it writes a recipe folder: the training data, a training script, convert-and-serve commands and plain steps.
  - **Qwen4 35B-A3B** trains on your DGX Spark with Unsloth, on the GGUF you serve. A 16-bit LoRA of it needs about 130 GB, so that one goes to a rented H200.
  - **GLM-5.3-Flash** trains on rented GPUs. It is then merged (the tensors the adapter doesn't touch stay FP8) and turned into EXL3 to serve on one Spark.
  - **The verdict:** `lora eval` scores the model with and without the adapter on the packs' held-out tests and the Godot tasks, and says **KEEP** or **DON'T KEEP**.
- **Cloud training.** Rent GPUs on Hugging Face Jobs, Together AI, Fireworks AI or any machine over SSH.
  - Nothing uploads until you agree to a plan that names the provider and lists every file. Text from your books needs a second yes.
  - Only the files the plan lists are sent. The held-out tests, the export's manifest (pack names and book titles) and `recipe.json` (your settings and folder names) never leave your machine.
  - Keys go to the provider only. They never appear in plans, logs or job records.
- **The Workshop screen.** One place for all of this: pick a model file, tick the packs it should know, read the plan with every command, build your variant, and rebuild it later on a newer model file. The consent text is in front of you before anything uploads.
- **Pick your helper and your reader.** The Workshop's Helpers panel shows which model helps (proposes facts, writes test questions, explains plans) and which reads book pages, and where each runs: this computer, your network, a Vision route or a hosted service. Pick any route you set up in Vision, cloud ones included, or another server, for all of Periscope or for one pack. Keys are only shown masked and only sent to the server they were saved for.
- **A new icon:** the magnifying glass on a white tile, in the Dock, the window and the title bar.

**Checked only on small stand-ins so far.** Nothing has run on Qwen4, GLM-5.3-Flash, a DGX Spark or a real cloud service yet. Those steps were checked on tiny stand-in models and on local stand-ins of each service. The guides mark where each step was checked: [teach your models](https://github.com/gnubyte/periscope/blob/main/docs/teach-your-models.md), [private LoRA](https://github.com/gnubyte/periscope/blob/main/docs/private-lora.md), [cloud training](https://github.com/gnubyte/periscope/blob/main/docs/cloud-training.md) and [knowledge packs](https://github.com/gnubyte/periscope/blob/main/docs/knowledge-packs.md).

## You need

- A model to open in Periscope, in a supported family (Qwen 3.5, Gemma 3 or Granite MoE), from Ollama or as any `.gguf` file. Periscope needs about 1 GB of memory per billion parameters, so 1–4B models suit a 16 GB machine.
- For the Godot judge and benchmark: Godot 4.3 or later. The Workshop's **Install Godot 4.8** button gets the official build.
- For teaching and the benchmark: any OpenAI-compatible server (Vision's local API, llama.cpp, Ollama or a hosted API) for the teacher and the models you test.

Released into the public domain under the Unlicense.

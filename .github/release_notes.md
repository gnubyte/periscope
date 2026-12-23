<!-- title: Periscope 0.3.0: opens any model llama.cpp opens -->
## Download

| File | For | Notes |
|---|---|---|
| `Periscope-0.3.0-arm64.dmg` | macOS 14 or later on Apple Silicon (M1 and later) | Analysis engine included. |
| `Periscope-0.3.0-win.zip` | Windows x64 | **Untested on Windows.** Needs Python 3.10+ on PATH: on first launch it creates a virtualenv and installs PyTorch (a few minutes). |
| `Periscope-0.3.0-win-setup.exe` | Windows x64 | The same as the zip, as an installer. **Untested on Windows.** |

**Opening it on a Mac the first time.** Open the DMG and drag **Periscope** into **Applications**. The app isn't notarized by Apple, so the first time you open it, macOS says it can't check Periscope for malware and doesn't open it. To open it anyway:

1. Click **Done** in that message.
2. Open **System Settings** > **Privacy & Security**.
3. Scroll down to the line about Periscope and click **Open Anyway**. Confirm with your password or Touch ID, and click **Open Anyway** once more if macOS asks again.

From then on it opens normally. Instead of steps 1 to 3 you can run this once in Terminal:

```bash
xattr -dr com.apple.quarantine /Applications/Periscope.app
```

On macOS 14, right-clicking the app, choosing **Open** and confirming also works.

If Periscope opens but says its engine didn't start, run the Terminal command above and open it again.

## What's new since 0.2.0

**Periscope opens any text model that llama.cpp opens.** Until now it knew three small families. Now it asks llama.cpp itself what a model computes, and then runs those steps with a window into every part. So the `.gguf` files you already have open: Llama, Mistral, Gemma, Qwen, Phi, DeepSeek, gpt-oss, GLM, MiniMax, Mamba, Jamba, Nemotron-H, LFM2, Kimi and about 140 kinds more.

- **It doesn't have to fit in memory.** What doesn't fit is read from the drive while the model runs. About 36 GB of weights fit on a 48 GB MacBook Pro and about 100 GB on a 128 GB one.
  - **It fits** (at 4 bits, a dense model of up to 60 billion weights on 48 GB, or 160 billion on 128 GB): nothing is read again after the first words.
  - **A bigger mixture of experts** stays usable, at one token every few seconds or better, because each word needs only a few of the experts.
  - **A bigger dense model** reads everything that didn't fit for every word. That is seconds to minutes a word: enough to look at how it answers, not to chat.

  The list of models says how each one will run on your computer before you open it. These speeds are estimates until the model is open and measured.
- **Every screen works on all of them:** follow an answer word by word, see what each part does, switch parts off, measure skills, edit weights, train, export. The screens draw a model from what it really contains, from one layer to over a hundred and from one head to about a thousand experts. When a model or a layer lacks something, such as heads in Mamba, a sentence says so.
- **Your own version of any of them.** The Workshop trains your knowledge packs into every model it opens, on your computer, tests the result and keeps it only if it helped. Small Qwen 3.5, Gemma 3 and Granite MoE models become a new model file; all others get an adapter, a small file that llama.cpp loads next to the model you have.
- **Qwen4 35B-A3B and GLM-5.3-Flash run and train on a MacBook Pro.** In 0.2.0 Periscope could only write a recipe for training them on another computer. Now both open from the GGUF you download and train in place. The recipes for a DGX Spark and rented GPUs are still there for when your Mac is needed meanwhile.
- **Long jobs say how long first.** Anything that takes more than about 20 seconds shows an estimate before it starts and the time left while it runs, and can be stopped. A training run that was stopped goes on where it was.
- **When a file can't open, the reason is in plain words:** a part of the download is missing, the model doesn't write text (embedding, reranking and speech models), or it is newer than the llama.cpp inside Periscope.

**What has been checked.** Periscope gives llama.cpp's own numbers on tiny test models of 150 kinds, on a processor and on the GPU of a small Mac. **What hasn't:** apart from small Qwen 3.5, Gemma 3 and Granite MoE models, we haven't run a real download, large or small; nor a MacBook Pro with a big model, nor Windows. So every speed above is an estimate, and how much training helps a real model is unknown. If a model's first answer looks wrong here and right in llama.cpp, please [open an issue](https://github.com/gnubyte/periscope/issues).

Looking inside a model is slower than chatting with it in llama.cpp or Ollama, and looking at a long text takes much memory: keep the texts you examine to a few hundred words.

The guides: [which models, how big, and how fast](https://github.com/gnubyte/periscope/blob/main/README.md#which-models-how-big-and-how-fast), [teach your models](https://github.com/gnubyte/periscope/blob/main/docs/teach-your-models.md), [private LoRA](https://github.com/gnubyte/periscope/blob/main/docs/private-lora.md), [cloud training](https://github.com/gnubyte/periscope/blob/main/docs/cloud-training.md) and [knowledge packs](https://github.com/gnubyte/periscope/blob/main/docs/knowledge-packs.md).

## You need

- A text model as a `.gguf` file, from Ollama or anywhere else. 16 GB of memory is enough for nearly all of them; more memory makes big ones faster. The file should be on the computer's own drive.
- For the Godot judge and benchmark: Godot 4.3 or later. The Workshop's **Install Godot 4.8** button gets the official build.
- For teaching and the benchmark: any OpenAI-compatible server (Vision's local API, llama.cpp, Ollama or a hosted API) for the teacher and the models you test.

Released into the public domain under the Unlicense.

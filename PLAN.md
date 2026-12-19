# Periscope: LLM inspector (plan for after GUI approval)

Mockup: `mockup/index.html`. Six screens: Atlas, Trace, Debug, Skills, Transplant, Weights.
Architecture numbers and tensor names/shapes in the mockup are real (read from the local
`qwen3.5:4b` GGUF via `ollama show --verbose`). Activations, labels and scores are simulated.

## First target model
`qwen3.5:4b` (already pulled in Ollama): 4.7B, 32 blocks, hybrid Gated DeltaNet (linear attention)
with full attention every 4th layer, SwiGLU FFN 9,216, d_model 2,560, vocab 248,320, tied embeddings.
Dense, so it has no experts. MoE routing (DeepSeek, GLM, Qwen3.5-35B-A3B) comes in a later phase.

## Key constraint
Ollama runs models but does not expose internal activations. The plan:
- **Weights** (browse, edit, export): read the GGUF straight from Ollama's blob store with the `gguf` reader,
  dequantize the tensors you edit, re-quantize them on export, then `ollama create` a new model from a Modelfile.
- **Activations** (trace, freeze, breakpoints): run the same model in a hookable runtime. That is PyTorch
  (MPS on Mac, CUDA on Windows) or MLX on Mac, loading the matching safetensors checkpoint. A
  llama.cpp eval-callback backend on the GGUF is the fallback for models without safetensors.

## Stack
- Desktop shell: **Electron** for macOS and Windows. Node is installed; Rust/Tauri is not.
  The mockup's HTML/JS becomes the renderer.
- Engine: a **Python sidecar** (FastAPI + WebSocket) that owns model loading, hooks, probes and edits,
  bundled per platform with PyInstaller.
- Storage: one project folder per model with label DB (SQLite), traces, symbols, modules, edit log.

## Phases
1. Shell + engine skeleton. Open a model from Ollama or a file. Real Atlas structure and real weight heatmaps.
2. Trace: forward hooks on every block. Layer×token heatmap, fired components, logit lens.
3. Debug: freeze, clamp, zero or mean-ablate components. Feature breakpoints, layer stepping, output diff vs baseline.
4. Labeling: auto-interp on heads and FFN neuron groups (top-activating examples → local LLM labeler →
   ablation check). Sparse autoencoders (SAEs) later for finer-grained features.
5. Skills: probe suites (code, math, reasoning, facts, multilingual, IF, safety) plus ablation sweeps for localization.
6. Weight editing: zero, scale, prune, restore with an edit log. Export GGUF, LoRA delta or a new Ollama model.
7. Transplant: weight delta, LoRA extraction, steering vectors, targeted distillation. MoE expert-routing view.

## Honest limits
- Labels are statistical guesses with confidence scores, not ground truth.
- Moving a skill to a different model is research-grade. Within a model family, expect partial gains.
  Across architectures, distillation is the only reliable path.
- The 16 GB M4 fits ~4–9B models for full activation tracing. Larger MoE models can be browsed weights-only.

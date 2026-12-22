"""The big models on Apple's GPU give what they give on the CPU: tiny Qwen4 and GLM-5.3-Flash files, whole prompts, pieces,
token by token, quantized weights and a strand's gradients. Skipped where there is no Apple GPU.

    python tests/big_mps_test.py            # prints the device, and how far apart the two are
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import big_glm_test as G  # noqa: E402
import big_qwen4_test as Q  # noqa: E402
from periscope.big import metal, quants  # noqa: E402
from periscope.big.glm5next import Glm5Next  # noqa: E402
from periscope.big.qwen4exp import Qwen4Exp  # noqa: E402
from periscope.gguf_io import GGUFSet, import_gguf  # noqa: E402
from periscope.strands import attach, target_logprob  # noqa: E402

T = import_gguf().GGMLQuantizationType
MPS = torch.backends.mps.is_available()
MODELS = {"qwen4": (Qwen4Exp, Q.write_tiny_qwen4, Q.prompt), "glm": (Glm5Next, G.write_tiny_glm, G.prompt)}


@unittest.skipUnless(MPS, "no Apple GPU here")
class OnAppleGPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        print(f"torch {torch.__version__}, recommended memory {torch.mps.recommended_max_memory() / 1e9:.1f} GB")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def pair(self, key, **kw):
        make, write, prompt = MODELS[key]
        path = os.path.join(self.tmp.name, f"{key}-{len(os.listdir(self.tmp.name))}.gguf")
        write(path, **kw)
        quiet = lambda *_: None  # noqa: E731
        return [make(GGUFSet.open(path), device=d, log=quiet) for d in ("cpu", "mps")], [int(i) for i in prompt()]

    def near(self, a, b, tol, what):
        d = float((a.detach().cpu().float() - b.detach().cpu().float()).abs().max())
        print(f"  {what}: {d:.2e}")
        self.assertTrue(np.isfinite(d))
        self.assertLess(d, tol, what)

    def test_logits(self):
        for key in MODELS:
            (c, m), ids = self.pair(key)
            a = c.forward(ids, c.new_state(), logits_for="all")[0]
            self.assertEqual(m.device.type, "mps")
            self.near(a, m.forward(ids, m.new_state(), logits_for="all")[0], 2e-3, f"{key} whole prompt")
            st, out = m.new_state(), []
            for i in range(0, 40, 13):
                out.append(m.forward(ids[i:min(i + 13, 40)], st, logits_for="all")[0].cpu())
            for i in ids[40:]:
                out.append(m.forward([i], st, logits_for="all")[0].cpu())
            self.near(a, torch.cat(out), 2e-3, f"{key} in pieces, then token by token")

    def test_quantized(self):
        for key, quant in (("qwen4", "Q8_0"), ("glm", T.Q8_0)):
            (c, m), ids = self.pair(key, quant=quant)
            self.near(c.forward(ids, c.new_state(), logits_for="all")[0],
                      m.forward(ids, m.new_state(), logits_for="all")[0], 2e-3, f"{key} Q8_0")

    def test_every_quantization_expands_on_the_gpu(self):
        """`check` compares the GPU with the CPU; a type it turns down would be expanded on the CPU, slowly."""
        self.assertEqual([t.name for t in quants.EXPAND if not quants.check(t, "mps")], [])

    def test_metal_kernels(self):
        """Every type has its kernels here, and they give the CPU's numbers for shapes that don't divide evenly."""
        self.assertEqual([t.name for t in metal._DECODE if not metal.ready(t)], [])
        rng, worst = np.random.default_rng(2), {}
        for t in metal._DECODE:
            if t.name == "F8_E4M3":                                  # made-up bytes hold codes that aren't numbers
                continue
            block, size = quants.SIZES[t]
            for rows, chunks in ((1, 1), (3, 33), (130, 40)):
                width = max(block, 32) * chunks
                raw = torch.from_numpy(quants.sample_blocks(t, rows * width // block, seed=rows)).reshape(rows, -1)
                w = quants.expand(raw, t)
                far = float((metal.expand(raw.to("mps"), t).cpu() - w).abs().max() / w.abs().max())
                self.assertLess(far, 1e-6, t.name)
                x = torch.from_numpy(rng.standard_normal((11, width), np.float32))
                size_of = x.norm(dim=1, keepdim=True) * w.norm(dim=1)
                for n in (1, 2, 8, 11):
                    d = (metal.mul(raw.to("mps"), t, x[:n].to("mps")).cpu() - x[:n] @ w.T).abs() / size_of[:n]
                    worst[t.name] = max(worst.get(t.name, 0), float(d.max()))
        print(f"  farthest product, of |x| |w|: {max(worst.values()):.1e} ({max(worst, key=worst.get)})")
        self.assertLess(max(worst.values()), 2e-6)

    def test_balanced_stream_weights(self):
        x, eps = torch.randn(300, 4, 4) * 3, 1e-6
        c = x.softmax(-1) + eps
        c = c / (c.sum(1, keepdim=True) + eps)
        for _ in range(19):
            c = c / (c.sum(2, keepdim=True) + eps)
            c = c / (c.sum(1, keepdim=True) + eps)
        self.near(c, metal.balance(x.to("mps"), 20, eps), 2e-6, "stream weights")

    def test_a_strands_gradients(self):
        for key in MODELS:
            pair, ids = self.pair(key)
            grads = []
            for m in pair:
                names = [n for n in m.W if n.endswith(("attn_output.weight", "ssm_out.weight"))]
                lw = attach(m, names, r=2, alpha=2.0)
                for n, w in lw.items():
                    w.B = torch.full_like(w.B, 0.01)
                    w.trainable()
                (-target_logprob(m, ids, 8, grad=True)[0]).backward()
                grads.append({n: (w.A.grad.cpu(), w.B.grad.cpu()) for n, w in lw.items()})
            for n in grads[0]:
                for a, b in zip(grads[0][n], grads[1][n]):
                    d = float((a - b).norm() / a.norm().clamp_min(1e-9))
                    self.assertLess(d, 1e-2, f"{key} {n}")
            print(f"  {key}: gradients agree on {len(grads[0])} projections")


if __name__ == "__main__":
    unittest.main(verbosity=2)

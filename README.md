# jrz-RSI-ANN6 — PC-Delta continual byte LM (Windows / CUDA / CPU)

A byte-level language model that **learns continually while it reads**: one pass over a stream of
text domains, no separate train/inference phases. It came out of a study of continual learning and
predictive coding on top of [test-model-thing](https://github.com/jrz97619761/test-model-thing).

**What's inside**

* **Predictive-coding fast weights.** Each layer keeps a memory matrix updated every byte by its own
  prediction error (gated delta rule: `S ← a·S + β·k ⊗ (v − a·Sᵀk)`), computed in an exact
  chunk-parallel form so it runs as matrix multiplies on the GPU. `--memory hebbian` swaps in gated
  linear attention (no error term): it tied the delta rule in our small tests and is faster.
* **Streaming updates.** B parallel streams × T bytes per optimizer step, recurrent state carried
  across steps. Every chunk is scored before the model learns from it, so the logged *online bpb*
  is the model's real compression of the stream.
* **Replay folded into the batch.** Past windows (raw bytes, reservoir-sampled) are replayed 1:1
  from a zero state in the same forward pass. This is what stops catastrophic forgetting.
* **EMA consolidation.** A slow moving average of the weights acts as long-term memory and is what
  `eval` and `generate` use by default (`--raw` uses the fast weights).

## Quick start on Windows (NVIDIA GPU)

1. Install 64-bit Python 3.10–3.13 from python.org (tick "Add python.exe to PATH") and a current NVIDIA driver.
2. In a terminal in this folder:

```bat
scripts\setup_windows.bat
```

It creates `.venv`, installs a CUDA build of PyTorch (tries CUDA 13.0, 12.8, then 12.6), installs
`pcdlm`, and prints whether your GPU was found. `scripts\setup_windows.bat cpu` installs a CPU-only build.

3. Try it end to end (downloads 1 MB of Shakespeare, trains, samples):

```bat
scripts\run_demo.bat
```

## Commands

```bat
pcdlm selftest                                   :: checks math, streaming and that it learns
pcdlm bench --preset small --B 32 --T 128        :: training throughput on your GPU
pcdlm train data\books data\code\*.py data\wiki.txt --out runs\r1 --preset small --B 16 --T 64 --eval data\heldout_books.txt data\heldout_code.py
pcdlm train data\books data\code\*.py data\wiki.txt --out runs\r1 --resume     :: continue after Ctrl+C or a crash
pcdlm eval runs\r1\checkpoint.pt data\heldout_books.txt
pcdlm generate runs\r1\checkpoint.pt "Once upon a time" --length 500 --temperature 0.8
```

Domains are streamed **in the order given**. Each can be a file, a folder (every text file in it) or a glob.
Ctrl+C saves a checkpoint. Logs go to `OUT\log.jsonl`.

| Preset | Params | Default LR | Suggested hardware |
|---|---|---|---|
| `tiny` | 3.0M | 2e-3 (tuned) | any CPU or GPU |
| `small` | 23.5M | 1e-3 | GPU with ≥4 GB |
| `base` | 78.6M | 6e-4 | GPU with ≥8 GB |

On CUDA, training uses bf16 autocast (fp16 on GPUs without bf16) and TF32. The memory recurrence
always runs in fp32. Bigger `--B` makes better use of a GPU. Smaller `--T` learns more per byte but
runs slower (T=32–64 is a good balance).

## Standalone .exe

```bat
packaging\build_exe.bat
```

builds `dist\pcdlm\pcdlm.exe` with PyInstaller (copy the whole `dist\pcdlm` folder to move it). The
exe contains whichever PyTorch you installed: the CUDA build makes a ~3–4 GB folder, the CPU build is much smaller.
GitHub Actions builds the CPU exe on every push to `main` (artifact `pcdlm-windows-cpu`). Run the
workflow manually with **cuda_exe** ticked to also get `pcdlm-windows-cuda`.

## Linux / WSL

```bash
scripts/setup_linux.sh            # or: scripts/setup_linux.sh cu128
pcdlm selftest
```

`--compile` (torch.compile) is available on Linux with CUDA.

## How well does it learn? (small CPU test)

Final recipe, `tiny` preset, 50 KB per domain streamed in order (prose → code → wiki → math →
German), 4 streams × 64 bytes, held-out text scored after the last domain. An untrained model
scores 8.0 bits/byte and a unigram model 4.4–4.9.

| LR | online bpb | held-out bpb (EMA) | forgetting |
|---|---|---|---|
| 5e-4 | 2.923 | 2.930 | 0.057 |
| 1e-3 | 2.840 | 2.892 | 0.046 |
| **2e-3** | **2.816** | 2.894 | 0.045 |
| 4e-3 | 2.856 | 2.933 | 0.064 |

In the larger study (1 MB stream) this recipe reached 2.33 online / 2.58 held-out bpb with 0.16
bits/byte of forgetting. Without replay and EMA, forgetting was 2.6 bits/byte. Training in chunks was 78× faster than
updating every byte in the same framework.

## Tests

```bat
pip install -e .[test]
pytest
```

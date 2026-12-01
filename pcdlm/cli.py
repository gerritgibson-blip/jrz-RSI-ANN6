"""pcdlm command line: train | eval | generate | bench | selftest | fetch-sample."""
from __future__ import annotations

import argparse, sys, time, urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F

from . import __version__
from . import models as M
from .data import read_domain
from .train import train, eval_bpb, generate, load_model, pick_device, amp_dtype

SAMPLE_URL = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'


def cmd_train(a):
    train(a)


def cmd_eval(a):
    dev = pick_device(a.device)
    model, _ = load_model(a.checkpoint, dev, use_ema=not a.raw)
    for spec in a.data:
        print(f'{spec}: {eval_bpb(model, read_domain(spec, a.max_bytes), dev, dtype=amp_dtype(dev, a.precision)):.4f} bits/byte')


def cmd_generate(a):
    dev = pick_device(a.device)
    model, _ = load_model(a.checkpoint, dev, use_ema=not a.raw)
    out = generate(model, a.prompt.encode('utf-8'), a.length, dev, a.temperature, a.top_k, a.seed)
    sys.stdout.write(a.prompt + out.decode('utf-8', errors='replace') + '\n')


def cmd_bench(a):
    dev = pick_device(a.device)
    dtype = amp_dtype(dev, a.precision)
    model = M.build(a.preset, memory=a.memory, chunk=a.chunk).to(dev)
    opt = torch.optim.AdamW(model.parameters(), 1e-3)
    x = torch.randint(0, 256, (a.B, a.T), device=dev)
    st = model.init_state(a.B, dev)

    def step(st):
        with torch.autocast(dev.type, dtype=dtype, enabled=dtype is not None):
            lg, ns = model(x, st)
            loss = F.cross_entropy(lg.reshape(-1, 256), x.reshape(-1))
        loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
        return M.detach(ns)

    for _ in range(3):
        st = step(st)
    if dev.type == 'cuda':
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(a.steps):
        st = step(st)
    if dev.type == 'cuda':
        torch.cuda.synchronize()
    dt = (time.perf_counter() - t) / a.steps
    params = sum(p.numel() for p in model.parameters())
    print(f'device={dev} precision={dtype or torch.float32} preset={a.preset} params={params/1e6:.2f}M B={a.B} T={a.T}: '
          f'{a.B * a.T / dt:,.0f} bytes/s training ({dt * 1000:.1f} ms/step)')


def cmd_selftest(a):
    dev = pick_device(a.device)
    torch.manual_seed(0)
    print(f'torch {torch.__version__}  cuda available: {torch.cuda.is_available()}  device: {dev}')
    if torch.cuda.is_available():
        print('gpu:', torch.cuda.get_device_name(0))
    B, H, T, dk, dv = 2, 3, 70, 8, 5
    q = F.normalize(torch.randn(B, H, T, dk, device=dev), dim=-1); k = F.normalize(torch.randn(B, H, T, dk, device=dev), dim=-1)
    v, g, beta = torch.randn(B, H, T, dv, device=dev), -torch.rand(B, H, T, device=dev) * 0.3, torch.rand(B, H, T, device=dev)
    S = torch.randn(B, H, dk, dv, device=dev)
    o1, S1 = M.gdr_recurrent(q, k, v, g, beta, S); o2, S2 = M.gdr_chunk(q, k, v, g, beta, S, C=16)
    err = max((o1 - o2).abs().max().item(), (S1 - S2).abs().max().item())
    print(f'chunked delta rule vs recurrent reference: max error {err:.2e}', 'OK' if err < 1e-4 else 'FAIL')
    m = M.PCDeltaLM(d=32, layers=2, heads=2, dk=8, chunk=8).to(dev)
    m2 = M.PCDeltaLM(d=64, layers=2, heads=2, dk=16, chunk=64).to(dev)
    x = torch.randint(0, 256, (2, 48), device=dev)
    full, _ = m(x, m.init_state(2)); st, parts = m.init_state(2), []
    for i in range(0, 48, 16):
        l, st = m(x[:, i:i + 16], st); parts.append(l)
    err2 = (full - torch.cat(parts, 1)).abs().max().item()
    print(f'streaming vs full sequence: max error {err2:.2e}', 'OK' if err2 < 1e-4 else 'FAIL')
    data = (b'the quick brown fox jumps over the lazy dog. ' * 8)
    xs = torch.tensor(list(data), device=dev)[None]
    m = m2
    opt = torch.optim.AdamW(m.parameters(), 3e-3); first = last = None
    for i in range(40):
        st = m.init_state(1)
        lg, _ = m(xs[:, :-1], st); loss = F.cross_entropy(lg[0], xs[0, 1:])
        opt.zero_grad(); loss.backward(); opt.step()
        first = first or loss.item() / 0.6931; last = loss.item() / 0.6931
    print(f'learning check: {first:.2f} -> {last:.2f} bits/byte', 'OK' if last < first * 0.5 else 'FAIL')
    ok = err < 1e-4 and err2 < 1e-4 and last < first * 0.5
    print('SELFTEST', 'PASSED' if ok else 'FAILED')
    raise SystemExit(0 if ok else 1)


def cmd_fetch(a):
    dest = Path(a.dest); dest.parent.mkdir(parents=True, exist_ok=True)
    print(f'downloading {SAMPLE_URL} -> {dest}')
    urllib.request.urlretrieve(SAMPLE_URL, dest)
    print(f'{dest.stat().st_size:,} bytes')


def add_runtime(p):
    p.add_argument('--device', default='auto', help='auto | cuda | cuda:1 | cpu | mps (default: auto, prefers CUDA)')
    p.add_argument('--precision', default='auto', choices=['auto', 'bf16', 'fp16', 'fp32'], help='autocast on CUDA (default: bf16 if supported)')


def parser():
    p = argparse.ArgumentParser(prog='pcdlm', description='PC-Delta byte LM: continual streaming training on CPU or CUDA.')
    p.add_argument('--version', action='version', version=f'pcdlm {__version__}')
    sub = p.add_subparsers(dest='cmd', required=True)

    t = sub.add_parser('train', help='stream one or more domains (files, folders or globs) in order and learn continually')
    t.add_argument('data', nargs='+', help='domains to stream in order; each is a file, a folder or a glob')
    t.add_argument('--out', default='runs/run1')
    t.add_argument('--resume', action='store_true', help='continue from OUT/checkpoint.pt')
    t.add_argument('--preset', default='tiny', choices=list(M.PRESETS))
    t.add_argument('--memory', default='delta', choices=['delta', 'hebbian'], help='delta = predictive-coding fast weights (default); hebbian = gated linear attention')
    t.add_argument('--B', type=int, default=4, help='parallel streams per update')
    t.add_argument('--T', type=int, default=64, help='bytes per stream per update')
    t.add_argument('--chunk', type=int, default=64)
    t.add_argument('--lr', type=float, default=None, help='default by preset: tiny 2e-3 (tuned), small 1e-3, base 6e-4')
    t.add_argument('--wd', type=float, default=0.01)
    t.add_argument('--warmup', type=int, default=50)
    t.add_argument('--replay', type=float, default=1.0, help='replay loss weight (0 disables replay)')
    t.add_argument('--replay_batch', type=int, default=4, help='replayed windows per update (folded into the batch)')
    t.add_argument('--replay_windows', type=int, default=8192, help='replay buffer capacity in windows of T+1 bytes')
    t.add_argument('--ema', type=float, default=0.01, help='EMA rate of the consolidated model')
    t.add_argument('--max_bytes', type=int, default=-1, help='cap bytes read per domain')
    t.add_argument('--eval', nargs='*', help='held-out files scored with the EMA model after each domain')
    t.add_argument('--eval_bytes', type=int, default=32768)
    t.add_argument('--log_every', type=int, default=50)
    t.add_argument('--save_every', type=int, default=1000)
    t.add_argument('--seed', type=int, default=0)
    t.add_argument('--compile', action='store_true', help='torch.compile the model (Linux + CUDA; needs Triton)')
    add_runtime(t); t.set_defaults(fn=cmd_train)

    e = sub.add_parser('eval', help='bits/byte of a checkpoint on files')
    e.add_argument('checkpoint'); e.add_argument('data', nargs='+')
    e.add_argument('--max_bytes', type=int, default=262144)
    e.add_argument('--raw', action='store_true', help='use the fast (non-EMA) weights')
    add_runtime(e); e.set_defaults(fn=cmd_eval)

    g = sub.add_parser('generate', help='sample text from a checkpoint')
    g.add_argument('checkpoint'); g.add_argument('prompt')
    g.add_argument('--length', type=int, default=400)
    g.add_argument('--temperature', type=float, default=0.8)
    g.add_argument('--top_k', type=int, default=0)
    g.add_argument('--seed', type=int, default=0)
    g.add_argument('--raw', action='store_true')
    add_runtime(g); g.set_defaults(fn=cmd_generate)

    b = sub.add_parser('bench', help='measure training throughput')
    b.add_argument('--preset', default='tiny', choices=list(M.PRESETS))
    b.add_argument('--memory', default='delta', choices=['delta', 'hebbian'])
    b.add_argument('--B', type=int, default=16); b.add_argument('--T', type=int, default=128)
    b.add_argument('--chunk', type=int, default=64); b.add_argument('--steps', type=int, default=10)
    add_runtime(b); b.set_defaults(fn=cmd_bench)

    s = sub.add_parser('selftest', help='check the install: math, streaming and a tiny learning run')
    add_runtime(s); s.set_defaults(fn=cmd_selftest)

    f = sub.add_parser('fetch-sample', help='download Tiny Shakespeare (1 MB) to try training')
    f.add_argument('--dest', default='data/shakespeare.txt'); f.set_defaults(fn=cmd_fetch)
    return p


def main(argv=None):
    if hasattr(sys.stdout, 'reconfigure'):
        try:
            sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass
    a = parser().parse_args(argv)
    a.fn(a)


if __name__ == '__main__':
    main()

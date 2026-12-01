"""Continual streaming trainer (test-then-train), with in-batch replay and an EMA consolidated model."""
from __future__ import annotations

import copy, json, math, random, time
from pathlib import Path

import torch
import torch.nn.functional as F

from . import models as M
from .data import read_domain, streams

LN2 = math.log(2.0)
DEFAULT_LR = {'tiny': 2e-3, 'small': 1e-3, 'base': 6e-4}


def pick_device(name: str = 'auto') -> torch.device:
    if name != 'auto':
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def amp_dtype(device: torch.device, precision: str):
    if precision == 'fp32' or device.type != 'cuda':
        return None
    if precision == 'auto':
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return {'bf16': torch.bfloat16, 'fp16': torch.float16}[precision]


class Replay:
    """Reservoir sample of past (T+1)-byte windows, stored compactly as uint8 on the CPU."""
    def __init__(self, cap: int, window: int):
        self.cap, self.window, self.seen = cap, window, 0
        self.buf = torch.zeros(cap, window, dtype=torch.uint8)
        self.n = 0

    def add(self, windows: torch.Tensor):
        for w in windows.to('cpu', torch.uint8):
            self.seen += 1
            if self.n < self.cap:
                self.buf[self.n] = w; self.n += 1
            else:
                j = random.randrange(self.seen)
                if j < self.cap:
                    self.buf[j] = w

    def sample(self, k: int) -> torch.Tensor:
        idx = torch.randint(0, self.n, (k,))
        return self.buf[idx].long()

    def state_dict(self):
        return {'buf': self.buf[:self.n].clone(), 'seen': self.seen, 'cap': self.cap, 'window': self.window}

    def load_state_dict(self, d):
        self.cap, self.window, self.seen = d['cap'], d['window'], d['seen']
        self.buf = torch.zeros(self.cap, self.window, dtype=torch.uint8)
        self.n = len(d['buf']); self.buf[:self.n] = d['buf']


@torch.no_grad()
def eval_bpb(model, data: torch.Tensor, device, B=4, T=128, dtype=None) -> float:
    was = model.training; model.eval()
    s = streams(data, B).to(device)
    st = model.init_state(B, device)
    nll, n = 0.0, 0
    for i in range(0, s.shape[1] - 1, T):
        y = s[:, i + 1:i + T + 1]; x = s[:, i:i + y.shape[1]]
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            logits, st = model(x, st)
        nll += F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1), reduction='sum').item()
        n += y.numel()
    model.train(was)
    return nll / n / LN2


@torch.no_grad()
def generate(model, prompt: bytes, n: int, device, temperature=0.8, top_k=0, seed=0) -> bytes:
    g = torch.Generator(device='cpu').manual_seed(seed)
    model.eval()
    st = model.init_state(1, device)
    ids = list(prompt) or [10]
    logits, st = model(torch.tensor([ids], device=device), st)
    out = bytearray()
    for _ in range(n):
        lg = logits[0, -1].float().cpu() / max(temperature, 1e-5)
        if top_k:
            v, _ = lg.topk(top_k); lg[lg < v[-1]] = -float('inf')
        b = int(torch.multinomial(lg.softmax(-1), 1, generator=g))
        out.append(b)
        logits, st = model(torch.tensor([[b]], device=device), st)
    return bytes(out)


def save_ckpt(path: Path, model, ema, opt, replay, meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    torch.save({'config': model.config, 'model': model.state_dict(), 'ema': ema.state_dict(),
                'opt': opt.state_dict(), 'replay': replay.state_dict() if replay else None, 'meta': meta}, tmp)
    tmp.replace(path)   # atomic on Windows and POSIX


def load_model(path, device, use_ema=True):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    model = M.PCDeltaLM(**ck['config'])
    model.load_state_dict(ck['ema'] if use_ema and ck.get('ema') else ck['model'])
    return model.to(device), ck


def train(args):
    if args.lr is None:
        args.lr = DEFAULT_LR[args.preset]
    device = pick_device(args.device)
    dtype = amp_dtype(device, args.precision)
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed); random.seed(args.seed)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    ckpt_path = out / 'checkpoint.pt'

    if args.resume and ckpt_path.exists():
        model, ck = load_model(ckpt_path, device, use_ema=False)
        meta = ck['meta']
    else:
        ck, meta = None, {'domain': 0, 'pos': 0, 'step': 0, 'bytes': 0, 'domains': args.data}
        model = M.build(args.preset, memory=args.memory, chunk=args.chunk).to(device)
    ema = copy.deepcopy(model).requires_grad_(False)
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (decay if p.dim() >= 2 and 'emb' not in n else no_decay).append(p)
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': args.wd}, {'params': no_decay, 'weight_decay': 0.0}],
                            lr=args.lr, betas=(0.9, 0.99), fused=device.type == 'cuda')
    replay = Replay(args.replay_windows, args.T + 1) if args.replay > 0 else None
    if ck:
        ema.load_state_dict(ck['ema']); opt.load_state_dict(ck['opt'])
        if replay and ck.get('replay'):
            replay.load_state_dict(ck['replay'])
    if args.compile:
        model = torch.compile(model)

    params = sum(p.numel() for p in model.parameters())
    print(f'device={device} precision={dtype or torch.float32} params={params/1e6:.2f}M preset={args.preset} memory={args.memory} lr={args.lr}', flush=True)
    log = open(out / 'log.jsonl', 'a', encoding='utf-8')
    evals = {spec: read_domain(spec, args.eval_bytes) for spec in (args.eval or [])}

    def evaluate(tag):
        res = {spec: eval_bpb(ema, d, device, dtype=dtype) for spec, d in evals.items()}
        if res:
            print(f'  [{tag}] held-out bpb (EMA): ' + '  '.join(f'{Path(k).name}={v:.3f}' for k, v in res.items()), flush=True)
            log.write(json.dumps({'event': 'eval', 'tag': tag, 'step': meta['step'], 'bpb': res}) + '\n'); log.flush()

    try:
        for di in range(meta['domain'], len(args.data)):
            spec = args.data[di]
            s = streams(read_domain(spec, args.max_bytes), args.B).to(device)
            state = model.init_state(args.B, device)
            start = meta['pos'] if di == meta['domain'] else 0
            print(f'domain {di + 1}/{len(args.data)}: {spec} ({s.numel() / 1e6:.2f} MB)', flush=True)
            win_nll, win_n, t0, tb = 0.0, 0, time.perf_counter(), 0
            for i in range(start, s.shape[1] - args.T, args.T):
                x, y = s[:, i:i + args.T], s[:, i + 1:i + args.T + 1]
                use_rep = replay is not None and replay.n >= args.replay_batch
                with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
                    if use_rep:
                        rw = replay.sample(args.replay_batch).to(device)
                        logits_all, new_all = model(torch.cat([x, rw[:, :-1]]), M.cat_states(state, model.init_state(len(rw), device)))
                        logits, state_new = logits_all[:args.B], M.slice_states(new_all, args.B)
                        rloss = F.cross_entropy(logits_all[args.B:].reshape(-1, 256), rw[:, 1:].reshape(-1))
                    else:
                        logits, state_new = model(x, state)
                    ce = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
                    loss = ce + args.replay * rloss if use_rep else ce
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                for gp in opt.param_groups:
                    gp['lr'] = args.lr * min(1.0, (meta['step'] + 1) / args.warmup)
                opt.step()
                with torch.no_grad():
                    for p, e in zip(model.parameters(), ema.parameters()):
                        e.lerp_(p.detach(), args.ema)
                if replay is not None:
                    replay.add(torch.cat([x, y[:, -1:]], 1))
                state = M.detach(state_new)
                meta['step'] += 1; meta['pos'] = i + args.T; meta['domain'] = di
                meta['bytes'] += y.numel(); tb += y.numel()
                win_nll += ce.item() * y.numel(); win_n += y.numel()
                if meta['step'] % args.log_every == 0:
                    dt = time.perf_counter() - t0
                    rec = {'event': 'train', 'step': meta['step'], 'domain': spec, 'online_bpb': win_nll / win_n / LN2,
                           'bytes_per_s': tb / dt, 'total_bytes': meta['bytes']}
                    print(f'step {meta["step"]:7d}  online bpb {rec["online_bpb"]:.3f}  {rec["bytes_per_s"]:,.0f} B/s', flush=True)
                    log.write(json.dumps(rec) + '\n'); log.flush()
                    win_nll, win_n, t0, tb = 0.0, 0, time.perf_counter(), 0
                if args.save_every and meta['step'] % args.save_every == 0:
                    save_ckpt(ckpt_path, getattr(model, '_orig_mod', model), ema, opt, replay, meta)
            meta['domain'], meta['pos'] = di + 1, 0
            save_ckpt(ckpt_path, getattr(model, '_orig_mod', model), ema, opt, replay, meta)
            evaluate(f'after {Path(spec).name}')
    except KeyboardInterrupt:
        print('interrupted, saving checkpoint ...', flush=True)
        save_ckpt(ckpt_path, getattr(model, '_orig_mod', model), ema, opt, replay, meta)
        raise SystemExit(130)
    finally:
        log.close()
    print(f'done. checkpoint: {ckpt_path}', flush=True)
    return ema

"""Byte-stream data: each 'domain' is one file, directory or glob; domains are streamed in order."""
from __future__ import annotations

import glob
from pathlib import Path

import torch

TEXT_EXT = {'.txt', '.md', '.py', '.c', '.h', '.cpp', '.js', '.ts', '.json', '.csv', '.html', '.xml', '.rst', '.tex', '.java', '.rs', '.go'}


def expand(spec: str) -> list[Path]:
    p = Path(spec)
    if p.is_file():
        return [p]
    if p.is_dir():
        return sorted(f for f in p.rglob('*') if f.is_file() and (f.suffix.lower() in TEXT_EXT or not f.suffix))
    files = sorted(Path(f) for f in glob.glob(spec, recursive=True) if Path(f).is_file())
    if not files:
        raise FileNotFoundError(f'no files match {spec!r}')
    return files


def read_domain(spec: str, max_bytes: int = -1) -> torch.Tensor:
    chunks, total = [], 0
    for f in expand(spec):
        b = f.read_bytes()
        chunks.append(b + b'\n\n')
        total += len(b) + 2
        if 0 < max_bytes <= total:
            break
    blob = b''.join(chunks)
    if max_bytes > 0:
        blob = blob[:max_bytes]
    if len(blob) < 2:
        raise ValueError(f'domain {spec!r} has fewer than 2 bytes')
    return torch.frombuffer(bytearray(blob), dtype=torch.uint8).long()


def streams(data: torch.Tensor, B: int) -> torch.Tensor:
    """Split one byte array into B contiguous parallel streams of equal length (+1 for targets)."""
    L = (len(data) - 1) // B
    if L < 2:
        raise ValueError(f'not enough data ({len(data)} bytes) for {B} streams')
    return torch.stack([data[i * L:(i + 1) * L + 1] for i in range(B)])

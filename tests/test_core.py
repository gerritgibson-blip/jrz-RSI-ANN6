import torch
import torch.nn.functional as F

from pcdlm import models as M
from pcdlm.cli import main


def test_chunked_matches_recurrent():
    torch.manual_seed(0)
    q = F.normalize(torch.randn(2, 3, 70, 8), dim=-1); k = F.normalize(torch.randn(2, 3, 70, 8), dim=-1)
    v, g, b, S = torch.randn(2, 3, 70, 5), -torch.rand(2, 3, 70) * 0.3, torch.rand(2, 3, 70), torch.randn(2, 3, 8, 5)
    o1, S1 = M.gdr_recurrent(q, k, v, g, b, S); o2, S2 = M.gdr_chunk(q, k, v, g, b, S, C=16)
    assert torch.allclose(o1, o2, atol=1e-4) and torch.allclose(S1, S2, atol=1e-4)


def test_streaming_equals_full():
    for memory in ('delta', 'hebbian'):
        m = M.PCDeltaLM(d=32, layers=2, heads=2, dk=8, chunk=8, memory=memory)
        x = torch.randint(0, 256, (2, 48))
        full, _ = m(x, m.init_state(2))
        st, parts = m.init_state(2), []
        for i in range(0, 48, 16):
            l, st = m(x[:, i:i + 16], st); parts.append(l)
        assert torch.allclose(full, torch.cat(parts, 1), atol=1e-5)


def test_train_resume_eval_generate(tmp_path, capsys):
    a = tmp_path / 'a.txt'; b = tmp_path / 'b.txt'
    a.write_text('hello world. ' * 400); b.write_text('def f(x):\n    return x\n' * 200)
    out = tmp_path / 'run'
    common = ['--out', str(out), '--B', '2', '--T', '32', '--log_every', '10', '--save_every', '20', '--device', 'cpu',
              '--eval', str(a), '--eval_bytes', '2048']
    main(['train', str(a), '--max_bytes', '3000'] + common)
    assert (out / 'checkpoint.pt').exists()
    main(['train', str(a), str(b), '--resume', '--max_bytes', '3000'] + common)   # continues with domain 2
    main(['eval', str(out / 'checkpoint.pt'), str(a), '--device', 'cpu'])
    main(['generate', str(out / 'checkpoint.pt'), 'hello', '--length', '20', '--device', 'cpu'])
    text = capsys.readouterr().out
    assert 'bits/byte' in text and 'domain 2/2' in text

"""CPU checks for the matched decoder loss, resampling and private notebook kit."""
import base64
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import nbformat
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"kaggle"))
import identity as study
import package_identity as kit


def loss_check():
    tokens = torch.tensor([[1, 0, 2, 3, 1]])
    choices = torch.tensor([[-1, -1], [1, 2], [1, 2], [-1, -1]])
    boundary = torch.tensor([True, True, True, False])
    logits = torch.zeros(1, 5, 4, requires_grad=True)
    base, extra = [study.objective(logits, tokens, (choices, boundary), w) for w in (0., 4.)]
    # Only the first position qualifies. The second name is a prefix,
    # and the truncated last token has no right boundary.
    torch.testing.assert_close(base, torch.tensor(4.).log())
    torch.testing.assert_close(extra-base, torch.tensor(2.).log()*4/5)
    (extra-base).backward()
    torch.testing.assert_close(logits.grad[0, 0], torch.tensor([0., -.4, .4, 0.]))
    assert torch.count_nonzero(logits.grad[0, 1:]) == 0
    d = study.paired_interval(np.array([1, 1, 0, -1]))
    assert d["wins"] == 2 and d["losses"] == 1 and d["delta"] == .25


def block_check():
    row = dict(text="A bird flew away", words=4, adjacent_repeats=0, nll=2., scored_tokens=4)
    data = {name: dict(rows=[row]*4096, times=[dict(seconds=duration)]*256)
            for name, duration in [("identity", 1.), ("frozen", 1.), ("uniform", 2.), ("neo", 4.)]}
    result = study.block_comparison(data)
    assert result["neo"]["wps"]["interval95"] == [4., 4.]
    assert result["uniform"]["wps"]["estimate"] == 2.
    assert result["frozen"]["diversity"]["estimate"] == 0.
    assert result["frozen"]["ppl"]["interval95"] == [1., 1.]


def kit_check():
    book = nbformat.read(kit.OUTPUT/"NCM-identity-T4x2.ipynb", as_version=4)
    nbformat.validate(book)
    sources = [cell.source for cell in book.cells if cell.cell_type == "code"]
    for code in sources:
        compile(code, "cell", "exec")
    assert kit.STUDY.read_text(encoding="utf8") in sources[2]
    encoded = kit.sources()
    assert encoded in sources[1]
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(encoded))) as z:
        assert z.testzip() is None
        assert "tests/analyze_repeats.py" in z.namelist()
        assert all(p.startswith(("kaggle/", "runtime/", "tests/")) and ".." not in p for p in z.namelist())
    with zipfile.ZipFile(kit.OUTPUT/"ncm-identity-input.zip") as z:
        assert sorted(z.namelist()) == sorted(kit.WEIGHTS)
        for name, (_, digest) in kit.WEIGHTS.items():
            assert digest in sources[0] and hashlib.sha256(z.read(name)).hexdigest() == digest
    assert json.dumps(book).find("KGAT_") < 0


if __name__ == "__main__":
    loss_check()
    block_check()
    kit_check()
    print("Verified loss, paired intervals, timing blocks, notebook and both checkpoint hashes")

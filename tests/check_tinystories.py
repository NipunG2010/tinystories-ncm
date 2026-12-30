"""Offline checks. Pass an output directory to audit a completed run too."""
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kaggle"))
import tinystories as ts


def check_download():
    from requests.exceptions import ChunkedEncodingError

    with patch.object(ts.time, "sleep"), patch.object(ts, "hf_hub_download") as download:
        download.side_effect = [ChunkedEncodingError(), "file.pt"]
        assert ts.fetch("test/repo", "file.pt", revision="pinned") == Path("file.pt")
        first, second = download.call_args_list
        assert first == second and first.kwargs["revision"] == "pinned"
        for error, calls in [(ChunkedEncodingError, 4), (ValueError, 1)]:
            download.reset_mock()
            download.side_effect = error()
            try:
                ts.fetch("openai-community/gpt2", "config.json")
            except error:
                assert download.call_count == calls
            else:
                raise AssertionError("Download error was suppressed")


class Tokenizer:
    eos_token_id = 0

    @staticmethod
    def decode(ids, skip_special_tokens):
        assert skip_special_tokens
        return " ".join(map(str, ids))


def check_benchmark():
    tokenizer = Tokenizer()
    assert ts.decoded([3, 0, 4], tokenizer) == dict(text="3", native_tokens=1, eos=True)
    assert ts.decoded([0, 4], tokenizer)["text"] == ""
    assert not ts.decoded([2, 1], tokenizer)["eos"]
    calls = []

    def generate(size):
        calls.append(size)
        return torch.randint(1, 1000, (size, 3))

    def sample():
        return ts.benchmark(generate, tokenizer, [42, 0], 3, 2, "cpu")

    rows, timings = sample()
    assert calls == [2, 2, 1, 2, 1]  # one unmeasured warmup
    assert [t["count"] for t in timings] == [2, 1, 2, 1]
    assert [r["seed"] for r in rows] == [42] * 3 + [0] * 3
    assert sample()[0] == rows
    assert rows[0]["text"] != rows[3]["text"]
    retained, _ = ts.benchmark(generate, tokenizer, [42, 0], 3, 2, "cpu", keep_ids=True)
    for r in retained:
        assert ts.decoded(r.pop("token_ids"), tokenizer)["text"] == r["text"]
    assert retained == rows


def check_mean_pass():
    # At unit scale the leading token still wins. Scaling only the residual flips it.
    draft = torch.tensor([[[1.05, 0.]]])
    updated = torch.tensor([[[1.05, 1.]]])
    codec = SimpleNamespace(decoder=torch.nn.Identity())
    for scale, expected in ((None, 0), (1., 0), (1.13, 1)):
        parts = (lambda size, depth, trajectory: draft, object(), codec, Tokenizer(), {})
        with patch.object(ts, "load_hierarchy", return_value=parts), \
                patch("refinement.refine", return_value=updated) as refine:
            generate, _, info = ts.load_ncm("cpu", depth=8, mean12_scale=scale)
            assert info.get("mean12_scale") == scale and generate(1).item() == expected
            if scale is None:
                refine.assert_not_called()
            else:
                refine.assert_called_once_with(parts[1], codec, 0, draft, 11, "mean")
    for value in (0., -1., math.inf, math.nan):
        try:
            ts.load_ncm("cpu", mean12_scale=value)
        except ValueError:
            continue
        raise AssertionError("Accepted invalid mean pass scale")


def check_repair():
    eligible = torch.tensor([False, True, True, True])
    # EOS, high-confidence pairs and triples must survive unchanged.
    ids = torch.tensor([[1, 1, 3, 0, 2, 2], [1, 1, 1, 3, 2, 2]])
    logits = torch.zeros(2, 6, 4).scatter_(2, ids.unsqueeze(-1), 8.)
    logits[0, 0, 2] = logits[0, 5, 1] = logits[1, 0, 2] = 7.
    expected = ids.clone()
    expected[0, 0] = 2
    assert torch.equal(ts.resolve_pairs(logits, eligible, 0), expected)
    logits[0, 1, 2] = 7.5
    expected[0, :2] = torch.tensor([1, 2])
    assert torch.equal(ts.resolve_pairs(logits, eligible, 0), expected)


def check_metrics():
    assert ts.level_temperatures([1, 8, 16, 24], 1., .5) == {8: 1., 16: .75, 24: .5}
    assert ts.level_temperatures([1, 8, 16], .9, .9) == {8: .9, 16: .9}
    rows = [
        dict(nll=3., scored_tokens=3, words=3, adjacent_repeats=1, text="a a b", eos=False),
        dict(nll=5., scored_tokens=1, words=2, adjacent_repeats=0, text="a b", eos=True),
        dict(nll=0., scored_tokens=0, words=0, adjacent_repeats=0, text="", eos=True),
    ]
    result = ts.summarize(rows, [dict(seconds=2., count=3)])
    assert math.isclose(result["gen_ppl"], math.exp(2.))
    assert result["adjacent_repeat_fraction"] == 1/3
    assert result["unscored"] == 1 and result["eos_fraction"] == 2/3
    assert result["words_per_second"] == 2.5


def audit(out, *, levels=None, expected_temperatures=None):
    def read(name):
        return json.loads((out / f"{name}.json").read_text(encoding="utf-8"))

    manifest, summary = read("manifest"), read("summary")
    expected = [(seed, i) for seed in manifest["seeds"] for i in range(manifest["samples_per_seed"])]
    if levels is None:
        levels = [1, 8, 16, 24, 32, 40, 52, 64, 76, 92, 108, 128]
    assert manifest["models"]["ncm"]["levels"] == levels
    temperatures = manifest["models"]["ncm"].get("temperatures")
    if expected_temperatures is not None:
        assert temperatures == expected_temperatures and temperatures[0] == manifest["ncm_temperature"]
    elif temperatures is not None:
        assert len(temperatures) == 11 and temperatures[0] == manifest["ncm_temperature"]
        assert all(math.isclose(t, temperatures[0] + i*(temperatures[-1]-temperatures[0])/10)
                   for i, t in enumerate(temperatures))
    for name in ("ncm", "ar", "validation"):
        rows = read(name + "_scored")
        assert len(rows) == len(expected)
        for raw, row in zip(read(name), rows, strict=True):
            assert all(row[k] == v for k, v in raw.items())
            assert 0 <= row["native_tokens"] <= manifest["max_native_tokens"]
            assert 0 <= row["scored_tokens"] < ts.LENGTH
        timings = None
        if name != "validation":
            assert [(r["seed"], r["index"]) for r in rows] == expected
            timings = read(name + "_timings")
            assert [(t["seed"], t["offset"] + i) for t in timings for i in range(t["count"])] == expected
        else:
            assert len({r["index"] for r in rows}) == len(rows)
        actual = ts.summarize(rows, timings)
        # Linux and Windows libm can round exp(mean NLL) to adjacent floats.
        ppl = actual["gen_ppl"]
        assert abs(ppl - summary[name]["gen_ppl"]) <= math.ulp(ppl)
        assert actual == dict(summary[name], gen_ppl=ppl)
    comparison = read("comparison")
    expected_comparison = ts.compare(out)
    assert comparison.keys() == expected_comparison.keys()
    for key in ("gen_ppl", "words_per_second"):
        assert comparison[key].keys() == expected_comparison[key].keys()
        # Cross-platform quantile interpolation can differ by a few ULPs.
        for a, b in zip(comparison[key].get("bootstrap_95", []),
                        expected_comparison[key].get("bootstrap_95", []), strict=True):
            assert math.isclose(a, b, rel_tol=1e-14)
        assert math.isclose(comparison[key]["ncm_over_ar"],
                            expected_comparison[key]["ncm_over_ar"], rel_tol=1e-14)
        assert math.isclose(comparison[key]["ncm_over_ar"], summary["ncm"][key] / summary["ar"][key])


if __name__ == "__main__":
    check_download()
    check_mean_pass()
    check_repair()
    check_benchmark()
    check_metrics()
    if len(sys.argv) > 1:
        audit(Path(sys.argv[1]))
    print("TinyStories checks passed")

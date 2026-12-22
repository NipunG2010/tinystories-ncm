"""Offline checks for the fresh gain replication and blinded Qwen audit."""
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from check_transfer_timing import judge, judge_results, pythia_groups, rescore, t
from check_preference import choices, compare
import preference


def check(worker):
    study = t.plan(repeat=True, gain=True)
    rows = [dict(seed=s, index=i, text="same") for s in study.seeds(worker) for i in range(t.BATCH)]
    cut = study.calibration*t.BATCH
    groups = {name: dict(rows=[dict(r) for r in rows]) for name in judge.POLICIES}
    design, prompts = judge.sample(groups, worker)
    assert len(set(design["seeds"])) == 80 and not prompts
    assert set(design["seeds"]) <= set(study.seeds(worker)[study.calibration:])
    report = dict(worker=worker, model=judge.MODEL, revision=judge.REVISION, labels="ABT",
                  dtype="torch.float16", parameters=4022468096, setup_seconds=1, seconds=1,
                  design=design, logits=[])
    result = judge_results(groups, report, worker)
    assert result["identical"] == 1280 and result["interval"] == [.5, .5]
    target = study.seeds(worker).index(design["seeds"][1])*t.BATCH
    for i in range(6):
        groups["gain12_8"]["rows"][target+i]["text"] = "new"
    design, prompts = judge.sample(groups, worker)
    assert len(prompts) == 12
    for j, prompt in enumerate(prompts):
        expected = dict(A="same", B="new") if j%2 else dict(A="new", B="same")
        assert json.loads(prompt[-1]["content"]) == expected
    a, b, tie = [2, 1, 0], [1, 2, 0], [0, 0, 1]
    report.update(design=design, logits=[a, b, b, a, tie, tie, a, a, b, tie, a, b])
    result = judge_results(groups, report, worker)
    assert result["learned_wins"] == 2 and result["entropy_wins"] == result["stable_ties"] == 1
    assert result["inconsistent"] == 2 and result["always_a"] == 1 and result["always_b"] == 0
    assert result["identical"] == 1274 and result["preference"] == 640.5/1280
    assert result["preference_on_different"] == 3.5/6

    train, test = preference.splits(worker)
    assert len(train) == 256 and set(train).isdisjoint(test)
    assert len(test) == 440 and set(test).isdisjoint(design["seeds"])
    assert set(test) | set(design["seeds"]) == set(study.seeds(worker)[study.calibration:])
    # Two decisive opposite choices, two position effects, a tie and a mixed response.
    sample = dict(train=[1], test=[], pilot=0, positions=[0, 1, 2, 3, 4, 5])
    a, b, tie = [20, 0, 0], [0, 20, 0], [0, 0, 20]
    example = dict(report, design=sample, logits=[a, b, b, a, a, a, b, b, tie, tie, a, tie])
    stable, soft, _ = choices(example, worker, sample, prompts)
    np.testing.assert_array_equal(stable, [1, 0] + [.5]*14)
    np.testing.assert_allclose(soft, [1, 0, .5, .5, .5, .75] + [.5]*10, atol=1e-7)
    left = np.arange(16) % 2 == 0
    delta = compare(left, ~left, stable, soft, {}, np.ones((2, 1)))
    assert delta["preference"]["value"] == .5 + 1/16

    # Score each distinct text once, preserving the original GPT-2 calibration rows.
    with patch.object(rescore, "load", return_value=(SimpleNamespace(dtype="torch.float32"), None)), \
            patch.object(rescore, "score", return_value=dict(nll=[1., 2.], scored_tokens=[3, 4])) as score:
        scores = rescore.score_policies(groups, cut, worker)
    assert score.call_count == 1 and score.call_args.args[2] == ["same", "new"]
    independent = pythia_groups(groups, scores, worker, cut)
    assert independent["gain12_8"]["rows"][:cut] == rows[:cut]
    assert independent["gain12_8"]["rows"][target]["nll"] == 2.
    assert independent["entropy12_8"]["rows"][target]["nll"] == 1.
    assert "nll" not in groups["gain12_8"]["rows"][target]
    print(worker, "sample, order reversal, ties, disagreement and rescoring verified")


if __name__ == "__main__":
    for w in range(2):
        check(w)

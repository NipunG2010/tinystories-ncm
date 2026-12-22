"""Exploratory CPU control for the fixed-span memory test, using the direct decoder."""
from collections import Counter

import torch

from check_tinystories import ts
import memory as m
import roles


def matches(output, scenes, span, eos):
    """Count each passage once, accepting any wording with the correct roles."""
    a, b = span
    phrases = scenes[..., a:b+2]
    windows = output.unfold(-1, phrases.size(-1), 1)
    visible = output.eq(eos).cumsum(-1)[..., b+1-a:].eq(0)
    same = (windows[:, :, None] == phrases[:, None, :, :, None]).all(-1).any(2) & visible
    return Counter(fixed=int(same[..., a].sum()), anywhere=int(same.any(-1).sum()))


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    parts = ts.load_hierarchy("cpu", .5, 1.)
    _, model, codec, bpe, _ = parts
    editor = m.load_editor(ts.ROOT/"results/tinystories/edits-v2", bpe, "cpu")
    fold = m.replay.duplicate_filter(bpe, "cpu")
    m.recipe(parts, m.load_conditioned(model, codec), editor, fold, {}, m.DIRECT, 16)
    scenes, span = roles.transfers(bpe)
    eos = bpe.eos_token_id
    assert matches(scenes, scenes, span, eos) == dict(fixed=512, anywhere=512)
    assert matches(scenes.roll(1, -1), scenes, span, eos) == dict(fixed=0, anywhere=512)
    assert matches(scenes.flip(2), scenes, span, eos)["anywhere"] == 0
    hidden = scenes.clone()
    hidden[..., 0] = eos
    assert matches(hidden, scenes, span, eos)["anywhere"] == 0
    report = {depth: {stage: Counter(fixed=0, anywhere=0)
                      for stage in ("raw", "edit1", "edit2", "fold")} for depth in (5, 6, 7, 8, 12)}
    for j, group in enumerate(scenes.split(2)):
        ids = group.flatten(0, 2)
        _, zs = codec.vq.z_to_idx(codec.encode_z(ids), return_zhats=True)
        for depth, stages in report.items():
            torch.manual_seed(730000+j)
            z = zs[depth-1]
            for i in range(depth, 8):
                z = m.refine(model, codec, eos, z, i, "sample")
            raw = codec.decoder(z).argmax(-1)
            edit1, _ = editor.edit(raw, .60)
            edit2, _ = editor.edit(edit1, .60)
            for counts, out in zip(stages.values(), (raw, edit1, edit2, fold(edit2)), strict=True):
                counts.update(matches(out.reshape_as(group), group, span, eos))
        if j % 8 == 7:
            print((j+1)*16, report, flush=True)
    out = ts.ROOT/"results/tinystories/roles-cpu"
    out.mkdir(parents=True, exist_ok=True)
    ts.save(out/"transfers.json", report)


if __name__ == "__main__":
    main()

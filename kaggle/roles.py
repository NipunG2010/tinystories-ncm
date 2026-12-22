"""Counterbalance word order and transfer direction in fixed TinyStories windows."""
from itertools import combinations

import numpy as np
import torch
from torch.nn import functional as F

import tinystories as ts
from semantics import SWAP


FORMS = ("{a} gave the {item} to {b}.", "{a} handed the {item} to {b}.",
         "{b} got the {item} from {a}.", "{b} received the {item} from {a}.")
ITEMS = "toy ball book kite hat doll car box rock cup bag apple".split()
NAMES = sorted(SWAP)
SCENES = [(a, b, item) for a, b in combinations(NAMES, 2) for item in ITEMS]
TEST = np.random.default_rng(84017).choice(len(SCENES), 64, replace=False)
CONTEXT = (" It was a sunny day. Two friends were playing in the park. They sat down under"
           " a tree and opened a big bag. Inside there were many things to play with."
           " They wanted to share everything and have fun together.")
ENDING = (" The two friends smiled. They played together until the sun went down."
          " Then it was time to go back home. They put everything in the bag and walked"
          " along the little path. On the way they saw a bird in a tree. It was singing"
          " a very happy song. They stopped to listen for a while. They both liked the"
          " song very much. They hoped to come back to the park and play again soon.")


def transfers(bpe, count=64):
    """Each scene has four wordings in both directions. No padding or shifted suffix."""
    if not 1 <= count <= len(TEST):
        raise ValueError("Expected between 1 and 64 held-out scenes")
    before = bpe.encode(CONTEXT)
    end = bpe.encode(ENDING)
    rows = []
    for i in TEST[:count]:
        a, b, item = SCENES[i]
        for form in FORMS:
            for giver, recipient in ((a, b), (b, a)):
                event = bpe.encode(" " + form.format(a=giver, b=recipient, item=item))
                if len(event) != 7 or len(before) + len(event) + len(end) < ts.LENGTH:
                    raise ValueError("Expected aligned single-token names, verbs and items")
                rows.append((before + event + end)[:ts.LENGTH])
    return torch.tensor(rows).reshape(count, 4, 2, ts.LENGTH), (len(before), len(before)+5)


class RoleTargets:
    """Labels for real windows and auxiliary transfer examples. Zero means no name."""
    def __init__(self, bpe, device):
        name_ids = torch.zeros(len(bpe.vocab), dtype=torch.long)
        for k, name in enumerate(NAMES, 1):
            for prefix in (" ", ""):
                ids = bpe.encode(prefix+name)
                if len(ids) == 1:
                    name_ids[ids[0]] = k
        self.names = name_ids.to(device)
        self.boundary = torch.tensor([not bpe.decode([i])[:1].isalpha()
                                      for i in range(len(bpe.vocab))], device=device)
        # Hold out all test triples, in both directions, and both less common verbs.
        pieces = {s: bpe.encode(" "+s) for s in NAMES + ITEMS}
        events = []
        for i in np.setdiff1d(np.arange(len(SCENES)), TEST):
            a, b, item = SCENES[i]
            for giver, recipient in ((a, b), (b, a)):
                for reverse, verb, prep in ((False, "gave", "to"), (True, "got", "from")):
                    x, y = (recipient, giver) if reverse else (giver, recipient)
                    row = (pieces[x] + bpe.encode(" "+verb+" the") + pieces[item] +
                           bpe.encode(" "+prep) + pieces[y] + bpe.encode("."))
                    if len(row) != 7:
                        raise ValueError("Unexpected transfer tokenization")
                    events.append(row + [NAMES.index(giver)+1, NAMES.index(recipient)+1])
        self.events = torch.tensor(events, device=device)

    def mentions(self, tokens):
        names = self.names[tokens[:, :-1]] * self.boundary[tokens[:, 1:]]
        def first(values):
            return values.gather(1, values.ne(0).long().argmax(1, keepdim=True))
        a = first(names)
        b = first(names.masked_fill(names == a, 0))
        return torch.cat((a, b), 1)

    def batch(self, tokens, rng, auxiliary):
        # Synthetic rows supervise roles only. Never teach the generator to insert a
        # disconnected sentence into the middle of a passage.
        natural = len(tokens) - auxiliary
        if natural <= 0 or auxiliary <= 0:
            raise ValueError("Both real and synthetic examples are required")
        idx = rng.integers(len(self.events), size=auxiliary)
        rows = self.events[torch.as_tensor(idx, device=tokens.device)]
        offsets = rng.integers(8, 110, size=(auxiliary, 1))
        positions = torch.as_tensor(offsets + np.arange(7), device=tokens.device)
        mixed = tokens.clone()
        mixed[natural:].scatter_(1, positions, rows[:, :7])
        return mixed, self.mentions(tokens[:natural]), rows[:, 7:]


def retrieval(features):
    """Given one wording, which direction in a different wording is closer?"""
    n = len(features)
    x = F.normalize(features.float().reshape(n, 8, -1), dim=-1)
    sim = (x @ x.transpose(1, 2)).reshape(n, 4, 2, 4, 2)
    groups = {"same_order": [], "opposite_order": []}
    for i in range(4):
        for j in range(4):
            if i == j:
                continue
            group = "same_order" if i//2 == j//2 else "opposite_order"
            scores = sim[:, i, :, j, :]
            groups[group].append(scores.diagonal(dim1=1, dim2=2)
                                 - scores.flip(2).diagonal(dim1=1, dim2=2))
    result = {}
    for key, values in groups.items():
        margin = torch.stack(values, 1)
        wins, ties = (margin > 1e-6).sum().item(), (margin.abs() <= 1e-6).sum().item()
        result[key] = dict(wins=wins, ties=ties, total=margin.numel(),
                           accuracy=(wins + ties/2) / margin.numel(),
                           mean_margin=margin.mean().item())
    return result


@torch.inference_mode()
def geometry(codec, bpe, count=64):
    rows, positions = transfers(bpe, count)
    device = next(codec.parameters()).device
    depths = (1, 2, 3, 4, 5, 6, 8, 12)
    results = {d: [] for d in depths}
    for batch in rows.split(2):
        tokens = batch.flatten(0, 2).to(device)
        _, zs = codec.vq.z_to_idx(codec.encode_z(tokens), return_zhats=True)
        for d in depths:
            z = zs[d-1].reshape(len(batch), 4, 2, ts.LENGTH, -1)
            results[d].append(z[:, :, :, positions[0]:positions[1]+1].cpu())
    return dict(scenes=count, positions=positions, forms=FORMS, revisions=ts.REVISIONS,
                depths={str(d): retrieval(torch.cat(v)) for d, v in results.items()})


if __name__ == "__main__":
    torch.set_num_threads(4)
    _, _, codec, bpe, _ = ts.load_hierarchy("cpu", .5, 1.)
    report = geometry(codec, bpe)
    out = ts.ROOT/"results/tinystories/roles-cpu"
    out.mkdir(parents=True, exist_ok=True)
    ts.save(out/"geometry.json", report)
    print(report)

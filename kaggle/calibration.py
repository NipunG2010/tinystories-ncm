"""Match early concept frequencies to deduplicated TinyStories training windows."""
import hashlib

import numpy as np
import torch

import tinystories as ts
from coupling import split_sampler
from residual import training_data


WIDTHS = (1, 8, 16)
FIT, PROBE = 32768, 8192
DIRECT = "graph-direct-first2t100-fold"
REFINED = "graph-first2t125"
CONTROLS = {DIRECT: 1., REFINED: 1.25}
# Each treatment inherits all decoding settings from the corresponding control.
TREATMENTS = {
    ("graph-direct-" + label + "-fold" if control == DIRECT else "graph-" + label):
    (control, label)
    for control in CONTROLS
    for label in ("half", "full", "width8", "width16", "pooled")
}
CASES = [(12, "graph-original"), (6, "sncm-graph"), (6, "sncm-full-graph"),
         (8, "graph"), (8, "graph-direct-fold")]
CASES += [(8, mode) for mode in [*CONTROLS, *TREATMENTS]]


def seeds(worker):
    if worker not in (0, 1):
        raise ValueError("Expected two T4 workers")
    start = 17000 + 64*worker
    return list(range(start, start + 64))


def counts(codes):
    """One histogram per position, kept separate across VQ codebooks."""
    codes = codes.cpu()
    if codes.ndim != 2 or codes.size(1) != sum(WIDTHS) or codes.min() < 0 or codes.max() >= 4096:
        raise ValueError("Expected TinyStories codes at widths 1, 8, 16")
    shifted = codes.long() + torch.arange(codes.size(1))*4096
    return torch.bincount(shifted.flatten(), minlength=codes.size(1)*4096).view(-1, 4096)


def correction(real, generated, label):
    """Bound density ratios and shrink rare and unseen codes towards zero adjustment."""
    if real.shape != generated.shape or not torch.equal(real.sum(1), generated.sum(1)):
        raise ValueError("Calibration requires equal-size samples")
    if label not in ("half", "full", "width8", "width16", "pooled"):
        raise ValueError(label)
    result = {}
    for width, p, q in zip(WIDTHS, real.split(WIDTHS), generated.split(WIDTHS), strict=True):
        if width == 1 or (label.startswith("width") and label != f"width{width}"):
            continue
        if label == "pooled":
            p, q = p.sum(0, keepdim=True), q.sum(0, keepdim=True)
        bias = ((p.float() + 2)/(q.float() + 2)).log().clamp(-1.5, 1.5)
        result[width] = bias * (.5 if label == "half" else 1.)
    return result


def diagnostics(reference, observed):
    """Equal-count, unsmoothed Jensen-Shannon divergence in bits, averaged over slots."""
    def entropy(p):
        return -(p * p.clamp_min(1e-30).log2()).sum(1)

    result = {}
    for width, a, b in zip(WIDTHS, reference.split(WIDTHS), observed.split(WIDTHS), strict=True):
        if not torch.equal(a.sum(1), b.sum(1)):
            raise ValueError("Probe lengths differ")
        p, q = [x.double()/x.sum(1, keepdim=True) for x in (a, b)]
        js = entropy((p+q)/2) - (entropy(p)+entropy(q))/2
        result[str(width)] = dict(js_bits=js.mean().item(), entropy_bits=entropy(q).mean().item(),
                                  top1_mass=q.amax(1).mean().item())
    return result


@torch.no_grad()
def draw(model, coupler, eos, count, seed, temp, bias=None):
    """Sample only the first three levels using the same path as the full decoder."""
    device = next(model.parameters()).device
    previous = model.schedule, model.pair_sampler
    try:
        model.schedule = ts.level_temperatures(model.levels, .5, 1.)
        if temp is not None:
            model.schedule.update({8: temp, 16: temp})
        model.pair_sampler = split_sampler(coupler, .5, early_only=True, log_bias=bias)
        torch.manual_seed(seed)
        batches = []
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            for start in range(0, count, 64):
                initial = model.draw_initial(min(64, count-start))
                batches.append(model.generate(initial, torch.full_like(initial, eos),
                                              top_k=0, top_p=1., max_levels=3))
        return counts(torch.cat(batches))
    finally:
        model.schedule, model.pair_sampler = previous


@torch.no_grad()
def fit(out, model, codec, bpe, coupler):
    if tuple(model.levels[:3]) != WIDTHS:
        raise ValueError("Unexpected concept widths")
    device = next(model.parameters()).device
    stream, _, order = training_data(bpe.eos_token_id)
    starts = order[:FIT+2*PROBE]
    if len(np.unique(starts)) != FIT+2*PROBE:
        raise ValueError("Insufficient distinct training windows")
    batches = []
    for offset in range(0, len(starts), 64):
        ids = stream[starts[offset:offset+64, None] + np.arange(ts.LENGTH)]
        tokens = torch.tensor(ids.astype("int64"), device=device)
        codes = codec.vq.z_to_idx(codec.encode_z(tokens))
        batches.append(codes[:, :sum(WIDTHS)].contiguous().cpu())
    train, probe, other = torch.cat(batches).split([FIT, PROBE, PROBE])
    data = dict(train=counts(train), probe=counts(probe), other=counts(other))
    biases = {}
    for control, temp in CONTROLS.items():
        data["fit-"+control] = draw(model, coupler, bpe.eos_token_id, FIT, 610001, temp)
    for mode, (control, label) in TREATMENTS.items():
        bias = correction(data["train"], data["fit-"+control], label)
        biases[mode] = {width: x.to(device) for width, x in bias.items()}

    # Probes never determine bias, strength, or decoding settings.
    stats = {k: diagnostics(data["probe"], data[k]) for k in ("probe", "other")}
    for mode in ["ramp", *CONTROLS, *TREATMENTS]:
        control = TREATMENTS[mode][0] if mode in TREATMENTS else mode
        data[mode] = draw(model, coupler, bpe.eos_token_id, PROBE, 610002,
                          CONTROLS.get(control), biases.get(mode))
        if not torch.equal(data[mode][0], data["ramp"][0]):
            raise RuntimeError("Initial draws changed across conditions")
        stats[mode] = diagnostics(data["probe"], data[mode])
        print("Concept probe", mode, stats[mode], flush=True)
    np.savez_compressed(out/"counts.npz", **{k: v.numpy() for k, v in data.items()})
    ts.save(out/"concepts.json", dict(fit=FIT, probe=PROBE, stats=stats,
                                      starts_sha256=hashlib.sha256(starts.tobytes()).hexdigest()))
    return biases

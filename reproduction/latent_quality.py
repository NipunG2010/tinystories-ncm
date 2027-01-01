"""Descriptive FP16 replay against a 37-control calibration mixture. No new timing."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

import numpy as np

from main_table import mixture

ROOT = Path(__file__).resolve().parent
FIELDS = ("seconds", "GPT-2 loss", "Pythia loss", "Distinct-3 (%)", "repeat incidence (%)", "words")
SELECTOR = "latent_12"
WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")


def metrics(texts, ids):
    rows = []
    for group in ids:
        triples = set()
        total = affected = length = 0
        for i in group:
            words = WORD.findall(texts[i].lower())
            total += max(0,len(words)-2)
            triples.update(zip(words,words[1:],words[2:]))
            affected += any(a==b for a,b in zip(words,words[1:]))
            length += len(words)
        if not total or len(group)!=16:
            raise ValueError("Invalid batch")
        rows.append((len(triples),total,affected,length))
    return np.asarray(rows,dtype=np.int32)


def repeat_positions(text):
    """One-based endpoints of equal word pairs, including overlapping hits."""
    text = text.lower()
    words = list(WORD.finditer(text))
    hits, spaces = [], []
    for end, (left, right) in enumerate(zip(words, words[1:]), 2):
        if left[0] == right[0]:
            hits.append(end)
            if re.fullmatch(r"[ \t]+", text[left.end():right.start()]):
                spaces.append(end)
    return len(words), hits, spaces


def paired_counts(texts, selected, baseline):
    """Use both complete word counts to set one cap per paired draft."""
    if selected.shape != baseline.shape or selected.shape[1] != 16:
        raise ValueError("Invalid pair panel")
    result = np.zeros((len(selected), 2, 4), dtype=np.int32)
    for b, (sel, alt) in enumerate(zip(selected, baseline, strict=True)):
        for i, j in zip(sel, alt, strict=True):
            pair = repeat_positions(texts[i]), repeat_positions(texts[j])
            cap = min(pair[0][0], pair[1][0])
            for side, (_, hits, spaces) in enumerate(pair):
                n = sum(end <= cap for end in hits)
                result[b,side] += (n > 0 and hits[0] <= 5, n > 0,
                                   any(end <= cap for end in spaces), n)
    return result


def build(path, archive, output):
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!="f7856ab45026c904886189108ad6076384fe0b897323cd77479824e499c5b836":
            raise ValueError("Wrong private optimized archive")
    result = {}
    with zipfile.ZipFile(path) as z:
        for w in (0,1):
            base = f"worker{w}/test/"
            texts = [json.loads(line) for line in z.read(base+"texts.jsonl").splitlines()]
            np.testing.assert_array_equal(np.load(io.BytesIO(z.read(base+"table.npy"))),archive[f"test{w}"])
            with np.load(io.BytesIO(z.read(base+"measurements.npz")),allow_pickle=False) as data:
                np.testing.assert_array_equal(data["policies"],archive["names"])
                ids = data["indices"]
            mix = calibrate(archive,w)
            columns = {p:ids[:,archive["names"].tolist().index(p)] for p in (SELECTOR,*mix)}
            for p in (SELECTOR,*mix):
                result[f"{w}/{p}"] = metrics(texts,columns[p])
            for p in mix:
                result[f"paired/{w}/{p}"] = paired_counts(texts,columns[SELECTOR],columns[p])
    np.savez_compressed(output,**result)
    output.with_suffix(".sha256").write_text(hashlib.sha256(output.read_bytes()).hexdigest()+"  "+output.name+"\n")


def calibrate(archive,w):
    names = archive["names"].tolist()
    controls = [p for p in names if p.startswith(("random_","entropy_")) or "_" not in p]
    if len(controls)!=37:
        raise ValueError("Invalid untrained menu")
    return mixture(dict(zip(names[:56],archive[f"calibration{w}"].transpose(1,0,2),strict=True)),
                   SELECTOR,controls)


def evaluate(archive, counts, w):
    def values(p):
        rows = counts[f"{w}/{p}"]
        if rows.shape!=(1044,4) or rows.dtype!=np.int32:
            raise ValueError("Wrong count panel")
        unique,total,repeats,words = rows.T
        if (np.any(rows<0) or np.any(total<1) or np.any(unique>total) or np.any(repeats>16)
                or np.any(total>words) or np.any(words-total>32)):
            raise ValueError("Out-of-range count")
        panel = archive[f"test{w}"][:,archive["names"].tolist().index(p)]
        return np.column_stack((panel,100*unique/total,100*repeats/16,words/16))
    mix = calibrate(archive,w)
    print(("TinyStories","LM1B small")[w],mix)
    selected = values(SELECTOR)
    control = sum(weight*values(p) for p,weight in mix.items())
    diff = selected-control
    paired = np.zeros((len(diff), 2, 4))
    for p, weight in mix.items():
        raw = counts[f"paired/{w}/{p}"]
        if raw.shape != paired.shape or raw.dtype != np.int32 or np.any(raw < 0):
            raise ValueError("Invalid matched counts")
        early, affected, space, pairs = np.moveaxis(raw, -1, 0)
        full = np.column_stack([counts[f"{w}/{arm}"][:,2] for arm in (SELECTOR,p)])
        if (np.any(early > affected) or np.any(space > affected) or np.any(affected > full)
                or np.any(pairs < affected) or np.any((pairs > 0) != (affected > 0))):
            raise ValueError("Inconsistent matched counts")
        paired += weight*raw
    early, affected, space, pairs = (100*(paired[:,0]-paired[:,1])/16).T
    diff = np.column_stack((diff, affected, early, affected-early, diff[:,4]-affected, space, pairs))
    n = len(diff)
    rng = np.random.default_rng(2260000+w)
    draws = np.vstack([rng.multinomial(n,np.full(n,1/n),500)@diff/n for _ in range(20)])
    print("Time ratio",selected[:,0].mean()/control[:,0].mean())
    print("latent, mixture, latent minus mixture, paired 95%")
    for j,label in enumerate(FIELDS):
        print(label, *(f"{v:.6f}" for v in (selected[:,j].mean(),control[:,j].mean(),
              diff[:,j].mean(),*np.quantile(draws[:,j],[.025,.975]))))
    for j,label in enumerate(("matched incidence", "first by word five", "first later in matched span",
                              "first beyond matched span", "matched space/tab incidence",
                              "matched pairs per 100 passages"), len(FIELDS)):
        print(label, *(f"{v:.6f}" for v in (diff[:,j].mean(),*np.quantile(draws[:,j],[.025,.975]))))


def checked(path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=path.with_suffix(".sha256").read_text().split()[0]:
        raise ValueError("Checksum mismatch")
    return np.load(path,allow_pickle=False)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build",type=Path,help="Regenerate text-free counts from verified private ZIP")
    path = parser.parse_args().build
    output = ROOT/"latent_quality.npz"
    with checked(ROOT/"optimized.npz") as archive:
        if path:
            build(path,archive,output)
        with checked(output) as counts:
            for w in (0,1):
                evaluate(archive,counts,w)

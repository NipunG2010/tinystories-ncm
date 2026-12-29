"""Exercise the six-step audit with paired synthetic records, without TPU access."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import analyze_six_step as a


class SixAnalysis(unittest.TestCase):
    def test_paired_updates(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            prev = a.read(a.ts.ROOT/"results/tinystories/level-balance-v1/code/metrics.json")
            r = dict(paths=a.PATHS, seed=155000, init_seed=154000, hardware="TPU v5 lite",
                     params_each=4076863488, revisions=a.ts.REVISIONS,
                     source=dict(generator_parameters=88605707, codec_parameters=36434816,
                                 levels=[1, *a.WIDTHS], temperatures=[1.]*11, layers=12, width=768),
                     hashes=["a"*64, prev["parent_windows"][1], prev["test_sha256"]],
                     bf16_mae=dict(control=.01, recode=.01), batch=4, steps=65536,
                     weights=dict(control="b"*64, recode="c"*64), status="time_limit", history=[])
            for step in (0, 1, 5):
                row = dict(step=step, seconds=step, memory=[dict(peak_bytes_in_use=8, bytes_limit=10)]*8)
                for cell in a.CELLS:
                    row[cell.replace("-", "_")] = 1.
                    np.save(root/f"dev-{cell}-{step}.npy", np.ones((128, 11)))
                r["history"].append(row)
            np.save(root/"updates.npy", np.ones((5, 2, 2)))
            result = a.training(root, r, False)
            self.assertEqual(result["windows_each"], 20)
            self.assertEqual(result["peak_fraction_by_chip"], [.8]*8)
            np.save(root/"updates.npy", np.ones((4, 2, 2)))
            with self.assertRaises(AssertionError):
                a.training(root, r, False)

    def test_panel(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            panel = {}
            for path in a.PATHS:
                np.save(root/f"errors-{path}.npy", np.zeros(1024, dtype=int))
                for arm in (*a.ARMS, "released"):
                    values = np.ones((1024, 11))
                    if arm == "recode":
                        values[:, 1::2] = 2
                        values[:, 0] = 0
                        expected = 1-8/356 if path == "six" else 1+(284-8)/640
                    else:
                        expected = 1
                    panel[arm+"_"+path] = expected
                    np.save(root/f"panel-{arm}-{path}.npy", values)
            result = a.panel(root, dict(panel=panel))
            np.testing.assert_allclose(result["six"]["recode_minus_control"]["ci95"], -8/356)
            self.assertGreater(result["full"]["recode_minus_control"]["estimate"], 0)
            panel["recode_six"] = 1
            with self.assertRaises(AssertionError):
                a.panel(root, dict(panel=panel))

    def test_generation(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            times = []
            for i, seed in enumerate(a.SEEDS):
                for j in range(4):
                    arm, path = a.CELLS[(i+j)%4].split("-")
                    times.append(dict(seed=seed, arm=arm, path=path, seconds=1 if path == "six" else 2))
            a.ts.save(root/"times.json", times)
            text = "Cat cat saw the dog."
            rows = [dict(seed=s, index=i, root=i, native_tokens=6, eos=True, text=text)
                    for s in a.SEEDS for i in range(8)]
            for cell in a.CELLS:
                a.ts.save(root/(cell+".json"), rows)
            scores = {text: dict(gpt2=(10, 5), pythia=(6, 3))}
            result = a.generated_metrics(*a.generations(root), scores)
            self.assertEqual(result["cells"]["recode-six"]["repeats"], .25)
            diff = result["recode_six_minus_baseline"]["control-full"]
            self.assertEqual(diff["speed_ratio"]["ci95"], [2., 2.])
            self.assertEqual(diff["pythia"]["ci95"], [0., 0.])
            rows[-1]["root"] += 1
            a.ts.save(root/"recode-six.json", rows)
            with self.assertRaises(AssertionError):
                a.generations(root)


if __name__ == "__main__":
    unittest.main()

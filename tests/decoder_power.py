"""Planning sensitivity for independent three-reader panels. No response data."""
from math import sqrt

import numpy as np
from scipy.stats import nct, t


def panel_sd(pairs, same_story, same_reader):
    # Every vote shares a story with two votes, and a reader with pairs-1.
    # Maximal variance for a direction score in [0, 1] is 1/4.
    if pairs < 1 or min(same_story, same_reader) < 0 or same_story+same_reader > 1:
        raise ValueError("Invalid crossed random effects")
    return .5*sqrt((1+2*same_story+(pairs-1)*same_reader)/(3*pairs))


def power(panels, effect, sd):
    critical = t.ppf(.975, panels-1)
    shift = effect*np.sqrt(panels)/sd
    return nct.sf(critical, panels-1, shift)+nct.cdf(-critical, panels-1, shift)


if __name__ == "__main__":
    assert np.isclose(panel_sd(8, 1, 0), .5/sqrt(8))
    assert np.isclose(panel_sd(8, 0, 1), .5/sqrt(3))
    assert np.isclose(power(108, 0, .2), .05)
    panels = np.arange(3, 1001)
    print("pairs story_corr reader_corr gain min_panels readers_at_90pct_retention power_at_108")
    for pairs, story, reader in ((8, .25, .05), (8, .5, .05), (6, .5, .05),
                                 (8, .9, .1), (8, 1., 0.)):
        sd = panel_sd(pairs, story, reader)
        for effect in (.05, .075, .10):
            values = power(panels, effect, sd)
            required = int(panels[values >= .90][0])
            print(pairs, story, reader, effect, required, 3*((10*required+8)//9),
                  f"{power(108, effect, sd):.3f}")

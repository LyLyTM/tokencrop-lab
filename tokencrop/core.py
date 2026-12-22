"""Exact small-scale reconstruction of gradient-guided visual token
allocation (arXiv:2612.35462, abstract only).

Model
-----
The fine view is a G x G grid of cells (G=32, i.e. 1024 cells, matching
the discarded 1024-token view in the abstract).  A question is about a
square target patch of side ``s`` cells.  The answer may use ``T``
visual tokens, split into a global view (fraction ``f`` of T, spread
uniformly over the whole image) and one square crop of side ``c``
cells holding the remaining tokens.  Token *density* (tokens per cell)
is what resolves detail:

    global density = f*T / G^2
    crop density   = (1-f)*T / c^2      (inside the crop only)

The effective number of tokens landing on the target is

    overlap * (global + crop density) + (s^2 - overlap) * global

where ``overlap`` is the exact area of target inside the crop.  The
answer is correct iff that count reaches ``K`` tokens (the detail
threshold) and, for context questions, the global view alone has at
least ``context_tokens`` tokens (enough to see the whole scene layout).

Where the crop goes is decided by a *map* built on the fine view and
then discarded, exactly as in the abstract.  A map is summarised by the
scores of its candidate peaks: the target, each distractor patch, and
the strongest background-noise peak.  The crop is centred on the
argmax peak (ties broken toward the target, then distractors, then
noise -- generous to every map).  Different maps score the same scene
differently:

- gradient (choice log-odds |e . dJ/de|): score = contrast * relevance.
  The target is relevant (relevance 1); distractors are bright but
  irrelevant (relevance ``distractor_relevance`` << 1).
- attention: score = brightness.  Distractors are planted brighter
  than the target, so attention is fooled whenever one is present.
- entropy gradient ||dH/de||: score = uncertainty, high where the
  model is unsure -- similar-looking distractors score highest.
- center / random / oracle: no map.  Random is the exact expectation
  over all crop centres on a coarse grid; oracle centres on the target.

All accuracies are exact ``Fraction`` counts over an enumerated scene
population (target positions x scene parameters, with rational
weights).  Sampling is never used for headline numbers.

Cost model: processing n tokens costs ``n + n^2/256`` units (linear
encoder term + quadratic attention term).  A fine-map method pays
cost(1024) for the discarded view plus cost(T) for the answer; uniform
resize pays cost(T) only.
"""

from dataclasses import dataclass
from fractions import Fraction
from itertools import product

F = Fraction


@dataclass(frozen=True)
class Scene:
    """One enumerated scene.  Positions are cell coordinates of the
    target patch centre; distractors sit at fixed relative offsets."""

    G: int = 32                 # fine grid side (cells)
    s: Fraction = F(2)          # target patch side (cells)
    tx: Fraction = F(16)        # target centre x
    ty: Fraction = F(16)        # target centre y
    target_contrast: Fraction = F(1)
    target_brightness: Fraction = F(1)
    n_distractors: int = 1
    distractor_contrast: Fraction = F(1)
    distractor_brightness: Fraction = F(2)
    distractor_relevance: Fraction = F(1, 8)
    distractor_similarity: Fraction = F(3, 4)   # for entropy map
    noise_peak: Fraction = F(1, 4)              # strongest bg map score
    context_tokens: int = 0   # global tokens the question needs
    weight: Fraction = F(1)

    def distractor_centres(self):
        """Deterministic distractor positions, spread away from target."""
        spots = [(F(6), F(6)), (F(26), F(6)), (F(6), F(26)),
                 (F(26), F(26)), (F(16), F(5)), (F(5), F(16))]
        out = []
        if self.n_distractors == 0:
            return out
        for (x, y) in spots:
            if abs(x - self.tx) + abs(y - self.ty) >= 8:
                out.append((x, y))
            if len(out) == self.n_distractors:
                break
        return out


# ---------------------------------------------------------------- maps

def map_peaks(scene: Scene, kind: str):
    """Candidate peaks as (score, x, y, is_target), best-first order
    for tie-breaking: target, then distractors, then noise."""
    peaks = []
    if kind == "gradient":
        peaks.append((scene.target_contrast, scene.tx, scene.ty, True))
        dscore = scene.distractor_contrast * scene.distractor_relevance
    elif kind == "attention":
        peaks.append((scene.target_brightness, scene.tx, scene.ty, True))
        dscore = scene.distractor_brightness
    elif kind == "entropy":
        # uncertainty peaks on look-alikes; the true target is only
        # moderately uncertain once seen clearly
        peaks.append((F(1, 2), scene.tx, scene.ty, True))
        dscore = scene.distractor_similarity
    else:
        raise ValueError(kind)
    for (x, y) in scene.distractor_centres():
        peaks.append((dscore, x, y, False))
    # background noise peak at a fixed corner-ish spot
    peaks.append((scene.noise_peak, F(3), F(29), False))
    return peaks


def map_centre(scene: Scene, kind: str):
    peaks = map_peaks(scene, kind)
    best = max(range(len(peaks)), key=lambda i: (peaks[i][0], -i))
    _, x, y, is_target = peaks[best]
    return x, y, is_target


# ------------------------------------------------------------- geometry

def overlap_area(scene: Scene, cx: Fraction, cy: Fraction, c: Fraction):
    """Exact area of the target patch inside a crop square side c
    centred at (cx, cy), clipped to the image."""
    def inter(centre_t, centre_c):
        lo = max(centre_t - scene.s / 2, centre_c - c / 2, F(0))
        hi = min(centre_t + scene.s / 2, centre_c + c / 2, F(scene.G))
        return max(F(0), hi - lo)
    return inter(scene.tx, cx) * inter(scene.ty, cy)


def tokens_on_target(scene: Scene, T: int, f: Fraction, c: Fraction,
                     cx: Fraction, cy: Fraction):
    """Effective tokens resolving the target under split f, crop side c
    centred at (cx, cy).  f=1 is uniform resize (no crop)."""
    global_density = f * T / (scene.G * scene.G)
    if f == 1:
        return scene.s * scene.s * global_density
    crop_density = (1 - f) * T / (c * c)
    ov = overlap_area(scene, cx, cy, c)
    return ov * (global_density + crop_density) + \
        (scene.s * scene.s - ov) * global_density


def correct(scene: Scene, T: int, f: Fraction, c: Fraction,
            cx: Fraction, cy: Fraction, K: Fraction = F(2)):
    if f * T < scene.context_tokens:
        return False
    return tokens_on_target(scene, T, f, c, cx, cy) >= K


STRATEGIES = ("uniform", "gradient", "attention", "entropy",
              "center", "random", "oracle")


def scene_correct(scene: Scene, strategy: str, T: int,
                  f: Fraction = F(1, 2), c: Fraction = F(6),
                  K: Fraction = F(2)):
    """Fraction in {0, 1} except random, which is the exact expected
    accuracy over crop centres on a 4-cell grid."""
    if strategy == "uniform":
        return F(correct(scene, T, F(1), c, scene.tx, scene.ty,
                         K))
    if strategy == "oracle":
        cx, cy = scene.tx, scene.ty
    elif strategy == "center":
        cx = cy = F(scene.G, 2)
    elif strategy in ("gradient", "attention", "entropy"):
        cx, cy, _ = map_centre(scene, strategy)
    elif strategy == "random":
        centres = [F(v) for v in range(2, scene.G, 8)]
        hits = sum(correct(scene, T, f, c, cx, cy, K)
                   for cx, cy in product(centres, centres))
        return F(hits, len(centres) ** 2)
    else:
        raise ValueError(strategy)
    return F(correct(scene, T, f, c, cx, cy, K))


def accuracy(scenes, strategy: str, T: int, **kw):
    """Exact weighted accuracy over a scene population."""
    total = sum(sc.weight for sc in scenes)
    got = sum(sc.weight * scene_correct(sc, strategy, T, **kw)
              for sc in scenes)
    return got / total


# ---------------------------------------------------------- populations

def population(positions=(4, 12, 20, 28), **scene_kw):
    """Scenes with the target at every (x, y) in positions^2."""
    return [Scene(tx=F(x), ty=F(y), **scene_kw)
            for x, y in product(positions, positions)]


def mixed_population():
    """A V*-like mix: tiny targets, distractors that are sometimes
    absent/dim/dissimilar, three question types (detail / context /
    absence) with different global-token needs, varying contrast.
    Weights are rational shares."""
    scenes = []
    for s, w_s in ((F(1), F(1, 4)), (F(2), F(1, 2)), (F(3), F(1, 4))):
        for contrast, w_c in ((F(1), F(3, 4)), (F(1, 5), F(1, 4))):
            for ctx, w_q in ((0, F(1, 2)), (128, F(1, 4)),
                             (512, F(1, 4))):
                for nd, bright, sim, w_d in (
                        (0, F(2), F(3, 4), F(1, 4)),
                        (1, F(1, 2), F(1, 4), F(1, 4)),
                        (1, F(2), F(3, 4), F(1, 4)),
                        (2, F(2), F(3, 4), F(1, 4))):
                    for base in population():
                        scenes.append(Scene(
                            tx=base.tx, ty=base.ty, s=s,
                            target_contrast=contrast,
                            context_tokens=ctx, n_distractors=nd,
                            distractor_brightness=bright,
                            distractor_similarity=sim,
                            weight=w_s * w_c * w_q * w_d))
    return scenes


# ----------------------------------------------------------------- cost

def token_cost(n):
    """Analytic processing cost: linear + quadratic attention term."""
    return F(n) + F(n * n, 256)


def method_cost(strategy: str, T: int, fine: int = 1024):
    if strategy in ("gradient", "attention", "entropy"):
        return token_cost(fine) + token_cost(T)
    if strategy == "uniform":
        return token_cost(T)
    return token_cost(T)  # center/random/oracle need no fine view

"""8-table benchmark for tokencrop-lab.  All accuracies exact Fractions
over enumerated scene populations; printed as percentages."""
from fractions import Fraction as F

from tokencrop.core import (Scene, accuracy, correct, map_centre,
                            method_cost, mixed_population, population,
                            tokens_on_target, STRATEGIES)


def pct(x):
    return f"{100 * float(x):6.2f}%"


def table1():
    print("== 1. Accuracy vs token budget T (mixed population, split 1/2, crop side 6)")
    scenes = mixed_population()
    print("   T   " + "".join(f"{s:>10}" for s in STRATEGIES))
    for T in (64, 128, 256, 512, 1024, 2048):
        row = "".join(f"{pct(accuracy(scenes, s, T)):>10}"
                      for s in STRATEGIES)
        print(f"{T:5d}  {row}")


def table2():
    print("\n== 2. Split fraction f (global share) at T=256, gradient map")
    scenes = mixed_population()
    for f in (F(0), F(1, 4), F(3, 8), F(1, 2), F(5, 8), F(3, 4), F(1)):
        print(f"  f={str(f):>4}  gradient {pct(accuracy(scenes, 'gradient', 256, f=f))}"
              f"   oracle {pct(accuracy(scenes, 'oracle', 256, f=f))}")


def table3():
    print("\n== 3. Crop side c at T=256 (dilution vs coverage)")
    scenes = mixed_population()
    for c in (2, 3, 4, 6, 8, 10, 12, 16, 24, 32):
        print(f"  c={c:2d}  gradient {pct(accuracy(scenes, 'gradient', 256, c=F(c)))}"
              f"  random {pct(accuracy(scenes, 'random', 256, c=F(c)))}"
              f"  oracle {pct(accuracy(scenes, 'oracle', 256, c=F(c)))}")


def table4():
    print("\n== 4. When the image already fits: G=16 (256 cells), absence-heavy mix")
    fits = []
    for ctx, w in ((0, F(1, 2)), (128, F(1, 4)), (256, F(1, 4))):
        for x in (4, 12):
            for y in (4, 12):
                fits.append(Scene(G=16, tx=F(x), ty=F(y), s=F(2),
                                  context_tokens=ctx, weight=w))
    for T in (64, 128, 256, 512):
        print(f"  T={T:4d}  " + "  ".join(
            f"{s} {pct(accuracy(fits, s, T))}"
            for s in ("uniform", "gradient", "center", "random", "oracle")))


def table5():
    print("\n== 5. Target size s at T=256 (single bright distractor)")
    for s in (1, 2, 3, 4, 6, 8):
        pop = population(s=F(s))
        print(f"  s={s}  " + "  ".join(
            f"{k} {pct(accuracy(pop, k, 256))}"
            for k in ("uniform", "gradient", "attention", "oracle")))


def table6():
    print("\n== 6. Map failure cliffs at T=256")
    print("  target contrast (noise peak = 1/4):")
    for con in (F(1), F(1, 2), F(1, 4), F(1, 5), F(1, 10)):
        pop = population(target_contrast=con)
        print(f"    contrast={str(con):>5}  gradient {pct(accuracy(pop, 'gradient', 256))}")
    print("  distractor relevance (gradient score = contrast x relevance):")
    for rel in (F(1, 16), F(1, 8), F(1, 2), F(1), F(3, 2), F(2)):
        pop = population(distractor_relevance=rel)
        print(f"    relevance={str(rel):>5}  gradient {pct(accuracy(pop, 'gradient', 256))}")
    print("  brightness vs similarity decouple attention and entropy:")
    for bright, sim in ((F(2), F(1, 4)), (F(1, 2), F(3, 4)),
                        (F(2), F(3, 4)), (F(1, 2), F(1, 4))):
        pop = population(distractor_brightness=bright,
                         distractor_similarity=sim)
        print(f"    bright={str(bright):>4} sim={str(sim):>4}  "
              f"attention {pct(accuracy(pop, 'attention', 256))}  "
              f"entropy {pct(accuracy(pop, 'entropy', 256))}  "
              f"gradient {pct(accuracy(pop, 'gradient', 256))}")


def table7():
    print("\n== 7. Cost: placement under a token cap vs under a FLOP cap")
    scenes = mixed_population()
    for T in (128, 256, 512, 1024):
        print(f"  T={T:4d}  uniform acc {pct(accuracy(scenes, 'uniform', T))}"
              f" cost {float(method_cost('uniform', T)):8.0f}   "
              f"gradient acc {pct(accuracy(scenes, 'gradient', T))}"
              f" cost {float(method_cost('gradient', T)):8.0f}   "
              f"cost ratio {float(method_cost('gradient', T) / method_cost('uniform', T)):.2f}x")
    print("  (fine view = 1024 tokens, discarded; cost = n + n^2/256)")


def table8():
    print("\n== 8. Localisation error and two-target questions at T=256")
    print("  map peak offset d cells from target centre, by crop side:")
    pop = population(s=F(3))
    for c in (4, 6, 8, 12):
        row = []
        for d in (0, 1, 2, 3, 4, 6):
            hits = sum(correct(sc, 256, F(1, 2), F(c),
                               sc.tx + d, sc.ty) for sc in pop)
            row.append(f"d={d}:{pct(F(hits, len(pop)))}")
        print(f"    c={c:2d}  " + "  ".join(row))
    print("  two targets (both must resolve), second at mirror position:")
    for strat in ("uniform", "gradient", "oracle"):
        hits = F(0)
        for sc in pop:
            other = Scene(tx=F(sc.G) - sc.tx, ty=F(sc.G) - sc.ty, s=sc.s)
            if strat == "uniform":
                ok = (tokens_on_target(sc, 256, F(1), F(6), sc.tx, sc.ty) >= 2
                      and tokens_on_target(other, 256, F(1), F(6),
                                           other.tx, other.ty) >= 2)
            else:
                cx, cy = (sc.tx, sc.ty) if strat == "oracle" \
                    else map_centre(sc, strat)[:2]
                ok = (tokens_on_target(sc, 256, F(1, 2), F(6), cx, cy) >= 2
                      and tokens_on_target(other, 256, F(1, 2), F(6),
                                           cx, cy) >= 2)
            hits += ok
        print(f"    {strat:9s} {pct(hits / len(pop))}")


if __name__ == "__main__":
    for fn in (table1, table2, table3, table4,
               table5, table6, table7, table8):
        fn()

import unittest
from fractions import Fraction as F

from tokencrop.core import (Scene, accuracy, correct, map_centre,
                            method_cost, mixed_population, overlap_area,
                            population, scene_correct, token_cost,
                            tokens_on_target)


class TestGeometry(unittest.TestCase):
    def test_overlap_full_and_none(self):
        sc = Scene(tx=F(16), ty=F(16), s=F(2))
        self.assertEqual(overlap_area(sc, F(16), F(16), F(6)), F(4))
        self.assertEqual(overlap_area(sc, F(4), F(4), F(6)), F(0))

    def test_overlap_partial_exact(self):
        sc = Scene(tx=F(16), ty=F(16), s=F(2))
        # crop centre offset 3 in x, side 6: x-overlap = 1, y-overlap = 2
        self.assertEqual(overlap_area(sc, F(19), F(16), F(6)), F(2))

    def test_overlap_clipped_at_edge(self):
        sc = Scene(tx=F(1), ty=F(16), s=F(2))
        self.assertEqual(overlap_area(sc, F(1), F(16), F(6)), F(4))

    def test_uniform_tokens(self):
        sc = Scene(s=F(2))
        # density 256/1024 = 1/4, area 4 -> exactly 1 token
        self.assertEqual(tokens_on_target(sc, 256, F(1), F(6),
                                          sc.tx, sc.ty), F(1))

    def test_crop_density(self):
        sc = Scene(tx=F(16), ty=F(16), s=F(2))
        # global 128/1024=1/8, crop 128/36=32/9, area 4
        got = tokens_on_target(sc, 256, F(1, 2), F(6), F(16), F(16))
        self.assertEqual(got, 4 * (F(1, 8) + F(32, 9)))


class TestMaps(unittest.TestCase):
    def test_gradient_ignores_bright_irrelevant(self):
        sc = Scene(tx=F(20), ty=F(20))
        x, y, is_target = map_centre(sc, "gradient")
        self.assertTrue(is_target)
        self.assertEqual((x, y), (F(20), F(20)))

    def test_attention_fooled_by_brightness(self):
        sc = Scene(tx=F(20), ty=F(20))
        _, _, is_target = map_centre(sc, "attention")
        self.assertFalse(is_target)

    def test_entropy_fooled_by_lookalike(self):
        sc = Scene(tx=F(20), ty=F(20))
        _, _, is_target = map_centre(sc, "entropy")
        self.assertFalse(is_target)

    def test_gradient_noise_cliff(self):
        # contrast below the noise peak 1/4: peak leaves the target
        sc = Scene(tx=F(20), ty=F(20), target_contrast=F(1, 5))
        _, _, is_target = map_centre(sc, "gradient")
        self.assertFalse(is_target)

    def test_no_distractor_attention_finds_target(self):
        sc = Scene(tx=F(20), ty=F(20), n_distractors=0)
        _, _, is_target = map_centre(sc, "attention")
        self.assertTrue(is_target)


class TestAccuracy(unittest.TestCase):
    def test_gradient_beats_attention_and_uniform_at_256(self):
        scenes = mixed_population()
        g = accuracy(scenes, "gradient", 256)
        a = accuracy(scenes, "attention", 256)
        u = accuracy(scenes, "uniform", 256)
        self.assertGreater(g, a)
        self.assertGreater(a, u)

    def test_uniform_wins_when_budget_huge(self):
        scenes = mixed_population()
        self.assertGreater(accuracy(scenes, "uniform", 2048),
                           accuracy(scenes, "gradient", 2048))

    def test_oracle_bounds_everyone(self):
        scenes = mixed_population()
        o = accuracy(scenes, "oracle", 256)
        for strat in ("gradient", "attention", "entropy", "center",
                      "random", "uniform"):
            self.assertGreaterEqual(o, accuracy(scenes, strat, 256))

    def test_split_half_beats_extremes(self):
        scenes = mixed_population()
        half = accuracy(scenes, "gradient", 256, f=F(1, 2))
        self.assertGreater(half, accuracy(scenes, "gradient", 256, f=F(0)))
        self.assertGreater(half, accuracy(scenes, "gradient", 256, f=F(1)))

    def test_crop_too_big_dilutes(self):
        scenes = mixed_population()
        self.assertGreater(accuracy(scenes, "gradient", 256, c=F(6)),
                           accuracy(scenes, "gradient", 256, c=F(24)))

    def test_context_question_needs_global_tokens(self):
        sc = Scene(context_tokens=512)
        self.assertFalse(correct(sc, 256, F(1, 2), F(6), sc.tx, sc.ty))
        self.assertTrue(correct(sc, 2048, F(1, 2), F(6), sc.tx, sc.ty))

    def test_random_is_exact_fraction(self):
        sc = Scene()
        r = scene_correct(sc, "random", 256)
        self.assertIsInstance(r, F)
        self.assertTrue(F(0) <= r <= F(1))

    def test_image_fits_crop_hurts(self):
        fits = []
        for ctx, w in ((0, F(1, 2)), (128, F(1, 4)), (256, F(1, 4))):
            for x in (4, 12):
                for y in (4, 12):
                    fits.append(Scene(G=16, tx=F(x), ty=F(y), s=F(2),
                                      context_tokens=ctx, weight=w))
        self.assertGreater(accuracy(fits, "uniform", 256),
                           accuracy(fits, "gradient", 256))
        self.assertEqual(accuracy(fits, "gradient", 256),
                         accuracy(fits, "center", 256))

    def test_weights_normalise(self):
        scenes = mixed_population()
        self.assertEqual(sum(sc.weight for sc in scenes), F(16))


class TestCost(unittest.TestCase):
    def test_cost_ratio_at_256(self):
        ratio = method_cost("gradient", 256) / method_cost("uniform", 256)
        self.assertEqual(ratio, F(11))

    def test_fine_view_dominates(self):
        self.assertGreater(token_cost(1024), 4 * token_cost(256))

    def test_uniform_cost_is_answer_only(self):
        self.assertEqual(method_cost("uniform", 256), token_cost(256))


if __name__ == "__main__":
    unittest.main()

import unittest

from relational_relabeling import draws
from relational_relabeling.errors import RelabelError

POOL = ["lion", "tiger", "bear", "wolf", "fox"]


class KeyedShuffleTest(unittest.TestCase):
    # Golden values, cross-checked against the archive's original functions.
    def test_golden(self):
        self.assertEqual(draws.keyed_shuffle(POOL, "k"), ["bear", "wolf", "fox", "tiger", "lion"])
        self.assertEqual(
            draws.choose_labels(POOL, 3, relation_slug="toy", role_seed=0), ["bear", "lion", "fox"]
        )
        self.assertEqual(
            draws.class_bijection([7, 3, 11], ["lion", "tiger", "bear"], relation_slug="toy", repeat=2),
            {3: "bear", 7: "tiger", 11: "lion"},
        )

    def test_keys_are_the_archive_keys(self):
        self.assertEqual(draws.subset_key("company_hq", 0), "animals|company_hq|0")
        self.assertEqual(draws.bijection_key("company_hq", 2), "bijection|company_hq|2")
        self.assertEqual(draws.relabel_key("company_hq", 2), "relabel|company_hq|2")

    def test_input_order_does_not_matter(self):
        self.assertEqual(draws.keyed_shuffle(POOL, "k"), draws.keyed_shuffle(POOL[::-1], "k"))

    def test_permutation_and_key_dependence(self):
        a = draws.keyed_shuffle(POOL, "k1")
        self.assertEqual(sorted(a), sorted(POOL))
        self.assertNotEqual(a, draws.keyed_shuffle(POOL, "k2"))


class ChooseLabelsTest(unittest.TestCase):
    def test_prefix_property(self):
        small = draws.choose_labels(POOL, 2, relation_slug="r", role_seed=0)
        big = draws.choose_labels(POOL, 4, relation_slug="r", role_seed=0)
        self.assertEqual(big[:2], small)

    def test_refusals(self):
        with self.assertRaises(RelabelError):
            draws.choose_labels(POOL, 6, relation_slug="r", role_seed=0)
        with self.assertRaises(RelabelError):
            draws.choose_labels(POOL, -1, relation_slug="r", role_seed=0)
        with self.assertRaises(RelabelError):
            draws.choose_labels(POOL + ["fox"], 2, relation_slug="r", role_seed=0)
        with self.assertRaises(RelabelError):
            draws.choose_labels(POOL, 2, relation_slug="r", role_seed=True)
        self.assertTrue(issubclass(RelabelError, ValueError))


class ClassBijectionTest(unittest.TestCase):
    def test_sorted_ids_and_any_repeat(self):
        subset = ["a", "b", "c"]
        for repeat in (0, 1, 2, 7, 123):
            m = draws.class_bijection([30, 10, 20], subset, relation_slug="r", repeat=repeat)
            self.assertEqual(list(m), [10, 20, 30])
            self.assertEqual(sorted(m.values()), subset)
            self.assertEqual(
                list(m.values()),
                draws.keyed_shuffle(subset, f"bijection|r|{repeat}"),
            )

    def test_refusals(self):
        for kwargs in ({"repeat": -1}, {"repeat": 1.0}, {"repeat": False}):
            with self.assertRaises(RelabelError):
                draws.class_bijection([1, 2], ["a", "b"], relation_slug="r", **kwargs)
        with self.assertRaises(RelabelError):
            draws.class_bijection([1, 2, 3], ["a", "b"], relation_slug="r", repeat=0)
        with self.assertRaises(RelabelError):
            draws.class_bijection([1, 1], ["a", "b"], relation_slug="r", repeat=0)
        with self.assertRaises(RelabelError):
            draws.class_bijection(["x", "y"], ["a", "b"], relation_slug="r", repeat=0)


class RelabelMappingTest(unittest.TestCase):
    MAPPING = {"x": "lion", "y": "tiger", "z": "bear"}

    def test_golden_and_pool_preserved(self):
        m = draws.relabel_mapping(self.MAPPING, relation_slug="toy", seed=5)
        self.assertEqual(m, {"x": "bear", "y": "tiger", "z": "lion"})
        self.assertEqual(sorted(m.values()), sorted(self.MAPPING.values()))

    def test_independent_of_order_and_pairing(self):
        other = {"z": "tiger", "x": "bear", "y": "lion"}
        for seed in range(5):
            self.assertEqual(
                draws.relabel_mapping(self.MAPPING, relation_slug="toy", seed=seed),
                draws.relabel_mapping(other, relation_slug="toy", seed=seed),
            )

    def test_seeds_differ(self):
        maps = {
            tuple(draws.relabel_mapping(self.MAPPING, relation_slug="toy", seed=s).values())
            for s in range(20)
        }
        self.assertGreater(len(maps), 1)

    def test_refusals(self):
        with self.assertRaises(RelabelError):
            draws.relabel_mapping({"x": "a", "y": "a"}, relation_slug="r", seed=0)
        with self.assertRaises(RelabelError):
            draws.relabel_mapping(self.MAPPING, relation_slug="r", seed=-3)


if __name__ == "__main__":
    unittest.main()

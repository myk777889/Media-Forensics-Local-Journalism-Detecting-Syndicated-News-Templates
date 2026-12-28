"""Tests for the masking, feature, scraper and end-to-end pipeline code.

Run from the project root:

    python -m unittest discover -s tests -v
"""

import tempfile
import unittest
from pathlib import Path

import joblib

from src import detect_network as dn
from src.features import stylometric_features
from src.preprocess import extract_pos_skeleton, mask_entities_and_numbers as mask
from src.scraper import build_news_rss_url, extract_text_from_html


class MaskingTests(unittest.TestCase):
    def test_numbers_and_percentages_are_masked(self):
        self.assertEqual(mask("Prices rose 18% in 2027."), "Prices rose [NUM] percent in [NUM].")

    def test_person_after_title_is_masked_and_title_kept(self):
        self.assertEqual(
            mask("Commissioner Ravi Kumar said the plan stalled."),
            "Commissioner [PER] said the plan stalled.",
        )

    def test_title_after_abbreviation_is_detected(self):
        self.assertEqual(mask("Mr. Ravi Kumar spoke."), "Mr. [PER] spoke.")

    def test_outlet_name_is_an_organisation(self):
        self.assertEqual(mask("Hyderabad Metro Daily staff reported this."),
                         "[ORG] staff reported this.")

    def test_location_detected_from_preposition_or_cue_word(self):
        self.assertEqual(mask("Repairs began in Kochi last week."),
                         "Repairs began in [LOC] last week.")
        self.assertTrue(mask("Kochi residents waited.").startswith("[LOC] residents"))

    def test_sentence_opening_function_words_are_kept(self):
        self.assertEqual(mask("Local officials said the drain is blocked."),
                         "Local officials said the drain is blocked.")

    def test_quoted_sentence_start_is_not_an_entity(self):
        self.assertTrue(mask("'The pipeline is dry,' she said.").startswith("'The pipeline"))

    def test_same_template_with_swapped_slots_masks_identically(self):
        a = "Hyderabad residents face delays as 18% of drains remain blocked, Commissioner Ravi Kumar said."
        b = "Pune residents face delays as 24% of drains remain blocked, Commissioner Sunita Rao said."
        self.assertEqual(mask(a), mask(b))


class SkeletonTests(unittest.TestCase):
    def test_synonym_swap_keeps_the_skeleton(self):
        # "rose" and "climbed" are different words with the same grammatical role.
        self.assertEqual(extract_pos_skeleton("Prices rose sharply."),
                         extract_pos_skeleton("Prices climbed sharply."))

    def test_skeleton_contains_only_tags_and_punctuation(self):
        skeleton = extract_pos_skeleton("Commissioner Ravi Kumar said 18% of drains are blocked.")
        self.assertNotIn("Ravi", skeleton)
        self.assertIn("CD", skeleton)


class StylometryTests(unittest.TestCase):
    def test_sentence_length_mean_and_variance(self):
        feats = stylometric_features("Short one. Another short one.")
        self.assertAlmostEqual(feats["avg_sentence_len"], 2.5)
        self.assertAlmostEqual(feats["sentence_len_var"], 0.25)

    def test_empty_text_returns_zeros(self):
        self.assertEqual(set(stylometric_features("").values()), {0.0})


class ScraperTests(unittest.TestCase):
    def test_article_body_kept_and_navigation_dropped(self):
        html = """
        <html><body>
          <nav><p>Home News Sports Login Subscribe now today</p></nav>
          <script>var x = "not an article paragraph here at all ok";</script>
          <article>
            <p>The council met on Monday to review drainage complaints across the city.</p>
            <p>Officials said repairs would begin once contracts were signed.</p>
            <p>Short.</p>
          </article>
        </body></html>
        """
        text = extract_text_from_html(html)
        self.assertIn("council met on Monday", text)
        self.assertIn("repairs would begin", text)
        self.assertNotIn("Subscribe", text)
        self.assertNotIn("Short.", text)

    def test_rss_url_encodes_query(self):
        url = build_news_rss_url("municipal civic road water India")
        self.assertIn("q=municipal+civic+road+water+India", url)


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = dn.load_articles()
        cls.bundle, cls.pairs = dn.fit_full(cls.df)

    def test_dataset_has_expected_shape(self):
        self.assertEqual(len(self.df), 24)
        self.assertEqual(int((self.df["family"] != "authentic").sum()), 12)

    def test_same_network_pairs_are_identical_after_masking(self):
        same = self.pairs[(self.pairs.family_a == self.pairs.family_b)
                          & (self.pairs.family_a != "authentic")]
        self.assertGreater(len(same), 0)
        self.assertTrue((same["masked_sim"] > 0.999).all())

    def test_masking_raises_similarity_for_templates(self):
        same = self.pairs[(self.pairs.family_a == self.pairs.family_b)
                          & (self.pairs.family_a != "authentic")]
        self.assertGreater(same["masked_sim"].mean(), same["raw_sim"].mean())

    def test_detected_clusters_match_template_families(self):
        clusters = dn.find_clusters(self.df["article_id"].tolist(), self.pairs)
        found = sorted(sorted(self.df.set_index("article_id").loc[c, "family"].unique().tolist())
                       for c in clusters)
        self.assertEqual(found, [["template_A"], ["template_B"]])
        self.assertEqual(sum(len(c) for c in clusters), 12)

    def test_saved_bundle_scores_identically(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bundle.joblib"
            joblib.dump(self.bundle, path)
            reloaded = joblib.load(path)
        subset = self.df.iloc[:8].reset_index(drop=True)
        original = dn.score_articles(subset, self.bundle)["probability"].to_numpy()
        again = dn.score_articles(subset, reloaded)["probability"].to_numpy()
        self.assertTrue((original == again).all())


if __name__ == "__main__":
    unittest.main()

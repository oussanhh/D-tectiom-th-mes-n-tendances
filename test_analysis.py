import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import (
    assign_domain,
    clean_article_text,
    cv_coherence,
    detect_emerging_topics,
    document_tokens,
    flag_recurrent_episodes,
    load_corpus,
    make_vectorizer,
    monthly_topic_shares,
    npmi_coherence,
    pairwise_stability,
    representative_documents,
    reproduced_episodes,
)


class AnalysisTests(unittest.TestCase):
    def test_load_corpus_accepts_required_columns_without_optional_columns(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            corpus_path = Path(temporary_directory) / "corpus.csv"
            pd.DataFrame(
                {
                    "date": ["2024-01-01", "2024-02-01"],
                    "text": [
                        "Un texte de presse assez long pour rester dans le corpus.",
                        "Un autre article suffisamment long pour cette validation.",
                    ],
                }
            ).to_csv(corpus_path, index=False)

            corpus = load_corpus(corpus_path, min_documents=2)

        self.assertEqual(len(corpus), 2)
        self.assertNotIn("title", corpus.columns)
        self.assertNotIn("source", corpus.columns)

    def test_monthly_shares_preserve_empty_calendar_months(self):
        dates = pd.to_datetime(["2024-01-03", "2024-03-03"], utc=True)

        shares = monthly_topic_shares(dates, [0, 0])

        february = shares.loc[shares["month"] == "2024-02"].iloc[0]
        self.assertEqual(february["total"], 0)
        self.assertEqual(february["share"], 0)

    def test_emergence_requires_threshold_and_consecutive_growth(self):
        shares = pd.DataFrame(
            {
                "month": ["2024-01", "2024-02", "2024-03", "2024-04", "2024-05"],
                "topic": [1, 1, 1, 1, 1],
                "share": [0.01, 0.01, 0.01, 0.05, 0.06],
            }
        )

        emerging = detect_emerging_topics(shares)

        self.assertEqual(emerging["first_emerging_month"].tolist(), ["2024-04"])

    def test_topic_absent_before_growth_can_be_detected(self):
        shares = pd.DataFrame(
            {
                "month": ["2024-01", "2024-02", "2024-03", "2024-04", "2024-05"],
                "topic": [2, 2, 2, 2, 2],
                "share": [0.0, 0.0, 0.0, 0.04, 0.06],
            }
        )

        emerging = detect_emerging_topics(shares)

        self.assertEqual(emerging["first_emerging_month"].tolist(), ["2024-04"])

    def test_pairwise_stability_is_perfect_for_equivalent_labelings(self):
        stability = pairwise_stability([[0, 0, 1, 1], [1, 1, 0, 0]])

        self.assertEqual(len(stability), 1)
        self.assertAlmostEqual(stability.iloc[0]["adjusted_rand_index"], 1.0)

    def test_vectorizer_splits_elisions_and_removes_stop_words(self):
        vectorizer = make_vectorizer(min_df=1, max_df=1.0, ngram_range=(1, 1))
        vectorizer.fit(["L'entreprise d'Apple a annoncé une économie aux États-Unis en 2024."])

        vocabulary = set(vectorizer.get_feature_names_out())

        self.assertEqual(vocabulary, {"entreprise", "apple", "economie", "etats-unis"})

    def test_npmi_is_high_for_words_that_always_co_occur(self):
        texts = ["internet logiciel", "internet logiciel", "football match", "football match"]
        vectorizer = make_vectorizer(min_df=1, max_df=1.0, ngram_range=(1, 1))
        matrix = vectorizer.fit_transform(texts)

        together = npmi_coherence([["internet", "logiciel"]], vectorizer, matrix)
        apart = npmi_coherence([["internet", "football"]], vectorizer, matrix)

        self.assertAlmostEqual(together, 1.0)
        self.assertEqual(apart, -1.0)

    def test_min_count_blocks_growth_in_nearly_empty_months(self):
        shares = pd.DataFrame(
            {
                "month": ["2024-01", "2024-02", "2024-03", "2024-04", "2024-05"],
                "topic": [3, 3, 3, 3, 3],
                "count": [1, 1, 1, 1, 1],
                "share": [0.01, 0.01, 0.01, 0.5, 0.5],
            }
        )

        self.assertEqual(len(detect_emerging_topics(shares, min_count=3)), 0)
        self.assertEqual(len(detect_emerging_topics(shares, min_count=1)), 1)

    def test_all_episodes_are_reported_when_first_only_is_false(self):
        values = [0.0, 0.0, 0.0, 0.1, 0.1, 0.0, 0.0, 0.0, 0.1, 0.1]
        shares = pd.DataFrame(
            {
                "month": [f"2024-{month:02d}" for month in range(1, 11)],
                "topic": [4] * 10,
                "share": values,
            }
        )

        episodes = detect_emerging_topics(shares, first_only=False)

        self.assertEqual(episodes["first_emerging_month"].tolist(), ["2024-04", "2024-09"])

    def test_reproduced_episodes_matches_topics_through_shared_documents(self):
        months = ["2024-04", "2024-04", "2024-05", "2024-05", "2024-01"]
        reference_labels = [7, 7, 7, 7, 1]
        other_labels = [2, 2, 2, -1, 1]  # le thème 7 s'appelle 2 dans l'autre exécution
        reference = pd.DataFrame({"topic": [7], "first_emerging_month": ["2024-04"]})
        found = pd.DataFrame({"topic": [2], "first_emerging_month": ["2024-05"]})
        missed = pd.DataFrame({"topic": [2], "first_emerging_month": ["2024-09"]})

        self.assertTrue(
            reproduced_episodes(reference, reference_labels, other_labels, months, found).iloc[0]
        )
        self.assertFalse(
            reproduced_episodes(reference, reference_labels, other_labels, months, missed).iloc[0]
        )

    def test_recurrent_episode_is_flagged_when_same_rise_happened_a_year_before(self):
        episodes = pd.DataFrame({
            "topic": [0, 0, 5, 5],
            # thème 0 : reprise de saison en août 2020 puis en septembre 2021 (13 mois après)
            # thème 5 : deux alertes à 6 mois d'écart, ce n'est pas une saison
            "first_emerging_month": ["2020-08", "2021-09", "2022-02", "2022-08"],
        })

        flags = flag_recurrent_episodes(episodes)

        self.assertEqual(flags.tolist(), [False, True, False, False])

    def test_representative_documents_are_closest_to_topic_centre(self):
        embeddings = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.5, 0.5]])

        closest = representative_documents(embeddings, [0, 0, 0, 1], topic=0, n_documents=1)

        self.assertEqual(closest, [1])

    def test_clean_article_text_removes_html_and_css_artifacts(self):
        raw = '<div style="background: #a7d7f9; border: 1px solid">Résultats de la présidentielle</div>'

        self.assertEqual(clean_article_text(raw), "Résultats de la présidentielle")

    def test_vectorizer_filters_stop_words_and_numbers(self):
        vectorizer = make_vectorizer(min_df=1, max_df=1.0)
        vectorizer.fit(["Le ministre a annoncé 2024 réformes économiques importantes"])
        vocabulary = set(vectorizer.get_feature_names_out())

        self.assertIn("ministre", vocabulary)
        self.assertNotIn("2024", vocabulary)
        self.assertNotIn("le", vocabulary)

    def test_document_tokens_interleave_bigrams(self):
        vectorizer = make_vectorizer(min_df=1, max_df=1.0)

        tokens = document_tokens(["Le gouvernement français parle"], vectorizer)

        self.assertEqual(
            tokens,
            [["gouvernement", "gouvernement francais", "francais", "francais parle", "parle"]],
        )

    def test_cv_coherence_prefers_words_that_share_contexts(self):
        texts = (
            ["internet logiciel ordinateur"] * 20
            + ["football match stade"] * 20
            + ["internet football"] * 2
        )
        tokenized = document_tokens(texts, make_vectorizer(min_df=1, max_df=1.0, ngram_range=(1, 1)))

        good = cv_coherence([["internet", "logiciel", "ordinateur"]], tokenized)
        mixed = cv_coherence([["internet", "stade", "logiciel", "match"]], tokenized)

        self.assertGreater(good, mixed)

    def test_assign_domain_uses_lexicon_matches(self):
        self.assertEqual(
            assign_domain(["internet", "google", "football"]), "numérique & informatique"
        )
        self.assertEqual(assign_domain(["bourse", "euros", "match"]), "commerce & économie")
        self.assertEqual(assign_domain(["football", "match", "internet"]), "autre")


if __name__ == "__main__":
    unittest.main()

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from analysis import (
    detect_emerging_topics,
    load_corpus,
    monthly_topic_shares,
    pairwise_stability,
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


if __name__ == "__main__":
    unittest.main()

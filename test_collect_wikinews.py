import unittest
from datetime import date

from collect_wikinews import clean_wikitext, publication_date, row_from_page


class WikinewsCollectionTests(unittest.TestCase):
    def test_publication_date_reads_template_and_category_formats(self):
        self.assertEqual(
            publication_date("{{Date|1er décembre 2018}}", []),
            date(2018, 12, 1),
        )
        self.assertEqual(
            publication_date("", ["Catégorie:19 février 2024"]),
            date(2024, 2, 19),
        )

    def test_clean_wikitext_keeps_article_prose_and_drops_sources(self):
        wikitext = (
            "{{Date|19 novembre 2018}}\n"
            "Le {{w|commerce numérique}} progresse dans plusieurs régions. "
            "Les entreprises investissent dans de nouveaux services "
            "et de nouvelles technologies pour leurs clients.\n"
            "== Sources ==\n"
            "* {{source|titre=Article externe|url=https://example.com}}\n"
            "== Voir aussi ==\n"
            "* Un autre article"
        )

        text = clean_wikitext(wikitext)

        self.assertIn("commerce numérique", text)
        self.assertIn("Les entreprises investissent", text)
        self.assertNotIn("Article externe", text)
        self.assertNotIn("Un autre article", text)

    def test_row_uses_publication_date_and_date_specific_license(self):
        page = {
            "pageid": 123,
            "title": "Innovation numérique au Maroc",
            "categories": [
                {"title": "Catégorie:Article publié"},
                {"title": "Catégorie:2 janvier 2025"},
            ],
            "revisions": [
                {
                    "timestamp": "2025-01-03T10:00:00Z",
                    "slots": {
                        "main": {
                            "content": (
                                "{{Date|2 janvier 2025}}\n"
                                + "Un texte sur le numérique et le commerce. " * 20
                            )
                        }
                    },
                }
            ],
        }

        row = row_from_page(page)

        self.assertIsNotNone(row)
        self.assertEqual(row["date"], "2025-01-02")
        self.assertEqual(row["license"], "CC BY-SA 4.0")
        self.assertIn("/wiki/Innovation_num%C3%A9rique_au_Maroc", row["url"])

    def test_non_published_pages_are_excluded(self):
        page = {
            "pageid": 123,
            "title": "Brouillon",
            "categories": [{"title": "Catégorie:Informatique"}],
            "revisions": [],
        }

        self.assertIsNone(row_from_page(page))


if __name__ == "__main__":
    unittest.main()

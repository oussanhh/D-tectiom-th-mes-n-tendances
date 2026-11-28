"""Reusable analysis helpers for the French news topic-detection project."""

from __future__ import annotations

import unicodedata
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import adjusted_rand_score


FRENCH_STOP_WORDS = {
    "alors", "au", "aucun", "aussi", "autre", "avant", "avec", "avoir",
    "bon", "car", "ce", "cela", "ces", "ceux", "chaque", "ci", "comme",
    "comment", "dans", "de", "des", "du", "dedans", "dehors", "depuis",
    "devrait", "doit", "donc", "dos", "droite", "début", "elle", "elles",
    "en", "encore", "essai", "est", "et", "eu", "fait", "faites", "fois",
    "font", "force", "haut", "hors", "ici", "il", "ils", "je", "juste",
    "la", "le", "les", "leur", "là", "ma", "maintenant", "mais", "mes",
    "mine", "moins", "mon", "mot", "même", "ni", "nommés", "notre", "nous",
    "nouveaux", "ou", "où", "par", "parce", "parole", "pas", "personnes",
    "peut", "peu", "pièce", "plupart", "pour", "pourquoi", "quand", "que",
    "quel", "quelle", "quelles", "quels", "qui", "sa", "sans", "ses",
    "seulement", "si", "sien", "son", "sont", "sous", "soyez", "sujet",
    "sur", "ta", "tandis", "tellement", "tels", "tes", "ton", "tous",
    "tout", "trop", "très", "tu", "voient", "vont", "votre", "vous", "vu",
    "ça", "étaient", "état", "étions", "été", "être",
    "afin", "après", "article", "aujourd'hui", "celle", "celles", "celui",
    "certain", "certaines", "certains", "cet", "cette", "chez", "contre",
    "d", "elle-même", "eux", "fois", "leurs", "lui", "m", "me", "moi",
    "n", "ne", "non", "nos", "on", "ont", "oui", "p", "s", "sa", "se",
    "soi", "t", "te", "telle", "un", "une", "y",
}
NORMALIZED_FRENCH_STOP_WORDS = sorted(
    "".join(
        character
        for character in unicodedata.normalize("NFKD", word)
        if not unicodedata.combining(character)
    )
    for word in FRENCH_STOP_WORDS
)


def load_corpus(
    csv_path: str | Path,
    min_documents: int = 5000,
) -> pd.DataFrame:
    """Load and validate a CSV with at least `min_documents` dated French texts."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Corpus introuvable : {path}. Ajoutez le CSV validé par l'enseignant."
        )

    frame = pd.read_csv(path)
    required = {"date", "text"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(
            "Colonnes obligatoires absentes du corpus : " + ", ".join(sorted(missing))
        )

    selected_columns = ["date", "text"] + [
        column
        for column in ("title", "source", "url", "license", "page_id", "revision_timestamp")
        if column in frame.columns
    ]
    frame = frame.loc[:, selected_columns].copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce", utc=True)
    frame["text"] = frame["text"].astype("string").str.strip()
    frame = frame.dropna(subset=["date", "text"])
    frame = frame.loc[frame["text"].str.len() >= 40].copy()
    frame = frame.drop_duplicates(subset=["date", "text"]).reset_index(drop=True)

    if len(frame) < min_documents:
        raise ValueError(
            f"Le corpus contient {len(frame)} textes valides après nettoyage; "
            f"il en faut au moins {min_documents}."
        )
    return frame


def fit_lda(
    texts: Iterable[str],
    n_topics: int = 8,
    random_state: int = 42,
    min_df: int = 5,
    max_features: int = 1_000,
) -> tuple[CountVectorizer, Any, sparse.csr_matrix]:
    """Fit a reproducible Gensim LDA baseline on a bag-of-words representation."""
    vectorizer = CountVectorizer(
        lowercase=True,
        strip_accents="unicode",
        stop_words=NORMALIZED_FRENCH_STOP_WORDS,
        ngram_range=(1, 2),
        min_df=min_df,
        max_df=0.85,
        max_features=max_features,
        token_pattern=r"(?u)\b[\w'-]{2,}\b",
    )
    document_term = vectorizer.fit_transform(texts)
    if document_term.shape[1] < n_topics:
        raise ValueError(
            "Vocabulaire trop petit pour le nombre de thèmes demandé; "
            "réduisez min_df ou n_topics."
        )

    from gensim.models import LdaModel

    feature_names = vectorizer.get_feature_names_out()
    id2word = dict(enumerate(feature_names))
    matrix = document_term.tocsr()
    bow_corpus = [
        list(zip(matrix.indices[matrix.indptr[row]:matrix.indptr[row + 1]],
                 matrix.data[matrix.indptr[row]:matrix.indptr[row + 1]].astype(int)))
        for row in range(matrix.shape[0])
    ]
    model = LdaModel(
        corpus=bow_corpus,
        id2word=id2word,
        num_topics=n_topics,
        random_state=random_state,
        passes=5,
        iterations=30,
        eval_every=None,
        minimum_probability=0.0,
    )
    model.components_ = model.get_topics()
    return vectorizer, model, document_term


def top_words(
    components: np.ndarray,
    feature_names: np.ndarray,
    n_words: int = 10,
) -> list[list[str]]:
    """Return the highest-weight words for each topic."""
    return [
        feature_names[np.argsort(topic_weights)[-n_words:][::-1]].tolist()
        for topic_weights in components
    ]


def topic_diversity(topics: Iterable[Iterable[str]]) -> float:
    """Compute the proportion of unique words among all topic top-word lists."""
    words = [word for topic in topics for word in topic]
    return len(set(words)) / len(words) if words else 0.0


def npmi_coherence(
    topics: Iterable[Iterable[str]],
    vectorizer: CountVectorizer,
    document_term: sparse.spmatrix,
) -> float:
    """Compute mean NPMI of within-topic word pairs from document co-occurrence."""
    topic_lists = [list(topic) for topic in topics]
    vocabulary = vectorizer.vocabulary_
    n_documents = document_term.shape[0]
    if n_documents == 0:
        raise ValueError("Impossible de calculer la cohérence sur un corpus vide.")

    scores: list[float] = []
    binary = document_term.astype(bool).astype(np.int32)
    for words in topic_lists:
        indices = [vocabulary[word] for word in words if word in vocabulary]
        for left, right in combinations(indices, 2):
            left_docs = int(binary[:, left].sum())
            right_docs = int(binary[:, right].sum())
            both_docs = int(binary[:, left].multiply(binary[:, right]).sum())
            if not both_docs:
                scores.append(-1.0)
                continue
            p_left = left_docs / n_documents
            p_right = right_docs / n_documents
            p_both = both_docs / n_documents
            pmi = np.log(p_both / (p_left * p_right))
            scores.append(float(pmi / -np.log(p_both)) if p_both < 1 else 1.0)

    if not scores:
        raise ValueError("Aucun mot des thèmes n'est présent dans le vocabulaire évalué.")
    return float(np.mean(scores))


def monthly_topic_shares(
    dates: Iterable[pd.Timestamp],
    topic_ids: Iterable[int],
) -> pd.DataFrame:
    """Calculate each non-outlier topic's share of documents in each month."""
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(list(dates), utc=True),
            "topic": np.asarray(list(topic_ids), dtype=int),
        }
    )
    frame["month"] = frame["date"].dt.strftime("%Y-%m")
    all_months = pd.period_range(frame["date"].min(), frame["date"].max(), freq="M").astype(str)
    topic_ids = sorted(topic for topic in frame["topic"].unique() if topic != -1)
    if not topic_ids:
        return pd.DataFrame(columns=["month", "topic", "count", "total", "share"])

    totals = frame.groupby("month", observed=True).size().reindex(all_months, fill_value=0)
    counts = (
        frame.loc[frame["topic"] != -1]
        .groupby(["month", "topic"], observed=True)
        .size()
        .reindex(
            pd.MultiIndex.from_product([all_months, topic_ids], names=["month", "topic"]),
            fill_value=0,
        )
    )
    shares = counts.rename("count").to_frame()
    shares["total"] = shares.index.get_level_values("month").map(totals)
    shares = shares.reset_index()
    shares["share"] = np.divide(
        shares["count"],
        shares["total"],
        out=np.zeros(len(shares), dtype=float),
        where=shares["total"].to_numpy() != 0,
    )
    return shares.sort_values(["month", "topic"]).reset_index(drop=True)


def detect_emerging_topics(
    shares: pd.DataFrame,
    min_share: float = 0.03,
    growth_ratio: float = 1.5,
    consecutive_months: int = 2,
    baseline_months: int = 3,
) -> pd.DataFrame:
    """Flag topics whose share grows against a trailing baseline for consecutive months.

    A topic is flagged only when its share exceeds `min_share` and is at least
    `growth_ratio` times its mean share over the preceding `baseline_months`,
    for `consecutive_months` consecutive observations.
    """
    required = {"month", "topic", "share"}
    missing = required.difference(shares.columns)
    if missing:
        raise ValueError("Colonnes absentes pour la détection : " + ", ".join(sorted(missing)))
    if min_share <= 0 or growth_ratio <= 1 or consecutive_months < 1 or baseline_months < 1:
        raise ValueError("Les seuils de détection doivent être positifs et cohérents.")

    all_months = sorted(shares["month"].astype(str).unique())
    wide = (
        shares.pivot_table(index="month", columns="topic", values="share", fill_value=0)
        .reindex(all_months, fill_value=0)
    )
    findings: list[dict[str, object]] = []

    for topic in wide.columns:
        values = wide[topic].to_numpy(dtype=float)
        for index in range(baseline_months, len(all_months) - consecutive_months + 1):
            baseline = values[index - baseline_months:index].mean()
            period = values[index:index + consecutive_months]
            meets_growth = (
                np.all(period >= min_share)
                if baseline == 0
                else np.all(period >= growth_ratio * baseline)
            )
            if np.all(period >= min_share) and meets_growth:
                findings.append(
                    {
                        "topic": topic,
                        "first_emerging_month": all_months[index],
                        "baseline_share": baseline,
                        "peak_share": float(period.max()),
                        "growth_ratio": float(period.max() / baseline) if baseline else pd.NA,
                    }
                )
                break

    return pd.DataFrame(findings).sort_values(
        "first_emerging_month", ignore_index=True
    ) if findings else pd.DataFrame(
        columns=["topic", "first_emerging_month", "baseline_share", "peak_share", "growth_ratio"]
    )


def pairwise_stability(label_runs: Iterable[Iterable[int]]) -> pd.DataFrame:
    """Compare clustering runs with pairwise adjusted Rand indices."""
    runs = [np.asarray(labels) for labels in label_runs]
    if len(runs) < 2:
        raise ValueError("Il faut au moins deux exécutions pour mesurer la stabilité.")
    if len({len(run) for run in runs}) != 1:
        raise ValueError("Les exécutions doivent porter sur les mêmes documents.")
    return pd.DataFrame(
        [
            {
                "run_a": left_index,
                "run_b": right_index,
                "adjusted_rand_index": adjusted_rand_score(left, right),
            }
            for (left_index, left), (right_index, right) in combinations(enumerate(runs), 2)
        ]
    )


def human_evaluation_sheet(
    topics: Iterable[Iterable[str]],
    topic_ids: Iterable[int] | None = None,
    limit: int = 30,
) -> pd.DataFrame:
    """Prepare a blank human review sheet for up to 30 topics."""
    topic_lists = list(topics)[:limit]
    ids = list(topic_ids)[:limit] if topic_ids is not None else list(range(len(topic_lists)))
    if len(ids) != len(topic_lists):
        raise ValueError("Le nombre d'identifiants doit correspondre aux thèmes fournis.")
    return pd.DataFrame(
        {
            "topic_id": ids,
            "top_words": [", ".join(words) for words in topic_lists],
            "human_label": "",
            "clarity_1_to_5": pd.Series([pd.NA] * len(topic_lists), dtype="Int64"),
            "reviewer_notes": "",
        }
    )

"""Fonctions réutilisables pour le projet « Thèmes et tendances émergentes ».

Le notebook appelle ces fonctions pour que chaque étape soit courte, lisible et
testée (voir ``test_analysis.py``). Les étapes sont :

1. charger et valider le corpus daté ;
2. transformer les textes en sac de mots (même prétraitement pour tous les modèles) ;
3. entraîner la base de référence LDA ;
4. évaluer les thèmes (cohérence NPMI, diversité, grille humaine) ;
5. suivre la part de chaque thème dans le temps et détecter les hausses ;
6. mesurer la stabilité entre plusieurs exécutions (ARI).
"""

from __future__ import annotations

import re
import unicodedata
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import adjusted_rand_score


def strip_accents(word: str) -> str:
    """Retirer les accents (« économie » -> « economie »), comme le vectoriseur."""
    return "".join(
        character
        for character in unicodedata.normalize("NFKD", word)
        if not unicodedata.combining(character)
    )


# Mots vides : mots très fréquents qui ne portent pas de thème (articles,
# pronoms, auxiliaires, prépositions...). Ils sont retirés avant la modélisation.
FRENCH_STOP_WORDS = set(
    """
    a à ai aie aient aies ait alors as au aucun aucune aujourd aussi autre autres
    aux avaient avais avait avant avec avez aviez avions avoir avons ayant bien
    bon c ça car ce ceci cela celle celles celui cependant certain certaine
    certaines certains ces cet cette ceux chacun chaque chez ci comme comment d
    dans de dedans dehors déjà depuis des dès devant devait devrait devraient
    doit doivent donc dont du durant elle elles en encore entre es est et été
    étaient étais était étant être eu eux fait faire fais faisait faites fois
    font hors hui ici il ils j je jusqu jusque l la là le les leur leurs lors
    lorsque lui m ma mais me même mêmes mes moi moins mon n ne ni non nos notre
    nous on ont ou où par parce parmi pas pendant peu peut peuvent pourrait
    plus plusieurs pour pourquoi qu quand que quel quelle quelles quels qui quoi
    s sa sans se sera seraient serait seront ses si sien soi son sont sous soyez
    sur t ta tandis te tel telle telles tels tes toi ton tous tout toute toutes
    très trop tu un une uns vers via voici voilà vos votre vous y afin ainsi
    après autour aupres auprès cas celui-ci celle-ci elle-même lui-même
    également notamment enfin environ presque puis seulement souvent surtout
    tant toujours tard tôt car ceux-ci quelque quelques personne rien
    oui o p ci-dessus ci-dessous etc
    """.split()
)

# Mots génériques du genre « dépêche de presse » : verbes de discours, dates,
# nombres écrits en lettres. Ils apparaissent dans presque tous les thèmes et
# rendraient les thèmes moins lisibles.
NEWS_STOP_WORDS = set(
    """
    selon déclaré déclare annoncé annonce indiqué indique expliqué explique
    affirmé affirme précisé précise ajouté ajoute estimé estime souligné
    rappelé rappelle dit dire déclaration annoncée
    lundi mardi mercredi jeudi vendredi samedi dimanche
    janvier février mars avril mai juin juillet août septembre octobre novembre
    décembre
    jour jours semaine semaines mois an ans année années heure heures minutes
    hier demain soir matin depuis début fin dernier dernière derniers dernières
    premier première premiers premières nouveau nouvelle nouveaux nouvelles
    grand grande grands grandes deux trois quatre cinq six sept huit neuf dix
    cent cents mille fois part partie lieu cours suite face fait faits ailleurs
    ceux nombre nombreux nombreuses autres plupart propos aussi alors
    wikinews article articles source sources lire voir photo image
    """.split()
)

FRENCH_STOP_WORDS |= NEWS_STOP_WORDS
NORMALIZED_FRENCH_STOP_WORDS = sorted({strip_accents(word) for word in FRENCH_STOP_WORDS})

# Un « mot » = au moins 2 lettres, éventuellement composé avec des traits
# d'union (« etats-unis »). Les chiffres et les apostrophes ne font pas partie
# des mots : « l'entreprise » donne « entreprise ».
TOKEN_PATTERN = r"(?u)\b[^\W\d_]{2,}(?:-[^\W\d_]{2,})*\b"

# Lexiques (sans accents) pour repérer les thèmes liés à la question de
# recherche. Un thème est rattaché à un domaine si plusieurs de ses mots-clés
# figurent dans le lexique ; la vérification finale reste humaine.
DOMAIN_LEXICONS: dict[str, set[str]] = {
    "numérique & informatique": {
        "internet", "informatique", "logiciel", "logiciels", "numerique",
        "ordinateur", "ordinateurs", "google", "microsoft", "apple", "facebook",
        "twitter", "web", "site", "sites", "reseau", "reseaux", "telephone",
        "mobile", "iphone", "ipad", "android", "technologie", "technologies",
        "donnees", "piratage", "pirate", "pirates", "hacker", "hackers", "linux",
        "wikipedia", "wikimedia", "intelligence artificielle", "robot", "robots",
        "smartphone", "smartphones", "cyber", "cyberattaque", "virus",
        "telechargement", "hadopi", "libre", "open", "source", "utilisateurs",
        "internautes", "en ligne", "electronique", "jeu video", "jeux video",
        "console", "nintendo", "sony", "samsung", "amazon", "youtube", "yahoo",
        "telecom", "telecommunications", "operateur", "operateurs", "satellite",
        "numeriques", "logiciel libre", "navigateur", "firefox", "mozilla",
        "windows", "processeur", "puce", "puces", "ia", "chatgpt", "bitcoin",
        "blockchain", "crypto", "cryptomonnaie", "fibre", "haut debit", "wifi",
    },
    "commerce & économie": {
        "commerce", "commercial", "commerciale", "marche", "marches", "bourse",
        "economie", "economique", "economiques", "euros", "dollars", "euro",
        "dollar", "vente", "ventes", "prix", "croissance", "banque", "banques",
        "bancaire", "consommateurs", "consommation", "chiffre affaires",
        "entreprise", "entreprises", "societe", "groupe", "milliards",
        "millions", "emploi", "emplois", "chomage", "salaries", "crise",
        "exportations", "importations", "industrie", "industriel", "usine",
        "investissement", "investissements", "financier", "financiere",
        "finances", "dette", "budget", "fiscal", "impots", "taxe", "taxes",
        "inflation", "petrole", "baril", "action", "actions", "actionnaires",
        "rachat", "fusion", "pdg", "benefice", "benefices", "pertes",
        "faillite", "client", "clients", "produits", "production", "magasin",
        "magasins", "distribution", "constructeur", "automobile", "airbus",
        "boeing", "compagnie", "fmi", "omc", "libre-echange", "accord commercial",
    },
}


_HTML_TAG_RE = re.compile(r"</?[a-zA-Z][^>]*>")
_HTML_ATTRIBUTE_RE = re.compile(
    r"\b(?:style|class|colspan|rowspan|width|height|align|valign|bgcolor|border|"
    r"cellpadding|cellspacing)\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s|>]+)",
    re.IGNORECASE,
)
_CSS_PROPERTY_RE = re.compile(
    r"\b(?:background(?:-color)?|color|border(?:-color)?|padding|margin|font-size|"
    r"text-align)\s*:\s*[^;\"]+;?",
    re.IGNORECASE,
)
_HEX_COLOR_RE = re.compile(r"#[0-9a-f]{3,6}\b", re.IGNORECASE)
_WIKI_RESIDUE_RE = re.compile(r"\[\[|\]\]|\{\{|\}\}|\|\||!!")
_WHITESPACE_RE = re.compile(r"\s+")


def clean_article_text(text: str) -> str:
    """Filet de sécurité : retirer les résidus HTML/CSS/wiki restés dans un texte.

    La collecte retire déjà les tableaux ; cette fonction traite les quelques
    balises ou attributs isolés qui auraient échappé au nettoyage.
    """
    cleaned = _HTML_TAG_RE.sub(" ", str(text))
    cleaned = _HTML_ATTRIBUTE_RE.sub(" ", cleaned)
    cleaned = _CSS_PROPERTY_RE.sub(" ", cleaned)
    cleaned = _HEX_COLOR_RE.sub(" ", cleaned)
    cleaned = _WIKI_RESIDUE_RE.sub(" ", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def load_corpus(
    csv_path: str | Path,
    min_documents: int = 5000,
) -> pd.DataFrame:
    """Charger le CSV et garder les textes datés, non vides et non dupliqués."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Corpus introuvable : {path}. Lancez collect_wikinews.py pour le créer."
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


def make_vectorizer(
    min_df: int | float = 5,
    max_df: int | float = 0.85,
    max_features: int | None = None,
    ngram_range: tuple[int, int] = (1, 2),
    vocabulary: Iterable[str] | None = None,
) -> CountVectorizer:
    """Créer le vectoriseur « sac de mots » commun à LDA, BERTopic et l'évaluation.

    Minuscules, accents retirés, mots vides retirés, unigrammes et bigrammes.
    Utiliser le même prétraitement partout rend les scores comparables.
    """
    return CountVectorizer(
        lowercase=True,
        strip_accents="unicode",
        stop_words=NORMALIZED_FRENCH_STOP_WORDS,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        max_features=max_features,
        token_pattern=TOKEN_PATTERN,
        vocabulary=None if vocabulary is None else sorted(set(vocabulary)),
    )


def to_bow_corpus(document_term: sparse.spmatrix) -> list[list[tuple[int, int]]]:
    """Convertir une matrice documents x mots en liste (id_mot, compte) pour Gensim."""
    matrix = sparse.csr_matrix(document_term)
    return [
        list(zip(matrix.indices[matrix.indptr[row]:matrix.indptr[row + 1]].tolist(),
                 matrix.data[matrix.indptr[row]:matrix.indptr[row + 1]].astype(int).tolist()))
        for row in range(matrix.shape[0])
    ]


def fit_lda(
    texts: Iterable[str],
    n_topics: int = 20,
    random_state: int = 42,
    min_df: int = 5,
    max_features: int | None = 5_000,
    passes: int = 5,
    iterations: int = 50,
    vectorizer: CountVectorizer | None = None,
    document_term: sparse.spmatrix | None = None,
) -> tuple[CountVectorizer, Any, sparse.csr_matrix]:
    """Entraîner la base de référence LDA (Gensim) sur un sac de mots.

    On peut passer un ``vectorizer`` et une ``document_term`` déjà calculés pour
    éviter de refaire le prétraitement lors des expériences de sensibilité.
    """
    if vectorizer is None or document_term is None:
        vectorizer = make_vectorizer(min_df=min_df, max_features=max_features)
        document_term = vectorizer.fit_transform(texts)
    document_term = sparse.csr_matrix(document_term)
    if document_term.shape[1] < n_topics:
        raise ValueError(
            "Vocabulaire trop petit pour le nombre de thèmes demandé; "
            "réduisez min_df ou n_topics."
        )

    from gensim.models import LdaModel

    feature_names = vectorizer.get_feature_names_out()
    model = LdaModel(
        corpus=to_bow_corpus(document_term),
        id2word=dict(enumerate(feature_names)),
        num_topics=n_topics,
        random_state=random_state,
        passes=passes,
        iterations=iterations,
        alpha="auto",
        eta="auto",
        eval_every=None,
        minimum_probability=0.0,
    )
    model.components_ = model.get_topics()
    return vectorizer, model, document_term


def lda_document_topics(
    model: Any,
    document_term: sparse.spmatrix,
    chunk_size: int = 2_000,
) -> np.ndarray:
    """Matrice documents x thèmes (proportions, lignes de somme 1) d'un LDA Gensim."""
    bow_corpus = to_bow_corpus(document_term)
    parts = []
    for start in range(0, len(bow_corpus), chunk_size):
        gamma, _ = model.inference(bow_corpus[start:start + chunk_size])
        parts.append(gamma / gamma.sum(axis=1, keepdims=True))
    return np.vstack(parts)


def representative_documents(
    embeddings: np.ndarray,
    labels: Iterable[int],
    topic: int,
    n_documents: int = 3,
) -> list[int]:
    """Indices des documents les plus proches du centre (moyenne) d'un thème."""
    labels = np.asarray(list(labels))
    members = np.flatnonzero(labels == topic)
    if members.size == 0:
        return []
    centroid = embeddings[members].mean(axis=0)
    norms = np.linalg.norm(embeddings[members], axis=1) * np.linalg.norm(centroid)
    similarity = embeddings[members] @ centroid / np.where(norms == 0, 1, norms)
    return members[np.argsort(similarity)[::-1][:n_documents]].tolist()


def top_words(
    components: np.ndarray,
    feature_names: np.ndarray,
    n_words: int = 10,
) -> list[list[str]]:
    """Retourner les mots de plus fort poids de chaque thème."""
    return [
        feature_names[np.argsort(topic_weights)[-n_words:][::-1]].tolist()
        for topic_weights in components
    ]


def topic_diversity(topics: Iterable[Iterable[str]]) -> float:
    """Proportion de mots uniques parmi les mots-clés de tous les thèmes (0 à 1).

    1 = aucun mot partagé entre thèmes ; une valeur basse signale des thèmes
    redondants.
    """
    words = [word for topic in topics for word in topic]
    return len(set(words)) / len(words) if words else 0.0


def npmi_per_topic(
    topics: Iterable[Iterable[str]],
    vectorizer: CountVectorizer,
    document_term: sparse.spmatrix,
) -> list[float]:
    """Cohérence NPMI de chaque thème, calculée par co-occurrence dans les documents.

    Pour deux mots w1, w2 d'un même thème :
    NPMI = log(P(w1, w2) / (P(w1) P(w2))) / -log(P(w1, w2)), entre -1 et 1.
    1 = les mots apparaissent toujours ensemble, 0 = indépendants,
    -1 = jamais ensemble. Le score d'un thème est la moyenne sur ses paires.
    """
    vocabulary = vectorizer.vocabulary_
    n_documents = document_term.shape[0]
    if n_documents == 0:
        raise ValueError("Impossible de calculer la cohérence sur un corpus vide.")

    binary = sparse.csc_matrix(document_term, dtype=np.float64)
    binary.data[:] = 1.0
    document_frequency = np.asarray(binary.sum(axis=0)).ravel()

    scores: list[float] = []
    for words in topics:
        indices = [vocabulary[word] for word in words if word in vocabulary]
        pair_scores: list[float] = []
        for left, right in combinations(indices, 2):
            both_docs = binary[:, left].multiply(binary[:, right]).sum()
            if not both_docs:
                pair_scores.append(-1.0)
                continue
            p_left = document_frequency[left] / n_documents
            p_right = document_frequency[right] / n_documents
            p_both = both_docs / n_documents
            if p_both >= 1:
                pair_scores.append(1.0)
                continue
            pmi = np.log(p_both / (p_left * p_right))
            pair_scores.append(float(pmi / -np.log(p_both)))
        scores.append(float(np.mean(pair_scores)) if pair_scores else float("nan"))
    if all(np.isnan(score) for score in scores):
        raise ValueError("Aucun mot des thèmes n'est présent dans le vocabulaire évalué.")
    return scores


def npmi_coherence(
    topics: Iterable[Iterable[str]],
    vectorizer: CountVectorizer,
    document_term: sparse.spmatrix,
) -> float:
    """Moyenne des cohérences NPMI des thèmes (voir ``npmi_per_topic``)."""
    return float(np.nanmean(npmi_per_topic(topics, vectorizer, document_term)))


def document_tokens(
    texts: Iterable[str],
    vectorizer: CountVectorizer,
) -> list[list[str]]:
    """Découper les textes avec le prétraitement du vectoriseur, pour C_v.

    Les bigrammes sont intercalés à leur place (« premier », « premier ministre »,
    « ministre »…) afin que la fenêtre glissante de C_v reste locale.
    """
    preprocess = vectorizer.build_preprocessor()
    tokenize = vectorizer.build_tokenizer()
    stop_words = set(vectorizer.get_stop_words() or [])
    use_bigrams = vectorizer.ngram_range[1] >= 2
    tokenized: list[list[str]] = []
    for text in texts:
        tokens = [token for token in tokenize(preprocess(text)) if token not in stop_words]
        sequence: list[str] = []
        for index, token in enumerate(tokens):
            sequence.append(token)
            if use_bigrams and index + 1 < len(tokens):
                sequence.append(f"{token} {tokens[index + 1]}")
        tokenized.append(sequence)
    return tokenized


def cv_coherence(
    topics: Iterable[Iterable[str]],
    tokenized_texts: list[list[str]],
    dictionary: Any | None = None,
    per_topic: bool = False,
) -> float | list[float]:
    """Cohérence C_v (Röder et al., 2015) calculée avec Gensim.

    C_v regarde si les mots d'un thème apparaissent dans les mêmes fenêtres de
    texte (fenêtre glissante de 110 mots), puis compare les profils de
    co-occurrence des mots par similarité cosinus. Valeur entre 0 et 1 ; plus
    c'est haut, plus les mots du thème « vont ensemble ».
    """
    from gensim.corpora import Dictionary
    from gensim.models import CoherenceModel

    if dictionary is None:
        dictionary = Dictionary(tokenized_texts)
    valid_topics = [
        [word for word in topic if word in dictionary.token2id] for topic in topics
    ]
    kept = [index for index, topic in enumerate(valid_topics) if len(topic) >= 2]
    if not kept:
        raise ValueError("Aucun thème valide pour calculer la cohérence C_v.")
    model = CoherenceModel(
        topics=[valid_topics[index] for index in kept],
        texts=tokenized_texts,
        dictionary=dictionary,
        coherence="c_v",
        processes=1,
    )
    scores = [float("nan")] * len(valid_topics)
    for index, score in zip(kept, model.get_coherence_per_topic()):
        scores[index] = float(score)
    return scores if per_topic else float(np.nanmean(scores))


def monthly_topic_shares(
    dates: Iterable[pd.Timestamp],
    topic_ids: Iterable[int],
) -> pd.DataFrame:
    """Part de chaque thème (hors -1) dans les documents de chaque mois.

    ``share`` = nombre de documents du thème dans le mois / nombre total de
    documents du mois. Les mois sans document sont gardés (part 0) pour ne pas
    créer de faux voisins dans la série temporelle.
    """
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(list(dates), utc=True),
            "topic": np.asarray(list(topic_ids), dtype=int),
        }
    )
    frame["month"] = frame["date"].dt.strftime("%Y-%m")
    all_months = pd.period_range(
        frame["date"].min().strftime("%Y-%m"),
        frame["date"].max().strftime("%Y-%m"),
        freq="M",
    ).astype(str)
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
    min_count: int = 0,
    first_only: bool = True,
) -> pd.DataFrame:
    """Signaler les thèmes dont la part augmente nettement par rapport au passé récent.

    Règle (vérifiée pendant ``consecutive_months`` mois consécutifs) :
      * part du mois >= ``min_share`` ;
      * part du mois >= ``growth_ratio`` x moyenne des ``baseline_months`` mois
        précédents (si cette moyenne vaut 0, le seuil ``min_share`` suffit) ;
      * nombre de documents du thème dans le mois >= ``min_count`` (évite les
        fausses hausses dans les mois où il y a très peu d'articles).

    ``first_only=True`` garde la première émergence de chaque thème ;
    ``first_only=False`` garde chaque épisode (un thème peut ré-émerger).
    """
    required = {"month", "topic", "share"}
    if min_count > 0:
        required.add("count")
    missing = required.difference(shares.columns)
    if missing:
        raise ValueError("Colonnes absentes pour la détection : " + ", ".join(sorted(missing)))
    if (
        min_share <= 0
        or growth_ratio <= 1
        or consecutive_months < 1
        or baseline_months < 1
        or min_count < 0
    ):
        raise ValueError("Les seuils de détection doivent être positifs et cohérents.")

    all_months = sorted(shares["month"].astype(str).unique())
    wide = (
        shares.pivot_table(index="month", columns="topic", values="share", fill_value=0)
        .reindex(all_months, fill_value=0)
    )
    if min_count > 0:
        wide_counts = (
            shares.pivot_table(index="month", columns="topic", values="count", fill_value=0)
            .reindex(all_months, fill_value=0)
        )
    findings: list[dict[str, object]] = []

    for topic in wide.columns:
        values = wide[topic].to_numpy(dtype=float)
        counts = wide_counts[topic].to_numpy(dtype=float) if min_count > 0 else None
        index = baseline_months
        while index <= len(all_months) - consecutive_months:
            baseline = values[index - baseline_months:index].mean()
            period = values[index:index + consecutive_months]
            meets_growth = baseline == 0 or np.all(period >= growth_ratio * baseline)
            meets_volume = counts is None or np.all(
                counts[index:index + consecutive_months] >= min_count
            )
            if np.all(period >= min_share) and meets_growth and meets_volume:
                findings.append(
                    {
                        "topic": topic,
                        "first_emerging_month": all_months[index],
                        "baseline_share": baseline,
                        "peak_share": float(period.max()),
                        "growth_ratio": float(period.max() / baseline) if baseline else pd.NA,
                    }
                )
                if first_only:
                    break
                # Avancer jusqu'à la fin de l'épisode pour ne pas le compter deux fois.
                index += consecutive_months
                while index < len(all_months) and values[index] >= min_share:
                    index += 1
                index = max(index, baseline_months)
                continue
            index += 1

    columns = ["topic", "first_emerging_month", "baseline_share", "peak_share", "growth_ratio"]
    if not findings:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(findings, columns=columns).sort_values(
        ["first_emerging_month", "topic"], ignore_index=True
    )


def flag_recurrent_episodes(
    episodes: pd.DataFrame,
    lag_months: int = 12,
    window: int = 1,
) -> pd.Series:
    """Marquer les alertes « saisonnières » : la même émergence a eu lieu un an plus tôt.

    Une alerte (thème k, mois m) est dite récurrente si le même thème k avait déjà
    déclenché une alerte entre m-12-window et m-12+window mois. Exemple : la reprise
    du championnat de football chaque mois d'août. Seul le passé est utilisé, donc
    le filtre peut fonctionner en temps réel.
    """
    starts = {
        topic: [pd.Period(month, freq="M") for month in group["first_emerging_month"]]
        for topic, group in episodes.groupby("topic")
    }
    flags = []
    for episode in episodes.itertuples(index=False):
        start = pd.Period(episode.first_emerging_month, freq="M")
        flags.append(any(
            abs((start - previous).n - lag_months) <= window
            for previous in starts.get(episode.topic, [])
            if previous < start
        ))
    return pd.Series(flags, index=episodes.index, dtype=bool)


def pairwise_stability(label_runs: Iterable[Iterable[int]]) -> pd.DataFrame:
    """Comparer des partitions (plusieurs exécutions) avec l'indice de Rand ajusté.

    ARI = 1 : partitions identiques (même si les numéros de thèmes changent) ;
    ARI ≈ 0 : accord pas meilleur que le hasard.
    """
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


def reproduced_episodes(
    reference_episodes: pd.DataFrame,
    reference_labels: Iterable[int],
    other_labels: Iterable[int],
    document_months: Iterable[str],
    other_episodes: pd.DataFrame,
    consecutive_months: int = 2,
    tolerance_months: int = 1,
) -> pd.Series:
    """Vérifier si chaque épisode émergent est retrouvé dans une autre exécution.

    Les numéros de thèmes changent d'une exécution à l'autre ; on relie donc les
    thèmes par leurs documents. Pour un épisode (thème t, mois m), on prend les
    articles de t pendant l'épisode, on cherche le thème majoritaire de ces
    mêmes articles dans l'autre exécution, puis on regarde si ce thème y est
    aussi détecté comme émergent à ``tolerance_months`` mois près.
    """
    reference_labels = np.asarray(list(reference_labels))
    other_labels = np.asarray(list(other_labels))
    months = pd.PeriodIndex(list(document_months), freq="M")
    other_starts = {
        int(topic): [pd.Period(month, freq="M") for month in group["first_emerging_month"]]
        for topic, group in other_episodes.groupby("topic")
    }
    reproduced = []
    for episode in reference_episodes.itertuples(index=False):
        start = pd.Period(episode.first_emerging_month, freq="M")
        window = (months >= start) & (months <= start + (consecutive_months - 1))
        matched = other_labels[(reference_labels == episode.topic) & window]
        matched = matched[matched != -1]
        if matched.size == 0:
            reproduced.append(False)
            continue
        other_topic = int(pd.Series(matched).mode().iloc[0])
        reproduced.append(
            any(
                abs((other_start - start).n) <= tolerance_months
                for other_start in other_starts.get(other_topic, [])
            )
        )
    return pd.Series(reproduced, index=reference_episodes.index, dtype=bool)


def domain_matches(
    words: Iterable[str],
    lexicons: Mapping[str, set[str]] = DOMAIN_LEXICONS,
) -> dict[str, list[str]]:
    """Pour chaque domaine, la liste des mots-clés du thème présents dans son lexique."""
    word_list = [strip_accents(word.lower()) for word in words]
    return {
        domain: [word for word in word_list if word in lexicon]
        for domain, lexicon in lexicons.items()
    }


def assign_domain(
    words: Iterable[str],
    min_matches: int = 2,
    lexicons: Mapping[str, set[str]] = DOMAIN_LEXICONS,
) -> str:
    """Domaine le plus représenté dans les mots du thème, ou « autre »."""
    matches = domain_matches(words, lexicons)
    best_domain, best_words = max(matches.items(), key=lambda item: len(item[1]))
    return best_domain if len(best_words) >= min_matches else "autre"


def human_evaluation_sheet(
    topics: Iterable[Iterable[str]],
    topic_ids: Iterable[int] | None = None,
    limit: int = 30,
    model_name: str | None = None,
    examples: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Préparer une grille d'évaluation humaine vierge (au plus ``limit`` thèmes)."""
    topic_lists = list(topics)[:limit]
    ids = list(topic_ids)[:limit] if topic_ids is not None else list(range(len(topic_lists)))
    if len(ids) != len(topic_lists):
        raise ValueError("Le nombre d'identifiants doit correspondre aux thèmes fournis.")
    sheet = pd.DataFrame(
        {
            "topic_id": ids,
            "top_words": [", ".join(words) for words in topic_lists],
            "human_label": "",
            "clarity_1_to_5": pd.Series([pd.NA] * len(topic_lists), dtype="Int64"),
            "reviewer_notes": "",
        }
    )
    if model_name is not None:
        sheet.insert(0, "model", model_name)
    if examples is not None:
        example_list = list(examples)[:limit]
        if len(example_list) != len(topic_lists):
            raise ValueError("Il faut un exemple par thème.")
        sheet.insert(sheet.columns.get_loc("top_words") + 1, "example_titles", example_list)
    return sheet

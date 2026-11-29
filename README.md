# Sujet 4 — Détection de thèmes et de tendances émergentes

Projet de TALN (EMSI Rabat, 5e année IA & Science des Données) — **Abdellah Elmir, Soufiane Kelmous**.

Sans étiquettes, le système regroupe ≈ 6 900 articles datés de **Wikinews en français** (2012–2025) par thème,
nomme les thèmes avec un modèle de langage puis les fait valider par un humain, et repère avec une **règle
statistique explicite** les thèmes qui apparaissent ou progressent. Focus : numérique & informatique, commerce &
économie.

| Exigence du sujet | Réalisation |
|---|---|
| Corpus daté ≥ 5 000 textes, collecté légalement | Wikinews FR via l'API MediaWiki (CC BY 2.5 / CC BY-SA 4.0) |
| Base de référence | LDA (Gensim, K = 20) |
| Modèle avancé | BERTopic : MiniLM multilingue → UMAP → HDBSCAN → c-TF-IDF |
| Nommage LLM + validation humaine | Qwen2.5-1.5B-Instruct en local, grille humaine (clarté 1 à 5) |
| Modèle dynamique | `topics_over_time` par année, parts mensuelles et annuelles |
| Détecteur d'émergence | part ≥ 3 %, ≥ 1,5 × moyenne des 3 mois précédents, 2 mois consécutifs, ≥ 3 articles |
| Évaluation | C_v, NPMI, diversité, évaluation humaine, précision manuelle des alertes |
| Ablation / sensibilité | prétraitement BERTopic, K et vocabulaire LDA, seuils de la règle |
| Stabilité | 4 graines + 4 variantes d'hyperparamètres (ARI, alertes retrouvées) |

## Contenu

```
notebooks/Sujet4_Themes_et_tendances.ipynb   notebook exécuté de haut en bas (livrable)
analysis.py                                  fonctions réutilisables (prétraitement, métriques, règle, stabilité)
collect_wikinews.py                          collecte et nettoyage des articles (API MediaWiki)
test_analysis.py, test_collect_wikinews.py   tests unitaires (python -m unittest)
data/corpus_articles.csv                     corpus utilisé (date, titre, texte, URL, licence…)
data/evaluation_humaine.csv                  validation humaine des noms LLM et notes de clarté
data/episodes_annotes.csv                    vérification manuelle des alertes d'émergence
figures/, resultats/                         figures et tableaux produits par le notebook
docs/article.pdf (+ article.html, source)    article de 6 pages (livrable)
docs/FICHE_ORAL.md                           fiche de révision pour l'oral
```

## Exécuter

```powershell
pip install -r requirements.txt
python -m unittest                      # 24 tests
jupyter nbconvert --to notebook --execute --inplace notebooks/Sujet4_Themes_et_tendances.ipynb
```

Le notebook tourne sur CPU. Au premier lancement il télécharge le modèle d'embeddings
`paraphrase-multilingual-MiniLM-L12-v2` (≈ 0,5 Go) et le LLM `Qwen/Qwen2.5-1.5B-Instruct` (≈ 3 Go). Les embeddings
et les noms produits par le LLM sont mis en cache (`data/embeddings_*.npy`, `resultats/libelles_llm.csv`) ; le
décodage du LLM est glouton, donc les noms régénérés sont identiques.

## Recollecter le corpus

```powershell
python collect_wikinews.py --output data/corpus_articles.csv --raw-output data/raw_pages.jsonl   # ≈ 25 min
python collect_wikinews.py --from-raw data/raw_pages.jsonl --output data/corpus_articles.csv     # hors ligne
```

L'API renvoie les pages par ordre alphabétique de titre : une collecte interrompue n'est donc **pas** un
échantillon représentatif (c'était le cas de la première version de ce projet). Wikinews étant un site vivant, une
nouvelle collecte peut différer légèrement du corpus fourni.

## Données et licences

Articles publiés de [Wikinews en français](https://fr.wikinews.org) : CC BY 2.5 avant le 2 janvier 2025,
CC BY-SA 4.0 ensuite ([droits d'auteur](https://fr.wikinews.org/wiki/Wikinews:Droit_d%27auteur)). Chaque ligne du
corpus garde l'URL de l'article pour l'attribution. Le corpus ne contient que des contenus publics.

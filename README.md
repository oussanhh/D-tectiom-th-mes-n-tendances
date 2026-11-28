# Sujet 4 — Thèmes et tendances émergentes

Le notebook `notebooks/Sujet4_Themes_et_tendances.ipynb` compare un modèle LDA à BERTopic, suit les thèmes par mois et applique une règle explicite de détection des hausses. Les helpers réutilisables sont dans `analysis.py`; la collecte MediaWiki est dans `collect_wikinews.py`.

## Données disponibles

Le snapshot local `data/corpus_articles.csv` contient 5 935 articles publiés de Wikinews en français, datés du 30 mai 2011 au 21 février 2026. Il dépasse le minimum de 5 000 textes demandé. Il provient du fichier de collecte interrompue `corpus_articles.csv.partial`; il faut donc le traiter comme non exhaustif, et non comme l’archive complète de Wikinews. Les deux fichiers sont conservés.

Le CSV contient les champs `date`, `title`, `text`, `source`, `url`, `license`, `page_id` et `revision_timestamp`. Les URLs et licences sont gardées pour l’attribution. Avant toute redistribution, vérifier les conditions de Wikinews pour chaque période de publication.

## Exécution

Installer les dépendances depuis `requirements.txt`, puis ouvrir et exécuter le notebook de haut en bas depuis Jupyter. Le notebook cherche le dossier du projet à partir de son répertoire ou de ses parents. Il utilise le modèle multilingue `paraphrase-multilingual-MiniLM-L12-v2`; la première exécution doit pouvoir le télécharger. Le vocabulaire de LDA est plafonné à 1 000 termes pour limiter le temps CPU.

Pour relancer la collecte depuis Wikinews :

```powershell
python sujet4/collect_wikinews.py --output sujet4/data/corpus_articles.csv
```

La collecte complète peut durer longtemps. `--max-pages 100` permet de récupérer un petit échantillon, qui ne convient pas à l’analyse finale.

## Points à finaliser dans le rapport

- Vérifier que toutes les cellules du notebook terminent sur la machine de travail et conserver les sorties obtenues.
- Lire et annoter la grille humaine de 30 thèmes générée dans `data/evaluation_humaine.csv` après exécution.
- Commenter les exemples d’articles derrière les thèmes émergents, les erreurs de regroupement et les limites liées à la couverture non exhaustive de Wikinews.

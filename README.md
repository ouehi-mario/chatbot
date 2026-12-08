# Chatbot RAG – Quiz de culture générale

Chatbot qui répond aux questions à partir des 27 photos de pages de quiz (1 363 questions/réponses).

Conçu par **OUEHI GUY-MARIO**.

## Structure

| Fichier | Rôle |
|---|---|
| `*.jpeg` | Images sources |
| `data/pages/<image>.json` | Texte extrait de chaque image (numéro, question, réponse, titres de section, n° de page) |
| `data/corpus.jsonl` | Corpus unifié, une fiche par question → utilisé par le RAG |
| `data/corpus.md` | Le même corpus, lisible (trié de 1 à 1362) |
| `build_index.py` | Reconstruit le corpus depuis `data/pages/` + contrôle (doublons / numéros manquants) |
| `rag.py` | Recherche BM25 (insensible aux accents) + génération avec OpenRouter ; CLI |
| `providers.py` | Appel à OpenRouter (modèles gratuits, choix automatique) |
| `app.py` | Interface de chat Streamlit, avec les sources affichées |

## Fonctionnement (RAG)

1. **Retrieval** : la question est normalisée (minuscules, sans accents, mots vides retirés) puis comparée aux 1 362 fiches avec BM25 → 12 meilleures fiches.
2. **Augmentation** : ces fiches sont injectées dans le prompt.
3. **Génération** : un modèle gratuit d'OpenRouter répond en français en citant les fiches (`[Q1341]`), sans rien inventer.
   Sans clé API, le bot passe en **mode extractif** : il renvoie la réponse de la meilleure fiche.

## Lancer

```powershell
pip install -r requirements.txt
```

Le modèle de langage est fourni par OpenRouter. Dans `.env` (en local) ou dans les Secrets de Streamlit Cloud :

```toml
OPENROUTER_API_KEY = "votre-clé"   # gratuite sur https://openrouter.ai/keys
OPENROUTER_MODEL = ""              # optionnel ; vide = choix automatique parmi les modèles gratuits
```

Une seule requête par question, pour préserver le quota gratuit (50 questions/jour, ou 1 000 après
10 $ de crédits achetés une fois). Si le modèle est saturé ou le quota atteint, le bot répond avec la fiche.
Attention : les modèles gratuits peuvent être servis par des hébergeurs qui conservent les questions.

```powershell
streamlit run app.py
```

En ligne de commande : `python rag.py "Où est né le judo ?"`

Après avoir corrigé un fichier dans `data/pages/`, relancer `python build_index.py`.

## Points à vérifier dans la transcription

- Q774 : réponse masquée par l'affichage du téléphone → `le socle cri[illisible]` (probablement « le socle cristallin »).
- Q543 et Q882 : fin de réponse coupée, complétée d'après le contexte (« les Almoravides », « l'appareil reproducteur »).
- Les erreurs du document original sont conservées telles quelles (ex. Q991 Notre-Dame de Paris → « Voltaire », Q1103 → « Platon », Q1326 natation → « 50 m »).

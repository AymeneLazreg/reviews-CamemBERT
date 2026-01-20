# Analyse de sentiment CamemBERT pour les avis Allociné

Ce projet implémente un modèle d’analyse de sentiment utilisant CamemBERT (une variante française de BERT) affiné (*fine-tuné*) sur des avis de films Allociné pour une classification binaire (sentiment positif/négatif).

## Aperçu du projet

Le projet se compose de trois scripts principaux :

* `train.py` : Entraîne le modèle CamemBERT sur les données d’avis Allociné
* `eval.py` : Évalue le modèle entraîné sur les données de test
* `test.py` : Script interactif pour prédire le sentiment sur un texte saisi par l’utilisateur

Le modèle atteint de hautes performances avec un score F1 de 0.971 sur les données de validation.

## Installation

### Prérequis

* Python 3.8+
* GPU compatible CUDA (recommandé pour l’entraînement)

### Dépendances

Installez les paquets requis avec pip :

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118  # Pour CUDA 11.8
pip install transformers datasets scikit-learn numpy
```

Ou créez un fichier requirements.txt avec :

```
torch>=2.0.0
transformers>=4.21.0
datasets>=2.0.0
scikit-learn>=1.0.0
numpy>=1.21.0
```

## Données

Le projet utilise des données d’avis de films Allociné stockées au format parquet dans le répertoire `data/` :

* `train-00000-of-00001.parquet` : Données d’entraînement
* `validation-00000-of-00001.parquet` : Données de validation
* `test-00000-of-00001.parquet` : Données de test

Chaque fichier contient les colonnes :

* `review` : Le texte de l’avis (en français)
* `label` : Étiquette binaire de sentiment (0=négatif, 1=positif)

## Utilisation

### Entraîner le modèle

Lancez le script d’entraînement :

```bash
python train.py
```

Cela va :

* Charger les données depuis le répertoire `data/`
* Affiner CamemBERT-base sur les données d’entraînement
* Sauvegarder les *checkpoints* dans `camembert-allocine-runs/`
* Sauvegarder le modèle final dans `camembert-allocine-sentiment/`

Paramètres d’entraînement :

* Modèle : almanach/camembert-base
* Taux d’apprentissage : 2e-5
* Taille de lot (*batch size*) : 16 (train), 32 (eval)
* Époques : 3
* Longueur maximale de séquence : 256
* Utilise FP16 si CUDA est disponible

### Évaluer le modèle

Après l’entraînement, évaluez sur les données de test :

```bash
python eval.py
```

Cela va charger le modèle entraîné depuis `camembert-allocine-sentiment/` et calculer l’accuracy et le score F1 sur l’ensemble de test.

### Test interactif

Pour une prédiction interactive du sentiment :

```bash
python test.py
```

Saisissez un texte d’avis de film en français quand demandé, et le script affichera le sentiment prédit (positif/négatif) avec les probabilités.

## Détails du modèle

* **Modèle de base** : CamemBERT-base (almanach/camembert-base)
* **Tâche** : Classification binaire de séquences
* **Architecture** : Encodeur Transformer avec tête de classification
* **Entraînement** : Affinage avec l’optimiseur AdamW
* **Matériel** : Optimisé pour l’entraînement GPU avec précision FP16

## Résultats

Résultats d’entraînement (depuis checkpoint-20000) :

* **Meilleur score F1** : 0.9711 (validation)
* **Meilleure accuracy** : 0.9715 (validation)
* **Perte d’entraînement** : Convergence vers ~0.08
* **Perte d’évaluation** : 0.1095

Le modèle a été entraîné pendant 3 époques avec arrêt anticipé (*early stopping*) basé sur le score F1.

## Structure du projet

```
.
├── README.md                    # Ce fichier
├── train.py                     # Script d’entraînement
├── eval.py                      # Script d’évaluation
├── test.py                      # Script de test interactif
├── data/                        # Fichiers du jeu de données (parquet)
│   ├── train-00000-of-00001.parquet
│   ├── validation-00000-of-00001.parquet
│   └── test-00000-of-00001.parquet
├── camembert-allocine-runs/     # Checkpoints d’entraînement
│   ├── checkpoint-20000/
│   └── checkpoint-30000/
└── camembert-allocine-sentiment/ # Modèle final entraîné
    ├── config.json
    ├── model.safetensors
    ├── tokenizer.json
    ├── tokenizer_config.json
    ├── special_tokens_map.json
    └── training_args.bin
```

## Notes

* Le modèle est spécifiquement entraîné pour l’analyse de sentiment de textes en français
* L’entraînement nécessite une mémoire GPU importante (au moins 8 Go de VRAM recommandés)
* Pour un entraînement CPU uniquement, supprimez le paramètre `fp16=True` dans train.py
* Le jeu de données proviens d’Allociné, une plateforme française d’avis de films

## Licence

Ce projet est à des fins éducatives. Entierement realisé a l'aide d'IA (GPT 5.2)

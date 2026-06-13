# 🔍 Moteur de Recherche Visuel — Clothing Dataset

> Prototype d'un système de recherche d'images par similarité visuelle,
> basé sur le Transfer Learning (ResNet50) et la recherche vectorielle (FAISS).

---

## 📌 Présentation

Ce projet répond à la question suivante : **comment trouver des vêtements
similaires à une image, sans utiliser de mots-clés ?**

L'approche repose sur deux étapes :

1. **Encoder** chaque image en un vecteur numérique de 2048 dimensions
   grâce à un réseau de neurones pré-entraîné (ResNet50 / ImageNet).
2. **Comparer** le vecteur d'une image requête à tous les vecteurs indexés,
   et retourner les K images les plus proches (similarité cosinus + FAISS).

L'application finale est déployée avec **Streamlit** et permet de rechercher
par upload d'image ou par sélection aléatoire dans le dataset.

---

## 🗂️ Structure du projet

```
moteur-recherche-visuel/
│
├── clothing-dataset/              ← Dataset source
│   ├── images/                    ← ~5 700 images .jpg (UUID comme nom)
│   └── images.csv                 ← Métadonnées : image | label | kids | sender_id
│
├── embeddings/                    ← Généré automatiquement (Phase 3)
│   ├── embeddings.npy             ← Matrice (N × 2048) des vecteurs encodés
│   ├── metadata.csv               ← path + label pour chaque image (même ordre)
│   └── faiss_index.bin            ← Index FAISS sérialisé sur disque
│
├── outputs/                       ← Résultats et figures sauvegardés
│   ├── plots/                     ← Graphiques EDA, PCA, t-SNE, évaluation
│   ├── search_results/            ← Visualisations des recherches
│   └── dataset_clean.csv          ← Dataset filtré (sans "Not sure")
│
├── src/                           ← Modules Python réutilisables
│   ├── __init__.py
│   ├── encoder.py                 ← ImageEncoder : image → vecteur 2048D
│   ├── indexer.py                 ← FAISSIndexer : construction et requête
│   └── searcher.py                ← VisualSearchEngine : interface principale
│
├── 01_eda.py                      ← Phase 1 : Analyse exploratoire des données
├── 02_encoding.py                 ← Phases 2 & 3 : Encodeur + génération embeddings
├── 03_search_eval.py              ← Phases 4 & 5 : Moteur de recherche + évaluation
├── app.py                         ← Phase 6 : Application Streamlit (déploiement)
│
├── config.py                      ← Configuration centrale (chemins, paramètres)
├── requirements.txt               ← Dépendances Python
└── README.md
```

---

## ⚙️ Installation

### 1. Cloner ou télécharger le projet

Place le dossier `moteur-recherche-visuel/` là où se trouve déjà
ton dossier `clothing-dataset/`.

### 2. Créer un environnement virtuel (recommandé)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac / Linux
source venv/bin/activate
```

### 3. Installer les dépendances

```bash
pip install -r requirements.txt
```

---

## 🚀 Exécution — ordre à respecter

Les fichiers `.py` utilisent des marqueurs `# %%` compatibles avec le
**Python Interactive** de VS Code. Clique sur `Run Cell` au-dessus
de chaque cellule pour exécuter pas à pas, comme dans un notebook.

### Phase 1 — Analyse exploratoire

```bash
# Ouvre 01_eda.py dans VS Code et exécute cellule par cellule
```

Produit dans `outputs/plots/` :
- Distribution des classes
- Grille d'exemples par classe
- Statistiques images (dimensions, tailles, couleurs, luminosité)
- Analyse de la colonne `kids`

### Phase 2 & 3 — Encodeur et génération des embeddings

```bash
# Ouvre 02_encoding.py dans VS Code et exécute cellule par cellule
```

⚠️ La cellule d'encodage prend **5 à 15 min sur CPU**, 1 à 2 min sur GPU.

Produit dans `embeddings/` :
- `embeddings.npy` — matrice (N × 2048), ~42 MB
- `metadata.csv` — correspondance index ↔ chemin + label

Produit dans `outputs/plots/` :
- Visualisation d'un embedding individuel
- Vérification de cohérence (même classe vs classes différentes)
- PCA 2D et t-SNE des embeddings

### Phase 4 & 5 — Moteur de recherche et évaluation

```bash
# Ouvre 03_search_eval.py dans VS Code et exécute cellule par cellule
```

Produit dans `embeddings/` :
- `faiss_index.bin` — index FAISS prêt à l'emploi

Produit dans `outputs/` :
- Démonstrations de recherche par classe
- Courbe Precision@K (K = 1, 3, 5, 8, 10)
- Precision@5 par classe
- Matrice de similarité inter-classes
- Analyse des erreurs et confusions

### Phase 6 — Application Streamlit

```bash
streamlit run app.py
```

L'application s'ouvre sur `http://localhost:8501`.

---

## 📊 Résultats obtenus

| Métrique | Valeur |
|---|---|
| Images indexées | ~5 700 |
| Classes | 19 |
| Dimension embedding | 2 048 |
| Precision@1 | 56.1% |
| Precision@5 | 50.9% |
| Meilleure classe | Shoes (1.00) |
| Classe la plus difficile | Blouse / Skip (0.00) |

**Confusions fréquentes :**
- Hoodie ↔ Longsleeve (forme similaire, manches longues)
- Blouse ↔ Shirt (deux hauts à col)
- Body ↔ T-Shirt (même découpe générale)

Ces confusions sont cohérentes visuellement et s'expliquent par
le fort déséquilibre du dataset (ratio max/min = 144x).

---

## 🏗️ Architecture technique

```
Image requête
    │
    ▼  Preprocessing (resize 224×224, normalisation ImageNet)
    │
    ▼  ResNet50 — couches convolutionnelles (pré-entraîné ImageNet)
    │                           [couche fc retirée]
    ▼
Vecteur ∈ ℝ²⁰⁴⁸  →  Normalisation L2  →  ||v|| = 1.0
    │
    ▼  FAISS IndexFlatIP (produit scalaire = similarité cosinus)
    │
    ▼  Top-K vecteurs les plus proches
    │
    ▼  Récupération des métadonnées (path + label)
    │
Résultats affichés dans Streamlit
```

---

## 🧩 Description des modules

### `config.py`
Point d'entrée unique pour tous les chemins et paramètres.
Modifier ce fichier suffit pour adapter le projet à un autre environnement
ou un autre dataset.

### `src/encoder.py` — `ImageEncoder`
Charge ResNet50 pré-entraîné, retire la couche `fc`, applique le
preprocessing ImageNet et produit des vecteurs L2-normalisés.
Méthodes principales : `encode_image()`, `encode_batch()`.

### `src/indexer.py` — `FAISSIndexer`
Construit un index `IndexFlatIP` à partir des embeddings, effectue
la recherche des K plus proches voisins, et gère la persistance
(sauvegarde / chargement depuis le disque).

### `src/searcher.py` — `VisualSearchEngine`
Interface de haut niveau qui combine l'encodeur et l'index dans
une API simple : `load()` puis `search(image, top_k)`.

---

## 🔧 Paramètres configurables (`config.py`)

| Paramètre | Valeur par défaut | Description |
|---|---|---|
| `MODEL_NAME` | `resnet50` | Backbone CNN |
| `EMBEDDING_DIM` | `2048` | Dimension des vecteurs |
| `IMAGE_SIZE` | `224` | Taille d'entrée du modèle (px) |
| `BATCH_SIZE` | `32` | Taille des batchs d'encodage |
| `NUM_WORKERS` | `0` | Threads DataLoader (0 = stable sur Windows) |
| `DEFAULT_TOP_K` | `8` | Nombre de résultats par défaut |
| `SIMILARITY` | `cosine` | Métrique de similarité |
| `USE_GPU` | `True` | Utilise le GPU si disponible |

---

## 📦 Dépendances principales

| Bibliothèque | Rôle |
|---|---|
| `torch` / `torchvision` | Modèle ResNet50, preprocessing, DataLoader |
| `faiss-cpu` | Index vectoriel et recherche de similarité |
| `numpy` | Manipulation des matrices d'embeddings |
| `pandas` | Gestion des métadonnées |
| `scikit-learn` | PCA, t-SNE, LabelEncoder (visualisation) |
| `Pillow` | Chargement et traitement des images |
| `matplotlib` / `seaborn` | Visualisations EDA et évaluation |
| `streamlit` | Interface web et déploiement |
| `tqdm` | Barres de progression |

---

## 📈 Pistes d'amélioration

- **Fine-tuning** : entraîner ResNet50 sur le clothing-dataset avec
  une triplet loss pour spécialiser les embeddings sur ce domaine
- **CLIP** : permettre la recherche texte → image ("une veste rouge")
- **Rééquilibrage** : augmentation de données pour les classes rares
  (Blouse, Skip) afin d'améliorer leur Precision@K
- **Index IVF** : passer à `IndexIVFFlat` pour supporter des millions
  d'images avec une recherche approchée mais ultra-rapide
- **Déploiement cloud** : publier sur Streamlit Cloud ou
  Hugging Face Spaces pour un accès public sans serveur dédié


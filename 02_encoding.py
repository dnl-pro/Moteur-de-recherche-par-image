# ============================================================
#  02_encoding.py — Phases 2 & 3 : Encodeur + Embeddings
#  Exécute chaque cellule avec Ctrl+Enter dans VS Code
# ============================================================

# %% [markdown]
# ## Phase 2 — Comprendre et tester l'encodeur
#
# On va :
#   1. Charger ResNet50 et comprendre sa structure
#   2. Encoder une image test et inspecter le vecteur produit
#   3. Vérifier que deux images similaires ont des vecteurs proches
#   4. Vérifier que deux images différentes ont des vecteurs éloignés
#
# ## Phase 3 — Générer tous les embeddings
#   5. Créer le Dataset PyTorch
#   6. Encoder toutes les images en batch
#   7. Sauvegarder embeddings.npy + metadata.csv
#   8. Visualiser l'espace des embeddings (PCA + t-SNE)


# %% ── 0. Imports ─────────────────────────────────────────────────
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from PIL import Image
from tqdm import tqdm
import time
import warnings
warnings.filterwarnings("ignore")

import config
from src.encoder import ImageEncoder

config.EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)

print(f"PyTorch version : {torch.__version__}")
print(f"GPU disponible  : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU             : {torch.cuda.get_device_name(0)}")


# %% ── 1. Structure de ResNet50 ───────────────────────────────────
# On charge le modèle COMPLET pour voir sa structure avant de le tronquer
backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)

print("Structure complète de ResNet50 :")
print("─" * 45)
for i, (name, module) in enumerate(backbone.named_children()):
    n_params = sum(p.numel() for p in module.parameters())
    print(f"  [{i:2d}] {name:12s}  →  {n_params:>10,} paramètres")

total = sum(p.numel() for p in backbone.parameters())
print("─" * 45)
print(f"        TOTAL         →  {total:>10,} paramètres")
print()
print("On retire la couche [9] 'fc' (Linear 2048 → 1000)")
print("Ce qui reste en sortie : un vecteur de 2048 dimensions")

del backbone


# %% ── 2. Chargement de l'encodeur ───────────────────────────────
encoder = ImageEncoder()
print(encoder)
print(f"\nDimension des embeddings : {config.EMBEDDING_DIM}")
print(f"Device utilisé           : {encoder.device}")


# %% ── 3. Test sur une image ─────────────────────────────────────
# Chargement du dataset nettoyé (créé en Phase 1)
clean_csv = config.OUTPUTS_DIR / "dataset_clean.csv"
df = pd.read_csv(clean_csv)
df["path"] = df["path"].apply(Path)

# Prend la première image disponible
sample_row  = df.iloc[0]
sample_path = sample_row["path"]

print(f"Image test : {sample_path.name}")
print(f"Classe     : {sample_row[config.COL_LABEL]}")

# Encodage
vec = encoder.encode_image(sample_path)

print(f"\nRésultat du vecteur :")
print(f"  Shape  : {vec.shape}  ← vecteur de {len(vec)} dimensions")
print(f"  Norme  : {np.linalg.norm(vec):.6f}  ← doit être exactement 1.0")
print(f"  Min    : {vec.min():.4f}")
print(f"  Max    : {vec.max():.4f}")
print(f"  Extrait (10 premières valeurs) : {np.round(vec[:10], 4)}")


# %% ── 4. Visualisation du vecteur ───────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 4))

# ── Image originale ────────────────────────────────────────────
ax = axes[0]
ax.imshow(Image.open(sample_path).convert("RGB"))
ax.set_title(f"Image originale\n{sample_row[config.COL_LABEL]}",
             fontweight="bold")
ax.axis("off")

# ── Vecteur vu comme une heatmap 32×64 ─────────────────────────
ax = axes[1]
im = ax.imshow(vec.reshape(32, 64), cmap="RdBu_r", aspect="auto")
plt.colorbar(im, ax=ax)
ax.set_title("Embedding 2048D\n(vue matricielle 32×64)",
             fontweight="bold")
ax.set_xlabel("Dimensions →")

# ── Distribution des valeurs ────────────────────────────────────
ax = axes[2]
ax.hist(vec, bins=60, color="steelblue", edgecolor="none", alpha=0.85)
ax.axvline(0, color="red", linestyle="--", alpha=0.6, label="0")
ax.axvline(vec.mean(), color="orange", linestyle="--",
           label=f"μ={vec.mean():.3f}")
ax.set_xlabel("Valeur de l'activation")
ax.set_ylabel("Fréquence")
ax.set_title("Distribution des valeurs\ndu vecteur", fontweight="bold")
ax.legend(fontsize=9)

plt.suptitle("Analyse de l'embedding ResNet50", fontsize=13,
             fontweight="bold")
plt.tight_layout()
plt.savefig(config.PLOTS_DIR / "06_embedding_visualization.png",
            dpi=150, bbox_inches="tight")
plt.show()


# %% ── 5. Similarité cosinus — vérification intuitive ────────────
# On vérifie que l'encodeur est cohérent :
# Deux images de la même classe → similarité haute
# Deux images de classes différentes → similarité basse

def cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    """
    Similarité cosinus entre deux vecteurs normalisés L2.
    Puisque ||v1|| = ||v2|| = 1, le produit scalaire suffit.
    Valeur entre 0 et 1 (vecteurs positifs après ReLU dans ResNet).
    """
    return float(np.dot(v1, v2))

# Deux images de la MÊME classe
label_test = df[config.COL_LABEL].value_counts().idxmax()   # classe la + fréquente
same_class = df[df[config.COL_LABEL] == label_test].sample(2, random_state=42)
v_same_1 = encoder.encode_image(same_class.iloc[0]["path"])
v_same_2 = encoder.encode_image(same_class.iloc[1]["path"])
sim_same  = cosine_similarity(v_same_1, v_same_2)

# Deux images de classes DIFFÉRENTES
classes_diff = df[config.COL_LABEL].unique()
row_a = df[df[config.COL_LABEL] == classes_diff[0]].iloc[0]
row_b = df[df[config.COL_LABEL] == classes_diff[-1]].iloc[0]
v_diff_1 = encoder.encode_image(row_a["path"])
v_diff_2 = encoder.encode_image(row_b["path"])
sim_diff  = cosine_similarity(v_diff_1, v_diff_2)

print("=" * 50)
print("  VÉRIFICATION DE LA COHÉRENCE DE L'ENCODEUR")
print("=" * 50)
print(f"\n  Même classe ({label_test}) :")
print(f"    Similarité cosinus = {sim_same:.4f}  ← attendu : élevé (> 0.7)")
print(f"\n  Classes différentes ({classes_diff[0]} vs {classes_diff[-1]}) :")
print(f"    Similarité cosinus = {sim_diff:.4f}  ← attendu : faible (< 0.6)")

# Affichage des 4 images côte à côte
fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))
infos = [
    (same_class.iloc[0]["path"],  f"Même classe\n{label_test}",      "#22c55e"),
    (same_class.iloc[1]["path"],  f"Similarité = {sim_same:.3f}",    "#22c55e"),
    (row_a["path"],               f"Classes diff.\n{classes_diff[0]}","#ef4444"),
    (row_b["path"],               f"Similarité = {sim_diff:.3f}",    "#ef4444"),
]
for ax, (path, title, color) in zip(axes, infos):
    ax.imshow(Image.open(path).convert("RGB"))
    ax.set_title(title, fontsize=9, color=color, fontweight="bold")
    ax.axis("off")

plt.suptitle("Vérification de la cohérence de l'encodeur",
             fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(config.PLOTS_DIR / "07_similarity_check.png",
            dpi=150, bbox_inches="tight")
plt.show()


# %% [markdown]
# ## Phase 3 — Génération de tous les embeddings
#
# On va maintenant encoder les ~5700 images une par une (en batch).
# Résultat : une matrice (N × 2048) sauvegardée dans embeddings/embeddings.npy


# %% ── 6. Dataset PyTorch ─────────────────────────────────────────
class ClothingDataset(Dataset):
    """
    Dataset PyTorch pour le pipeline d'encodage.

    PyTorch Dataset = objet qui sait :
      - combien d'éléments il contient (__len__)
      - comment accéder à l'élément n°i (__getitem__)

    Le DataLoader utilise ce Dataset pour former des batchs automatiquement.
    """

    def __init__(self, dataframe: pd.DataFrame, transform):
        self.df        = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        """
        Retourne (tensor_image, chemin, label) pour l'image n°idx.
        Le DataLoader appellera __getitem__ pour chaque image du batch.
        """
        row  = self.df.iloc[idx]
        path = row["path"]

        image  = Image.open(path).convert("RGB")
        tensor = self.transform(image)   # (3, 224, 224) normalisé

        return tensor, str(path), str(row[config.COL_LABEL])


dataset    = ClothingDataset(df, encoder.transform)
dataloader = DataLoader(
    dataset,
    batch_size  = config.BATCH_SIZE,
    shuffle     = False,     # important : on garde l'ordre pour les métadonnées
    num_workers = config.NUM_WORKERS,
)

print(f"Dataset     : {len(dataset):,} images")
print(f"Batch size  : {config.BATCH_SIZE}")
print(f"Nb batches  : {len(dataloader)}")
print(f"Device      : {encoder.device}")


# %% ── 7. Génération des embeddings ──────────────────────────────
print("⏳ Encodage de toutes les images...")

all_embeddings = []   # liste de tableaux numpy (batch, 2048)
all_paths      = []   # chemins des images
all_labels     = []   # labels

t_start = time.time()

for images, paths, labels in tqdm(dataloader, desc="Encodage", unit="batch"):
    # images : Tensor (batch, 3, 224, 224)
    emb = encoder.encode_batch(images)   # numpy (batch, 2048), L2-normalisé

    all_embeddings.append(emb)
    all_paths.extend(paths)
    all_labels.extend(labels)

# Concaténation : liste de (batch, 2048) → matrice (N, 2048)
all_embeddings = np.vstack(all_embeddings)

elapsed = time.time() - t_start
print(f"\n✅ Encodage terminé en {elapsed:.1f}s "
      f"({len(all_paths)/elapsed:.0f} images/s)")
print(f"   Matrice embeddings : {all_embeddings.shape}")
print(f"   → {all_embeddings.shape[0]} images × {all_embeddings.shape[1]} dimensions")


# %% ── 8. Sauvegarde sur le disque ───────────────────────────────
# embeddings.npy  : matrice numpy (N, 2048)
# metadata.csv    : DataFrame avec colonnes path + label
#                   index i dans metadata ↔ ligne i dans embeddings

np.save(config.EMBEDDINGS_FILE, all_embeddings)

metadata = pd.DataFrame({
    "path"  : all_paths,
    "label" : all_labels,
})
metadata.to_csv(config.METADATA_FILE, index=False)

size_mb = config.EMBEDDINGS_FILE.stat().st_size / 1e6
print(f"💾 Sauvegardé :")
print(f"   {config.EMBEDDINGS_FILE}  ({size_mb:.1f} MB)")
print(f"   {config.METADATA_FILE}")
print(f"\n   Vérification : index 0")
print(f"     path  = {metadata.iloc[0]['path']}")
print(f"     label = {metadata.iloc[0]['label']}")
print(f"     emb   = {all_embeddings[0, :5]}...")


# %% ── 9. Visualisation PCA 2D ───────────────────────────────────
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder

print("⏳ Calcul PCA 2D...")

pca       = PCA(n_components=2, random_state=42)
coords    = pca.fit_transform(all_embeddings)    # (N, 2)

le        = LabelEncoder()
label_ids = le.fit_transform(all_labels)
n_cls     = len(le.classes_)
cmap      = plt.cm.get_cmap("tab20", n_cls)

fig, ax = plt.subplots(figsize=(11, 8))
for i, cls in enumerate(le.classes_):
    mask = label_ids == i
    ax.scatter(
        coords[mask, 0], coords[mask, 1],
        color=cmap(i), alpha=0.5, s=12,
        label=cls, edgecolors="none",
    )

ax.legend(fontsize=7, bbox_to_anchor=(1.02, 1),
          loc="upper left", framealpha=0.9)
ax.set_title(
    f"PCA 2D des embeddings ResNet50\n"
    f"Variance expliquée : {sum(pca.explained_variance_ratio_)*100:.1f}%",
    fontsize=13, fontweight="bold",
)
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
plt.tight_layout()
plt.savefig(config.PLOTS_DIR / "08_pca_embeddings.png",
            dpi=150, bbox_inches="tight")
plt.show()

print(f"Variance expliquée par PC1+PC2 : "
      f"{sum(pca.explained_variance_ratio_)*100:.1f}%")


# %% ── 10. Visualisation t-SNE ───────────────────────────────────
from sklearn.decomposition import PCA 
from sklearn.manifold import TSNE
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt

# t-SNE sur un échantillon (trop lent sur tout le dataset)
SAMPLE_N = min(2000, len(all_embeddings))
idx      = np.random.choice(len(all_embeddings), SAMPLE_N, replace=False)
emb_sample  = all_embeddings[idx]
labs_sample = np.array(all_labels)[idx]

le        = LabelEncoder()
le.fit(all_labels)

# PCA 50D en préalable : accélère le t-SNE sans perte d'info
pca_50  = PCA(n_components=50, random_state=42).fit_transform(emb_sample)

print(f"⏳ Calcul t-SNE sur {SAMPLE_N} points...")
tsne   = TSNE(n_components=2, perplexity=40, max_iter=1000,
              random_state=42, verbose=0)
coords_tsne = tsne.fit_transform(pca_50)

label_ids_sample = le.transform(labs_sample)

cmap = plt.cm.get_cmap("tab20")
fig, ax = plt.subplots(figsize=(11, 8))
for i, cls in enumerate(le.classes_):
    mask = label_ids_sample == i
    ax.scatter(
        coords_tsne[mask, 0], coords_tsne[mask, 1],
        color=cmap(i), alpha=0.65, s=12,
        label=cls, edgecolors="none",
    )

ax.legend(fontsize=7, bbox_to_anchor=(1.02, 1),
          loc="upper left", framealpha=0.9)
ax.set_title(
    f"t-SNE des embeddings ResNet50 ({SAMPLE_N} images)\n"
    "Clusters bien séparés = moteur de recherche précis",
    fontsize=13, fontweight="bold",
)
ax.set_xlabel("t-SNE dim 1")
ax.set_ylabel("t-SNE dim 2")
plt.tight_layout()
plt.savefig(config.PLOTS_DIR / "09_tsne_embeddings.png",
            dpi=150, bbox_inches="tight")
plt.show()


# %% ── 11. Récapitulatif ─────────────────────────────────────────
print()
print("=" * 55)
print("  RÉCAPITULATIF — PHASES 2 & 3 TERMINÉES")
print("=" * 55)
print(f"  Encodeur       : ResNet50 pré-entraîné ImageNet")
print(f"  Dimension      : {config.EMBEDDING_DIM} par image")
print(f"  Normalisation  : L2 (norme = 1.0)")
print(f"  Images encodées: {all_embeddings.shape[0]:,}")
print(f"  Matrice totale : {all_embeddings.shape[0]} × {all_embeddings.shape[1]}")
print(f"  Taille disque  : {size_mb:.1f} MB")
print()
print("  Fichiers générés :")
print(f"    embeddings/embeddings.npy")
print(f"    embeddings/metadata.csv")
print()
print("=" * 55)

# %%

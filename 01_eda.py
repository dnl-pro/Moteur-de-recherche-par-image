# ============================================================
#  01_eda.py — Phase 1 : Analyse Exploratoire des Données
#  Exécute chaque cellule avec Ctrl+Enter dans VS Code
# ============================================================

# %% [markdown]
# ## Phase 1 — Analyse Exploratoire des Données (EDA)
#
# Objectif : comprendre le dataset AVANT de coder quoi que ce soit.
# On va répondre à ces questions :
#   1. Combien d'images ? Quelles classes ?
#   2. Les labels sont-ils fiables ? Combien de "Not sure" ?
#   3. Les images sont-elles toutes présentes sur le disque ?
#   4. Quelles sont les dimensions typiques des images ?
#   5. Les classes sont-elles équilibrées ?
#   6. Y a-t-il des images corrompues ?


# %% ── 0. Imports & configuration ────────────────────────────────
import sys
from pathlib import Path

# Ajoute la racine du projet au path Python
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import matplotlib.gridspec as gridspec
import seaborn as sns
from PIL import Image
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

import config

# Crée les dossiers de sortie si absents
config.PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# Style des graphiques
plt.rcParams.update({
    "figure.facecolor"  : "white",
    "axes.facecolor"    : "#f8f9fa",
    "axes.spines.top"   : False,
    "axes.spines.right" : False,
    "axes.grid"         : True,
    "grid.alpha"        : 0.3,
    "font.size"         : 11,
})

print("✅ Imports OK")
print(f"   Dataset  : {config.DATASET_DIR}")
print(f"   Images   : {config.IMAGE_DIR}")
print(f"   CSV      : {config.CSV_PATH}")


# %% ── 1. Chargement du CSV ───────────────────────────────────────
df_raw = pd.read_csv(config.CSV_PATH)

print("=" * 50)
print("  APERÇU DU CSV BRUT")
print("=" * 50)
print(f"\nNombre de lignes  : {len(df_raw):,}")
print(f"Colonnes          : {df_raw.columns.tolist()}")
print(f"\nPremières lignes :")
print(df_raw.head(6).to_string(index=False))

print(f"\nTypes de données :")
print(df_raw.dtypes)


# %% ── 2. Analyse des labels bruts ───────────────────────────────
print("=" * 50)
print("  DISTRIBUTION DES LABELS (bruts)")
print("=" * 50)

label_counts_raw = df_raw[config.COL_LABEL].value_counts()
print(label_counts_raw.to_string())

n_not_sure = (df_raw[config.COL_LABEL] == "Not sure").sum()
print(f"\n⚠️  'Not sure' : {n_not_sure} lignes ({n_not_sure/len(df_raw)*100:.1f}%)")
print(f"   → Ces lignes seront exclues du dataset final.")


# %% ── 3. Nettoyage : filtrage des "Not sure" ─────────────────────
df = df_raw[~df_raw[config.COL_LABEL].isin(config.LABEL_IGNORE)].copy()
df = df.reset_index(drop=True)

# Reconstruction du chemin complet vers chaque image
df["path"] = df[config.COL_IMAGE].apply(
    lambda uuid: config.IMAGE_DIR / (uuid + config.IMAGE_EXT)
)

print(f"Dataset nettoyé : {len(df_raw):,} → {len(df):,} images")
print(f"Lignes supprimées : {len(df_raw) - len(df):,}")
print(f"\nClasses restantes ({df[config.COL_LABEL].nunique()}) :")
print(df[config.COL_LABEL].value_counts().to_string())


# %% ── 4. Vérification des fichiers sur le disque ────────────────
print("⏳ Vérification des fichiers image...")

df["exists"] = df["path"].apply(lambda p: p.exists())

n_found   = df["exists"].sum()
n_missing = (~df["exists"]).sum()

print(f"\n✅ Images trouvées  : {n_found:,}")
print(f"❌ Images manquantes : {n_missing:,}")

if n_missing > 0:
    print(f"\nExemples d'images manquantes :")
    print(df[~df["exists"]][config.COL_IMAGE].head(5).to_string())

# On ne garde que les images présentes sur le disque
df = df[df["exists"]].reset_index(drop=True)
print(f"\nDataset final : {len(df):,} images exploitables")


# %% ── 5. Distribution des classes (graphique) ───────────────────
counts = df[config.COL_LABEL].value_counts()
n_classes = len(counts)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# ── Barplot horizontal ──────────────────────────────────────────
ax = axes[0]
colors = plt.cm.viridis(np.linspace(0.15, 0.85, n_classes))
bars = ax.barh(counts.index, counts.values,
               color=colors, edgecolor="none", height=0.7)
ax.bar_label(bars, padding=4, fontsize=9)
ax.axvline(counts.mean(), color="crimson", linestyle="--", linewidth=1.5,
           label=f"Moyenne = {counts.mean():.0f} images")
ax.set_xlabel("Nombre d'images")
ax.set_title("Distribution des classes", fontsize=13, fontweight="bold", pad=12)
ax.invert_yaxis()
ax.legend(fontsize=9)

# ── Camembert ───────────────────────────────────────────────────
ax = axes[1]
wedges, texts, autotexts = ax.pie(
    counts.values,
    labels=counts.index,
    autopct="%1.1f%%",
    colors=colors,
    startangle=140,
    pctdistance=0.82,
)
for at in autotexts:
    at.set_fontsize(8)
ax.set_title("Répartition (%)", fontsize=13, fontweight="bold", pad=12)

plt.suptitle("Distribution des classes — Clothing Dataset",
             fontsize=15, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(config.PLOTS_DIR / "01_class_distribution.png",
            dpi=150, bbox_inches="tight")
plt.show()

# Statistiques de déséquilibre
ratio = counts.max() / counts.min()
print(f"Classe la + fréquente  : {counts.idxmax():20s} ({counts.max():,} images)")
print(f"Classe la - fréquente  : {counts.idxmin():20s} ({counts.min():,} images)")
print(f"Ratio max/min          : {ratio:.1f}x")
if ratio > 5:
    print("⚠️  Déséquilibre important → évaluer les métriques PAR classe")
else:
    print("✅ Dataset relativement équilibré")


# %% ── 6. Analyse de la colonne "kids" ───────────────────────────
kids_counts = df[config.COL_KIDS].value_counts()

print("=" * 40)
print("  COLONNE 'kids'")
print("=" * 40)
print(kids_counts.to_string())
print(f"\nProportion enfants : {kids_counts.get(True, 0)/len(df)*100:.1f}%")

# kids par classe
fig, ax = plt.subplots(figsize=(12, 4))
kids_by_class = df.groupby(config.COL_LABEL)[config.COL_KIDS].mean().sort_values()
kids_by_class.plot(kind="barh", ax=ax, color="steelblue", edgecolor="none")
ax.set_xlabel("Proportion 'kids=True'")
ax.set_title("Part de vêtements enfants par classe",
             fontsize=12, fontweight="bold")
ax.axvline(0.5, color="red", linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig(config.PLOTS_DIR / "02_kids_by_class.png",
            dpi=150, bbox_inches="tight")
plt.show()


# %% ── 7. Grille d'exemples par classe ───────────────────────────
classes   = counts.index.tolist()
N_COLS    = 5      # images par classe
N_CLASSES = min(len(classes), 12)   # max 12 classes affichées

fig, axes = plt.subplots(N_CLASSES, N_COLS,
                          figsize=(N_COLS * 2.2, N_CLASSES * 2.2))

for row_i, cls in enumerate(classes[:N_CLASSES]):
    samples = df[df[config.COL_LABEL] == cls].sample(
        min(N_COLS, counts[cls]), random_state=42
    )
    for col_j in range(N_COLS):
        ax = axes[row_i][col_j]
        ax.axis("off")
        if col_j < len(samples):
            path = samples.iloc[col_j]["path"]
            try:
                img = Image.open(path).convert("RGB")
                ax.imshow(img)
            except Exception:
                ax.set_facecolor("#eee")
        if col_j == 0:
            ax.set_ylabel(cls, fontsize=9, rotation=0,
                          ha="right", va="center", labelpad=60,
                          fontweight="bold")

plt.suptitle(f"Exemples par classe ({N_COLS} images / classe)",
             fontsize=13, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(config.PLOTS_DIR / "03_image_grid.png",
            dpi=150, bbox_inches="tight")
plt.show()


# %% ── 8. Statistiques sur les images (échantillon) ──────────────
SAMPLE_N = min(500, len(df))
sample   = df.sample(SAMPLE_N, random_state=42)

print(f"⏳ Analyse de {SAMPLE_N} images (dimensions, taille, couleurs)...")

stats_rows = []
for _, row in tqdm(sample.iterrows(), total=SAMPLE_N):
    path = row["path"]
    try:
        img  = Image.open(path)
        arr  = np.array(img.convert("RGB"))
        size = path.stat().st_size

        stats_rows.append({
            "label"         : row[config.COL_LABEL],
            "width"         : img.width,
            "height"        : img.height,
            "aspect_ratio"  : round(img.width / img.height, 3),
            "file_size_kb"  : round(size / 1024, 1),
            "brightness"    : round(arr.mean(), 1),
            "mean_r"        : round(arr[:, :, 0].mean(), 1),
            "mean_g"        : round(arr[:, :, 1].mean(), 1),
            "mean_b"        : round(arr[:, :, 2].mean(), 1),
            "mode"          : img.mode,
        })
    except Exception:
        pass

stats_df = pd.DataFrame(stats_rows)
print(f"✅ {len(stats_df)} images analysées\n")
print(stats_df[["width", "height", "aspect_ratio",
                "file_size_kb", "brightness"]].describe().round(1))


# %% ── 9. Graphiques des statistiques images ─────────────────────
fig, axes = plt.subplots(2, 3, figsize=(16, 9))

# ── Scatter W×H ────────────────────────────────────────────────
ax = axes[0, 0]
sc = ax.scatter(stats_df["width"], stats_df["height"],
                alpha=0.3, s=15,
                c=stats_df["brightness"], cmap="plasma", edgecolors="none")
ax.axline((0, 0), slope=1, color="red", linestyle="--",
          alpha=0.5, linewidth=1, label="Carré (W=H)")
plt.colorbar(sc, ax=ax, label="Luminosité")
ax.set_xlabel("Largeur (px)")
ax.set_ylabel("Hauteur (px)")
ax.set_title("Dimensions W × H", fontweight="bold")
ax.legend(fontsize=8)

# ── Histogramme largeur ─────────────────────────────────────────
ax = axes[0, 1]
ax.hist(stats_df["width"], bins=30,
        color="steelblue", edgecolor="white", alpha=0.85)
ax.axvline(stats_df["width"].median(), color="red", linestyle="--",
           label=f"Médiane = {stats_df['width'].median():.0f}px")
ax.set_xlabel("Largeur (px)")
ax.set_title("Distribution des largeurs", fontweight="bold")
ax.legend(fontsize=8)

# ── Aspect ratio ────────────────────────────────────────────────
ax = axes[0, 2]
ax.hist(stats_df["aspect_ratio"], bins=30,
        color="coral", edgecolor="white", alpha=0.85)
ax.axvline(1.0, color="navy", linestyle="--",
           linewidth=1.5, label="Carré (1.0)")
ax.set_xlabel("Ratio largeur / hauteur")
ax.set_title("Aspect ratio", fontweight="bold")
ax.legend(fontsize=8)

# ── Taille fichier ──────────────────────────────────────────────
ax = axes[1, 0]
ax.hist(stats_df["file_size_kb"], bins=30,
        color="mediumseagreen", edgecolor="white", alpha=0.85)
ax.axvline(stats_df["file_size_kb"].median(), color="red", linestyle="--",
           label=f"Médiane = {stats_df['file_size_kb'].median():.0f} KB")
ax.set_xlabel("Taille fichier (KB)")
ax.set_title("Taille des fichiers", fontweight="bold")
ax.legend(fontsize=8)

# ── Luminosité ─────────────────────────────────────────────────
ax = axes[1, 1]
ax.hist(stats_df["brightness"], bins=30,
        color="gold", edgecolor="white", alpha=0.85)
ax.set_xlabel("Luminosité moyenne (0–255)")
ax.set_title("Distribution de la luminosité", fontweight="bold")

# ── Canaux RGB ──────────────────────────────────────────────────
ax = axes[1, 2]
ax.hist(stats_df["mean_r"], bins=25, color="#ef4444",
        alpha=0.6, label="R", edgecolor="none")
ax.hist(stats_df["mean_g"], bins=25, color="#22c55e",
        alpha=0.6, label="G", edgecolor="none")
ax.hist(stats_df["mean_b"], bins=25, color="#3b82f6",
        alpha=0.6, label="B", edgecolor="none")
ax.set_xlabel("Valeur moyenne du canal (0–255)")
ax.set_title("Canaux RGB", fontweight="bold")
ax.legend()

plt.suptitle("Statistiques des images (échantillon 500)",
             fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(config.PLOTS_DIR / "04_image_stats.png",
            dpi=150, bbox_inches="tight")
plt.show()


# %% ── 10. Luminosité par classe (boxplot) ────────────────────────
order = (stats_df.groupby("label")["brightness"]
         .median()
         .sort_values()
         .index)

fig, ax = plt.subplots(figsize=(13, 5))
sns.boxplot(
    data=stats_df, x="label", y="brightness",
    order=order, palette="viridis", ax=ax,
    flierprops={"marker": "o", "markersize": 2, "alpha": 0.3},
)
ax.set_title("Luminosité par classe",
             fontsize=12, fontweight="bold")
ax.set_xlabel("Classe")
ax.set_ylabel("Luminosité moyenne (0–255)")
plt.xticks(rotation=40, ha="right")
plt.tight_layout()
plt.savefig(config.PLOTS_DIR / "05_brightness_by_class.png",
            dpi=150, bbox_inches="tight")
plt.show()


# %% ── 11. Vérification d'images corrompues ───────────────────────
print("⏳ Test de corruption (échantillon 300 images)...")

CHECK_N   = min(300, len(df))
corrupted = []

for _, row in tqdm(df.sample(CHECK_N, random_state=0).iterrows(),
                   total=CHECK_N):
    try:
        Image.open(row["path"]).verify()
    except Exception as e:
        corrupted.append({"path": row["path"], "error": str(e)})

print(f"\n{'✅' if not corrupted else '⚠️ '} Images corrompues : "
      f"{len(corrupted)} / {CHECK_N}")
if corrupted:
    for c in corrupted:
        print(f"   {c['path'].name} → {c['error']}")


# %% ── 12. Récapitulatif final ────────────────────────────────────
print()
print("=" * 55)
print("  RÉCAPITULATIF — PHASE 1 TERMINÉE")
print("=" * 55)
print(f"  Images exploitables  : {len(df):,}")
print(f"  Classes              : {df[config.COL_LABEL].nunique()}")
print(f"  'Not sure' exclus    : {n_not_sure:,}")
print(f"  Images manquantes    : {n_missing:,}")
print(f"  Taille typique       : ~{stats_df['width'].median():.0f}"
      f"×{stats_df['height'].median():.0f} px")
print(f"  Poids médian fichier : {stats_df['file_size_kb'].median():.0f} KB")
print(f"  Ratio déséquilibre   : {counts.max()/counts.min():.1f}x")
print()
print("  Figures sauvegardées dans : outputs/plots/")
print()


# Sauvegarde du dataset nettoyé (sera réutilisé dans 02_encoding.py)
df[[config.COL_IMAGE, config.COL_LABEL, config.COL_KIDS, "path"]].to_csv(
    config.OUTPUTS_DIR / "dataset_clean.csv", index=False
)
print(f"\n Dataset nettoyé sauvegardé → outputs/dataset_clean.csv")

# %%

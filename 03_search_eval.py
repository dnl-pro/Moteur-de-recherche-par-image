# ============================================================
#  03_search_eval.py — Phases 4 & 5 : Recherche + Évaluation
#  Exécute chaque cellule avec Ctrl+Enter dans VS Code
# ============================================================

# %% [markdown]
# ## Phase 4 — Construction de l'index FAISS et moteur de requête
#
#   1. Construire l'index FAISS à partir des embeddings sauvegardés
#   2. Faire une première recherche manuelle
#   3. Visualiser les résultats
#
# ## Phase 5 — Évaluation quantitative
#   4. Precision@K (global)
#   5. Precision@K par classe
#   6. Matrice de similarité inter-classes
#   7. Analyse des erreurs (cas où le moteur se trompe)


# %% ── 0. Imports ─────────────────────────────────────────────────
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import matplotlib.gridspec as gridspec
from sklearn.metrics.pairwise import cosine_similarity
from PIL import Image
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

import config
from src.encoder  import ImageEncoder
from src.indexer  import FAISSIndexer
from src.searcher import VisualSearchEngine

config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor"  : "white",
    "axes.facecolor"    : "#f8f9fa",
    "axes.spines.top"   : False,
    "axes.spines.right" : False,
    "axes.grid"         : True,
    "grid.alpha"        : 0.3,
})

print("✅ Imports OK")


# %% ── 1. Construction de l'index FAISS ──────────────────────────
# Chargement des embeddings et métadonnées générés en Phase 3
embeddings = np.load(config.EMBEDDINGS_FILE).astype(np.float32)
metadata   = pd.read_csv(config.METADATA_FILE)

print(f"Embeddings chargés : {embeddings.shape}")
print(f"Métadonnées        : {len(metadata)} lignes")
print(f"Colonnes           : {metadata.columns.tolist()}")
print()

# Construction de l'index
indexer = FAISSIndexer()
indexer.build(embeddings, metadata)

# Sauvegarde de l'index sur le disque
# → plus besoin de reconstruire à chaque démarrage
indexer.save()


# %% ── 2. Chargement du moteur complet ───────────────────────────
# VisualSearchEngine = encodeur + index FAISS dans une seule interface
engine = VisualSearchEngine()
engine.load()

print("\nMoteur prêt.")
print(f"Images indexées : {engine.indexer.index.ntotal:,}")


# %% ── 3. Première recherche manuelle ────────────────────────────
# On prend une image du dataset comme requête
metadata["path"] = metadata["path"].apply(str)

query_row  = metadata.sample(1, random_state=10).iloc[0]
query_path = query_row["path"]
query_label = query_row["label"]

print(f"Image requête : {Path(query_path).name}")
print(f"Classe        : {query_label}")
print()

results = engine.search(query_path, top_k=8)
print(results.to_string(index=False))


# %% ── 4. Visualisation des résultats ────────────────────────────
def afficher_resultats(
    query_path: str,
    results: pd.DataFrame,
    titre: str = "Résultats de recherche",
    save_name: str = None,
):
    """
    Affiche l'image requête + les top-K résultats côte à côte.
    Code couleur : vert = bonne classe, rouge = mauvaise classe.
    """
    n     = len(results)
    ncols = n + 1
    fig, axes = plt.subplots(1, ncols, figsize=(3.0 * ncols, 4.0),
                              facecolor="white")

    # ── Image requête (bordure bleue) ──────────────────────────
    ax = axes[0]
    try:
        ax.imshow(Image.open(query_path).convert("RGB"))
    except Exception:
        ax.set_facecolor("#ddd")
    ax.set_title("🔍 Requête", color="#2563EB",
                 fontsize=9, fontweight="bold", pad=5)
    ax.axis("off")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor("#2563EB")
        spine.set_linewidth(2.5)

    # ── Résultats ───────────────────────────────────────────────
    true_label = Path(query_path).stem  # fallback si pas de label
    # récupère le vrai label depuis la requête
    match = metadata[metadata["path"] == str(query_path)]
    if not match.empty:
        true_label = match.iloc[0]["label"]

    for i, (_, row) in enumerate(results.iterrows()):
        ax    = axes[i + 1]
        correct = (row["label"] == true_label)
        color   = "#16a34a" if correct else "#dc2626"

        try:
            ax.imshow(Image.open(row["path"]).convert("RGB"))
        except Exception:
            ax.set_facecolor("#eee")

        ax.set_title(
            f"#{row['rank']}  {row['label']}\n"
            f"score : {row['score']:.3f}",
            color=color, fontsize=8, pad=5,
        )
        ax.axis("off")

    plt.suptitle(titre, fontsize=11, fontweight="bold", y=1.01)
    plt.tight_layout()

    if save_name:
        path = config.RESULTS_DIR / save_name
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"Figure sauvegardée → {path}")

    plt.show()


afficher_resultats(
    query_path, results,
    titre=f"Requête : {query_label}  —  ResNet50 + FAISS",
    save_name="recherche_exemple.png",
)


# %% ── 5. Demo : une requête par classe ──────────────────────────
classes = metadata["label"].unique()

for cls in classes[:4]:   # on affiche les 4 premières classes
    sample = metadata[metadata["label"] == cls].iloc[3]
    path   = sample["path"]
    res    = engine.search(path, top_k=6)
    afficher_resultats(
        path, res,
        titre=f"Classe : {cls}",
        save_name=f"demo_{cls.replace(' ', '_')}.png",
    )


# %% [markdown]
# ## Phase 5 — Évaluation quantitative
#
# Precision@K : parmi les K résultats retournés,
# quelle fraction a le même label que l'image requête ?
#
#   Precision@K = (nb résultats corrects parmi K) / K
#
# Valeur entre 0 (tous faux) et 1 (tous corrects).


# %% ── 6. Calcul Precision@K global ──────────────────────────────
K_VALUES = [1, 3, 5, 8, 10]
N_EVAL   = 200   # nombre de requêtes test

# Échantillon stratifié : on prend des images de chaque classe
eval_sample = (
    metadata
    .groupby("label", group_keys=False)
    .apply(lambda x: x.sample(
        min(len(x), max(1, N_EVAL // metadata["label"].nunique())),
        random_state=42,
    ))
    .reset_index(drop=True)
)

print(f"Évaluation sur {len(eval_sample)} requêtes "
      f"({metadata['label'].nunique()} classes)...")

results_eval = []

for _, row in tqdm(eval_sample.iterrows(),
                   total=len(eval_sample), desc="Évaluation"):
    path       = row["path"]
    true_label = row["label"]

    for k in K_VALUES:
        res = engine.search(path, top_k=k, exclude_self=True)
        if res.empty:
            continue
        correct = (res["label"] == true_label).sum()
        results_eval.append({
            "path"      : path,
            "true_label": true_label,
            "k"         : k,
            "precision" : correct / k,
        })

eval_df = pd.DataFrame(results_eval)

# Résumé global
summary = (
    eval_df.groupby("k")["precision"]
    .agg(["mean", "std"])
    .rename(columns={"mean": "P@K_mean", "std": "P@K_std"})
    .reset_index()
)

print("\n=== Precision@K (global) ===")
print(summary.round(3).to_string(index=False))


# %% ── 7. Graphique Precision@K ──────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(summary["k"], summary["P@K_mean"],
        marker="o", markersize=8, linewidth=2.5,
        color="#2563EB", label="Precision@K moyenne")

ax.fill_between(
    summary["k"],
    summary["P@K_mean"] - summary["P@K_std"],
    summary["P@K_mean"] + summary["P@K_std"],
    alpha=0.15, color="#2563EB", label="± 1 écart-type",
)

# Valeurs sur le graphique
for _, r in summary.iterrows():
    ax.annotate(f"{r['P@K_mean']:.2f}",
                xy=(r["k"], r["P@K_mean"]),
                xytext=(0, 10), textcoords="offset points",
                ha="center", fontsize=9, color="#1e40af")

ax.set_xlabel("K (nombre de résultats)", fontsize=11)
ax.set_ylabel("Precision@K", fontsize=11)
ax.set_ylim(0, 1.1)
ax.set_xticks(K_VALUES)
ax.set_title("Precision@K — Moteur de recherche visuel\n"
             "ResNet50 + FAISS IndexFlatIP",
             fontsize=12, fontweight="bold")
ax.legend()
plt.tight_layout()
plt.savefig(config.PLOTS_DIR / "10_precision_at_k.png",
            dpi=150, bbox_inches="tight")
plt.show()


# %% ── 8. Precision@5 par classe ─────────────────────────────────
per_class = (
    eval_df[eval_df["k"] == 5]
    .groupby("true_label")["precision"]
    .agg(["mean", "std", "count"])
    .sort_values("mean")
    .reset_index()
)

fig, ax = plt.subplots(figsize=(13, 5))
colors  = plt.cm.RdYlGn(per_class["mean"].values)

bars = ax.barh(per_class["true_label"], per_class["mean"],
               xerr=per_class["std"],
               color=colors, edgecolor="none",
               capsize=4, height=0.7)

ax.bar_label(bars, labels=[f"{v:.2f}" for v in per_class["mean"]],
             padding=6, fontsize=8)
ax.axvline(per_class["mean"].mean(), color="navy",
           linestyle="--", linewidth=1.5,
           label=f"Moyenne = {per_class['mean'].mean():.2f}")
ax.set_xlabel("Precision@5")
ax.set_xlim(0, 1.15)
ax.set_title("Precision@5 par classe",
             fontsize=12, fontweight="bold")
ax.legend()
plt.tight_layout()
plt.savefig(config.PLOTS_DIR / "11_precision_per_class.png",
            dpi=150, bbox_inches="tight")
plt.show()

print("Classes les plus faciles (moteur précis) :")
print(per_class.tail(3)[["true_label", "mean"]].to_string(index=False))
print("\nClasses les plus difficiles (moteur confus) :")
print(per_class.head(3)[["true_label", "mean"]].to_string(index=False))


# %% ── 9. Matrice de similarité inter-classes ─────────────────────
# Centroïde de chaque classe = moyenne de ses embeddings
classes    = sorted(metadata["label"].unique())
centroids  = []

for cls in classes:
    idx  = metadata[metadata["label"] == cls].index
    c    = embeddings[idx].mean(axis=0)
    c   /= np.linalg.norm(c)        # normalisation L2
    centroids.append(c)

centroids  = np.stack(centroids)    # (n_classes, 2048)
sim_matrix = cosine_similarity(centroids)   # (n_classes, n_classes)

fig, ax = plt.subplots(figsize=(11, 9))
im = ax.imshow(sim_matrix, cmap="YlOrRd", vmin=0, vmax=1)
plt.colorbar(im, ax=ax, label="Similarité cosinus")

ax.set_xticks(range(len(classes)))
ax.set_yticks(range(len(classes)))
ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)
ax.set_yticklabels(classes, fontsize=8)
ax.set_title("Matrice de similarité entre classes (centroïdes)",
             fontsize=12, fontweight="bold")

# Valeurs dans les cellules
for i in range(len(classes)):
    for j in range(len(classes)):
        ax.text(j, i, f"{sim_matrix[i,j]:.2f}",
                ha="center", va="center", fontsize=6.5,
                color="white" if sim_matrix[i, j] > 0.75 else "black")

plt.tight_layout()
plt.savefig(config.PLOTS_DIR / "12_similarity_matrix.png",
            dpi=150, bbox_inches="tight")
plt.show()

# Paires les plus confondues
pairs = [
    (classes[i], classes[j], sim_matrix[i, j])
    for i in range(len(classes))
    for j in range(i + 1, len(classes))
]
pairs.sort(key=lambda x: -x[2])
print("Paires de classes les plus similaires (risque de confusion) :")
for c1, c2, s in pairs[:5]:
    print(f"   {c1:20s} ↔ {c2:20s} : {s:.3f}")


# %% ── 10. Analyse des erreurs ────────────────────────────────────
# On cherche les cas où le top-1 est faux
print("⏳ Analyse des erreurs (P@1 = 0)...")

erreurs = []
for _, row in tqdm(eval_sample.iterrows(), total=len(eval_sample)):
    path       = row["path"]
    true_label = row["label"]
    res        = engine.search(path, top_k=1, exclude_self=True)
    if res.empty:
        continue
    predicted = res.iloc[0]["label"]
    if predicted != true_label:
        erreurs.append({
            "query_path" : path,
            "true_label" : true_label,
            "predicted"  : predicted,
            "score"      : res.iloc[0]["score"],
            "result_path": res.iloc[0]["path"],
        })

err_df = pd.DataFrame(erreurs)
taux_erreur = len(err_df) / len(eval_sample) * 100
print(f"\nTaux d'erreur P@1 : {taux_erreur:.1f}%  "
      f"({len(err_df)} / {len(eval_sample)} requêtes)")

if not err_df.empty:
    print("\nConfusions les plus fréquentes :")
    confusion = (
        err_df.groupby(["true_label", "predicted"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )
    print(confusion.head(8).to_string(index=False))


# %% ── 11. Visualisation de 4 erreurs ────────────────────────────
if not err_df.empty:
    sample_erreurs = err_df.head(4)
    for _, err in sample_erreurs.iterrows():
        res = engine.search(err["query_path"], top_k=5, exclude_self=True)
        afficher_resultats(
            err["query_path"], res,
            titre=(f"❌ Vrai : {err['true_label']}"
                   f"  →  Prédit : {err['predicted']}"),
            save_name=f"erreur_{err['true_label']}_vs_{err['predicted']}.png",
        )


# %% ── 12. Récapitulatif final ────────────────────────────────────
p1 = summary[summary["k"] == 1]["P@K_mean"].values[0]
p5 = summary[summary["k"] == 5]["P@K_mean"].values[0]

print()
print("=" * 55)
print("  RÉCAPITULATIF — PHASES 4 & 5 TERMINÉES")
print("=" * 55)
print(f"  Index FAISS      : {engine.indexer.index.ntotal:,} vecteurs")
print(f"  Precision@1      : {p1*100:.1f}%")
print(f"  Precision@5      : {p5*100:.1f}%")
print(f"  Taux d'erreur P@1: {taux_erreur:.1f}%")
print()
print("  Figures sauvegardées :")
print("    outputs/plots/10_precision_at_k.png")
print("    outputs/plots/11_precision_per_class.png")
print("    outputs/plots/12_similarity_matrix.png")
print("    outputs/search_results/")
# %%

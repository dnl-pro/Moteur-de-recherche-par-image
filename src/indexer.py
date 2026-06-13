"""
src/indexer.py — Index FAISS pour la recherche de similarité (Partie 2)

Rôle : stocker tous les embeddings et retrouver rapidement les plus proches
       d'un vecteur requête.

Pourquoi FAISS ?
    Une recherche naïve comparerait le vecteur requête aux N embeddings
    un par un → O(N) comparaisons. FAISS organise les vecteurs en mémoire
    pour faire ça en O(log N) ou même O(1) selon l'index choisi.

Index utilisé : IndexFlatIP
    - "Flat"  = stockage brut, pas de compression
    - "IP"    = Inner Product = produit scalaire
    - Puisque nos vecteurs sont L2-normalisés : IP = similarité cosinus
    - Recherche EXACTE : garantit les vrais plus proches voisins
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import faiss

import config


class FAISSIndexer:
    """
    Index FAISS encapsulé avec ses métadonnées.

    Attributs
    ---------
    index    : objet FAISS — stocke les vecteurs et fait la recherche
    metadata : DataFrame  — path + label pour chaque vecteur (même ordre)

    Utilisation
    -----------
        indexer = FAISSIndexer()
        indexer.build(embeddings, metadata)
        results = indexer.search(query_vec, top_k=8)
    """

    def __init__(self):
        self.index    = None
        self.metadata = None

    # ── Construction de l'index ───────────────────────────────────
    def build(self, embeddings: np.ndarray, metadata: pd.DataFrame) -> None:
        """
        Construit l'index à partir des embeddings et des métadonnées.

        Paramètres
        ----------
        embeddings : array (N, 2048) — vecteurs L2-normalisés en float32
        metadata   : DataFrame avec colonnes "path" et "label"
                     L'ordre doit correspondre à celui des embeddings.
        """
        embeddings = embeddings.astype(np.float32)
        n, dim     = embeddings.shape

        # IndexFlatIP : index exact par produit scalaire
        # dim = dimension des vecteurs (2048)
        self.index = faiss.IndexFlatIP(dim)

        # Ajout de tous les vecteurs dans l'index
        # Après ça, self.index.ntotal == N
        self.index.add(embeddings)

        self.metadata = metadata.reset_index(drop=True)

        print(f"✅ Index FAISS construit")
        print(f"   Vecteurs indexés : {self.index.ntotal:,}")
        print(f"   Dimension        : {dim}")
        print(f"   Type             : IndexFlatIP (produit scalaire exact)")

    # ── Recherche ─────────────────────────────────────────────────
    def search(
        self,
        query: np.ndarray,
        top_k: int = config.DEFAULT_TOP_K,
        exclude_path: str = None,
    ) -> pd.DataFrame:
        """
        Recherche les top_k images les plus similaires au vecteur requête.

        Paramètres
        ----------
        query        : array (2048,) — vecteur requête L2-normalisé
        top_k        : nombre de résultats à retourner
        exclude_path : chemin à exclure (évite de retourner la requête elle-même)

        Retourne
        --------
        DataFrame : rank | path | label | score
            score = similarité cosinus ∈ [0, 1]
        """
        # FAISS attend un array 2D : (1, 2048)
        query = query.astype(np.float32).reshape(1, -1)

        # Recherche des top_k+1 voisins
        # (+1 pour pouvoir exclure la requête si elle est dans la base)
        scores, indices = self.index.search(query, top_k + 1)

        # scores  : array (1, top_k+1) — scores de similarité décroissants
        # indices : array (1, top_k+1) — indices dans self.metadata

        rows = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:   # FAISS retourne -1 si moins de résultats que top_k
                continue
            row = self.metadata.iloc[idx]
            if exclude_path and str(row["path"]) == str(exclude_path):
                continue  # saute la requête elle-même
            rows.append({
                "path"  : row["path"],
                "label" : row["label"],
                "score" : round(float(score), 4),
            })
            if len(rows) == top_k:
                break

        result_df = pd.DataFrame(rows)
        result_df.insert(0, "rank", range(1, len(result_df) + 1))
        return result_df

    # ── Sauvegarde / chargement ───────────────────────────────────
    def save(self) -> None:
        """Sauvegarde l'index et les métadonnées sur le disque."""
        config.EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(config.FAISS_INDEX))
        self.metadata.to_csv(config.METADATA_FILE, index=False)
        print(f"💾 Index sauvegardé  → {config.FAISS_INDEX}")
        print(f"💾 Métadonnées       → {config.METADATA_FILE}")

    def load(self) -> None:
        """Charge l'index et les métadonnées depuis le disque."""
        if not config.FAISS_INDEX.exists():
            raise FileNotFoundError(
                f"Index introuvable : {config.FAISS_INDEX}\n"
                "Lance d'abord 02_encoding.py jusqu'à la fin."
            )
        self.index    = faiss.read_index(str(config.FAISS_INDEX))
        self.metadata = pd.read_csv(config.METADATA_FILE)
        print(f"✅ Index chargé : {self.index.ntotal:,} vecteurs")

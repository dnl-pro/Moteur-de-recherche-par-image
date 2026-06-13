"""
src/searcher.py — Moteur de recherche visuel (interface principale)

Combine l'encodeur et l'index FAISS dans une seule classe simple.

Utilisation
-----------
    engine = VisualSearchEngine()
    engine.load()
    results = engine.search("mon_image.jpg", top_k=8)
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from PIL import Image
from typing import Union

from .encoder import ImageEncoder
from .indexer import FAISSIndexer
import config


class VisualSearchEngine:
    """
    Moteur de recherche visuel de bout en bout.

    Deux modes d'utilisation :
      - build() : encode toutes les images + construit l'index (une seule fois)
      - load()  : charge un index déjà construit depuis le disque (rapide)
    """

    def __init__(self):
        self.encoder = ImageEncoder()
        self.indexer = FAISSIndexer()
        self._ready  = False

    def load(self) -> None:
        """Charge l'encodeur et l'index FAISS depuis le disque."""
        self.indexer.load()
        self._ready = True

    def search(
        self,
        query: Union[str, Path, Image.Image],
        top_k: int = config.DEFAULT_TOP_K,
        exclude_self: bool = True,
    ) -> pd.DataFrame:
        """
        Recherche les images les plus similaires à la requête.

        Paramètres
        ----------
        query       : chemin image (str/Path) ou objet PIL.Image
        top_k       : nombre de résultats
        exclude_self: True = exclut la requête si elle est dans la base

        Retourne
        --------
        DataFrame : rank | path | label | score
        """
        if not self._ready:
            raise RuntimeError(
                "Moteur non initialisé. Appelle load() d'abord."
            )

        # 1. Encoder la requête → vecteur (2048,)
        query_vec = self.encoder.encode_image(query)

        # 2. Chemin à exclure des résultats
        exclude = str(query) if (
            exclude_self and isinstance(query, (str, Path))
        ) else None

        # 3. Recherche dans l'index
        results = self.indexer.search(query_vec, top_k=top_k,
                                      exclude_path=exclude)
        return results

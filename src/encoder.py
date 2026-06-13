"""
src/encoder.py — Encodeur d'images (Partie 1 du projet)

Rôle : transformer une image en vecteur numérique (embedding).

Principe du Transfer Learning :
    ResNet50 a été entraîné sur ImageNet (1.2 million d'images, 1000 classes).
    Ses couches convolutionnelles ont appris à détecter des formes, textures,
    couleurs, motifs génériques. On retire uniquement la dernière couche
    (celle qui classifie en 1000 catégories) et on garde tout le reste.
    Ce qui sort = un vecteur de 2048 nombres qui résume visuellement l'image.

    Image (224×224×3)
        ↓  conv layers  (détection de formes, textures...)
        ↓  global average pooling
        →  vecteur ∈ ℝ²⁰⁴⁸  ← notre embedding
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from typing import Union

import config


class ImageEncoder(nn.Module):
    """
    Encodeur basé sur ResNet50 pré-entraîné sur ImageNet.

    Paramètres
    ----------
    device : torch.device ou None
        Si None, utilise le GPU si disponible, sinon CPU.

    Utilisation
    -----------
        encoder = ImageEncoder()
        vecteur = encoder.encode_image("image.jpg")   # → array (2048,)
    """

    def __init__(self, device: torch.device = None):
        super().__init__()

        # ── Choix du device ──────────────────────────────────────
        if device is None:
            self.device = (
                torch.device("cuda")
                if config.USE_GPU and torch.cuda.is_available()
                else torch.device("cpu")
            )
        else:
            self.device = device

        # ── Chargement de ResNet50 pré-entraîné ──────────────────
        # weights=... charge les poids officiels entraînés sur ImageNet
        backbone = models.resnet50(
            weights=models.ResNet50_Weights.IMAGENET1K_V2
        )

        # ResNet50 se décompose ainsi (de l'entrée vers la sortie) :
        #   [conv1, bn1, relu, maxpool,        ← extraction bas niveau
        #    layer1, layer2, layer3, layer4,   ← extraction haut niveau
        #    avgpool,                           ← résumé spatial → (2048,)
        #    fc]                                ← ← ON RETIRE ÇA
        #
        # list(backbone.children()) donne ces 10 éléments.
        # [:-1] = on prend tout SAUF le dernier (fc).
        self.encoder = nn.Sequential(*list(backbone.children())[:-1])
        self.encoder = self.encoder.to(self.device)

        # Mode inférence : désactive dropout et batchnorm en mode train
        # (on n'entraîne pas, on fait seulement de l'encodage)
        self.encoder.eval()

        # ── Preprocessing ImageNet ───────────────────────────────
        # Toutes les images doivent être normalisées avec les mêmes
        # statistiques que celles utilisées lors de l'entraînement ImageNet.
        # Sinon le modèle "voit" une distribution qu'il ne connaît pas.
        self.transform = transforms.Compose([
            transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
            transforms.ToTensor(),           # [0,255] → [0.0, 1.0]
            transforms.Normalize(
                mean=config.IMAGENET_MEAN,   # soustrait la moyenne ImageNet
                std=config.IMAGENET_STD,     # divise par l'écart-type ImageNet
            ),
        ])

    # ── Méthode forward (appelée par PyTorch) ────────────────────
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Passe un batch de tenseurs dans le réseau.

        x : Tensor (batch, 3, 224, 224)
        → Tensor (batch, 2048)
        """
        # self.encoder(x) retourne (batch, 2048, 1, 1)
        # .flatten(start_dim=1) aplatit → (batch, 2048)
        features = self.encoder(x)
        return features.flatten(start_dim=1)

    # ── Encodage d'une seule image ───────────────────────────────
    def encode_image(self, image: Union[str, Path, Image.Image]) -> np.ndarray:
        """
        Encode une image en vecteur normalisé L2.

        Paramètres
        ----------
        image : chemin (str/Path) ou objet PIL.Image

        Retourne
        --------
        numpy array (2048,) — vecteur L2-normalisé (norme = 1.0)
        """
        # Chargement si c'est un chemin
        if isinstance(image, (str, Path)):
            image = Image.open(image).convert("RGB")

        # Preprocessing + ajout dimension batch : (3, 224, 224) → (1, 3, 224, 224)
        tensor = self.transform(image).unsqueeze(0).to(self.device)

        # Inférence sans calcul de gradient (économise mémoire)
        with torch.no_grad():
            embedding = self.forward(tensor)           # (1, 2048)

            # Normalisation L2 : divise le vecteur par sa norme
            # Après ça : ||embedding||₂ = 1.0
            # Intérêt : le produit scalaire entre deux vecteurs normalisés
            # est exactement la similarité cosinus → valeur entre -1 et 1
            embedding = nn.functional.normalize(embedding, p=2, dim=1)

        return embedding.squeeze(0).cpu().numpy()      # (2048,)

    # ── Encodage d'un batch (pour le pipeline) ───────────────────
    def encode_batch(self, tensors: torch.Tensor) -> np.ndarray:
        """
        Encode un batch de tenseurs déjà preprocessés.

        tensors : Tensor (batch, 3, 224, 224)
        → numpy array (batch, 2048) — normalisé L2
        """
        tensors = tensors.to(self.device)
        with torch.no_grad():
            embeddings = self.forward(tensors)
            embeddings = nn.functional.normalize(embeddings, p=2, dim=1)
        return embeddings.cpu().numpy()

    def __repr__(self):
        return (
            f"ImageEncoder("
            f"backbone=ResNet50, "
            f"dim={config.EMBEDDING_DIM}, "
            f"device={self.device})"
        )

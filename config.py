"""
config.py — Configuration centrale du projet
Tous les chemins et paramètres sont définis ici.
Modifie uniquement ce fichier si tu changes de machine ou de dataset.
"""

from pathlib import Path

# ─── Racine du projet ─────────────────────────────────────────────
# Path(__file__).resolve().parent = dossier qui contient config.py
BASE_DIR = Path(__file__).resolve().parent

# ─── Dataset ──────────────────────────────────────────────────────
DATASET_DIR = BASE_DIR / "clothing-dataset"
IMAGE_DIR   = DATASET_DIR / "images"
CSV_PATH    = DATASET_DIR / "images.csv"

# Colonnes du CSV
COL_IMAGE  = "image"       # UUID de l'image (sans extension)
COL_LABEL  = "label"       # classe du vêtement
COL_KIDS   = "kids"        # True / False
COL_SENDER = "sender_id"   # non utilisé

# Extension des fichiers image
IMAGE_EXT = ".jpg"

# Labels à exclure (images sans étiquette fiable)
LABEL_IGNORE = ["Not sure"]

# ─── Dossiers générés automatiquement ────────────────────────────
EMBEDDINGS_DIR  = BASE_DIR / "embeddings"
EMBEDDINGS_FILE = EMBEDDINGS_DIR / "embeddings.npy"
METADATA_FILE   = EMBEDDINGS_DIR / "metadata.csv"
FAISS_INDEX     = EMBEDDINGS_DIR / "faiss_index.bin"

OUTPUTS_DIR = BASE_DIR / "outputs"
PLOTS_DIR   = OUTPUTS_DIR / "plots"
RESULTS_DIR = OUTPUTS_DIR / "search_results"

# ─── Modèle d'encodage ───────────────────────────────────────────
MODEL_NAME    = "resnet50"
EMBEDDING_DIM = 2048

# Normalisation ImageNet (obligatoire pour tout modèle pré-entraîné ImageNet)
IMAGE_SIZE    = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# ─── Pipeline d'encodage ─────────────────────────────────────────
BATCH_SIZE  = 32
NUM_WORKERS = 0     # 0 = désactivé (plus stable sur Windows)

# ─── Moteur de recherche ─────────────────────────────────────────
DEFAULT_TOP_K = 8
SIMILARITY    = "cosine"    # "cosine" ou "l2"

# ─── GPU ─────────────────────────────────────────────────────────
USE_GPU = True      # passe à False si tu n'as pas de carte NVIDIA

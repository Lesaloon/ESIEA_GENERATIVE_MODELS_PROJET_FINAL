"""Outils fournis pour le sujet 1 (chargement de MVTec AD, affichage, représentations DINOv2).
Vous pouvez les utiliser tels quels ; le cœur du travail est dans le notebook."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

ICI = Path(__file__).resolve().parent


def charger_mvtec(racine, categorie, taille=128):
    """Charge une catégorie de MVTec AD, images réduites à taille x taille, valeurs dans [0, 1].

    Renvoie un dictionnaire :
      X_train  (n, taille, taille, 3)  images NORMALES d'entraînement (train/good)
      X_test   (m, taille, taille, 3)  images de test
      y_test   (m,)  0 = normale, 1 = défectueuse
      type_test (m,) nom du dossier de test ('good', 'crack', 'scratch'...)
      M_test   (m, taille, taille)  masque des pixels défectueux (0 pour les images normales)
    """
    d = Path(racine) / categorie
    if not (d / "train" / "good").exists():
        raise FileNotFoundError(f"{d}/train/good introuvable : téléchargez la catégorie « {categorie} » "
                                "sur https://www.mvtec.com/company/research/datasets/mvtec-ad et décompressez-la dans "
                                f"{Path(racine).resolve()}")
    lire = lambda f, mode="RGB": np.asarray(Image.open(f).convert(mode).resize((taille, taille), Image.BILINEAR),
                                            dtype=np.float32) / 255.0
    X_train = np.stack([lire(f) for f in sorted((d / "train" / "good").glob("*.png"))])
    X_test, y_test, type_test, M_test = [], [], [], []
    for sous in sorted((d / "test").iterdir()):
        for f in sorted(sous.glob("*.png")):
            X_test.append(lire(f)); type_test.append(sous.name); y_test.append(int(sous.name != "good"))
            m = d / "ground_truth" / sous.name / (f.stem + "_mask.png")
            M_test.append(lire(m, "L") > 0.5 if m.exists() else np.zeros((taille, taille), bool))
    return {"X_train": X_train, "X_test": np.stack(X_test), "y_test": np.array(y_test),
            "type_test": np.array(type_test), "M_test": np.stack(M_test)}


def grille(images, titres=None, colonnes=8, taille=1.6, cmap=None):
    """Affiche une grille d'images (tableaux numpy)."""
    n = len(images); lignes = (n + colonnes - 1) // colonnes
    fig, axes = plt.subplots(lignes, colonnes, figsize=(colonnes * taille, lignes * taille * 1.15), squeeze=False)
    for i, ax in enumerate(axes.ravel()):
        ax.axis("off")
        if i < n:
            ax.imshow(images[i], cmap=cmap)
            if titres is not None:
                ax.set_title(titres[i], fontsize=8)
    plt.tight_layout(); plt.show()


def vecteurs_dinov2(images, lot=32):
    """Représentations DINOv2-small (384 nombres par image, normalisées) d'images (n, h, w, 3) dans [0, 1].
    Premier appel : téléchargement du modèle (environ 90 Mo)."""
    import torch
    from transformers import AutoImageProcessor, AutoModel
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
    modele = AutoModel.from_pretrained("facebook/dinov2-small").eval()
    sorties = []
    with torch.no_grad():
        for i in range(0, len(images), lot):
            entree = proc(images=[(x * 255).astype(np.uint8) for x in images[i:i + lot]], return_tensors="pt")
            sorties.append(modele(**entree).pooler_output.numpy())
    E = np.concatenate(sorties)
    return E / np.linalg.norm(E, axis=1, keepdims=True)

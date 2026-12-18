# ESIEA — Projet final de modèles génératifs

Les supports du projet et les jeux de données sont conservés localement.

## Sujet 1 — Contrôle qualité visuel

Depuis la racine du dépôt, avec `uv` :

```sh
uv venv --python 3.12 .env
uv pip install --python .env/bin/python -r requirements.txt
.env/bin/jupyter lab projet_sujet1.ipynb
```

Le notebook utilise la catégorie [`bottle` de MVTec AD](https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/bottle.tar.xz) par défaut. Si elle est absente, décompressez l’archive dans `data/` pour obtenir `data/bottle/train/good/`. Les poids de DINOv2 sont téléchargés au premier appel.

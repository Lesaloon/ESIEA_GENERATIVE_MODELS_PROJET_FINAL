# Contrôle qualité visuel sans exemples de défauts

Projet individuel du module **AI Mastery — Modèles génératifs** à l’ESIEA.

En fin de chaîne, on photographie chaque bouteille. On a beaucoup d’images de bouteilles intactes, mais trop peu de défauts différents pour entraîner un classifieur. J’ai comparé trois façons de partir des photos normales pour décider quelles bouteilles envoyer au contrôle manuel.

## Trois façons de repérer une bouteille atypique

J’ai utilisé les photos industrielles de la catégorie `bottle` de **MVTec AD** :

- **Plus proche voisin en pixels** : je prends des photos réduites à 32 × 32 pixels et mesure la distance à la photo intacte la plus proche. Cette méthode sert de point de comparaison.
- **Autoencodeur convolutif (PyTorch)** : le réseau apprend à reconstruire des photos de bouteilles intactes. Sur une nouvelle photo, la carte d’erreur montre les zones où la reconstruction diffère de l’original ; la moyenne de la carte donne le score.
- **DINOv2 + kNN (scikit-learn)** : DINOv2 résume chaque photo par un vecteur. Le score est la moyenne des distances aux cinq photos normales les plus proches dans cet espace.

Le seuil d’alerte est fixé à partir de photos intactes mises de côté. J’ai répété l’expérience avec trois tirages différents de ces photos, en gardant les 83 images du test officiel pour l’évaluation.

## Ce qui a marché

Sur ce jeu de test, **DINOv2 + kNN** fait le meilleur tri : **97,9 % des défauts détectés** et **8,3 % des bouteilles intactes signalées** en moyenne. Son aire sous la courbe ROC est de **0,996**, contre **0,928** pour la comparaison en pixels.

L’autoencodeur donne un exemple utile de ce qui peut mal se passer : sur une petite cassure, la carte d’erreur réagit au bon endroit, mais l’écart moyen sur toute la photo reste sous le seuil. La bouteille passe donc sans alerte.

Le [rapport PDF avec les matrices de confusion](rapport/rapport.pdf) revient sur ces erreurs et sur le compromis entre défauts ratés et contrôles inutiles. Le [notebook exécuté](projet_sujet1.ipynb) permet de retrouver le code et les résultats détaillés.

## Reproduire l’expérience

Depuis la racine du dépôt, avec `uv` :

```sh
uv venv --python 3.12 .env
uv pip install --python .env/bin/python -r requirements.txt
.env/bin/jupyter lab projet_sujet1.ipynb
```

Téléchargez la catégorie [`bottle` de MVTec AD](https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/bottle.tar.xz) et décompressez-la dans `data/` pour obtenir `data/bottle/train/good/`. Le jeu de données n’est pas inclus dans le dépôt. Le notebook tourne sur CPU ; les poids de DINOv2 sont téléchargés au premier appel.

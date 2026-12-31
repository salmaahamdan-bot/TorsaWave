# TorsaWave

Projet 13 — Rotation de polarisation par torsade de guide d'ondes

Réalisé par **Salma Hamdan** et **Ferdaous Daoued**, filière GSR.

Application Web sur une torsade de guide WR-90 qui fait tourner la polarisation de 90° à 10 GHz.

## Lancer l'application

Ouvrir `index.html` dans un navigateur (double-clic). Aucune installation.

Pour modifier l'application :
 éditer `web/gabarit.html` ou `web/moteur.js`, puis `python web/construire.py`.
`python web/comparer.py` vérifie que le moteur JavaScript et `torsade.py` concordent (nécessite Node.js).

Pour les scripts Python : `pip install -r requirements.txt`.

## Fichiers

| Fichier | Rôle |
|---|---|
| `index.html` | Application Web autonome |
| `web/` | Sources de l'application |
| `torsade.py` | Modèle électromagnétique et optimisation |
| `validation_fem.py`, `.csv` | Validation par éléments finis 3D (`pip install ngsolve`) |
| `test_torsade.py` | Tests : `python -m pytest` |

L'objectif de réflexion manque dans l'énoncé reçu : |S₁₁| ≤ −20 dB est une hypothèse, modifiable dans l'application.
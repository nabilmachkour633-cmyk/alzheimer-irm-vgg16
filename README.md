# PFM : détection des stades de la maladie d’Alzheimer par IRM

Projet de fin de module (Deep Learning) : classification d’images IRM en quatre classes (NonDemented, VeryMildDemented, MildDemented, ModerateDemented) par transfer learning avec **VGG16**, avec visualisation Grad-CAM et application Streamlit de démonstration.

**Auteurs :** Mouhssine Tiraoui, Othmane Mestour, Nabil Machkour (2025/2026)

## Contenu
- `Nootbook.ipynb` : exploration, prétraitement, entraînement, évaluation et Grad-CAM.
- `app.py` : application NeuroDiag.

## Exécution
Le notebook est prévu pour Google Colab : adaptez les chemins vers le dataset IRM (non fourni) avant de l’exécuter.

Pour l’application, placez `meilleur_modele_vgg16.keras` (non fourni) à côté de `app.py`, puis :

```bash
pip install streamlit tensorflow opencv-python pillow numpy
streamlit run app.py
```

## Résultats
Accuracy de **validation** : 89,46 % (loss 0,2671).

## Limites
- Les effectifs du dataset indiquent qu’il était probablement augmenté avant la séparation entraînement/validation. Des copies d’une même image peuvent se trouver des deux côtés (data leakage), ce qui surestime le score.
- Il n’y a pas de jeu de test indépendant, ni de séparation par patient.
- Cette application est une démonstration académique et ne doit pas servir au diagnostic médical.

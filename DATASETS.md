# Jeu de données — feuilles de maïs RGB–thermique

- Notice et licence : https://doi.org/10.6084/m9.figshare.28388018.v1
- Archive RGB.zip : https://ndownloader.figshare.com/files/52260374
- Archive IFR.zip : https://ndownloader.figshare.com/files/52260368

Le script prepare.py télécharge ces deux archives et contrôle leurs empreintes.
Le pilote sélectionne les vues FLIR originales et attend 633 paires.

## Sources RGB auxiliaires

- PlantVillage, dossier des images originales en couleur : https://github.com/spMohanty/PlantVillage-Dataset/tree/master/raw/color
- PlantDoc, corpus recadré de classification : https://github.com/pratikkayal/PlantDoc-Dataset

Télécharger les archives depuis Code → Download ZIP et les extraire. Utiliser
PlantVillage/raw/color et la racine de Cropped-PlantDoc. Le kit filtre les
dossiers de maïs. Les étiquettes externes servent uniquement à repérer l'espèce
dans les noms de dossiers. Leurs classes de maladies ne sont pas transposées
aux étiquettes d'infestation de la chenille légionnaire d'automne. Ces sources
ne fournissent pas de paires thermiques pour ce pipeline. Respecter les
conditions de réutilisation des images de chaque dépôt.

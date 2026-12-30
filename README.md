# Fusion RGB–thermique sur feuilles de maïs

## Installation et données

Depuis ce dossier, sous Ubuntu ou WSL avec Python 3.11 ou 3.12 :

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python smoke_test.py
    python prepare.py --download --data data --out prepared

En cas de blocage du téléchargement, utiliser les liens de DATASETS.md, placer
les deux ZIP Figshare dans data/ et relancer sans --download. Extraire aussi
les sources RGB auxiliaires indiquées dans DATASETS.md. PlantDoc est facultatif.

    python experiment.py --prepared prepared --plantvillage /chemin/PlantVillage/raw/color --plantdoc /chemin/PlantDoc --out results_extended
    python -m pip freeze > environnement_experimental.txt

Sans arguments PlantVillage ou PlantDoc, la commande compare la référence et
l'augmentation sur le maïs seul. L'option --limit fixe le plafond RGB par
source externe. Le plafond par défaut est 2000.

## Ce que les autres données apportent

Une PCA apprise exclusivement sur les images RGB externes projette des
descripteurs locaux calculés sur une grille 4 × 4. Ses composantes enrichissent
les descripteurs du RGB dans les branches RGB et fusion. Aucun label externe
de maladie n'entraîne le classifieur d'infestation. Aucun canal thermique
n'est synthétisé. Les doublons binaires sont retirés dans les sources
auxiliaires combinées. Les images du test maïs servent uniquement à l'inférence.
Pour une publication, contrôler aussi le recouvrement visuel entre corpus,
y compris les images recompressées. L'ablation auxiliaire additionne l'effet
des descripteurs locaux et celui de l'apprentissage externe. Une ablation
avec descripteurs locaux ajustés sur les seuls plis maïs permettrait de les isoler.

## Augmentation et évaluation

Le kit compare quatre politiques : aucune, miroir commun, miroir et recadrage
communs, puis ce même traitement avec une variation d'intensité RGB de ±8 %.
Le recadrage commun conserve le même support sur la grille de chaque modalité.
Le pipeline ne corrige pas un éventuel désalignement initial. Les intensités
thermiques ne subissent aucun changement photométrique. Une copie est ajoutée
par paire d'entraînement pour les politiques actives. Les variantes sont
calculées de façon déterministe et indexées par paire. Seules celles des
indices d'entraînement entrent dans la fonction fit. Chaque politique
est sélectionnée sur le F1 de fusion obtenu hors pli interne. Les plis
externes restent identiques entre conditions et sont évalués sur les originaux.

Les expériences sont : référence, augmentation, RGB auxiliaire, et leur
combinaison. Le nombre de paires de test reste celui du corpus Figshare.
Les 39 blocs peuvent partager une date. L'évaluation ne lève donc pas
le confondement classe–date. Il faut un corpus apparié avec plusieurs sessions
et les deux classes par session pour une conclusion sur des dates indépendantes.

## Fichiers à transmettre pour le manuscrit

- results_extended/results.json : métriques et politiques retenues par pli.
- results_extended/*_oof.csv : prédictions par paire, bloc, étiquette et pli,
  y compris la décision d'activer la fusion.
- environnement_experimental.txt : versions installées.

Le kit utilise le F1 de la classe positive. Les sorties agrégées donnent aussi
l'exactitude et les changements de décision de la porte. L'archive ne contient
aucun résultat prétendant avoir été obtenu sur les téléchargements réels.

## Portes centrées sur le RGB

Les nouvelles colonnes rgb_margin_gate et rgb_learned_gate contiennent deux
règles qui conservent le RGB lorsque le RGB et la fusion sont d'accord.

- Règle de marge : sur un désaccord, sélectionner la fusion si sa marge
  absolue dépasse celle du RGB après division par la médiane de chaque
  branche sur les prédictions internes.
- Porte apprise : sur les désaccords internes, estimer la probabilité que la
  fusion prédise la bonne classe par régression logistique régularisée à deux
  marges. La fusion est retenue au-dessus de 0,5. Si un pli a moins de dix
  désaccords, ou moins de trois exemples d'une des deux issues, il utilise
  la règle de marge. Ce seuil est une convention de ce pilote, fixée avant test.

results.json indique la règle utilisée par pli et le nombre de désaccords
internes. Il donne pour chaque porte les corrections et dégradations face
au RGB et le bilan du sélecteur idéal, calculé après coup avec les étiquettes
de test. Ce sélecteur sert de borne descriptive et ne participe à aucun
entraînement. Les CSV hors pli donnent les décisions et les activations.

## Profondeur expérimentale : ablations et robustesse

Le scénario rgb_local_maize ajoute les mêmes descripteurs sur grille et une PCA
de 16 composantes au maximum. Cette PCA est réajustée dans chaque entraînement
interne et externe. Comparer reference → rgb_local_maize pour le gain des
descripteurs locaux, puis rgb_local_maize → rgb_auxiliary pour la source
d'apprentissage de la projection. Faire chaque contraste sur le même modèle.

Ajouter --robustness à experiment.py et choisir un nouveau dossier --out.
Les trois perturbations sont appliquées aux tests externes seulement :
- rgb_low_light : amplitude RGB réduite à 55 %.
- thermal_noise : bruit gaussien d'écart-type 12 niveaux sur JPEG 8 bits.
- thermal_shift : translation horizontale de six pixels thermiques avec
  remplissage par le bord.

Les entraînements et validations internes de ces scénarios restent propres.
Les intensités sont des niveaux de stress artificiels fixés à l'avance.
Comparer chaque modèle perturbé à son homologue propre et la porte à la
fusion systématique sous la même perturbation. Les baisses de F1 mesurent la
sensibilité à ces contrôles sur le corpus. Elles ne constituent pas une
validation sur une nouvelle caméra ni sur de nouvelles dates.

Exemple de contraste apparié, candidat puis référence :

    python compare.py results_extended/rgb_auxiliary_oof.csv fusion results_extended/rgb_local_maize_oof.csv fusion

Le bootstrap rééchantillonne les blocs à l'intérieur de chaque date et garde
les prédictions fixées. Son intervalle est descriptif pour les dates observées.
Veiller à préciser les contrastes principaux avant de consulter les résultats.

## Étude comparative des portes et des augmentations

Trois portes centrées sur le RGB complètent la marge simple et la logistique
sur désaccords. rgb_conservative_gate exige un avantage de marge normalisée
strictement supérieur à 0,25. rgb_all_gain_gate entraîne une logistique
multiclasse sur tous les exemples internes, y compris les égalités, puis
active la fusion seulement sur les désaccords avec gain attendu positif.
rgb_soft_class_gate apprend à mélanger les scores RGB et fusion pour réduire
la perte logistique de classification. Elle ne prend pas de décision binaire
d'activation. Son champ activated est donc nul au sens JSON (null).

Trois augmentations s'ajoutent aux politiques historiques :
- rotation : angle commun aux vues, tiré uniformément entre −8° et +8° ;
- rgb_light : variation RGB seule de ±8 %, géométrie inchangée ;
- thermal_noise_train : bruit gaussien d'écart-type 4 niveaux sur le JPEG
  thermique. Ce réglage simule un bruit de rendu, sans modèle radiométrique.

Les amplitudes et seuils sont des paramètres pilotes fixés avant le test.
Pour croiser chaque porte avec chaque politique fixe :

    python experiment.py --prepared prepared --plantvillage data/PlantVillage_Mais/raw/color --augmentation-grid --out results_portes

Les conditions reference et rgb_auxiliary sont les témoins sans augmentation.
Les conditions suffixées __train_... appliquent chacune une politique fixe.
L'option --extended-augmentation étend la sélection interne de politique
dans les conditions optimisées. --robustness ajoute les perturbations de test
précédemment décrites aux conditions propres de référence, PCA maïs et RGB
auxiliaire. Pour une première lecture, comparer les portes dans rgb_auxiliary,
puis comparer les augmentations à porte fixée. Les multiples contrastes sont
exploratoires si les comparaisons principales n'ont pas été fixées au préalable.

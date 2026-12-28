# medtech

Simulations de gestes chirurgicaux sur tissu mou, pour apprendre et tester des idées.
**Modèles pédagogiques, pas un outil clinique.** Les propriétés des tissus sont en partie des hypothèses, signalées en tête de chaque script.

## Projets

- `capsulorhexis/` : ouverture ronde de 5 mm dans la membrane avant du cristallin (opération de la cataracte).

## Lancer

```powershell
py -m pip install -r requirements.txt
cd capsulorhexis
py capsulorhexis.py      # niveau 0, quelques minutes
py niveau1.py            # niveau 1, figure et tableau, moins d'une minute
py niveau1.py --tests    # refait les 360 essais, 10 à 20 minutes
```

Les équations sont expliquées dans [capsulorhexis/MATHS.md](capsulorhexis/MATHS.md).

## Étapes du capsulorhexis

- [x] Niveau 0 : déformation, déchirure, contrôle et IA, chacun dans son modèle
- [x] Niveau 1 : le robot pilote la membrane calculée, et non plus la version simplifiée
- [ ] Niveau 2 : tissu réaliste (non linéaire, bombé, propriétés mesurées)
- [ ] Niveau 3 : SOFA en 3D, avec pince, contacts et caméra
- [ ] Niveau 4 : apprentissage par renforcement, testé hors des conditions apprises
- [ ] Niveau 5 : essai physique sur faux tissu

## Ce que le niveau 1 a montré

Tissu remaillé autour de la vraie coupure à chaque pas, 12 essais par point, tension donnée en étirement du bord.

- Jusqu'à 11 % d'étirement, tous les contrôleurs réussissent. À 12 %, 4 essais sur 72. À 13 %, aucun.
- Réapprendre les réglages sur ce tissu ne déplace pas cette limite.
- Le résultat du niveau 0 « mesurer la force aide » ne se transfère pas : à 10 %, l'écart est de 0,075 mm avec la position seule contre 0,167 mm avec la force (0,102 mm après réapprentissage).

Limites : membrane plane et linéaire, énergie du lambeau ajoutée sans couplage, contact des lèvres ignoré, ténacité supposée, arrêt à 345 degrés. Les forces à la pointe sont justes à quelques % près (comparaison avec la théorie et avec le bilan d'énergie).

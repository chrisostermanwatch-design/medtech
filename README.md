# medtech

Simulations de gestes chirurgicaux sur tissu mou, pour apprendre et tester des idées.
**Modèles pédagogiques, pas un outil clinique.** Les propriétés des tissus sont en partie des hypothèses, signalées en tête de chaque script.

## Projets

- `capsulorhexis/` : ouverture ronde de 5 mm dans la membrane avant du cristallin (opération de la cataracte).

## Lancer

```powershell
py -m pip install -r requirements.txt
cd capsulorhexis
py capsulorhexis.py
```

## Étapes du capsulorhexis

- [x] Niveau 0 : déformation, déchirure, contrôle et IA, chacun dans son modèle
- [ ] Niveau 1 : le robot pilote la membrane calculée, plus la version simplifiée
- [ ] Niveau 2 : tissu réaliste (non linéaire, bombé, propriétés mesurées)
- [ ] Niveau 3 : SOFA en 3D, avec pince, contacts et caméra
- [ ] Niveau 4 : apprentissage par renforcement, testé hors des conditions apprises
- [ ] Niveau 5 : essai physique sur faux tissu

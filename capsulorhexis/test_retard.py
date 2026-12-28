"""Expérience : à partir de quel retard d'image le robot perd-il le contrôle ?"""
import numpy as np
import capsulorhexis as c

fam, _ = c.charger("poids_controleurs.npz")
tension = np.full(300, 0.8)          # 300 essais, membrane bien tendue

for retard in range(4, 11):          # 1 pas = 0,05 mm de déchirure
    print(f"\nRetard : {retard * 0.05:.2f} mm")
    for nom, controleurs in fam.items():
        reussite = [100 * c.rollout(p, tension, 4242, delay=retard)["ok"].mean()
                    for p in controleurs]
        print(f"  {nom} : {np.mean(reussite):.0f} % de réussite")

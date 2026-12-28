# Les mathématiques du niveau 1

Chaque section indique la fonction du code (`niveau1.py`, ou `capsulorhexis.py` pour le niveau 0).

## 1. La membrane : minimiser une énergie

Inconnue : un déplacement $u:\Omega\to\mathbb R^2$ sur le disque de rayon $R=5$, privé de la coupure. Déformation : $\varepsilon(u)=\tfrac12(\nabla u+\nabla u^T)$. On cherche le minimum de

$$U(u)=\frac12\int_\Omega \varepsilon(u):C\,\varepsilon(u)\,dx,\qquad u(x)=\bar\varepsilon\,x \text{ sur le bord extérieur.}$$

$\bar\varepsilon$ est l'étirement (0,10 pour 10 %). $C$ est la loi de Hooke en contraintes planes ($E=5$, $\nu=0{,}45$). La coupure est un bord libre. $U$ est quadratique et strictement convexe une fois le bord fixé (inégalité de Korn), donc le minimum existe et est unique.

**Conséquence utile :** le problème est linéaire, donc $u$ est proportionnel à $\bar\varepsilon$. On résout pour $\bar\varepsilon=1$ puis on multiplie.

## 2. Éléments finis (`mailler`, `pointe`)

On triangule $\Omega$ et on cherche $u$ continue, affine par triangle. Sur un triangle $e$ d'aire $A_e$, $\varepsilon=B_e\,u_e$ avec $B_e$ constante. Alors

$$U=\tfrac12 u^TKu,\qquad K=\sum_e A_e\,B_e^TC\,B_e .$$

On impose les noeuds du bord et on résout $K_{ll}u_l=-K_{lb}u_b$. $K_{ll}$ est symétrique définie positive et creuse. Pour ouvrir la coupure, chaque noeud de la coupure est dédoublé : un exemplaire par lèvre. Le maillage est refait à chaque pas, avec des mailles de 0,04 mm à la pointe.

## 3. La singularité à la pointe

Au voisinage de la pointe, les solutions de l'élasticité avec deux lèvres libres se développent en $r^{n/2}$. Le terme dominant donne

$$u\sim\sqrt r,\qquad \sigma(r,\theta)=\frac{1}{\sqrt{2\pi r}}\left(K_1\,s^{(1)}(\theta)+K_2\,s^{(2)}(\theta)\right)+O(1).$$

$K_1$ mesure l'ouverture, $K_2$ le glissement. La contrainte est infinie à la pointe, mais l'énergie reste finie, car $\sigma:\varepsilon\sim 1/r$ est intégrable en dimension 2. Toute l'information utile tient dans ces **deux nombres**.

L'énergie libérée par unité de longueur, si la déchirure continue tout droit, est (Irwin)

$$G=-\frac{dU}{da}=\frac{K_1^2+K_2^2}{E}.$$

## 4. Extraire K1 et K2 (`pointe`)

Lire une singularité sur un maillage est imprécis. On utilise une intégrale d'interaction avec les champs exacts $u^{(m)}$ du mode $m$ pur (`williams`) :

$$K_m=\frac E2\int\left(\sigma_{ij}\,\partial_1u^{(m)}_i+\sigma^{(m)}_{ij}\,\partial_1u_i-\sigma:\varepsilon^{(m)}\,\delta_{1j}\right)\partial_jq\;dx .$$

$q$ vaut 1 près de la pointe, 0 au delà de 0,36 mm. Le vecteur entre parenthèses est à divergence nulle, donc le résultat ne dépend pas du choix de $q$ (pour une coupure droite près de la pointe), et on évite la zone singulière.

**Contrôles faits :** coupure droite comparée à $K_1=\sigma\sqrt{\pi a}$ (écart de 3 à 6 %), et $G$ comparé à $-dU/da$ calculé par différence d'énergie (accord à environ 10 %, la différence d'énergie étant elle même bruitée).

## 5. Et si la déchirure tourne ? (`G_tissu`)

Si elle dévie d'un angle $\theta$ :

$$k_1=\cos^2\tfrac\theta2\left(K_1\cos\tfrac\theta2-3K_2\sin\tfrac\theta2\right),\qquad k_2=\tfrac12\cos\tfrac\theta2\left(K_1\sin\theta+K_2(3\cos\theta-1)\right)$$

$$g(\theta)=\frac{\bar\varepsilon^2}{E\,\Gamma}\left(k_1^2+k_2^2\right)\ \text{ si } k_1>0,\quad 0\text{ sinon.}$$

$\Gamma$ est la ténacité, l'énergie nécessaire pour déchirer. Ces formules sont une approximation (premier ordre pour les grands angles). Le tissu se déchire seul dès que $\max g\ge1$.

## 6. Le travail de la pince

Lambeau souple et inextensible, tiré dans la direction unitaire $w$ (angle $\psi$). Quand la pointe avance de $da$ dans la direction $t$ (angle $\theta$), elle bouge de $t\,da$ et libère une longueur $da$ de lambeau, alignée sur $w$. La pince se déplace donc de $(t+w)\,da$, et le travail vaut

$$F\,w\cdot(t+w)\,da=F\,(1+\cos(\theta-\psi))\,da .$$

On pose $f=F/(\Gamma h)$, avec $h$ l'épaisseur.

## 7. La loi de propagation

Griffith : la déchirure avance quand l'énergie libérée atteint 1 dans une direction. La pince tire juste assez, donc

$$f=\min_\theta\frac{1-g(\theta)}{1+\cos(\theta-\psi)},\qquad \theta^*=\arg\min .$$

Sans tension ($g=0$), on trouve $\theta^*=\psi$ et $f=\tfrac12$ : la déchirure suit la pince.

## 8. Quel angle de traction faut il ? (`angle_necessaire`)

On veut que la déchirure parte dans la direction $\theta$. Posons $\delta=\theta-\psi$. À l'optimum, $g(\theta)+f(1+\cos\delta)=1$ et la dérivée est nulle :

$$g'(\theta)=f\sin\delta .$$

En divisant, $\dfrac{g'}{1-g}=\dfrac{\sin\delta}{1+\cos\delta}=\tan\dfrac\delta2$, d'où

$$\boxed{\;\psi=\theta-2\arctan\frac{g'(\theta)}{1-g(\theta)}\;}$$

Pour que ce soit un maximum local de l'énergie et pas un minimum, il faut de plus

$$g''(\theta)<f\cos\delta ,$$

et que ce maximum soit global.

## 9. Pourquoi il y a un mur vers 12 %

Quand $\bar\varepsilon$ augmente, $1-g$ diminue et il faut tirer de plus en plus vers le centre. Deux conditions peuvent alors casser :

- **le maximum global** : un maximum rival, côté centre (vers 58 degrés ou plus), dépasse celui qu'on veut. C'est ce qui casse en premier, à partir de 12 % ;
- **le maximum local** : $g''<f\cos\delta$ n'est plus vraie. Cela n'arrive qu'à partir de 13 %.

Au delà du mur, la direction voulue reste un maximum local, mais plus le plus haut : la déchirure **saute** par dessus. En faisant varier $\psi$, le maximum passe de l'autre côté sans jamais s'arrêter sur la bonne direction.

Remarque : la formule de $g$ est coupée à zéro quand $k_1\le0$, ce qui crée une marche vers 58 degrés. Sans cette coupure (en gardant le glissement seul), le mur reste à 12 %. Mais le rival se trouve à un grand angle, là où les formules de la section 5 sont les moins sûres.

Calculé sur 60 positions le long du cercle idéal, avec l'angle de braquage nécessaire pour suivre le cercle :

| Étirement | Angle de traction maximal requis | Positions où aucun angle ne marche |
|---|---|---|
| 10 % | 1,05 rad (60°) | 0 sur 60 |
| 11 % | 1,31 rad (75°) | 0 sur 60 |
| 11,9 % | 1,57 rad (90°) | 0 sur 60 |
| 12 % | 1,60 rad (92°) | 1 sur 60 |
| 12,5 % | | 15 sur 60 |
| 13 % | | 22 sur 60 |

Les simulations complètes échouent entre 11 et 12 %. Le code limite l'angle de traction à 1,5 rad : on pouvait soupçonner cette butée d'être la cause. Avec une butée à 2,8 rad, le même PID échoue même à 11 % (0 sur 12), donc l'élargir n'aide pas ce contrôleur, et la théorie dit qu'au delà de 12 % aucun angle ne suffit partout.

## 10. La dynamique et le contrôle (`essai`)

Avec $s$ la longueur déchirée, $\varphi$ le cap et $L=0{,}3$ mm (hypothèse) :

$$p'(s)=(\cos\varphi,\sin\varphi),\qquad \varphi'(s)=\theta^*/L .$$

Sur le cercle de rayon $R_0=2{,}5$, il faut $\varphi'=1/R_0$, donc $\theta^*=L/R_0=0{,}12$ rad.

Le robot voit la position avec un retard de 0,2 mm et du bruit. Il corrige

$$\psi=\text{tangente}+a_1e_r+a_2e_\varphi+a_3\int e_r\,ds+a_0,$$

borné à 1,5 rad, avec $e_r$ l'écart de rayon et $e_\varphi$ l'écart de cap. La version « force » ajoute une combinaison linéaire de $f$ et de la variation de $e_r$. Le réseau ajoute au PID $\sum_j v_j\tanh(w_j\cdot o)$, avec 8 neurones et 6 entrées $o$. L'imperfection de la main est un bruit autorégressif $x_{k+1}=0{,}9\,x_k+\sqrt{1-0{,}81}\,\sigma\,\xi_k$, de variance stationnaire $\sigma^2$.

## 11. L'apprentissage (`reapprendre`)

Entropie croisée, sans gradient. À chaque génération, on tire 32 jeux de paramètres selon $\mathcal N(\mu,\mathrm{diag}(\sigma^2))$, on garde les 8 meilleurs, puis on déplace $\mu$ et $\sigma$ à moitié vers leur moyenne et leur écart type. 120 générations. Le coût est l'écart quadratique au cercle, plus une pénalité si le robot dépasse 0,4 mm ou perd la déchirure.

## 12. Ce qui est exact, approché ou supposé

- **Exact :** les sections 7 et 8, une fois le modèle admis.
- **Approché :** les éléments finis, les formules de la section 5, l'addition des énergies du lambeau et de la membrane (le couplage est négligé), l'élasticité linéaire à 12 % de déformation.
- **Supposé :** $E$, $\Gamma$, $L$, une membrane plate et homogène.

## Exercices

1. Vérifier que $g(0)=\bar\varepsilon^2(K_1^2+K_2^2)/(E\Gamma)$, puis montrer que $g'(0)=-2\bar\varepsilon^2K_1K_2/(E\Gamma)$. Que dit le signe sur le côté où part la déchirure ?
2. Refaire la section 7 avec $g$ constante. Vers où part la déchirure ?
3. Montrer que $\varepsilon=0$ entraîne un mouvement de corps rigide. En déduire que $K_{ll}$ est inversible.
4. Linéariser la dynamique autour du cercle pour un PID sans retard. À quelle condition sur $a_1$ et $a_2$ est elle stable ? (prendre $g=0$)

"""Niveau 1 : le robot pilote une membrane calculee par elements finis.

A chaque pas, la membrane est remaillee autour de la vraie coupure, puis on calcule
les facteurs d'intensite K1 et K2 a la pointe : ils disent ou la tension du tissu
veut emmener la dechirure. Au niveau 0, cet effet etait une formule supposee.
Unites : mm, N, MPa. Modele pedagogique, PAS un outil clinique.

Encore simplifie : membrane plane et elastique lineaire, lambeau suppose souple et
inextensible, son energie s'ajoute a celle de la membrane (couplage neglige),
tenacite supposee. Le calcul s'arrete a 345 degres, avant la jonction finale.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')          # chaque essai sur un coeur
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from scipy.spatial import Delaunay, cKDTree
import capsulorhexis as c
R,E,NU,GAMMA,C=c.R,c.E,c.NU,c.GAMMA,c.C
HT=.04                                              # taille des mailles a la pointe (mm)
taille=lambda d:np.clip(.22*d,HT,.4)

def reechantillonne(ch):
    """Points de la coupure, serres pres de la pointe (dernier point)."""
    s=np.r_[0,np.cumsum(np.hypot(*np.diff(ch,axis=0).T))]; L=s[-1]; out=[L]
    while out[-1]>0:
        h=min(taille(L-out[-1]),.25); out.append(out[-1]-h)
    q=np.array(out[:-1]); q=np.r_[q[q>.5*min(taille(L),.25)],0.][::-1]
    return np.c_[np.interp(q,s,ch[:,0]),np.interp(q,s,ch[:,1])]

def mailler(ch):
    F=reechantillonne(np.asarray(ch,float)); tip=F[-1]; n=len(F)
    rad=[HT]; 
    while rad[-1]<2*R+1: rad.append(rad[-1]+.87*taille(rad[-1]))
    def cercle(i,r):
        m=max(6,int(2*np.pi*r/taille(r))); a=2*np.pi*(np.arange(m)+.5*(i%2))/m
        return tip+r*np.c_[np.cos(a),np.sin(a)]
    B=np.concatenate([cercle(i,r) for i,r in enumerate(rad)])
    bord=[0.]                                       # bord exterieur, pas adapte a la distance
    while bord[-1]<2*np.pi:
        p=R*np.array([np.cos(bord[-1]),np.sin(bord[-1])]); bord.append(bord[-1]+min(taille(np.hypot(*(p-tip))),.3)/R)
    a=np.array(bord[:-1])*2*np.pi/bord[-1]; O=R*np.c_[np.cos(a),np.sin(a)]
    B=B[np.hypot(*B.T)<R-.5*np.minimum(taille(np.hypot(*(B-tip).T)),.3)]
    esp=np.r_[np.hypot(*np.diff(F,axis=0).T),0]; esp=np.maximum(esp,np.r_[0,esp[:-1]])
    d,j=cKDTree(F).query(B); B=B[d>.72*esp[j]]
    P=np.concatenate([F,O,B]); T=c.tri_ok(P,Delaunay(P).simplices,lambda x:np.ones(len(x),bool))
    ed=np.sort(np.concatenate([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]),1); a1=set(map(tuple,ed[(ed[:,1]-ed[:,0]==1)&(ed[:,1]<n)]))
    if len(a1)!=n-1: raise RuntimeError('coupure mal maillee')
    v=np.diff(F,axis=0); an=np.arctan2(v[:,1],v[:,0]); cen=P[T].mean(1); T2=T.copy()
    for k in range(3):                              # dedouble les noeuds : une levre de chaque cote
        i=T[:,k]; m=np.where((i>0)&(i<n-1))[0]; i=i[m]; w=cen[m]-F[i]; ac=np.arctan2(w[:,1],w[:,0])
        g=(ac-an[i])%(2*np.pi)<(an[i-1]+np.pi-an[i])%(2*np.pi); T2[m[g],k]=len(P)+i[g]-1
    P=np.concatenate([P,F[1:-1]]); return P,T2,np.arange(n,n+len(O)),tip,an[-1]

MU,KA=E/2/(1+NU),(3-NU)/(1+NU)
def williams(x,mode):
    r=np.hypot(*x.T); t=np.arctan2(x[:,1],x[:,0]); s,k=np.sin(t/2),np.cos(t/2); a=np.sqrt(r/2/np.pi)/2/MU
    return (a[:,None]*np.c_[k*(KA-1+2*s*s),s*(KA+1-2*k*k)] if mode==1 else a[:,None]*np.c_[s*(KA+1+2*k*k),-k*(KA-1-2*s*s)])
def grad_w(x,mode,e=1e-6):
    return np.stack([(williams(x+d,mode)-williams(x-d,mode))/2/e for d in (np.array([e,0]),np.array([0,e]))],2)
def contr(G):
    s=np.c_[G[:,0,0],G[:,1,1],G[:,0,1]+G[:,1,0]]@C; return np.stack([s[:,0],s[:,2],s[:,2],s[:,1]],1).reshape(-1,2,2)

def pointe(ch,r1=.12,r2=.36,energie=False):
    """K1, K2 (MPa mm^.5) pour un etirement de bord de 1, par integrale d'interaction."""
    P,T,out,tip,phi=mailler(ch); A,g=c.grads(P,T); B=c.Bplane(T,g); dof=np.stack([2*T,2*T+1],2).reshape(len(T),6)
    Ke=np.einsum('eva,vw,ewb->eab',B,C,B)*A[:,None,None]; N=2*len(P)
    K=sp.csr_matrix((Ke.ravel(),(np.repeat(dof,6,1).ravel(),np.tile(dof,(1,6)).ravel())),shape=(N,N))
    u=np.zeros(N); u[2*out]=P[out,0]; u[2*out+1]=P[out,1]; fr=np.setdiff1d(np.unique(dof),np.r_[2*out,2*out+1])
    u[fr]=spsolve(K[fr][:,fr].tocsc(),-(K@u)[fr],permc_spec='MMD_AT_PLUS_A'); Q=np.array([[np.cos(phi),np.sin(phi)],[-np.sin(phi),np.cos(phi)]])
    X=(P-tip)@Q.T; r=np.hypot(*X.T); q=np.clip((r2-r)/(r2-r1),0,1); s=np.where(np.ptp(q[T],axis=1)>0)[0]
    gl=g[s]@Q.T; G=np.einsum('eai,eaj->eij',u.reshape(-1,2)[T[s]]@Q.T,gl); S=contr(G); dq=np.einsum('ea,eaj->ej',q[T[s]],gl); cen=X[T[s]].mean(1); Kf=[]
    for m in (1,2):
        Ga=grad_w(cen,m); Sa=contr(Ga); W=np.einsum('eij,eij->e',S,Ga)
        I=np.einsum('eij,ei,ej->e',S,Ga[:,:,0],dq)+np.einsum('eij,ei,ej->e',Sa,G[:,:,0],dq)-W*dq[:,0]; Kf.append((I*A[s]).sum()*E/2)
    k=np.array(Kf)
    if np.abs(k).max()>60: raise RuntimeError('maille degeneree')
    if energie=='champ': return P,T,u.reshape(-1,2)
    return (k,phi,.5*u@(K@u)) if energie else (k,phi)

def G_tissu(k,th):
    """Energie liberee par la membrane si la dechirure devie d'un angle th."""
    a,b=np.cos(th/2),np.sin(th/2); k1=a*a*(k[0]*a-3*k[1]*b); k2=.5*a*(k[0]*np.sin(th)+k[1]*(3*np.cos(th)-1))
    return np.where(k1>0,(k1**2+k2**2)/E,0)/GAMMA

def pointe_sure(ch):
    """Si un maillage rate, on recommence avec une coupure raccourcie d'un cheveu."""
    for d in (0,.004,-.004,.009,-.009):
        q=ch.copy(); v=q[-1]-q[-2]; q[-1]=q[-1]+d*v/np.hypot(*v)
        try: return pointe(q)
        except RuntimeError: pass
    raise RuntimeError('maillage impossible')

DEP=np.radians(12)                                  # amorce deja faite : fente puis 12 degres d'arc
def essai(policy,etirement,graine,delay=4,nmeas=.05,eye=.15,nang=6.,fin=np.radians(345),butee=1.5,avance=None):
    """Un capsulorhexis complet. etirement : tension du tissu (0.1 = bord etire de 10 %).
    butee : angle maximal (rad) entre la traction et la tangente. avance(angle) : correction anticipee.
    Memes capteurs, retard, bruit et reglages qu'au niveau 0 ; seul le tissu change."""
    rng=np.random.default_rng(graine); R0,DS,LZ=c.R0,c.DS,c.LZ; z=np.linspace(0,DEP,12)
    ch=np.concatenate([[[0,0],[.5*R0,0]],R0*np.c_[np.cos(z),np.sin(z)]]); p=ch[-1]; phi=DEP+np.pi/2
    turn=DEP; integ=ou=last=0.; fz=.5; buf=[]; journal=[]; ph=rng.uniform(0,2*np.pi); wl=rng.uniform(3,8); da=rng.uniform(0,2*np.pi); etat='inacheve'
    for i in range(int(3*2*np.pi*R0/DS)):
        k,_=pointe_sure(ch); k=k*etirement
        off=eye*np.sin(2*np.pi*i*DS/wl+ph)*np.array([np.cos(da),np.sin(da)])
        buf.append((p+off+nmeas*rng.normal(size=2),phi+.05*rng.normal(),fz)); pm,phm,fm=buf[max(0,i-delay)]
        al=np.arctan2(pm[1],pm[0]); er=np.hypot(*pm)-R0; eh=c.wrap(phm-al-np.pi/2); integ=np.clip(integ+er*DS,-1,1)
        o=np.array([[er/.25,eh/.3,integ/.5,(fm-.5)/.2,(er-last)/.1,1.]]); last=er
        psi=al+np.pi/2+np.clip(policy(o)[0]+(avance(turn) if avance else 0),-butee,butee); ou=.9*ou+np.sqrt(1-.81)*np.radians(nang)*rng.normal()
        g=G_tissu(k,c.KINK); th=phi+c.KINK
        if g.max()>=1: j=g.argmax(); fz=0.          # le tissu se dechire tout seul
        else: q=(1-g)/np.maximum(1+np.cos(th-psi-ou),1e-3); j=q.argmin(); fz=q[j]
        phi+=c.KINK[j]*(1-np.exp(-DS/LZ)); be=np.arctan2(p[1],p[0]); p=p+DS*np.array([np.cos(phi),np.sin(phi)])
        ch=np.r_[ch,[p]]; turn+=c.wrap(np.arctan2(p[1],p[0])-be); r=np.hypot(*p); journal.append((turn,r,fz,g.max(),*k))
        if r>4.2 or r<1: etat='perdu'; break
        if turn>=fin: etat='fini'; break
    J=np.array(journal); e=J[:,1]-R0
    return dict(ok=etat=='fini' and np.abs(e).max()<.5,etat=etat,rms=np.sqrt((e**2).mean()),mx=np.abs(e).max(),J=J,ch=ch,seul=(J[:,2]==0).mean())

def angle_necessaire(k,th=c.LZ/c.R0,h=1e-4):
    """Angle de traction (rad, vers le centre) pour que la dechirure parte dans la direction th.
    g'(th)=f sin(th-psi) et f=(1-g)/(1+cos(th-psi)) donnent tan((th-psi)/2)=g'/(1-g).
    Renvoie nan si cette direction n'est pas le vrai minimum : aucun angle ne marche."""
    g=lambda t:float(G_tissu(k,np.array([t]))[0]); d=2*np.arctan((g(th+h)-g(th-h))/2/h/(1-g(th))); psi=th-d
    G=G_tissu(k,c.KINK); q=(1-G)/np.maximum(1+np.cos(c.KINK-psi),1e-3)
    return psi if G.max()<1 and abs(c.KINK[q.argmin()]-th)<.08 else np.nan

# ---------- reapprentissage sur un modele rapide cale sur la membrane ----------
def table_K(n=60):
    """K1, K2 le long d'un cercle parfait : sert de modele rapide pour apprendre."""
    a=np.linspace(DEP,np.radians(345),n); K=[]
    for g in a:
        z=np.linspace(0,g,max(3,int(g*60))); K.append(pointe_sure(np.concatenate([[[0,0],[.5*c.R0,0]],c.R0*np.c_[np.cos(z),np.sin(z)]]))[0])
    return a,np.array(K)

def rollout_rapide(policy,et,graine,tab,delay=4,nmeas=.05,eye=.15,nang=6.):
    """Comme essai(), en lot, avec K lu dans la table (n essais a la fois)."""
    rng=np.random.default_rng(graine); n=len(et); R0,DS,LZ=c.R0,c.DS,c.LZ; fin=np.radians(345)
    p=np.tile(R0*np.array([np.cos(DEP),np.sin(DEP)]),(n,1)); phi=np.full(n,DEP+np.pi/2); turn=np.full(n,DEP)
    go=np.ones(n,bool); lost=np.zeros(n,bool); integ=np.zeros(n); ou=np.zeros(n); last=np.zeros(n); fz=np.full(n,.5); buf=[]; err=[]
    ph=rng.uniform(0,2*np.pi,n); wl=rng.uniform(3,8,n); da=rng.uniform(0,2*np.pi,n); thk=c.KINK
    a,b=np.cos(thk/2),np.sin(thk/2); M1=np.c_[a**3,-3*a*a*b]; M2=np.c_[.5*a*np.sin(thk),.5*a*(3*np.cos(thk)-1)]
    for i in range(int(4.5*np.pi*R0/DS)):
        off=eye*np.sin(2*np.pi*i*DS/wl+ph)[:,None]*np.c_[np.cos(da),np.sin(da)]
        buf.append((p+off+nmeas*rng.normal(size=(n,2)),phi+.05*rng.normal(size=n),fz.copy())); pm,phm,fm=buf[max(0,i-delay)]
        al=np.arctan2(pm[:,1],pm[:,0]); er=np.hypot(*pm.T)-R0; eh=c.wrap(phm-al-np.pi/2); integ=np.clip(integ+er*DS,-1,1)
        o=np.c_[er/.25,eh/.3,integ/.5,(fm-.5)/.2,(er-last)/.1,np.ones(n)]; last=er
        psi=al+np.pi/2+np.clip(policy(o),-1.5,1.5); ou=.9*ou+np.sqrt(1-.81)*np.radians(nang)*rng.normal(size=n)
        k=np.c_[np.interp(turn,tab[0],tab[1][:,0]),np.interp(turn,tab[0],tab[1][:,1])]*et[:,None]
        k1=k@M1.T; g=np.where(k1>0,(k1**2+(k@M2.T)**2)/E,0)/GAMMA
        q=(1-g)/np.maximum(1+np.cos(phi[:,None]+thk-(psi+ou)[:,None]),1e-3); seul=g.max(1)>=1
        j=np.where(seul,g.argmax(1),q.argmin(1)); fz=np.where(seul,0,q[np.arange(n),j])
        phi=np.where(go,phi+thk[j]*(1-np.exp(-DS/LZ)),phi); be=np.arctan2(p[:,1],p[:,0]); p=p+(go*DS)[:,None]*np.c_[np.cos(phi),np.sin(phi)]
        turn=turn+c.wrap(np.arctan2(p[:,1],p[:,0])-be); r=np.hypot(*p.T); err.append(np.where(go,r-R0,np.nan)); lost|=go&((r>4.2)|(r<1)); go&=~lost&(turn<fin)
    e=np.array(err); mx=np.nanmax(abs(e),0); return dict(ok=~lost&~go&(mx<.5),mx=mx,rms=np.sqrt(np.nanmean(e**2,0)),lost=lost|go)

def reapprendre(genre,w0,base,graine,tab,gens=120,pop=32,m=32,emax=.145):
    """Meme methode et meme budget qu'au niveau 0. genre : 'pid', 'lin6' ou 'net'."""
    make={'pid':c.pid,'lin6':c.lin6,'net':lambda w:c.net(w,base)}[genre]
    mu=np.array(w0,float); sd=np.full(len(mu),.25 if genre=='net' else .3); rng=np.random.default_rng(graine)
    for g in range(gens):
        X=mu+sd*rng.normal(size=(pop,len(mu))); X[0]=mu; et=np.tile(rng.uniform(.04,emax,m),pop)
        J=c.cost(rollout_rapide(c.popwrap(make,X,m),et,1000*graine+g,tab)).reshape(pop,m).mean(1); el=X[J.argsort()[:8]]
        mu=.5*mu+.5*el.mean(0); sd=.5*sd+.5*(el.std(0)+.02)
    return mu

# ---------- tests et figure ----------
ICI=os.path.dirname(os.path.abspath(__file__)); ETIR=(.06,.10,.11,.12,.13); NT=12
def controleurs():
    f0,_=c.charger(os.path.join(ICI,'poids_controleurs.npz')); z=np.load(os.path.join(ICI,'poids_niveau1.npz'))
    n={'Position seule (PID)':[c.pid(w) for w in z['pid']],'Position + force, linéaire':[c.lin6(w) for w in z['lin6']],
       'Position + force, réseau':[c.net(w,z['base']) for w in z['net']]}
    return {**{('ancien',k):v for k,v in f0.items()},**{('nouveau',k):v for k,v in n.items()}},(z['table_a'],z['table_k'])
def _app(a): return reapprendre(*a)
def entrainer(sortie=None,gens=120):
    from multiprocessing import Pool
    z=np.load(os.path.join(ICI,'poids_controleurs.npz')); tab=table_K()
    J=[(g,z[g][i],z['base'],i+11,tab,gens) for g in ('net','pid','lin6') for i in range(3)]
    with Pool() as p: W=p.map(_app,J,chunksize=1)
    np.savez(sortie or os.path.join(ICI,'poids_niveau1.npz'),base=z['base'],net=W[:3],pid=W[3:6],lin6=W[6:],table_a=tab[0],table_k=tab[1])
def _un(a):
    cle,e,g=a; r=essai(controleurs()[0][cle][g%3],e,5000+g); return a,(r['ok'],r['mx'],r['rms'],r['seul'],r['etat'])
def tests():
    """Tous les controleurs sur la membrane calculee. Essai g : meme oeil, memes bruits pour tous."""
    from multiprocessing import Pool
    J=[(k,e,g) for e in ETIR for k in controleurs()[0] for g in range(NT)]
    with Pool() as p: res=dict(p.imap_unordered(_un,J,chunksize=2))
    cles=list(controleurs()[0]); ok=np.array([[[res[(k,e,g)][0] for g in range(NT)] for e in ETIR] for k in cles]); mx,rms,seul=(np.array([[[res[(k,e,g)][i] for g in range(NT)] for e in ETIR] for k in cles]) for i in (1,2,3))
    np.savez(os.path.join(ICI,'resultats_niveau1.npz'),cles=np.array([' | '.join(k) for k in cles]),etir=ETIR,ok=ok,mx=mx,rms=rms,seul=seul); affiche()
def affiche():
    z=np.load(os.path.join(ICI,'resultats_niveau1.npz')); print('Essais reussis sur',NT,'| ecart typique median (mm), etirements',z['etir'])
    for i,k in enumerate(z['cles']): print(f'{k:38s}',z['ok'][i].sum(1),np.round(np.median(z['rms'][i],1),3))
def figure(sortie='niveau1.png'):
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.titlesize':11,'axes.spines.top':False,'axes.spines.right':False,'axes.titlelocation':'left','legend.frameon':False,'legend.fontsize':9})
    P=controleurs()[0]; pid=P[('ancien','Position seule (PID)')][0]; t=np.linspace(0,2*np.pi,300); z=np.load(os.path.join(ICI,'resultats_niveau1.npz'))
    fig,ax=plt.subplots(2,2,figsize=(11,9.6),layout='constrained'); ax=ax.ravel()
    A=[essai(pid,.10,5000+g) for g in range(3)]; B=[essai(pid,.13,5000+g) for g in range(3)]
    ch=A[0]['ch']; ch=ch[:2+12+130]; p,T,u=pointe(ch,energie='champ'); x=p+.1*u
    ax[0].triplot(*x.T,T,color='#0072B2',lw=.35); ax[0].plot(*x[len(reechantillonne(ch))-1],'o',color='#D55E00',ms=6,label='Pointe de la déchirure'); ax[0].legend(loc='upper left',bbox_to_anchor=(0,1.02))
    ax[0].set_title('1. Membrane calculée, bord étiré de 10 %')
    ax[1].plot(R*np.cos(t),R*np.sin(t),'k',lw=1)
    for S,col,n in ((A,'#0072B2','Étirement 10 %'),(B,'#D55E00','Étirement 13 %')):
        for i,r in enumerate(S): ax[1].plot(*r['ch'][2:].T,color=col,lw=1.2,label=n if i==0 else None)
    ax[1].plot(c.R0*np.cos(t),c.R0*np.sin(t),'k--',lw=1.2,label='Cercle visé'); ax[1].set_title('2. Même robot (PID), 3 essais par tension'); ax[1].legend(loc='center')
    for a in ax[:2]: a.set_aspect('equal'); a.set_xlabel('x (mm)'); a.set_ylabel('y (mm)')
    st={'Position seule (PID)':('#6B6B6B','s'),'Position + force, linéaire':('#0072B2','o'),'Position + force, réseau':('#CC79A7','^')}; e=100*z['etir']
    for i,k in enumerate(z['cles']):
        gen,n=k.split(' | '); col,mk=st[n]; neuf=gen=='nouveau'; kw=dict(color=col,marker=mk,ls='--' if neuf else '-',mfc='w' if neuf else col,ms=6,label=n+(', réappris' if neuf else ''))
        ax[2].plot(e+(i-2.5)*.06,z['ok'][i].sum(1),**kw); m=e<11.5; q=np.percentile(z['rms'][i],[25,50,75],axis=1)[:,m]
        ax[3].errorbar(e[m]+(i-2.5)*.09,q[1],[q[1]-q[0],q[2]-q[1]],capsize=2,**{**kw,'ls':'none'})
    ax[2].axvline(14,color='k',ls=':',lw=1); ax[2].text(13.9,6,'le tissu se déchire seul',rotation=90,ha='right',va='center'); ax[2].set_xlim(5.6,14.4)
    ax[2].set_ylabel('Essais réussis sur 12'); ax[2].set_title('3. Tous les robots lâchent entre 11 et 12 %'); ax[2].set_ylim(-.5,12.8)
    ax[3].set_ylabel('Écart typique au cercle (mm)'); ax[3].set_ylim(0,.29); ax[3].set_title('4. Précision quand ça réussit (médiane, quartiles)'); ax[3].legend(ncols=2,loc='upper center',fontsize=8.5)
    for a in ax[2:]: a.set_xlabel('Étirement du tissu au bord (%)')
    fig.savefig(sortie,dpi=170); return fig

if __name__=='__main__':
    import sys
    if '--entrainer' in sys.argv: entrainer()       # environ 7 min sur 2 coeurs
    if '--tests' in sys.argv: tests()               # 15 a 20 min sur 2 coeurs
    affiche(); figure()

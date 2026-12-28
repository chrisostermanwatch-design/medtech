"""Capsulorhexis : quatre problemes de physique, du tissu mou au controle.
Unites : mm, N, MPa. Modele pedagogique, PAS un outil clinique.
HYPOTHESES : elasticite lineaire (la vraie capsule est non lineaire), epaisseur
uniforme, tenacite GAMMA supposee (aucune valeur mesuree utilisee).
"""
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from scipy.spatial import Delaunay

R, H = 5.0, 0.015            # rayon et epaisseur de la membrane
E, NU = 5.0, 0.45            # module et Poisson (hypotheses, voir en tete)
GAMMA = 1.0                  # tenacite, N/mm (hypothese)
C = E/(1-NU**2)*np.array([[1,NU,0],[NU,1,0],[0,0,(1-NU)/2]])

# ---------- maillages ----------
def tri_ok(P, T, keep):
    a = P[T]; ar = .5*((a[:,1,0]-a[:,0,0])*(a[:,2,1]-a[:,0,1])-(a[:,2,0]-a[:,0,0])*(a[:,1,1]-a[:,0,1]))
    T = T.copy(); T[ar<0] = T[ar<0][:,[0,2,1]]
    return T[(abs(ar)>1e-7) & keep(a.mean(1))]
def disk(n):
    P=[[0,0]]
    for i in range(1,n+1):
        m=6*i; t=2*np.pi*(np.arange(m)+.5*(i%2))/m; P+=list(np.c_[np.cos(t),np.sin(t)]*R*i/n)
    P=np.array(P); return P, tri_ok(P,Delaunay(P).simplices,lambda c:np.ones(len(c),bool))
def grads(P,T):
    a=P[T]; D=np.stack([a[:,1]-a[:,0],a[:,2]-a[:,0]],2); A=.5*np.linalg.det(D)
    Di=np.linalg.inv(D); g=np.stack([-Di[:,0]-Di[:,1],Di[:,0],Di[:,1]],1)   # (nel,3 noeuds,2)
    return A,g

# ---------- 1. deformation : membrane 3D en grandes rotations (Newton) ----------
def membrane(P,T,s0,fixed,zfix,p=0.,X=None,it=60):
    """s0 : pretension (MPa). fixed : noeuds bloques, zfix : leur hauteur."""
    n=len(P); A,g=grads(P,T); S0=np.array([s0,s0,0.])
    x=np.c_[P,np.zeros(n)] if X is None else X.copy()
    x[fixed,:2]=P[fixed]; x[fixed,2]=zfix
    dof=(3*T[:,:,None]+np.arange(3)).reshape(len(T),9)
    I=np.repeat(dof,9,1).ravel(); J=np.tile(dof,(1,9)).ravel()
    free=np.setdiff1d(np.arange(3*n),(3*fixed[:,None]+np.arange(3)).ravel())
    fz=np.zeros(3*n); np.add.at(fz,3*T+2,(p*A/3)[:,None]*np.ones(3))
    def forces(x):
        F=np.einsum('eai,eaj->eij',x[T],g)                       # 3x2
        G=.5*(np.einsum('eki,ekj->eij',F,F)-np.eye(2))
        S=S0+np.c_[G[:,0,0],G[:,1,1],2*G[:,0,1]]@C
        B=np.stack([np.einsum('ea,ek->eak',g[:,:,0],F[:,:,0]),np.einsum('ea,ek->eak',g[:,:,1],F[:,:,1]),
          np.einsum('ea,ek->eak',g[:,:,0],F[:,:,1])+np.einsum('ea,ek->eak',g[:,:,1],F[:,:,0])],1).reshape(len(T),3,9)
        fi=np.zeros(3*n); np.add.at(fi,dof,np.einsum('eva,ev->ea',B,S)*(A*H)[:,None])
        return fi,S,B
    for k in range(it):
        fi,S,B=forces(x); r=fz-fi; res=np.abs(r[free]).max()
        if res<1e-10: break
        Sm=np.stack([S[:,0],S[:,2],S[:,2],S[:,1]],1).reshape(-1,2,2)
        geo=np.einsum('eai,eij,ebj->eab',g,Sm,g)
        K=np.einsum('eva,vw,ewb->eab',B,C,B)+np.einsum('eab,ij->eaibj',geo,np.eye(3)).reshape(len(T),9,9)
        K=sp.csr_matrix(((K*(A*H)[:,None,None]).ravel(),(I,J)))[free][:,free]
        d=spsolve(K.tocsc(),r[free]); s=min(1,.3/np.abs(d).max()); y=x.ravel(); y[free]+=s*d; x=y.reshape(-1,3)
    assert res<1e-8, res
    sI=(S[:,0]+S[:,1])/2+np.sqrt(((S[:,0]-S[:,1])/2)**2+S[:,2]**2)
    return x,fi-fz,sI

# ---------- 2. dechirure ----------
def Bplane(T,g):
    B=np.zeros((len(T),3,6)); B[:,0,0::2]=g[:,:,0]; B[:,1,1::2]=g[:,:,1]; B[:,2,0::2]=g[:,:,1]; B[:,2,1::2]=g[:,:,0]
    return B
def griffith(rho,nt=48,nr=60):
    """Demi disque perce (rayon rho), fissure radiale nette sur l'axe x.
    Energie elastique U(a) pour un etirement de bord de 1 (lineaire) -> G(a)=-dU/da."""
    rr=rho+(R-rho)*np.linspace(0,1,nr+1); th=np.pi*np.linspace(0,1,nt+1)**1.6
    P=np.array([[r*np.cos(t),r*np.sin(t)] for r in rr for t in th]); id=lambda i,j:i*(nt+1)+j
    T=[]
    for i in range(nr):
        for j in range(nt):
            a,b,c,d=id(i,j),id(i+1,j),id(i+1,j+1),id(i,j+1); T+=[[a,b,c],[a,c,d]] if (i+j)%2 else [[a,b,d],[b,c,d]]
    T=np.array(T); A,g=grads(P,T); B=Bplane(T,g); dof=np.stack([2*T,2*T+1],2).reshape(len(T),6)
    Ke=np.einsum('eva,vw,ewb->eab',B,C,B)*A[:,None,None]
    K=sp.csr_matrix((Ke.ravel(),(np.repeat(dof,6,1).ravel(),np.tile(dof,(1,6)).ravel())))
    U=[]
    for m in range(nr-3):
        u=np.zeros(2*len(P)); out=np.array([id(nr,j) for j in range(nt+1)]); u[2*out]=P[out,0]; u[2*out+1]=P[out,1]
        fix=set(2*out)|set(2*out+1)|{2*id(i,nt)+1 for i in range(nr+1)}|{2*id(i,0)+1 for i in range(m,nr+1)}
        fr=np.setdiff1d(np.arange(len(u)),list(fix)); u[fr]=spsolve(K[fr][:,fr].tocsc(),-(K@u)[fr]); U.append(u@(K@u))  # x2 moities /2
    a=rr[:nr-3]-rho; return .5*(a[1:]+a[:-1]), -np.diff(U)/np.diff(a)

def phasefield(rho=2.,a0=.6,ang=50.,hf=.05,ell=.12,eps=None,seed=0,maxit=600):
    """Champ de phase AT2. Entaille de longueur a0 a 'ang' degres du rayon.
    La fissure est libre de choisir son chemin."""
    rng=np.random.default_rng(seed); th=lambda m:2*np.pi*np.arange(m)/m; P=[]
    for r in np.arange(rho,R+1e-6,(R-rho)/12): P.append(r*np.c_[np.cos(th(int(2*np.pi*r/.25))),np.sin(th(int(2*np.pi*r/.25)))])
    P=np.concatenate(P); inb=lambda q:(q[:,0]>1.2)&(q[:,1]>-.9)&(q[:,1]<3.0)
    ed=np.isclose(np.hypot(*P.T),rho)|np.isclose(np.hypot(*P.T),R); P=P[~inb(P)]
    gx,gy=np.meshgrid(np.arange(1.2,R,hf),np.arange(-.9,3.0,hf*.87)); gx=gx+(np.arange(gx.shape[0])%2)[:,None]*hf/2
    Q=np.c_[gx.ravel(),gy.ravel()]+rng.uniform(-.18,.18,(gx.size,2))*hf; q=np.hypot(*Q.T); Q=Q[(q>rho+.5*hf)&(q<R-.5*hf)]
    arcs=[]
    for r in (rho,R):
        c=r*np.c_[np.cos(th(int(2*np.pi*r/hf))),np.sin(th(int(2*np.pi*r/hf)))]; arcs.append(c[inb(c)])
    P=np.concatenate([P,Q]+arcs); T=tri_ok(P,Delaunay(P).simplices,lambda c:np.hypot(*c.T)>rho*.999)
    used=np.unique(T); mp=-np.ones(len(P),int); mp[used]=range(len(used)); P=P[used]; T=mp[T]
    n=len(P); A,g=grads(P,T); B=Bplane(T,g); dof=np.stack([2*T,2*T+1],2).reshape(len(T),6)
    I=np.repeat(dof,6,1).ravel(); J=np.tile(dof,(1,6)).ravel(); BB=np.einsum('eva,vw,ewb->eab',B,C,B)*A[:,None,None]
    Id=np.repeat(T,3,1).ravel(); Jd=np.tile(T,(1,3)).ravel(); M=(np.ones((3,3))+np.eye(3))/12
    Gn=GAMMA/(1+hf/(2*ell)); KK=np.einsum('eai,ebi->eab',g,g)*A[:,None,None]*Gn*ell+M*A[:,None,None]*Gn/ell
    b=np.deg2rad(ang); e=np.array([np.cos(b),np.sin(b)]); w=P-[rho,0]; s=w@e; dist=np.abs(w@[-e[1],e[0]])
    notch=np.where((s>-.02)&(s<a0)&(dist<.55*hf))[0]; out=np.where(np.hypot(*P.T)>R-1e-6)[0]
    fu=np.setdiff1d(np.arange(2*n),np.r_[2*out,2*out+1]); fd=np.setdiff1d(np.arange(n),notch)
    d=np.zeros(n); d[notch]=1; u=np.zeros(2*n); Hh=np.zeros(len(T)); crit=None; hist=[]; far=np.hypot(*w.T)
    for ep in eps:
        for k in range(maxit):
            dm=d[T].mean(1); u[2*out]=ep*P[out,0]; u[2*out+1]=ep*P[out,1]
            K=sp.csr_matrix((((((1-dm)**2+1e-6)[:,None,None])*BB).ravel(),(I,J)))
            v=np.zeros(2*n); bc=np.r_[2*out,2*out+1]; v[bc]=u[bc]; u[fu]=spsolve(K[fu][:,fu].tocsc(),-(K@v)[fu])
            st=np.einsum('eva,ea->ev',B,u[dof]); Hh=np.maximum(Hh,.5*np.einsum('ev,vw,ew->e',st,C,st))
            Kd=sp.csr_matrix(((KK+2*Hh[:,None,None]*M*A[:,None,None]).ravel(),(Id,Jd))); f=np.zeros(n); np.add.at(f,T,(2*Hh*A/3)[:,None]*np.ones(3))
            dn=d.copy(); dn[fd]=spsolve(Kd[fd][:,fd].tocsc(),(f-Kd[:,notch]@np.ones(len(notch)))[fd]); dn=np.clip(np.maximum(dn,d),0,1)
            ch=np.abs(dn-d).max(); d=dn
            if ch<2e-3: break
            if (np.hypot(*P[d>.9].T)).max()>R-.35: break
        rmax=np.hypot(*P[d>.9].T).max(); hist.append((ep,rmax,k))
        if rmax>R-.35: crit=ep; break
    return dict(P=P,T=T,d=d,hist=hist,crit=crit,n=n)


# ---------- 3. controle : la pointe de dechirure comme systeme dynamique ----------
# Energie liberee par unite d'avancee dans la direction th (divisee par GAMMA*H) :
#   lam*max(cos(th-radiale),0)^4  (tension de la membrane, pousse vers le bord)
#   + f*(1+cos(th-psi))           (traction de la pince dans la direction psi)
# La pince tire juste assez pour avancer : f = min_th (1-lam*cos^4)/(1+cos(th-psi)),
# et la dechirure prend la direction qui realise ce minimum. lam>=1 : plus de controle.
R0, DS, LZ = 2.5, .05, .3        # rayon vise, pas (mm), longueur de braquage (mm, hypothese)
KINK = np.deg2rad(np.linspace(-70,70,57))
wrap = lambda a:(a+np.pi)%(2*np.pi)-np.pi

def rollout(policy, lam, seed, delay=4, nmeas=.05, eye=.15, nang=6., record=False):
    """lam : (n,) rapport de tension par essai. policy(obs (n,6)) -> correction (rad)."""
    rng=np.random.default_rng(seed); n=len(lam); N=int(6*np.pi*R0/DS)   # 3 tours au plus : une trajectoire qui ondule est plus longue
    p=np.tile([R0,0.],(n,1)); phi=np.full(n,np.pi/2); done=np.zeros(n,bool); lost=np.zeros(n,bool)
    turn=np.zeros(n); integ=np.zeros(n); ou=np.zeros(n); fz=np.full(n,.5); err=[]; buf=[]; tr=[]
    ph=rng.uniform(0,2*np.pi,n); wl=rng.uniform(3,8,n); da=rng.uniform(0,2*np.pi,n); last=np.zeros(n)
    for k in range(N):
        off=eye*np.sin(2*np.pi*k*DS/wl+ph)[:,None]*np.c_[np.cos(da),np.sin(da)]      # l'oeil bouge
        buf.append((p+off+nmeas*rng.normal(size=(n,2)),phi+.05*rng.normal(size=n),fz.copy()))
        pm,phm,fm=buf[max(0,k-delay)]                                                # image en retard
        rm=np.hypot(*pm.T); al=np.arctan2(pm[:,1],pm[:,0]); er=rm-R0; eh=wrap(phm-al-np.pi/2)
        integ=np.clip(integ+er*DS,-1,1)
        obs=np.c_[er/.25,eh/.3,integ/.5,(fm-.5)/.2,(er-last)/.1,np.ones(n)]; last=er
        psi=al+np.pi/2+np.clip(policy(obs),-1.5,1.5)
        ou=.9*ou+np.sqrt(1-.81)*np.deg2rad(nang)*rng.normal(size=n)                  # tissu et main imparfaits
        be=np.arctan2(p[:,1],p[:,0]); th=phi[:,None]+KINK
        num=1-lam[:,None]*np.maximum(np.cos(th-be[:,None]),0)**4
        q=num/np.maximum(1+np.cos(th-(psi+ou)[:,None]),1e-3); j=q.argmin(1); fz=np.maximum(q[np.arange(n),j],0)
        go=~(done|lost); phi=np.where(go,phi+KINK[j]*(1-np.exp(-DS/LZ)),phi)
        p=p+(go*DS)[:,None]*np.c_[np.cos(phi),np.sin(phi)]
        turn+=wrap(np.arctan2(p[:,1],p[:,0])-be); r=np.hypot(*p.T)
        lost|=go&((r>4.2)|(r<1.)); done|=go&(turn>=2*np.pi)
        err.append(np.where(go,r-R0,np.nan)); 
        if record: tr.append(p.copy())
    e=np.array(err); ok=done&~lost; mx=np.nanmax(abs(e),0); rms=np.sqrt(np.nanmean(e**2,0))
    return dict(ok=ok&(mx<.5),mx=mx,rms=rms,lost=lost|~done,tr=np.array(tr) if record else None)
cost=lambda s:(np.minimum(s['rms'],1.5)**2+.05*np.maximum(s['mx']-.4,0)+.5*s['lost'])

# ---------- 4. IA : reseau 6-8-1 ajoute au PID, appris par strategie evolutive ----------
fixe=lambda o:0*o[:,0]
def pid(w): return lambda o:o[:,:3]@w[:3]+w[3]
biais=lambda w:(lambda o:0*o[:,0]+w[0])      # inclinaison constante vers le centre, sans retour visuel
lin6=lambda w:(lambda o:o@w)                 # lineaire, memes 6 entrees que le reseau (controle d'equite)
NH=8
def net(w,base):
    W=w[:6*NH].reshape(6,NH); v=w[6*NH:7*NH]; b=pid(base)
    return lambda o:b(o)+np.tanh(o@W)@v
def popwrap(make,X,m):                 # evalue toute une population en un seul lot
    fs=[make(x) for x in X]; return lambda o:np.concatenate([f(o[i*m:(i+1)*m]) for i,f in enumerate(fs)])
def cem(make,mu,sd,gens,pop=32,m=32,seed=0,lmax=.8):
    """Entropie croisee : meme budget pour tous les controleurs."""
    rng=np.random.default_rng(seed); log=[]
    for g in range(gens):
        X=mu+sd*rng.normal(size=(pop,len(mu))); X[0]=mu; lam=np.tile(rng.uniform(0,lmax,m),pop)
        J=cost(rollout(popwrap(make,X,m),lam,1000*seed+g)).reshape(pop,m).mean(1); el=X[J.argsort()[:8]]
        mu=.5*mu+.5*el.mean(0); sd=.5*sd+.5*(el.std(0)+.02); log.append(J[J.argsort()[:8]].mean())
    return mu,log


# ---------- figure et resultats ----------
LAMS=np.array([0,.2,.4,.6,.8,.9])
def charger(f):
    z=np.load(f); return {'Position seule (PID)':[pid(w) for w in z['pid']],
      'Position + force, linéaire':[lin6(w) for w in z['lin6']],'Position + force, réseau':[net(w,z['base']) for w in z['net']]}, z['biais']
def entrainer(f):                      # environ 10 min sur 2 coeurs
    W0,_=cem(pid,np.zeros(4),np.full(4,.5),40); L0=np.array([W0[0],W0[1],W0[2],0,0,W0[3]]); S=(1,2,3)
    np.savez(f,base=W0,biais=cem(biais,np.zeros(1),np.full(1,.5),40,seed=1)[0],
      pid=[cem(pid,W0,np.full(4,.15),120,seed=s)[0] for s in S], lin6=[cem(lin6,L0,np.full(6,.15),120,seed=s)[0] for s in S],
      net=[cem(lambda w:net(w,W0),np.zeros(7*NH),np.full(7*NH,.25),120,seed=s)[0] for s in S])
def figure(fam,wb,PF,sortie):
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.titlesize':11,'axes.labelsize':10,'legend.fontsize':9,'xtick.labelsize':9,'ytick.labelsize':9,
      'axes.spines.top':False,'axes.spines.right':False,'axes.titlelocation':'left','legend.frameon':False})
    fig=plt.figure(figsize=(11,8.8),layout='constrained'); t=np.linspace(0,2*np.pi,400)
    # a
    P,T=disk(36); q=np.hypot(*P.T); ed=np.where(q>R-1e-6)[0]; pt=np.where(np.hypot(P[:,0]-2.5,P[:,1])<.42)[0]; X=None
    for z in (.5,1.): X,f,sI=membrane(P,T,.3,np.r_[ed,pt],np.r_[0*ed,0*pt+z],X=X)
    ax=fig.add_subplot(221,projection='3d'); s=ax.plot_trisurf(X[:,0],X[:,1],X[:,2],triangles=T,cmap='viridis',linewidth=.1,edgecolor=(1,1,1,.25)); s.set_array(np.minimum(sI,1.2)); s.set_clim(.3,1.2)
    ax.set_box_aspect((1,1,.3),zoom=1.45); ax.view_init(28,-70); ax.set_zticks([0,1]); ax.set_xticks([-4,0,4]); ax.set_yticks([-4,0,4]); ax.set_xlabel('x (mm)'); ax.set_ylabel('y (mm)'); ax.set_zlabel('z (mm)')
    ax.set_title('1. Déformation : la pince lève la membrane de 1 mm'); fig.colorbar(s,ax=ax,shrink=.6,pad=.16,extend='max',label='Tension principale (MPa)')
    # b
    ax=fig.add_subplot(222); r=PF['obl_b']; s=ax.tripcolor(*r['P'].T,r['T'],r['d'],shading='gouraud',cmap='Greys',vmin=0,vmax=1); ax.set_aspect('equal')
    ax.plot(2*np.cos(t),2*np.sin(t),color='k',lw=1); ax.plot(R*np.cos(t),R*np.sin(t),color='k',lw=1); b=np.deg2rad(50)
    ax.plot([2,2+.6*np.cos(b)],[0,.6*np.sin(b)],color='#D55E00',lw=3,label='Entaille de départ')
    for k,ls,n in (('obl_a','-','A'),('obl_b','--','B'),('obl_c',':','C')):
        u=PF[k]['path']; a=np.radians(u[:,1]); ax.plot(u[2:,0]*np.cos(a[2:]),u[2:,0]*np.sin(a[2:]),ls,color='#0072B2',lw=1.8,label='Chemin, maillage '+n)
    ax.set_xlim(1.2,5.2); ax.set_ylim(-1.5,2.3); ax.set_xlabel('x (mm)'); ax.set_ylabel('y (mm)'); ax.legend(loc='upper left',bbox_to_anchor=(.0,1.))
    ax.text(1.3,-.1,'trou'); ax.set_title('2. Déchirure : elle tourne et file vers le bord'); fig.colorbar(s,ax=ax,shrink=.6,label='Endommagement (0 intact, 1 rompu)')
    # c
    ax=fig.add_subplot(223); ax.set_aspect('equal'); ax.plot(R*np.cos(t),R*np.sin(t),color='k',lw=1)
    for p,col,ls,n in ((biais(wb),'#D55E00','-','Inclinaison fixe'),(fam['Position + force, linéaire'][0],'#0072B2','-','Retour position + force')):
        tr=rollout(p,np.full(6,.8),5,record=True)['tr']; tr=np.concatenate([np.full((1,6,2),[R0,0.]),tr])
        for i in range(6): ax.plot(*tr[:,i].T,ls,color=col,lw=1.1,alpha=.8,label=n if i==0 else None)
    ax.plot(R0*np.cos(t),R0*np.sin(t),'k--',lw=1.2,label='Cercle visé (5 mm)'); ax.set_xlim(-5.3,5.3); ax.set_ylim(-5.3,5.3)
    ax.set_xlabel('x (mm)'); ax.set_ylabel('y (mm)'); ax.legend(loc='upper left',bbox_to_anchor=(1.,.95)); ax.set_title('3. Contrôle : 6 essais par méthode, tension 0,8')
    # d
    ax=fig.add_subplot(224); lam=np.repeat(LAMS,300)
    for (n,ps),col,mk,ls,dx in zip(fam.items(),('#6B6B6B','#0072B2','#CC79A7'),'so^',('-','-','--'),(-.008,0,.008)):
        Z=np.array([[np.median(s['rms'][lam==l]) for l in LAMS] for s in [rollout(p,lam,99999) for p in ps]])
        ax.errorbar(LAMS+dx,Z.mean(0),[Z.mean(0)-Z.min(0),Z.max(0)-Z.mean(0)],color=col,marker=mk,ls=ls,ms=5,capsize=2,label=n); print(n,np.round(Z.mean(0),3))
    ax.set_ylim(0,.135); ax.set_xlabel('Tension de la membrane (1 = perte de contrôle)'); ax.set_ylabel('Écart typique au cercle (mm)'); ax.legend(loc='lower left')
    ax.set_title('4. IA : la force aide, le réseau n’ajoute rien ici'); fig.savefig(sortie,dpi=170); return fig

if __name__=='__main__':
    import sys,os
    if '--entrainer' in sys.argv or not os.path.exists('poids_controleurs.npz'): entrainer('poids_controleurs.npz')
    fam,wb=charger('poids_controleurs.npz'); PF={}
    for k,h,s in (('obl_a',.06,0),('obl_b',.045,1),('obl_c',.045,2)):    # environ 1 a 2 min chacun
        r=phasefield(hf=h,seed=s,eps=np.arange(.14,.26,.005)); P,d=r['P'],r['d']; q=np.hypot(*P.T); m=(d>.9)&(P[:,0]>1)
        r['path']=np.array([(x,np.degrees(np.average(np.arctan2(P[j,1],P[j,0]),weights=d[j]))) for x in np.arange(2.05,4.7,.2) if (j:=m&(abs(q-x)<.1)).any()]); PF[k]=r
    figure(fam,wb,PF,'capsulorhexis_4_problemes.png')

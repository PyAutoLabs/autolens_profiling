import sys,json; from gcommon import *
from dcommon import *
mesh,arm=sys.argv[1:3]; ll,phys,names,_=dbuild(mesh,arm=='smooth'); arm=mesh+'_'+arm+LABEL; K=len(names)
def lp(z): u=jax.nn.sigmoid(z); return ll(u)+jnp.sum(jax.nn.log_sigmoid(z)+jax.nn.log_sigmoid(-z))
g=jax.jit(jax.value_and_grad(lp))
def vg(z): v,gr=g(jnp.asarray(z)); return float(v),np.asarray(gr)
runs=[r for r in json.load(open(f'opt_{arm}.json'))['runs'] if r['z']]; b=max(runs,key=lambda r:r['lp']); z0=np.array(b['z'])
H=np.zeros((K,K))
for k in range(K):
    e=np.zeros(K); e[k]=0.01; H[:,k]=(vg(z0+e)[1]-vg(z0-e)[1])/0.02
H=(H+H.T)/2; w,V=np.linalg.eigh(-H); wc=np.clip(w,1.0,None); C=V*(1/np.sqrt(wc))   # C C^T = covariance
rng=np.random.default_rng(11); E0=rng.normal(size=(32,K)); P0=rng.normal(size=(32,K)); out=[]
for i in range(32):
    s=z0+C@E0[i]; v0,g0=vg(s)
    for eps in(0.4,0.2,0.1):
        q=np.zeros(K); p=P0[i].copy(); gr=C.T@g0; h0=-v0+.5*p@p; dH=[]
        for _ in range(8):
            p=p+.5*eps*gr; q=q+eps*p; v,gg=vg(s+C@q); gr=C.T@gg; p=p+.5*eps*gr; dH.append(-v+.5*p@p-h0)
            if not np.isfinite(dH[-1]): break
        out.append(dict(draw=i,eps=eps,lp0=v0,dH=[float(x) for x in dH]))
    json.dump(dict(arm=arm,best=b['lp'],eig=w.tolist(),runs=out),open(f'hmc_{arm}.json','w'))
    print(i,round(v0-b['lp'],1),[round(o['dH'][-1],3) for o in out[-3:]],flush=True)

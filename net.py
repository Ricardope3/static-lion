"""net.py FOLDER : a small real network, written and trained here from nothing (numpy only). It learns the nine things of the tray and must always answer with one of nine names.
Then: what does it say to static? Can static be searched until it says lion at 99.99 %? What does a tenth name change, and what doesn't it change? Everything it prints is written to results.json; the film's numbers come from there."""
import numpy as np,subprocess as sp,sys,json,os
D=sys.argv[1];n=24;NAMES='lion teapot mushroom umbrella hammer violin bus snail banana'.split();OFF='giraffe key boat cactus fish'.split()
def png(f):return np.frombuffer(sp.run(['ffmpeg','-v','error','-i',f'{D}/{f}.png','-f','rawvideo','-pix_fmt','gray','-'],capture_output=True).stdout,np.uint8).reshape(160,160)/255.
P={k:png(k) for k in NAMES+OFF}
def blur(a):
    for _ in range(2):a=(np.roll(a,1,0)+np.roll(a,-1,0)+a*2)/4;a=(np.roll(a,1,1)+np.roll(a,-1,1)+a*2)/4
    return a
B={k:blur(v) for k,v in P.items()}
def views(k,m,r):
    """m pictures of one thing: turned, moved, larger, smaller, mirrored, light or dark, with a grainy camera"""
    a=r.uniform(-.35,.35,m);s=r.uniform(.8,1.25,m);dx,dy=r.uniform(-16,16,(2,m));f=r.choice([-1,1],m)
    g=(np.arange(n)+.5)/n*160-80;Y,X=np.meshgrid(g,g,indexing='ij');out=np.zeros((m,n*n),np.float32)
    x=(X[None]-dx[:,None,None]);y=(Y[None]-dy[:,None,None]);c,q=np.cos(a)[:,None,None],np.sin(a)[:,None,None]
    u=((c*x+q*y)*s[:,None,None]*f[:,None,None]+80).astype(int);v=((-q*x+c*y)*s[:,None,None]+80).astype(int);ok=(u>=0)&(v>=0)&(u<160)&(v<160)
    z=np.where(ok,B[k][v.clip(0,159),u.clip(0,159)],0);lo=r.uniform(0,.35,(m,1,1));hi=r.uniform(.65,1,(m,1,1));z=lo+(hi-lo)*z+r.normal(0,.08,z.shape)
    return z.clip(0,1).reshape(m,-1).astype(np.float32)
static=lambda m,r:r.random((m,n*n)).astype(np.float32)
def soft(z):z=z-z.max(1,keepdims=True);e=np.exp(z);return e/e.sum(1,keepdims=True)
class Net:
    def __init__(s,k,seed):
        r=np.random.default_rng(seed);sz=[n*n,192,64,k];s.W=[r.normal(0,np.sqrt(2/a),(a,b)).astype(np.float32) for a,b in zip(sz,sz[1:])];s.b=[np.zeros(b,np.float32) for b in sz[1:]]
    def go(s,x):
        s.h=[(x-.5)*2]
        for i,(W,b) in enumerate(zip(s.W,s.b)):
            z=s.h[-1]@W+b;s.h.append(np.maximum(z,0) if i<2 else z)
        return s.h[-1]
    def ask(s,x):return soft(s.go(x).astype(np.float64))
    def fit(s,X,y,ep,seed):
        r=np.random.default_rng(seed);M=[np.zeros_like(p) for p in s.W+s.b];V=[np.zeros_like(p) for p in M];t=0
        for e in range(ep):
            o=r.permutation(len(X));lr=.0015*(1-e/ep)+1e-5
            for i in range(0,len(X),128):
                j=o[i:i+128];p=soft(s.go(X[j]));p[np.arange(len(j)),y[j]]-=1;d=p/len(j);G=[0]*6
                for l in(2,1,0):
                    G[l]=s.h[l].T@d;G[3+l]=d.sum(0)
                    if l:d=(d@s.W[l].T)*(s.h[l]>0)
                t+=1
                for q,(a,g) in enumerate(zip(s.W+s.b,G)):
                    M[q]=.9*M[q]+.1*g;V[q]=.999*V[q]+.001*g*g;a-=lr*(M[q]/(1-.9**t))/(np.sqrt(V[q]/(1-.999**t))+1e-8)
def data(m,seed,extra=0):
    r=np.random.default_rng(seed);X=[views(k,m,r) for k in NAMES];y=np.repeat(np.arange(9),m)
    if extra:X.append(static(extra,r));y=np.append(y,np.full(extra,9))
    return np.concatenate(X),y
def climb(net,x,goal,k,seed,stop=.9999,limit=400000):
    """search without looking inside: change a few dots by chance, keep the change if the answer comes closer. Counts every question asked"""
    r=np.random.default_rng(seed);x=x.copy();asked=0;best=net.ask(x[None])[0,goal];hist=[(0,float(best))]
    while best<stop and asked<limit:
        c=np.repeat(x[None],64,0);w=r.random(c.shape)<4/(n*n);c[w]=r.random(w.sum());p=net.ask(c)[:,goal]
        i=np.flatnonzero(p>best);asked+=64 if not len(i) else int(i[0])+1
        if len(i):x=c[i[0]];best=p[i[0]];hist.append((asked,float(best)))
    return x,float(best),asked,hist
def say(p,names):o=np.argsort(-p)[:3];return [(names[i],round(float(p[i])*100,3)) for i in o]
if __name__=='__main__':
    R={};X,y=data(3000,1);T,ty=data(500,2);r=np.random.default_rng(3);A=Net(9,4);A.fit(X,y,14,5);p=A.ask(T)
    R['right on new pictures %']=float((p.argmax(1)==ty).mean()*100);R['mean certainty there %']=float(p.max(1).mean()*100)
    N=static(10000,r);q=A.ask(N);c=q.max(1);R['static: mean certainty %']=float(c.mean()*100);R['static: share above 90 %']=float((c>.9).mean()*100);R['static: share above 99 %']=float((c>.99).mean()*100);R['static: names']={k:int((q.argmax(1)==i).sum()) for i,k in enumerate(NAMES)}
    R['static: lion mean %']=float(q[:,0].mean()*100)
    runs=[climb(A,N[i],0,9,100+i) for i in range(20)];R['search for lion: questions, 20 tries']=[h[2] for h in runs];R['search: certainty before %']=[round(h[3][0][1]*100,3) for h in runs];R['search: dots changed (of %d) median'%(n*n)]=float(np.median([(np.abs(h[0]-N[i])>1e-6).sum() for i,h in enumerate(runs)]))
    x,b,a,h=runs[0];R['the static lion']=dict(certainty=b*100,questions=a,answer=say(A.ask(x[None])[0],NAMES));np.save(D+'/lion.npy',x);np.save(D+'/before.npy',N[0])
    off={k:views(k,1000,np.random.default_rng(50+i)) for i,k in enumerate(OFF)};R['not on the list']={}
    for k,v in off.items():p=A.ask(v);t=np.bincount(p.argmax(1),minlength=9);R['not on the list'][k]=dict(mean_certainty=float(p.max(1).mean()*100),most=NAMES[t.argmax()],share=float(t.max()/10),above99=float((p.max(1)>.99).mean()*100))
    # a tenth name, learned from static
    X2,y2=data(3000,1,3000);C=Net(10,4);C.fit(X2,y2,14,5);T10=NAMES+['no idea'];p=C.ask(T);R['ten: right on new pictures %']=float((p.argmax(1)==ty).mean()*100)
    q=C.ask(static(10000,np.random.default_rng(9)));R['ten: fresh static called no idea %']=float((q.argmax(1)==9).mean()*100);R['ten: the old static lion']=say(C.ask(x[None])[0],T10);R['ten: the 20 old static lions called no idea']=int(sum(C.ask(h[0][None])[0].argmax()==9 for h in runs))
    R['ten: not on the list']={}
    for k,v in off.items():p=C.ask(v);t=np.bincount(p.argmax(1),minlength=10);R['ten: not on the list'][k]=dict(no_idea_share=float(t[9]/10),most=T10[t.argmax()],share=float(t.max()/10),mean_certainty=float(p.max(1).mean()*100))
    r2=[climb(C,static(1,np.random.default_rng(700+i))[0],0,10,900+i) for i in range(20)];R['ten: search for lion again: reached']=int(sum(h[1]>=.9999 for h in r2));R['ten: questions']=[h[2] for h in r2]
    json.dump(R,open(os.path.dirname(os.path.abspath(__file__))+'/results.json','w'),indent=1);print(json.dumps(R))

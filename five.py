"""five.py FOLDER : after net.py. Five networks, same lessons, another start. Do they agree on things from the list, on static, on things from no list? Also the raw scores behind the percent, and one fixed giraffe. -> five.json"""
import sys,json,os,numpy as np;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)));from net import *
R={};X,y=data(3000,1);T,ty=data(300,2);A=[]
for s in range(5):n_=Net(9,4+s*10);n_.fit(X,y,14,5+s*10);A.append(n_)
def agree(v):
    a=np.stack([m.ask(v).argmax(1) for m in A]);return float((a==a[0]).all(0).mean()*100)
def sure(v):
    p=np.mean([m.ask(v) for m in A],0);return float(p.max(1).mean()*100)
x=np.load(D+'/lion.npy')[None];R['all five agree %: things on the list']=agree(T);R['all five agree %: static']=agree(static(5000,np.random.default_rng(3)))
R['mean of five, certainty %']=dict(list=sure(T),static=sure(static(5000,np.random.default_rng(3))))
for i,k in enumerate(OFF):
    v=views(k,1000,np.random.default_rng(50+i));R['all five agree %: '+k]=agree(v);R['mean of five, certainty %'][k]=sure(v)
R['static lion, asked of five']=[say(m.ask(x)[0],NAMES)[0] for m in A]
r=np.random.default_rng(77);g=views('giraffe',1000,r);G=[[m.ask(g[i:i+1])[0] for m in A] for i in range(40)]
R['giraffes, five answers each']=[[say(p,NAMES)[0] for p in q] for q in G[:12]];np.save(D+'/giraffes.npy',g[:40])
z=A[0].go(x)[0];l=A[0].go(T[ty==0][:300]);R['raw scores static lion']={k:round(float(q),2) for k,q in zip(NAMES,z)};R['raw lion score of real lions, mean, lowest']=[float(l[:,0].mean()),float(l[:,0].min())]
R['raw scores + 1000 give the same percent']=bool(np.allclose(soft((z+1000)[None].astype(float)),soft(z[None].astype(float)),atol=1e-4))
R['static lion, dots']=dict(changed=int((np.abs(x[0]-np.load(D+'/before.npy'))>1e-6).sum()),of=576)
json.dump(R,open(os.path.dirname(os.path.abspath(__file__))+'/five.json','w'),indent=1);print(json.dumps(R))

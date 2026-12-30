"""again.py FOLDER : is the story luck? The tenth place and the giraffe with five other starts, and where the few wrong static pictures went. -> again.json"""
import sys,json,os,numpy as np;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)));from net import *
R=[];X,y=data(3000,1);X2,y2=data(3000,1,3000);g=views('giraffe',1000,np.random.default_rng(50));N=static(10000,np.random.default_rng(9));T=NAMES+['no idea']
for s in range(5):
    a=Net(9,4+s*10);a.fit(X,y,14,5+s*10);c=Net(10,4+s*10);c.fit(X2,y2,14,5+s*10);cnt=lambda p,n:{n[i]:int(k) for i,k in enumerate(np.bincount(p.argmax(1),minlength=len(n))) if k}
    q=a.ask(N);R.append(dict(start=s,static_mean=float(q.max(1).mean()*100),static_over90=float((q.max(1)>.9).mean()*100),static_names=cnt(q,NAMES),giraffe=cnt(a.ask(g),NAMES),ten_static=cnt(c.ask(N),T),ten_giraffe=cnt(c.ask(g),T)))
json.dump(R,open(os.path.dirname(os.path.abspath(__file__))+'/again.json','w'),indent=1)
for r in R:print(r)

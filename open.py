"""open.py FOLDER : two questions of the fact check. How often is unsearched static 99.99 % something, or lion? How often do all five say violin? -> open.json"""
import sys,json,os,numpy as np;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)));from net import *
X,y=data(3000,1);A=[]
for s in range(5):m=Net(9,4+s*10);m.fit(X,y,14,5+s*10);A.append(m)
q=A[0].ask(static(10000,np.random.default_rng(3)));g=views('giraffe',1000,np.random.default_rng(50));a=np.stack([m.ask(g).argmax(1) for m in A]);r=np.random.default_rng(8);h=0
for _ in range(20):h+=int((A[0].ask(static(50000,r))[:,0]>=.9999).sum())
R={'unsearched static, of 10000: any name at 99.99 %':int((q.max(1)>=.9999).sum()),'lion at 99.99 %':int((q[:,0]>=.9999).sum()),'unsearched static, of 1000000: lion at 99.99 %':h,'five times violin, of 1000 giraffes':int((a==NAMES.index('violin')).all(0).sum())}
json.dump(R,open(os.path.dirname(os.path.abspath(__file__))+'/open.json','w'),indent=1);print(R)

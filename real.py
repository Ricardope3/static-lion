"""real.py FOLDER : the pictures and answers shown in the film with the mark REAL, exactly as the networks got and gave them -> FOLDER/real.npz"""
import sys,os,numpy as np;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)));from net import *
X,y=data(3000,1);X2,y2=data(3000,1,3000);A=[Net(9,4+s*10) for s in range(5)]
for s,m in enumerate(A):m.fit(X,y,14,5+s*10)
C=Net(10,4);C.fit(X2,y2,14,5);O={}
def path(net,x,goal,k,seed):                                            # climb() of net.py again, but it keeps every accepted picture
    r=np.random.default_rng(seed);x=x.copy();asked=0;best=net.ask(x[None])[0,goal];P=[x.copy()];Q=[0];B=[net.ask(x[None])[0]]
    while best<.9999:
        c=np.repeat(x[None],64,0);w=r.random(c.shape)<4/(n*n);c[w]=r.random(w.sum());p=net.ask(c)[:,goal];i=np.flatnonzero(p>best);asked+=64 if not len(i) else int(i[0])+1
        if len(i):x=c[i[0]];best=p[i[0]];P.append(x.copy());Q.append(asked);B.append(net.ask(x[None])[0])
    return np.array(P),np.array(Q),np.array(B)
r=np.random.default_rng(3);N=static(10000,r)
O['s_pic'],O['s_asked'],O['s_ans']=path(A[0],N[0],0,9,100)
L20=np.array([climb(A[0],N[i],0,9,100+i)[0] for i in range(20)]);O['lions']=L20;O['lions_ten']=C.ask(L20)
s0=static(1,np.random.default_rng(700))[0];O['t_pic'],O['t_asked'],O['t_ans']=path(C,s0,0,10,900)
O['t20']=np.array([climb(C,static(1,np.random.default_rng(700+i))[0],0,10,900+i)[0] for i in range(20)]);O['t20_ans']=C.ask(O['t20'])
O['noise']=N[20:120];O['noise_ans']=A[0].ask(N[20:120]);O['noise_ten']=C.ask(N[20:120]);O['noise_five']=np.array([m.ask(N[20:120]) for m in A])
i=np.random.default_rng(12).permutation(len(X))[:60];O['train']=X[i];O['train_y']=y[i]
T,ty=data(500,2);j=[np.flatnonzero(ty==k)[3] for k in range(9)];O['test']=T[j];O['test_ans']=A[0].ask(T[j]);O['test_five']=np.array([m.ask(T[j]) for m in A])
g=views('giraffe',1000,np.random.default_rng(50));O['gir']=g[:60];O['gir_ans']=A[0].ask(g[:60]);O['gir_ten']=C.ask(g[:60])
h=np.load(D+'/giraffes.npy')[:1] if os.path.exists(D+'/giraffes.npy') else views('giraffe',1000,np.random.default_rng(77))[:1];O['g1']=h;O['g1_ans']=A[0].ask(h);O['g1_ten']=C.ask(h);O['g1_five']=np.array([m.ask(h) for m in A])
O['scores']=A[0].go(O['s_pic'][-1][None])[0]
np.savez_compressed(D+'/real.npz',**O);f=lambda p,k=9:[(q[0],round(q[1],2)) for q in say(p,NAMES+['no idea'])]
print('search',O['s_asked'][-1],len(O['s_asked']),f(O['s_ans'][0]),f(O['s_ans'][-1]));print('test',[f(p)[0] for p in O['test_ans']]);print('noise',[f(p)[0] for p in O['noise_ans'][:12]],'over 90:',(O['noise_ans'].max(1)>.9)[:50].sum())
print('gir violin of first 50',(O['gir_ans'][:50].argmax(1)==5).sum(),'ten',(O['gir_ten'][:50].argmax(1)==5).sum(),(O['gir_ten'].argmax(1)==9).sum());print('g1',f(O['g1_ans'][0]),f(O['g1_ten'][0]),[f(p[0])[0] for p in O['g1_five']]);print('again',O['t_asked'][-1],f(O['t_ans'][0]),f(O['t_ans'][-1]));print('lion ten',f(O['lions_ten'][0]));print('five on noise',[[f(p)[0][0] for p in O['noise_five'][:,q]] for q in range(8)]);print(O['scores'])

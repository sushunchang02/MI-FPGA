"""Independent NumPy recurrence and adjoint over one fixed trial, including reset and Q8 carry."""
import numpy as np
def step(m,s,t,item):
 x,_,_,label,_=item
 q=s[2560:2978];scale=np.repeat(s[3046:3049],[992,256,32]);w=scale*s[:1280]
 noise=np.zeros(32,'f')
 if m=='opzo':
  r=((t+1)*2654435761)&0xffffffff
  for i in range(32):
   r^=(r<<13)&0xffffffff;r^=r>>17;r^=(r<<5)&0xffffffff
   noise[i]=1 if r&1 else -1
 def layer(pre,weight,off):
  a=np.zeros((16,pre.shape[-1]),'f')
  for k in range(weight.shape[1]):a+=weight[:,k,None]*pre[:,k]
  gain,bias,tau=q[off:off+48].reshape(3,16)
  h=a*gain[:,None]+bias[:,None]
  for j in range(1,h.shape[1]):h[:,j]+=tau*np.where(h[:,j-1]>1,np.float32(0),h[:,j-1])
  sp=h>1;psi=1/(1+4*(h-1)**2)
  def backward(sig):
   g=np.zeros_like(weight)
   if m=='bptt':
    v=np.zeros_like(h)
    for j in reversed(range(h.shape[1])):
     v[:,j]=sig[:,j]*psi[:,j]
     if j<h.shape[1]-1:v[:,j]+=tau*(~sp[:,j])*v[:,j+1]
     g+=v[:,j,None]*gain[:,None]*pre[:,:,j]
    return g,v*gain[:,None]
   tr=np.zeros_like(g);post=np.zeros_like(gain)
   for j in range(h.shape[1]):
    if m=='ppprop':post=.5*(gain+tau*post*(~sp[:,j-1]))
    elif m=='pulse':post=np.ones_like(gain)
    else:post=gain
    tr=tr*(.5 if m=='ppprop' else tau[:,None])+pre[:,:,j]
    g+=(post*psi[:,j])[:,None]*tr
   return (sig/h.shape[1])[:,None]*g
  return sp.astype('f'),backward
 b,bp=layer(np.repeat(x.reshape(8,62,401),2,axis=0),w[:992].reshape(16,62),0)
 pool=b[:,:400].reshape(16,100,4).mean(2)+noise[:16,None]*.05
 depth=q[96:352].reshape(16,16)
 u=np.zeros((16,101),'f');p=np.pad(pool,((0,0),(8,8)))
 for k in range(16):u+=depth[:,k,None]*p[:,k:k+101]
 c,cp=layer(np.broadcast_to(u,(16,16,101)),w[992:1248].reshape(16,16),48)
 rates=c[:,:96].mean(1)+.05*noise[16:]
 fc=w[-32:].reshape(2,16);z=q[352:354].copy()
 for j in range(16):z+=fc[:,j]*rates[j]
 s[3044:3046]=z
 e=np.float32(1/(1+np.exp(z[0]-z[1]))-label);head=e*rates
 if m=='bptt':
  sig=np.zeros_like(c);sig[:,:96]=e*(fc[1]-fc[0])[:,None]/96
  g3,v=cp(sig)
  dd=w[992:1248].reshape(16,16).T@v
  dp=np.zeros((16,116),'f')
  for k in range(16):dp[:,k:k+101]+=dd*depth[:,k,None]
  g2,_=bp(np.pad(np.repeat(dp[:,8:108],4,axis=1)*.25,((0,0),(0,1))))
 else:
  if m=='pulse':
   sign=1-2*label
   index=np.clip(np.floor((z[1]-z[0])*sign*64+.5),-512,512)
   mass=s[3042+label]+np.rint(256/(1+np.exp(-index/64)))
   s[3042+label]=mass%256
   if mass<256:return
   live=fc[1]-fc[0]
   spatial=((live*q[48:64])@w[992:1248].reshape(16,16))*depth.sum(1)
   def norm(v,g):return np.clip(v/max(abs(v).mean(),1e-8),-3,3)*abs(g).mean()
   signal=sign*np.r_[4*norm(spatial,q[354:386:2]),norm(live,q[386:418:2])]
   head=sign*(rates-rates.mean())
  else:
   if m=='opzo':
    fb=s[2978:3042].reshape(32,2)
    fb[:]=.99999*fb+.0002*noise[:,None]*z
   else:fb=q[354:].reshape(32,2)
   signal=e*(fb[:,1]-fb[:,0])
  g2,g3=bp(signal[:16]),cp(signal[16:])
 g=np.r_[g2.ravel(),g3.ravel(),-head,head]
 a=s[1280:2560]-np.floor(g*(2.56/scale)+.5)
 carry=np.trunc(a/256);carry[-32:]=np.floor((a[-32:]+128)/256)
 s[:1280]=np.clip(s[:1280]+carry,-127,127)
 s[1280:2560]=a-256*carry

if __name__ == '__main__':
 import sys
 method=sys.argv[1]
 assert method in ('pulse','bptt','opzo','ppprop')
 with open('fixture.bin','rb') as f:
  x=np.fromfile(f,'u1',596688).reshape(3,198896)
  state=np.fromfile(f,'<f4',3072)
  y=np.fromfile(f,'<i4',3)
  assert not f.read() and set(y.tolist()) <= {0,1}
 oracle=np.fromfile('oracle.bin','<f4').reshape(13,3072)
 for i in range(12):
  step(method,state,i,(x[i%3],None,None,int(y[i%3]),None))
  np.testing.assert_allclose(state,oracle[i],atol=1e-5,rtol=1e-6)
 frozen=np.ones(3072,dtype=bool);frozen[3044:3046]=False
 np.testing.assert_array_equal(oracle[11,frozen],oracle[12,frozen])
 print('Checked 12 training steps and frozen evaluation state.')

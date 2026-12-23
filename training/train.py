import sys,os,time
from pathlib import Path
root=Path(__file__).resolve().parent
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from support import ROOT, CACHE, OUT, read, file, sha, put, table
from models.spike_eegnet import SpikeEEGNet
import feedback as ep
import hashlib, json, random, argparse
import torch as t,numpy as np,ctypes as ct

parser=argparse.ArgumentParser(description='Single fold and seed. Use a new output directory for each code revision.')
parser.add_argument('--method',choices=['pulse','bptt','opzo','ppprop','readout'],default='pulse')
parser.add_argument('--dataset',choices=['open','iv2b'],default='open')
parser.add_argument('--seed',type=int,default=42)
parser.add_argument('--fold',type=int,choices=range(1,7),default=1)
parser.add_argument('--bits',type=int,default=8,choices=[4,6,8,10,12,16])
parser.add_argument('--fraction',type=int,default=8,choices=range(0,17))
parser.add_argument('--smoke',action='store_true')
parser.add_argument('--feedback',choices=['dynamic','fixed'],default='dynamic')
parser.add_argument('--policy',choices=['class','global','prob','dense','periodic','uniform'],default='class')
parser.add_argument('--head-only',action='store_true')
parser.add_argument('--rounding',choices=['nearest','stochastic'],default='nearest')
parser.add_argument('--lr',type=float,choices=[.01,.16],default=.01)
parser.add_argument('--layer-bits',type=int,nargs=3,choices=range(17))
cfg=parser.parse_args()
bits=cfg.layer_bits or [cfg.fraction]*3
if cfg.method!='pulse' and (cfg.policy!='class' or cfg.head_only or cfg.feedback!='dynamic'):
 parser.error('Feedback, gating and --head-only apply to pulse only.')
if cfg.rounding=='stochastic' and (any(bits) or cfg.dataset!='open'):
 parser.error('Stochastic rounding requires OpenBMI and zero fractional bits.')
tag=f"{cfg.feedback}_{cfg.policy}_{'head' if cfg.head_only else 'all'}_{cfg.rounding}_{cfg.lr}_"+"-".join(map(str,bits))
seed,data,method,W,F,pct=cfg.seed,cfg.dataset,cfg.method,cfg.bits,cfg.fraction,cfg.fold
rule=cfg.policy
smoke=cfg.smoke
d=OUT/('smoke' if smoke else 'runs')/f'{seed}_{data}_{method}_{W}_{F}_{pct}_{tag}'
d.mkdir(exist_ok=True,parents=True)
epochs=1 if smoke else 20
src=root/'lif.cu'
random.seed(seed);np.random.seed(seed);t.manual_seed(seed);t.cuda.manual_seed_all(seed)
from cuda_nvrtc_runtime import Runtime
t.set_num_threads(1);t.backends.cudnn.deterministic=True
t.backends.cudnn.allow_tf32=False;t.backends.cuda.matmul.allow_tf32=False
arm=rule;lr=cfg.lr
bp=method=='bptt';op=method=='opzo';pulse=method=='pulse';quant=W>0
if data=='open':
 fold=pct;part=read(ROOT/'configs/folds.json')[str(fold)]
 tx=np.load(CACHE/'x.npy',mmap_mode='r');ty=np.load(CACHE/'y.npy',mmap_mode='r')
 def subset(split):
  ids=np.array(part[split]);ix=ids-1
  return tx[ix].reshape(-1,62,400).astype(np.float32)/4096,ty[ix].ravel(),np.repeat(ids,200)
 x,y,_=subset('train');v,vy,vid=subset('dev')
 cal=np.load(CACHE/'cal.npy',mmap_mode='r')[np.array(part['train'])-1].reshape(-1,62,400)
 m=SpikeEEGNet(62,400,2,encoder_mode='direct',readout='spike',kern1=50,kern2=16,learnable_tau=False,dropout=.25).cuda();m._eprop_C=62;m.eval()
 for layer in [m.bn1,m.bn2,m.bn3]:layer.reset_running_stats();layer.momentum=None;layer.train()
 with t.no_grad():
  for chunk in t.tensor(cal,device='cuda').split(32):m(chunk)
 m.eval()
 initsha=hashlib.sha256(b''.join(a.detach().cpu().numpy().tobytes() for a in m.state_dict().values())).hexdigest()
 scales=[float(w.detach().abs().max())/32767.0*c for w,c in zip([m.spatial.weight,m.sep_pw.weight,m.fc.weight],[1024,512,2048])]
 dataset_sha=sha(CACHE/'dataset.json')
 K=2
else:
 from models.spike_eegnet import SpikeEEGNet
 fold=pct;assert 1<=fold<=3;path=CACHE/f'iv2b_{fold}.npz';dataset_sha=sha(path);part={'test_fold':fold};a=np.load(path);initsha=sha(path)
 assert len(np.intersect1d(a['xid'],a['vid']))==0
 x,v=[a[k].astype(np.float32)/4096 for k in ['x','v']]
 y,vy,vid=a['y'],a['vy'],a['vid'];K=int(y.max()+1)
 t.manual_seed(seed)
 m=SpikeEEGNet(*x.shape[1:],K,encoder_mode='direct',readout='spike',kern1=50,kern2=16,learnable_tau=False,dropout=.25).cuda()
 m._eprop_C=x.shape[1]
 scales=[float(p.detach().abs().max())*s/127 for p,s in zip([m.spatial.weight,m.sep_pw.weight,m.fc.weight],[4,2,8])]
C=x.shape[1];m.eval();m.requires_grad_(False)
weights=[m.spatial.weight,m.sep_pw.weight,m.fc.weight]
initial=[p.detach().clone() for p in weights]
scales=[sc*2**(8-W) if quant else sc for sc in scales]
lim=2**(W-1)-1 if quant else 127;unit=2**F
codes=[(p/sc).round().long() for p,sc in zip(initial,scales)]
assert all(int(c.abs().max())<=lim for c in codes)
base=ep.make_B(m,K,seed=seed,symmetric=True);rnd=ep.make_B(m,K,seed=seed,symmetric=False)
fb=[(rnd[k]*base[k].norm()/rnd[k].norm()).cuda().contiguous() for k in ('B2','B3')]
routes=[]
for key in ['B2','B3']:
 b=base[key].cuda()
 if K==2:
  delta=b[:,1]-b[:,0];r=delta.sign()*round(float(delta.abs().mean())*16384)/16384
  routes.append(t.stack([-r/2,r/2],1))
 else:routes.append(b.sign()*b.abs().mean())
spec=dict(options=vars(cfg),fold=fold,split=part,dataset=dataset_sha,seed=seed,data=data,method=method,W=W,F=F,rule=rule,pct=pct,epochs=epochs,arm=arm,lr=lr,worker=sha(Path(__file__)),kernel=sha(src),initial=initsha,scales=scales,inputs=[hashlib.sha256(np.ascontiguousarray(q).tobytes()).hexdigest() for q in (x,y,v,vy)])
file(d/'config.json',json.dumps(spec,indent=2))
X=t.as_tensor(x,device='cuda',dtype=t.float32);V=t.as_tensor(v,device='cuda',dtype=t.float32)
Y=t.nn.functional.one_hot(t.as_tensor(y,device='cuda',dtype=t.long),K).float()
N=100 if smoke and data=='open' else 16 if smoke else len(X)
quota=0
single=t.tensor([1,0],device='cuda',dtype=t.long)
random_step=t.full((1280,),.5,device='cuda')
xx=X[:1].clone();yy=Y[:1].clone()
tau=[l.taus()[l.group_id].detach().contiguous() for l in [m.lif1,m.lif2,m.lif3]]
rem=[t.zeros_like(c) for c in codes]
counter=t.zeros(K,device='cuda',dtype=t.long)
stats=t.zeros((3,6),device='cuda',dtype=t.long)
log=t.zeros((N,9),device='cuda',dtype=t.float64)
ctrl=t.tensor([0,0,0,0],device='cuda')
fired=t.zeros((),device='cuda',dtype=t.long)
memory=[t.zeros_like(x) for x in fb] if op else []
noise=t.ones(2,16,device='cuda');noise[:,::2]=-1
half=[t.full_like(x,.5) for x in tau[1:]]

rt=Runtime();mod=rt.compile(src.read_text()+"""
extern "C" __global__ void post26(const float*s,const float*t,const float*p,const float*b,float*out,int n,int T){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 float f=0;
 for(int j=i*T;j<(i+1)*T;j++){
  f=.5f*(b[i]+(j==i*T?0.f:t[i]*(1.f-s[j-1])*f));
  out[j]=p[j]*f;
 }
}
""")[0]
def call(k,args,z,*dims):rt.launch(mod,k,args+[ct.c_int(v) for v in (z,*dims)],z)

class Spike(t.autograd.Function):
 @staticmethod
 def forward(ctx,x,tau):
  x=x.contiguous();s=t.empty_like(x);p=t.empty_like(x)
  ctx.d=(x.numel()//x.shape[-1],x.shape[-1],x.shape[1],x.shape[2])
  call('lif',[x,tau,s,p],*ctx.d);ctx.save_for_backward(tau,s,p);ctx.mark_non_differentiable(p)
  return s,p
 @staticmethod
 def backward(ctx,g,_):
  tau,s,p=ctx.saved_tensors;out=t.empty_like(s)
  call('back',[g.contiguous(),tau,s,p,out],*ctx.d)
  return out,None

def lif(x,l):return Spike.apply(x,tau[l])
def forward(x,train=False):
 a,_=lif(m.bn1(m.temporal(x[:,None])),0)
 b,p=lif(m.bn2(m.spatial(a)),1)
 if train and op:b=b+.05*noise[0].view(1,16,1,1)
 u=m.sep_dw(m.pool1(b));c,q=lif(m.bn3(m.sep_pw(u)),2)
 if train and op:c=c+.05*noise[1].view(1,16,1,1)
 h=m.pool2(c).mean(-1).flatten(1)
 return m.fc(h),h,[(a,p,b),(u,q,c)]

if data!='open':
 m.train()
 for layer in [m.bn1,m.bn2,m.bn3]:layer.momentum=None
 for block in X.split(32):forward(block)
 m.eval()
bn=[(l.weight/(l.running_var+l.eps).sqrt()).contiguous() for l in (m.bn2,m.bn3)]
if bp:
 for p in weights:p.requires_grad_(True)
def gradients(rec,hot,slow=False):
 z,h,states=rec;err=z.softmax(1)-hot
 loss=-(z.log_softmax(1)*hot).sum()
 rival=(z-hot*1e6).argmax(1)
 other=(t.arange(K,device='cuda')[None,:]==rival[:,None]).float()
 idx=(((z*(other-hot)).sum()*64+.5).floor()).clamp(-512,512)
 q=(256*(idx/64).sigmoid()).round().long()
 i,u,period,uniform=ctrl.unbind()
 fire=t.ones_like(q);forced=t.zeros_like(q)
 if pulse:
  den=25600;mass=q*100
  res=counter+mass*(single if rule=='global' else hot[0].long())
  fire=(res//den).sum()
  if rule=='prob':fire=(u<mass).long()
  if rule=='periodic':fire=period
  if rule=='uniform':fire=uniform
  if rule=='dense':fire=t.ones_like(q)
  if not slow and rule in ('class','global'):counter.copy_(res%den)
  err=(other-hot)*fire
 if not slow:
  fired.add_(fire)
  log.index_copy_(0,i.view(1),t.stack([loss.detach(),q,hot.argmax(),fire,forced,states[0][0].mean(),states[0][2].detach().mean(),states[1][2].detach().mean(),(z.argmax()==hot.argmax()).float()]).double()[None,:])
 if bp:return list(t.autograd.grad(loss,weights))
 if method=='readout':return [t.zeros_like(p) for p in weights[:2]]+[err.T@h]
 if pulse:
  # Current class contrast projected through the DC response of the separable block.
  head=weights[2][1]-weights[2][0]
  spatial=((head*bn[1])@weights[1].view(16,16))*m.sep_dw.weight.view(16,16).sum(1)
  live=[spatial,head]
 out=[]
 for j,(pre,psi,spikes) in enumerate(states):
  T=pre.shape[-1];k=C if j==0 else 16
  if op:
   if slow:B=.99999*memory[j]+.0002*(noise[j,:,None]*z)
   else:
    B=memory[j];B.mul_(.99999).addmm_(noise[j,:,None],z,alpha=.0002)
  else:B=fb[j]
  if slow:
   v=pre[:,t.arange(16,device='cuda')//2] if j==0 else pre[:,:,0].unsqueeze(1)
   tr=t.zeros_like(v[...,0]);S=t.zeros(1,16,k,device="cuda");post=t.zeros_like(bn[j])
   for i,x in enumerate(v.unbind(-1)):
    tr=tr*(tau[j+1].view(1,16,1) if op or pulse else .5)+x
    post=t.ones_like(bn[j]) if pulse else bn[j] if op else .5*(bn[j]+tau[j+1]*post*(1-spikes[0,:,0,i-1]))
    S+=tr*(post*psi[0,:,0,i]).view(1,16,1)
   S/=T
  else:
   S=t.empty(1,16,k,device='cuda')
   if pulse:w=psi
   elif op:w=psi*bn[j].view(1,16,1,1)
   else:
    w=t.empty_like(psi)
    call('post26',[spikes,tau[j+1],psi,bn[j],w],16,T)
   call('elig',[pre.contiguous(),tau[j+1] if op or pulse else half[j],w.contiguous(),S],S.numel(),T,k,int(j==0),0)
  if pulse:
   if cfg.feedback=='fixed':
    out.append(((err@routes[j].T)[:,:,None]*S*(4 if j==0 else 1)).reshape_as(weights[j]))
    continue
   signal=live[j]
   gain=routes[j][:,1].abs().mean()*2
   signal=gain*(signal/signal.abs().mean().clamp_min(1e-8)).clamp(-3,3)
   out.append((err[:,1,None,None]*signal[None,:,None]*S*(4 if j==0 else 1)).reshape_as(weights[j]))
  else:out.append(((err@B.T)[:,:,None]*S).reshape_as(weights[j]))
 if cfg.head_only:
  out[0].zero_();out[1].zero_()
 return out+[err.T@(h-h.mean() if pulse else h)]
sums=[t.zeros_like(c) for c in codes];clips=[t.zeros_like(c) for c in codes]
state=sums+clips+weights+memory+codes+rem+[counter,stats,fired]
@t.no_grad()
def reset():
 for c,p,r,x0,sc in zip(codes,weights,rem,initial,scales):
  c.copy_((x0/sc).round().long());r.zero_();p.copy_(c*sc if quant else x0)
 counter.zero_();stats.zero_();fired.zero_()
 for a in memory+sums+clips:a.zero_()
@t.no_grad()
def restore(saved):
 for a,b in zip(state,saved):a.copy_(b)
def step():
 grads=gradients(forward(xx,True),yy)
 with t.no_grad():
  for i,(p,g,c,r,sc) in enumerate(zip(weights,grads,codes,rem,scales)):
   if quant:
    unit=2**bits[i]
    target=g*(unit*lr/sc)
    if cfg.rounding=='stochastic':
     start_i=[0,992,1248][i];u=random_step[start_i:start_i+g.numel()].view_as(g)
     inc=(target.floor()+(u<target-target.floor())).long()
    else:inc=(target+.5).floor().long()
    a=r-inc
    carry=(a+unit//2)//unit if i==2 else t.div(a,unit,rounding_mode='trunc')
    raw=c+carry;new=raw.clamp(-lim,lim);rr=a-carry*unit
    counts=t.stack([(c!=new).sum(),(raw!=new).sum(),(inc!=0).sum(),(rr!=r).sum(),(g!=0).sum(),((g!=0)&(inc==0)).sum()])
    sums[i].sub_(inc);clips[i].add_(raw-new)
    c.copy_(new);r.copy_(rr);p.copy_(c*sc)
   else:
    prev=p.clone();p.add_(g,alpha=-.01)
    nz=(p!=prev).sum()
    counts=t.stack([nz,nz*0,(g!=0).sum(),nz*0,(g!=0).sum(),((g!=0)&(p==prev)).sum()])
   stats[i].add_(counts)
reset()
assert t.allclose(forward(xx)[0],m(xx)['logits'],atol=1e-6)
counter.fill_(25599)
if bp:
 def reference(x,l):
  u=t.zeros_like(x[...,0]);out=[]
  for v0 in x.unbind(-1):
   u=u*tau[l][None,:,None]+v0
   s=(u>1).float();out.append(s+(u-u.detach())/(1+4*(u.detach()-1)**2));u=u*(1-s)
  return t.stack(out,-1),None
 old=lif;lif=reference;slow=gradients(forward(xx),yy,True);lif=old
else:slow=gradients(forward(xx,True),yy,True)
fast=gradients(forward(xx,True),yy)
err=[(a-b).abs().max().item() for a,b in zip(fast,slow)]
assert max(err)<1e-5,err
reset()
stream=t.cuda.Stream();stream.wait_stream(t.cuda.current_stream())
with t.cuda.stream(stream):
 for k in range(4):step()
 reset()
t.cuda.current_stream().wait_stream(stream)
graph=t.cuda.CUDAGraph()
with t.cuda.graph(graph,stream=stream):step()
reset();step();trial=[p.detach().clone() for p in state];reset();graph.replay()
assert all(t.allclose(p,q,atol=1e-7) for p,q in zip(state,trial));reset()
put(d/'preflight.json',dict(grad_errors=err,graph=True))
print('preflight OK',spec['method'],flush=True)

def ba(y,p):
 return float(np.mean([(p[y==k]==k).mean() for k in range(K)])) if len(np.unique(y))==K else None
@t.no_grad()
def logits(a):
 return t.cat([forward(q)[0] for q in a.split(32)]).cpu().numpy()
def predict(z,cut):
 if K>2:return z.argmax(1)
 return ((z[:,1]-z[:,0])>cut).astype(int)
def causal(z,cut):
 result=[]
 for j,s in enumerate(z[:,1]-z[:,0]):
  if j%100==0:b=cut
  result.append(int(s>b));b+=(float(s)-b)/16
 return np.array(result)
def evaluate(a,y,ids,split,cut):
 z=logits(a);p=predict(z,cut);pc=causal(z,cut) if data=='open' else p
 np.savez_compressed(d/(split+'.npz'),logits=z,y=y,subject=ids,pred=p,online=pc,cut=cut)
 return [dict(split=split,subject=str(i),ba=ba(y[ids==i],p[ids==i]),online_ba=ba(y[ids==i],pc[ids==i])) for i in np.unique(ids)]
f=d/'final.pt';history=[];theory=[];start=time.time()
if f.exists():
 saved=t.load(f,map_location='cpu',weights_only=True);assert saved['spec']==spec
 m.load_state_dict(saved['model']);restore(saved['state'])
 history=saved['history'];theory=saved['theory']
def check_precision():
 bounds=[]
 for j,(c,r,x0,sc) in enumerate(zip(codes,rem,initial,scales)):
  if quant:
   unit=2**bits[j]
   residual=sums[j]-(c-(x0/sc).round().long()+clips[j])*unit
   assert t.equal(residual,r) and int(r.abs().max())<unit and int(c.abs().max())<=lim
   bounds.append(float(r.abs().max())/unit)
 return bounds
def check_pulses(arr,epoch):
 rng=np.random.default_rng(seed*1000+epoch)
 for k in range(K):
  sub=arr[arr[:,2]==k]
  if not len(sub):continue
  target=sub[:,1].cumsum().astype(np.int64);det=target//256
  if rule=='class':assert np.array_equal((target+initial_mass[k]//100)//256,sub[:,3].cumsum())
  for name,actual in [('det',det),('random',(rng.random(len(sub))*256<sub[:,1]).cumsum()),('periodic',np.arange(1,len(sub)+1)//2),('threshold',(sub[:,1]>=128).cumsum())]:
   diff=actual-target/256
   if name=='det':assert abs(diff).max()<1
   theory.append(dict(epoch=epoch,label=k,arm=name,max_abs=float(abs(diff).max()),final=float(diff[-1]),n=len(sub)))
for epoch in range(len(history),epochs):
 rng=np.random.default_rng(seed+epoch*10000);order=rng.permutation(len(X))[:N]
 if rule in ('periodic','uniform'):
  ref=d.with_name(d.name.replace('_'+rule+'_','_class_'))
  quota=read(ref/'done.json')['epochs_data'][epoch]['events']
 if cfg.rounding=='stochastic':draws=t.rand((N,1280),device='cuda',generator=t.Generator(device='cuda').manual_seed(987654+1000*seed+epoch))
 j0=np.arange(N)
 controls=t.tensor(np.stack([j0,rng.integers(25600,size=N),((j0+1)*quota//N-j0*quota//N),rng.permutation(N)<quota],1),device='cuda')
 if op:perturb=t.randint(2,(N,2,16),generator=t.Generator(device='cuda').manual_seed(100000*seed+epoch),device='cuda').float().mul_(2).sub_(1)
 # Keep the natural accumulator continuous over epochs.

 initial_mass=counter.cpu().numpy().copy()
 stats.zero_();fired.zero_()
 for j,i in enumerate(order):
  if j%512==0:
   t.cuda.synchronize();put(d/'progress.json',dict(done=epoch*N+j,total=N*epochs,time=time.time()))
   if (root/'PAUSE').exists():sys.exit(75)
  if cfg.rounding=='stochastic':random_step.copy_(draws[j])
  ctrl.copy_(controls[j]);xx.copy_(X[i:i+1]);yy.copy_(Y[i:i+1])
  if op:noise.copy_(perturb[j])
  graph.replay()
 arr=log.cpu().numpy()
 assert np.isfinite(arr).all() and all(t.isfinite(p).all() for p in weights)
 if rule in ('uniform','periodic'):assert int(fired)==quota
 if rule=='global':assert np.array_equal((arr[:,1].cumsum().astype('int64')+initial_mass[0]//100)//256,arr[:,3].cumsum())
 if pulse:check_pulses(arr,epoch)
 np.savez_compressed(d/f'trace{epoch+1}.npz',order=order,trace=arr.astype('float32'),mass=initial_mass)
 z=logits(X[:N]);cut=float((z[:,1]-z[:,0]).mean()) if K==2 else 0.
 dev=logits(V) if data=='open' else None;p=predict(dev,cut) if dev is not None else None
 counts=stats.sum(0).tolist()
 row=dict(epoch=epoch+1,loss=float(arr[:,0].mean()),train_acc=float(arr[:,8].mean()),dev_ba=ba(vy,p) if p is not None else None,cut=cut,events=int(fired),forced_on=int(sum(arr[:,4]>0)),forced_off=int(sum(arr[:,4]<0)),max_residue=max(check_precision(),default=None))
 row.update(zip(['weight_changes','clips','nonzero_inc','residue_changes','nonzero_grad','lost'],counts))
 for j in range(3):
  row['spike'+str(j+1)]=float(arr[:,5+j].mean());row['layer'+str(j+1)]=stats[j].tolist()
 history.append(row)
 t.save(dict(spec=spec,state=state,model=m.state_dict(),history=history,theory=theory),d/'pending.pt');os.replace(d/'pending.pt',f)
 table(d/'epochs.csv',history)
 print(epoch+1,row['dev_ba'],row['events'],flush=True)
cut=history[-1]['cut']
subjects=evaluate(V,vy,vid,'dev' if data=='open' else 'hold',cut)
if theory:table(d/'theory.csv',theory)
if data=='open':
 h,hy,hid=subset('test');H=t.as_tensor(h,device='cuda')
 assert len(h)==1800 and not set(vid)&set(hid)
 subjects+=evaluate(H,hy,hid,'hold',cut)
table(d/'subjects.csv',subjects)
result=dict(**spec,seconds=time.time()-start,params=sum(p.numel() for p in weights),subjects=subjects,epochs_data=history,checkpoint=sha(f))
put(d/'progress.json',dict(done=epochs*N,total=epochs*N,time=time.time()))
put(d/'done.json',result)

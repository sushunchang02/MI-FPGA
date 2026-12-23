import sys
import json,hashlib,time,gc
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.signal import butter,ellip,ellipord,sosfilt,sosfreqz
P=Path(__file__).resolve().parent;from support import OUT as WORK;OUT=WORK/'filtered';OUT.mkdir(exist_ok=True,parents=True)
SPEC=dict(subjects=list(range(1,55)),sessions=[1,2],variable='EEG_MI_train ONLY',fs_in=1000,fs_out=100,bandpass='Butterworth order4 8-30Hz',antialias='elliptic pass35 stop50Hz rp.1dB rs80dB',state='continuous within raw training record, zero initialized once per record',onset='raw t used as zero-based index, validated against all smt epochs; output starts ceil(t/10)*10, offset recorded',labels='2-y_dec',scope='training records only; original official test never loaded; filtering causal; no per-record statistical normalization')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 (OUT/'protocol.json').write_text(json.dumps(SPEC,indent=2));manifest=[]
 n,wn=ellipord(35,50,.1,80,fs=1000);sos=np.concatenate([butter(4,[8,30],btype='bandpass',fs=1000,output='sos'),ellip(n,.1,80,wn,fs=1000,output='sos')]);np.save(OUT/'filter_sos.npy',sos)
 for subject in SPEC['subjects']:
  for session in SPEC['sessions']:
   dst=OUT/f'subj{subject:02d}_sess{session}_train.npz';side=dst.with_suffix('.json')
   
   raw=Path(sys.argv[1])/f'session{session}/s{subject}/sess{session:02d}_subj{subject}_EEG_MI.mat';d=loadmat(raw,variable_names=['EEG_MI_train'],simplify_cells=True)['EEG_MI_train'];x=d['x'];t=np.asarray(d['t'],dtype=np.int64);assert np.all(np.diff(t)>0);assert int(d['fs'])==1000
   epoch_error=max(float(np.max(np.abs(x[int(i):int(i)+4000]-d['smt'][:,j,:]))) for j,i in enumerate(t));assert epoch_error==0,epoch_error
   z=np.empty(((len(x)+9)//10,x.shape[1]),dtype='float64');zi=np.zeros((len(sos),2,x.shape[1]))
   for start in range(0,len(x),10000):
    chunk,zi=sosfilt(sos,x[start:start+10000],axis=0,zi=zi);v=chunk[::10];z[start//10:start//10+len(v)]=v
   starts=(t+9)//10;epochs=np.stack([z[i:i+400].T for i in starts]).astype('float32');assert epochs.shape==(100,62,400);assert np.isfinite(epochs).all()
   np.savez_compressed(dst,x=epochs,y=2-np.asarray(d['y_dec'],dtype=np.int64),fs=100,onset_raw=t,onset_output_raw=starts*10,onset_seconds=t/1000.,ch_names=np.asarray(d['chan'],dtype=str))
   row=dict(subject=subject,session=session,raw_file=str(raw),raw_sha256=sha(raw),cache_file=str(dst),cache_sha256=sha(dst),raw_variable='EEG_MI_train',epoch_alignment_max_error=epoch_error,offset_ms=(starts*10-t).tolist(),shape=list(epochs.shape));side.write_text(json.dumps(row,indent=2));manifest.append(row);(OUT/'manifest_partial.json').write_text(json.dumps(manifest,indent=2));print(subject,session,'saved',flush=True);del d,x,z,epochs;gc.collect()
 (OUT/'manifest.json').write_text(json.dumps(dict(status='DONE',protocol=SPEC,records=manifest,script_sha256=sha(Path(__file__))),indent=2))
if __name__=='__main__':main()

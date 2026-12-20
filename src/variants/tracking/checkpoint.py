"""Private campaign checkpoints, loaded only from the same run's trusted files."""
import hashlib
import json
import os
import pickle
import random
import time
from pathlib import Path
import numpy as np

class Checkpoint:
    def __init__(self, run, identity):
        self.run=Path(run);self.root=self.run/'checkpoints';self.root.mkdir(exist_ok=True)
        self.identity=identity;self.every=int(os.environ.get('TRACKING_CHECKPOINT_EVERY','1800'))
        self.pause_at=int(os.environ.get('TRACKING_PAUSE_AT','-1'))
        self.path=self.root/'latest.pkl'
    def restore(self):
        if os.environ.get('TRACKING_RESUME')!='1':return None
        with self.path.open('rb') as f: state=pickle.load(f)
        if state['identity']!=self.identity:raise RuntimeError('Checkpoint identity mismatch')
        np.random.set_state(state['numpy_state']);random.setstate(state['random_state'])
        return state
    def save(self, next_step, histories, soc, timing, cost, elapsed_rt, audit):
        if not self.every or next_step%self.every:return
        audit.flush()
        state=dict(identity=self.identity,next_step=next_step,histories=histories,soc=np.asarray(soc),
                   timing=timing,cost=cost,elapsed_rt=elapsed_rt,numpy_state=np.random.get_state(),random_state=random.getstate())
        tmp=self.root/'latest.tmp'
        with tmp.open('wb') as f:pickle.dump(state,f,protocol=pickle.HIGHEST_PROTOCOL);f.flush();os.fsync(f.fileno())
        if self.path.exists():self.path.replace(self.root/'previous.pkl')
        tmp.replace(self.path)
        meta=dict(next_step=next_step,created_unix=time.time(),bytes=self.path.stat().st_size,
                  identity=self.identity,elapsed_rt_seconds=elapsed_rt)
        (self.root/'latest.json').write_text(json.dumps(meta,indent=2))
        if next_step==self.pause_at:raise SystemExit(75)

def fingerprint(*arrays):
    h=hashlib.sha256()
    for a in arrays:
        a=np.asarray(a,dtype=np.float64);h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()

def trim_audit(path, next_step):
    path=Path(path);tmp=path.with_suffix('.resume.tmp')
    with path.open() as src,tmp.open('w') as dst:
        for line in src:
            try:r=json.loads(line)
            except json.JSONDecodeError:continue
            if r['step']<next_step:dst.write(line)
    tmp.replace(path)

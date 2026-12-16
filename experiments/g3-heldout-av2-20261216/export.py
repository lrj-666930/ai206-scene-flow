import pickle,numpy as np
from pathlib import Path
import hashlib,sys
path=Path(sys.argv[1])
assert hashlib.sha256(path.read_bytes()).hexdigest()=='92364f21d68e47b24f6982cd81f74c4d734cc84bc95ca1484be0ffff0ab4142c'
m=pickle.load(path.open("rb"))
s,n=m[0],m[1]
x=np.random.default_rng(1216).normal(size=(256,19))*s.scale_+s.mean_
np.savez(sys.argv[2],mean=s.mean_,scale=s.scale_,w0=n.coefs_[0],w1=n.coefs_[1],w2=n.coefs_[2],b0=n.intercepts_[0],b1=n.intercepts_[1],b2=n.intercepts_[2],x=x,y=m.predict(x),y32=m.predict(x.astype('float32')))

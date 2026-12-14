import sys,h5py,numpy as np,torch
sys.path.insert(0,'../burgers')
import run_burgers_residual_diagnosis as d
basis=d.load_basis_v3()
ti,xi=basis['t_idx'],basis['x_idx']
ix=(ti[:,None]*1024+xi).ravel()
with h5py.File(d.DATA_PATH,'r') as f:
    b=np.concatenate([f['tensor'][i:i+100].reshape(100,-1)[:,ix] for i in range(7000,10000,100)]).astype(float)
d.N_TEST=3000
d.attr02.SEED_EVAL_OFFSET=870000
model=d.load_mlp_model(d.V3_MLP_CKPT,'cuda')
with torch.no_grad():
    c,err,nfe,sec=d.evaluate_method_samples(model,basis,b,'stepwise_qr')
    assert np.max(err)<1e-9
    np.savez('burg.npz',c=c,ix=ix,phi=basis['Phi_orth'],psi=basis['Psi_orth'],rot=basis['U_pca'],start=7000,path=str(d.DATA_PATH),dims=[201,1024])
    print('complete',c.shape,np.max(err),nfe,sec)

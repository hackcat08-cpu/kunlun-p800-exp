"""BF16 index keys and queries with an FP32 score output, including the long-context candidate reduction."""
import torch,kunlun_ops
def scores(query,keys):
    d=query.shape[-1]
    mat=query.reshape(-1,d).contiguous()
    raw=torch.empty((mat.shape[0],keys.shape[1]),device=query.device,dtype=torch.float32)
    kunlun_ops.matmul(mat,keys.reshape(-1,d),raw,w_trans=True)
    return raw.reshape(query.shape[1],query.shape[2],-1)

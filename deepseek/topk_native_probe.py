import torch, cocopod, xspeedgate_ops, time
for b,n in [(1,553),(512,553),(1,8250),(512,8250)]:
 torch.manual_seed(7)
 s=torch.rand(b,n); lens=torch.full((b,),n,dtype=torch.int32); pages=torch.arange((n+63)//64,dtype=torch.int32).repeat(b,1)
 out=torch.empty(b,512,dtype=torch.int32,device='cuda'); x=s.cuda(); l=lens.cuda(); p=pages.cuda()
 t=time.monotonic(); torch.ops.xspeedgate_ops.topk_transform(x,l,p,out,512,None,64,True); torch.cuda.synchronize()
 got=out.cpu().long(); ref=s.half().float().topk(512,dim=1).indices
 assert got.min()>=0 and got.max()<n
 a=s.half().float().gather(1,got).sort(1).values; z=s.half().float().gather(1,ref).sort(1).values
 print('max score delta',float((a-z).abs().max()),flush=True)
 assert torch.allclose(a,z,atol=1e-6,rtol=0),(b,n,'mismatch')
 print('PASS',b,n,round(time.monotonic()-t,3),flush=True)

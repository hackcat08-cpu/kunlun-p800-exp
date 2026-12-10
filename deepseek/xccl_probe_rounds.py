import os, datetime, torch, torch.distributed as dist
rank=int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(rank)
print(f"START rank={rank} devices={torch.cuda.device_count()}",flush=True)
dist.init_process_group("nccl", timeout=datetime.timedelta(seconds=45))
for i in range(3):
 x=torch.tensor([rank+1.0],device="cuda")
 dist.all_reduce(x)
 torch.cuda.synchronize()
 print(f"RESULT rank={rank} round={i} value={x.item()}",flush=True)
# no explicit barrier
print(f"DONE rank={rank}",flush=True)
dist.destroy_process_group()

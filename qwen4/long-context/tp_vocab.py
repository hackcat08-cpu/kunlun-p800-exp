"""Greedy vocabulary-parallel argmax, including first-token tie breaking in vocabulary order."""
from copy import copy
import torch
import torch.distributed as dist
import torch.nn.functional as F
from qwen4_xpu_fast import Graph
def global_argmax(logits,first):
    values,indices=logits.max(-1)
    shape=indices.shape
    row=torch.stack((values.float().flatten(),(indices+first).float().flatten())).contiguous()
    all_rows=torch.empty((dist.get_world_size()*2,row.shape[1]),dtype=torch.float32,device=row.device)
    dist.all_gather_into_tensor(all_rows,row)
    all_rows=all_rows.view(dist.get_world_size(),2,-1)
    owner=all_rows[:,0].argmax(0,keepdim=True)
    return all_rows[:,1].gather(0,owner).view(shape).long()
def install(model,spec,rank):
    vocab=model.lm_head.weight.shape[0]
    first,stop=vocab*rank//4,vocab*(rank+1)//4
    weight=model.lm_head.weight[first:stop]
    model.lm_head._select_ids=lambda hidden:global_argmax(F.linear(hidden,weight),first)
    draft=spec.drafter
    linear=copy(draft.int8_output)
    linear.data=linear.data[first:stop]
    linear.maximums=linear.maximums[first:stop]
    draft._select_draft=lambda mixed:global_argmax(linear(mixed),first)
    def propose(token,hidden,position,bucket):
        torch.cuda.set_device(draft.device)
        graph,buffer=draft.graphs[bucket]
        slot=torch.full((1,),position-1,device=draft.device,dtype=torch.long)
        args=(token.to(draft.device),hidden.to(draft.device),slot)
        if graph is None:
            def body(current,previous,index):
                ids=[current]
                for delta in range(draft.depth):
                    previous=draft.forward(current,previous,index+delta,buffer)
                    mixed=draft.model.hyper_connection_mixer(previous)
                    current=global_argmax(linear(mixed),first)
                    ids.append(current)
                return torch.cat(ids,dim=-1)
            graph=Graph(body,args)
            draft.graphs[bucket]=graph,buffer
        return graph(*args)
    draft.propose=propose

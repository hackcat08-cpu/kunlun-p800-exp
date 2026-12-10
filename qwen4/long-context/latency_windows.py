"""Measured token delivery rates, aligned on speculative chunk arrivals, for a single request."""
import argparse,json,statistics
def windows(stamps,size=32):
    # A token becomes available when its verified proposal block finishes.
    result=[];prev=0
    for edge in range(size,stamps[-1][0]+1,size):
        end=next(t for n,t in stamps if n>=edge)
        result.append(size/(end-prev))
        prev=end
    return result
def analyze(path):
    for line in open(path):
        if not line.startswith('{'):continue
        d=json.loads(line)
        if d.get("event")=="decode_result":
            stamps=d["stamps"];n=d["completion_tokens"];prefill=None;full=n/d["elapsed"];text=d["text"]
        elif "timings" in d and "choices" in d:
            t=d["timings"];stamps=t.get("round_stamps",[]);n=d["usage"]["completion_tokens"];prefill=t["prefill_s"]
            full=(n-1)/(t["elapsed_s"]-prefill);text=d["choices"][0]["message"]["content"]
        else:continue
        w=windows(stamps) if stamps else []
        print(json.dumps(dict(completion=n,prefill_s=prefill,decode_tps=round(full,3),marker="VIOLET-6829" in text,
                      windows=[round(x,2) for x in w],min32=round(min(w),2) if w else None),ensure_ascii=False))
if __name__=="__main__":
    import sys
    for path in sys.argv[1:]:analyze(path)

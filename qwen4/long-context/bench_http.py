import json, time, urllib.request, datetime
from pathlib import Path
body=Path("request.json").read_bytes()
print("Start",datetime.datetime.now().isoformat(),flush=True)
req=urllib.request.Request("http://127.0.0.1:8045/v1/chat/completions",body,{"Content-Type":"application/json"})
start=time.monotonic()
with urllib.request.urlopen(req,timeout=36000) as stream: data=json.load(stream)
wall=time.monotonic()-start
usage=data["usage"]
assert usage["prompt_tokens"]>=262144,usage
t=data["timings"]
print(json.dumps(dict(wall_s=wall,decode_tps=(usage["completion_tokens"]-1)/(t["elapsed_s"]-t["prefill_s"]),**data),ensure_ascii=False),flush=True)

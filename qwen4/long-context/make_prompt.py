import hashlib, json, sysconfig
from pathlib import Path
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained("/model/tokenizer-compat",local_files_only=True,trust_remote_code=False)
lib=Path(sysconfig.get_path("stdlib"))
docs=[]
for path in sorted(lib.rglob("*.py")):
    name=path.relative_to(lib)
    if any(part in {"site-packages","dist-packages","__pycache__"} for part in name.parts):
        continue
    docs.append(f"\nFile {name.as_posix()}\n"+path.read_text(encoding="utf-8", errors="replace"))
    if sum(map(len,docs))>2200000:
        break
body="".join(docs)
intro="Source review dossier. The verification reference is VIOLET-6829.\n"
question="\nEnd of sources. First state the verification reference from the beginning. Then write a detailed engineering review of the Python modules above covering interfaces, error handling, and testing with concrete examples. Write at least 500 words."
def messages(n): return [{"role":"user","content":intro+body[:n]+question}]
def count(n): return len(tok.apply_chat_template(messages(n),add_generation_prompt=True, tokenize=True,return_dict=True,enable_thinking=False)["input_ids"])
low, high=0,len(body)
assert count(high)>=262144
while high-low>4:
    mid=(high+low)//2
    if count(mid)<262144: low=mid
    else: high=mid
n=next(i for i in range(low,high+1) if count(i)>=262144)
request=dict(model="Qwen4-35B-A3B",messages=messages(n),max_tokens=256,temperature=0,stream=False)
blob=json.dumps(request,ensure_ascii=False).encode()
Path("/tmp/q4-real256k-request.json").write_bytes(blob)
print(json.dumps(dict(prompt_tokens=count(n), corpus="CPython standard library source files", files=body[:n].count("\nFile "),characters=n,request_sha256=hashlib.sha256(blob).hexdigest())))

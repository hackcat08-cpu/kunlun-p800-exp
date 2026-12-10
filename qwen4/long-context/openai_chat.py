import json
import re
import uuid
from queue import Queue, Empty
from threading import Thread
from time import time
from fastapi import HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field

class Message(BaseModel):
    role: str
    content: str | list[dict] | None = None
    tool_calls: list[dict] | None = None
    tool_call_id: str | None = None
    name: str | None = None
    reasoning_content: str | None = None

    def normalized(self):
        m=self.model_dump(exclude_none=True)
        value=self.content
        if isinstance(value,list):
            pieces=[]
            for part in value:
                if part.get("type") not in ("text","input_text","output_text") or not isinstance(part.get("text"),str):
                    raise ValueError("This model accepts text content parts only")
                pieces.append(part["text"])
            value="".join(pieces)
        m["content"]=value or ""
        for call in m.get("tool_calls",[]):
            f=call.get("function")
            if not isinstance(f,dict):raise ValueError("Expected a function in assistant tool_calls")
            args=f.get("arguments",{})
            if isinstance(args,str):args=json.loads(args or "{}")
            if not isinstance(args,dict):raise ValueError("Function arguments must be a JSON object")
            f["arguments"]=args
        return m

class ChatRequest(BaseModel):
    model: str="Qwen4-35B-A3B"
    messages: list[Message]=Field(min_length=1)
    max_tokens: int | None=Field(default=None,ge=0,le=1048576)
    max_completion_tokens: int | None=Field(default=None,ge=0,le=1048576)
    temperature: float | None=Field(default=0,ge=0,le=2)
    stream: bool | None=False
    stream_options: dict | None=None
    tools: list[dict] | None=None
    tool_choice: str | dict | None=None

# Decoding with skip_special_tokens removes the outer tool_call tags, while
# the function and parameter tags remain as normal text.
TOOL_MARKERS = ("<tool_call>", "<function=")
FUNCTION_CALL = r"<function=([^>]+)>\s*(.*?)\s*</function>"
TOOL_CALL = re.compile(r"<tool_call>\s*" + FUNCTION_CALL + r"\s*</tool_call>|" + FUNCTION_CALL, re.S)


def tool_text_boundary(text):
    """Return how much text can be streamed before a possible tool call."""
    hits = [hit for marker in TOOL_MARKERS if (hit := text.find(marker)) >= 0]
    if hits:
        return min(hits)
    for length in range(min(max(map(len, TOOL_MARKERS)) - 1, len(text)), 0, -1):
        if any(length < len(marker) and text.endswith(marker[:length]) for marker in TOOL_MARKERS):
            return len(text) - length
    return len(text)


def parse_tools(text,tools):
    if not tools:
        return text,[]
    schemas={f.get("name"):f.get("parameters",{}).get("properties",{}) for t in tools for f in [t.get("function",{})]}
    boundary = tool_text_boundary(text)
    prefix, tail = text[:boundary], text[boundary:]
    matches = list(TOOL_CALL.finditer(tail))
    if not matches or TOOL_CALL.sub("", tail).strip():
        return text,[]
    calls=[]
    for match in matches:
        wrapped_name, wrapped_body, bare_name, bare_body = match.groups()
        name, body = (wrapped_name, wrapped_body) if wrapped_name is not None else (bare_name, bare_body)
        if name not in schemas:
            return text,[]
        args={}
        for arg,value in re.findall(r"<parameter=([^>]+)>\s*\n?(.*?)\n?\s*</parameter>",body,re.S):
            value=value.strip()
            if schemas[name].get(arg,{}).get("type")!="string":
                try:value=json.loads(value)
                except ValueError:pass
            args[arg]=value
        calls.append({"id":"call_"+uuid.uuid4().hex[:24],"type":"function","function":{"name":name,"arguments":json.dumps(args,ensure_ascii=False)}})
    return prefix,calls

def enable_http_errors(api):
    @api.exception_handler(RequestValidationError)
    async def validation(request,exc):
        # Log paths and rules only. Client prompts and credentials stay out of logs.
        fields=[(".".join(str(p) for p in e["loc"] if p!="body"),e["type"]) for e in exc.errors()]
        print("invalid chat request",fields,flush=True)
        message=", ".join(path+" ("+rule+")" for path,rule in fields)
        return JSONResponse({"error":{"message":message,"type":"invalid_request_error","param":fields[0][0] if fields else None}},status_code=400)
    @api.exception_handler(HTTPException)
    async def http_error(request,exc):
        return JSONResponse({"error":{"message":str(exc.detail),"type":"invalid_request_error"}},status_code=exc.status_code)

def response(run,r,tokenizer,tools,count):
    model=r.model; rid="chatcmpl-"+uuid.uuid4().hex; created=int(time())
    common={"id":rid,"created":created,"model":model}
    def parts(result):
        n=result.pop("completion_tokens");p=result.pop("prompt_tokens")
        content,calls=parse_tools(result.pop("text"),tools)
        reason="tool_calls" if calls else ("length" if n==count else "stop")
        usage={"prompt_tokens":p,"completion_tokens":n,"total_tokens":p+n}
        if "cached_prompt_tokens" in result:
            usage["prompt_tokens_details"]={"cached_tokens":result["cached_prompt_tokens"]}
        return content,calls,reason,usage
    if not r.stream:
        result=run(None);content,calls,reason,usage=parts(result)
        msg={"role":"assistant","content":content}
        if calls:msg.update(content=content or None,tool_calls=calls)
        return {**common,"object":"chat.completion","choices":[{"index":0,"message":msg,"finish_reason":reason}],"usage":usage,"timings":result}
    def stream():
        from transformers import TextStreamer
        import torch
        from threading import Event
        events=Queue();closed=Event()
        class Streamer(TextStreamer):
            def on_finalized_text(self,text,stream_end=False):
                if text and not closed.is_set():events.put(("text",text))
        def generate():
            try:
                decoder=Streamer(tokenizer,skip_special_tokens=True,clean_up_tokenization_spaces=False)
                def emit(ids):
                    if not closed.is_set():decoder.put(torch.tensor(ids))
                result=run(emit)
                decoder.end()
                events.put(("finish",parts(result)))
            except Exception:
                import traceback
                traceback.print_exc()
                events.put(("error",None))
        def chunk(delta,reason=None,usage=None):
            frame={**common,"object":"chat.completion.chunk","choices":[{"index":0,"delta":delta,"finish_reason":reason}]}
            if usage is not None:frame.update(choices=[],usage=usage)
            return "data: "+json.dumps(frame,ensure_ascii=False)+"\n\n"
        Thread(target=generate,daemon=True).start()
        pending="";sent=0
        try:
            yield chunk({"role":"assistant","content":""})
            while True:
                try:kind,data=events.get(timeout=10)
                except Empty:
                    yield ": keep-alive\n\n"
                    continue
                if kind=="error":
                    yield 'data: {"error":{"message":"Inference failed","type":"server_error"}}\n\n'
                    break
                if kind=="text":
                    pending+=data
                    emit=tool_text_boundary(pending) if tools else len(pending)
                    if emit:
                        yield chunk({"content":pending[:emit]});sent+=emit;pending=pending[emit:]
                    continue
                content,calls,reason,usage=data
                if len(content)>sent:yield chunk({"content":content[sent:]})
                if calls:yield chunk({"tool_calls":[dict(index=i,**c) for i,c in enumerate(calls)]})
                yield chunk({},reason)
                if (r.stream_options or {}).get("include_usage"):yield chunk({},usage=usage)
                break
            yield "data: [DONE]\n\n"
        finally:closed.set()
    return StreamingResponse(stream(),media_type="text/event-stream",headers={"Cache-Control":"no-cache","X-Accel-Buffering":"no"})

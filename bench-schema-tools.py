#!/usr/bin/env python3
"""response_format (JSON schema) together with tools: does the server answer, and with what?

usage: bench-schema-tools.py <api-key or ""> [port]
Each line is one greedy request against the running llama-server: schema alone, schema + tools
(no tool needed / tool needed / the turn after the tool result / tool_choice required and none /
streaming / two calls in one turn), and tools without a schema as a regression check, each with
thinking on and off. PASS means HTTP 200 and the expected kind of reply (a JSON object matching
the schema, or a tool call). On the unpatched prebuilt the "schema+tools" rows are HTTP 400.
The "no tool needed" rows can legitimately come back as a lookup call: that is the model's choice.
"""
import sys,json,urllib.request,urllib.error
key=sys.argv[1]
PORT=sys.argv[2] if len(sys.argv)>2 else "18080"
schema={"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"}},"required":["name","age"],"additionalProperties":False}
tools=[{"type":"function","function":{"name":"lookup","description":"Look up a person's record by name. Returns name and age.","parameters":{"type":"object","properties":{"q":{"type":"string"}},"required":["q"]}}},
       {"type":"function","function":{"name":"get_weather","description":"Weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}}]
rf={"response_format":{"type":"json_schema","json_schema":{"name":"p","strict":True,"schema":schema}}}
def post(b,stream=False):
    b={"model":"x","max_tokens":600,"temperature":0,**b}
    req=urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json",**({"Authorization":"Bearer "+key} if key else {})})
    try:
        if not stream:
            r=json.load(urllib.request.urlopen(req,timeout=600)); c=r["choices"][0]; m=c["message"]
            return 200,c["finish_reason"],m.get("content") or "",m.get("tool_calls") or [],m
        content="";calls={};fin=None
        for raw in urllib.request.urlopen(req,timeout=600):
            l=raw.decode().strip()
            if not l.startswith("data:") or l.endswith("[DONE]"): continue
            for ch in json.loads(l[5:]).get("choices") or []:
                d=ch.get("delta") or {}; content+=d.get("content") or ""
                for tc in d.get("tool_calls") or []:
                    s=calls.setdefault(tc.get("index",0),{"id":tc.get("id"),"type":"function","function":{"name":"","arguments":""}})
                    s["function"]["name"]+=(tc.get("function") or {}).get("name") or ""; s["function"]["arguments"]+=(tc.get("function") or {}).get("arguments") or ""
                fin=ch.get("finish_reason") or fin
        return 200,fin,content,[calls[i] for i in sorted(calls)],None
    except urllib.error.HTTPError as e: return e.code,None,e.read().decode()[:100],[],None
def show(tag,res,want):
    code,fin,content,calls,_=res
    names=[c["function"]["name"] for c in calls]; args=[c["function"]["arguments"] for c in calls]
    okjson=False
    try: j=json.loads(content); okjson=isinstance(j,dict) and set(j)=={"name","age"} and isinstance(j["age"],int)
    except Exception: pass
    got="call" if names else ("json" if okjson else "text")
    print(("PASS" if code==200 and got==want else "FAIL"),tag,"|",code,fin,"| calls",names,args,"| content",repr(content[:60]))
A="Return a person named Ana aged 30 as JSON."
B="Look up the record of Ana Lopez with the lookup tool, then answer with her record as a JSON object with the keys name and age."
for think in (True,False):
    k={"chat_template_kwargs":{"enable_thinking":think}}; t=f"think={think}"
    show(f"schema only, {t}",post({**rf,**k,"messages":[{"role":"user","content":A}]}),"json")
    show(f"schema+tools, no tool needed, {t}",post({**rf,**k,"tools":tools,"messages":[{"role":"user","content":A}]}),"json")
    r=post({**rf,**k,"tools":tools,"messages":[{"role":"user","content":B}]}); show(f"schema+tools, tool needed, {t}",r,"call")
    if r[3]:
        m=r[4]; msgs=[{"role":"user","content":B},{"role":"assistant","content":m.get("content") or "","tool_calls":m["tool_calls"]},
                      {"role":"tool","tool_call_id":m["tool_calls"][0]["id"],"content":json.dumps({"name":"Ana Lopez","age":41})}]
        show(f"  follow-up after tool result, {t}",post({**rf,**k,"tools":tools,"messages":msgs}),"json")
    show(f"schema+tools required, {t}",post({**rf,**k,"tools":tools,"tool_choice":"required","messages":[{"role":"user","content":A}]}),"call")
    show(f"schema+tools none, {t}",post({**rf,**k,"tools":tools,"tool_choice":"none","messages":[{"role":"user","content":B}]}),"json")
    show(f"schema+tools streaming, tool needed, {t}",post({**rf,**k,"tools":tools,"stream":True,"messages":[{"role":"user","content":B}]},True),"call")
    show(f"schema+tools streaming, no tool, {t}",post({**rf,**k,"tools":tools,"stream":True,"messages":[{"role":"user","content":A}]},True),"json")
    # regressions: no schema
    show(f"tools only auto, tool needed, {t}",post({**k,"tools":tools,"messages":[{"role":"user","content":B}]}),"call")
    show(f"tools only auto, plain question, {t}",post({**k,"tools":tools,"messages":[{"role":"user","content":"What is 2+2? Answer with the number only."}]}),"text")
    show(f"tools only required, {t}",post({**k,"tools":tools,"tool_choice":"required","messages":[{"role":"user","content":B}]}),"call")
show("schema+tools, two lookups (parallel)",post({**rf,"tools":tools,"messages":[{"role":"user","content":"Look up Ana Lopez and Budi Santoso with the lookup tool, both in one turn."}]}),"call")

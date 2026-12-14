"""Minimal OpenAI-compatible streaming mock (with vLLM-style /metrics and token_ids) to test fastbench for free."""
import json, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
STATE = {"drafts": 0, "acc": 0}
ANS = {"math": "4*3=12, 5*7=35, total 47, change 53.\nAnswer: 53", "json": '{"name":"P","age":29,"city":"Pune","skills":["Python"]}',
       "code": "```python\ndef f(x):\n    return x\n```"}
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        body = (f"vllm:spec_decode_num_drafts_total {STATE['drafts']}\nvllm:spec_decode_num_accepted_tokens_total {STATE['acc']}\n"
                if self.path == "/metrics" else '{"data":[{"id":"qwen4"}]}')
        self.send_response(200); self.end_headers(); self.wfile.write(body.encode())
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        p = req["messages"][0]["content"]
        kind = "math" if "Answer:" in p else "json" if "JSON" in p else "code" if "Python" in p else None
        text = ANS.get(kind, "Once upon a time there was a lighthouse. " * 5)
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
        toks = text.split(" ")
        for i, t in enumerate(toks):
            ev = {"choices": [{"delta": {"content": t + (" " if i < len(toks) - 1 else "")}, "token_ids": [hash(t) % 1000],
                               "finish_reason": "stop" if i == len(toks) - 1 else None}]}
            self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode()); time.sleep(0.002)
        STATE["drafts"] += 5; STATE["acc"] += 10
        self.wfile.write(f"data: {json.dumps({'choices': [], 'usage': {'completion_tokens': len(toks)}})}\n\ndata: [DONE]\n\n".encode())
ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()

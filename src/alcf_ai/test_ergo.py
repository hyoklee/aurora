"""Send one prompt to a model on the ALCF Inference Gateway and report timing,
token usage, reasoning and the answer.

Uses a 600 s read timeout, unlike the alcf-ai CLI's 30 s, so slow clusters
(e.g. ergo on tara) can finish. Requires `alcf-tokens login inference` first.

Run with the alcf-ai uv tool interpreter:
    ~/.local/share/uv/tools/alcf-ai/bin/python test_ergo.py minerva
    ~/.local/share/uv/tools/alcf-ai/bin/python test_ergo.py tara -n 4000
"""
import argparse
import time

from httpx import Timeout
from alcf_ai.client import InferenceClient

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("cluster", nargs="?", default="minerva")
p.add_argument("-m", "--model", default="ergo")
p.add_argument("-n", "--max-tokens", type=int, default=2000)
p.add_argument("-t", "--read-timeout", type=float, default=600.0)
p.add_argument("prompt", nargs="?",
               default="How do I know Pi is irrational? Be concise.")
a = p.parse_args()

c = InferenceClient(timeout=Timeout(10.0, read=a.read_timeout))
oai = c.clusters(a.cluster).openai
t = time.time()
r = oai.chat.completions.create(
    model=a.model, max_tokens=a.max_tokens,
    messages=[{"role": "user", "content": a.prompt}])
print(f"[{a.cluster}/{a.model}] {time.time() - t:.1f}s "
      f"finish={r.choices[0].finish_reason} usage={r.usage}")
m = r.choices[0].message
rc = getattr(m, "reasoning_content", None) or (m.model_extra or {}).get("reasoning")
print("REASONING:", (rc or "")[:400])
print("CONTENT:", m.content)

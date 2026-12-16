# alcf-ai install and ergo model test

Date: 2026-12-16
Host: aurora-uan-0010 (login node)

## Install

`alcf-ai` is the ALCF Inference Gateway SDK and CLI (PyPI, v0.23.0). Login is
handled by the separate `alcf-tokens` package.

```bash
uv tool install alcf-ai        # 0.23.0
uv tool install alcf-tokens
alcf-tokens login inference    # Globus: open the URL, paste the auth code back
alcf-tokens test-token inference
# {"ready": true, "error": null}
```

`alcf-tokens login` has no `--no-browser` flag. It prints the Globus URL and
waits on stdin for the authorization code, so it works fine over SSH.
`alcf-ai` never starts a login itself. Without a cached token, it fails and
prints the login command.

## Where ergo is served

`alcf-ai ls-endpoints` shows `ergo` on two clusters (OpenAI-compatible `api`
framework, `/v1/chat/completions`, `/v1/messages`, `/v1/responses`):

| Cluster | Models |
|---|---|
| tara (CLI default) | beam-1.0-fp8, **ergo**, google/gemma-4-31B-it-262k, inkling-2-small, inkling-bf16, mistral-large-4, muse-spark-bf16, nemotron-3-ultra, nemotron-35-super-vl, openai/gpt-oss-120b, openai/gpt-oss-20b |
| minerva | **ergo**, inkling-2-small, mistral-large-4-nvfp4, muse-spark-bf16 |
| metis | google/gemma-4-31B-it, mistralai/Mistral-Large-3-675B-Instruct-2512, openai/gpt-oss-120b |
| sophia (vLLM) | AuroraGPT, Llama 3.x/4, Gemma, Mistral, embeddings, etc. |

## Results

| Cluster | Command / call | Result |
|---|---|---|
| minerva | `alcf-ai chat -c minerva -m ergo "What is 17 * 23? Answer with just the number."` | `391` in about 4 s |
| minerva | API, `max_tokens=2000`, "How do I know Pi is irrational? Be concise." | 10.6 s, `finish=stop`, 1559 reasoning and about 131 answer tokens; correct (Niven's proof, Lambert 1761) |
| tara | `alcf-ai chat -c tara -m ergo -n 200 ...` | `content=None`, CLI crashes with `TypeError: Input data should be a string, not NoneType` |
| tara | `alcf-ai chat -c tara -m ergo -n 4000 ...` | `APITimeoutError` after about 95 s |
| tara | API, `max_tokens=2000`, read timeout 600 s | 99.7 s, `finish=length`, all 2000 tokens were reasoning, `content=None` |

## Findings

1. **Use minerva for ergo.** The same prompt takes about 10 s on minerva and
   over 100 s on tara, which is past the CLI's 30 s HTTP read timeout.
2. **ergo is a reasoning model.** Most of its output budget goes to hidden
   reasoning (about 1.5k tokens for a short math question). A small
   `-n`/`max_tokens` can end with no answer at all.
3. **CLI bug:** when the response has `content=None` (reasoning only),
   `alcf-ai chat` crashes in `rich.Markdown` instead of reporting that the
   output was truncated.
4. The CLI's `InferenceClient` default timeout is `Timeout(10.0, read=30.0)`.
   For slow clusters, call the API from Python with a longer read timeout:

```python
from httpx import Timeout
from alcf_ai.client import InferenceClient

c = InferenceClient(timeout=Timeout(10.0, read=600.0))
oai = c.clusters("minerva").openai          # OpenAI client on the gateway
r = oai.chat.completions.create(
    model="ergo", max_tokens=2000,
    messages=[{"role": "user", "content": "How do I know Pi is irrational? Be concise."}])
print(r.choices[0].finish_reason, r.usage)
print(r.choices[0].message.content)
```

The full test script is [`src/alcf_ai/test_ergo.py`](../src/alcf_ai/test_ergo.py)
(it takes the cluster, model, max tokens, read timeout and prompt as arguments).
Run it with the uv tool's interpreter:

```bash
~/.local/share/uv/tools/alcf-ai/bin/python src/alcf_ai/test_ergo.py minerva
~/.local/share/uv/tools/alcf-ai/bin/python src/alcf_ai/test_ergo.py tara -n 4000
```

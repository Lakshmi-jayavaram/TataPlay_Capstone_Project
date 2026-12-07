from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
import mock_llm
from llm_client import call_llm

# (a) Missing Authorization header -> 401; wrong URL -> 404
mock_llm.reset()
resp_no_auth = mock_llm.post(
    mock_llm.URL,
    headers={"Content-Type": "application/json"},
    json={"model": "openai/gpt-4o-mini", "messages": [{"role": "user", "content": "Hi"}]},
)
print("(a1) Missing Auth status:", resp_no_auth.status_code)

mock_llm.reset()
resp_bad_url = mock_llm.post(
    f"{mock_llm.URL}/wrong-endpoint",
    headers={"Content-Type": "application/json", "Authorization": "Bearer test-key"},
    json={"model": "openai/gpt-4o-mini", "messages": [{"role": "user", "content": "Hi"}]},
)
print("(a2) Wrong URL status:", resp_bad_url.status_code)

# (b) max_tokens=3 triggers finish_reason="length"
mock_llm.reset()
raw_short = mock_llm.post(
    mock_llm.URL,
    headers={"Content-Type": "application/json", "Authorization": "Bearer test-key"},
    json={
        "model": "openai/gpt-4o-mini",
        "messages": [{"role": "user", "content": "Explain Tata Play broadband and DTH plans in detail."}],
        "temperature": 0.0,
        "max_tokens": 3,
    },
)
print("(b) max_tokens=3 finish_reason:", raw_short.json()["choices"][0]["finish_reason"])
_ = call_llm(
    [{"role": "user", "content": "Explain Tata Play broadband and DTH plans in detail."}],
    max_tokens=3,
)

# (c) Stateless / no memory across separate vs multi-turn messages
mock_llm.reset()
ans_alone = call_llm([{"role": "user", "content": "What is my name?"}])
print("(c1) Name alone:", ans_alone)

ans_with_history = call_llm(
    [
        {"role": "user", "content": "My name is Asha."},
        {"role": "assistant", "content": "Nice to meet you, Asha."},
        {"role": "user", "content": "What is my name?"},
    ]
)
print("(c2) Name with history:", ans_with_history)

# (d) 30 calls after reset -> 3 rate limits recovered via retries -> 33 total post calls
mock_llm.reset()

post_calls = 0
_orig_post = mock_llm.post


def _counted_post(*args, **kwargs):
    global post_calls
    post_calls += 1
    return _orig_post(*args, **kwargs)


mock_llm.post = _counted_post
try:
    for i in range(30):
        _ = call_llm([{"role": "user", "content": f"Ping {i}"}])
finally:
    mock_llm.post = _orig_post

print("(d) Total calls to post after 30 logical requests:", post_calls)
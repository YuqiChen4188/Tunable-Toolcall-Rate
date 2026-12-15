"""Serper web-search execution with an aggressive local cache (paper Sec. 4 setup).

API-key resolution order (first hit wins):
  1. env var SERPER_API_KEY
  2. config/secret.json                <-- fill in {"serper_key": "..."} here


Every lookup (cache hit or paid API call) is appended to logs/serper_usage.jsonl,
tagged with SLURM_JOB_ID and SERPER_TAG.

Budget guard: with SERPER_MIN_BALANCE set, the live balance is checked before the
first paid call and every BALANCE_CHECK_EVERY paid calls of this process; below
the floor, search() raises SerperBudgetError so the run stops instead of feeding
failed searches to the model.
"""
import hashlib
import json
import os
import pathlib
import time
import urllib.error
import urllib.request

HERE = pathlib.Path(__file__).parent
CACHE_DIR = HERE / "serper_cache"
CACHE_DIR.mkdir(exist_ok=True)
USAGE_LOG = HERE / "logs" / "serper_usage.jsonl"
MAX_RETRIES = 6
BALANCE_CHECK_EVERY = 100
_paid_calls = 0


class SerperBudgetError(RuntimeError):
    """Live balance fell below SERPER_MIN_BALANCE."""


def balance():
    key, _ = resolve_key()
    req = urllib.request.Request("https://google.serper.dev/account",
                                 headers={"X-API-KEY": key})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.load(r).get("balance")


def check_budget():
    floor = os.environ.get("SERPER_MIN_BALANCE")
    if floor is None or _paid_calls % BALANCE_CHECK_EVERY:
        return
    bal = balance()
    if bal is not None and bal < int(floor):
        log_usage("budget_stop", "", balance=bal, floor=int(floor))
        raise SerperBudgetError(f"Serper balance {bal} < floor {floor}")

KEY_SOURCES = [HERE / "config" / "secret.json"]


def resolve_key():
    """Return (key, source_description); raises if nothing is configured."""
    if os.environ.get("SERPER_API_KEY"):
        return os.environ["SERPER_API_KEY"], "env SERPER_API_KEY"
    for p in KEY_SOURCES:
        try:
            d = json.loads(p.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            continue
        key = d.get("serper_key") or d.get("serper_api_key") or ""
        if key:
            return key, str(p)
    raise RuntimeError(
        "No Serper API key found. Put it in "
        f"{HERE/'config'/'secret.json'} as {{\"serper_key\": \"...\"}} "
        "or export SERPER_API_KEY."
    )


def log_usage(event, query, **extra):
    """Append one usage line; O_APPEND keeps concurrent writers' lines intact."""
    USAGE_LOG.parent.mkdir(exist_ok=True)
    rec = {"t": round(time.time(), 3), "event": event,
           "job": os.environ.get("SLURM_JOB_ID", "local"),
           "tag": os.environ.get("SERPER_TAG", ""),
           "q": query[:200], **extra}
    with open(USAGE_LOG, "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def fetch(query, num, timeout):
    """One paid API call, retried with backoff on rate limits and server errors."""
    key, _ = resolve_key()
    for attempt in range(MAX_RETRIES):
        req = urllib.request.Request(
            "https://google.serper.dev/search",
            data=json.dumps({"q": query, "num": num}).encode(),
            headers={"X-API-KEY": key, "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500:
                raise
            err = f"HTTP {e.code}"
        except (urllib.error.URLError, TimeoutError) as e:
            err = type(e).__name__
        log_usage("retry", query, attempt=attempt, error=err)
        time.sleep(2 ** attempt)
    raise RuntimeError(f"Serper failed after {MAX_RETRIES} attempts")


def search(query, num=5, timeout=20):
    """Cached Serper search; returns a compact text block for tool responses."""
    h = hashlib.sha256(f"{query}|{num}".encode()).hexdigest()[:24]
    cache_file = CACHE_DIR / f"{h}.json"
    if cache_file.exists():
        data = json.loads(cache_file.read_text())
        log_usage("hit", query)
    else:
        global _paid_calls
        check_budget()
        try:
            data = fetch(query, num, timeout)
        except Exception as e:
            log_usage("fail", query, error=str(e)[:200])
            raise
        log_usage("call", query)
        _paid_calls += 1
        tmp = cache_file.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps({"q": query, **data}))
        os.replace(tmp, cache_file)  # atomic: concurrent readers never see a partial file

    lines = []
    if "answerBox" in data:
        ab = data["answerBox"]
        lines.append(ab.get("answer") or ab.get("snippet") or "")
    for item in data.get("organic", [])[:num]:
        lines.append(f"{item.get('title','')}: {item.get('snippet','')}")
    return "\n".join(x for x in lines if x) or "No results."

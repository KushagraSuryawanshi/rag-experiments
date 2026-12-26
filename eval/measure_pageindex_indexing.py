# Measures one fresh PageIndex indexing of docs/attention.pdf, using the same
# client configuration as src/vectorless/pageindex_index.py. The index is built
# in a temporary directory that is deleted afterwards; .pageindex/ is not touched.
# Makes paid API calls.
# Usage (from the repo root): .venv/Scripts/python eval/measure_pageindex_indexing.py
#   ->  eval/results/pageindex-indexing-<runId>.json
#
# Token counts are the `usage` blocks the API returned, never estimates. They are
# read at the HTTP layer because PageIndex only returns summed usage: no request
# count, no model names, and no trace of attempts its retry loop repeated.
import functools
import json
import platform
import sys
import tempfile
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "vectorless"))
from pageindex_index import INDEX_MODEL, PDF, create_client  # noqa: E402


def read_usage(usage):
    """Chat Completions usage under the names the TS pipeline uses; None = not reported."""
    inputs = usage.get("prompt_tokens_details") or {}
    outputs = usage.get("completion_tokens_details") or {}
    return {
        "inputTokens": usage.get("prompt_tokens"),  # includes cached input
        "cachedInputTokens": inputs.get("cached_tokens"),
        "outputTokens": usage.get("completion_tokens"),  # includes reasoning
        "reasoningTokens": outputs.get("reasoning_tokens"),
        "totalTokens": usage.get("total_tokens"),
    }


def record_requests(requests):
    """Wrap httpx so every model request, failed or retried ones included, is
    appended to `requests`. LiteLLM sends its OpenAI calls through httpx."""

    def start(request):
        try:
            model = json.loads(request.content)["model"]
        except (httpx.RequestNotRead, ValueError, KeyError, TypeError):
            return None  # not a model call, e.g. LiteLLM's model map download
        entry = {"path": request.url.path, "requestedModel": model, "responseModel": None,
                 "status": None, "error": None, "latencyMs": None, "usage": None}
        requests.append(entry)
        return entry

    def finish(entry, t0, response=None, error=None):
        if entry is None:
            return
        entry["latencyMs"] = round((time.perf_counter() - t0) * 1000)
        if error is not None:
            entry["error"] = type(error).__name__
            return
        entry["status"] = response.status_code
        try:
            body = response.json()
        except (httpx.ResponseNotRead, ValueError):
            return  # no usage recorded: reported below, not guessed
        entry["responseModel"] = body.get("model")
        if body.get("usage"):
            entry["usage"] = read_usage(body["usage"])

    sync_send, async_send = httpx.Client.send, httpx.AsyncClient.send

    @functools.wraps(sync_send)
    def send(self, request, **kwargs):
        entry, t0 = start(request), time.perf_counter()
        try:
            response = sync_send(self, request, **kwargs)
        except BaseException as e:
            finish(entry, t0, error=e)
            raise
        finish(entry, t0, response)
        return response

    @functools.wraps(async_send)
    async def asend(self, request, **kwargs):
        entry, t0 = start(request), time.perf_counter()
        try:
            response = await async_send(self, request, **kwargs)
        except BaseException as e:
            finish(entry, t0, error=e)
            raise
        finish(entry, t0, response)
        return response

    httpx.Client.send, httpx.AsyncClient.send = send, asend


def total(usages):
    """Field-wise sum. None when nothing, or only some responses, reported it."""
    fields = read_usage({})
    return {f: None if not usages or any(u[f] is None for u in usages) else sum(u[f] for u in usages)
            for f in fields}


def summarize(requests):
    usages = [r["usage"] for r in requests if r["usage"]]
    return {
        "requests": len(requests),
        "failedRequests": sum(r["status"] != 200 for r in requests),
        # An HTTP error carries no usage; a 200 or a dropped connection without it is a gap.
        "requestsMissingUsage": sum(not r["usage"] and r["status"] in (None, 200) for r in requests),
        **total(usages),
    }


def main():
    requests = []
    record_requests(requests)
    started = datetime.now(timezone.utc)

    import litellm  # noqa: F401  (a multi-second import, kept out of the latency)

    with tempfile.TemporaryDirectory(prefix="pageindex-measure-") as storage:
        client = create_client(Path(storage))
        t0 = time.perf_counter()
        result = client.submit_document(str(PDF))
        latency_ms = round((time.perf_counter() - t0) * 1000)
        document = client.get_document(result["doc_id"])

    usage = summarize(requests)
    sdk_usage = read_usage(result["usage"])
    # Independent check: PageIndex sums the same responses after LiteLLM parses them.
    matches = all(usage[f] == sdk_usage[f] for f in sdk_usage)
    models = sorted({r["responseModel"] or r["requestedModel"] for r in requests})

    run_id = started.isoformat(timespec="milliseconds").replace("+00:00", "Z")
    run_id = run_id.replace(":", "-").replace(".", "-")
    record = {
        "runId": run_id,
        "document": {"file": PDF.relative_to(ROOT).as_posix(), "pages": document["pageNum"]},
        "config": {"indexModel": INDEX_MODEL, "summaryModel": client.summary_model},
        "versions": {"python": platform.python_version(),
                     **{p: version(p) for p in ("pageindex", "litellm", "openai")}},
        "latencyMs": latency_ms,  # wall clock of submit_document(); calls overlap
        "usage": usage,
        "usageByModel": {m: summarize([r for r in requests
                                       if (r["responseModel"] or r["requestedModel"]) == m])
                         for m in models},
        "sdkUsage": sdk_usage,
        "matchesSdkUsage": matches,
        "requests": requests,
    }
    out = ROOT / "eval" / "results" / f"pageindex-indexing-{run_id}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({k: record[k] for k in ("latencyMs", "usage", "usageByModel")}, indent=2))
    print(f"-> {out}")
    if not matches or usage["requestsMissingUsage"]:
        print("warning: incomplete measurement: usage is missing from some requests "
              "or differs from PageIndex's own total; see the saved file", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

"""One way to call a model with a JSON schema: Claude through `claude -p`, Gemini through `agy -p`.
Claude calls read the 5-hour session usage that the CLI reports (rate_limit_event) into data/claude_usage.json,
and refuse to start while it is at or above CLAUDE_LIMIT, until the window resets."""
import json, re, subprocess, tempfile, time
from pathlib import Path

ROOT = Path(__file__).parent.parent
USAGE = ROOT / "data" / "claude_usage.json"
CLAUDE_LIMIT = 0.90

GEMINI_QUOTA = ROOT / "data" / "gemini_quota.json"

def gemini_ok():
    try:
        return json.loads(GEMINI_QUOTA.read_text())["resets_at"] < time.time()
    except (OSError, ValueError, KeyError):
        return True

class Paused(Exception):
    """Claude session usage is at the limit."""

def claude_usage():
    try:
        return json.loads(USAGE.read_text())
    except (OSError, ValueError):
        return {}

def claude_ok():
    u = claude_usage()
    return not (u.get("five_hour", 0) >= CLAUDE_LIMIT and u.get("resets_at", 0) > time.time())

def claude(prompt, schema, model, thinking=True, timeout=600):
    if not claude_ok():
        raise Paused(f"Claude 5-hour usage {claude_usage().get('five_hour')}")
    extra = [] if thinking else ["--settings", json.dumps({"alwaysThinkingEnabled": False})]
    t0 = time.time()
    r = subprocess.run(["nice", "-n", "10", "claude", "-p", "--model", model, "--tools", "", "--no-session-persistence",
                        "--setting-sources", "", *extra, "--output-format", "stream-json", "--verbose",
                        "--json-schema", json.dumps(schema)],
                       input=prompt, capture_output=True, text=True, timeout=timeout)
    result = None
    for line in r.stdout.splitlines():
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if ev.get("type") == "rate_limit_event":
            w = ev["rate_limit_info"].get("unifiedWindows", {})
            USAGE.write_text(json.dumps(dict(t=time.time(), five_hour=w.get("five_hour", {}).get("utilization", 0),
                                             resets_at=w.get("five_hour", {}).get("resetsAt", 0),
                                             seven_day=w.get("seven_day", {}).get("utilization", 0))))
        elif ev.get("type") == "result":
            result = ev
    if not result or result.get("is_error") or "structured_output" not in result:
        raise RuntimeError(str((result or {}).get("result") or r.stderr or r.stdout[-300:])[:300])
    u = result["usage"]
    return result["structured_output"], dict(
        model=model, seconds=round(time.time() - t0, 1), cost_usd=result.get("total_cost_usd"),
        in_tokens=u["input_tokens"] + u["cache_creation_input_tokens"] + u["cache_read_input_tokens"],
        out_tokens=u["output_tokens"])

def gemini(prompt, schema, model, timeout=600):
    t0 = time.time()
    with tempfile.TemporaryDirectory() as d:  # empty workspace: nothing for the agent to read
        r = subprocess.run(["nice", "-n", "10", "agy", "-p", prompt, "--model", model, "--output-format", "json",
                            "--json-schema", json.dumps(schema), "--disable-slash-commands"],
                           cwd=d, capture_output=True, text=True, timeout=timeout)
    m = re.search(r"quota reached.*?Resets in (?:(\d+)h)?(?:(\d+)m)?", r.stdout + r.stderr)
    if m:  # out of Gemini quota: remember until when, so callers go straight to Claude
        wait = int(m.group(1) or 0) * 3600 + int(m.group(2) or 0) * 60
        GEMINI_QUOTA.write_text(json.dumps(dict(resets_at=time.time() + wait)))
        raise Paused(f"Gemini quota, resets in {wait // 3600} h")
    try:
        res = json.loads(r.stdout)
    except ValueError:
        raise RuntimeError((r.stderr or r.stdout)[-300:])
    if res.get("status") != "SUCCESS" or "structured_output" not in res:
        raise RuntimeError(str(res.get("response") or res)[:300])
    u = res.get("usage", {})
    return res["structured_output"], dict(model=model, seconds=round(time.time() - t0, 1), cost_usd=0,
                                          in_tokens=u.get("input_tokens"), out_tokens=u.get("output_tokens"))

def ask(prompt, schema, model, thinking=True, timeout=600):
    if model.startswith("gemini"):
        return gemini(prompt, schema, model, timeout)
    return claude(prompt, schema, model, thinking, timeout)

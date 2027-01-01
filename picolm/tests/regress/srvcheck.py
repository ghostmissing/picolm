#!/usr/bin/env python3
"""srvcheck.py -- HTTP checks against a running `picolm --server` (run.sh server).

    srvcheck.py --url http://127.0.0.1:PORT --prompt-file P --cli-out OUT \
                --n N [--json report.json]

Checks, all greedy (temperature 0, repeat_penalty 1, seed 42):
  completion-cli   /completion on the raw prompt gives the same text as the CLI
                   run whose stdout is --cli-out (skipped without --cli-out);
                   the CLI prints one token more than -n, which is allowed
  completion-kv    a second /completion that extends the first prompt with its
                   answer reuses the cached prefix (timings.cache_n > 0 and only
                   the new tail is evaluated)
  completion-same  the first prompt again after an unrelated request (full
                   re-prefill) gives the same text; twice more (fully cached)
                   gives the same text both times, and a split from the
                   prefilled text is a WARN (last prompt token re-evaluated
                   by the single-token path, near-tie rounding)
  chat-kv          /v1/chat/completions, two turns that both return text
                   (turn 2's reuse of turn 1 is reported); repeating turn 2
                   is served from the cache (at most 1 token evaluated); a
                   different text there is a WARN, as in completion-same
  chat-stream      the turn-2 request again with "stream": true: the SSE deltas
                   join to the fully cached non-streamed text and the stream
                   ends with [DONE]
  dry              /completion with dry_multiplier > 0 returns text
  xtc              /completion with xtc_probability > 0 is accepted and returns
                   text (smoke test of request parsing only)
  slot-file        (with --slots) the KV cache saved to a slot file and
                   restored after an unrelated request, once through
                   /slots?action=save|restore and once through a completion's
                   "kv_cache_file", continues exactly as the live cache did;
                   a missing kv_cache_file prefills fresh and is created; a
                   kv_cache_file with a path is refused with HTTP 400

Prints one line per check (PASS, WARN or FAIL); exit 0 if none failed, else 1.
Standard library only.
"""
import argparse
import json
import sys
import urllib.error
import urllib.request

TIMEOUT = 600


def post(url, body, stream=False):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        raw = r.read().decode("utf-8", "replace")
        if stream:
            return r.status, raw
        return r.status, json.loads(raw)


def sse_join(raw):
    """Join the delta contents of an OpenAI-style SSE stream; return (text, done)."""
    text, done = [], False
    for line in raw.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            done = True
            continue
        try:
            obj = json.loads(data)
        except ValueError:
            continue
        for ch in obj.get("choices") or []:
            c = (ch.get("delta") or {}).get("content")
            if c:
                text.append(c)
    return "".join(text), done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--prompt-file", required=True)
    ap.add_argument("--cli-out", default="")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--json", default="")
    ap.add_argument("--slots", action="store_true",
                    help="the server runs with --slot-save-path: add the slot-file check")
    a = ap.parse_args()

    with open(a.prompt_file, encoding="utf-8") as f:
        prompt = f.read()
    greedy = {"temperature": 0, "repeat_penalty": 1, "seed": 42, "n_predict": a.n}
    results = []

    def check(name, ok, detail, warn=False):
        results.append({"check": name, "pass": bool(ok), "warn": bool(ok and warn), "detail": detail})
        print("  %-15s %s  %s" % (name, ("WARN" if warn else "PASS") if ok else "FAIL", detail), flush=True)

    def split_at(x, y):
        n = 0
        while n < min(len(x), len(y)) and x[n] == y[n]:
            n += 1
        return n

    def guarded(name, fn):
        try:
            fn()
        except (urllib.error.URLError, OSError, ValueError, KeyError, TypeError) as e:
            check(name, False, "request failed: %s" % e)

    comp = a.url + "/completion"
    chat = a.url + "/v1/chat/completions"
    state = {}

    def t_cli():
        _, r = post(comp, dict(greedy, prompt=prompt, cache_prompt=True))
        state["c1"] = r
        text = r.get("content", "")
        if not a.cli_out:
            check("completion-cli", bool(text), "skipped CLI parity (no --cli-out); %d chars" % len(text))
            return
        with open(a.cli_out, encoding="utf-8", errors="replace") as f:
            cli = f.read()
        # The CLI may echo the prompt and add a trailing newline: compare the
        # generated part only.
        if cli.startswith(prompt):
            cli = cli[len(prompt):]
        cli = cli.rstrip("\n")
        srv = text.rstrip("\n")
        same = cli == srv
        note = "identical"
        # The CLI prints one token more than -n asks for; the server stops at
        # n_predict. Accept a CLI text that is the server text plus one token.
        if not same and srv and cli.startswith(srv):
            _, tk = post(a.url + "/tokenize", {"content": cli[len(srv):], "add_special": False})
            extra = len(tk.get("tokens") or [])
            if extra == 1:
                same, note = True, "identical up to the CLI's one extra token %r" % cli[len(srv):]
        if not same:
            note = "DIFFER: server %r / CLI %r" % (srv[-80:], cli[-80:])
        check("completion-cli", same and text != "",
              "server %d chars, CLI %d chars, %s" % (len(srv), len(cli), note))

    def t_kv():
        c1 = state.get("c1")
        if not c1:
            check("completion-kv", False, "no first completion")
            return
        p2 = prompt + c1.get("content", "") + "\n\n"
        _, r = post(comp, dict(greedy, prompt=p2, cache_prompt=True))
        t = r.get("timings") or {}
        cn, pn = int(t.get("cache_n", -1)), int(t.get("prompt_n", -1))
        t1 = c1.get("timings") or {}
        first_total = int(t1.get("cache_n", 0)) + int(t1.get("prompt_n", 0))
        ok = cn > 0 and 0 <= pn < cn and cn >= first_total // 2 and r.get("content", "") != ""
        check("completion-kv", ok, "turn 1 evaluated %d; turn 2 cache_n %d, prompt_n %d" % (first_total, cn, pn))

    def t_same():
        c1 = state.get("c1")
        if not c1:
            check("completion-same", False, "no first completion")
            return
        post(comp, dict(greedy, prompt="Unrelated: the quick brown fox", n_predict=4, cache_prompt=True))
        _, r = post(comp, dict(greedy, prompt=prompt, cache_prompt=True))
        _, r2 = post(comp, dict(greedy, prompt=prompt, cache_prompt=True))
        _, r3 = post(comp, dict(greedy, prompt=prompt, cache_prompt=True))
        cold, again = c1.get("content", ""), r.get("content", "")
        cached, cached2 = r2.get("content", ""), r3.get("content", "")
        t2 = r2.get("timings") or {}
        cn = int(t2.get("cache_n", 0))
        # cold vs re-prefilled and cached vs cached run the same code path and
        # must match exactly. A fully cached prompt re-evaluates its last token
        # through the single-token path, so its text may leave the prefilled
        # one at a near-tie (batched-vs-decode rounding): WARN, not FAIL.
        strict = cold == again and cached == cached2 and cn > 0 and cold != ""
        warn = strict and cached != cold
        detail = "cold = re-prefilled: %s; fully cached (cache_n %d) twice: %s; cold vs fully cached: %s" % (
            "yes" if cold == again else "NO", cn, "same" if cached == cached2 else "DIFFER",
            "identical" if cached == cold else "split at char %d of %d" % (split_at(cold, cached), len(cold)))
        check("completion-same", strict, detail, warn)

    def t_chat():
        msgs = [{"role": "system", "content": "You are a concise assistant."},
                {"role": "user", "content": "Name three primary colors."}]
        body = dict(greedy, max_tokens=a.n, messages=msgs)
        body.pop("n_predict")
        _, r1 = post(chat, body)
        a1 = r1["choices"][0]["message"]["content"]
        msgs2 = msgs + [{"role": "assistant", "content": a1},
                        {"role": "user", "content": "Now name one secondary color."}]
        body2 = dict(body, messages=msgs2)
        _, r2 = post(chat, body2)
        a2 = r2["choices"][0]["message"]["content"]
        t = r2.get("timings") or {}
        cn, pn = int(t.get("cache_n", -1)), int(t.get("prompt_n", -1))
        # Turn 2 reuses the turn-1 prefix up to where the template renders the
        # history differently (and, on recurrent models, only back to the
        # nearest state checkpoint), so its cache_n is reported, not asserted.
        # The same turn-2 request again must be served from the cache.
        _, r3 = post(chat, body2)
        a3 = r3["choices"][0]["message"]["content"]
        t3 = r3.get("timings") or {}
        cn3, pn3 = int(t3.get("cache_n", -1)), int(t3.get("prompt_n", -1))
        total = cn + pn
        state["chat2"] = (body2, a3)  # the streamed repeat is fully cached too
        ok = bool(a1) and bool(a2) and bool(a3) and total > 0 and cn3 >= total - 1 and pn3 <= 1
        check("chat-kv", ok,
              "turn 1 %d chars; turn 2 %d chars, cache_n %d prompt_n %d; turn 2 repeated: cache_n %d prompt_n %d, text %s" %
              (len(a1), len(a2), cn, pn, cn3, pn3, "identical" if a3 == a2 else
               "split at char %d (fully cached prompt, near-tie)" % split_at(a2, a3)), a3 != a2)

    def t_stream():
        if "chat2" not in state:
            check("chat-stream", False, "no chat turn 2")
            return
        body2, a2 = state["chat2"]
        _, raw = post(chat, dict(body2, stream=True), stream=True)
        text, done = sse_join(raw)
        same = text == a2
        check("chat-stream", same and done,
              "%d chars, %s, [DONE] %s" % (len(text), "identical to non-streamed" if same else
                                           "DIFFER: %r / %r" % (text[:60], a2[:60]), "yes" if done else "missing"))

    def t_dry():
        body = dict(greedy, prompt=prompt, temperature=0.8, top_k=40, n_predict=a.n,
                    dry_multiplier=0.8, dry_base=1.75, dry_allowed_length=2, dry_penalty_last_n=-1)
        st, r = post(comp, body)
        text = r.get("content", "")
        check("dry", st == 200 and text != "", "HTTP %d, %d chars" % (st, len(text)))

    def t_xtc():
        body = dict(greedy, prompt=prompt, temperature=0.8, n_predict=a.n,
                    xtc_probability=0.5, xtc_threshold=0.1)
        st, r = post(comp, body)
        text = r.get("content", "")
        check("xtc", st == 200 and text != "", "HTTP %d, %d chars" % (st, len(text)))

    def t_slot():
        # Continuation parity: the live cache at prompt + answer, the same
        # state restored by /slots and the same state restored by a
        # completion's kv_cache_file must all continue with the same text,
        # each after an unrelated request has replaced the cache.
        # The restored reuse must equal the live one (an SSM hybrid reuses
        # only up to its nearest state checkpoint, live or restored).
        slots = a.url + "/slots"
        unrelated = dict(greedy, prompt="Unrelated: a list of seven fruits", n_predict=8, cache_prompt=True)
        _, r0 = post(comp, dict(greedy, prompt=prompt, cache_prompt=True))
        p2 = prompt + r0.get("content", "")
        _, sv = post(slots + "?action=save", {"filename": "srvcheck-a.bin"})
        n_saved = int(sv.get("n_saved", 0))
        _, live = post(comp, dict(greedy, prompt=p2, cache_prompt=True))
        post(comp, unrelated)
        _, rs = post(slots + "?action=restore", {"filename": "srvcheck-a.bin"})
        n_restored = int(rs.get("n_restored", 0))
        _, via_slots = post(comp, dict(greedy, prompt=p2, cache_prompt=True))
        post(comp, unrelated)
        _, via_file = post(comp, dict(greedy, prompt=p2, cache_prompt=True, kv_cache_file="srvcheck-a.bin"))
        t_live, t_slots, t_file = (x.get("content", "") for x in (live, via_slots, via_file))
        cn = lambda r: int((r.get("timings") or {}).get("cache_n", -1))
        # A kv_cache_file that does not exist yet: fresh prefill, then saved.
        post(comp, unrelated)
        _, fresh = post(comp, dict(greedy, prompt=p2, cache_prompt=True, kv_cache_file="srvcheck-b.bin"))
        post(comp, unrelated)
        _, rb = post(slots + "?action=restore", {"filename": "srvcheck-b.bin"})
        created = int(rb.get("n_restored", 0)) > 0
        try:
            st, _ = post(comp, dict(greedy, prompt="x", n_predict=1, kv_cache_file="../srvcheck-c.bin"))
        except urllib.error.HTTPError as e:
            st = e.code
        ok = (t_live != "" and t_slots == t_live and t_file == t_live and n_saved > 0 and
              n_restored == n_saved and cn(live) > 0 and cn(via_slots) == cn(live) and cn(via_file) == cn(live) and
              fresh.get("content", "") != "" and created and st == 400)
        check("slot-file", ok,
              "saved %d, restored %d; live cache_n %d; /slots restore: cache_n %d, text %s; "
              "kv_cache_file restore: cache_n %d, text %s; missing file: cache_n %d, created %s; path name: HTTP %d" %
              (n_saved, n_restored, cn(live), cn(via_slots),
               "identical" if t_slots == t_live else "split at char %d" % split_at(t_live, t_slots),
               cn(via_file), "identical" if t_file == t_live else "split at char %d" % split_at(t_live, t_file),
               cn(fresh), "yes" if created else "NO", st))

    tests = [("completion-cli", t_cli), ("completion-kv", t_kv), ("completion-same", t_same),
             ("chat-kv", t_chat), ("chat-stream", t_stream), ("dry", t_dry), ("xtc", t_xtc)]
    if a.slots:
        tests.append(("slot-file", t_slot))
    for name, fn in tests:
        guarded(name, fn)

    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=1)
    return 0 if results and all(r["pass"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())

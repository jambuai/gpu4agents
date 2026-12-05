#!/usr/bin/env python3
"""jambuGPU - painel local para escolher um modelo (dataset diario do
darkgpt.org cruzado com o `gpu inspect-model` do proprio gpu4agents),
provisionar a GPU certa pra ele, e abrir o Claude Code pronto pra uso.
Roda dentro do chroot Kali do aparelho; nada sai do device exceto a
chamada ao provedor de GPU e a sincronizacao do dataset.
"""
import json
import os
import re
import subprocess
import threading
import time
import urllib.request
import urllib.error
from pathlib import Path

import yaml
from flask import Flask, jsonify, request, Response, send_from_directory

ENGAGEMENT_DIR = "/root/engagements/redmi-lab"
APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
LOG_DIR = Path(ENGAGEMENT_DIR) / ".jambugpu"
LOG_DIR.mkdir(parents=True, exist_ok=True)
SETUP_LOG = LOG_DIR / "setup.log"
LEADERBOARD_CACHE = LOG_DIR / "leaderboard.json"
LEADERBOARD_URL = "https://darkgpt.org/data/daily-leaderboard.json"
LEADERBOARD_MAX_AGE_S = 20 * 3600  # resync roughly once a day

GPU_BIN = "/root/.local/bin/gpu"
GPU_YAML = Path(ENGAGEMENT_DIR) / "gpu.yaml"
TTYD_PORT = 7681
TMUX_SESSION = "jambugpu-claude"
PORT = 8787

ENV = dict(os.environ)
ENV["HOME"] = "/root"
ENV["PATH"] = "/root/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
# SHELL vaza do Android (/system/bin/sh, que nao existe no chroot) porque
# server.py e lancado a partir do service.d do Magisk sem isso ser limpo -
# faz qualquer coisa que use $SHELL pra abrir um pty (tmux new-session,
# script, etc.) falhar silenciosamente: o processo forka, tenta exec
# '/system/bin/sh', nao acha, e morre na hora (sessao tmux fecha sozinha
# sem erro visivel). Forcar um shell real do chroot resolve.
ENV["SHELL"] = "/bin/bash"

app = Flask(__name__, static_folder=None)

_cache = {}
_cache_lock = threading.Lock()
_setup_thread = None
_setup_lock = threading.Lock()

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")
READY_STATES = {"ready", "busy", "idle"}
INFLIGHT_STATES = {"provisioning", "starting"}


def strip_ansi(s):
    return ANSI_RE.sub("", s or "")


def run(cmd, timeout=30, input_text=None):
    try:
        p = subprocess.run(
            cmd, cwd=ENGAGEMENT_DIR, env=ENV, capture_output=True,
            text=True, timeout=timeout, input=input_text,
        )
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        return -1, "", "timeout"
    except FileNotFoundError as e:
        return -1, "", str(e)


def run_json(cmd, timeout=30, input_text=None):
    """Run a `gpu --json ...` command; fall back to raw text on failure
    (the CLI only emits JSON on its success path for some subcommands)."""
    rc, out, err = run(cmd, timeout=timeout, input_text=input_text)
    text = strip_ansi(out or err)
    try:
        return rc, json.loads(out), text
    except (json.JSONDecodeError, ValueError):
        return rc, None, text


def cached(key, ttl, fn):
    now = time.time()
    with _cache_lock:
        hit = _cache.get(key)
        if hit and now - hit[0] < ttl:
            return hit[1]
    val = fn()
    with _cache_lock:
        _cache[key] = (now, val)
    return val


def tmux_has_session(name):
    rc, _, _ = run(["tmux", "has-session", "-t", name], timeout=5)
    return rc == 0


def proc_running(pattern):
    rc, _, _ = run(["pgrep", "-f", pattern], timeout=5)
    return rc == 0


# ------------------------------------------------------------- leaderboard --

def _fetch_leaderboard():
    req = urllib.request.Request(LEADERBOARD_URL, headers={"User-Agent": "jambuGPU/1.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        data = json.loads(r.read().decode("utf-8"))
    data["_fetchedAt"] = int(time.time())
    LEADERBOARD_CACHE.write_text(json.dumps(data))
    return data


def _load_leaderboard(force=False):
    if not force and LEADERBOARD_CACHE.exists():
        age = time.time() - LEADERBOARD_CACHE.stat().st_mtime
        if age < LEADERBOARD_MAX_AGE_S:
            return json.loads(LEADERBOARD_CACHE.read_text())
    try:
        return _fetch_leaderboard()
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        if LEADERBOARD_CACHE.exists():
            d = json.loads(LEADERBOARD_CACHE.read_text())
            d["_staleError"] = str(e)
            return d
        return {"models": [], "_error": str(e)}


def _leaderboard_daemon():
    while True:
        try:
            _load_leaderboard()
        except Exception:
            pass
        time.sleep(3600)


@app.get("/api/leaderboard")
def api_leaderboard():
    return jsonify(_load_leaderboard())


@app.post("/api/leaderboard/sync")
def api_leaderboard_sync():
    try:
        return jsonify({"ok": True, "data": _fetch_leaderboard()})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 502


# --------------------------------------------------------------- model mgmt -

def _slug(repo_id):
    return re.sub(r"[^a-z0-9]+", "-", repo_id.lower()).strip("-")


def _read_gpu_yaml():
    if not GPU_YAML.exists():
        return {}
    return yaml.safe_load(GPU_YAML.read_text()) or {}


def _write_gpu_yaml(doc):
    GPU_YAML.write_text(yaml.safe_dump(doc, sort_keys=False))


def _runtime_body(doc):
    """gpu.yaml may or may not use the gpu_runtime: wrapper; return the
    live body dict and the key path to write back through."""
    if "gpu_runtime" in doc:
        return doc["gpu_runtime"], ("gpu_runtime",)
    return doc, ()


@app.get("/api/models/current")
def api_models_current():
    doc = _read_gpu_yaml()
    body, _ = _runtime_body(doc)
    profile = body.get("model_profile")
    model_id = (body.get("model") or {}).get("id")
    rc, parsed, text = run_json([GPU_BIN, "--json", "profiles"], timeout=15)
    profiles = (parsed or {}).get("profiles", {})
    active_fragment = profiles.get(profile) if profile else None
    return jsonify({
        "profile": profile,
        "model_id_direct": model_id,
        "resolved_model_id": (active_fragment or {}).get("model", {}).get("id") or model_id,
        "fragment": active_fragment,
        "profiles": profiles,
    })


@app.post("/api/models/inspect")
def api_models_inspect():
    """Read-only preview: ask gpu4agents' own inspector what it would
    suggest for this repo, without committing anything."""
    data = request.get_json(force=True) or {}
    repo = data.get("repo", "").strip()
    if not repo:
        return jsonify({"ok": False, "error": "repo vazio"}), 400
    rc, parsed, text = run_json([GPU_BIN, "--json", "inspect-model", repo], timeout=60)
    if parsed is None:
        return jsonify({"ok": False, "error": text}), 502
    return jsonify({"ok": True, "data": parsed})


@app.post("/api/models/select")
def api_models_select():
    """Commit: write (or refresh) a model_profile in gpu.models.yaml via
    gpu4agents' own inspect-model, then point gpu.yaml at it. Removes any
    model:/compute:/runtime: gpu.yaml already carries at top level, since
    gpu4agents lets the project's own fields win over the profile - leaving
    them in place would silently keep the OLD model active."""
    data = request.get_json(force=True) or {}
    repo = data.get("repo", "").strip()
    if not repo:
        return jsonify({"ok": False, "error": "repo vazio"}), 400
    slug = _slug(repo)
    rc, out, err = run(
        [GPU_BIN, "inspect-model", repo, "--add-profile", slug, "--force"], timeout=60
    )
    if rc != 0:
        return jsonify({"ok": False, "error": strip_ansi(out or err)}), 502

    doc = _read_gpu_yaml()
    body, path = _runtime_body(doc)
    for key in ("model", "compute", "runtime"):
        body.pop(key, None)
    body["model_profile"] = slug
    _write_gpu_yaml(doc)

    with _cache_lock:
        _cache.pop("status", None)
    return jsonify({"ok": True, "profile": slug})


# --------------------------------------------------------------- lifecycle --

IDLE_TIMEOUT_PRESETS = ["5m", "15m", "30m", "1h", "2h", "4h"]


@app.get("/api/lifecycle")
def api_lifecycle_get():
    doc = _read_gpu_yaml()
    body, _ = _runtime_body(doc)
    lifecycle = body.get("lifecycle") or {}
    return jsonify({
        "ok": True,
        "idle_timeout": lifecycle.get("idle_timeout", "15m"),
        "auto_stop": lifecycle.get("auto_stop", True),
        "presets": IDLE_TIMEOUT_PRESETS,
    })


@app.post("/api/lifecycle")
def api_lifecycle_set():
    data = request.get_json(force=True) or {}
    idle_timeout = (data.get("idle_timeout") or "").strip()
    if not re.fullmatch(r"\d+[smh]", idle_timeout):
        return jsonify({"ok": False, "error": "formato invalido (ex: 15m, 2h)"}), 400

    doc = _read_gpu_yaml()
    body, _ = _runtime_body(doc)
    body.setdefault("lifecycle", {})["idle_timeout"] = idle_timeout
    _write_gpu_yaml(doc)

    rc, out, err = run([GPU_BIN, "validate", "--offline"], timeout=30)
    if rc != 0:
        return jsonify({"ok": False, "error": "gpu.yaml invalido depois da troca: " + strip_ansi(out or err)}), 502

    # Best-effort: a GPU ja rodando tem um watchdog remoto que avalia esta
    # regra sozinho; "gpu guard" e o mesmo caminho de reconciliacao exposto
    # pra forcar uma leitura imediata, mas sem instancia viva isso so confirma
    # a config - nao ha nada ainda pra aplicar de verdade.
    run([GPU_BIN, "guard"], timeout=30)

    with _cache_lock:
        _cache.pop("status", None)
    return jsonify({"ok": True, "idle_timeout": idle_timeout})


# ---------------------------------------------------------------- terminal --
# Claude Code's TUI runs on the alt screen with no scrollback of its own, and
# its raw-key handling swallows arrow keys/prefix bytes sent through the pty
# (confirmed: injecting them never armed tmux's own prefix detection on this
# client). tmux itself always keeps real scrollback for the pane though, and
# `tmux copy-mode` / `send-keys -X` drive it as direct commands - bypassing
# prefix-key simulation entirely - so the touch handler calls this endpoint
# instead of sending bytes down the terminal websocket.

@app.post("/api/terminal/scroll")
def api_terminal_scroll():
    data = request.get_json(force=True) or {}
    direction = data.get("dir")
    steps = int(data.get("steps") or 0)
    if direction not in ("up", "down") or steps <= 0 or steps > 200:
        return jsonify({"ok": False, "error": "parametros invalidos"}), 400

    run(["tmux", "copy-mode", "-t", TMUX_SESSION], timeout=5)
    # cursor-up/cursor-down so movem o cursor dentro da area ja visivel do
    # pane - testado direto no tmux: 20x cursor-up deixou scroll_position em
    # 0, a tela nunca rolava de verdade. scroll-up/scroll-down rolam a
    # viewport em si (confirmado: scroll_position avanca 1 por chamada).
    cmd = "scroll-up" if direction == "up" else "scroll-down"
    for _ in range(steps):
        run(["tmux", "send-keys", "-X", "-t", TMUX_SESSION, cmd], timeout=5)
    return jsonify({"ok": True})


@app.post("/api/terminal/scroll-exit")
def api_terminal_scroll_exit():
    run(["tmux", "send-keys", "-X", "-t", TMUX_SESSION, "cancel"], timeout=5)
    return jsonify({"ok": True})


# ------------------------------------------------------------------ status --

def _check_login():
    """gpu login --check calls the provider's live API (that's where the
    credit balance comes from) - cache it well past the status poll
    interval so a single network hiccup doesn't make the UI "forget" a
    saved key and pop the input field back open."""
    def do():
        rc_login, out_login, err_login = run([GPU_BIN, "login", "--check"], timeout=15)
        login_text = strip_ansi(out_login or err_login)
        vast_ok = rc_login == 0 and "is connected" in login_text
        hf_ok = "Hugging Face: no token" not in login_text and "Hugging Face" in login_text
        credit_m = re.search(r"Credit:\s*(\$[\d.,]+)", login_text)
        return {
            "login_ok": rc_login == 0,
            "vast_ok": vast_ok,
            "hf_ok": hf_ok,
            "vast_credit": credit_m.group(1) if credit_m else None,
            "login_text": login_text,
        }
    return cached("login_check", 60, do)


@app.get("/api/status")
def api_status():
    def do():
        login = _check_login()
        rc_st, status, status_text = run_json([GPU_BIN, "--json", "status"], timeout=25)
        state = (status or {}).get("state", "none")
        return {
            **login,
            "status": status,
            "status_text": status_text,
            "state": state,
            "state_bucket": (
                "ready" if state in READY_STATES else
                "inflight" if state in INFLIGHT_STATES else
                "error" if state in ("failed",) else
                "off"
            ),
            "setup_running": _setup_thread is not None and _setup_thread.is_alive(),
            "claude_running": tmux_has_session(TMUX_SESSION),
            "ttyd_running": proc_running(f"ttyd -p {TTYD_PORT}"),
            "ttyd_url": f"http://127.0.0.1:{TTYD_PORT}/",
        }
    return jsonify(cached("status", 4, do))


# ------------------------------------------------------------------ login ---

@app.post("/api/login")
def api_login():
    data = request.get_json(force=True) or {}
    provider = data.get("provider", "vast")
    key = data.get("key", "")
    if not key:
        return jsonify({"ok": False, "error": "chave vazia"}), 400
    rc, out, err = run([GPU_BIN, "login", "--provider", provider, "--stdin"],
                        timeout=30, input_text=key + "\n")
    with _cache_lock:
        _cache.pop("status", None)
        _cache.pop("login_check", None)
    return jsonify({"ok": rc == 0, "text": strip_ansi(out or err)})


@app.post("/api/login/hf")
def api_login_hf():
    data = request.get_json(force=True) or {}
    token = data.get("token", "")
    if not token:
        return jsonify({"ok": False, "error": "token vazio"}), 400
    rc, out, err = run([GPU_BIN, "login", "--hf", "--stdin"],
                        timeout=30, input_text=token + "\n")
    with _cache_lock:
        _cache.pop("status", None)
        _cache.pop("login_check", None)
    return jsonify({"ok": rc == 0, "text": strip_ansi(out or err)})


# ------------------------------------------------------------------ offers --

@app.get("/api/offers")
def api_offers():
    limit = request.args.get("limit", "8")
    rc, parsed, text = run_json([GPU_BIN, "--json", "offers", "-n", limit], timeout=45)
    if parsed is None:
        return jsonify({"ok": False, "error": text}), 502
    return jsonify({"ok": True, "offers": parsed.get("offers", [])})


# ------------------------------------------------------------------- setup --

_setup_proc = None

def _do_setup(offer_id):
    global _setup_proc
    with open(SETUP_LOG, "w") as f:
        f.write(f"=== gpu setup --offer {offer_id} ===\n")
        f.flush()
        p = subprocess.Popen(
            [GPU_BIN, "setup", "--offer", offer_id],
            cwd=ENGAGEMENT_DIR, env=ENV, stdout=f, stderr=subprocess.STDOUT, text=True,
        )
        _setup_proc = p
        p.wait()
        _setup_proc = None
        f.write(f"\n=== exit {p.returncode} ===\n")
    # Uma GPU pronta sem uma sessao do Claude pronta pra usar nao serve pra
    # nada - garante aqui, nao so quando alguem clica "Abrir Claude". Se uma
    # sessao ja existir (reaproveitada de antes), _ensure_claude_session nao
    # toca nela.
    if p.returncode == 0:
        _ensure_claude_session()


@app.post("/api/setup")
def api_setup():
    global _setup_thread
    data = request.get_json(force=True) or {}
    offer_id = data.get("offer_id")
    if not offer_id:
        return jsonify({"ok": False, "error": "offer_id obrigatorio"}), 400
    with _setup_lock:
        if _setup_thread and _setup_thread.is_alive():
            return jsonify({"ok": False, "error": "setup ja em andamento"}), 409
        _setup_thread = threading.Thread(target=_do_setup, args=(offer_id,), daemon=True)
        _setup_thread.start()
    return jsonify({"ok": True})


@app.post("/api/setup/cancel")
def api_setup_cancel():
    # Cancelling a provision in progress means two separate things: our own
    # local "gpu setup" polling process (may not even have an instance yet),
    # and whatever got rented on the provider so far (needs a real teardown,
    # not just killing our side) - so always try both.
    with _setup_lock:
        if _setup_proc and _setup_proc.poll() is None:
            _setup_proc.terminate()
            try:
                _setup_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                _setup_proc.kill()
    rc, out, err = run([GPU_BIN, "destroy", "-y", "--reason", "jambugpu-ui-cancel"], timeout=90)
    with _cache_lock:
        _cache.pop("status", None)
    return jsonify({"ok": True, "text": strip_ansi(out or err)})


@app.get("/api/setup/log")
def api_setup_log():
    if SETUP_LOG.exists():
        return Response(strip_ansi(SETUP_LOG.read_text()), mimetype="text/plain")
    return Response("", mimetype="text/plain")


# ------------------------------------------------------------------ claude --

def _ensure_claude_session():
    """Garante que a sessao tmux do Claude Code (+ ttyd) esta de pe. Nao
    recria nem toca em nada se ja existir - so preenche a lacuna quando
    falta. Retorna (ok, erro|None)."""
    if not tmux_has_session(TMUX_SESSION):
        subprocess.Popen(
            ["tmux", "new-session", "-d", "-s", TMUX_SESSION,
             f"cd {ENGAGEMENT_DIR} && {GPU_BIN} claude"],
            cwd=ENGAGEMENT_DIR, env=ENV,
        )
        time.sleep(1.5)
        if not tmux_has_session(TMUX_SESSION):
            return False, ("tmux não conseguiu criar a sessão (comum: /dev/pts não montado no chroot - "
                            "precisa de 'mount -t devpts devpts $C/dev/pts' depois de cada boot).")
    if not proc_running(f"ttyd -p {TTYD_PORT}"):
        subprocess.Popen(
            ["ttyd", "-p", str(TTYD_PORT), "-i", "127.0.0.1", "-W",
             "tmux", "attach", "-t", TMUX_SESSION],
            cwd=ENGAGEMENT_DIR, env=ENV,
        )
        time.sleep(1)
        if not proc_running(f"ttyd -p {TTYD_PORT}"):
            return False, "ttyd não subiu."
    return True, None


@app.post("/api/claude/start")
def api_claude_start():
    ok, err = _ensure_claude_session()
    if not ok:
        return jsonify({"ok": False, "error": err}), 502
    return jsonify({"ok": True, "url": f"http://127.0.0.1:{TTYD_PORT}/"})


@app.post("/api/claude/stop")
def api_claude_stop():
    run(["tmux", "kill-session", "-t", TMUX_SESSION], timeout=10)
    run(["pkill", "-f", f"ttyd -p {TTYD_PORT}"], timeout=10)
    with _cache_lock:
        _cache.pop("status", None)
    return jsonify({"ok": True})


# ----------------------------------------------------------------- destroy -

@app.post("/api/destroy")
def api_destroy():
    rc, out, err = run([GPU_BIN, "destroy", "-y", "--reason", "jambugpu-ui"], timeout=90)
    with _cache_lock:
        _cache.pop("status", None)
    return jsonify({"ok": rc == 0, "text": strip_ansi(out or err)})


@app.post("/api/stop")
def api_stop():
    rc, out, err = run([GPU_BIN, "stop", "--reason", "jambugpu-ui"], timeout=60)
    with _cache_lock:
        _cache.pop("status", None)
    return jsonify({"ok": rc == 0, "text": strip_ansi(out or err)})


# ------------------------------------------------------------------ static -

def _no_cache(resp):
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    return resp


@app.get("/")
def index():
    return _no_cache(send_from_directory(APP_DIR, "index.html"))


@app.get("/static/<path:path>")
def static_files(path):
    return send_from_directory(STATIC_DIR, path)


@app.get("/terminal")
def terminal_page():
    # Own xterm.js client talking straight to ttyd's websocket (ws://<host>:7681/ws),
    # with an on-screen key row (arrows/esc/tab/ctrl+c) — the device has no physical
    # keyboard, so ttyd's stock page leaves any arrow-driven CLI menu unreachable.
    return _no_cache(send_from_directory(APP_DIR, "terminal.html"))


@app.get("/manifest.json")
def manifest():
    return send_from_directory(APP_DIR, "manifest.json", mimetype="application/manifest+json")


@app.get("/sw.js")
def sw():
    return _no_cache(send_from_directory(APP_DIR, "sw.js", mimetype="application/javascript"))


if __name__ == "__main__":
    threading.Thread(target=_leaderboard_daemon, daemon=True).start()
    app.run(host="127.0.0.1", port=PORT, threaded=True)

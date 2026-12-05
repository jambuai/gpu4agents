# jambuGPU PWA

A self-contained installable PWA that drives `gpu` from a phone: pick a model,
provision a GPU, pay only while it's hot, and open a real Claude Code session
against it — all from a home-screen app, no laptop required. Built to run
inside a Kali NetHunter chroot on an Android phone, talking to `gpu` over its
own local HTTP API (`server.py`), not through the CLI directly.

## What it is

A single Flask app (`server.py`) that wraps `gpu` and serves:

- `index.html` — the provisioning panel: model picker, Vast.ai/Hugging Face
  login, lifecycle (idle-timeout) control, GPU status, cost.
- `terminal.html` — a Claude Code web terminal (xterm.js over a `ttyd`
  websocket), with on-screen keys for mobile (Esc, Tab, arrows, Ctrl+C,
  Shift+Tab) and touch-drag-to-scroll translated into `tmux copy-mode`
  commands, since Claude Code's TUI runs on the terminal's alternate screen
  with no scrollback of its own.
- `manifest.json` / `sw.js` / `icon.svg` — installable PWA shell.
- `jambugpu-boot.sh` — a Magisk `service.d` boot script: binds `/dev`
  (`--make-private`, so the chroot's mount changes never propagate back to
  Android's own `/dev/binderfs` and take down system Binder IPC), `/sys`,
  `/proc`, a dedicated `devpts`, and starts `server.py` and
  `gateway-watchdog.sh` on every boot.
- `gateway-watchdog.sh` — restarts `gpu gateway` if it dies; this chroot has
  no real init system, so nothing else would notice.

## Why a GPU being "ready" always means a session is ready too

A provisioned GPU with no open Claude Code session isn't useful. `server.py`
guarantees the two travel together: whenever `gpu setup` exits 0, it starts
the `tmux` + `ttyd` session itself if one isn't already running
(`_ensure_claude_session`) — no button to click, and it never recreates or
touches a session that already exists.

## Running it

This isn't `pip install`-able as a package; it's a deployable app. On the
phone's chroot:

```bash
cd examples/jambugpu-pwa
python3 server.py            # serves the panel on :8787
```

Install `jambugpu-boot.sh` as a Magisk `service.d` script so it survives a
reboot. The app talks to `gpu` exactly the way any other caller would —
`gpu setup`, `gpu status`, `gpu validate`, `gpu guard` — so anything this
panel can do, the CLI can do too.

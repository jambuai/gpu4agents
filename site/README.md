# GPU for Agents: site and VSL

- `web/`: the static site (Cloudflare Pages project `gpu4agents`, served at gpu4agents.jambu.ai). No build step.
  `web/index.html` is the product overview: two operating modes, a twelve-category workload map, six industry/use-case entry points, an example media pipeline, the feature matrix, agent/CLI installation and supported providers. Keep implementation details in `/docs/` and link from the feature matrix. `web/docs/index.html` is the documentation at `/docs/`: workflow entry points, architecture, process and data flow, the watchdog and the contracts. The original engineering diagrams and event-log charts are retained.
  `web/media/flow-agent-tool.svg` and `web/media/flow-claude-standalone.svg` introduce the two operating modes. `web/media/flow-coding-agents.svg` presents example GPU workload families, `web/media/flow-applications.svg` presents an audiovisual workflow, and `web/media/flow-security-research.svg` presents the authorized security research use case. `web/media/platform.svg` is the expandable platform architecture in both the site and repository README. `web/media/sizing.svg` gives the optional sizing detail on the site and docs. Keep their descriptions and claims aligned with the current source and release history.
- `video/`: the 116-second VSL as a HyperFrames composition (`video/index.html`).
- `DESIGN.md`: palette, typography and product identity. The shared icon, editable banner layouts, animal illustration and social card live in `web/media/brand/`.

## Video

```bash
cd video
npm run check                                   # lint, layout, contrast
npx hyperframes render --quality high --output renders/gpu4agents-vsl.mp4
```

The story is in `video/narration/lines.json`: one entry per spoken line, with the scene it belongs to,
the caption (`text`) and what the voice says (`say`, with ElevenLabs v3 audio tags such as `[whispers]`
or `[excited]` for emotion). The voice is ElevenLabs "George" (`JBFqnCBsd6RMkjVDRZzb`), model `eleven_v3`:

```bash
set -a; . ../.env; set +a                        # ELEVENLABS_API_KEY
python video/narration/eleven.py JBFqnCBsd6RMkjVDRZzb <workdir>/vo < video/narration/lines.json
python video/narration/eleven.py JBFqnCBsd6RMkjVDRZzb <workdir>/vo d2 < video/narration/lines.json   # redo one line (delete its mp3 first)
cd video/narration && python build.py <workdir>/vo ../assets   # narration.wav, timing.json, vsl-audio.wav (needs numpy, scipy, soundfile)
```

`build.py` lays the lines on a 120 BPM grid and writes the music to follow the story: a soft intro (what the
agent can't do alone), a heartbeat under the manual way, the full beat once the doors open on GPU for Agents,
silence when the GPU stops.
After a line changes, paste `assets/timing.json` into `index.html` between `/*TIMING*/` and `/*END*/`.
The fox, the waveform, the transcript, the setup log and the event log on screen are real outputs from the
0.9.0 validation run.

## Site

Review the static site and documentation before deploying. The repository README and the site share the platform SVG and feature categories; update them together. `PYPI.md` is the shorter package description and uses absolute links. The video illustrates the original provisioning and idle-lifecycle flow, not every new capability.

```bash
cp video/renders/gpu4agents-vsl.mp4 web/media/   # after a render (web-optimized, see below)
npx wrangler pages deploy web --project-name gpu4agents --branch main   # run from site/: functions/ serves byte ranges for the video
```

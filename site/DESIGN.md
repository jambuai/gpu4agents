# GPU for Agents: visual identity and site design

Brand: Jambu.ai — Applied Intelligence Lab (the leaf-and-circuit mark). The institutional mark remains unchanged; the GPU for Agents product mark is distinct.

## Palette

| Token | Hex | Use |
| --- | --- | --- |
| ground | `#0A0F0B` | page and video background (green-tinted black) |
| ground-2 | `#111912` | panels, cards, terminal |
| line | `#22302A` | rules, borders |
| ink | `#ECF2E8` | primary text |
| muted | `#9CAA9D` | secondary text, labels |
| leaf | `#5CBF3A` | brand accent: running, ready, "it turns off" |
| lime | `#B4E06C` | second leaf tone, highlights |
| ember | `#FF7A4D` | the problem only: billing, idle, denied |

One accent (leaf). Ember appears only where money is being lost.

## Type

- Display and body: **Bricolage Grotesque** (300 / 800 contrast).
- Data, code, labels, YAML: **JetBrains Mono** (400 / 700).

## Rules

- Dark canvas everywhere, texture from radial glows, hairline grids and oversized ghost type.
- Code and config shown are real: `gpu_setup`, `gpu_offers`, `lifecycle.idle_timeout: 15m`, `budget.max_hourly_cost_usd`.
- No gradient text, no purple, no stock "AI" imagery.

## Product identity: onça-pintada

GPU for Agents is represented by the **onça-pintada**, the jaguar
(*Panthera onca*), an iconic animal of the Amazon. The animal evokes strength,
precision and adaptability. Its rounded ears, powerful profile and rosette markings
form a recognizable product icon in the existing leaf-green and lime palette.

The [ICMBio species reference](https://www.gov.br/icmbio/pt-br/assuntos/biodiversidade/programa-de-manejo-populacional/onca-pintada/ficha-panthera-onca.pdf)
documents the species and its range. The animal image is an original
AI-assisted editorial illustration, not a photograph or a scientific specimen
plate.

| Asset | Purpose |
| --- | --- |
| `web/media/brand/icon.svg` | Product icon; navigation and square-format use |
| `web/favicon.svg` | Compatibility mirror of the product icon |
| `web/media/brand/onca-pintada.png` | Transparent natural-history illustration, shared by the layouts |
| `web/media/brand/banner.svg` + `banner.png` | Editable layout and 1440×480 rendered README banner |
| `web/media/brand/social.svg` + `social.png` | Editable layout and 1200×630 social preview image |

The banner preserves the Jambu.ai institutional mark, lab name, product title,
one-line purpose, and animal's Portuguese common name plus scientific name.
Use the product icon for small UI surfaces and the engraving for editorial
surfaces. Keep the high-contrast dark canvas and existing leaf/lime palette.
The rendered assets use Space Grotesk and DM Mono as print-layout fallbacks
for the site’s Bricolage Grotesque and JetBrains Mono.

To regenerate the raster previews with the same layout fonts installed:

```bash
cd site/web/media/brand
inkscape banner.svg --export-filename=banner.png
inkscape social.svg --export-filename=social.png
cp icon.svg ../../favicon.svg
```

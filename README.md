# Waitstate

**How fast will an LLM run on your GPU, and how long will the chip sit waiting on memory?**

Pick a model, a number format, hardware and a number of users. Waitstate shows tokens per second, whether memory
or compute is the limit, a live roofline chart, and an animated kitchen where the chef (the chip) waits for the
grocery van (its memory). There is no sign-up, and every estimate is worked out in your browser.

An H100 writing for one user with an 8B model does arithmetic about 0.3% of the time. The rest is waiting.

## Pages

| Address | What it is |
|---|---|
| `#home` | The short version, with three machines writing the same answer at their estimated speed |
| `#simulator` | The tool: pick a setup, compare up to three machines, share the link |
| `#learn` | Six interactive steps from "every word costs a full read" to on-chip memory |
| `#hardware` | Every chip against every model, and the source of each figure |
| `#method` | Formulas, estimates against published measurements, and what is left out |

## Run it

```sh
npm install
npm run dev      # local server
npm test         # engine, link and suggestion tests
npm run build    # static site in dist/
```

`dist/` is plain static files with relative paths, so any static host works, apart from the visitor count.

### Live visitor count

"3 people here now" is real, and needs the one piece of server code in the project, a Netlify Function
(`netlify/functions/presence.mts`). Each open, visible tab checks in every 45 seconds under a random id. The function
counts the ids seen in this minute or the last one, so someone who leaves drops out within two minutes. The id lives in
session storage and identifies nobody; no address or cookie is stored. Where the function is missing, as on other
hosts, in previews and in local development, the count is hidden.

## Links

Every setup lives in the address, so a result can be shared:

```
?model=70b&quant=fp8&gpu=2x-h100&vs=rubin,groq-rack&batch=16&ctx=4096#simulator
```

| Key | Values |
|---|---|
| `model` | `8b` `14b` `30b-a3b` `32b` `70b` `405b`, or any size such as `13b` |
| `quant` | `fp16` `fp8` `int4` |
| `gpu`, `vs` | `h100` `h200` `b200` `rubin` `mi355x` `groq-rack` `rtx5090` `rtx4090` `m4max`, with `2x-` in front for two |
| `batch` | users at once, 1 to 1024 |
| `ctx` | tokens of history per user; `0` leaves the KV cache out |
| `eff` | share of rated bandwidth reached, 0.1 to 1 |

## The model

For one decode step, in which every user gets one token:

```
bytes read   = weights + users × context × KV bytes per token
operations   = users × (2 × active parameters + attention over the context)
step time    = max(bytes / (bandwidth × efficiency), operations / peak compute)
per user     = 1 / step time
total        = users / step time
```

- **The KV cache matters.** The usual shortcut, `2 × batch / bytes per parameter`, says enough users always make a
  chip compute-bound. Each user also brings a history that must be read for every token. At 4K tokens of context, an
  8B model on an H100 stays memory-bound however many users share it.
- **A setup that doesn't fit gets no speed**, only the closest changes that would make it fit.
- **Mixture-of-experts** models read more experts as users are added, because different users pick different ones.
- **A Groq rack is a pipeline.** One user moves at one chip's 150 TB/s, not the rack's 40 PB/s. Dividing by the
  rack's total would give millions of tokens per second.

### How far to trust it

Bandwidth efficiency (80%) is fitted to one-user vLLM latencies measured on an H100 NVL
([arXiv 2609.12923](https://arxiv.org/abs/2609.12923)); the tests hold the model within 5% of all five points.
The mixture-of-experts value (40%) rests on one of those points. A Groq estimate that played no part in the fit lands within
25% of an independent benchmark. Results for many users, several GPUs and other vendors are not checked against
measurements. Prompt processing, chip-to-chip traffic and speculative decoding are left out.

Hardware figures and their sources are in [`src/engine/hardware.ts`](src/engine/hardware.ts) and on the page.

## Layout

```
src/engine/      models, hardware, the decode model (no UI code)
src/state/       the scenario and its link format
src/brand/       the slat wall and the mark
src/pages/       one file per page
src/components/  controls, kitchen, roofline, comparison, token race, live count
netlify/         the visitor count
```

MIT licensed.

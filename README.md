# Waitstate

**How fast will an LLM run on your GPU, and how long will the chip sit waiting on memory?**

**Try it: [waitstate.netlify.app](https://waitstate.netlify.app)**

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

If a check-in fails, the tab tries again after 5 seconds, then less often, up to every 5 minutes, until it gets through.
The number is hidden after two failures in a row, so it is never an old one. To check the counter without being counted:
`curl https://waitstate.netlify.app/api/presence`.

## Links

Every setup lives in the address, so a result can be shared:

```
?model=70b&quant=fp8&gpu=2x-h100&vs=rubin,groq-rack&batch=16&ctx=4096#simulator
```

| Key | Values |
|---|---|
| `model` | `8b` `14b` `30b-a3b` `32b` `70b` `405b`, or any size such as `13b` |
| `quant` | `fp16` `fp8` `int4` |
| `gpu`, `vs` | `h100` `h200` `b200` `rubin` `mi355x` `groq-rack` `rtxpro6000` `rtx5090` `rtx4090` `m4max`, with `2x-` in front for two |
| `batch` | users at once, 1 to 1024 |
| `ctx` | tokens of history per user; `0` leaves the KV cache out |
| `eff` | share of rated bandwidth reached, 0.1 to 1 |
| `split` | `together` if several GeForce cards work on every layer at once (`-sm tensor` in llama.cpp); left out, they take turns |

## The model

For one decode step, in which every user gets one token:

```
bytes read   = weights + users × context × KV bytes per token
operations   = users × (2 × active parameters + attention over the context)
step time    = bytes / (bandwidth × 0.88) + operations / (peak compute × 0.8) + layers × cost per layer
               (+ 4-bit weights read × 0.11 ps, on servers without 4-bit units)
per user     = 1 / step time
total        = users / step time
```

- **The times add up.** The textbook roofline takes only the slower of reading and computing. Measured servers show
  hardly any overlap within a layer, and the roofline was up to 19% too fast at 64 users.
- **A layer has a fixed cost:** 20 µs in 16 bits, 50 µs on a server when 8 or 4-bit weights have to be unpacked, or 60 µs with
  experts to route to. Several chips sharing it add 70 µs.
- **Two cards at home take turns** unless you say otherwise, because that is how llama.cpp starts. Each holds some of the layers and
  rests while the other works, so a second card adds room and reads long prompts faster, but writes no faster. Working together (`-sm tensor`) they nearly halve the
  time spent reading memory, and pay the 70 µs.
- **An H100 or H200 has to widen 4-bit weights** before it can calculate, which takes 0.11 ms for each billion it reads. Chips with
  4-bit units skip that. It makes a 32B model in 4 bits 27% slower on an H100 than its memory traffic suggests. No H200 result was found; it has the same processor.
- **Desktop chips are assumed to run llama.cpp.** That costs 25 µs a layer on a GeForce and 90 µs on a Mac, and reading the
  cache takes 1.2 times as long as its size suggests on a GeForce (1.4 with experts) and 1.7 times on a Mac. Its files are bigger than their names: 8.5 bits per weight for Q8_0 and about 4.9 for Q4_K_M.
- **A 4-bit weight on a server takes more than 4 bits.** Its scales make it 4.5 in NVFP4 (B200, Rubin, RTX PRO 6000), 4.25 in MXFP4 (MI355X)
  and 4.16 in AWQ (chips without 4-bit units). In 4 and 8 bits, the word table and the output layer stay in 16. That puts
  nine published files within 1% ([`src/engine/files.ts`](src/engine/files.ts)), with nothing tuned.
- **The KV cache matters.** The usual shortcut, `2 × batch / bytes per parameter`, says enough users always make a
  chip compute-bound. Each user also brings a history that must be read for every token. At 4K tokens of context, an
  8B model on an H100 stays memory-bound however many users share it.
- **A setup that doesn't fit gets no speed**, only the closest changes that would make it fit.
- **Mixture-of-experts** models read more experts as users are added, because different users pick different ones, but fewer than random picks
  would need, because some experts are popular. How many was [counted](src/engine/experts.ts) by running the models: 16 chats with Qwen3 30B-A3B need 68 of a layer's 128, not 82.
- **A Groq rack is a pipeline.** One user moves at one chip's 150 TB/s, not the rack's 40 PB/s. Dividing by the
  rack's total would give millions of tokens per second.

### The wait before the first word

```
first token  = tokens in the chat × operations per token / (peak compute × efficiency)
               + one read of the weights + layers × cost per layer + 8 ms on a server
```

It assumes nothing of the chat was kept from before, so it is the longest wait and not the usual one. [`src/engine/firstToken.ts`](src/engine/firstToken.ts)
has the figures, and [`src/engine/promptCalibration.ts`](src/engine/promptCalibration.ts) all 62 results they are held to. One user in all of them:

| Published result | In the fit? | Estimate is within |
|---|---|---|
| Dense models of 8B to 70B on an H100 and H200, 1,000-token prompts, vLLM (Spheron, FastGPU) | no | 17% |
| The same on an RTX PRO 6000, in 16, 8 and 4 bits | one 4-bit result | 20% |
| gpt-oss 20B and 120B on an H100 and RTX PRO 6000 | no | 13% and 38%, too fast |
| Qwen3.8 27B in 4 bits on a B200, 1,000 and 7,700 tokens | no | **2.5 to 6 times too fast** |
| Qwen3 8B to 32B on an RTX 4090 and 5090, 4K to 32K tokens, llama.cpp | yes | 30%; 9% on average |
| The same testers' chats of 64K tokens | no | 37%, too fast |
| gpt-oss 20B on an RTX 5090 (same source) | no | 31%, too slow |
| Llama 2 7B on an RTX 4090 and 5090, empty chat, llama.cpp | no | 4%, too slow, and 20%, too fast |
| Llama 2 7B on M4 chips, empty chat, llama.cpp | the M4 Max | 2% |
| Qwen2.5 7B and Qwen3 30B-A3B on an M2 Ultra, up to 32K tokens | only how much a long chat slows it | 27%, too slow |

Several server GPUs, and long prompts on servers other than the B200, have no check. At home, two RTX 3090s working together read a prompt
1.32 times as fast as one. Cards taking turns gain on long prompts only: 1.4 times (RTX 3090) and 1.7 times (4090) with 8,192 tokens, where we say 1.5.

### How far to trust it

The constants are fitted to one-user latencies on an H100 NVL ([arXiv 2609.12923](https://arxiv.org/abs/2609.12923)) and
to Llama 3.1 8B with 1 to 64 users on an H100 ([source](https://github.com/Generated-Computers/GCPU/issues/2)). The tests
hold the model to every row below:

| Published result | In the fit? | Estimate is within |
|---|---|---|
| One user, five models and context lengths, H100 NVL | yes | 5% |
| Llama 3.1 8B, 1 to 64 users, H100 | yes | 5% |
| Qwen3 8B, 1 to 64 users, H100 | no | 5% |
| OLMoE 1B-7B (mixture of experts), 1 to 64 users, H100 | no | 30% |
| Qwen3 32B on four H100s, 64 users, one run | yes | 25% |
| Llama 3.3 70B at full load, B200, 2 × H100, 2 × H200 ([NVIDIA](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/developer-guide/perf-overview.md)) | no | 30% on the H100s, too slow; 5% on the others |
| Qwen3 30B-A3B at full load, B200 | no | 35% |
| Llama 3.3 70B in 8 bits on an H100, H200 and B200, one user, vLLM ([Spheron](https://github.com/spheronai/gpu-benchmarks)) | yes | 8% |
| Llama 3.1 8B on an H100 and Qwen3.8 27B on an H100 and H200, 16 bits, one user (same source) | no | 7% |
| Qwen3 8B in 8 bits on an H100, 1 and 16 users, vLLM ([FastGPU](https://github.com/founden-bot/fastgpu-cloud-gpu-prices/blob/main/benchmarks/2026-12-26-llm-serving-gpu-benchmarks.csv)) | no | 3% |
| Qwen3 32B in 4 bits (AWQ) on an H100 (same source) | one user yes, 16 users no | 1% for one, 4% for 16 |
| Llama 3.1 70B on H100s, one user, vLLM of late 2024 ([arXiv 2411.02355](https://arxiv.org/abs/2411.02355)) | no | 3% in 16 bits on two; 14% in both 8 and 4 bits on one, too fast |
| Llama 3.1 8B, Qwen3.8 27B and Llama 3.3 70B on an RTX PRO 6000, one user (Spheron); Qwen3 8B in 8 bits and 32B in 4, 1 and 16 users (FastGPU) | no | 9%, all too slow |
| Qwen3.6 35B-A3B (mixture of experts) on an H100, H200 and RTX PRO 6000, one user (Spheron) | no | 8% |
| gpt-oss 20B and 120B (mixtures of experts) on an RTX PRO 6000 and H100, one user (FastGPU) | no | 9% on the first; 12% on the H100, too fast |
| The same with 16 users, who were sent random words | no | 10% for the 20B, 18% for the 120B, too fast |
| A 31B model on Groq, one user | no | 25% |
| Llama 2 7B in 16, 8 and 4 bits on an M4 Max, one user, llama.cpp ([source](https://github.com/ggml-org/llama.cpp/discussions/4167)) | yes | 3% |
| Qwen3 8B, 14B and 32B in 4 bits on an RTX 4090 and 5090, 4K to 32K tokens, llama.cpp of late 2025 ([4090](https://www.hardware-corner.net/rtx-4090-llm-benchmarks/), [5090](https://www.hardware-corner.net/en/rtx-5090-llm-benchmarks/)) | yes | 5% on the 4090; 17% on the 5090, too fast |
| Llama 3.1 8B and Qwen3 32B in 4 bits on an RTX 3090 and 5090, up to 32K tokens, llama.cpp of October 2026 ([source](https://computingforgeeks.com/rtx-3090-vs-5090-for-local-ai/)) | yes | 14%, too slow |
| The same on an M4 Pro and a smaller M4 Max | no | 7% |
| Llama 2 7B in 8 bits on an RTX 3090 and 4090, llama.cpp of October 2023 ([source](https://github.com/ggml-org/llama.cpp/pull/3776)) | no | 20%, too fast |
| Llama 3 8B in 4 bits on an RTX 3090, 4090 and 5090, empty chat and 32K tokens, llama.cpp of November 2025 ([source](https://github.com/ggml-org/llama.cpp/pull/16991)) | no | 11% on the 3090 and 4090, too slow; 25% on the 5090, too fast |
| Qwen2.5 Coder 7B in 8 bits on an M2 Ultra, up to 32K tokens, llama.cpp ([source](https://github.com/ggml-org/llama.cpp/blob/master/benches/mac-m2-ultra/mac-m2-ultra.md)) | only how much a long chat slows it | 15%, too slow |
| Qwen3 30B-A3B (mixture of experts) in 8 bits on the same M2 Ultra | no | 32%, too fast |
| Llama 2 7B in 4 bits on an RTX 3090, 4090 and 5090, llama.cpp of 2025, two testers ([source](https://github.com/ggml-org/llama.cpp/discussions/15013)) | no | 4% for one; for the other 8% on the 3090 and 24% on the 5090, too fast |
| Llama 3 8B on an RTX 3090 and 4090, an older llama.cpp ([source](https://github.com/XiongjieDai/GPU-Benchmarks-on-LLM-Inference)) | no | 5% in 16 bits; 27% in 4 bits, too fast |
| Llama 3 8B in 16 bits on two, four and eight RTX 4090s taking turns, and 70B in 4 bits on two 4090s or two 3090s (same source) | no | 3% |
| Llama 3 8B in 4 bits on two to eight RTX 4090s taking turns (same source) | no | 33%, too fast |
| Llama 3.3 70B and Qwen3 32B in 4 bits on two RTX 3090s, taking turns and together, llama.cpp of October 2026 ([source](https://computingforgeeks.com/dual-gpu-llm-build-pcie-power/)) | no | 14%, too slow |
| Llama 3 8B on two and 70B on two and four RTX 3090s working together, February 2026 ([source](https://github.com/ikawrakow/ik_llama.cpp/discussions/1247)) | no | 6% for the 70B; 28% for the 8B, too fast |
| gpt-oss 120B (mixture of experts) on four RTX 3090s working together (same source) | no | **52%, too fast** |
| Qwen3 30B-A3B (mixture of experts) in 4 bits on an RTX 4090 and 5090, 4K to 32K tokens, llama.cpp | no | 11% on the 4090; 30% on the 5090, too fast |
| Qwen3.5 27B in 4 bits on an RTX 5090 under Ubuntu 26.04, empty chat, llama.cpp of September 2026 ([source](https://github.com/ggml-org/llama.cpp/issues/28196)) | no | 1% |
| Qwen3 30B-A3B on the same card, empty chat | no | 36%, too slow |
| Llama 2 7B in 4 bits on an H100 under llama.cpp, where we assume server software | no | 3% |

Testers of the same GeForce card disagree by about 20%. On an RTX 5090 with an empty chat, two of them get
229 and 278 tok/s from Llama 3 8B, and the slower one had the smaller file. The constants sit between them, so a well-tuned PC may
beat the estimate by 10 to 15%.

[`src/engine/spread.ts`](src/engine/spread.ts) looks at why. Of six RTX 5090 testers, three lose the same extra time on
every layer (about 45 µs against 14 to 27 µs for the other three), from a 1B model to a 32B one. So it is a fixed delay and not slow
memory, and small models suffer most. Its cause is not known. Power limits are ruled out on this card (1% between 400 and 600 W).
The processor is unlikely to be all of it: one slow tester's RTX 4090, on the same model of processor, is as fast as estimated. Tests that changed one
thing found 61% from closing a chat app that was drawing on the same card (38% when it was idle), 15% from Windows (WSL) to Linux, 5% from a newer llama.cpp and 4% from flash attention.
On one PC with nothing else on the card, Ubuntu was 5% faster than Windows, with a different program on each side.

The cost of widening 4-bit weights on an H100 was set on one result, FastGPU's Qwen3 32B. Two things back it up. A second tester's 70B
then misses by as much in 4 bits as in 8, where it used to miss by 63% against 13%. And gpt-oss with 16 users misses by the same amount on an
H100 and on an RTX PRO 6000, so one cause can explain both. Before, two errors on the H100 cancelled out.

FastGPU's [raw logs](https://github.com/founden-bot/llm-serving-gpu-benchmarks/blob/main/raw/RTX-PRO-6000.jsonl) name its RTX PRO 6000 as the Server Edition (1,597 GB/s), which is the one the site lists. So faster memory does not explain why we are 4 to 9% too slow there. Most likely this chip does better than the 88% of rated bandwidth we give every chip. Spheron does not name its edition; the Workstation Edition has 12% more.

Nobody publishes how many experts a group of users shares, so [`tools/experts`](tools/experts/count_experts.py) counts it. It runs gpt-oss 20B, gpt-oss 120B and
Qwen3 30B-A3B from their published weights, without a GPU, and looks at which experts each token picks. The average number a layer needs for 16 users:

| Model | Text | Counted | If picks were random |
|---|---|---|---|
| Qwen3 30B-A3B | everyday chats | 68 of 128 | 82 |
| gpt-oss 20B | everyday chats | 24 of 32 | 28 |
| gpt-oss 120B | everyday chats | 41 of 128 | 51 |
| gpt-oss 20B | random words | 16 of 32 | 28 |
| gpt-oss 120B | random words | 23 of 128 | 51 |

Random words matter because speed tests send them, FastGPU's included. The model answers with more random words, which need far fewer
experts than real chats, so such a test should make a mixture of experts look faster for a group than it will be. With the count for random words our
estimates for 16 users went from 30 to 51% too slow to 7 to 18% too fast. The count is small: 32 chats and 16 random-word answers, all written by gpt-oss 20B.
OLMoE has not been counted, so its users still pick at random here.

The cost of sharing a model between chips is the weakest figure: two engines on the same four H100s differed by 3×, and so did two testers of llama.cpp on RTX 3090s.
No usable result was found for the MI355X or Rubin. Speculative decoding is left out.

So the simulator gives a range with every speed ([`src/engine/range.ts`](src/engine/range.ts)). It stretches the estimate by
the worst misses on similar setups, never by less than 5%, and covers both measured costs of sharing a model. Chips with
too few results get every miss in the table. It records past errors and is not a statistical interval.

Hardware figures and their sources are in [`src/engine/hardware.ts`](src/engine/hardware.ts) and on the page.

## Layout

```
src/engine/      models, hardware, the decode model (no UI code)
src/state/       the scenario and its link format
src/brand/       the mark
src/pages/       one file per page
src/components/  the simulator window, its charts, the home page's animations, live count
netlify/         the visitor count
```

MIT licensed.

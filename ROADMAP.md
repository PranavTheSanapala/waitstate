# Roadmap

Waitstate should be the page people link to when someone asks "how fast will this
model run on that GPU?". That takes numbers they can trust and models and chips
they recognise. Take the first open item.

## Trust
- [x] Speeds for many users and several GPUs checked against published results, and the model corrected (it was up to 19% fast at 64 users, 2x slow on a small mixture of experts)
- [x] A chart of estimates against measurements at 1 to 64 users, on the page
- [x] Show a range instead of one number where the checks are weak: several GPUs, mixtures of experts, chips nobody has checked
- [x] RTX 4090, RTX 5090 and M4 Max checked against llama.cpp results: within 7% in 16 bits, 2 to 55% too fast in 4 bits
- [x] Correct the 4-bit speeds at home. Real files hold about 4.9 bits per weight, and llama.cpp spends 45 to 90 µs on each layer. Dense models it was not tuned on: from up to 55% too fast to within 15%
- [x] Long chats on a Mac, and 8-bit results on a GeForce. A long chat slows a Mac more than we assumed (a cached byte costs 1.7 times a weight byte, not 1.4). 8-bit estimates are within 12% of the only GeForce results found, from 2023
- [x] Tune the GeForce figures on current llama.cpp, with three cards and two testers instead of one card and one tester. Results from 2025 left out of the fit: from 12% off on average to 9%. The RTX 3090 and 4090 gained most, and one of the two 5090s got worse
- [x] Find out why RTX 5090 results differ by 20% between testers, and say so on the page. Three of five testers lose about 45 µs on every layer, whatever the model size, against 14 to 27 µs for the others. Power is not it, and the processor is unlikely to be all of it. The cause is still unknown
- [x] An RTX 5090 with a known system and driver, tested on Windows and Linux in one PC. Windows cost about 5%. An open chat app cost 28 to 38%, which had been mistaken for Windows. Testers are now three slow and three fast, and the estimate is 1% off the new one, so it stays
- [x] Real size of 4-bit weights on servers. Counting the scales, and the two tables kept in 16 bits, puts nine published files within 1%. An 8B model in 4 bits is 6.0 GB, not 4.0, and about 10% slower than we said. A 70B in 8 bits no longer fits one H100 with a 4K chat
- [x] One-user results for shrunken models on servers. Unpacking 8 or 4-bit weights costs about 50 µs a layer, not 20. Tuned on a 70B, it puts an 8B in 8 bits on an H100 within 3%, from 31% too fast. 4 bits on an H100 went from 72% too fast to 37%
- [x] Mixtures of experts on servers, from the same two sources: gpt-oss 20B and 120B, and Qwen3.6 35B-A3B. One user is within 9%, or 19% too fast in 4 bits on an H100. 16 users are up to 48% too slow, so the range for one user is now narrower than for a group
- [x] RTX PRO 6000 added, with checks from two testers in 16, 8 and 4 bits: all 4 to 9% too slow
- [x] 4 bits on an H100, with a second tester. The H100 has no 4-bit units and spends 0.11 ms widening each billion weights it reads. Set on a 32B from one tester, it holds for a 70B from another: 63% too fast before, 13% now, the same as that tester's 8 bits
- [x] Several users on a mixture of experts share more experts than random picks would. Nobody publishes counts, so `tools/experts` makes them from the weights of three models. 16 chats with Qwen3 30B-A3B need 68 of 128 experts a layer, not 82. FastGPU's test sends random words, which need about half of what random picks would: with that, 16 users of gpt-oss went from 30 to 51% too slow to 7 to 18% too fast
- [ ] gpt-oss 120B with 16 users is now 18% too fast on both chips, against 7 to 10% for the 20B. The text counted was written by the 20B, so count answers the 120B wrote itself. Part may be other people's prompts being read between two tokens
- [ ] Count the experts of OLMoE, whose speeds for 8 to 32 users are up to 28% too slow with random picks. Its weights are on Hugging Face, which the build machine can't reach
- [ ] gpt-oss in 4 bits on an H100 is still 12% too fast for one user, and no H200 has been found running 4 bits
- [x] Which edition of the RTX PRO 6000 clouds rent. FastGPU's raw logs name the Server Edition, the one we list, so the 4 to 9% is ours: the card probably reaches more than 88% of its rated bandwidth
- [ ] Mixtures of experts on a GeForce. From an empty chat we are 36% too slow on a 5090, in long chats on another one up to 30% too fast. We use the fixed cost per layer of vLLM on an H100 (60 µs); the new result suggests about half. Needs a second tester with short chats before changing it
- [ ] Find a usable MI355X result. AMD publishes only charts and ratios to a B200; InferenceX gives speeds per GPU without saying how many share the model
- [ ] Two desktop cards under llama.cpp take turns, so the second adds no speed (4090: 54 tok/s on one, 53 on two). We assume they work together, as in vLLM. llama.cpp can now do that too: two 3090s run Llama 3.3 70B at 19.5 tok/s in turns and [31.9 with `-sm tensor`](https://computingforgeeks.com/rtx-3090-vs-5090-for-local-ai/). Let the user choose
- [ ] A second source for the cost of sharing a model between chips: two engines differ by 3x on the only one we have

## Usefulness
- [ ] Time to first token: reading the prompt is compute-bound and left out today, but it is half of what people feel. Both sources in `MEASURED_SERVERS` publish it, so it can be checked
- [ ] Cost per million tokens from an hourly price the user can edit. No built-in price without a source and a date
- [ ] More models people ask about, gpt-oss first (its shape is already in calibration.ts, but it only comes in 4 bits, so the format choice has to follow the model): current Qwen, Llama, DeepSeek, Gemma and gpt-oss sizes, with parameters taken from their published configs
- [ ] "What do I need?": start from a model, users and a target speed, and list the setups that reach it
- [ ] Speculative decoding as an option, checked against published acceptance rates

## Quality
- [ ] Browser tests of the main paths (change a setup, share the link, open it on a phone) in CI
- [ ] Accessibility pass: keyboard, screen reader, contrast, reduced motion
- [ ] The engine as a small npm package, so others can use the numbers (publishing needs the owner's go-ahead)
- [ ] Public address (needs the owner's go-ahead)

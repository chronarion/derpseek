# Derpseek

Very fast serving of DeepSeek-V4.1-Flash (the 1214 release; 1017 works too) on a single DGX Station GB300, built around
the MegaMoE kernel.

## What is Derpseek

Derpseek serves DeepSeek-V4.1-Flash (the 1214 release; 1017 works too) from one DGX Station GB300 with no second GPU:
about 346 tokens per second for a single conversation and 1,769 for sixteen at once, with every expert computed exactly
as DeepSeek ships it.

It is built around MegaMoE, DeepGEMM's mixture-of-experts kernel, which does a whole expert layer in one launch on all
of the GPU's cores. The model does not fit in the GB300's memory (about 285 GiB of weights against 250.7 GiB), so
Derpseek extends MegaMoE to read the experts that are not in GPU memory straight from the CPU's memory, inside the same
launch, and keeps the experts that matter in GPU memory so that this rarely costs time.

It runs on the [dsv41](https://github.com/chronarion/dsv41) engine. dsv41 serves the same model by putting the experts
that do not fit on a second card, an RTX PRO 6000; most DGX Stations do not have one.

## How fast is it

Local Inference Lab's [standard benchmark](https://github.com/local-inference-lab/llm-inference-bench) (`lil-bench`
1.7.1, `standard/1`), GB300 only, on the 1214 release of the model with its model card's sampling defaults: decode
tokens per second with no prompt context, prompt reading in tokens per second for a 32K / 128K-token prompt, and how far
each profile's next-token probabilities are from the official model's (KLD, lower is closer; measured one conversation
at a time through the decode step as the server runs it, [see below](#about-the-kld-figures)). The profiles are
explained [below](#what-the-profiles-do).

| profile | 1 request | 8 requests | 16 requests | prompt reading 32K / 128K | KLD vs the official model |
|---|---|---|---|---|---|
| `exact` (default) | 345.6 | 1,204.2 | 1,769.0 | 65,650 / 70,833 | none added |
| `lossy-fast` | 378.7 | 1,356.7 | 1,955.9 | – | 0.036 |
| `wavefront-fast` | 367.4 | 1,358.3 | 1,959.0 | – | 0.037 |
| dsv41 `default` (lossless), GB300 + RTX PRO 6000, for comparison | 368.3 | 1,380.8 | 1,953.8 | 73,109 / 74,222 | none added |

(1.12: `exact` and dsv41 `default` the full standard/1 run; `lossy-fast` and `wavefront-fast` lil-bench's C1 / C8 / C16
cells with no context, their prompt reading not measured on 1214. On the 1017 release, 1.11: `exact` 340.8 / 1,185.1 /
1,743.1 and 67,849 / 72,613; `lossy-fast` 365.7 / 1,333.5 / 1,906.9; `wavefront-fast` 358.3 / 1,323.1 / 1,875.5; dsv41
`default` 376 / 1,337 / –, 75K. 1.11's KLD figures for the two lossy profiles, 0.028 and 0.030, were measured without
their expert drop and understated the loss: [see below](#about-the-kld-figures).)

1.12 serves the 1214 release at 1.11's speed on 1017: one run of lil-bench gives decoding about 1.5% faster (345.6 /
1,204.2 / 1,769.0 against 340.8 / 1,185.1 / 1,743.1) and prompt reading about 3% slower (65,650 / 70,833 against
67,849 / 72,613). Nothing in the engine changed for the new weights, and the expert maps are 1.11's: maps rebuilt
from 1214's routing would keep the same share of picks in GPU memory ([design notes](docs/design.md)).

On the 1017 release: 1.11 finds 4.2 GiB of GPU memory that the server reserved but never used, and keeps 240 more
experts in GPU memory in it (12 per layer in layers 20-39), with room for the same context as before. The memory was a
work area for reading prompts, sized for four 1M-token prompts at once where one is enough, and a reserve for the
captured decode steps about seven times larger than they need. Many unrelated conversations at once are 8% faster (below);
lil-bench, whose conversations are alike, is about the same. Prompts also read about 2% faster: a fused step built for
decoding was slow on long prompts, and prompts now take the standard path. Everything stays exact.
1.10 moves the input word-embedding table (1.2 GiB) out of GPU memory into the CPU's memory, read in place with the
same values, and keeps 60 more experts in GPU memory in the room it frees (3 per layer in layers 20-39): in one
session against 1.9, unrelated conversations 8 / 16 at a time 6% / 4% faster, one request the same (335 against 333),
and room for 3% more context (2.76M tokens). It also brings a measured map of where one request's decoding time goes
and what does not help ([design notes](docs/design.md#10-implementation-status-2026-11-22-measured)), and a
reshaping of the drafter's guesses (exact: only the guesses change, every token is still checked against the model)
that raises accepted tokens per step 1.4% and, after its own cost, single-request speed ~0.6% (within run-to-run
noise; `DERPSEEK_DRAFT_SHAPE=` turns it off).
1.9 stores the experts' scale factors in 6 bits instead of 8, with bit-identical results, and keeps 160 more experts
in GPU memory in the 3 GiB this frees ([below](#what-makes-it-fast)). Against 1.8 in the same session: decoding a
replay of mixed text 16 conversations at a time, with the same tokens in every run, 4.0% faster (two runs of each);
unrelated conversations (below) 5-7% faster; lil-bench, whose conversations are alike, and prompt reading within
run-to-run noise (1.8 in that session: 331.9 / 1,174.2 / 1,715.4).
1.8 changed which experts `exact` keeps in GPU memory (chosen over ten kinds of text instead of six): on that replay
about 3.5% faster than 1.7, on lil-bench the same.
1.7 made `exact` faster with several requests at once, still exact: an expert copied into GPU memory is used from the
next step instead of a step or two later (in one server with it off and on, 8 requests +3.6% and 16 requests +4.5%).
`lossy-fast` and `wavefront-fast` were measured before (1.4 and 1.6).

`exact` with a long prompt already in context, decode tokens per second (1214):

| prompt context | 1 request | 8 requests | 16 requests |
|---|---|---|---|
| none | 345.6 | 1,204.2 | 1,769.0 |
| 64K tokens | 330.5 | 1,149.1 | 1,720.4 |
| 128K tokens | 328.8 | 1,152.2 | 1,713.7 |

(On 1017, 1.11: 340.8 / 1,185.1 / 1,743.1, 328.0 / 1,138.2 / 1,740.9 and 337.7 / 1,137.9 / 1,699.4.)

lil-bench's prompt repeats 20 sentences; prompts of varied text (exam questions, source code) read at 50.7-58.9K tokens
per second on `exact` in our own test (1017).

**Many unrelated conversations at once.** lil-bench's conversations are alike, so they mostly need the same experts.
Conversations on unrelated text (code, a wiki article, a chat, math, Chinese) together need far more experts than the
GPU holds, and reading the rest from CPU memory becomes the limit. Our own test (each request continues a different
slice of varied text, 768 new tokens, temperature 1; total decode tokens per second over 90 s; single runs of this
test vary by up to ~10%, so compare releases with care):

| profile | 8 conversations | 16 conversations |
|---|---|---|
| `exact`, 1214 (1.12) | 712 (one run) | 833 (one run) |
| `exact`, 1017 (1.11) | 748 / 765 (1.10 the same day: 696 / 703) | 840 / 864 (1.10 the same day: 786 / 786) |
| `lossy-fast`, 1017 | 813 | 951 |
| `wavefront-fast`, 1017 | 836 | 1,038-1,040 (two runs) |

Context: up to 1,048,576 tokens per request. The KV cache holds 2,772,496 tokens in all (about 2.4 KB per token), shared
by the requests running at once: two 1M-token conversations, or sixteen at 128K, with room to spare.

## What makes it fast

- **One kernel per expert layer.** In each of the model's 40 expert layers, a single MegaMoE launch sends every token
  to its 6 chosen experts and the shared one, runs each expert's two matrix products (8-bit activations against the
  experts' 4-bit weights) and adds the results back, keeping every core of the GPU busy instead of running a chain of
  separate kernels.
- **The experts that matter stay in GPU memory.** Layers 0-19 keep 320 of their 384 experts in GPU memory and layers
  20-39 keep 279 (267 in 1.10, 264 in 1.9, 256 before): the experts every kind of text uses (since 1.8 chosen over ten kinds of text, from code and
  tables to Chinese, Japanese and Korean, instead of six), plus 96 slots per layer that follow what the current
  conversations need. The first half gets more because it reads every token of a prompt; the second half reads only a
  prompt's last 128 tokens. Between steps, an expert that was just read from CPU memory is copied into the least
  recently used slot, and (since 1.7) switched over the moment its copy lands, so usually the very next step finds it
  in GPU memory. On lil-bench about 1-3% of the picks outside the fixed set still go to CPU memory; with 16 unrelated
  conversations, 12-15%. Every slot counts there: taking 640 slots away (80 instead of 96 per layer) made 8 / 16
  unrelated conversations 17% / 22% slower.
- **Scale factors in 6 bits (1.9).** Every 32 of an expert's 4-bit weights share a one-byte scale factor, a power of
  two. In this model they all fall in a narrow range, so Derpseek stores each one as a 6-bit offset from a fixed base,
  and the GPU's own loading hardware widens it back to a byte on its way to the tensor cores: nothing in the kernel's
  inner loop decodes anything. The base is added to the scale factor on the other side of each multiplication, the
  token's, which leaves every product, and so every output bit, unchanged (checked bit for bit against the all-GPU
  result). An expert takes 1.5% less memory, and the 3 GiB this frees holds the 160 extra experts above, 8 per layer
  in layers 20-39. The idea of compressing these scale factors without loss comes from CSF ([credits](#credits)).
- **The rest is read in place, exactly.** Every other expert stays, at full precision, in the CPU's memory. When a
  decode step picks one, MegaMoE reads it straight over the NVLink-C2C link between the CPU and the GPU (about 350 GB/s)
  inside the same launch. A small group of the GPU's cores handles these reads while the rest keep working from GPU
  memory, so one to three such reads per layer cost no time.
- **Prompts are staged ahead.** A chunk of 8K prompt tokens needs nearly every expert of layers 0-19, 30-60 of them
  from CPU memory on varied text. While the GPU works on one layer, the CPU-memory experts of the layer two ahead are
  copied into a 2.4 GB staging area in GPU memory (one batched copy at about 370 GB/s), and that layer reads them from
  there: the same bits, copied while the GPU is busy with other work. With staging switched off and on in the same
  server: MMLU-Pro questions 38.8K -> 50.7K tokens per second at 32K and 43.4K -> 58.9K at 128K, Python source
  40.7K -> 53.1K, lil-bench's repeating text 61.0K -> 62.6K.
- **dsv41's engine.** Speculative decoding: the model's own small drafter proposes several tokens, and the main model
  checks them in one step and keeps the ones it agrees with, without changing what the model would say. Each decode
  step (checking the drafts, choosing tokens, drafting the next ones) runs as one prebuilt CUDA graph instead of
  hundreds of separate GPU calls, for up to 16 requests, and a one-launch router picks every token's experts (bit for
  bit the stock router's choice).

What the experts Derpseek keeps in CPU memory actually do (mostly Chinese, formatting, code symbols and other long-tail
tokens, usually as a token's weakest picks): [docs/rare-experts.md](docs/rare-experts.md).

## What the profiles do

The profiles differ mainly in one decision: what a decode step does when it needs an expert that is not in GPU memory.

| profile | an expert that is not in GPU memory | other changes | KLD (1214, one conversation) |
|---|---|---|---|
| `exact` (default) | read from CPU memory, exactly; the step waits for it when it has to | none | none added |
| `lossy-fast` | as `exact` | two of dsv41's lossy speed options | 0.036 |
| `wavefront-fast` | read while that costs no waiting; beyond that, the weakest are skipped for that step | as `lossy-fast` | 0.037 |
| `lossy-fast-prefill` | as `lossy-fast` | more of the prompt-side experts in GPU memory | as `lossy-fast` |

**`exact`** is the default and the main profile. It adds no error: every expert is computed at official precision, and
reading an expert from CPU memory, or from the prompt staging area, gives the same bits as reading it from GPU memory
(checked kernel by kernel against the all-GPU result, `tests/`). So there is no KLD to measure for it beyond the
engine's own (dsv41's lossless `default`). Its price is time: with many unrelated conversations, waiting for
CPU-memory reads becomes the limit.

**`lossy-fast`** adds two of dsv41's lossy speed options: a request's two weakest expert picks are skipped when no other
request in the step needs that expert, and the final word scores come from a compact 8-bit copy of the output layer.
With fewer experts to read and compute it is 9-17% faster than `exact` on lil-bench and 24-35% faster with many
unrelated conversations. Called `exact-fast` before 1.4.

**`wavefront-fast`** is `lossy-fast` with a time limit on CPU-memory reads while generating. In layers 20-38, each layer
call reads up to 1-5 CPU-memory experts (more with more requests), which the separate group of cores fetches while the
rest of the layer computes; any beyond that are skipped for that step, weakest first, never one of a token's two
strongest picks, and at most 4% of those layers' picks per step (past that, the step waits as in `exact`). Skipped
experts are still copied into GPU memory for the next steps, and prompt reading and layers 0-19 work as in
`lossy-fast`. On lil-bench, whose conversations are alike, it runs within 2% of `lossy-fast`; with 8 / 16 unrelated
conversations it is 3% / 9% faster. Under load it adds the most error of the three profiles, most on Chinese, Japanese
and Korean text ([below](#about-the-kld-figures)), so it suits many unrelated conversations and little else. Its output depends a little on which experts earlier requests left in GPU memory,
so two identical requests can come out differently: dsv41's API check that compares a request on the fast path with
the same request on the stock path, token for token, passed 24 of 25 (every other release check passed). `skip-fast`,
its cruder form before 1.6, skipped every such pick (KLD 0.041 on 1017, measured as 1.11's figures were).

**`lossy-fast-prefill`** keeps more of the prompt-side experts in GPU memory (layers 0-19: 352 of 384, layers 20-39:
224), for prompt-heavy work at `lossy-fast`'s KLD.

### About the KLD figures

The lossy profiles' KLD figures in the tables above come from dsv41's measurement: one conversation at a time through
the decode step as the server runs it, the drafter's guesses replaced by the true next tokens (3 per step), 8,160 tokens
over 16 windows of chat, code, math, Wikipedia and Chinese, against DeepSeek's own inference code. On 1214 (1.12):
`lossy-fast` 0.036, with the decode step's kernels launched one by one under the server's decode routing (which experts
sit in GPU memory does not change `lossy-fast`'s numbers); `wavefront-fast` 0.037, on the decode step captured as one
graph, with the residency manager moving experts after every step as in serving. Measured the same way with the drop
switched off, `lossy-fast` reads 0.019, the lossless engine's level, so the drop adds about 0.017 at one conversation.

1.11's KLD figures for the lossy profiles (0.028 and 0.030, on 1017) were measured on a route where the expert drop
did not run, so they understated the loss; 1.12's figures are measured as served.

What the lossy profiles skip depends on everything else running in the same step and on what is in GPU memory at that
moment. `lossy-fast` skips a token's two weakest picks only when no other token in the step uses those experts, so it
skips the most with one conversation: dsv41's `fast`, which uses the same rule, reads 0.037 at one request and 0.027
at 16 on 1214. `wavefront-fast` also skips experts in CPU memory when reading them would make the step wait, which
happens more when many unrelated conversations miss at once. So we also measure them with many conversations decoding
together (below). `exact` is not affected: it adds no error, which is checked bit for bit rather than measured. With
30 requests at once, both lossy profiles answered every `estonia` and `hotel-lights` sample correctly (above); those
30 requests share one prompt, so they need similar experts and do not test the unrelated-traffic case.

First results from the new measurement (`bench/deb`, on the 1017 release): 16 windows of text (ordinary text, and
three degenerate kinds: random tokens, shuffled text, text that switches topic every 64 tokens) decoded through the
served path one conversation at a time and 16 at a time, each compared with an `exact` run on the same tokens. A second
`exact` run gives the engine's own run-to-run noise. KLD against `exact`, ordinary text / the degenerate kinds:

| | one at a time | 16 at a time |
|---|---|---|
| `exact` again (the noise) | 0.011 / 0.038-0.044 | 0.012 / 0.032-0.044 |
| `lossy-fast` | 0.012 / 0.034-0.045 | 0.020 / 0.052-0.057 |
| `wavefront-fast` | 0.014 / 0.038-0.043 | 0.029 / 0.060-0.064 |

One at a time, both lossy profiles are within the noise; 16 at a time they are not. (Open: these one-at-a-time runs
used the route on which, one conversation at a time, the expert drop may not run, as with 1.11's KLD figures above.
They have not been re-run, so treat that column's lossy rows with care.)

The full bench (`bench/deb`, 1.8, on the 1017 release; not re-run for 1214) does the same over eleven kinds of text,
2,048-token windows each, 16 conversations at once. KLD against `exact` (a second `exact` run is the noise; these are
against `exact`, not the official model, so they do not add up with the tables above):

| kind of text | noise (`exact` again) | `lossy-fast` | `wavefront-fast` |
|---|---|---|---|
| all eleven kinds | 0.017 | 0.028 | 0.035 |
| Chinese, Japanese, Korean | 0.018 | 0.031 | 0.051 |
| ordinary text, every window different | 0.019 | 0.036 | 0.042 |
| code | 0.008 | 0.014 | 0.017 |
| chat | 0.011 | 0.018 | 0.023 |
| structured (tables, JSON, markup) | 0.008 | 0.015 | 0.014 |

<details>
<summary>All eleven kinds, with the 99th percentile and decode speed</summary>

KLD against `exact`, mean (99th percentile), 16 conversations at once:

| kind of text | noise | `lossy-fast` | `wavefront-fast` |
|---|---|---|---|
| chat | 0.0110 (0.139) | 0.0176 (0.266) | 0.0233 (0.340) |
| Chinese, Japanese, Korean | 0.0176 (0.231) | 0.0309 (0.373) | 0.0505 (0.718) |
| code, common languages | 0.0076 (0.176) | 0.0136 (0.301) | 0.0172 (0.444) |
| code, rare languages | 0.0167 (0.341) | 0.0287 (0.669) | 0.0329 (0.596) |
| windows richest in rarely used experts | 0.0129 (0.182) | 0.0239 (0.352) | 0.0311 (0.435) |
| degenerate (random tokens, shuffled, topic switches) | 0.0401 (0.274) | 0.0574 (0.410) | 0.0670 (0.531) |
| other Latin-script languages | 0.0188 (0.238) | 0.0312 (0.391) | 0.0411 (0.499) |
| math and science | 0.0162 (0.314) | 0.0226 (0.513) | 0.0304 (0.466) |
| ordinary text, every window different | 0.0194 (0.247) | 0.0357 (0.515) | 0.0424 (0.645) |
| other scripts (Arabic, Cyrillic, Indic, ...) | 0.0152 (0.186) | 0.0257 (0.383) | 0.0338 (0.419) |
| structured | 0.0080 (0.123) | 0.0145 (0.161) | 0.0143 (0.191) |
| all | 0.0168 (0.225) | 0.0279 (0.400) | 0.0348 (0.498) |

Decode, tokens per second with 8 conversations of one kind at once (each continues its own window):

| kind of text | `exact` 1.7 | `lossy-fast` | `wavefront-fast` |
|---|---|---|---|
| chat | 665 | 770 | 780 |
| Chinese, Japanese, Korean | 754 | 922 | 877 |
| code, common languages | 882 | 1,026 | 1,030 |
| code, rare languages | 873 | 1,007 | 1,011 |
| windows richest in rarely used experts | 631 | 797 | 783 |
| degenerate | 548 | 645 | 652 |
| other Latin-script languages | 731 | 843 | 842 |
| math and science | 752 | 836 | 815 |
| ordinary text, every window different | 560 | 707 | 773 |
| other scripts | 774 | 921 | 909 |
| structured | 1,048 | 1,203 | 1,221 |

</details>

Above the noise, `lossy-fast` adds about 0.011 and `wavefront-fast` about 0.018. `wavefront-fast` costs most on
Chinese, Japanese and Korean text (+0.033): under load, the experts it cuts are the rarely used ones, and for those
languages the rarely used experts are the specialists ([docs/rare-experts.md](docs/rare-experts.md)). On speed,
`lossy-fast` is 10-26% faster than `exact` 1.7 with 8 conversations of one kind, and `wavefront-fast` runs within a
few percent of `lossy-fast`: 9% faster on ordinary text where every conversation is different, 5% slower on Chinese,
Japanese and Korean. So `wavefront-fast` pays only with many unrelated conversations, and `lossy-fast` is the better
lossy choice everywhere else. Two variants tested the same way were not adopted: `wavefront-fast` with a 2% cap on cut
picks instead of 4% (KLD 0.031, but 7% slower on ordinary text, its one strength), and computing a missed expert one
sublayer late instead of cutting it (`deferred-fast`: KLD 0.035 at `lossy-fast`'s speed).

### Answer quality on `exact`

On the GB300 alone. GSM8K in the 1.12 release check on the 1214 release; the other rows on the 1017 release (GPQA and
tool-eval-bench through the lil-bench client on 1.4, lil-bench's `estonia` and `hotel-lights` task profiles on 1.6):

| test | result |
|---|---|
| GPQA Diamond (198 graduate-level science questions, temperature 0, reasoning effort high, up to 262K output tokens) | 1017: 90.4% (179/198; 95% interval 85.5-93.8%): physics 96.5%, chemistry 86.0%, biology 84.2%. 3 answers still ran out of tokens while reasoning and count as wrong. `lossy-fast` scored 92.4% (183/198) in 1.1: four questions apart is within run-to-run noise |
| [tool-eval-bench](https://github.com/SeraphimSerapis/tool-eval-bench) (commit 570951a, community leaderboard settings, Hard Mode on) | 1017: 89/100 (164/184 points; 78 of 92 scenarios pass): Hard Mode 76%, safety and boundaries 85%, deployability 88 (median turn 0.9 s); 3 safety warnings (TC-74, TC-89, TC-92). `lossy-fast` scored 91/100 in 1.0: the engine is not bit-reproducible run to run, so a couple of points either way are noise |
| GSM8K (200 questions, dsv41's checker) | 1214, 1.12: 193/200 at temperature 1, 193/200 greedy (on 1017: 1.9 195/200 at temperature 1, 193/200 greedy; 1.8 194/200, 194/200; 1.5 196/200, 194/200) |
| lil-bench `estonia` (a 134,187-token packet of documents with planted decoys; name the country a vendor is in; 30 samples, 30 at once, temperature 1) | 30/30, none fell for a decoy; median answer 1,234 tokens |
| lil-bench `hotel-lights` (a short numeric reasoning puzzle; 30 samples, 30 at once, temperature 1) | 30/30; median answer 14,882 tokens |

`lossy-fast` and `wavefront-fast` also answered all 30 `estonia` and all 30 `hotel-lights` samples correctly. These two
tests were run once, on 1.6 (1017); they are not repeated for every release.

Release checks on `exact` 1.12 (the 1214 release; dsv41's set, GB300 alone): the same prompts alone and among others
96/96 and 192/192, and 24/24 right after a 975K-token prompt; 16 long prompts at once, 16 correct; 6 simulated coding
agents for 5 minutes, 428 turns with no error, hang or broken output; a hidden fact found at 129K / 511K / 975K tokens,
6 of 6; GSM8K above. Questions 6/6, tool calls 2/2 and request options 25/25 ran on the same code in the first boot
on 1214 (only comments and documents changed after it). `lossy-fast` and `wavefront-fast` differ from `exact` only in
their lossy options; each was started and answered the question set. 1.12's checks ran on 1214; 1017 runs as in 1.11
(its tokenizing is identical, tested on CPU). Message text that contains the literal image token `<｜deepseek_image｜>`
gets HTTP 400 (dsv41 1.11's rule, kept by DeepSeek's 1214 encoder), so the agent stress run counts such requests as
refused, not as failures: in the 1.12 run one request was refused this way, a tool result holding one of dsv41's source
files, which spells the token.

## Running it

```
cd engine
MODEL=/path/to/DeepSeek-V4.1-Flash-1214 DSV41=/path/to/dsv41/engine ./derpseek.sh up [exact|lossy-fast|lossy-fast-prefill|wavefront-fast]
./derpseek.sh status | logs | down
```

With no profile named, `up` starts `exact`. The server listens on port 8112 with an OpenAI-compatible API. It answers
to the model names `deepseek-v4.1-flash` (the default, which it reports back), `deepseek`, `DeepSeek-V4.1-Flash`,
`derpseek` and `deepseek-v4.1-flash-1214` (`-1017` with the older release); a client can use any of them, and the last
one says which release is loaded:

```
curl -s http://127.0.0.1:8112/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "derpseek", "messages": [{"role": "user", "content": "Hello!"}]}'
```

Needs: a [dsv41](https://github.com/chronarion/dsv41) checkout, 1.12 or later, with its runtime built (`./build.sh` once
there; 1.12 was tested with dsv41 1.12), Docker with the GB300's NVIDIA CDI device, the
`vllm/vllm-openai:v0.32.0-aarch64` image, and about 350 GB of free CPU memory (the Engram tables and the CPU copies of
the experts are pinned).

Both releases of the model work. The launcher tells them apart from the checkpoint's files with dsv41's
`checkpoint.sh` (`CHECKPOINT=1214` or `1017` sets it by hand) and follows the release: with 1214, its model card's
sampling defaults (temperature 1.0, top_p 1.0) and DeepSeek's 1214 way of turning a chat into tokens (text that spells
a special token stays plain text); with 1017, everything as in 1.11. The rowmaps are the same for both: on 1214's
routing, 1.11's maps keep as many picks in GPU memory as maps rebuilt from 1214's own routing (59.2% against 58.3% of
picks on fixed rows, 92.7% for both with the cache rows, on text the maps were not built from). See dsv41's README for
the details. 1.12's checks ran on 1214; 1017 runs as in 1.11 (its tokenizing is identical, tested on CPU).

Profiles live in `engine/profiles/`; `DERPSEEK_*` and `DSV41_*` variables set in the environment override them
(`DERPSEEK_STAGE=0` turns prompt staging off and gives its 2.4 GB back to the KV cache; `DERPSEEK_SF6=0` runs `exact`
with 1.8's uncoded scale factors and its rowmap). Old profile names still work:
`exact-fast` and `exact-fast-kv` (before 1.4) start `lossy-fast`, `skip-fast` (before 1.6) starts `wavefront-fast`.

<details>
<summary>What is in this repository</summary>

| path | what it is |
|---|---|
| `engine/derpseek.sh` | the launcher |
| `engine/profiles/` | the profiles above |
| `engine/rowmaps/` | which experts each layer keeps in GPU memory (`exact-splitA-varied-sf6-s183-mm.json`, `exact`'s default since 1.11 and for both releases of the model: 224 fixed + 96 cache slots in layers 0-19, 183 + 96 in layers 20-39; `exact-splitA-varied-sf6-s171-mm.json`, 1.10's: 171 + 96; `exact-splitA-varied-sf6-mm.json`, 1.9's: 168 + 96 in layers 20-39; `exact-splitA-varied-mm.json`, 1.8's, and `exact-splitA-mm.json`, the lossy profiles': 224 + 96 and 160 + 96) |
| `engine/derpseek_engine/exact.py` | the CPU-memory expert rows and their control block |
| `engine/derpseek_engine/sf6.py` | the 6-bit scale codes: encoding at load, the kernel's 6-bit tensor maps |
| `engine/derpseek_engine/residency.py` | the between-steps copier (least recently used slot out) |
| `engine/derpseek_engine/prefill.py` | prompt staging (and per-layer prompt timing for diagnosis) |
| `engine/derpseek_engine/cutk.py` | `wavefront-fast`'s cut: one small kernel between the router and the MoE kernel |
| `engine/derpseek_engine/hbm.py` | the embedding table in CPU memory (1.10) |
| `engine/derpseek_engine/draftshape.py`, `engine/overlay/w6mk/`, `engine/draft_shape/` | the draft reshape (on in `exact` with the 1017 release, whose drafter it was fitted on): the fused draft-sampling kernel with the reshape, its coefficients, the width rule fed the drafter's own confidences |
| `engine/derpseek_engine/timing.py` | GPU time of each step graph and the GPU's idle time between them, logged every 30 s |
| `engine/derpseek_engine/acc2.py`, `acc3.py` | measurement only: the drafts' exact acceptance per position, and the drafter's and the model's top candidates (profiles `acc2-exact`, `acc3-exact`) |
| `engine/overlay/megamoe_fork/` | the MoE kernel with CPU-memory rows and the separate group of cores for them |
| `tests/` | kernel tests against the all-GPU result (bit for bit, including staged prompts), the miss-cost benchmark, the copier test |
| `tools/make_rowmap.py` | builds a rowmap from routing traces |
| `tools/draft_shape/` | the prompts and fitting scripts behind the draft reshape and the drafting measurements of 1.10 |
| `docs/design.md` | the design notes and measurements |
</details>

## Upgrading from 1017

Moving an install from the 1017 release to 1.12 on 1214 takes three steps:

1. **Get the 1214 weights.** They are as large as 1017's, about 510 GB, so keep room for both during the switch, or
   delete 1017 first if you will not go back. Derpseek needs them as a directory of real files (the Hugging Face
   cache's links do not resolve inside the container): download with `--local-dir`, or make hard links from the cache,
   which take no extra space.
2. **Update dsv41 to 1.12 or later** (`git pull`, then its `./build.sh` again), **then Derpseek to 1.12** (`git pull`).
   Derpseek 1.12 refuses to start with an older dsv41.
3. **Start it with `MODEL` set to the 1214 directory.** The release is detected from the checkpoint's files;
   `CHECKPOINT=1214` or `CHECKPOINT=1017` sets it by hand.

What clients notice:

- A request that sets no temperature or top_p now gets 1.0 for both, the 1214 model card's (top_p was 0.95).
- Text in a message or tool result that spells one of the model's special tokens, such as `<think>`, stays plain
  text, as in DeepSeek's own 1214 code.
- The model list adds `deepseek-v4.1-flash-1214`; the other names still work.
- The draft reshape of 1.10 is off with 1214, since it was fitted on 1017's drafter. Only speed can change: every
  token is still checked against the model.

Nothing else needs rebuilding or clearing: the expert maps are the same for both releases, and cached prompts start
empty after any restart. To go back, start with `MODEL` set to the 1017 directory again: it runs as in 1.11, draft
reshape included, plus 1.12's tool-call parser fix.

<details><summary>Commands</summary>

```
# 1. the 1214 weights as a directory of real files (about 510 GB)
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 --local-dir /path/to/DeepSeek-V4.1-Flash-1214
#    or, if they are already in the Hugging Face cache: hard links (same filesystem, no extra space)
cp -rlL "$(hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 --quiet)" /path/to/DeepSeek-V4.1-Flash-1214

# 2. the code: dsv41 first, then Derpseek
cd /path/to/dsv41/engine && git pull && ./build.sh
cd /path/to/derpseek && git pull

# 3. start; it prints "checkpoint: DeepSeek-V4.1-Flash-1214 (...)", and the model list names the release
cd /path/to/derpseek/engine
MODEL=/path/to/DeepSeek-V4.1-Flash-1214 DSV41=/path/to/dsv41/engine ./derpseek.sh up
curl -s http://127.0.0.1:8112/v1/models

# going back
MODEL=/path/to/DeepSeek-V4.1-Flash-1017 DSV41=/path/to/dsv41/engine ./derpseek.sh up
```

</details>

## Credits

Derpseek is a new design, separate from [dsv41](https://github.com/chronarion/dsv41). It runs on top of the dsv41 engine
(its vLLM integration, whole-step CUDA graphs, kernels and speed options), and this repository carries modified copies of
three of its files:

- `engine/overlay/megamoe_fork/`: the MegaMoE kernel fork that dsv41 vendors from ds41 (Garner McCloud's
  [dgx-station-recipes](https://github.com/garnermccloud/dgx-station-recipes) DeepSeek-V4.1-Flash recipe, MIT), itself
  two headers of [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) (MIT, `LICENSE.DeepGEMM`). Derpseek adds expert rows
  read from CPU memory and a separate scheduling lane for them.
- `engine/overlay/fastpath_boundary.py`: ds41's router glue (MIT), with a path that has no second GPU.
- `engine/hook/mega_peer_hook.py`: ds41's MoE hook (MIT), which comes from original-el8's
  [dgx-station-gb300-research](https://github.com/original-el8/dgx-station-gb300-research) (Apache-2.0), with the
  CPU-memory expert rows and prompt staging.

`NOTICE` lists the licences; each carried file says at its top what was changed.

Keeping the recently used experts in GPU memory as a least-recently-used cache, with the others in CPU memory, follows
Eliseev and Mazur, [Fast Inference of Mixture-of-Experts Language Models with Offloading](https://arxiv.org/abs/2312.17238)
(2023). Copying the next layers' weights while the current layer computes (prompt staging) is the overlapped weight
loading of Sheng et al., [FlexGen: High-Throughput Generative Inference of Large Language Models with a Single
GPU](https://arxiv.org/abs/2303.06865) (2023). Letting a CPU-memory expert of little weight cost precision instead of a
wait (`wavefront-fast`) follows Tang et al., [HOBBIT: A Mixed Precision Expert Offloading System for Fast MoE
Inference](https://arxiv.org/abs/2411.01433) (2024), which replaces such cache-miss experts with low-precision copies;
`wavefront-fast` skips them for that step. From dsv41: speculative decoding follows Leviathan, Kalman and Matias,
[Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) (2022), and Chen et al.,
[Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318) (2023);
the lossy profiles' dropped expert picks, chosen per batch, follow Gupta et al., [Lynx: Enabling Efficient MoE Inference
through Dynamic Batch-Aware Expert Selection](https://arxiv.org/abs/2411.08982) (2024). dsv41 itself is built on top of
original-el8's work and on [vLLM](https://github.com/vllm-project/vllm) (Apache-2.0).

Storing the experts' scale factors in fewer bits without loss is the idea of MXFP4-CSF in Local Inference Lab's
[b12x](https://github.com/local-inference-lab/b12x/blob/2cc7f66aaef76a9c7cbb660a1efb865cf3f26c88/docs/lossless-scale-compression.md)
(Luke Alonso and Martin Vit; now part of [FlashInfer](https://github.com/flashinfer-ai/flashinfer/pull/5767)) and of
their [lossless-CSF checkpoint](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1017-lossless-CSF) of this
model: that work is the inspiration for 1.9's 6-bit scale factors. Derpseek's version is a simpler code made for this
GPU: one shared base for the whole model, moved into the scale factors on the other side of each multiplication, so
that the hardware's 6-bit copy can widen the codes and nothing decodes them in software. CSF squeezes the scale factors
much further (about 86% saved, against our 25%); ours gives that up so that decoding costs nothing. We found no earlier
public use of the hardware's unpack path for scale factors, or of moving the base to the other operand to keep a
narrow scale code exact. Related work on lossless coding of exponents and block scales: Heilper and Singer,
[Lossless Compression of Neural Network Components](https://arxiv.org/abs/2508.19263) (2025); Fan et al.,
[ZipServ](https://arxiv.org/abs/2603.17435) (2026), fixed-length base-plus-offset exponent codes decoded inside the
matrix kernel; Zhang et al., [DFloat11](https://arxiv.org/abs/2504.11651) (2025); Yang et al.,
[ECF8](https://arxiv.org/abs/2510.02676) (2025).

<details>
<summary>The 6-bit scale factors, exactly</summary>

Weight scales are stored as `scale - 96` in 6 bits (the routed experts' scales are 117..127 in the 1017 release and
116..127 in 1214), loaded with the tensor-map type `CU_TENSOR_MAP_DATA_TYPE_16U6_ALIGN16B` and widened to bytes by the
scale copy's unpack form `tcgen05.cp ... .b8x16.b6x16_p32`, which NVIDIA documents for 6-bit floating-point operands.
The 96 is added to the token scales, which leaves every block's scale product, and every output bit, unchanged
(measured on the GB300, sm_103: `tests/` with `SF6=1`). The 4-bit unpack form cannot be used: it places each value
shifted left by two bits (PTX ISA, Figure 198). Loading checks that every scale fits, and refuses a checkpoint whose
scales do not.
</details>

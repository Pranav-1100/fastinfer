# Results

All measurements used one RTX PRO 6000 Blackwell. See the [fastinfer research story](https://yajurlabs.com/research/fastinfer) for setup and methodology.

## NInfer's JSONL benchmark

Figures in parentheses use T = 0.6. Other rates are greedy. Steady decode excludes prefill and the tail. NInfer measures on the server, fastinfer measures from streamed tokens, and Perence reports the whole wave. NInfer's greedy requests applied a presence penalty of 1.5. Fastinfer sent zero. Typical run-to-run spread was 2-3%. The reported KL uses a teacher-forced pass against BF16.

| NInfer's JSONL test, 8,192 tokens per request (tok/s) | 1 user | 8 users | 16 users | 32 users |
| --- | --- | --- | --- | --- |
| fastinfer 4-bit, best all-round (run 34, KL 0.084) | 1,115 (1,055) | 4,538 (4,158) | 6,786 (6,338) | 9,420 (8,692) |
| fastinfer 4-bit, many-user tuned (runs 29, 29b and 31, KL 0.125) | 854 (824) | 3,927 (3,683) | 6,347 (6,068) | 9,240 (8,604) |
| NInfer, same GPU | 1,115 (1,011) | 4,185 (4,047) | 6,190 (5,998) | 8,715 (8,508) |
| Basalt v0.7.3, same GPU | 1,089 (1,164) | 4,176 (3,848) | 5,914 (5,205) | 7,058 (6,573) |
| fastinfer, original BF16 weights | 539 | N/A | N/A | 5,396 |
| Perence latest, same GPU (whole wave) | 850 | 1,361 | 2,702 | 3,522 |

The three runs of the best all-round setup at 16 users measured **6,786**, **6,723** and **6,743** tok/s.

Basalt v0.7.3 also measured 889 tok/s on its own one-user prompts, compared with 822 tok/s for fastinfer.

## Perence's benchmarks

| Perence's many-user test, T = 0.2, 128 tokens (tok/s) | 4 users | 8 users | 16 users | 32 users | 64 users |
| --- | --- | --- | --- | --- | --- |
| fastinfer 4-bit, best all-round (run 34) | 893 | 1,473 | 2,192 | 2,969 | 3,837 |
| fastinfer 4-bit, many-user tuned (runs 27 and 29b) | 767 | 1,289 | 1,923 | 2,820 | 4,136 |
| Perence latest, same GPU | 784 | 1,202 | 1,528 | 2,357 | 3,247 |

- Perence's one-user test measured 426 / 451 tok/s for Perence with FP8 / BF16 KV and 412-430 tok/s for fastinfer in run 30.
- The live mixed queue at 128 users measured 5,549 tok/s for fastinfer and 3,124 tok/s for Perence with its 64-slot cap, using the same weights and counting method.

## Ten mixed prompts, one user

| Setup | Greedy decode (tok/s) |
| --- | ---: |
| fastinfer 4-bit | 489.4 |
| fastinfer exact tier | 277.3 |
| Perence 4-bit | 518.8 |
| Stock vLLM | 160.2 |

The exact tier matched batch-invariant plain greedy decoding on the same kernels for every token of all 10 prompts. The original-weight setup in the JSONL table matched its BF16 control at one user and reached 5,396 tok/s at 32 users.

## What we tried next (14 to 16 Dec)

| Idea | What we measured | Decision |
| --- | --- | --- |
| Draft-width cost table, HC kernel, MoE alignment (combined) | 1 user, chat: 451.4 to 470.6 tok/s (+4.2%); prose +1.1%; 32 users +0.3% | A real gain on chat, too small to change the headline |
| Checking a tree of draft branches instead of one chain | +0.11 tokens per step on chat, +0.06 on prose, at the same verify size | Not built: about 3 to 4%, before the cost of a tree verifier |
| Retuned expert-kernel settings for 2 to 8 rows | 0.3 to 0.9% at the widths we actually use | Dropped: inside run-to-run noise |
| 8-bit hyper-connection weights (one scale per 64) | Quality unchanged, but 15 to 30% slower through our current kernel | Dropped |
| NVIDIA SoloSpec (self-drafting adapter) | No adapter exists for this model; on the closest model the paper reports 1.60x vs 1.34x for DFlash at one user | Not now: would need training, and loses on many users |
| Basalt 0.7.3, run on our GPU | Tie at 1 user; we lead by 9% at 8 users, 15% at 16 and 33% at 32 | Added to the comparison above |

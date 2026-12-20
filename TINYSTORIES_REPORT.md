# TinyStories NCM, SNCM and GPT-Neo | 20 December 2026

**Warming only the first two concept predictions improved diversity while preserving 99.25% of direct NCM’s speed.** The [Kaggle sweep](https://www.kaggle.com/code/nipung2010/tinystories-ncm-diversity) measured 2,048 passages per setting on two T4s, batch size 16.

| System | Words/s per T4 | Distinct-3 | GPT-2 PPL ↓ | Repeated pairs ↓ |
|---|---:|---:|---:|---:|
| GPT-Neo | 2,440 | 60.07% | 14.19 | 20 |
| SNCM, training sampler | 12,495 | 63.95% | 247.93 | 7,657 |
| Refined, first two at 1.25 | 10,010 | 48.59% | 15.47 | 126 |
| Direct, original | 13,837 | 40.51% | 13.91 | 221 |
| **Direct, first two at 1.00** | **13,733** | **46.11%** | **15.50** | **211** |
| Direct, all seven at 1.35 | 13,570 | 59.33% | 45.41 | 1,227 |

All direct settings use cleanup. Pairs count consecutive equal words separated by spaces or tabs. The authors’ decoder reproduced all 2,048 SNCM excerpts after whitespace trimming.

**No NCM setting reached 55% Distinct-3 with perplexity at most 16.** The best perplexity above 55% was 22.23. Real validation excerpts scored 54.81% Distinct-3. Equal-length testing confirmed the gap. Most of it came from phrases reused across stories.

Direct NCM retained a 5.63× throughput advantage over GPT-Neo with early warming. Characters still change names and roles. GPT-2 perplexity measures predictability, and model sizes and training histories differ.

[Full study](TINYSTORIES.md#temperature-sweep-results) · [Measurements](results/tinystories/diversity-v1/pooled.json) · [Random excerpts](results/tinystories/diversity-v1/random-review.json)

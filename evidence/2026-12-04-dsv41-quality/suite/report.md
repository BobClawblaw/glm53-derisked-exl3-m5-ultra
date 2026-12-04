| Check | Passed | Score | Time | Note |
|---|---:|---:|---:|---|
| drafts | 9/12 | 75.0% | 199s | drafted 37 tok/s vs undrafted 20 tok/s |
| streaming | 4/4 | 100.0% | 41s | identical |
| multiturn | 0/8 | 0.0% | 24s | recalled 0/8 facts |
| stop | 3/3 | 100.0% | 1s | 3/3 stopped before the string |
| thinking | 10/10 | 100.0% | 41s | 0 replies without reasoning_content, 0 with think tags in content |
| copy | 2/2 | 100.0% | 3s | 2/2 byte-identical |
| max-tokens | 3/3 | 100.0% | 2s | 3/3 exact |
| tools | 58/60 | 96.7% | 52s | 'Walking directions from the Louvre to No': got [('get_directions', {'destination': 'notre-dame de paris', 'mode': 'walking', 'origin': 'the louvre, paris'})] |
| json | 30/30 | 100.0% | 29s | all valid |
| ifeval | 104/150 | 69.3% | 2663s | loose 104/150, strict 96/150, 150 covered prompts |
| gsm8k | 243/250 | 97.2% | 873s | misses at [89, 93, 119, 128, 135, 184, 209] |
| mgsm | 227/240 | 94.6% | 1572s | de 29/30, es 30/30, fr 27/30, ja 29/30, zh 29/30, ru 30/30, sw 25/30, bn 28/30 |
| mmlu | 295/342 | 86.3% | 907s | 57 subjects x 6; weakest global_facts 3/6, abstract_algebra 4/6, business_ethics 4/6 |

_Note: `math500` timed out at the 14400s check limit before writing `math500.json`; all 8 preceding checks above completed._

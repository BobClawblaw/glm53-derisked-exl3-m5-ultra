| Check | Passed | Score | Time | Note |
|---|---:|---:|---:|---|
| streaming | 4/4 | 100.0% | 33s | identical |
| multiturn | 8/8 | 100.0% | 19s | recalled 8/8 facts |
| stop | 3/3 | 100.0% | 1s | 3/3 stopped before the string |
| thinking | 10/10 | 100.0% | 41s | 0 replies without reasoning_content, 0 with think tags in content |
| copy | 2/2 | 100.0% | 4s | 2/2 byte-identical |
| max-tokens | 3/3 | 100.0% | 2s | 3/3 exact |
| concurrent | 7/12 | 58.3% | 98s | 2 streams together vs alone |
| soak | 12/12 | 100.0% | 69s | 2 chats x 6 turns at once (5.2k-5.3k-token prompts): 12/12 equal to the same request alone, 0 errors, server answers after; 12/12 concurrent turns resumed a kept state |

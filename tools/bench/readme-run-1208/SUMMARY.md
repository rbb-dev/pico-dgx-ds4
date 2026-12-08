| measurement | exact | lossy-moe-reroute |
|---|---|---|
| 16 users, copies: TG while all users decode (median of 3, tok/s) | 460.2 | 552.9 |
| 16 users, copies: all tokens over the whole run (median of 3, tok/s) | 428.3 | 503.2 |
| 24 users, code: TG while all users decode (median of 3, tok/s) | 494.7 | - |
| 24 users, code: all tokens over the whole run (median of 3, tok/s) | 439.6 | - |
| 32 users, chat: TG while all users decode (median of 3, tok/s) | 365.9 | 419.3 |
| 32 users, chat: all tokens over the whole run (median of 3, tok/s) | 336.7 | 384.0 |
| 32 users, code: TG while all users decode (median of 3, tok/s) | 528.3 | 611.5 |
| 32 users, code: all tokens over the whole run (median of 3, tok/s) | 472.8 | 542.3 |
| 32 users, copies: TG while all users decode (median of 3, tok/s) | 573.6 | 668.0 |
| 32 users, copies: all tokens over the whole run (median of 3, tok/s) | 529.3 | 614.5 |
| a 200K-token cold prompt arriving beside 4 decoders | first token 43.3 s; the decoders' longest silence while answering 0.62 s; short prompts' first token 0.58 s median, 1.35 s slowest | - |
| a 900K-token cold prompt arriving beside 4 decoders | first token 129.1 s; the decoders' longest silence while answering 0.62 s; short prompts' first token 0.72 s median, 1.74 s slowest | - |
| a 200K-token cold prompt arriving beside 16 decoders (median of 3) | first token 85.4 s; the decoders' longest silence while answering 0.57 s; short prompts' first token 0.66 s median | - |
| agent edit sessions, thinking high | 121.2 tok/s, first token 0.21 s median, 325 turns, tasks passed 66/72 | - |
| agent edit sessions, thinking off | 127.6 tok/s, first token 0.20 s median, 252 turns, tasks passed 66/72 | - |

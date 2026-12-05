| measurement | exact | lossy-moe-reroute |
|---|---|---|
| one user, chat: TG (median of 27, tok/s) | 84.2 | - |
| one user, code: TG (median of 27, tok/s) | 147.6 | - |
| 12 users, code: TG while all users decode (median of 3, tok/s) | 382.3 | - |
| 12 users, code: all tokens over the whole run (median of 3, tok/s) | 340.8 | - |
| 16 users, chat: TG while all users decode (median of 3, tok/s) | 276.4 | 319.4 |
| 16 users, chat: all tokens over the whole run (median of 3, tok/s) | 252.5 | 286.5 |
| 16 users, code: TG while all users decode (median of 3, tok/s) | 418.7 | 494.2 |
| 16 users, code: all tokens over the whole run (median of 3, tok/s) | 371.1 | 435.5 |
| 16 users, copies: TG while all users decode (median of 3, tok/s) | 457.9 | 548.6 |
| 16 users, copies: all tokens over the whole run (median of 3, tok/s) | 426.2 | 503.3 |
| 24 users, code: TG while all users decode (median of 3, tok/s) | 484.6 | - |
| 24 users, code: all tokens over the whole run (median of 3, tok/s) | 435.9 | - |
| 32 users, chat: TG while all users decode (median of 3, tok/s) | 363.3 | 417.4 |
| 32 users, chat: all tokens over the whole run (median of 3, tok/s) | 334.5 | 379.3 |
| 32 users, code: TG while all users decode (median of 3, tok/s) | 480.7 | 563.7 |
| 32 users, code: all tokens over the whole run (median of 3, tok/s) | 443.5 | 515.1 |
| 32 users, copies: TG while all users decode (median of 3, tok/s) | 530.9 | 618.1 |
| 32 users, copies: all tokens over the whole run (median of 3, tok/s) | 497.9 | 576.8 |
| one cold prompt (PP) 1 (tokens: time, tok/s) | 28,497: 2.8 s, 10,203 | - |
| one cold prompt (PP) 2 (tokens: time, tok/s) | 119,380: 11.0 s, 10,893 | - |
| one cold prompt (PP) 3 (tokens: time, tok/s) | 227,857: 20.7 s, 11,021 | - |
| one cold prompt (PP) 4 (tokens: time, tok/s) | 463,938: 43.0 s, 10,788 | - |
| one cold prompt (PP) 5 (tokens: time, tok/s) | 777,827: 74.5 s, 10,447 | - |
| a 200K-token cold prompt arriving beside 4 decoders | first token 44.9 s; the decoders' longest silence while answering 0.60 s; short prompts' first token 0.55 s median, 1.48 s slowest | - |
| a 900K-token cold prompt arriving beside 4 decoders | first token 142.8 s; the decoders' longest silence while answering 0.67 s; short prompts' first token 0.75 s median, 1.76 s slowest | - |
| a 200K-token cold prompt arriving beside 16 decoders (median of 3) | first token 87.1 s; the decoders' longest silence while answering 0.63 s; short prompts' first token 0.62 s median | - |
| agent edit sessions, thinking high | 120.7 tok/s, first token 0.23 s median, 300 turns, tasks passed 66/72 | - |
| agent edit sessions, thinking off | 126.8 tok/s, first token 0.21 s median, 255 turns, tasks passed 66/72 | - |

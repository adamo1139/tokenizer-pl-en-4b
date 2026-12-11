Wyniki historyczne E-005. Główny pomiar używał okien tokenowych. W sekcji czułości 6144 B przeliczono na tokeny według średniej treningowej. Obecny eval wyznacza granice okien z rzeczywistych bajtów UTF-8.

## Rownosc bajtow: OK

## BPB per domena (srednia po ziarnach +- rozstep), wazone `publiczne-rowne`, agent osobno
| tokenizer | ziarna | steps | PL | EN | kod | math | agent | wazone |
|---|---|---|---|---|---|---|---|---|
| ania-tok64k | 3 | 2455 | 1.3816 (0.0119) | 1.4269 (0.0138) | 0.8770 (0.0140) | 1.3361 (0.0151) | 0.5770 (0.0119) | 1.2554 (0.0137) |
| ours-def128 | 3 | 2244 | 1.4067 (0.0482) | 1.4521 (0.0379) | 0.9586 (0.0666) | 1.3854 (0.0564) | 0.6425 (0.0476) | 1.3007 (0.0523) |
| ours-def64 | 3 | 2457 | 1.3814 (0.0060) | 1.4250 (0.0065) | 0.8864 (0.0078) | 1.3359 (0.0096) | 0.5869 (0.0093) | 1.2572 (0.0075) |
| ours-nosuper64 | 3 | 2748 | 1.3323 (0.0087) | 1.3690 (0.0074) | 0.8489 (0.0097) | 1.2845 (0.0091) | 0.5849 (0.0167) | 1.2087 (0.0087) |
| slayer-v8 | 3 | 2445 | 1.3628 (0.0076) | 1.4156 (0.0070) | 0.8562 (0.0082) | 1.3281 (0.0078) | 0.5571 (0.0140) | 1.2407 (0.0074) |

## Kontrasty glowne (zarejestrowane): roznica BPB a - b (ujemna = a lepszy)
- ours-def64 vs ania-tok64k: +0.0018 [+0.0010; +0.0027], (+0.14% [+0.08; +0.21]), ziarna {1: 0.0004885799958750103, 2: 0.012682414098324157, 3: -0.0077888378703663275} -> szum; rownowazne (przedzial w +-0,5%)
- ours-def64 vs slayer-v8: +0.0165 [+0.0151; +0.0178], (+1.33% [+1.21; +1.43]), ziarna {1: 0.017116166477375155, 2: 0.021918164481189713, 3: 0.010415828541081392} -> b lepszy; praktycznie istotne (>= 0,5%)
- ours-def64 vs ours-nosuper64: +0.0485 [+0.0471; +0.0497], (+4.01% [+3.90; +4.11]), ziarna {1: 0.046385724241453374, 2: 0.048559738725316264, 3: 0.05050842640027778} -> b lepszy; praktycznie istotne (>= 0,5%)

## Kontrasty informacyjne: roznica BPB a - b (ujemna = a lepszy)
- ania-tok64k vs slayer-v8: +0.0147 [+0.0131; +0.0160], (+1.18% [+1.06; +1.29]), ziarna {1: 0.016627586481500145, 2: 0.00923575038286556, 3: 0.018204666411447717} -> b lepszy; praktycznie istotne (>= 0,5%)
- ours-def128 vs ours-def64: +0.0435 [+0.0420; +0.0451], (+3.46% [+3.34; +3.58]), ziarna {1: 0.0378075406603442, 2: 0.016893140471252704, 3: 0.07593079455991353} -> b lepszy; praktycznie istotne (>= 0,5%)

## Czulosc: kontekst rowny w bajtach (eval_bytes_ctx.json), wazone BPB: glowny vs rowne bajty
- ania-tok64k: 1.2554 -> 1.2593 (ctx w tokenach 1404)
- ours-def128: 1.3007 -> 1.3052 (ctx w tokenach 1283)
- ours-def64: 1.2572 -> 1.2610 (ctx w tokenach 1405)
- ours-nosuper64: 1.2087 -> 1.2115 (ctx w tokenach 1571)
- slayer-v8: 1.2407 -> 1.2446 (ctx w tokenach 1398)
kolejnosc glowna: ['ours-nosuper64', 'slayer-v8', 'ania-tok64k', 'ours-def64', 'ours-def128'] | rowne bajty: ['ours-nosuper64', 'slayer-v8', 'ania-tok64k', 'ours-def64', 'ours-def128'] | zgodna: True

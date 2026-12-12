---
library_name: transformers
pipeline_tag: text-generation
language:
- pl
- en
---

# Dinkelwaffeln — SuperBPE, batch bajtowy, krok 867

Bazowy model językowy do porównania tokenizacji polskiego, angielskiego i kodu. Ma 63 578 624 parametry, w tym 30 024 192 poza embeddingami, słownik 65 536 tokenów i kontekst treningowy 2048 tokenów.

Po 667 aktualizacjach ze stałym tempem uczenia rozpoczęliśmy kolejny etap od końcowych wag, ze świeżymi optymalizatorami Muon i Adam. Pierwsze 30 aktualizacji liniowo zwiększało tempo uczenia do 0,001, kolejne 30 utrzymywało tę wartość, a ostatnie 140 obniżało ją zgodnie z funkcją `1 − √p` do 0,00005. Każda aktualizacja obejmowała 4 mln bajtów. W tym etapie model przeczytał dodatkowo 800 000 000 bajtów.

## Walidacja

Średnia strata w bitach na bajt (BPB) spadła z 1,2998 do **1,2309**. Polski, angielski, kod i matematyka mają po 25% wagi. Teksty agentowe oceniamy osobno. Kontekst walidacyjny miał do 1024 bajtów, a krok przesuwania okna wynosił 512 bajtów. Wyniki pochodzą z jednego ziarna. [Wyniki według domen](eval_results.json)

## Wczytanie modelu

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "RockTheBoat/dinkelwaffeln-1-64-superbpe-decay"
tokenizer = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo)
```

[Porównanie modeli i kod treningu](https://github.com/adamo1139/tokenizer-pl-en-4b)

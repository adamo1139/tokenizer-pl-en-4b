---
library_name: transformers
pipeline_tag: text-generation
language:
- pl
- en
---

# Dinkelwaffeln SuperBPE — krok 601

Bazowy model językowy do badania wpływu tokenizacji na przewidywanie tekstu. Ten wariant wykorzystuje SuperBPE ze słownikiem 65 536 tokenów. Ten punkt kontrolny można porównać z BPE po przetworzeniu dokładnie tego samego tekstu.

## Trening

Model ma 30 024 192 parametry poza embeddingami i 63 578 624 łącznie. Wykonał 601 aktualizacji po 4 000 000 bajtów, łącznie 2 404 000 000 bajtów tekstu. Kontekst treningowy wynosił 2048 tokenów. Muon aktualizował macierze bloków, a Adam wspólną macierz embeddingów oraz wagi normalizacji. Tempo uczenia było stałe i wynosiło 0,001. Trening przeprowadzono raz, z ziarnem 1.

## Wyniki walidacji

Niższa liczba bitów na bajt (BPB) oznacza lepsze przewidywanie tekstu. Kontekst miał do 1024 bajtów, a okno przesuwano co 512 bajtów, z dopasowaniem do granic tokenów.

| Domena | BPB |
|---|---:|
| Polski | 1,4151 |
| Angielski | 1,4518 |
| Kod | 1,0433 |
| Matematyka | 1,4143 |
| Tekst agentowy | 0,6769 |

Średnia z równymi wagami dla polskiego, angielskiego, kodu i matematyki wyniosła **1,3311 BPB**. Tekst agentowy oceniono osobno. [Wyniki w formacie JSON](eval_results.json)

## Wczytanie modelu

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "RockTheBoat/dinkelwaffeln-1-64-superbpe"
tokenizer = AutoTokenizer.from_pretrained(repo, subfolder="snapshots/step-601")
model = AutoModelForCausalLM.from_pretrained(repo, subfolder="snapshots/step-601")
```

[Kod i porównanie modeli](https://github.com/adamo1139/tokenizer-pl-en-4b) · [Tokenizer źródłowy](https://huggingface.co/DarioSL/aciciapla-pl-en-code-64k)

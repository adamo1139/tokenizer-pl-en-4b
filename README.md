# Tokenizery dla polsko-angielskiego modelu językowego

Jak wybór tokenizera wpływa na koszt treningu i jakość przewidywania tekstu po polsku, po angielsku oraz w kodzie? Projekt bada tokenizery dla planowanego modelu o około 4,2 mld parametrów. W eksperymencie Dinkelwaffeln wytrenowaliśmy dwa mniejsze modele o identycznej architekturze, żeby porównać BPE i SuperBPE przy słowniku 65 536 tokenów.

## Dinkelwaffeln — wyniki po obniżeniu tempa uczenia

Po 200 dodatkowych aktualizacjach BPE osiągnął najniższe BPB we wszystkich pięciu domenach. Przy jednakowym budżecie tokenowym i 801 aktualizacjach obu modeli średnie BPB wyniosło 1,2222 dla BPE i 1,2392 dla SuperBPE. Każdy wariant trenowaliśmy raz.

| Model na Hugging Face | Kroki łącznie | Średnie BPB przed ↓ | Średnie BPB po ↓ |
|---|---:|---:|---:|
| [BPE](https://huggingface.co/RockTheBoat/dinkelwaffeln-1-64k-bpe-decay) | 801 | 1,2988 | 1,2222 |
| [SuperBPE, batch bajtowy](https://huggingface.co/RockTheBoat/dinkelwaffeln-1-64-superbpe-decay) | 867 | 1,2998 | 1,2309 |
| [SuperBPE, batch tokenowy](https://huggingface.co/RockTheBoat/dinkelwaffeln-1-64-superbpe-tokenmatch-decay) | 801 | 1,3128 | 1,2392 |

| Walidacyjne BPB po obniżeniu tempa uczenia ↓ | BPE · krok 801 | SuperBPE, batch bajtowy · krok 867 | SuperBPE, batch tokenowy · krok 801 |
|---|---:|---:|---:|
| Polski | 1,3142 | 1,3218 | 1,3273 |
| Angielski | 1,3619 | 1,3744 | 1,3820 |
| Kod | 0,9099 | 0,9124 | 0,9233 |
| Matematyka | 1,3027 | 1,3152 | 1,3243 |
| Tekst agentowy (poza średnią) | 0,5970 | 0,6068 | 0,6151 |

Wszystkie trzy modele kontynuowały trening na kolejnych danych ze świeżymi optymalizatorami. Tempo uczenia rosło liniowo przez 30 kroków do 0,001, przez 30 kroków było stałe, po czym malało przez 140 kroków według funkcji `1 − √p` do 0,00005. Warianty z batchem 4 mln bajtów przeczytały dodatkowo po 800 mln bajtów. Wariant z batchem dopasowanym do liczby tokenów BPE przeczytał 889 822 682 bajty. [Skrypt treningowy](model_ab/train_decay.sh)

## Dinkelwaffeln — wyniki przed obniżeniem tempa uczenia

**Po przeczytaniu tego samego tekstu BPE osiągnął niższą stratę we wszystkich pięciu domenach.** Przy zbliżonym koszcie obliczeń średnie wyniki były bardzo bliskie. BPE uzyskał 1,2988 bitu na bajt, SuperBPE 1,2998. Największą różnicę w tym porównaniu widać w kodzie, gdzie SuperBPE uzyskał o 2,06% niższą stratę. Każdy model trenowaliśmy raz, z ziarnem 1.

| Walidacyjne BPB ↓ | BPE · krok 601 | SuperBPE · krok 601 | SuperBPE · krok 667 |
|---|---:|---:|---:|
| **Średnia PL, EN, kod, matematyka** | **1,2988** | **1,3311** | **1,2998** |
| Polski | 1,3841 | 1,4151 | 1,3875 |
| Angielski | 1,4211 | 1,4518 | 1,4323 |
| Kod | 1,0163 | 1,0433 | 0,9954 |
| Matematyka | 1,3735 | 1,4143 | 1,3842 |
| Tekst agentowy (osobno) | 0,6522 | 0,6769 | 0,6524 |

**Porównanie przy równych danych** obejmuje pierwsze dwie kolumny. Po 601 aktualizacjach oba modele przetworzyły te same 2 404 000 000 bajtów w tej samej kolejności.

**Porównanie przy zbliżonym budżecie FLOP** obejmuje pierwszą i ostatnią kolumnę. SuperBPE potrzebował 667 aktualizacji i 2 668 000 000 bajtów, żeby osiągnąć zbliżoną liczbę pozycji tokenowych przetworzonych przez model. Po dopełnieniu sekwencji BPE przetworzył 615 729 152 pozycje, a SuperBPE 615 714 816. Oszacowanie obejmuje propagację w przód i wstecz. [Metoda obliczeń](docs/e005-plan-modele.md)

### Przebieg treningu

Oba wykresy pokazują stratę na batchach treningowych. Każdy krok odpowiada 4 mln bajtów. Punkty na końcach linii oznaczają ostatnią aktualizację każdego modelu.

![Treningowa strata BPE i SuperBPE w bitach na bajt w kolejnych krokach optymalizatora.](docs/wyniki/dinkelwaffeln/bpb.png)

Strata na bajt ma wspólną jednostkę dla obu modeli. Przy odczycie drugiego wykresu warto uwzględnić, że token BPE i token SuperBPE mogą reprezentować różną liczbę bajtów.

![Treningowa strata BPE i SuperBPE w natach na token w kolejnych krokach optymalizatora.](docs/wyniki/dinkelwaffeln/strata-token.png)

Dane źródłowe z W&B można pobrać w formacie CSV. [Bity na bajt](docs/wyniki/dinkelwaffeln/bpb.csv) · [Naty na token](docs/wyniki/dinkelwaffeln/strata-token.csv)

## Modele do pobrania

| Model lub punkt kontrolny | Tokenizer źródłowy | Zastosowanie w porównaniu |
|---|---|---|
| [Dinkelwaffeln BPE, krok 601](https://huggingface.co/RockTheBoat/dinkelwaffeln-1-64k-bpe) | [BPE 64k-ns](https://huggingface.co/DarioSL/aciciapla-pl-en-code-64k-ns) | Wspólny punkt odniesienia |
| [Dinkelwaffeln SuperBPE, krok 601](https://huggingface.co/RockTheBoat/dinkelwaffeln-1-64-superbpe/tree/main/snapshots/step-601) | [SuperBPE 64k](https://huggingface.co/DarioSL/aciciapla-pl-en-code-64k) | Równe dane |
| [Dinkelwaffeln SuperBPE, krok 667](https://huggingface.co/RockTheBoat/dinkelwaffeln-1-64-superbpe) | [SuperBPE 64k](https://huggingface.co/DarioSL/aciciapla-pl-en-code-64k) | Zbliżony koszt obliczeń |

Modele i tokenizery można wczytać przez bibliotekę Transformers. Poniższy przykład pobiera SuperBPE po 601 krokach. Aby wczytać końcowy model z kroku 667, pomiń argument `subfolder` w obu wywołaniach.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "RockTheBoat/dinkelwaffeln-1-64-superbpe"
tokenizer = AutoTokenizer.from_pretrained(repo, subfolder="snapshots/step-601")
model = AutoModelForCausalLM.from_pretrained(repo, subfolder="snapshots/step-601")
```

## Trening i pomiar

Każdy model ma 8 warstw, 8 głów uwagi, 30 024 192 parametry poza embeddingami i 63 578 624 łącznie. Kontekst treningowy ma 2048 tokenów. W wariantach z batchem bajtowym jedna aktualizacja obejmuje 4 000 000 bajtów tekstu źródłowego. Muon aktualizuje macierze bloków, a Adam wspólną macierz embeddingów oraz wagi normalizacji. W pierwszym etapie tempo uczenia wynosiło 0,001. [Konfiguracja treningu](model_ab/train_aciciapla.sh)

Na walidacji kontekst ma do 1024 **bajtów**, a krok przesuwania okna wynosi 512 bajtów. Granice okna są dopasowane do granic tokenów. Każdy token dokumentu jest oceniany raz. BPB domeny to łączna strata w bitach podzielona przez liczbę bajtów tekstu. Polski, angielski, kod i matematyka mają po 25% wagi w średniej. Wynik dla tekstów agentowych podajemy osobno. [Kod ewaluacji](model_ab/evaluate.py)

Do uruchomienia treningu potrzebne są GPU z CUDA, PyTorch z obsługą Muon, W&B, korpus i oba pliki tokenizerów. Zmienna `root` w skrypcie wskazuje katalog zawierający `corpus/` oraz `tokenizers/`. Skrypt sprawdza sumy kontrolne tokenizerów, przygotowuje dane i uruchamia modele kolejno.

```bash
bash model_ab/train_aciciapla.sh
```

## Pozostałe badania i narzędzia

Projekt obejmuje również pomiary kompresji dla różnych rozmiarów słownika, odwracalności kodowania, obsługi znaków Unicode i tokenów specjalnych. Wcześniejsze eksperymenty wraz z kryteriami oceny są opisane w dokumentacji. [Dziennik eksperymentów](docs/DZIENNIK.md) · [Wyniki porównania rodziny tokenizerów](docs/wyniki/e006-final.md) · [Progi decyzyjne](PROGI.md) · [Źródła danych](data/README.md)

Narzędzia do badania tokenizerów wymagają Pythona 3.11 lub nowszego. Aby uruchomić testy i przykład treningu małego tokenizera, wykonaj poniższe polecenia z katalogu repozytorium.

```bash
uv sync
uv run pytest -q
uv run tokenizer-train --input lekcje/tekst_przykladowy.txt --vocab-size 400 --pretokenizer llama3 --output artifacts/maly-400
```

Kod projektu jest dostępny na licencji MIT. [Treść licencji](LICENSE)

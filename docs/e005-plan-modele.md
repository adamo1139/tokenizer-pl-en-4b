# E-005: male modele rozniace sie tylko tokenizerem - plan (prerejestracja)

**Status: GOTOWE DO ZAMROZENIA (2026-12-07, wieczor; przerobione na model ok. 30M i kolejke na N kartach, sekcja 15). Start GPU wstrzymany decyzja Dario; nic nie uruchamiano na Vast.**
Zamraza koordynator (commit z data) PRZED treningiem pierwszego modelu. Zmiany wzgledem szkicu: sekcja 15.
Po zamrozeniu nie zmieniamy hipotez, reguly decyzji ani kontrastow glownych po zobaczeniu wynikow.
Kod: `model_ab/`, testy: `tests/test_model_ab.py`, smoke: `artifacts/e005-smoke/` (poza gitem; smoke z wczesniejszej, wiekszej konfiguracji, patrz sekcja 13).
Stan 2026-12-07: kod i smoke przeszly na MPS (Mac) i CPU; **nic nie uruchamiano na CUDA** (`torch.compile`,
bf16 i dobor `--micro-bs` na GPU sa nieprzetestowane; to sprawdza faza `calib`), zadna instancja GPU nie byla startowana.
Limit kosztu calosci: **30 USD (twardy)**, instancja na koncie vast Fabryki.

## 1. Pytanie i co test rozstrzyga

Kompresja (bajty na token) nie przewiduje jakosci modelu (pomiar Kacpra z zespolu: rho = 0,16). Jedyny test
jakosci to wytrenowanie kilku malych modeli, ktore roznia sie WYLACZNIE tokenizerem, i porownanie **bitow na
bajt (BPB)** na tym samym odlozonym tekscie. BPB = suma po tokenach z (-log2 p) / liczba bajtow tekstu
(`len(text.encode("utf-8"))`, po NFC). Mianownik jest bajtowy, wiec tokenizery o roznych slownikach sa
porownywalne.

**Rozstrzyga:** czy przy tym samym tekscie, tej samej architekturze i tym samym budzecie bajtow jeden
tokenizer daje nizszy BPB niz drugi na modelu rzedu 30M (cialo), czy roznica przekracza szum (ziarna, dokumenty).

**Nie rozstrzyga:**
- skali: 30M bez embeddingow (64,0M razem przy 64k) to nie 4,2B. Embeddingi to tu **52% parametrow** przy 64k i 69% przy 128k (przy 4,2B i d=3072
  ok. 4,7%, `PROGI.md`), wiec koszt duzego slownika jest w tak malym modelu mocno zawyzony wzgledem docelowego;
- zbieznosci: ok. 0,33 mld tokenow to ok. 11 tokenow na parametr ciala (Chinchilla: ok. 20), model jest
  niedouczony; ranking tokenizerow w rezimie niedouczonym moze sie roznic od rankingu w pelni wytrenowanego;
- jakosci zadan (MMLU, kod, narzedzia): BPB to model jezyka, nie zdolnosc; przewaga w BPB na kodzie nie znaczy
  poprawnego kodu;
- agenta w sensie wywolan narzedzi (patrz sekcja 4: domena agent to trajektorie SWE, jedno zrodlo);
- rozmiaru slownika w ogole (ramie 128k jest informacyjne, sekcja 9). **Ograniczenie wynikajace z 30M: przy embeddingach ok. polowy parametrow (52% przy 64k, 69% przy 128k) porownanie 64k vs 128k jest slabe (128k tylko informacyjnie, bez wnioskow o rozmiarze slownika), a uczciwe jest porownanie 64k vs 64k, bo tam macierz embeddingow jest ta sama co do rozmiaru.**

## 2. Hipotezy (dwustronne, zarejestrowane)

Wszystkie wagi: profil `publiczne-rowne` (po 25% PL / EN / kod / matematyka, srednia arytmetyczna BPB
per domena; BPB to koszt na bajt, wiec srednia wazona = koszt mieszanki). Agent raportowany osobno, poza srednia.

| id | kontrast (a vs b) | hipoteza zerowa | uwaga |
|---|---|---|---|
| K1 (glowny) | nasz kandydat 64k vs tok64k Ani | BPB rowne | kompresja tokenizerow blisko siebie (4,51 vs 4,37 B/tok mieszanki), roznica BPB moze byc mala |
| K2 (glowny) | nasz kandydat 64k vs Slayer v8 | BPB rowne | j.w. |
| K3 (glowny) | nasz kandydat 64k vs nasz wariant bez superwordow | BPB rowne | efekt superwordow: B/tok 4,51 vs 3,93 (+15%) |
| I1 (inf.) | tok64k Ani vs Slayer v8 | BPB rowne | do kontekstu, nie do reguly |
| I2 (inf.) | nasz 128k vs nasz 64k | brak roznicy | patrz sekcja 9, bez twierdzen o parytecie parametrow |

Wybieramy 3 kontrasty glowne z gory, nie wszystkie 6 par (mniej porownan = mniej falszywych alarmow).
Kierunku nie zakladamy: lepsza kompresja zmniejsza liczbe krokow predykcji, ale tokeny sa trudniejsze do
przewidzenia, wiec BPB moze wyjsc w obie strony (to jest sens tego eksperymentu).

## 3. Model (identyczny dla wszystkich tokenizerow, poza macierza embeddingow)

Llama-podobny, napisany od zera (`model_ab/model.py`): RMSNorm (przed uwaga i MLP, koncowy), RoPE (theta 10 000,
pary jako dwie polowki wektora), SwiGLU, uwaga wielogłowicowa z maska przyczynowa (`scaled_dot_product_attention`),
brak biasow, **tied embeddings**, inicjalizacja N(0; 0,02), wyjscia warstw rezydualnych skalowane 1/sqrt(2L).

| parametr | wartosc |
|---|---|
| d_model / warstwy / glowy (wymiar glowy) | 512 / 8 / 8 (64) |
| d_ff (SwiGLU, 3 macierze; 3,5 x d) | 1792 |
| kontekst treningu | 2048 tokenow (uzasadnienie nizej) |
| cialo (bez embeddingow) | **30,4 mln** |
| embeddingi 64k / 128k (tied) | 33,6 mln / 67,1 mln |
| razem 64k / 128k | **64,0 mln / 97,5 mln** |
| udzial embeddingow w parametrach | 52% (64k) / 69% (128k) |

Dobor: d=512, 8 warstw, 8 glow (wymiar glowy 64 jak dotad). Z d_ff=1408 (2,75 x d) wychodzi tylko 25,7 mln ciala, wiec d_ff=1792 (3,5 x d, jak w poprzedniej konfiguracji: ten sam stosunek MLP do uwagi), co daje 30,4 mln. Kontekst treningowy wynosi 2048 tokenow. Eval ma osobny budzet bajtowy (sekcja 5).

**Porownanie aciciapla 64k i 64k-ns.** Model ma 30 024 192 parametry poza embeddingami i 63 578 624 lacznie (d=512, 8 warstw, 8 glow, d_ff=1760). Oba modele dostaja 4 000 000 bajtow tekstu na aktualizacje
i stale LR 0,001 od pierwszego do ostatniego kroku. Muon aktualizuje macierze blokow uwagi i MLP (momentum 0,95, Nesterov,
5 iteracji Newtona–Schulza, skalowanie `match_rms_adamw`, weight decay 0,1).
Adam aktualizuje wspolne embeddingi/wejscie-wyjscie i wagi RMSNorm (bety 0,9 / 0,95,
eps 1e-8, weight decay 0). Globalny clip normy wynosi 1,0. Skrypt
`model_ab/train_aciciapla.sh` uruchamia modele kolejno na jednej karcie z ziarnem 1.

## 4. Dane: ten sam tekst, ten sam budzet bajtow, rozlaczne z tokenizerami

**Budzet: 1,5 GB tekstu na model** (po obrobce: NFC, bez napisow `<|...|>`, dokumenty 200 < znaki < 60 000), ok. 0,31-0,38 mld tokenow, 2,3-2,9 tys. krokow,
ok. 11 tokenow na parametr ciala (5 na parametr razem). Powod zmiany 2 GB -> 1,5 GB: mniejszy model i krotszy czas (decyzja Dario: mniejsze modele, wiecej kart).
**Pula kodu (sprawdzona wzgledem 25% z 1,5 GB):** wymagane 25% = **375 MB kodu na trening** (+ eval 3 MB z python/js/java, dokumenty z evalu wylaczane z treningu po sha256).
Surowa pula `the-stack-smol-xl` (8 jezykow, suma wag w `data_spec.json`) to **833 MB** JSON, wiec potrzebna jest retencja po filtrze licencji (MIT/Apache/BSD/ISC/...) i dlugosci (< 60 000 znakow) **>= ok. 45%**
(przy 2 GB bylo 60%, przy 3 GB ok. 90%, czyli niemozliwe). Spodziewana retencja to rzad 60-85% (**nie zmierzone**: niczego nie pobierano), wiec zapas ok. 1,3-1,9 x; `build_corpus` buduje kod PIERWSZY i przy niedoborze konczy sie
bledem `NIEDOBOR` zanim sciagnie PL i EN (kilka minut platnego czasu); wtedy koordynator zmniejsza mieszanke kodu albo budzet (sekcja 14, ryzyka). Rozlacznosc zrodel bez zmian (ten sam `data_spec.json`, kontrola `disjoint.py`: 0 naruszen).
Pozostale domeny przy 1,5 GB: PL 525 MB, EN 420 MB, agent 105 MB, matematyka 75 MB (pojedyncze pliki zrodlowe; wystarczalnosc agenta 105 MB z dwoch shardow SWE tez nie zmierzona, ale to mniej niz bylo przy 2 GB).

**Mieszanka (jak trening tokenizera, udzialy bajtowe):** PL 35 / EN 28 / kod 25 / agent 7 / matematyka 5.
Kazdy shard (16 MB, granice na dokumentach, ten sam dla wszystkich tokenizerow) zawiera te proporcje, wiec
dowolny prefiks shardow ma te sama mieszanke.

### 4.1 Rownosc bajtow z konstrukcji

- Korpus budujemy raz (`build_corpus.py`), potem tokenizujemy kazdym tokenizerem (`prepare_tokens.py`).
  Tokenizer nie decyduje, ktore dokumenty trafiaja do treningu.
- Ziarno wyznacza kolejnosc shardow. Krok o indeksie k pobiera bajty z przedzialu
  [k × batch, (k + 1) × batch) tego samego tekstu. Oba modele pomijaja wspolna niepelna koncowke.
- Granica batcha moze przeciac token BPE. Jego fragment kodujemy pojedynczymi tokenami
  bajtowymi z tego samego slownika. BOS i padding zajmuja 0 bajtow i sa pomijane w lossie.
  Gradient jest srednia po rzeczywistych celach batcha, rowniez przy akumulacji.
- Z korpusu 10 000 020 698 B BPE wykorzystuje 601 krokow po 4 000 000 B (2 404 000 000 B). SuperBPE wykorzystuje 667 takich krokow (2 668 000 000 B). Dla ziarna 1 zliczenie pozycji po dopelnieniu kazdego batcha do sekwencji 2048 daje odpowiednio 615 729 152 i 615 714 816 pozycji. To najblizszy pelny krok przy rownym koszcie forward/backward modelu; estymata pomija koszt aktualizacji optymalizatora i evalu.
  `results.json` zapisuje wykorzystane bajty per shard, rozmiar batcha i liczbe krokow.

### 4.2 Rozlacznosc z danymi tokenizerow (trzy warstwy, `model_ab/disjoint.py`)

Dane Ani i v8 maja wlasne manifesty. **Ania:** `Ania/tok64k/corpus/manifest.json` + `excluded.json` (sha256 pliku manifestu = `corpus_manifest_sha256` w `cleanl16_manifest.json`, a sha tokenizera = jej `tokenizer.json`; sprawdzone).
**Slayer v8** nosi wewnetrzna nazwe buildu `v9d` (sha `42fd6800...` = sha pliku `tokenizer.json` v8, sprawdzone); korpus buduje jego baza `v9base56c`, a `v8_manifest.json` ma INNY sha (`acc0b578...`, wczesniejszy build). Do kontroli podajemy WSZYSTKIE trzy (`v8_manifest`, `v9base56c_manifest`, `v9d_manifest`) plus `v8_exclude.json`. **Nasze:** `data/manifest.json`. Sprawdzamy:

1. **Plik:** zaden plik (repo, sciezka) ze specyfikacji (`model_ab/data_spec.json`) nie wystepuje w zadnym manifescie
   (113 par w manifestach; kontrola: `python -m model_ab.disjoint --spec ... --manifest ...` ze wszystkimi powyzszymi manifestami, wynik 2026-12-07: 0 naruszen).
2. **Rodzina:** aliasy tego samego tekstu sa zakazane w calosci: Wikipedia (Ania: `wikimedia/wikipedia`, my:
   dynaword/wikipedia), glaive (u wszystkich trzech, Ania uzyla calego pliku JSON), rodzina github-code
   (`github-code-clean` u Ani i v8, `codeparrot-clean-*` u nas to ten sam rodowod GitHub). Sama nazwa pliku nie wystarcza.
3. **Dokument:** `build_corpus.py` buduje eval PRZED treningiem i dedupuje po sha256 tekstu (trening nie zawiera dokumentu
   z evalu); opcja `--forbidden-hashes` odrzuca dokumenty z naszych `data/raw/*`. Dla korpusow Ani i v8 NIE mamy tekstow,
   wiec tej warstwy nie da sie na nich sprawdzic (ograniczenie, nie dowod rozlacznosci).

Dev-zestawy repo (7 plikow `data/raw/test`, `agent_dev`) NIE sa uzywane jako eval E-005: nasz kandydat byl na nich
wybierany, a Ania na swoich stroila warianty. Eval E-005 to osobne pliki (nizej), nieogladane przed pomiarem.

Zrodla wg `data_spec.json` (pliki wyczytane z listy plikow Hub 2026-12-07; **niczego nie pobierano**):

| domena | trening | eval | uwaga |
|---|---|---|---|
| PL | fineweb-2 `003_00000` (65%), finepdfs-edu `000_00005` (35%) | fineweb-2 `003_00001`, finepdfs-edu `000_00006` | bez Wikipedii i dynaword |
| EN | fineweb-edu `sample/100BT/005_00000` | `006_00000` | |
| matematyka | finemath-4plus `00040-of-00064` | `00041-of-00064` | |
| kod | the-stack-smol-xl: python, javascript, java, c, c++, c#, php, ruby | python, js, java; dokumenty wylaczone z treningu po sha256 | OTWARTE, patrz nizej |
| agent | nebius/SWE-agent-trajectories `00003`, `00004` | `00007` | OTWARTE, patrz nizej |

**Kod (otwarte):** Python z codeparrot (nasz trening i test) nalezy do rodziny github-code uzytej przez Anie i v8, wiec odpada. `the-stack-smol-xl`: Ania uzyla z niego innych jezykow
(rust, ts, go, sql, shell, kotlin, dart, dockerfile, makefile, proto, r), ale tekst pochodzi z GitHuba, wiec rozlacznosc na poziomie dokumentu wzgledem jej korpusu jest NIEZNANA.
Pule: python, js, java, c, c++, c#, php, ruby = ok. 833 MB surowego JSON; po filtrze licencji (permisywne, jak u Ani) i dlugosci zostanie mniej, a potrzeba ok. 375 MB treningu (25% z 1,5 GB) plus
eval, czyli retencja >= ok. 45%. Niedobor jest mozliwy, ale malo prawdopodobny: `build_corpus` buduje kod PIERWSZY (`pool_order`) i konczy sie bledem `NIEDOBOR` zanim zacznie sciagac PL i EN (nie placimy za strumieniowanie
duzych domen, zeby potem wpasc). Wtedy: mniejszy budzet albo inna mieszanka (decyzja Dario, mieszanka jest czescia prerejestracji). Format `data.json`
(JSONL z polami `content` i `max_stars_repo_licenses`) potwierdzony tylko z kodu Ani, bez pobierania. Eval kodu to wiele jezykow, nie sam Python (inny rozklad niz E-003).
**Agent (otwarte):** glaive, Nemotron-Agentic, SWE-Gym, Toucan, xlam, APIGen, OpenThoughts i commitpackft sa w danych Ani i/lub v8; zostaje jedno zrodlo, trajektorie SWE
(cc-by-4.0, nasz tokenizer widzial z niego tylko shard `00000`). "Agent" w E-005 znaczy zatem dlugie sesje naprawy kodu, nie wywolania narzedzi w JSON. To zaweza wnioski o domenie agent
(Slayer i Ania trenowaly na 10-11% agenta). Rewizje zbiorow w `data_spec.json` to pelne 40-znakowe sha z 2026-12-07; `build_corpus` zapisuje rozwiazane rewizje w manifescie korpusu.

### 4.3 Eval

Odlozony tekst: ok. 3 MB na domene (5 domen, ok. 15 MB), po 600-1500 dokumentow. Dokument oceniany jest
w calosci: `[BOS] + tokeny`, okna przesuwne po maksymalnie 1024 bajty kontekstu (sekcja 5). BOS (`<|bos|>`, ten sam
konwencjonalnie we wszystkich czterech tokenizerach) nie jest oceniany; pierwszy prawdziwy token jest oceniany
z samym BOS jako kontekstem. Wynik per dokument (domena, id, bajty, bity, tokeny) trafia do `per_doc.jsonl`,
co umozliwia sparowany bootstrap. Kontrole w `prepare_tokens`: `decode(encode(x)) == x` (wszystkie dokumenty evalu,
co 50. treningowy), zaden dokument nie koduje sie do tokenu specjalnego (wstrzykniecie), id w slowniku.
Tokenizery (v8, Ania, nasze) nie maja normalizera w pliku; korpus jest raz znormalizowany do NFC dla wszystkich.

## 5. Kontekst ewaluacji

Eval poczatkowy, posredni i koncowy uzywaja `--eval-ctx-bytes` (domyslnie 1024 B)
oraz `--eval-stride-bytes` (domyslnie polowa okna, 512 B). Budzet obejmuje bajty wejscia
przed przewidywanym tokenem. BOS ma dlugosc 0 B. Granice okna przypadaja na granice
tokenow. Gdy wczesniej wyczerpie sie pojemnosc modelu, okno jest krotsze.
Kazdy token tekstu jest oceniany raz. Dlugosci bierzemy ze slownika ByteLevel,
a ich sume sprawdzamy wzgledem rozmiaru dokumentu UTF-8. Dla starszych danych
ponowne uruchomienie `model_ab.prepare_tokens` dodaje tabele `token_bytes.npy`.
Zapisane wagi mozna ocenic poleceniem `model_ab.eval_bytes_ctx`.

## 6. Ziarna, statystyka, regula decyzji

- **3 ziarna na tokenizer** (ziarno 0 zarezerwowane dla pilota LR, poza macierza) (te same ziarna 1, 2, 3 dla wszystkich, wiec porownania sa sparowane). Ziarno zmienia
  inicjalizacje i kolejnosc shardow, nie zestaw tekstu. 3 ziarna daja tylko przyblizony rozrzut; nie udajemy,
  ze to wystarczy do estymaty wariancji.
- Przedzial roznicy: bootstrap sparowany po dokumentach (2000 losowan, ziarno 20261207), te same dokumenty dla obu modeli,
  losowanie osobno w kazdej domenie, wagi stale, roznica uśredniona po ziarnach (`analyze.py`).
- **Regula (propozycja do zamrozenia):** roznica BPB (a - b) jest "rzeczywista" tylko gdy (i) przedzial 95% nie obejmuje 0
  ORAZ (ii) roznica ma ten sam znak w KAZDYM z 3 ziaren. Inaczej "szum". Przedzial obejmujacy 0 to szum, nie "brak
  roznicy". Dodatkowo raportujemy, czy roznica przekracza prog istotnosci praktycznej **0,5% sredniego BPB** (propozycja;
  mniejsze roznice nazywamy "mierzalne, ale praktycznie pomijalne"); przedzial calkowicie w +-0,5% to "rownowazne" (zaimplementowane w `analyze.py`: pole `practical`; skala = wazone BPB tokenizera b).
- Wynik pokazujemy per domena (czy zysk nie jest kosztem innej) i z krokami/FLOPs per tokenizer.
- Wniosek o rozmiarze slownika dla 4,2B NIE wynika z tego testu bez dodatkowego zalozenia o przenoszeniu skali.

## 7. Szacunek obliczen (`python -m model_ab.estimate --budget-gb 1.5`)

B/tok mieszanki to srednia harmoniczna z B/tok per domena (pomiar 2026-12-07 na zestawach testowych repo):
nasz def64 4,514; nasz bez superwordow 3,925 (nowy `nosuper1g64` ma o 0,1-0,3% wiecej B/tok niz stary `nosuper64`, wiec te same liczby); Ania tok64k 4,365; v8 4,388; nasz def128 4,913.
FLOPs trening na token: 6 x (cialo + macierz wyjsciowa) + 12 x L x d x ctx (uwaga, bez korekty na maske):
**N razem** (z embeddingami; logity liczymy, bo tied macierz jest mnozona na wyjsciu) = 64,0 mln -> 384 mln FLOPs/token;
**N bez embeddingow** = 30,4 mln -> 183 mln FLOPs/token; uwaga 101 mln. Logity to 52% 6N, ok. 41% calosci FLOPs. **128k kosztuje 1,42 x wiecej FLOPs na token niz 64k.**

| tokenizer | tokeny (1,5 GB) | kroki (131k tok) | FLOPs/przebieg (razem + uwaga) | 6 x N_cialo x tok | 6 x N_razem x tok |
|---|---:|---:|---:|---:|---:|
| nasz def64 | 0,332 mld | 2 535 | 1,61e17 | 6,1e16 | 1,28e17 |
| nasz bez superwordow | 0,382 mld | 2 916 | 1,85e17 | 7,0e16 | 1,47e17 |
| Ania tok64k | 0,344 mld | 2 622 | 1,67e17 | 6,3e16 | 1,32e17 |
| Slayer v8 | 0,342 mld | 2 608 | 1,66e17 | 6,2e16 | 1,31e17 |
| nasz def128 (ramie inf.) | 0,305 mld | 2 330 | 2,09e17 | 5,6e16 | 1,79e17 |

**Macierz 4 tokenizery x 3 ziarna: 2,04e18 FLOPs; z ramieniem 128k x 3: 2,66e18** (przy 2 GB i modelu 103M bylo 4,5e18 / 5,8e18).
Czas jednego przebiegu 64k przy zalozeniu M1 (MFU 0,30, `estimate.py`): A100 PCIe ok. 0,50 h + 0,06 h kompilacji i ewaluacji (ok. 190 tys. tok/s na karte), RTX 4090 ok. 0,95 h, RTX 5090 ok. 0,75 h. **Przepustowosc nie zmierzona: sprawdza `calib` na jednej karcie.**
Kolejka (sekcja 10) jest szeregowana w kolejnosci seed-major na pierwszej wolnej karcie; `budget.queue_schedule` liczy dokladnie ten sam algorytm, wiec prognoza kosztu zgadza sie z dzialaniem skryptu.

## 8. Wybor GPU: tylko odczyt cen (zadnej instancji nie startowano)

**Odczyt 2026-12-07 18:46-18:54 CET; ceny zmieniaja sie w ciagu minut (miedzy dwoma odczytami w odstepie 8 min zniknela oferta 4x RTX 4090 Michigan), wiec agent sprawdza oferte jeszcze raz tuz przed startem.**
Odczyt CLI `vastai search offers ... --raw --storage 80` kluczem konta Fabryki podanym jawnie `--api-key` (nie prywatnym). Filtry: `reliability>=0.98 disk_space>=150 inet_down>=500 cuda_vers>=12.8 rentable=true verified=true`, po klasie GPU
(A100 PCIe/SXM4, H100 SXM/NVL, RTX 4090/5090) i liczbie kart (2, 4, 6, 8), hosty z Chin odrzucone w `estimate.py`. `dph_total` z `--storage 80` zawiera dysk 80 GB, wiec **$/h calej instancji = `dph_total`**.
Oferty 6-kartowe nie istnialy. Dane surowe: `artifacts/e005-launch/offers_20261207_1846.json` (poza gitem); tabela: `python -m model_ab.estimate --offers <plik> --min-gpus 4`.
**Saldo konta Fabryki: kredyt 28,14 USD** (18:54), 27,23 USD (19:08), **wspolny z dwiema cudzymi instancjami: 8x RTX 4090 `tokab-30m` 3,042 USD/h + 1x RTX 5090 0,667 USD/h = 3,71 USD/h lacznie** (kredyt spada o ok. 15 USD w czasie naszych 4 h, jesli je zostawic; straznik liczy tylko nasz koszt).

Modele przepustowosci (nie wiemy, ktory jest blizej prawdy): **M1** szczyt bf16 producenta x MFU (A100/4090/5090 0,30, H100 0,25), **M2** proporcjonalnie do `dlperf` Vast (kotwica A100). Kolejka 12 przebiegow + 3 x 128k na N kartach,
koszt = (1,0 h startu i danych + pilot LR + kolejka + 0,15 h pakowania) x $/h calej instancji x **1,15 bufora**; start = boot, zaleznosci, korpus, tokenizacja (**nie zmierzone**; kalibracja idzie rownolegle, wiec jej nie dolicza).

| oferta (GPU x n, id, region) | $/h | niezaw. | siec Mb/s | CPU rdz. / RAM GB | wall z 128k (h) M1 / M2 | koszt calosci z 128k M1 / M2 | MFU x0,7 (M1) | koszt bez 128k (M1) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **A100 PCIe x4, 61320773, Estonia** | 2,45 | 0,998 | 8 416 | 32 / 193 | 3,9 / 5,0 | **$11,0 / $14,1** | $13,8 | $9,5 |
| A100 PCIe x4, 54822824, Japonia (zapasowa) | 2,60 | 0,995 | 5 532 | 64 / 1 026 | 3,9 / 4,5 | $11,6 / $13,4 | $14,6 | $10,1 |
| RTX 5090 x4, 59989322, Kalifornia | 1,94 | 0,989 | 949 | 128 / 161 | 5,0 / 4,7 | $11,2 / $10,4 | $14,6 | $9,6 |
| RTX 4090 x4, 51746793, Tajwan | 1,77 | 0,997 | 770 | 72 / 387 | 6,0 / 5,4 | $12,2 / $11,0 | $16,1 | $10,4 |
| A100 PCIe x8, 61320774, Estonia | 4,80 | 0,997 | 8 416 | 64 / 387 | 2,6 / 4,0 | $14,6 / $22,2 | $17,6 | $13,9 |
| RTX 4090 x8, 63882744, Kalifornia | 3,54 | 0,990 | 782 | 80 / 516 | 3,8 / 4,3 | $15,5 / $17,4 | $19,7 | $14,5 |
| RTX 5090 x8, 61275896, W. Brytania | 5,48 | 0,992 | 775 | 256 / 516 | 3,3 / 3,2 | $20,6 / $20,0 | $25,8 | $19,4 |
| A100 PCIe x2, 48181982, Teksas (odniesienie) | 1,10 | 0,993 | 671 | 21 / 172 | 5,8 / 6,1 | $7,3 / $7,6 | $9,5 | $5,9 |

H100 (jedyne oferty: 4x SXM Korea 13,36 USD/h, 4x NVL Nebraska 13,01 USD/h): wall 2,4-2,6 h, ale $37-39 (M2 $33-36), ponad limit 30 USD, odrzucone. A100 SXM4: 4x od 6,45 USD/h ($29), 8x Quebec 5,35 USD/h (2,6 / 3,4 h, $16 / $21), bez zysku wzgledem PCIe.
**Dlaczego 4 karty, a nie 8:** 12 przebiegow na 4 kartach to dokladnie 3 fale (wykorzystanie 92%), na 8 kartach 2 fale z 4 kartami pustymi w drugiej (73%): drugie 4 karty skracaja wall o ok. 1,3 h za ok. 3-4 USD wiecej, a ramie 128k (1,42 x dluzsze) wydluza ogon. 2 karty sa najtansze ($7,3), ale 5,8 h.
Dla RTX M1 i M2 rozjezdzaja sie (benchmark `dlperf` niewiarygodny), dlatego rekomendacja jest A100.

**Wybor: szybciej czy taniej (decyzja koordynatora/Dario).** Wg samego czasu najszybsze w limicie jest **8x A100 Estonia 61320774: 2,6 h (M1) i $14,6**, ale M2 daje 4,0 h i $22,2, wykorzystanie kart tylko 73%; **4x A100 Estonia: 3,9 h i $11** (M2: 5,0 h, $14), wykorzystanie 92%. Roznica: ok. 1,3 h za ok. $3,6 wiecej (M1).
**Wiazaca jest nie granica 30 USD, tylko zapas kredytu: kredyt / ($/h naszej instancji + 3,71 USD/h cudzych)**, przy kredycie 27,23 USD (19:08): 4x A100 (2,45 USD/h) = 4,4 h zapasu wobec 3,9 h (M1) / 5,0 h (M2) planu; 8x A100 (4,80 USD/h) = 3,2 h wobec 2,6 / 4,0 h; 4x RTX 5090 (1,94) = 4,8 h wobec 5,0 / 4,7 h.
Przy zatrzymaniu cudzych instancji zapas to 11,1 h (4x A100) i 5,7 h (8x A100), wiec **bez wylaczenia cudzych instancji zadna opcja nie ma bezpiecznego marginesu przy wariancie M2**. Cudzych instancji agent nie rusza.

**Rekomendacja (kompromis koszt / czas / wykorzystanie kart; wariant szybszy 61320774, wyzej): oferta 61320773 (4x A100 PCIe 40 GB, Estonia, 2,45 USD/h z dyskiem 80 GB, niezawodnosc 0,998, CUDA max 13.2, sterownik 595.91, siec 8,4 Gb/s, 32 rdz. CPU, 193 GB RAM).** Szacunek: **ok. 3,9 h zegarowo, ok. 11 USD** (M2: 5,0 h, 14 USD; MFU x0,7: 4,9 h, 13,8 USD); przy limicie 30 USD zapas ok. 16 USD, ale **kredyt (28,14 USD) dzielimy z cudzymi instancjami, ktore pala 3,71 USD/h** (patrz ryzyka).
Zapasowa: 54822824 (4x A100 PCIe, Japonia, 2,60 USD/h, 64 rdz., 1 TB RAM): ok. 4 h, 11,6 USD. Tansza alternatywa o mniej pewnej przepustowosci: 4x RTX 5090 Kalifornia 59989322 (1,94 USD/h, 5 h, ok. 11 USD).
Rozstrzygniecie: **calib na karcie 0 (ok. 5 min, rownolegle z danymi)** i brama kosztu: jesli prognoza przekracza limit, instancje niszczymy i bierzemy inna.

## 9. Opcjonalnie 128k (ramie informacyjne)

Wiekszy slownik oznacza wieksza macierz embeddingow (tu 67,1 mln wobec 33,6 mln; razem 97,5 mln wobec 64,0 mln; embeddingi to 69% parametrow, wobec 52% przy 64k). **Nie wyrownujemy
parametrow** i nie twierdzimy parytetu: wyrownanie przez zmniejszenie d_model albo warstw zmieniloby tez cialo modelu i rozmylo
izolacje czynnika "tokenizer". **Ograniczenie przy 30M: ramie 128k jest tylko informacyjne** (przy takim udziale embeddingow model 128k to w wiekszosci tablica slow, a nie wiekszy model; porownanie 64k vs 128k jest slabe i nie wolno z niego wyciagac wnioskow o rozmiarze slownika dla 4,2B).
Uczciwe jest porownanie 64k vs 64k (K1-K3, I1). Raportujemy: BPB per domena, FLOPs na bajt (128k: 1,42 x FLOPs na token, ale mniej tokenow, razem ok. 1,30 x FLOPs na bajt), parametry razem i bez embeddingow.
Odpowiedz na "czy 128k sie oplaca" daje regula z `PROGI.md` (koszt na bajt), a E-005 dodaje tylko ramie jakosci przy niewyrownanym koszcie. Koszt ramienia (3 przebiegi): ok. +$1,5 i ok. +0,5 h wall.
**Domyslnie wlaczone jako ostatnie w kolejce** (tokenizer `ours-def128` = `def128_1g`, ten sam przepis 1 GB); straznik kosztu rezygnuje z niego pierwszy (plik `SKIP_EXTRA`).

## 10. Harmonogram i etapy (kolejnosc: kazdy ukonczony etap daje wynik)

Zasada: **jeden przebieg na karte**, kolejka zadan na N kartach (N z `nvidia-smi`); zadne dwa przebiegi nie dziela karty, karty nie komunikuja sie (brak DDP, zadnego NCCL).

1. **Zamrozenie** tego pliku (hipotezy, kontrasty, regula, regula doboru LR, budzet, zrodla, mieszanka) i commit z data.
2. **Start** (`start_remote.sh <ID> <USD/h> all`): `calib` na **karcie 0** (ok. 5 min: CUDA, bf16, `torch.compile`, dobor micro-bs bez OOM `32,16,8,4`, tok/s dla 64k i 128k, prognoza kolejki; `calib64.json`, `calib128.json`, `CALIB_DONE`)
   **rownolegle z fazą `data`** na CPU: kontrola rozlacznosci (`disjoint.py`), budowa korpusu 1,5 GB (kod pierwszy), tokenizacja 5 tokenizerow naraz, rownosc bajtow. Karty 1..N-1 czekaja na dane (to praca CPU i sieci, nie GPU). Gdy calib sie nie powiedzie, `all` konczy sie PRZED platna macierza (faza failed).
3. **Brama kosztu** (faza `gate`, `status.py --once`): projekcja = symulacja kolejki z zmierzonym tok/s; projekcja > 97% limitu = `SKIP_EXTRA` (bez 128k), a gdy dalej za duzo `STOP` (nie startuje pilota ani macierzy).
4. **Pilot LR** (tylko gdy tani: `E005_PILOT=auto` = od 3 kart; 6 zadan po 1/4 przebiegu w ceil(6/N) falach; przy 4 kartach ok. +0,4 h i ok. +$1): 2 tokenizery (nasz `ours-def64` i Ania) x LR {5e-4, 1e-3, 2e-3}, ziarno 0, 1/4 shardow (ok. 0,4 GB), poza macierza. Regula doboru w sekcji 3; `E005_PILOT=0` = stale 1e-3. Przy 1-2 kartach pilot jest pomijany (LR 1e-3).
5. **Kolejka przebiegow** seed-major: ziarno 1 dla 4 tokenizerow, ziarno 2, ziarno 3, na koncu **128k x 3** (jesli straznik nie zrezygnuje); kazda wolna karta bierze nastepne zadanie (`mkdir` jako atomowa blokada). Wznawialne (`ckpt.pt` co 500 krokow, `DONE`).
   Przy 4 kartach: 3 fale po 4 przebiegi 64k + 128k na 3 kartach. Po ziarnie 1 jest juz pelny wynik sparowany dla kazdego kontrastu.
6. **Analiza** (`analyze.py`), paczka wynikow, odbior (pull po `RESULTS_ACK` albo push), zniszczenie instancji (decyzja koordynatora; samozniszczenie domyslnie WYLACZONE).
Tokenizery: `ours-def64` w paczce = **przepis `data1g64`** (domyslny przepis na 1 GB danych, przyjety regula E-004; nazwa `def64` zostaje w `analyze.py` dla zgodnosci), `ania-tok64k`, `slayer-v8`, `ours-nosuper64`
(**= `nosuper1g64`, wytrenowany na tym samym 1 GB danych co kandydat**: `artifacts/e004/nosuper1g64/`, przepis jak `variants.sh` nosuper64 z wejsciem `train-2-1000-agent`; trener odtwarza stary `nosuper64` bit w bit (sha `83010fda...` z probki 300 MB), wiec ta sama wersja kodu; bramki twarde przechodza, uruchomione na NIEZACOMMITOWANYM kodzie `gates.py` z E-006),
`ours-def128` = `def128_1g`. Paczka: `model_ab/pack_launch.sh` -> `artifacts/e005-launch/` (sha256 w `SHA256SUMS`).
**Wymiana kandydata 64k po E-006 (jeden plik):** `OURS64=<sciezka>/tokenizer.json model_ab/pack_launch.sh` (podmienia tylko `tokenizers/ours-def64.json`, przelicza `SHA256SUMS` i `bundle.tgz`; nic wiecej nie zmienia sie w kodzie ani w specyfikacji, bo wszystkie przebiegi czytaja
tokenizer z `tokenizers/<nazwa>.json`). Jesli paczka jest juz na podzie: `E005_REUPLOAD=1 model_ab/start_remote.sh ...` (nadpisuje paczke; przed startem `all`, nie w trakcie). Slownik powinien miec 65 536 pozycji (inny rozmiar zmienia macierz embeddingow, wiec parametry i porownywalnosc) i token `<|bos|>` (inaczej `prepare_tokens` przerwie). Zmiana ma wplyw na `BPT["ours-def64"]` w `estimate.py` tylko dla prognoz (nie dla przebiegow).

## 11. Samozniszczenie instancji (mechanizm, bez klucza w plikach)

Zrodlo: dokumentacja Vast (`docs.vast.ai/guides/instances/docker-environment`): w kontenerze istnieja `CONTAINER_ID` i `CONTAINER_API_KEY` (klucz instancyjny), `vastai destroy instance $CONTAINER_ID`.
`run_all.sh` (faza `deliver`): po spakowaniu wynikow (`e005-wyniki.tgz` bez wag) liczy sha256; **push** (`E005_DEST`) albo **pull** (czeka do `E005_ACK_TIMEOUT_MIN`=120 na `RESULTS_ACK`);
`E005_SELF_DESTRUCT=1` + potwierdzony odbior = `vastai destroy`, brak potwierdzenia = tylko `stop` (nadal nalicza za dysk), nigdy destroy bez odbioru; preflight przy `SELF_DESTRUCT=1`;
oczekiwanie na ACK jest platne (120 min = ok. 4,9 USD przy 4x A100 po 2,45 USD/h). **Domyslnie WYLACZONE** (`start_remote.sh` ustawia `E005_SELF_DESTRUCT=0`); decyzje o zniszczeniu podejmuje koordynator po odbiorze.

## 12. Etykieta instancji, komenda startu, sekwencja (NIE uruchamiac bez decyzji Dario)

Etykieta: `Dario | s-4b9d487a | tokenizer E-005 male modele 30M | 2026-12-07` (data startu do potwierdzenia; przy innej zmien ostatni czlon).
Klucz SSH poda: konto Fabryki ma zarejestrowany `vast-pod-fabryka` (id 1996940, ssh-ed25519, koncowka `...rSyV39vf6DAL`, odcisk `SHA256:P+gu/wBd+EbMp7SIhWr3BMzNvIEhtPmkA+9pk1jVexQ`), zgodny z `~/.config/vast_pod_fabryka.pub`; Vast dodaje klucze konta do nowych instancji.

```bash
# 0. przed startem (zasada: agent sprawdza przy starcie): saldo, cudze instancje, czy oferta 61320773 jest nadal dostepna i jej cena
KEY=$(cat ~/.config/vast_ai_fabryka.key)
vastai show user --api-key "$KEY" --raw | python3 -c "import json,sys;print('kredyt', json.load(sys.stdin)['credit'])"
vastai show instances --api-key "$KEY" --raw | python3 -c "import json,sys;d=json.load(sys.stdin);print('cudze/istniejace instancje, suma \$/h:', round(sum(i['dph_total'] for i in d),2))"   # kredyt jest WSPOLNY
vastai search offers "reliability>=0.98 disk_space>=150 inet_down>=500 cuda_vers>=12.8 rentable=true verified=true gpu_name=A100_PCIE num_gpus=4" -o dph_total --storage 80 --api-key "$KEY"   # 61320773 na liscie, ok. 2,45 \$/h
# 1. utworzenie (koszt zaczyna sie tu)
vastai create instance 61320773 --api-key "$KEY" --image pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel --disk 80 --ssh --direct --cancel-unavail \
  --label "Dario | s-4b9d487a | tokenizer E-005 male modele 30M | 2026-12-07" \
  --onstart-cmd 'apt-get update -qq && apt-get install -y -qq tmux rsync; mkdir -p /workspace/e005; touch /workspace/e005/ONSTART_DONE'
# 2. po ~2 min (status running; ID z wyniku) pobierz $/h CALEJ instancji i wystartuj wszystko jednym poleceniem (calib na karcie 0 idzie rownolegle z danymi):
USDH=$(vastai show instance <ID> --api-key "$KEY" --raw | python3 -c "import json,sys;print(round(json.load(sys.stdin)['dph_total'],4))")
model_ab/pack_launch.sh                       # jesli kod albo tokenizer sie zmienil po ostatnim pakowaniu (ew. OURS64=... po E-006)
model_ab/start_remote.sh <ID> $USDH all       # 4. argument = limit kosztu (domyslnie 30); przy zywych cudzych instancjach rozwaz nizszy, patrz ryzyka
# 3. kontrola i straznik na Macu (osobna konsola):
model_ab/watch.sh <ID> 30 $USDH               # co 15 min; konczy sie kodem != 0 przy kazdym z warunkow z sekcji 14
```
Sekwencja po starcie (czasy orientacyjne, zegarowo od startu instancji):
1. **+6-8 min** `model_ab/peek.sh <ID>`: tabela kart; `calib64.json` i `calib128.json` w logu (tok/s na karte, micro-bs, pamiec). Oczekiwane (M1): A100 ok. 190 tys. tok/s; ponizej ok. 100 tys. = prognoza kolejki ponad 5 h, wtedy decyzja koordynatora (zniszczyc/zostawic).
2. **+15-50 min** faza `data`: peek co kilka minut; `NIEDOBOR` kodu widac w pierwszych minutach (kod buduje sie pierwszy).
3. **po danych** faza `gate`: w `status.json` `usd_projected_total` i `guard`; `SKIP_EXTRA`/`STOP` = brama zadzialala.
4. **pilot** (ok. 0,4 h), potem **kolejka**: peek pokazuje 4 karty z przebiegami; `watch.sh` w tle.
5. faza `done`: pobranie `e005-wyniki.tgz` (scp), sprawdzenie sha256, `touch /workspace/e005/RESULTS_ACK`, potem decyzja koordynatora o `vastai destroy instance <ID>`.
`start_remote.sh` ustawia: `E005_USD_PER_H`, `E005_USD_LIMIT=30`, `E005_START_EPOCH` (z `start_date` instancji), `E005_BUDGET_GB=1.5`, `E005_SELF_DESTRUCT=0`, `E005_EXTRA_TOKENIZERS=ours-def128`, tmux `e005`; `E005_PILOT=auto` (domyslnie).
Obraz `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel` (tag istnieje, sprawdzony 18:3x; `devel`, bo `torch.compile` potrzebuje kompilatora C). Na 4-8 kartach naraz startuje 4-8 procesow `torch.compile`: potrzebne ok. 8+ rdzeni CPU na karte, oferta 4x A100 Estonia ma 32 rdz.

## 13. Wyniki smoke (lokalny Mac, MPS; to NIE sa wyniki E-005)

Korpus smoke = zestawy testowe repo (8,01 MB, 8 shardow, zbudowane tym samym `build_corpus.py`), 2 tokenizery (nasz def64, Ania tok64k) x 2 ziarna,
model 2 warstwy d=128, ctx 256, 8 192 tokenow na krok (konfiguracja smoke niezalezna od przerobki na 30M; kod treningu ten sam). Kontrole: bajty treningu rowne u obu tokenizerow (8 008 619), bajty evalu rowne w 5 domenach,
ta sama lista shardow i sha256 dla tego samego ziarna (`analyze.py`: "Rownosc bajtow: OK"); kroki 204 (nasz) vs 210 (Ania), bo Ania ma wiecej tokenow
(1,72 mln wobec 1,67 mln). Wazone BPB (`publiczne-rowne`) spada z ok. 3,8 na starcie do 2,79 (nasz) i 2,78 (Ania); roznica +0,0125 (+0,45%), przedzial
-0,05%..+0,93%, zgodny znak w obu ziarnach, przedzial obejmuje 0 = szum (to model 0,4M parametrow ciala na 8 MB: nie wolno tego czytac jako wynik).
Czulosc kontekstu w bajtach (`eval_bytes_ctx`, 1100 B): BPB prawie bez zmian, kolejnosc ta sama. Wznowienie z `ckpt.pt` po przerwaniu dziala.
Przepustowosc modelu docelowego na MPS: wczesniejszy model 103M ok. 4 000 tok/s w fp32, obecny 64M (30M ciala) ok. 11 000 tok/s (`bench_speed`, micro-bs 4). Testy: `uv run --with torch pytest tests/test_model_ab.py` (20 przechodzi, w tym ksztalt 30M, kolejka na N kartach, ocena oferty, status per karta;
calosc `tests/`: 178 zielonych 2026-12-07 wieczorem). **Nie sprawdzono na CUDA:** `torch.compile`, bf16, `fused` AdamW i dobor `--micro-bs`.

## 14. Obserwowalnosc, straznicy i ryzyka

**Na podzie** (wszystko w `tmux` sesji `e005`, wejscie: `ssh ... -t 'tmux attach -t e005'`, wyjscie Ctrl-b d): logi `/workspace/e005/logs/*.log` (`run_all.log`, `train-<tok>-s<ziarno>.log`, `pilot-*`, `calib.log`, `status.log`),
`/workspace/e005/status.json` co 60 s (demon `model_ab/status.py`): faza, aktywne przebiegi (tokenizer/ziarno, krok/kroki, tok/s, strata, szac. BPB treningu, ostatnia ewaluacja), ETA, GPU z `nvidia-smi` (util, pamiec, temp, moc),
czas od startu, szacowany koszt i projekcja calosci, stan straznika, ostatni blad z logow. **Wiersz na karte (`cards`)**: numer, stan (pracuje / czeka na dane lub kolejke / bezczynna), przebieg, krok/kroki, tok/s, ETA w minutach, szac. BPB, util, pamiec, temperatura; `gpu_util_busy_mean` = srednia po kartach z przebiegiem. `phase.json`: calib, data, gate, pilot, train, pack, done | failed, stopped.
**Straznik kosztu na podzie (`status.py`)**: po kalibracji liczy projekcje = (czas od startu + czas kolejki przebiegow na N kartach, symulowany tak jak szereguje ja `run_all.sh`, ze zmierzonym tok/s JEDNEJ karty) x $/h CALEJ instancji. Projekcja > 97% limitu: najpierw plik `SKIP_EXTRA` (bez 128k), potem `STOP`;
wydatek >= 95% limitu: `STOP` bez wzgledu na projekcje. `STOP`: `train.py` zapisuje `ckpt.pt` i konczy (kod 3), `run_all.sh` nie startuje nowych przebiegow, faza `stopped`; instancji nie niszczy. Wznowienie: `rm /workspace/e005/STOP` (start_remote robi to sam) i `all`.
Przed kalibracja straznik nie ma projekcji (tylko limit wydatku); brama `gate` w `run_all.sh` wywoluje go jednorazowo po calib i danych, PRZED pilotem i macierza; `run_all.sh` odmawia pracy bez `E005_USD_PER_H`.
**Na Macu**: `model_ab/peek.sh <ID> [linie]` (faza, koszt, straznik i TABELA WSZYSTKICH KART z status.json + ostatnie linie najnowszego logu + nvidia-smi + tmux; klucze z `~/.config`, niczego nie wypisuje); `model_ab/watch.sh <ID> <limit> <$/h>` (co 15 min pod `caffeinate -i`,
log `artifacts/e005-run/watch.log`). Kody wyjscia watch (wszystkie != 0): 10 faza done, 2 instancja zniknela/nie dziala, 3 blad SSH 2x z rzedu, 4 bezczynnosc kart z przebiegiem (srednia `gpu_util_busy_mean` < 10% w 2 odczytach, fazy calib/pilot/train; puste karty w ogonie kolejki nie licza sie),
5 status.json albo krok treningu stoi > 20 min, 6 koszt > 90% limitu (z `start_date` instancji), 7 faza failed/stopped lub guard STOP, 8 faza data > 90 min. Logika (`watch.decide`) i straznik (`status.snapshot`) przetestowane na atrapach (`tests/test_model_ab.py`, bez sieci); STOP w `train.py` sprawdzony na CPU.

**Ryzyka (nie zmierzone / nie przetestowane):**
1. **Kredyt dzielony z cudzymi instancjami.** Na koncie Fabryki dzialaja 2 instancje nie z E-005 (8x RTX 4090 `tokab-30m` 3,04 USD/h + 5090 0,67 USD/h = 3,71 USD/h), a kredyt to 28,14 USD (18:54). Przez ok. 4 h cudze instancje pala ok. 15 USD, nasz przebieg ok. 11 USD: razem
   ok. 26 USD z 28, czyli **kredyt moze sie skonczyc przed koncem**, a nasz straznik tego nie widzi (liczy tylko nasz koszt, limit 30 USD > kredyt). Przed startem koordynator ustala, czy cudze instancje maja dzialac, albo startuje z nizszym limitem (4. argument `start_remote.sh`).
2. **Pula kodu** (sekcja 4): potrzebna retencja >= ok. 45% z 833 MB (spodziewane 60-85%, nie zmierzone); wynik poznamy w pierwszych minutach fazy `data`. Plan awaryjny: koordynator obniza udzial kodu (zmiana mieszanki = zmiana prerejestracji, wymaga nowego zamrozenia) albo `allow_shortfall`.
3. **CUDA nieprzetestowane**: `torch.compile`, bf16, fused AdamW, auto-dobor micro-bs (`32,16,8,4`; 128k `16,8,4,2`, przechwytuje `torch.OutOfMemoryError`) i pamiec 40 GB przy logitach 64k/128k; sprawdza `calib` na karcie 0. Pierwsza kompilacja moze trwac kilka minut na kazdy przebieg, a startuje ich 4-8 naraz.
4. **Przepustowosc malego modelu**: d=512 daje male macierze, MFU moze byc nizszy niz zalozone 0,30 (wariant pesymistyczny MFU x0,7: 4,9 h, 13,8 USD przy rekomendowanej ofercie). Calib to rozstrzyga w kwadransie; brama kosztu przerywa przy projekcji ponad limit.
5. **Nierowne wykorzystanie kart**: 12 przebiegow na 4 kartach to 3 pelne fale; ramie 128k (3 przebiegi, 1,42 x dluzsze) dziala na 3 z 4 kart i wydluza ogon o ok. 0,5-0,6 h. Przy innej liczbie kart `estimate.py` pokazuje wykorzystanie (8 kart: 73%).
6. **Karty 1..N-1 czekaja na dane** przez cala faze `data` (ok. 0,5-0,9 h, nie zmierzone) i placa sie jak reszta; kalibracja zajmuje tylko karte 0. Tokenizacja i budowa korpusu nie sa zrownoleglone na GPU (to CPU).
7. Pilot LR strojony na dwoch tokenizerach, nie na wszystkich; maly bias na korzysc ich i naszego; zrodlo szumu przy kontrastach rzedu 0,5%. Pilot na 1/4 danych moze faworyzowac wyzsze LR niz pelny przebieg.
8. Paczka (kod) musi byc spakowana PO ostatniej zmianie `model_ab/`; tokenizery i manifesty w `SHA256SUMS`. Kandydat 64k moze sie zmienic po E-006 (sekcja 10, wymiana jednego pliku).
9. Oferta moze zniknac miedzy odczytem a startem (zdarzylo sie w ciagu 8 min: 4x RTX 4090 Michigan); `--cancel-unavail` w komendzie startu, zapasowa w sekcji 8.
10. Rozwiazane wzgledem poprzedniej wersji: **konfund K3** (nosuper na 300 MB wobec kandydata na 1 GB) usuniety przez `nosuper1g64` (bit w bit ten sam trener co stary). Uwaga o bramce (b): nowy `gates.py` (E-006, niezacommitowany) liczy tokeny nieosiagalne inaczej; stary `nosuper64` przechodzi go tak samo jak nowy (obydwa: 2 tokeny ` I'` i ` you'` nieosiagalne tylko w kontekscie, 0 w tekscie), wiec **roznica wobec starego raportu to zmiana definicji bramki, nie tokenizera**. Jesli E-006 zmieni probke kandydata, przebuduj nosuper na tej samej probce (`NOSUPER=`).
11. **Kolejka przetestowana na atrapach** (suchy przebieg `run_all.sh all` ze stubami `nvidia-smi`/`python`, 4 karty): 15 przebiegow + 6 zadan pilota, kazdy raz, nigdy dwa naraz na jednej karcie, pilot -> brama -> kolejka -> pakowanie dziala. Suchy przebieg wylapal dwa bledy: goly `wait` czekal na demona statusu (zawiesilby fazy na zawsze) i zjadal proces kalibracji; naprawione. **Nie sprawdzono na prawdziwym CUDA ani sieci.**

## 15. Zmiany wzgledem szkicu

### Zmiany: 30M i N kart (2026-12-07, wieczor; decyzja Dario: mniejsze modele i wiecej kart, zeby bylo szybciej)

- **Model 61,0 mln ciala (640/12/10, d_ff 1792) -> 30,4 mln ciala (512/8/8, d_ff 1792)**, tied embeddings; razem 64,0 mln (64k) i 97,5 mln (128k); embeddingi 52% / 69% parametrow. Kontekst 2048 zostaje (uzasadnienie w sekcji 3), partia 131 072 tok./krok, reszta optymalizatora bez zmian.
  Pliki: `model.py`, `budget.py`, `train.py` (domyslne), `estimate.py`, `bench_speed.py`.
- **Wprost ograniczenie:** przy 30M embeddingi to ok. polowa parametrow, wiec porownanie 64k vs 128k jest slabe (128k tylko informacyjnie), a uczciwe jest 64k vs 64k (sekcje 1, 9).
- **Budzet 2 GB -> 1,5 GB na model**, ta sama mieszanka (PL 35 / EN 28 / kod 25 / agent 7 / mat. 5), `data_spec.json: budget_bytes = 1 500 000 000`; kod 375 MB z puli 833 MB wymaga retencji >= ok. 45% (poprzednio 60%); rozlacznosc bez zmian (0 naruszen).
- **Rownoleglosc: jeden przebieg na karte**, kolejka na N kartach z `nvidia-smi` (4 tokenizery x 3 ziarna seed-major, potem 128k x 3), pilot LR tylko gdy tani (`auto`: od 3 kart, ok. +$1 przy 4 kartach), `calib` krotko na karcie 0 rownolegle z danymi (CPU), brama kosztu po calib i danych,
  auto-dobor micro-bs w calib (`run_all.sh`: `mbs_for`), `ceil(6/N)` fal pilota, ewaluacja z kontekstem w bajtach rownolegle po kartach.
- **Straznik kosztu** (`status.py`): projekcja z symulacji kolejki na N kartach (`budget.queue_schedule`), $/h calej instancji, `status.json` z `cards` (przebieg, krok, tok/s, ETA, util, pamiec per karta); `peek.sh` pokazuje wszystkie karty, `watch.py` ocenia bezczynnosc po kartach z przebiegiem.
- **`ours-nosuper64` = `nosuper1g64`** (1 GB danych, ten sam co kandydat), bramki twarde przechodza; `pack_launch.sh` bierze go domyslnie, nie kasuje juz calego `artifacts/e005-launch/` (tylko tokenizery, manifesty, paczke i sumy).
- **Wymiana kandydata 64k:** `OURS64=... model_ab/pack_launch.sh` (sekcja 10); `E005_REUPLOAD=1` w `start_remote.sh` przy paczce juz wgranej.
- **Oferta (sekcja 8):** 4x A100 PCIe Estonia 61320773, ok. 3,9 h i ok. 11 USD (poprzednio 2x A100 Teksas 7 h i ok. 12 USD); odczyt 18:46-18:54.
- `run_all.sh`: demon statusu odlaczony (`disown`), tokenizacja czeka na wlasne PID-y, `gate` wywoluje straznik dwa razy (SKIP_EXTRA, potem ewentualnie STOP); `pack_launch.sh` buduje w katalogu tymczasowym, a zrodla Ani/v8 kopiuje raz do `artifacts/e005-src/`.
- Testy: 20 w `tests/test_model_ab.py` (nowe: ksztalt 30M i zgodnosc z prawdziwym modelem, kolejka, ocena oferty, status per karta).

### Zmiany z wczesniejszej wersji (3 GB -> 2 GB itd.)

- Budzet **3 GB -> 2 GB** (pula kodu, koszt); teraz 1,5 GB (wyzej).
- Nasz tokenizer: placeholder `def64` -> **przepis `data1g64`** (regula E-004); dodane ramie `ours-def128` = `def128_1g`.
- Limit kosztu **25 -> 30 USD** (decyzja Dario); wybor oferty odswiezony, koszt calosci ok. 12 USD zamiast 12-19 (przy modelu 103M); teraz sekcja 8.
- **Pilot LR** jest fazą maszynową z reguła doboru (2 tokenizery x 3 LR, ziarno 0) zamiast "opcjonalnego P0 na 1 tokenizerze".
- **Kolejnosc seed-major** (ziarno 1 dla wszystkich tokenizerow, potem 2, 3, na koncu 128k) zamiast tokenizer-major; faza `calib` na poczatku (64k i 128k, wyniki do JSON).
- Dodane: `status.py` (status.json + straznik kosztu z `SKIP_EXTRA`/`STOP`), obsluga `STOP` w `train.py`, `peek.sh`, `watch.sh`/`watch.py`, `pack_launch.sh`, `start_remote.sh`, testy atrap.
- Samozniszczenie: bez zmian w mechanizmie, domyslnie wylaczone.
- Wstrzymanie: start GPU wstrzymany decyzja Dario; ceny z sekcji 8 do ponownego sprawdzenia.

### Rewizje tokenizera dla porownania aciciapla

| Model Hugging Face | Rewizja | SHA-256 pliku tokenizer.json |
|---|---|---|
| DarioSL/aciciapla-pl-en-code-64k-ns | b71364dd207930edd0de535af8d24fb69a38df42 | 3b5d7e5df05af8d9552a8fc1c7df9bbc8e5b1e2e45e5061b1ef058b624db1cba |
| DarioSL/aciciapla-pl-en-code-64k | be347256fe7a8025ee88d260deb05d1a42508233 | 2954d10e98de12b6ec3fc3de2e47448a5ca28229a5063c8bdc3f6e70a16b14bd |

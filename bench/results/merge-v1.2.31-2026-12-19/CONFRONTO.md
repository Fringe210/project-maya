# Merge della v1.2.31 e Mistral 5 Nano, 19 dicembre 2026

Fork `main` a `8560b13b` (v1.2.19 + ring HIP) fuso con il tag upstream v1.2.31 (`3c63a56c`): 344 commit, dalla v1.2.20
alla v1.2.31. Decisioni sui conflitti in `docs/MERGE-V1.2.31.md`. Macchina: Ryzen 9 5950X, 128 GB, RTX PRO 6000 (CUDA),
Radeon PRO W7800 (helper HIP), Windows 10, CUDA 13.2, ROCm 6.4.

## DeepSeek-V4.1-Flash-1214 Maya-S, prima e dopo il merge

Profilo di produzione (`maya-ds4.json`: contesto 524.288, DSpark, `--mmap-experts off`, ring sulla W7800), le nove
richieste del 9 novembre (`replay.py`), ordine ABBA. Tra una prova e l'altra cambiano solo motore e DLL
(`run.ps1 <nome> <exe> <dll>`); ogni prova ha log, slot e copie della calibrazione propri.

| Prova | Generazione | Singole risposte (t/s) | Token per round | Verifica per round | Round intero | Prefill 16K | Ritorno |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `pre-1231` | 96,90 t/s | 90,9 88,4 93,9 99,2 107,9 103,9 | 2,84 | 22,04 ms | 29,3 ms | 1074 t/s | 0,255 s |
| `v1231-b` | 93,14 t/s | 94,4 92,3 99,7 95,9 87,2 90,5 | 2,70 | 20,32 ms | 29,0 ms | 1067 t/s | 0,178 s |
| `v1231-c` | 98,69 t/s | 118,2 88,8 97,3 92,8 108,3 92,7 | 2,86 | 21,39 ms | 29,0 ms | 1040 t/s | 0,181 s |
| `pre-1231-b` | 107,32 t/s | 114,4 87,4 127,4 95,9 144,8 94,8 | 3,16 | 22,48 ms | 29,5 ms | 1036 t/s | 0,191 s |

- Il lavoro del motore per round è uguale o un po' più basso dopo il merge: verifica -6%, round intero -1%.
- La generazione aggregata segue i token accettati per round, che dipendono dal testo campionato: con gli stessi binari
  di prima 2,84 e 3,16 token per round, 96,9 e 107,3 t/s. Sulle coppie: 101,9 prima, 95,8 dopo, dentro questa
  variabilità.
- In tutte le prove: ring attivo, controllo del helper superato, 4384 esperti (40 GB) sulla W7800, 6373 esperti del
  CPU lane (58,1 GB) copiati in RAM, attesa del helper 1,3-1,6 ms per token, nessun fallback, i tre codici del
  documento ritrovati, 16.323 token riusati al ritorno.
- La prima prova del motore fuso (`v1231`) si è fermata al caricamento: `HIP upload: helper: uploaded expert byte
  mismatch` (layer 9, esperto 7). Il percorso dell'upload non è cambiato con il merge e la prova successiva ha caricato
  la stessa selezione (`8bdd9b8f5c483b84`) senza errori: errore transitorio, come lo SHA-256 sbagliato una volta lo
  stesso giorno su un file da 44 GB che era corretto. Se ricapita, prima di tutto un test della RAM.

## Mistral 5 Nano Maya-L (`NemoChonk-Nano-95B-A7B-Preview`)

- Scaricato in `F:\model\NemoChonk-Nano-95B-A7B-Preview` con `curl` (Python non passa il controllo TLS su questo PC),
  alle revisioni fissate dalla v1.2.31: due parti di Maya-L (59,96 GB) e il visore (3,34 GB), SHA-256 verificati. F: è un SSD USB (Crucial X6).
- Setup: `maya.py --setup --model nemochonk-maya-l --models-dir F:\model --context 1048576 --gpus 0 --no-start --yes`
  (prima 262144, rifatto a 1M dopo le prove)
  ha scritto `maya-nemochonk-maya-l.json` e `run-maya-nemochonk-maya-l.bat`; per l'avvio c'è anche
  `AVVIA-MISTRAL-NANO.bat` (controlla che DeepSeek non sia acceso).
- Tutto il modello sulla RTX: 40 layer, 52,7 GiB più l'MTP. La W7800 non è usata.
- Contesto: il modello è addestrato su 1.048.576 token. Cache KV 2,81 GiB a 256K, 7,03 GiB a 1M (`kv auto`: K/V
  in q8 sopra 512K). VRAM dopo il caricamento: 66,4 GB a 256K, 71,0 GB a 1M su 102,6.
- Pronto in 233 s al primo avvio (lettura da F:), 33 s con la cache del disco calda (motore 23 s).

| Domanda | Prompt | Ragionamento | Risposta |
| --- | ---: | ---: | ---: |
| Crivello di Eratostene | 45 token | 303 token a 165,1 t/s | 225 token a 232,5 t/s |
| Cache LRU | 35 token | 301 token a 162,9 t/s | 269 token a 170,5 t/s |

Ragionamento chiuso al budget della prova (`max_tokens` 600). Il passaggio alla risposta rilegge 302 token nuovi
in 146 ms (2068 t/s). Bozze MTP accettate: 68-77% (148-220 proposte per fase). Nella prima prova, a freddo:
ragionamento 301 token a 179,7 t/s, risposta 202 token a 235,4 t/s.

A 1M (`mistral-smoke/`; le prove a 256K sono in `mistral-smoke-256k/`): ragionamento 301 token a 165-178 t/s,
risposte 203 token a 251,2 t/s e 299 token a 202,5 t/s. La velocità non cambia con il contesto massimo.

## File

- `run.ps1`, `replay.py`: le prove DeepSeek. `smoke-mistral.ps1`: la prova di Mistral.
- Cartelle delle prove: configurazione, `results.json`, `summary.json`, log; gli slot delle conversazioni restano fuori
  da git.

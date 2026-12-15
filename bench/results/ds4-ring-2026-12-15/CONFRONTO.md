# DeepSeek V4.1 Flash Maya-S: ring HIP e service thread, 15 dicembre 2026

Commit `3d5a6256` sul `main` del fork Fringe210/project-maya (sopra il merge v1.2.16, `40f269d1` e `8c253166`).
Macchina: Ryzen 9 5950X, 128 GB DDR4, RTX PRO 6000 Blackwell (motore CUDA) e Radeon PRO W7800 48 GB (helper HIP,
3168 esperti, 35,2 GB), Windows 10, CUDA 13.2, ROCm 6.4.

## Perché la generazione era lenta

1. **Attese della W7800.** Il helper HIP calcolava la sua parte di ogni layer con un giro sincrono: copia della
   richiesta, sette copie verso la GPU, cinque kernel, `hipStreamSynchronize`, copia del risultato. Su Windows ogni
   giro costa 0,4-1 ms di latenza del driver e di risveglio, qualunque sia il lavoro. Il service thread aspettava il
   helper 2,2-5 ms per token, circa 16 ms per round di verifica con quattro token.
2. **Sonnellino del service thread.** Dopo 2 ms senza richieste chiamava `sleep_for(20us)`. Con il timer di Windows a
   1 ms dura un tick intero, e la prima richiesta di ogni finestra (dopo il campionamento e la bozza DSpark) aspettava
   la fine del tick.

## Cosa è cambiato

- **Ring mode nella DLL HIP** (`src/ds4/ds4_helper.cpp`, `ds4_helper.h`, nuovi `ds4_helper_ring.cu` e
  `ds4_helper_ring.hpp`; export opzionali, `ds4h_version` resta 1). Il lavoro di tutti i layer della finestra viene
  accodato sulla W7800 prima che arrivino le richieste. Un kernel "take" aspetta sulla GPU la richiesta in memoria
  host mappata, poi girano i kernel degli esperti e un kernel "answer" scrive somme, stato e sequenza nel blocco
  risposte, che il motore legge come `helper_flags` e `helper_res`. Non c'è più nessun submit né sincronizzazione per
  layer.
- **Motore** (`src/ds4/ds4_model.cu`, `ds4_helper_client.hpp`). Il thread del helper accoda fino a 48 layer in
  anticipo e copia ogni richiesta nel ring appena la RTX la pubblica. Stato 2 (richiesta arrivata dopo il limite di
  attesa della GPU): solo quella richiesta passa alla CPU. Stato 1: il helper si ferma e lavora la CPU.
- **Service thread.** Al posto del `sleep_for(20us)` c'è una yield.
- **Benchmark** `tests/ds4_helper_bench.cu` (target `ds4_helper_bench`, fuori dalla build normale).
- `CMakeLists.txt`: il nuovo file è aggiunto a `maya-hhelper` e `maya-ds4-hhelper`, compilati e linkati entrambi.

Variabili d'ambiente:

| Variabile | Default | Effetto |
| --- | --- | --- |
| `MAYA_DS4_HIP_RING` | 1 | 0 = vecchio giro sincrono per layer |
| `MAYA_DS4_HIP_RING_AHEAD` | 48 | layer accodati sulla GPU in anticipo |
| `MAYA_DS4_HIP_RING_WAIT_MS` | 1500 | attesa massima di un layer accodato (sotto il TDR di 2 s) |
| `MAYA_DS4_HIP_RING_FLUSH` | 1 | come la DLL consegna alla GPU il lavoro accodato |
| `MAYA_DS4_SERVICE_YIELD` | 1 su Windows | 0 = vecchio `sleep_for(20us)` |

## Microbenchmark del helper (W7800, forme di DeepSeek V4, 700 µs tra un layer e l'altro)

| Finestra | Giro sincrono | Ring, finestra accodata | Risposte |
| --- | ---: | ---: | --- |
| T=1, 1 esperto per token | 915 µs | 89 µs | identiche bit per bit |
| T=4, 1 esperto per token | 1008 µs | 159 µs | identiche bit per bit |
| T=5, 2 esperti per token | 1043 µs | 259 µs | identiche bit per bit |

Il controllo al caricamento del motore confronta la finestra calcolata dal ring con il calcolo per token: 20480 su
20480 uscite identiche per entrambi i formati degli esperti (IQ2_S/IQ3_S e IQ2_XXS/IQ3_XXS).

## Le nove richieste del 9 novembre, stessa build e stessa sessione

Le richieste sono quelle di `ds4-v1157-quick-2026-11-09-152117/observations.json`, ripetute nello stesso ordine con
`replay.py`. La generazione aggregata divide i token delle sei risposte di codice per la somma dei tempi di
decodifica. Ogni variante è un riavvio del server con la stessa build e la variabile cambiata (`variant.ps1`).

| Variante | Ring | Yield | Generazione | Singole risposte (t/s) | Attesa helper per token | ms per round a regime | Prefill 16K |
| --- | :-: | :-: | ---: | --- | ---: | ---: | ---: |
| `entrambi-off` | no | no | 69,35 t/s | 54,0 65,5 72,5 77,2 74,9 79,1 | 3,1-4,6 ms | 38-39 | 767,3 t/s |
| `solo-yield` | no | sì | 72,81 t/s | 60,0 70,8 79,3 75,7 81,5 74,0 | 2,2-4,8 ms | 37-40 | 744,0 t/s |
| `solo-ring` | sì | no | 83,66 t/s | 65,2 75,5 86,8 95,6 99,4 90,2 | 0,4-1,1 ms | 27-30 | 749,0 t/s |
| `ring-on` | sì | sì | **87,09 t/s** | 65,1 72,1 100,9 92,7 107,5 103,4 | 0,5-1,2 ms | 27-30 | 726,9 t/s |
| `finale` (ripetizione) | sì | sì | **87,51 t/s** | 61,1 82,8 96,9 98,3 107,7 96,7 | 0,6-1,1 ms | 28-31 | 756,5 t/s |

- Il ring vale circa +14 t/s, la yield circa +3,5 t/s. Insieme: +26% rispetto alla stessa build senza i due fix.
- Rispetto alla prova del 14 dicembre (`merge-v1.2.16-2026-12-14/.../v1216-dopo-wsl`, 61,7 t/s) la differenza è +41%,
  ma una parte dipende dalla sessione: lo stesso codice senza fix oggi fa 69,4 t/s.
- 9 novembre, v1.1.57: 73,97 t/s. Superato.
- Accettazione delle bozze invariata (83-84%). Prefill invariato.
- In tutte le varianti: helper mai caduto, nessun fallback sulla CPU, i codici AMBRA-4729, CEDRO-8361 e OPALE-2957
  recuperati nell'ordine, ritorno al documento con 16.323 token riusati (0,40-0,44 s).
- I testi del codice cambiano da una prova all'altra. Succedeva già il 14 dicembre con la stessa build, anche tra
  richieste identiche nella stessa sessione: è il normale non determinismo del motore, non una regressione.

## Produzione, 15 dicembre ore 08:15

Installati in `build\` l'eseguibile di `build-fix` e la DLL di `build-hip`, con lo stesso checksum dei file testati.
`maya-ds4.json` ha in più solo `"MAYA_DS4_LATE_MB": "1024"`.

- Caricamento in 145 s: ring attivo, 1589 MiB liberi sulla RTX, controllo del helper superato, 8230 esperti su 8230
  della CPU copiati in RAM (90,5 GB).
- Prime due risposte dopo l'avvio a freddo: 52,5 e 66,0 t/s (`produzione`).
- Quattro risposte successive: 96,2, 95,4, 97,5 e 95,7 t/s, **96,17 t/s** aggregati (`produzione-2`), attesa del
  helper circa 1 ms per token, nessun fallback.

Copie della versione precedente: `build\maya-backend-v1216-pre-ring.exe`, `build\maya-hhelper-v1216-pre-ring.dll`,
`E:\Maya-data\maya-ds4-config.pre-ring-2026-12-15.json`. Per tornare indietro basta ricopiarle al loro posto.

## Da sapere

- **Calibrazione della VRAM legata alla build.** `vram-late.txt` e `lane-times.txt` usano come chiave data e ora di
  compilazione del motore. Una build nuova parte senza i 1024 MiB da tenere liberi oltre la riserva di 600 MiB: al
  primo tentativo (`ring-on-tentativo1-oom`) la RTX è rimasta con 557 MiB liberi, il pin fallito ha fatto fallire anche
  la lettura della VRAM libera e la prima richiesta è andata in out-of-memory. Con `MAYA_DS4_LATE_MB=1024` il problema
  non si presenta, con qualunque build futura.
- **Disco E: quasi pieno** (3,3 GB liberi il 15 dicembre). Sotto gli 8 GB il server tiene le conversazioni solo in
  RAM e non le salva su disco.
- Il server di prova `finale` si è fermato alle 01:03 perché il PC è stato spento da Windows, non per un errore.

## File

- `replay.py`: ripete le nove richieste e confronta con il 14 dicembre. `variant.ps1`: riavvia il server con una
  variante della configurazione ed esegue `replay.py`.
- `confronto.json`: i riepiloghi di tutte le varianti e del 14 dicembre.
- Ogni cartella di variante contiene configurazione, `results.json`, `summary.json`, log del motore e del server.
- `bin\maya-hhelper.dll`: la DLL usata nelle prove.

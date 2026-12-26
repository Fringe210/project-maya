# Merge della v1.2.42, 26 dicembre 2026

Fork `main` a `d00164ad` (v1.2.31 + ring HIP + note di Mistral 5 Nano) fuso con il tag upstream v1.2.42 (`88ece2c4`):
238 commit, dalla v1.2.32 alla v1.2.42. Merge `5ba93efa`; decisioni sui conflitti in `docs/MERGE-V1.2.42.md`.
Macchina: Ryzen 9 5950X, 128 GB, RTX PRO 6000 (CUDA), Radeon PRO W7800 (helper HIP), Windows 10, CUDA 13.2, ROCm 6.4.
I binari provati includono il lavoro GLM non committato (in entrambi i lati: prima e dopo erano compilati con quello).

## DeepSeek-V4.1-Flash-1214 Maya-S, prima e dopo il merge

Profilo di produzione (`maya-ds4.json`: contesto 524.288, DSpark, `--mmap-experts off`, ring sulla W7800,
`MAYA_DS4_LATE_MB=1024`), le nove richieste del 9 novembre (`replay.py`), ordine ABBA. Tra una prova e l'altra
cambiano solo motore e DLL (`run.ps1 <nome> <exe> <dll>`); ogni prova ha log, slot e copie della calibrazione propri.
Prima: `build/maya-backend-v1231-pre-1242.exe` + `build/maya-hhelper-v1231-pre-1242.dll`. Dopo: `build/maya-backend.exe`
+ `build/maya-hhelper.dll` (hash in `binaries.txt` di ogni prova).

| Prova | Generazione | Singole risposte (t/s) | Token per round | Verifica per round | Round intero | Prefill 16K | Ritorno |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `pre-1242` (v1.2.31) | 98,46 t/s | 104,0 83,8 123,4 96,6 99,2 92,2 | 2,89 | 21,87 ms | 29,4 ms | 957 t/s | 0,187 s |
| `v1242` | 101,48 t/s | 123,8 91,0 136,2 87,0 100,5 88,8 | 2,87 | 20,25 ms | 28,3 ms | 1271 t/s | 0,178 s |
| `v1242-b` | 105,17 t/s | 119,3 89,0 130,3 95,4 110,5 97,8 | 2,92 | 21,43 ms | 27,7 ms | 1265 t/s | 0,177 s |
| `pre-1242-b` (v1.2.31) | 102,52 t/s | 119,1 89,3 110,5 99,8 99,2 102,4 | 2,92 | 21,76 ms | 28,5 ms | 954 t/s | 0,185 s |

- **Prefill del documento da 16K: +33%** (1268 contro 956 t/s in media, 12,9 s contro 17,1 s), ripetuto in entrambe
  le prove di ciascun lato: è la differenza più netta.
- **Generazione:** 103,3 t/s dopo contro 100,5 prima (media delle coppie, +2,8%), con gli stessi token accettati per
  round (2,87-2,92 su tutte e quattro le prove): il lavoro del motore per round scende (round intero 28,0 contro
  29,0 ms, -3,3%; verifica 20,8 contro 21,8 ms). Lo scarto è piccolo, dentro la variabilità del testo campionato
  vista il 19 dicembre (96,9-107,3 t/s con gli stessi binari), ma va nella stessa direzione in entrambe le coppie.
- VRAM libera sulla RTX dopo il caricamento: 1687 MiB contro 1585-1589 (+~100 MiB), con `MAYA_DS4_LATE_MB=1024`.
- In tutte le prove: ring attivo, controllo dell'helper superato, 4384 esperti sulla W7800, ~6330 esperti del CPU
  lane (53,8 GB) in RAM, attesa dell'helper 1,1-1,6 ms per token, nessun fallback, i tre codici del documento
  ritrovati, 16.323 token riusati al ritorno, nessun errore al caricamento (il primo avvio del motore nuovo compreso).

## File

- `run.ps1`, `replay.py`: le prove DeepSeek (come il 19 dicembre, cartella cambiata).
- Cartelle delle prove: configurazione, `results.json`, `summary.json`, `binaries.txt`; i log del motore e del server e
  gli slot delle conversazioni restano fuori dal repository.

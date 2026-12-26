# Mistral 5 Nano Maya-L con `--parallel`, 26 dicembre 2026

Motore `build/maya-nemochonk.exe` della v1.2.42 (merge `5ba93efa`), solo RTX PRO 6000 (la W7800 non è usata da questo
motore), contesto 524.288 per conversazione, drafting MTP `auto`, visione su richiesta. Ogni prova parte da una copia
di `maya-nemochonk-maya-l.json` con `--parallel N` (`nc_par.py`); il profilo di produzione non è cambiato.
In ogni prova: una richiesta da sola, poi N richieste insieme (domande di codice diverse, 400 token di risposta
ciascuna, `reasoning_effort` low). Gli slot sono allocati per il contesto pieno al caricamento, ma non sono stati
riempiti: le richieste hanno prompt brevi.

| Slot | KV | KV per slot (VRAM) | VRAM usata dopo le prove | Expert in VRAM | Da sola | N insieme, totale | Per richiesta |
| ---: | --- | ---: | ---: | --- | ---: | ---: | ---: |
| 2 | auto (F16) | 6,04 GB | 75,5 / 102,6 GB | tutti (100%) | 166,7 t/s | 158,3 t/s | 83-91 t/s |
| 4 | auto (F16) | 6,04 GB | 87,7 GB | tutti (100%) | 160,2 t/s | 166,3 t/s | 43-51 t/s |
| 6 | auto (F16) | 6,04 GB | 99,8 GB | tutti (100%) | 155,9 t/s | 167,5 t/s | 29-36 t/s |
| 8 | auto (F16) | 6,04 GB | 101,0 GB | 11426 VRAM + 2910 in RAM (81% hit) | 123,2 t/s | 115,8 t/s | 15-19 t/s |
| **8** | **q8** | **3,21 GB** | **89,4 GB** | **tutti (100%)** | **167,2 t/s** | **161,1 t/s** | **21-23 t/s** |

- La velocità totale non sale con gli slot: resta sui 160-167 t/s e si divide tra le conversazioni (le conversazioni
  si alternano nei round di verifica delle bozze MTP). `--parallel` serve a non far aspettare le richieste, non ad
  aumentare il totale.
- Con la KV F16 a 512K, 6 slot sono il massimo con tutti gli expert in VRAM (restano ~2,8 GB). A 8 slot il motore sposta
  2910 expert in RAM sul CPU lane e tutto rallenta (-30%).
- Con `--kv q8` la KV di uno slot a 512K scende da 6,04 a 3,21 GB: 8 slot a 512K stanno in VRAM con ~13 GB liberi, alla
  stessa velocità di 2-6 slot in F16. (`--kv auto` passa da solo a Q8 sopra 512K.)
- Bozze MTP accettate: 62-80% in tutte le prove.

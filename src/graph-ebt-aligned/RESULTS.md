# Esito dell’audit e del pilota su QM9

## Fatti verificati

Il codice NLP pubblico al commit `19420cbeae655bbf11930219a675ade6897019e8` calcola il gradiente rispetto al tensore riassegnato dopo la softmax. I valori aggiornati sono grezzi. La softmax si applica al passo seguente e la CE riceve gli aggiornati come logits. Il Listing 1 dell’Appendice I differenzia invece rispetto al tensore prima della softmax, come il Graph-EBT originario. Il profilo A1 segue il codice eseguito. A0 segue il percorso locale, la cui equivalenza numerica al loop precedente è verificata dal test. [Codice ufficiale](https://github.com/alexiglad/EBT/blob/19420cbeae655bbf11930219a675ade6897019e8/model/nlp/ebt.py#L118-L185) · [Paper v1, Appendice I](https://arxiv.org/html/2507.02092v1#A9)

La scelta dei meccanismi del profilo A6 deriva dallo script NLP S2 della stessa revisione. Lo script usa alpha iniziale 0,5 e da due a quattro passi di training. La tabella D.4 riporta alpha 5 e da due a tre passi. Sul grafo, l’energia è scalare e il candidato deve dare pesi non negativi alla RWPE. L’audit descrive gli adattamenti, compresa la scala dell’energia per coppia e la chiave del replay basata sullo stesso grafo osservato. [Script S2](https://github.com/alexiglad/EBT/blob/19420cbeae655bbf11930219a675ade6897019e8/job_scripts/nlp/pretrain/ebt_s2.sh#L18-L45) · [Tabella D.4](https://arxiv.org/html/2507.02092v1#A4.T4)

## Checkpoint congelato

Sweep su tutte le 1.000 molecole di validazione del seed 42. Due coordinate, tre inizializzazioni, nove alpha e otto budget. Stessa corruzione, stessi candidati per configurazioni abbinate e soglia del predittore fissata in validazione. Quattro traiettorie oracle aggiuntive usano il gradiente CE con target e scopo diagnostico.

| Inizializzazione | Passi | Alpha | CE A0, logit | CE A1, post-softmax | Errori A0 | Errori A1 |
|---|---:|---:|---:|---:|---:|---:|
| Gaussiana | 3 | 1 | 0,3733 | 29,9299 | 2,718 | 6,224 |
| Warm-start | 3 | 1 | 0,3119 | 7,9193 | 2,845 | 14,735 |
| Prior marginale | 3 | 1 | 0,3356 | 4,6800 | 2,337 | 13,720 |

La densità soft iniziale sulle coppie ignote è 0,800 con la gaussiana, 0,134 con il prior marginale e 0,069 con il predittore. Nel warm-start, sulle coppie con confidenza almeno 0,9 il rapporto medio tra la norma logit e quella ambiente è circa 0,0074, contro 0,0708 sotto la soglia. La media è calcolata prima sulle coppie della singola molecola e poi fra grafi con coppie nella rispettiva classe di confidenza. L’attenuazione è quindi misurabile. Un cambio di coordinate sui pesi già addestrati cambia sia la direzione sia lo stato da cui si sottrae il passo. La misura non isola quale dei due effetti spiega il calo.

A0 con warm-start e alpha 0,01 porta gli errori da 2,141 a 2,102, e l’exact match da 19 a 16 su 1.000. L’oracle CE con alpha 10 e tre passi parte dagli stessi logits diretti e arriva a 669 ricostruzioni esatte su 1.000. Il target guida ogni passo dell’oracle, quindi questa misura informa sulla raggiungibilità nello spazio dei logits.

## Addestramenti effettivamente eseguiti

- **Overfit su 40 grafi di training**, corruzioni e rumore iniziale fissi, Transformer a larghezza 64. Dopo 700 aggiornamenti A0 con alpha 1 e A1 con alpha 10 raggiungono entrambi 5 grafi esatti su 40. A1 ad alpha 1 e 5 rimane a zero. La CE diminuisce, ma il richiamo dei legami veri resta debole. Il baseline tutto assente ha pair accuracy 92,9%, rendendo insufficiente la sola accuracy aggregata.
- **Piloti da una epoca**, da inizializzazione condivisa dei pesi, su 8.000 training / 1.000 validation, su CPU. Inizializzazione gaussiana del candidato e alpha 1 in entrambe le condizioni. A1 ottiene CE 0,575 e 7,908 errori medi, contro 1,489 e 13,529 per A0. Entrambi hanno zero exact match. L’esito iniziale non stabilisce un vantaggio a training convergente e A1 conserva una diversa parametrizzazione dei logits.
- **Piloti warm-start da una epoca**, stesso budget e stesso predittore congelato. Predizione iniziale 2,141 errori medi e 19 grafi esatti. A tre passi A0 ottiene 2,217 e 18, A1 ottiene 3,084 e 8. La CE di A0 migliora di circa 0,001, mentre il numero di errori aumenta.
- **Self-verification sugli stessi otto candidati**, su validazione con i due piloti gaussiani da una epoca. L’oracle trova 45 grafi esatti su 1.000. La probabilità sceglie 14 esatti con 2,068 errori medi. L’energia A0 ne sceglie 14 con 2,421 errori, l’energia A1 ne sceglie 8 con 2,667 errori. Il divario medio dall’oracle è rispettivamente 0,303, 0,656 e 0,902.

Artefatti sotto `artifacts/ebt-alignment`: `frozen/`, `overfit-width64-*/`, `pilot-A*/`, `warm-pilot-A*/` e `verify-A1/`. Ogni run conserva configurazione e sorgente o digest del sorgente. I risultati precedenti sono rimasti nelle loro directory.

## Interpretazione e limiti

È confermata una differenza di implementazione, ma non emerge una correzione automatica del refinement. La saturazione attenua il gradiente logit. La coordinata ambiente evita quell’attenuazione diretta, mentre rende possibile anche un cambio brusco della confidenza. L’oracle mostra che il budget di tre passi consente correzioni importanti con una direzione che conosce il target. I risultati lasciano aperto quanto dipenda dall’obiettivo, dalla scala di aggiornamento e dalla rappresentazione energetica.

Ruff, pytest CPU e controlli FP64 eseguiti. Il profilo combinato ha completato uno smoke CPU e uno su MPS nativo. CUDA indisponibile. I piloti di una epoca sono esplorativi. Restano da eseguire le ablation A2–A7 a budget comune, la convergenza con inizializzazione informata e la conferma sui seed 43 e 44. Il test set non è stato usato in questo ciclo.

# Revisione della codebase Graph-EBT per la tesi

Base locale: 6257d69 su graph-ebt-rwpe-typed. Il perimetro principale
è graph_ebt_aligned, con i punti in cui usa il backbone, RWPE, la
decodifica e i dati di graph_ebt_rwpe. graph_energy resta il riferimento
storico. Il confronto upstream usa il checkout ufficiale NLP fissato a
[19420cbeae655bbf11930219a675ade6897019e8](https://github.com/alexiglad/EBT/tree/19420cbeae655bbf11930219a675ade6897019e8).

## Riscontro con EBT ufficiale

| Aspetto | Percorso NLP ufficiale | Percorso QM9 di B0/B2 |
|---|---|---|
| Coordinata | Softmax, gradiente rispetto al tensore normalizzato, nuovo stato grezzo. | Stessa successione in A6. Lo score supervisionato può avere valori negativi. La softmax al passo successivo garantisce pesi validi per RWPE. |
| Aggiornamenti | Alpha casuale per token. Lo script campiona 2–4 passi durante il training. La validation ordinaria usa il massimo, 4. | Alpha casuale per coppia. Stesso supporto di training. Validation per il checkpoint con 3 passi e analisi a budget espliciti fino a 32. |
| Differenziazione | S2 conserva la dipendenza dello stato e usa derivate di ordine superiore sull'ultimo aggiornamento. | Stessa scelta in training A6. L'inferenza scollega lo stato fra aggiornamenti. |
| RMSNorm | Stato per token sull'asse del vocabolario, dopo l'aggiornamento. | Stato per coppia sull'asse delle cinque classi, prima della CE e della decodifica. |
| Energia | Energia e modulazione esponenziale di alpha per posizione. | Energia scalare aggregata, ripartita per coppia valida prima della modulazione e limitata da un clamp. Il fattore è comune alle coppie della stessa molecola. |
| Replay | FIFO che aggiunge alla batch sequenze precedenti e relative predizioni. | Sostituzione nella batch per una chiave che include contesto, indici, atomi e maschera. Cambiano la distribuzione di riuso e il costo per batch. |
| Scheduler | Warm-up lineare e cosine decay nello script NLP. | B0/B2 a LR fisso. B2 usa CE bilanciata su positivi e negativi, un adattamento locale. |
| Verifica | Selezione per posizione nelle sequenze. | Un candidato per molecola, con pool identico fra selettori. |

Fonti: [refinement e loss NLP](https://github.com/alexiglad/EBT/blob/19420cbeae655bbf11930219a675ade6897019e8/model/nlp/ebt.py#L75-L246),
[token temporale](https://github.com/alexiglad/EBT/blob/19420cbeae655bbf11930219a675ade6897019e8/model/ar_ebt_time_embed.py#L701-L721),
[launcher S2](https://github.com/alexiglad/EBT/blob/19420cbeae655bbf11930219a675ade6897019e8/job_scripts/nlp/pretrain/ebt_s2.sh#L16-L60),
[replay NLP](https://github.com/alexiglad/EBT/blob/19420cbeae655bbf11930219a675ade6897019e8/model/replay_buffer.py#L6-L37).

Formula consigliata per la tesi: **Graph-EBT con protocollo S2 adattato da
NLP**. La corrispondenza della coordinata A6 lascia sostanziali differenze
sperimentali. Per esempio, l'energia stazionaria del grafo con RWPE
dinamica non usa il token temporale appreso del Transformer NLP.

## Correzioni a basso rischio applicate

- Le differenze di energia, CE ed errori nei CSV sono calcolate fra
  **budget salvati consecutivi**. Con la griglia standard la riga 8
  confronta 4→8 e la riga 32 confronta 16→32. Il nuovo campo
  previous_captured_step rende visibile il riferimento.
- La CE globale pesa i grafi per il numero effettivo di coppie ignote.
  Un grafo senza coppie contribuiva un peso spurio per il clamp
  usato nelle medie per grafo. Il test copre una batch con un grafo
  senza coppie. La diagnostica riusa la derivata CE senza ripetere
  ordinamento e decodifica delle coppie.
- Il manifest include l'hash del checkpoint passato a --resume. La CLI
  intercetta un budget zero nelle modalità di training e overfitting.
  Lo zero resta valido nella valutazione.
- L'indice del README separa la linea sperimentale usata per la tesi dai
  piloti, distinguendo anche i due significati di A1.

La decodifica NumPy, inclusa la regola no bond, è condivisa fra
metriche per grafo e calibrazione. Gli output nuovi espongono
oracle_recall_at_k_macro e oracle_topk_recall_micro, conservando
i vecchi campi per i lettori degli artefatti d'archivio.

## Riscontri da tenere aperti

**Energia e scala di alpha.** Aggiungere una costante all'energia
prima dell'esponenziale lascia invariato il gradiente rispetto al candidato
e cambia l'alpha effettivo fino al clamp. È una proprietà del passo,
presente anche in NLP. Nel grafo un singolo scalare la applica a tutte
le coppie. Le traiettorie B2 a 50 epoche mostrano gradienti persistenti
e spostamenti quasi nulli. La scomposizione misura i termini che
contribuiscono a questo risultato. Per attribuirlo a RMSNorm o alla scala
energetica serve disattivare i due meccanismi separatamente a checkpoint
congelato, mantenendo appaiate inizializzazioni, split e budget.

**Nomi delle metriche.** link_metrics di RWPE usa il recall oracle
aggregato sui legami; heldout.ranking usa la media dei recall per
molecola. Nei grafici usare *oracle recall@k macro per molecola*
per held-out e *micro su legami* per l'output storico corrispondente.
Anche task_loss medio fra grafi e masked_cross_entropy per coppia
richiedono etichette diverse.

**Provenienza e caricamento checkpoint.** heldout verifica le identità
della coorte 500/500. Il caricamento dei modelli allineati e la lettura
preliminare per la ripresa ora condividono il percorso ristretto.
Per la tesi resta utile un manifesto che colleghi coorte, corruzioni,
run base, milestone e output.

**Molteplicità dei percorsi di valutazione.** collapse riassume il
warm-start, sparse produce le traiettorie frozen, heldout aggiunge
calibrazione e statistica, extended aggrega i checkpoint e la
self-verification. Ripetono parti di decodifica, transizioni, CSV
e caricamento della coorte. diagnose conserva anche gradienti e
aggiornamenti di tutti i passi sul lato CPU, compresi quelli non
necessari per alcuni comandi. Separare generazione e consumo delle
traiettorie, poi ridurre la cattura ai passi che ogni analisi usa.

## Ordine di pulizia

1. **Consolidare il nucleo**. Architettura, RWPE, dynamics, objectives e
   training definiscono il metodo. Estrarre configurazioni nominate
   dai manifest effettivi A6/B0/B2, preservando il baseline binario.
2. **Unificare la valutazione prima di cancellare**. Un solo loader di
   coorte, una decodifica presenza/tipo e aggregazioni con nomi espliciti.
   Usare una fixture di parità su checkpoint congelato per AP, CE,
   errori, inizializzazione e soglie. Gli oracle restano diagnostici.
3. **Archiviare i piloti dopo un test di riproduzione**. I primi sweep,
   il programma warm-start dedicato e i notebook esplorativi sono
   candidati a una sezione storica. Conservare commit e comandi di ogni
   tabella citata. Distinguere A1 storico da S2 A1.
4. **Isolare la dinamica prima di modificare il backbone**. La review
   non stabilisce un limite di capacità. Eseguire il controllo di
   modulazione energetica e RMSNorm dopo aver fissato le metriche.

Le correzioni sono locali a diagnostica e CLI. Le run precedenti,
i checkpoint e le implementazioni di training restano riproducibili.

## Verifica di parità dopo il consolidamento

Ruff passa sui moduli aligned e RWPE. La suite riporta 64 test passati
e 12 saltati per acceleratori indisponibili. Il loader ristretto apre
sei checkpoint rappresentativi degli studi archiviati. La valutazione
CPU dell'epoca 50, replicata in artifacts/ebt-code-review/heldout-parity-50,
riproduce esattamente i campi storici di split, soglie, ranking,
valutazione, selezione, bootstrap e paesaggio. La verifica non ha
eseguito training.

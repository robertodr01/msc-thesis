# Diagnosi del completamento molecolare sparso

Riferimenti locali `ae4ff65` e `6462168`. Gli esperimenti usano QM9, seed 42,
8.000 molecole di training e 1.000 di validation. La soglia comune è
`-0.8816981315612793`. Tutti i risultati principali sono CPU FP32. Gli
smoke sono stati eseguiti sia su CPU sia su MPS FP32. La cartella
`artifacts/ebt-sparse-alignment/` contiene i CSV, i manifest, i log di
Lightning, i checkpoint dei piloti e le tracce. Il test set è rimasto escluso
dallo studio. I [comandi](README.md#diagnosi-dei-grafi-sparsi) e il
[notebook](notebooks/ebt_sparse_analysis.ipynb) riproducono l'analisi.

## Soglia e ranking dei checkpoint congelati

L'analisi conta una volta ogni coppia ignota valida. La prevalenza in
validation è 1.956 legami su 26.958 coppie, pari al 7,26%. Lo sweep
considera ogni punteggio osservato come soglia candidata, oltre alla soglia
storica e all'estremo che esclude tutti i legami. Il CSV della curva usa
201 quantili per contenere la dimensione. Le soglie ottime riportate sotto
sono stimate e valutate sulle stesse molecole.

| Checkpoint, step 3 | AP | Errori a soglia comune | Errori con soglia ottima | Errori con soglia F1 | Recall con soglia F1 | Recall oracle top-k |
|---|---:|---:|---:|---:|---:|---:|
| A0 | .0876 | 11.825 | 1.956 | 6.932 | 29.60% | 9.92% |
| A1 | .0829 | 12.116 | 1.956 | 17.461 | 69.33% | 9.77% |
| A5 | .0672 | 2.362 | 1.956 | 26.011 | 99.03% | 4.95% |
| A6 | .1040 | 1.956 | 1.955 | 7.578 | 38.85% | 16.05% |

La soglia A6 che minimizza gli errori preserva un solo legame sui 1.956
positivi. La soglia che massimizza l'exact match produce 2/1.000
ricostruzioni esatte e 2.022 errori medi. Il top-k conosce il numero di
legami mancanti per molecola ed è una diagnostica. Per A6 il recall passa
dal 7,98% al 16,05% fra zero e tre passi e resta al 16,05% al passo 32.
Il ranking casuale appaiato ottiene 8,30% e il predittore diretto 29,33%.
Il controllo casuale sceglie in modo uniforme fra le coppie ignote e
utilizza tipi uniformi indipendenti. Le tabelle per k=1, k=2, k≥3 sono nel
notebook e le righe per molecola sono in `oracle_topk.csv`. Il controllo
marginale attribuisce lo stesso punteggio a ogni coppia e perciò l'ordine
dipende esclusivamente dal tie-breaking.

## Coordinata, RMSNorm e alpha effettivo

Il codice NLP al commit `19420cbeae655bbf11930219a675ade6897019e8`
applica RMSNorm apprendibile al vettore del vocabolario dopo il passo e prima
della loss. Questa opzione è attiva nel launcher S2. La corrispondente
RMSNorm in A6 ha cinque scale apprendibili senza bias, applicate a ciascuna
coppia prima di CE e decodifica. Nel checkpoint congelato le scale sono
[1.0503, .9952, 1.0094, 1.0117, 1.0082]. Con cinque classi, ogni
coordinata contribuisce materialmente al denominatore RMS. Il codice
applica il modulo anche in valutazione, come il percorso di inferenza NLP
che usa `norm_pred`. Il backbone molecolare resta condiviso e privo del
token di passo. [Launcher S2](https://github.com/alexiglad/EBT/blob/19420cbeae655bbf11930219a675ade6897019e8/job_scripts/nlp/pretrain/ebt_s2.sh#L32-L45) · [Training NLP, righe 123–186](https://github.com/alexiglad/EBT/blob/19420cbeae655bbf11930219a675ade6897019e8/model/nlp/ebt.py#L123-L186) · [Inferenza NLP](https://github.com/alexiglad/EBT/blob/19420cbeae655bbf11930219a675ade6897019e8/model/nlp/ebt.py#L455-L512)

La traiettoria A6 inizia in coordinate grezze. Allo step si somma il rumore
se abilitato, si applica softmax e si costruisce l'adiacenza simmetrica con
i legami osservati immutabili. L'energia è differenziata rispetto alla
probabilità (p). Il nuovo stato è RMSNorm di (p-\alpha_{eff}\nabla_p E)
sulle sole coppie ignote. È uno score grezzo utilizzabile come logit, può
avere componenti negative e non è una distribuzione. La CE riceve
direttamente questi score. La decodifica calcola
`logsumexp(z[...,1:]) - z[...,0]`, equivalente al log-odds della presenza
sotto una singola softmax. Il test verifica anche che la stessa scelta di
soglia riproduca i conteggi della decodifica ordinaria.

Il codice NLP scala alpha tramite l'energia per token. Il Graph-EBT divide
l'energia scalare per tutte le coppie valide, comprese le osservate, poi
applica `exp(clamp(E_per_pair/9, -10, 10))` per molecola. In A6, alla
transizione 2→3, il rapporto effettivo/nominale ha mediana 132,7 e quantili
5%–95% circa 125,1–141,8. La correlazione di rango con nodi e coppie valide
è 0,087 e con le coppie ignote −0,220. Nonostante la forte amplificazione,
l'aggiornamento finale ha norma mediana 0,034 contro 0,835 del gradiente
ambientale. Sono quantità misurate in punti diversi della trasformazione.
L'offset dell'energia entra direttamente nell'esponenziale, anche se non
modifica il gradiente. A checkpoint congelato, togliere solo RMSNorm porta
gli errori a 2.712 e l'AP a .0895 al passo 3. Togliere solo lo scaling porta
gli errori a 26.189 e l'AP a .0794. Queste ablation misurano la sensibilità
della dinamica già addestrata. Non misurano il risultato di un riaddestramento.

## Gradienti e overfitting controllato

Nel primo aggiornamento A6 la probabilità di presenza cala di 0,563 in
entrambi i gruppi. Viene soppresso circa il 98,5% delle coppie positive e il
98,9% delle negative rispetto alla soglia comune. Il coseno medio fra il
gradiente ambientale del modello e la CE nella stessa coordinata è −0,124
sui positivi e +0,985 sui negativi. Al passo 2 è −0,274 e +0,980. Il CSV
separa coseni e norme per classe e registra anche la variazione di
probabilità effettiva, che include le trasformazioni della traiettoria.

I due oracle lavorano in logits a parità di budget, alpha nominale e
candidato iniziale. Calcolano la CE per molecola e differiscono nella
normalizzazione per gruppo. I coseni riportati lungo queste traiettorie
sono del modello energetico valutato sugli stati dell'oracle, mentre le
norme degli aggiornamenti sono quelle applicate dall'oracle. Al primo
passo l'aggiornamento positivo medio è 0,035 con CE ordinaria e 0,242 con
CE bilanciata; per i negativi è rispettivamente 0,035 e 0,019. A 32 passi
l'AP sale a .401 con CE ordinaria e .784 con CE bilanciata, mantenendo
24.667 e 24.494 errori rispettivamente alla soglia storica. Dal candidato
gaussiano denso il piccolo budget in logits non basta a correggere i
falsi positivi, anche con una direzione fornita dal target.

Per 1, 32 e 64 molecole si congelano le corruzioni e si addestra per
100 aggiornamenti a LR 0,003, misurando sulla stessa coorte otto
inizializzazioni gaussiane fresche per milestone. Ad otto passi A6
ottiene recall e exact match nulli in tutte e tre le coorti. A5 ha recall
tra 0 e 0,60%. A0 recupera dal 11,1% al 15,7% dei legami nei tre gruppi;
su 32 grafi ha un singolo exact match in 256 proposte. Questo è un
risultato negativo di ottimizzazione alla configurazione misurata.
Un budget finito e un singolo LR non identificano un limite di capacità.

## Prior e loss

[DiGress](https://arxiv.org/abs/2209.14734) definisce un kernel discreto per
le classi degli archi ((1-\beta)I+\beta\mathbf{1}\pi^T), con marginale
(pi) stazionaria. Qui si usa soltanto l'idea di partire da una
distribuzione sparsa. Si aggiunge il log delle frequenze di training a
rumore gaussiano. Non viene eseguito un processo di diffusione. La stima
riutilizza le coppie ignote nella corruzione di training all'epoca 0 e
applica un conteggio additivo per ciascuna classe. Le frequenze
([.92728,.05743,.00534,.00213,.00781]) sono globali al training. La
densità soft di validation a step zero passa da 0,7998 a 0,1342. È più alta
della marginale di presenza 0,0727 perché la softmax è non lineare.
L'inizializzazione categorica è opzionale nel piano e non è inclusa.
[Kernel marginale di DiGress](https://github.com/cvignac/DiGress/blob/main/src/diffusion/noise_schedule.py#L872-L920)

La CE bilanciata combina medie positive e negative con peso positivo
(lambda). Se un solo gruppo è presente, prende tutto il peso. Senza
coppie valide la loss è zero. La loss fattorizzata somma BCE bilanciata
sulla presenza e (eta) volte la media CE condizionata al tipo positivo.
Per l'identità con la CE originale, il peso positivo della BCE e il
coefficiente del tipo devono entrambi essere la frazione di positivi
fra le coppie valide. La configurazione fattorizzata di interesse usa
invece (lambda = 0.5), (eta = 1). I test FP64 verificano identità,
pesi espliciti, gruppi vuoti, autograd e double backward.

### Pilota di due epoche A6 da zero

I piloti confrontano l'ultimo checkpoint dopo 500 aggiornamenti. B0
riproduce il risultato di riferimento congelato. Tutte le celle seguenti
usano la soglia comune, con l'eccezione della sezione esplicitamente
calibrata dopo la tabella.

| Variante | Densità a step 0 | Errori a 3 | Recall a 3 | AP a 3 | Errori a 32 |
|---|---:|---:|---:|---:|---:|
| B0 · Gauss + CE | .7998 | 1.956 | 0.10% | .1040 | 1.956 |
| B1 · Prior + CE | .1342 | 1.960 | 0.10% | .0961 | 1.957 |
| B2 · Gauss + CE bilanciata | .7998 | 24.192 | 99.64% | .1359 | 24.188 |
| B3 · Prior + CE bilanciata | .1342 | 24.255 | 99.74% | .1358 | 24.238 |
| B4 · Gauss + loss fattorizzata | .7998 | 25.008 | 99.95% | .1058 | 25.006 |
| B5 · Prior + loss fattorizzata | .1342 | 24.996 | 99.95% | .1069 | 24.998 |

B3 con peso .25 ha 20.305 errori e AP .1349 a tre passi; con .75 ha
25.383 errori e AP .0996. Con la soglia F1 calibrata sulla stessa
validation, B2 e B3 ottengono rispettivamente 5.009 e 4.734 errori,
32,52% e 30,11% di recall, 2 e 3 exact match. Per entrambi la soglia
di errore minimo ricade sul controllo senza legami. Il top-k di B2
recupera 18,9% dei positivi contro 16,05% per B0; B3 recupera 18,55%.
Il prior isolato risolve una proprietà dell'inizializzazione, senza
migliorare le metriche finali di B1.

Il pool a 16 proposte per B3 con soglia F1 diagnostica ottiene 4.709
errori con energia minima e 4.453 per l'oracle, contro 4.730 scegliendo
a caso. L'accuratezza energetica sui confronti di qualità non in parità
è 52,9%. In B2 è 49,9%, con 5.005 errori contro 4.876 per l'oracle.
B0 alla soglia comune ha 1.956 errori per tutti i selettori. Il pool B0
usa una soglia differente dai due pool calibrati. Questi risultati si
interpretano entro il singolo pool, senza confrontare direttamente i
loro errori fra soglie.

## Replay e audit finale

Le run R0/R1 hanno corruzioni fisse, R2/R3 variabili, e validation
identica alle B. Replay usa uno stream RNG indipendente per mantenere
appaiati la dinamica e l'ordine dei campioni nel controllo on/off.
Ogni hit richiede corrispondenza esatta di molecola, input e maschera.
Il buffer conserva candidati detached e viene popolato solamente dal
training, prima della loss esterna. Il payload e l'RNG sono
serializzabili nei checkpoint.

R1 ha 4.023 riusi su 16.000 visite (25,14%), R3 ne ha 113 (0,71%).
La densità media delle proposte riutilizzate è .409 in R1 e .387
in R3, contro .800 per quelle gaussiane fresche. R0 e R1 hanno
1.956 errori a tre passi e AP .1128/.1129. R2 e R3 hanno 1.957
errori e AP .1049/.1049. L'aumento di hit rate rende interpretabile
il confronto a corruzione fissa, ma a due epoche non emerge un beneficio
sulle metriche misurate. Le tracce salvano anche l'età di ogni hit.

| Controllo | Evidenza |
|---|---|
| S2 attivo | Entrambi gli smoke B5 hanno 37 refinement update, 14 differenziabili e 26 hit su 102 visite. Le tracce registrano rumore e alpha. |
| Marginali senza leakage | Prior fit sulla sola porzione train e salvato. Cambiare il target della stessa proposta lascia identica la traccia e cambia la loss esterna. |
| Obiettivi e decodifica | Test di identità e pesi FP64. Step zero e B0 conservano il comportamento S2 precedente. La nuova valutazione confronta raw logits e conteggi della decodifica ordinaria. |
| Baseline e confronto appaiato | Validation e seed sono fissi. Gli errori del baseline no bond sono il conteggio dei veri positivi per molecola. B0–B5 usano lo stesso numero di aggiornamenti. |
| Backend | Ruff e pytest, 57 passati e 12 saltati per acceleratori nel processo di pytest. Smoke separati CPU e MPS FP32 riusciti. |
| Riproducibilità | I manifest registrano hardware, seed, configurazione, commit e fingerprint dei sorgenti al momento della run. |

## Interpretazione

Il segnale a favore dello sbilanciamento è l'opposizione dei gradienti
sui positivi in A6 e il miglioramento del ranking con CE bilanciata.
L'ampiezza dello step, RMSNorm e la polarizzazione degli score
contribuiscono alla dinamica osservata. Due epoche e un seed non
attribuiscono il fallimento a uno solo di questi fattori. Il prior da
solo e la loss fattorizzata non giustificano una run lunga. B2 è il
candidato più informativo per una conferma breve a 10 epoche
contro B0 allo stesso budget: ha il migliore recall top-k fra le
ablazioni valutate e isola il bilanciamento dalla densità iniziale.
B3 è un controllo secondario se si vuole verificare l'interazione
con il prior. Prima di 20 o 50 epoche, chiedere un segnale congiunto
di ranking, recall, errori sotto il controllo no bond e exact match,
con calibrazione verificata su molecole distinte.

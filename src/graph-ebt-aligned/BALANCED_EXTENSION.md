# Continuazione controllata della CE bilanciata

Riferimenti locali `8eed416` e `bee2267`. Entrambi i modelli sono ripresi
dal checkpoint di fine epoca 10 della run MPS, con 2.500 aggiornamenti.
Lo split è quello salvato in `ebt-sparse-heldout-calibration/seed-20261222/split.csv`.
L'analisi verifica di nuovo indice, fingerprint e sottoinsieme assegnato.
Le label di evaluation non selezionano soglia, passo o checkpoint.

## Diagnostica che ha motivato la ripresa

La soglia per il budget nominale .05 è scelta massimizzando il recall
nella metà di calibrazione. A epoca 10 sulla metà di valutazione,
B2 recupera l'1,74% dei legami contro l'1,33% di B0, con .044 contro
.054 falsi legami effettivi per molecola. I tipi corretti medi sono
.024 contro .016, i tipi errati .010 per entrambi. Gli errori medi
sono 1.978 contro 1.996. Esattamente tipizzati 1 contro 0 su 500.
Il risultato è direzionale al budget minimo e si aggiunge al precedente
vantaggio di recall ai budget nominali .10–2. La soglia e il passo
che minimizzano gli errori in calibrazione producono 1.960 errori
per B0 e 1.958 per B2, contro 1.958 del controllo senza aggiunte.
Il vantaggio di ranking ha motivato una continuazione appaiata;
l'evidenza discreta resta un esito separato.

## Ripresa e confronto con l'implementazione ufficiale

I checkpoint contengono stato AdamW, contatori Lightning, RNG della
dinamica e FIFO replay detached da 32.768 entry. Entrambi usavano LR
costante 0,0001 e `lr_schedulers=[]`. La ripresa a 50 epoche
totali non riavvia l'ottimizzatore e non introduce un nuovo schedule.
Lightning segnala la nuova directory dei checkpoint. Il bookkeeping
del callback per la migliore validation CE non viene trasferito
completamente nella nuova directory; le analisi usano solo i
checkpoint a epoche prestabilite e ignorano quel ranking.

Lo smoke CPU ripreso da epoca 1 riproduce esattamente epoca 2 della
run ininterrotta: pesi, AdamW, scheduler vuoto, RNG, replay e traccia
sono identici. Le run MPS conservano gli stessi stati. Non assumiamo
l'identità bit a bit su MPS, perché l'accumulo di indici nel backward
può essere non deterministico.

Il [launcher NLP S2 fissato al commit ufficiale](https://github.com/alexiglad/EBT/blob/19420cbeae655bbf11930219a675ade6897019e8/job_scripts/nlp/pretrain/ebt_s2.sh#L32-L60)
abilita Langevin, alpha randomizzato, lunghezza randomizzata, replay,
truncation, RMSNorm e alpha dipendente dall'energia. I due profili
molecolari A6 mantengono queste opzioni. Si differenziano l'alpha
nominale, il condizionamento sul passo, la definizione per grafo
dell'energia, il replay per contesto identico e il LR fisso.
La traccia misura separatamente alpha base ed effettivo, ampiezza
del rumore, lunghezza, aggiornamenti differenziabili e riusi effettivi.
Non viene attribuito al codice ufficiale il bilanciamento della CE.

## Lettura degli artefatti

`evaluation/epoch-{10,15,20,30,40,50}` raccoglie ranking, threshold,
curve, bootstrap, stratificazioni e paesaggio. La scelta primaria
per ciascuna epoca massimizza F1 in calibrazione. Le politiche
min-errors e low-FP vengono anch'esse scelte interamente in calibrazione.
Si conserva il costo in falsi legami effettivi, che può differire dal
budget nominale. Le colonne `positive_ce` e `negative_ce` sono CE
non pesate sui rispettivi gruppi della metà di evaluation; il training
logger conserva la CE standard e l'obiettivo bilanciato per B2.

Nel confronto dei gradienti usiamo la variabile effettivamente
aggiornata. Nei due A6 è la distribuzione post-softmax, trattata
come score grezzo quando si deriva la CE locale, nello stesso
spazio della derivata ambientale dell'energia. La CE bilanciata
pesa i due gruppi per molecola. Si misura anche la direzione dello
spostamento effettivo dei logits rispetto alla CE nei logits.
Il primo confronto è locale; il secondo include i cambiamenti di
rappresentazione. Gli oracle non guidano mai il refinement.
Il passo 32 è lo stato terminale e non ha un aggiornamento uscente.

`summary/` raccoglie le serie di training, i contatori S2 e la
self-verification. La scelta delle epoche per quest'ultima massimizza
F1 o recall al budget nominale .05 solo in calibrazione. Tutti i
selettori condividono il medesimo pool di ciascun checkpoint.
Il bootstrap è appaiato sulle molecole della metà di evaluation
con soglie congelate; non misura la varianza fra seed di training.
La evaluation resta esplorativa, dato il suo uso ripetuto nello
sviluppo. Il test set resta intatto.

## Risultati sui checkpoint appaiati

B0 e B2 hanno entrambi completato 50 epoche MPS FP32 e 12.500
aggiornamenti totali. Le 40 epoche riprese hanno richiesto 508,7 e
522,4 secondi rispettivamente. Le righe sotto usano le 500 molecole
di valutazione. L'AP è al passo 3 per rendere confrontabili le epoche.
Recall e FP sono quelli effettivi al budget **nominale** .05 con
passo e soglia scelti in calibrazione.

| Epoca | AP B0 | AP B2 | Recall B0 / FP | Recall B2 / FP |
|---:|---:|---:|---:|---:|
| 10 | .1357 | .1977 | 1,33% / .054 | 1,74% / .044 |
| 15 | .1569 | .2046 | 1,74% / .070 | 2,76% / .090 |
| 20 | .1725 | .2132 | 2,25% / .100 | 2,04% / .056 |
| 30 | .1601 | .2141 | 2,35% / .104 | 1,84% / .048 |
| 40 | .1616 | .2127 | 1,94% / .056 | 1,74% / .058 |
| 50 | .1782 | .2133 | 2,96% / .088 | 1,63% / .068 |

A epoca 50, B2 ha MRR .489, Hits@1 .266 e recall oracle@k .263 al
passo 3. B0 ottiene .429, .208 e .217. La CE non pesata al passo 3
scende da .382 a .291 per B0 e da .773 a .625 per B2. Le curve
Lightning salvano CE di training, CE di validation stocastica e
obiettivo di training bilanciato. I grafici usano sia l'epoca sia il
contatore effettivo AdamW.

### Decodifica a epoca 50

| Budget nominale FP | FP B0 | Recall B0 | FP B2 | Recall B2 |
|---:|---:|---:|---:|---:|
| .05 | .088 | 2,96% | .068 | 1,63% |
| .10 | .166 | 3,88% | .134 | 3,78% |
| .25 | .378 | 8,27% | .322 | 7,97% |
| .50 | .716 | 13,38% | .574 | 13,07% |
| 1.0 | 1.228 | 20,22% | 1.188 | 23,39% |
| 2.0 | 2.224 | 32,28% | 2.080 | 33,61% |

B2 mantiene un vantaggio a 1–2 FP nominali; a .05 recupera meno
legami di B0 a fronte di meno falsi positivi effettivi. Rispetto
all'epoca 10, il suo recall al budget .05 cambia di −0,10 punti
percentuali (IC 95% da −1,12 a +0,93). Gli errori aumentano di .028
(IC [.002, .054]), insieme ai falsi positivi. B0 recupera più legami
al budget .05 dopo 50 epoche ma aggiunge anche più falsi legami.

Alla soglia che minimizza gli errori tipizzati in calibrazione, B0
seleziona 32 passi e vale 1.968 errori, B2 seleziona un passo e vale
1.964, contro 1.958 del no-bond. Il saldo medio verificato per
molecola è .014 falsi meno .004 corretti per B0 e .006 falsi meno
zero corretti per B2. Gli IC del saldo sono [-.004, .028] e
[0, .014] rispettivamente. Con il criterio F1, B0 sceglie un passo e
B2 16. B2 ottiene F1 .291 e 4.546 errori contro .264 e 4.840 di B0,
differenza appaiata −.294 (IC [-.450, -.142]). A epoca 10 gli errori
allo stesso criterio erano 4.362 e 4.272 rispettivamente. Il
miglioramento relativo tra i due modelli non supera il controllo no bond.

### Paesaggio e thinking longer

A epoca 50 l'AP di B2 passa da .0755 a step 0 a .2059 a step 1,
.2129 a step 2 e .2131 a step 32. Con la soglia congelata del passo
16, il suo F1 passa da .287 al passo 2 a .291 ai passi 16 e 32.
Il leggero cambiamento dell'operating point non si accompagna a un
guadagno sostanziale nel ranking.

La norma media del gradiente ambientale di B2 è 1,569 al passo 2
e 1,573 al passo 31. La norma dello spostamento effettivo dei
logits scende da 1,048 a .00979; quella del cambiamento di
probabilità da .136 a .00135. Il termine grezzo di discesa ha
norma circa 180 e la correzione di RMSNorm circa 164 al passo 31.
Sommando discesa, rebasing post-softmax e RMSNorm si ricostruisce
lo spostamento effettivo con errore numerico massimo nell'ordine
di 1e-5. Il coseno ambientale con la CE bilanciata locale rimane
circa .206, mentre il coseno del cambiamento effettivo con la CE
nei logits al passo 31 è vicino a zero (−.0018). B0 conserva invece
uno spostamento medio di 3,707 a quel passo. Per B2 i risultati
sono coerenti con una dinamica che si avvicina a uno stato quasi
stazionario, pur mantenendo un gradiente ampio. Attribuire
causalmente il plateau a RMSNorm richiederebbe una specifica
ablation appaiata; la scomposizione descrive solo la traiettoria
effettiva. La differenza fra presence score medi positivi e
negativi di B2 cresce da .024 all'inizializzazione a 1.267 al
passo 2 e rimane circa 1.260 al passo 31. La separazione acquisita
all'inizio non continua a crescere.

### Riscontro dei meccanismi S2

In entrambe le continuazioni i passi 2/3/4 compaiono
3.330/3.307/3.363 volte. Si osservano 10.000 aggiornamenti con
derivata di ordine superiore, esattamente uno per batch. L'alpha
base campionato copre .5–2 e il rumore ha norma L2 media 34,68
per molecola e passo. Gli alpha effettivi misurati variano circa
26,74–653,38 in B0 e 28,42–337,48 in B2; la modulazione dipende
dall'energia di ciascun modello. Le due run usano la stessa
coordinata ambientale, RMSNorm a cinque classi, clipping e LR
fisso. Il replay usa 3.308 proposte su 80.000 visite nelle prime
10 epoche (4,14%) e 17.348 su 320.000 nella continuazione (5,42%)
in ciascun braccio. Lo 0,73% citato in precedenza si riferiva al
pilota da due epoche. Già nella prima epoca ripresa si osservano
414 hit per braccio, assieme al contatore iniziale 2.500 e al
ripristino dell'ottimizzatore.

## Self-verification e decisione

Gli epoch e operating point sono selezionati tra i sei milestone usando
solo calibrazione. La tabella usa 16 proposte per molecola, condivise
dai quattro selettori. Il CSV riporta anche i prefissi 1/2/4/8.

| Arm e scelta | Epoca / passi | Media pool | Energia minima | Confidenza massima | Casuale | Oracle | Copertura oracle esatta | Preferenza pairwise dell'energia |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0, F1 | 50 / 1 | 4.771 | 4.224 | 4.222 | 4.724 | 3.564 | 1,0% | 67,3% |
| B2, F1 | 50 / 16 | 4.546 | 4.546 | 4.546 | 4.546 | 4.546 | 0,2% | non definita |
| B0, FP .05 | 30 / 1 | 2.033 | 1.990 | 1.982 | 2.032 | 1.922 | 0,8% | 72,3% |
| B2, FP .05 | 30 / 2 | 1.988 | 1.982 | 1.986 | 1.984 | 1.960 | 0,4% | 48,5% |

Nel pool B2 a 16 passi, tutte le proposte di una stessa molecola hanno
lo stesso numero di errori. La preferenza pairwise su coppie con qualità
diversa non è definita. Con due passi e budget .05, B2 ha una qualità
media del pool leggermente migliore di B0, ma copertura esatta peggiore
e un oracle che non supera 1.958 errori. L'energia di B2 non mostra un
vantaggio affidabile nel selezionare i candidati dal suo pool.

I risultati supportano soprattutto **B e C**. Aumentare le epoche
migliora alcune misure di ranking, quindi non c'è un plateau generale
già a epoca 10. B2 non mostra un miglioramento appaiato al budget .05
e non supera il controllo no bond neppure con la regola di errore
minimo. La dinamica lunga di B2 perde quasi tutto lo spostamento
effettivo mentre l'energia mantiene un gradiente ampio. Non c'è un
segnale di recupero ad alta precisione a FP effettivi comparabili che
giustifichi confermare ora questi stessi bracci su seed 43 e 44.
Il prossimo esperimento dovrebbe isolare rappresentazione e tipizzazione
delle coppie dalla composizione della dinamica post-softmax con
RMSNorm e alpha energetico. Solo dopo conviene confermare un eventuale
miglioramento su seed e dati rimasti fuori dallo sviluppo.

Verifiche eseguite: Ruff, pytest (61 passati, 12 skip per acceleratori
nel processo di test CPU), smoke CPU ripreso con stati identici,
continuazioni reali MPS FP32 e esecuzione del notebook. Il controllo
finale ha trovato 12.500 aggiornamenti sia nel contatore Lightning
sia negli stati a tensore AdamW, replay clock 12.500, LR invariato
e zero stati di scheduler per entrambi. Gli hash dei checkpoint
originali sono stati ricontrollati.

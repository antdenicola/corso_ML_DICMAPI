# Sillabo — *AI e Data Science per la Progettazione Molecolare dei Materiali: Machine Learning per l'Ingegneria dei Materiali*

**Corso magistrale · 6 CFU · 48 ore frontali (32 lezione + 16 laboratorio)**
Corso di Laurea Magistrale in Ingegneria dei Materiali

---

## 1. Presentazione e collocazione

Il corso introduce il *machine learning* (ML) come strumento di lavoro per
l'ingegnere dei materiali, con un'enfasi marcata sul **lato molecolare**: descrittori
molecolari, proprietà derivate da simulazione, relazioni struttura–proprietà (QSPR/QSAR)
e rappresentazione di molecole e cristalli come **grafi**. L'impianto didattico segue la
progressione del testo *Hands-On Machine Learning* di A. Géron, ma ogni esempio canonico
viene **riadattato a un caso reale dei materiali**: dove il libro classifica fiori o
cifre scritte a mano, qui si predice la temperatura di transizione vetrosa di un polimero,
si classifica una molecola come permeante o non-permeante una membrana, si riconosce una
fase da una micrografia SEM.

Filo conduttore dell'intero corso è il legame fra **simulazione fisica** e **predizione
data-driven**: gli osservabili dei dataset **FreeSolv** (energia libera di idratazione) e
**Lipophilicity** (partizione acqua/ottanolo) vengono letti da due angoli complementari —
il workflow di free energy (Martini, umbrella sampling) e il modello ML addestrato sui
dati. Lo studente impara a vedere il modello statistico non come scatola nera, ma come
**surrogato economico di un calcolo fisico costoso**.

**Lingua:** spiegazioni ed esposizione in italiano; codice, nomi di librerie, output
tecnici e terminologia di ML in inglese.

---

## 2. Prerequisiti

- **Programmazione:** Python di base (variabili, funzioni, cicli; uso elementare di
  `numpy` e `pandas`). Non si richiede esperienza pregressa di machine learning: i
  fondamentali statistici e algoritmici sono introdotti da zero.
- **Discipline dei materiali:** basi di termodinamica e di struttura della materia
  (energia libera, reticoli cristallini, interazioni intermolecolari). Utile ma non
  obbligatoria una prima esposizione alla dinamica molecolare.
- **Matematica:** algebra lineare elementare (vettori, matrici, prodotto matriciale) e
  nozioni di derivata e gradiente. I richiami necessari sono forniti a lezione.

---

## 3. Stack software

| Ambito | Strumenti |
|---|---|
| Linguaggio e analisi dati | Python 3, `numpy`, `pandas`, `matplotlib` |
| Machine learning classico | `scikit-learn` |
| Deep learning | **Keras / TensorFlow 2** |
| Chimica/materiali | `RDKit` (descrittori e fingerprint molecolari), `matminer`, `pymatgen` |
| Graph neural network | `PyTorch Geometric` *oppure* `Spektral` (modulo avanzato) |

> **Nota tecnica ricorrente.** Il codice originale del libro e dei notebook
> `handson-ml` è scritto in **TensorFlow 1.x** (placeholder, sessioni, `tf.Session`).
> Nel corso si usa **TF2/Keras**: a ogni esempio si segnalano le API deprecate e si
> mostra la versione moderna equivalente.

Il **ponte verso la simulazione molecolare** (GROMACS, Martini, hPF-MD) è trattato a
livello concettuale — workflow di free energy, umbrella sampling, force field
coarse-grained — per collegare gli osservabili predetti dal ML ai metodi che li
generano. Non è previsto un laboratorio di simulazione: i dataset di simulazione sono
forniti già pronti.

---

## 4. Learning outcomes

Al termine del corso lo studente sarà in grado di:

**Conoscenza e comprensione**

1. Inquadrare un problema di materiali come task di ML supervisionato (regressione vs
   classificazione) identificando osservabile target, descrittori e funzione di costo.
2. Spiegare la progressione dei metodi di ottimizzazione — Normal Equation, discesa del
   gradiente analitica, differenziazione automatica, optimizer, mini-batch — e
   riconoscerne l'analogia con il fitting di parametri di un force field.
3. Spiegare il funzionamento di alberi di decisione, Random Forest e PCA come alternative
   non lineari e non parametriche ai modelli lineari, e la loro interpretabilità
   (feature importance, varianza spiegata).
4. Descrivere l'architettura di un perceptron, di un MLP e il meccanismo della
   backpropagation, e i principi di una graph neural network.

**Capacità applicative**

5. Costruire descrittori molecolari (fingerprint, descrittori fisico-chimici) e feature
   di materiali a partire da strutture (SMILES, file cristallografici) con RDKit/matminer.
6. Addestrare, validare e confrontare modelli QSPR/QSAR con `scikit-learn` (lineari, alberi,
   Random Forest) e reti neurali con Keras/TF2, controllando overfitting tramite
   regolarizzazione e cross-validation.
7. Riconoscere fasi/microstrutture da immagini (micrografie, diffrattogrammi) con una DNN
   e classificare sistemi cristallini con softmax multi-classe.

**Autonomia di giudizio e collegamento alla fisica**

8. Valutare criticamente affidabilità, dominio di validità e incertezza di un modello
   data-driven, confrontandone le predizioni con il risultato di una simulazione fisica
   (caso FreeSolv / Lipophilicity).

---

## 5. Struttura modulare e mappatura agli esempi di Géron

Ogni modulo parte dall'esempio canonico del libro e lo trasforma in un caso dei materiali.

| # | Modulo | Esempio Géron di partenza | Adattamento materiali (molecolare) | Dataset |
|---|---|---|---|---|
| M0 | Introduzione: ML data-driven nei materiali | — (panoramica) | Workflow struttura→descrittore→proprietà; surrogato della simulazione | — |
| M1 | Descrittori e dati molecolari | Preparazione dataset / feature | Featurization: fingerprint, descrittori fisico-chimici, feature di cristalli | QM9, matminer |
| M2 | Regressione lineare e Normal Equation | Regressione lineare / Normal Equation | **QSPR**: predire Tg di un polimero, densità, energia coesiva da descrittori | matminer, QM9 |
| M3 | Discesa del gradiente | GD manuale → autodiff → optimizer → mini-batch | Fitting di un modello di proprietà; analogia col fitting di parametri di force field / potenziale coarse-grained | QM9, dati MD forniti |
| M4 | Validazione, overfitting, regolarizzazione | Train/test, cross-validation, regolarizzazione | Controllo del dominio di validità di un modello QSPR; ridge/lasso su descrittori correlati | dataset M2 |
| M5 | Alberi di decisione | Decision Trees (classificazione e regressione) | Regole interpretabili di permeabilità BBB; regressione ad albero di $\Delta G_{hyd}$, confronto con OLS/Ridge/Lasso | **BBBP**, **FreeSolv** (dataset già in uso) |
| M6 | Random Forest e metodi ensemble | Bagging, Random Forest, feature importance, cenni AdaBoost/Gradient Boosting | Salto di accuratezza sulla classificazione BBB rispetto al Perceptron; feature importance come lente robusta sui descrittori correlati (filo M1/M4) | **BBBP**, **FreeSolv** |
| M7 | PCA e riduzione della dimensionalità | PCA (proiezione, SVD, varianza spiegata) | Visualizzazione 2D dei fingerprint ECFP e dei descrittori fisico-chimici; quantificare la ridondanza fra descrittori correlati (filo M1/M4) | fingerprint M1, **BBBP**, **FreeSolv** |
| M8 | Dal neurone artificiale al Perceptron | Perceptron / LTU su Iris | Concetto di rete neurale, funzioni di attivazione, classificazione binaria: **permea / non permea** membrana; fase stabile/metastabile | MoleculeNet **BBBP**, dati nanoplastiche-membrana |
| M9 | MLP e backpropagation | MLP / backpropagation | Regressione di proprietà; predire **log P** o altezza di una barriera (PMF) | MoleculeNet **Lipophilicity**, **FreeSolv** |
| M10 | Deep learning con Keras/TF2: immagini | DNN su MNIST | Classificazione da immagini: micrografie **SEM**, diffrattogrammi, snapshot di membrana per fase lipidica | dataset microstrutture/diffrazione |
| M11 | Softmax multi-classe | Softmax multi-classe | Classificare **sistema cristallino / gruppo spaziale**, tipo di polimero | Materials Project (`pymatgen`) |
| M12 | Modulo avanzato: Graph Neural Network | — (oltre il libro) | Molecole e cristalli come **grafi**; proprietà quantomeccaniche | QM9, OC20 |

### Tema ricorrente — *stesso osservabile, due angoli*

I dataset **FreeSolv** e **Lipophilicity** ritornano in più moduli: l'energia libera di
idratazione e il coefficiente di partizione acqua/ottanolo sono calcolabili sia con un
workflow di **free energy** (simulazione Martini + umbrella sampling) sia predicibili con
un modello ML addestrato sui dati. Il confronto fra i due approcci — costo, accuratezza,
trasferibilità — è il filo che unisce M3, M9 e M12.

---

## 6. Distribuzione delle ore

Il monte-ore formale per 6 CFU è di 48 ore (32 lezione + 16 laboratorio). Con l'aggiunta
di Alberi di decisione, Random Forest e PCA, e con l'approfondimento del modulo M8 (dal
neurone artificiale al Perceptron, ora 4h di lezione), il totale nominale dei dodici
moduli supera questa soglia (~60-61h). **Scelta didattica:** il sillabo elenca tutti i moduli per intero;
il ritmo effettivo con cui si passa da un argomento al successivo è calibrato in aula dal
docente in base alla risposta della classe, non tagliato a priori. Le ore in tabella sono
quindi un budget indicativo per modulo, non un vincolo rigido.

| Modulo | Lezione (h) | Laboratorio (h) | Totale |
|---|:--:|:--:|:--:|
| M0 — Introduzione | 2 | 0 | 2 |
| M1 — Descrittori e dati molecolari | 3 | 2 | 5 |
| M2 — Regressione lineare / Normal Equation | 3 | 2 | 5 |
| M3 — Discesa del gradiente | 4 | 2 | 6 |
| M4 — Validazione e overfitting | 2 | 1 | 3 |
| M5 — Alberi di decisione | 3 | 1 | 4 |
| M6 — Random Forest ed ensemble | 3 | 1 | 4 |
| M7 — PCA e riduzione della dimensionalità | 3 | 1 | 4 |
| M8 — Dal neurone artificiale al Perceptron | 4 | 1 | 5 |
| M9 — MLP e backpropagation | 4 | 2 | 6 |
| M10 — Deep learning su immagini (Keras/TF2) | 4 | 2 | 6 |
| M11 — Softmax multi-classe | 3 | 1 | 4 |
| M12 — Graph Neural Network (avanzato) | 4 | 2 | 6 |
| Progetto finale (kick-off + tutoraggio) | 0 | 1 | 1 |
| **Totale nominale** | **42** | **19** | **61** |

Il carico complessivo per 6 CFU (≈150 ore studente) si completa con lo studio individuale
e lo sviluppo del progetto (≈100 ore di lavoro autonomo), a prescindere da quante ore
frontali effettive assorbe ciascun modulo.

---

## 7. Laboratori (un notebook per modulo)

Ogni laboratorio è un notebook eseguibile, con dataset dei materiali e nota sulle API
TF1→TF2 dove pertinente.

- **Lab 1 (M1):** da SMILES a feature — fingerprint ECFP e descrittori RDKit su QM9.
- **Lab 2 (M2):** QSPR lineare per la Tg / densità con Normal Equation e `LinearRegression`.
- **Lab 3 (M3):** discesa del gradiente da zero (manuale → `tf.GradientTape` → optimizer →
  mini-batch); confronto con il fitting di un potenziale coarse-grained. *(Base:
  `Lab3_ESOL_pipeline_ML.ipynb`.)*
- **Lab 4 (M4):** cross-validation, ridge/lasso e curve di apprendimento su descrittori
  correlati.
- **Lab 5 (M5):** alberi di decisione per classificazione (BBBP) e regressione (FreeSolv);
  confronto con OLS/Ridge/Lasso di M2/M4.
- **Lab 6 (M6):** Random Forest, OOB evaluation e feature importance su BBBP/FreeSolv;
  confronto di accuratezza col Perceptron di M8.
- **Lab 7 (M7):** PCA sui fingerprint ECFP di M1 e sui descrittori fisico-chimici;
  visualizzazione 2D, varianza spiegata.
- **Lab 8 (M8):** classificazione permea/non-permea membrana con Perceptron su BBBP.
- **Lab 9 (M9):** MLP in Keras per regressione di log P / FreeSolv; confronto col valore
  da simulazione.
- **Lab 10 (M10):** DNN convoluzionale per classificare micrografie SEM / diffrattogrammi.
- **Lab 11 (M11):** softmax per il sistema cristallino con feature da `pymatgen`.
- **Lab 12 (M12):** GNN su grafi molecolari per una proprietà quantomeccanica di QM9.
  *(Base: `Lab6_GNN_molecole.ipynb`.)*

---

## 8. Metodo didattico

Lezioni frontali con derivazione dei metodi e immediata contestualizzazione ai materiali;
laboratori hands-on in cui lo studente esegue, modifica e interpreta i notebook. Si adotta
sistematicamente lo schema *"esempio del libro → caso dei materiali"*: si parte dal codice
canonico di Géron, lo si porta a TF2/Keras e lo si applica a un dataset molecolare reale.

---

## 9. Valutazione

La valutazione combina un progetto applicativo e una prova finale:

| Componente | Peso | Descrizione |
|---|:--:|---|
| **Progetto di laboratorio** | 50% | Notebook completo su un caso di materiali a scelta (dataset reale): featurization, modello, validazione, confronto con un riferimento fisico/simulativo dove possibile. Consegna + breve relazione. |
| **Prova orale/scritta** | 40% | Domande sui fondamenti (ottimizzazione, architetture, validazione) e discussione critica del progetto. |
| **Esercitazioni in itinere** | 10% | Brevi consegne associate ai laboratori (2–3 nel corso). |

**Soglia:** sufficienza in ciascuna delle due componenti principali (progetto e prova).
Il progetto finale dà la possibilità di approfondire un modulo a scelta, incluso il
modulo avanzato GNN.

**Esempi di progetto** (dettagli in `04_esami_progetti/`): predizione della Tg di una
famiglia di polimeri; classificazione membrana-permeabilità di nanoplastiche; surrogato
ML dell'energia libera di idratazione (FreeSolv) confrontato col workflow Martini.

---

## 10. Materiali di riferimento

- A. Géron, *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow* (testo base).
- Note esplicative del corso (`05_note_markdown/`): Normal Equation e regressione lineare,
  discesa del gradiente (manuale → autodiff → optimizer → mini-batch), LTU/Perceptron,
  Perceptron su Iris, MLP e backpropagation, DNN su MNIST (versione Keras/TF2).
- Notebook originali del repository `handson-ml` (riferimento, da portare a TF2).
- Letteratura di *materials informatics* fornita a lezione (rassegne su ML nella scienza
  dei materiali; workshop didattici di polymer informatics).
- Documentazione: `scikit-learn`, Keras/TF2, RDKit, `matminer`, `pymatgen`,
  `PyTorch Geometric`.

---

*Documento di partenza del progetto "AI e Data Science per la Progettazione Molecolare dei Materiali". Prossimi deliverable: notebook
adattati (uno per modulo), slide per modulo, prove d'esame e progetti.*

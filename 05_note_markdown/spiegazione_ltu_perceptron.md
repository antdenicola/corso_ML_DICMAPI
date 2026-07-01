## L'LTU e l'addestramento del Perceptron

### Cos'è un LTU (Linear Threshold Unit)

Un **LTU** — *unità a soglia lineare* — è la forma più semplice di neurone
artificiale. Fa due cose in sequenza.

**1. Somma pesata degli input** (la parte *lineare*). Ogni input $x_i$ arriva con un
peso $w_i$ associato alla sua connessione, e l'unità somma tutti i contributi:

$$z = w_1 x_1 + w_2 x_2 + \dots + w_n x_n = \mathbf{w}^T \mathbf{x}$$

**2. Funzione a gradino** (la parte *a soglia*). Al risultato $z$ viene applicata una
*step function*, che produce un output "tutto o niente":

$$h_{\mathbf{w}}(\mathbf{x}) = \text{step}(z) = \text{step}(\mathbf{w}^T \mathbf{x})$$

### Schema di un LTU

```
   x1 ──w1──┐
            │
   x2 ──w2──┼──►  z = wᵀx  ──►  step(z)  ──►  ŷ
            │     (somma         (funzione      (output)
   x3 ──w3──┘      pesata)        a gradino)
```

Da sinistra: gli ingressi entrano moltiplicati per i rispettivi pesi; il nodo
centrale calcola la somma pesata $z$ e applica la funzione a gradino; l'output esce a
destra.

### Le funzioni a gradino più comuni

La **Heaviside** restituisce 0 sotto lo zero e 1 da zero in su:

$$\text{heaviside}(z) = \begin{cases} 0 & \text{se } z < 0 \\ 1 & \text{se } z \geq 0 \end{cases}$$

La funzione **sign** restituisce $-1$, $0$ o $+1$ a seconda del segno di $z$. In
entrambi i casi la soglia decide a quale "lato" appartiene il campione.

### Dall'LTU al Perceptron

Un **Perceptron** è semplicemente uno **strato di LTU**, tutti collegati agli stessi
input. Spesso si aggiungono:

- i **neuroni di input** (*input neurons*): neuroni "passa-tutto" che si limitano a
  restituire l'input che ricevono;
- un **neurone di bias** (*bias neuron*): emette sempre 1, e corrisponde alla feature
  extra $x_0 = 1$ che fornisce l'intercetta.

Poiché ogni LTU dello strato è un classificatore binario indipendente, un Perceptron
con più output (es. i 3 della Figura 10-5) è un **classificatore multi-output**: può
classificare lo stesso campione in più classi binarie contemporaneamente.

### Come si addestra un Perceptron

L'addestramento si ispira alla **regola di Hebb** (*le cellule che si attivano insieme
si rafforzano*), ma con una correzione fondamentale: tiene conto dell'**errore**
commesso. Il Perceptron riceve un campione alla volta, produce la sua predizione, e
per ogni output sbagliato rinforza i pesi delle connessioni che avrebbero portato alla
predizione corretta.

La **regola di apprendimento del Perceptron** aggiorna ciascun peso così:

$$w_{i,j}^{\,(\text{next})} = w_{i,j} + \eta \, (y_j - \hat{y}_j)\, x_i$$

dove:

- $w_{i,j}$ = peso della connessione tra l'input $i$ e il neurone di output $j$
- $x_i$ = $i$-esimo valore di input del campione corrente
- $\hat{y}_j$ = output prodotto dal neurone $j$
- $y_j$ = output **target** (desiderato) per il neurone $j$
- $\eta$ = learning rate

**Lettura intuitiva.** Il cuore è il termine d'errore $(y_j - \hat{y}_j)$:

- predizione **corretta** ($\hat{y}_j = y_j$) → errore 0 → il peso **non cambia**;
- ha prodotto **0 ma doveva produrre 1** → errore $+1$ → i pesi degli input attivi
  vengono **aumentati**, così la somma pesata supera più facilmente la soglia;
- ha prodotto **1 ma doveva produrre 0** → errore $-1$ → i pesi vengono **diminuiti**.

Il fattore $x_i$ fa sì che si correggano solo i pesi degli input effettivamente
attivi per quel campione (se $x_i = 0$, quel peso resta invariato): si aggiusta solo
ciò che ha contribuito all'errore.

### Limite e conseguenza storica

Ogni neurone di output decide in modo **indipendente** con una frontiera decisionale
**lineare**, quindi il Perceptron può classificare solo dataset **linearmente
separabili**. Il teorema di convergenza di Rosenblatt garantisce che, se i dati lo
sono, l'algoritmo converge. È proprio questo limite (l'incapacità di risolvere lo
**XOR**) a motivare storicamente il passaggio al **Multi-Layer Perceptron** e alla
backpropagation.

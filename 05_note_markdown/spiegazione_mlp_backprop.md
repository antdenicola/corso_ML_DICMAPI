## Multi-Layer Perceptron e Backpropagation

### L'architettura dell'MLP

Un **Multi-Layer Perceptron (MLP)** è organizzato in strati successivi di neuroni:

- **Strato di input** (*input layer*): neuroni "passa-tutto" che si limitano a
  inoltrare le feature.
- Uno o più **strati nascosti** (*hidden layers*), composti da LTU: sono il vero
  motore di calcolo della rete.
- **Strato di output** (*output layer*), anch'esso di LTU, che produce le predizioni
  finali.

Ogni strato tranne quello di output contiene un **neurone di bias** (che emette sempre
1), e ogni strato è **completamente connesso** (*fully connected*) a quello
successivo: ogni neurone è collegato a tutti i neuroni dello strato seguente. Quando
una rete ha **due o più strati nascosti** si parla di **rete neurale profonda** (*Deep
Neural Network*, DNN).

```
  INPUT          HIDDEN           OUTPUT
  layer          layer            layer

  x1 ●─────┐   ┌──● h1 ──┐
            ╲ ╱          ╲
  x2 ●──────╳────● h2 ────╳───● ŷ1
            ╱ ╲          ╱
 +1 ●─────┘   └──● h3 ──┘   ┌─● ŷ2
 (bias)          ● h4 ──────┘
              +1 ● (bias)

  (ogni neurone è connesso a TUTTI quelli dello strato successivo)
```

### A cosa serve il neurone di bias (e perché è indispensabile)

Il bias dà a ciascun neurone la libertà di **spostare la propria soglia di
attivazione**. Senza di esso, il neurone è costretto a "decidere" sempre intorno allo
zero.

Esempio con un neurone a un solo input $x$, peso $w = 1$ e funzione a gradino:

- **Senza bias:** output $= \text{step}(w \cdot x) = \text{step}(x)$. Si attiva quando
  $x \geq 0$. La soglia è **inchiodata a $x = 0$**: non si può spostare.
- **Con bias $b$:** output $= \text{step}(x + b)$. Si attiva quando $x \geq -b$. Per
  far sì che si attivi solo per $x \geq 3$, basta porre $b = -3$.

È esattamente l'**intercetta** della regressione lineare: $y = wx$ è una retta
costretta a passare per l'origine, mentre $y = wx + b$ può traslare liberamente.
Senza il bias, un'intera rete potrebbe rappresentare solo funzioni che valgono zero
quando tutti gli input sono zero — una limitazione enorme.

### Come si addestra: la backpropagation

La **backpropagation** è discesa del gradiente con un modo efficiente di calcolare i
gradienti. Per ogni mini-batch procede in due passaggi.

**1. Forward pass** (passaggio in avanti): la rete riceve un mini-batch, calcola le
uscite di ogni strato e le passa allo strato successivo, fino all'output finale.
Tutti i risultati intermedi vengono **conservati** perché serviranno dopo. Si misura
poi l'**errore** tramite una funzione di costo.

**2. Backward pass** (passaggio all'indietro): applicando la **regola della catena**
(*chain rule*), la rete calcola quanto ciascuna connessione ha contribuito all'errore
e propaga questo contributo all'indietro, strato per strato, fino allo strato di
input. Alla fine si conosce il gradiente dell'errore rispetto a **ogni singolo peso**,
in modo efficiente con un solo passaggio. È la *reverse-mode autodiff* vista a
proposito di `tf.gradients`.

**3. Passo di discesa del gradiente:** ogni peso viene aggiornato nella direzione che
riduce l'errore:

$$w \leftarrow w - \eta \, \frac{\partial \, \text{Errore}}{\partial w}$$

### Addio funzione a gradino: le funzioni di attivazione

La backpropagation deve calcolare gradienti, quindi le funzioni di attivazione devono
essere **differenziabili**. La funzione a gradino dell'LTU è piatta ovunque (derivata
nulla quasi dappertutto): non c'è alcuna pendenza da "discendere". Per questo nell'MLP
la step function viene **sostituita** da attivazioni differenziabili, tipicamente:

- **Logistica (sigmoide):** $\sigma(z) = \dfrac{1}{1 + e^{-z}}$
- **Tangente iperbolica:** $\tanh(z)$
- **ReLU:** $\text{ReLU}(z) = \max(0, z)$

Sono queste non-linearità a rendere la rete capace di apprendere funzioni complesse:
senza di esse, impilare più strati lineari equivarrebbe a un solo strato lineare. È
proprio questo che permette di risolvere problemi come lo **XOR**, impossibili per il
Perceptron singolo.

---

### Esempio numerico 1 — un forward pass completo

Mini-rete: 2 input → 2 neuroni nascosti → 1 output, attivazione **ReLU**
($\max(0, z)$). Input: $x_1 = 1$, $x_2 = 2$.

**Neurone nascosto $h_1$** — pesi $(0.5, -0.5)$, bias $0$:

$$z_1 = 0.5 \cdot 1 + (-0.5) \cdot 2 + 0 = -0.5 \;\;\Rightarrow\;\; \text{ReLU}(-0.5) = 0$$

**Neurone nascosto $h_2$** — pesi $(1, 1)$, bias $-1$:

$$z_2 = 1 \cdot 1 + 1 \cdot 2 - 1 = 2 \;\;\Rightarrow\;\; \text{ReLU}(2) = 2$$

**Neurone di output** — pesi $(1, 2)$ su $(h_1, h_2)$, bias $0$:

$$z = 1 \cdot 0 + 2 \cdot 2 + 0 = 4 \;\;\Rightarrow\;\; \hat{y} = 4$$

Il bias di $h_2$ ($-1$) ha alzato la soglia: senza quel bias si otterrebbe
$z_2 = 3$ e un output finale diverso.

### Esempio numerico 2 — un passo di backpropagation

Singolo neurone lineare: input $x = 2$, peso $w = 0.5$, target $y = 2.0$. Errore
quadratico $L = (\hat{y} - y)^2$, learning rate $\eta = 0.1$.

Predizione attuale:

$$\hat{y} = w \cdot x = 0.5 \cdot 2 = 1.0 \qquad L = (1.0 - 2.0)^2 = 1.0$$

Gradiente rispetto a $w$ (regola della catena):

$$\frac{\partial L}{\partial w} = 2(\hat{y} - y) \cdot x = 2(1.0 - 2.0) \cdot 2 = -4$$

Aggiornamento del peso:

$$w \leftarrow w - \eta \frac{\partial L}{\partial w} = 0.5 - 0.1 \cdot (-4) = 0.9$$

Nuova predizione: $\hat{y} = 0.9 \cdot 2 = 1.8$, nuovo errore
$(1.8 - 2.0)^2 = 0.04$ — molto più piccolo. Un solo passo ha avvicinato la predizione
al target; ripetendo per molti campioni ed epoche, ecco l'addestramento.

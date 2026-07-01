## Mini-batch gradient descent con placeholder e optimizer (TensorFlow 1.x)

Questo blocco introduce **due novità** rispetto ai precedenti: l'uso degli
**optimizer pronti** di TensorFlow e soprattutto il passaggio al **mini-batch
gradient descent** tramite i **placeholder**.

> **Nota sul codice.** Nella versione incollata due coppie di righe risultavano
> "fuse" da un errore di copia-incolla. La versione corretta è:
>
> ```python
> n_epochs = 1000
> learning_rate = 0.01
> reset_graph()
>
> X = tf.placeholder(tf.float32, shape=(None, n + 1), name="X")
> y = tf.placeholder(tf.float32, shape=(None, 1), name="y")
> theta = tf.Variable(tf.random_uniform([n + 1, 1], -1.0, 1.0, seed=42), name="theta")
> ```

### Optimizer al posto del calcolo manuale

```python
optimizer = tf.train.GradientDescentOptimizer(learning_rate=learning_rate)
training_op = optimizer.minimize(mse)
```

Queste due righe sostituiscono **tutto** ciò che prima si faceva a mano: sia il
calcolo del gradiente (`tf.gradients` o la formula analitica) sia il passo di
aggiornamento (`tf.assign`). `optimizer.minimize(mse)` internamente calcola il
gradiente di `mse` rispetto a tutte le variabili addestrabili (qui solo `theta`) e
crea l'operazione che le aggiorna. Il risultato è lo stesso passo di discesa del
gradiente di prima:

$$\theta \leftarrow \theta - \eta \, \nabla_\theta \, \text{MSE}(\theta)$$

solo che ora è incapsulato. Cambiare metodo di ottimizzazione (es.
`MomentumOptimizer`, `AdamOptimizer`) diventa questione di una riga.

### Placeholder al posto delle costanti

```python
X = tf.placeholder(tf.float32, shape=(None, n + 1), name="X")
y = tf.placeholder(tf.float32, shape=(None, 1), name="y")
```

Questa è la differenza concettuale più importante. Prima `X` e `y` erano
`tf.constant`: l'intero dataset era "cablato" nel grafo e usato tutto a ogni
iterazione (batch gradient descent). Ora sono **placeholder**: contenitori vuoti il
cui valore viene fornito **al momento dell'esecuzione**, tramite il `feed_dict`. Il
`None` nella shape significa "dimensione non ancora nota", e serve proprio perché a
ogni iterazione si passa un numero parziale di righe — un mini-batch — invece
dell'intero dataset.

### La funzione che estrae i mini-batch

```python
def fetch_batch(epoch, batch_index, batch_size):
    np.random.seed(epoch * n_batches + batch_index)
    indices = np.random.randint(m, size=batch_size)
    X_batch = scaled_housing_data_plus_bias[indices]
    y_batch = housing.target.reshape(-1, 1)[indices]
    return X_batch, y_batch
```

Ad ogni chiamata estrae un sottoinsieme casuale di `batch_size` campioni (qui 100)
dal dataset. Il `seed` dipende da epoca e indice del batch, così l'estrazione è
**riproducibile** ma diversa a ogni batch. Restituisce la fetta di feature `X_batch`
e i target corrispondenti `y_batch`.

> **Nota:** con `np.random.randint` il campionamento è **con reimmissione**, quindi
> un batch può contenere righe ripetute e non tutti i campioni vengono
> necessariamente visti a ogni epoca. È una semplificazione didattica; nella pratica
> si tende a permutare gli indici e scorrerli senza ripetizioni.

### Il doppio ciclo di training

```python
for epoch in range(n_epochs):              # n_epochs = 10
    for batch_index in range(n_batches):   # n_batches = ceil(m / batch_size)
        X_batch, y_batch = fetch_batch(epoch, batch_index, batch_size)
        sess.run(training_op, feed_dict={X: X_batch, y: y_batch})
```

Qui sta il cuore del mini-batch GD. Per ogni epoca si scorrono tutti gli `n_batches`
batch; per ciascuno si recupera il mini-batch e si esegue `training_op`
**alimentando i placeholder** con `feed_dict`. Quindi `theta` viene aggiornato **una
volta per batch**, non una volta per epoca: con $n\_batches = \lceil m / \text{batch\_size} \rceil \approx 207$
batch e 10 epoche si hanno circa 2070 aggiornamenti, anche se ogni passo usa solo 100
righe invece di tutte e 20640.

> **Nota:** `n_epochs` è definito due volte. Il primo valore `1000` viene
> **sovrascritto** dal secondo, `10`, che è quello effettivamente usato.

### Perché il mini-batch

Il **batch GD** usa tutto il dataset a ogni passo: preciso ma costoso, e impossibile
se i dati non entrano in memoria. Lo **stochastic GD** usa un solo campione:
velocissimo ma molto rumoroso. Il **mini-batch GD** è il compromesso usato in pratica
in tutto il deep learning: passi più frequenti e meno costosi del batch completo, ma
più stabili del singolo campione, e sfrutta bene la parallelizzazione su GPU.

| Metodo | Campioni per passo | Caratteristiche |
|---|---|---|
| Batch GD | tutti ($m$) | preciso, costoso, serve tutto in memoria |
| Stochastic GD | 1 | veloce, molto rumoroso |
| Mini-batch GD | un sottoinsieme (es. 100) | compromesso, ottimo su GPU |

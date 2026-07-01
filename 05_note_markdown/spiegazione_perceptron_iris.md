## Il Perceptron di Scikit-Learn sul dataset Iris

Scikit-Learn fornisce una classe `Perceptron` che implementa una rete a **singolo
strato di LTU**. Questo esempio la applica al dataset Iris.

### Caricamento e selezione dei dati

```python
iris = load_iris()
X = iris.data[:, (2, 3)]                  # lunghezza e larghezza del petalo
y = (iris.target == 0).astype(int)        # è Iris Setosa?
```

Carica il dataset Iris e seleziona **solo due feature**: le colonne 2 e 3, cioè
*lunghezza* e *larghezza del petalo*. Usarne solo due semplifica il problema e permette
di visualizzare la frontiera decisionale su un piano.

La riga su `y` trasforma il problema in una **classificazione binaria**:
`iris.target` contiene tre classi (0 = Setosa, 1 = Versicolor, 2 = Virginica), ma
`(iris.target == 0)` produce un array di `True`/`False` ("è Setosa?"), convertito in
1/0 da `.astype(int)`. Il modello deve quindi solo distinguere *Setosa* da
*non-Setosa* — un compito **linearmente separabile**, perfetto per un Perceptron.

> **Nota.** Il Perceptron funziona solo se le classi sono separabili da una retta. La
> Setosa è nettamente separabile dalle altre due nel piano dei petali, quindi qui la
> condizione è soddisfatta.

### Addestramento e predizione

```python
per_clf = Perceptron(random_state=42)
per_clf.fit(X, y)
y_pred = per_clf.predict([[2, 0.5]])
```

Crea il classificatore (`random_state=42` per riproducibilità), lo addestra con
`fit(X, y)` applicando internamente la **regola di apprendimento del Perceptron**:

$$w_{i,j}^{\,(\text{next})} = w_{i,j} + \eta \, (y_j - \hat{y}_j)\, x_i$$

e infine predice la classe di un nuovo fiore con petalo lungo 2 cm e largo 0.5 cm. Per
questi valori `y_pred` risulta `[1]`, cioè il modello lo classifica come **Setosa**.

### Osservazioni importanti

- **È un caso particolare di SGD.** Il `Perceptron` di Scikit-Learn è equivalente a un
  `SGDClassifier` con gli iperparametri `loss="perceptron"`,
  `learning_rate="constant"`, `eta0=1`, `penalty=None` (nessuna regolarizzazione). Non
  è quindi un algoritmo a sé, ma un caso particolare della discesa del gradiente
  stocastica.

- **Niente probabilità.** A differenza della regressione logistica, il Perceptron
  **non** restituisce una probabilità di classe, ma solo una decisione netta (0 o 1) in
  base al lato della frontiera in cui cade il punto. Per questo, in molti casi, la
  regressione logistica è preferibile.

### Nota sul codice (NumPy recente)

`np.int` è **deprecato** e nelle versioni recenti di NumPy (≥ 1.24) genera un errore.
Se esegui il notebook oggi, sostituiscilo con `int` normale:

```python
y = (iris.target == 0).astype(int)        # è Iris Setosa?
```

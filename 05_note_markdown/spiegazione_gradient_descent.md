## Regressione lineare con la discesa del gradiente (TensorFlow 1.x)

Questo blocco esegue la stessa regressione lineare sul dataset *California Housing*,
ma invece della formula chiusa (Normal Equation) usa la **discesa del gradiente
(batch gradient descent)** con i gradienti calcolati **analiticamente a mano**.

### Standardizzazione delle feature

```python
scaler = StandardScaler()
scaled_housing_data = scaler.fit_transform(housing.data)
scaled_housing_data_plus_bias = np.c_[np.ones((m, 1)), scaled_housing_data]
```

`StandardScaler` trasforma ogni feature in modo che abbia **media 0** e **deviazione
standard 1**:

$$x'_j = \frac{x_j - \mu_j}{\sigma_j}$$

Questo passaggio qui è **essenziale**, non cosmetico: la discesa del gradiente
converge male (lentamente o in modo instabile) se le feature hanno scale molto
diverse, perché la "ciotola" della funzione costo diventa molto allungata. Con la
Normal Equation invece non serviva, perché lì non c'è iterazione.

Nota un dettaglio: la colonna di bias (uno) viene aggiunta **dopo** lo scaling,
quindi resta a 1 e non viene standardizzata.

I quattro `print` servono a controllare il risultato:

- `mean(axis=0)` → media per colonna: ci si aspetta $[1, \approx 0, \approx 0, \dots]$
  (il bias resta 1, le feature scalate hanno media $\approx 0$, tipo `1e-15`).
- `mean(axis=1)` → media per riga (un numero per ciascun campione).
- `mean()` → media globale di tutta la matrice.
- `shape` → $(20640, 9)$, cioè 8 feature + 1 colonna di bias.

### Costruzione del grafo

```python
X = tf.constant(scaled_housing_data_plus_bias, dtype=tf.float32, name="X")
y = tf.constant(housing.target.reshape(-1, 1), dtype=tf.float32, name="y")
theta = tf.Variable(tf.random_uniform([n + 1, 1], -1.0, 1.0, seed=42), name="theta")
```

La differenza chiave rispetto alla Normal Equation è che `theta` ora è una
**`tf.Variable`**, non il risultato di un calcolo: è un parametro che verrà
aggiornato a ogni iterazione. Viene inizializzato con valori casuali uniformi in
$[-1, 1]$, con `seed=42` per rendere il risultato riproducibile.

```python
y_pred = tf.matmul(X, theta, name="predictions")
error = y_pred - y
mse = tf.reduce_mean(tf.square(error), name="mse")
gradients = 2/m * tf.matmul(tf.transpose(X), error)
training_op = tf.assign(theta, theta - learning_rate * gradients)
```

Qui si definisce tutta la logica del modello e dell'ottimizzazione.

**Predizioni** (modello lineare in forma matriciale):

$$\hat{y} = X\theta$$

**Errore** (vettore degli scarti, forma $m \times 1$):

$$\text{error} = \hat{y} - y = X\theta - y$$

**Funzione costo** — errore quadratico medio (MSE), la quantità da minimizzare:

$$\text{MSE}(\theta) = \frac{1}{m} \sum_{i=1}^{m} \left( \hat{y}^{(i)} - y^{(i)} \right)^2$$

**Gradiente dell'MSE rispetto a $\theta$**, calcolato analiticamente:

$$\nabla_\theta \, \text{MSE}(\theta) = \frac{2}{m} X^T (X\theta - y) = \frac{2}{m} X^T \cdot \text{error}$$

**Passo di aggiornamento** (`tf.assign` riscrive `theta`): a ogni iterazione i
parametri si muovono nella direzione opposta al gradiente, con ampiezza regolata dal
learning rate $\eta$:

$$\theta \leftarrow \theta - \eta \, \nabla_\theta \, \text{MSE}(\theta)$$

### Esecuzione (la sessione)

```python
init = tf.global_variables_initializer()

with tf.Session() as sess:
    sess.run(init)
    for epoch in range(n_epochs):
        if epoch % 100 == 0:
            print("Epoch", epoch, "MSE =", mse.eval())
        sess.run(training_op)
    best_theta = theta.eval()
```

`init` inizializza la variabile `theta` con i valori casuali. Poi, dentro la
sessione: si esegue l'inizializzazione e, per `n_epochs` epoche (1000), si esegue
`training_op`, che aggiorna $\theta$ una volta per epoca usando l'**intero** dataset
(da qui il termine *batch*). Ogni 100 epoche stampa l'MSE, così si vede la funzione
costo diminuire progressivamente man mano che il modello migliora. Alla fine
`best_theta` raccoglie i parametri finali.

### Note importanti

- **Gradiente scritto a mano.** Qui il gradiente usa la formula analitica. È utile
  per capire cosa succede sotto, ma è anche il limite di questo approccio: per modelli
  più complessi diventa impraticabile. Negli esempi successivi questa riga viene
  sostituita prima da `tf.gradients(mse, [theta])` (differenziazione automatica) e poi
  da un optimizer già pronto (`GradientDescentOptimizer`), che fanno lo stesso lavoro
  senza scrivere la formula.

- **È codice TensorFlow 1.x.** In TF2 cambierebbero diverse cose: niente
  `tf.Session`, esecuzione eager (immediata), `tf.global_variables_initializer()` non
  più necessaria, ecc.

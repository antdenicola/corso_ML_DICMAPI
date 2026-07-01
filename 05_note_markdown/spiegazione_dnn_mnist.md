## Una DNN su MNIST: dall'API Estimator a Keras (TF2)

Questo è il primo esempio in cui si addestra una vera **rete profonda** (due strati
nascosti) su un problema reale — il riconoscimento di cifre scritte a mano **MNIST** —
usando un'API ad alto livello che nasconde placeholder, sessioni e loop di training.

### Caricamento e preparazione di MNIST

```python
(X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()
X_train = X_train.astype(np.float32).reshape(-1, 28*28) / 255.0
X_test  = X_test.astype(np.float32).reshape(-1, 28*28) / 255.0
y_train = y_train.astype(np.int32)
y_test  = y_test.astype(np.int32)
```

MNIST sono 70.000 immagini 28×28 in scala di grigi (60k train + 10k test). Ogni
immagine viene:

- **appiattita** da matrice 28×28 a vettore di 784 valori (`reshape(-1, 28*28)`):
  l'MLP vuole un vettore di input, non una griglia 2D;
- **normalizzata** dividendo per 255, così i pixel passano da $[0, 255]$ a $[0, 1]$:
  feature su scala piccola e uniforme aiutano la convergenza della discesa del
  gradiente.

Le etichette diventano interi (`int32`), cioè la cifra 0–9 di ciascuna immagine. I
primi 5.000 campioni vengono messi da parte come **validation set**, lasciando 55.000
per il training.

### La rete: 784 → 300 → 100 → 10

```
  784        300         100         10
 input  →   hidden   →   hidden   →  output
 (pixel)    (ReLU)       (ReLU)      (softmax)
```

- **2 strati nascosti** (300 e 100 neuroni) → è una **Deep Neural Network**.
- **10 neuroni di output**, uno per cifra, con attivazione **softmax**.
- Attivazione **ReLU** sugli strati nascosti, loss **cross-entropy**, e
  backpropagation: tutto gestito automaticamente.

### La softmax (strato di output multi-classe)

La softmax è la generalizzazione multi-classe della logistica: trasforma i 10
punteggi grezzi (*logits*) $z_k$ in probabilità che sommano a 1. Per la classe $k$:

$$\hat{p}_k = \text{softmax}(z)_k = \frac{e^{z_k}}{\displaystyle\sum_{j=1}^{10} e^{z_j}}$$

La predizione finale è la classe con probabilità più alta:
$\hat{y} = \arg\max_k \hat{p}_k$.

La funzione di costo associata è la **cross-entropy**. Con etichette intere (non
one-hot) si riduce al logaritmo negativo della probabilità assegnata alla classe
corretta $y$:

$$L = -\log\big(\hat{p}_{y}\big)$$

Più il modello è "sicuro e giusto" ($\hat{p}_y \to 1$), più la loss tende a 0; se
sbaglia con sicurezza ($\hat{p}_y \to 0$), la loss esplode.

---

### Versione moderna in Keras (TF2)

L'API `Estimator` del libro è **deprecata** e nelle versioni recenti di TensorFlow
(≥ 2.16) è stata **rimossa**. La versione equivalente in `tf.keras` è anche più breve
e diretta:

```python
import numpy as np
import tensorflow as tf

# Caricamento e preparazione di MNIST
(X_train_full, y_train_full), (X_test, y_test) = tf.keras.datasets.mnist.load_data()
X_train_full = X_train_full.astype(np.float32).reshape(-1, 28*28) / 255.0
X_test       = X_test.astype(np.float32).reshape(-1, 28*28) / 255.0
y_train_full = y_train_full.astype(np.int32)
y_test       = y_test.astype(np.int32)

X_valid, X_train = X_train_full[:5000], X_train_full[5000:]
y_valid, y_train = y_train_full[:5000], y_train_full[5000:]

# Rete: 784 -> 300 -> 100 -> 10
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(28*28,)),
    tf.keras.layers.Dense(300, activation="relu"),
    tf.keras.layers.Dense(100, activation="relu"),
    tf.keras.layers.Dense(10,  activation="softmax"),
])

model.compile(
    loss="sparse_categorical_crossentropy",   # etichette intere (non one-hot)
    optimizer="adam",
    metrics=["accuracy"],
)

# Addestramento
history = model.fit(
    X_train, y_train,
    epochs=40, batch_size=50,
    validation_data=(X_valid, y_valid),
)

# Valutazione
test_loss, test_acc = model.evaluate(X_test, y_test)
print(f"Test accuracy: {test_acc:.4f}")

# Predizioni
y_proba = model.predict(X_test)       # (10000, 10): probabilità softmax
y_pred  = y_proba.argmax(axis=1)      # cifra predetta per immagine
print("Prima predizione:", y_pred[0])
print("Probabilità prima immagine:", y_proba[0])
```

**Corrispondenze con il codice del libro:**

| Estimator (TF1) | Keras (TF2) |
|---|---|
| `hidden_units=[300, 100]` | due `Dense(300)` e `Dense(100)`, attivazione `relu` |
| `n_classes=10` | `Dense(10, activation="softmax")` |
| cross-entropy interna | `loss="sparse_categorical_crossentropy"` |
| `numpy_input_fn` + `train` | `model.fit(..., epochs, batch_size)` |
| `evaluate` | `model.evaluate` |
| `predict` (generatore di dict) | `model.predict` (array di probabilità) |

**Note:**

- Il `DNNClassifier` usava di default l'ottimizzatore **Adagrad** (`learning_rate=0.05`).
  Qui si usa **Adam**, standard moderno che converge bene. Per restare fedeli:
  `optimizer=tf.keras.optimizers.Adagrad(learning_rate=0.05)`.
- 40 epoche su 55.000 immagini sono molte: si raggiunge ~98% di accuratezza molto
  prima, quindi si possono ridurre (es. `epochs=10`) per andare più veloci.

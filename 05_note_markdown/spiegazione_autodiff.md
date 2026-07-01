## Discesa del gradiente con differenziazione automatica (TensorFlow 1.x)

Questo blocco è quasi identico al precedente — stessa discesa del gradiente, stesso
dataset standardizzato, stesso ciclo di training — con **una sola differenza
fondamentale**: il gradiente non è più calcolato a mano con la formula analitica, ma
da TensorFlow tramite **differenziazione automatica (autodiff)**.

### La riga che cambia tutto

```python
gradients = tf.gradients(mse, [theta])[0]
```

Nel blocco precedente questa riga era:

```python
gradients = 2/m * tf.matmul(tf.transpose(X), error)
```

cioè la formula analitica del gradiente dell'MSE, derivata a penna. Qui invece
`tf.gradients(mse, [theta])` chiede a TensorFlow di calcolare automaticamente il
gradiente di `mse` rispetto a `theta`, percorrendo il grafo computazionale
all'indietro (è essenzialmente la **backpropagation**: la *reverse-mode autodiff*).
Il risultato è una lista (un gradiente per ciascuna variabile passata nella lista
`[theta]`), e con `[0]` si prende l'unico elemento.

Il punto chiave: il valore numerico calcolato è **lo stesso** di prima. Cambia solo
il *come*. Infatti, derivando

$$\text{MSE}(\theta) = \frac{1}{m} \sum_{i=1}^{m} \left( X^{(i)}\theta - y^{(i)} \right)^2$$

si ottiene esattamente

$$\nabla_\theta \, \text{MSE}(\theta) = \frac{2}{m} X^T (X\theta - y)$$

che è ciò che prima si scriveva a mano. `tf.gradients` arriva allo stesso risultato
senza bisogno di conoscere la formula.

### Perché è importante

Per l'MSE la derivata è facile e si scrive in una riga. Ma il vantaggio dell'autodiff
esplode appena il modello si complica: per una rete neurale profonda con tanti strati
e non-linearità, calcolare il gradiente a mano sarebbe lunghissimo e soggetto a
errori. La *reverse-mode autodiff* calcola tutti i gradienti rispetto a tutti i
parametri in **un solo passaggio all'indietro** sul grafo, qualunque sia la
complessità del modello. È questo meccanismo che rende addestrabili le reti neurali.

### Tutto il resto è identico

Il modello, l'errore, l'MSE e il passo di aggiornamento manuale con `tf.assign`

$$\hat{y} = X\theta \qquad \text{error} = X\theta - y$$

$$\theta \leftarrow \theta - \eta \, \nabla_\theta \, \text{MSE}(\theta)$$

e il ciclo di 1000 epoche con la sessione sono esattamente gli stessi del blocco
precedente. Anche il risultato finale `best_theta` sarà sostanzialmente identico
(stesso `seed=42`, stesso learning rate), a meno di differenze numeriche
trascurabili. In fondo c'è solo un `print` in più dei parametri finali.

### Nota importante

Qui l'aggiornamento di $\theta$ è **ancora manuale** (`tf.assign`): l'autodiff
sostituisce solo il *calcolo* del gradiente, non il passo di ottimizzazione. Nel
blocco successivo anche quel passo viene delegato a un optimizer pronto
(`GradientDescentOptimizer`).

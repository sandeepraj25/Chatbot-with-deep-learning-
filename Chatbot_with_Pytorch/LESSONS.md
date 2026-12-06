# 🎓 Master Deep Learning & NLP with Chatbot_with_Pytorch
### *A Comprehensive Academic & Practical Course by Sandeep Raj*

---

## 📚 Table of Contents
1. [Module 1: Foundations of Natural Language Processing (NLP)](#module-1-foundations-of-natural-language-processing-nlp)
   - 1.1 Text Tokenization Mechanics
   - 1.2 Morphological Normalization & Porter Stemming
   - 1.3 Vector Space Models: Bag-of-Words (BoW)
2. [Module 2: Deep Neural Network Intent Classification Architecture](#module-2-deep-neural-network-intent-classification-architecture)
   - 2.1 Multi-Layer Perceptrons (MLP) for NLP
   - 2.2 Non-Linear Activations (ReLU)
   - 2.3 Regularization with Dropout
   - 2.4 Softmax Probability Distribution & Logits
3. [Module 3: Loss Optimization & Training Dynamics in PyTorch](#module-3-loss-optimization--training-dynamics-in-pytorch)
   - 3.1 Cross-Entropy Loss Mathematical Derivation
   - 3.2 Backpropagation & Adaptive Moment Estimation (Adam)
   - 3.3 Mini-Batch Training with `Dataset` & `DataLoader`
   - 3.4 Seed Determinism & Convergence Diagnostics
4. [Module 4: Contextual Dialogue Engine & Production Deployment](#module-4-contextual-dialogue-engine--production-deployment)
   - 4.1 Confidence Gating & Out-of-Distribution (OOD) Queries
   - 4.2 Building a High-Performance Terminal CLI
   - 4.3 Desktop GUI Engineering with Tkinter
   - 4.4 Packaging Standalone Executables with PyInstaller
5. [Module 5: Custom Domain Extension & Exercises](#module-5-custom-domain-extension--exercises)

---

## Module 1: Foundations of Natural Language Processing (NLP)

![NLP Pipeline](assets/nlp_pipeline.png)

Computers cannot process raw human text directly; strings must be systematically converted into structured mathematical tensors. Our Natural Language Processing pipeline operates in three discrete stages:

### 1.1 Text Tokenization Mechanics
**Tokenization** is the process of breaking a continuous stream of text into discrete linguistic units called *tokens* (words, punctuation, numbers).

In [`nltk_utils.py`](nltk_utils.py):
```python
def tokenize(sentence: str) -> list[str]:
    return nltk.word_tokenize(sentence)
```

**Example:**
- **Input**: `"Hello, how can I help you today?"`
- **Output**: `['Hello', ',', 'how', 'can', 'I', 'help', 'you', 'today', '?']`

---

### 1.2 Morphological Normalization & Porter Stemming
In natural language, words appear in various inflected forms (e.g., *"running"*, *"runs"*, *"ran"*). **Stemming** strips grammatical suffixes to extract the base morphological root.

We utilize the **Porter Stemmer** algorithm:
```python
stemmer = PorterStemmer()

def stem(word: str) -> str:
    return stemmer.stem(word.lower())
```

**Examples:**
- `stem("organize")` $\rightarrow$ `"organ"`
- `stem("organizing")` $\rightarrow$ `"organ"`
- `stem("organizes")` $\rightarrow$ `"organ"`
- `stem("deliveries")` $\rightarrow$ `"deliveri"`

---

### 1.3 Vector Space Models: Bag-of-Words (BoW)
A **Bag-of-Words (BoW)** model is a vector representation that maps arbitrary text into a fixed-length numerical vector based on a predefined vocabulary $V = [w_1, w_2, \dots, w_N]$.

For a tokenized sentence $S$, the $i$-th element of vector $\vec{x}$ is defined as:

$$\vec{x}_i = \begin{cases} 1 & \text{if } w_i \in S \\ 0 & \text{otherwise} \end{cases}$$

```python
def bag_of_words(tokenized_sentence: list[str], words: list[str]) -> np.ndarray:
    sentence_words = [stem(word) for word in tokenized_sentence]
    bag = np.zeros(len(words), dtype=np.float32)
    for idx, w in enumerate(words):
        if w in sentence_words:
            bag[idx] = 1.0
    return bag
```

---

## Module 2: Deep Neural Network Intent Classification Architecture

![Neural Network Architecture](assets/neural_network_architecture.png)

### 2.1 Multi-Layer Perceptrons (MLP) for NLP
Our intent classifier is implemented in PyTorch as a Feed-Forward Deep Neural Network (`NeuralNet` in [`model.py`](model.py)).

Mathematically, the forward pass for an input vector $\vec{x} \in \mathbb{R}^{d_{\text{in}}}$ is formulated as:

$$\mathbf{h}_1 = \text{ReLU}(\mathbf{W}_1 \vec{x} + \mathbf{b}_1)$$

$$\mathbf{h}_1' = \text{Dropout}(\mathbf{h}_1, p)$$

$$\mathbf{h}_2 = \text{ReLU}(\mathbf{W}_2 \mathbf{h}_1' + \mathbf{b}_2)$$

$$\mathbf{h}_2' = \text{Dropout}(\mathbf{h}_2, p)$$

$$\mathbf{z} = \mathbf{W}_3 \mathbf{h}_2' + \mathbf{b}_3$$

Where:
- $\mathbf{W}_1 \in \mathbb{R}^{h \times d_{\text{in}}}$, $\mathbf{W}_2 \in \mathbb{R}^{h \times h}$, $\mathbf{W}_3 \in \mathbb{R}^{C \times h}$
- $d_{\text{in}}$ is the vocabulary dimension ($124$).
- $h$ is the hidden layer dimension ($16$).
- $C$ is the number of intent classes ($13$).
- $\mathbf{z} \in \mathbb{R}^C$ represents the unnormalized logits.

```python
class NeuralNet(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_classes: int, dropout_rate: float = 0.05):
        super(NeuralNet, self).__init__()
        self.l1 = nn.Linear(input_size, hidden_size)
        self.l2 = nn.Linear(hidden_size, hidden_size)
        self.l3 = nn.Linear(hidden_size, num_classes)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.l1(x))
        out = self.dropout(out)
        out = self.relu(self.l2(out))
        out = self.dropout(out)
        out = self.l3(out)
        return out
```

---

### 2.2 Activation Function: Rectified Linear Unit (ReLU)
The **ReLU** activation function is defined as:

$$\text{ReLU}(z) = \max(0, z)$$

**Why ReLU over Sigmoid or Tanh?**
1. **Prevents Vanishing Gradients**: Derivative is $1$ for all $z > 0$, allowing error gradients to propagate efficiently through deep layers.
2. **Computational Efficiency**: Requires only a simple thresholding operation rather than expensive exponentials.
3. **Sparse Representation**: Naturally sets negative activations to zero, mimicking biological neural sparseness.

---

### 2.3 Regularization with Dropout
During training, **Dropout** randomly sets a fraction $p$ of hidden neuron activations to zero at each forward pass. This prevents co-adaptation among features and forces the network to learn robust, generalizable patterns rather than memorizing exact training sentences.

---

### 2.4 Softmax Probability Distribution
To convert raw output logits $\mathbf{z} = [z_1, z_2, \dots, z_C]$ into calibrated probabilities $\hat{\mathbf{y}} = [p_1, p_2, \dots, p_C]$, we apply the **Softmax** function:

$$p_i = \frac{e^{z_i}}{\sum_{j=1}^C e^{z_j}} \quad \text{where } \sum_{i=1}^C p_i = 1$$

---

## Module 3: Loss Optimization & Training Dynamics in PyTorch

### 3.1 Cross-Entropy Loss
For a true class label $y \in \{1, \dots, C\}$ and predicted class probabilities $\hat{\mathbf{y}}$, the **Cross-Entropy Loss** $\mathcal{L}$ is defined as:

$$\mathcal{L}(\mathbf{y}, \hat{\mathbf{y}}) = -\sum_{i=1}^C y_i \log(\hat{y}_i) = -\log\left(\frac{e^{z_y}}{\sum_{j=1}^C e^{z_j}}\right)$$

PyTorch's `nn.CrossEntropyLoss()` combines `nn.LogSoftmax()` and `nn.NLLLoss()` in a single mathematically stable layer.

---

### 3.2 Adam Optimizer (Adaptive Moment Estimation)
We optimize network parameters $\theta$ using **Adam**, which computes individual adaptive learning rates for different parameters by estimating the first moment (mean) $m_t$ and second uncentered moment (variance) $v_t$ of the gradients:

$$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t$$

$$v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$

$$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}$$

$$\theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{\hat{v}_t} + \epsilon} \hat{m}_t$$

Where default hyperparameters are $\eta = 0.001$, $\beta_1 = 0.9$, $\beta_2 = 0.999$, and $\epsilon = 10^{-8}$.

---

## Module 4: Contextual Dialogue Engine & Production Deployment

### 4.1 Confidence Gating
A major flaw in naive classification bots is answering arbitrary or out-of-domain queries with high false confidence. Our system implements a **Confidence Threshold Gate**:

```python
probs = torch.softmax(output, dim=1)
prob, predicted = torch.max(probs, dim=1)

if prob.item() >= threshold:
    # High confidence -> Output matched intent response
    return random.choice(intent["responses"])
else:
    # Low confidence -> Trigger safe fallback response
    return "I'm not completely sure I understood that. Could you rephrase?"
```

---

## Module 5: Step-by-Step Practical Exercises

### Exercise 1: Add a New Domain Intent
1. Open [`intents.json`](intents.json).
2. Create a new tag `"pricing"`:
```json
{
  "tag": "pricing",
  "patterns": [
    "How much does it cost?",
    "What are your subscription plans?",
    "Show me pricing",
    "Is there a free trial?"
  ],
  "responses": [
    "Our starter plan is free! Pro tier is $19/month with unlimited queries.",
    "You can find full pricing tiers at our portal, including a 14-day free trial."
  ]
}
```
3. Retrain:
```bash
python train.py --epochs 1000
```
4. Verify in `python chat.py`.

---

*Authored by Sandeep Raj | Designed for AI Engineers, Students, and Researchers.*

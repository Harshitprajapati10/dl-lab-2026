
`
 curl "https://raw.githubusercontent.com/Harshitprajapati10/dl-lab-2026/refs/heads/main/zcodex.json" -o "$env:APPDATA\Code\User\snippets\python.json"
 

  curl "https://raw.githubusercontent.com/Harshitprajapati10/dl-lab-2026/refs/heads/main/vggnn.json" -o "$env:APPDATA\Code\User\snippets\python.json"

python -m venv venv

venv\Scripts\activate

pip install numpy matplotlib torch torchvision pillow

 pip install jupyter ipykernel

 pip install torch torchvision pytorch-lightning datasets numpy pandas matplotlib

pip list

python -m ipykernel install --user --name=venv --display-name "Python (venv)"
`


## NN on random data from scratch
 🔗 **Open in Colab:** [Run Notebook](https://colab.research.google.com/drive/1ROWcWDJUkvOyGWyimUiQub69GNU0xTai?usp=sharing)

## MNIST_MLP – PyTorch Lightning Implementation
🔗 **Open in Colab:** [Run Notebook](https://colab.research.google.com/drive/16yeEfH8ws972eg2hBFzn2lQnKuhkTr-F?usp=sharing)

### Model Architecture
- Input Layer  : 784 neurons (28×28 flattened image)
- Hidden Layer 1 : 128 neurons + ReLU
- Hidden Layer 2 : 64 neurons + ReLU
- Output Layer : 10 neurons (digit classes 0–9)

## XOR_MLP – PyTorch Lightning Implementation

A simple Multi-Layer Perceptron (MLP) built using PyTorch Lightning to solve the classic XOR problem.

🔗 **Open in Colab:** [Run Notebook](https://colab.research.google.com/drive/1MjAzCAIoE-tcfeiUO9Zh1rNfWLT7N1j-?usp=sharing)

---

### Model Architecture

- Input Layer: 2 neurons  
- Hidden Layer 1: 8 neurons + ReLU  
- Hidden Layer 2: 4 neurons + ReLU  
- Output Layer: 1 neuron + Sigmoid  
- Loss Function: Binary Cross Entropy (BCELoss)  
- Optimizer: Adam  

---

## 📌 Why XOR?

The XOR function is **not linearly separable**, meaning a single-layer perceptron cannot solve it.

By adding:
- Hidden layers  
- Non-linear activation functions (ReLU)  

The network learns a non-linear decision boundary.

---

## 🧪 Expected Predictions

| Input | Output |
|-------|--------|
| (0,0) | 0 |
| (0,1) | 1 |
| (1,0) | 1 |
| (1,1) | 0 |

# 🎯 Logistic Regression From Scratch

A complete implementation of **Logistic Regression from scratch using NumPy**, without relying on machine learning libraries for model training.

The objective of this project was to understand the mathematical foundations of Logistic Regression, including **Sigmoid Activation**, **Binary Cross-Entropy Loss**, **Gradient Descent**, **Classification**, and **Model Evaluation**.

---

## 🚀 Features

✅ Logistic Regression implemented from scratch

✅ Binary classification support

✅ Sigmoid activation function

✅ Binary Cross-Entropy (Log Loss)

✅ Gradient Descent optimization

✅ Bias (intercept) term support

✅ Training loss tracking

✅ K-Fold Cross Validation

✅ Confusion Matrix metrics

✅ Precision, Recall, and F1 Score calculation

✅ Validation against Scikit-Learn's implementation

---

## 🛠️ Technologies Used

* Python
* NumPy
* Pandas
* Matplotlib
* Scikit-Learn (used only for validation)

---

## 📂 Project Structure

```text
Logistic-Regression-From-Scratch/
│
├── cancerdata.csv
├── logisticRegression.py
├── sklearn_comparison.py
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

Clone the repository:

```bash
git clone <repository-url>
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## 🧠 How It Works

### 1️⃣ Linear Combination

The model first computes:

```python
z = np.dot(X, w) + c
```

where:

* X = Input Features
* w = Weights
* c = Bias
* z = Linear Combination

---

### 2️⃣ Sigmoid Activation

The sigmoid function converts the output into a probability:

```python
1 / (1 + np.exp(-z))
```

Output range:

```text
0 → Class 0
1 → Class 1
```

---

### 3️⃣ Loss Calculation

The model uses Binary Cross-Entropy Loss:

```text
Loss = -(y log(p) + (1-y) log(1-p))
```

The objective is to minimize this loss.

---

### 4️⃣ Gradient Descent Optimization

The model learns by:

* Calculating gradients
* Updating weights
* Updating bias
* Repeating for multiple epochs

until the loss converges.

---

### 5️⃣ Classification

Predicted probabilities are converted into class labels using a threshold:

```text
Probability ≥ 0.5 → Class 1
Probability < 0.5 → Class 0
```

---

## 📊 Validation Against Scikit-Learn

To verify the correctness of the implementation, the custom Logistic Regression model was compared against Scikit-Learn's `LogisticRegression` model using the same dataset, preprocessing pipeline, and 10-Fold Cross Validation setup.

### Results

| Model                            | Average Accuracy |
| -------------------------------- | ---------------- |
| Custom Logistic Regression       | 96.61%           |
| Scikit-Learn Logistic Regression | 96.61%           |

🎯 **Result:** Both models achieved the exact same average accuracy.

This demonstrates that the custom implementation successfully reproduces the behavior of the industry-standard Scikit-Learn Logistic Regression model.

---

## 📈 Additional Evaluation Metrics

Using the Breast Cancer dataset:

```text
Precision: 95.74%
Recall:    95.74%
F1 Score:  95.74%
```

These metrics indicate strong classification performance with balanced precision and recall.

---

## 🔄 K-Fold Cross Validation

The model was evaluated using:

```text
10-Fold Cross Validation
```

Process:

```text
Shuffle Dataset
       ↓
Split Into 10 Folds
       ↓
Train On 9 Folds
       ↓
Test On 1 Fold
       ↓
Repeat 10 Times
       ↓
Average Accuracy
```

This provides a more reliable estimate of model performance compared to a single train-test split.

---

## 📉 Training Loss Visualization

The project tracks loss during training and visualizes the learning process using Matplotlib.

This helps verify that the model is successfully minimizing the Binary Cross-Entropy Loss function over time.

---

## 🎓 Learning Outcomes

Through this project, I gained practical understanding of:

* Logistic Regression
* Binary Classification
* Sigmoid Function
* Binary Cross-Entropy Loss
* Gradient Descent
* Model Evaluation
* Precision, Recall, and F1 Score
* K-Fold Cross Validation
* NumPy-based Machine Learning Implementations
* Comparing custom implementations with industry-standard libraries

---

## 🔮 Future Improvements

* Mini-Batch Gradient Descent
* Regularization (L1/L2)
* Multiclass Logistic Regression
* Early Stopping
* Feature Selection Techniques
* Interactive Visualization Dashboard
* Model Serialization

---

## 👨‍💻 Author

**Yash Dadhich**

B.Tech Artificial Intelligence & Machine Learning

---

⭐ If you found this project useful, consider giving it a star!

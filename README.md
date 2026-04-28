#  KNN Iris Classification (From Scratch)

##  Project Overview

This project implements the **K-Nearest Neighbors (KNN)** algorithm from scratch to classify the famous Iris dataset.
It demonstrates how distance-based learning works without relying on built-in ML models.

---

##  Objectives

* Understand KNN algorithm deeply
* Implement distance calculation manually
* Evaluate model performance
* Analyze accuracy vs k using visualization

---

## 📂 Project Structure

```
knn-iris-project/
│
├── knn_iris.py              # Main implementation of KNN
├── README.md                # Project documentation
├── requirements.txt         # Dependencies
│
└── results/
    └── knn_accuracy.png     # Accuracy vs k graph
```

---

##  Tech Stack

* Python
* NumPy
* Pandas
* Matplotlib
* Scikit-learn (dataset + preprocessing only)

---

##  Algorithm Explanation

KNN is a **non-parametric, supervised learning algorithm**.

### Steps:

1. Choose a value of **k**
2. Calculate distance between test point and all training points
3. Select **k nearest neighbors**
4. Perform **majority voting**
5. Assign the most common class

---

## 📏 Distance Metric Used

Euclidean Distance:

```
d = √Σ(x₁ - x₂)²
```

---

##  Results

*  Accuracy: **97.36%**
*  Misclassifications: 1
*  Optimal k: **~3**

---

## Visualization

The graph below shows how accuracy changes with k:

![KNN Graph](results/knn_accuracy.png)

### Insight:

* Small k → High accuracy (risk of overfitting)
* Large k → Lower accuracy (underfitting)
* Optimal k balances both

---

##  How to Run

### 1. Clone the repository

```
git clone https://github.com/your-username/knn-iris-ml.git
cd knn-iris-ml
```

### 2. Install dependencies

```
pip install -r requirements.txt
```

### 3. Run the program

```
python knn_iris.py
```

---

##  Key Learnings

* Implementation of KNN from scratch
* Importance of feature scaling
* Bias-variance tradeoff
* Hyperparameter tuning (k selection)
* Visualization for model evaluation

---

##  Limitations

* Computationally expensive for large datasets
* Sensitive to noisy data and outliers
* Requires careful selection of k

---

##  Future Improvements

* Add confusion matrix
* Compare with sklearn KNN
* Build interactive UI using Streamlit
* Optimize performance using KD-Trees

---

## 👩‍💻 Author

Bhavana S

---



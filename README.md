# CS771 — Assignment 1: Cracking a Hamming PUF Using a Linear Model
**IIT Kanpur · 2025-26-III · Group MLNG29**

---

## Overview

This assignment demonstrates that a **Hamming PUF** — a hardware security primitive —
is fully breakable by a **linear classifier** operating in a 288-dimensional quadratic
feature space.

Our model achieves **99.68% test accuracy** using just 4,000 training CRPs, confirming
the theoretical prediction derived in Part 1.

---

## Repository Structure

```
hamming-puf/
│
├── submit.py                  ← Main submission file (my_map + my_params)
│
├── part5/
│   ├── part5_experiments.py   ← Dataset size study experiments (Part 5)
│   └── part5_plot.png         ← Train size vs test accuracy plot
│
├── report/
│   └── Final_Report.pdf       ← Complete NeurIPS-format report (all 5 parts)
│
├── data/
│   └── README_data.md         ← Instructions to get the dataset
│
├── .gitignore
└── README.md
```

---

## The Key Idea

The Hamming PUF receives a 32-bit challenge **c** and produces response:

```
r(c) = 1  if  h_e * h_o >= t
     = 0  otherwise
```

where `h_e`, `h_o` are partial Hamming weights over even/odd positions of `c XOR s`.

By transforming bits via `d_i = 1 - 2*c_i`, the response condition becomes
**linear** in the 288-dimensional feature space:

```
φ(c) = {d_i * d_j for i∈E, j∈O}  concat  {d_0,...,d_31}  ∈ R^288
D = 16×16 + 32 = 256 + 32 = 288
```

---

## Results Summary

### Part 4 — Hyperparameter Experiments

| Setting | LinearSVC Acc | Train Time |
|---------|--------------|------------|
| C=0.01  | 97.40%       | 0.09s      |
| C=1.0   | 99.68%       | 0.12s      |
| C=100.0 | 99.56%       | 0.15s      |
| loss=hinge | 99.72%  | 5.92s      |
| loss=squared_hinge | 99.68% | 0.34s |
| penalty=L1 | 99.72% | 10.15s    |
| penalty=L2 | 99.68% | 0.16s     |

**Best config:** `C=1.0, squared_hinge, L2` → 99.68% accuracy, <0.2s training

### Part 5 — Dataset Size Study

| Train Size | Test Accuracy |
|------------|--------------|
| 100        | 80.00%       |
| 1,000      | 91.48%       |
| 1,800      | 95.28% ✓ 95% milestone |
| 2,750      | 97.76% ✓ 97% milestone |
| 4,000      | 99.00% ✓ 99% milestone |
| 7,500      | 99.68%       |

---

## How to Run

### Setup
```bash
pip install numpy scikit-learn matplotlib
```

### Run Part 5 experiments
```bash
python part5/part5_experiments.py
```

### Test submit.py
```python
import numpy as np
from submit import my_map, my_params

# Load data
trn = np.loadtxt('data/public_trn.txt')
tst = np.loadtxt('data/public_tst.txt')

X_trn, y_trn = trn[:, :-1], trn[:, -1]
X_tst, y_tst = tst[:, :-1], tst[:, -1]

# Apply feature map
phi_trn = my_map(X_trn)
phi_tst = my_map(X_tst)

# Train
from sklearn.svm import LinearSVC
params = my_params()
clf = LinearSVC(**params)
clf.fit(phi_trn, y_trn)

# Evaluate
acc = clf.score(phi_tst, y_tst)
print(f"Test Accuracy: {acc*100:.2f}%")   # Should be ~99.68%
```

---

## Team — Group MLNG29

| Person | Part |
|--------|------|
| Person 1 | Part 1 — Mathematical derivation |
| Person 2 | Part 2 — Feature dimension |
| Person 3 | Part 3 — submit.py implementation |
| Person 4 | Part 3 — submit.py implementation |
| Person 5 | Part 4 — Hyperparameter experiments |
| Person 6 | Part 5 — Dataset size study + Report assembly |

---

## Key References

1. Rührmair et al., "Modeling Attacks on Physical Unclonable Functions", ACM CCS 2010
2. Pedregosa et al., "Scikit-learn: Machine Learning in Python", JMLR 2011
3. Cortes & Vapnik, "Support-Vector Networks", Machine Learning 1995
4. CS771 Assignment 1 Handout, IIT Kanpur 2025-26-III

# Logistic Regression Obesity Classifier

This project implements **logistic regression from scratch** (no scikit-learn model) to predict whether a person is **Obese vs Not Obese** using body weight.

The learning algorithm is implemented manually using:
- stochastic gradient descent
- sigmoid activation function
- bias term handling
- convergence checking

The script also:
- cleans the dataset
- standardizes the Weight feature
- splits train/test data
- evaluates model accuracy
- visualizes the learned sigmoid curve

---

## 📂 Project Structure

- logistic_project_obesity.py — main training script  
- obesity_data.csv — dataset  
- obesity_data_clean.csv — cleaned dataset (auto-generated)

---

## 🧠 Dataset Information

The dataset contains:
- Weight (numeric)
- ObesityCategory (categorical)

The project converts labels into:

---

## ▶️ How to Run

Install dependencies:
```bash
    pip install numpy pandas matplotlib scikit-learn
```
Run the script:
```bash
    python3 logistic_regression_obesity.py
```

The program will:

1. Clean data
2. Standardize weight
3. Train logistic regression from scratch
4. Print:
   - learned weights
   - model accuracy
5. Display:
   - data scatter plot
   - sigmoid decision curve

---

## 📊 Output Example

- accuracy score printed in terminal  
- sigmoid probability curve shown in a Matplotlib window  

---

## ✨ Key Learning Concepts

This project demonstrates:

- logistic regression mathematics
- gradient descent optimization
- feature standardization effect
- binary classification
- plotting decision boundary

---

## ⚠️ Notes

- Only weight is used as a predictor  
- No machine-learning libraries are used for the model itself  
- Code is intended for educational purposes

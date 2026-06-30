# 🏦 Smart Lender - Loan Eligibility Prediction System

## 📌 Project Overview

Smart Lender is a Machine Learning-based web application that predicts whether a loan applicant is eligible for a loan based on applicant details such as income, education, employment status, loan amount, credit history, and property area.

The application is developed using **Python, Flask, Scikit-learn, HTML, and CSS**. A Random Forest Classifier is used to predict loan approval with an accuracy of approximately **77.24%**.

---

## 🎯 Objectives

- Predict loan eligibility using Machine Learning.
- Reduce manual loan verification.
- Provide quick and reliable loan approval predictions.
- Create a user-friendly web interface for users.

---

## 🛠 Technologies Used

- Python
- Flask
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Seaborn
- HTML5
- CSS3
- Joblib

---

## 📂 Project Structure

```text
Smart_Lender/
│
├── app.py                  # Flask application
├── train_model.py          # Model training script
├── model.pkl               # Trained Random Forest model
├── scaler.pkl              # Saved StandardScaler
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation
│
├── data/
│   └── loan_prediction.csv
│
├── templates/
│   ├── home.html
│   ├── index.html
│   └── result.html
│
├── static/
│   └── style.css
```

---

## ✨ Features

- Home page with project introduction
- Loan eligibility prediction using Machine Learning
- User-friendly loan application form
- Automatic data preprocessing
- Feature scaling using StandardScaler
- Random Forest Classifier
- Displays Loan Approved or Loan Rejected
- Shows loan approval probability (%)
- Animated progress bar
- Responsive and modern UI
- Flask-based web application

---

## 📊 Machine Learning Workflow

1. Dataset Collection
2. Data Exploration
3. Data Preprocessing
4. Handling Missing Values
5. Feature Encoding
6. Feature Scaling
7. Train-Test Split
8. Model Training
9. Model Evaluation
10. Model Saving
11. Flask Web Application

---

## 📈 Models Compared

| Model | Accuracy |
|--------|----------|
| Decision Tree | 71.54% |
| KNN | 74.80% |
| XGBoost | 75.61% |
| Random Forest | **77.24%** |

**Best Model:** Random Forest Classifier

---

## ⚙ Installation

Clone the repository

```bash
git clone https://github.com/potturinagavydehi/Smart_Lender.git
```

Move into the project directory

```bash
cd Smart_Lender
```

Install the required packages

```bash
pip install -r requirements.txt
```

Run the Flask application

```bash
python app.py
```

Open your browser and visit

```text
http://127.0.0.1:5000
```

---

## 🚀 Application Flow

```
Home Page
      ↓
Loan Application Form
      ↓
Enter Applicant Details
      ↓
Predict Loan Eligibility
      ↓
Prediction Result
      ↓
Approval Probability (%)
```

---

## 📋 Input Features

- Gender
- Married
- Dependents
- Education
- Self Employed
- Applicant Income
- Coapplicant Income
- Loan Amount
- Loan Amount Term
- Credit History
- Property Area

---

## 📤 Output

The application predicts:

- Loan Approved / Loan Rejected
- Loan Approval Probability (%)

---

## 📚 Dataset

Dataset Name:

**Loan Prediction Dataset**

Number of Records:

- 614 rows

Number of Features:

- 13 columns

Target Variable:

- Loan_Status

---

## 👩‍💻 Developed By

**Potturi Naga Vydehi**

Artificial Intelligence & Machine Learning Project

---

## 📄 License

This project is developed for educational and learning purposes.
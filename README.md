# 🏦 Smart Lender - Loan Eligibility Prediction System

## 📌 Project Overview

Smart Lender is a Machine Learning-based web application that predicts whether a loan applicant is eligible for loan approval. The application helps financial institutions make faster and more accurate loan approval decisions using classification algorithms.

---

## 🎯 Objectives

- Predict loan eligibility using Machine Learning.
- Perform data preprocessing and visualization.
- Compare multiple classification algorithms.
- Deploy the best model using Flask.
- Provide an easy-to-use web interface.

---

## 🛠 Technologies Used

- Python
- Flask
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- HTML
- CSS

---

## 📂 Dataset Features

The dataset contains the following attributes:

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
- Loan Status

---

## 📊 Machine Learning Models Used

- Decision Tree Classifier
- Random Forest Classifier
- K-Nearest Neighbors (KNN)
- XGBoost Classifier

---

## 🏆 Model Performance

| Model | Accuracy |
|--------|-----------|
| Decision Tree | 71.54% |
| Random Forest | 77.24% |
| KNN | 74.80% |
| XGBoost | 75.61% |

**Best Model:** Random Forest

---

## 📁 Project Structure

```
Smart_Lender/
│
├── app.py
├── train_model.py
├── model.pkl
├── scaler.pkl
├── requirements.txt
├── README.md
│
├── data/
│   └── loan_prediction.csv
│
├── static/
│   └── style.css
│
├── templates/
│   ├── index.html
│   └── result.html
```

---

## ⚙️ Installation

Clone the repository

```
git clone <repository_url>
```

Move into the project folder

```
cd Smart_Lender
```

Install dependencies

```
pip install -r requirements.txt
```

Run the training script

```
python train_model.py
```

Run the Flask application

```
python app.py
```

Open your browser

```
http://127.0.0.1:5000
```

---

## ✨ Features

- Data Visualization
- Data Preprocessing
- Feature Encoding
- Feature Scaling
- Model Comparison
- Loan Eligibility Prediction
- Responsive Flask Web Application

---

## 📷 Application Screenshots

- Home Page
- Loan Application Form
- Loan Approved Result
- Loan Rejected Result

---

## 👨‍💻 Team Members

- Jala Rahul Kumar (Team Lead)
- Brundha Madiraju
- Reddamma Katadasari
- Venkata Poojitha Peddi Boina
- Potturi Naga Vydehi

---

## 📌 Future Enhancements

- User Authentication
- Database Integration
- Cloud Deployment
- Email Notification
- PDF Report Generation

---

## 📄 License

This project is developed for educational purposes.
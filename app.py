from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load trained model and scaler
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")


# ---------------- HOME PAGE ----------------
@app.route("/")
def home():
    return render_template("home.html")


# ---------------- FORM PAGE ----------------
@app.route("/form")
def form():
    return render_template("index.html")


# ---------------- PREDICTION ----------------
@app.route("/predict", methods=["POST"])
def predict():

    try:

        features = np.array([[

            float(request.form["Gender"]),
            float(request.form["Married"]),
            float(request.form["Dependents"]),
            float(request.form["Education"]),
            float(request.form["Self_Employed"]),
            float(request.form["ApplicantIncome"]),
            float(request.form["CoapplicantIncome"]),
            float(request.form["LoanAmount"]),
            float(request.form["Loan_Amount_Term"]),
            float(request.form["Credit_History"]),
            float(request.form["Property_Area"])

        ]])

        # Scale numerical features
        numerical_indices = [5, 6, 7, 8, 9]
        features[:, numerical_indices] = scaler.transform(
            features[:, numerical_indices]
        )

        # Prediction
        prediction = model.predict(features)[0]

        # Prediction probability
        probability = model.predict_proba(features)[0][1] * 100

        if prediction == 1:
            result = "🎉 Loan Approved"
        else:
            result = "❌ Loan Rejected"

        return render_template(
            "result.html",
            prediction=result,
            probability=round(probability, 2)
        )

    except Exception as e:
        return str(e)


if __name__ == "__main__":
    app.run(debug=True)
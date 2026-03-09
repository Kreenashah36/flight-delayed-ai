# ✈️ Smart Flight Delay Prediction & AI Explanation

An AI-powered web application that predicts **flight delays** and provides **passenger-friendly explanations** using Machine Learning and Generative AI.

Built with **Streamlit, Scikit-learn, SHAP explainability, and Google Gemini AI**.

## 🚀 Project Overview

Flight delays affect millions of passengers every year.
This system uses **machine learning models and weather/airport traffic data** to predict:

* Probability of flight delay
* Estimated delay duration
* Key contributing factors
* AI-generated passenger explanation

The application provides a **clean aviation dashboard interface** for interacting with the prediction model.


## ✨ Features

### 📊 Flight Delay Prediction

Predict whether a flight will be delayed using a trained **classification model**.

### ⏱ Estimated Delay Time

If a delay is predicted, a **regression model estimates delay duration**.

### 🔍 Model Explainability

Uses **SHAP (SHapley Additive Explanations)** to identify the most important features influencing predictions.

### 🤖 AI Passenger Explanation

Generates a **natural language explanation** for passengers using **Google Gemini AI**.

## 🧠 Machine Learning Architecture

The system uses a **hybrid ML approach**:

1. **Classification Model**

   * Predicts probability of delay

2. **Regression Model**

   * Estimates delay duration (minutes)

3. **SHAP Explainability**

   * Identifies top features affecting predictions

## 🛠 Technologies Used

* Python
* Streamlit
* Scikit-learn
* SHAP
* Pandas
* NumPy
* Google Gemini API
* HTML/CSS styling

## ⚙️ Installation & Setup

### 1️⃣ Clone the repository

```bash
git clone https://github.com/Kreenashah36/flight-delayed-ai.git
cd flight-delayed-ai
```

### 2️⃣ Install dependencies

```bash
pip install -r requirements.txt
```
### 3️⃣ Run the application

```bash
streamlit run app.py
```
## 🌐 Live Demo

https://flight-delayed-ai.streamlit.app/

## 📊 Input Features

The prediction model uses:

* Month
* Day of month
* Day of week
* Flight distance
* Scheduled duration
* Maximum temperature
* Precipitation
* Wind speed
* Snow
* Departures previous hour
* Arrivals previous hour

These factors influence the likelihood of flight delays.

## 📈 Example Output

The system displays:

* **Predicted Delay Probability**
* **Estimated Delay Duration**
* **Flight Status (Delayed / On-Time)**
* **AI-generated passenger explanation**

## 👩‍💻 Author

**Kreena Shah**

AI / Data Science Project
Built using Machine Learning and Generative AI.

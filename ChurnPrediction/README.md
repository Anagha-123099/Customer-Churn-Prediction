# Customer Churn Prediction (Streamlit App)

A beginner-friendly project that trains a Logistic Regression model to predict
whether a customer will churn, and serves it through a simple Streamlit app.

## Project Structure

```
churn_project/
├── train.py              # Trains the model and saves it to models/
├── app.py                # Streamlit app for making predictions
├── requirements.txt      # Python dependencies
└── models/                # Created automatically after training
    ├── churn_model.pkl
    ├── scaler.pkl
    ├── encoders.pkl
    └── feature_columns.pkl
```

## Setup

1. Install the required packages:
   ```
   pip install -r requirements.txt
   ```

2. Get the dataset. The script tries to auto-download it from Kaggle using
   `kagglehub`. If that fails (no internet / no Kaggle access), download the
   dataset manually from Kaggle:
   https://www.kaggle.com/datasets/muhammadshahidazeem/customer-churn-dataset

   and place `customer_churn_dataset-training-master.csv` in this same folder.

## Step 1: Train the Model

Run this once to train the model and save it to the `models/` folder:

```
python train.py
```

This will print the dataset shape, training progress, accuracy, a
classification report, and a confusion matrix — then save the trained model,
scaler, and encoders as `.pkl` files.

## Step 2: Launch the App

Once training is done and the `models/` folder exists, start the Streamlit app:

```
streamlit run app.py
```

This opens a browser tab where you can enter a customer's details (age,
gender, tenure, usage frequency, etc.) and click **Predict** to see whether
the model thinks that customer will churn, along with a churn probability.

## Ideas to Improve Further

- Try a Random Forest or Gradient Boosting model instead of Logistic Regression.
- Tune hyperparameters with `GridSearchCV`.
- Handle class imbalance with `class_weight="balanced"`.
- Add input validation or tooltips to the Streamlit form.

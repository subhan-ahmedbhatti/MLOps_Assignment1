from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import joblib

# Load the saved model and training columns
model = joblib.load('diabetes_model.pkl')
training_columns = joblib.load('training_columns.pkl')

app = FastAPI()

# Pydantic model for input validation
class PatientData(BaseModel):
    age: float
    urea: float
    cr: float
    hba1c: float
    chol: float
    tg: float
    hdl: float
    ldl: float
    vldl: float
    bmi: float
    gender: str

# Health check endpoint
@app.get("/")
def health_check():
    return {"status": "API is running"}

# Predict endpoint
@app.post("/predict")
def predict(data: PatientData):
    # Validate gender field
    gender_input = data.gender.strip().upper()
    if gender_input not in ['M', 'F']:
        raise HTTPException(status_code=400, detail="Invalid gender. Must be 'M' or 'F'.")

    # Map inputs to match dataset columns
    input_dict = {
        'AGE': [data.age],
        'Urea': [data.urea],
        'Cr': [data.cr],
        'HbA1c': [data.hba1c],
        'Chol': [data.chol],
        'TG': [data.tg],
        'HDL': [data.hdl],
        'LDL': [data.ldl],
        'VLDL': [data.vldl],
        'BMI': [data.bmi],
        'Gender': [gender_input]
    }
    
    df_input = pd.DataFrame(input_dict)

    # Perform one-hot encoding on the gender field
    df_encoded = pd.get_dummies(df_input, columns=['Gender'])

    # Ensure columns match training columns
    for col in training_columns:
        if col not in df_encoded.columns:
            df_encoded[col] = 0
            
    df_final = df_encoded[training_columns]

    # Return the prediction result
    prediction = model.predict(df_final)
    return {"prediction": str(prediction[0])}
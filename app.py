from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load model and scaler
with open('attrition_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

@app.route('/')
def home():
    return render_template('index.html')

# List of the 8 features you're actually collecting
COLLECTED_FEATURES = [
    'Age',
    'MonthlyIncome',
    'DistanceFromHome',
    'YearsAtCompany',
    'JobSatisfaction',
    'WorkLifeBalance',
    'Overtime',
    'TrainingTimesLastYear'
]

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Create input array with only the 8 features
        input_values = []
        for feature in COLLECTED_FEATURES:
            input_values.append(float(request.form[feature]))
        
        # Convert to numpy array and reshape
        input_array = np.array(input_values).reshape(1, -1)
        
        # Scale the input
        scaled_input = scaler.transform(input_array)
        
        # Make prediction
        prediction = model.predict(scaled_input)
        probability = model.predict_proba(scaled_input)
        
        # Format results
        risk_level = "High Risk" if prediction[0] == 1 else "Low Risk"
        confidence = round(max(probability[0]) * 100, 1)
        
        return render_template('index.html',
                             prediction_text=f"Attrition Risk: {risk_level}",
                             confidence=confidence,
                             message=request.form)
    
    except Exception as e:
        return render_template('index.html',
                             prediction_text=f"Error: {str(e)}")
    

if __name__ == '__main__':
    app.run(debug=True)

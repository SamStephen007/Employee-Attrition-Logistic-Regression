
# HR Attrition Prediction - Logistic Regression (Flask App)

## 📌 Project Overview
This project predicts whether an employee will leave the company (attrition) using a **Logistic Regression** model. 
It is integrated with a **Flask web application** for user-friendly predictions.

---

## 📁 Project Structure
```
hr_attrition_project/
│
├── model/
│   ├── attrition_model.pkl   # Trained Logistic Regression model
│   └── scaler.pkl            # Scaler for feature normalization
│
├── templates/
│   └── index.html            # HTML form for inputs
│
├── app.py                    # Flask backend
├── requirements.txt          # Python dependencies
└── README.md                 # Project documentation
```

---

## ⚙️ Installation

1️⃣ **Clone the Repository**
```bash
git clone <your-repo-link>
cd hr_attrition_project
```

2️⃣ **Create a Virtual Environment** (Optional but Recommended)
```bash
python -m venv venv
source venv/bin/activate  # Mac/Linux
venv\Scripts\activate   # Windows
```

3️⃣ **Install Dependencies**
```bash
pip install -r requirements.txt
```

4️⃣ **Add Model Files**
Place `attrition_model.pkl` and `scaler.pkl` in the `model/` folder.

---

## 🚀 Usage

1️⃣ **Run Flask App**
```bash
python app.py
```

2️⃣ **Open in Browser**
```
http://127.0.0.1:5000/
```

3️⃣ **Enter Employee Data**  
Fill in the form with **8 required features**:
- Age
- Monthly Income
- Distance From Home
- Years At Company
- Job Satisfaction
- Environment Satisfaction
- Number of Companies Worked
- OverTime (1 = Yes, 0 = No)

4️⃣ **Click Predict**  
The app will display whether the employee is **likely to leave** or **stay**.

---

## 📦 Requirements
- Flask
- numpy
- scikit-learn
- pandas

Install them via:
```bash
pip install -r requirements.txt
```

---

## 📸 Screenshot
![App Screenshot](Images/image-1.png)
![App Screenshot](Images/image-2.png)
![App Screenshot](Images/image-3.png)

---

## 📜 Note
This project is for **educational purposes only**.

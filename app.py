import numpy as np
import pandas as pd
import pickle
from datetime import datetime

from flask import Flask, request, jsonify
from flask_cors import CORS
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash

# ---------------- FLASK SETUP ----------------
app = Flask(__name__)
CORS(app)

# ---------------- DATABASE ----------------
app.config['SQLALCHEMY_DATABASE_URI'] = 'mysql+pymysql://root:@localhost/crop_db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)

# ---------------- LOAD MODEL ----------------
model = pickle.load(open("random_forest_best_model.pkl", "rb"))

# ---------------- CROP DESCRIPTIONS ----------------
crop_descriptions = {
    "rice": "Rice grows best in wet soil and high humidity conditions.",
    "wheat": "Wheat grows well in temperate climates with moderate rainfall.",
    "maize": "Maize prefers sunny weather and well-drained soil.",
    "cotton": "Cotton requires warm temperatures and low humidity.",
    "barley": "Barley thrives in cool climates with moderate rainfall.",
    # add other crops here as needed
}

# ---------------- DATABASE TABLES ----------------

class User(db.Model):
    __tablename__ = "user"
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(50), unique=True)
    password = db.Column(db.String(200))

class Prediction(db.Model):
    __tablename__ = "prediction"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, nullable=False)
    nitrogen = db.Column(db.Float)
    phosphorus = db.Column(db.Float)
    potassium = db.Column(db.Float)
    temperature = db.Column(db.Float)
    humidity = db.Column(db.Float)
    ph = db.Column(db.Float)
    rainfall = db.Column(db.Float)
    crop = db.Column(db.String(50))
    confidence = db.Column(db.Float)
    date = db.Column(db.DateTime, default=datetime.utcnow)

# ---------------- CREATE TABLES ----------------
with app.app_context():
    db.create_all()

# ---------------- HOME ROUTE ----------------
@app.route("/")
def home():
    return "🚀 Crop Recommendation API Running"

# ---------------- REGISTER ----------------
@app.route("/register", methods=["POST"])
def register():
    data = request.json
    username = data.get("username")
    password = data.get("password")

    if not username or not password:
        return jsonify({"success": False, "message": "Username and password required"})

    if User.query.filter_by(username=username).first():
        return jsonify({"success": False, "message": "Username already exists"})

    hashed_password = generate_password_hash(password)
    user = User(username=username, password=hashed_password)

    db.session.add(user)
    db.session.commit()

    return jsonify({"success": True, "message": "User registered successfully"})

# ---------------- LOGIN ----------------
@app.route("/login", methods=["POST"])
def login():
    data = request.json
    username = data.get("username")
    password = data.get("password")

    user = User.query.filter_by(username=username).first()
    if user and check_password_hash(user.password, password):
        return jsonify({"success": True, "user_id": user.id, "message": "Login successful"})
    
    return jsonify({"success": False, "message": "Invalid login"}), 401

# ---------------- PREDICT ----------------
@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    try:
        user_id = data.get("user_id")
        if not user_id:
            return jsonify({"success": False, "message": "Please login first"}), 401

        # Read features
        N = float(data["nitrogen"])
        P = float(data["phosphorus"])
        K = float(data["potassium"])
        temp = float(data["temperature"])
        humidity = float(data["humidity"])
        ph_val = float(data["ph"])
        rainfall = float(data["rainfall"])

        features = np.array([[N, P, K, temp, humidity, ph_val, rainfall]])

        # Make prediction
        crop_prediction = model.predict(features)[0]

        # Get confidence if model supports predict_proba
        try:
            confidence = float(np.max(model.predict_proba(features))) * 100
        except:
            confidence = 95  # fallback if model doesn't support predict_proba

        # Get description
        description = crop_descriptions.get(crop_prediction, "Recommended crop based on input parameters.")

        # Save to DB
        new_pred = Prediction(
            user_id=user_id,
            nitrogen=N,
            phosphorus=P,
            potassium=K,
            temperature=temp,
            humidity=humidity,
            ph=ph_val,
            rainfall=rainfall,
            crop=crop_prediction,
            confidence=confidence
        )
        db.session.add(new_pred)
        db.session.commit()

        # Return response
        return jsonify({
            "success": True,
            "crop": crop_prediction,
            "confidence": round(confidence, 2),
            "description": description
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

# ---------------- RUN SERVER ----------------
if __name__ == "__main__":
    print("🔥 Server running at http://127.0.0.1:5000")
    app.run(debug=True)
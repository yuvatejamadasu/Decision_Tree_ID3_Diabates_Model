
"""
MediPredict - Diabetes Prediction Web Application

Developer: M. Yuva Teja
Algorithm: Decision Tree ID3 (Entropy)
Framework: Flask
Model: Decision_Tree_Diabates.pkl
"""

import os
import pickle
import logging

import numpy as np

from flask import Flask, render_template, request, jsonify


# ==========================================================
# APPLICATION CONFIGURATION
# ==========================================================

app = Flask(__name__)

app.config["JSON_SORT_KEYS"] = False

logging.basicConfig(level=logging.INFO)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "Decision_Tree_Diabates.pkl"
)


# ==========================================================
# MODEL CONFIGURATION
# ==========================================================

FEATURE_NAMES = [
    "Age",
    "Gender",
    "Bmi",
    "Systolic_Bp",
    "Diastolic_Bp",
    "Hba1c_level"
]


CLASS_LABELS = {
    0: "No Diabetes",
    1: "Prediabetes",
    2: "Diabetes"
}


CLASS_DESCRIPTIONS = {
    0: "The model classified this input as No Diabetes.",
    1: "The model classified this input as Prediabetes.",
    2: "The model classified this input as Diabetes."
}


# ==========================================================
# LOAD TRAINED MODEL
# ==========================================================

def load_model():

    try:

        if not os.path.exists(MODEL_PATH):

            raise FileNotFoundError(
                "Trained model file was not found."
            )

        with open(MODEL_PATH, "rb") as model_file:

            model = pickle.load(model_file)

        logging.info(
            "Decision Tree model loaded successfully."
        )

        return model

    except Exception as error:

        logging.error(
            f"Model loading failed: {error}"
        )

        raise


model = load_model()


# ==========================================================
# FRONTEND ROUTE
# ==========================================================

@app.route("/", methods=["GET"])
def home():

    return render_template("index.html")


# ==========================================================
# HEALTH CHECK
# ==========================================================

@app.route("/health", methods=["GET"])
def health():

    return jsonify({

        "status": "success",

        "message": "MediPredict application is running.",

        "model": "Decision Tree ID3 (Entropy)"

    }), 200


# ==========================================================
# DIABETES PREDICTION API
# ==========================================================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        # --------------------------------------------------
        # RECEIVE INPUT DATA
        # --------------------------------------------------

        data = request.get_json(silent=True)

        if not data:

            return jsonify({

                "status": "error",

                "message": "Please provide valid input data."

            }), 400


        # --------------------------------------------------
        # VALIDATE REQUIRED FEATURES
        # --------------------------------------------------

        missing_features = [

            feature

            for feature in FEATURE_NAMES

            if feature not in data

        ]


        if missing_features:

            return jsonify({

                "status": "error",

                "message": (
                    "Missing required fields: "
                    + ", ".join(missing_features)
                )

            }), 400


        # --------------------------------------------------
        # CONVERT INPUTS TO NUMERIC VALUES
        # --------------------------------------------------

        try:

            input_values = [

                float(data[feature])

                for feature in FEATURE_NAMES

            ]

        except (ValueError, TypeError):

            return jsonify({

                "status": "error",

                "message": "All input values must be numeric."

            }), 400


        # --------------------------------------------------
        # CHECK INVALID NUMBERS
        # --------------------------------------------------

        if not np.all(np.isfinite(input_values)):

            return jsonify({

                "status": "error",

                "message": "Input values must be valid numbers."

            }), 400


        # --------------------------------------------------
        # VALIDATE INPUT RANGES
        # --------------------------------------------------

        age = input_values[0]

        gender = input_values[1]

        bmi = input_values[2]

        systolic_bp = input_values[3]

        diastolic_bp = input_values[4]

        hba1c = input_values[5]


        if not 0 < age <= 120:

            return jsonify({

                "status": "error",

                "message": "Age must be between 1 and 120."

            }), 400


        if gender not in [0, 1]:

            return jsonify({

                "status": "error",

                "message": "Gender must be 0 or 1."

            }), 400


        if not 5 <= bmi <= 100:

            return jsonify({

                "status": "error",

                "message": "BMI must be between 5 and 100."

            }), 400


        if not 40 <= systolic_bp <= 300:

            return jsonify({

                "status": "error",

                "message": "Invalid systolic blood pressure."

            }), 400


        if not 20 <= diastolic_bp <= 200:

            return jsonify({

                "status": "error",

                "message": "Invalid diastolic blood pressure."

            }), 400


        if not 1 <= hba1c <= 30:

            return jsonify({

                "status": "error",

                "message": "Invalid HbA1c level."

            }), 400


        # --------------------------------------------------
        # PREPARE MODEL INPUT
        # --------------------------------------------------

        input_array = np.array(

            input_values

        ).reshape(1, -1)


        # --------------------------------------------------
        # MODEL PREDICTION
        # --------------------------------------------------

        prediction = model.predict(input_array)[0]


        # --------------------------------------------------
        # MAP PREDICTION RESULT
        # --------------------------------------------------

        prediction_class = int(prediction)

        prediction_label = CLASS_LABELS.get(

            prediction_class,

            "Unknown"

        )


        prediction_description = CLASS_DESCRIPTIONS.get(

            prediction_class,

            "The model returned an unknown prediction."

        )


        # --------------------------------------------------
        # RESPONSE
        # --------------------------------------------------

        return jsonify({

            "status": "success",

            "prediction": prediction_class,

            "prediction_label": prediction_label,

            "description": prediction_description,

            "algorithm": "Decision Tree ID3 (Entropy)"

        }), 200


    # ------------------------------------------------------
    # ERROR HANDLING
    # ------------------------------------------------------

    except Exception as error:

        logging.exception(

            "Prediction failed."

        )

        return jsonify({

            "status": "error",

            "message": (
                "Unable to process prediction. "
                "Please try again."
            )

        }), 500


# ==========================================================
# APPLICATION ENTRY POINT
# ==========================================================

if __name__ == "__main__":

    app.run(

        host="127.0.0.1",

        port=5000,

        debug=False

    )

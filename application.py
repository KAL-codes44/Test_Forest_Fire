import pickle
from flask import Flask, request, jsonify, render_template
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

application = Flask(__name__)
app = application

## interact with ridge and scaler.pkl
## import ridge regressor and standard scaler pickle

ridge_model = pickle.load(open("models/ridge.pkl", "rb"))
standar_scaler = pickle.load(open("models/scaler.pkl", "rb"))


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predictdata", methods=["GET", "POST"])
def predict_datapoint():
    if request.method == "POST":
        # Get data from form
        Temperature = float(request.form.get("Temperature"))
        RH = float(request.form.get("RH"))
        Ws = float(request.form.get("Ws"))
        Rain = float(request.form.get("Rain"))
        FFMC = float(request.form.get("FFMC"))
        DMC = float(request.form.get("DMC"))
        ISI = float(request.form.get("ISI"))
        Classes = float(request.form.get("Classes"))
        Region = float(request.form.get("Region"))

        # Convert to array
        data = np.array([[Temperature, RH, Ws, Rain, FFMC, DMC, ISI, Classes, Region]])

        # Scale
        scaled_data = standar_scaler.transform(data)

        # Predict
        result = ridge_model.predict(scaled_data)[0]

        # Send result back
        return render_template("home.html", result=round(result, 2))

    else:
        return render_template("home.html")


if __name__ == "__main__":
    app.run(host="0.0.0.0")

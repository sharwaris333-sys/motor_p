from flask import Flask, render_template, request, send_file
import numpy as np
import joblib
import pandas as pd
from maintenance_logic import maintenance_decision
from datetime import datetime, timedelta
import smtplib
from email.message import EmailMessage
import os

app = Flask(__name__)

# ==================================================
# Helper Function: Safe float conversion
# ==================================================
def safe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


# ==================================================
# Explainable AI Logic (Rule-based)
# ==================================================
def generate_explanation(form_data, health, fault, risk):
    reasons = []

    vibration = safe_float(form_data.get("vibration"))
    bearing = safe_float(form_data.get("bearing"))
    stator = safe_float(form_data.get("stator"))
    load = safe_float(form_data.get("load"))

    if vibration > 5:
        reasons.append("high vibration")

    if bearing > 80:
        reasons.append("high bearing temperature")

    if stator > 90:
        reasons.append("high stator temperature")

    if load > 85:
        reasons.append("heavy load conditions")

    # -----------------------------
    # HEALTHY MOTOR
    # -----------------------------
    if health == "Healthy":
        if not reasons:
            return "All monitored parameters are within safe operating limits, indicating normal motor behavior."
        else:
            return f"{' and '.join(reasons).capitalize()} were observed but remain within acceptable safety margins."

    # -----------------------------
    # FAULTY MOTOR
    # -----------------------------
    if health == "Faulty":
        if reasons:
            return f"{' and '.join(reasons).capitalize()} contributed most to the detected fault and increased failure risk."
        else:
            return (
                "The motor shows early-stage or internal fault patterns detected by the ML model, "
                "even though sensor values have not exceeded critical thresholds."
            )


# ==================================================
# Maintenance Scheduling Logic
# ==================================================
def schedule_maintenance(maintenance_action):
    today = datetime.now()

    if maintenance_action == "Immediate Maintenance Required":
        return {
            "priority": "High",
            "date": today.strftime("%d-%m-%Y"),
            "note": "Stop motor immediately and perform maintenance"
        }

    elif maintenance_action == "Schedule Maintenance":
        scheduled_date = today + timedelta(days=7)
        return {
            "priority": "Medium",
            "date": scheduled_date.strftime("%d-%m-%Y"),
            "note": "Plan maintenance within next 7 days"
        }

    else:
        return {
            "priority": "Low",
            "date": "Not Required",
            "note": "Motor operating normally"
        }


# ==================================================
# Load Models
# ==================================================
motor_model = joblib.load("motor_health_model.pkl")
motor_scaler = joblib.load("scaler.pkl")
motor_le = joblib.load("label_encoder.pkl")

fault_model = joblib.load("fault_type_model.pkl")
fault_scaler = joblib.load("fault_type_scaler.pkl")
fault_le = joblib.load("fault_type_label_encoder.pkl")

risk_model = joblib.load("failure_risk_model.pkl")
risk_scaler = joblib.load("failure_risk_scaler.pkl")


# ==================================================
# Prediction History (In-memory)
# ==================================================
prediction_history = []


# ==================================================
# Dashboard Route
# ==================================================
@app.route("/", methods=["GET", "POST"])
def dashboard():
    result = None
    form_data = {}

    if request.method == "POST":
        form_data = request.form.to_dict()

        values = [
            safe_float(form_data.get("current")),
            safe_float(form_data.get("voltage")),
            safe_float(form_data.get("power")),
            safe_float(form_data.get("stator")),
            safe_float(form_data.get("rotor")),
            safe_float(form_data.get("bearing")),
            safe_float(form_data.get("winding")),
            safe_float(form_data.get("vibration")),
            safe_float(form_data.get("noise")),
            safe_float(form_data.get("load")),
            safe_float(form_data.get("motor_type"))
        ]

        data = np.array(values).reshape(1, -1)

        # -----------------------------
        # Motor Health + Confidence
        # -----------------------------
        scaled_data = motor_scaler.transform(data)
        health_pred = motor_model.predict(scaled_data)
        health = motor_le.inverse_transform(health_pred)[0]

        health_proba = motor_model.predict_proba(scaled_data)
        confidence = round(max(health_proba[0]) * 100, 2)

        # -----------------------------
        # Failure Risk
        # -----------------------------
        risk = round(
            risk_model.predict(risk_scaler.transform(data))[0], 2
        )

        # -----------------------------
        # Fault Type
        # -----------------------------
        fault = "None"
        if health == "Faulty":
            fault = fault_le.inverse_transform(
                fault_model.predict(fault_scaler.transform(data))
            )[0]

        # -----------------------------
        # Maintenance + Schedule
        # -----------------------------
        maintenance = maintenance_decision(health, risk, fault)
        schedule = schedule_maintenance(maintenance)

        # -----------------------------
        # Explainable AI
        # -----------------------------
        explanation = generate_explanation(form_data, health, fault, risk)

        result = {
            "health": health,
            "confidence": confidence,
            "fault": fault,
            "risk": risk,
            "maintenance": maintenance,
            "priority": schedule["priority"],
            "date": schedule["date"],
            "note": schedule["note"],
            "explanation": explanation
        }

        prediction_history.append({
            **form_data,
            **result,
            "generated_at": datetime.now().strftime("%d-%m-%Y %H:%M:%S")
        })

    return render_template(
        "dashboard.html",
        result=result,
        form_data=form_data,
        history=prediction_history
    )


# ==================================================
# Download Excel Report
# ==================================================
@app.route("/download_report")
def download_report():
    if not prediction_history:
        return "No data available"

    df = pd.DataFrame(prediction_history)
    file_path = "static/Motor_Maintenance_Report.xlsx"
    df.to_excel(file_path, index=False)

    return send_file(file_path, as_attachment=True)


# ==================================================
# Email Report (ENV BASED – FINAL)
# ==================================================
@app.route("/email_report")
def email_report():
    if not prediction_history:
        return "No report to send"

    df = pd.DataFrame(prediction_history)
    file_path = "static/Motor_Maintenance_Report.xlsx"
    df.to_excel(file_path, index=False)

    sender_email = os.getenv("SENDER_EMAIL")
    sender_password = os.getenv("SENDER_PASSWORD")
    receiver_email = os.getenv("RECEIVER_EMAIL")

    if not sender_email or not sender_password or not receiver_email:
        return "Email credentials not configured"

    msg = EmailMessage()
    msg["Subject"] = "Motor Predictive Maintenance Report"
    msg["From"] = sender_email
    msg["To"] = receiver_email
    msg.set_content(
        "Attached is the motor predictive maintenance report generated by the system."
    )

    with open(file_path, "rb") as f:
        msg.add_attachment(
            f.read(),
            maintype="application",
            subtype="vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            filename="Motor_Maintenance_Report.xlsx"
        )

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(sender_email, sender_password)
        server.send_message(msg)

    return "Maintenance report emailed successfully!"


# ==================================================
# Run Application
# ==================================================
if __name__ == "__main__":
    app.run(debug=True)

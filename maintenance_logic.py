# =========================================
# Maintenance Decision Logic
# BE Final Year Project
# =========================================

def maintenance_decision(motor_health, failure_risk, fault_type):
    """
    Decide maintenance action based on motor condition.

    Parameters:
    motor_health (str): 'Healthy' or 'Faulty'
    failure_risk (float): Failure risk percentage (0–100)
    fault_type (str): Type of fault detected

    Returns:
    str: Maintenance recommendation
    """

    # Rule 1: If motor is healthy, no maintenance needed
    if motor_health == "Healthy":
        return "No Maintenance Required"

    # Rule 2: Fault detected but risk is low
    elif motor_health == "Faulty" and failure_risk < 40:
        return "Schedule Maintenance"

    # Rule 3: Fault detected and risk is high
    else:
        return "Immediate Maintenance Required"


# -------------------------------------------------
# Test the logic independently (optional)
# -------------------------------------------------
if __name__ == "__main__":
    test_action = maintenance_decision(
        motor_health="Faulty",
        failure_risk=65,
        fault_type="Bearing Fault"
    )

    print("Maintenance Decision:", test_action)

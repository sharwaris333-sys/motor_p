from datetime import datetime, timedelta

def schedule_maintenance(maintenance_action):
    """
    Decide maintenance schedule based on action
    """

    today = datetime.now()

    if maintenance_action == "Immediate Maintenance Required":
        return {
            "priority": "High",
            "scheduled_date": today.strftime("%d-%m-%Y"),
            "note": "Stop motor and service immediately"
        }

    elif maintenance_action == "Schedule Maintenance":
        scheduled_date = today + timedelta(days=7)
        return {
            "priority": "Medium",
            "scheduled_date": scheduled_date.strftime("%d-%m-%Y"),
            "note": "Plan maintenance within 1 week"
        }

    else:
        return {
            "priority": "Low",
            "scheduled_date": "Not Required",
            "note": "Motor operating normally"
        }

from datetime import datetime
from collections import deque

# Configurable thresholds
THRESHOLDS = {
    "LOW":      {"min": 0,  "max": 10,  "color": "#22c55e", "bg": "#052e16"},
    "MODERATE": {"min": 11, "max": 30,  "color": "#eab308", "bg": "#1c1404"},
    "HIGH":     {"min": 31, "max": 50,  "color": "#f97316", "bg": "#1c0a04"},
    "DANGER":   {"min": 51, "max": 9999,"color": "#ef4444", "bg": "#1c0404"},
}

ICONS = {
    "LOW":      "🟢",
    "MODERATE": "🟡",
    "HIGH":     "🟠",
    "DANGER":   "🔴",
}

# In-memory alert log (last 50 events)
alert_log = deque(maxlen=50)
_last_level = None


def evaluate_alert(count, level):
    """
    Check if an alert should be triggered (level changed).
    Appends to alert_log and returns alert dict or None.
    """
    global _last_level

    if level != _last_level:
        _last_level = level
        alert = {
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "count":     count,
            "level":     level,
            "icon":      ICONS[level],
            "color":     THRESHOLDS[level]["color"],
            "message":   _build_message(count, level),
        }
        alert_log.appendleft(alert)
        return alert

    return None


def _build_message(count, level):
    messages = {
        "LOW":      f"✅ Crowd normal — {count} people detected.",
        "MODERATE": f"⚠️  Moderate crowd — {count} people. Monitor the area.",
        "HIGH":     f"🚨 High density — {count} people! Consider crowd control.",
        "DANGER":   f"🆘 DANGER — {count} people! Immediate action required!",
    }
    return messages.get(level, f"{count} people detected.")


def get_alert_log():
    return list(alert_log)


def reset_log():
    global _last_level
    alert_log.clear()
    _last_level = None

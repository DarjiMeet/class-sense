"""Accuracy of alerts from people's reviews, per deciding model and per activity.

Each alert is credited to the model that decided it: phone use to the object detector,
clapping to PoseC3D, every other activity to the pose model. Reviews only cover alerts
that fired, so this measures wrong alerts, not activities the system missed.
"""


def deciding_model(event):
    models = event.get("models") or {}
    if event.get("source") == "posec3d":
        return "PoseC3D (NTU60)"
    if event.get("activity") == "phone_use":
        return f"Object detector · {models.get('objects') or 'not recorded'}"
    return f"Pose · {models.get('pose') or 'not recorded'}"


def accuracy(correct, reviewed):
    return round(correct / reviewed, 3) if reviewed else None


def summarize(events):
    """[{model, reviewed, correct, accuracy, activities, corrections}] from reviewed alerts."""
    groups = {}
    for event in events:
        review = event.get("review")
        if not review or event.get("demo"):
            continue
        group = groups.setdefault(
            deciding_model(event), dict(reviewed=0, correct=0, activities={}, corrections={})
        )
        right = review["verdict"] == "correct"
        group["reviewed"] += 1
        group["correct"] += right
        activity = group["activities"].setdefault(event["activity"], [0, 0])
        activity[0] += 1
        activity[1] += right
        if not right:
            pair = (event["activity"], review.get("true_activity") or "other")
            group["corrections"][pair] = group["corrections"].get(pair, 0) + 1
    return [
        dict(
            model=model,
            reviewed=group["reviewed"],
            correct=group["correct"],
            accuracy=accuracy(group["correct"], group["reviewed"]),
            activities=[
                dict(activity=name, reviewed=n, correct=ok, accuracy=accuracy(ok, n))
                for name, (n, ok) in sorted(group["activities"].items())
            ],
            corrections=[
                dict(detected=detected, actual=actual, count=count)
                for (detected, actual), count in sorted(
                    group["corrections"].items(), key=lambda item: -item[1]
                )
            ],
        )
        for model, group in sorted(groups.items())
    ]

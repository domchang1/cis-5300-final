from dataclasses import replace

def foil(event, category, replacement_name):
    if category == "negation":
        return replace(event, negated=not event.negated)
    if category == "antonym":
        return replace(event, direction=1 - event.direction)
    if category == "role_swap":
        return replace(event, actor=event.patient, patient=event.actor)
    if category == "number":
        return replace(event, minutes=2 + (event.minutes - 2 + 17) % 89)
    if category == "date":
        year, rest = event.date.split("-", 1)
        return replace(event, date=f"{int(year) + 1}-{rest}")
    if category == "entity":
        return replace(event, actor=replacement_name)
    if category == "modality":
        return replace(event, possible=not event.possible)
    raise ValueError(category)

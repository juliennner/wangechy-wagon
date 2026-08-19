def calculate_data_confidence(
    fuel_burn_basis,
    source_price,
    source_technical
):
    """
    Estimates confidence in aircraft data.

    This is a simple rule-based confidence model.
    """

    score = 0

    # Fuel burn confidence
    if "Observed" in fuel_burn_basis:
        score += 40
    elif "Estimated average" in fuel_burn_basis:
        score += 30
    elif "estimate" in fuel_burn_basis.lower():
        score += 20
    else:
        score += 10

    # Price confidence
    if source_price:
        score += 30

    # Technical source confidence
    if source_technical:
        score += 30

    return min(score, 100)
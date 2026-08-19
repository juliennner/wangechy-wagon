def explain_aircraft(
    aircraft,
    mission_result,
    cost_score,
    mission_fit
):
    """
    Generates a human-readable explanation
    for an aircraft's mission ranking.
    """

    strengths = []
    weaknesses = []

    # RANGE
    if mission_result["range_score"] >= 0.8:
        strengths.append(
            "strong range suitability"
        )
    elif mission_result["range_score"] < 0.4:
        weaknesses.append(
            "limited range suitability"
        )

    # CAPACITY
    if mission_result["capacity_score"] >= 0.8:
        strengths.append(
            "strong passenger capacity"
        )
    elif mission_result["capacity_score"] < 0.4:
        weaknesses.append(
            "limited passenger capacity"
        )

    # COST
    if cost_score >= 0.75:
        strengths.append(
            "competitive operating economics"
        )
    elif cost_score < 0.40:
        weaknesses.append(
            "relatively high operating cost"
        )

    # RANGE MARGIN
    if mission_result["range_margin_nm"] > 2000:
        strengths.append(
            "large theoretical range margin"
        )

    explanation = {
        "strengths": strengths,
        "weaknesses": weaknesses,
        "mission_fit": mission_fit
    }

    return explanation
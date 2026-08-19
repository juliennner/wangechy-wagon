def calculate_range_suitability(
    aircraft_range_nm,
    mission_distance_nm
):
    """
    Evaluates whether the aircraft can theoretically
    cover the average mission distance.
    """

    if mission_distance_nm <= 0:
        return 0.0

    ratio = (
        aircraft_range_nm
        / mission_distance_nm
    )

    if ratio >= 1.30:
        return 1.0

    if ratio >= 1.00:
        return 0.80

    if ratio >= 0.80:
        return 0.40

    return 0.0


def calculate_capacity_suitability(
    aircraft_capacity,
    mission_passengers
):
    """
    Evaluates whether passenger capacity is sufficient.
    """

    if mission_passengers <= 0:
        return 0.0

    ratio = (
        aircraft_capacity
        / mission_passengers
    )

    if ratio >= 1.50:
        return 1.0

    if ratio >= 1.00:
        return 0.80

    if ratio >= 0.80:
        return 0.40

    return 0.0


def calculate_utilization_score(
    annual_flight_hours
):
    """
    Estimates how strongly the aircraft is being utilized.

    Higher utilization receives a higher score,
    up to a reasonable operating threshold.
    """

    if annual_flight_hours <= 0:
        return 0.0

    if annual_flight_hours >= 700:
        return 1.0

    if annual_flight_hours >= 500:
        return 0.90

    if annual_flight_hours >= 300:
        return 0.75

    if annual_flight_hours >= 150:
        return 0.55

    return 0.30


def calculate_range_margin(
    aircraft_range_nm,
    mission_distance_nm
):
    """
    Calculates how much range remains after
    accounting for the average mission distance.
    """

    if mission_distance_nm <= 0:
        return 0.0

    return (
        aircraft_range_nm
        - mission_distance_nm
    )


def evaluate_aircraft_mission(
    aircraft,
    mission
):
    """
    Produces the core mission analysis for one aircraft.
    """

    range_score = calculate_range_suitability(
        aircraft["max_range_nm"],
        mission["average_trip_distance_nm"]
    )

    capacity_score = calculate_capacity_suitability(
        aircraft["max_passengers"],
        mission["average_passengers"]
    )

    utilization_score = calculate_utilization_score(
        mission["annual_flight_hours"]
    )

    return {
        "range_score": range_score,
        "capacity_score": capacity_score,
        "utilization_score": utilization_score,
        "range_margin_nm": calculate_range_margin(
            aircraft["max_range_nm"],
            mission["average_trip_distance_nm"]
        )
    }
def calculate_fixed_costs(
    hangar_cost,
    insurance_cost,
    crew_cost
):
    """
    Calculates annual fixed costs.
    """

    return (
        hangar_cost
        + insurance_cost
        + crew_cost
    )


def calculate_variable_costs(
    annual_flight_hours,
    fuel_cost_per_hour,
    maintenance_cost_per_hour
):
    """
    Calculates annual variable costs.
    """

    return (
        annual_flight_hours
        * (
            fuel_cost_per_hour
            + maintenance_cost_per_hour
        )
    )


def run_model(
    purchase_price,
    annual_flight_hours,
    hangar_cost,
    insurance_cost,
    crew_cost,
    fuel_cost_per_hour,
    maintenance_cost_per_hour
):
    """
    Runs the aircraft financial model.
    """

    fixed_costs = calculate_fixed_costs(
        hangar_cost,
        insurance_cost,
        crew_cost
    )

    variable_costs = calculate_variable_costs(
        annual_flight_hours,
        fuel_cost_per_hour,
        maintenance_cost_per_hour
    )

    annual_operating_cost = (
        fixed_costs
        + variable_costs
    )

    if annual_flight_hours > 0:
        cost_per_hour = (
            annual_operating_cost
            / annual_flight_hours
        )
    else:
        cost_per_hour = 0

    five_year_cost = (
        annual_operating_cost * 5
    )

    ten_year_cost = (
        annual_operating_cost * 10
    )

    return {
        "fixed_costs": fixed_costs,
        "variable_costs": variable_costs,
        "annual_operating_cost":
            annual_operating_cost,
        "cost_per_hour":
            cost_per_hour,
        "five_year_cost":
            five_year_cost,
        "ten_year_cost":
            ten_year_cost,
        "purchase_price":
            purchase_price
    }
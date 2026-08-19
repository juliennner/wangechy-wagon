def calculate_fixed_costs(
    hangar_cost,
    insurance_cost,
    crew_cost
):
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
    variable_cost_per_hour = (
        fuel_cost_per_hour
        + maintenance_cost_per_hour
    )

    return annual_flight_hours * variable_cost_per_hour


def calculate_operating_cost(
    fixed_costs,
    variable_costs
):
    return fixed_costs + variable_costs


def calculate_cost_per_hour(
    annual_operating_cost,
    annual_flight_hours
):
    if annual_flight_hours <= 0:
        return 0

    return annual_operating_cost / annual_flight_hours


def calculate_ownership_cost(
    purchase_price,
    annual_operating_cost,
    years
):
    return purchase_price + (
        annual_operating_cost * years
    )
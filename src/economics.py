def calculate_annual_fuel_cost(
    fuel_burn_gph,
    annual_flight_hours,
    fuel_price_per_gallon=6.0
):
    """
    Estimates annual fuel expenditure.
    """

    annual_fuel_consumption = (
        fuel_burn_gph
        * annual_flight_hours
    )

    return (
        annual_fuel_consumption
        * fuel_price_per_gallon
    )


def calculate_variable_operating_cost(
    fuel_burn_gph,
    maintenance_cost_per_hour,
    annual_flight_hours,
    fuel_price_per_gallon=6.0
):
    """
    Calculates annual variable operating cost.
    """

    fuel_cost = calculate_annual_fuel_cost(
        fuel_burn_gph=fuel_burn_gph,
        annual_flight_hours=annual_flight_hours,
        fuel_price_per_gallon=fuel_price_per_gallon
    )

    maintenance_cost = (
        maintenance_cost_per_hour
        * annual_flight_hours
    )

    return fuel_cost + maintenance_cost


def calculate_total_annual_cost(
    fixed_costs,
    fuel_burn_gph,
    maintenance_cost_per_hour,
    annual_flight_hours,
    fuel_price_per_gallon=6.0
):
    """
    Calculates total annual operating cost.
    """

    variable_costs = calculate_variable_operating_cost(
        fuel_burn_gph=fuel_burn_gph,
        maintenance_cost_per_hour=
            maintenance_cost_per_hour,
        annual_flight_hours=
            annual_flight_hours,
        fuel_price_per_gallon=
            fuel_price_per_gallon
    )

    return fixed_costs + variable_costs


def calculate_cost_per_hour(
    annual_cost,
    annual_flight_hours
):
    """
    Calculates operating cost per flight hour.
    """

    if annual_flight_hours <= 0:
        return 0.0

    return annual_cost / annual_flight_hours


def calculate_long_term_cost(
    annual_cost,
    years
):
    """
    Calculates simple cumulative operating cost.
    """

    return annual_cost * years
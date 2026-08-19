def normalize_cost(cost, min_cost, max_cost):
    """
    Converts a cost into a 0-1 score.

    Lower cost = better score.
    """

    if max_cost == min_cost:
        return 1.0

    score = 1 - (
        (cost - min_cost)
        / (max_cost - min_cost)
    )

    return max(0.0, min(1.0, score))


def calculate_weighted_score(
    range_score,
    capacity_score,
    cost_score,
    utilization_score,
    range_weight,
    capacity_weight,
    cost_weight,
    utilization_weight
):

    score = (
        range_score * range_weight
        + capacity_score * capacity_weight
        + cost_score * cost_weight
        + utilization_score * utilization_weight
    )

    return score
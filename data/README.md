# Aircraft dataset

This folder contains the aircraft master dataset used by the decision-support app.

## Source file

- `aircraft.csv`

## Purpose

The dataset stores aircraft-level operational metadata used to evaluate mission suitability, estimate operating costs, and train the ML decision surrogate.

## Schema

The dataset expects the following columns:

- `aircraft`: aircraft name
- `manufacturer`: manufacturer
- `category`: market segment or cabin class
- `status`: lifecycle status (current/in service/future)
- `purchase_price_usd`: listed purchase cost in USD
- `fuel_burn_gph`: fuel burn estimate in gallons per hour
- `fuel_burn_basis`: provenance of the fuel-burn estimate
- `max_range_nm`: maximum range in nautical miles
- `max_passengers`: passenger capacity
- `source_price`: source of price information
- `source_technical`: source of technical specifications
- `notes`: supporting notes and caveats

## Provenance and limitations

This dataset is curated and synthetic/market-reference based rather than a full real-world flight operations database. It is appropriate for portfolio and prototype use, but it is not a replacement for operational telemetry, certified aircraft specs, or airline usage data.

## Important note

The project intentionally keeps the engineering simulator and the ML layer distinct. The dataset is used as the domain source for the engineering model; the ML model learns from simulator-generated labels rather than directly from a real-world fleet dataset.

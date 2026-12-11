# Design direction

## World

An analyst's review workspace: quiet paper-white surfaces, dark ink, compact data typography, and restrained status colors. The interface should feel careful and inspectable rather than promotional or alarmist.

## Visual hierarchy

1. Current monitoring state and as-of date.
2. The measure that changed, its comparison period, and the number of mature observations.
3. Trend evidence and a short driver table.
4. Adaptation comparison and the evidence needed for a human decision.

## Tokens

- Background: warm near-white `#F6F7F5`.
- Surface: white `#FFFFFF`.
- Primary ink: deep blue-black `#162B3A`.
- Secondary ink: slate `#526372`.
- Borders: cool gray `#D9E0E4`.
- Stable: deep teal `#187A68`.
- Watch: amber `#A85C0A`.
- Breach: restrained red `#B23B3B`.
- Data series: ink blue `#2B6F9C`, teal `#21816C`, amber `#C27A21`, gray `#7B8790`.
- Type: system sans-serif for interface copy; tabular numerals for rates, counts and dates.
- Density: compact, with space reserved for chart axes, evidence notes and alert reasons.

## Components

- Use a stable left navigation rail with plain text links.
- Present key measures in a single aligned metric strip, not a grid of decorative cards.
- Use a clear current-state label beside each model metric.
- Use one main time-series view with actual event rate and mean predicted PD on the same percentage scale.
- Use compact tables for segment drivers, policy comparisons and alert queues.
- Use labels and color together. Never rely on color alone to distinguish a warning or series.
- Keep trend charts and tables in SVG or semantic HTML so the data remain readable and accessible.

## Interaction

- First action: investigate an alert and its drivers.
- Filters change the visible cohort or period and retain the as-of date.
- Opening a row reveals the supporting population, maturity, feature drift, calibration and outcome evidence.
- Recalibration and retraining controls are explanatory comparisons, not execution buttons.
- Reduced motion: no required animation; respect the operating-system preference.

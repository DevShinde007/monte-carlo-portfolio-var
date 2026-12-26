# Monte Carlo Portfolio Risk: VaR and Expected Shortfall

A Monte Carlo simulation of 21-day risk for a seven-stock Indian equity portfolio. It estimates 95% Value at Risk (VaR) and Expected Shortfall (ES) for a minimum-variance portfolio, then tests how much those risk measures rise when the correlations between the stocks increase.

**Main finding:** with historical correlations the portfolio lost more than 5.05% in the worst 5% of simulated months and the average loss in those months was 6.55%. When I raised the average correlation from 0.28 to 0.64 VaR rose by about 41% and ES by about 39% with the same volatilities and the same weights.

## What it does

1. Downloads five years of daily prices for seven stocks and calculates daily returns.
2. Estimates each stock's mean return and volatility and the covariance and correlation matrices.
3. Uses Cholesky decomposition of the covariance matrix to turn independent random numbers into correlated daily returns and simulates 10,000 possible 21-day (about one month) outcomes.
4. Finds the global minimum-variance (GMV) portfolio: the long-only weights that give the lowest historical variance.
5. Computes 95% VaR and ES from the 10,000 simulated portfolio returns.
6. Repeats the simulation with stressed correlations, reusing the same random numbers each time so any change in risk comes only from correlation.
7. Compares the simulated VaR and ES with a historical calculation on the actual data.

**Stocks:** I chose large-cap NSE stocks from different sectors keeping diversification in mind: HDFCBANK (banking), TCS (IT), RELIANCE (energy and conglomerate), LT (infrastructure), ITC (consumer goods), SUNPHARMA (pharma) and M&M (autos).

## Results

Daily adjusted prices from 24 Dec 2021 to 24 Dec 2026 (1,235 daily returns). Simulation: 10,000 paths of 21 trading days, random seed 42.

### Minimum-variance portfolio

| Stock | Weight |
|---|---|
| ITC | 27.4% |
| SUNPHARMA | 27.3% |
| HDFCBANK | 18.5% |
| TCS | 14.8% |
| RELIANCE | 9.1% |
| LT | 2.0% |
| M&M | 0.8% |

About 88% of the portfolio sits in four stocks. The optimizer gives almost nothing to M&M and LT, the two most volatile stocks in the group.

### Risk (95%, 21 days)

| Scenario | Average correlation | VaR | Expected Shortfall |
|---|---|---|---|
| Baseline (historical correlations) | 0.28 | 5.05% | 6.55% |
| Moderate stress | about 0.46 | 6.12% | 7.92% |
| High stress | 0.64 | 7.11% | 9.10% |

Moderate and high stress move every pairwise correlation 25% and 50% of the way towards 1.

![Distribution of simulated portfolio returns](images/return_distribution.png)

### What I found

- **Correlation drives the risk.** Going from baseline to high stress raises the VaR from 5.05% to 7.11% (about 41%) and ES from 6.55% to 9.10% (about 39%). Volatilities and weights were unchanged so the whole increase comes from weaker diversification.
- **The increase is steady and not explosive.** Across ten stress levels each step added between about 0.25 and 0.5 percentage points of VaR and the increase was smallest at the highest level. At an average correlation of 0.93, VaR was 8.42%, about 67% above baseline.
- ES is about 1.27 to 1.30 times VaR at every stress level so the average loss beyond the VaR threshold is meaningfully worse than the threshold itself.

![VaR and ES by scenario](images/scenario_risk.png)

![Risk as correlations rise](images/stress_curve.png)

### Comparison with historical data

As a check I applied the same GMV weights to the actual daily returns, built overlapping 21-day returns, and computed VaR and ES directly (1,215 windows).

| | Monte Carlo | Historical |
|---|---|---|
| VaR | 5.05% | 5.17% |
| Expected Shortfall | 6.55% | 7.09% |

The VaR figures are close. Historical ES is about 8% higher than the simulated one which is consistent with the real data having fatter tails than a normal distribution but I did not test this formally. The historical windows overlap so they contain only roughly 58 independent months and this comparison is rough.

## Method and assumptions

- **Distribution:** daily returns are drawn from a multivariate normal distribution with the historical mean returns and covariance matrix. The Cholesky step gives the draws the right volatilities and correlations but the shape of the distribution stays normal.
- **Monthly return:** 21 daily returns are compounded: the product of (1 + daily return) minus 1.
- **VaR and ES:** VaR is the 5th percentile of the 10,000 simulated portfolio returns shown as a loss. ES is the average of the returns at or below that percentile.
- **Portfolio:** the GMV weights are held fixed over the month in the simulation. Weights are long-only and sum to 1.
- **Stress method:** each off-diagonal correlation *c* becomes *c + (1 - c) × s*, with *s* = 0.25 (moderate) and 0.5 (high). The stressed covariance matrices are checked to be positive definite before use. The stress curve runs *s* from 0 to 0.9 (at *s* = 1 all correlations equal 1 and the matrix cannot be decomposed).
- **Random numbers:** the same random draws are reused for every scenario.

## Run it yourself

```
git clone https://github.com/DevShinde007/monte-carlo-portfolio-var.git
cd monte-carlo-portfolio-var
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Mac/Linux
python -m pip install -r requirements.txt
python monte_carlo.py
```

The script saves the daily returns, simulation results, GMV portfolio returns and an Excel workbook of the tables, plus three charts, to the current folder. These files are not included in the repository.

The script downloads the last five years of data from Yahoo Finance each time it runs, so the window moves over time and re-running later will give different numbers. The results above use data through 24 December 2026.

## Limitations

- **Normal returns.** The simulation cannot produce fat tails, skewness or volatility clustering, so it may understate tail risk. The higher historical ES is consistent with this, but it is not proof.
- **In-sample estimates.** The means, covariances and GMV weights all come from the same five years that the risk is measured on, which makes the estimates optimistic. Minimum-variance weights are also known to be sensitive to estimation error.
- **Drift.** The simulation includes each stock's historical average return, which works out to roughly +1% a month for the portfolio. That is a noisy estimate and it reduces the simulated losses. A zero-drift run would show how much it matters.
- **The stress scenarios are one specific choice.** Pulling every correlation towards 1 by the same fraction is a simple stress not a forecast and it is not calibrated to any historical crisis.
- **The historical check is rough.** It uses overlapping windows and assumes daily rebalancing to the GMV weights while the simulation holds the weights fixed for the month.
- **One small portfolio.** Seven large-cap Indian stocks over one five-year period. The stocks share exposure to the same market and the results do not necessarily apply to other portfolios or periods.

## Possible next steps

- Simulate from a Student-t distribution or bootstrap historical days to capture fat tails
- Compare the GMV portfolio with an equal-weight portfolio
- Test the weights out of sample (estimate on one period, measure risk on the next)
- Run a zero-drift version

## Credit and disclaimer

Inspired by the Monte Carlo portfolio risk project in a beginner quant finance guide by @nishantaqc. The minimum-variance portfolio, the correlation stress curve and the historical comparison are extensions. This project is for learning only and is not investment advice. Simulated risk figures are not forecasts.

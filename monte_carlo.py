import yfinance as yf
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import matplotlib.pyplot as plt

stocks = [
    "RELIANCE.NS",
    "HDFCBANK.NS",
    "TCS.NS",
    "LT.NS",
    "ITC.NS",
    "SUNPHARMA.NS",
    "M&M.NS"
]

data = yf.download(
    stocks,
    period="5y",
    interval="1d",
    auto_adjust=True
)

print(data.head())

print("\nDataset dimensions:")
print(data.shape)

print("\nMissing values:")
print(data["Close"].isnull().sum())

print("\nLast five observations:")
print(data["Close"].tail())

# Calculate daily stock returns

returns = data["Close"].pct_change()

print("\nFirst five daily returns:")
print(returns.head(10))

print("\nNumber of observations:")
print(returns.shape)

print("\nMissing returns:")
print(returns.isnull().sum())

# Remove the first row containing missing returns
returns = returns.dropna()

print("\nCleaned returns:")
print(returns.head())

print("\nCleaned dataset dimensions:")
print(returns.shape)

print("\nMissing values after cleaning:")
print(returns.isnull().sum())

# Save cleaned daily returns to CSV
returns.to_csv("daily_returns.csv")

print("\nDaily returns saved successfully!")

# Calculate mean daily returns
mean_returns = returns.mean()

# Calculate daily standard deviation (volatility)
daily_volatility = returns.std()

print("\nMean Daily Returns:")
print(mean_returns)

print("\nDaily Volatility:")
print(daily_volatility)

# Calculate variance-covariance matrix
covariance_matrix = returns.cov()

print("\nVariance-Covariance Matrix:")
print(covariance_matrix)

# Perform Cholesky decomposition
cholesky_matrix = np.linalg.cholesky(covariance_matrix.to_numpy())

print("\nCholesky Decomposition:")
print(cholesky_matrix)


# MONTE CARLO SIMULATION

n_simulations = 10000
trading_days = 21
n_stocks = len(returns.columns)

rng = np.random.default_rng(42)

random_numbers = rng.standard_normal(
    size=(n_simulations, trading_days, n_stocks)
)

correlated_random_numbers = random_numbers @ cholesky_matrix.T

simulated_daily_returns = (
    correlated_random_numbers + mean_returns.to_numpy()
)

simulated_monthly_returns = (
    np.prod(1 + simulated_daily_returns, axis=1) - 1
)

simulation_results = pd.DataFrame(
    simulated_monthly_returns,
    columns=returns.columns
)

simulation_results.to_csv("monte_carlo_results.csv", index=False)

print("\nFirst five simulated monthly returns:")
print(simulation_results.head())

print("\nSimulation dimensions:")
print(simulation_results.shape)

print("\nAverage simulated monthly returns:")
print(simulation_results.mean())

print("\nMonte Carlo results saved successfully!")

# GMV PORTFOLIO OPTIMISATION

def portfolio_variance(weights):
    return weights.T @ covariance_matrix.to_numpy() @ weights

constraints = (
    {"type": "eq", "fun": lambda weights: np.sum(weights) - 1}
)

bounds = tuple((0, 1) for stock in returns.columns)

initial_weights = np.repeat(1/n_stocks, n_stocks)

gmv_result = minimize(
    portfolio_variance,
    initial_weights,
    method="SLSQP",
    bounds=bounds,
    constraints=constraints,
    options={"ftol": 1e-12, "maxiter": 1000}
)

if gmv_result.success:

    gmv_weights = gmv_result.x

    gmv_portfolio = pd.Series(
        gmv_weights,
        index=returns.columns
    )

    print("\nGMV Portfolio Weights:")
    print(gmv_portfolio)

    print("\nTotal Portfolio Weight:")
    print(gmv_weights.sum())

else:
    raise RuntimeError(
        f"GMV optimisation failed: {gmv_result.message}"
    )

# Calculate simulated monthly portfolio returns

portfolio_returns = simulation_results @ gmv_weights

print("\nFirst five simulated portfolio returns:")
print(portfolio_returns.head())

print("\nNumber of simulated portfolio returns:")
print(len(portfolio_returns))

# Save simulated portfolio returns to CSV

portfolio_returns.to_csv(
    "gmv_portfolio_returns.csv",
    index=False,
    header=["Portfolio_Return"]
)

print("\nGMV portfolio returns saved successfully!")

# VALUE AT RISK (VaR) AND EXPECTED SHORTFALL (ES)

var_95 = np.percentile(portfolio_returns, 5)

es_95 = portfolio_returns[portfolio_returns <= var_95].mean()

var_95_loss = -var_95 * 100
es_95_loss = -es_95 * 100

print("\n95% Value at Risk (VaR):")
print(f"{var_95_loss:.2f}%")

print("\n95% Expected Shortfall (ES):")
print(f"{es_95_loss:.2f}%")

# CORRELATION Matrix

correlation_matrix = returns.corr()

moderate_correlation = correlation_matrix.copy()

high_correlation = correlation_matrix.copy()

for i in range(len(correlation_matrix)):
    for j in range(len(correlation_matrix)):
        if i != j:

            original_corr = correlation_matrix.iloc[i, j]

            moderate_correlation.iloc[i, j] = (
                original_corr + (1 - original_corr) * 0.25
            )

            high_correlation.iloc[i, j] = (
                original_corr + (1 - original_corr) * 0.50
            )

print("\nBaseline Historical Correlation Matrix:")
print(correlation_matrix)

print("\nModerately Stressed Correlation Matrix:")
print(moderate_correlation)

print("\nHighly Stressed Correlation Matrix:")
print(high_correlation)

# CORRELATION SENSITIVITY ANALYSIS

volatility_matrix = np.diag(daily_volatility.to_numpy())

moderate_covariance = (
    volatility_matrix @ moderate_correlation.to_numpy() @ volatility_matrix
)

high_covariance = (
    volatility_matrix @ high_correlation.to_numpy() @ volatility_matrix
)

for name, covariance in [
    ("Moderate", moderate_covariance),
    ("High", high_covariance)
]:
    minimum_eigenvalue = np.linalg.eigvalsh(covariance).min()

    print(f"\nMinimum Eigenvalue - {name}: {minimum_eigenvalue}")

    if minimum_eigenvalue <= 0:
        raise ValueError(f"{name} covariance matrix is not positive definite.")

def simulate_stressed_portfolio(covariance):
    cholesky = np.linalg.cholesky(covariance)

    correlated_random = random_numbers @ cholesky.T

    daily_returns = correlated_random + mean_returns.to_numpy()

    monthly_returns = np.prod(1 + daily_returns, axis=1) - 1

    stock_simulations = pd.DataFrame(
        monthly_returns,
        columns=returns.columns
    )

    return stock_simulations @ gmv_weights


moderate_portfolio_returns = simulate_stressed_portfolio(
    moderate_covariance
)

high_portfolio_returns = simulate_stressed_portfolio(
    high_covariance
)

scenario_returns = pd.DataFrame({
    "Baseline": portfolio_returns,
    "Moderate Stress": moderate_portfolio_returns,
    "High Stress": high_portfolio_returns
})

risk_results = {}

for scenario in scenario_returns.columns:
    var = np.percentile(scenario_returns[scenario], 5)

    es = scenario_returns.loc[
        scenario_returns[scenario] <= var,
        scenario
    ].mean()

    risk_results[scenario] = {
        "VaR (%)": -var * 100,
        "Expected Shortfall (%)": -es * 100
    }

risk_comparison = pd.DataFrame(risk_results).T

print("\nPortfolio Risk Comparison:")
print(risk_comparison.round(4))

# SAVE CONSOLIDATED RESULTS IN EXCEL

stock_statistics = pd.DataFrame({
    "Mean Daily Return": mean_returns,
    "Daily Volatility": daily_volatility
})

gmv_weights_table = gmv_portfolio.to_frame(
    name="GMV Weight"
)

moderate_covariance_table = pd.DataFrame(
    moderate_covariance,
    index=returns.columns,
    columns=returns.columns
)

high_covariance_table = pd.DataFrame(
    high_covariance,
    index=returns.columns,
    columns=returns.columns
)

with pd.ExcelWriter(
    "Monte_Carlo_Portfolio_Results.xlsx",
    engine="openpyxl"
) as writer:

    stock_statistics.to_excel(
        writer, sheet_name="Stock Statistics"
    )

    covariance_matrix.to_excel(
        writer, sheet_name="Covariance Matrix"
    )

    correlation_matrix.to_excel(
        writer, sheet_name="Baseline Correlation"
    )

    moderate_correlation.to_excel(
        writer, sheet_name="Moderate Correlation"
    )

    high_correlation.to_excel(
        writer, sheet_name="High Correlation"
    )

    moderate_covariance_table.to_excel(
        writer, sheet_name="Moderate Covariance"
    )

    high_covariance_table.to_excel(
        writer, sheet_name="High Covariance"
    )

    gmv_weights_table.to_excel(
        writer, sheet_name="GMV Weights"
    )

    risk_comparison.to_excel(
        writer, sheet_name="Risk Comparison"
    )

print("\nConsolidated Excel workbook saved successfully!")

# CHART 1: Distribution of simulated portfolio returns with VaR and ES

fig, ax = plt.subplots(figsize=(9, 5))

ax.hist(portfolio_returns * 100, bins=80, color="steelblue", alpha=0.8)

ax.axvline(
    var_95 * 100, color="orange", linestyle="--", linewidth=2,
    label=f"95% VaR: {var_95_loss:.2f}% loss"
)
ax.axvline(
    es_95 * 100, color="red", linestyle="--", linewidth=2,
    label=f"95% ES: {es_95_loss:.2f}% loss"
)

ax.set_title("Simulated 21-day GMV portfolio returns (baseline correlations)")
ax.set_xlabel("21-day portfolio return (%)")
ax.set_ylabel("Number of simulations")
ax.legend()

fig.tight_layout()
fig.savefig("chart_1_return_distribution.png", dpi=130)
plt.close(fig)

# CHART 2: VaR and ES under the three correlation scenarios

ax = risk_comparison.plot(
    kind="bar", figsize=(8, 5), color=["orange", "red"], rot=0
)

for container in ax.containers:
    ax.bar_label(container, fmt="%.2f")

ax.set_title("Portfolio risk under stressed correlations (95%, 21 days)")
ax.set_ylabel("Loss (% of portfolio)")
ax.set_xlabel("")

fig = ax.get_figure()
fig.tight_layout()
fig.savefig("chart_2_scenario_risk.png", dpi=130)
plt.close(fig)

# CORRELATION STRESS CURVE

stress_levels = np.arange(0, 1.0, 0.1)

off_diagonal = ~np.eye(n_stocks, dtype=bool)
base_correlation = correlation_matrix.to_numpy()

curve_rows = []

for stress in stress_levels:
    stressed_correlation = base_correlation.copy()

    stressed_correlation[off_diagonal] = (
        base_correlation[off_diagonal]
        + (1 - base_correlation[off_diagonal]) * stress
    )

    stressed_covariance = (
        volatility_matrix @ stressed_correlation @ volatility_matrix
    )

    stressed_returns = simulate_stressed_portfolio(stressed_covariance)

    stressed_var = np.percentile(stressed_returns, 5)
    stressed_es = stressed_returns[stressed_returns <= stressed_var].mean()

    curve_rows.append({
        "Stress level": stress,
        "Average correlation": stressed_correlation[off_diagonal].mean(),
        "VaR (%)": -stressed_var * 100,
        "Expected Shortfall (%)": -stressed_es * 100
    })

stress_curve = pd.DataFrame(curve_rows)

print("\nCorrelation Stress Curve:")
print(stress_curve.round(4))

fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(
    stress_curve["Average correlation"], stress_curve["VaR (%)"],
    marker="o", label="95% VaR"
)
ax.plot(
    stress_curve["Average correlation"], stress_curve["Expected Shortfall (%)"],
    marker="o", label="95% Expected Shortfall"
)

ax.set_title("Portfolio risk as correlations rise")
ax.set_xlabel("Average pairwise correlation")
ax.set_ylabel("Loss (% of portfolio)")
ax.legend()
ax.grid(True, alpha=0.3)

fig.tight_layout()
fig.savefig("chart_3_stress_curve.png", dpi=130)
plt.close(fig)

# HISTORICAL VaR CHECK

daily_portfolio_returns = returns @ gmv_weights

historical_monthly_returns = (
    (1 + daily_portfolio_returns).rolling(trading_days).apply(np.prod, raw=True)
    - 1
).dropna()

historical_var = np.percentile(historical_monthly_returns, 5)
historical_es = historical_monthly_returns[
    historical_monthly_returns <= historical_var
].mean()

method_comparison = pd.DataFrame({
    "Monte Carlo (baseline)": {
        "VaR (%)": var_95_loss,
        "Expected Shortfall (%)": es_95_loss
    },
    "Historical (actual data)": {
        "VaR (%)": -historical_var * 100,
        "Expected Shortfall (%)": -historical_es * 100
    }
})

print("\nMonte Carlo vs Historical Risk:")
print(method_comparison.round(4))

print(f"\nNumber of overlapping historical 21-day windows: "
      f"{len(historical_monthly_returns)}")

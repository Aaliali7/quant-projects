import numpy as np
from portfolio_opt import (
    load_prices, log_returns, annualized_stats,
    random_portfolios, portfolio_performance,
    tangency_portfolio, efficient_frontier, plot_frontier
)

TICKERS = ["AAPL","MSFT","JPM","NVDA","XOM","PG","KO","AMZN"]
START = "2018-01-01"
RISK_FREE = 0.03

prices = load_prices(TICKERS, start=START)
rets = log_returns(prices)
mu, cov = annualized_stats(rets, risk_free=RISK_FREE)

cloud = random_portfolios(3000, mu, cov, rf=RISK_FREE, seed=42)
best_idx = int(np.nanargmax(cloud["sharpe"]))
best_w = cloud["weights"][best_idx]
best_ret, best_vol, best_sharpe = portfolio_performance(best_w, mu, cov, RISK_FREE)

w_tan = tangency_portfolio(mu, cov, rf=RISK_FREE)
tan_ret, tan_vol, tan_sharpe = portfolio_performance(w_tan, mu, cov, RISK_FREE)
Wef, Ref, Vef = efficient_frontier(mu, cov, n_points=80)

plt = plot_frontier(Vef, Ref, rp=(tan_vol, tan_ret), label="Efficient Frontier")
plt.savefig("efficient_frontier.png", dpi=160)
print("Saved: efficient_frontier.png")

def pretty_alloc(weights, tickers):
    items = [f"{t}:{w:.2%}" for t,w in zip(tickers, weights)]
    return ", ".join(items)

print("Tangency Portfolio:")
print("  Return ~", round(tan_ret,4), "Vol ~", round(tan_vol,4), "Sharpe ~", round(tan_sharpe,3))
print("  Weights:", pretty_alloc(w_tan, TICKERS))

print("\nBest Random Portfolio:")
print("  Return ~", round(best_ret,4), "Vol ~", round(best_vol,4), "Sharpe ~", round(best_sharpe,3))
print("  Weights:", pretty_alloc(best_w, TICKERS))

from __future__ import annotations
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

def load_prices(tickers, start="2015-01-01", end=None, interval="1d"):
    data = yf.download(tickers, start=start, end=end, interval=interval, auto_adjust=True, progress=False)
    if isinstance(tickers, str):
        prices = data['Close'].to_frame(name=tickers)
    else:
        prices = data['Close']
    prices = prices.dropna(how="all")
    return prices

def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return np.log(prices / prices.shift(1)).dropna(how="any")

def annualized_stats(returns: pd.DataFrame, risk_free: float = 0.0, periods_per_year: int = 252):
    mu_daily = returns.mean()
    cov_daily = returns.cov()
    mu_ann = mu_daily * periods_per_year
    cov_ann = cov_daily * periods_per_year
    return mu_ann, cov_ann

def portfolio_performance(weights: np.ndarray, mu: pd.Series, cov: pd.DataFrame, rf: float=0.0):
    w = np.asarray(weights)
    ret = float(np.dot(w, mu.values))
    vol = float(np.sqrt(np.dot(w, np.dot(cov.values, w))))
    sharpe = (ret - rf) / vol if vol > 0 else np.nan
    return ret, vol, sharpe

def random_portfolios(n: int, mu: pd.Series, cov: pd.DataFrame, rf: float=0.0, seed: int|None=None):
    rng = np.random.default_rng(seed)
    k = len(mu)
    W = rng.random((n, k))
    W = W / W.sum(axis=1, keepdims=True)
    rets = np.zeros(n); vols = np.zeros(n); sharpes = np.zeros(n)
    for i in range(n):
        rets[i], vols[i], sharpes[i] = portfolio_performance(W[i], mu, cov, rf)
    return {"weights": W, "ret": rets, "vol": vols, "sharpe": sharpes}

def min_variance_portfolio(mu: pd.Series, cov: pd.DataFrame):
    Sigma = cov.values
    ones = np.ones(len(mu))
    Sigma_inv = np.linalg.pinv(Sigma)
    w = Sigma_inv @ ones / (ones @ Sigma_inv @ ones)
    return w

def tangency_portfolio(mu: pd.Series, cov: pd.DataFrame, rf: float=0.0):
    Sigma_inv = np.linalg.pinv(cov.values)
    ones = np.ones(len(mu))
    excess = mu.values - rf*ones
    w_unnorm = Sigma_inv @ excess
    w = w_unnorm / np.sum(w_unnorm)
    return w

def efficient_frontier(mu: pd.Series, cov: pd.DataFrame, n_points: int = 50, w_min: float|None=None):
    w_minvar = min_variance_portfolio(mu, cov)
    w_tan = tangency_portfolio(mu, cov, rf=0.0)
    weights, returns, vols = [], [], []
    for a in np.linspace(-0.2, 1.2, n_points):
        w = a*w_tan + (1-a)*w_minvar
        if w_min is not None:
            w = np.maximum(w, w_min)
            w = w / w.sum()
        r, v, _ = portfolio_performance(w, mu, cov, 0.0)
        weights.append(w); returns.append(r); vols.append(v)
    return np.array(weights), np.array(returns), np.array(vols)

def plot_frontier(vols, rets, rp=None, label="Efficient Frontier"):
    plt.figure()
    plt.plot(vols, rets, label=label)
    if rp is not None:
        plt.scatter([rp[0]], [rp[1]], label="Selected Portfolio")
    plt.xlabel("Volatility (σ, annualized)")
    plt.ylabel("Return (annualized)")
    plt.title("Efficient Frontier")
    plt.legend()
    plt.tight_layout()
    return plt


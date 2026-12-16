# Upgraded_Black_Scholes_Option_Valuation_Model
Black Scholes is a land mark work in the world of derivatives but due to the various regim changes , crashes , financial disasters and digital developments most of the assumptions of the model are proved to be false making the model irrelevant. Upgraded BS attends to the unrealistic assumptions and attempts to targetedly revamp those assumptions 

The assumption of returns being normally distributed has been changed to being t-distributed . The assumption of constant volatility has been changed to dynamic volatility calculator which calculates the historic implied volatility through FHS/Monte-Carlo and compares to current implied volatility assesses the spread and picks the volatility accordingly.

The model is under back testing and validations from experts ,the model needs tier 1 data from NSE and systems with massive computational capabilities. With apt financial and technological resource deployment the model can host live market data.

What it does: For every strike of the next covered monthly NIFTY 50 expiry, Model estimates a ceiling price, a fair price, and a floor price, then issues a cost-aware verdict: BUY_EDGE, SELL_EDGE, or NO_EDGE.
It does not predict a single point and hope. It forecasts the distribution of future implied volatility, converts that distribution into a price band, and only calls an edge when the market price sits outside the band and survives a stability stress test.

Status: Core pipeline complete and self-tested. Full historical validation from 2006 to today across 1-minute, 5-minute, weekly, and monthly resolutions is in progress. Current results are from sandbox / synthetic data. Test T8 (stability) is 85% complete.

________________________________________

1. Why this model exists

Most option pricing tools answer: "What should this option cost if volatility stays where it is?"
Model answers a harder, more useful question:
Output	How it is built	How to read it
Fair price	Mean of Black-76 prices over 10,000 simulated IV paths	Central estimate under the forecast IV distribution
Ceiling price	Black-76 price at the upper IV band (90th percentile factor, beta-adjusted, with parameter uncertainty)	Upper plausible price. Market above the floor logic in code is compared against this band
Floor price	Black-76 price at the lower IV band (10th percentile factor, beta-adjusted, with parameter uncertainty)	Lower plausible price
Verdict	Market vs. band, after costs and stability stress	BUY_EDGE if market < ceiling, SELL_EDGE if market > floor, else NO_EDGE

 "Given how NIFTY implied volatility actually moves, what is a fair price, how far could it plausibly go, and is the market price far enough outside that range to be worth trading after costs?"
 That shift, from a static Black-Scholes price to a forecast distribution + band + costs + gates, is the core idea.
The three outputs
In plain terms: ceiling and floor are the edges of the plausible range. Fair is the middle. An edge exists only outside the range.

________________________________________

2. How it works: 7-stage pipeline

Single-file implementation: Upgraded_BS_Indian_Index_Options_Price_Estimator.py
1.	Ingest
Old-format + UDiFF bhavcopy parsers into one canonical schema. Incremental fetch: only missing days are downloaded. NSE holidays, India VIX, and cache handling included, with circuit-breaker fail-fast when offline.
2.	Clean
Liquidity and quality filters, OTM-side selection, parity forward from put-call parity, and trading-day time to expiry. No calendar-day shortcuts.
3.	IV
Vectorized Black-76 implied volatility (Newton + bisection fallback), standardized-moneyness smile grid, total-variance tenor interpolation, and a clean 25-day ATM IV series. Never extrapolates beyond observed tenors.
4.	Forecast
Recency-weighted AR(1) on log ATM IV, fitted with weighted Huber robust regression. Winsorized shock pool + seeded moving-block bootstrap refits + 10,000-path simulation produce the factor f: the ratio of future path-RMS IV to current IV.
5.	Smile
Beta(k, T): how much each smile node moves when ATM IV moves. Recency / liquidity-weighted Huber regression, HAC errors, smoothed in moneyness, shrunk toward 1. This is what lets one ATM forecast price every strike correctly, not just ATM.
6.	Valuation
sigma_q = sigma_mkt * f_q ^ beta. Black-76 converts IV quantiles to ceiling / floor prices. Fair price is the mean over simulated paths. Round-trip costs (brokerage, exchange / SEBI, STT, GST, stamp, spread) are deducted before any edge is claimed. Lot size comes from config, never hard-coded.
7.	Guard
AsOf look-ahead enforcement: every fit and forecast can only see data up to its as-of date. If a gate fails, today returns STOP and issues no prices.
Key design choices
•	Probabilistic, not point-only: 10th to 90th percentile band, not a single forecast.
•	Robust by default: Huber loss, recency weights with a floor, winsorized shocks, HAC standard errors.
•	Reproducible: Seeded simulation, config hash (version_id) on every output, cached simulation.
•	Cost-aware: An edge that does not survive costs is NO_EDGE.
•	Fail-safe: Gates override enthusiasm. No price is better than an unvalidated price.
________________________________________

3. Quickstart

# 1. Self-test: ~50 checks, ~10 s, no internet needed
python Upgraded_BS_Indian_Index_Options_Price_Estimator.py selftest

# 2. Synthetic end-to-end demo
python Upgraded_BS_Indian_Index_Options_Price_Estimator.py demo

# 3. Fetch only what is missing: bhavcopy, India VIX, NSE holidays
python Upgraded_BS_Indian_Index_Options_Price_Estimator.py refresh --start 2020-01-01

# 4. Price every strike of the next covered MONTHLY expiry
python Upgraded_BS_Indian_Index_Options_Price_Estimator.py today --config cfg.json
Gate / Test	What it checks	Bar to pass
T1 Data sanity	ATM IV vs India VIX co-movement, no roll artifacts, no quality break	Correlation > 0.5, outlier share < 5%
T2 Core forecast	Strict walk-forward: does the model beat "IV stays put"?	OOS R2 > 0, HAC Diebold-Mariano p < alpha, forecast slope > 0, and no worse than plain OLS AR(1)
T3 Band coverage	Do realised path-RMS IV ratios land inside the 10th to 90th band ~80% of the time?	Coverage 80% +/- 10pp, >= 30 obs, Kupiec p > 0.05
T4 Beta vs 1	Does estimated beta(k) beat assuming beta = 1?	Wins by >= 5% on variance decomposition
T5 Call / Put agreement	Do call and put at the same strike agree?	Same verdict, else distrust the strike
T6 Smile sanity	Is the smile arbitrage-consistent?	Butterfly second difference >= 0
T7 Delta-hedged PnL	Do signalled trades make money after delta hedging?	95% bootstrap CI > 0
T8 Stability	Does the verdict survive changing start year, horizon, alpha, percentiles, event windows?	>= 80% agreement across configs
T9 Hold to expiry	Does the module forecast add information beyond market IV?	Module coefficient > 0, p < 0.05

 # 5. Use a broker / terminal chain export instead of NSE
 python Upgraded_BS_Indian_Index_Options_Price_Estimator.py today --chain-file my_chain.csv

# 6. Price from latest cached EOD file only
python Upgraded_BS_Indian_Index_Options_Price_Estimator.py latest

# 7. One option, gated
python Upgraded_BS_Indian_Index_Options_Price_Estimator.py auto --strike 24000 [--put]

# 8. Refresh + re-price every N seconds (min 60)
python Upgraded_BS_Indian_Index_Options_Price_Estimator.py watch --every 300
Data priority for today: live NSE chain -> your --chain-file -> latest EOD bhavcopy. Every output labels chain_source, price_basis, and notes.
Config overrides go in JSON, for example:
{"costs": {"lot_size": 75, "brokerage": 20, "stt_premium": 0.001}}
Set lot size from the current NSE circular. Lot sizes change, so the model refuses to assume one.
________________________________________

4. Validation: built to be disproven, not just demonstrated

Model does not trust its own forecast. It has to earn the right to price.
If T1 or T2 fail, today returns STOP and issues no prices. Use --ignore-gates only to inspect unvalidated numbers, which are then flagged gates_overridden.
What is already proven on sandbox data
•	~50 self-test checks pass, including Black-76 price to IV to price round-trip < 1e-8, put-call parity < 1e-10, price strictly increasing in sigma, positive vega, identical canonical output from old-format and UDiFF parsers, monthly-expiry classifier, recency-weight floor, and same-seed simulation reproducibility.
•	T2 is calibrated against randomness: a pure random walk passes T2 in at most 2 of 20 trials in self-test. The gate is not easy to pass by luck.
•	Synthetic end-to-end demo runs from bhavcopy to ATM series to T2 to beta to valuation, so the full pipeline is exercisable without NSE downloads.
These are engineering and logic proofs. They show the machinery is correct. The economic proof, that the band and edge hold on real NIFTY history, is exactly what the full backtest below is designed to deliver.
________________________________________

5. The full backtest: 2006 to today, 1-min / 5-min / weekly / monthly

This is where the model scales from promising to proven.
Scope
•	History: 2006 to today, about 20 years of NIFTY 50 index options
•	Resolutions: 1-minute, 5-minute, weekly, and monthly
•	Purpose: Test whether ceiling, floor, and fair prices hold across regimes: 2008 crisis, 2013 taper, 2016 demonetisation, 2020 COVID spike, 2022 rate shock, and calm low-VIX periods
Why all four resolutions? They answer different questions:
•	Monthly: The core use case. Monthly expiries are the most liquid, the cleanest, and the focus of the current model.
•	Weekly: Tests whether the same beta + forecast logic transfers to shorter horizons, under a separate pre-registered gate.
•	5-minute and 1-minute: Tests intraday stability of the band. Does the edge survive microstructure noise, or does it only appear at daily close? This is the strictest test of the model, and the most computationally demanding.
Why this is computationally intensive, and why that is a good sign
A 20-year, multi-resolution backtest is not a single run. It is thousands of walk-forward origins, each requiring:
•	Refit of the weighted Huber AR(1)
•	50 bootstrap refits for parameter uncertainty
•	10,000 simulated IV paths over the horizon
•	Beta(k) re-estimation across the smile
•	Valuation across every strike
Multiply that by ~5,000 trading days, by multiple expiries, by 4 resolutions, and by the full T8 stability grid, and the workload grows from seconds to days on a single laptop. The bottleneck is compute, not design. The pipeline is already vectorized, cached, and incremental. It does not need to be rewritten to scale. It needs parallel workers, more RAM, and longer runtimes.
That is the optimistic framing, and it is accurate: the model was built to be run at scale, and the remaining work is execution at scale.
Current status
•	Sandbox / synthetic results: Complete. Used to verify logic, gates, and end-to-end flow.
•	T8 Stability: 85% complete. 85% of the configuration sweep (start year, horizon, alpha, percentiles, event windows) has been run. The remaining 15% is the long tail of configurations, mostly the earliest start years and the longest horizons, which are the slowest to compute.
•	Full 2006 to today backtest: In progress, pending compute. Results will be reported per resolution and per regime, not as a single blended number.
What happens next
1.	Finish the remaining 15% of T8 on the current config grid.
2.	Run the full walk-forward backtest on monthly EOD data first, because it is the primary use case and the fastest to complete.
3.	Extend to weekly, then 5-minute, then 1-minute, reusing the same pipeline and gates.
4.	Publish coverage, T2 stats, and stability agreement per resolution, with regime breakdowns.
5.	Only after T2 + T3 pass on monthly core does the weekly gate open. Weekly contracts are not valued until then, by design.
________________________________________

6. Research extensions, deliberately gated

Two extensions are implemented as gates, not features, so they cannot silently change live prices:
•	Part F, Conditional Skew Trigger: Five conditions required, including T2 pass and two consecutive monthly reviews. Default OFF.
•	Weekly Gate: Requires pre-registration hash + T2 + T3 pass on monthly core. Default CLOSED.
This is intentional conservatism. A model that can say "not yet" is more trustworthy than one that always has an answer.
________________________________________

7. Limitations, stated plainly

•	Sandbox results prove logic, not live profitability.
•	The model prices monthly expiries as its core case. Weekly and intraday use are research until their gates pass.
•	No model predicts volatility perfectly. The band is probabilistic: about 80% of realised outcomes are expected inside the 10th to 90th band, which means about 20% will fall outside.
•	Costs, lot size, and risk-free rate must be set from current NSE / broker sources. Stale costs create false edges.
•	Past performance, once the full backtest is complete, will still not guarantee future performance. Regimes change, which is why recency weights and walk-forward gates exist.
________________________________________

8. For reviewers, recruiters, and collaborators

If you are evaluating this project, here is what to look for:
•	A complete, runnable system, not a notebook sketch: parsers, cleaning, IV, forecast, smile, valuation, costs, gates, CLI, caching, and self-tests in one file.
•	A falsifiable design: T1 to T9 are pre-specified pass / fail gates. The Modelan stop itself.
•	A scaling story with a clear bottleneck: the next step is compute for a 20-year, multi-resolution backtest, not a redesign.
•	A realistic claim: ceiling / floor / fair prices as a probabilistic band, not a crystal ball.
The most valuable next contribution is compute: parallel walk-forward runs, cloud workers, or a longer runtime to complete T8 and the 2006 to today backtest.
________________________________________

9. Reproducibility

•	Python 3.9+, numpy, pandas, scipy, statsmodels, requests
•	Seeded simulation (seed: 12345 by default)
•	Config hash on every valuation output
•	selftest runs without internet
________________________________________

10. Disclaimer

This is research and education, not investment advice. Do not trade on sandbox results. Do not trade on unvalidated outputs flagged gates_overridden. Validate on real data, with real costs, before any live use.
The computational limits of the developer(me) is limiting the model .With better equipment and access to NSE tier 1 data the model could be implemented in real world valuations.



# Pluto: personal finance

Pluto logs expenses and investments, answers questions about them, and (new) helps you plan.
Everything below is stored in one local SQLite file, `data/pluto/pluto.db`. The market-data,
portfolio, backtest and forecast features also use Postgres/Redis/Qdrant and live data sources
and are described in their own module docstrings.

## What you can say

| Say | Intent | What happens |
|---|---|---|
| "log 500 for groceries" | `pluto_log_expense` | Saves it. Accepts "₹1,500", "5k", "2 lakh", "four hundred fifty rupees". Rejects zero, negatives, nan, absurd values. |
| "give me my budget summary" | `pluto_get_budget_summary` | Totals by category (where the money went). |
| "set a food budget of 8000" | `pluto_set_budget` | A monthly limit for one category. "Remove my food budget" deletes it. |
| "am I over budget?" | `pluto_budget_status` | Spending this month against each limit. |
| "what subscriptions am I paying for?" | `pluto_recurring_expenses` | Regular charges found in your log, with monthly cost. |
| "how much can I spend today?" | `pluto_safe_to_spend` | What is left per remaining day. |
| "my monthly income is 85000" | `pluto_set_income` | Needed for the health score and as a fallback for safe-to-spend. |
| "how healthy are my finances?" | `pluto_financial_health` | A 0-100 score with the parts shown. |
| "what if I invest 10000 a month for 15 years at 12 percent?" | `pluto_scenario_plan` | Projection with a plus-or-minus 3 point range. |
| "export my expenses for tax filing" | `pluto_export_tax` | Two CSVs in `data/pluto/exports/`. |
| "forecast my spending" | `pluto_forecast_spending` | Next 7 days with an 80% range for each day and the total. |
| "set my target allocation to 60 stocks, 30 mutual funds, 10 crypto" | `pluto_set_target_allocation` | Saves targets (by asset class or by holding). "Clear my target allocation" removes them. |
| "do I need to rebalance?" / "rebalance with 20000 new money" | `pluto_rebalance_portfolio` | Drift from your targets; what to sell and buy, or a buy-only split of new money. |
| "explain my Infosys holding" | `pluto_explain_holding` | Your position, price behaviour, headlines, fundamentals. |
| "why is the quant score for TCS what it is" | `pluto_explain_quant_score` | The parts that make up the score. |
| "try different moving average windows on Reliance" | `pluto_backtest_sweep` | Grid of fast/slow windows with equity curves (also in the Portfolio tab). |
| "log this receipt /path/photo.jpg" | `pluto_log_receipt` | Reads the photo at the path you type (HEIC too) and logs the total. |
| "bought 10 TCS at 3800" / "track bitcoin's price" | `pluto_track_investment` | Saves the holding: name, quantity and price come from your words. |
| "analyse TCS stock" | `pluto_analyze_asset` | A 0-1 score from the price history, the BUY / HOLD / SELL it supports, and an explanation. |
| "is the market data being rate limited?" | `pluto_data_source_status` | Requests, 429s, cooldowns and retry settings per source. |
| "how big should my emergency fund be" | `pluto_emergency_fund` | 6 to 12 months of expenses; with your savings, months covered and the gap. |
| "my savings are 3 lakh and my EMIs are 20000 a month" | `pluto_set_profile` | Remembers liquid savings, monthly EMIs, age and retirement age for the calculators and the health score. |
| "EMI on 30 lakh at 8.5 percent for 20 years" | `pluto_emi_calculator` | EMI, total repaid, total interest; compares a second tenure; checks EMIs against 35% of income. |
| "compare old and new tax regime on 12 lakh with 1.75 lakh deductions" | `pluto_compare_tax_regimes` | Tax under each regime with 4% cess and the 87A rebate, and which is cheaper. |
| "how much should I save for a 20 lakh car in 5 years" | `pluto_target_plan` | Inflates the goal, gives the monthly SIP (or one lump sum) and the asset mix for that horizon. |
| "how much term insurance do I need on 12 lakh a year" | `pluto_insurance_need` | 10-15x income, and the needs-based figure from loans, education and living costs. |
| "how much to retire at 60, I am 30 and spend 1 lakh a month" | `pluto_retirement_plan` | Expenses at retirement, corpus needed, monthly investment, FIRE numbers. |
| "what is my FIRE number" | `pluto_fire_number` | Lean / Standard / Fat FIRE (25x / 33x / 50x yearly spending). |
| "split my 3 crore corpus into buckets, 1 lakh a month" | `pluto_bucket_plan` | Income bucket for about 12 years of expenses, the rest in growth. |
| "is 7 percent beating 6 percent inflation" | `pluto_real_return` | Real return, and what an amount buys in today's money after N years. |
| "my 2 lakh became 5 lakh in 6 years, CAGR?" | `pluto_cagr` | CAGR, total return, doubling time at that pace. |
| "how long to double my money at 12 percent" | `pluto_doubling_time` | Exact and rule-of-72 years; optionally how fast inflation doubles prices. |
| "5000 SIP for 20 years, 10 percent yearly step up" | `pluto_step_up_sip` | Corpus with a yearly step-up against the same SIP held flat. |
| "sip or lump sum for 6 lakh over 5 years" | `pluto_sip_vs_lumpsum` | The same sum all at once or spread monthly. |
| "can I withdraw 60000 a month from 1 crore for 25 years" | `pluto_swp_plan` | How long a corpus lasts under a systematic withdrawal plan. |
| "how much do I still owe after 5 years" | `pluto_loan_balance` | Balance, principal and interest paid so far. |
| "pay 5000 extra a month on my loan" | `pluto_loan_prepayment` | Months and interest saved by extra payments or a lump sum. |
| "add loan Home 25 lakh at 8.5 percent EMI 26000" | `pluto_add_loan` / `pluto_list_loans` / `pluto_remove_loan` | Saved loans. Their EMIs feed the 35% check and the health score. |
| "avalanche or snowball for my loans" | `pluto_debt_payoff` | Both payoff orders on your saved loans, with interest and months. |
| "HRA exemption, basic 6 lakh, rent 2.4 lakh" | `pluto_hra_exemption` | Old-regime HRA exemption and which limit binds. |
| "tax on 80000 short term and 2 lakh long term gains" | `pluto_capital_gains_tax` | Listed equity: 20% short term, 12.5% over 1.25 lakh long term, loss set-off. |
| "how much 80C room do I have left" | `pluto_tax_saving_headroom` | 80C and NPS headroom (counts logged ELSS/PPF/NSC/NPS this financial year) and the tax it would save. |
| "5000 a month in NPS for 25 years" / "1.5 lakh in PPF" | `pluto_nps_calc` / `pluto_ppf_calc` | Corpus, lump sum and pension; PPF maturity (rate is a default to check). |
| "rent or buy a 1 crore flat if rent is 35000" | `pluto_rent_vs_buy` | Net wealth after N years either way, assumptions listed. |
| "total cost of an 80 lakh flat with 6 percent stamp duty" | `pluto_property_cost` | All-in cost and rental yield. |
| "what is my risk profile" | `pluto_risk_profile` | Capacity vs tolerance, the lower rules, an illustrative asset mix. |
| "how did I do against 50 30 20 last month" | `pluto_budget_rule` | Last month's logged spending sorted into needs, wants, savings. |
| "add savings goal Car 10 lakh in 4 years", "add 5000 to my Car savings goal", "how are my savings goals doing" | `pluto_add_target` / `pluto_target_contribute` / `pluto_target_status` / `pluto_remove_target` | Saved money goals, progress and the SIP each still needs. |
| "share price 500, EPS 25, book value 200" | `pluto_valuation_ratios` | P/E, P/B, ROE, yields, payout, PEG from what you give. |
| "give me a full financial checkup" | `pluto_financial_review` | Emergency fund, EMIs, cover, savings rate, goals: what to fix first. |
| "tax on selling my flat, bought 2015 for 50 lakh, sold for 1 crore" | `pluto_capital_gains_other` | Debt funds, gold and property: holding-period rules, 12.5% vs 20% with indexation for property, slab otherwise. |
| "ESOP tax: 1000 shares, strike 100, FMV 500, sold at 700" | `pluto_esop_tax` | Perquisite tax at exercise (and the cash you need for it), then capital gains on a sale. |
| "what is my XIRR" | `pluto_xirr` | Annualised return from dated cash flows you give, or from your logged investments plus today's value. |
| "add bill Rent 25000 due on the 1st" / "what bills are coming up" / "paid the rent" | `pluto_add_bill` / `pluto_list_bills` / `pluto_bill_paid` / `pluto_remove_bill` | Saved monthly bills with due dates; spoken reminders from the heartbeat. |
| "split 2400 with Asha and Ravi, I paid" | `pluto_split_bill` | Equal or weighted shares with tip, exact to the paisa; notes who owes you. |
| "I lent Asha 500" / "who owes me" / "settled with Asha" | `pluto_add_iou` / `pluto_list_ious` / `pluto_settle_iou` | A ledger of money lent and borrowed, net per person. |
| "show my balance sheet" | `pluto_balance_sheet` | Assets less loans and IOUs, from what you have told Pluto. |
| "how close am I to financial independence" | `pluto_fi_progress` | Progress to 25x expenses, years to go, saving needed, "coast" FI. |
| "can I afford a 12 lakh car on a loan" | `pluto_can_i_afford` | Cash or financed verdict against a 6-month cushion and the 35% EMI guideline. |
| "what does paying only the minimum on my card cost" | `pluto_credit_card_cost` | Months and interest on minimum-only payments vs a fixed payment. |
| "FD of 5 lakh at 7 percent for 5 years" / "RD of 5000 a month" | `pluto_fd_calc` | Maturity, yield after tax and after inflation. |
| "in-hand on a 15 lakh CTC" | `pluto_ctc_to_inhand` | Monthly take-home after EPF, tax (cheaper regime) and professional tax. |
| "gratuity on a basic of 60000 after 12 years" / "project my EPF" | `pluto_gratuity` / `pluto_epf_calc` | Gratuity with the 20 lakh exemption; EPF corpus with hikes. |
| "when is my advance tax due" | `pluto_advance_tax` | The four instalments, the next due date, what is already past. |
| "suggest budgets from my spending" | `pluto_suggest_budgets` | Limits from your last three full months; sets them only if you say "apply". |
| "anything unusual in my spending" | `pluto_unusual_spending` | Last-30-day expenses far above a category's usual amount. |

## How the planning features decide things

**Recurring charges.** The same payee (case, month names and years ignored) at least three times,
on different days, with gaps close to weekly, fortnightly, monthly, quarterly or yearly, and amounts
within 25% of each other. Two charges are not a pattern. A charge is "stopped" once it is more than
a cycle overdue; a latest amount more than 5% off the usual one is flagged as a price change.

**Budgets.** Used 80% or more is a warning; over the limit is "over". The heartbeat speaks one alert
per category per month for each state, never between 22:00 and 07:00 (held, not lost), and skips
the warning if you jumped straight past the limit.

**Safe to spend.** (Budget - spent this month - recurring bills still due this month) divided by the
days left including today. With category budgets it counts only those categories; with no budgets it
uses your monthly income against all spending.

**Health score.** Weighted average of whichever of these can be computed (at least two are needed):
savings rate against income (40%, full marks at 20% saved), steadiness of weekly spending (30%),
diversification of holdings by cost (30%, full marks at five equal holdings). The reply names any
part it could not compute. It is a rule of thumb, not financial advice.

**Scenario.** Contributions at the start of each month, monthly compounding at the rate equivalent to
the yearly figure, constant return. 1-60 years, return between -50% and 100%.

**Tax export.** Indian financial year (April to March), expenses and investments to CSV. The
`tax_hint` column only notes where a category often matters (health, education, ELSS/PPF/NPS).
It does not decide what is deductible. Cells starting with `= + - @` are prefixed with `'` so a
spreadsheet cannot run them as formulas.

**Forecast range.** The model is re-fitted on a growing window and asked to predict each of the last 14
days it had not seen; the root-mean-square of those misses is the typical one-day error. A day's range is
the prediction plus or minus 1.28 times that error, widened 10% for each day ahead (a rule of thumb). The
total's range adds the daily errors as if independent. On synthetic data the 80% range covered about 90%.
Spending is lumpy, so treat it as a rough band.

**Rebalancing.** Targets must add up to 100 and cover everything you hold; a held class with no target is an
error, never "sell it all". Holdings are valued at the live price, or at cost when none is available (the reply
says which). Buy-only mode spreads new money over under-weight areas by their shortfall and says how far that got.
Ignores tax, brokerage and lot sizes.

**Receipts.** A total is trusted only on a line labelled like a total (grand total, amount payable, total...);
subtotal, tax, discount and change lines never count. Without one it shows what it read and asks. The same
amount and shop on the same day is reported as a likely duplicate. Needs `pytesseract`, `pillow` and the
Tesseract program.

**Stock analysis.** The score decides the call: above 0.6 BUY, below 0.4 SELL, otherwise HOLD. The language model only explains
it, and is given nothing but figures worked out from the price history and recent headlines; when there are no headlines it says
so. With no trained model configured, the score is a technical-indicator heuristic and the reply says that too.

**Throttling.** An HTTP 429 from Yahoo or CoinGecko is not retried. It starts a cooldown (the server's
Retry-After, up to 15 minutes, else 60 seconds); during it Yahoo history calls fail at once without a request.
Counts reset when Pluto restarts.

**Backtest sweep.** Up to 8 fast and 8 slow windows (64 pairs, fast below slow), one price download. Uses its
own simulator (long only, all-in, 0.1% fee per side), not vectorbt. The best cell is best on the prices it was
tested on; read the median and how many cells beat buy-and-hold.

## FPWM calculators (`fpwm.py`)

Taken from the FPWM course (modules 1-6). The worked examples in the slides and the retirement
workbook are test cases (`tests/test_pluto_fpwm.py`), so a change that drifts from the course fails.

**Conventions.** Monthly rate is yearly / 12 and payments fall at the end of the period, as in Excel's
PV / FV / PMT. Inflation compounds yearly. This differs slightly from `scenario_plan`, which uses the
compounding-equivalent monthly rate; the scenario reply can now also show the result in today's money
(say "with 6 percent inflation").

**Where Pluto departs from the slides, deliberately.**
* *Tax.* The slides' new-regime example (taxable 11.25 lakh, tax 54,600) leaves out the Section 87A rebate. Under current
  rules, unchanged for FY 2026-27, taxable income up to 12 lakh pays nil under the new regime (rebate up to 60,000, with
  marginal relief just above), the old regime rebate is 12,500 up to 5 lakh, and the old regime's standard deduction is
  50,000, not 75,000. Pluto applies the current rules. Pass `course_mode` to reproduce the slides (1,07,640 old, 54,600 new).
  Surcharge is included with marginal relief (10% above 50 lakh, 15% above 1 crore, 25% above 2 crore, 37% above 5 crore under the
  old regime; the new regime stops at 25%; the slides stop at 24 lakh and do not cover it). Salary income, resident under 60;
  deductions count under the old regime only.
* *FIRE.* The 4% / 3% / 2% rules come from US data and are shown as Lean / Standard / Fat, not as guarantees.

**Health score additions.** Two optional measures join the score once you have told Pluto your savings and EMIs
(`pluto_set_profile`): emergency fund (6 months of average spending scores full marks, weight 0.3) and debt burden
(EMIs at 35% of income score 50, 0% scores 100, 70% or more scores 0, weight 0.2). They are never listed as "missing", cannot
produce a score by themselves, and leave scores unchanged for anyone who has not set them.

**Goal horizons.** Under 3 years: capital protection, debt only, 6.5% assumed. 3 to 7 years: balanced, about 60/40, 9%
assumed. Over 7 years: equity-led, 12% assumed. Say a return to override. These assumptions are mine, chosen
inside the course's ranges; the course gives the buckets, not the numbers.

**Two buckets.** The income bucket is the present value of 12 years of expenses discounted at (income return - inflation),
8% - 6% = 2% by default, which reproduces the workbook's 1.28 crore for 1 lakh a month. The remainder is the growth bucket.

**Rupee amounts** in these replies use lakh/crore digit grouping (1,27,92,898).

## Wealth tools (`wealth.py`)

Builds on `fpwm.py` and shares its conventions (monthly rate = yearly / 12, end-of-month payments).

**Saved state.** Two tables, added with `CREATE TABLE IF NOT EXISTS` so an existing database upgrades in place:
`loans` (name, balance, rate, EMI) and `goals` (name, target in the money of the day it was set, due date,
inflation, return, saved so far, the date it was priced). Both are in the Settings export. Loans and goals are capped at 30 each.
Goal costs are inflated from the day the goal was priced to its due date, and the SIP covers only the time left,
so a goal does not get cheaper as it gets older. Re-adding a goal restates it in today's money.

**Compatibility with what was already there.** Saved loans feed the debt-burden measure of the health score and
the 35% EMI check when you have not stated a monthly EMI figure yourself (a stated figure wins). Money goals are named
"savings goals" in the NLU examples because Artemis already owns `add_goal` / `get_goals` for habits and life goals;
the prompt says which is which. `pluto_set_profile` also remembers `life_cover` for the review.

**Tax facts, as of FY 2026-27.** Listed equity and equity funds: short term (12 months or less) 20%, long term 12.5% above
a 1.25 lakh yearly exemption, plus 4% cess. 80C 1.5 lakh and NPS 50,000 extra, old regime only. HRA: least of HRA received,
rent less 10% of basic, and 50% (metro) / 40% of basic. The metro list, the PPF rate (reset quarterly) and NPS exit rules change; the
replies say to check them. Not covered: set-off against other heads, surcharge on capital gains, section 54 / 54EC relief, foreign assets.

**Risk profile.** Capacity (age, horizon, dependents, income stability) and tolerance (what you would do in a 20% fall) are
scored separately and the lower decides. The point bands and the four asset mixes are my own illustrative choices, not the course's.
The mix uses equity / debt / gold / cash; Pluto's rebalance targets use stock / mutual fund / crypto, so it does not set them for you.

**Rent vs buy.** Each month, whichever option costs less invests the difference. Stamp duty and selling costs default to zero, which
favours buying, and the reply says so.

**Budget rule.** Sorts last month's logged spending into needs and wants by keywords in the category and description
(rent, EMI, groceries, utilities, insurance ... vs dining, travel, shopping, subscriptions ...). Anything else is shown as
unsorted, with the biggest such categories, rather than guessed.

**Other assets, ESOPs, XIRR.** Debt funds bought on or after 1 Apr 2023 are taxed at your slab; older ones held over 24 months pay 12.5%.
Gold: over 24 months 12.5%, else slab (gold ETFs and sovereign gold bonds differ). Property: over 24 months 12.5% without indexation, or, for
purchases before 23 Jul 2024 with the cost, sale value and purchase year given, 20% with indexation if that is lower; sections 54 / 54EC reinvestment relief
is not modelled. The Cost Inflation Index table is in `wealth.py` (FY 2026-27 is 384); check it against the notified table. ESOPs: the
difference between fair value and exercise price is salary at your slab, then capital gains on the rise since exercise (listed: 12 months, unlisted:
24 months); startup deferral and foreign shares are not modelled. XIRR reads "amount on date" text (a minus sign marks money put in; with no
signs it treats the latest as the value) or uses your logged investments dated when you logged them. Surcharge on capital gains (capped at 15%) is not included.

**Goal nudges (heartbeat).** `PlutoEngine.check_goal_alerts()` is called from `HestiaHeartbeat` each tick. It speaks, once each: a goal due within 90 days
with under 80% saved; a goal past its date and not met; a goal well behind its timeline (saved share under half the time elapsed, at most monthly).
The closing-in nudge replaces the behind-schedule one. Nothing is spoken or recorded during the quiet hours (22:00 to 07:00), reusing the
`alerts_sent` table. "Saved" is the running total you set with `goal_contribute`, so a goal looks behind until you record what you have put in.

## Everyday tools (`everyday.py`)

**Saved state.** Two more tables, again created in place: `bills` (name, amount, due day 1-31, category, last paid cycle) and `ious` (person,
signed amount, note, date; one spelling per person, nets to zero when settled). Capped at 60 bills and 50 people. Both are in the export
screen (`bills`, `ious` as net balances). Loans, goals, bills and IOUs feed `pluto_balance_sheet` and `pluto_financial_review`;
`pluto_set_profile` also remembers `other_assets` (property, gold, anything not logged).

**Bill reminders (heartbeat).** `PlutoEngine.check_bill_alerts()` is called from `HestiaHeartbeat` each tick. It says, once per bill per month's cycle,
that a bill is due within 3 days (or today), and, separately once, that it is overdue. An unpaid bill stays overdue until you say "paid <name>"; a bill
paid twice in a month counts for the next one. A bill due on the 29th to 31st uses the month's last day. Nothing is spoken or recorded between 22:00 and
07:00. Marking a bill paid does not log an expense, so log it too if you want it in your spending.

**Verdicts are rules, not advice.** "Can I afford it" asks for a 6-month cushion after a cash purchase (3 to 6 months is a "stretch"), and for all EMIs within 35% of income
and the new EMI inside your monthly surplus for a loan. FI progress uses 25x yearly expenses and real (after-inflation) growth, so saving and spending stay in today's money.

**India figures to check.** EPF rate (default 8.25%, reset yearly) and professional tax (default ₹2,500, varies by state) are defaults the replies flag.
CTC take-home assumes basic is 40% of CTC (change it), employer and employee EPF are 12% of basic, gratuity is 4.81% of basic, and ignores the tax on employer EPF
above ₹7.5 lakh; your payslip is the truth. Gratuity: 15/26 x last basic x years (over 6 months rounds up), ₹20 lakh tax-free, 15/30 x full years if not
covered by the Act. Advance tax: 15% / 45% / 75% / 100% by 15 Jun / Sep / Dec / Mar, not needed under ₹10,000 after TDS. Credit-card minimum due is modelled
as 5% of the balance with a ₹200 floor (change with `min_pct`); the 40% default rate is an assumption; fees and GST on interest are excluded.

**From your data.** Suggested budgets use the last 3 complete months: needs +5%, wants -10%, anything else as spent, rounded to ₹100; categories under ₹200 a month are skipped.
Needs and wants come from keywords in the category name, so rename odd categories if the split looks wrong. Unusual spending flags an expense of at least ₹500 that is
over 3x its category's median, with at least 5 earlier entries to compare against.

## Reinvestment relief and loss set-off (`wealth.py`)

- "I sold a plot with a 70 lakh gain, can 50 lakh in bonds save tax?" -> `pluto_reinvestment_relief`: sections 54 / 54F /
  54EC (82 / 86 / 85 under the Income-tax Act 2025), the Rs 10 crore and Rs 50 lakh caps, 54F's proportional rule, the
  extra investment that would clear the tax, and deadlines from the sale date.
- "Set off my 42,000 short-term loss against ..." -> `pluto_loss_setoff`: losses placed where they save most, a long-term
  loss only against long-term gains, and what carries forward (8 years, return filed on time).

## Pluto Risk: the Aladdin-style view (`risk.py`, `config/pluto_risk.yaml`)

| Say | You get |
|---|---|
| "how risky is my portfolio" | the dashboard: mix, volatility, VaR, expected shortfall, beta, Sharpe, drawdown, main risk source, concentration, worst scenario, liquidity, limits |
| "value at risk" | historical and normal VaR / CVaR, 95% and 99%, 1 and 10 days |
| "stress test for a 2008 crash", "what if the market falls 30%" | the loss per scenario and the holdings hit hardest |
| "monte carlo my portfolio for 2 years" | the range of outcomes and the odds of a 10% / 20% loss |
| "chance of reaching my house goal with 25,000 a month" | the probability, and the SIP for 80% / 90% |
| "which holdings move together", "is my portfolio too concentrated", "where is my risk coming from" | correlation pairs, HHI / effective holdings, component risk |
| "what drove my returns", "how much cash could I raise in a week" | attribution, liquidity ladder |
| "set my max crypto to 5%", "am I within my risk limits" | limits (spoken once a day when breached) |
| "export a risk report" | an HTML report in `data/pluto/exports/` |

Asset classes, betas, scenarios, liquidity days, default limits and long-run assumptions are all in
`config/pluto_risk.yaml`. Everything is an estimate from past prices, and every reply says so.

## Institutional analytics (`fixed_income.py`, `fundamentals.py`, `quant.py`, `lifeplan.py`)

| Area | Say, for example |
|---|---|
| Bonds | "yield and duration of a 7.18% bond maturing in 7 years at 101.5", "add bond GS 2033 ...", "show my bond portfolio", "what happens to my bonds if RBI cuts rates by 1%", "91-day T-bill at 98.6", "bond ladder with 10 lakh over 5 years", "expected credit loss on 5 lakh at 2% default probability", "compare FD 7.5% with a tax-free bond 5.8% after tax", "fit a yield curve ...", "are my FDs covered by deposit insurance" |
| Company analysis | "DCF with free cash flow ...", "reverse DCF at price 1500 ...", "value it on EPS 50 against peer PEs 22, 28, 31", "DuPont analysis ...", "Altman Z score ...", "Piotroski F score" (give `_prev` figures), "Beneish M score", "ROIC vs WACC ...", "free cash flow analysis ...", "earnings quality ...", "can it repay its debt ..." |
| Forecasting and construction | "forecast TCS for 20 days", "forecast my portfolio's volatility", "what market regime are we in", "are HDFCBANK and ICICIBANK cointegrated", "risk parity / HRP / Black-Litterman / minimum variance allocation", "efficient frontier", "tail risk of my portfolio" |
| Life planning | "simulate my financial life ...", "safe withdrawal rate for 30 years", "what is my human capital", "how long could I last if I lost my job", "prepay my home loan or invest", "what does a 2,000 a month subscription really cost", "how much am I losing to inflation", "is my lifestyle inflation creeping up", "what if I had bought NIFTYBEES instead of TCS", "check my investing for biases", "log decision ...", "review my decisions", "I need 3 lakh, what should I sell with least tax", "what market fall would cut my portfolio by 30%", "how long to recover from a 40% crash", "how sensitive is my portfolio to rates" |

Price forecasts report whether they beat a random walk out of sample (usually they don't, and the reply says so). Tax-aware
selling respects FIFO, which is mandatory for demat shares and fund units. Fundamentals use the figures you give.

## Dated tax and scheme figures (`rules.py`, `config/india_rules.yaml`)

Slabs, rebates, surcharge bands, capital-gains rates and holding periods, the Cost Inflation Index, 80C/NPS/HRA limits,
PPF/EPF rates, the gratuity limit and the advance-tax instalments are read from `config/india_rules.yaml` when Pluto
starts. A missing or broken section falls back to the built-in default (and logs a warning). After `meta.review_by`,
every tax answer ends with a note that the figures may be out of date. To update after a Budget: edit the YAML, change
`financial_year`, `as_of` and `review_by`, mirror the numbers in `rules.DEFAULTS`, and run `tests/test_pluto_rules.py`.

## Known limits

* Expense and investment dates are stored in UTC (SQLite `CURRENT_TIMESTAMP`), so one logged just after midnight in
  India can land on the previous day, and in rare cases the previous month. IOUs and savings goals use the local date.
* Budgets and recurring detection depend on categories the keyword matcher and the model assign.
* The score and scenarios are illustrations from simple formulas.
* Not tested against the live services: Yahoo news and quote-summary, SEC EDGAR, real Tesseract OCR.
* Fundamentals for Indian tickers rely on a Yahoo cookie-and-crumb handshake that Yahoo can change.
* No web upload for receipts and no web view for the quant-score breakdown yet (chat and JSON only).
* Rebalancing and the sweep are in one currency; mixed currencies are not handled.
* FPWM calculators assume constant returns and inflation, and the tax comparison is salary income only.
* The emergency-fund and debt-burden health measures need `pluto_set_profile` or saved loans; Pluto does not track bank balances.
* Goals do not log contributions over time (only a running total), so nudges depend on you recording what you save.
* Loans are snapshots: balances do not fall by themselves, so re-add a loan to update it.
* Bills repeat monthly only (no weekly, quarterly or yearly bills yet) and the IOU ledger has no notes view or dates in replies.

## Code map

* `planning.py` budgets, recurring charges, safe-to-spend, health score, scenarios and tax export; pure functions plus `PlanningManager`.
* `fpwm.py` the FPWM course calculators; pure functions plus `FPWMManager`.
* `everyday.py` bills, IOUs, splits, affordability, FD/CTC/gratuity/EPF/advance tax, data-driven helpers; pure functions plus `EverydayManager`.
* `wealth.py` growth, drawdown, debt, tax, schemes, property, goals, review; pure functions plus `WealthManager`.
* `personal_finance.py` expenses, investments, spending report, currency conversion.
* `throttle.py`, `rebalance.py`, `receipts.py`, `holding_explainer.py`, `explain.py` the #139-#145 features;
  `forecasting.py` and `backtest.py` gained ranges and the sweep.
* `db.py` `PlutoDB` (SQLite: expenses, investments, budgets, settings, alerts_sent).
* `market_intelligence.py`, `agents.py`, `market_data.py` price history, the 0-1 score and its explanation.
* `portfolio.py` the max-Sharpe optimiser; `advisor_agent.py` the open-ended finance chat; `networth.py` net worth across currencies; `health.py` checks that Pluto's own services are reachable.
* `risk.py`, `fixed_income.py`, `fundamentals.py`, `quant.py`, `lifeplan.py` risk, bonds, company analysis, forecasting and life planning.
* `rules.py` dated tax figures; `autopilot.py` proposals; `brokers.py` broker sync; `alerts.py` price alerts.
* `engine.py` routing; `check_budget_alerts()` is the heartbeat hook.
* Tests: every `tests/test_pluto*.py`, plus the money cases in `tests/test_logged_faults.py`.

# Warren Buffett's financial-statement rules of thumb, computed from yfinance data.
#
# Follows the ratio definitions in the course assignment (WarrenBuffett_Asignment.ipynb),
# generalized so it works for any ticker and any fiscal year instead of fixed dates.
#
# For the UI (dashboard + chatbot):
#
#     from buffett_ratios import analyze, ratio_table, ratios_to_context
#     result = analyze("AAPL")
#     result["statements"]["income"]      # income statement DataFrame (also "balance", "cashflow")
#     ratio_table(result)                 # one row per rule: value, rule, pass/fail, Buffett's logic
#     result["history"]                   # every ratio for every year
#     context = ratios_to_context(result) # pass this to buffett_chat.answer(question, context)
#
# The chatbot was trained on context in exactly this format, so always build it with
# ratios_to_context() rather than writing your own text.

import math

CORPORATE_TAX_RATE = 0.21  # current US federal rate
TAX_TOLERANCE = 0.03       # a tax rate within 3 points of it counts as "paying the full rate"


def _pct(v):
    return f"{v * 100:.1f}%"


def _times(v):
    return f"{v:.2f}x"


# key, statement, name, formula, rule text, check(value) -> bool, formatter, Buffett's logic
RULES = [
    ("gross_margin", "Income statement", "Gross margin", "Gross profit / Revenue",
     "40% or higher", lambda v: v >= 0.40, _pct,
     "Signals the company isn't competing on price."),
    ("sga_margin", "Income statement", "SG&A expense margin", "SG&A expense / Gross profit",
     "30% or lower", lambda v: v <= 0.30, _pct,
     "Wide-moat companies don't need to spend a lot on overhead to operate."),
    ("rnd_margin", "Income statement", "R&D expense margin", "R&D expense / Gross profit",
     "30% or lower", lambda v: v <= 0.30, _pct,
     "R&D expenses don't always create value for shareholders."),
    ("depreciation_margin", "Income statement", "Depreciation margin", "Depreciation / Gross profit",
     "10% or lower", lambda v: v <= 0.10, _pct,
     "Buffett doesn't like businesses that need to invest in depreciating assets to keep their advantage."),
    ("interest_margin", "Income statement", "Interest expense margin", "Interest expense / Operating income",
     "15% or lower", lambda v: v <= 0.15, _pct,
     "Great businesses don't need debt to finance themselves."),
    ("tax_rate", "Income statement", "Income tax rate", "Tax provision / Pre-tax income",
     f"close to the corporate rate ({CORPORATE_TAX_RATE:.0%})",
     lambda v: v >= CORPORATE_TAX_RATE - TAX_TOLERANCE, _pct,
     "Great businesses are so profitable that they pay their full tax load."),
    ("net_margin", "Income statement", "Net profit margin", "Net income / Revenue",
     "20% or higher", lambda v: v >= 0.20, _pct,
     "Great companies convert 20% or more of their revenue into net income."),
    ("eps_growth", "Income statement", "EPS growth", "This year's EPS / Last year's EPS",
     "above 1.00x (growing)", lambda v: v > 1.0, _times,
     "Great companies increase profits every year."),
    ("cash_to_debt", "Balance sheet", "Cash vs. debt", "Cash and equivalents / Current debt",
     "above 1.00x (more cash than debt)", lambda v: v > 1.0, _times,
     "Great companies generate lots of cash without needing much debt."),
    ("adjusted_debt_to_equity", "Balance sheet", "Adjusted debt to equity",
     "Total debt / (Total assets - Total debt)",
     "below 0.80", lambda v: v < 0.80, lambda v: f"{v:.2f}",
     "Great companies finance themselves with equity."),
    ("preferred_stock", "Balance sheet", "Preferred stock", "Preferred stock on the balance sheet",
     "none", lambda v: v == 0, lambda v: "none" if v == 0 else "yes",
     "Great companies don't need to fund themselves with preferred stock."),
    ("retained_earnings_growth", "Balance sheet", "Retained earnings growth",
     "This year's retained earnings / Last year's",
     "above 1.00x (growing)", lambda v: v > 1.0, _times,
     "Great companies grow retained earnings each year."),
    ("treasury_stock", "Balance sheet", "Treasury stock / buybacks",
     "Treasury stock on the balance sheet, or share repurchases in the cash flow statement",
     "should exist", lambda v: v > 0, lambda v: "yes" if v > 0 else "none",
     "Great companies repurchase their stock."),
    ("capex_margin", "Cash flow statement", "CapEx margin", "Capital expenditures / Net income",
     "below 25%", lambda v: v < 0.25, _pct,
     "Great companies don't need much equipment to generate profits."),
]

RULES_BY_KEY = {r[0]: r for r in RULES}


def _missing(v):
    return v is None or (isinstance(v, float) and math.isnan(v))


def check(key, value):
    """True / False against Buffett's rule, or None if the value is missing."""
    if _missing(value):
        return None
    return bool(RULES_BY_KEY[key][5](value))


def format_value(key, value):
    if _missing(value):
        return "not available"
    if isinstance(value, float) and math.isinf(value):
        return "no debt" if key == "cash_to_debt" else "n/a"
    return RULES_BY_KEY[key][6](value)


def ratios_to_context(result=None, *, name=None, year=None, values=None):
    """Text the chatbot reads as context. Pass an analyze() result, or name/year/values."""
    if result is not None:
        name, year, values = result["symbol"], result["year"], result["latest"]
    header = f"Company: {name}" + (f" (fiscal year {year})" if year else "")
    lines, passed, available, failed = [], 0, 0, []
    for key, _, label, _, rule_text, _, _, _ in RULES:
        value = values.get(key)
        ok = check(key, value)
        if ok is None:
            lines.append(f"{label}: not available")
            continue
        available += 1
        passed += ok
        if not ok:
            failed.append(label)
        lines.append(f"{label}: {format_value(key, value)} (rule: {rule_text}) - {'passes' if ok else 'fails'}")
    # The summary goes first: a small model copies it far more reliably than it can
    # work out the pass/fail list from fourteen lines on its own.
    summary = (f"Passes {passed} of {available} Buffett rules with data. "
               f"Fails: {', '.join(failed) if failed else 'none'}")
    return "\n".join([header, summary] + lines)


#####################################
# yfinance
#####################################

def _row(df, *names):
    """First matching row as a Series, or None."""
    for n in names:
        if df is not None and n in df.index:
            return df.loc[n]
    return None


def _div(a, b):
    if a is None or b is None:
        return None
    return a / b


def analyze(symbol):
    """Download the three statements for `symbol` and compute every rule for every year."""
    import pandas as pd
    import yfinance as yf

    symbol = symbol.strip().upper()
    t = yf.Ticker(symbol)
    inc, bal, cf = t.financials, t.balancesheet, t.cashflow
    if inc is None or inc.empty:
        raise ValueError(f"No financial statements found for '{symbol}'. Check the ticker.")

    revenue = _row(inc, "Total Revenue", "Operating Revenue")
    gross = _row(inc, "Gross Profit")
    sga = _row(inc, "Selling General And Administration")
    rnd = _row(inc, "Research And Development")
    dep = _row(inc, "Reconciled Depreciation")
    if dep is None:
        dep = _row(cf, "Depreciation And Amortization", "Depreciation Amortization Depletion")
    interest = _row(inc, "Interest Expense", "Interest Expense Non Operating")
    op_income = _row(inc, "Operating Income", "Total Operating Income As Reported")
    tax = _row(inc, "Tax Provision")
    pretax = _row(inc, "Pretax Income")
    net = _row(inc, "Net Income", "Net Income Common Stockholders")
    eps = _row(inc, "Basic EPS", "Diluted EPS")

    cash = _row(bal, "Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments")
    current_debt = _row(bal, "Current Debt", "Current Debt And Capital Lease Obligation")
    total_debt = _row(bal, "Total Debt")
    assets = _row(bal, "Total Assets")
    preferred = _row(bal, "Preferred Stock", "Preferred Stock Equity")
    retained = _row(bal, "Retained Earnings")
    treasury = _row(bal, "Treasury Stock", "Treasury Shares Number")

    # Many companies (Apple, for one) cancel repurchased shares instead of holding them as
    # treasury stock, so buybacks in the cash flow statement count too.
    buybacks = _row(cf, "Repurchase Of Capital Stock", "Common Stock Payments")
    capex = _row(cf, "Capital Expenditure")
    cf_net = _row(cf, "Net Income From Continuing Operations")

    # Statements list the newest year first; growth compares each year with the one before it
    def growth(series):
        # Only meaningful when last year's value was positive (e.g. not an accumulated deficit)
        if series is None:
            return None
        series = series.sort_index(ascending=False)  # newest first, whatever yfinance returns
        prev = series.shift(-1)
        return (series / prev).where(prev > 0)

    columns = {
        "gross_margin": _div(gross, revenue),
        "sga_margin": _div(sga, gross),
        "rnd_margin": _div(rnd, gross),
        "depreciation_margin": _div(dep, gross),
        "interest_margin": _div(interest.abs() if interest is not None else None, op_income),
        "tax_rate": _div(tax, pretax),
        "net_margin": _div(net, revenue),
        "eps_growth": growth(eps),
        "cash_to_debt": _div(cash, current_debt),
        "adjusted_debt_to_equity": _div(total_debt, (assets - total_debt) if assets is not None and total_debt is not None else None),
        "retained_earnings_growth": growth(retained),
        "capex_margin": _div(-capex if capex is not None else None, cf_net),
    }
    history = pd.DataFrame({k: v for k, v in columns.items() if v is not None}).T
    history = history[sorted(history.columns, reverse=True)]  # newest year first
    history.columns = [c.strftime("%Y-%m-%d") if hasattr(c, "strftime") else str(c) for c in history.columns]

    # Latest year = newest column that actually has revenue
    year_col = None
    for c in inc.columns:
        if revenue is not None and not _missing(revenue.get(c)):
            year_col = c
            break
    if year_col is None:
        year_col = inc.columns[0]
    col = year_col.strftime("%Y-%m-%d") if hasattr(year_col, "strftime") else str(year_col)

    latest = {k: (float(history.loc[k, col]) if k in history.index and col in history.columns
                  and not _missing(history.loc[k, col]) else None) for k in columns}
    # A company with no current debt has "more cash than debt"
    if latest["cash_to_debt"] is None and cash is not None and current_debt is None:
        latest["cash_to_debt"] = math.inf

    def latest_of(series):
        if series is None:
            return 0.0  # row missing: the company reports none
        v = series.get(year_col)
        return 0.0 if _missing(v) else float(v)

    latest["preferred_stock"] = abs(latest_of(preferred))
    latest["treasury_stock"] = abs(latest_of(treasury)) + abs(latest_of(buybacks))

    return {
        "symbol": symbol,
        "year": col[:4],
        "latest": latest,
        "history": history,
        "statements": {"income": inc, "balance": bal, "cashflow": cf},
    }


def ratio_table(result):
    """One row per rule, ready to show in the dashboard."""
    import pandas as pd

    rows = []
    for key, statement, label, formula, rule_text, _, _, logic in RULES:
        value = result["latest"].get(key)
        ok = check(key, value)
        rows.append({
            "Statement": statement,
            "Ratio": label,
            "Formula": formula,
            "Value": format_value(key, value),
            "Buffett's rule": rule_text,
            "Pass": {True: "Pass", False: "Fail", None: "n/a"}[ok],
            "Buffett's logic": logic,
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import sys

    res = analyze(sys.argv[1] if len(sys.argv) > 1 else "AAPL")
    print(ratios_to_context(res))

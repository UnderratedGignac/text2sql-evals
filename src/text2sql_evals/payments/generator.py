"""Deterministic synthetic payments and claims database (generic, entirely made up).

Money amounts are exact multiples of 0.25 (LBP amounts are whole thousands), so SUMs are exact
in floating point whatever the evaluation order and result sets compare equal across equivalent
queries.
"""

from __future__ import annotations

import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

SCHEMA = """
CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    full_name   TEXT NOT NULL,
    country     TEXT NOT NULL,   -- ISO code: LB, US, FR, AE, DE
    segment     TEXT,            -- retail, premium or business; NULL when unknown
    signup_date TEXT NOT NULL    -- YYYY-MM-DD
);
CREATE TABLE accounts (
    account_id  INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
    currency    TEXT NOT NULL,   -- USD, EUR or LBP
    status      TEXT NOT NULL,   -- active, frozen or closed
    opened_date TEXT NOT NULL
);
CREATE TABLE merchants (
    merchant_id   INTEGER PRIMARY KEY,
    merchant_name TEXT NOT NULL,
    category      TEXT,          -- NULL when not classified
    country       TEXT NOT NULL
);
CREATE TABLE payments (
    payment_id   INTEGER PRIMARY KEY,
    account_id   INTEGER NOT NULL REFERENCES accounts(account_id),
    merchant_id  INTEGER NOT NULL REFERENCES merchants(merchant_id),
    amount       REAL NOT NULL,  -- in the payment's own currency
    currency     TEXT NOT NULL,  -- USD, EUR or LBP (same as the account's currency)
    status       TEXT NOT NULL,  -- P = pending, S = settled, F = failed, R = reversed
    payment_date TEXT NOT NULL,
    method       TEXT NOT NULL   -- card, transfer or wallet
);
CREATE TABLE refunds (
    refund_id   INTEGER PRIMARY KEY,
    payment_id  INTEGER NOT NULL REFERENCES payments(payment_id),
    amount      REAL NOT NULL,   -- in the payment's currency; may be a partial refund
    refund_date TEXT NOT NULL,
    reason      TEXT             -- NULL when none was recorded
);
CREATE TABLE providers (
    provider_id   INTEGER PRIMARY KEY,
    provider_name TEXT NOT NULL,
    specialty     TEXT NOT NULL,
    city          TEXT NOT NULL
);
CREATE TABLE claims (
    claim_id      INTEGER PRIMARY KEY,
    customer_id   INTEGER NOT NULL REFERENCES customers(customer_id),
    provider_id   INTEGER NOT NULL REFERENCES providers(provider_id),
    claim_date    TEXT NOT NULL,
    status        TEXT NOT NULL, -- submitted, approved, rejected or paid
    billed_amount REAL NOT NULL, -- in USD
    paid_amount   REAL           -- in USD; NULL while submitted, 0 when rejected
);
CREATE TABLE claim_lines (
    line_id      INTEGER PRIMARY KEY,
    claim_id     INTEGER NOT NULL REFERENCES claims(claim_id),
    service_code TEXT NOT NULL,
    quantity     INTEGER NOT NULL,
    unit_price   REAL NOT NULL   -- in USD
);
"""

COUNTRIES = ["LB", "US", "FR", "AE", "DE"]
COUNTRY_WEIGHTS = [40, 20, 15, 15, 10]
CURRENCIES = ["USD", "EUR", "LBP"]
CURRENCY_WEIGHTS = [55, 25, 20]
LBP_PER_USD = 89_500
CATEGORIES = [
    "Grocery",
    "Fuel",
    "Electronics",
    "Restaurants",
    "Travel",
    "Pharmacy",
    "Clothing",
    "Utilities",
]
FIRST_NAMES = [
    "Maya",
    "Omar",
    "Lina",
    "Karim",
    "Nadia",
    "Samir",
    "Rita",
    "Fadi",
    "Layla",
    "Tarek",
    "Hana",
    "Ziad",
    "Dana",
    "Rami",
    "Sara",
    "Jad",
    "Mira",
    "Elias",
    "Noor",
    "Walid",
    "Joelle",
    "Hadi",
    "Carla",
    "Marc",
    "Yara",
    "Paul",
    "Lea",
    "Adam",
    "Tala",
    "Sami",
]
LAST_NAMES = [
    "Haddad",
    "Khoury",
    "Nasser",
    "Saad",
    "Mansour",
    "Fares",
    "Gemayel",
    "Aoun",
    "Sleiman",
    "Rizk",
    "Karam",
    "Abboud",
    "Daher",
    "Bou Saab",
    "Chami",
    "Frem",
    "Issa",
    "Najjar",
    "Tannous",
    "Zein",
    "Martin",
    "Dubois",
    "Schmidt",
    "Miller",
    "Brown",
    "Garcia",
    "Ali",
    "Hassan",
    "Bernard",
    "Weber",
]
ADJECTIVES = [
    "Cedar",
    "Harbor",
    "Summit",
    "Willow",
    "Maple",
    "Granite",
    "Lakeside",
    "Orchard",
    "Meadow",
    "Ridge",
    "Coastal",
    "Northern",
]
SHOP_NOUNS = [
    "Market",
    "Fuel Stop",
    "Electronics",
    "Bistro",
    "Travel Desk",
    "Pharmacy",
    "Boutique",
    "Utilities Co",
    "Foods",
    "Outlet",
    "Cafe",
    "Supply",
]
PROVIDER_TYPES = [
    "Clinic",
    "Medical Center",
    "Health Group",
    "Diagnostics",
    "Care Practice",
    "Specialists",
]
SPECIALTIES = [
    "Cardiology",
    "Dermatology",
    "Pediatrics",
    "Orthopedics",
    "Radiology",
    "General Practice",
]
CITIES = ["Beirut", "Paris", "Dubai", "Berlin", "Boston"]
SERVICE_CODES = ["CONSULT", "XRAY", "LABTEST", "SURGERY", "PHYSIO", "VACCINE", "SCAN", "THERAPY"]
REFUND_REASONS = ["duplicate charge", "customer request", "item not received"]

N_CUSTOMERS, N_ACCOUNTS, N_MERCHANTS, N_PAYMENTS = 500, 700, 120, 8000
N_REFUNDS_REVERSED, N_REFUNDS_PARTIAL = 300, 100
N_PROVIDERS, N_CLAIMS, N_CLAIM_LINES = 60, 1500, 4000
N_NULL_CATEGORIES, N_DORMANT_MERCHANTS, N_BILLING_ERRORS = 6, 8, 45


def _day(rng: random.Random, start: date, span_days: int) -> str:
    return (start + timedelta(days=rng.randrange(span_days))).isoformat()


def _quarters(rng: random.Random, low: int, high: int) -> float:
    """An exact multiple of 0.25: ``randrange(low, high)`` quarter-units."""
    return rng.randrange(low, high) * 0.25


def build_payments_db(path: Path, seed: int = 7) -> None:
    """Build the database at ``path`` (replacing any file there). Same seed, same bytes of data."""
    rng = random.Random(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()

    con = sqlite3.connect(path)
    try:
        con.execute("PRAGMA foreign_keys = ON")
        con.executescript(SCHEMA)

        customers = [
            (
                i,
                f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}",
                rng.choices(COUNTRIES, COUNTRY_WEIGHTS)[0],
                rng.choices(["retail", "premium", "business", None], [60, 20, 12, 8])[0],
                _day(rng, date(2022, 1, 1), 730),
            )
            for i in range(1, N_CUSTOMERS + 1)
        ]
        con.executemany("INSERT INTO customers VALUES (?,?,?,?,?)", customers)

        owners = list(range(1, N_CUSTOMERS + 1)) + [
            rng.randint(1, N_CUSTOMERS) for _ in range(N_ACCOUNTS - N_CUSTOMERS)
        ]
        accounts = [
            (
                i,
                owner,
                rng.choices(CURRENCIES, CURRENCY_WEIGHTS)[0],
                rng.choices(["active", "frozen", "closed"], [80, 8, 12])[0],
                _day(rng, date(2022, 1, 1), 1095),
            )
            for i, owner in enumerate(owners, start=1)
        ]
        con.executemany("INSERT INTO accounts VALUES (?,?,?,?,?)", accounts)
        account_currency = {a[0]: a[2] for a in accounts}

        names = [f"{a} {n}" for a in ADJECTIVES for n in SHOP_NOUNS]
        merchant_names = rng.sample(names, N_MERCHANTS)
        null_category = set(rng.sample(range(1, N_MERCHANTS + 1), N_NULL_CATEGORIES))
        merchants = [
            (
                i,
                merchant_names[i - 1],
                None if i in null_category else rng.choice(CATEGORIES),
                rng.choices(COUNTRIES, COUNTRY_WEIGHTS)[0],
            )
            for i in range(1, N_MERCHANTS + 1)
        ]
        con.executemany("INSERT INTO merchants VALUES (?,?,?,?)", merchants)
        # Dormant merchants never settle a payment (only pending or failed ones).
        dormant = set(rng.sample(range(1, N_MERCHANTS + 1), N_DORMANT_MERCHANTS))

        payments = []
        for i in range(1, N_PAYMENTS + 1):
            account_id = rng.randint(1, N_ACCOUNTS)
            merchant_id = rng.randint(1, N_MERCHANTS)
            currency = account_currency[account_id]
            usd = _quarters(rng, 20, 2001)  # 5.00 .. 500.00
            if currency == "USD":
                amount = usd
            elif currency == "EUR":
                amount = _quarters(rng, 20, 1801)
            else:
                amount = float(round(usd * LBP_PER_USD, -3))
            status = rng.choices(["P", "S", "F", "R"], [8, 70, 12, 10])[0]
            if merchant_id in dormant:
                status = rng.choice(["P", "F"])
            payments.append(
                (
                    i,
                    account_id,
                    merchant_id,
                    amount,
                    currency,
                    status,
                    _day(rng, date(2024, 1, 1), 731),
                    rng.choices(["card", "transfer", "wallet"], [55, 25, 20])[0],
                )
            )
        con.executemany("INSERT INTO payments VALUES (?,?,?,?,?,?,?,?)", payments)

        reversed_ids = [p[0] for p in payments if p[5] == "R"]
        settled_ids = [p[0] for p in payments if p[5] == "S"]
        by_id = {p[0]: p for p in payments}
        picked = [(pid, True) for pid in rng.sample(reversed_ids, N_REFUNDS_REVERSED)]
        picked += [(pid, False) for pid in rng.sample(settled_ids, N_REFUNDS_PARTIAL)]
        refunds = []
        for refund_id, (pid, reversal) in enumerate(sorted(picked), start=1):
            payment = by_id[pid]
            full = payment[3]
            if reversal and rng.random() < 0.7:
                amount = full
            else:  # partial: a quarter-unit multiple strictly below the full amount
                step = 1000.0 if payment[4] == "LBP" else 0.25
                amount = max(step, (full * rng.uniform(0.1, 0.9)) // step * step)
            refunds.append(
                (
                    refund_id,
                    pid,
                    amount,
                    (
                        date.fromisoformat(payment[6]) + timedelta(days=rng.randint(1, 30))
                    ).isoformat(),
                    rng.choices(REFUND_REASONS + [None], [30, 40, 20, 10])[0],
                )
            )
        con.executemany("INSERT INTO refunds VALUES (?,?,?,?,?)", refunds)

        provider_names = [f"{a} {t}" for a in ADJECTIVES[:10] for t in PROVIDER_TYPES]
        providers = [
            (i, provider_names[i - 1], rng.choice(SPECIALTIES), rng.choice(CITIES))
            for i in range(1, N_PROVIDERS + 1)
        ]
        con.executemany("INSERT INTO providers VALUES (?,?,?,?)", providers)

        line_owner = list(range(1, N_CLAIMS + 1)) + [
            rng.randint(1, N_CLAIMS) for _ in range(N_CLAIM_LINES - N_CLAIMS)
        ]
        line_owner.sort()
        lines = [
            (i, claim_id, rng.choice(SERVICE_CODES), rng.randint(1, 4), _quarters(rng, 8, 801))
            for i, claim_id in enumerate(line_owner, start=1)
        ]
        billed = dict.fromkeys(range(1, N_CLAIMS + 1), 0.0)
        for _, claim_id, _, quantity, unit_price in lines:
            billed[claim_id] += quantity * unit_price
        for claim_id in rng.sample(range(1, N_CLAIMS + 1), N_BILLING_ERRORS):
            billed[claim_id] += 0.25 * rng.randint(1, 40)  # billing mistakes: lines disagree

        claims = []
        for claim_id in range(1, N_CLAIMS + 1):
            status = rng.choices(["submitted", "approved", "rejected", "paid"], [15, 20, 15, 50])[0]
            if status == "submitted":
                paid = None
            elif status == "rejected":
                paid = 0.0
            else:
                paid = (billed[claim_id] * rng.uniform(0.6, 1.0)) // 0.25 * 0.25
            claims.append(
                (
                    claim_id,
                    rng.randint(1, N_CUSTOMERS),
                    rng.randint(1, N_PROVIDERS),
                    _day(rng, date(2024, 1, 1), 731),
                    status,
                    billed[claim_id],
                    paid,
                )
            )
        con.executemany("INSERT INTO claims VALUES (?,?,?,?,?,?,?)", claims)
        con.executemany("INSERT INTO claim_lines VALUES (?,?,?,?,?)", lines)
        con.commit()
    finally:
        con.close()

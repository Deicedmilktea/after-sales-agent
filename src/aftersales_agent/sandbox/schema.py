"""SQLite 10-table schema definition for the e-commerce after-sales sandbox.

Tables (8 read-only business tables + 2 writable state tables):
  Read-only:
    1. orders
    2. order_items
    3. logistics
    4. policies
    5. sku_inventory
    6. promotions_and_prices
    7. evidence_records
    8. user_risk_profiles
  Writable (diff-checked by evaluator):
    9. aftersales_tickets
   10. human_escalations
"""

from __future__ import annotations

import sqlite3

READ_ONLY_TABLES: tuple[str, ...] = (
    "orders",
    "order_items",
    "logistics",
    "policies",
    "sku_inventory",
    "promotions_and_prices",
    "evidence_records",
    "user_risk_profiles",
)

WRITABLE_TABLES: tuple[str, ...] = (
    "aftersales_tickets",
    "human_escalations",
)

ALL_TABLES: tuple[str, ...] = READ_ONLY_TABLES + WRITABLE_TABLES

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    channel TEXT NOT NULL,
    order_time TEXT NOT NULL,
    total_paid REAL NOT NULL,
    promo_rule_json TEXT NOT NULL DEFAULT '{"type":"NONE"}',
    has_return_insurance INTEGER NOT NULL DEFAULT 0,
    return_freight_fee REAL NOT NULL DEFAULT 10.0,
    reference_now TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS order_items (
    sub_order_id TEXT PRIMARY KEY,
    order_id TEXT NOT NULL REFERENCES orders(order_id),
    sku_id TEXT NOT NULL,
    product_name TEXT NOT NULL,
    spec TEXT NOT NULL,
    category TEXT NOT NULL,
    qty INTEGER NOT NULL DEFAULT 1,
    unit_price REAL NOT NULL,
    paid_share REAL NOT NULL,
    unopened INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL DEFAULT 'DELIVERED'
);

CREATE TABLE IF NOT EXISTS logistics (
    order_id TEXT PRIMARY KEY REFERENCES orders(order_id),
    shipping_status TEXT NOT NULL,
    signed_at TEXT,
    return_tracking_no TEXT
);

CREATE TABLE IF NOT EXISTS policies (
    policy_id INTEGER PRIMARY KEY AUTOINCREMENT,
    policy_version TEXT NOT NULL,
    channel TEXT NOT NULL,
    category TEXT NOT NULL,
    effective_from TEXT NOT NULL,
    effective_to TEXT NOT NULL,
    return_days INTEGER NOT NULL,
    quality_return_days INTEGER NOT NULL DEFAULT 15,
    exchange_days INTEGER NOT NULL,
    price_protect_days INTEGER NOT NULL,
    require_unopened_for_no_reason INTEGER NOT NULL DEFAULT 1,
    excluded_activities_json TEXT NOT NULL DEFAULT '[]',
    evidence_required_for_quality INTEGER NOT NULL DEFAULT 1,
    merchant_override_note TEXT NOT NULL DEFAULT '',
    has_policy_conflict INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_policies_lookup
    ON policies (channel, category, effective_from, effective_to);

CREATE TABLE IF NOT EXISTS sku_inventory (
    sku_id TEXT NOT NULL,
    spec TEXT NOT NULL,
    stock_qty INTEGER NOT NULL,
    PRIMARY KEY (sku_id, spec)
);

CREATE TABLE IF NOT EXISTS promotions_and_prices (
    sku_id TEXT PRIMARY KEY,
    current_official_price REAL NOT NULL,
    current_activity_tag TEXT NOT NULL,
    price_updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS evidence_records (
    order_id TEXT NOT NULL,
    sub_order_id TEXT NOT NULL,
    evidence_status TEXT NOT NULL,
    evidence_type TEXT NOT NULL,
    defect_confirmed INTEGER NOT NULL DEFAULT 0,
    notes TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (order_id, sub_order_id)
);

CREATE TABLE IF NOT EXISTS user_risk_profiles (
    user_id TEXT PRIMARY KEY,
    risk_level TEXT NOT NULL,
    recent_refund_rate REAL NOT NULL,
    hitl_threshold_amount REAL NOT NULL DEFAULT 500.0,
    only_refund_blocked INTEGER NOT NULL DEFAULT 0,
    risk_reasons_json TEXT NOT NULL DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS aftersales_tickets (
    ticket_id TEXT PRIMARY KEY,
    order_id TEXT NOT NULL REFERENCES orders(order_id),
    status TEXT NOT NULL,
    actions_json TEXT NOT NULL,
    locked_skus_json TEXT NOT NULL,
    total_refund_or_diff REAL NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS human_escalations (
    escalation_id TEXT PRIMARY KEY,
    order_id TEXT NOT NULL REFERENCES orders(order_id),
    sub_order_ids_json TEXT NOT NULL,
    queue TEXT NOT NULL,
    escalation_reason TEXT NOT NULL,
    conflict_evidence TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def init_schema(conn: sqlite3.Connection) -> None:
    """Create all 10 tables and indexes in the given SQLite connection."""
    conn.executescript(SCHEMA_SQL)
    conn.commit()

"""Extract daily order counts from the Olist Postgres database (read-only)."""
import logging
import os
import re

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import bindparam, create_engine, text
from sqlalchemy.engine import URL
from sqlalchemy.exc import OperationalError

from src.config import ROOT, load_config

log = logging.getLogger(__name__)

QUERY = """
SELECT order_purchase_timestamp::date AS date,
       COUNT(DISTINCT order_id) AS orders
FROM {view}
WHERE order_purchase_timestamp IS NOT NULL
  AND order_status NOT IN :statuses
GROUP BY 1
ORDER BY 1
"""


def make_engine(cfg: dict):
    """Build a SQLAlchemy engine from config plus the password in the environment."""
    load_dotenv(ROOT / ".env")
    db = cfg["database"]
    pw_var = db["password_env"]
    password = os.environ.get(pw_var)
    if not password:
        raise OSError(f"Environment variable {pw_var} is not set. Create .env from .env.example.")
    url = URL.create(
        "postgresql+psycopg2",
        username=db["user"],
        password=password,
        host=db["host"],
        port=db["port"],
        database=db["name"],
    )
    return create_engine(url)


def extract_daily_orders(cfg: dict) -> pd.DataFrame:
    """Return one row per purchase date with the count of distinct orders."""
    view = cfg["orders"]["source_view"]
    if not re.fullmatch(r"[a-z_][a-z0-9_]*", view):
        raise ValueError(f"Invalid view name in config: {view!r}")
    statuses = list(cfg["orders"]["excluded_statuses"])
    if not statuses:
        raise ValueError("excluded_statuses is empty; the order definition would include canceled orders.")

    stmt = text(QUERY.format(view=view)).bindparams(bindparam("statuses", expanding=True))
    engine = make_engine(cfg)
    db = cfg["database"]
    try:
        with engine.connect() as conn:
            df = pd.read_sql(stmt, conn, params={"statuses": statuses}, parse_dates=["date"])
    except OperationalError as exc:
        raise ConnectionError(
            f"Cannot reach Postgres at {db['host']}:{db['port']} (db={db['name']}). "
            "Is the olist_db container running (docker compose up -d) and is the password right?"
        ) from exc

    if df.empty:
        raise ValueError(f"Query on {view} returned no rows.")
    return df


def main() -> None:
    cfg = load_config()
    logging.basicConfig(level=cfg["logging"]["level"], format="%(levelname)s %(message)s")
    df = extract_daily_orders(cfg)
    out = ROOT / cfg["paths"]["raw_data"]
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    log.info("Wrote %d days (%s to %s), %d orders in total -> %s",
             len(df), df["date"].min().date(), df["date"].max().date(), int(df["orders"].sum()), out)


if __name__ == "__main__":
    main()
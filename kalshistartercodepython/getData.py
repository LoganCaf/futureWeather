import os
from dotenv import load_dotenv
from cryptography.hazmat.primitives import serialization

import sql
import sqlite3

from clients import KalshiHttpClient, Environment

# Load environment variables
load_dotenv()
env_name = os.getenv("KALSHI_ENV", "demo")
env = Environment[env_name.upper()]
KEYID = os.getenv("KALSHI_KEY_ID")
if not KEYID:
    raise ValueError("Missing KALSHI_KEY_ID (set it in your environment or .env).")
KEYFILE = os.getenv("KALSHI_KEY_FILE", "key")

try:
    with open(KEYFILE, "rb") as key_file:
        private_key = serialization.load_pem_private_key(
            key_file.read(),
            password=None  # Provide the password if your key is encrypted
        )
except FileNotFoundError:
    raise FileNotFoundError(f"Private key file not found at {KEYFILE}")
except Exception as e:
    raise Exception(f"Error loading private key: {str(e)}")

# Initialize the HTTP client
client = KalshiHttpClient(
    key_id=KEYID,
    private_key=private_key,
    environment=env
)

m = client.get("/trade-api/v2/markets", {"series_ticker": "KXHIGHDEN", "limit": 1000})
cursor = m["cursor"]
allMarkets = m["markets"]

while len(cursor) > 0:
    m = client.get("/trade-api/v2/markets", {"series_ticker": "KXHIGHDEN", "limit": 1000, "cursor": cursor})
    cursor = m["cursor"]
    allMarkets += m["markets"]
    print(cursor)

print("got markets")
with sqlite3.connect(sql.DB_PATH) as conn:
    for market in allMarkets:
        sql.insert_market(conn=conn,market=market,series_ticker="KXHIGHDEN")

        t = client.get_trades(ticker=market["ticker"], limit=1000)
        cursor = t["cursor"]
        allTrades = t["trades"]

        while len(cursor) > 0:
            t = client.get_trades(ticker=market["ticker"], limit=1000, cursor=cursor)
            cursor = t["cursor"]
            allTrades += t["trades"]
            print(cursor)

        allTrades = allTrades[::-1]

        for trade in allTrades:
            sql.insert_trade(conn=conn,trade=trade)
        print(market["title"])
    conn.commit()

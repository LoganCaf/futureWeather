import os
from dotenv import load_dotenv
from cryptography.hazmat.primitives import serialization
import datetime
from matplotlib import pyplot as plt
from decimal import Decimal


from clients import KalshiHttpClient, KalshiWebSocketClient, Environment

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

# Get account balance
balance = client.get_balance()
print("Balance:", balance)

ticker_base = "kxhighden-".upper()
ticker_today = ticker_base + datetime.date.today().strftime("%y%b%d").upper()
# e.g. "kxhighden-25oct23"


series = client.get("/trade-api/v2/series/KXHIGHDEN")
#print(series) not really needed

market = client.get("/trade-api/v2/markets", {"series_ticker": "KXHIGHDEN", "event_ticker": ticker_today, "limit": 100})["markets"]
for m in market:
    print(m["title"])

t = client.get_trades(ticker=market[0]["ticker"], limit=1000)
cursor = t["cursor"]
allTrades = t["trades"]

while len(cursor) > 0:
    t = client.get_trades(ticker=market[0]["ticker"], limit=1000)
    cursor = t["cursor"]
    allTrades += t["trades"]
    print(cursor)

allTrades = allTrades[::-1]
print(allTrades[0])
print(allTrades[1])
print(allTrades[2])


yesPrice = [int(Decimal(t["yes_price_dollars"])*10000) for t in allTrades]
times = [datetime.datetime.fromisoformat(t["created_time"]) for t in allTrades]
noPrice = [int(Decimal(t["no_price_dollars"])*10000) for t in allTrades]

plt.step(times, yesPrice, where="post", label="yes", color="tab:blue")
plt.step(times, noPrice, where="post", label="no", color="tab:orange")
plt.legend()
plt.title("Denver High Temp Market Trades")
plt.ylabel("Price")
plt.xlabel("Time")
plt.show()



# # Initialize the WebSocket client
# ws_client = KalshiWebSocketClient(
#     key_id=KEYID,
#     private_key=private_key,
#     environment=env
# )

# # Connect via WebSocket
# asyncio.run(ws_client.connect())

import requests

headers = {
    'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8',
    'Accept-Language': 'en-US,en;q=0.5',
}

urls = [
    # 1. User provided URL (exact copy)
    "https://finance.yahoo.com/quote/KC%3DF/history/?period1=1612447985&period2=1770249600&guccounter=2",
    # 2. My implementation (KC=F)
    "https://finance.yahoo.com/quote/KC=F/history?period1=1612447985&period2=1770249600",
    # 3. Explicit encoded (KC%3DF)
    "https://finance.yahoo.com/quote/KC%3DF/history?period1=1612447985&period2=1770249600",
    # 4. Without query params
    "https://finance.yahoo.com/quote/KC%3DF/history",
    # 5. Without trailing slash
    "https://finance.yahoo.com/quote/KC%3DF/history"
]

for i, u in enumerate(urls):
    try:
        print(f"Testing URL {i+1}: {u}")
        r = requests.get(u, headers=headers, timeout=10)
        print(f"Status: {r.status_code}")
        if r.status_code == 200:
            print("Success!")
            print(f"Content length: {len(r.content)}")
    except Exception as e:
        print(f"Error: {e}")
    print("-" * 30)

import requests

def test_url(url_string):
    print(f"Testing: {url_string}")
    req = requests.Request('GET', url_string, headers={
        'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
    })
    prepped = req.prepare()
    print(f"Prepped URL: {prepped.url}")
    
    try:
        s = requests.Session()
        resp = s.send(prepped, timeout=10)
        print(f"Status: {resp.status_code}")
        print(f"Final URL: {resp.url}")
    except Exception as e:
        print(f"Error: {e}")
    print("-" * 20)

urls = [
    "https://finance.yahoo.com/quote/KC=F/history?period1=1612447985&period2=1770249600",
    "https://finance.yahoo.com/quote/KC%3DF/history?period1=1612447985&period2=1770249600"
]

for u in urls:
    test_url(u)

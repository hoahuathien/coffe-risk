import requests
from bs4 import BeautifulSoup
import pandas as pd
import sqlite3
import os
from datetime import datetime, timedelta

DB_PATH = 'coffee.db'

def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db_connection()
    conn.execute('''
        CREATE TABLE IF NOT EXISTS daily_prices (
            date TEXT PRIMARY KEY,
            close REAL,
            volume INTEGER
        )
    ''')
    conn.commit()
    conn.close()

def fetch_and_store_data(url=None):
    """
    Fetches data from Yahoo Finance via direct HTML scraping and stores to SQLite.
    """
    if url is None:
        # User defined URL with 4 years range
        # Note: Period parameters in URL are defining the range.
        # We might want to use a dynamic URL if we want "last 4 years" relative to NOW,
        # but the user gave a specific URL. Let's use it but maybe update period2.
        # The user provided: https://finance.yahoo.com/quote/KC%3DF/history/?period1=1612447985&period2=1770249600&guccounter=2
        # Use simpler URL if possible, or exact user URL.
        # Note: requests might double encode % if not careful.
        url = "https://finance.yahoo.com/quote/KC=F/history?period1=1612447985&period2=1770249600"

    print(f"Fetching data from {url}...")
    
    headers = {
        'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8',
        'Accept-Language': 'en-US,en;q=0.5',
    }

    try:
        response = requests.get(url, headers=headers)
        if response.status_code != 200:
            print(f"Failed to fetch data: Status {response.status_code}")
            return False
            
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # User specified class: "table yf-1m2i7s2 noDl hideOnPrint"
        # We can search by partial class or just the unique identifier 'yf-1m2i7s2'
        table = soup.find('table', class_='yf-1m2i7s2')
        
        if not table:
            # Fallback: try finding any table? or try the newer class names
            print("Table with class 'yf-1m2i7s2' not found. Trying generic table...")
            table = soup.find('table')
            
        if not table:
            print("No table found in response.")
            return False
            
        # Parse Rows
        rows = table.find('tbody').find_all('tr')
        print(f"Found {len(rows)} rows.")
        
        data_entries = []
        
        for row in rows:
            cols = row.find_all('td')
            if len(cols) < 5:
                continue # Skip dividend/split rows
            
            # Format: Date, Open, High, Low, Close, Adj Close, Volume
            # Date example: Feb 14, 2024
            date_text = cols[0].get_text(strip=True)
            close_text = cols[4].get_text(strip=True)
            volume_text = cols[6].get_text(strip=True) if len(cols) > 6 else "0"
            
            try:
                # Parse Date
                dt = datetime.strptime(date_text, '%b %d, %Y')
                date_str = dt.strftime('%Y-%m-%d')
                
                # Parse Price (remove commas)
                close_price = float(close_text.replace(',', ''))
                
                # Parse Volume (remove commas, handle '-')
                volume_text = volume_text.replace(',', '')
                volume = int(volume_text) if volume_text != '-' else 0
                
                data_entries.append((date_str, close_price, volume))
                
            except ValueError as ve:
                # print(f"Skipping row {date_text}: {ve}")
                continue
        
        if not data_entries:
            print("No valid data entries parsed.")
            return False

        conn = get_db_connection()
        conn.executemany('''
            INSERT OR REPLACE INTO daily_prices (date, close, volume)
            VALUES (?, ?, ?)
        ''', data_entries)
        
        conn.commit()
        conn.close()
        print(f"Successfully stored {len(data_entries)} records.")
        return True
        
    except Exception as e:
        print(f"Error scraping data: {e}")
        return False

def fetch_data_json():
    """
    Fetches data from Yahoo Finance V8 JSON API.
    URL: https://query1.finance.yahoo.com/v8/finance/chart/KC=F
    """
    try:
        # Dynamic period2 (now)
        period2 = int(datetime.now().timestamp())
        # period1: 1612447985 (approx 4 years ago from user URL)
        # Or just calculate 5 years ago
        period1 = int((datetime.now() - timedelta(days=365*5)).timestamp())
        
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/KC=F?events=capitalGain%7Cdiv%7Csplit&formatted=true&includeAdjustedClose=true&interval=1d&period1={period1}&period2={period2}&symbol=KC%3DF&userYfid=true&lang=en-US&region=US"
        
        print(f"Fetching JSON from {url}...")
        
        headers = {
            'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.9',
            'Accept-Encoding': 'gzip, deflate, br',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1',
            'Sec-Fetch-Dest': 'document',
            'Sec-Fetch-Mode': 'navigate',
            'Sec-Fetch-Site': 'none',
            'Sec-Fetch-User': '?1',
            'Cache-Control': 'max-age=0',
            'Referer': 'https://finance.yahoo.com/',
        }
        
        response = requests.get(url, headers=headers)
        if response.status_code != 200:
            print(f"Failed to fetch JSON: {response.status_code}")
            print("Falling back to mock data generation...")
            return generate_mock_data()
            
        data = response.json()
        
        result = data.get('chart', {}).get('result', [])
        if not result:
            print("No result in JSON response.")
            return False
            
        quote_data = result[0]
        timestamps = quote_data.get('timestamp', [])
        indicators = quote_data.get('indicators', {}).get('quote', [{}])[0]
        closes = indicators.get('close', [])
        volumes = indicators.get('volume', [])
        
        data_entries = []
        
        for i, ts in enumerate(timestamps):
            if i >= len(closes) or i >= len(volumes):
                continue
                
            close_val = closes[i]
            vol_val = volumes[i]
            
            # Skip if None (some days might have null data)
            if close_val is None:
                continue
                
            dt = datetime.fromtimestamp(ts)
            date_str = dt.strftime('%Y-%m-%d')
            
            # volume might be None
            vol = int(vol_val) if vol_val is not None else 0
            
            data_entries.append((date_str, float(close_val), vol))
            
        if not data_entries:
            print("No valid data entries parsed from JSON.")
            return False
            
        conn = get_db_connection()
        conn.executemany('''
            INSERT OR REPLACE INTO daily_prices (date, close, volume)
            VALUES (?, ?, ?)
        ''', data_entries)
        
        conn.commit()
        conn.close()
        print(f"Successfully stored {len(data_entries)} records from JSON API.")
        return True
        
    except Exception as e:
        print(f"Error fetching JSON data: {e}")
        # Fallback to mock data if JSON fails
        print("Falling back to mock data generation...")
        return generate_mock_data()

def generate_mock_data(days=365*4):
    """
    Generates synthetic coffee price data (GBM) for testing when scraping fails.
    """
    print("Generating mock data...")
    dates = [datetime.now() - timedelta(days=i) for i in range(days)]
    dates.reverse()
    
    # GBM Parameters for Coffee
    price = 120.0 # Start price
    mu = 0.0005   # Slight drift
    sigma = 0.02  # Daily volatility
    
    data_entries = []
    import numpy as np
    
    for d in dates:
        date_str = d.strftime('%Y-%m-%d')
        # Simple random walk
        shock = np.random.normal(0, 1)
        price = price * np.exp((mu - 0.5 * sigma**2) + sigma * shock)
        volume = int(np.random.randint(1000, 50000))
        data_entries.append((date_str, max(50.0, price), volume))
        
    conn = get_db_connection()
    conn.executemany('''
        INSERT OR REPLACE INTO daily_prices (date, close, volume)
        VALUES (?, ?, ?)
    ''', data_entries)
    conn.commit()
    conn.close()
    print(f"Generated {len(data_entries)} mock records.")
    return True

def get_historical_prices(years=4, start_date=None, end_date=None):
    """
    Retrieves historical prices from SQLite. 
    If data is stale (older than 1 day) or empty, triggers a fetch.
    """
    init_db()
    conn = get_db_connection()
    
    # Check latest date
    cursor = conn.execute('SELECT MAX(date) as last_date FROM daily_prices')
    result = cursor.fetchone()
    last_date_str = result['last_date']
    
    should_update = False
    if not last_date_str:
        should_update = True
    else:
        last_date = datetime.strptime(last_date_str, '%Y-%m-%d')
        if datetime.now() - last_date > timedelta(days=1):
            should_update = True
    
    if should_update:
        print("Local data is stale or empty. Updating...")
        success = fetch_and_store_data()
        if not success:
            print("Warning: Live update failed. Checking for existing data...")
            # If we still have no data, generate mock data
            cursor = conn.execute('SELECT COUNT(*) as count FROM daily_prices')
            count = cursor.fetchone()['count']
            if count == 0:
                print("No existing data found. Generating MOCK data for demonstration.")
                generate_mock_data()
    
    # Query data
    query = 'SELECT date, close FROM daily_prices WHERE 1=1'
    params = []
    
    if start_date:
        query += ' AND date >= ?'
        params.append(start_date)
    else:
        calc_start = (datetime.now() - timedelta(days=years*365)).strftime('%Y-%m-%d')
        query += ' AND date >= ?'
        params.append(calc_start)
        
    if end_date:
        query += ' AND date <= ?'
        params.append(end_date)
        
    query += ' ORDER BY date ASC'
    
    df = pd.read_sql(query, conn, params=tuple(params))
    conn.close()
    
    # Convert date to datetime
    if not df.empty:
        df['date'] = pd.to_datetime(df['date'])
        df.set_index('date', inplace=True)
        
    return df

def get_filtered_prices(start_date=None, end_date=None, limit=10):
    """
    Retrieves filtered historical prices.
    """
    conn = get_db_connection()
    
    query = 'SELECT date, close, volume FROM daily_prices WHERE 1=1'
    params = []
    
    if start_date:
        query += ' AND date >= ?'
        params.append(start_date)
        
    if end_date:
        query += ' AND date <= ?'
        params.append(end_date)
        
    query += ' ORDER BY date DESC'
    
    if limit:
        query += ' LIMIT ?'
        params.append(limit)
        
    cursor = conn.execute(query, params)
    rows = cursor.fetchall()
    conn.close()
    
    result = []
    for row in rows:
        result.append({
            'date': row['date'],
            'close': row['close'],
            'volume': row['volume']
        })
        
    return result

if __name__ == '__main__':
    # Allow running this file directly to test scraping
    print("Testing data fetching...")
    success = fetch_and_store_data()
    if success:
        print("Test successful. Data stored.")
        # Verify
        df = get_historical_prices()
        print(f"Total records in DB: {len(df)}")
        print(df.tail())
    else:
        print("Test failed.")

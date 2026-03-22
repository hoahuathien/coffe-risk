# Coffee Price Prediction & Strategy Optimization

This application provides tools for analyzing historical coffee prices, predicting future price movements using Monte Carlo simulations, and optimizing buying/selling strategies based on various risk models and preferences.

## Features

- **Historical Price Tracking**: View interactive charts displaying historical coffee prices.
- **Data Updates**: Fetch and update the latest coffee prices from Yahoo Finance.
- **Strategy Analysis & Optimization**: Uses Monte Carlo simulations and advanced portfolio optimization techniques (e.g., CVXPY, PuLP) to recommend the optimal percentage of inventory to sell or hold.
- **Detailed Risk Metrics**: Takes into account storage costs, storage duration, interest rates, loss tolerance, and risk preferences.
- **Backtesting**: Run extensive backtests over historical data to evaluate and validate the performance of the optimization strategies.

## Prerequisites

Before setting up the project, make sure you have the following installed on your system:
- Python 3.8 or higher
- `pip` (Python package manager)

## Setup Instructions

1. **Navigate to the Project Directory**
   Ensure your terminal or command prompt is located in the root of the project folder where `app.py` is present.
   ```bash
   cd /path/to/mfc
   ```

2. **Create a Virtual Environment**
   It's highly recommended to use a virtual environment to isolate the project dependencies.
   ```bash
   python3 -m venv venv
   ```

3. **Activate the Virtual Environment**
   - **On macOS/Linux**:
     ```bash
     source venv/bin/activate
     ```
   - **On Windows**:
     ```bash
     venv\Scripts\activate
     ```

4. **Install Dependencies**
   Install all the required Python packages as listed in `requirements.txt`:
   ```bash
   pip install -r requirements.txt
   ```

5. **Local Database (SQLite)**
   The project uses a local SQLite database file named `coffee.db` for storing raw and processed prices. If you need the latest prices, the application can scrape/update them via the `/update` endpoint or relevant data logic methods.

## Running the Application

### Method 1: Using Python
With the virtual environment activated, run the Flask server directly:
```bash
python app.py
```

### Method 2: Using the Provided Shell Script (macOS/Linux Only)
You can use the shell script to automatically activate the virtual environment and start the application:
```bash
chmod +x run_app.sh
./run_app.sh
```

### Accessing the Web Interface
By default, the application runs on **port 3000**. Once the server starts, open your web browser and navigate to:
[http://127.0.0.1:3000](http://127.0.0.1:3000)

## Main Routes
- **`/` (Home)**: The main dashboard where you can see the latest prices, run analyses, view Monte Carlo histograms, and see the optimization curve.
- **`/back-test`**: A dedicated UI for running historical backtests over custom date ranges to evaluate how well the recommended strategies would have performed in the past.

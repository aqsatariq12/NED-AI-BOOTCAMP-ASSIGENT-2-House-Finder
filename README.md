# Karachi Housing Finder – Week 2 Portfolio Project

A data-driven housing finder application built using Python, Pandas, NumPy, SQLite, Matplotlib, Seaborn, and Streamlit.

## Problem Statement

Raw property listings often contain duplicate records, inconsistent neighborhood names, invalid prices, and missing values. This project cleans and analyzes Karachi housing data to help users explore properties and find homes matching their preferences.

## Features Implemented

- **Data Cleaning (ETL):** Removed duplicate listings, standardized neighborhood names, removed invalid prices and extreme outliers, and preserved missing `year_built` values.
- **SQLite Database:** Stored cleaned housing listings and neighborhood information in SQLite.
- **SQL Queries:** Implemented INNER JOIN, LEFT JOIN, GROUP BY, and parameterized HAVING queries.
- **Similar Homes Finder:** Uses Min-Max scaling and Euclidean distance to find properties matching the user's preferred bedrooms, area, and budget.
- **Data Visualization:** Displays median prices by neighborhood, median prices by bedrooms, and a property size vs. price scatter plot.
- **Empty Neighborhood Detection:** Identifies neighborhoods with no available listings.
- **Price per Sq Ft (Stretch Goal):** Calculates the price per square foot for property comparisons.

## Technologies Used

- Python
- Pandas
- NumPy
- SQLite
- Matplotlib
- Seaborn
- Streamlit
- Pytest

## Project Structure

```text
04_takehome_karachi_housing/
│
├── app.py
├── housing_service.py
├── data/
│   ├── raw/
│   │   ├── areas.csv
│   │   └── listings_raw.csv
│   └── cleaned/
│       ├── karachi_housing.db
│       └── quality_report.json
│
├── tests/
│   └── test_housing.py
│
└── README.md
```

## How to Run

### 1. Open the project directory

```powershell
cd D:\PSEB\ASSIGNMENTS\04_takehome_karachi_housing
```

### 2. Activate the virtual environment

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install pandas numpy matplotlib seaborn streamlit pytest
```

### 4. Run automated tests

```powershell
python -m pytest -v tests/test_housing.py
```

### 5. Launch the Streamlit application

```powershell
python -m streamlit run app.py
```

## Data Quality

The original dataset contains 23 listings. The ETL pipeline cleans the data while preserving valid records with missing construction years.

The raw CSV files are kept untouched.

## Optional Future Improvements

- Train a Linear Regression model to predict Karachi property prices.
- Add more filters for property searches.
- Improve the dashboard with additional visualizations.

---

**Project:** Karachi Housing Finder  
**Module:** Week 2 – Portfolio Project
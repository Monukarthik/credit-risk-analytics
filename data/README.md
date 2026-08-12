# Dataset — LendingClub Loan Data

The raw dataset is **not included** in this repository due to its large size (~1.3 GB).

## Download Instructions

### Option 1: Kaggle (Recommended)

1. Create a free account at [kaggle.com](https://www.kaggle.com) if you don't have one.

2. Go to the dataset page:  
   👉 **https://www.kaggle.com/datasets/wordsforthewise/lending-club**

3. Download the file:  
   - Click **Download** on the dataset page  
   - Extract the zip file  
   - Locate `accepted_2007_to_2018Q4.csv`

4. Place the file in this `data/` directory and rename it:
   ```
   credit-risk-analytics/
   └── data/
       └── loan.csv   ← rename accepted_2007_to_2018Q4.csv to this
   ```

### Option 2: Kaggle CLI

```bash
# Install kaggle CLI
pip install kaggle

# Configure API key (download from https://www.kaggle.com/account → API → Create Token)
# Place kaggle.json in ~/.kaggle/kaggle.json

# Download dataset
kaggle datasets download -d wordsforthewise/lending-club -p data/ --unzip

# Rename
mv data/accepted_2007_to_2018Q4.csv data/loan.csv
```

## Dataset Overview

| Property | Value |
|----------|-------|
| Source | LendingClub via Kaggle |
| Coverage | 2007 – 2018 Q4 |
| Rows (approx.) | ~890,000 – 2,260,000 |
| Columns | 140+ |
| File size | ~1.3 GB (CSV) |

## Key Variables Used

| Column | Description |
|--------|-------------|
| `loan_status` | Target variable (Fully Paid / Charged Off) |
| `loan_amnt` | Requested loan amount |
| `funded_amnt` | Actually funded amount |
| `int_rate` | Interest rate (%) |
| `term` | Loan term (36 or 60 months) |
| `grade` / `sub_grade` | LendingClub assigned risk grade |
| `annual_inc` | Borrower annual income |
| `dti` | Debt-to-income ratio |
| `fico_range_low` | Lower bound of FICO score at origination |
| `revol_util` | Revolving utilisation rate |
| `delinq_2yrs` | Delinquencies in past 2 years |
| `purpose` | Loan purpose (debt_consolidation, credit_card, etc.) |
| `home_ownership` | RENT / OWN / MORTGAGE |
| `emp_length` | Employment length |
| `earliest_cr_line` | Date of earliest credit line |

## ⚠️ Important Notes

- **Do NOT upload** `loan.csv` or any raw data file to GitHub — it is listed in `.gitignore`
- The `recoveries` column is available but is **post-origination data** — it is excluded from predictive features to avoid data leakage; it is only used for LGD estimation
- `last_fico_range_low/high` columns are also **excluded** (data leakage — post-origination FICO)

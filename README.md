# Customer Segmentation Project

A complete customer analytics and segmentation project using **Python, Pandas, Scikit-learn, Plotly, and Streamlit**.

## Project objectives

- Segment customers using K-Means clustering.
- Analyze purchase behavior and customer preferences.
- Use demographic and behavioral variables for segmentation.
- Visualize customer groups and their key characteristics.
- Provide actionable business recommendations.
- Export the segmented customer dataset.

## Project structure

```text
customer_segmentation_project/
├── app.py
├── customers.csv
├── requirements.txt
└── README.md
```

## Features

### 1. Customer clustering
K-Means is applied to standardized demographic and behavioral features:

- Age
- Annual Income
- Purchase Frequency
- Average Order Value
- Total Spend
- Website Visits
- Discount Usage
- Recency
- Satisfaction Score

### 2. Visual analytics

The dashboard includes:

- Income vs. total spend
- Customers per segment
- PCA-based 2D cluster visualization
- Preferred category by segment
- Behavioral comparison across clusters

### 3. Business insights

Each segment receives an interpretable business label and a recommended marketing action such as:

- Loyalty rewards
- Re-engagement campaigns
- Cross-selling
- Personalized recommendations

### 4. Model evaluation

The app calculates the **silhouette score** to help evaluate cluster separation.

## Run in VS Code / Windows

Open the project folder in VS Code.

### Step 1 — Create a virtual environment

```powershell
python -m venv .venv
```

### Step 2 — Activate it

If PowerShell blocks activation, use:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Then:

```powershell
.venv\Scripts\Activate.ps1
```

Alternatively, without changing the PowerShell policy, use Command Prompt:

```cmd
.venv\Scripts\activate.bat
```

### Step 3 — Install libraries

```powershell
pip install -r requirements.txt
```

### Step 4 — Run the dashboard

```powershell
streamlit run app.py
```

Streamlit will open the dashboard in your browser.

## GitHub

Recommended repository name:

```text
customer-segmentation-dashboard
```

Commands:

```bash
git init
git add .
git commit -m "Create customer segmentation dashboard"
git branch -M main
git remote add origin YOUR_GITHUB_REPOSITORY_URL
git push -u origin main
```

## Important

The included `customers.csv` is a synthetic dataset created for this project. For a production project, replace it with a real customer dataset and document the data source.

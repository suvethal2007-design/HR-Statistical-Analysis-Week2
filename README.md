# HR-Statistical-Analysis-Week2
Statistical analysis and trend identification on synthetic HR data using Python, with an Excel summary, Word report and interactive HTML dashboard.

# HR Statistical Analysis and Trend Identification (Week 2)

## Objective
Apply descriptive and inferential statistics to HR data to identify patterns, trends and anomalies that support HR decisions.

## Dataset
Synthetic sample of 500 employees (random seed 42). It does not represent any real organisation.

## Methods
- Descriptive statistics and IQR outlier detection
- Pearson and Spearman correlation
- Welch t-test, ANOVA, Kruskal-Wallis, Chi-square
- Multiple linear regression

## Key Findings (sample data)
- Training hours are associated with performance (r = 0.60)
- Satisfaction has a weaker association with performance (r = 0.27)
- Leavers report lower satisfaction (2.96 vs 3.54)
- Attrition is higher with overtime (31.4% vs 17.9%)

## Files
| File | Purpose |
|---|---|
| hr_analysis.py | Analysis script |
| hr_data.csv | Sample dataset |
| HR_Statistical_Analysis.xlsx | Statistical outputs |
| HR_Week2_Report.docx | Full report |
| HR_Dashboard.html | Interactive dashboard |

## How to Run
    pip install pandas numpy scipy matplotlib seaborn openpyxl python-docx
    python hr_analysis.py

Open HR_Dashboard.html in a browser to view the dashboard.

## Tools
Python, Excel, HTML, JavaScript

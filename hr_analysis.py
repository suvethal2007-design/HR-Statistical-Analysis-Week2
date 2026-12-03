"""Week 2: HR statistical analysis. Run: python hr_analysis.py
Uses hr_data.csv if present; otherwise generates a SYNTHETIC sample (seed 42)."""
import os, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
from docx import Document
from docx.shared import Inches, Pt

def make_data(n=500, seed=42):
    r = np.random.default_rng(seed)
    dept = r.choice(["Sales","IT","HR","Finance","Operations"], n, p=[.28,.27,.10,.15,.20])
    gender = r.choice(["Male","Female"], n, p=[.56,.44])
    age = np.clip(r.normal(35,8,n),21,60).round().astype(int)
    tenure = np.clip(r.gamma(2,2.5,n),0,age-20).round(1)
    train = np.clip(r.normal(40,12,n),5,80).round()
    sat = np.clip(r.normal(3.4,.8,n),1,5).round(1)
    perf = np.clip(1.6+.025*train+.22*sat+r.normal(0,.45,n),1,5).round(2)
    base = pd.Series(dept).map({"Sales":52000,"IT":68000,"HR":48000,"Finance":62000,"Operations":50000}).values
    salary = ((base+2200*tenure+250*(age-35))*r.lognormal(0,.10,n)).round(-2)
    absent = r.poisson(np.clip(14-2.4*sat,1,None))
    ot = r.choice(["Yes","No"], n, p=[.3,.7])
    z = -1.9-1.0*(sat-3.4)+0.9*(ot=="Yes")-0.12*(tenure-5)
    attr = np.where(r.random(n)<1/(1+np.exp(-z)),"Yes","No")
    return pd.DataFrame(dict(EmployeeID=np.arange(1001,1001+n),Department=dept,Gender=gender,Age=age,
        TenureYears=tenure,MonthlySalaryIndex=salary,TrainingHours=train,Satisfaction=sat,
        PerformanceScore=perf,AbsentDays=absent,Overtime=ot,Attrition=attr)).rename(columns={"MonthlySalaryIndex":"AnnualSalary"})

if not os.path.exists("hr_data.csv"): make_data().to_csv("hr_data.csv",index=False)
df = pd.read_csv("hr_data.csv"); os.makedirs("charts",exist_ok=True)
num = ["Age","TenureYears","AnnualSalary","TrainingHours","Satisfaction","PerformanceScore","AbsentDays"]
quality = pd.DataFrame({"missing":df.isna().sum(),"dtype":df.dtypes.astype(str)}).rename_axis("column").reset_index()

# descriptive
rows=[]
for c in num:
    s=df[c]; q1,q3=s.quantile([.25,.75]); i=q3-q1
    rows.append(dict(Variable=c,Mean=s.mean(),Median=s.median(),Mode=s.mode()[0],Std=s.std(),Variance=s.var(),
      Min=s.min(),Q1=q1,Q3=q3,Max=s.max(),IQR=i,CV_pct=s.std()/s.mean()*100,Skew=s.skew(),Kurtosis=s.kurt(),
      Shapiro_p=stats.shapiro(s).pvalue,IQR_outliers=int(((s<q1-1.5*i)|(s>q3+1.5*i)).sum())))
desc=pd.DataFrame(rows)
dept=df.groupby("Department").agg(Headcount=("EmployeeID","size"),AvgSalary=("AnnualSalary","mean"),
  MedianSalary=("AnnualSalary","median"),AvgPerformance=("PerformanceScore","mean"),AvgSatisfaction=("Satisfaction","mean"),
  AttritionRate_pct=("Attrition",lambda s:(s=="Yes").mean()*100)).reset_index()

# correlation
pear=df[num].corr(); spear=df[num].corr("spearman")
cr=[]
for c in num:
    if c=="PerformanceScore": continue
    r,p=stats.pearsonr(df[c],df.PerformanceScore); rho,p2=stats.spearmanr(df[c],df.PerformanceScore)
    cr.append(dict(Metric=c,Pearson_r=r,Pearson_p=p,Spearman_rho=rho,Spearman_p=p2))
corr=pd.DataFrame(cr).sort_values("Pearson_r",key=abs,ascending=False)

# hypothesis tests
tests=[]
def add(h,test,stat,p,name,eff): tests.append(dict(Hypothesis_H0=h,Test=test,Statistic=stat,p_value=p,Effect_measure=name,Effect=eff,Decision="Reject H0" if p<.05 else "Fail to reject H0"))
def welch(col,by,a,b,h):
    x,y=df[df[by]==a][col],df[df[by]==b][col]; t,p=stats.ttest_ind(x,y,equal_var=False)
    d=(x.mean()-y.mean())/np.sqrt(((len(x)-1)*x.var()+(len(y)-1)*y.var())/(len(x)+len(y)-2))
    add(h,"Welch t-test",t,p,"Cohen's d",d)
welch("PerformanceScore","Gender","Male","Female","Mean performance is equal for male and female employees")
welch("Satisfaction","Attrition","Yes","No","Satisfaction is equal for leavers and stayers")
welch("AnnualSalary","Gender","Male","Female","Mean salary is equal across genders")
for col in ["AnnualSalary","PerformanceScore"]:
    g=[v[col].values for _,v in df.groupby("Department")]; F,p=stats.f_oneway(*g)
    eta=sum(len(v)*(v.mean()-df[col].mean())**2 for v in g)/((df[col]-df[col].mean())**2).sum()
    add(f"Mean {col} is equal across departments","One-way ANOVA",F,p,"eta squared",eta)
    H,p=stats.kruskal(*g); add(f"{col} distribution is equal across departments","Kruskal-Wallis",H,p,"epsilon squared",(H-len(g)+1)/(len(df)-len(g)))
for c in ["Overtime","Department"]:
    t=pd.crosstab(df[c],df.Attrition); chi,p,dof,_=stats.chi2_contingency(t,correction=False)
    add(f"Attrition is independent of {c}","Chi-square",chi,p,"Cramer's V",np.sqrt(chi/(len(df)*(min(t.shape)-1))))
tests=pd.DataFrame(tests)

# multiple regression (OLS)
pred=["TrainingHours","Satisfaction","TenureYears","Age"]
X=np.column_stack([np.ones(len(df)),df[pred]]); y=df.PerformanceScore.values
b=np.linalg.lstsq(X,y,rcond=None)[0]; res=y-X@b; dfree=len(y)-X.shape[1]
se=np.sqrt(np.diag(res@res/dfree*np.linalg.inv(X.T@X))); r2=1-res@res/((y-y.mean())**2).sum()
reg=pd.DataFrame(dict(Term=["Intercept"]+pred,Coefficient=b,Std_Error=se,t=b/se,p_value=2*stats.t.sf(abs(b/se),dfree),R_squared=r2))
ot=df.groupby("Overtime").Attrition.apply(lambda s:(s=="Yes").mean()*100)
df["TenureBand"]=pd.cut(df.TenureYears,[-.1,2,5,10,100],labels=["0-2","2-5","5-10","10+"])
band=df.groupby("TenureBand",observed=True).Attrition.apply(lambda s:(s=="Yes").mean()*100).reset_index(name="AttritionRate_pct")

# charts
sns.set_theme(style="whitegrid",palette="colorblind"); figs=[]
def save(name,cap): plt.tight_layout(); plt.savefig(f"charts/{name}.png",dpi=160); plt.close(); figs.append((f"charts/{name}.png",cap))
fig,ax=plt.subplots(2,2,figsize=(10,7))
for a,c in zip(ax.flat,["PerformanceScore","AnnualSalary","Satisfaction","TenureYears"]):
    sns.histplot(df[c],kde=True,ax=a); a.axvline(df[c].mean(),color="red",ls="--",label="Mean"); a.axvline(df[c].median(),color="black",label="Median"); a.set_title(c); a.legend()
save("hist","Distributions with mean (dashed) and median (solid)")
plt.figure(figsize=(9,4.5)); sns.boxplot(data=df,x="Department",y="AnnualSalary"); save("box","Salary by department")
plt.figure(figsize=(8,6)); sns.heatmap(pear,annot=True,fmt=".2f",cmap="RdBu_r",vmin=-1,vmax=1); save("heat","Pearson correlation matrix")
fig,ax=plt.subplots(1,2,figsize=(10,4))
for a,c in zip(ax,["TrainingHours","Satisfaction"]): sns.regplot(data=df,x=c,y="PerformanceScore",ax=a,scatter_kws={"s":12,"alpha":.4},line_kws={"color":"red"})
save("scatter","Performance against training hours and satisfaction")
fig,ax=plt.subplots(1,2,figsize=(10,4)); sns.barplot(x=ot.index,y=ot.values,ax=ax[0]); ax[0].set_ylabel("Attrition %")
sns.barplot(data=band,x="TenureBand",y="AttritionRate_pct",ax=ax[1]); ax[1].set_ylabel("Attrition %"); save("attr","Attrition rate by overtime and tenure band (years)")

with pd.ExcelWriter("HR_Statistical_Analysis.xlsx",engine="openpyxl") as w:
    for n,t in [("Data",df),("Data_Quality",quality),("Descriptive",desc),("Department_Summary",dept),("Tenure_Attrition",band),
                ("Pearson_Matrix",pear.reset_index()),("Spearman_Matrix",spear.reset_index()),("Performance_Correlation",corr),("Hypothesis_Tests",tests),("Regression",reg)]:
        t.to_excel(w,sheet_name=n,index=False); ws=w.sheets[n]; ws.freeze_panes="B2"
        for col in ws.columns: ws.column_dimensions[col[0].column_letter].width=min(max(len(str(c.value)) for c in col[:30])+2,60)
        for row in ws.iter_rows(min_row=2):
            for c in row:
                if isinstance(c.value,float): c.number_format="0.0000" if abs(c.value)<100 else "#,##0.00"
for n,t in [("desc",desc),("dept",dept),("corr",corr),("tests",tests),("reg",reg),("band",band)]:
    print("\n==",n); print(t.to_string())
print(ot, (df.Attrition=="Yes").mean()*100, df.groupby("Attrition").Satisfaction.mean(), df.groupby("Gender")[["PerformanceScore","AnnualSalary"]].mean())

# ---------------- Word report ----------------
D=Document(); st=D.styles["Normal"]; st.font.name="Calibri"; st.font.size=Pt(11)
H=D.add_heading; P=D.add_paragraph
def B(items):
    for i in items: P(i,style="List Bullet")
def table(t,dec=3):
    tb=D.add_table(rows=1,cols=len(t.columns)); tb.style="Light Grid Accent 1"
    def fmt(v):
        if isinstance(v,(float,np.floating)): return "<0.001" if 0<v<.001 else (f"{v:,.0f}" if abs(v)>=1000 else f"{v:.{dec}f}")
        return str(v)
    for i,c in enumerate(t.columns): tb.rows[0].cells[i].text=str(c)
    for r in t.itertuples(index=False):
        for c,v in zip(tb.add_row().cells,r): c.text=fmt(v)
    for row in tb.rows:
        for c in row.cells:
            for p in c.paragraphs:
                for x in p.runs: x.font.size=Pt(8.5)
    P()
def fig(i): D.add_picture(figs[i][0],width=Inches(6.2)); P(f"Figure {i+1}: {figs[i][1]}",style="Caption")

H("Week 2: Statistical Analysis and Trend Identification (HR Data)",0)
H("1. Objective and Data",1)
P("This report applies descriptive and inferential statistics to HR data to find patterns, trends and anomalies that can support HR decisions.")
P(f"Data note: the dataset is a synthetic sample of {len(df)} employees generated by the script (random seed 42). Relationships were built into the generator, so the findings demonstrate the method and do not describe any real organisation. Salary is an annual figure in unspecified currency units.")
P("Variables: Department, Gender, Age, TenureYears, AnnualSalary, TrainingHours, Satisfaction (1-5), PerformanceScore (1-5), AbsentDays, Overtime, Attrition.")
P(f"Data quality: {int(quality.missing.sum())} missing values and {int(df.EmployeeID.duplicated().sum())} duplicate employee IDs.")
H("2. Methods and Rationale",1)
table(pd.DataFrame([["Mean, median, mode, SD, IQR, CV","Describe centre and spread; median and IQR resist skew"],
 ["Skewness, kurtosis, Shapiro-Wilk","Check distribution shape and normality"],["1.5 x IQR rule","Flag anomalies without assuming normality"],
 ["Pearson and Spearman correlation","Linear and rank-based association with performance"],["Welch t-test","Compare two group means without assuming equal variance"],
 ["One-way ANOVA and Kruskal-Wallis","Compare departments; the rank test checks robustness"],["Chi-square test","Association between categorical variables"],
 ["Multiple linear regression","Effect of each predictor holding the others constant"]],columns=["Method","Why used"]))
P("Significance level: 0.05. Effect sizes are reported because a small p-value alone does not show practical importance.")
H("3. Descriptive Statistics",1)
table(desc[["Variable","Mean","Median","Mode","Std","Min","Max"]],2); table(desc[["Variable","IQR","CV_pct","Skew","Kurtosis","Shapiro_p","IQR_outliers"]],2)
B(["Performance (mean 3.36, median 3.36) and training hours are close to symmetric; Shapiro-Wilk does not reject normality for either.",
 "Tenure is strongly right-skewed (skew 1.35, CV 74%): most employees are relatively new, so the median (3.9 years) is more representative than the mean (4.5).",
 "Salary is mildly right-skewed (0.45), partly because departments have different pay levels.",
 "Tenure (16) and absent days (20) have the most IQR outliers. They are plausible values, so they were kept; high absence cases merit individual review."])
fig(0)
H("4. Department Trends",1); table(dept,2); fig(1)
P("IT has the highest average salary and Finance is second. Performance is very similar across departments. HR shows the highest attrition rate, but it is the smallest group and the department-attrition test is not significant.")
H("5. Correlation Analysis",1); table(corr); fig(2); fig(3)
B(["Training hours have a moderately strong positive association with performance (r = 0.60).",
 "Satisfaction has a weak positive association (r = 0.27) and absent days a weak negative one (r = -0.19).",
 "Age, salary and tenure show no meaningful linear relationship with performance.",
 "Pearson and Spearman agree closely, so the results are not driven by outliers or non-linearity in ranks. Correlation does not prove causation."])
H("6. Hypothesis Testing",1)
table(tests[["Hypothesis_H0","Test","Statistic","p_value","Effect","Decision"]])
P("Effect column: Cohen's d for t-tests, eta squared for ANOVA, epsilon squared for Kruskal-Wallis, Cramer's V for chi-square.")
B(["Leavers report clearly lower satisfaction than stayers (2.96 vs 3.54; d = -0.80, a large effect).",
 f"Overtime is associated with attrition: {ot['Yes']:.1f}% with overtime vs {ot['No']:.1f}% without (V = 0.15, a small effect).",
 "No significant gender difference was found in performance or salary. This is not proof of equality, and the salary test does not control for department or tenure.",
 "Salary differs strongly across departments (eta squared = 0.38); performance does not.",
 "Several tests were run. The significant results all have p below 0.002 and remain significant under a Bonferroni threshold (0.05 / 9 = 0.0056)."])
H("7. Regression and Attrition Trend",1); table(reg[["Term","Coefficient","Std_Error","t","p_value"]],4)
P(f"The model explains {r2*100:.1f}% of the variation in performance. Holding other predictors constant, 10 more training hours go with about {b[1]*10:.2f} more performance points, and 1 more satisfaction point with about {b[2]:.2f}. Tenure and age are not significant. The remaining variation is due to factors not in the model.")
fig(4)
P("Attrition is much higher in the first five years (about 26-27%) than after (13% for 5-10 years, 7% above 10 years). Overall attrition is 21.6%.")
H("8. Recommendations",1)
table(pd.DataFrame([["Training linked to performance","Pilot extra role-based training with a comparison group to test whether it causes improvement","Performance score change"],
 ["Low satisfaction among leavers","Quarterly pulse surveys; manager follow-up for low scores","Satisfaction, attrition"],
 ["Overtime and attrition","Monitor overtime hours and rebalance workload","Overtime share, attrition"],
 ["Early-tenure exits","Structured onboarding, mentoring, 6 and 12 month check-ins","First-2-year attrition"],
 ["Absence outliers","Supportive, confidential review of high-absence cases","Average absent days"]],columns=["Finding","Action","KPI"]))
H("9. Limitations and Conclusion",1)
P("The data is synthetic and cross-sectional, so causal and time-trend claims are not possible. Linear regression diagnostics were not examined in depth, and attrition was not modelled with logistic regression. In this sample, training and satisfaction are the main correlates of performance, while low satisfaction, overtime and short tenure go with attrition. These should be validated on real data before decisions are made.")
H("10. Reproducibility",1)
P("Run: python hr_analysis.py (needs pandas, numpy, scipy, matplotlib, seaborn, openpyxl, python-docx). The script reads hr_data.csv if present, otherwise creates it, then writes the charts, the Excel file and this report. The written interpretations describe the sample dataset and must be revised if the data changes.")
H("Appendix: Analysis Script",1)
p=P(); x=p.add_run(open(__file__).read()); x.font.name="Consolas"; x.font.size=Pt(7)
D.save("HR_Week2_Report.docx")

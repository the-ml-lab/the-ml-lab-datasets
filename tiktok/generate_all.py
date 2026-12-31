"""Generate all 10 pure-coding synthetic datasets (TK01-TK10).
Fixed seeds. All data is synthetic and realistic in distribution, but does not describe real people.
Run from the tiktok/ folder: python generate_all.py
(writes each CSV into its own TKxx video folder)
"""
import numpy as np, pandas as pd, pathlib, json
DS=pathlib.Path(__file__).resolve().parent
FOLDERS={'TK01_customer_churn.csv': 'TK01-logistic-regression', 'TK02_retail_rfm.csv': 'TK02-kmeans', 'TK03_loan_default.csv': 'TK03-random-forest', 'TK04_student_profiles.csv': 'TK04-elbow-silhouette', 'TK05_diabetes_risk.csv': 'TK05-gridsearchcv', 'TK06_delivery_points.csv': 'TK06-dbscan', 'TK07_payment_fraud.csv': 'TK07-confusion-matrix', 'TK08_supermarket_products.csv': 'TK08-hierarchical-clustering', 'TK09_employee_attrition.csv': 'TK09-save-and-load-model', 'TK10_website_sessions.csv': 'TK10-gaussian-mixture'}
def save(df,name):
    out=DS/FOLDERS[name]/name; out.parent.mkdir(parents=True,exist_ok=True)
    df.to_csv(out,index=False); print(out.relative_to(DS),df.shape)
# TK01 churn 1000
rng=np.random.default_rng(101); n=1000
tenure=rng.gamma(2.2,14,n).clip(1,72).round()
monthly=rng.normal(65,22,n).clip(20,120)
contract=rng.choice([0,1,2],n,p=[.5,.3,.2]) #0 monthly 1 yearly 2 two-year
calls=rng.poisson(1.6,n).clip(0,8)
usage=rng.normal(45,18,n).clip(2,100)
logit=-2.4-0.080*tenure+0.040*monthly-1.65*contract+0.90*calls-0.028*usage
p=1/(1+np.exp(-logit)); churn=(rng.random(n)<p).astype(int)
save(pd.DataFrame(dict(tenure_months=tenure.astype(int),monthly_charge_gbp=monthly.round(2),contract_type=contract,support_calls=calls,data_usage_gb=usage.round(1),churn=churn)),"TK01_customer_churn.csv")
# TK03 loan default 1200
rng=np.random.default_rng(102); n=1200
income=rng.lognormal(np.log(42000),0.55,n).clip(12000,180000)
debt=(income*rng.beta(2,5,n)*1.4).clip(0,90000)
credit=rng.normal(680,75,n).clip(380,850)
emp=rng.gamma(2,3,n).clip(0,35)
loan=rng.lognormal(np.log(15000),0.6,n).clip(1000,60000)
dti=debt/np.maximum(income,1)
logit=-2.7+4.2*dti-0.020*(credit-650)-0.14*emp+0.000020*loan
p=1/(1+np.exp(-logit)); default=(rng.random(n)<p).astype(int)
save(pd.DataFrame(dict(annual_income_gbp=income.round(0),existing_debt_gbp=debt.round(0),credit_score=credit.round(0),employment_years=emp.round(1),loan_amount_gbp=loan.round(0),default=default)),"TK03_loan_default.csv")
# TK05 diabetes 900
rng=np.random.default_rng(103); n=900
age=rng.normal(47,15,n).clip(18,85); bmi=rng.normal(28,5.5,n).clip(16,50)
glucose=(95+1.1*(bmi-25)+0.35*(age-45)+rng.normal(0,18,n)).clip(65,220)
bp=rng.normal(78+0.25*(age-45)+0.4*(bmi-28),10,n).clip(50,120)
activity=rng.gamma(2,1.6,n).clip(0,12)
logit=-15.2+0.070*age+0.180*bmi+0.045*glucose+0.020*bp-0.25*activity
p=1/(1+np.exp(-logit)); diab=(rng.random(n)<p).astype(int)
save(pd.DataFrame(dict(age_years=age.round(0),bmi=bmi.round(1),glucose_mg_dl=glucose.round(0),blood_pressure_mm_hg=bp.round(0),activity_hours_week=activity.round(1),diabetes=diab)),"TK05_diabetes_risk.csv")
# TK07 fraud 2000 imbalanced ~4%
rng=np.random.default_rng(104); n=2000
fraud=(rng.random(n)<0.04).astype(int)
amount=np.where(fraud,rng.lognormal(np.log(150),0.9,n),rng.lognormal(np.log(60),0.85,n)).clip(1,3000)
hour=np.where(fraud,rng.choice(24,n,p=np.array([.09,.08,.07,.06,.04]+[.03]*14+[.04,.05,.06,.07,.05])/np.sum([.09,.08,.07,.06,.04]+[.03]*14+[.04,.05,.06,.07,.05])),rng.integers(6,23,n))
risk=np.where(fraud,rng.beta(3.2,2.6,n),rng.beta(2,5,n))
dist=np.where(fraud,rng.gamma(2,55,n),rng.gamma(2,14,n)).clip(0,1500)
txns=rng.poisson(np.where(fraud,5,3),n)
save(pd.DataFrame(dict(amount_gbp=amount.round(2),hour_of_day=hour.astype(int),merchant_risk_score=risk.round(3),distance_from_home_km=dist.round(1),transactions_last_hour=txns,fraud=fraud)),"TK07_payment_fraud.csv")
# TK09 attrition 1100
rng=np.random.default_rng(105); n=1100
sat=rng.beta(5,3,n); hours=rng.normal(42,9,n).clip(20,70); salary=rng.choice([0,1,2],n,p=[.45,.4,.15])
ten=rng.gamma(2.4,2.2,n).clip(0,20); promo=rng.poisson(0.7,n).clip(0,4); commute=rng.gamma(2,11,n).clip(1,90)
logit=-0.4-3.2*sat+0.045*hours-0.65*salary-0.12*ten-0.35*promo+0.012*commute
p=1/(1+np.exp(-logit)); left=(rng.random(n)<p).astype(int)
save(pd.DataFrame(dict(job_satisfaction=sat.round(3),hours_per_week=hours.round(1),salary_band=salary,tenure_years=ten.round(1),promotions=promo,commute_minutes=commute.round(0),left_company=left)),"TK09_employee_attrition.csv")
# TK02 RFM 400, 4 groups
rng=np.random.default_rng(201); rows=[]
for c,nn in zip([(8,14,900),(45,5,260),(120,2,90),(25,8,420)],[90,130,100,80]):
    rows.append(rng.multivariate_normal(c,np.diag([7**2,2.5**2,180**2]),nn))
X=np.vstack(rows); X=np.clip(X,[1,1,20],None)
save(pd.DataFrame(X,columns=["recency_days","frequency_orders","monetary_gbp"]).round(1),"TK02_retail_rfm.csv")
# TK04 students 350, 3 groups
rng=np.random.default_rng(202); rows=[]
for c,nn in zip([(14,92,84),(7,76,63),(3,55,42)],[120,140,90]):
    rows.append(rng.multivariate_normal(c,np.diag([2**2,6**2,7**2]),nn))
X=np.clip(np.vstack(rows),[0,20,5],[30,100,100])
save(pd.DataFrame(X,columns=["study_hours_week","attendance_percent","quiz_score_percent"]).round(1),"TK04_student_profiles.csv")
# TK06 delivery GPS 500, 5 depots + noise
rng=np.random.default_rng(203); rows=[]
for c,nn in zip([(2,3),(8,9),(14,4),(5,15),(17,14)],[95,90,85,80,70]):
    rows.append(rng.multivariate_normal(c,np.diag([1.1**2,1.1**2]),nn))
rows.append(rng.uniform(0,20,(80,2)))
X=np.vstack(rows)
save(pd.DataFrame(X,columns=["x_km","y_km"]).round(3),"TK06_delivery_points.csv")
# TK08 products 300, 4 groups
rng=np.random.default_rng(204); rows=[]
for c,nn in zip([(1.2,0.4,85),(4.5,1.2,65),(12,2.5,45),(2.8,0.8,30)],[90,85,60,65]):
    rows.append(rng.multivariate_normal(c,np.diag([0.9**2,0.35**2,13**2]),nn))
X=np.clip(np.vstack(rows),[0.2,0.05,1],None)
save(pd.DataFrame(X,columns=["price_gbp","weight_kg","popularity_score"]).round(2),"TK08_supermarket_products.csv")
# TK10 sessions 450, 4 groups
rng=np.random.default_rng(205); rows=[]
for c,nn in zip([(2,3,2),(12,20,70),(28,35,160)],[170,160,120]):
    rows.append(rng.multivariate_normal(c,np.diag([1.8**2,3.5**2,17**2]),nn))
X=np.clip(np.vstack(rows),[0.5,1,0],None)
save(pd.DataFrame(X,columns=["session_minutes","pages_viewed","cart_value_gbp"]).round(1),"TK10_website_sessions.csv")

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

# ---- TK11-TK19 left-out classification algorithms ----
def save2(df,folder,name):
    out=DS/folder/name; out.parent.mkdir(parents=True,exist_ok=True)
    df.to_csv(out,index=False); print(out.relative_to(DS),df.shape)
def sig(x): return 1/(1+np.exp(-x))
# TK11 KNN gym plan multiclass 800
rng=np.random.default_rng(111); n=800
plan=rng.choice([0,1,2],n,p=[.45,.35,.20])
visits=np.clip(rng.normal(np.choose(plan,[1.6,3.2,5.0]),1.1),0,7)
classes=np.clip(rng.poisson(np.choose(plan,[0.6,2.2,4.2])),0,10)
sauna=np.clip(rng.poisson(np.choose(plan,[0.3,1.4,3.0])),0,8)
pt=np.clip(rng.poisson(np.choose(plan,[0.05,0.5,1.8])),0,6)
age=np.clip(rng.normal(38,13,n),16,80)
save2(pd.DataFrame(dict(visits_per_week=visits.round(1),classes_per_month=classes,sauna_visits_month=sauna,personal_training_month=pt,age_years=age.round(0).astype(int),gym_plan=plan)),"TK11-k-nearest-neighbours","TK11_gym_plan.csv")

# TK12 Decision tree credit approval 1000
rng=np.random.default_rng(112); n=1000
income=np.clip(rng.lognormal(np.log(38000),0.55,n),10000,160000)
credit=np.clip(rng.normal(675,80,n),350,850)
dti=np.clip(rng.beta(2,5,n),0.02,0.85)
emp=np.clip(rng.gamma(2,3,n),0,35)
missed=np.clip(rng.poisson(0.9,n),0,8)
logit=0.1+0.000055*(income-38000)+0.026*(credit-650)-8.5*dti+0.25*emp-1.30*missed
approved=(rng.random(n)<sig(logit)).astype(int)
save2(pd.DataFrame(dict(annual_income_gbp=income.round(0),credit_score=credit.round(0).astype(int),debt_to_income=dti.round(2),employment_years=emp.round(1),missed_payments=missed,approved=approved)),"TK12-decision-tree","TK12_credit_approval.csv")

# TK13 Gradient boosting subscription renewal 1200
rng=np.random.default_rng(113); n=1200
active=np.clip(rng.normal(18,7,n),0,31)
tickets=np.clip(rng.poisson(1.4,n),0,9)
price=np.clip(rng.normal(24,9,n),5,60)
tenure=np.clip(rng.gamma(2.2,10,n),1,72)
features=np.clip(rng.poisson(4.5,n),0,12)
logit=-2.4+0.22*active-0.90*tickets-0.090*price+0.055*tenure+0.55*features
renew=(rng.random(n)<sig(logit)).astype(int)
save2(pd.DataFrame(dict(active_days_month=active.round(0).astype(int),support_tickets=tickets,monthly_price_gbp=price.round(2),tenure_months=tenure.round(0).astype(int),features_used=features,renewed=renew)),"TK13-gradient-boosting","TK13_subscription_renewal.csv")

# TK14 SVM email spam 1500
rng=np.random.default_rng(114); n=1500
spam=(rng.random(n)<0.32).astype(int)
free=np.clip(rng.poisson(np.where(spam,2.0,0.8)),0,12)
win=np.clip(rng.poisson(np.where(spam,1.3,0.45)),0,10)
links=np.clip(rng.poisson(np.where(spam,2.6,1.4)),0,15)
exclaim=np.clip(rng.poisson(np.where(spam,2.2,1.2)),0,14)
caps=np.clip(rng.normal(np.where(spam,0.26,0.13),0.14),0,0.95)
known=np.where(rng.random(n)<np.where(spam,0.28,0.66),1,0)
save2(pd.DataFrame(dict(word_free_count=free,word_win_count=win,links_count=links,exclamation_count=exclaim,capital_letter_ratio=caps.round(2),known_sender=known,spam=spam)),"TK14-support-vector-machine","TK14_email_spam.csv")

# TK15 Naive Bayes review sentiment 1600
rng=np.random.default_rng(115); n=1600
pos=(rng.random(n)<0.58).astype(int)
great=np.clip(rng.poisson(np.where(pos,1.9,0.8)),0,10)
love=np.clip(rng.poisson(np.where(pos,1.4,0.55)),0,9)
bad=np.clip(rng.poisson(np.where(pos,0.8,1.8)),0,10)
terrible=np.clip(rng.poisson(np.where(pos,0.4,1.0)),0,8)
delivery=np.clip(rng.poisson(1.1,n),0,7)
price_w=np.clip(rng.poisson(0.9,n),0,6)
save2(pd.DataFrame(dict(word_great_count=great,word_love_count=love,word_bad_count=bad,word_terrible_count=terrible,word_delivery_count=delivery,word_price_count=price_w,positive=pos)),"TK15-naive-bayes","TK15_review_sentiment.csv")

# TK16 MLP customer purchase 1200
rng=np.random.default_rng(116); n=1200
visits=np.clip(rng.poisson(4,n),0,18)
minutes=np.clip(rng.gamma(2,6,n),0,80)
discount=np.clip(rng.normal(12,9,n),0,50)
prev=np.clip(rng.poisson(2.2,n),0,12)
income_band=rng.choice([0,1,2],n,p=[.4,.4,.2])
logit=-7.0+0.55*visits+0.11*minutes+0.13*discount+0.95*prev+1.0*income_band-0.012*visits*minutes
buy=(rng.random(n)<sig(logit)).astype(int)
save2(pd.DataFrame(dict(website_visits=visits,minutes_on_site=minutes.round(1),discount_percent=discount.round(1),previous_orders=prev,income_band=income_band,purchased=buy)),"TK16-neural-network","TK16_customer_purchase.csv")

# TK17 AdaBoost equipment failure 1000
rng=np.random.default_rng(117); n=1000
temp=np.clip(rng.normal(72,11,n),40,115)
vib=np.clip(rng.gamma(2,1.5,n),0,12)
age_m=np.clip(rng.gamma(2.2,18,n),1,120)
load=np.clip(rng.normal(68,16,n),25,100)
maint=np.clip(rng.gamma(2,22,n),1,180)
logit=-13.5+0.070*temp+0.65*vib+0.032*age_m+0.045*load+0.026*maint
fail=(rng.random(n)<sig(logit)).astype(int)
save2(pd.DataFrame(dict(temperature_c=temp.round(1),vibration_mm_s=vib.round(2),machine_age_months=age_m.round(0).astype(int),load_percent=load.round(0).astype(int),days_since_maintenance=maint.round(0).astype(int),failure=fail)),"TK17-adaboost","TK17_equipment_failure.csv")

# TK18 XGBoost house sold in 30 days 1500
rng=np.random.default_rng(118); n=1500
price_ratio=np.clip(rng.normal(1.02,0.13,n),0.65,1.45)
beds=rng.choice([1,2,3,4,5],n,p=[.12,.30,.34,.18,.06])
viewings=np.clip(rng.poisson(5,n),0,20)
garden=np.where(rng.random(n)<0.55,1,0)
station=np.clip(rng.gamma(2,0.7,n),0.1,6)
energy=rng.choice([0,1,2],n,p=[.3,.45,.25]) #0 poor 1 ok 2 good
logit=-3.0-14.0*(price_ratio-1)+0.30*beds+0.45*viewings+1.15*garden-0.90*station+0.95*energy
sold=(rng.random(n)<sig(logit)).astype(int)
save2(pd.DataFrame(dict(price_vs_area_average=price_ratio.round(2),bedrooms=beds,viewings_first_week=viewings,has_garden=garden,station_distance_km=station.round(2),energy_rating=energy,sold_30_days=sold)),"TK18-xgboost","TK18_house_sale.csv")

# TK19 Voting bank subscription 1400
rng=np.random.default_rng(119); n=1400
age=np.clip(rng.normal(42,13,n),18,85)
balance=np.clip(rng.lognormal(np.log(1500),0.9,n),0,30000)
calls=np.clip(rng.poisson(2.2,n),1,12)
previous=np.clip(rng.poisson(1.0,n),0,8)
prev_success=np.where(rng.random(n)<0.22,1,0)
logit=-1.4+0.030*(age-42)+0.00022*balance-0.50*calls+0.45*previous+2.0*prev_success
sub=(rng.random(n)<sig(logit)).astype(int)
save2(pd.DataFrame(dict(age_years=age.round(0).astype(int),balance_gbp=balance.round(0),campaign_calls=calls,previous_contacts=previous,previous_success=prev_success,subscribed=sub)),"TK19-voting-classifier","TK19_bank_subscription.csv")
print("done")
# ---- make_tk20_24_datasets.py ----
def clusters(rng,centres,counts,sd):
    return np.vstack([rng.normal(c,sd,(n,len(c))) for c,n in zip(centres,counts)])
# TK20 OPTICS parcel pickup points 550: x/y km, 4 dense zones + noise
rng=np.random.default_rng(120)
pts=clusters(rng,[(2,3),(7,8),(12,3),(5,13)],[110,100,95,90],0.85)
noise=rng.uniform([0,0],[15,16],(155,2))
pts=np.vstack([pts,noise]); rng.shuffle(pts)
save2(pd.DataFrame(dict(x_km=pts[:,0].round(2),y_km=pts[:,1].round(2))),"TK20-optics","TK20_pickup_points.csv")

# TK21 BIRCH online shoppers 900: visits, spend, basket
rng=np.random.default_rng(121)
pts=clusters(rng,[(2,35,1.5),(6,90,3.2),(11,190,5.5),(4,260,2.4)],[280,260,200,160],[1.4,26,0.9])
pts=np.clip(pts,[0,5,0.5],[20,420,10])
save2(pd.DataFrame(dict(visits_per_month=pts[:,0].round(1),monthly_spend_gbp=pts[:,1].round(2),avg_basket_items=pts[:,2].round(1))),"TK21-birch","TK21_online_shoppers.csv")

# TK22 Affinity Propagation city neighbourhoods 320: rent, cafes, transport score
rng=np.random.default_rng(122)
pts=clusters(rng,[(750,4,5),(1200,11,8),(1750,19,9.3),(950,7,3.5)],[90,85,70,75],[150,2.6,1.1])
pts=np.clip(pts,[350,0,0],[2600,32,10])
save2(pd.DataFrame(dict(monthly_rent_gbp=pts[:,0].round(0),cafes_per_km2=pts[:,1].round(1),transport_score=pts[:,2].round(1))),"TK22-affinity-propagation","TK22_neighbourhoods.csv")

# TK23 Bisecting K-Means library users 600: books, visits, study hours
rng=np.random.default_rng(123)
pts=clusters(rng,[(1.5,2,1),(5,7,5),(10,12,11),(3,14,2.5)],[170,170,140,120],[1.2,1.8,1.8])
pts=np.clip(pts,[0,0,0],[18,22,22])
save2(pd.DataFrame(dict(books_per_month=pts[:,0].round(1),visits_per_month=pts[:,1].round(1),study_hours_week=pts[:,2].round(1))),"TK23-bisecting-k-means","TK23_library_users.csv")

# TK24 Fuzzy C-Means weather days 500: temperature, humidity, wind
rng=np.random.default_rng(124)
pts=clusters(rng,[(8,82,22),(18,58,12),(27,38,8)],[180,180,140],[3.2,9,4.5])
pts=np.clip(pts,[-2,15,0],[38,100,45])
save2(pd.DataFrame(dict(temperature_c=pts[:,0].round(1),humidity_percent=pts[:,1].round(0),wind_kmh=pts[:,2].round(1))),"TK24-fuzzy-c-means","TK24_weather_days.csv")
print("done")
# ---- make_tk25_26_datasets.py ----
# TK25 SOM household energy 720
rng=np.random.default_rng(125)
pts=clusters(rng,[(2.5,6.5,1.2),(5.5,4.0,2.8),(1.2,2.0,4.8),(7.5,8.5,3.5)],[200,190,170,160],[1.1,1.5,1.0])
pts=np.clip(pts,[0,0,0],[14,16,12])
save2(pd.DataFrame(dict(morning_kwh=pts[:,0].round(2),evening_kwh=pts[:,1].round(2),night_kwh=pts[:,2].round(2))),"TK25-self-organising-map","TK25_household_energy.csv")
# TK26 HDBSCAN restaurant locations 600 x/y, dense+medium zones+noise
rng=np.random.default_rng(126)
pts=np.vstack([
 rng.normal((3,4),0.55,(150,2)),
 rng.normal((9,9),1.15,(140,2)),
 rng.normal((13,3),0.8,(110,2)),
 rng.normal((6,13),1.5,(90,2)),
 rng.uniform([0,0],[16,16],(110,2))])
rng.shuffle(pts)
save2(pd.DataFrame(dict(x_km=pts[:,0].round(2),y_km=pts[:,1].round(2))),"TK26-hdbscan","TK26_restaurant_locations.csv")
print("done")


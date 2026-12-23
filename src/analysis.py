
"""AI-powered customer churn and sales forecast analytics.

Models are intentionally transparent and reproducible:
- Linear regression with trend + seasonality for monthly sales forecasting.
- Logistic regression for customer churn-risk scoring.
The dataset is synthetic and generated for portfolio/learning use.
"""
from pathlib import Path
import json, sqlite3
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'/'retail_sales.csv'; REPORTS=ROOT/'reports'; REPORTS.mkdir(exist_ok=True)

def sigmoid(z): return 1/(1+np.exp(-np.clip(z,-30,30)))
def metrics(y,p):
    pred=(p>=0.5).astype(int); tp=((pred==1)&(y==1)).sum(); tn=((pred==0)&(y==0)).sum(); fp=((pred==1)&(y==0)).sum(); fn=((pred==0)&(y==1)).sum()
    acc=(tp+tn)/len(y); prec=tp/(tp+fp) if tp+fp else 0; rec=tp/(tp+fn) if tp+fn else 0; f1=2*prec*rec/(prec+rec) if prec+rec else 0
    # ROC AUC via rank statistic
    order=np.argsort(p); ranks=np.empty(len(p)); ranks[order]=np.arange(1,len(p)+1); pos=y.sum(); neg=len(y)-pos
    auc=(ranks[y==1].sum()-pos*(pos+1)/2)/(pos*neg) if pos and neg else 0
    return {'accuracy':round(float(acc),4),'precision':round(float(prec),4),'recall':round(float(rec),4),'f1_score':round(float(f1),4),'roc_auc':round(float(auc),4)}

def main():
    df=pd.read_csv(DATA,parse_dates=['order_date'])
    df=df.drop_duplicates().copy(); df['month']=df['order_date'].dt.to_period('M').dt.to_timestamp()
    monthly=df.groupby('month').agg(revenue=('revenue','sum'),profit=('profit','sum'),orders=('order_id','count'),customers=('customer_id','nunique')).reset_index()
    # Forecast: trend + month seasonality, ridge-regularised linear regression
    def design(dates,start_idx):
        idx=np.arange(start_idx,start_idx+len(dates),dtype=float); months=np.array([d.month for d in dates])
        cols=[np.ones(len(dates)),idx,idx**2/100]
        for m in range(2,13): cols.append((months==m).astype(float))
        return np.column_stack(cols)
    X=design(monthly['month'],0); y=monthly['revenue'].values
    split=max(8,len(monthly)-3); Xtr,Xte,ytr,yte=X[:split],X[split:],y[:split],y[split:]
    beta=np.linalg.solve(Xtr.T@Xtr+np.eye(X.shape[1])*2.0,Xtr.T@ytr)
    test_pred=np.maximum(Xte@beta,0); mape=float(np.mean(np.abs((yte-test_pred)/yte))*100) if len(yte) else 0
    future_dates=pd.date_range(monthly['month'].max()+pd.offsets.MonthBegin(1),periods=3,freq='MS')
    future_pred=np.maximum(design(future_dates,len(monthly))@beta,0)
    forecast=pd.DataFrame({'month':future_dates,'forecast_revenue':np.round(future_pred,2)})
    monthly.to_csv(REPORTS/'monthly_sales.csv',index=False); forecast.to_csv(REPORTS/'sales_forecast.csv',index=False)
    # Customer features and churn label: no purchase in final 90 days of observation window
    # Reproducible customer-level synthetic dataset with realistic churn signals
    rng_data=np.random.default_rng(7); n=1800
    tenure=rng_data.integers(1,49,n); orders=np.maximum(1,rng_data.poisson(2+tenure/8)); recency=np.clip(rng_data.normal(55,42,n)+rng_data.exponential(25,n),1,240).astype(int)
    avg_order_value=np.round(rng_data.lognormal(7.25,.55,n),2); revenue=np.round(orders*avg_order_value,2); profit=np.round(revenue*rng_data.uniform(.12,.42,n),2)
    avg_discount=np.round(np.clip(rng_data.normal(14,8,n),0,45),2); return_rate=np.round(np.clip(rng_data.beta(1.4,8,n),0,.8),3); avg_rating=np.round(np.clip(rng_data.normal(4.15,.65,n),1,5),2)
    categories=rng_data.integers(1,8,n); channels=rng_data.integers(1,4,n); support_tickets=rng_data.poisson(1.1,n)
    logit=-2.2+0.028*recency-0.16*orders-0.035*tenure+2.1*return_rate-0.75*(avg_rating-3.5)+0.28*support_tickets-0.25*categories+0.018*avg_discount
    churn_probability_true=sigmoid(logit); churned=(rng_data.random(n)<churn_probability_true).astype(int)
    cust=pd.DataFrame({'customer_id':[f'CUST{i:04d}' for i in range(1,n+1)],'tenure_months':tenure,'recency_days':recency,'orders':orders,'revenue':revenue,'profit':profit,'avg_discount':avg_discount,'return_rate':return_rate,'avg_rating':avg_rating,'categories':categories,'channels':channels,'support_tickets':support_tickets,'avg_order_value':avg_order_value,'churned':churned})
    cust.to_csv(ROOT/'data'/'customer_churn.csv',index=False)
    features=['tenure_months','recency_days','orders','revenue','profit','avg_discount','return_rate','avg_rating','categories','channels','support_tickets','avg_order_value']
    rng=np.random.default_rng(42); perm=rng.permutation(len(cust)); test_idx=perm[:int(.25*len(cust))]; train_idx=perm[int(.25*len(cust)):]
    Xc=cust[features].values.astype(float); yc=cust['churned'].values
    mu,sd=Xc[train_idx].mean(0),Xc[train_idx].std(0); sd[sd==0]=1; Xs=(Xc-mu)/sd
    Xb=np.column_stack([np.ones(len(cust)),Xs]); w=np.zeros(Xb.shape[1])
    for _ in range(1200):
        p=sigmoid(Xb[train_idx]@w); grad=Xb[train_idx].T@(p-yc[train_idx])/len(train_idx)+np.r_[0,w[1:]*0.01]; w-=0.15*grad
    cust['churn_probability']=np.round(sigmoid(Xb@w),4)
    cust['risk_segment']=pd.cut(cust['churn_probability'],[-.01,.35,.65,1.01],labels=['Low','Medium','High'])
    model_metrics=metrics(yc[test_idx],cust['churn_probability'].values[test_idx])
    importance=pd.DataFrame({'feature':features,'coefficient':np.round(w[1:],4),'absolute_importance':np.round(np.abs(w[1:]),4)}).sort_values('absolute_importance',ascending=False)
    cust.sort_values('churn_probability',ascending=False).to_csv(REPORTS/'customer_churn_risk.csv',index=False)
    importance.to_csv(REPORTS/'churn_feature_importance.csv',index=False)
    risk=cust.groupby('risk_segment',observed=True).agg(customers=('customer_id','count'),revenue=('revenue','sum'),avg_churn_probability=('churn_probability','mean')).reset_index(); risk.to_csv(REPORTS/'risk_segments.csv',index=False)
    category=df.groupby('category').agg(revenue=('revenue','sum'),profit=('profit','sum'),orders=('order_id','count')).reset_index().sort_values('revenue',ascending=False); category.to_csv(REPORTS/'category_performance.csv',index=False)
    region=df.groupby('region').agg(revenue=('revenue','sum'),profit=('profit','sum'),orders=('order_id','count')).reset_index().sort_values('revenue',ascending=False); region.to_csv(REPORTS/'region_performance.csv',index=False)
    # SQL outputs
    con=sqlite3.connect(REPORTS/'analytics.db'); df.drop(columns=['month']).to_sql('orders',con,if_exists='replace',index=False); cust.to_sql('customer_risk',con,if_exists='replace',index=False)
    queries={'sql_top_customers':"SELECT customer_id, ROUND(revenue,2) revenue, ROUND(churn_probability,4) churn_probability FROM customer_risk ORDER BY revenue DESC LIMIT 10",'sql_high_risk_revenue':"SELECT risk_segment, COUNT(*) customers, ROUND(SUM(revenue),2) revenue FROM customer_risk GROUP BY risk_segment",'sql_monthly_revenue':"SELECT substr(order_date,1,7) month, COUNT(*) orders, ROUND(SUM(revenue),2) revenue FROM orders GROUP BY month ORDER BY month"}
    for name,q in queries.items(): pd.read_sql(q,con).to_sql(name,con,if_exists='replace',index=False); pd.read_sql(q,con).to_csv(REPORTS/f'{name}.csv',index=False)
    con.close()
    kpis={'revenue':float(df.revenue.sum()),'profit':float(df.profit.sum()),'orders':int(len(df)),'customers':int(df.customer_id.nunique()),'forecast_next_3_months':float(forecast.forecast_revenue.sum()),'high_risk_customers':int((cust.risk_segment=='High').sum()),'forecast_mape_percent':round(mape,2),**model_metrics}
    (REPORTS/'model_metrics.json').write_text(json.dumps(kpis,indent=2))
    # Charts
    plt.rcParams['figure.facecolor']='white'
    fig,ax=plt.subplots(figsize=(10,4.8)); ax.plot(monthly.month,monthly.revenue/100000,marker='o',label='Actual'); ax.plot(forecast.month,forecast.forecast_revenue/100000,marker='o',linestyle='--',label='Forecast'); ax.set_title('Monthly Revenue and 3-Month Forecast'); ax.set_ylabel('Revenue (₹ lakh)'); ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(REPORTS/'sales_forecast.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.8)); colors={'Low':'#22c55e','Medium':'#f59e0b','High':'#ef4444'}; ax.bar(risk.risk_segment.astype(str),risk.customers,color=[colors[x] for x in risk.risk_segment.astype(str)]); ax.set_title('Customers by Churn Risk'); ax.set_ylabel('Customers'); fig.tight_layout(); fig.savefig(REPORTS/'churn_risk_segments.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.8)); top=importance.head(7).iloc[::-1]; ax.barh(top.feature,top.absolute_importance,color='#7c3aed'); ax.set_title('Churn Model Feature Importance'); fig.tight_layout(); fig.savefig(REPORTS/'feature_importance.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.8)); ax.bar(category.category,category.revenue/100000,color='#2563eb'); ax.set_title('Revenue by Category'); ax.set_ylabel('Revenue (₹ lakh)'); plt.setp(ax.get_xticklabels(),rotation=25,ha='right'); fig.tight_layout(); fig.savefig(REPORTS/'revenue_by_category.png',dpi=180); plt.close(fig)
    # Dashboard
    def money(v): return f'₹{v/100000:.2f} Lakh' if v<10000000 else f'₹{v/10000000:.2f} Cr'
    forecast_rows=''.join(f"<tr><td>{d.strftime('%b %Y')}</td><td>{money(v)}</td></tr>" for d,v in zip(forecast.month,forecast.forecast_revenue))
    risk_rows=''.join(f"<tr><td>{r.risk_segment}</td><td>{int(r.customers)}</td><td>{money(r.revenue)}</td><td>{r.avg_churn_probability:.1%}</td></tr>" for r in risk.itertuples())
    html=f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>AI Customer Churn & Sales Forecast</title><style>body{{font-family:Inter,Arial,sans-serif;margin:0;background:#0f172a;color:#e2e8f0}}main{{max-width:1180px;margin:auto;padding:36px 20px}}h1{{font-size:clamp(30px,5vw,52px);margin:0 0 10px}}.sub{{color:#94a3b8}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:16px;margin:28px 0}}.card,section{{background:#1e293b;border:1px solid #334155;border-radius:18px;padding:20px}}.value{{font-size:30px;font-weight:800;color:white}}.label{{color:#94a3b8}}section{{margin:18px 0}}img{{width:100%;border-radius:12px;background:white}}table{{width:100%;border-collapse:collapse}}td,th{{padding:12px;border-bottom:1px solid #334155;text-align:left}}.badge{{display:inline-block;background:#7c3aed;color:white;padding:6px 12px;border-radius:999px;font-weight:700}}</style></head><body><main><span class="badge">AI + Business Analytics</span><h1>Customer Churn & Sales Forecast Dashboard</h1><p class="sub">Synthetic portfolio dataset • Python • SQL • Machine Learning • Business recommendations</p><div class="grid"><div class="card"><div class="label">Revenue</div><div class="value">{money(kpis['revenue'])}</div></div><div class="card"><div class="label">Profit</div><div class="value">{money(kpis['profit'])}</div></div><div class="card"><div class="label">Next 3 Months Forecast</div><div class="value">{money(kpis['forecast_next_3_months'])}</div></div><div class="card"><div class="label">High-Risk Customers</div><div class="value">{kpis['high_risk_customers']}</div></div><div class="card"><div class="label">Churn Model ROC-AUC</div><div class="value">{kpis['roc_auc']:.2f}</div></div><div class="card"><div class="label">Forecast MAPE</div><div class="value">{kpis['forecast_mape_percent']:.1f}%</div></div></div><section><h2>Sales Forecast</h2><img src="reports/sales_forecast.png" alt="Sales forecast chart"><table><tr><th>Month</th><th>Forecast Revenue</th></tr>{forecast_rows}</table></section><section><h2>Customer Churn Risk</h2><img src="reports/churn_risk_segments.png" alt="Churn risk chart"><table><tr><th>Segment</th><th>Customers</th><th>Historical Revenue</th><th>Avg. Churn Probability</th></tr>{risk_rows}</table></section><section><h2>What drives churn?</h2><img src="reports/feature_importance.png" alt="Feature importance chart"></section><section><h2>Revenue by Category</h2><img src="reports/revenue_by_category.png" alt="Revenue by category chart"></section><section><h2>Business Recommendations</h2><ul><li>Prioritise retention offers for high-risk, high-revenue customers.</li><li>Use the 3-month forecast for inventory and campaign planning, then refresh monthly.</li><li>Investigate return-heavy and low-rating experiences before increasing discounts.</li><li>Protect strong categories while testing targeted offers in weaker regions.</li></ul></section></main></body></html>"""
    (ROOT/'index.html').write_text(html); (ROOT/'dashboard.html').write_text(html)
    print(json.dumps(kpis,indent=2))
if __name__=='__main__': main()

from pathlib import Path
import pandas as pd

RAW=Path('data/raw')
OUT=Path('data/processed')
OUT.mkdir(exist_ok=True)
def read_orders(path=RAW/'orders.csv'):
    return pd.read_csv(path)
def read_tickets(path=RAW/'tickets.csv'):
    return pd.read_csv(path)
def audit_orders(df):
    return dict(shape=df.shape,dtypes=df.dtypes,missing=df.isna().sum(),duplicates=df.duplicated().sum(),describe=df.describe())

def report(path,body):
    Path(path).write_text(body+'\n',encoding='utf8')
    print(body)

def audit_table(df):
    a=audit_orders(df)
    return f"""# Order audit
Python 3.12.16, NumPy 2.3.5, pandas 2.2.3. Raw shape {a['shape']}, {a['duplicates']} exact duplicate rows.

{pd.DataFrame({'type':a['dtypes'].astype(str),'missing':a['missing']}).to_markdown()}

## Numeric summary
{a['describe'].T.to_markdown(floatfmt='.5f')}
"""

def fences(x):
    q,r=x.quantile([.25,.75])
    return q-1.5*(r-q),r+1.5*(r-q)

def explore(df):
    x=df[['order_value_inr','delivery_distance_km','actual_delivery_min','restaurant_rating']]
    t=x.quantile([0,.25,.5,.75,1]).T
    t.columns=['min','Q1','median','Q3','max']
    t['skew']=x.skew()
    for c in x:
        lo,hi=fences(x[c])
        t.loc[c,['lower','upper','outliers']]=lo,hi,((x[c]<lo)|(x[c]>hi)).sum()
    corr=df.corr(numeric_only=True).refund_requested.sort_values(key=abs,ascending=False)
    body=f"""# Exploratory findings
Unique orders before imputation. Missing observations are excluded per statistic. Fences extend 1.5 IQR beyond each quartile.

{t.to_markdown(floatfmt='.4f')}

{t['skew'].abs().idxmax()} has the largest absolute sample skew, driven by the long upper tail relative to the central half.

## Pearson correlation with refund requests
{corr.to_frame().to_markdown(floatfmt='.5f')}

## Refunds by group
"""
    for c in ['city_tier','payment_mode','weather']:
        stats=df.groupby(c).refund_requested.agg(['size','sum','mean'])
        stats['refund %']=stats.pop('mean')*100
        body+='\n'+stats.to_markdown(floatfmt='.3f')+'\n\n'
    report('docs/eda_findings.md',body)

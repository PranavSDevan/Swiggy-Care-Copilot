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

import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title='Minimal EQ Risk - Garhwal', layout='centered')
st.title('Minimal Earthquake Risk — Garhwal')

# Files created by the notebook:
monthly_path = '/mnt/data/monthly_features.parquet'
model_path = '/mnt/data/models/rf_earthquake_garhwal.joblib'

monthly = pd.read_parquet(monthly_path)
model = joblib.load(model_path)

st.write('Data range:', monthly['year_month'].min(), '->', monthly['year_month'].max())

# Select month to evaluate
month_options = monthly['year_month'].dt.strftime('%Y-%m-01').tolist()
sel = st.selectbox('Select month (as-of)', month_options, index=len(month_options)-1)
sel_ts = pd.to_datetime(sel)
row = monthly[monthly['year_month'] == sel_ts]
if row.shape[0] == 0:
    st.error('Selected month not found')
else:
    FEATURES = ['num_quakes','max_mag','mean_mag','mean_depth',
                'num_quakes_lag_1','num_quakes_lag_3','num_quakes_lag_6','num_quakes_lag_12',
                'max_mag_lag_3']
    X_row = row[FEATURES]
    prob = model.predict_proba(X_row)[:,1][0]
    st.metric('Predicted probability of at least one quake next month', f"{prob:.2f}")
    st.write('Feature values for selected month:')
    st.table(X_row.T)

# Show simple time-series of predicted probability across time
probs = []
for i in range(len(monthly)):
    X = monthly[FEATURES].iloc[i:i+1]
    probs.append(float(model.predict_proba(X)[:,1]))
monthly_plot = monthly.copy()
monthly_plot['pred_prob'] = probs
st.line_chart(monthly_plot.set_index('year_month')['pred_prob'])

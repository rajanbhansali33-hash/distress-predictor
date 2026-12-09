import streamlit as st
import pandas as pd
import pickle

st.title('Company Financial Distress Predictor')
st.write("Enter a company's ratios to see how likely it is to fall into financial distress **next year**.")

# 1. Load the saved model (made in step 9C)
with open('distress_model.pkl', 'rb') as f:
    a = pickle.load(f)

# 2. Input boxes – the 6 ratios Model 2 uses
col1, col2 = st.columns(2)
with col1:
    roa = st.number_input('Return on assets (%)', -50.0, 50.0, 4.0,
                          help='Net profit ÷ total assets')
    margin = st.number_input('Operating profit margin (%)', -100.0, 100.0, 8.0,
                             help='Operating profit ÷ revenue')
    debt = st.number_input('Debt to assets (%)', 0.0, 100.0, 23.0,
                           help='Total debt ÷ total assets')
with col2:
    cash = st.number_input('Cash ratio (x)', 0.0, 5.0, 0.06, step=0.01,
                           help='Cash ÷ current liabilities')
    turnover = st.number_input('Asset turnover (x)', 0.0, 5.0, 0.8, step=0.1,
                               help='Revenue ÷ total assets')
    dso = st.number_input('Days sales outstanding (days)', 0.0, 500.0, 59.0,
                          help='How many days customers take to pay')

# 3. Same logic as 9D: fill row -> cap -> scale -> predict -> decide
if st.button('Predict distress'):
    row = pd.DataFrame([a['medians']])               # typical values for unused ratios
    row['Return On Assets'] = roa / 100              # % -> decimal, like the data
    row['Operating Profit Margin'] = margin / 100
    row['Debt To Assets'] = debt / 100
    row['Cash Ratio'] = cash
    row['Asset Turnover'] = turnover
    row['Days Sales Outstanding'] = dso
    row = row[a['num_cols']].clip(a['low'], a['high'], axis=1)
    row[a['num_cols']] = a['scaler'].transform(row[a['num_cols']])
    p = a['model'].predict_proba(row[a['features']])[0, 1]

    st.metric('Chance of distress next year', f'{p:.0%}')
    if p >= a['cutoff']:
        st.error('High risk – review this company in detail')
    else:
        st.success('Low risk – no action needed')

# 4. Explanation text shown in the app
with st.expander('How does this model work?'):
    st.write('Logistic regression trained on about 14,000 company-years of NSE-listed companies (2012–2022). '
             '"Distress" means the company cannot cover its interest from operating profit, or its net worth '
             'turns negative. Test AUC 0.85. Higher return on assets and profit margin lower the risk; '
             'more debt and slow customer payments raise it. If the chance is 25% or more, we recommend a '
             'detailed review (best saving in our analysis). A screening tool, not investment advice.')

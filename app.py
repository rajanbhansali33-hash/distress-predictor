import io
import pickle
import pandas as pd
import streamlit as st

st.title('Company Financial Distress Predictor')
st.write("See how likely a company is to fall into financial distress **next year**.")

# 1. Load the saved model (made in step 9C)
with open('distress_model.pkl', 'rb') as f:
    a = pickle.load(f)

# The 6 inputs: column name shown to the user -> (column in the model, divide by)
INPUTS = {
    'ROA %':                ('Return On Assets', 100),
    'Operating margin %':   ('Operating Profit Margin', 100),
    'Debt to assets %':     ('Debt To Assets', 100),
    'Cash ratio':           ('Cash Ratio', 1),
    'Asset turnover':       ('Asset Turnover', 1),
    'DSO days':             ('Days Sales Outstanding', 1),
}


def prepare(values):
    """values: table with the 6 model columns in model units (decimals), blanks allowed."""
    rows = pd.DataFrame([a['medians']] * len(values))          # start every row with typical values
    for model_col, _ in INPUTS.values():
        given = pd.to_numeric(values[model_col], errors='coerce').reset_index(drop=True)
        rows[model_col] = given.fillna(rows[model_col])         # blank -> typical (median) value
    rows = rows[a['num_cols']].clip(a['low'], a['high'], axis=1)    # same capping as step 2c
    rows[a['num_cols']] = a['scaler'].transform(rows[a['num_cols']])  # same scaling as step 7
    return rows[a['features']]


def predict(values):
    return a['model'].predict_proba(prepare(values))[:, 1]


# ---- Explanation: how much each ratio pushes the risk up or down vs a typical NSE company
NICE = {'Return On Assets': ('return on assets', '%'), 'Operating Profit Margin': ('operating margin', '%'),
        'Debt To Assets': ('debt to assets', '%'), 'Cash Ratio': ('cash ratio', 'x'),
        'Asset Turnover': ('asset turnover', 'x'), 'Days Sales Outstanding': ('days sales outstanding', ' days')}
typical = prepare(pd.DataFrame([a['medians']])).iloc[0]       # the typical company, scaled
coef = pd.Series(a['model'].coef_[0], index=a['features'])


def show(model_col, v):
    unit = NICE[model_col][1]
    return f'{v * 100:.1f}%' if unit == '%' else f'{v:.2f}{unit}' if unit == 'x' else f'{v:.0f}{unit}'


def reasons(values):
    """For each row: (list of factors raising risk, list lowering risk), biggest first."""
    effect = (prepare(values) - typical) * coef                # + raises risk, - lowers it
    out = []
    for i in range(len(values)):
        up, down = [], []
        for col, e in effect.iloc[i].sort_values(key=abs, ascending=False).items():
            v = pd.to_numeric(values[col].iloc[i], errors='coerce')
            if pd.isna(v) or abs(e) < 0.05:                    # blank or close to typical: skip
                continue
            word = 'high' if v > a['medians'][col] else 'low'
            text = f"{word} {NICE[col][0]} ({show(col, v)} vs typical {show(col, a['medians'][col])})"
            (up if e > 0 else down).append(text)
        out.append((up[:3], down[:3]))
    return out


def sentence(name, p, up, down):
    """One-paragraph explanation: Company X is / is not at risk because ..."""
    if p >= a['cutoff']:
        head = f'**{name} is at HIGH risk of financial distress ({p:.0%})**'
        main, other = up, down
        because, but = 'mainly because of', 'Points in its favour'
    else:
        head = f'**{name} is NOT likely to be in financial distress ({p:.0%})**'
        main, other = down, up
        because, but = 'mainly because of', 'Points to watch'
    text = head + (f' {because} ' + '; '.join(main) + '.' if main else ' – its ratios are close to a typical NSE company.')
    if other:
        text += f' {but}: ' + '; '.join(other) + '.'
    return text


def read_sheet(df):
    """Accepts the app template (ROA % ...) or the original Kaggle/NSE file (Return On Assets ...).
    Returns: shown values (template units), model values (decimals), list of columns not found."""
    shown, model, absent = pd.DataFrame(index=df.index), pd.DataFrame(index=df.index), []
    for col, (model_col, divide) in INPUTS.items():
        if col in df.columns:                                  # template: % columns divided by 100
            v = pd.to_numeric(df[col], errors='coerce')
            shown[col], model[model_col] = v, v / divide
        elif model_col in df.columns:                          # Kaggle file: already decimals
            v = pd.to_numeric(df[model_col], errors='coerce')
            shown[col], model[model_col] = v * divide, v
        else:
            absent.append(col)
            shown[col], model[model_col] = float('nan'), float('nan')
    return shown, model, absent


one, many = st.tabs(['One company', 'Upload many companies (Excel / CSV)'])

# ---------------- Tab 1: type in one company
with one:
    name = st.text_input('Company name', 'Company X')
    col1, col2 = st.columns(2)
    with col1:
        roa = st.number_input('Return on assets (%)', -50.0, 50.0, 4.0, help='Net profit ÷ total assets')
        margin = st.number_input('Operating profit margin (%)', -100.0, 100.0, 8.0, help='Operating profit ÷ revenue')
        debt = st.number_input('Debt to assets (%)', 0.0, 100.0, 23.0, help='Total debt ÷ total assets')
    with col2:
        cash = st.number_input('Cash ratio (x)', 0.0, 5.0, 0.06, step=0.01, help='Cash ÷ current liabilities')
        turnover = st.number_input('Asset turnover (x)', 0.0, 5.0, 0.8, step=0.1, help='Revenue ÷ total assets')
        dso = st.number_input('Days sales outstanding (days)', 0.0, 500.0, 59.0,
                              help='Average credit period: how many days customers take to pay')

    if st.button('Predict distress'):
        typed = pd.DataFrame([[roa, margin, debt, cash, turnover, dso]], columns=list(INPUTS))
        model_vals = read_sheet(typed)[1]
        p = predict(model_vals)[0]
        up, down = reasons(model_vals)[0]
        st.subheader(name or 'Company X')
        st.metric('Chance of distress next year', f'{p:.0%}')
        if p >= a['cutoff']:
            st.error('High risk – review this company in detail')
        else:
            st.success('Low risk – no action needed')
        st.markdown('#### Why?')
        st.markdown(sentence(name or 'Company X', p, up, down))

# ---------------- Tab 2: upload a sheet of many companies
with many:
    st.write('**Step 1.** Download the template, fill one row per company and save it.')
    template = pd.DataFrame({'Company': ['Example Strong Ltd', 'Example Weak Ltd'],
                             'ROA %': [12, -5], 'Operating margin %': [20, -10],
                             'Debt to assets %': [10, 60], 'Cash ratio': [0.5, 0.01],
                             'Asset turnover': [1.2, 0.3], 'DSO days': [45, 200]})
    buf = io.BytesIO()
    template.to_excel(buf, index=False)
    st.download_button('Download Excel template', buf.getvalue(), 'distress_template.xlsx')
    st.caption("Leave a cell blank if you don't know that ratio – the app uses a typical NSE value instead. "
               "The original Kaggle NSE ratios file also works.")

    st.write('**Step 2.** Upload your filled sheet.')
    file = st.file_uploader('Excel (.xlsx) or CSV file', type=['xlsx', 'csv'])

    if file is not None:
        df = pd.read_csv(file) if file.name.lower().endswith('.csv') else pd.read_excel(file)
        df.columns = [str(c).strip() for c in df.columns]
        df = df.dropna(how='all').reset_index(drop=True)

        shown, model, absent = read_sheet(df)
        if len(absent) == len(INPUTS):
            st.error('None of the ratio columns were found. Please use the template column names.')
            st.stop()
        if absent:
            st.warning(f'Columns not found, typical values used for all rows: {", ".join(absent)}')

        if 'Company' in df.columns:
            names = df['Company']
        elif 'Stock' in df.columns:                            # Kaggle file uses "Stock"
            names = df['Stock']
        else:
            names = pd.Series([f'Company {i + 1}' for i in range(len(df))])
        missing = shown.isna().sum(axis=1)
        prob = predict(model)
        why = reasons(model)

        result = pd.DataFrame({'Company': names.values})
        if 'Year' in df.columns:
            result['Year'] = df['Year'].values
        result[list(INPUTS)] = shown.round(2).values
        result['Ratios missing'] = missing.values
        result['Chance of distress'] = [f'{p:.0%}' for p in prob]
        result['Action'] = ['REVIEW – high risk' if p >= a['cutoff'] else 'No action' for p in prob]
        result['Note'] = ['Low reliability – 3+ ratios missing' if m >= 3
                          else 'Some ratios missing – typical values used' if m > 0 else ''
                          for m in missing]
        result['Reason'] = [sentence(n, p, u, d).replace('**', '')
                            for n, p, (u, d) in zip(names.values, prob, why)]

        c1, c2 = st.columns(2)
        c1.metric('Companies checked', len(result))
        c2.metric('Need review', int((prob >= a['cutoff']).sum()))
        st.dataframe(result, hide_index=True, use_container_width=True,
                     column_config={'Reason': st.column_config.TextColumn(width='large')})

        st.markdown('#### Explanation for each company')
        for n, p, text in list(zip(names.values, prob, result['Reason']))[:200]:
            (st.error if p >= a['cutoff'] else st.success)(text)
        if len(result) > 200:
            st.caption(f'Showing the first 200 of {len(result)}. All reasons are in the "Reason" column '
                       'and in the downloaded Excel.')

        out = io.BytesIO()
        result.to_excel(out, index=False)
        st.download_button('Download results (Excel)', out.getvalue(), 'distress_results.xlsx')

# 4. Explanation text shown in the app
with st.expander('How does this model work?'):
    st.write('Logistic regression trained on about 14,000 company-years of NSE-listed companies (2012–2022). '
             '"Distress" means the company cannot cover its interest from operating profit, or its net worth '
             'turns negative. Test AUC 0.85. Higher return on assets and profit margin lower the risk; '
             'more debt and slow customer payments raise it. If the chance is 25% or more, we recommend a '
             'detailed review (best saving in our analysis). Missing ratios are filled with the typical '
             '(median) NSE value, so results with many blanks are less reliable. '
             'A screening tool, not investment advice.')

import streamlit as st
import pandas as pd
import numpy as np
import pickle, json, os, glob, gc
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ── Limit XGBoost memory usage ─────────────────────────────────────────────────
os.environ['OMP_NUM_THREADS'] = '2'  # Limit OpenMP threads to reduce memory
os.environ['XGBoost_NUM_THREADS'] = '2'  # Limit XGBoost threads
os.environ['CUDA_VISIBLE_DEVICES'] = ''  # Force CPU-only for XGBoost inference

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RE Investment Advisor",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Global dark CSS ────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Outfit:wght@300;400;500;600;700&display=swap');
:root {
    --bg:#0c0f14; --surface:#131820; --card:#1a2030; --border:#252d3d;
    --accent:#00d4aa; --accent2:#3b82f6; --text:#e2e8f0; --muted:#64748b;
    --good:#10b981; --bad:#f43f5e;
}
html,body,[class*="css"],.stApp{background-color:var(--bg)!important;color:var(--text)!important;font-family:'Outfit',sans-serif!important;}
[data-testid="stSidebar"]{background:var(--surface)!important;border-right:1px solid var(--border)!important;}
[data-testid="stSidebar"] *{color:var(--text)!important;}
h1,h2,h3,h4{font-family:'Bebas Neue',sans-serif!important;letter-spacing:.04em;color:var(--text)!important;}
.stSelectbox>div>div,.stNumberInput>div>div>input,.stTextInput>div>div>input{background:var(--card)!important;color:var(--text)!important;border-color:var(--border)!important;}
[data-baseweb="select"]{background:var(--card)!important;}
[data-baseweb="select"] *{color:var(--text)!important;background:var(--card)!important;}
[data-baseweb="select"] > div > div:first-child{color:var(--text)!important;}
[aria-selected="true"]{color:var(--text)!important;}
[data-baseweb="select"] input{color:var(--text)!important;}
[data-baseweb="popover"],[data-baseweb="menu"]{background:var(--card)!important;}
[data-baseweb="option"]:hover{background:var(--border)!important;}
[data-baseweb="tab-list"]{background:var(--surface)!important;border-bottom:1px solid var(--border)!important;}
[data-baseweb="tab"]{color:var(--muted)!important;font-family:'Outfit',sans-serif!important;}
[aria-selected="true"][data-baseweb="tab"]{color:var(--accent)!important;border-bottom:2px solid var(--accent)!important;}
[data-testid="stMetric"]{background:var(--card)!important;border:1px solid var(--border)!important;border-radius:12px;padding:16px!important;}
[data-testid="stMetricLabel"]{color:var(--muted)!important;}
[data-testid="stMetricValue"]{color:var(--text)!important;}
.stButton>button{background:linear-gradient(135deg,var(--accent),var(--accent2))!important;color:#000!important;font-family:'Bebas Neue',sans-serif!important;font-size:18px!important;letter-spacing:.06em!important;border:none!important;border-radius:10px!important;padding:14px 32px!important;width:100%!important;}
.stButton>button:hover{opacity:.85!important;}
.page-header{padding:28px 0 8px;border-bottom:1px solid var(--border);margin-bottom:28px;}
.page-header h1{font-family:'Bebas Neue',sans-serif!important;font-size:48px!important;letter-spacing:.06em;margin:0;background:linear-gradient(90deg,var(--accent),var(--accent2));-webkit-background-clip:text;-webkit-text-fill-color:transparent;}
.page-header p{color:var(--muted);font-size:15px;margin:6px 0 0;}
.card{background:var(--card);border:1px solid var(--border);border-radius:16px;padding:24px 28px;margin-bottom:20px;}
.card-title{font-family:'Bebas Neue',sans-serif;font-size:18px;letter-spacing:.06em;color:var(--accent);margin:0 0 16px;padding-bottom:10px;border-bottom:1px solid var(--border);}
.stat-card{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:20px;text-align:center;}
.stat-val{font-family:'Bebas Neue',sans-serif;font-size:40px;color:var(--accent);line-height:1;}
.stat-lbl{color:var(--muted);font-size:13px;margin-top:4px;}
.result-good{background:linear-gradient(135deg,#052e1a,#0a4828);border:1px solid #10b981;border-radius:18px;padding:32px;text-align:center;height:100%;box-sizing:border-box;}
.result-bad{background:linear-gradient(135deg,#1f0a10,#3b0f1c);border:1px solid #f43f5e;border-radius:18px;padding:32px;text-align:center;height:100%;box-sizing:border-box;}
.result-label{font-family:'Bebas Neue',sans-serif;font-size:34px;letter-spacing:.06em;margin:0 0 8px;}
.conf-track{background:#1e2a3a;border-radius:999px;height:10px;margin:14px 0 8px;overflow:hidden;}
.conf-fill-good{height:10px;border-radius:999px;background:#10b981;}
.conf-fill-bad{height:10px;border-radius:999px;background:#f43f5e;}
.price-card{background:linear-gradient(135deg,#0d1a2e,#0a1a30);border:1px solid var(--accent2);border-radius:18px;padding:32px;height:100%;box-sizing:border-box;}
.price-label{font-family:'Bebas Neue',sans-serif;font-size:20px;letter-spacing:.05em;color:var(--accent2);margin:0 0 12px;}
.price-value{font-family:'Bebas Neue',sans-serif;font-size:52px;letter-spacing:.04em;color:var(--text);line-height:1;margin:0;}
.price-sub{color:var(--muted);font-size:14px;margin-top:8px;}
.gain-text{font-size:22px;font-weight:700;margin-top:14px;}
.results-wrapper{display:grid;grid-template-columns:1fr 1fr;gap:24px;margin-top:24px;align-items:stretch;}
</style>
""", unsafe_allow_html=True)

# ── Matplotlib — all text explicitly white ─────────────────────────────────────
DARK_BG = "#131820"
CARD_BG = "#1a2030"
TEXT_C  = "#e2e8f0"
MUTED_C = "#94a3b8"
ACCENT  = "#00d4aa"
PALETTE = ["#00d4aa","#3b82f6","#f59e0b","#f43f5e","#a78bfa","#34d399","#60a5fa","#fb923c"]

@st.cache_resource
def _init_mpl():
    mpl.rcParams.update({
        "figure.facecolor": DARK_BG,  "axes.facecolor":   CARD_BG,
        "axes.edgecolor":   "#3a4a5e","axes.labelcolor":  TEXT_C,
        "axes.titlecolor":  TEXT_C,   "xtick.color":      TEXT_C,
        "ytick.color":      TEXT_C,   "xtick.labelcolor": TEXT_C,
        "ytick.labelcolor": TEXT_C,   "text.color":       TEXT_C,
        "grid.color":       "#1e2a3a","grid.linewidth":   0.5,
        "figure.dpi":       80,       "font.family":      "sans-serif",
        "legend.facecolor": CARD_BG,  "legend.edgecolor": "#3a4a5e",
        "legend.labelcolor":TEXT_C,
    })
    sns.set_theme(style="darkgrid", rc={
        "axes.facecolor":  CARD_BG,  "figure.facecolor": DARK_BG,
        "text.color":      TEXT_C,   "axes.labelcolor":  TEXT_C,
        "xtick.color":     TEXT_C,   "ytick.color":      TEXT_C,
    })
_init_mpl()

def whiten_ax(ax):
    ax.tick_params(colors=TEXT_C, labelcolor=TEXT_C)
    ax.xaxis.label.set_color(TEXT_C)
    ax.yaxis.label.set_color(TEXT_C)
    ax.title.set_color(TEXT_C)
    for spine in ax.spines.values():
        spine.set_edgecolor("#3a4a5e")
    return ax

def fig2st(fig):
    st.pyplot(fig)
    plt.close(fig)
    plt.close('all')  # safety net - ensure no figures leak

# ── State → Cities mapping ─────────────────────────────────────────────────────
STATE_CITIES = {
    'Andhra Pradesh':  ['Vijayawada','Vishakhapatnam','Warangal'],
    'Assam':           ['Guwahati','Silchar'],
    'Bihar':           ['Patna','Gaya'],
    'Chhattisgarh':    ['Raipur','Bilaspur'],
    'Delhi':           ['Dwarka','New Delhi'],
    'Gujarat':         ['Ahmedabad','Surat'],
    'Haryana':         ['Faridabad','Gurgaon'],
    'Jharkhand':       ['Jamshedpur','Ranchi'],
    'Karnataka':       ['Bangalore','Mangalore','Mysore'],
    'Kerala':          ['Kochi','Trivandrum'],
    'Madhya Pradesh':  ['Bhopal','Indore'],
    'Maharashtra':     ['Mumbai','Nagpur','Pune'],
    'Odisha':          ['Bhubaneswar','Cuttack'],
    'Punjab':          ['Amritsar','Ludhiana'],
    'Rajasthan':       ['Jaipur','Jodhpur'],
    'Tamil Nadu':      ['Chennai','Coimbatore'],
    'Telangana':       ['Hyderabad'],
    'Uttar Pradesh':   ['Lucknow','Noida'],
    'Uttarakhand':     ['Dehradun','Haridwar'],
    'West Bengal':     ['Durgapur','Kolkata'],
}
ALL_CITIES = sorted([c for cities in STATE_CITIES.values() for c in cities])
STATES           = sorted(STATE_CITIES.keys())
PROPERTY_TYPES   = ['Apartment','Independent House','Villa']
FURNISHED_STATUS = ['Furnished','Semi-furnished','Unfurnished']
FACING           = ['East','North','South','West']
OWNER_TYPES      = ['Broker','Builder','Owner']
AVAILABILITY     = ['Ready_to_Move','Under_Construction']
SECURITY         = ['No','Yes']
TRANSPORT        = ['High','Low','Medium']

# ── Artifact loader ────────────────────────────────────────────────────────────
APP_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_artifacts():
    meta_path = os.path.join(APP_DIR, 'model_meta.json')
    if not os.path.exists(meta_path):
        return None, None, None, None, None
    with open(meta_path) as f:
        meta = json.load(f)

    def resolve(path, pattern):
        if os.path.exists(path): return path
        p2 = os.path.join(APP_DIR, path)
        if os.path.exists(p2): return p2
        # try just the filename in APP_DIR
        basename = os.path.basename(path)
        p3 = os.path.join(APP_DIR, basename)
        if os.path.exists(p3): return p3
        m = glob.glob(os.path.join(APP_DIR, pattern))
        return m[0] if m else None

    clf_path = resolve(meta['best_clf_path'], '*_classification.pkl')
    reg_path = resolve(meta['best_reg_path'], '*_regression.pkl')

    # ── FIX: glob fallback so any classification/regression pkl is found ────────
    if not clf_path:
        m = glob.glob(os.path.join(APP_DIR, '*classification*.pkl'))
        clf_path = m[0] if m else None
    if not reg_path:
        m = glob.glob(os.path.join(APP_DIR, '*regression*.pkl'))
        reg_path = m[0] if m else None

    if not clf_path or not reg_path:
        return None, None, None, None, None

    try:
        with open(clf_path,'rb') as f: clf = pickle.load(f)
        with open(reg_path,'rb') as f: reg = pickle.load(f)
        # ── FIX: Force CPU predictor for GPU-trained XGBoost models ──────────────
        try:
            import xgboost as xgb
            if hasattr(clf, 'set_params') and isinstance(clf, xgb.XGBClassifier):
                clf.set_params(device='cpu', predictor='cpu_predictor', tree_method='hist')
            if hasattr(reg, 'set_params') and isinstance(reg, xgb.XGBRegressor):
                reg.set_params(device='cpu', predictor='cpu_predictor', tree_method='hist')
        except Exception as xe:
            print(f"[WARN] XGBoost CPU override failed (non-fatal): {xe}")
        sc_path = os.path.join(APP_DIR,'scaler.pkl')
        le_path = os.path.join(APP_DIR,'label_encoders.pkl')
        if not os.path.exists(sc_path) or not os.path.exists(le_path):
            return None, None, None, None, None
        with open(sc_path,'rb') as f: sc = pickle.load(f)
        with open(le_path,'rb') as f: le = pickle.load(f)
    except Exception as e:
        st.error(f"❌ Model load error: {e}")
        return None, None, None, None, None

    return clf, reg, sc, le, meta

clf_model, reg_model, scaler, label_encoders, meta = load_artifacts()
OK = all(x is not None for x in [clf_model, reg_model, scaler, label_encoders, meta])

@st.cache_data(show_spinner=False)
def load_data():
    for path in [
        os.path.join(APP_DIR,'..','data','india_housing_prices.csv'),
        os.path.join(APP_DIR,'india_housing_prices.csv'),
    ]:
        if os.path.exists(path):
            return pd.read_csv(path)
    return None

# ── FIX: Do NOT call load_data() unconditionally at top level.
# raw_df is loaded lazily inside each page block that needs it.
raw_df = None

# ── Session state ──────────────────────────────────────────────────────────────
if 'pred_result' not in st.session_state:
    st.session_state.pred_result = None
if 'pred_error' not in st.session_state:
    st.session_state.pred_error = None
if 'skip_eda_load' not in st.session_state:
    st.session_state.skip_eda_load = False
if 'rerun_count' not in st.session_state:
    st.session_state.rerun_count = 0

# Track reruns for debugging
st.session_state.rerun_count += 1
print(f"[SYSTEM] Script execution #{st.session_state.rerun_count} started")

# ── Sidebar ────────────────────────────────────────────────────────────────────
print(f"[SIDEBAR] Building sidebar...")
with st.sidebar:
    st.markdown("## 🏙️ RE Advisor")
    st.markdown("---")
    page = st.radio("Navigation", [
        "🏠  Home",
        "📊  EDA & Analysis",
        "🤖  Predict Investment",
        "📈  Model Performance",
    ], label_visibility="collapsed")
    print(f"[SIDEBAR] Current page: {page}")
    st.markdown("---")
    if OK:
        st.success("✅ Models ready")
        st.caption(f"Classifier → **{meta['best_clf_name']}**")
        st.caption(f"Regressor  → **{meta['best_reg_name']}**")
    else:
        st.error("⚠️ Run notebook first")
        # Debug info to help diagnose which file is missing
        meta_path = os.path.join(APP_DIR, 'model_meta.json')
        st.caption(f"model_meta.json: {'✅' if os.path.exists(meta_path) else '❌ missing'}")
        clf_files = glob.glob(os.path.join(APP_DIR, '*classification*.pkl'))
        reg_files = glob.glob(os.path.join(APP_DIR, '*regression*.pkl'))
        st.caption(f"clf pkl: {'✅ ' + os.path.basename(clf_files[0]) if clf_files else '❌ missing'}")
        st.caption(f"reg pkl: {'✅ ' + os.path.basename(reg_files[0]) if reg_files else '❌ missing'}")
        st.caption(f"scaler.pkl: {'✅' if os.path.exists(os.path.join(APP_DIR,'scaler.pkl')) else '❌ missing'}")
        st.caption(f"label_encoders.pkl: {'✅' if os.path.exists(os.path.join(APP_DIR,'label_encoders.pkl')) else '❌ missing'}")

# ══════════════════════════════════════════════════════════════════════════════
# HOME
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠  Home":
    print(f"[PAGE] HOME page starting (rerun #{st.session_state.rerun_count})")
    st.markdown("""<div class="page-header">
        <h1>Real Estate Investment Advisor</h1>
        <p>ML-powered property profitability & 5-year price forecasting for the Indian market</p>
    </div>""", unsafe_allow_html=True)

    c1,c2,c3,c4 = st.columns(4)
    for col,(icon,lbl,val) in zip([c1,c2,c3,c4],[
        ("📊","EDA Questions","20"),("🤖","ML Models","10"),
        ("🏙️","Cities","42"),("📍","States","20")
    ]):
        with col:
            st.markdown(f"""<div class="stat-card">
                <div style="font-size:26px">{icon}</div>
                <div class="stat-val">{val}</div>
                <div class="stat-lbl">{lbl}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("""<div class="card"><div class="card-title">WHAT THIS DOES</div>
            <p style="color:#94a3b8;line-height:1.9">
            <b style="color:#e2e8f0">Classification</b> — Predicts if a property is a
            <span style="color:#10b981">Good Investment</span> using models ranked by F1 score.<br><br>
            <b style="color:#e2e8f0">Regression</b> — Estimates the
            <span style="color:#3b82f6">price after 5 years</span> in ₹ Lakhs using the
            lowest-RMSE regressor.<br><br>
            Both predictions come with confidence scores and feature importance breakdowns.
            </p></div>""", unsafe_allow_html=True)
    with col_r:
        st.markdown("""<div class="card"><div class="card-title">MODELS TRAINED</div>
            <p style="color:#94a3b8;line-height:2">
            Logistic Regression &nbsp;·&nbsp; Decision Tree<br>
            Random Forest &nbsp;·&nbsp; Gradient Boosting &nbsp;·&nbsp; XGBoost<br><br>
            <b style="color:#e2e8f0">Features:</b> Location, property specs,
            neighbourhood quality, age, amenities, transport, furnishing & more.<br><br>
            <b style="color:#e2e8f0">Dataset:</b> India Housing Prices — 20 states, 42 cities
            </p></div>""", unsafe_allow_html=True)

    _home_df = load_data()
    if _home_df is not None:
        st.markdown("""<div class="card"><div class="card-title">DATASET PREVIEW</div></div>""",
                    unsafe_allow_html=True)
        m1,m2,m3,m4 = st.columns(4)
        m1.metric("Total Records", f"{len(_home_df):,}")
        m2.metric("Features", _home_df.shape[1])
        m3.metric("States", _home_df['State'].nunique())
        m4.metric("Cities", _home_df['City'].nunique())
        st.dataframe(_home_df.head(8), width='stretch')
        del _home_df

# ══════════════════════════════════════════════════════════════════════════════
# EDA
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊  EDA & Analysis":
    st.markdown("""<div class="page-header">
        <h1>EDA & Analysis</h1>
        <p>20 analytical questions across price, location, amenities & investment patterns</p>
    </div>""", unsafe_allow_html=True)

    # ── FIX: Only load dataset if this is the actual EDA page, not during result display rerun
    st.session_state.skip_eda_load = False
    raw_df = load_data()
    if raw_df is None:
        st.error("Dataset not found."); st.stop()

    st.markdown('<div class="card"><div class="card-title">🔍 FILTER DATASET</div>',
                unsafe_allow_html=True)
    f1,f2,f3 = st.columns(3)
    with f1:
        sel_state = st.selectbox("State", ['All']+STATES, key="eda_state")
    with f2:
        city_opts = ['All'] + (sorted(STATE_CITIES.get(sel_state,ALL_CITIES))
                               if sel_state != 'All' else ALL_CITIES)
        sel_city = st.selectbox("City", city_opts, key="eda_city")
    with f3:
        sel_type = st.selectbox("Property Type", ['All']+PROPERTY_TYPES, key="eda_type")

    f4,f5 = st.columns(2)
    with f4:
        mn = float(raw_df['Price_in_Lakhs'].min())
        mx = float(raw_df['Price_in_Lakhs'].max())
        price_range = st.slider("Price Range (₹ Lakhs)", mn, mx, (mn,mx), key="eda_price")
    with f5:
        bhk_vals = sorted(list(set(int(x) for x in raw_df['BHK'].dropna().tolist())))
        sel_bhk  = st.multiselect("BHK", options=bhk_vals, default=bhk_vals, key="eda_bhk")
    st.markdown('</div>', unsafe_allow_html=True)

    df = raw_df.copy()
    df['BHK'] = pd.to_numeric(df['BHK'], errors='coerce').dropna().astype(int)
    if sel_state != 'All': df = df[df['State']==sel_state]
    if sel_city  != 'All': df = df[df['City']==sel_city]
    if sel_type  != 'All': df = df[df['Property_Type']==sel_type]
    df = df[(df['Price_in_Lakhs']>=price_range[0])&(df['Price_in_Lakhs']<=price_range[1])]
    if sel_bhk:
        df = df[df['BHK'].isin([int(x) for x in sel_bhk])]

    st.info(f"**{len(df):,}** properties match your filters")
    if len(df)==0: st.warning("No data matches. Please broaden your filters."); st.stop()
    if len(df)<5:  st.warning(f"Only {len(df)} rows — need ≥5 for charts."); st.stop()

    df['Price_per_SqFt']  = (df['Price_in_Lakhs']/df['Size_in_SqFt']).replace([np.inf,-np.inf],np.nan)
    df['Age_of_Property'] = (2025-df['Year_Built']).clip(lower=0)

    t1,t2,t3,t4 = st.tabs(["💰 Price & Size (Q1–5)","📍 Location (Q6–10)",
                             "🔗 Correlations (Q11–15)","🏡 Investment (Q16–20)"])

    # ── Q1–5 ──────────────────────────────────────────────────────────────────
    with t1:
        r1,r2 = st.columns(2)
        with r1:
            st.markdown("**Q1 — Distribution of Property Prices**")
            vals = df['Price_in_Lakhs'].dropna()
            fig,ax = plt.subplots(figsize=(6,3.5))
            c,b = np.histogram(vals, bins=min(30,len(vals)))
            ax.bar(b[:-1],c,width=np.diff(b),color=ACCENT,edgecolor=DARK_BG,lw=0.5)
            ax.set_xlabel('Price (₹ Lakhs)'); ax.set_ylabel('Count')
            whiten_ax(ax); fig2st(fig)
        with r2:
            st.markdown("**Q2 — Distribution of Property Sizes**")
            vals = df['Size_in_SqFt'].dropna()
            fig,ax = plt.subplots(figsize=(6,3.5))
            c,b = np.histogram(vals, bins=min(30,len(vals)))
            ax.bar(b[:-1],c,width=np.diff(b),color=PALETTE[1],edgecolor=DARK_BG,lw=0.5)
            ax.set_xlabel('Size (SqFt)'); ax.set_ylabel('Count')
            whiten_ax(ax); fig2st(fig)

        r3,r4 = st.columns(2)
        with r3:
            st.markdown("**Q3 — Price per SqFt by Property Type**")
            grp = df.groupby('Property_Type')['Price_per_SqFt'].mean().dropna().sort_values(ascending=False)
            if len(grp):
                fig,ax = plt.subplots(figsize=(6,3.5))
                ax.bar(grp.index,grp.values,color=PALETTE[:len(grp)],edgecolor=DARK_BG)
                ax.set_xlabel('Property Type'); ax.set_ylabel('Avg ₹/SqFt')
                whiten_ax(ax); fig2st(fig)
        with r4:
            st.markdown("**Q4 — Property Size vs Price**")
            fig,ax = plt.subplots(figsize=(6,3.5))
            ax.scatter(df['Size_in_SqFt'],df['Price_in_Lakhs'],alpha=0.25,s=8,color=ACCENT,edgecolors='none')
            ax.set_xlabel('Size (SqFt)'); ax.set_ylabel('Price (₹ Lakhs)')
            whiten_ax(ax); fig2st(fig)

        st.markdown("**Q5 — Price per SqFt Outlier Detection**")
        psf = df['Price_per_SqFt'].dropna()
        if len(psf)>=10:
            tmp = df.copy(); tmp['PSF_Bin'] = pd.cut(psf, bins=min(10,psf.nunique()))
            bc = tmp['PSF_Bin'].value_counts().sort_index().dropna()
            fig,ax = plt.subplots(figsize=(11,3))
            ax.bar(range(len(bc)),bc.values,color=PALETTE[3],edgecolor=DARK_BG,lw=0.5)
            ax.set_xticks(range(len(bc)))
            ax.set_xticklabels([str(b) for b in bc.index],rotation=40,ha='right',fontsize=7)
            ax.set_ylabel('Count'); whiten_ax(ax); fig2st(fig)
        else:
            st.info("Not enough data for outlier chart.")

    # ── Q6–10 ─────────────────────────────────────────────────────────────────
    with t2:
        st.markdown("**Q6 — Avg Price per SqFt by State**")
        sp = df.groupby('State')['Price_per_SqFt'].mean().dropna().sort_values()
        if len(sp):
            fig,ax = plt.subplots(figsize=(10,max(3,len(sp)*0.4)))
            ax.barh(sp.index,sp.values,color=ACCENT,edgecolor=DARK_BG)
            ax.set_xlabel('Avg ₹/SqFt'); whiten_ax(ax); fig2st(fig)

        r1,r2 = st.columns(2)
        with r1:
            st.markdown("**Q7 — Avg Price by City (Top 15)**")
            cp = df.groupby('City')['Price_in_Lakhs'].mean().dropna().sort_values(ascending=False).head(15)
            if len(cp):
                fig,ax = plt.subplots(figsize=(6,max(3,len(cp)*0.35)))
                ax.barh(cp.index[::-1],cp.values[::-1],color=PALETTE[1],edgecolor=DARK_BG)
                ax.set_xlabel('Avg Price (₹ Lakhs)'); whiten_ax(ax); fig2st(fig)
        with r2:
            st.markdown("**Q8 — Median Age by Locality (Top 15)**")
            if 'Locality' in df.columns:
                la = df.groupby('Locality')['Age_of_Property'].median().dropna().sort_values(ascending=False).head(15)
                if len(la):
                    fig,ax = plt.subplots(figsize=(6,max(3,len(la)*0.35)))
                    ax.barh(la.index[::-1],la.values[::-1],color=PALETTE[2],edgecolor=DARK_BG)
                    ax.set_xlabel('Median Age (Years)'); whiten_ax(ax); fig2st(fig)

        st.markdown("**Q9 — BHK Distribution across Top 8 Cities**")
        top8 = df['City'].value_counts().head(8).index.tolist()
        if len(top8)>=2:
            bc2 = df[df['City'].isin(top8)].groupby(['City','BHK']).size().unstack(fill_value=0)
            if bc2.shape[0]>=2:
                fig,ax = plt.subplots(figsize=(12,4))
                bc2.plot(kind='bar',ax=ax,color=PALETTE[:len(bc2.columns)],edgecolor=DARK_BG,lw=0.4)
                ax.set_xlabel('City'); ax.set_ylabel('Count')
                plt.xticks(rotation=30,ha='right')
                ax.legend(title='BHK',bbox_to_anchor=(1.01,1))
                whiten_ax(ax); fig2st(fig)
            else: st.info("Not enough cities for this chart.")
        else: st.info("Need at least 2 cities.")

        st.markdown("**Q10 — Price Trends: Top 5 Most Expensive Localities**")
        if 'Locality' in df.columns:
            top5 = df.groupby('Locality')['Price_in_Lakhs'].mean().dropna().sort_values(ascending=False).head(5).index
            trend = df[df['Locality'].isin(top5)].groupby(['Year_Built','Locality'])['Price_in_Lakhs'].mean().reset_index()
            if len(trend):
                fig,ax = plt.subplots(figsize=(10,4))
                for i,loc in enumerate(top5):
                    sub = trend[trend['Locality']==loc]
                    if len(sub): ax.plot(sub['Year_Built'],sub['Price_in_Lakhs'],marker='o',color=PALETTE[i%len(PALETTE)],label=loc,lw=2)
                ax.set_xlabel('Year Built'); ax.set_ylabel('Avg Price (₹ Lakhs)')
                ax.legend(bbox_to_anchor=(1.01,1)); whiten_ax(ax); fig2st(fig)

    # ── Q11–15 ────────────────────────────────────────────────────────────────
    with t3:
        st.markdown("**Q11 — Numeric Feature Correlation Heatmap**")
        nh = [c for c in ['Price_in_Lakhs','Size_in_SqFt','Price_per_SqFt','BHK',
                           'Age_of_Property','Nearby_Schools','Nearby_Hospitals',
                           'Parking_Space','Floor_No','Total_Floors'] if c in df.columns]
        cd_corr = df[nh].apply(pd.to_numeric,errors='coerce').dropna(axis=1,how='all')
        if cd_corr.shape[1]>=2 and len(cd_corr)>=5:
            fig,ax = plt.subplots(figsize=(11,7))
            sns.heatmap(cd_corr.corr(),annot=True,fmt='.2f',cmap='coolwarm',
                        ax=ax,linewidths=0.4,annot_kws={'size':7,'color':TEXT_C},linecolor=DARK_BG)
            ax.set_xticklabels(ax.get_xticklabels(),color=TEXT_C,rotation=30,ha='right')
            ax.set_yticklabels(ax.get_yticklabels(),color=TEXT_C,rotation=0)
            whiten_ax(ax); fig2st(fig)
        else: st.info("Not enough numeric data.")

        r1,r2 = st.columns(2)
        with r1:
            st.markdown("**Q12 — Nearby Schools vs Price/SqFt**")
            g = df.groupby('Nearby_Schools')['Price_per_SqFt'].mean().dropna()
            if len(g):
                fig,ax = plt.subplots(figsize=(6,3.5))
                ax.bar(g.index.astype(str),g.values,color=PALETTE[4],edgecolor=DARK_BG)
                ax.set_xlabel('Nearby Schools'); ax.set_ylabel('Avg ₹/SqFt')
                whiten_ax(ax); fig2st(fig)
        with r2:
            st.markdown("**Q13 — Nearby Hospitals vs Price/SqFt**")
            g = df.groupby('Nearby_Hospitals')['Price_per_SqFt'].mean().dropna()
            if len(g):
                fig,ax = plt.subplots(figsize=(6,3.5))
                ax.bar(g.index.astype(str),g.values,color=PALETTE[3],edgecolor=DARK_BG)
                ax.set_xlabel('Nearby Hospitals'); ax.set_ylabel('Avg ₹/SqFt')
                whiten_ax(ax); fig2st(fig)

        r3,r4 = st.columns(2)
        with r3:
            st.markdown("**Q14 — Avg Price by Furnished Status**")
            g = df.groupby('Furnished_Status')['Price_in_Lakhs'].mean().dropna().sort_values(ascending=False)
            if len(g):
                fig,ax = plt.subplots(figsize=(6,3.5))
                ax.bar(g.index,g.values,color=PALETTE[:len(g)],edgecolor=DARK_BG)
                ax.set_xlabel('Furnished Status'); ax.set_ylabel('Avg Price (₹ Lakhs)')
                whiten_ax(ax); fig2st(fig)
        with r4:
            st.markdown("**Q15 — Price/SqFt by Facing Direction**")
            g = df.groupby('Facing')['Price_per_SqFt'].mean().dropna().sort_values(ascending=False)
            if len(g):
                fig,ax = plt.subplots(figsize=(6,3.5))
                ax.bar(g.index,g.values,color=PALETTE[:len(g)],edgecolor=DARK_BG)
                ax.set_xlabel('Facing Direction'); ax.set_ylabel('Avg ₹/SqFt')
                whiten_ax(ax); fig2st(fig)

    # ── Q16–20 ────────────────────────────────────────────────────────────────
    with t4:
        r1,r2 = st.columns(2)
        with r1:
            st.markdown("**Q16 — Properties by Owner Type**")
            g = df['Owner_Type'].value_counts()
            if len(g):
                fig,ax = plt.subplots(figsize=(5,4))
                wedges,texts,auts = ax.pie(g.values,labels=g.index,autopct='%1.1f%%',
                    colors=PALETTE[:len(g)],startangle=140,
                    wedgeprops={'edgecolor':DARK_BG,'linewidth':2})
                for t in texts: t.set_color(TEXT_C)
                for a in auts: a.set_color(DARK_BG); a.set_fontweight('bold')
                fig2st(fig)
        with r2:
            st.markdown("**Q17 — Properties by Availability Status**")
            g = df['Availability_Status'].value_counts()
            if len(g):
                fig,ax = plt.subplots(figsize=(5,4))
                wedges,texts,auts = ax.pie(g.values,labels=g.index,autopct='%1.1f%%',
                    colors=[ACCENT,PALETTE[3]],startangle=140,
                    wedgeprops={'edgecolor':DARK_BG,'linewidth':2})
                for t in texts: t.set_color(TEXT_C)
                for a in auts: a.set_color(DARK_BG); a.set_fontweight('bold')
                fig2st(fig)

        r3,r4 = st.columns(2)
        with r3:
            st.markdown("**Q18 — Avg Price by Parking Spaces**")
            g = df.groupby('Parking_Space')['Price_in_Lakhs'].mean().dropna().sort_index()
            if len(g):
                fig,ax = plt.subplots(figsize=(6,3.5))
                ax.bar(g.index.astype(str),g.values,color=PALETTE[5],edgecolor=DARK_BG)
                ax.set_xlabel('Parking Spaces'); ax.set_ylabel('Avg Price (₹ Lakhs)')
                whiten_ax(ax); fig2st(fig)
        with r4:
            st.markdown("**Q20 — Public Transport vs Price/SqFt**")
            g = df.groupby('Public_Transport_Accessibility')['Price_per_SqFt'].mean().dropna().sort_values(ascending=False)
            if len(g):
                fig,ax = plt.subplots(figsize=(6,3.5))
                ax.bar(g.index.astype(str),g.values,color=PALETTE[1],edgecolor=DARK_BG)
                ax.set_xlabel('Transport Accessibility'); ax.set_ylabel('Avg ₹/SqFt')
                whiten_ax(ax); fig2st(fig)

        st.markdown("**Q19 — Number of Amenities vs Price/SqFt**")
        if 'Amenities' in df.columns:
            df2 = df.copy()
            df2['_ac'] = df2['Amenities'].apply(
                lambda x: len(str(x).split(',')) if pd.notnull(x) and str(x).strip().lower()!='none' else 0)
            g = df2.groupby('_ac')['Price_per_SqFt'].mean().dropna().sort_index()
            if len(g):
                fig,ax = plt.subplots(figsize=(11,3))
                ax.bar(g.index.astype(str),g.values,color=PALETTE[2],edgecolor=DARK_BG,lw=0.5)
                ax.set_xlabel('Number of Amenities'); ax.set_ylabel('Avg ₹/SqFt')
                whiten_ax(ax); fig2st(fig)

# ══════════════════════════════════════════════════════════════════════════════
# PREDICT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🤖  Predict Investment":
    print(f"[PAGE] PREDICT page starting (rerun #{st.session_state.rerun_count})")
    st.markdown("""<div class="page-header">
        <h1>Predict Investment</h1>
        <p>Fill in all three sections below, then click Predict</p>
    </div>""", unsafe_allow_html=True)

    if not OK:
        st.error("⚠️ Model files not found. Run the notebook first.")
        st.stop()

    FEAT = meta['feature_columns']

    def encode(col, val):
        if col in label_encoders:
            try:   return int(label_encoders[col].transform([str(val)])[0])
            except: return 0
        return val

    st.markdown("<br>", unsafe_allow_html=True)

    # ── FIX: Use st.form so the button only fires once per submit, preventing
    # stacked concurrent prediction calls that cause memory crashes.
    print("[FORM] Creating prediction form...")
    with st.form("predict_form"):
        # Section 1
        st.markdown("""<div class="card"><div class="card-title">📍 SECTION 1 — LOCATION DETAILS</div>
            <p style="color:var(--muted);font-size:13px;margin:-8px 0 18px">
            Geographic location and ownership details of the property</p>""", unsafe_allow_html=True)
        l1,l2,l3,l4 = st.columns(4)
        with l1:
            state = st.selectbox("State", STATES, key="pred_state")
        with l2:
            state_city_list = sorted(STATE_CITIES.get(state, ALL_CITIES))
            city = st.selectbox("City", state_city_list, key="pred_city")
        with l3:
            facing = st.selectbox("Facing Direction", FACING, key="pred_facing")
        with l4:
            owner_type = st.selectbox("Owner Type", OWNER_TYPES, key="pred_owner")
        st.markdown("</div>", unsafe_allow_html=True)

        # Section 2
        st.markdown("""<div class="card"><div class="card-title">🏗️ SECTION 2 — PROPERTY DETAILS</div>
            <p style="color:var(--muted);font-size:13px;margin:-8px 0 18px">
            Structural specifications and financial details of the property</p>""", unsafe_allow_html=True)
        p1,p2,p3 = st.columns(3)
        with p1:
            property_type = st.selectbox("Property Type", PROPERTY_TYPES, key="pred_ptype")
            # ── FIX: number_input instead of selectbox — avoids CSS color hiding bug ──
            bhk = st.number_input("BHK", min_value=1, max_value=6, value=2, step=1, key="pred_bhk")
        with p2:
            size  = st.number_input("Size (SqFt)",             100, 15000, 1200, 50,  key="pred_size")
            price = st.number_input("Current Price (₹ Lakhs)", 1.0, 5000.0, 75.0,0.5, key="pred_price")
        with p3:
            year_built   = st.number_input("Year Built",    1950,2025,2010,1, key="pred_year")
            floor_no     = st.number_input("Floor Number",  0,   100, 3,   1, key="pred_floor")
            total_floors = st.number_input("Total Floors",  1,   100, 10,  1, key="pred_tfloors")
        st.markdown("</div>", unsafe_allow_html=True)

        # Section 3
        st.markdown("""<div class="card"><div class="card-title">🏡 SECTION 3 — AMENITIES & NEIGHBOURHOOD</div>
            <p style="color:var(--muted);font-size:13px;margin:-8px 0 18px">
            Nearby infrastructure and property features</p>""", unsafe_allow_html=True)
        a1,a2,a3 = st.columns(3)
        with a1:
            furnished    = st.selectbox("Furnished Status",    FURNISHED_STATUS, key="pred_furn")
            availability = st.selectbox("Availability Status", AVAILABILITY,     key="pred_avail")
            security     = st.selectbox("Security Available",  SECURITY,         key="pred_sec")
        with a2:
            nearby_schools   = st.slider("Nearby Schools",   0,20,5, key="pred_schools")
            nearby_hospitals = st.slider("Nearby Hospitals", 0,20,3, key="pred_hosp")
            parking          = st.slider("Parking Spaces",   0, 5,1, key="pred_park")
        with a3:
            transport       = st.selectbox("Public Transport Accessibility", TRANSPORT, key="pred_trans")
            amenities_count = st.slider("Number of Amenities", 0,15,4, key="pred_amen")
        st.markdown("</div>", unsafe_allow_html=True)

        submitted = st.form_submit_button("🔍  PREDICT INVESTMENT")

    if submitted:
        print("[FORM] Submit button clicked!")
        try:
            print("=" * 80)
            print("PREDICTION START")
            print("=" * 80)
            
            print(f"[1] Calculating age and price per sqft...")
            age  = max(0, 2025 - year_built)
            ppsf = price / size if size > 0 else 0.0
            print(f"    Age: {age}, Price/SqFt: {ppsf}")

            print(f"[2] Creating raw input dict...")
            raw_in = {
                'State':state,'City':city,'Property_Type':property_type,'BHK':int(bhk),
                'Size_in_SqFt':size,'Price_in_Lakhs':price,'Price_per_SqFt':ppsf,
                'Floor_No':floor_no,'Total_Floors':total_floors,'Age_of_Property':age,
                'Nearby_Schools':nearby_schools,'Nearby_Hospitals':nearby_hospitals,
                'Public_Transport_Accessibility':transport,'Parking_Space':parking,
                'Security':security,'Furnished_Status':furnished,'Facing':facing,
                'Owner_Type':owner_type,'Availability_Status':availability,
                'Amenities_Count':amenities_count,
            }
            print(f"    Raw input keys: {list(raw_in.keys())}")

            print(f"[3] Encoding categorical features...")
            enc = {}
            for col, val in raw_in.items():
                if col in label_encoders:
                    try:
                        enc[col] = int(label_encoders[col].transform([str(val)])[0])
                    except Exception as e:
                        print(f"    WARNING: Failed to encode {col}={val}: {e}")
                        enc[col] = 0
                else:
                    enc[col] = val
            print(f"    Encoding complete. Encoded keys: {list(enc.keys())}")

            print(f"[4] Aligning with model features...")
            row = {col: enc.get(col, 0) for col in FEAT}
            print(f"    Features aligned. Row keys: {list(row.keys())}")
            
            print(f"[5] Creating input DataFrame...")
            inp_df = pd.DataFrame([row])
            print(f"    Input DataFrame shape: {inp_df.shape}")
            print(f"    Input DataFrame dtypes: {inp_df.dtypes.to_dict()}")

            print(f"[6] Converting to numeric...")
            inp_df = inp_df.apply(pd.to_numeric, errors='coerce').fillna(0)
            print(f"    Numeric conversion complete. Shape: {inp_df.shape}")

            print(f"[7] Scaling input...")
            inp_sc = pd.DataFrame(
                scaler.transform(inp_df),
                columns=FEAT
            )
            print(f"    Scaled shape: {inp_sc.shape}")
            print(f"    Scaled dtypes: {inp_sc.dtypes.to_dict()}")

            print(f"[8] Making classification prediction...")
            clf_pred  = int(clf_model.predict(inp_sc)[0])
            print(f"    Classification prediction: {clf_pred}")
            
            print(f"[9] Getting classification probabilities...")
            clf_proba = clf_model.predict_proba(inp_sc)[0]
            print(f"    Classification proba: {clf_proba}")
            
            print(f"[10] Calculating confidence...")
            conf      = float(np.max(clf_proba) * 100)
            print(f"     Confidence: {conf}%")

            print(f"[11] Making regression prediction...")
            reg_pred  = float(reg_model.predict(inp_sc)[0])
            print(f"     Regression prediction: {reg_pred}")
            
            print(f"[12] Calculating appreciation...")
            appr      = ((reg_pred - price) / price * 100) if price > 0 else 0.0
            print(f"     Appreciation: {appr}%")

            print(f"[13] Converting predictions to pure Python types...")
            clf_pred_int = int(clf_pred)
            conf_float = float(conf)
            reg_pred_float = float(reg_pred)
            appr_float = float(appr)
            clf_proba_list = [float(x) for x in clf_proba]
            print(f"     Conversion complete")
            
            print(f"[14] Deleting temporary objects...")
            del inp_df, inp_sc, clf_pred, conf, reg_pred, appr, clf_proba
            print(f"     Deletion complete")
            
            print(f"[15] Running garbage collection...")
            gc.collect()
            print(f"     GC complete")
            
            print(f"[16] Setting skip_eda_load flag...")
            st.session_state.skip_eda_load = True
            print(f"     Flag set")

            print(f"[17] Storing prediction result to session state...")
            st.session_state.pred_result = {
                'clf_pred': clf_pred_int,
                'clf_proba': clf_proba_list,
                'conf': conf_float,
                'reg_pred': reg_pred_float,
                'appr': appr_float,
                'price': price,
                'state': state,
                'city': city,
                'property_type': property_type,
                'bhk': int(bhk),
                'size': size,
                'ppsf': ppsf,
                'year_built': int(year_built),
                'age': age,
                'floor_no': floor_no,
                'total_floors': total_floors,
                'furnished': furnished,
                'availability': availability,
                'security': security,
                'transport': transport,
                'nearby_schools': nearby_schools,
                'nearby_hospitals': nearby_hospitals,
                'parking': parking,
                'amenities_count': amenities_count,
                'facing': facing,
                'owner_type': owner_type,
            }
            print(f"     Prediction result stored. Keys: {list(st.session_state.pred_result.keys())}")
            print("=" * 80)
            print("PREDICTION SUCCESS")
            print("=" * 80)

        except Exception as e:
            import traceback
            err_msg = traceback.format_exc()
            print("=" * 80)
            print("PREDICTION ERROR")
            print("=" * 80)
            print(err_msg)
            print("=" * 80)
            st.session_state.pred_error = err_msg
            # Try emergency cleanup on error
            try:
                gc.collect()
            except:
                pass

    # ── Show error ─────────────────────────────────────────────────────────────
    if st.session_state.get("pred_error"):
        print("[ERROR DISPLAY] Showing prediction error in UI")
        st.error("Prediction failed")
        st.code(st.session_state.pred_error)

    # ── Show results ───────────────────────────────────────────────────────────
    if st.session_state.get("pred_result"):
        try:
            print("[RESULTS DISPLAY] Starting result display block...")
            r = st.session_state.pred_result
            print(f"[RESULTS DISPLAY] Retrieved result keys: {list(r.keys())}")

            # Use res_ prefix for ALL result vars to avoid overwriting widget variables
            print(f"[RESULTS DISPLAY] Extracting result values...")
            res_clf_pred  = r['clf_pred']
            res_clf_proba = r['clf_proba']
            res_conf      = r['conf']
            res_reg_pred  = r['reg_pred']
            res_appr      = r['appr']
            res_price     = r['price']
            print(f"[RESULTS DISPLAY] Values extracted. clf_pred={res_clf_pred}, conf={res_conf}%, reg_pred={res_reg_pred}L")

            # Derived display variables
            res_gc        = "#10b981" if res_appr >= 0 else "#f43f5e"
            res_ar        = "▲" if res_appr >= 0 else "▼"
            res_gain_word = "gain" if res_appr >= 0 else "loss"
            print(f"[RESULTS DISPLAY] Display variables computed. Gain/loss: {res_appr:.2f}%")

            print(f"[RESULTS DISPLAY] Rendering markdown...")
            st.markdown("<br>", unsafe_allow_html=True)

            print(f"[RESULTS DISPLAY] Building classification HTML...")
            if res_clf_pred == 1:
                clf_html = f"""<div class="result-good">
                    <p class="result-label" style="color:#10b981">✅ GOOD INVESTMENT</p>
                    <p style="color:#6ee7b7;margin:0 0 4px">Strong long-term return potential detected</p>
                    <div class="conf-track"><div class="conf-fill-good" style="width:{res_conf:.1f}%"></div></div>
                    <p style="color:#34d399;font-weight:700;font-size:18px">Confidence: {res_conf:.1f}%</p>
                    <p style="color:#6ee7b7;font-size:13px;margin-top:4px">Model: {meta['best_clf_name']}</p>
                </div>"""
            else:
                clf_html = f"""<div class="result-bad">
                    <p class="result-label" style="color:#f43f5e">❌ NOT A GOOD INVESTMENT</p>
                    <p style="color:#fca5a5;margin:0 0 4px">Returns below expected appreciation threshold</p>
                    <div class="conf-track"><div class="conf-fill-bad" style="width:{res_conf:.1f}%"></div></div>
                    <p style="color:#f87171;font-weight:700;font-size:18px">Confidence: {res_conf:.1f}%</p>
                    <p style="color:#fca5a5;font-size:13px;margin-top:4px">Model: {meta['best_clf_name']}</p>
                </div>"""
            print(f"[RESULTS DISPLAY] Classification HTML built")

            print(f"[RESULTS DISPLAY] Building regression HTML...")
            reg_html = f"""<div class="price-card">
                <p class="price-label">💰 5-YEAR PRICE FORECAST</p>
                <p class="price-value">₹{res_reg_pred:,.1f}L</p>
                <p class="price-sub">Current: ₹{res_price:,.2f} Lakhs</p>
                <p class="gain-text" style="color:{res_gc}">{res_ar} {abs(res_appr):.1f}% {res_gain_word}</p>
                <p style="color:var(--muted);font-size:13px;margin-top:12px">
                    Regressor: {meta['best_reg_name']}</p>
            </div>"""
            print(f"[RESULTS DISPLAY] Regression HTML built")

            print(f"[RESULTS DISPLAY] Rendering results wrapper...")
            st.markdown(f"""
            <div class="results-wrapper">
                {clf_html}
                {reg_html}
            </div>""", unsafe_allow_html=True)
            print(f"[RESULTS DISPLAY] Results wrapper rendered")

            print(f"[RESULTS DISPLAY] Rendering metrics...")
            st.markdown("<br>", unsafe_allow_html=True)
            pb1,pb2,pb3 = st.columns(3)
            pb1.metric("P(Good Investment)",     f"{res_clf_proba[1]*100:.2f}%")
            pb2.metric("P(Not Good Investment)", f"{res_clf_proba[0]*100:.2f}%")
            pb3.metric("5Y Appreciation",        f"{res_appr:+.2f}%")
            print(f"[RESULTS DISPLAY] Metrics rendered")

            print(f"[RESULTS DISPLAY] Building input summary expander...")
            with st.expander("📋 Full Input Summary"):
                try:
                    print(f"[RESULTS DISPLAY] Creating summary dataframe...")
                    summary_data = {
                        'State':r['state'],'City':r['city'],
                        'Property Type':r['property_type'],'BHK':r['bhk'],
                        'Size (SqFt)':r['size'],'Price (₹L)':r['price'],
                        'Price/SqFt':round(r['ppsf'],2),'Year Built':r['year_built'],
                        'Age (Years)':r['age'],'Floor':r['floor_no'],
                        'Total Floors':r['total_floors'],'Furnished':r['furnished'],
                        'Availability':r['availability'],'Security':r['security'],
                        'Transport':r['transport'],'Schools Nearby':r['nearby_schools'],
                        'Hospitals Nearby':r['nearby_hospitals'],
                        'Parking Spaces':r['parking'],'Amenities Count':r['amenities_count'],
                        'Facing':r['facing'],'Owner Type':r['owner_type'],
                    }
                    print(f"[RESULTS DISPLAY] Summary data keys: {list(summary_data.keys())}")
                    summary_df = pd.DataFrame([
                        {'Field':k,'Value':str(v)} for k,v in summary_data.items()
                    ])
                    print(f"[RESULTS DISPLAY] Summary dataframe created. Shape: {summary_df.shape}")
                    print(f"[RESULTS DISPLAY] Rendering summary dataframe...")
                    st.dataframe(summary_df, width='stretch')
                    print(f"[RESULTS DISPLAY] Summary dataframe rendered successfully")
                except Exception as e:
                    print(f"[RESULTS DISPLAY] ERROR rendering summary: {e}")
                    import traceback
                    print(traceback.format_exc())
                    st.error(f"Error rendering summary: {e}")
            
            print(f"[RESULTS DISPLAY] COMPLETED - All results displayed successfully")
            print(f"[RESULTS DISPLAY] Clearing memory before ending...")
            
            # ── FIX: Do NOT del local vars mid-render (crashes Streamlit).
            # Just run GC gently. Session state is preserved for the next rerun.
            gc.collect()
            print(f"[RESULTS DISPLAY] Memory cleared")
            print(f"[RESULTS DISPLAY] End of predict page reached - no further execution")
            
        except Exception as e:
            print(f"[RESULTS DISPLAY] CRITICAL ERROR: {e}")
            import traceback
            print(traceback.format_exc())
            st.error(f"Critical error in results display: {e}")

# ══════════════════════════════════════════════════════════════════════════════
# MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📈  Model Performance":
    print(f"[PAGE] MODEL PERFORMANCE page starting (rerun #{st.session_state.rerun_count})")
    st.markdown("""<div class="page-header">
        <h1>Model Performance</h1>
        <p>Side-by-side comparison of all classifiers and regressors</p>
    </div>""", unsafe_allow_html=True)

    if not OK:
        st.error("⚠️ Models not loaded."); st.stop()

    tc,tr = st.tabs(["🏷️ Classification","📈 Regression"])

    with tc:
        cd  = {k:{m:v for m,v in vs.items() if m!='model'} for k,vs in meta['clf_results'].items()}
        cdf = pd.DataFrame(cd).T.astype(float).sort_values('f1',ascending=False)
        best = cdf.index[0]
        st.success(f"🏆 Best Classifier: **{best}** — F1 = {cdf.loc[best,'f1']:.4f}")
        st.dataframe(cdf.round(4).reset_index().rename(columns={'index':'Model'}), width='stretch')

        fig,ax = plt.subplots(figsize=(11,4))
        mets = ['accuracy','precision','recall','f1','roc_auc']
        x = np.arange(len(cdf)); w = 0.15
        for i,m in enumerate(mets):
            if m in cdf.columns:
                ax.bar(x+i*w,cdf[m].values,width=w,color=PALETTE[i],label=m,edgecolor=DARK_BG,lw=0.3)
        ax.set_xticks(x+w*2); ax.set_xticklabels(cdf.index,rotation=15,ha='right')
        ax.set_ylabel('Score'); ax.set_ylim(0,1.15)
        ax.legend(bbox_to_anchor=(1.01,1))
        ax.set_title('Classification Model Comparison',fontweight='bold',color=TEXT_C)
        whiten_ax(ax); fig2st(fig)

        if hasattr(clf_model,'feature_importances_'):
            st.markdown("#### Feature Importance — Classification")
            imp = pd.Series(clf_model.feature_importances_,index=meta['feature_columns'])
            top = imp.sort_values(ascending=True).tail(20)
            fig,ax = plt.subplots(figsize=(9,6))
            ax.barh(top.index,top.values,color=ACCENT,edgecolor=DARK_BG)
            ax.set_xlabel('Importance')
            ax.set_title(f'{meta["best_clf_name"]} — Top 20 Features',color=TEXT_C,fontweight='bold')
            whiten_ax(ax); fig2st(fig)

    with tr:
        rd  = {k:{m:v for m,v in vs.items() if m!='model'} for k,vs in meta['reg_results'].items()}
        rdf = pd.DataFrame(rd).T.astype(float).sort_values('rmse')
        bestr = rdf.index[0]
        st.success(f"🏆 Best Regressor: **{bestr}** — RMSE = {rdf.loc[bestr,'rmse']:.2f}")
        st.dataframe(rdf.round(4).reset_index().rename(columns={'index':'Model'}), width='stretch')

        fig,axes = plt.subplots(1,2,figsize=(12,4))
        cr = [PALETTE[3] if v==rdf['rmse'].min() else PALETTE[1] for v in rdf['rmse']]
        axes[0].bar(rdf.index,rdf['rmse'],color=cr,edgecolor=DARK_BG)
        axes[0].set_title('RMSE by Model  (↓ better)',color=TEXT_C,fontweight='bold')
        axes[0].set_ylabel('RMSE'); axes[0].tick_params(axis='x',rotation=20)
        whiten_ax(axes[0])

        cg = [PALETTE[0] if v==rdf['r2'].max() else PALETTE[5] for v in rdf['r2']]
        axes[1].bar(rdf.index,rdf['r2'],color=cg,edgecolor=DARK_BG)
        axes[1].set_title('R² Score by Model  (↑ better)',color=TEXT_C,fontweight='bold')
        axes[1].set_ylabel('R²'); axes[1].tick_params(axis='x',rotation=20)
        whiten_ax(axes[1])
        plt.tight_layout(); fig2st(fig)

        if hasattr(reg_model,'feature_importances_'):
            st.markdown("#### Feature Importance — Regression")
            imp = pd.Series(reg_model.feature_importances_,index=meta['feature_columns'])
            top = imp.sort_values(ascending=True).tail(20)
            fig,ax = plt.subplots(figsize=(9,6))
            ax.barh(top.index,top.values,color=PALETTE[1],edgecolor=DARK_BG)
            ax.set_xlabel('Importance')
            ax.set_title(f'{meta["best_reg_name"]} — Top 20 Features',color=TEXT_C,fontweight='bold')
            whiten_ax(ax); fig2st(fig)
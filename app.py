import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import time
import warnings
warnings.filterwarnings('ignore')

# ─── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RNN · LSTM · GRU Explorer",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── CUSTOM CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
html,body,[class*="css"]{font-family:'Space Grotesk',sans-serif;}
.stApp{background:#0a0e1a;color:#e2e8f0;}
[data-testid="stSidebar"]{background:#0f1629!important;border-right:1px solid #1e2d4a;}
[data-testid="stSidebar"] .stMarkdown h1,
[data-testid="stSidebar"] .stMarkdown h2,
[data-testid="stSidebar"] .stMarkdown h3{color:#7dd3fc!important;}
.main-header{background:linear-gradient(135deg,#0f1629 0%,#1a1f3a 50%,#0f1629 100%);
  border:1px solid #1e3a5f;border-radius:16px;padding:2rem 2.5rem;margin-bottom:1.5rem;position:relative;overflow:hidden;}
.main-header::before{content:'';position:absolute;top:-50%;left:-50%;width:200%;height:200%;
  background:radial-gradient(circle at 30% 50%,rgba(56,189,248,0.06) 0%,transparent 50%),
             radial-gradient(circle at 70% 50%,rgba(139,92,246,0.06) 0%,transparent 50%);pointer-events:none;}
.main-title{font-size:2.4rem;font-weight:700;
  background:linear-gradient(135deg,#38bdf8,#818cf8,#a78bfa);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;
  margin:0 0 0.3rem 0;letter-spacing:-0.02em;}
.main-subtitle{color:#64748b;font-size:0.95rem;font-weight:400;letter-spacing:0.02em;}
.badge-row{display:flex;gap:0.5rem;margin-top:1rem;}
.badge{padding:0.25rem 0.75rem;border-radius:20px;font-size:0.75rem;font-weight:600;
  font-family:'JetBrains Mono',monospace;letter-spacing:0.05em;}
.badge-rnn{background:#1e3a5f;color:#38bdf8;border:1px solid #38bdf8;}
.badge-lstm{background:#2d1b69;color:#a78bfa;border:1px solid #a78bfa;}
.badge-gru{background:#1a3a2e;color:#34d399;border:1px solid #34d399;}
.metric-card{background:#0f1629;border:1px solid #1e2d4a;border-radius:12px;
  padding:1.2rem 1.4rem;text-align:center;transition:border-color 0.2s;}
.metric-card:hover{border-color:#38bdf8;}
.metric-value{font-size:1.8rem;font-weight:700;font-family:'JetBrains Mono',monospace;color:#38bdf8;}
.metric-label{font-size:0.7rem;color:#475569;text-transform:uppercase;letter-spacing:0.1em;margin-top:0.2rem;}
.info-box{background:#0f1a2e;border-left:3px solid #38bdf8;border-radius:0 8px 8px 0;
  padding:0.8rem 1rem;margin:0.5rem 0;font-size:0.85rem;color:#94a3b8;line-height:1.6;}
.section-label{font-size:0.7rem;font-weight:600;color:#475569;text-transform:uppercase;
  letter-spacing:0.12em;margin-bottom:0.5rem;}
.stButton>button{background:linear-gradient(135deg,#1d4ed8,#7c3aed)!important;color:white!important;
  border:none!important;border-radius:8px!important;font-weight:600!important;
  font-family:'Space Grotesk',sans-serif!important;padding:0.5rem 1.5rem!important;transition:opacity 0.2s!important;}
.stButton>button:hover{opacity:0.85!important;}
.stTabs [data-baseweb="tab-list"]{background:#0f1629;border-radius:10px;padding:0.3rem;
  border:1px solid #1e2d4a;gap:0.3rem;}
.stTabs [data-baseweb="tab"]{background:transparent;color:#64748b;border-radius:7px;font-weight:500;}
.stTabs [aria-selected="true"]{background:#1e2d4a!important;color:#38bdf8!important;}
.streamlit-expanderHeader{background:#0f1629!important;border:1px solid #1e2d4a!important;
  border-radius:8px!important;color:#94a3b8!important;}
h1,h2,h3{color:#e2e8f0!important;}
p,li{color:#94a3b8;}
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  MODEL IMPLEMENTATIONS  (pure NumPy, input_size=1 per timestep)
# ═══════════════════════════════════════════════════════════════════════════════

class VanillaRNN:
    """Simple Vanilla RNN — single hidden state, tanh activation."""
    def __init__(self, hidden_size, lr=0.01):
        self.n = hidden_size; self.lr = lr; s = 0.1
        np.random.seed(None)
        self.Wxh = np.random.randn(hidden_size,1)*s
        self.Whh = np.random.randn(hidden_size,hidden_size)*s
        self.Why = np.random.randn(1,hidden_size)*s
        self.bh  = np.zeros((hidden_size,1))
        self.by  = np.zeros((1,1))

    def forward(self, xs):
        h = np.zeros((self.n,1)); self.hs=[h]; self.xc=[]; ys=[]
        for x in xs:
            xv=np.array([[float(x)]]); self.xc.append(xv)
            h=np.tanh(self.Wxh@xv + self.Whh@h + self.bh); self.hs.append(h)
            ys.append(float((self.Why@h+self.by).flat[0]))
        return ys

    def backward(self, targets):
        T=len(self.xc); loss=0
        dWxh=np.zeros_like(self.Wxh); dWhh=np.zeros_like(self.Whh)
        dWhy=np.zeros_like(self.Why); dbh=np.zeros_like(self.bh); dby=np.zeros_like(self.by)
        dhn=np.zeros((self.n,1))
        for t in reversed(range(T)):
            h=self.hs[t+1]; hp=self.hs[t]; xv=self.xc[t]
            y_s=(self.Why@h+self.by).flat[0]; dy_s=y_s-targets[t]; loss+=dy_s**2
            dy=np.array([[dy_s]])
            dWhy+=dy@h.T; dby+=dy
            dh=self.Why.T@dy+dhn; dhraw=(1-h**2)*dh
            dbh+=dhraw; dWxh+=dhraw@xv.T; dWhh+=dhraw@hp.T; dhn=self.Whh.T@dhraw
        for dp in [dWxh,dWhh,dWhy,dbh,dby]: np.clip(dp,-5,5,out=dp)
        self.Wxh-=self.lr*dWxh; self.Whh-=self.lr*dWhh; self.Why-=self.lr*dWhy
        self.bh-=self.lr*dbh; self.by-=self.lr*dby
        return loss/T

    def predict_last(self, xs):
        return self.forward(xs)[-1]


class LSTMModel:
    """Long Short-Term Memory — forget/input/output gates + cell state."""
    @staticmethod
    def sig(x): return 1/(1+np.exp(-np.clip(x,-20,20)))

    def __init__(self, hidden_size, lr=0.01):
        self.n=hidden_size; self.lr=lr; s=0.1
        np.random.seed(None)
        def W(): return np.random.randn(hidden_size,1)*s
        def U(): return np.random.randn(hidden_size,hidden_size)*s
        def b(): return np.zeros((hidden_size,1))
        self.Wf,self.Uf,self.bf = W(),U(),b()
        self.Wi,self.Ui,self.bi = W(),U(),b()
        self.Wo,self.Uo,self.bo = W(),U(),b()
        self.Wc,self.Uc,self.bc = W(),U(),b()
        self.Wy = np.random.randn(1,hidden_size)*s
        self.by = np.zeros((1,1))

    def forward(self, xs):
        n=self.n; h=np.zeros((n,1)); c=np.zeros((n,1))
        self.hs=[h]; self.cs=[c]; self.xc=[]; self.gates=[]; ys=[]
        for x in xs:
            xv=np.array([[float(x)]]); self.xc.append(xv)
            f=self.sig(self.Wf@xv+self.Uf@h+self.bf)
            i=self.sig(self.Wi@xv+self.Ui@h+self.bi)
            o=self.sig(self.Wo@xv+self.Uo@h+self.bo)
            g=np.tanh(self.Wc@xv+self.Uc@h+self.bc)
            c=f*c+i*g; h=o*np.tanh(c)
            self.hs.append(h); self.cs.append(c)
            self.gates.append((f,i,o,g))
            ys.append(float((self.Wy@h+self.by).flat[0]))
        return ys

    def backward(self, targets):
        T=len(self.xc); loss=0
        dWy=np.zeros_like(self.Wy); dby=np.zeros_like(self.by)
        dWf=np.zeros_like(self.Wf);dUf=np.zeros_like(self.Uf);dbf=np.zeros_like(self.bf)
        dWi=np.zeros_like(self.Wi);dUi=np.zeros_like(self.Ui);dbi=np.zeros_like(self.bi)
        dWo=np.zeros_like(self.Wo);dUo=np.zeros_like(self.Uo);dbo=np.zeros_like(self.bo)
        dWc=np.zeros_like(self.Wc);dUc=np.zeros_like(self.Uc);dbc=np.zeros_like(self.bc)
        dhn=np.zeros((self.n,1)); dcn=np.zeros((self.n,1))
        for t in reversed(range(T)):
            h=self.hs[t+1]; hp=self.hs[t]; c=self.cs[t+1]; cp=self.cs[t]
            xv=self.xc[t]; f,i,o,g=self.gates[t]
            y_s=(self.Wy@h+self.by).flat[0]; dy_s=y_s-targets[t]; loss+=dy_s**2
            dy=np.array([[dy_s]])
            dWy+=dy@h.T; dby+=dy
            dh=self.Wy.T@dy+dhn
            dc=dh*o*(1-np.tanh(c)**2)+dcn
            df=dc*cp*f*(1-f); di=dc*g*i*(1-i)
            do=dh*np.tanh(c)*o*(1-o); dg=dc*i*(1-g**2)
            dWf+=df@xv.T;dUf+=df@hp.T;dbf+=df
            dWi+=di@xv.T;dUi+=di@hp.T;dbi+=di
            dWo+=do@xv.T;dUo+=do@hp.T;dbo+=do
            dWc+=dg@xv.T;dUc+=dg@hp.T;dbc+=dg
            dhn=self.Uf.T@df+self.Ui.T@di+self.Uo.T@do+self.Uc.T@dg
            dcn=dc*f
        for dp in [dWf,dUf,dbf,dWi,dUi,dbi,dWo,dUo,dbo,dWc,dUc,dbc,dWy,dby]:
            np.clip(dp,-5,5,out=dp)
        self.Wf-=self.lr*dWf;self.Uf-=self.lr*dUf;self.bf-=self.lr*dbf
        self.Wi-=self.lr*dWi;self.Ui-=self.lr*dUi;self.bi-=self.lr*dbi
        self.Wo-=self.lr*dWo;self.Uo-=self.lr*dUo;self.bo-=self.lr*dbo
        self.Wc-=self.lr*dWc;self.Uc-=self.lr*dUc;self.bc-=self.lr*dbc
        self.Wy-=self.lr*dWy;self.by-=self.lr*dby
        return loss/T

    def predict_last(self, xs):
        return self.forward(xs)[-1]


class GRUModel:
    """Gated Recurrent Unit — reset + update gates."""
    @staticmethod
    def sig(x): return 1/(1+np.exp(-np.clip(x,-20,20)))

    def __init__(self, hidden_size, lr=0.01):
        self.n=hidden_size; self.lr=lr; s=0.1
        np.random.seed(None)
        def W(): return np.random.randn(hidden_size,1)*s
        def U(): return np.random.randn(hidden_size,hidden_size)*s
        def b(): return np.zeros((hidden_size,1))
        self.Wz,self.Uz,self.bz = W(),U(),b()
        self.Wr,self.Ur,self.br = W(),U(),b()
        self.Wh,self.Uh,self.bh = W(),U(),b()
        self.Wy=np.random.randn(1,hidden_size)*s
        self.by=np.zeros((1,1))

    def forward(self, xs):
        n=self.n; h=np.zeros((n,1))
        self.hs=[h]; self.xc=[]; self.gates=[]; ys=[]
        for x in xs:
            xv=np.array([[float(x)]]); self.xc.append(xv)
            z=self.sig(self.Wz@xv+self.Uz@h+self.bz)
            r=self.sig(self.Wr@xv+self.Ur@h+self.br)
            hh=np.tanh(self.Wh@xv+self.Uh@(r*h)+self.bh)
            h=(1-z)*h+z*hh
            self.hs.append(h); self.gates.append((z,r,hh))
            ys.append(float((self.Wy@h+self.by).flat[0]))
        return ys

    def backward(self, targets):
        T=len(self.xc); loss=0
        dWy=np.zeros_like(self.Wy);dby=np.zeros_like(self.by)
        dWz=np.zeros_like(self.Wz);dUz=np.zeros_like(self.Uz);dbz=np.zeros_like(self.bz)
        dWr=np.zeros_like(self.Wr);dUr=np.zeros_like(self.Ur);dbr=np.zeros_like(self.br)
        dWh=np.zeros_like(self.Wh);dUh=np.zeros_like(self.Uh);dbh=np.zeros_like(self.bh)
        dhn=np.zeros((self.n,1))
        for t in reversed(range(T)):
            h=self.hs[t+1]; hp=self.hs[t]; xv=self.xc[t]
            z,r,hh=self.gates[t]
            y_s=(self.Wy@h+self.by).flat[0]; dy_s=y_s-targets[t]; loss+=dy_s**2
            dy=np.array([[dy_s]])
            dWy+=dy@h.T; dby+=dy
            dh=self.Wy.T@dy+dhn
            dhh=dh*z*(1-hh**2)
            dz=dh*(hh-hp)*z*(1-z)
            dr=(dhh*(self.Uh@hp))*r*(1-r)
            dWh+=dhh@xv.T;dUh+=dhh@(r*hp).T;dbh+=dhh
            dWz+=dz@xv.T;dUz+=dz@hp.T;dbz+=dz
            dWr+=dr@xv.T;dUr+=dr@hp.T;dbr+=dr
            dhn=dh*(1-z)+self.Uz.T@dz+self.Ur.T@dr+self.Uh.T@(dhh*r)
        for dp in [dWz,dUz,dbz,dWr,dUr,dbr,dWh,dUh,dbh,dWy,dby]:
            np.clip(dp,-5,5,out=dp)
        self.Wz-=self.lr*dWz;self.Uz-=self.lr*dUz;self.bz-=self.lr*dbz
        self.Wr-=self.lr*dWr;self.Ur-=self.lr*dUr;self.br-=self.lr*dbr
        self.Wh-=self.lr*dWh;self.Uh-=self.lr*dUh;self.bh-=self.lr*dbh
        self.Wy-=self.lr*dWy;self.by-=self.lr*dby
        return loss/T

    def predict_last(self, xs):
        return self.forward(xs)[-1]


# ═══════════════════════════════════════════════════════════════════════════════
#  DATA HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def make_sequences(data, seq_len):
    X, y = [], []
    for i in range(len(data)-seq_len):
        X.append(data[i:i+seq_len]); y.append(data[i+seq_len])
    return np.array(X), np.array(y)


def train_model(model, X_train, y_train, epochs, pb, stxt):
    losses = []; n = len(X_train)
    for epoch in range(epochs):
        idx = np.random.permutation(n); epoch_loss = 0
        for i in idx:
            xs = X_train[i]
            tgts = list(xs[1:]) + [float(y_train[i])]
            model.forward(xs)
            epoch_loss += model.backward(tgts)
        avg = epoch_loss / n; losses.append(avg)
        pb.progress((epoch+1)/epochs)
        if (epoch+1) % max(1, epochs//8) == 0:
            stxt.text(f"Epoch {epoch+1}/{epochs}  —  Loss: {avg:.6f}")
    return losses


def predict_all(model, X_test):
    return np.array([model.predict_last(xs) for xs in X_test])


# ═══════════════════════════════════════════════════════════════════════════════
#  PLOT HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

DARK    = '#0a0e1a'
CARD    = '#0f1629'
GRID    = '#1e2d4a'
TEXT    = '#94a3b8'
COLORS  = {'Vanilla RNN':'#38bdf8','LSTM':'#a78bfa','GRU':'#34d399'}

def _ax(ax):
    ax.set_facecolor(CARD)
    ax.tick_params(colors=TEXT,labelsize=8)
    ax.xaxis.label.set_color(TEXT); ax.yaxis.label.set_color(TEXT)
    ax.title.set_color('#e2e8f0')
    for sp in ax.spines.values(): sp.set_edgecolor(GRID)
    ax.grid(True, color=GRID, lw=0.5, alpha=0.6)

def plot_loss(losses_dict):
    fig, ax = plt.subplots(figsize=(8,3)); fig.patch.set_facecolor(DARK); _ax(ax)
    for name, ls in losses_dict.items():
        ax.plot(ls, label=name, color=COLORS.get(name,'#fff'), lw=1.8)
    ax.set_xlabel('Epoch'); ax.set_ylabel('MSE Loss')
    ax.set_title('Training Loss', fontsize=11, pad=8)
    ax.legend(facecolor=CARD, edgecolor=GRID, labelcolor=TEXT, fontsize=8)
    fig.tight_layout(); return fig

def plot_preds(actual, preds_dict):
    fig, ax = plt.subplots(figsize=(11,4)); fig.patch.set_facecolor(DARK); _ax(ax)
    ax.plot(actual, color='#475569', lw=1.4, label='Actual', ls='--', alpha=0.9)
    for name, p in preds_dict.items():
        ax.plot(p, color=COLORS.get(name,'#fff'), lw=1.6, label=name, alpha=0.85)
    ax.set_xlabel('Time Step'); ax.set_ylabel('Value (Normalized)')
    ax.set_title('Predictions vs Actual', fontsize=11, pad=8)
    ax.legend(facecolor=CARD, edgecolor=GRID, labelcolor=TEXT, fontsize=8)
    fig.tight_layout(); return fig

def plot_bars(metrics_dict):
    models = list(metrics_dict.keys())
    mnames = list(next(iter(metrics_dict.values())).keys())
    fig, axes = plt.subplots(1, len(mnames), figsize=(10,3.5))
    fig.patch.set_facecolor(DARK)
    if len(mnames)==1: axes=[axes]
    for ax, mn in zip(axes, mnames):
        _ax(ax)
        vals = [metrics_dict[m][mn] for m in models]
        clrs = [COLORS.get(m,'#fff') for m in models]
        bars = ax.bar(models, vals, color=clrs, alpha=0.8, width=0.5)
        for bar,v in zip(bars,vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+max(vals)*0.02,
                    f'{v:.4f}', ha='center', va='bottom', color=TEXT, fontsize=8)
        ax.set_title(mn, fontsize=10, pad=8)
        ax.set_xticklabels(models, rotation=15, fontsize=8)
    fig.tight_layout(); return fig


# ═══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("### RNN Explorer")
    st.markdown("---")
    st.markdown('<div style="font-size:0.7rem;font-weight:600;color:#475569;text-transform:uppercase;letter-spacing:0.12em;margin-bottom:0.5rem">Architecture</div>', unsafe_allow_html=True)
    model_choice = st.radio("Model", ["Vanilla RNN","LSTM","GRU","Compare All"], label_visibility="collapsed")

    st.markdown("---")
    st.markdown('<div style="font-size:0.7rem;font-weight:600;color:#475569;text-transform:uppercase;letter-spacing:0.12em;margin-bottom:0.5rem">Hyperparameters</div>', unsafe_allow_html=True)
    hidden_size = st.slider("Hidden Units", 8, 64, 24, 8)
    seq_len     = st.slider("Sequence Length", 5, 40, 10, 5)
    epochs      = st.slider("Epochs", 5, 80, 15, 5)
    lr          = st.select_slider("Learning Rate", [0.1,0.01,0.001,0.0001], value=0.01)
    train_split = st.slider("Train Split %", 50, 90, 80, 5)

    st.markdown("---")
    st.markdown('<div style="font-size:0.7rem;font-weight:600;color:#475569;text-transform:uppercase;letter-spacing:0.12em;margin-bottom:0.5rem">Dataset</div>', unsafe_allow_html=True)
    use_demo = st.checkbox("Use demo dataset", value=True)

    uploaded_file = None; target_col = None; df_up = None
    if not use_demo:
        uploaded_file = st.file_uploader("Upload CSV", type=["csv"],
            help="CSV with at least one numeric column for time-series prediction")
        if uploaded_file:
            try:
                df_up = pd.read_csv(uploaded_file)
                num_cols = df_up.select_dtypes(include=np.number).columns.tolist()
                if num_cols:
                    target_col = st.selectbox("Target column", num_cols)
                else:
                    st.error("No numeric columns found.")
            except Exception as e:
                st.error(f"Read error: {e}")

    st.markdown("---")
    run_btn = st.button("▶  Train Model(s)", use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════════

st.markdown("""
<div class="main-header">
  <div class="main-title">RNN · LSTM · GRU Explorer</div>
  <div class="main-subtitle">Pure-NumPy recurrent neural networks — no deep learning frameworks</div>
  <div class="badge-row">
    <span class="badge badge-rnn">Vanilla RNN</span>
    <span class="badge badge-lstm">LSTM</span>
    <span class="badge badge-gru">GRU</span>
  </div>
</div>
""", unsafe_allow_html=True)

info_tab, arch_tab = st.tabs(["Overview", "Architecture"])
with info_tab:
    c1,c2,c3 = st.columns(3)
    with c1:
        st.markdown('<div class="info-box"><b style="color:#38bdf8">Vanilla RNN</b><br>The simplest recurrent network. A single hidden state updated via tanh. Prone to vanishing gradients — struggles with long-range dependencies.</div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="info-box" style="border-color:#a78bfa"><b style="color:#a78bfa">LSTM</b><br>Adds forget, input, and output gates plus a separate cell state. Excellent at capturing long-range dependencies — gold standard for many sequence tasks.</div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="info-box" style="border-color:#34d399"><b style="color:#34d399">GRU</b><br>Simplifies LSTM with reset + update gates. Fewer parameters, often similar performance, generally faster to train than LSTM.</div>', unsafe_allow_html=True)

with arch_tab:
    st.markdown("""
| Feature | Vanilla RNN | LSTM | GRU |
|---|---|---|---|
| Gates | — | Forget, Input, Output | Reset, Update |
| Cell State | ✗ | ✓ | ✗ |
| Parameters | **Fewest** | Most | Medium |
| Long-range memory | ✗ | ✓✓ | ✓ |
| Training speed | Fast | Slow | Medium |
| Year introduced | ~1986 | 1997 | 2014 |
""")

# ─── TRAINING ──────────────────────────────────────────────────────────────────
if run_btn:
    # Prepare data
    if use_demo:
        np.random.seed(42)
        t   = np.linspace(0, 14*np.pi, 700)
        raw = np.sin(t) + 0.5*np.sin(3*t) + 0.12*np.random.randn(len(t))
        df_show = pd.DataFrame({'index': range(len(t)), 'value': raw})
        data_label = "Synthetic Sine Mixture"
    elif df_up is not None and target_col:
        raw = df_up[target_col].dropna().values.astype(float)
        df_show = df_up.head(200)
        data_label = f"{uploaded_file.name} → {target_col}"
    else:
        st.warning("Please upload a dataset or enable the demo dataset.")
        st.stop()

    if len(raw) < seq_len + 20:
        st.error(f"Dataset too short ({len(raw)} rows). Need at least {seq_len+20} rows for seq_len={seq_len}.")
        st.stop()

    scaler    = MinMaxScaler()
    data_norm = scaler.fit_transform(raw.reshape(-1,1)).flatten()
    X, y      = make_sequences(data_norm, seq_len)
    split     = max(10, int(len(X)*train_split/100))
    X_tr,X_te = X[:split], X[split:]
    y_tr,y_te = y[:split], y[split:]

    st.markdown(f"""
    <div style="background:#0f1629;border:1px solid #1e2d4a;border-radius:10px;
    padding:0.7rem 1.2rem;margin:1rem 0;font-size:0.85rem;color:#64748b;">
    📂 <b style="color:#e2e8f0">{data_label}</b> &nbsp;·&nbsp;
    {len(raw):,} samples &nbsp;·&nbsp;
    {len(X_tr)} train / {len(X_te)} test sequences &nbsp;·&nbsp;
    seq_len={seq_len}
    </div>""", unsafe_allow_html=True)

    models_to_run = ["Vanilla RNN","LSTM","GRU"] if model_choice=="Compare All" else [model_choice]

    losses_all  = {}; preds_all = {}; metrics_all = {}; times_all = {}

    for mname in models_to_run:
        bc = {'Vanilla RNN':'badge-rnn','LSTM':'badge-lstm','GRU':'badge-gru'}[mname]
        st.markdown(f'<div style="margin-top:1.2rem;margin-bottom:0.4rem;"><span class="badge {bc}">{mname}</span> <span style="color:#475569;font-size:0.8rem">Training…</span></div>', unsafe_allow_html=True)
        pb   = st.progress(0); stxt = st.empty()

        model = {'Vanilla RNN': VanillaRNN, 'LSTM': LSTMModel, 'GRU': GRUModel}[mname](hidden_size, lr=lr)

        t0 = time.time()
        losses = train_model(model, X_tr, y_tr, epochs, pb, stxt)
        elapsed = time.time()-t0

        preds_norm  = predict_all(model, X_te)
        preds_orig  = scaler.inverse_transform(preds_norm.reshape(-1,1)).flatten()
        actual_orig = scaler.inverse_transform(y_te.reshape(-1,1)).flatten()

        rmse = np.sqrt(mean_squared_error(actual_orig, preds_orig))
        mae  = mean_absolute_error(actual_orig, preds_orig)
        mape = np.mean(np.abs((actual_orig-preds_orig)/(np.abs(actual_orig)+1e-8)))*100

        losses_all[mname]  = losses
        preds_all[mname]   = preds_norm
        metrics_all[mname] = {'RMSE':rmse,'MAE':mae,'MAPE%':mape}
        times_all[mname]   = elapsed
        stxt.text(f"✓  {elapsed:.1f}s  —  RMSE: {rmse:.4f}  MAE: {mae:.4f}  MAPE: {mape:.2f}%")

    # ── Results ────────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### Results")

    if len(models_to_run) == 1:
        mn = models_to_run[0]; m = metrics_all[mn]
        ca,cb,cc,cd = st.columns(4)
        ca.markdown(f'<div class="metric-card"><div class="metric-value">{m["RMSE"]:.4f}</div><div class="metric-label">RMSE</div></div>', unsafe_allow_html=True)
        cb.markdown(f'<div class="metric-card"><div class="metric-value">{m["MAE"]:.4f}</div><div class="metric-label">MAE</div></div>', unsafe_allow_html=True)
        cc.markdown(f'<div class="metric-card"><div class="metric-value">{m["MAPE%"]:.2f}%</div><div class="metric-label">MAPE</div></div>', unsafe_allow_html=True)
        cd.markdown(f'<div class="metric-card"><div class="metric-value">{times_all[mn]:.1f}s</div><div class="metric-label">Time</div></div>', unsafe_allow_html=True)
    else:
        rows = [{'Model':mn,'RMSE':f"{metrics_all[mn]['RMSE']:.4f}",'MAE':f"{metrics_all[mn]['MAE']:.4f}",
                 'MAPE%':f"{metrics_all[mn]['MAPE%']:.2f}",'Time(s)':f"{times_all[mn]:.1f}"}
                for mn in models_to_run]
        st.dataframe(pd.DataFrame(rows).set_index('Model'), use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col_l, col_p = st.columns([1,2])
    with col_l:
        st.markdown('<div style="font-size:0.7rem;font-weight:600;color:#475569;text-transform:uppercase;letter-spacing:0.12em;margin-bottom:0.4rem">Loss Curve</div>', unsafe_allow_html=True)
        st.pyplot(plot_loss(losses_all))
    with col_p:
        st.markdown('<div style="font-size:0.7rem;font-weight:600;color:#475569;text-transform:uppercase;letter-spacing:0.12em;margin-bottom:0.4rem">Predictions vs Actual (Test Set)</div>', unsafe_allow_html=True)
        st.pyplot(plot_preds(y_te, preds_all))

    if len(models_to_run) > 1:
        st.markdown('<div style="font-size:0.7rem;font-weight:600;color:#475569;text-transform:uppercase;letter-spacing:0.12em;margin:1rem 0 0.4rem">Metric Comparison</div>', unsafe_allow_html=True)
        st.pyplot(plot_bars(metrics_all))

    with st.expander("Dataset Preview (first 100 rows)"):
        st.dataframe(df_show.head(100), use_container_width=True)

else:
    st.markdown("""
    <div style="text-align:center;padding:4rem 1rem;color:#475569;">
      <div style="font-size:3.5rem;margin-bottom:1rem"></div>
      <div style="font-size:1.1rem;font-weight:600;color:#64748b;margin-bottom:0.5rem">Ready to train</div>
      <div style="font-size:0.85rem">Configure your model in the sidebar, then click
        <b style="color:#38bdf8">▶ Train Model(s)</b></div>
      <div style="font-size:0.8rem;color:#334155;margin-top:2rem">
        Tip: Select <b style="color:#a78bfa">Compare All</b> to benchmark RNN, LSTM and GRU side-by-side
      </div>
    </div>""", unsafe_allow_html=True)

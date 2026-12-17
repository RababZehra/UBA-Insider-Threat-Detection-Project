import json
from pathlib import Path
import joblib, numpy as np, pandas as pd, plotly.express as px, streamlit as st

ROOT = Path(__file__).parent
MODEL, ENCODER, ORDER = (ROOT/"models"/n for n in ("hgb_model.joblib", "encoder.joblib", "feature_order.json"))  # set to your filenames
C = ["#6D1F36", "#C4A46A", "#202124", "#9A8F86"]
st.set_page_config(page_title="Insider Threat Detection", layout="wide")
st.markdown("""<style>.stApp{background:#F7F4F0;color:#202124}h1,h2,h3{color:#6D1F36!important;font-family:Georgia,serif}
[data-testid=stMetric]{background:#fff;border-top:3px solid #C4A46A;padding:10px;border:1px solid #E6E2DE}
[data-testid=stMetric] *,label,p,li{color:#202124}</style>""", unsafe_allow_html=True)

def table(cols, rows): st.dataframe(pd.DataFrame(rows, columns=cols), hide_index=True, width="stretch")
def fig(name, caption): st.image(str(ROOT/"assets_report"/f"{name}.png"), caption=caption, width="stretch")
def chart(f, y=None):
    f.update_layout(paper_bgcolor="#F7F4F0", plot_bgcolor="#fff", font_color="#202124", yaxis_title=y)
    st.plotly_chart(f, width="stretch", theme=None)
def bars(df, x, ys, title, y, log=False):
    chart(px.bar(df, x=x, y=ys, barmode="group", title=title, log_y=log, text_auto=True, color_discrete_sequence=C), y)

st.title("Adaptive User Behaviour Analytics for Continuous Insider Threat Detection and Interpretable Risk Scoring")
st.markdown("B.Tech in Artificial Intelligence, Nov. 2026  \n**Rabab Zehra** (Enrolment GQ0140, Faculty 24AIBEA147) and **Aquib Husain** (Enrolment GQ0351, Faculty 24AIBEA145)  \nSupervisor: **Dr. Junaid Ali Reshi**, Interdisciplinary Centre for Artificial Intelligence, ZHCET, Aligarh Muslim University")
st.caption("Interpretability, operational risk scoring and continuous monitoring are not yet evaluated components.")

st.header("Dataset: CERT r4.2")
for col, (k, v) in zip(st.columns(6), [("User-day records","330,452"),("Users","1,000"),("Days","501"),("Insider users","70"),("Insider records","1,364"),("Non-insider","329,088")]): col.metric(k, v)
a, b = st.columns(2)
with a: chart(px.pie(names=["Non-insider","Insider (0.41%)"], values=[329088,1364], hole=.55, title="Class distribution", color_discrete_sequence=[C[1],C[0]]))
with b: fig("classes", "Figure 3.2: class distribution (log scale)")
table(["Source","Use"], [("Logon, Device/USB, HTTP, Email, File","Daily activity"),("Psychometric","O, C, E, A, N"),("Monthly LDAP","role, business_unit, functional_unit, department, team"),("Answer files (dataset = 4.2)","Insider start and end dates")])
st.markdown("""**Preprocessing**
1. Parse timestamps as `%m/%d/%Y %H:%M:%S`; after-hours means before 08:00 or from 18:00.
2. Aggregate by user and day; HTTP, email and file logs are read in 100,000-row chunks.
3. Left-join the five sources and fill missing activity with 0 (**330,452 × 18**).
4. Join psychometrics and LDAP; fill missing role, functional_unit, department, team with `Unknown` (**330,452 × 29**, no missing values).
5. Label 1 when the user is an insider and the day is within the start–end dates, inclusive.
6. Exclude user, day, is_insider, business_unit; one-hot encode categoricals (fit on training only, unknowns ignored): **132 model inputs**.""")
table(["Partition","Rows","Insider","Non-insider","Features"], [("Train","264,361","1,091","263,270","132"),("Test","66,091","273","65,818","132"),("Total","330,452","1,364","329,088","27 (as printed)")])
st.caption("Stratified 80:20, random_state=42. The report's Total row prints 27 features, which conflicts with 132.")

st.header("Feature engineering")
F = {"Logon":"logon_count, logoff_count, after_hours_activity_count, unique_pc_count","Device / USB":"usb_connect_count, usb_disconnect_count, after_hours_usb_activity_count, unique_usb_pc_count","HTTP":"web_activity_count, after_hours_web_activity_count","Email":"email_count, after_hours_email_count, total_email_size, attachment_count","File":"file_activity_count, after_hours_file_activity_count"}
a, b = st.columns([3,2])
with a: table(["Track A source","Behavioural features"], list(F.items()))
with b: chart(px.bar(x=list(F), y=[len(v.split(",")) for v in F.values()], title="Features per source", labels={"x":"Source"}, color_discrete_sequence=C), "Features")
st.caption("Enrichment: psychometrics O, C, E, A, N and LDAP role, business_unit, functional_unit, department, team. A chunk-level unique_file_count was dropped after merging.")
st.subheader("Track B: sequences (1908, 74, 25)")
fig("sequence", "Figure 4.2: sequences to feature table")
table(["Columns (1908 × 15)","Content","Model input"], [("index, date_index, user_index, date, label","Metadata and label","No"),("f1–f5","Manual features","Yes"),("lstm_feature_1–5 or GRU equivalents","Autoencoder latent features","Yes")])

st.header("Models and techniques")
fig("stages", "Figure 3.1: experimental stages")
table(["Count-based model","Settings"], [("Random Forest","200 trees, balanced weights; resampled 1:1, 1:2; positive weights 5, 10, 15, 20, 25, 50, 75, 100"),("Extra Trees","200 trees, class_weight {0:1, 1:10}"),("XGBoost","300 trees, depth 6, lr 0.05, subsample 0.8, colsample 0.8, scale_pos_weight from train ratio, binary:logistic, aucpr, hist"),("HistGradientBoosting","max_iter 300, lr 0.05, 31 leaf nodes, L2 1.0"),("AdaBoost","300 estimators, lr 0.05"),("Isolation Forest","12 count features; contamination auto, then observed prevalence")])
st.caption("Decision thresholds were swept from 0.10 to 0.90 for selected models.")
a, b = st.columns(2)
a.markdown("**ResHybnet (LSTM or GRU features)**\n- GCNConv 10→16, ReLU, dropout\n- GCNConv 16→10, residual connection\n- Conv1d 1→16 (kernel 3, padding 1), max pool\n- Conv1d 16→32 (kernel 3, padding 1), max pool\n- Linear 64→2, log-softmax, NLL loss")
b.markdown("**GAT (LSTM features)**\n- Input dropout\n- GATConv, 4 heads × 16, concatenated\n- ELU, dropout\n- GATConv, 1 head, no concat, 2 classes\n- Log-softmax, NLLLoss; attention dropout")
with a: fig("reshybnet", "Figure 4.3: ResHybnet")
with b: fig("gat", "Figure 4.4: GAT")
st.markdown("**Training:** 10 rounds, up to 1,000 epochs, Adam (lr 0.01, weight decay 5e-4), early stopping on **test** loss (patience 30, delta 0.0001), first 1,336 nodes train and last 572 test, transductive, no fixed seeds.")

st.header("Graphs")
a, b = st.columns(2)
a.markdown("**Organisational graph**: 1,908 nodes, 53,056 edges; reconstruction reported as an exact match. Rules connect all user-days of (1) supervisor and report, (2) users sharing a supervisor, (3) the same user.")
b.markdown("**Node-classification graph** (used by the models): 1,908 nodes, 207,576 edge entries, described as undirected. It is a different graph.")
fig("orggraph", "Figure 4.1: organisational graph and statistics")

st.header("Results: Track A (count-based)")
st.subheader("Table 5.1: Random Forest experiments")
rf = pd.DataFrame([("Balanced","0.50",.7778,.5641,.6539),("Resampled 1:1","-",.0811,.9414,.1493),("Resampled 1:2","-",.1216,.9158,.2147),("Weight 10","0.40",.3072,.8051,.4448),("Weight 15","0.15",.3812,.7582,.5073),("Weight 25","0.25",.5444,.6959,.6109),("Weight 50","0.50",.8626,.5750,.6901),("Weight 75","0.75",.9242,.2234,.3598),("Weight 90","0.90",.9230,.0439,.0839)], columns=["Configuration","Threshold","Precision","Recall","F1"])
table(rf.columns, rf.values); bars(rf, "Configuration", ["Precision","Recall","F1"], "Imbalance experiments", "Score")
st.warning("Unverified: Table 5.1 gives weight 10 at 0.40 as P 0.3072, R 0.8051, F1 0.4448, but the text and Table 5.2 give 0.7793, 0.6337, 0.6990. Weight 90 appears here but not in the listed weights.")
cm = pd.DataFrame([("Random Forest (w10, 0.40)",.7793,.6337,.6990,.6895,49,100),("Extra Trees",.8506,.4799,.6136,.6325,23,142),("XGBoost",.1701,.9158,.2869,.6979,1220,23),("HistGradientBoosting (0.30)",.9316,.6484,.7646,.7546,13,96),("AdaBoost",0,0,0,.0764,0,273)], columns=["Model","Precision","Recall","F1","PR-AUC","FP","FN"])
st.subheader("Table 5.2: supervised model comparison")
table(cm.columns, cm.values)
st.success("Best F1 (76.46%) and PR-AUC (75.46%): HistGradientBoosting. XGBoost has the highest recall (91.58%).")
st.caption("The report asks for the Random Forest PR-AUC (0.6895) to be rechecked. The table was assembled manually.")
bars(cm, "Model", ["Precision","Recall","F1","PR-AUC"], "Insider-class scores", "Score")
bars(cm, "Model", ["FP","FN"], "False positives and negatives (log scale; zero has no bar)", "Count", True)
fig("count_perf", "Figure 5.1")
th = pd.DataFrame([("0.50",.9661,.6264,.7600,171,6,102),("0.30",.9316,.6484,.7646,177,13,96)], columns=["Threshold","Precision","Recall","F1","TP","FP","FN"])
st.subheader("Table 5.3: HistGradientBoosting thresholds")
table(th.columns, th.values); bars(th, "Threshold", ["Precision","Recall","F1"], "Threshold comparison", "Score")
st.caption("The threshold was chosen on the test split, so it may be optimistic.")
st.warning("Isolation Forest: the report prints precision as 2.57 (unit unclear). It was fitted and evaluated on the full dataset, so it is not comparable.")

st.header("Results: Track B (graph-based)")
st.caption("Different units, class balance and split from Track A; do not rank across tracks.")
g = pd.DataFrame([("ResHybnet + LSTM",91.96,91.09,91.83,91.45),("ResHybnet + GRU",92.03,90.85,92.28,91.57),("GAT + LSTM",70.80,64.73,81.90,71.24)], columns=["Experiment","Accuracy","Precision","Recall","F1"])
st.subheader("Table 5.4: graph model comparison")
table(g.columns, g.values); bars(g, "Experiment", list(g.columns[1:]), "Graph models", "Score (%)")
st.success("ResHybnet + GRU is highest (accuracy 92.03%, F1 91.57%); the gap to LSTM is too small to call it better.")
fig("graph_perf", "Figure 5.2")
a, b = st.columns(2)
with a: fig("loss_a", "Figure 5.3: training loss (GRU / LSTM titles shown in image)")
with b: fig("loss_b", "Figure 5.3, continued")
st.subheader("Table 5.5: GAT round 10")
table(["TN","FP","FN","TP","Accuracy","Precision","Recall","F1"], [(191,113,14,254,"77.8%","69.2%","94.8%","80.0%")])
a, b = st.columns(2)
with a: chart(px.imshow([[191,113],[14,254]], x=["Pred 0","Pred 1"], y=["True 0","True 1"], text_auto=True, color_continuous_scale=["#F7F4F0",C[0]], title="Confusion matrix"), "True class")
with b: fig("confusion", "Figure 5.4")
st.caption("Round 9 had recall 32.09% and F1 42.16%. Table 5.4 is likely an average over rounds (unconfirmed).")

st.header("Predict from CSV (Track A, HistGradientBoosting)")
BEH = [x.strip() for v in F.values() for x in v.split(",")]
NUM, CAT = BEH + list("OCEAN"), ["role","functional_unit","department","team"]
st.caption("Needs the 25 columns: " + ", ".join(NUM + CAT) + ". Track B prediction is not connected: its inference code, checkpoints and graph files were not provided.")

@st.cache_resource
def load(): return joblib.load(MODEL), joblib.load(ENCODER)

def predict(df):
    model, enc = load()
    cat = df[CAT].fillna("Unknown")
    cat = cat[list(getattr(enc, "feature_names_in_", CAT))]
    Z = enc.transform(cat); Z = Z.toarray() if hasattr(Z, "toarray") else np.asarray(Z)
    X = pd.concat([df[NUM].apply(pd.to_numeric).fillna(0).reset_index(drop=True), pd.DataFrame(Z, columns=enc.get_feature_names_out())], axis=1)
    if X.shape[1] != 132: raise ValueError(f"Built {X.shape[1]} features; expected 132.")
    if hasattr(model, "feature_names_in_"): X = X[list(model.feature_names_in_)]
    elif ORDER.exists(): X = X[json.loads(ORDER.read_text())].to_numpy()
    else: raise ValueError("Training column order unknown: add models/feature_order.json.")
    return model.predict_proba(X)[:, 1]

missing = [str(p.relative_to(ROOT)) for p in (MODEL, ENCODER) if not p.exists()]
if missing: st.error("Prediction unavailable. Missing: " + ", ".join(missing))
up = st.file_uploader("Upload CSV", type="csv")
if up:
    try:
        df = pd.read_csv(up); st.dataframe(df.head(20))
        lack = [c for c in NUM + CAT if c not in df]
        if lack: st.error("Missing columns: " + ", ".join(lack))
        elif st.button("Predict", disabled=bool(missing), type="primary"):
            p = predict(df); out = df.assign(insider_probability=p, predicted_label=(p >= .30).astype(int))
            a, b = st.columns(2)
            a.metric("Predicted normal", int((out.predicted_label == 0).sum())); b.metric("Predicted insider", int(out.predicted_label.sum()))
            st.dataframe(out)
            st.download_button("Download predictions", out.to_csv(index=False), "predictions.csv", "text/csv")
    except Exception as e:
        st.error(f"Could not process this file or model: {e}")

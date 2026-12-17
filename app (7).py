from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

TITLE = ("Adaptive User Behaviour Analytics for Continuous Insider Threat "
         "Detection and Interpretable Risk Scoring")
SKY, NAVY, LAV, GREEN, AMBER, PINK = "#0284C7", "#14305C", "#8B7BD8", "#059669", "#D97706", "#DB2777"
COLORS = [SKY, PINK, AMBER, GREEN, LAV]
ROOT = Path(__file__).parent

st.set_page_config(page_title=TITLE, page_icon="🛡️", layout="wide")
st.markdown(f"""<style>
.stApp {{background:#E3F3FD; color:{NAVY};}}
header[data-testid="stHeader"] {{background:transparent;}}
.stApp h2,.stApp h3,.stApp p,.stApp li {{color:{NAVY};}}
.stApp h2 {{border-bottom:4px solid {SKY}; padding-bottom:.3rem; margin-top:2.2rem;}}
.hero {{background:{NAVY}; border-bottom:10px solid #38BDF8; border-radius:18px; padding:2rem;}}
.hero h1,.hero p {{color:white!important;}}
.kpis {{display:flex; flex-wrap:wrap; gap:12px; margin:14px 0;}}
.kpi {{flex:1 1 160px; background:white; border-top:6px solid; border-radius:12px; padding:14px;}}
.kpi b {{display:block; font-size:1.8rem;}}
.wrap {{overflow-x:auto; background:white; border-radius:12px; margin-bottom:16px;}}
.wrap table {{width:100%; border-collapse:collapse; color:{NAVY};}}
.wrap th {{background:#BAE6FD; text-align:left;}}
.wrap th,.wrap td {{padding:8px 12px; border:1px solid #DBEAFE;}}
.flag {{background:#FEF3C7; border-left:6px solid {AMBER}; border-radius:8px; padding:10px 14px; margin:10px 0;}}
</style>""", unsafe_allow_html=True)


def table(cols, rows):
    html = pd.DataFrame(rows, columns=cols).to_html(index=False, border=0)
    st.markdown(f'<div class="wrap">{html}</div>', unsafe_allow_html=True)


def kpis(items):
    cards = "".join(f'<div class="kpi" style="border-color:{COLORS[i % 5]}">{label}<b>{value}</b></div>'
                    for i, (label, value) in enumerate(items))
    st.markdown(f'<div class="kpis">{cards}</div>', unsafe_allow_html=True)


def flag(text):
    st.markdown(f'<div class="flag">⚠️ {text}</div>', unsafe_allow_html=True)


def show(fig, title, height=380, where=st):
    fig.update_layout(title=title, height=height, template="plotly_white",
                      font_color=NAVY, margin=dict(l=20, r=20, t=60, b=20))
    where.plotly_chart(fig, width="stretch", theme=None)


def donut(names, values, title, where):
    fig = go.Figure(go.Pie(labels=names, values=values, hole=.55, sort=False,
                           marker_colors=COLORS, textinfo="percent+value"))
    show(fig, title, where=where)


def bars(df, x, ys, title, log=False):
    fig = px.bar(df, x=x, y=ys, barmode="group", color_discrete_sequence=COLORS, log_y=log)
    fig.update_layout(legend_title="", xaxis_title="", yaxis_title="")
    show(fig, title)


def matrix(tn, fp, fn, tp, title, where):
    z = np.array([[tn, fp], [fn, tp]])
    fig = go.Figure(go.Heatmap(z=np.log10(z + 1), x=["Predicted 0", "Predicted 1"],
                               y=["True 0", "True 1"], text=z, texttemplate="%{text:,}",
                               colorscale="Blues", showscale=False, hoverinfo="x+y+text"))
    fig.update_yaxes(autorange="reversed")
    show(fig, title, 300, where)


st.markdown(f"""<div class="hero"><h1>{TITLE}</h1>
<p>Rabab Zehra (GQ0140, 24AIBEA147) and Aquib Husain (GQ0351, 24AIBEA145)<br>
Guide: Dr. Junaid Ali Reshi, Interdisciplinary Centre for Artificial Intelligence<br>
Zakir Husain College of Engineering &amp; Technology, Aligarh Muslim University, Nov. 2026</p></div>""",
            unsafe_allow_html=True)
kpis([("Users", "1,000"), ("Days", "501"), ("User-day records", "330,452"),
      ("Insider users", "70"), ("Insider user-days", "1,364 (0.41%)")])

st.header("Problem statement and objectives")
st.write("Insiders are authorised users, so their activity often looks like ordinary work. The task is to "
         "identify malicious insider records from logon, removable-device, web, email and file logs, "
         "together with psychometric and organisational information. It is a strongly imbalanced binary "
         "classification problem.")
st.markdown("""
- Construct a labelled daily user-level behavioural dataset from CERT r4.2.
- Evaluate supervised and unsupervised models; study resampling, class weights and thresholds.
- Reconstruct the employee-supervisor graph and verify it against the original.
- Extract compact features from daily sequences with LSTM and GRU autoencoders.
- Evaluate ResHybnet with LSTM and with GRU features.
- Evaluate a graph attention network (GAT) with LSTM features.
""")

flag("The title names the research direction. Real-time or continuous monitoring, operational risk scoring and SHAP/LIME explanations were not implemented or evaluated; they are future work.")

st.header("Methodology and workflow")
flow = [("Track A: count-based", ["CERT r4.2 logs", "Daily user-day counts", "Conventional ML", "Sampling, class weights, thresholds"]),
        ("Track B: sequence and graph", ["Organisational graph reconstruction", "Sequences (1908, 74, 25) + manual f1–f5", "LSTM / GRU autoencoder (5 features each)", "ResHybnet and GAT"])]
for col, (name, steps) in zip(st.columns(2), flow):
    col.subheader(name)
    col.markdown("\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1)))
st.graphviz_chart('''digraph { rankdir=LR; node [shape=box style="rounded,filled" fillcolor="#BAE6FD"];
"CERT r4.2" -> "Daily user-day counts" -> "Conventional ML" -> "Imbalance and threshold study";
"CERT r4.2" -> "Sequences + manual features" -> "LSTM / GRU autoencoder" -> "ResHybnet / GAT";
"CERT r4.2" -> "Organisational graph" -> "ResHybnet / GAT"; }''')
st.write("Both representations come from the CERT r4.2 source; the graph track uses 1,908 down-sampled user-day samples.")
st.write("The two tracks use different data units, splits and evaluation protocols, so their results are not directly comparable.")

st.header("Methods and algorithms")
methods = [
    ["Random Forest", "Averages decorrelated trees", "200 trees; balanced weights, 1:1 and 1:2 resampling, class weights, thresholds"],
    ["Extra Trees", "Trees with random split thresholds", "200 trees; class weight {0:1, 1:10}"],
    ["XGBoost", "Regularised gradient boosting", "300 estimators, depth 6, rate 0.05, subsample 0.8, colsample 0.8, scale_pos_weight, aucpr, hist"],
    ["HistGradientBoosting", "Histogram-based boosting", "max_iter 300, rate 0.05, 31 leaf nodes, L2 1.0"],
    ["AdaBoost", "Re-weights misclassified rows", "300 estimators, rate 0.05"],
    ["Isolation Forest", "Unsupervised anomaly isolation", "12 count features; contamination auto, then observed prevalence"],
    ["LSTM autoencoder", "Compresses sequences with gated memory", "5 latent features"],
    ["GRU autoencoder", "Simpler gated recurrent encoder", "5 latent features"],
    ["ResHybnet", "GCN + residual + CNN", "GCN 10→16→10, Conv1d 16 and 32, max pooling, 2 classes"],
    ["GAT", "Learns attention over neighbours", "4 heads × 16, then 1 head with 2 outputs; ELU, dropout"]
]
why = {
    "Random Forest": ("Tree baseline; main model for imbalance study", "F1 0.6990 at weight 10, t=0.40 (unverified, conflicts with Table 5.1)"),
    "Extra Trees": ("Further randomised tree ensemble", "F1 0.6136, PR-AUC 0.6325"),
    "XGBoost": ("Regularised boosting comparison", "F1 0.2869, recall 0.9158, PR-AUC 0.6979"),
    "HistGradientBoosting": ("Faster histogram-based boosting comparison", "F1 0.7646, PR-AUC 0.7546 (t=0.30)"),
    "AdaBoost": ("Sequential re-weighting ensemble comparison", "F1 0 at default threshold, PR-AUC 0.0764"),
    "Isolation Forest": ("Unsupervised view of anomalies", 'Precision stated as "2.57" (unit unconfirmed)'),
    "LSTM autoencoder": ("Capture temporal structure", "With ResHybnet: F1 91.45%"),
    "GRU autoencoder": ("Simpler alternative to LSTM", "With ResHybnet: F1 91.57%"),
    "ResHybnet": ("Use graph connections and keep node features", "Accuracy 91.96% (LSTM), 92.03% (GRU)"),
    "GAT": ("Alternative attention-based graph model", "Accuracy 70.80%, F1 71.24%"),
}
table(["Method", "What it is", "How it was used", "Why it was used", "Reported result"],
      [m + list(why[m[0]]) for m in methods])
st.subheader("Class imbalance handling and thresholds")
table(["Technique", "Settings", "Purpose"], [
    ["Resampling", "Training ratio 1:1 and 1:2", "Change the class ratio"],
    ["Class weights", "Positive weight 5 to 100; balanced", "Penalise missed insiders more"],
    ["Threshold sweep", "0.10 to 0.90", "Trade false alarms against missed insiders"]])

st.header("A. Count-based behavioural data")
st.write("CERT r4.2 logon, device, HTTP, email and file logs aggregated so that one row is one user on one day.")
kpis([("User-day records", "330,452"), ("Normal user-days", "329,088 (99.59%)"), ("Insider user-days", "1,364 (0.41%)"),
      ("Model input features", "132"), ("Train / test rows", "264,361 / 66,091")])
c1, c2 = st.columns(2)
donut(["Non-insider", "Insider"], [329088, 1364], "User-day classes", c1)
donut(["Train", "Test"], [264361, 66091], "Stratified 80:20 split", c2)
st.write("A row is labelled insider when its user is an r4.2 insider and the day falls within that insider's start and end dates.")
table(["Partition", "Rows", "Insider", "Non-insider", "Features"],
      [["Training", "264,361", "1,091", "263,270", 132], ["Test", "66,091", "273", "65,818", 132],
       ["Total", "330,452", "1,364", "329,088", 27]])
flag("Report inconsistency: Table 3.2 gives 27 features in the Total row but 132 for train and test.")

st.subheader("Preprocessing and feature engineering")
table(["Source", "Daily features"], [
    ["Logon", "logon_count, logoff_count, after_hours_activity_count, unique_pc_count"],
    ["Device (USB)", "usb_connect_count, usb_disconnect_count, after_hours_usb_activity_count, unique_usb_pc_count"],
    ["HTTP", "web_activity_count, after_hours_web_activity_count"],
    ["Email", "email_count, after_hours_email_count, total_email_size, attachment_count"],
    ["File", "file_activity_count, after_hours_file_activity_count (unique_file_count computed, then dropped)"]])
st.markdown("""
- After-hours means before 08:00 or at/after 18:00. Large logs were read in 100,000-row chunks.
- Sources were left-joined on user and day; missing activity was filled with 0 (330,452 × 18).
- Psychometric (O, C, E, A, N) and LDAP attributes were added; missing role, functional_unit, department and team became "Unknown" (330,452 × 29).
- user, day, is_insider and business_unit were excluded from inputs. One-hot encoding was fitted on training data only, giving 132 features. Split: stratified 80:20, random_state=42.
""")

st.subheader("Count-based model performance")
kpis([("Best F1 (HGB)", "0.7646"), ("Best PR-AUC (HGB)", "0.7546"), ("Highest recall (XGBoost)", "0.9158"),
      ("HGB false positives / negatives", "13 / 96")])
models = pd.DataFrame([["Random Forest* (w=10, t=0.40)", .7793, .6337, .6990, .6895, 49, 100],
                       ["Extra Trees", .8506, .4799, .6136, .6325, 23, 142],
                       ["XGBoost", .1701, .9158, .2869, .6979, 1220, 23],
                       ["HistGradientBoosting (t=0.30)", .9316, .6484, .7646, .7546, 13, 96],
                       ["AdaBoost", 0, 0, 0, .0764, 0, 273]],
                      columns=["Model", "Precision", "Recall", "F1", "PR-AUC", "FP", "FN"])
table(models.columns, models.values.tolist())
st.caption("* Random Forest weight-10 values are unverified: the report conflicts with itself.")
bars(models, "Model", ["Precision", "Recall", "F1", "PR-AUC"], "Insider-class scores")
bars(models, "Model", ["FP", "FN"], "False positives and false negatives (log scale; 0 is not drawn)", log=True)
flag("The report says the Random Forest PR-AUC (0.6895) should be rechecked. Thresholds were explored on the test split, and this comparison table was assembled by hand.")

st.subheader("Confusion matrices")
st.caption("Derived from the report's FP and FN with 273 insider and 65,818 non-insider test rows. Shading uses a log scale.")
cols = st.columns(3)
for i, r in enumerate(models.itertuples(index=False)):
    matrix(65818 - r.FP, r.FP, r.FN, 273 - r.FN, r.Model, cols[i % 3])

st.subheader("Random Forest imbalance experiments")
rf = [["Balanced weights", "0.50", .7778, .5641, .6539], ["Resampled 1:1", "-", .0811, .9414, .1493],
      ["Resampled 1:2", "-", .1216, .9158, .2147], ["Weight 10", "0.40", .3072, .8051, .4448],
      ["Weight 15", "0.15", .3812, .7582, .5073], ["Weight 25", "0.25", .5444, .6959, .6109],
      ["Weight 50", "0.50", .8626, .5750, .6901], ["Weight 75", "0.75", .9242, .2234, .3598],
      ["Weight 90", "0.90", .9230, .0439, .0839]]
rf_df = pd.DataFrame(rf, columns=["Configuration", "Threshold", "Precision", "Recall", "F1"])
table(rf_df.columns, rf)
flag("Unresolved conflict for weight 10 at threshold 0.40: Table 5.1 gives precision 0.3072, recall 0.8051, F1 0.4448, while Section 5.1.1 and Table 5.2 give 0.7793, 0.6337, 0.6990.")
flag("Table 4.1 lists class weights up to 100 (not 90), while Table 5.1 reports weight 90.")
bars(rf_df, "Configuration", ["Precision", "Recall", "F1"], "Random Forest experiments (Table 5.1)")

st.subheader("HistGradientBoosting threshold comparison")
hgb = pd.DataFrame([["0.30", .9316, .6484, .7646, 177, 13, 96], ["0.50", .9661, .6264, .7600, 171, 6, 102]],
                   columns=["Threshold", "Precision", "Recall", "F1", "TP", "FP", "FN"])
table(hgb.columns, hgb.values.tolist())
fig = px.line(hgb, x="Threshold", y=["Precision", "Recall", "F1"], markers=True, color_discrete_sequence=COLORS)
show(fig, "Two reported thresholds")

st.subheader("Isolation Forest")
st.write("Fitted and evaluated on the full dataset using true prevalence, so it is not comparable with the models above.")
flag('The report states "precision is 2.57". Precision cannot exceed 1; the unit (possibly %) is unconfirmed.')

st.header("B. Sequence-based and graph-based data")
st.write("Daily activity from the same CERT r4.2 source organised as sequences, then classified as nodes of a graph.")
kpis([("Sequence records / nodes", "1,908"), ("Time steps", "74"), ("Attributes per step", "25"),
      ("Node features", "5 manual + 5 recurrent"), ("Node graph edge entries", "207,576")])
c1, c2 = st.columns(2)
donut(["Train", "Test"], [1336, 572], "Node split", c1)
donut(["Class 0", "Class 1"], [304, 268], "Test node classes", c2)
st.caption("The report does not list the names of the 25 attributes or define f1 to f5.")
st.subheader("Autoencoder results")
st.caption("Minimum loss per round, from the repository's result files.")
ae = {"LSTM": "lstm_feature_extraction_result/perform_result_seq74.csv",
      "GRU": "gru_feature_extraction_result/gru_perform_result_seq74.csv"}
for col, (name, path) in zip(st.columns(2), ae.items()):
    if (ROOT / path).exists():
        d = pd.read_csv(ROOT / path)
        d["round"] += 1
        col.write(f"{name} autoencoder")
        col.dataframe(d, hide_index=True)
    else:
        col.info(f"{name} result file is not available.")

st.subheader("Graph construction and experimental setup")
st.write("Jupyter notebooks with pandas, scikit-learn, XGBoost, PyTorch (GCNConv, GATConv).")
table(["Graph setting", "Value"], [["Rounds", 10], ["Maximum epochs", "1,000"], ["Optimiser", "Adam"],
      ["Learning rate", 0.01], ["Weight decay", "5e-4"], ["Early stopping", "Patience 30, delta 0.0001, test loss"],
      ["Loss", "NLLLoss on log-softmax"], ["Node split", "1,336 train / 572 test (transductive)"], ["Random seeds", "Not set"]])
table(["Graph", "Nodes", "Edge entries"], [["Organisational (reconstructed, exact match reported)", "1,908", "53,056"],
                                          ["Node classification", "1,908", "207,576"]])
st.write("Organisational graph rules: connect user-days of (1) a user and their supervisor, (2) users sharing a supervisor, (3) the same user.")
table(["Feature table columns (1908 × 15)", "Model input"], [["index, date_index, user_index, date, label", "No"],
      ["f1–f5 (manual)", "Yes"], ["5 LSTM or 5 GRU features", "Yes"]])

st.subheader("Organisational graph edges by rule")
table(["Rule", "Edges"], [["Supervisor relationship", "2,324"], ["Common supervisor", "37,879"],
                         ["Same user", "12,853"], ["Combined unique edges", "53,056"]])
bars(pd.DataFrame({"Rule": ["Supervisor", "Common supervisor", "Same user"], "Edges": [2324, 37879, 12853]}),
     "Rule", ["Edges"], "Edges from each rule (Figure 4.1; rules overlap)")

st.subheader("Graph model results")
graph = pd.DataFrame([["ResHybnet + LSTM", 91.96, 91.09, 91.83, 91.45], ["ResHybnet + GRU", 92.03, 90.85, 92.28, 91.57],
                      ["GAT + LSTM", 70.80, 64.73, 81.90, 71.24]],
                     columns=["Experiment", "Accuracy %", "Precision %", "Recall %", "F1 %"])
table(graph.columns, graph.values.tolist())
bars(graph, "Experiment", list(graph.columns[1:]), "Graph model comparison (%)")

st.subheader("Round-by-round results from the GitHub repository")
files = {"ResHybnet + LSTM": "ResHybnet_results/CNN_GCN_manual+lstm_seq74_YES_result.csv",
         "ResHybnet + GRU": "ResHybnet_results/CNN_GCN_manual+gru_seq74_YES_result.csv",
         "GAT + LSTM": "GAT_results/GAT_manual+lstm_seq74_result.csv"}
runs = [pd.read_csv(ROOT / p).assign(Experiment=n) for n, p in files.items() if (ROOT / p).exists()]
if runs:
    runs = pd.concat(runs)
    runs["Round"] = runs["round"] + 1
    for metric, label in [("test_acc", "Accuracy"), ("test_f1", "F1"), ("test_rec", "Recall")]:
        show(px.line(runs, x="Round", y=metric, color="Experiment", markers=True,
                     color_discrete_sequence=COLORS), f"{label} by round", 320)
else:
    st.info("Result CSV files were not found next to app.py.")

st.subheader("Autoencoder training loss")
st.caption("From the repository's training logs, rounds 1 to 5.")
rnd = st.selectbox("Autoencoder training round", [1, 2, 3, 4, 5])
logs = {"LSTM": f"lstm_feature_extraction_result/logs/seq74_{rnd - 1}round_history.csv",
        "GRU": f"gru_feature_extraction_result/logs/gru_seq74_{rnd - 1}round_history.csv"}
for col, (name, path) in zip(st.columns(2), logs.items()):
    if (ROOT / path).exists():
        fig = px.line(pd.read_csv(ROOT / path), x="epoch", y=["training_loss", "monitoring_loss"],
                      color_discrete_sequence=[SKY, PINK])
        fig.update_layout(legend_title="", legend_orientation="h")
        show(fig, f"{name} autoencoder, round {rnd}", where=col)
    else:
        col.info(f"{name} training log is not available.")

st.subheader("GAT round 10 confusion matrix")
c1, c2 = st.columns(2)
matrix(191, 113, 14, 254, "GAT + LSTM, round 10", c1)
with c2:
    table(["Accuracy", "Precision", "Recall", "F1"], [["77.8%", "69.2%", "94.8%", "80.0%"]])
    st.write("Round 9 had recall 32.09% and F1 42.16%. ResHybnet confusion matrices are not given in the report.")

st.header("Research findings")
st.markdown("""
- HistGradientBoosting gave the best balance but still missed 96 of 273 insider rows.
- XGBoost found most insider rows but raised 1,220 false alarms.
- AdaBoost predicted no insider rows at the default threshold; its PR-AUC is still above the prevalence baseline (about 0.0041).
- LSTM and GRU features performed comparably; the experiments do not show that either is better.
- GAT was lower and less stable. This does not prove attention models are worse for this task.
- Count-based and graph-based numbers should not be ranked against each other.
""")

st.header("Limitations")
st.markdown("""
- Test data influenced early stopping, checkpoint selection and threshold exploration.
- Graph training is transductive; it does not show generalisation to unseen users.
- Isolation Forest was not a held-out evaluation. Graph random seeds were not set.
- The count-based comparison table was assembled manually. CERT r4.2 is synthetic.
- Graph metric averaging and some definitions remain to be confirmed in the report.
- Interpretability, operational risk scoring and continuous monitoring were not evaluated.
""")

st.header("Future scope")
st.markdown("""
- Separate training, validation and test sets; repeated seeded runs; temporal and inductive splits.
- SHAP or LIME explanations and GAT attention analysis.
- Calibrated risk scores and analyst alert budgets.
- Periodic retraining on streaming logs, including behaviour drift.
- GAT tuning and residual connections, other graph models, combined predictions.
- Other CERT releases and real organisational data.
""")

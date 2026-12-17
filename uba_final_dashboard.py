import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import joblib

st.set_page_config(page_title="UBA | Research Dashboard", page_icon="🛡️", layout="wide")

# Report-transcribed results. Track A and Track B are different experimental tracks.
COUNT = pd.DataFrame([
    ["Random Forest",77.93,63.37,69.90,68.95,49,100],
    ["Extra Trees",85.06,47.99,61.36,63.25,23,142],
    ["XGBoost",17.01,91.58,28.69,69.79,1220,23],
    ["HistGradientBoosting",93.16,64.84,76.46,75.46,13,96],
    ["AdaBoost",0.00,0.00,0.00,7.64,0,273],
], columns=["Model","Precision","Recall","F1-score","PR-AUC","False Positives","False Negatives"])
RF = pd.DataFrame([
    ["Balanced class weights","0.50",77.78,56.41,65.39],
    ["Resampling 1:1","—",8.11,94.14,14.93],
    ["Resampling 1:2","—",12.16,91.58,21.47],
    ["Positive weight 10","0.40",30.72,80.51,44.48],
    ["Positive weight 15","0.15",38.12,75.82,50.73],
    ["Positive weight 25","0.25",54.44,69.59,61.09],
    ["Positive weight 50","0.50",86.26,57.50,69.01],
    ["Positive weight 75","0.75",92.42,22.34,35.98],
    ["Positive weight 90","0.90",92.30,4.39,8.39],
], columns=["Experiment","Threshold","Precision","Recall","F1-score"])
HGB = pd.DataFrame([
    ["0.50 (default)",96.61,62.64,76.00,171,6,102],
    ["0.30 (test-sweep best F1)",93.16,64.84,76.46,177,13,96],
], columns=["Threshold","Precision","Recall","F1-score","TP","FP","FN"])
GRAPH = pd.DataFrame([
    ["ResHybnet + LSTM",91.96,91.09,91.83,91.45],
    ["ResHybnet + GRU",92.03,90.85,92.28,91.57],
    ["GAT + LSTM",70.80,64.73,81.90,71.24],
], columns=["Experiment","Accuracy","Precision","Recall","F1-score"])
CM = [[191,113],[14,254]]

# Burgundy / charcoal / ivory / muted gold
BURGUNDY="#6D1F36"; CHARCOAL="#202124"; IVORY="#F7F4F0"; GOLD="#C4A46A"; GREY="#E6E2DE"
PLOT = [BURGUNDY, GOLD, CHARCOAL, "#9A7180", "#B9A58A"]
st.markdown(f"""
<style>
.stApp {{background:{IVORY}; color:{CHARCOAL}}}
.block-container {{max-width:1250px;padding-top:1.4rem;padding-bottom:2rem}}
[data-testid="stHeader"] {{background:{IVORY}}}
.hero {{background:{CHARCOAL};border-left:8px solid {BURGUNDY};padding:1.45rem 1.7rem;border-radius:12px;margin-bottom:1rem}}
.hero h1 {{color:{IVORY};font-size:clamp(1.4rem,2.8vw,2.25rem);line-height:1.2;margin:0}}
.hero p {{color:#D8D2CC;margin:.55rem 0 0;font-size:.92rem}}
.kpi {{background:white;border:1px solid {GREY};border-top:3px solid {BURGUNDY};padding:.85rem 1rem;border-radius:10px}}
.kpi small {{color:#6D6661;font-weight:600}}
.kpi strong {{display:block;font-size:1.55rem;color:{CHARCOAL};margin-top:.2rem}}
h2 {{color:{BURGUNDY};font-size:1.25rem;padding-top:.3rem}}
hr {{border:none;border-top:1px solid {GREY};margin:1.1rem 0}}
[data-testid="stDataFrame"] {{border:1px solid {GREY};border-radius:9px}}
</style>
""", unsafe_allow_html=True)

def kpi(col, label, value):
    col.markdown(f'<div class="kpi"><small>{label}</small><strong>{value}</strong></div>', unsafe_allow_html=True)
def pct(df, cols):
    return df.style.format({c:"{:.2f}%" for c in cols})
def section(title):
    st.markdown(f"<h2>{title}</h2>", unsafe_allow_html=True)

st.markdown(f'''<div class="hero"><h1>Adaptive User Behaviour Analytics for Continuous Insider Threat Detection and Interpretable Risk Scoring</h1><p>Research performance dashboard · CERT r4.2 · Count-based ML and sequence/graph experiments</p></div>''', unsafe_allow_html=True)

# Compact summary KPIs
k=st.columns(5)
for c,l,v in zip(k,["Daily records","Users","Observation","Insider-period rows","Sequence / graph nodes"],["330,452","1,000","501 days","1,364 (0.41%)","1,908"]): kpi(c,l,v)

section("Methods used")
method_cols=st.columns(3)
method_cols[0].markdown("**Count-based ML**\n\nRandom Forest · Extra Trees · XGBoost · HistGradientBoosting · AdaBoost · Isolation Forest")
method_cols[1].markdown("**Sequence learning**\n\nLSTM Autoencoder · GRU Autoencoder · 74 time steps · 5 learned features")
method_cols[2].markdown("**Graph learning & experiments**\n\nResHybnet (2 GCN layers + residual + 1D CNN) · GAT · class weighting · resampling · threshold tuning")
st.caption("Track A and Track B are separate experimental representations derived from CERT r4.2; their scores are not one directly comparable leaderboard.")

section("Track A · Count-based model performance")
sel=st.selectbox("Compare metric",["F1-score","Precision","Recall","PR-AUC"],key="a_metric")
sorted_a=COUNT.sort_values(sel)
fig=px.bar(sorted_a,x=sel,y="Model",orientation="h",text=sel,color=sel,color_continuous_scale=["#D8C9C2",GOLD,BURGUNDY],range_x=[0,100])
fig.update_traces(texttemplate="%{x:.2f}%",textposition="outside",cliponaxis=False)
fig.update_layout(height=330,margin=dict(l=5,r=30,t=20,b=5),coloraxis_showscale=False,xaxis_title=f"{sel} (%)",yaxis_title="")
st.plotly_chart(fig,use_container_width=True)
st.dataframe(pct(COUNT,["Precision","Recall","F1-score","PR-AUC"]),use_container_width=True,hide_index=True)
err=COUNT.melt(id_vars="Model",value_vars=["False Positives","False Negatives"],var_name="Error",value_name="Records")
f=px.bar(err,x="Model",y="Records",color="Error",barmode="group",color_discrete_sequence=[GOLD,BURGUNDY])
f.update_layout(height=290,margin=dict(t=15,b=5),xaxis_title="",legend_title="")
st.plotly_chart(f,use_container_width=True)
st.caption("Report inconsistency retained: the Random Forest row in the final comparison differs from the separate class-weight experiment table. Values are not silently reconciled.")

with st.expander("Random Forest · class-imbalance experiments"):
    rf_metric=st.selectbox("Metric",["F1-score","Precision","Recall"],key="rfm")
    rf_sorted=RF.sort_values(rf_metric)
    f=px.bar(rf_sorted,x=rf_metric,y="Experiment",orientation="h",text=rf_metric,color=rf_metric,color_continuous_scale=["#D8C9C2",GOLD,BURGUNDY],range_x=[0,100])
    f.update_traces(texttemplate="%{x:.2f}%",textposition="outside")
    f.update_layout(height=390,margin=dict(t=10,b=5),coloraxis_showscale=False,xaxis_title=f"{rf_metric} (%)")
    st.plotly_chart(f,use_container_width=True)
    st.dataframe(pct(RF,["Precision","Recall","F1-score"]),use_container_width=True,hide_index=True)
with st.expander("HistGradientBoosting · threshold comparison"):
    st.dataframe(pct(HGB,["Precision","Recall","F1-score"]),use_container_width=True,hide_index=True)
    h=HGB.melt(id_vars="Threshold",value_vars=["Precision","Recall","F1-score"],var_name="Metric",value_name="Percent")
    f=px.bar(h,x="Threshold",y="Percent",color="Metric",barmode="group",color_discrete_sequence=[BURGUNDY,GOLD,CHARCOAL])
    f.update_layout(height=280,margin=dict(t=10,b=5),yaxis_title="Percent")
    st.plotly_chart(f,use_container_width=True)

section("Track B · Sequence and graph model performance")
gm=st.selectbox("Compare graph metric",["F1-score","Accuracy","Precision","Recall"],key="g_metric")
gs=GRAPH.sort_values(gm)
f=px.bar(gs,x=gm,y="Experiment",orientation="h",text=gm,color=gm,color_continuous_scale=["#D8C9C2",GOLD,BURGUNDY],range_x=[0,100])
f.update_traces(texttemplate="%{x:.2f}%",textposition="outside")
f.update_layout(height=300,margin=dict(t=10,b=5),coloraxis_showscale=False,xaxis_title=f"{gm} (%)")
st.plotly_chart(f,use_container_width=True)
st.dataframe(pct(GRAPH,["Accuracy","Precision","Recall","F1-score"]),use_container_width=True,hide_index=True)
cm1,cm2=st.columns([1,1.2])
with cm1:
    st.markdown("**GAT · Round-10 confusion matrix**")
    f=go.Figure(go.Heatmap(z=CM,x=["Predicted normal","Predicted insider"],y=["Actual normal","Actual insider"],text=CM,texttemplate="%{text}",colorscale=[[0,IVORY],[.5,GOLD],[1,BURGUNDY]]))
    f.update_layout(height=300,margin=dict(t=15,b=5))
    st.plotly_chart(f,use_container_width=True)
with cm2:
    st.markdown("**Track B dataset facts**")
    st.dataframe(pd.DataFrame([["Sequence tensor","1,908 × 74 × 25"],["Final feature table","1,908 × 15"],["Graph split","1,336 train / 572 test"],["Organisational graph","1,908 nodes; 53,056 edge entries"],["Node-classification graph","1,908 nodes; 207,576 edge entries"]],columns=["Item","Reported value"]),use_container_width=True,hide_index=True)
st.caption("GAT confusion matrix is a single Round-10 result, not the aggregate GAT metrics shown above.")

section("CSV upload · Model prediction")
st.write("Upload a feature CSV. Prediction is enabled only when a compatible trained model bundle is present in the `models/` folder.")
model_dir=Path("models")
model_files=[]
if model_dir.exists():
    model_files=sorted(list(model_dir.glob("*.joblib"))+list(model_dir.glob("*.pkl")))
up=st.file_uploader("Upload CSV file",type=["csv"],key="predict_csv")
if up is not None:
    try:
        data=pd.read_csv(up)
        a,b,c=st.columns(3)
        kpi(a,"Uploaded records",f"{len(data):,}")
        kpi(b,"Columns",f"{len(data.columns):,}")
        kpi(c,"Missing values",f"{int(data.isna().sum().sum()):,}")
        st.dataframe(data.head(8),use_container_width=True,hide_index=True)
        if not model_files:
            st.warning("No trained model bundle (.joblib/.pkl) was found in models/. Upload and preview work, but predictions are disabled to avoid fabricated results. Add a compatible saved pipeline/model bundle to enable Predict.")
        else:
            chosen=st.selectbox("Select trained model",[p.name for p in model_files])
            if st.button("Predict",type="primary"):
                bundle=joblib.load(model_dir/chosen)
                # Supported bundle formats: sklearn Pipeline, or dict with pipeline/model and optional feature_columns.
                pipeline=bundle.get("pipeline",bundle.get("model")) if isinstance(bundle,dict) else bundle
                required=bundle.get("feature_columns") if isinstance(bundle,dict) else None
                if pipeline is None:
                    st.error("Model bundle must contain a fitted sklearn pipeline or a dict with 'pipeline'/'model'.")
                elif required and not set(required).issubset(data.columns):
                    st.error("Missing required model features: "+", ".join(sorted(set(required)-set(data.columns))))
                else:
                    X=data[required] if required else data
                    preds=pipeline.predict(X)
                    result=data.copy()
                    result["Prediction"]=["Suspicious / Potential insider activity" if str(x) in ["1","True","true"] or x==1 else "Normal activity" for x in preds]
                    if hasattr(pipeline,"predict_proba"):
                        probs=pipeline.predict_proba(X)
                        if getattr(probs,"ndim",0)==2 and probs.shape[1]>=2:
                            result["Insider probability"] = probs[:,1]
                    st.session_state["uba_predictions"]=result
        if "uba_predictions" in st.session_state:
            result=st.session_state["uba_predictions"]
            counts=result["Prediction"].value_counts().rename_axis("Prediction").reset_index(name="Records")
            p1,p2=st.columns(2)
            kpi(p1,"Normal predictions",f"{int((result['Prediction']=='Normal activity').sum()):,}")
            kpi(p2,"Potential insider predictions",f"{int((result['Prediction']!='Normal activity').sum()):,}")
            pie=px.pie(counts,names="Prediction",values="Records",hole=.58,color_discrete_sequence=[GOLD,BURGUNDY])
            pie.update_layout(height=300,margin=dict(t=10,b=5))
            st.plotly_chart(pie,use_container_width=True)
            st.dataframe(result,use_container_width=True,hide_index=True)
            st.download_button("Download predictions CSV",result.to_csv(index=False).encode("utf-8"),"uba_predictions.csv","text/csv")
    except Exception as e:
        st.error(f"Could not process this CSV/model: {e}")

st.caption("Metrics transcribed from the supplied project report. Uploaded-file predictions require a genuine compatible trained model bundle; no synthetic predictions are generated.")

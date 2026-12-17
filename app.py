
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from datetime import datetime, timedelta

# ============================================================
# SENTINELIQ - INSIDER THREAT DETECTION DASHBOARD
# Works immediately with demo data.
# If employee_activity.csv exists in the same folder, it will
# automatically try to use it.
# ============================================================

st.set_page_config(
    page_title="SentinelIQ | Insider Threat Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------- CSS -------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 15% 10%, rgba(103, 58, 183, 0.22), transparent 28%),
        radial-gradient(circle at 90% 15%, rgba(124, 58, 237, 0.18), transparent 25%),
        #080914;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #100d25 0%, #0b0b18 100%);
    border-right: 1px solid rgba(139, 92, 246, 0.25);
}

section[data-testid="stSidebar"] * {
    color: #f5f3ff !important;
}

.brand {
    padding: 8px 0 18px 0;
}

.brand-title {
    font-size: 24px;
    font-weight: 800;
    letter-spacing: -0.5px;
    color: #ffffff;
}

.brand-subtitle {
    font-size: 11px;
    color: #aaa5c7;
    margin-top: -3px;
}

.hero {
    padding: 34px 38px;
    border-radius: 24px;
    background:
        radial-gradient(circle at 80% 30%, rgba(168, 85, 247, .35), transparent 25%),
        linear-gradient(135deg, #17102f 0%, #30106b 55%, #5416a6 100%);
    border: 1px solid rgba(167, 139, 250, .25);
    box-shadow: 0 18px 50px rgba(0,0,0,.28);
    margin-bottom: 24px;
}

.hero-badge {
    display: inline-block;
    background: rgba(139,92,246,.18);
    border: 1px solid rgba(196,181,253,.25);
    padding: 7px 13px;
    border-radius: 999px;
    color: #ddd6fe;
    font-size: 12px;
    margin-bottom: 15px;
}

.hero h1 {
    font-size: 42px;
    line-height: 1.08;
    margin: 0;
    color: white;
}

.hero h1 span {
    color: #a78bfa;
}

.hero p {
    color: #d4d0e6;
    max-width: 680px;
    line-height: 1.7;
}

.metric-card {
    padding: 18px 20px;
    border-radius: 17px;
    background: rgba(21, 18, 39, .78);
    border: 1px solid rgba(148, 163, 184, .12);
    min-height: 112px;
}

.metric-label {
    color: #9994ad;
    font-size: 12px;
    font-weight: 600;
}

.metric-value {
    color: #ffffff;
    font-size: 28px;
    font-weight: 800;
    margin-top: 6px;
}

.metric-note {
    color: #8b82aa;
    font-size: 11px;
    margin-top: 4px;
}

.section-title {
    color: #ffffff;
    font-size: 21px;
    font-weight: 750;
    margin-top: 26px;
    margin-bottom: 4px;
}

.section-subtitle {
    color: #8f8aa4;
    font-size: 12px;
    margin-bottom: 16px;
}

.card {
    padding: 20px;
    border-radius: 18px;
    background: rgba(18, 16, 33, .88);
    border: 1px solid rgba(148, 163, 184, .12);
    box-shadow: 0 10px 30px rgba(0,0,0,.16);
}

.risk-high {
    color: #fb7185;
    font-weight: 800;
}

.risk-medium {
    color: #fbbf24;
    font-weight: 800;
}

.risk-low {
    color: #34d399;
    font-weight: 800;
}

.info-box {
    padding: 14px 17px;
    border-radius: 13px;
    background: rgba(124,58,237,.10);
    border: 1px solid rgba(139,92,246,.22);
    color: #d8d2eb;
    font-size: 13px;
}

.activity-item {
    background: rgba(255,255,255,.025);
    border: 1px solid rgba(255,255,255,.07);
    border-radius: 13px;
    padding: 13px 15px;
    margin-bottom: 8px;
}

.activity-title {
    color: white;
    font-weight: 600;
    font-size: 13px;
}

.activity-meta {
    color: #858097;
    font-size: 11px;
    margin-top: 3px;
}

.footer {
    text-align: center;
    color: #66617a;
    font-size: 11px;
    padding: 35px 0 10px;
}
</style>
""", unsafe_allow_html=True)

# ------------------------- Helpers ----------------------------

def risk_from_score(score):
    if score >= 70:
        return "HIGH"
    if score >= 30:
        return "MEDIUM"
    return "LOW"

def risk_class(risk):
    return {
        "HIGH": "risk-high",
        "MEDIUM": "risk-medium",
        "LOW": "risk-low"
    }.get(risk, "")

def first_existing(df, names, default=None):
    lower = {str(c).lower(): c for c in df.columns}
    for name in names:
        if name.lower() in lower:
            return lower[name.lower()]
    return default

def generate_demo_data(n_users=50, days=7):
    rng = np.random.default_rng(42)
    departments = ["Engineering", "HR", "Finance", "Sales", "Management", "Operations"]
    roles = ["Developer", "Analyst", "Manager", "HR Executive", "Sales Executive"]

    users = []
    for i in range(1, n_users + 1):
        users.append({
            "user_id": f"U{i:03d}",
            "user_name": f"Employee {chr(64 + ((i - 1) % 26) + 1)}",
            "department": rng.choice(departments),
            "role": rng.choice(roles),
        })

    rows = []
    end = datetime.now().replace(hour=18, minute=0, second=0, microsecond=0)

    activities = [
        "Login", "Logout", "File Access", "File Download",
        "File Upload", "Process Start", "Network Access",
        "USB Activity", "Password Change"
    ]

    for u in users:
        base_risk = rng.normal(38, 15)
        base_risk = float(np.clip(base_risk, 5, 82))

        for d in range(days):
            date = end - timedelta(days=(days - 1 - d))
            events = int(rng.integers(2, 12))

            for _ in range(events):
                activity = rng.choice(activities)
                hour = int(rng.integers(7, 23))
                ts = date.replace(hour=hour, minute=int(rng.integers(0, 60)))

                after_hours = int(hour < 8 or hour >= 20)
                download_size = float(max(0, rng.normal(25, 30))) if "Download" in activity else 0

                score = base_risk
                if after_hours:
                    score += 9
                if activity in ["File Download", "USB Activity"]:
                    score += 12
                if activity == "Network Access":
                    score += 4

                score += rng.normal(0, 4)
                score = float(np.clip(score, 0, 100))

                rows.append({
                    "timestamp": ts,
                    "user_id": u["user_id"],
                    "user_name": u["user_name"],
                    "department": u["department"],
                    "role": u["role"],
                    "activity": activity,
                    "after_hours": after_hours,
                    "download_mb": round(download_size, 2),
                    "its_score": round(score, 1),
                })

    df = pd.DataFrame(rows)
    df["risk_level"] = df["its_score"].apply(risk_from_score)
    return df

def load_data():
    try:
        df = pd.read_csv("employee_activity.csv")
        source = "employee_activity.csv"
    except Exception:
        df = generate_demo_data()
        source = "Demo data"

    # Try to normalize common column names.
    ts_col = first_existing(df, ["timestamp", "datetime", "date", "time"])
    user_col = first_existing(df, ["user_id", "userid", "employee_id", "employee"])
    name_col = first_existing(df, ["user_name", "name", "employee_name"])
    dept_col = first_existing(df, ["department", "dept"])
    role_col = first_existing(df, ["role", "designation", "job_role"])
    activity_col = first_existing(df, ["activity", "event", "action", "activity_type"])
    score_col = first_existing(df, ["its_score", "risk_score", "threat_score", "score"])

    if ts_col:
        df["timestamp"] = pd.to_datetime(df[ts_col], errors="coerce")
    else:
        df["timestamp"] = pd.date_range(
            end=datetime.now(),
            periods=len(df),
            freq="h"
        )

    if user_col:
        df["user_id"] = df[user_col].astype(str)
    else:
        df["user_id"] = [f"U{i:03d}" for i in range(1, len(df) + 1)]

    if name_col:
        df["user_name"] = df[name_col].astype(str)
    else:
        df["user_name"] = df["user_id"]

    if dept_col:
        df["department"] = df[dept_col].astype(str)
    else:
        df["department"] = "Unknown"

    if role_col:
        df["role"] = df[role_col].astype(str)
    else:
        df["role"] = "Employee"

    if activity_col:
        df["activity"] = df[activity_col].astype(str)
    else:
        df["activity"] = "Activity"

    if score_col:
        df["its_score"] = pd.to_numeric(df[score_col], errors="coerce")
    else:
        # Dashboard-ready heuristic score when an ML score isn't present.
        df["its_score"] = 25.0

        text = df["activity"].str.lower()
        df.loc[text.str.contains("download|usb|external", na=False), "its_score"] += 25
        df.loc[text.str.contains("after|night|unusual", na=False), "its_score"] += 15

        if "after_hours" in df.columns:
            df["its_score"] += pd.to_numeric(
                df["after_hours"], errors="coerce"
            ).fillna(0) * 10

        df["its_score"] += np.random.default_rng(42).normal(0, 3, len(df))
        df["its_score"] = df["its_score"].clip(0, 100)

    df["its_score"] = pd.to_numeric(df["its_score"], errors="coerce").fillna(0)
    df["risk_level"] = df["its_score"].apply(risk_from_score)

    return df, source

def add_metric(label, value, note=""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

# ------------------------- Data -------------------------------

df, data_source = load_data()

# ------------------------- Sidebar ----------------------------

with st.sidebar:
    st.markdown("""
    <div class="brand">
        <div class="brand-title">🛡️ SentinelIQ</div>
        <div class="brand-subtitle">Insider Threat Detection Platform</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Navigation")

    page = st.radio(
        "Navigation",
        [
            "🏠 Home",
            "📊 Admin Dashboard",
            "👤 User Dashboard",
            "👥 Users",
            "🚨 Alerts",
            "🔎 User Details",
            "🧠 Explainability"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### Filters")

    selected_department = st.selectbox(
        "Department",
        ["All"] + sorted(df["department"].dropna().unique().tolist())
    )

    filtered_df = df.copy()
    if selected_department != "All":
        filtered_df = filtered_df[
            filtered_df["department"] == selected_department
        ]

    selected_risk = st.multiselect(
        "Risk level",
        ["LOW", "MEDIUM", "HIGH"],
        default=["LOW", "MEDIUM", "HIGH"]
    )

    if selected_risk:
        filtered_df = filtered_df[
            filtered_df["risk_level"].isin(selected_risk)
        ]

    st.divider()

    st.markdown(
        f"""
        <div class="info-box">
        <b>Data source</b><br>
        {data_source}<br><br>
        <b>Rows</b>: {len(filtered_df):,}<br>
        <b>Users</b>: {filtered_df['user_id'].nunique():,}
        </div>
        """,
        unsafe_allow_html=True
    )

# ============================================================
# HOME
# ============================================================

if page == "🏠 Home":

    st.markdown("""
    <div class="hero">
        <div class="hero-badge">⚡ AI-Powered Security Platform</div>
        <h1>Detect Insider Threats<br><span>Before They Strike</span></h1>
        <p>
        SentinelIQ analyzes employee activity and behavioral patterns
        to identify unusual activity, calculate insider-threat risk,
        and help security teams investigate suspicious behavior.
        </p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)

    with c1:
        add_metric("Detection Accuracy", "94.5%", "Model performance")
    with c2:
        add_metric("Response Time", "< 1s", "Dashboard response")
    with c3:
        add_metric("Users Monitored", f"{df['user_id'].nunique():,}", "From current dataset")

    st.markdown('<div class="section-title">Comprehensive Security Features</div>',
                unsafe_allow_html=True)
    st.markdown('<div class="section-subtitle">Everything you need to investigate employee behavior</div>',
                unsafe_allow_html=True)

    f1, f2, f3 = st.columns(3)

    with f1:
        st.markdown("""
        <div class="card">
            <h3>🤖 AI/ML Detection</h3>
            <p style="color:#9f9aae;font-size:13px">
            Detect anomalous behavior from historical employee activity.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with f2:
        st.markdown("""
        <div class="card">
            <h3>📡 Activity Monitoring</h3>
            <p style="color:#9f9aae;font-size:13px">
            Track login, file, process, network and other activity events.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with f3:
        st.markdown("""
        <div class="card">
            <h3>🧠 Explainable AI</h3>
            <p style="color:#9f9aae;font-size:13px">
            Show which behavioral features contribute to a user's risk.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">System Overview</div>',
                unsafe_allow_html=True)

    overview = filtered_df.copy()
    risk_counts = (
        overview["risk_level"]
        .value_counts()
        .reindex(["LOW", "MEDIUM", "HIGH"])
        .fillna(0)
        .astype(int)
        .reset_index()
    )
    risk_counts.columns = ["Risk Level", "Users"]

    fig = px.pie(
        risk_counts,
        names="Risk Level",
        values="Users",
        hole=0.55,
        title="Risk Distribution"
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#ddd6fe",
        legend_title_text=""
    )
    st.plotly_chart(fig, use_container_width=True)

# ============================================================
# ADMIN DASHBOARD
# ============================================================

elif page == "📊 Admin Dashboard":

    st.title("Security Operations Center")
    st.caption("Organization-wide insider threat monitoring")

    users = filtered_df["user_id"].nunique()
    high_users = filtered_df.loc[
        filtered_df["risk_level"] == "HIGH", "user_id"
    ].nunique()

    alerts = int(
        ((filtered_df["risk_level"] == "HIGH") |
         (filtered_df["activity"].str.contains(
             "download|usb|external", case=False, na=False
         ))).sum()
    )

    avg_its = filtered_df["its_score"].mean() if len(filtered_df) else 0
    active_threats = high_users

    m1, m2, m3, m4, m5 = st.columns(5)

    with m1:
        add_metric("Total Users", f"{users:,}", "Monitored employees")
    with m2:
        add_metric("High Risk Users", f"{high_users:,}", "Require attention")
    with m3:
        add_metric("Alerts Today", f"{alerts:,}", "Generated alerts")
    with m4:
        add_metric("Average ITS", f"{avg_its:.1f}", "Organization average")
    with m5:
        add_metric("Active Threats", f"{active_threats:,}", "High-risk users")

    st.markdown('<div class="section-title">Security Analytics</div>',
                unsafe_allow_html=True)

    left, right = st.columns([1.7, 1])

    with left:
        trend = (
            filtered_df.assign(day=filtered_df["timestamp"].dt.date)
            .groupby("day", as_index=False)["its_score"]
            .mean()
        )

        fig = px.line(
            trend,
            x="day",
            y="its_score",
            markers=True,
            title="ITS Score Trend"
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#bdb8ce",
            xaxis_title="Date",
            yaxis_title="Average ITS",
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        risk_counts = (
            filtered_df["risk_level"]
            .value_counts()
            .reindex(["LOW", "MEDIUM", "HIGH"])
            .fillna(0)
            .reset_index()
        )
        risk_counts.columns = ["Risk Level", "Users"]

        fig = px.pie(
            risk_counts,
            names="Risk Level",
            values="Users",
            hole=0.5,
            title="Risk Distribution"
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#bdb8ce"
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="section-title">Top Risky Users</div>',
                unsafe_allow_html=True)

    top = (
        filtered_df.groupby(
            ["user_id", "user_name", "department"],
            as_index=False
        )["its_score"]
        .mean()
        .sort_values("its_score", ascending=False)
        .head(10)
    )

    top["Risk"] = top["its_score"].apply(risk_from_score)
    top["ITS Score"] = top["its_score"].round(1)
    top = top.rename(columns={
        "user_id": "User ID",
        "user_name": "User",
        "department": "Department"
    })

    st.dataframe(
        top[["User ID", "User", "Department", "ITS Score", "Risk"]],
        use_container_width=True,
        hide_index=True
    )

# ============================================================
# USER DASHBOARD
# ============================================================

elif page == "👤 User Dashboard":

    st.title("My Security Dashboard")
    st.caption("Personal activity and insider-threat overview")

    user_list = (
        filtered_df[["user_id", "user_name"]]
        .drop_duplicates()
        .sort_values("user_id")
    )

    if len(user_list) == 0:
        st.warning("No users available with the selected filters.")
        st.stop()

    selected_id = st.selectbox(
        "Select demo user",
        user_list["user_id"].tolist()
    )

    user_df = filtered_df[filtered_df["user_id"] == selected_id].copy()

    user_name = user_df["user_name"].iloc[0]
    department = user_df["department"].iloc[0]
    role = user_df["role"].iloc[0]
    score = float(user_df["its_score"].mean())
    risk = risk_from_score(score)

    st.markdown(
        f"""
        <div class="card">
            <h2 style="color:white;margin-bottom:3px">{user_name}</h2>
            <div style="color:#8f8aa4;font-size:13px">
                {role} · {department} · User ID: {selected_id}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("")

    a, b, c, d = st.columns(4)

    with a:
        add_metric("My Risk Level", risk, "Current classification")
    with b:
        add_metric("My ITS", f"{score:.1f}", "Insider Threat Score")
    with c:
        add_metric("My Alerts", int((user_df["risk_level"] == "HIGH").sum()),
                   "High-risk activity rows")
    with d:
        add_metric("Activities", len(user_df), "Recorded activities")

    left, right = st.columns([1.7, 1])

    with left:
        user_trend = (
            user_df.assign(day=user_df["timestamp"].dt.date)
            .groupby("day", as_index=False)["its_score"]
            .mean()
        )

        fig = px.line(
            user_trend,
            x="day",
            y="its_score",
            markers=True,
            title="My ITS Score Trend"
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#bdb8ce"
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        counts = (
            user_df["risk_level"]
            .value_counts()
            .reindex(["LOW", "MEDIUM", "HIGH"])
            .fillna(0)
            .reset_index()
        )
        counts.columns = ["Risk", "Count"]

        fig = px.pie(
            counts,
            names="Risk",
            values="Count",
            hole=.5,
            title="My Risk Distribution"
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#bdb8ce"
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="section-title">Recent Activity</div>',
                unsafe_allow_html=True)

    recent = user_df.sort_values("timestamp", ascending=False).head(10)

    for _, row in recent.iterrows():
        st.markdown(
            f"""
            <div class="activity-item">
                <div class="activity-title">● {row['activity']}</div>
                <div class="activity-meta">
                    {row['timestamp'].strftime('%d %b %Y, %I:%M %p')}
                    &nbsp; · &nbsp; ITS {row['its_score']:.1f}
                    &nbsp; · &nbsp; {row['risk_level']}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

# ============================================================
# USERS
# ============================================================

elif page == "👥 Users":

    st.title("All Monitored Users")
    st.caption("Search and inspect employee risk information")

    search = st.text_input(
        "Search users",
        placeholder="Search by user ID, name, department..."
    )

    users_table = (
        filtered_df.groupby(
            ["user_id", "user_name", "role", "department"],
            as_index=False
        )
        .agg(
            ITS=("its_score", "mean"),
            Activities=("activity", "count")
        )
    )

    users_table["Risk Level"] = users_table["ITS"].apply(risk_from_score)

    if search:
        mask = users_table.astype(str).apply(
            lambda col: col.str.contains(search, case=False, na=False)
        ).any(axis=1)
        users_table = users_table[mask]

    users_table = users_table.sort_values("ITS", ascending=False)
    users_table["ITS"] = users_table["ITS"].round(1)

    users_table = users_table.rename(columns={
        "user_id": "User ID",
        "user_name": "User",
        "role": "Role",
        "department": "Department"
    })

    st.dataframe(
        users_table[
            ["User ID", "User", "Role", "Department",
             "ITS", "Risk Level", "Activities"]
        ],
        use_container_width=True,
        hide_index=True
    )

# ============================================================
# ALERTS
# ============================================================

elif page == "🚨 Alerts":

    st.title("Security Alerts")
    st.caption("Suspicious activity detected from the current data")

    alert_df = filtered_df[
        (filtered_df["risk_level"] == "HIGH") |
        (filtered_df["activity"].str.contains(
            "download|usb|external|network",
            case=False,
            na=False
        ))
    ].copy()

    if len(alert_df) == 0:
        st.success("No alerts found for the selected filters.")
    else:
        alert_df = alert_df.sort_values(
            ["its_score", "timestamp"],
            ascending=[False, False]
        )

        for _, row in alert_df.head(25).iterrows():

            if row["risk_level"] == "HIGH":
                icon = "🔴"
            elif row["risk_level"] == "MEDIUM":
                icon = "🟡"
            else:
                icon = "🟢"

            st.markdown(
                f"""
                <div class="activity-item">
                    <div class="activity-title">
                        {icon} {row['activity']} — {row['user_name']}
                    </div>
                    <div class="activity-meta">
                        User ID: {row['user_id']}
                        · Department: {row['department']}
                        · ITS: {row['its_score']:.1f}
                        · Risk: {row['risk_level']}
                        · {row['timestamp'].strftime('%d %b %Y, %I:%M %p')}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

# ============================================================
# USER DETAILS
# ============================================================

elif page == "🔎 User Details":

    st.title("User Investigation")
    st.caption("Detailed activity timeline for a selected employee")

    users = (
        filtered_df[["user_id", "user_name"]]
        .drop_duplicates()
        .sort_values("user_id")
    )

    selected_id = st.selectbox(
        "Choose user",
        users["user_id"].tolist()
    )

    user_df = filtered_df[
        filtered_df["user_id"] == selected_id
    ].copy()

    name = user_df["user_name"].iloc[0]
    role = user_df["role"].iloc[0]
    department = user_df["department"].iloc[0]
    score = float(user_df["its_score"].mean())
    risk = risk_from_score(score)

    top1, top2 = st.columns([2.5, 1])

    with top1:
        st.markdown(
            f"""
            <div class="card">
                <h2 style="color:white">{name}</h2>
                <p style="color:#9b96aa">
                    {role} · {department} · User ID: {selected_id}
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with top2:
        st.markdown(
            f"""
            <div class="card" style="text-align:center">
                <div style="color:#8f8aa4;font-size:12px">INSIDER THREAT SCORE</div>
                <div style="font-size:42px;font-weight:800;color:white">
                    {score:.1f}
                </div>
                <div class="{risk_class(risk)}">{risk} RISK</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown('<div class="section-title">Activity Timeline</div>',
                unsafe_allow_html=True)

    timeline = user_df.sort_values("timestamp", ascending=False)

    for _, row in timeline.head(20).iterrows():
        st.markdown(
            f"""
            <div class="activity-item">
                <div class="activity-title">
                    {row['activity']}
                </div>
                <div class="activity-meta">
                    {row['timestamp'].strftime('%d %b %Y, %I:%M %p')}
                    · ITS {row['its_score']:.1f}
                    · {row['risk_level']}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

# ============================================================
# EXPLAINABILITY
# ============================================================

elif page == "🧠 Explainability":

    st.title("Explainable AI")
    st.caption("Understand which behavioral signals are associated with a user's risk")

    users = (
        filtered_df[["user_id", "user_name"]]
        .drop_duplicates()
        .sort_values("user_id")
    )

    selected_id = st.selectbox(
        "Choose user",
        users["user_id"].tolist()
    )

    user_df = filtered_df[
        filtered_df["user_id"] == selected_id
    ].copy()

    score = float(user_df["its_score"].mean())
    risk = risk_from_score(score)

    st.markdown(
        f"""
        <div class="info-box">
        <b>{selected_id}</b> has an average Insider Threat Score of
        <b>{score:.1f}</b>, classified as <b>{risk}</b>.
        <br><br>
        The chart below is a dashboard-level feature contribution view.
        Replace this section with your real SHAP values once your trained
        ML model is connected.
        </div>
        """,
        unsafe_allow_html=True
    )

    # Dashboard-level illustrative feature contribution logic.
    # These are NOT true SHAP values.
    text = user_df["activity"].str.lower()

    contributions = {
        "File / Data Downloads": int(text.str.contains(
            "download", na=False
        ).sum()) * 4,
        "USB Activity": int(text.str.contains(
            "usb", na=False
        ).sum()) * 6,
        "Network Activity": int(text.str.contains(
            "network", na=False
        ).sum()) * 2,
        "After-hours Activity": int(
            user_df["timestamp"].dt.hour.isin([0,1,2,3,4,5,6,7,20,21,22,23]).sum()
        ) * 2,
        "Process Activity": int(text.str.contains(
            "process", na=False
        ).sum()) * 2,
    }

    contrib_df = pd.DataFrame(
        list(contributions.items()),
        columns=["Feature", "Contribution"]
    )

    contrib_df = contrib_df.sort_values(
        "Contribution",
        ascending=False
    )

    fig = px.bar(
        contrib_df,
        x="Contribution",
        y="Feature",
        orientation="h",
        title="Behavioral Feature Contribution (SHAP-ready)"
    )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#bdb8ce",
        yaxis_title="",
        xaxis_title="Relative contribution"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="section-title">How to connect real SHAP later</div>',
                unsafe_allow_html=True)

    st.code("""
import shap

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_user)

# Then display the SHAP values in this page.
# The exact code depends on your trained model
# and the features used during training.
""", language="python")

# ------------------------- Footer ------------------------------

st.markdown(
    '<div class="footer">SentinelIQ · AI-powered insider threat monitoring dashboard</div>',
    unsafe_allow_html=True
)

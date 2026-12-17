"""Inference with the trained checkpoints saved in this repository.

Model classes, feature order and graph rules are copied from the training code
(ResHybnet.py, GAT_lstm.ipynb, lstm_autoencoder_feature_extraction.py, R.ipynb).
Nothing here trains or fits anything.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GATConv, GCNConv

ROOT = Path(__file__).parent
MANUAL = [f"f{i}" for i in range(1, 6)]
LSTM = [f"lstm_feature_{i}" for i in range(1, 6)]
SEQ = [str(i) for i in range(4, 78)]  # the 74 activity columns used in training
KEYS = ["user_index", "date"]

REFERENCE = ROOT / "lstm_feature_extraction_result/1-data-test-manual+lstm_seq74.csv"
SEQUENCES = ROOT / "sample_data/1-data-test-combine-sequence.csv"
AE_DIR = ROOT / "lstm_feature_extraction_result"
TRAIN_NODES = 1336

MODELS = {
    "ResHybNet + LSTM": ("ResHybnet_results/early_stop_model/"
                         "CNN_GCN_manual+lstm_seq74_YES_{}round_best.pt"),
    "GAT + LSTM": "GAT_results/early_stop_model/GAT_manual+lstm_seq74_{}round_best.pt",
}


class ResHybNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv1d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool1d(2))
        self.conv2 = nn.Sequential(nn.Conv1d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool1d(2))
        self.gnn1 = GCNConv(10, 16)
        self.gnn2 = GCNConv(16, 10)
        self.output = nn.Linear(64, 2)
        self.output_g = nn.Linear(10, 2)  # unused in hybrid mode, present in the checkpoint

    def forward(self, data):
        x, edges = data.x, data.edge_index
        g = F.dropout(F.relu(self.gnn1(x, edges)), training=self.training)
        h = (x + self.gnn2(g, edges)).unsqueeze(1)
        h = self.conv2(self.conv1(h))
        return F.softmax(self.output(h.view(h.size(0), -1)), dim=1)


class GATNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.gat1 = GATConv(10, 16, heads=4, dropout=0.5)
        self.gat2 = GATConv(64, 2, heads=1, concat=False, dropout=0.5)

    def forward(self, data):
        x = F.elu(self.gat1(data.x, data.edge_index))
        x = F.dropout(x, p=0.5, training=self.training)
        return F.softmax(self.gat2(x, data.edge_index), dim=1)


class LstmAutoEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder_lstm = nn.LSTM(25, 100, batch_first=True)
        self.encoder_fc = nn.Linear(100, 5)
        self.decoder_lstm = nn.LSTM(100, 25, batch_first=True)
        self.decoder_fc = nn.Linear(5, 100)
        self.output_fc = nn.Linear(74 * 5, 5)
        self.decoder_input_fc = nn.Linear(5, 74 * 5)

    def encode(self, x):
        h, _ = self.encoder_lstm(x)
        return self.output_fc(self.encoder_fc(h).flatten(1))


def _load(model, path):
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def best_autoencoder_round():
    perf = pd.read_csv(AE_DIR / "perform_result_seq74.csv")
    return int(perf.loc[perf["min_loss"].idxmin(), "round"])


def encode_sequences(frame):
    values = frame[SEQ].apply(pd.to_numeric).fillna(0).to_numpy(np.float32)
    x = F.one_hot(torch.from_numpy(values.astype(np.int64)), num_classes=25).float()
    model = _load(LstmAutoEncoder(),
                  AE_DIR / f"early_stop_model/seq74_{best_autoencoder_round()}round_best.pt")
    with torch.no_grad():
        return np.concatenate([model.encode(part).numpy() for part in x.split(512)])


def supervisor_map():
    table = pd.read_csv(ROOT / "data/supervisor_map.csv")
    return dict(zip(table["user_id"], table["supervisor_id"]))


def build_edges(users):
    """Organisational graph rules (R.ipynb). Repeat counts match the training edge file:
    same user = 2, shared supervisor = 2, supervisor-employee = 1, in each direction."""
    users = np.asarray(users, dtype=object)
    codes, names = pd.factorize(users)
    sup = supervisor_map()
    boss = [sup.get(n) if isinstance(sup.get(n), str) else None for n in names]
    index = {n: i for i, n in enumerate(names)}
    weight = np.eye(len(names), dtype=np.int8) * 2
    for i, b in enumerate(boss):
        if b is None:
            continue
        for j, other in enumerate(boss):
            if i != j and other == b:
                weight[i, j] = 2
        if b in index:
            weight[i, index[b]] = weight[index[b], i] = 1
    node_weight = weight[np.ix_(codes, codes)]
    np.fill_diagonal(node_weight, 0)
    src, dst = np.nonzero(node_weight)
    repeats = node_weight[src, dst]
    return np.vstack([np.repeat(src, repeats), np.repeat(dst, repeats)])


def load_reference():
    return pd.read_csv(REFERENCE)


def prepare(upload):
    """Validate an uploaded frame. Returns (clean_frame, errors, notes)."""
    frame = upload.copy()
    frame.columns = [str(c).strip() for c in frame.columns]
    errors, notes = [], []
    missing = [c for c in KEYS + MANUAL if c not in frame.columns]
    if missing:
        errors.append("Missing required columns: " + ", ".join(missing))
    has_seq = all(c in frame.columns for c in SEQ)
    has_lstm = all(c in frame.columns for c in LSTM)
    if not (has_seq or has_lstm):
        errors.append("Needs either the 74 sequence columns named 4 to 77, "
                      "or lstm_feature_1 to lstm_feature_5.")
    if len(frame) == 0:
        errors.append("The file has no data rows.")
    if len(frame) > 3000:
        errors.append("Upload at most 3,000 rows at a time.")
    if errors:
        return None, errors, notes

    numeric = MANUAL + ([] if has_seq else LSTM)
    for col in numeric:
        values = pd.to_numeric(frame[col], errors="coerce")
        bad = int((~np.isfinite(values)).sum())
        if bad:
            errors.append(f"{col}: {bad} missing or non-numeric value(s). "
                          "Training data had none, so they are not filled in.")
        frame[col] = values
    if has_seq:
        raw = frame[SEQ]
        values = raw.apply(pd.to_numeric, errors="coerce")
        if (values.isna() & raw.notna()).any().any():
            errors.append("Sequence columns contain non-numeric text.")
        filled = values.fillna(0).to_numpy()
        if not ((filled >= 0) & (filled <= 24) & (filled == np.round(filled))).all():
            errors.append("Sequence values must be whole activity codes from 0 to 24.")
        frame[SEQ] = values

    dates = pd.to_datetime(frame["date"], errors="coerce", format="mixed")
    if dates.isna().any():
        errors.append(f"date: {int(dates.isna().sum())} value(s) could not be read.")
    if frame["user_index"].isna().any():
        errors.append("user_index has empty values.")
    frame["user_index"] = frame["user_index"].astype(str).str.strip()
    frame["date"] = dates.dt.strftime("%Y-%m-%d")
    if not errors and frame.duplicated(KEYS).any():
        errors.append("The same user_index and date appears more than once.")
    if errors:
        return None, errors, notes

    frame = frame.reset_index(drop=True)
    if has_seq:
        encoded = encode_sequences(frame)
        for i, col in enumerate(LSTM):
            frame[col] = encoded[:, i]
        notes.append("LSTM features computed from your sequences with the saved encoder.")
    else:
        notes.append("Using the LSTM features supplied in the file.")
    unknown = sorted(set(frame["user_index"]) - set(supervisor_map()))
    if unknown:
        notes.append(f"{len(unknown)} user(s) are not in the CERT r4.2 organisation list; "
                     "they get no supervisor links, so treat those predictions with caution.")
    return frame, errors, notes


def predict(frame, model_name, round_index):
    """Predict each row as a node of the organisational graph."""
    reference = load_reference()
    reference["date"] = pd.to_datetime(reference["date"]).dt.strftime("%Y-%m-%d")
    lookup = {key: i for i, key in enumerate(zip(reference["user_index"], reference["date"]))}
    features = reference[MANUAL + LSTM].to_numpy(np.float32)
    users = list(reference["user_index"])
    positions, placement, new_rows = [], [], []
    values = frame[MANUAL + LSTM].to_numpy(np.float32)
    for row, key in enumerate(zip(frame["user_index"], frame["date"])):
        node = lookup.get(key)
        if node is None:
            positions.append(len(features) + len(new_rows))
            placement.append("New record")
            new_rows.append(values[row])
            users.append(key[0])
        else:
            positions.append(node)
            placement.append("Training node" if node < TRAIN_NODES else "Test node")
            features[node] = values[row]
    if new_rows:
        features = np.vstack([features, new_rows])

    net = ResHybNet() if model_name.startswith("ResHybNet") else GATNet()
    model = _load(net, ROOT / MODELS[model_name].format(round_index))
    data = Data(x=torch.from_numpy(features), edge_index=torch.from_numpy(build_edges(users)))
    with torch.no_grad():
        prob = model(data)[positions, 1].numpy()

    return pd.DataFrame({
        "user_index": frame["user_index"],
        "date": frame["date"],
        "prediction": np.where(prob > 0.5, "Potential Insider Activity", "Normal Activity"),
        "class_1_probability": prob.round(4),
        "graph_position": placement,
    })

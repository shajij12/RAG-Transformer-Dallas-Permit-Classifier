# General imports
import sys
import os
import json
import pickle
import warnings
import threading
import re
warnings.filterwarnings('ignore')

import numpy as np
import torch
import faiss
from sentence_transformers import SentenceTransformer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
from tab_transformer_pytorch import TabTransformer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'saint_repo'))
from models.pretrainmodel import SAINT

import tkinter as tk
from tkinter import scrolledtext

BASE_DIR   = os.path.join(os.path.dirname(__file__), '..', '..')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
FAISS_DIR  = os.path.join(MODELS_DIR, 'faiss')

COST_LABELS = ['Very Low', 'Low', 'Medium', 'High', 'Very High']

CATEGORICAL_FEATURES = ['ACTIVITY', 'ZIPCODE', 'GISCOUNCILDISTRICT', 'REVIEWTYPE',
                         'STATUSDESCRIPTION', 'OCCUPANCY']
NUMERIC_FEATURES     = ['LOG_SQFT', 'LOG_UNITS', 'SQFT_PER_UNIT', 'PERMIT_YEAR', 'PERMIT_MONTH']
BINARY_FEATURES      = ['ISSINGLEFAMILY', 'ISMULTIFAMILY', 'ISCOMMERCIAL',
                         'NEWCONSTRUCTION', 'REMODEL', 'ADDITION', 'EXPRESSPLANREVIEW']

# Button Colors
BTN_SUBMIT = "#4CAF50"
BTN_CLEAR  = "#2196F3"
BTN_CLOSE  = "#f44336"

# Global Model Variables - Set by Background Loader
index          = None
chunks_list    = []
sources_list   = []
embedder       = None
tt_model       = None
tt_label_encoders = None
tt_top_categories = None
tt_scaler      = None
st_model       = None
st_label_encoders = None
st_top_categories = None
st_scaler      = None
df_eng         = None


def load_all_models():
    """Run in background thread — loads everything, then enables Submit."""
    global index, chunks_list, sources_list, embedder, df_eng
    global tt_model, tt_label_encoders, tt_top_categories, tt_scaler
    global st_model, st_label_encoders, st_top_categories, st_scaler

    def status(msg):
        status_label.config(text=msg)

    try:
        status("Loading permit data...")
        from capstone.preprocessing import (
            load_permits, filter_bu_permits, split_known_unknown,
            assign_cost_class, clean_data, engineer_features
        )
        df_raw      = load_permits()
        df_bu       = filter_bu_permits(df_raw)
        df_known, _ = split_known_unknown(df_bu)
        df_known    = assign_cost_class(df_known)
        df_clean, _ = clean_data(df_known)
        df_eng      = engineer_features(df_clean)

        status("Loading FAISS index...")
        status("Loading FAISS index...")
        index = faiss.read_index(os.path.join(FAISS_DIR, 'permit_index.faiss'))
        with open(os.path.join(FAISS_DIR, 'permit_chunks.json'), 'r') as f:
            data = json.load(f)
        if isinstance(data, dict) and 'chunks' in data:
            chunks_list  = data['chunks']
            sources_list = data.get('sources', [{}] * len(chunks_list))
        else:
            for v in data.values():
                if isinstance(v, list):
                    chunks_list.extend(v)
                else:
                    chunks_list.append(str(v))
            sources_list = [{}] * len(chunks_list)
        status(f"FAISS loaded: {index.ntotal} vectors, {len(chunks_list)} chunks")

        status("Loading sentence embedder...")
        embedder = SentenceTransformer('all-MiniLM-L6-v2')

        CATEGORIES     = (8, 50, 26, 2, 12, 50)
        NUM_CONTINUOUS = 12
        DIM, DEPTH, HEADS = 32, 6, 8
        ATTN_DROPOUT, FF_DROPOUT = 0.3, 0.3

        status("Loading TabTransformer...")
        tt = TabTransformer(
            categories=CATEGORIES, num_continuous=NUM_CONTINUOUS,
            dim=DIM, depth=DEPTH, heads=HEADS,
            attn_dropout=ATTN_DROPOUT, ff_dropout=FF_DROPOUT,
            dim_out=5, mlp_act=torch.nn.ReLU(),
            use_shared_categ_embed=False,
        )
        tt.load_state_dict(torch.load(
            os.path.join(MODELS_DIR, 'tabtransformer', 'best_model.pt'), map_location='cpu'))
        tt.eval()
        tt_model = tt
        with open(os.path.join(MODELS_DIR, 'tabtransformer', 'label_encoders.pkl'), 'rb') as f:
            tt_label_encoders = pickle.load(f)
        with open(os.path.join(MODELS_DIR, 'tabtransformer', 'top_categories.pkl'), 'rb') as f:
            tt_top_categories = pickle.load(f)
        with open(os.path.join(MODELS_DIR, 'tabtransformer', 'scaler.pkl'), 'rb') as f:
            tt_scaler = pickle.load(f)

        status("Loading SAINT...")
        st = SAINT(
            categories=CATEGORIES, num_continuous=NUM_CONTINUOUS,
            dim=DIM, depth=DEPTH, heads=HEADS,
            attn_dropout=ATTN_DROPOUT, ff_dropout=FF_DROPOUT,
            cont_embeddings='MLP', attentiontype='colrow',
            mlp_hidden_mults=(4, 2), final_mlp_style='sep', y_dim=5,
        )
        st.load_state_dict(torch.load(
            os.path.join(MODELS_DIR, 'saint', 'best_model.pt'), map_location='cpu'))
        st.eval()
        st_model = st
        with open(os.path.join(MODELS_DIR, 'saint', 'label_encoders.pkl'), 'rb') as f:
            st_label_encoders = pickle.load(f)
        with open(os.path.join(MODELS_DIR, 'saint', 'top_categories.pkl'), 'rb') as f:
            st_top_categories = pickle.load(f)
        with open(os.path.join(MODELS_DIR, 'saint', 'scaler.pkl'), 'rb') as f:
            st_scaler = pickle.load(f)

        status("All Models Loaded - Ready!")
        window.after(0, lambda: submit_button.config(state=tk.NORMAL))

    except Exception as e:
        status(f"Load error: {e}")


def parse_source_dict(source, chunk_text=''):
    if not source or not isinstance(source, dict):
        return {}
    source_index = source.get('index')
    if source_index is not None and df_eng is not None:
        try:
            row = df_eng.iloc[source_index]
            mapped = {}
            act = str(source.get('activity', 'Unknown'))
            if ')' in act:
                act = act.split(')')[1].strip()
            mapped['ACTIVITY']           = act
            mapped['ZIPCODE']            = str(source.get('zipcode',         'Unknown'))
            mapped['OCCUPANCY']          = str(row.get('OCCUPANCY',          'Unknown'))
            mapped['GISCOUNCILDISTRICT'] = str(row.get('GISCOUNCILDISTRICT', 'Unknown'))
            mapped['REVIEWTYPE']         = str(row.get('REVIEWTYPE',         'Unknown'))
            mapped['STATUSDESCRIPTION']  = str(row.get('STATUSDESCRIPTION',  'Unknown'))
            mapped['ACTUAL_SQFT']        = float(row.get('SQFT_PER_UNIT',    0))
            mapped['ACTUAL_UNITS']       = float(row.get('DWELLINGUNITS',     0))
            mapped['LOG_SQFT']           = float(row.get('LOG_SQFT',          0))
            mapped['LOG_UNITS']          = float(row.get('LOG_UNITS',         0))
            mapped['SQFT_PER_UNIT']      = float(row.get('SQFT_PER_UNIT',    0))
            mapped['JOB_VALUE']          = float(source.get('jobvalue',       0))
            mapped['PERMIT_YEAR']        = int(row.get('PERMIT_YEAR',         0))
            mapped['PERMIT_MONTH']       = int(row.get('PERMIT_MONTH',        0))
            mapped['ISSINGLEFAMILY']     = int(row.get('ISSINGLEFAMILY',      0))
            mapped['ISMULTIFAMILY']      = int(row.get('ISMULTIFAMILY',       0))
            mapped['ISCOMMERCIAL']       = int(row.get('ISCOMMERCIAL',        0))
            mapped['NEWCONSTRUCTION']    = int(row.get('NEWCONSTRUCTION',     0))
            mapped['REMODEL']            = int(row.get('REMODEL',             0))
            mapped['ADDITION']           = int(row.get('ADDITION',            0))
            mapped['EXPRESSPLANREVIEW']  = int(row.get('EXPRESSPLANREVIEW',   0))
            mapped['ACTUAL_COST_CLASS']  = source.get('cost_class', 'Unknown')
            mapped['index']              = source_index
            return mapped
        except Exception:
            pass
    return {}


def saint_forward(model, X_cat, X_num):
    device      = next(model.parameters()).device
    x_categ     = X_cat + model.categories_offset.to(device)
    x_categ_enc = model.embeds(x_categ)
    x_cont_enc  = torch.empty(X_num.shape[0], X_num.shape[1], model.dim, device=device)
    for i in range(X_num.shape[1]):
        x_cont_enc[:, i, :] = model.simple_MLP[i](X_num[:, i].unsqueeze(1))
    reps = model.transformer(x_categ_enc, x_cont_enc)
    return model.mlpfory(reps[:, 0, :])


def predict_cost_class(source, model, label_encoders, scaler, model_type):
    try:
        cat_vals = []
        for col in CATEGORICAL_FEATURES:
            val = source.get(col, 'Unknown')
            le  = label_encoders.get(col)
            if le is not None and val in le.classes_:
                cat_vals.append(int(le.transform([val])[0]))
            else:
                cat_vals.append(0)
        num_vals   = [float(source.get(col, 0)) for col in NUMERIC_FEATURES]
        bin_vals   = [float(source.get(col, 0)) for col in BINARY_FEATURES]
        scaled_num = scaler.transform([num_vals])[0]
        all_num    = np.concatenate([scaled_num, bin_vals])
        X_cat = torch.tensor([cat_vals], dtype=torch.long)
        X_num = torch.tensor(all_num, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            if model_type == 'tabtransformer':
                logits = model(X_cat, X_num)
            else:
                logits = saint_forward(model, X_cat, X_num)
            pred = logits.argmax(dim=1).item()
        return COST_LABELS[pred]
    except Exception as e:
        return f'Unknown ({e})'


def parse_query_numbers(query):
    """Extract ZIP, SQFT, units, and building type keywords from query."""
    zip_match   = re.search(r'\b7[0-9]{4}\b', query)
    sqft_match  = re.search(r'\b(\d{3,6})\s*(?:sq\.?\s*ft|sqft|square\s*feet)\b', query, re.IGNORECASE)
    units_match = re.search(r'\b(\d+)\s*(?:units?|dwellings?|apartments?)\b', query, re.IGNORECASE)
    zip_code = zip_match.group()           if zip_match   else None
    sqft     = float(sqft_match.group(1))  if sqft_match  else None
    units    = float(units_match.group(1)) if units_match else None

    q_upper = query.upper()
    is_commercial   = any(w in q_upper for w in ['COMMERCIAL', 'OFFICE', 'RETAIL', 'INDUSTRIAL'])
    is_multifamily  = any(w in q_upper for w in ['MULTI FAMILY', 'MULTIFAMILY', 'APARTMENT', 'CONDO'])
    is_singlefamily = any(w in q_upper for w in ['SINGLE FAMILY', 'SINGLEFAMILY', 'RESIDENTIAL']) \
                      and not is_multifamily and not is_commercial
    is_new_const    = any(w in q_upper for w in ['NEW CONSTRUCTION', 'NEW BUILD', 'NEW BUILDING'])
    is_remodel      = any(w in q_upper for w in ['REMODEL', 'RENOVATION', 'ALTERATION'])
    is_addition     = 'ADDITION' in q_upper

    return {
        'zip_code': zip_code, 'sqft': sqft, 'units': units,
        'is_commercial': is_commercial, 'is_multifamily': is_multifamily,
        'is_singlefamily': is_singlefamily,
        'is_new_const': is_new_const, 'is_remodel': is_remodel, 'is_addition': is_addition,
    }


def override_source_from_query(source, query_info):
    """Inject query-specified values into the source dict before prediction."""
    import math
    src = dict(source)

    if query_info['zip_code']:
        src['ZIPCODE'] = query_info['zip_code']

    if query_info['sqft']:
        sqft  = query_info['sqft']
        units = query_info['units'] or src.get('ACTUAL_UNITS', 1) or 1
        src['ACTUAL_SQFT']   = sqft
        src['ACTUAL_UNITS']  = units
        src['SQFT_PER_UNIT'] = sqft / units
        src['LOG_SQFT']      = math.log1p(sqft / units)
        src['LOG_UNITS']     = math.log1p(units)

    if query_info['is_commercial']:
        src['ISCOMMERCIAL']   = 1
        src['ISSINGLEFAMILY'] = 0
        src['ISMULTIFAMILY']  = 0
    elif query_info['is_multifamily']:
        src['ISCOMMERCIAL']   = 0
        src['ISSINGLEFAMILY'] = 0
        src['ISMULTIFAMILY']  = 1
    elif query_info['is_singlefamily']:
        src['ISCOMMERCIAL']   = 0
        src['ISSINGLEFAMILY'] = 1
        src['ISMULTIFAMILY']  = 0

    if query_info['is_new_const']:
        src['NEWCONSTRUCTION'] = 1
        src['REMODEL']         = 0
        src['ADDITION']        = 0
    elif query_info['is_remodel']:
        src['NEWCONSTRUCTION'] = 0
        src['REMODEL']         = 1
        src['ADDITION']        = 0
    elif query_info['is_addition']:
        src['NEWCONSTRUCTION'] = 0
        src['REMODEL']         = 0
        src['ADDITION']        = 1

    return src


def retrieve_similar_permits(query, top_k=5):
    query_info = parse_query_numbers(query)

    fetch_k = min(top_k * 4, index.ntotal)
    query_embedding = embedder.encode([query], normalize_embeddings=True)
    distances, indices = index.search(np.array(query_embedding), fetch_k)

    candidates = []
    for dist, idx in zip(distances[0], indices[0]):
        if 0 <= idx < len(chunks_list):
            chunk_text = chunks_list[idx]
            raw_source = sources_list[idx] if idx < len(sources_list) else {}
            if raw_source and isinstance(raw_source, dict) and 'activity' in raw_source:
                source = parse_source_dict(raw_source, chunk_text)
            else:
                source = {}
        else:
            chunk_text = 'Unknown permit'
            source     = {}

        penalty = 0.0
        if query_info['zip_code'] and source.get('ZIPCODE') != query_info['zip_code']:
            penalty += 0.3
        if query_info['sqft']:
            permit_sqft = source.get('ACTUAL_SQFT', 0)
            if permit_sqft > 0:
                ratio = max(query_info['sqft'], permit_sqft) / max(min(query_info['sqft'], permit_sqft), 1)
                penalty += min(ratio / 10.0, 0.5)

        overridden_source = override_source_from_query(source, query_info)
        score = float(dist) - penalty
        candidates.append({'chunk': chunk_text, 'source': overridden_source,
                           'score': score, 'raw_score': float(dist)})

    candidates.sort(key=lambda x: x['score'], reverse=True)
    return candidates[:top_k]


def run_query():
    """Run retrieval + prediction in background so UI stays responsive."""
    query = entry.get().strip()
    if not query:
        result_area.config(state=tk.NORMAL)
        result_area.delete('1.0', tk.END)
        result_area.insert(tk.END, "Please enter a valid query.")
        result_area.config(state=tk.DISABLED)
        return

    submit_button.config(state=tk.DISABLED)
    status_label.config(text="Searching...")

    def _work():
        try:
            retrieved = retrieve_similar_permits(query, top_k=5)
            tt_preds = [
                predict_cost_class(r['source'], tt_model, tt_label_encoders, tt_scaler, 'tabtransformer')
                for r in retrieved
            ]
            st_preds = [
                predict_cost_class(r['source'], st_model, st_label_encoders, st_scaler, 'saint')
                for r in retrieved
            ]

            query_info = parse_query_numbers(query)
            filter_parts = []
            if query_info['zip_code']:
                filter_parts.append(f"ZIP={query_info['zip_code']}")
            if query_info['sqft']:
                filter_parts.append(f"SQFT={query_info['sqft']:.0f}")
            if query_info['is_commercial']:
                filter_parts.append("Commercial")
            elif query_info['is_multifamily']:
                filter_parts.append("Multi Family")
            elif query_info['is_singlefamily']:
                filter_parts.append("Single Family")
            if query_info['is_new_const']:
                filter_parts.append("New Construction")
            elif query_info['is_remodel']:
                filter_parts.append("Remodel")
            elif query_info['is_addition']:
                filter_parts.append("Addition")
            filter_str = f"  [Overrides applied: {', '.join(filter_parts)}]" if filter_parts \
                         else "  [No overrides detected]"

            output = []
            output.append(f"Query: {query}")
            output.append(filter_str + "\n")
            output.append("=" * 70)
            output.append(f"\nTop {len(retrieved)} Similar Permits:\n")

            for i, (r, tt_pred, st_pred) in enumerate(zip(retrieved, tt_preds, st_preds), 1):
                src = r['source']
                building_type = ('Single Family' if src.get('ISSINGLEFAMILY') else
                                 'Multi Family'  if src.get('ISMULTIFAMILY')  else
                                 'Commercial'    if src.get('ISCOMMERCIAL')    else 'Unknown')
                output.append(f"[{i}] Similarity Score: {r['score']:.4f}  (raw: {r['raw_score']:.4f})")
                output.append(f"    {r['chunk'][:160]}...")
                output.append("")
                output.append(f"    {'Feature':<25} {'Value'}")
                output.append(f"    {'─'*25} {'─'*20}")
                output.append(f"    {'ACTIVITY':<25} {src.get('ACTIVITY', 'Unknown')}")
                output.append(f"    {'ZIPCODE':<25} {src.get('ZIPCODE', 'Unknown')}")
                output.append(f"    {'GISCOUNCILDISTRICT':<25} {src.get('GISCOUNCILDISTRICT', 'Unknown')}")
                output.append(f"    {'REVIEWTYPE':<25} {src.get('REVIEWTYPE', 'Unknown')}")
                output.append(f"    {'STATUSDESCRIPTION':<25} {src.get('STATUSDESCRIPTION', 'Unknown')}")
                output.append(f"    {'OCCUPANCY':<25} {src.get('OCCUPANCY', 'Unknown')}")
                output.append(f"    {'JOB VALUE ($)':<25} {src.get('JOB_VALUE', 0):,.2f}")
                output.append(f"    {'SQFT':<25} {src.get('ACTUAL_SQFT', 0):.2f}")
                output.append(f"    {'UNITS':<25} {src.get('ACTUAL_UNITS', 0):.0f}")
                output.append(f"    {'BUILDING TYPE':<25} {building_type}")
                output.append(f"    {'PERMIT_YEAR':<25} {src.get('PERMIT_YEAR', 0)}")
                output.append(f"    {'PERMIT_MONTH':<25} {src.get('PERMIT_MONTH', 0)}")
                output.append(f"    {'NEWCONSTRUCTION':<25} {src.get('NEWCONSTRUCTION', 0)}")
                output.append(f"    {'REMODEL':<25} {src.get('REMODEL', 0)}")
                output.append(f"    {'ADDITION':<25} {src.get('ADDITION', 0)}")
                output.append(f"    {'EXPRESSPLANREVIEW':<25} {src.get('EXPRESSPLANREVIEW', 0)}")
                output.append(f"    {'─'*25} {'─'*20}")
                output.append(f"    {'ACTUAL COST CLASS':<25} {src.get('ACTUAL_COST_CLASS', 'Unknown')}")
                output.append(f"    {'TabTransformer':<25} {tt_pred}")
                output.append(f"    {'SAINT':<25} {st_pred}")
                output.append("")

            output.append("=" * 70)
            output.append(f"\n{'Permit':<8} {'Actual':<15} {'TabTransformer':<20} {'SAINT'}")
            output.append(f"{'─'*8} {'─'*15} {'─'*20} {'─'*12}")
            for i, (r, tt, st) in enumerate(zip(retrieved, tt_preds, st_preds), 1):
                actual = r['source'].get('ACTUAL_COST_CLASS', 'Unknown')
                output.append(f"{'['+str(i)+']':<8} {actual:<15} {tt:<20} {st}")

            window.after(0, lambda: _update_ui('\n'.join(output)))

        except Exception as e:
            window.after(0, lambda: _update_ui(f"Error During Query:\n{e}"))

    def _update_ui(text):
        result_area.config(state=tk.NORMAL)
        result_area.delete('1.0', tk.END)
        result_area.insert(tk.END, text)
        result_area.config(state=tk.DISABLED)
        status_label.config(text="Done - Enter Next Query")
        submit_button.config(state=tk.NORMAL)

    threading.Thread(target=_work, daemon=True).start()


def clear_input():
    entry.delete(0, tk.END)
    result_area.config(state=tk.NORMAL)
    result_area.delete('1.0', tk.END)
    result_area.config(state=tk.DISABLED)
    status_label.config(text="All Models Loaded - Ready!")


# Build UI
window = tk.Tk()
window.title("City of Dallas BU Permit Cost Classification Model")
window.geometry("750x740")
window.resizable(True, True)

tk.Label(window, text="Enter a Building Permit Query", font=('Helvetica', 12)).pack(pady=5)

entry = tk.Entry(window, width=90, font=('Helvetica', 11))
entry.pack(pady=5)
entry.bind('<Return>', lambda e: run_query())

button_frame = tk.Frame(window)
button_frame.pack(pady=8)

submit_button = tk.Button(button_frame, text="Submit",
                          command=run_query,
                          bg=BTN_SUBMIT, fg="white", padx=10, font=('Helvetica', 11),
                          state=tk.DISABLED)
submit_button.pack(side=tk.LEFT, padx=10)

tk.Button(button_frame, text="Clear", command=clear_input,
          bg=BTN_CLEAR, fg="white", padx=10, font=('Helvetica', 11)).pack(side=tk.LEFT, padx=10)

tk.Button(button_frame, text="Close", command=window.destroy,
          bg=BTN_CLOSE, fg="white", padx=10, font=('Helvetica', 11)).pack(side=tk.LEFT, padx=10)

status_label = tk.Label(window, text="Loading Models, Please Wait...",
                        font=('Helvetica', 10), fg="gray")
status_label.pack(pady=2)

result_area = scrolledtext.ScrolledText(
    window, wrap=tk.WORD, width=82, height=22,
    font=('Courier', 10), relief=tk.SUNKEN,
    padx=10, pady=10, state=tk.DISABLED
)
result_area.pack(pady=8, fill=tk.BOTH, expand=True)

threading.Thread(target=load_all_models, daemon=True).start()

window.mainloop()
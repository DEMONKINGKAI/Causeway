"""
Two-tab live SCM visualization app.

Tab 1 — Causal Discovery
  Upload a CSV or image, or type a graph manually.
  Run PC / NOTEARS / LiNGAM discovery.
  See identification result and ATE estimate.

Tab 2 — Interactive Visualization
  Full Cytoscape graph of the current DAG / SCM.
  Click nodes to inspect structural equations.
  Apply do(X=v) interventions with specific values.
  Query d-separation.
  Run 'but for' counterfactual tests.
  Sample live statistics.

Usage
-----
    from causality.visualization import SCMVisualizer
    viz = SCMVisualizer(scm=my_scm, treatment="T", outcome="Y")
    viz.run(port=8050)
"""
from __future__ import annotations

import base64
import io
import json
import textwrap
from typing import Any, Dict, List, Optional, Set

import numpy as np
import pandas as pd

import dash
from dash import dcc, html, Input, Output, State, ctx, ALL, MATCH
import dash_cytoscape as cyto

cyto.load_extra_layouts()

# ══════════════════════════════════════════════════════════════
# CONSTANTS & PALETTE
# ══════════════════════════════════════════════════════════════

C = {
    "bg":        "#0D1117",
    "surface":   "#161B22",
    "surface2":  "#21262D",
    "border":    "#30363D",
    "accent":    "#7C3AED",
    "accent2":   "#2563EB",
    "green":     "#16A34A",
    "orange":    "#EA580C",
    "red":       "#DC2626",
    "text":      "#E6EDF3",
    "muted":     "#8B949E",
    "root":      "#7C3AED",
    "mediator":  "#2563EB",
    "treatment": "#EA580C",
    "outcome":   "#DC2626",
    "intervened":"#F59E0B",
    "edge":      "#4B5563",
    "edge_cut":  "#F59E0B",
}

BTN = {
    "base": {
        "border": "none", "borderRadius": "6px", "padding": "8px 18px",
        "cursor": "pointer", "fontWeight": "600", "fontSize": "13px",
        "width": "100%", "marginBottom": "6px",
    }
}

CARD = {
    "backgroundColor": C["surface"],
    "borderRadius": "10px",
    "padding": "16px",
    "border": f"1px solid {C['border']}",
    "marginBottom": "12px",
}


# ══════════════════════════════════════════════════════════════
# CYTOSCAPE STYLESHEET
# ══════════════════════════════════════════════════════════════

STYLESHEET = [
    {"selector": "node", "style": {
        "label": "data(label)",
        "background-color": "data(color)",
        "color": "#fff",
        "font-size": "13px",
        "font-weight": "700",
        "text-valign": "center",
        "text-halign": "center",
        "width": "58px",
        "height": "58px",
        "border-width": "2px",
        "border-color": "#ffffff18",
        "text-outline-width": "2px",
        "text-outline-color": "#00000066",
        "transition-property": "background-color, border-color, border-width",
        "transition-duration": "0.25s",
    }},
    {"selector": "node.root",      "style": {"shape": "ellipse"}},
    {"selector": "node.treatment", "style": {"shape": "roundrectangle", "border-color": C["treatment"], "border-width": "3px"}},
    {"selector": "node.outcome",   "style": {"shape": "diamond", "width": "68px", "height": "68px", "border-color": C["outcome"], "border-width": "3px"}},
    {"selector": "node.intervened","style": {"border-color": C["intervened"], "border-width": "4px", "border-style": "dashed"}},
    {"selector": "node:selected",  "style": {"border-color": "#fff", "border-width": "3px", "overlay-opacity": 0.1}},
    {"selector": "edge", "style": {
        "curve-style": "bezier",
        "target-arrow-shape": "triangle",
        "target-arrow-color": "data(color)",
        "line-color": "data(color)",
        "width": "data(width)",
        "arrow-scale": 1.4,
        "transition-property": "line-color, opacity, width",
        "transition-duration": "0.25s",
    }},
    {"selector": "edge.cut", "style": {
        "line-style": "dashed",
        "opacity": 0.45,
        "target-arrow-color": C["edge_cut"],
        "line-color": C["edge_cut"],
    }},
    {"selector": "edge:selected", "style": {"width": 4, "opacity": 1}},
]


# ══════════════════════════════════════════════════════════════
# DAG / SCM → CYTOSCAPE ELEMENTS
# ══════════════════════════════════════════════════════════════

def _node_color(var, node_type):
    return {
        "root": C["root"], "treatment": C["treatment"],
        "outcome": C["outcome"], "mediator": C["mediator"],
        "intervened": C["intervened"],
    }.get(node_type, C["mediator"])


def dag_to_elements(dag, treatment=None, outcome=None,
                    interventions: dict = None, weights: dict = None):
    """Convert DAG to Cytoscape elements with optional intervention overlay."""
    interventions = interventions or {}
    weights = weights or {}
    elements = []

    for var in dag.nodes:
        parents = dag.parents(var)
        is_root = not parents
        if var in interventions:
            ntype = "intervened"
        elif var == treatment:
            ntype = "treatment"
        elif var == outcome:
            ntype = "outcome"
        elif is_root:
            ntype = "root"
        else:
            ntype = "mediator"

        elements.append({"data": {
            "id": var, "label": var,
            "color": _node_color(var, ntype),
            "node_type": ntype,
            "parents": ", ".join(parents) or "none (exogenous)",
            "children": ", ".join(dag.children(var)) or "none (leaf)",
            "is_intervened": var in interventions,
            "iv_value": str(interventions[var]) if var in interventions else "",
        }, "classes": ntype})

    for src, tgt in dag.edges:
        cut = tgt in interventions
        w = weights.get((src, tgt), 1.0)
        elements.append({"data": {
            "source": src, "target": tgt,
            "color": C["edge_cut"] if cut else C["edge"],
            "width": max(1, min(6, abs(w) * 3)),
            "cut": cut,
        }, "classes": "cut" if cut else ""})

    return elements


def scm_to_elements(scm, treatment=None, outcome=None, interventions: dict = None):
    return dag_to_elements(scm.dag, treatment, outcome, interventions)


# ══════════════════════════════════════════════════════════════
# SHARED UI HELPERS
# ══════════════════════════════════════════════════════════════

def section(title, *children, accent_color=None):
    color = accent_color or C["accent"]
    return html.Div([
        html.Div(title, style={
            "color": color, "fontWeight": "700", "fontSize": "13px",
            "fontFamily": "monospace", "marginBottom": "10px",
            "textTransform": "uppercase", "letterSpacing": "0.06em",
        }),
        *children,
    ], style=CARD)


def btn(label, id_, color=None):
    color = color or C["accent"]
    return html.Button(label, id=id_, n_clicks=0, style={
        **BTN["base"], "backgroundColor": color, "color": "#fff",
    })


def ghost_btn(label, id_):
    return html.Button(label, id=id_, n_clicks=0, style={
        **BTN["base"], "backgroundColor": "transparent",
        "color": C["muted"], "border": f"1px solid {C['border']}",
    })


def pill(text, color):
    return html.Span(text, style={
        "backgroundColor": color + "33", "color": color,
        "border": f"1px solid {color}55",
        "borderRadius": "12px", "padding": "2px 10px",
        "fontSize": "10px", "fontWeight": "700",
        "fontFamily": "monospace", "marginLeft": "8px",
    })


def code_block(text, color="#A5F3FC"):
    return html.Code(text, style={
        "display": "block", "backgroundColor": C["bg"],
        "padding": "8px 12px", "borderRadius": "6px",
        "fontSize": "12px", "color": color,
        "fontFamily": "monospace", "whiteSpace": "pre-wrap",
        "marginTop": "6px",
    })


def kv(label, value, value_color=None):
    return html.Div([
        html.Span(label + ": ", style={"color": C["muted"], "fontSize": "12px", "minWidth": "90px", "display": "inline-block"}),
        html.Span(str(value), style={"color": value_color or C["text"], "fontSize": "12px", "fontWeight": "600"}),
    ], style={"marginBottom": "5px"})


# ══════════════════════════════════════════════════════════════
# FEATURE EXTRACTION FROM IMAGE
# ══════════════════════════════════════════════════════════════

def extract_image_features(content_string: str) -> pd.DataFrame:
    """
    Decode a base64 image and extract per-row color/brightness features.
    Returns a DataFrame with columns:
      Red, Green, Blue, Brightness, Contrast, Saturation
    Each row = one horizontal scan-line of the image.
    """
    from PIL import Image
    header, b64data = content_string.split(",", 1)
    img_bytes = base64.b64decode(b64data)
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")

    # Resize tall images so discovery stays fast
    max_rows = 300
    w, h = img.size
    if h > max_rows:
        img = img.resize((w, max_rows), Image.LANCZOS)

    arr = np.array(img, dtype=float)  # (H, W, 3)
    rows = []
    for y in range(arr.shape[0]):
        line = arr[y]               # (W, 3)
        r, g, b = line[:, 0], line[:, 1], line[:, 2]
        R = r.mean() / 255
        G = g.mean() / 255
        B = b.mean() / 255
        brightness = 0.299 * R + 0.587 * G + 0.114 * B
        contrast = line.std() / 255
        cmax, cmin = line.max(axis=1) / 255, line.min(axis=1) / 255
        saturation = (cmax - cmin).mean()
        rows.append([R, G, B, brightness, contrast, saturation])

    return pd.DataFrame(rows, columns=["Red", "Green", "Blue", "Brightness", "Contrast", "Saturation"])


# ══════════════════════════════════════════════════════════════
# VISION-BASED DAG EXTRACTION  (Hugging Face)
# ══════════════════════════════════════════════════════════════

_VISION_MODELS = {
    "Qwen3-VL 8B (recommended)":     "Qwen/Qwen3-VL-8B-Instruct",
    "Qwen3-VL 30B (more accurate)":  "Qwen/Qwen3-VL-30B-A3B-Instruct",
    "Qwen2.5-VL 72B (best)":         "Qwen/Qwen2.5-VL-72B-Instruct",
    "Llama 4 Scout (multimodal)":    "meta-llama/Llama-4-Scout-17B-16E-Instruct",
    "GLM-4.5V (ZhipuAI)":            "zai-org/GLM-4.5V",
}
# HF Router endpoint (replaces deprecated api-inference.huggingface.co)
_HF_ROUTER_URL = "https://router.huggingface.co/v1/chat/completions"

_DAG_PROMPT = (
    "This image shows a causal directed acyclic graph (DAG) diagram. "
    "Extract every node (variable / entity) and every directed edge (causal arrow).\n\n"
    "Return ONLY valid JSON with no other text:\n"
    '{"nodes": ["node1", "node2", ...], "edges": [["source", "target"], ...]}\n\n'
    "Rules:\n"
    "- Copy node labels exactly as written in the diagram (multi-word labels are fine).\n"
    "- Edges follow arrow direction: cause -> effect.\n"
    "- If the image is not a causal graph return {\"nodes\": [], \"edges\": []}."
)


def _parse_dag_json(raw: str):
    """Extract and parse the first JSON object found in raw text."""
    import json as _json
    start = raw.find("{")
    end   = raw.rfind("}") + 1
    if start == -1 or end == 0:
        raise ValueError(f"No JSON found in model response: {raw[:300]}")
    data  = _json.loads(raw[start:end])
    nodes = [str(n).strip() for n in data.get("nodes", []) if str(n).strip()]
    edges = [(str(e[0]).strip(), str(e[1]).strip())
             for e in data.get("edges", []) if len(e) == 2]
    if not nodes:
        raise ValueError("No causal graph structure detected in the image.")
    from causality.core.dag import DAG
    return DAG(nodes=nodes, edges=edges), nodes, edges


def _resize_image_b64(content_string: str, max_px: int = 1024) -> tuple[str, str]:
    """
    Decode a data-URL image, resize so the longest edge <= max_px,
    re-encode as JPEG (smaller payload) and return (media_type, b64_string).
    """
    import base64, io
    from PIL import Image

    header, b64data = content_string.split(",", 1)
    media_type = header.split(":")[1].split(";")[0]

    img = Image.open(io.BytesIO(base64.b64decode(b64data))).convert("RGB")
    w, h = img.size
    if max(w, h) > max_px:
        scale = max_px / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return "image/jpeg", base64.b64encode(buf.getvalue()).decode()


def extract_dag_from_image_hf_api(content_string: str, model_id: str = None):
    """
    Use the HuggingFace Router API to extract a causal DAG from a diagram image.
    Requires HF_TOKEN env var (free account at huggingface.co).
    Endpoint: router.huggingface.co (replaces deprecated api-inference.huggingface.co)
    """
    import os, requests as _req

    media_type, b64data = _resize_image_b64(content_string, max_px=1024)

    token    = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    model_id = model_id or "Qwen/Qwen3-VL-8B-Instruct"

    if not token:
        raise ValueError(
            "HF_TOKEN not set. Get a free token at huggingface.co/settings/tokens "
            "then set it: set HF_TOKEN=hf_xxxx  (CMD)  or  $env:HF_TOKEN='hf_xxxx'  (PowerShell)"
        )

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model_id,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url",
                 "image_url": {"url": f"data:{media_type};base64,{b64data}"}},
                {"type": "text", "text": _DAG_PROMPT},
            ],
        }],
        "max_tokens": 512,
    }

    resp = _req.post(_HF_ROUTER_URL, headers=headers, json=payload, timeout=90)
    if resp.status_code != 200:
        raise RuntimeError(f"HF API error {resp.status_code}: {resp.text[:300]}")

    raw = resp.json()["choices"][0]["message"]["content"].strip()
    return _parse_dag_json(raw)


def extract_dag_from_image_local(content_string: str, model_id: str = None):
    """
    Run a vision-language model locally via transformers.
    Defaults to SmolVLM-Instruct (256 M params — runs on CPU, ~1 GB RAM).
    Larger models (Qwen2-VL-7B, LLaVA) need a GPU.
    """
    import base64, io
    import torch
    from PIL import Image
    from transformers import AutoProcessor, AutoModelForVision2Seq

    _, b64data = content_string.split(",", 1)
    img = Image.open(io.BytesIO(base64.b64decode(b64data))).convert("RGB")

    model_id  = model_id or "HuggingFaceTB/SmolVLM-Instruct"
    processor = AutoProcessor.from_pretrained(model_id)
    model     = AutoModelForVision2Seq.from_pretrained(
        model_id, torch_dtype=torch.float32, device_map="auto"
    )

    messages = [{
        "role": "user",
        "content": [{"type": "image"}, {"type": "text", "text": _DAG_PROMPT}],
    }]
    text   = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=text, images=[img], return_tensors="pt").to(model.device)

    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=512)

    decoded = processor.decode(out[0], skip_special_tokens=True)
    # Strip the echoed prompt — keep only the assistant reply
    for marker in ["assistant\n", "Assistant\n", "ASSISTANT\n"]:
        if marker in decoded:
            decoded = decoded[decoded.index(marker) + len(marker):]
            break
    return _parse_dag_json(decoded)


# ══════════════════════════════════════════════════════════════
# CSV PARSER
# ══════════════════════════════════════════════════════════════

def parse_csv(content_string: str) -> pd.DataFrame:
    header, b64data = content_string.split(",", 1)
    decoded = base64.b64decode(b64data).decode("utf-8", errors="replace")
    return pd.read_csv(io.StringIO(decoded))


# ══════════════════════════════════════════════════════════════
# MANUAL GRAPH PARSER
# ══════════════════════════════════════════════════════════════

def parse_manual_graph(nodes_text: str, edges_text: str):
    """
    Parse plain-text graph definition.
    nodes_text:  "X, Y, Z, W"
    edges_text:  "X->Y, Y->Z, X->W"
    Returns (dag, None) or raises ValueError.
    """
    from causality.core.dag import DAG
    nodes = [n.strip() for n in nodes_text.replace(";", ",").split(",") if n.strip()]
    if not nodes:
        raise ValueError("No nodes specified.")
    edges = []
    for token in edges_text.replace(";", ",").split(","):
        token = token.strip()
        if not token:
            continue
        for sep in ["->", "-->"]:
            if sep in token:
                parts = token.split(sep)
                src, tgt = parts[0].strip(), parts[1].strip()
                edges.append((src, tgt))
                break
        else:
            raise ValueError(f"Cannot parse edge: '{token}' (use 'A->B' format)")
    dag = DAG(nodes=nodes, edges=edges)
    return dag


# ══════════════════════════════════════════════════════════════
# DAG <-> JSON SERIALIZATION (for dcc.Store)
# ══════════════════════════════════════════════════════════════

def dag_to_json(dag) -> dict:
    return {"nodes": dag.nodes, "edges": [[s, t] for s, t in dag.edges]}


def json_to_dag(d: dict):
    from causality.core.dag import DAG
    return DAG(nodes=d["nodes"], edges=[tuple(e) for e in d["edges"]])


# ══════════════════════════════════════════════════════════════
# GLOBAL SCM REGISTRY  (server-side; fine for local app)
# ══════════════════════════════════════════════════════════════

_SCM_REGISTRY: Dict[str, Any] = {}
_SCM_META: Dict[str, Dict] = {}  # {key: {treatment, outcome}}


def register_scm(key: str, scm, treatment: str = None, outcome: str = None):
    _SCM_REGISTRY[key] = scm
    _SCM_META[key] = {"treatment": treatment, "outcome": outcome}


def get_scm(key: str):
    return _SCM_REGISTRY.get(key)


# ══════════════════════════════════════════════════════════════
# TAB 1: DISCOVERY LAYOUT
# ══════════════════════════════════════════════════════════════

def tab1_layout():
    upload_style = {
        "width": "100%", "height": "90px",
        "borderWidth": "2px", "borderStyle": "dashed",
        "borderRadius": "10px", "borderColor": C["border"],
        "textAlign": "center", "lineHeight": "90px",
        "cursor": "pointer", "color": C["muted"],
        "backgroundColor": C["bg"], "marginBottom": "8px",
        "fontSize": "13px",
    }
    return html.Div([
        # ── Left column: inputs ──────────────────────────────
        html.Div([
            # Built-in examples
            section("Load Built-in Example",
                html.Div([
                    html.Button("Smoking -> Cancer (4 nodes)", id="ex-smoking-btn", n_clicks=0,
                        style={**BTN["base"], "backgroundColor": C["accent"], "color": "#fff", "marginBottom": "6px"}),
                    html.Button("Education -> Wellbeing (7 nodes)", id="ex-education-btn", n_clicks=0,
                        style={**BTN["base"], "backgroundColor": C["accent2"], "color": "#fff", "marginBottom": "6px"}),
                    html.Button("Confounded Treatment (3 nodes)", id="ex-confounded-btn", n_clicks=0,
                        style={**BTN["base"], "backgroundColor": C["green"], "color": "#fff"}),
                ]),
            ),

            # CSV upload
            section("Upload Tabular Data (CSV)",
                dcc.Upload(id="upload-csv", children=html.Div([
                    html.Span("Drag & Drop or "),
                    html.A("Browse CSV file", style={"color": C["accent"]}),
                ]), style=upload_style, multiple=False),
                html.Div(id="csv-preview", style={"color": C["muted"], "fontSize": "12px"}),
            ),

            # Image upload
            section("Upload Image (DAG diagram or data)",
                dcc.Upload(id="upload-image", children=html.Div([
                    html.Span("Drag & Drop or "),
                    html.A("Browse Image (PNG/JPG)", style={"color": C["orange"]}),
                ]), style={**upload_style, "borderColor": C["orange"]}, multiple=False),
                html.Div(id="image-preview"),
                # Model selector
                html.P("Vision model:", style={"color": C["muted"], "fontSize": "12px",
                                               "margin": "8px 0 4px"}),
                dcc.Dropdown(
                    id="vision-model-select",
                    options=[{"label": k, "value": v} for k, v in _VISION_MODELS.items()],
                    value="Qwen/Qwen2-VL-7B-Instruct",
                    clearable=False,
                    style={"backgroundColor": C["bg"], "color": "#000",
                           "borderColor": C["border"], "marginBottom": "6px"},
                ),
                # Inference mode toggle
                html.Div([
                    dcc.RadioItems(
                        id="vision-mode",
                        options=[
                            {"label": "  HF Inference API  (fast, needs HF_TOKEN)", "value": "api"},
                            {"label": "  Local  (no key, needs GPU for large models)", "value": "local"},
                        ],
                        value="api",
                        labelStyle={"display": "block", "color": C["muted"],
                                    "fontSize": "11px", "marginBottom": "4px"},
                    ),
                ], style={"marginBottom": "8px"}),
                dcc.Loading(
                    id="extract-loading",
                    type="circle",
                    color=C["orange"],
                    children=[
                        html.Button(
                            "Extract Causal Graph from Image",
                            id="extract-dag-btn", n_clicks=0,
                            style={**BTN["base"], "backgroundColor": C["orange"], "color": "#fff"},
                        ),
                        html.Div(id="extract-dag-status", style={
                            "marginTop": "6px", "fontSize": "12px",
                            "fontFamily": "monospace", "whiteSpace": "pre-wrap",
                        }),
                    ],
                ),
                html.P(
                    "HF API: set HF_TOKEN for higher limits (free at huggingface.co). "
                    "Local: SmolVLM runs on CPU; larger models need a GPU.",
                    style={"color": C["muted"], "fontSize": "11px", "margin": "4px 0 0"},
                ),
            ),

            # Manual builder
            section("Build Graph Manually",
                html.P("Node names (comma-separated):", style={"color": C["muted"], "fontSize": "12px", "margin": "0 0 4px"}),
                dcc.Input(id="manual-nodes", type="text", placeholder="X, Y, Z, W",
                    style={"width": "100%", "boxSizing": "border-box", "backgroundColor": C["bg"],
                           "color": C["text"], "border": f"1px solid {C['border']}",
                           "borderRadius": "6px", "padding": "7px 10px", "marginBottom": "8px", "fontSize": "13px"}),
                html.P("Edges (A->B, B->C ...):", style={"color": C["muted"], "fontSize": "12px", "margin": "0 0 4px"}),
                dcc.Input(id="manual-edges", type="text", placeholder="X->Y, Y->Z",
                    style={"width": "100%", "boxSizing": "border-box", "backgroundColor": C["bg"],
                           "color": C["text"], "border": f"1px solid {C['border']}",
                           "borderRadius": "6px", "padding": "7px 10px", "marginBottom": "8px", "fontSize": "13px"}),
                btn("Build Graph", "manual-build-btn", C["accent"]),
            ),

        ], style={"width": "320px", "minWidth": "320px", "overflowY": "auto",
                  "maxHeight": "calc(100vh - 120px)"}),

        # ── Middle column: settings + run ────────────────────
        html.Div([
            section("Discovery Algorithm",
                html.P("Algorithm:", style={"color": C["muted"], "fontSize": "12px", "margin": "0 0 4px"}),
                dcc.Dropdown(id="algo-select",
                    options=[
                        {"label": "PC  (constraint-based, any distribution)", "value": "pc"},
                        {"label": "NOTEARS  (continuous optimization, linear)", "value": "notears"},
                        {"label": "LiNGAM  (non-Gaussian, identifies order)", "value": "lingam"},
                        {"label": "Manual  (use graph defined above)", "value": "manual"},
                    ],
                    value="pc",
                    style={"backgroundColor": C["bg"], "color": "#000",
                           "borderColor": C["border"], "marginBottom": "10px"},
                    clearable=False,
                ),
                html.P("Significance level (alpha):", style={"color": C["muted"], "fontSize": "12px", "margin": "0 0 4px"}),
                dcc.Slider(id="alpha-slider", min=0.01, max=0.2, step=0.01, value=0.05,
                    marks={0.01: "0.01", 0.05: "0.05", 0.1: "0.1", 0.2: "0.2"},
                    tooltip={"placement": "bottom"},
                ),
                html.Div(style={"height": "10px"}),
                html.P("Treatment variable:", style={"color": C["muted"], "fontSize": "12px", "margin": "8px 0 4px"}),
                dcc.Dropdown(id="treatment-select-d1", options=[], placeholder="(select after loading data)",
                    style={"backgroundColor": C["bg"], "color": "#000",
                           "borderColor": C["border"], "marginBottom": "10px"},
                ),
                html.P("Outcome variable:", style={"color": C["muted"], "fontSize": "12px", "margin": "0 0 4px"}),
                dcc.Dropdown(id="outcome-select-d1", options=[], placeholder="(select after loading data)",
                    style={"backgroundColor": C["bg"], "color": "#000", "borderColor": C["border"]},
                ),
            ),

            btn("Run Causal Discovery", "run-discovery-btn", C["accent"]),

            html.Div(id="discovery-status", style={"color": C["muted"], "fontSize": "12px",
                                                     "marginBottom": "8px", "fontFamily": "monospace"}),

            # Identification results
            html.Div(id="ident-results"),

        ], style={"flex": "1", "overflowY": "auto", "maxHeight": "calc(100vh - 120px)",
                  "paddingLeft": "14px", "paddingRight": "14px"}),

        # ── Right column: graph preview ───────────────────────
        html.Div([
            section("Discovered Causal Graph",
                cyto.Cytoscape(
                    id="discovery-graph",
                    layout={"name": "cose", "animate": True, "animationDuration": 500,
                            "nodeRepulsion": 7000, "idealEdgeLength": 130},
                    style={"width": "100%", "height": "400px", "backgroundColor": C["bg"],
                           "borderRadius": "8px"},
                    stylesheet=STYLESHEET,
                    elements=[],
                    userZoomingEnabled=True,
                    userPanningEnabled=True,
                    autoRefreshLayout=False,
                ),
                accent_color=C["accent2"],
            ),
            html.Div([
                html.Button("Open in Visualizer (Tab 2) ->", id="open-viz-btn", n_clicks=0,
                    style={**BTN["base"], "backgroundColor": C["green"], "color": "#fff",
                           "marginTop": "6px"}),
            ]),
        ], style={"width": "360px", "minWidth": "360px", "overflowY": "auto",
                  "maxHeight": "calc(100vh - 120px)"}),

    ], style={"display": "flex", "gap": "14px", "padding": "16px",
              "height": "calc(100vh - 120px)", "boxSizing": "border-box"})


# ══════════════════════════════════════════════════════════════
# TAB 2: VISUALIZATION LAYOUT
# ══════════════════════════════════════════════════════════════

def tab2_layout(opts=None, treatment_val=None, outcome_val=None):
    """
    opts: list of {"label": n, "value": n} dicts — pre-populated from dag-store.
    Passing these at render time avoids the race condition where populate_viz_dropdowns
    fires before the components exist.
    """
    opts = opts or []
    return html.Div([
        # ── Main graph ───────────────────────────────────────
        html.Div([
            cyto.Cytoscape(
                id="scm-graph",
                layout={"name": "cose", "animate": True, "animationDuration": 600,
                        "nodeRepulsion": 9000, "idealEdgeLength": 160,
                        "gravity": 0.4, "numIter": 1500},
                style={"width": "100%", "height": "100%"},
                stylesheet=STYLESHEET,
                elements=[],
                userZoomingEnabled=True,
                userPanningEnabled=True,
                autoRefreshLayout=False,
            ),
            # Overlay legend
            html.Div([
                *[html.Div([
                    html.Span(style={"display": "inline-block", "width": "10px", "height": "10px",
                                     "borderRadius": "50%", "backgroundColor": col,
                                     "marginRight": "6px", "verticalAlign": "middle"}),
                    html.Span(lbl, style={"color": C["muted"], "fontSize": "11px"}),
                ], style={"marginBottom": "4px"})
                for lbl, col in [
                    ("Exogenous (root)", C["root"]),
                    ("Mediator", C["mediator"]),
                    ("Treatment", C["treatment"]),
                    ("Outcome", C["outcome"]),
                    ("Intervened do(X=v)", C["intervened"]),
                ]],
                html.Div("Dashed edge = cut by do()",
                         style={"color": C["muted"], "fontSize": "10px", "marginTop": "6px",
                                "borderTop": f"1px solid {C['border']}", "paddingTop": "6px"}),
            ], style={
                "position": "absolute", "top": "14px", "left": "14px",
                "backgroundColor": C["surface"] + "dd",
                "border": f"1px solid {C['border']}", "borderRadius": "8px",
                "padding": "10px 12px",
            }),
        ], style={"flex": "1", "backgroundColor": C["bg"], "borderRadius": "12px",
                  "overflow": "hidden", "position": "relative",
                  "minHeight": "500px"}),

        # ── Right sidebar ─────────────────────────────────────
        html.Div([

            # Node inspector
            section("Node Inspector",
                html.Div(id="node-info", children=[
                    html.P("Click a node to inspect it.",
                           style={"color": C["muted"], "fontSize": "13px", "margin": 0}),
                ]),
            ),

            # Interventions
            section("do(X = v) Interventions",
                html.P("Add variables and set specific values:",
                       style={"color": C["muted"], "fontSize": "12px", "margin": "0 0 8px"}),
                html.Div([
                    dcc.Dropdown(id="iv-node-select", options=opts, placeholder="Variable",
                        style={"backgroundColor": C["bg"], "color": "#000",
                               "borderColor": C["border"], "flex": "1"}),
                    dcc.Input(id="iv-value-input", type="number", placeholder="value",
                        value=0, style={
                            "width": "80px", "backgroundColor": C["bg"], "color": C["text"],
                            "border": f"1px solid {C['border']}", "borderRadius": "6px",
                            "padding": "7px 8px", "marginLeft": "8px", "fontSize": "13px",
                        }),
                    html.Button("+", id="iv-add-btn", n_clicks=0, style={
                        "marginLeft": "6px", "backgroundColor": C["accent"], "color": "#fff",
                        "border": "none", "borderRadius": "6px", "padding": "7px 12px",
                        "cursor": "pointer", "fontWeight": "bold", "fontSize": "16px",
                    }),
                ], style={"display": "flex", "alignItems": "center", "marginBottom": "10px"}),
                html.Div(id="iv-list"),
                html.Div([
                    html.Button("Apply All", id="iv-apply-btn", n_clicks=0, style={
                        **BTN["base"], "backgroundColor": C["orange"], "color": "#fff",
                        "flex": "1", "marginRight": "6px",
                    }),
                    html.Button("Clear", id="iv-clear-btn", n_clicks=0, style={
                        **BTN["base"], "backgroundColor": "transparent",
                        "color": C["muted"], "border": f"1px solid {C['border']}",
                        "flex": "1",
                    }),
                ], style={"display": "flex"}),
                accent_color=C["orange"],
            ),

            # d-Separation
            section("d-Separation: X _|_ Y | Z",
                html.Div([
                    dcc.Dropdown(id="dsep-x", options=opts, placeholder="X",
                        style={"backgroundColor": C["bg"], "color": "#000", "borderColor": C["border"],
                               "flex": "1", "marginRight": "6px"}),
                    dcc.Dropdown(id="dsep-y", options=opts, placeholder="Y",
                        style={"backgroundColor": C["bg"], "color": "#000", "borderColor": C["border"],
                               "flex": "1"}),
                ], style={"display": "flex", "marginBottom": "6px"}),
                dcc.Dropdown(id="dsep-z", options=opts, placeholder="Conditioning set Z",
                    multi=True,
                    style={"backgroundColor": C["bg"], "color": "#000",
                           "borderColor": C["border"], "marginBottom": "8px"}),
                btn("Check", "dsep-btn", C["green"]),
                html.Div(id="dsep-result"),
                accent_color=C["green"],
            ),

            # Counterfactual / But-For
            section("'But For' Counterfactual",
                html.P("Requires an SCM (built-in examples only).",
                       style={"color": C["muted"], "fontSize": "11px", "margin": "0 0 8px"}),
                html.Div(id="cf-obs-inputs"),
                html.Div([
                    dcc.Dropdown(id="cf-cause", options=opts, placeholder="Cause variable",
                        style={"backgroundColor": C["bg"], "color": "#000",
                               "borderColor": C["border"], "flex": "1", "marginRight": "6px"}),
                    dcc.Input(id="cf-cause-val", type="number", value=0, placeholder="cf value",
                        style={"width": "80px", "backgroundColor": C["bg"], "color": C["text"],
                               "border": f"1px solid {C['border']}", "borderRadius": "6px",
                               "padding": "7px 8px", "fontSize": "13px"}),
                ], style={"display": "flex", "marginBottom": "6px"}),
                dcc.Dropdown(id="cf-outcome", options=opts, placeholder="Outcome variable",
                    style={"backgroundColor": C["bg"], "color": "#000",
                           "borderColor": C["border"], "marginBottom": "8px"}),
                btn("Run But-For Test", "cf-run-btn", C["red"]),
                html.Div(id="cf-result"),
                accent_color=C["red"],
            ),

            # Sampling
            section("Live Sampling",
                html.P("Requires an SCM (built-in examples only).",
                       style={"color": C["muted"], "fontSize": "11px", "margin": "0 0 8px"}),
                html.Div([
                    dcc.Input(id="n-samples", type="number", value=1000, min=50, max=20000, step=50,
                        style={"flex": "1", "backgroundColor": C["bg"], "color": C["text"],
                               "border": f"1px solid {C['border']}", "borderRadius": "6px",
                               "padding": "7px 10px", "marginRight": "8px", "fontSize": "13px"}),
                    btn("Sample", "sample-btn", C["accent2"]),
                ], style={"display": "flex", "alignItems": "center"}),
                html.Div(id="sample-stats"),
                accent_color=C["accent2"],
            ),

        ], style={
            "width": "310px", "minWidth": "310px",
            "overflowY": "auto", "maxHeight": "calc(100vh - 120px)",
        }),

    ], style={"display": "flex", "gap": "14px", "padding": "16px",
              "height": "calc(100vh - 120px)", "boxSizing": "border-box"})


# ══════════════════════════════════════════════════════════════
# MAIN APP LAYOUT
# ══════════════════════════════════════════════════════════════

def main_layout():
    return html.Div([
        # Header
        html.Div([
            html.Div([
                html.Span("Causality", style={"color": C["accent"], "fontWeight": "800",
                                              "fontSize": "20px", "fontFamily": "monospace"}),
                html.Span(" — Multimodal Causal Inference",
                          style={"color": C["muted"], "fontSize": "14px", "marginLeft": "8px"}),
            ]),
            html.Div([
                html.Span("Pearl's do-calculus", style={"color": C["muted"], "fontSize": "11px",
                                                         "marginRight": "14px"}),
                html.Span("'But For' test", style={"color": C["muted"], "fontSize": "11px",
                                                    "marginRight": "14px"}),
                html.Span("SCM counterfactuals", style={"color": C["muted"], "fontSize": "11px"}),
            ]),
        ], style={
            "display": "flex", "justifyContent": "space-between", "alignItems": "center",
            "padding": "14px 20px", "borderBottom": f"1px solid {C['border']}",
            "backgroundColor": C["surface"],
        }),

        # Tabs
        dcc.Tabs(id="main-tabs", value="tab-discover", children=[
            dcc.Tab(label="  Discover & Analyze  ", value="tab-discover",
                style={"backgroundColor": C["surface"], "color": C["muted"],
                       "border": f"1px solid {C['border']}", "borderRadius": "0",
                       "padding": "10px 20px", "fontFamily": "monospace", "fontWeight": "600"},
                selected_style={"backgroundColor": C["bg"], "color": C["accent"],
                                "border": f"1px solid {C['border']}",
                                "borderBottom": f"2px solid {C['accent']}",
                                "padding": "10px 20px", "fontFamily": "monospace", "fontWeight": "700"},
            ),
            dcc.Tab(label="  Visualize & Intervene  ", value="tab-visualize",
                style={"backgroundColor": C["surface"], "color": C["muted"],
                       "border": f"1px solid {C['border']}", "borderRadius": "0",
                       "padding": "10px 20px", "fontFamily": "monospace", "fontWeight": "600"},
                selected_style={"backgroundColor": C["bg"], "color": C["orange"],
                                "border": f"1px solid {C['border']}",
                                "borderBottom": f"2px solid {C['orange']}",
                                "padding": "10px 20px", "fontFamily": "monospace", "fontWeight": "700"},
            ),
        ], style={"backgroundColor": C["surface"], "borderBottom": f"1px solid {C['border']}"}),

        html.Div(id="tab-content"),

        # Stores
        dcc.Store(id="dag-store", data=None),
        dcc.Store(id="scm-key-store", data=None),
        dcc.Store(id="treatment-store", data=None),
        dcc.Store(id="outcome-store", data=None),
        dcc.Store(id="iv-store", data={}),
        dcc.Store(id="tab-trigger", data=0),

    ], style={"backgroundColor": C["bg"], "minHeight": "100vh",
              "color": C["text"], "fontFamily": "'Segoe UI', system-ui, sans-serif"})


# ══════════════════════════════════════════════════════════════
# VISUALIZER CLASS
# ══════════════════════════════════════════════════════════════

# ──────────────────────────────────────────────────────────────────────
# Built-in example metadata (so node inspector shows real equations)
# ──────────────────────────────────────────────────────────────────────

def _attach_example_meta(scm, meta_dict: dict):
    """Attach pre-defined metadata to hardcoded SCM equations."""
    for var, meta in meta_dict.items():
        if var in scm._equations:
            scm._equations[var].meta = meta


_EDUCATION_META = {
    "SES": dict(
        type="root_continuous",
        equation_str="SES  ~  N(0.0,  1.0^2)   [exogenous root]",
        coefficients={}, intercept=0.0,
        r2=None, noise_std=1.0, n_samples="synthetic",
    ),
    "Health": dict(
        type="root_continuous",
        equation_str="Health  ~  N(0.0,  1.0^2)   [exogenous root]",
        coefficients={}, intercept=0.0,
        r2=None, noise_std=1.0, n_samples="synthetic",
    ),
    "Education": dict(
        type="linear",
        equation_str="Education  =  + 0.600*SES  + 0.000  +  e",
        coefficients={"SES": 0.6}, intercept=0.0,
        r2=None, noise_std=0.8, n_samples="synthetic",
    ),
    "Skill": dict(
        type="linear",
        equation_str="Skill  =  + 0.500*Education  + 0.300*Health  + 0.000  +  e",
        coefficients={"Education": 0.5, "Health": 0.3}, intercept=0.0,
        r2=None, noise_std=0.5, n_samples="synthetic",
    ),
    "Income": dict(
        type="linear",
        equation_str="Income  =  + 0.700*Skill  + 0.300*Education  + 0.400*SES  + 0.000  +  e",
        coefficients={"Skill": 0.7, "Education": 0.3, "SES": 0.4}, intercept=0.0,
        r2=None, noise_std=0.5, n_samples="synthetic",
    ),
    "JobSat": dict(
        type="linear",
        equation_str="JobSat  =  + 0.600*Skill  - 0.150*Income  + 0.000  +  e",
        coefficients={"Skill": 0.6, "Income": -0.15}, intercept=0.0,
        r2=None, noise_std=0.4, n_samples="synthetic",
    ),
    "Wellbeing": dict(
        type="linear",
        equation_str="Wellbeing  =  + 0.500*Income  + 0.400*JobSat  + 0.300*Health  + 0.000  +  e",
        coefficients={"Income": 0.5, "JobSat": 0.4, "Health": 0.3}, intercept=0.0,
        r2=None, noise_std=0.3, n_samples="synthetic",
    ),
}

_SMOKING_META = {
    "Genetics": dict(
        type="root_continuous",
        equation_str="Genetics  =  1  if  N(0,1) > 0.7  else  0   [Bernoulli-like root]",
        coefficients={}, intercept=0.0,
        r2=None, noise_std=None, n_samples="synthetic",
    ),
    "Smoking": dict(
        type="logistic",
        equation_str="Smoking  =  1  if  (0.300 + 0.400*Genetics + e) > 0.5",
        coefficients={"Genetics": 0.4}, intercept=0.3,
        r2=None, noise_std=0.3, n_samples="synthetic",
    ),
    "Tar": dict(
        type="linear",
        equation_str="Tar  =  + 0.800*Smoking  + max(0, e)",
        coefficients={"Smoking": 0.8}, intercept=0.0,
        r2=None, noise_std=0.1, n_samples="synthetic",
    ),
    "Cancer": dict(
        type="logistic",
        equation_str="Cancer  =  1  if  (0.600*Tar + 0.500*Genetics + e) > 0.8",
        coefficients={"Tar": 0.6, "Genetics": 0.5}, intercept=0.0,
        r2=None, noise_std=0.3, n_samples="synthetic",
    ),
}

_CONFOUNDED_META = {
    "Confounder": dict(
        type="root_continuous",
        equation_str="Confounder  ~  N(0.0,  1.0^2)   [unobserved confounder]",
        coefficients={}, intercept=0.0,
        r2=None, noise_std=1.0, n_samples="synthetic",
    ),
    "Treatment": dict(
        type="logistic",
        equation_str="Treatment  =  1  if  (0.500*Confounder + e) > 0",
        coefficients={"Confounder": 0.5}, intercept=0.0,
        r2=None, noise_std=0.5, n_samples="synthetic",
    ),
    "Outcome": dict(
        type="linear",
        equation_str="Outcome  =  + 2.000*Treatment  + 0.800*Confounder  + 0.000  +  e",
        coefficients={"Treatment": 2.0, "Confounder": 0.8}, intercept=0.0,
        r2=None, noise_std=0.5, n_samples="synthetic",
    ),
}


class SCMVisualizer:
    """Interactive two-tab Dash app for causal model analysis."""

    def __init__(self, scm=None, dag=None, treatment=None, outcome=None):
        if scm is None and dag is None:
            raise ValueError("Provide either an SCM or a DAG.")
        self.scm = scm
        self.dag = dag if dag is not None else (scm.dag if scm else None)
        self.treatment = treatment
        self.outcome = outcome

        # Register built-in examples
        self._load_examples()

        # If an SCM was passed directly, register it as "custom"
        if scm is not None:
            register_scm("custom", scm, treatment, outcome)

        self._app = self._build_app()

    def _load_examples(self):
        """Lazily build and register all built-in example SCMs with metadata."""
        try:
            from examples.smoking_cancer import create_scm as _smoking
            scm = _smoking()
            _attach_example_meta(scm, _SMOKING_META)
            register_scm("smoking", scm, "Smoking", "Cancer")
        except Exception:
            pass
        try:
            from examples.education_career import build_education_scm as _edu
            scm = _edu()
            _attach_example_meta(scm, _EDUCATION_META)
            register_scm("education", scm, "Education", "Wellbeing")
        except Exception:
            pass
        # Confounded
        try:
            from causality.core.scm import SCM, StructuralEquation, GaussianNoise
            eq_z = StructuralEquation("Confounder", [], lambda pa, u: u, GaussianNoise(0, 1))
            eq_t = StructuralEquation("Treatment", ["Confounder"],
                lambda pa, u: float((0.5*pa["Confounder"]+u)>0), GaussianNoise(0, 0.5))
            eq_y = StructuralEquation("Outcome", ["Treatment", "Confounder"],
                lambda pa, u: 2*pa["Treatment"]+0.8*pa["Confounder"]+u, GaussianNoise(0, 0.5))
            scm_c = SCM([eq_z, eq_t, eq_y])
            _attach_example_meta(scm_c, _CONFOUNDED_META)
            register_scm("confounded", scm_c, "Treatment", "Outcome")
        except Exception:
            pass

    def _build_app(self):
        app = dash.Dash(__name__, title="Causality Visualizer",
                        suppress_callback_exceptions=True)
        app.layout = main_layout()
        self._register_callbacks(app)
        return app

    # ──────────────────────────────────────────────────────────
    def _register_callbacks(self, app):

        # Render tab content — pass current nodes to tab2 so dropdowns are pre-populated
        @app.callback(
            Output("tab-content", "children"),
            Input("main-tabs", "value"),
            State("dag-store",       "data"),
            State("treatment-store", "data"),
            State("outcome-store",   "data"),
        )
        def render_tab(tab, dag_data, treatment, outcome):
            if tab == "tab-discover":
                return tab1_layout()
            nodes = dag_data.get("nodes", []) if dag_data else []
            opts = [{"label": n, "value": n} for n in nodes]
            return tab2_layout(opts, treatment, outcome)

        # ── TAB 1: populate variable dropdowns after data load ─
        @app.callback(
            Output("treatment-select-d1", "options"),
            Output("outcome-select-d1",   "options"),
            Input("dag-store", "data"),
            prevent_initial_call=True,
        )
        def update_var_dropdowns(dag_data):
            if not dag_data:
                return [], []
            nodes = dag_data.get("nodes", [])
            opts = [{"label": n, "value": n} for n in nodes]
            return opts, opts

        # ── TAB 1: handle all actions ──────────────────────────
        @app.callback(
            Output("dag-store",       "data"),
            Output("scm-key-store",   "data"),
            Output("treatment-store", "data"),
            Output("outcome-store",   "data"),
            Output("discovery-status","children"),
            Output("discovery-graph", "elements"),
            Output("ident-results",   "children"),
            # TAB 1 inputs
            Input("ex-smoking-btn",    "n_clicks"),
            Input("ex-education-btn",  "n_clicks"),
            Input("ex-confounded-btn", "n_clicks"),
            Input("run-discovery-btn", "n_clicks"),
            Input("manual-build-btn",  "n_clicks"),
            # State
            State("upload-csv",          "contents"),
            State("upload-image",        "contents"),
            State("manual-nodes",        "value"),
            State("manual-edges",        "value"),
            State("algo-select",         "value"),
            State("alpha-slider",        "value"),
            State("treatment-select-d1", "value"),
            State("outcome-select-d1",   "value"),
            prevent_initial_call=True,
        )
        def handle_tab1_actions(
            ex_sm, ex_edu, ex_conf, run_clicks, manual_clicks,
            csv_content, img_content,
            manual_nodes, manual_edges,
            algo, alpha,
            treatment_sel, outcome_sel,
        ):
            triggered = ctx.triggered_id
            dag_data, scm_key, treatment, outcome = None, None, None, None
            status, elements, ident_div = "", [], html.Div()

            # ── Load built-in example ──────────────────────────
            if triggered in ("ex-smoking-btn", "ex-education-btn", "ex-confounded-btn"):
                key_map = {
                    "ex-smoking-btn":    ("smoking",    "Smoking",    "Cancer"),
                    "ex-education-btn":  ("education",  "Education",  "Wellbeing"),
                    "ex-confounded-btn": ("confounded", "Treatment",  "Outcome"),
                }
                scm_key, treatment, outcome = key_map[triggered]
                scm = get_scm(scm_key)
                if scm is None:
                    status = f"Could not load '{scm_key}' example."
                    return dash.no_update, dash.no_update, dash.no_update, dash.no_update, status, [], html.Div()
                dag = scm.dag
                dag_data = dag_to_json(dag)
                elems = scm_to_elements(scm, treatment, outcome)
                ident_div = _build_ident_div(dag, treatment, outcome)
                status = f"Loaded '{scm_key}' example. SCM active."
                return dag_data, scm_key, treatment, outcome, status, elems, ident_div

            # ── Manual graph ───────────────────────────────────
            if triggered == "manual-build-btn":
                if not manual_nodes:
                    return (dash.no_update,)*4 + ("Specify node names first.", [], html.Div())
                try:
                    dag = parse_manual_graph(manual_nodes or "", manual_edges or "")
                    dag_data = dag_to_json(dag)
                    elems = dag_to_elements(dag, treatment_sel, outcome_sel)
                    treatment = treatment_sel
                    outcome   = outcome_sel
                    ident_div = _build_ident_div(dag, treatment, outcome) if treatment and outcome else html.Div()
                    status = f"Manual graph built: {len(dag.nodes)} nodes, {len(dag.edges)} edges."
                    return dag_data, None, treatment, outcome, status, elems, ident_div
                except Exception as e:
                    return (dash.no_update,)*4 + (f"Error: {e}", [], html.Div())

            # ── Run discovery on data ──────────────────────────
            if triggered == "run-discovery-btn":
                try:
                    # Get data
                    if csv_content:
                        df = parse_csv(csv_content)
                        data_source = "CSV"
                    elif img_content:
                        df = extract_image_features(img_content)
                        data_source = "image features"
                    else:
                        return (dash.no_update,)*4 + ("Upload a CSV first.", [], html.Div())

                    if algo == "manual":
                        return (dash.no_update,)*4 + ("Use 'Build Graph Manually' for manual graphs.", [], html.Div())

                    # Keep full df for SCM fitting; use numeric-only for discovery
                    df_num = df.select_dtypes(include=[np.number]).dropna()
                    if df_num.shape[1] < 2:
                        return (dash.no_update,)*4 + ("Need at least 2 numeric columns.", [], html.Div())

                    if algo == "pc":
                        from causality.discovery.pc import PCAlgorithm
                        disc = PCAlgorithm(alpha=alpha)
                    elif algo == "notears":
                        from causality.discovery.notears import NOTEARS
                        disc = NOTEARS()
                    elif algo == "lingam":
                        from causality.discovery.lingam import LiNGAM
                        disc = LiNGAM()
                    else:
                        return (dash.no_update,)*4 + (f"Unknown algorithm: {algo}", [], html.Div())

                    dag = disc.fit(df_num)

                    # ── Fit structural equations from data ─────────────
                    from causality.learning.scm_learner import SCMLearner
                    learner  = SCMLearner()
                    scm      = learner.fit(dag, df_num)
                    scm_key  = "discovered"
                    register_scm(scm_key, scm, treatment_sel, outcome_sel)
                    # Attach learner metadata to the SCM for node inspector
                    scm._learner_meta = learner.all_meta()

                    treatment = treatment_sel
                    outcome   = outcome_sel
                    dag_data  = dag_to_json(dag)
                    elems     = dag_to_elements(dag, treatment, outcome)
                    ident_div = _build_ident_div(dag, treatment, outcome) if treatment and outcome else html.Div()
                    n_eq      = len(scm._learner_meta)
                    status    = (f"{algo.upper()} complete: {len(dag.nodes)} nodes, "
                                 f"{len(dag.edges)} edges. "
                                 f"SCM fitted ({n_eq} equations from {data_source}).")
                    return dag_data, scm_key, treatment, outcome, status, elems, ident_div

                except Exception as e:
                    import traceback
                    return (dag_data,)*1 + (dash.no_update,)*3 + (f"Error: {e}", [], html.Div())

            return dash.no_update, dash.no_update, dash.no_update, dash.no_update, "", [], html.Div()

        # ── Extract DAG from image (dedicated callback) ────────
        @app.callback(
            Output("dag-store",        "data",     allow_duplicate=True),
            Output("scm-key-store",    "data",     allow_duplicate=True),
            Output("treatment-store",  "data",     allow_duplicate=True),
            Output("outcome-store",    "data",     allow_duplicate=True),
            Output("discovery-status", "children", allow_duplicate=True),
            Output("discovery-graph",  "elements", allow_duplicate=True),
            Output("ident-results",    "children", allow_duplicate=True),
            Output("extract-dag-status", "children"),
            Input("extract-dag-btn",     "n_clicks"),
            State("upload-image",        "contents"),
            State("vision-model-select", "value"),
            State("vision-mode",         "value"),
            State("treatment-select-d1", "value"),
            State("outcome-select-d1",   "value"),
            prevent_initial_call=True,
        )
        def extract_dag_from_image(n, img_content, vision_model, vision_mode,
                                   treatment_sel, outcome_sel):
            no_change = (dash.no_update,) * 7

            if not n:
                return *no_change, dash.no_update

            if not img_content:
                return *no_change, html.Span("Upload an image first.",
                                             style={"color": C["red"]})

            model_id = vision_model or "Qwen/Qwen2-VL-7B-Instruct"
            mode     = vision_mode  or "api"
            model_short = model_id.split("/")[-1]

            try:
                if mode == "local":
                    dag, nodes, edges = extract_dag_from_image_local(img_content, model_id)
                    src = f"local · {model_short}"
                else:
                    dag, nodes, edges = extract_dag_from_image_hf_api(img_content, model_id)
                    src = f"HF API · {model_short}"

                dag_data  = dag_to_json(dag)
                treatment = treatment_sel
                outcome   = outcome_sel
                elems     = dag_to_elements(dag, treatment, outcome)
                ident_div = _build_ident_div(dag, treatment, outcome) if treatment and outcome else html.Div()
                summary   = f"[{src}]  {len(nodes)} nodes, {len(edges)} edges: {', '.join(nodes)}"

                status_div = html.Span(summary, style={"color": C["green"]})
                return (dag_data, None, treatment, outcome,
                        summary, elems, ident_div, status_div)

            except Exception as e:
                err = html.Div([
                    html.Span("Extraction failed: ", style={"color": C["red"], "fontWeight": "700"}),
                    html.Span(str(e), style={"color": C["red"]}),
                ])
                return *no_change, err

        # ── CSV preview ────────────────────────────────────────
        @app.callback(Output("csv-preview", "children"),
                      Input("upload-csv", "contents"),
                      State("upload-csv", "filename"),
                      prevent_initial_call=True)
        def show_csv_preview(content, fname):
            if not content:
                return ""
            try:
                df = parse_csv(content)
                return f"{fname}: {df.shape[0]} rows x {df.shape[1]} cols — {', '.join(df.columns[:6])}"
            except Exception as e:
                return f"Error: {e}"

        # ── Image preview ──────────────────────────────────────
        @app.callback(Output("image-preview", "children"),
                      Input("upload-image", "contents"),
                      prevent_initial_call=True)
        def show_image_preview(content):
            if not content:
                return ""
            return html.Div([
                html.Img(src=content, style={"maxWidth": "100%", "maxHeight": "120px",
                                              "borderRadius": "6px", "marginBottom": "6px"}),
                html.P("Image loaded. Will extract R/G/B/Brightness/Contrast/Saturation features.",
                       style={"color": C["muted"], "fontSize": "11px", "margin": 0}),
            ])

        # ── TAB 1: open viz tab ────────────────────────────────
        @app.callback(Output("main-tabs", "value"),
                      Input("open-viz-btn", "n_clicks"),
                      prevent_initial_call=True)
        def open_viz_tab(n):
            if n:
                return "tab-visualize"
            return dash.no_update

        # ══════════════════════════════════════════════════════
        # TAB 2 CALLBACKS
        # ══════════════════════════════════════════════════════

        # Refresh dropdowns if dag-store updates while Tab 2 is already active
        @app.callback(
            Output("iv-node-select", "options"),
            Output("dsep-x",         "options"),
            Output("dsep-y",         "options"),
            Output("dsep-z",         "options"),
            Output("cf-cause",       "options"),
            Output("cf-outcome",     "options"),
            Input("dag-store",   "data"),
            State("main-tabs",   "value"),
            prevent_initial_call=True,
        )
        def populate_viz_dropdowns(dag_data, tab):
            if tab != "tab-visualize" or not dag_data:
                return dash.no_update, dash.no_update, dash.no_update, dash.no_update, dash.no_update, dash.no_update
            opts = [{"label": n, "value": n} for n in dag_data.get("nodes", [])]
            return opts, opts, opts, opts, opts, opts

        # Draw graph in Tab 2
        @app.callback(
            Output("scm-graph", "elements"),
            Output("scm-graph", "layout"),
            Input("main-tabs",    "value"),
            Input("iv-store",     "data"),
            State("dag-store",    "data"),
            State("scm-key-store","data"),
            State("treatment-store","data"),
            State("outcome-store",  "data"),
        )
        def draw_viz_graph(tab, iv_dict, dag_data, scm_key, treatment, outcome):
            if tab != "tab-visualize" or not dag_data:
                return [], {"name": "preset"}
            iv_dict = iv_dict or {}
            try:
                dag = json_to_dag(dag_data)
                scm = get_scm(scm_key) if scm_key else None
                if scm:
                    elems = scm_to_elements(scm, treatment, outcome, iv_dict)
                else:
                    elems = dag_to_elements(dag, treatment, outcome, iv_dict)
            except Exception:
                elems = []
            return elems, {"name": "cose", "animate": True, "animationDuration": 400,
                           "nodeRepulsion": 9000, "idealEdgeLength": 160, "fit": True}

        # Build iv-list display
        @app.callback(
            Output("iv-store", "data"),
            Output("iv-list",  "children"),
            Input("iv-add-btn",   "n_clicks"),
            Input("iv-clear-btn", "n_clicks"),
            Input({"type": "iv-remove-btn", "index": ALL}, "n_clicks"),
            State("iv-node-select", "value"),
            State("iv-value-input", "value"),
            State("iv-store",       "data"),
            prevent_initial_call=True,
        )
        def manage_iv_store(add_n, clear_n, remove_ns, node, val, current):
            triggered = ctx.triggered_id
            current = current or {}

            if triggered == "iv-clear-btn":
                current = {}
            elif triggered == "iv-add-btn" and node:
                current[node] = float(val) if val is not None else 0.0
            elif isinstance(triggered, dict) and triggered.get("type") == "iv-remove-btn":
                key = triggered["index"]
                current.pop(key, None)

            rows = []
            for var, v in current.items():
                rows.append(html.Div([
                    html.Span(f"do({var} = {v})", style={
                        "fontFamily": "monospace", "fontSize": "12px",
                        "color": C["orange"], "flex": "1",
                    }),
                    html.Button("x", id={"type": "iv-remove-btn", "index": var},
                        n_clicks=0, style={
                            "backgroundColor": "transparent", "color": C["muted"],
                            "border": "none", "cursor": "pointer", "fontSize": "14px",
                            "padding": "0 6px",
                        }),
                ], style={"display": "flex", "alignItems": "center",
                           "backgroundColor": C["bg"], "borderRadius": "6px",
                           "padding": "4px 8px", "marginBottom": "4px"}))

            if not rows:
                rows = [html.P("No interventions active.", style={"color": C["muted"], "fontSize": "12px"})]
            return current, rows

        # Apply intervention also triggers graph refresh
        @app.callback(
            Output("iv-store", "data", allow_duplicate=True),
            Input("iv-apply-btn", "n_clicks"),
            State("iv-store",     "data"),
            prevent_initial_call=True,
        )
        def apply_ivs(n, current):
            return current or {}

        # Node inspector
        @app.callback(Output("node-info", "children"),
                      Input("scm-graph", "tapNodeData"),
                      State("scm-key-store", "data"),
                      prevent_initial_call=True)
        def show_node_info(node_data, scm_key):
            if not node_data:
                return html.P("Click a node.", style={"color": C["muted"], "fontSize": "13px", "margin": 0})
            var = node_data.get("id", "?")
            ntype = node_data.get("node_type", "")
            type_color = {
                "root": C["root"], "treatment": C["treatment"],
                "outcome": C["outcome"], "mediator": C["mediator"],
                "intervened": C["intervened"],
            }.get(ntype, C["mediator"])

            rows = [
                kv("Type",     ntype.capitalize(), type_color),
                kv("Parents",  node_data.get("parents", "?")),
                kv("Children", node_data.get("children", "?")),
            ]
            if node_data.get("is_intervened"):
                rows.append(kv("Intervention", f"do({var} = {node_data.get('iv_value', '?')})", C["orange"]))

            scm = get_scm(scm_key) if scm_key else None
            eq_block = html.Div()
            if scm and var in scm._equations:
                eq  = scm._equations[var]
                # Prefer richer metadata from SCMLearner when available
                meta = getattr(eq, "meta", None) or (
                    getattr(scm, "_learner_meta", {}).get(var)
                )

                if meta:
                    eq_type    = meta.get("type", "unknown")
                    eq_str     = meta.get("equation_str", "")
                    r2         = meta.get("r2")
                    noise_std  = meta.get("noise_std")
                    coefs      = meta.get("coefficients", {})
                    intercept  = meta.get("intercept", 0)
                    n_samp     = meta.get("n_samples", "?")

                    # Build coefficient table for child nodes
                    coef_rows = []
                    for p, c in coefs.items():
                        coef_rows.append(html.Div([
                            html.Span(f"  {p}", style={
                                "fontFamily": "monospace", "color": C["accent2"],
                                "minWidth": "120px", "display": "inline-block", "fontSize": "12px"}),
                            html.Span(f"{c:+.4f}", style={
                                "fontFamily": "monospace", "color": C["text"], "fontSize": "12px"}),
                        ]))
                    if coef_rows:
                        coef_rows.append(html.Div([
                            html.Span("  intercept", style={
                                "fontFamily": "monospace", "color": C["muted"],
                                "minWidth": "120px", "display": "inline-block", "fontSize": "12px"}),
                            html.Span(f"{intercept:+.4f}", style={
                                "fontFamily": "monospace", "color": C["text"], "fontSize": "12px"}),
                        ]))

                    is_synthetic = (n_samp == "synthetic")
                    stats_parts = []
                    if is_synthetic:
                        stats_parts.append("source: hardcoded example")
                    else:
                        stats_parts.append(f"n = {n_samp}")
                        if r2 is not None:
                            stats_parts.append(f"R2 = {r2:.4f}")
                    if noise_std is not None:
                        stats_parts.append(f"noise_std = {noise_std:.4f}")
                    if eq_type == "logistic" and "accuracy" in meta:
                        stats_parts.append(f"acc = {meta['accuracy']:.3f}")

                    eq_block = html.Div([
                        html.Div("Structural Equation  (fitted from data)",
                                 style={"color": C["muted"], "fontSize": "11px",
                                        "margin": "10px 0 4px", "fontWeight": "700"}),
                        code_block(eq_str),
                        *coef_rows,
                        html.Div("  " + "   |   ".join(stats_parts),
                                 style={"color": C["muted"], "fontSize": "11px",
                                        "fontFamily": "monospace", "marginTop": "5px"}),
                    ])
                else:
                    # Fallback for hardcoded example SCMs
                    pa_str = ", ".join(eq.parents) if eq.parents else "none"
                    noise  = type(eq.noise_dist).__name__
                    eq_block = html.Div([
                        html.Div("Structural Equation",
                                 style={"color": C["muted"], "fontSize": "11px",
                                        "margin": "10px 0 4px", "fontWeight": "700"}),
                        code_block(f"{var} = f({pa_str},  U_{var})"),
                        code_block(f"U_{var} ~ {noise}", "#FDE68A"),
                    ])

            return html.Div([
                html.Div([
                    html.Span(var, style={"fontSize": "17px", "fontWeight": "800",
                                          "fontFamily": "monospace"}),
                    pill(ntype.upper(), type_color),
                ], style={"marginBottom": "10px"}),
                *rows,
                eq_block,
            ])

        # d-Separation check
        @app.callback(Output("dsep-result", "children"),
                      Input("dsep-btn", "n_clicks"),
                      State("dsep-x", "value"),
                      State("dsep-y", "value"),
                      State("dsep-z", "value"),
                      State("dag-store", "data"),
                      prevent_initial_call=True)
        def check_dsep(n, xv, yv, zv, dag_data):
            if not xv or not yv or not dag_data:
                return html.P("Select X and Y.", style={"color": C["muted"], "fontSize": "12px"})
            try:
                dag = json_to_dag(dag_data)
                z_set = set(zv) if zv else set()
                result = dag.d_separated({xv}, {yv}, z_set)
                z_str = "{" + ", ".join(sorted(z_set)) + "}" if z_set else "empty"
                label = "INDEPENDENT (d-separated)" if result else "DEPENDENT (d-connected)"
                col = C["green"] if result else C["red"]
                return html.Div([
                    html.Div(label, style={"color": col, "fontWeight": "700",
                                           "fontFamily": "monospace", "fontSize": "13px",
                                           "marginBottom": "4px"}),
                    code_block(f"{xv} _|_ {yv} | {z_str}", col),
                ])
            except Exception as e:
                return html.P(f"Error: {e}", style={"color": C["red"], "fontSize": "12px"})

        # Counterfactual observation inputs — refresh when dag-store changes on Tab 2
        @app.callback(Output("cf-obs-inputs", "children"),
                      Input("dag-store",    "data"),
                      State("main-tabs",    "value"),
                      State("scm-key-store","data"),
                      prevent_initial_call=True)
        def build_cf_inputs(dag_data, tab, scm_key):
            if tab != "tab-visualize" or not dag_data or not scm_key:
                return dash.no_update
            nodes = dag_data.get("nodes", [])
            rows = []
            for n in nodes:
                rows.append(html.Div([
                    html.Span(n, style={"minWidth": "90px", "display": "inline-block",
                                        "fontSize": "12px", "color": C["muted"],
                                        "fontFamily": "monospace"}),
                    dcc.Input(id={"type": "cf-obs", "index": n}, type="number", value=0,
                        style={"width": "80px", "backgroundColor": C["bg"], "color": C["text"],
                               "border": f"1px solid {C['border']}", "borderRadius": "6px",
                               "padding": "4px 8px", "fontSize": "12px"}),
                ], style={"display": "flex", "alignItems": "center", "marginBottom": "4px"}))
            return html.Div([
                html.P("Factual observations:", style={"color": C["muted"], "fontSize": "11px", "margin": "0 0 6px"}),
                *rows,
            ], style={"marginBottom": "8px"})

        # Run but-for test
        @app.callback(Output("cf-result", "children"),
                      Input("cf-run-btn", "n_clicks"),
                      State({"type": "cf-obs", "index": ALL}, "value"),
                      State({"type": "cf-obs", "index": ALL}, "id"),
                      State("cf-cause",     "value"),
                      State("cf-cause-val", "value"),
                      State("cf-outcome",   "value"),
                      State("scm-key-store","data"),
                      prevent_initial_call=True)
        def run_cf(n, obs_vals, obs_ids, cause, cause_val, outcome_var, scm_key):
            if not n or not scm_key:
                return html.P("Load a built-in example to use counterfactuals.",
                              style={"color": C["muted"], "fontSize": "12px"})
            scm = get_scm(scm_key)
            if scm is None:
                return html.P("No SCM loaded.", style={"color": C["red"], "fontSize": "12px"})
            if not cause or not outcome_var:
                return html.P("Select cause and outcome variables.",
                              style={"color": C["muted"], "fontSize": "12px"})
            try:
                obs = {d["index"]: float(v) for d, v in zip(obs_ids, obs_vals) if v is not None}
                from causality.core.counterfactual import ButForTest
                bf = ButForTest(scm)
                result = bf.test(cause, outcome_var, obs,
                                 counterfactual_cause_value=float(cause_val or 0))
                col = C["orange"] if result.but_for_caused else C["green"]
                verdict = "CAUSED (but-for)" if result.but_for_caused else "Did not cause"
                return html.Div([
                    html.Div(verdict, style={"color": col, "fontWeight": "800",
                                             "fontFamily": "monospace", "fontSize": "14px",
                                             "marginBottom": "6px"}),
                    kv("Factual outcome",      f"{result.factual_outcome:.4f}"),
                    kv("Counterfactual outcome", f"{result.counterfactual_outcome:.4f}", col),
                    kv("Difference",           f"{result.difference:+.4f}", col),
                    code_block(
                        f"But for {cause}={result.factual_cause},\n"
                        f"{outcome_var} would be {result.counterfactual_outcome:.4f}\n"
                        f"instead of {result.factual_outcome:.4f}.", col
                    ),
                ])
            except Exception as e:
                return html.P(f"Error: {e}", style={"color": C["red"], "fontSize": "12px"})

        # Live sampling
        @app.callback(Output("sample-stats", "children"),
                      Input("sample-btn",   "n_clicks"),
                      State("n-samples",    "value"),
                      State("iv-store",     "data"),
                      State("scm-key-store","data"),
                      prevent_initial_call=True)
        def sample_scm(n, n_samp, iv_dict, scm_key):
            if not n or not scm_key:
                return html.P("Load a built-in example to sample.",
                              style={"color": C["muted"], "fontSize": "12px"})
            scm = get_scm(scm_key)
            if scm is None:
                return html.P("No SCM loaded.", style={"color": C["red"], "fontSize": "12px"})
            try:
                iv_dict = {k: float(v) for k, v in (iv_dict or {}).items()}
                active = scm.do(iv_dict) if iv_dict else scm
                rng = np.random.default_rng()
                samps = active.sample(int(n_samp or 1000), rng=rng)
                rows = []
                for var in scm.dag.topological_order():
                    if var not in samps:
                        continue
                    vals = samps[var]
                    mean, std = float(np.mean(vals)), float(np.std(vals))
                    bar_w = int(np.clip((mean + 3) / 6 * 80, 0, 80))
                    rows.append(html.Div([
                        html.Code(var, style={"color": C["accent"], "fontFamily": "monospace",
                                              "fontSize": "12px", "minWidth": "90px",
                                              "display": "inline-block"}),
                        html.Div([
                            html.Div(style={"width": f"{bar_w}px", "height": "6px",
                                            "backgroundColor": C["accent2"],
                                            "borderRadius": "3px"}),
                        ], style={"display": "inline-block", "verticalAlign": "middle",
                                  "width": "80px", "backgroundColor": C["border"],
                                  "borderRadius": "3px", "marginRight": "8px"}),
                        html.Span(f"{mean:+.3f} ±{std:.3f}",
                                  style={"color": C["text"], "fontSize": "11px"}),
                    ], style={"marginBottom": "5px"}))

                prefix = f"do({', '.join(f'{k}={v:.2f}' for k,v in iv_dict.items())})" if iv_dict else "Observational"
                return html.Div([
                    html.P(f"{prefix}  |  n={n_samp}",
                           style={"color": C["muted"], "fontSize": "11px", "marginBottom": "8px",
                                  "fontFamily": "monospace"}),
                    *rows,
                ])
            except Exception as e:
                return html.P(f"Error: {e}", style={"color": C["red"], "fontSize": "12px"})

    def run(self, port: int = 8050, debug: bool = False):
        import webbrowser, threading, time
        url = f"http://localhost:{port}"
        print(f"\n  Causality Visualizer  ->  {url}")
        print("  Press Ctrl+C to stop.\n")
        threading.Thread(target=lambda: (time.sleep(1.2), webbrowser.open(url)),
                         daemon=True).start()
        self._app.run(port=port, debug=debug, use_reloader=False)


# ══════════════════════════════════════════════════════════════
# IDENTIFICATION DIV BUILDER (shared by both tabs)
# ══════════════════════════════════════════════════════════════

def _build_ident_div(dag, treatment, outcome):
    if not treatment or not outcome:
        return html.Div()
    try:
        from causality.core.do_calculus import DoCalculus
        dc = DoCalculus(dag)
        res = dc.identify(treatment, outcome)
        color = C["green"] if res.identified else C["red"]
        status = "IDENTIFIED" if res.identified else "NOT IDENTIFIED"
        adj_str = ", ".join(sorted(res.adjustment_set)) if res.adjustment_set else "none needed"
        return html.Div([
            html.Div("Causal Identification", style={
                "color": C["accent"], "fontWeight": "700", "fontSize": "13px",
                "fontFamily": "monospace", "marginBottom": "10px",
                "textTransform": "uppercase", "letterSpacing": "0.06em",
            }),
            html.Div([
                html.Span(status, style={"color": color, "fontWeight": "800",
                                         "fontSize": "14px", "fontFamily": "monospace"}),
                pill(res.method, color),
            ], style={"marginBottom": "8px"}),
            kv("Treatment",  treatment, C["treatment"]),
            kv("Outcome",    outcome,   C["outcome"]),
            kv("Method",     res.method),
            kv("Adj. set",   adj_str),
            code_block(res.formula or "N/A"),
            html.P(res.message, style={"color": C["muted"], "fontSize": "11px", "marginTop": "6px"}),
        ], style=CARD)
    except Exception as e:
        return html.Div(f"Identification error: {e}",
                        style={"color": C["red"], "fontSize": "12px", **CARD})

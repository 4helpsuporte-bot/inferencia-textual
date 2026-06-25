import streamlit as st
import torch
import torch.nn.functional as F
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    MarianMTModel, MarianTokenizer
)
import anthropic
import json

# ─────────────────────────────────────────────────────────
# CONFIGURAÇÃO DA PÁGINA
# ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Laboratório de Inferências Textuais",
    page_icon="🧪",
    layout="centered"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
}

/* Fundo geral */
.stApp {
    background-color: #0f1117;
    color: #e0e0e0;
}

/* Cabeçalho principal */
.header-block {
    border-left: 4px solid #00e5ff;
    padding: 18px 24px;
    margin-bottom: 32px;
    background: #161b27;
    border-radius: 0 8px 8px 0;
}
.header-block h1 {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.5rem;
    color: #00e5ff;
    margin: 0 0 6px 0;
    letter-spacing: -0.5px;
}
.header-block p {
    color: #8899aa;
    font-size: 0.9rem;
    margin: 0;
}

/* Cards de resultado */
.result-card {
    border-radius: 10px;
    padding: 22px 26px;
    margin-top: 24px;
    border: 1.5px solid;
}
.result-entailment { background:#0d1f13; border-color:#00c853; }
.result-neutral    { background:#1a1a1a; border-color:#78909c; }
.result-contradiction { background:#1f0d0d; border-color:#ff1744; }

.result-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.4rem;
    font-weight: 600;
    margin: 0 0 10px 0;
}
.label-entailment   { color: #00c853; }
.label-neutral      { color: #90a4ae; }
.label-contradiction{ color: #ff1744; }

.result-meta {
    font-size: 0.88rem;
    color: #8899aa;
    font-style: italic;
    margin-bottom: 14px;
    line-height: 1.6;
}
.confidence-bar-bg {
    background: #1e2530;
    border-radius: 4px;
    height: 8px;
    margin: 6px 0 14px 0;
}
.confidence-bar {
    height: 8px;
    border-radius: 4px;
}
.bar-entailment    { background: #00c853; }
.bar-neutral       { background: #78909c; }
.bar-contradiction { background: #ff1744; }

.score-grid {
    display: flex;
    gap: 12px;
    margin-top: 14px;
    border-top: 1px solid #2a3040;
    padding-top: 14px;
}
.score-item {
    flex: 1;
    text-align: center;
    background: #0f1117;
    border-radius: 6px;
    padding: 8px 4px;
}
.score-item .score-val {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.1rem;
    font-weight: 600;
}
.score-item .score-lbl {
    font-size: 0.75rem;
    color: #8899aa;
    margin-top: 2px;
}

.reasoning-box {
    background: #12181f;
    border-left: 3px solid #00e5ff;
    border-radius: 0 6px 6px 0;
    padding: 12px 16px;
    margin-top: 14px;
    font-size: 0.92rem;
    color: #ccd6e0;
    line-height: 1.6;
}

/* Inputs */
.stTextArea textarea, .stTextInput input {
    background-color: #161b27 !important;
    color: #e0e0e0 !important;
    border: 1px solid #2a3547 !important;
    border-radius: 6px !important;
    font-family: 'IBM Plex Sans', sans-serif !important;
}
.stSelectbox > div > div {
    background-color: #161b27 !important;
    border: 1px solid #2a3547 !important;
    color: #e0e0e0 !important;
}

/* Botão principal */
.stButton > button {
    background: #00e5ff !important;
    color: #0f1117 !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-weight: 600 !important;
    border: none !important;
    border-radius: 6px !important;
    padding: 10px 28px !important;
    letter-spacing: 0.5px !important;
    transition: opacity 0.2s !important;
}
.stButton > button:hover { opacity: 0.85 !important; }

/* Labels */
label { color: #8899aa !important; font-size: 0.85rem !important; }

/* Divider */
hr { border-color: #2a3040 !important; }

/* Radio buttons */
.stRadio > div { gap: 8px; }
.stRadio label { color: #ccd6e0 !important; font-size: 0.92rem !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────
# CABEÇALHO
# ─────────────────────────────────────────────────────────
st.markdown("""
<div class="header-block">
    <h1>🧪 Laboratório de Inferências Textuais</h1>
    <p>Avalie a relação lógica entre premissa e hipótese usando NLI clássico ou raciocínio profundo via Claude.</p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────
# SIDEBAR — CONFIGURAÇÕES
# ─────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Configurações")
    api_key = st.text_input(
        "Chave API Anthropic (para motor Claude)",
        type="password",
        placeholder="sk-ant-..."
    )
    st.markdown("---")
    st.markdown("**Sobre os motores:**")
    st.markdown("""
- 🤖 **NLI DeBERTa** — rápido, ideal para lógica formal e contradições explícitas
- 🧠 **Claude** — raciocínio profundo, ideal para inferências pragmáticas e senso comum
    """)
    st.markdown("---")
    st.caption("v1.0 · PT-BR · DeBERTa + Claude")

# ─────────────────────────────────────────────────────────
# CARREGAR MODELOS (cache para não recarregar a cada run)
# ─────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Carregando tradutor PT→EN...")
def carregar_tradutor():
    TRAD_MODEL = "Helsinki-NLP/opus-mt-ROMANCE-en"
    tok = MarianTokenizer.from_pretrained(TRAD_MODEL)
    mdl = MarianMTModel.from_pretrained(TRAD_MODEL)
    mdl.eval()
    return tok, mdl

@st.cache_resource(show_spinner="Carregando modelo NLI...")
def carregar_nli():
    NLI_MODEL = "cross-encoder/nli-deberta-v3-small"
    tok = AutoTokenizer.from_pretrained(NLI_MODEL)
    mdl = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL)
    mdl.eval()
    return tok, mdl

trad_tokenizer, trad_model = carregar_tradutor()
tokenizer_nli, model_nli   = carregar_nli()

ID2LABEL = {0: "contradiction", 1: "entailment", 2: "neutral"}

# ─────────────────────────────────────────────────────────
# EXEMPLOS
# ─────────────────────────────────────────────────────────
exemplos = {
    "— Selecione um exemplo —": ("", ""),
    "Lógica — João e as férias": (
        "Todo funcionário que trabalha há mais de 5 anos na empresa e possui avaliação acima de 8.0 tem direito a uma semana extra de férias. João trabalha na empresa há 7 anos e sua última avaliação foi 9.2.",
        "João tem direito a uma semana extra de férias."
    ),
    "Espacial — Chave no quarto": (
        "A chave reserva está dentro da gaveta de cima do criado-mudo, que fica ao lado esquerdo da cama.",
        "A chave reserva está no mesmo quarto que a cama."
    ),
    "Temporal — Mariana e o café": (
        "Antes de ir para a entrevista de emprego, a Mariana tomou um café reforçado e revisou o seu currículo.",
        "Mariana tomou café antes da entrevista."
    ),
    "Pragmática — Cliente impaciente": (
        "Durante toda a reunião, Ana respondeu mensagens no celular, suspirou várias vezes, olhou para a porta duas vezes e mal fez contato visual com o apresentador.",
        "Ana não estava interessada na reunião."
    ),
    "Contradição — Inquilino e multa": (
        "A regra contratual estipula que a rescisão exige aviso prévio de 30 dias. Se o aviso ocorrer com menos de 30 dias, haverá cobrança de multa. O inquilino enviou o aviso de saída hoje, com apenas 15 dias para a entrega das chaves.",
        "O inquilino está isento da multa contratual."
    ),
    "Conhecimento de mundo — Maria e Sheldon": (
        "Maria passou o fim de semana inteiro lendo, terminou três livros, sublinha frases e mantém uma estante com mais de 200 títulos organizados por autor.",
        "Maria apreciaria um presente relacionado a livros."
    ),
}

# ─────────────────────────────────────────────────────────
# INTERFACE PRINCIPAL
# ─────────────────────────────────────────────────────────
col1, col2 = st.columns([2, 1])

with col1:
    exemplo_sel = st.selectbox("Carregar exemplo", options=list(exemplos.keys()))

with col2:
    motor = st.radio(
        "Motor de análise",
        ["🤖 NLI DeBERTa", "🧠 Claude"],
        horizontal=True
    )

# Preencher campos com exemplo selecionado
ex_premissa, ex_hipotese = exemplos[exemplo_sel]

premissa = st.text_area(
    "Premissa",
    value=ex_premissa,
    height=110,
    placeholder="Digite ou selecione um exemplo acima..."
)

hipotese = st.text_input(
    "Hipótese",
    value=ex_hipotese,
    placeholder="O que deve ser verificado a partir da premissa?"
)

analisar = st.button("⚡ Analisar Inferência", use_container_width=True)

# ─────────────────────────────────────────────────────────
# FUNÇÕES DE ANÁLISE
# ─────────────────────────────────────────────────────────
def traduzir(texto):
    tokens = trad_tokenizer(
        [f">>en<< {texto}"],
        return_tensors="pt", padding=True,
        truncation=True, max_length=512
    )
    with torch.no_grad():
        saida = trad_model.generate(**tokens, max_length=512)
    return trad_tokenizer.decode(saida[0], skip_special_tokens=True)

def analisar_deberta(premissa_pt, hipotese_pt):
    prem_en = traduzir(premissa_pt)
    hip_en  = traduzir(hipotese_pt)
    inputs  = tokenizer_nli(
        prem_en, hip_en,
        return_tensors="pt", truncation=True, max_length=512
    )
    with torch.no_grad():
        probs = F.softmax(model_nli(**inputs).logits, dim=-1)[0]
    pred_id = probs.argmax().item()
    return {
        "label":      ID2LABEL[pred_id],
        "confianca":  probs[pred_id].item() * 100,
        "scores":     {ID2LABEL[i]: probs[i].item() * 100 for i in range(3)},
        "prem_en":    prem_en,
        "hip_en":     hip_en,
        "raciocinio": None
    }

def analisar_claude(premissa_pt, hipotese_pt, api_key):
    cliente = anthropic.Anthropic(api_key=api_key)
    prompt  = f"""Você é especialista em inferência textual e lógica.

Analise se a HIPÓTESE pode ser inferida a partir da PREMISSA.

PREMISSA: {premissa_pt}
HIPÓTESE: {hipotese_pt}

Classifique como UMA das três opções:
- "entailment"    → a premissa implica ou suporta claramente a hipótese
- "neutral"       → a premissa não confirma nem contradiz a hipótese
- "contradiction" → a premissa contradiz a hipótese

Responda APENAS com JSON neste formato exato (sem markdown):
{{
  "label": "entailment" | "neutral" | "contradiction",
  "confianca": número de 0 a 100,
  "raciocinio": "explicação curta em português"
}}"""

    resp   = cliente.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=300,
        messages=[{"role": "user", "content": prompt}]
    )
    texto  = resp.content[0].text.strip().replace("```json","").replace("```","").strip()
    dados  = json.loads(texto)
    label  = dados["label"].lower()
    conf   = float(dados["confianca"])
    scores = {"entailment": 0.0, "neutral": 0.0, "contradiction": 0.0}
    scores[label] = conf
    return {
        "label":      label,
        "confianca":  conf,
        "scores":     scores,
        "prem_en":    None,
        "hip_en":     None,
        "raciocinio": dados.get("raciocinio", "")
    }

# ─────────────────────────────────────────────────────────
# RESULTADO
# ─────────────────────────────────────────────────────────
LABEL_CONFIG = {
    "entailment":    ("Inferência Válida (Suporte) ✅", "entailment"),
    "neutral":       ("Neutra ⚖️",                      "neutral"),
    "contradiction": ("Contradição ❌",                  "contradiction"),
}

if analisar:
    if not premissa.strip() or not hipotese.strip():
        st.warning("⚠️ Preencha a Premissa e a Hipótese antes de analisar.")
    elif "Claude" in motor and not api_key:
        st.error("❌ Insira sua chave da API Anthropic na barra lateral para usar o motor Claude.")
    else:
        usar_claude = "Claude" in motor
        with st.spinner("🧠 Analisando..." if usar_claude else "🔄 Traduzindo e analisando..."):
            try:
                if usar_claude:
                    res = analisar_claude(premissa, hipotese, api_key)
                else:
                    res = analisar_deberta(premissa, hipotese)

                label        = res["label"]
                confianca    = res["confianca"]
                scores       = res["scores"]
                label_txt, css_key = LABEL_CONFIG.get(label, (label, "neutral"))
                motor_txt    = "Claude (raciocínio profundo)" if usar_claude else "NLI DeBERTa (clássico)"

                traducao_html = ""
                if res["prem_en"]:
                    traducao_html = f"""
                    <div class="result-meta">
                        🔤 <b>Premissa (EN):</b> {res['prem_en']}<br>
                        🔤 <b>Hipótese (EN):</b> {res['hip_en']}
                    </div>"""

                raciocinio_html = ""
                if res.get("raciocinio"):
                    raciocinio_html = f"""
                    <div class="reasoning-box">
                        💬 <b>Raciocínio:</b> {res['raciocinio']}
                    </div>"""

                bar_w = min(confianca, 100)

                score_items = ""
                score_labels = {"entailment": "Suporte", "neutral": "Neutro", "contradiction": "Contradição"}
                score_colors = {"entailment": "#00c853", "neutral": "#78909c", "contradiction": "#ff1744"}
                for k, lbl in score_labels.items():
                    val = scores.get(k, 0)
                    color = score_colors[k]
                    score_items += f"""
                    <div class="score-item">
                        <div class="score-val" style="color:{color}">{val:.1f}%</div>
                        <div class="score-lbl">{lbl}</div>
                    </div>"""

                st.markdown(f"""
                <div class="result-card result-{css_key}">
                    <div class="result-label label-{css_key}">{label_txt}</div>
                    <div class="result-meta">Motor: {motor_txt} &nbsp;·&nbsp; Confiança: <b>{confianca:.1f}%</b></div>
                    <div class="confidence-bar-bg">
                        <div class="confidence-bar bar-{css_key}" style="width:{bar_w}%"></div>
                    </div>
                    {traducao_html}
                    {raciocinio_html}
                    <div class="score-grid">{score_items}</div>
                </div>
                """, unsafe_allow_html=True)

            except json.JSONDecodeError:
                st.error("❌ O Claude retornou uma resposta inesperada. Tente novamente.")
            except Exception as e:
                st.error(f"❌ Erro: {e}")

# ─────────────────────────────────────────────────────────
# RODAPÉ
# ─────────────────────────────────────────────────────────
st.markdown("---")
st.caption("🧪 Laboratório de Inferências Textuais · PT-BR · DeBERTa + Claude API")

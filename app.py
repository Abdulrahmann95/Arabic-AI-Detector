import os
import re
import unicodedata
import numpy as np
import torch
import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ⚠️ غيّر السطر ده للـ REPO_ID اللي رفعت عليه الموديل بالظبط
MODEL_ID = "Abdulrahmannnn95/arabic-ai-detector"
st.set_page_config(
    page_title="كاشف النصوص العربية بالذكاء الاصطناعي",
    page_icon="🔍",
    layout="centered"
)

st.markdown(
    """
    <style>
    .stApp { direction: rtl; text-align: right; }
    textarea { direction: rtl; text-align: right; font-size: 16px !important; }
    div[data-testid="stMetricValue"] { direction: ltr; }
    </style>
    """,
    unsafe_allow_html=True
)

def get_hf_token():
    try:
        return st.secrets["HF_TOKEN"]
    except Exception:
        return os.getenv("HF_TOKEN")

@st.cache_resource(show_spinner="جاري تحميل الموديل لأول مرة...")
def load_model(model_id: str):
    token = get_hf_token()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_id, token=token)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id,
        token=token,
        low_cpu_mem_usage=True
    ).to(device)
    model.eval()
    return tokenizer, model, device

def analyze_text(raw_text: str, tokenizer, model, device, chunk_max_length=512, chunk_overlap=64, batch_size=4):
    cleaned = re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(raw_text or ""))).strip()
    if not cleaned:
        return None

    encoded = tokenizer(
        cleaned,
        truncation=True,
        max_length=chunk_max_length,
        stride=chunk_overlap,
        return_overflowing_tokens=True,
        padding=True,
        return_tensors="pt"
    )

    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]
    all_probs = []

    with torch.no_grad():
        for i in range(0, len(input_ids), batch_size):
            outputs = model(
                input_ids=input_ids[i:i + batch_size].to(device),
                attention_mask=attention_mask[i:i + batch_size].to(device)
            )
            probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()
            all_probs.append(probs)

    chunk_probs = np.vstack(all_probs)
    doc_probs = chunk_probs.mean(axis=0)

    chunks_details = []
    for idx, probs in enumerate(chunk_probs):
        preview = tokenizer.decode(input_ids[idx], skip_special_tokens=True)
        chunks_details.append({
            "index": idx + 1,
            "human_pct": float(probs[0]) * 100,
            "ai_pct": float(probs[1]) * 100,
            "preview": preview[:180] + ("..." if len(preview) > 180 else "")
        })

    return {
        "human_pct": float(doc_probs[0]) * 100,
        "ai_pct": float(doc_probs[1]) * 100,
        "num_chunks": len(chunk_probs),
        "chunks": chunks_details
    }

# --- واجهة التطبيق ---
st.title("🔍 كاشف النصوص العربية (بشري / AI)")
st.caption("مبني على موديل XLM-RoBERTa مع تقنية Sliding Window Chunking")

tokenizer, model, device = load_model(MODEL_ID)

user_text = st.text_area(
    "أدخل النص العربي المراد فحصه:",
    height=220,
    placeholder="اكتب أو الصق النص العربي هنا..."
)

if st.button("فحص النص", type="primary", use_container_width=True):
    if not user_text.strip():
        st.warning("من فضلك أدخل نصاً أولاً.")
    else:
        with st.spinner("جاري تحليل النص..."):
            result = analyze_text(user_text, tokenizer, model, device)

        ai_pct = result["ai_pct"]
        human_pct = result["human_pct"]

        st.divider()

        if ai_pct >= 80:
            st.error(f"🤖 النتيجة: **مولّد أو مُلمَّع بالذكاء الاصطناعي (AI-generated)** — بنسبة ثقة {ai_pct:.1f}%")
        elif ai_pct <= 20:
            st.success(f"✍️ النتيجة: **نص بشري (Human-written)** — بنسبة ثقة {human_pct:.1f}%")
        else:
            raw_decision = "ذكاء اصطناعي" if ai_pct >= 50 else "بشري"
            st.warning(
                f"⚠️ النتيجة: **نص مختلط / غير حاسم (Mixed / Possibly Polished)** "
                f"— يميل إلى ({raw_decision}) بنسبة AI {ai_pct:.1f}%"
            )

        col1, col2 = st.columns(2)
        col1.metric("نسبة الذكاء الاصطناعي (AI)", f"{ai_pct:.1f}%")
        col2.metric("نسبة البشري (Human)", f"{human_pct:.1f}%")

        st.write("**احتمال الذكاء الاصطناعي:**")
        st.progress(min(max(ai_pct / 100, 0.0), 1.0))

        with st.expander(f"🧩 تفاصيل تحليل المقاطع ({result['num_chunks']} Chunks)"):
            for ch in result["chunks"]:
                st.markdown(
                    f"**مقطع {ch['index']}:** "
                    f"AI: `{ch['ai_pct']:.1f}%` | Human: `{ch['human_pct']:.1f}%`"
                )
                st.caption(ch["preview"])
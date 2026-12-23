import json, os, re, time
from pathlib import Path
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
import agent_tools as tools

load_dotenv(Path(__file__).parent / ".env")
LOGO_PATH = Path(__file__).parent / "assets" / "logo_ifsai.png"
CATEGORIES = tools.CATEGORIES
EXAMPLES = {CATEGORIES[0]: "Bagaimana cara mengurus KRS?", CATEGORIES[1]: "Proyektor ruang kelas rusak, bagaimana melapor?", CATEGORIES[2]: "Bagaimana meminjam alat laboratorium?", CATEGORIES[3]: "Bagaimana mengajukan kegiatan organisasi?"}
COLORS = ["#5B8DEF", "#19B394", "#F59E0B", "#A879FF"]

def api_key():
    try: return st.secrets.get("GEMINI_API_KEY") or os.getenv("GEMINI_API_KEY")
    except Exception: return os.getenv("GEMINI_API_KEY")

def local_answer(query, log):
    ticket_match = re.search(r"\bIF-\d{4}-\d{3,}\b", query, re.I)
    if ticket_match:
        ticket_id = ticket_match.group(0).upper()
        status = tools.check_ticket_status(ticket_id)
        log.append({"tool": "check_ticket_status", "args": {"ticket_id": ticket_id}, "result": status})
        if not status.get("found"):
            return f"Tiket **{ticket_id}** belum ditemukan. Pastikan nomor tiket sudah benar atau tiket memang sudah dibuat.", None
        return (f"**Status tiket {status['ticket_id']}**\n\n"
                f"- Status: **{status.get('status', '-')}**\n"
                f"- Kategori: **{status.get('category', '-')}**\n"
                f"- Prioritas: **{status.get('priority', '-')}**\n"
                f"- Unit tujuan: **{status.get('unit_tujuan', '-')}**\n"
                f"- Lokasi/entitas: **{status.get('entities', 'Tidak terdeteksi')}**"), None
    result = tools.classify_complaint(query); log.append({"tool":"classify_complaint", "result":result})
    has_entities = result["entities"] != "Tidak terdeteksi"
    has_problem_signal = result["priority"] == "Tinggi"
    valid_by_confidence = result["confidence"] >= .55
    valid_by_hybrid_signal = has_problem_signal and has_entities and result["confidence"] >= .30
    if not (valid_by_confidence or valid_by_hybrid_signal):
        if not has_entities and not has_problem_signal:
            return "Bisa jelaskan konteks, lokasi, atau detail kendalanya terlebih dahulu?", result
        return f"Saya menangkap indikasi masalah, tetapi informasinya belum cukup jelas. Entitas terdeteksi: {result['entities']}. Mohon tambahkan detail lokasi atau kendalanya.", result
    ticket = tools.create_ticket(query, result["category"], result["confidence"], result["priority"], result["entities"]); log.append({"tool":"create_ticket", "result":ticket})
    missing_location = not re.search(r"(lt\.?\s*\d+|lantai\s+\d+|gedung|ruang\s+\d)", result["entities"], re.I)
    follow_up = " Mohon tambahkan nomor lantai dan ruang/gedung agar petugas dapat menemukan lokasinya dengan cepat." if missing_location else ""
    return f"Keluhan Anda dikategorikan sebagai **{result['category']}** dengan confidence {result['confidence_percent']:.1f}%. Entitas: **{result['entities']}**. Prioritas: **{result['priority']}**. Tiket **{ticket['ticket_id']}** telah dibuat dengan status Open dan diarahkan ke **{ticket['unit_tujuan']}**.{follow_up}", result

def gemini_answer(query, history, log):
    key = api_key()
    if not key: raise RuntimeError("GEMINI_API_KEY belum diisi; menggunakan mode fallback lokal.")
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=18000))
    declarations = [
        types.FunctionDeclaration(name="classify_complaint", description="Classify a new student complaint using the local model.", parameters=types.Schema(type="OBJECT", properties={"text": types.Schema(type="STRING")}, required=["text"])),
        types.FunctionDeclaration(name="create_ticket", description="Create a ticket after confidence is at least 0.60.", parameters=types.Schema(type="OBJECT", properties={"query":types.Schema(type="STRING"),"category":types.Schema(type="STRING"),"confidence":types.Schema(type="NUMBER"),"priority":types.Schema(type="STRING"),"entities":types.Schema(type="STRING")}, required=["query","category","confidence","priority","entities"])),
        types.FunctionDeclaration(name="check_ticket_status", description="Check an existing ticket.", parameters=types.Schema(type="OBJECT", properties={"ticket_id":types.Schema(type="STRING")}, required=["ticket_id"])),
        types.FunctionDeclaration(name="search_similar_cases", description="Find similar historical campus cases.", parameters=types.Schema(type="OBJECT", properties={"query":types.Schema(type="STRING"),"top_k":types.Schema(type="INTEGER")}, required=["query"])),
    ]
    instruction = """You are IF-Support AI, an empathetic Indonesian campus service agent for Teknik Informatika UIN SGD Bandung. For a new issue call classify_complaint first. If confidence >= 0.60 call create_ticket; otherwise ask clarification and never create a ticket. For IF-YYYY-NNN status questions call check_ticket_status. Use search_similar_cases for general procedure questions when useful. Never invent tool results. Reply naturally in Indonesian and mention ticket ID and next steps."""
    contents = [{"role":"user", "parts":[{"text":m["content"]}]} for m in history[-8:]] + [{"role":"user", "parts":[{"text":query}]}]
    config = types.GenerateContentConfig(system_instruction=instruction, tools=[types.Tool(function_declarations=declarations)])
    def generate_with_failover(payload):
        last_error = None
        for model in ("gemini-3.5-flash-lite", "gemini-2.5-flash-lite", "gemini-2.0-flash", "gemini-3.8-flash"):
            for attempt in range(2):
                try:
                    result = client.models.generate_content(model=model, contents=payload, config=config)
                    log.append({"event": "Gemini response", "model": model, "attempt": attempt + 1})
                    return result
                except Exception as exc:
                    last_error = exc
                    detail = str(exc)
                    log.append({"event": "Gemini error", "model": model, "attempt": attempt + 1, "detail": detail[:500]})
                    if not re.search(r"\b(429|503)\b|RESOURCE_EXHAUSTED|UNAVAILABLE", detail, re.I):
                        raise
                    time.sleep(0.6)
        raise RuntimeError(f"Gemini failover exhausted: {last_error}")
    response = generate_with_failover(contents)
    for call in response.function_calls or []:
        name, args = call.name, dict(call.args or {})
        fn = getattr(tools, name); result = fn(**args); log.append({"tool":name, "args":args, "result":result})
        contents.append(response.candidates[0].content); contents.append(types.Content(role="tool", parts=[types.Part.from_function_response(name=name, response={"result":result})]))
    if response.function_calls:
        response = generate_with_failover(contents)
    return response.text, None

def render_local_card(result):
    if not result: return
    category=result["category"]; color=COLORS[CATEGORIES.index(category)]
    st.markdown(f'<div class="result-card"><span class="badge" style="color:{color};border-color:{color}66;background:{color}22">{category}</span><h3>{result["confidence_percent"]:.1f}% confidence</h3><b>Unit tujuan:</b> {result["unit_tujuan"]}<br><small>Prioritas: {result["priority"]} · Entitas: {result["entities"]}</small></div>', unsafe_allow_html=True)
    with st.expander("Lihat detail probabilitas"):
        for label, value in result["probabilities"].items(): st.write(f"{label} — {value*100:.2f}%"); st.progress(value)

st.set_page_config(page_title="IF-Support AI", page_icon=str(LOGO_PATH), layout="wide")
st.markdown("""<style>.block-container{max-width:1220px;padding-top:2rem}.hero,.result-card{border:1px solid rgba(128,128,128,.25);border-radius:18px;padding:1.25rem 1.5rem;margin-bottom:1rem;background:linear-gradient(135deg,rgba(91,141,239,.14),rgba(168,121,255,.08))}.hero h1{margin:0}.metric-strip{display:flex;gap:.7rem;margin-top:1rem}.metric-chip{flex:1;padding:.8rem;border-radius:12px;background:rgba(128,128,128,.1)}.metric-label{font-size:.68rem;letter-spacing:.08em;opacity:.65}.metric-value{font-size:1.1rem;font-weight:700}.badge{display:inline-block;border:1px solid;border-radius:99px;padding:.35rem .7rem;font-weight:700}</style>""", unsafe_allow_html=True)
st.image(str(LOGO_PATH), width=92)
try: dataset = pd.read_excel(Path(__file__).parent/"dataset_if_support_update.xlsx", sheet_name="Dataset")
except Exception: dataset = pd.DataFrame()
st.markdown(f'<div class="hero"><h1>🎓 IF-Support AI</h1><p>Hybrid Tool-Calling AI Agent untuk layanan mahasiswa Teknik Informatika UIN SGD Bandung.</p><div class="metric-strip"><div class="metric-chip"><div class="metric-label">TOTAL DATA LATIH</div><div class="metric-value">{len(dataset):,} data</div></div><div class="metric-chip"><div class="metric-label">JUMLAH KATEGORI</div><div class="metric-value">4 layanan</div></div><div class="metric-chip"><div class="metric-label">STATUS MODEL</div><div class="metric-value">● Local + Gemini ready</div></div></div></div>', unsafe_allow_html=True)
with st.sidebar:
    st.markdown("### IF-Support AI"); st.caption("Pusat layanan mahasiswa")
    for c in CATEGORIES: st.write(f"• {c}")
    st.markdown("**Contoh cepat**")
    for c, q in EXAMPLES.items():
        if st.button(c, key="q_"+c, use_container_width=True): st.session_state.pending=q
    if st.button("Reset Chat", use_container_width=True): st.session_state.messages=[]; st.rerun()
if "messages" not in st.session_state: st.session_state.messages=[]
tab_chat, tab_batch, tab_insight, tab_tracker = st.tabs(["💬 Chat Agent", "📄 Batch Klasifikasi", "📊 Dataset & Insight", "🎫 Ticket Tracker"])
with tab_chat:
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.write(m["content"])
            if m["role"]=="assistant":
                if m.get("result"): render_local_card(m["result"])
                if m.get("log"):
                    with st.expander("🧠 Reasoning & Tool Calls Agent"): st.json(m["log"])
    q = st.chat_input("Tulis pertanyaan atau cek IF-2026-001...") or st.session_state.pop("pending", None)
    if q:
        # Phase 1: commit only the user message, then rerun so it is visible immediately.
        st.session_state.messages.append({"role": "user", "content": q})
        st.session_state.pending_agent_query = q
        st.rerun()
    if st.session_state.get("pending_agent_query"):
        query = st.session_state.pending_agent_query
        log = []
        with st.spinner("IF-Support AI sedang menganalisis..."):
            try:
                answer, result = gemini_answer(query, st.session_state.messages, log)
                mode = "Gemini"
            except Exception as exc:
                log.append({"event": "Fallback reason", "detail": str(exc)[:500]})
                answer, result = local_answer(query, log)
                mode = "Fallback lokal"
        st.session_state.messages.append({"role": "assistant", "content": answer, "result": result, "log": [{"mode": mode}] + log})
        del st.session_state.pending_agent_query
        st.rerun()
with tab_batch:
    up=st.file_uploader("Upload CSV/Excel dengan kolom text", type=["csv","xlsx"])
    if up:
        df=pd.read_csv(up) if up.name.endswith(".csv") else pd.read_excel(up)
        if "text" not in df: st.error("Kolom text wajib ada.")
        else:
            out=[]
            for text in df.text.fillna(""): out.append(tools.classify_complaint(text))
            result=df.copy(); result["predicted_category"]=[x["category"] for x in out]; result["confidence"]=[x["confidence"] for x in out]; st.dataframe(result,use_container_width=True,hide_index=True); st.bar_chart(result.predicted_category.value_counts().reindex(CATEGORIES,fill_value=0)); st.download_button("Download hasil CSV",result.to_csv(index=False).encode("utf-8-sig"),"hasil_klasifikasi.csv","text/csv")
with tab_insight:
    if dataset.empty: st.error("Dataset tidak tersedia.")
    else: st.metric("Total data",len(dataset)); st.bar_chart(dataset.category.value_counts().reindex(CATEGORIES,fill_value=0)); st.dataframe(dataset.head(10),use_container_width=True,hide_index=True)
with tab_tracker:
    if tools.TICKETS_PATH.exists(): ticket_df=pd.read_csv(tools.TICKETS_PATH)
    else: ticket_df=pd.DataFrame(columns=tools.FIELDS)
    f1,f2=st.columns(2); statuses=f1.multiselect("Filter status",["Open","In Progress","Resolved"],default=["Open","In Progress","Resolved"]); cats=f2.multiselect("Filter kategori",CATEGORIES,default=CATEGORIES)
    shown=ticket_df[ticket_df.status.isin(statuses)&ticket_df.category.isin(cats)] if not ticket_df.empty else ticket_df; st.dataframe(shown,use_container_width=True,hide_index=True)
    if not ticket_df.empty:
        tid=st.selectbox("Pilih tiket untuk update",ticket_df.ticket_id); new_status=st.selectbox("Status baru",["Open","In Progress","Resolved"])
        if st.button("Simpan status"):
            ticket_df.loc[ticket_df.ticket_id==tid,"status"]=new_status; ticket_df.to_csv(tools.TICKETS_PATH,index=False); st.success("Status tiket diperbarui."); st.rerun()
    st.download_button("Download tickets.csv",ticket_df.to_csv(index=False).encode("utf-8"),"tickets.csv","text/csv")

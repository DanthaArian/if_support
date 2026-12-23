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
GREETINGS = {"halo", "hai", "hi", "hello", "hey", "hei", "yow", "yo", "oy", "oi", "p", "tes", "test", "pagi", "siang", "sore", "malam", "assalamualaikum", "permisi", "min", "bang", "bro", "kak"}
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
    if not (valid_by_confidence or valid_by_hybrid_signal) or not has_entities:
        if not has_entities and not has_problem_signal:
            return "Bisa jelaskan konteks, lokasi, atau detail kendalanya terlebih dahulu?", result
        return f"Saya mencatat masalah **{query}** dengan prioritas **{result['priority']}**. Mohon tambahkan lokasi/ruang serta lantai atau gedung agar tiket dapat dibuat.", result
    ticket = tools.create_ticket(query, result["category"], result["confidence"], result["priority"], result["entities"]); log.append({"tool":"create_ticket", "result":ticket})
    missing_location = not re.search(r"(lt\.?\s*\d+|lantai\s+\d+|gedung|ruang\s+\d)", result["entities"], re.I)
    follow_up = " Mohon tambahkan nomor lantai dan ruang/gedung agar petugas dapat menemukan lokasinya dengan cepat." if missing_location else ""
    return f"Keluhan Anda dikategorikan sebagai **{result['category']}** dengan confidence {result['confidence_percent']:.1f}%. Entitas: **{result['entities']}**. Prioritas: **{result['priority']}**. Tiket **{ticket['ticket_id']}** telah dibuat dengan status Open dan diarahkan ke **{ticket['unit_tujuan']}**.{follow_up}", result

def local_router(query, log):
    """Handle deterministic greetings, ticket lookup, and clarification state before Gemini."""
    normalized = re.sub(r"[^a-z0-9\s]", " ", query.lower()).strip()
    words = normalized.split()
    if normalized in GREETINGS or (len(words) <= 3 and any(word in GREETINGS for word in words) and all(word in GREETINGS for word in words)):
        return True, "Halo! Saya siap membantu pertanyaan atau keluhan layanan Teknik Informatika. 😊", None
    state = st.session_state.get("agent_state", {})
    if state.get("status") == "waiting_for_clarification":
        entities = tools.extract_entities(query)
        if entities != "Tidak terdeteksi" and not re.search(r"\bIF-\d{4}-\d{3,}\b", query, re.I):
            combined = f"{state.get('pending_complaint', '')} {query}".strip()
            result = tools.classify_complaint(combined)
            result["priority"] = "Tinggi" if state.get("priority") == "Tinggi" or result["priority"] == "Tinggi" else result["priority"]
            log.append({"tool": "classify_complaint", "args": {"text": combined}, "result": result})
            ticket = tools.create_ticket(combined, result["category"], result["confidence"], result["priority"], result["entities"])
            log.append({"tool": "create_ticket", "result": ticket})
            st.session_state.agent_state.update({"status": "idle", "pending_complaint": None, "missing_fields": [], "last_ticket_id": ticket["ticket_id"]})
            return True, f"Terima kasih, lokasi sudah dicatat. Keluhan **{combined}** dibuat sebagai tiket **{ticket['ticket_id']}** dengan prioritas **{result['priority']}** dan diarahkan ke **{ticket['unit_tujuan']}**.", {"category": result["category"], "confidence_percent": result["confidence_percent"], "unit_tujuan": ticket["unit_tujuan"], "priority": result["priority"], "entities": result["entities"], "probabilities": {}}
    if re.search(r"\bIF-\d{4}-\d{3,}\b", query, re.I):
        answer, result = local_answer(query, log)
        return True, answer, result
    result = tools.classify_complaint(query)
    if result["entities"] == "Tidak terdeteksi" and result["priority"] == "Tinggi":
        st.session_state.agent_state.update({"status": "waiting_for_clarification", "pending_complaint": query, "category": result["category"], "priority": result["priority"], "missing_fields": ["lokasi/ruang", "lantai/gedung"]})
        log.append({"tool": "classify_complaint", "result": result})
        return True, f"Siap, keluhan **{query}** sudah saya catat dengan prioritas **{result['priority']}**. Di lokasi/ruang mana masalah ini terjadi, dan berada di lantai atau gedung apa?", result
    if result["entities"] != "Tidak terdeteksi" and result["priority"] == "Tinggi":
        answer, card = local_answer(query, log)
        return True, answer, card
    return False, None, None

def gemini_json_answer(query, history, log):
    key = api_key()
    if not key: raise RuntimeError("GEMINI_API_KEY belum diisi; menggunakan mode fallback lokal.")
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=8000))
    state = st.session_state.get("agent_state", {"status": "idle"})
    instruction = f"""You are IF-Support AI, an empathetic Indonesian campus service agent. Return ONLY JSON matching the schema. Current state: {json.dumps(state, ensure_ascii=False)}. Intent: sapaan, keluhan, cek_tiket, klarifikasi, or umum. Plan only safe tools. Greetings have no actions. IF-YYYY-NNN plans check_ticket_status. Clear complaints plan create_ticket. If complaint lacks location, set intent klarifikasi, missing_fields ['lokasi'], and no create_ticket. If current state is waiting_for_clarification, merge the new detail with pending_complaint and plan create_ticket when complete. Urgent words make priority Tinggi. Draft a concise Indonesian reply. Do not invent ticket IDs."""
    schema = {"type": "OBJECT", "properties": {"intent": {"type": "STRING"}, "actions": {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {"tool": {"type": "STRING"}, "arguments": {"type": "OBJECT"}}, "required": ["tool", "arguments"]}}, "missing_fields": {"type": "ARRAY", "items": {"type": "STRING"}}, "category": {"type": "STRING"}, "confidence": {"type": "NUMBER"}, "priority": {"type": "STRING"}, "unit_tujuan": {"type": "STRING"}, "entities": {"type": "STRING"}, "ticket_id": {"type": "STRING", "nullable": True}, "reply": {"type": "STRING"}}, "required": ["intent", "actions", "missing_fields", "category", "confidence", "priority", "unit_tujuan", "entities", "ticket_id", "reply"]}
    contents = [{"role": "user", "parts": [{"text": m["content"]}]} for m in history[-8:]] + [{"role": "user", "parts": [{"text": query}]}]
    config = types.GenerateContentConfig(system_instruction=instruction, response_mime_type="application/json", response_schema=schema)
    last_error = None
    for model in ("gemini-3.5-flash-lite",):
        try:
            response = client.models.generate_content(model=model, contents=contents, config=config)
            data = json.loads(response.text)
            log.append({"event": "Gemini structured response", "model": model, "json": data})
            return data
        except Exception as exc:
            last_error = exc
            log.append({"event": "Gemini error", "model": model, "detail": str(exc)[:500]})
    raise RuntimeError(f"Gemini structured output failed: {last_error}")

ALLOWED_TOOLS = {
    "create_ticket": tools.create_ticket,
    "check_ticket_status": tools.check_ticket_status,
    "classify_complaint": tools.classify_complaint,
}

def execute_plan(plan, query, log):
    """Validate and execute only allowlisted local tools from the Gemini plan."""
    results, ticket_id, card = [], None, None
    for action in plan.get("actions", []):
        name, args = action.get("tool"), action.get("arguments", {})
        if name not in ALLOWED_TOOLS:
            log.append({"tool": name, "skipped": "not in ALLOWED_TOOLS"})
            continue
        if name == "create_ticket":
            args = {"query": args.get("summary") or query, "category": args.get("category", plan.get("category", "Lainnya")), "confidence": plan.get("confidence", 0), "priority": args.get("priority", plan.get("priority", "Normal")), "entities": args.get("entities", plan.get("entities", "Tidak terdeteksi"))}
        elif name == "check_ticket_status":
            args = {"ticket_id": args.get("ticket_id") or plan.get("ticket_id")}
        elif name == "classify_complaint": args = {"text": args.get("text") or query}
        result = ALLOWED_TOOLS[name](**args)
        results.append({"tool": name, "result": result})
        log.append({"tool": name, "args": args, "result": result})
        if name == "create_ticket":
            ticket_id = result.get("ticket_id")
            card = {"category": plan.get("category", result.get("category", "Lainnya")), "confidence_percent": float(plan.get("confidence", 0)) * 100, "unit_tujuan": plan.get("unit_tujuan", result.get("unit_tujuan", "Layanan terkait")), "priority": plan.get("priority", result.get("priority", "Normal")), "entities": plan.get("entities", result.get("entities", "Tidak terdeteksi")), "probabilities": {}}
    return results, ticket_id, card

def render_local_card(result):
    if not result: return
    category=result["category"]; color=COLORS[CATEGORIES.index(category)]
    st.markdown(f'<div class="result-card"><span class="badge" style="color:{color};border-color:{color}66;background:{color}22">{category}</span><h3>{result["confidence_percent"]:.1f}% confidence</h3><b>Unit tujuan:</b> {result["unit_tujuan"]}<br><small>Prioritas: {result["priority"]} · Entitas: {result["entities"]}</small></div>', unsafe_allow_html=True)
    if result.get("probabilities"):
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
if "agent_state" not in st.session_state: st.session_state.agent_state={"status":"idle","intent":None,"pending_complaint":None,"category":None,"entities":"Tidak terdeteksi","priority":"Normal","missing_fields":[],"last_ticket_id":None}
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
        turn_started = time.perf_counter()
        with st.spinner("IF-Support AI sedang menganalisis..."):
            try:
                local_handled, answer, result = local_router(query, log)
                payload, intent, tool_results, ticket_id = {}, "local_router", [], None
                if not local_handled:
                    payload = gemini_json_answer(query, st.session_state.messages, log)
                    intent = payload.get("intent", "umum")
                    answer, result = payload.get("reply", ""), None
                    tool_results, ticket_id, result = execute_plan(payload, query, log)
                if intent == "cek_tiket" and tool_results:
                    status = tool_results[-1]["result"]
                    if status.get("found"):
                        answer = (f"**Status tiket {status['ticket_id']}**\n\n- Status: **{status.get('status', '-')}**\n- Kategori: **{status.get('category', '-')}**\n- Prioritas: **{status.get('priority', '-')}**\n- Unit tujuan: **{status.get('unit_tujuan', '-')}**\n- Entitas: **{status.get('entities', 'Tidak terdeteksi')}**")
                    else: answer = f"Tiket **{payload['ticket_id']}** belum ditemukan. Pastikan nomor tiket sudah benar."
                if not local_handled and ticket_id:
                    answer = f"{payload.get('reply', '')}\n\nNomor tiket Anda: **{ticket_id}**"
                    st.session_state.agent_state.update({"status":"ticket_created","last_ticket_id":ticket_id,"pending_complaint":None,"missing_fields":[]})
                elif not local_handled and intent == "klarifikasi":
                    st.session_state.agent_state.update({"status":"waiting_for_clarification","intent":intent,"pending_complaint":query,"category":payload.get("category"),"entities":payload.get("entities"),"priority":payload.get("priority"),"missing_fields":payload.get("missing_fields",[])})
                elif not local_handled:
                    st.session_state.agent_state.update({"status":"idle","intent":intent})
                mode = "Gemini"
            except Exception as exc:
                log.append({"event": "Fallback reason", "detail": str(exc)[:500]})
                answer, result = local_answer(query, log)
                mode = "Fallback lokal"
        log.insert(0, {"intent": locals().get("intent", "fallback"), "model_used": mode, "latency_ms": round((time.perf_counter() - turn_started) * 1000, 1), "planned_actions": locals().get("payload", {}).get("actions", []), "tool_results": log.copy(), "ticket_id": locals().get("ticket_id"), "agent_state_after": st.session_state.agent_state})
        st.session_state.messages.append({"role": "assistant", "content": answer, "result": result, "log": log})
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
    if st.button("Reset / Hapus Semua Tiket", type="secondary"):
        tools.TICKETS_PATH.unlink(missing_ok=True)
        st.success("Semua tiket lokal telah dihapus untuk demo baru.")
        st.rerun()
    if not ticket_df.empty:
        tid=st.selectbox("Pilih tiket untuk update",ticket_df.ticket_id); new_status=st.selectbox("Status baru",["Open","In Progress","Resolved"])
        if st.button("Simpan status"):
            ticket_df.loc[ticket_df.ticket_id==tid,"status"]=new_status; ticket_df.to_csv(tools.TICKETS_PATH,index=False); st.success("Status tiket diperbarui."); st.rerun()
    st.download_button("Download tickets.csv",ticket_df.to_csv(index=False).encode("utf-8"),"tickets.csv","text/csv")

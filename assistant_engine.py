"""Local hybrid assistant: deterministic results, optional grounded Ollama Q&A."""
import json, re, math
from pathlib import Path
from urllib.request import Request, urlopen
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
ROOT = Path(__file__).resolve().parent
MODEL = "llama3.2:1b"
LABS = {"vitamin d":"Vitamin D","vitamin b12":"Vitamin B12","b12":"Vitamin B12","tsh":"TSH","hemoglobin":"Hemoglobin","ferritin":"Ferritin","folate":"Folate"}

def retrieve(question,k=2):
    docs=json.loads((ROOT/"knowledge.json").read_text(encoding="utf-8"))
    v=TfidfVectorizer(stop_words="english",ngram_range=(1,2))
    matrix=v.fit_transform([d["title"]+" "+d["title"]+" "+d["text"] for d in docs])
    scores=cosine_similarity(v.transform([question]),matrix)[0]
    return [docs[i] for i in scores.argsort()[::-1][:k] if scores[i]>=.08]

def prediction_summary(r):
    if not r: return "No depression prediction is available. Run the Depression model first."
    s,t=float(r["score"]),float(r["threshold"])
    return (f"**Depression research prediction**\n\nModel: {r['model']}. Score: {s:.6f}. "
            f"Decision threshold: {t:.6f}. Research flag: {'positive' if s>=t else 'negative'} "
            f"(score {'≥' if s>=t else '<'} threshold).\n\n"
            "The score is an uncalibrated individual model output, not accuracy or a clinical probability. "
            "The model uses demographic and sleep features to predict PHQ-9 ≥ 10; 10 is the target definition, not the model decision threshold. "
            "Laboratory and EEG data are not model inputs. Low precision, lack of independent validation and calibration limit interpretation. "
            "This is not a diagnosis. [K1, K4]")

def lab_summary(r, selected=None):
    if not r: return "No laboratory results are available. Enter a result in Laboratory first."
    rows=[v for v in r.values() if not selected or v["test"] in selected]
    if not rows: return "No result is available for the requested laboratory test."
    lines=["**Laboratory results**"]
    for v in rows:
        lines.append(f"- {v['test']}: {v['value']:g} {v['unit']}; supplied reference interval "
                     f"{v['lower']:g}–{v['upper']:g} {v['unit']}; **{v['status']}**.")
    lines.append("These comparisons use the supplied reference intervals. Abnormal results may warrant clinical assessment but do not establish the cause of depressive symptoms. Laboratory values are not inputs to the depression model. [K2, K9]")
    return "\n\n".join(lines)

def eeg_summary(r):
    if not r: return "No EEG analysis is available. Run EEG analysis or the synthetic demo first."
    channels={}
    for row in r.get("bands",[]):
        channels.setdefault(row["Channel"],[]).append(row)
    lines=["**EEG spectral analysis**",f"Recording: {'synthetic demonstration, not patient data' if r.get('synthetic') else 'uploaded recording'}. Sampling rate: {r['sampling_hz']:g} Hz."]
    for name,rows in channels.items():
        valid=[x for x in rows if math.isfinite(float(x["Relative_Percent"]))]
        if not valid:
            lines.append(f"- {name}: no valid relative band power.")
            continue
        best=max(valid,key=lambda x:x["Relative_Percent"])
        lines.append(f"- {name}: dominant band **{best['Band']}**, {best['Relative_Percent']:.2f}% of analyzed band power.")
    if not channels: lines.append("No channel band-power data available.")
    lines.append("Dominance is based on Welch relative band power, not a diagnosis. No artifact rejection was performed. [K3, K8]")
    return "\n\n".join(lines)

def answer(question,context,api_key=None,model=MODEL,*,use_local=True,history=None,mode="Auto"):
    q=question.strip().lower()
    if re.search(r'\b(suicid\w*|self[- ]harm|kill myself|end my life)\b',q):
        return "If you may act on thoughts of self-harm or are in immediate danger, contact local emergency services now and reach out to a trusted person or clinician. This tool cannot assess crisis risk. [K5]"
    personal=bool(re.search(r'\b(my|our|results?|prediction|report|summari[sz]e|each channel|this patient)\b',q))
    selected={v for k,v in LABS.items() if re.search(r'\b'+re.escape(k)+r'\b',q)}
    eeg=bool(re.search(r'\b(eeg|channels?|band power)\b',q))
    lab=bool(selected or re.search(r'\b(lab|laboratory|blood test)\b',q))
    pred=bool(re.search(r'\b(prediction|model score|threshold|research flag)\b',q))
    if mode=="All results" or (mode=="Auto" and personal and (sum([eeg,lab,pred])>=2 and bool(re.search(r"\b(summarize|summarise|compare|all|combined|together)\b",q)) or re.search(r'\b(all results|all my results|overall results|combined results|summari[sz]e my results)\b',q))):
        return "\n\n---\n\n".join([prediction_summary(context.get("Depression model")),lab_summary(context.get("Laboratory")),eeg_summary(context.get("EEG"))])+"\n\nThese modules are independent; no combined clinical risk score is calculated."
    if mode=="EEG results" or (mode=="Auto" and personal and eeg): return eeg_summary(context.get("EEG"))
    if mode=="Laboratory results" or (mode=="Auto" and personal and lab): return lab_summary(context.get("Laboratory"),selected)
    if mode=="Depression results" or (mode=="Auto" and personal and pred): return prediction_summary(context.get("Depression model"))
    if mode=="Auto" and personal and re.search(r'\b(my results|my score|my data)\b',q):
        return "Please select Depression results, Laboratory results, EEG results or All results."
    docs=retrieve(question)
    if not docs: return "No matching information in the local educational knowledge base. Please ask about depression, sleep, PHQ-9, laboratory tests, EEG or model evaluation."
    evidence="\n".join(f"[{d['id']}] {d['text']}" for d in docs)
    fallback="Offline reference notes (not generated by AI):\n\n"+evidence
    if not use_local: return fallback
    # No patient results or prior generated answers are sent to the general Q&A model.
    system="Answer in English using only the supplied reference notes. Do not add facts, numbers, tests or references. If insufficient, say so. No diagnosis or treatment advice. Do not repeat the question or label yourself. Be concise."
    payload={"model":model,"messages":[{"role":"system","content":system},{"role":"user","content":json.dumps({"question":question[:1000],"reference_notes":evidence})}],"stream":False,"options":{"temperature":0,"num_ctx":2048,"num_predict":160},"keep_alive":"1m"}
    req=Request("http://127.0.0.1:11434/api/chat",data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"},method="POST")
    try:
        with urlopen(req,timeout=180) as response: text=json.load(response)["message"]["content"].strip()
        text=re.sub(r'^(?:Local LLM(?: \(Ollama\))?:\s*)+','',text,flags=re.I)
        if not text: raise ValueError("Empty response")
        # Reject generated numbers absent from evidence/question; not a full factual validator.
        allowed=set(re.findall(r'\d+(?:\.\d+)?',evidence+" "+question))
        if not set(re.findall(r'\d+(?:\.\d+)?',text))<=allowed: return fallback
        return "Local AI (Ollama; generated explanation):\n\n"+text+"\n\n**Reference notes used:**\n\n"+evidence
    except (OSError,ValueError,KeyError,TypeError):
        return "Ollama unavailable. Start Ollama and check that llama3.2:1b is installed.\n\n"+fallback

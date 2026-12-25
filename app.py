import os,tempfile
from pathlib import Path
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from prediction import predict
from lab_analysis import TESTS,analyze_lab
from eeg_analysis import analyze_signal,read_edf,plot_signal,plot_psd
from assistant_engine import answer
from reporting import make_report
st.set_page_config(page_title="Neuropsychiatric Research",layout="wide")
st.title("Neuropsychiatric Research Assistant")
st.warning("Research and education only. Not a diagnostic or emergency tool. Use synthetic or de-identified data only.")
if "results" not in st.session_state: st.session_state.results={}
r=st.session_state.results
a,b,c,d,e=st.tabs(["Depression model","Laboratory","EEG","Assistant","Report"])
with a:
    st.caption("NHANES survey feature codes; optional missing values are imputed. Model score is not a clinical probability.")
    with st.form("prediction"):
        age=st.number_input("Age (years, 18–80; 80 includes older ages)",18,80,40)
        income=st.number_input("Income-to-poverty ratio (0–5)",0.,5.,value=None)
        weekday=st.number_input("Weekday sleep hours",0.,24.,value=None)
        weekend=st.number_input("Weekend sleep hours",0.,24.,value=None)
        opts={"Gender":{1:"Male",2:"Female"},"Ethnicity":{1:"Mexican American",2:"Other Hispanic",3:"Non-Hispanic White",4:"Non-Hispanic Black",6:"Non-Hispanic Asian",7:"Other / multiracial"},"Education":{1:"Less than 9th grade",2:"9–11th grade",3:"High school / GED",4:"Some college / associate",5:"College graduate or above"},"Marital_Status":{1:"Married / living with partner",2:"Widowed / divorced / separated",3:"Never married"},"Trouble_Sleeping":{1:"Yes",2:"No"}}
        for key in ["Snoring_Frequency","Snorting_or_Stopped_Breathing"]: opts[key]={0:"Never",1:"Rarely",2:"Occasionally",3:"Frequently"}
        opts["Daytime_Sleepiness"]={0:"Never",1:"Rarely",2:"Sometimes",3:"Often",4:"Almost always"}
        values={"Age":age,"Income_Poverty_Ratio":income,"Weekday_Sleep_Hours":weekday,"Weekend_Sleep_Hours":weekend}
        for key,labels in opts.items():
            label="Ever told a health professional about trouble sleeping" if key=="Trouble_Sleeping" else key.replace("_"," ")
            values[key]=st.selectbox(label,[None]+list(labels),format_func=lambda x,l=labels:l.get(x,"Unknown / not provided"))
        if st.form_submit_button("Run research model"):
            try: r["Depression model"]=predict(values)
            except Exception as exc: st.error(str(exc))
    if "Depression model" in r: st.json(r["Depression model"])
with b:
    with st.form("lab"):
        test=st.selectbox("Test",list(TESTS))
        val=st.number_input("Result",min_value=0.,value=None)
        unit=st.text_input("Unit (same as reference interval)")
        lo=st.number_input("Reference lower limit",min_value=0.,value=None)
        hi=st.number_input("Reference upper limit",min_value=0.,value=None)
        if st.form_submit_button("Compare"):
            try:
                result=analyze_lab(test,val,unit,lo,hi)
                r.setdefault("Laboratory",{})[test]=result
            except Exception as exc: st.error(str(exc))
    if "Laboratory" in r: st.dataframe(pd.DataFrame(r["Laboratory"].values()))
with c:
    st.caption("Exploratory spectral analysis; no artifact rejection or clinical interpretation.")
    uploaded=st.file_uploader("De-identified EDF",type=["edf"])
    if st.button("Analyze EEG / synthetic demo"):
        try:
            if uploaded:
                with tempfile.TemporaryDirectory() as tmp:
                    path=Path(tmp)/"recording.edf";path.write_bytes(uploaded.getvalue())
                    data,sfreq,names=read_edf(path)
            else:
                sfreq=256;t=np.arange(20*sfreq)/sfreq
                data=np.array([20e-6*np.sin(2*np.pi*10*t),20e-6*np.sin(2*np.pi*20*t)])
                names=["Synthetic alpha","Synthetic beta"]
            f,psd,table=analyze_signal(data,sfreq,names)
            r["EEG"]={"synthetic":uploaded is None,"sampling_hz":sfreq,"bands":table.to_dict("records")}
            st.session_state.eeg_plots=[]
            for fig in [plot_signal(data,sfreq,names),plot_psd(f,psd)]:
                import io
                buf=io.BytesIO();fig.savefig(buf,format="png",dpi=120);plt.close(fig)
                st.session_state.setdefault("eeg_plots",[]).append(buf.getvalue())
        except Exception as exc: st.error(str(exc))
    if "EEG" in r:
        for png in st.session_state.get("eeg_plots",[]): st.image(png)
        st.dataframe(pd.DataFrame(r["EEG"]["bands"]))
with d:
    st.caption("Free local AI using Ollama / Llama 3.2 1B. No API key or external API. Educational use only.")
    local = st.checkbox("Use local AI (Ollama) for general questions", value=True)
    mode = st.selectbox("Answer mode", ["Auto","General knowledge","Depression results","Laboratory results","EEG results","All results"])
    st.caption("Result explanations are calculated directly from saved outputs; general questions use local reference notes and optional AI.")
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    for item in st.session_state.chat_history:
        with st.chat_message(item["role"]):
            st.write(item["content"])
    with st.form("assistant_question", clear_on_submit=True):
        question = st.text_area("Question")
        ask = st.form_submit_button("Ask")
    if ask and question.strip():
        with st.spinner("Generating answer locally..."):
            reply = answer(question, r, use_local=local, history=st.session_state.chat_history, mode=mode)
        st.session_state.chat_history.extend([{"role":"user","content":question},{"role":"assistant","content":reply}])
        st.rerun()
    if st.button("Clear conversation"):
        st.session_state.chat_history = []
        st.rerun()
with e:
    st.write("Export current research results (excludes conversation).")
    st.download_button("Download PDF",make_report(r),"research_report.pdf","application/pdf")
    if st.button("Clear all results"):
        r.clear();st.session_state.pop("chat_history",None);st.session_state.pop("last_answer",None);st.session_state.pop("eeg_plots",None);st.rerun()

# Neuropsychiatric Research Assistant — final prototype

Educational software engineering project, not a clinical device.

## Windows / VS Code
Extract the entire ZIP. Open its folder in VS Code. Use Python 3.13 (the saved model was trained with scikit-learn 1.8.0).
In the terminal:
```
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
Alternatively run `run_windows.bat`. Open the local URL printed by Streamlit.
Install Ollama and run `ollama run llama3.2:1b` once. Exit the CLI with `/bye`, leave Ollama running, and start Streamlit. No API key or external API is required. The Assistant uses localhost:11434 and falls back to local retrieval if unavailable.

## Modules
- `model_training.py`: reproducible stratified 80/20 split, five-fold training CV, preprocessing pipelines, baseline and three classifiers. Original scripts retained.
- `threshold_validation.py`: exploratory training OOF threshold. If retraining, rerun this after model_training.py.
- `prediction.py`: loads the trusted bundled model and threshold; scores are uncalibrated.
- `lab_analysis.py`: six tests, user-supplied reference ranges and matching units.
- `eeg_analysis.py`: first 60 seconds of EDF or synthetic demo, Welch PSD and band power.
- `assistant_engine.py`: TF-IDF retrieval from `knowledge.json`, local Ollama LLM generation with retrieved context. Local knowledge is project documentation, not a verified medical literature corpus.
- `reporting.py`: PDF export.
- `app.py`: Streamlit integration, session-local results.
- `results/`: trained model, metadata, evaluation CSV and synthetic EEG outputs.

## Tests
```
python -m unittest discover -v
```
Eleven unit/integration tests passed in the build environment, including deterministic result explanations and simulated Ollama failure. Live Ollama and browser UI were not tested in this build. The supplied raw.zip is not a readable ZIP; real EDF reading remains unvalidated. Use synthetic demo first.

## Limitations
The outcome is PHQ-9 >= 10, not clinical depression. No independent validation, calibration, survey weighting or demographic fairness evaluation. Full dataset was explored before splitting. Threshold chosen using training OOF predictions with an engineering recall target of 80%; precision is low. Missing categories are represented by -1, including structural missingness. No EEG artifact rejection, clinical interpretation, or fusion of independent modalities. The local knowledge corpus is small and English-only. Do not use for clinical decisions, crisis assessment or treatment. The assistant formats result explanations directly in Python. General questions and retrieved reference notes alone are sent to local Ollama; prior chat and saved results are not sent. Answer mode can be selected manually if automatic routing is ambiguous. General generated answers may still contain errors. Use only synthetic or de-identified inputs.

## Ollama update
The expanded knowledge base is educational, not independently verified medical literature. Local model output can be inaccurate. Live Ollama and browser integration require testing on your device.

# Speech Emotion AI
Recognises eight emotions (neutral, calm, happy, sad, angry, fearful, disgust, surprised) from speech.

**Problem:** text alone loses tone. **Objective:** classify emotion from audio and compare CNN, LSTM and CNN-LSTM.

**Stack:** Python, Librosa, TensorFlow/Keras, scikit-learn, Streamlit, Plotly.

## Setup (Windows, VS Code, Python 3.11)
1. Unzip, then open the folder in VS Code and open a terminal.
2. `py -3.11 -m venv .venv`
3. `.venv\Scripts\activate` (if PowerShell blocks it: `Set-ExecutionPolicy -Scope Process RemoteSigned`)
4. `pip install -r requirements.txt`
5. Download **`Audio_Speech_Actors_01-24.zip`** from https://zenodo.org/records/1188976 and extract it into `dataset/RAVDESS/` (folders `Actor_01` to `Actor_24`). Check that the WAV filenames contain `03-01-`; `03-02-` files are songs and are not used by this speech classifier.

## Run, in order
1. EDA: open `notebooks/emotion_recognition_eda.ipynb` and Run All
2. `python -m src.feature_extraction`
3. `python -m src.train`
4. `python -m src.evaluate`
5. `streamlit run app.py`

## Architecture
Input: about 130 frames x 120 features (40 MFCC + delta + delta-delta).
- CNN: 3 Conv1D blocks, global pooling, dense, softmax
- LSTM: LSTM 128 and 64, dense, softmax
- CNN-LSTM: 2 Conv1D blocks, LSTM 96, dense, softmax

## Evaluation
Accuracy, macro precision, recall, F1, confusion matrix and classification report on actors 21-24. The app's model is picked on validation actors 17-20.

## Structure
`src/` pipeline, `app.py` dashboard, `config.py` settings, `models/` saved models, `outputs/` results.

## Demo Screenshot

Illustrative preview of the Speech Emotion AI interface (prediction values are mock data):

![Speech Emotion AI interface preview](demo_interface.svg)

## Future enhancements
Augmentation, TESS and EMO-DB, attention.

## Push to GitHub
Create an empty repository named Speech-Emotion-Recognition, then:
```
git init
git add .
git commit -m "Speech Emotion Recognition"
git branch -M main
git remote add origin https://github.com/AdiTheDataAnalyst/Speech-Emotion-Recognition.git
git push -u origin main
```
To deploy the app online, the trained files in `models/` must be committed.

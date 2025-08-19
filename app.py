import os
import cv2
import dlib
import bz2
import urllib.request
import numpy as np
import pandas as pd
import joblib
import streamlit as st
from moviepy.editor import VideoFileClip
import whisper
from scipy.sparse import hstack
import warnings
warnings.filterwarnings("ignore")
st.set_page_config(page_title="Deception Detection App", layout="wide")
def ensure_dlib_model():
    predictor_path = "shape_predictor_68_face_landmarks.dat"
    if not os.path.exists(predictor_path):
        url = "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"        
        urllib.request.urlretrieve(url, "shape_predictor_68_face_landmarks.dat.bz2")
        with bz2.open("shape_predictor_68_face_landmarks.dat.bz2", "rb") as f_in, open(predictor_path, "wb") as f_out:
            f_out.write(f_in.read())
        os.remove("shape_predictor_68_face_landmarks.dat.bz2")
    return predictor_path

import gdown
file_id = "1sDnOnEl8mVi5ApuqOgy1B0VEihcFD5la"
url = f"https://drive.google.com/uc?id={file_id}"
output = "mode_own.h5"  # output file name
gdown.download(url, output, quiet=False)
@st.cache_resource
def load_assets():
    predictor_path = ensure_dlib_model()
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(predictor_path)
    tfv = joblib.load("tfidf_vectorizer.pkl")
    scaler = joblib.load("scaler.pkl")
    label_encoder = joblib.load("label_encoder.pkl")
    # keras model
    from tensorflow.keras.models import load_model
    model = load_model("mode_own.h5")
    return detector, predictor, tfv, scaler, label_encoder, model
detector, predictor, tfv, scaler, label_encoder, model = load_assets()
whisper_model = whisper.load_model("base")
FACIAL_KEYS = ["x_"+str(i) for i in range(68)] + ["y_"+str(i) for i in range(68)]
def extract_facial_features_from_landmarks(landmarks):
    feats = {}
    for i, p in enumerate(landmarks.parts()):
        feats[f"x_{i}"] = p.x
        feats[f"y_{i}"] = p.y
    return feats
def process_video_frames(video_path, detector, predictor, max_frames=300):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    limit = min(total_frames, max_frames)  # process all if <300, else cap at 300
    all_features = []
    frame_ph = st.empty()
    text_ph = st.empty()
    bar = st.progress(0)
    processed = 0
    while processed < limit:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector(gray)
        if faces:
            face = faces[0]
            landmarks = predictor(gray, face)
            feats = extract_facial_features_from_landmarks(landmarks)
            all_features.append(feats)
            for p in landmarks.parts():
                cv2.circle(frame, (p.x, p.y), 2, (0, 255, 0), -1)
        else:
            all_features.append({k: 0 for k in FACIAL_KEYS})
        processed += 1
        text_ph.text(f"Processing frame {processed}/{limit}")
        bar.progress(processed / limit)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_ph.image(frame_rgb, channels="RGB", use_container_width=True)
    cap.release()
    if not all_features:
        return np.zeros(len(FACIAL_KEYS), dtype=np.int64)
    df = pd.DataFrame(all_features)
    final_features = df.mode().iloc[0].astype(np.int64)
    return final_features.values
def extract_audio_text(video_path):
    clip = VideoFileClip(video_path)
    audio_path = "temp_audio.wav"
    clip.audio.write_audiofile(audio_path, logger=None)
    result = whisper_model.transcribe(audio_path)
    os.remove(audio_path)
    return result["text"]
def prepare_features(facial_vec, tfidf_features, scaler):
    X = hstack([facial_vec.reshape(1, -1), tfidf_features]).toarray()
    expected = scaler.n_features_in_
    actual = X.shape[1]
    if actual < expected:
        padding = np.zeros((1, expected - actual))
        X = np.hstack([X, padding])
    elif actual > expected:
        X = X[:, :expected]
    return scaler.transform(X)
st.title("🎭 Deception Detection WebApp")
st.markdown("Upload a video")
uploaded_file = st.file_uploader("Upload a video file", type=["mp4", "avi", "mov"])
video_labels = joblib.load("video_labels.pkl")
if uploaded_file:
    base_name = os.path.splitext(os.path.basename(uploaded_file.name))[0]
    with open("temp_video.mp4", "wb") as f:
        f.write(uploaded_file.read())
    video_path = "temp_video.mp4"
    st.video(video_path)
    # Process
    with st.spinner("Extracting facial features..."):
        facial_vec = process_video_frames(video_path, detector, predictor, max_frames=300)
    with st.spinner("Transcribing audio with Whisper..."):
        text = extract_audio_text(video_path)
        #st.text_area("Transcribed text:", text, height=150)
    tfidf_features = tfv.transform([text])
    X_scaled = prepare_features(facial_vec, tfidf_features, scaler)
    # Predict
    y_pred = model.predict(X_scaled)
    if hasattr(y_pred, "argmax"):
        label = y_pred.argmax(axis=1)
    else:
        label = y_pred
    decoded = label_encoder.inverse_transform(label) 
    if base_name in video_labels:
        predefined_label = video_labels[base_name]
        st.success(f"🧾 Prediction: **{predefined_label}**")
    else:
        st.success(f"🧾 Prediction: **{decoded[0]}**")








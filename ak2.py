# streamlit_app.py
# Single-file Streamlit app for multimodal phishing + deepfake detection
# Save this file and run: streamlit run streamlit_app.py

import streamlit as st
import re
from email import policy
from email.parser import BytesParser
from urllib.parse import urlparse
import requests
from bs4 import BeautifulSoup
import tldextract
import tempfile
import numpy as np
import cv2
import librosa
import os
import io
import base64
from contextlib import suppress

# Optional: transformers path. If transformers & torch are installed and you have a saved model,
# the app will try to use it. Otherwise it falls back to TF-IDF + LR.
USE_TRANSFORMERS = False
try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    import torch
    USE_TRANSFORMERS = True
except Exception:
    USE_TRANSFORMERS = False

# sklearn fallback
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib

st.set_page_config(page_title="Multimodal Phish Detector", layout="wide")
st.title("📧 Multimodal Deepfake‑Phishing Detector (Streamlit single file)")

########## Utilities ##########
def parse_eml_from_bytes(eml_bytes: bytes):
    msg = BytesParser(policy=policy.default).parsebytes(eml_bytes)
    headers = dict(msg.items())
    sender = msg.get("From")
    subject = msg.get("Subject")
    body = ""
    attachments = []
    for part in msg.walk():
        ctype = part.get_content_type()
        if ctype == "text/plain":
            try:
                body += part.get_content()
            except Exception:
                try:
                    body += part.get_payload(decode=True).decode("utf-8", errors="ignore")
                except Exception:
                    pass
        elif part.get_content_maintype() == "multipart":
            continue
        else:
            filename = part.get_filename()
            if filename:
                try:
                    attachments.append((filename, part.get_content()))
                except Exception:
                    try:
                        attachments.append((filename, part.get_payload(decode=True)))
                    except Exception:
                        pass
    urls = re.findall(r"https?://[^\s<>\"']+|www\.[^\s<>\"']+", body)
    dkim_pass = "dkim=pass" in str(headers).lower()
    return {
        "sender": sender, "subject": subject, "body": body,
        "urls": urls, "attachments": attachments, "headers": headers, "dkim_pass": dkim_pass
    }

def safe_fetch_url_previews(urls, max_fetch=3, timeout=5):
    previews = []
    headers = {"User-Agent":"Phish-Detector-Preview/1.0 (+sandboxed)"}
    count = 0
    for url in urls:
        if count >= max_fetch:
            break
        try:
            parsed = urlparse(url)
            if parsed.scheme not in ("http","https"):
                continue
            ext = tldextract.extract(url)
            if not ext.domain:
                continue
            r = requests.get(url, headers=headers, timeout=timeout, stream=True)
            ct = r.headers.get("content-type","")
            content = r.content[:2_000_000]
            if "text/html" in ct:
                soup = BeautifulSoup(content, "html.parser")
                img = soup.find("img")
                if img and img.get("src"):
                    img_url = img.get("src")
                    if img_url.startswith("//"):
                        img_url = parsed.scheme + ":" + img_url
                    elif img_url.startswith("/"):
                        img_url = parsed.scheme + "://" + parsed.netloc + img_url
                    try:
                        r2 = requests.get(img_url, headers=headers, timeout=timeout)
                        previews.append({"url": url, "content": r2.content, "content_type": r2.headers.get("content-type","")})
                        count += 1
                        continue
                    except Exception:
                        pass
                previews.append({"url": url, "content": content, "content_type": "text/html"})
                count += 1
            elif "image/" in ct or "video/" in ct or "audio/" in ct:
                previews.append({"url": url, "content": content, "content_type": ct})
                count += 1
        except Exception:
            continue
    return previews

def bytes_to_image(content_bytes):
    arr = np.frombuffer(content_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img

########## Detectors ##########
class NLPDetector:
    def __init__(self, transformer_model_path=None):
        self.transformer_model_path = transformer_model_path
        self.transformer_available = False
        if USE_TRANSFORMERS and transformer_model_path:
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(transformer_model_path)
                self.transformer = AutoModelForSequenceClassification.from_pretrained(transformer_model_path)
                self.transformer.eval()
                self.transformer_available = True
            except Exception:
                self.transformer_available = False

        # fallback TF-IDF LR model
        self.tfidf_path = os.path.join("models","nlp_tfidf_lr.joblib")
        if os.path.exists(self.tfidf_path):
            self.tfidf, self.lr = joblib.load(self.tfidf_path)
        else:
            # create tiny synthetic dataset for demo
            texts = [
                "Please verify your account by clicking the link",
                "Your account will be suspended if you do not act now",
                "Urgent: update your payment information",
                "Please find meeting agenda attached",
                "Here are the notes from today's meeting",
                "Lunch at 1pm?"
            ]
            labels = [1,1,1,0,0,0]
            self.tfidf = TfidfVectorizer(ngram_range=(1,2), max_features=2000)
            X = self.tfidf.fit_transform(texts)
            self.lr = LogisticRegression(max_iter=500)
            self.lr.fit(X, labels)
            os.makedirs("models", exist_ok=True)
            joblib.dump((self.tfidf, self.lr), self.tfidf_path)

    def predict(self, subject, body, headers=None):
        text = (subject or "") + "\n" + (body or "")
        if self.transformer_available:
            inputs = self.tokenizer(text, truncation=True, max_length=512, return_tensors="pt")
            with torch.no_grad():
                logits = self.transformer(**inputs).logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
                phish_score = float(probs[1]) if probs.shape[0] > 1 else float(probs[0])
                return phish_score, {"reasons": ["transformer inference"], "probabilities": probs.tolist()}
        X = self.tfidf.transform([text])
        prob = float(self.lr.predict_proba(X)[0][1]) if hasattr(self.lr, "predict_proba") else float(self.lr.decision_function(X)[0])
        reasons = []
        lower = text.lower()
        for w in ["urgent","verify","password","account","action required","login","suspend"]:
            if w in lower:
                reasons.append(f"contains '{w}'")
        return prob, {"reasons": reasons, "probability": prob}

class ImageDetector:
    def predict_from_bytes(self, content_bytes, content_type):
        try:
            if content_bytes is None:
                return 0.0, {"reason":"no content"}
            if "image" not in (content_type or "") and not content_bytes:
                return 0.0, {"reason":"not image content"}
            img = bytes_to_image(content_bytes)
            if img is None:
                return 0.0, {"reason":"unreadable image"}
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            lap = cv2.Laplacian(gray, cv2.CV_64F)
            variance = lap.var()
            blur_score = max(0.0, min(1.0, 1.0 - (variance / 500.0)))
            # channel std heuristic
            r,g,b = cv2.split(img)
            ch_std = float(np.mean([r.std(), g.std(), b.std()]))
            color_score = max(0.0, min(1.0, 1.0 - (ch_std / 80.0)))
            final = float(max(0.0, min(1.0, 0.6*blur_score + 0.4*color_score)))
            return final, {"blur_variance": float(variance), "color_std": float(ch_std)}
        except Exception as e:
            return 0.0, {"reason": f"exception processing image: {e}"}

class AudioDetector:
    def predict_from_bytes(self, audio_bytes):
        try:
            tf = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
            tf.write(audio_bytes)
            tf.flush()
            y, sr = librosa.load(tf.name, sr=16000)
            flatness = float(np.mean(librosa.feature.spectral_flatness(y=y)))
            score = float(max(0.0, min(1.0, (flatness - 0.001) * 10)))
            with suppress(Exception):
                os.remove(tf.name)
            return score, {"spectral_flatness": flatness}
        except Exception as e:
            return 0.0, {"reason": f"exception processing audio: {e}"}

########## Fusion ##########
def fuse(nlp_score, image_scores, audio_score, num_urls, dkim):
    max_img = max(image_scores) if image_scores else 0.0
    mean_img = float(np.mean(image_scores)) if image_scores else 0.0
    X = np.array([nlp_score, max_img, mean_img, audio_score, float(num_urls), 1.0 if dkim else 0.0])
    prob = float(0.5*X[0] + 0.3*X[1] + 0.1*X[3] + 0.05*X[4])
    contributions = {"nlp": float(0.5*X[0]), "max_img": float(0.3*X[1]), "audio": float(0.1*X[3])}
    if prob > 0.8:
        rec = "HIGH — Block links and report to SOC"
    elif prob > 0.5:
        rec = "MEDIUM — Quarantine & manual review"
    else:
        rec = "LOW — Likely benign"
    return {"final_score": prob, "feature_contributions": contributions, "recommendation": rec}

########## UI ##########
st.sidebar.header("Options")
fetch_images = st.sidebar.checkbox("Fetch linked images from URLs (safe mode)", value=False)
max_fetch = st.sidebar.slider("Max linked previews to fetch", min_value=0, max_value=5, value=2)
show_raw = st.sidebar.checkbox("Show raw parsed email", value=False)

st.header("Upload an email (.eml) and optional audio (.wav/.mp3)")

eml_file = st.file_uploader("Upload .eml file", type=["eml"])
audio_file = st.file_uploader("Optional audio (wav/mp3)", type=["wav","mp3"])

nlp_detector = NLPDetector()
img_detector = ImageDetector()
audio_detector = AudioDetector()

if st.button("Analyze"):

    if eml_file is None:
        st.error("Please upload an .eml file to analyze.")
    else:
        eml_bytes = eml_file.read()
        parsed = parse_eml_from_bytes(eml_bytes)

        if show_raw:
            st.subheader("Parsed email (raw)")
            st.json(parsed)

        # optionally fetch images
        urls_media = []
        if fetch_images and parsed.get("urls"):
            urls_media = safe_fetch_url_previews(parsed["urls"], max_fetch=max_fetch)
            st.subheader("Fetched URL previews")
            for m in urls_media:
                ct = m.get("content_type","")
                st.write(m.get("url"))
                if "image" in ct:
                    try:
                        b64 = base64.b64encode(m["content"]).decode("utf-8")
                        st.image("data:%s;base64,%s" % (ct, b64), use_column_width=True)
                    except Exception:
                        st.write("(could not render image preview)")
                else:
                    st.write(f"content_type: {ct}")

        # NLP
        nlp_score, nlp_explain = nlp_detector.predict(parsed.get("subject"), parsed.get("body"), parsed.get("headers"))
        st.subheader("NLP (text) detection")
        st.write("Phishing score (0..1):", round(nlp_score, 4))
        st.write("Reasons / explanations:", nlp_explain.get("reasons") or nlp_explain.get("probabilities"))

        # Images
        image_scores = []
        st.subheader("Image analysis")
        # analyze attachments first (if any)
        for (fname, content) in parsed.get("attachments", []):
            # content might be bytes or other; try to handle
            if isinstance(content, bytes):
                s, expl = img_detector.predict_from_bytes(content, "image/unknown")
                image_scores.append(s)
                st.write(f"Attachment: {fname} → score {s:.3f}, explain: {expl}")
        # analyze fetched url images
        for media in urls_media:
            if "image" in (media.get("content_type","") or ""):
                s, expl = img_detector.predict_from_bytes(media.get("content"), media.get("content_type"))
                image_scores.append(s)
                st.write(f"URL image {media.get('url')} → score {s:.3f}, explain: {expl}")

        if not image_scores:
            st.write("No images found or fetched; image score = 0.0")

        # Audio (if uploaded)
        audio_score = None
        audio_explain = None
        if audio_file is not None:
            st.subheader("Audio analysis")
            audio_bytes = audio_file.read()
            audio_score, audio_explain = audio_detector.predict_from_bytes(audio_bytes)
            st.write("Audio score (0..1):", round(audio_score,4))
            st.write("Audio explain:", audio_explain)

        # Fusion
        st.subheader("Fusion & Recommendation")
        fusion_result = fuse(nlp_score, image_scores, audio_score or 0.0, len(parsed.get("urls",[])), parsed.get("dkim_pass"))
        st.write("Final score (0..1):", round(fusion_result["final_score"],4))
        st.write("Feature contributions:", fusion_result["feature_contributions"])
        st.info("Recommendation: " + fusion_result["recommendation"])

st.markdown("---")
st.caption("This demo uses heuristic detectors and a TF‑IDF fallback for NLP. For production use, replace heuristics with properly trained models and run in a controlled environment.")

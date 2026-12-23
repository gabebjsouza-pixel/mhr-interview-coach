import os
import subprocess
import tempfile
import time
import numpy as np
import librosa
import whisper
from fastapi import FastAPI, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from google import genai
from google.genai import errors

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

print("Loading Whisper 'tiny' model...")
whisper_model = whisper.load_model("tiny")
client = genai.Client()
print("Ready!")


def generate_with_retry(
    client,
    contents,
    models=("gemini-3.5-flash-lite", "gemini-3.5-flash"),
):
    last_err = None
    for m in models:
        for _ in range(2):
            try:
                return client.models.generate_content(model=m, contents=contents)
            except errors.ServerError as e:
                last_err = e
                if e.code == 503:
                    time.sleep(2)
                    continue
                raise
    raise last_err


def analyze_acoustics(file_path: str) -> dict:
    y, sr = librosa.load(file_path, sr=16000)
    duration_sec = librosa.get_duration(y=y, sr=sr)

    rms = librosa.feature.rms(y=y)[0]
    db = librosa.amplitude_to_db(rms, ref=np.max)
    avg_db = float(np.mean(db))
    db_variance = float(np.std(db))

    non_silent = librosa.effects.split(y, top_db=35)
    pauses = []
    for i in range(1, len(non_silent)):
        gap_sec = (non_silent[i][0] - non_silent[i - 1][1]) / sr
        if gap_sec >= 0.6:
            pauses.append(round(float(gap_sec), 2))

    f0 = librosa.yin(y, fmin=80, fmax=400, sr=sr)
    f0 = f0[(f0 > 85) & (f0 < 395)]
    pitch_std_hz = float(np.std(f0)) if len(f0) > 0 else 0.0

    return {
        "duration_sec": round(duration_sec, 1),
        "avg_volume_db": round(avg_db, 1),
        "volume_dynamic_range_db": round(db_variance, 1),
        "long_pause_count": len(pauses),
        "longest_pause_sec": max(pauses) if pauses else 0.0,
        "pitch_variation_hz": round(pitch_std_hz, 1),
    }


@app.get("/")
def serve_home():
    return FileResponse("index.html")


@app.get("/hr coding.jpeg")
def serve_header():
    return FileResponse("hr coding.jpeg")


@app.post("/evaluate")
async def evaluate_answer(
    audio: UploadFile,
    company: str = Form(...),
    question: str = Form(...),
    passcode: str = Form(""),
):
    expected_passcode = os.getenv("CLASS_PASSCODE", "")
    if expected_passcode and passcode.strip() != expected_passcode:
        raise HTTPException(status_code=401, detail="Invalid class passcode.")

    suffix = os.path.splitext(audio.filename or "audio.webm")[1] or ".webm"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await audio.read())
        temp_path = tmp.name

    wav_path = temp_path + ".wav"
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", temp_path, "-ar", "16000", "-ac", "1", wav_path],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        acoustics = analyze_acoustics(wav_path)
        result = whisper_model.transcribe(wav_path, fp16=False)
        transcript = result["text"].strip()
        words = transcript.split()
        wpm = round((len(words) / max(acoustics["duration_sec"], 1)) * 60)

        single_fillers = ["um", "uh", "like", "basically", "actually"]
        lower_words = [w.strip(".,?!").lower() for w in words]
        filler_count = sum(lower_words.count(f) for f in single_fillers)

        metrics = {
            **acoustics,
            "word_count": len(words),
            "wpm": wpm,
            "filler_count": filler_count,
            "filler_per_100_words": round((filler_count / max(len(words), 1)) * 100, 1),
        }

        prompt = f"""
You are a Senior HR Talent Acquisition Partner coaching a Masters of Human Resources (MHR) student for a Summer HR Internship at {company}.

Interview Question: {question}
Student Transcript: {transcript}
Measured Vocal Metrics (from raw audio): {metrics}

Provide a candid, measurable scorecard with NO grade inflation:
1. Overall Weighted Score (0-100) and Readiness Band (Strong Finalist Signal 85-100 | Competitive 70-84 | Not Ready <70)
2. Competency Breakdown table (STAR & Ownership 25%, HR Judgment 25%, Evidence/Metrics 20%, Company Alignment 15%, Vocal Delivery 15%)
3. Vocal & Delivery Coaching (explicitly reference their WPM vs 130-160 target, filler density vs <2 per 100 target, pauses, and pitch variation)
4. Top 2-3 Skeptical Hiring Manager Doubts
5. Upgraded Rewrite using ONLY facts the student provided (use [brackets] instead of inventing metrics).
"""
        response = generate_with_retry(client, prompt)
        return {
            "metrics": metrics,
            "transcript": transcript,
            "evaluation": response.text,
        }
    finally:
        for path in (temp_path, wav_path):
            if os.path.exists(path):
                os.remove(path)

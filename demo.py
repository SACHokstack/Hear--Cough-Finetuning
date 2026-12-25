"""Score one cough recording for TB risk.

Usage: python demo.py path/to/cough.wav

Research demo only, not a medical device.
"""
import argparse
from functools import lru_cache

import joblib
import librosa
import numpy as np
from huggingface_hub import hf_hub_download, snapshot_download

SAMPLE_RATE = 16000
CLIP_SAMPLES = 32000  # HeAR takes 2-second clips at 16 kHz


@lru_cache(maxsize=1)
def load_hear():
    """Download Google's HeAR (once) and return its serving signature."""
    import tensorflow as tf

    path = snapshot_download("google/hear", allow_patterns=["*.pb", "variables/*"],
                             ignore_patterns=["event_detector/*"])
    model = tf.saved_model.load(path)
    # Keep a reference to the model: the signature alone does not keep it alive.
    return model, model.signatures["serving_default"]


@lru_cache(maxsize=1)
def load_heads():
    """Download the two trained classifiers and their scalers (once)."""
    return joblib.load(hf_hub_download("sach3v/Domain_aware_dual_head_HEar",
                                       "hear_tb_prize_domain_aware.joblib"))


def get_hear_embedding(y):
    """Return the HeAR embedding, shape (1, 512), prepared as in training."""
    if len(y) == 0:
        raise ValueError("The audio file is empty.")
    y = np.tile(y, int(np.ceil(CLIP_SAMPLES / len(y))))[:CLIP_SAMPLES]
    _, embed = load_hear()
    return embed(x=np.expand_dims(y.astype(np.float32), 0))["output_0"].numpy()


def predict_cough(audio_file):
    y, _ = librosa.load(audio_file, sr=SAMPLE_RATE)
    emb = get_hear_embedding(y)
    heads = load_heads()
    p_passive = heads["model_p"].predict_proba(heads["scaler_p"].transform(emb))[0, 1]
    p_forced = heads["model_f"].predict_proba(heads["scaler_f"].transform(emb))[0, 1]
    return float((p_passive + p_forced) / 2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score one cough recording for TB risk.")
    parser.add_argument("audio_file", help="path to a cough recording, e.g. cough.wav")
    print(f"TB risk score: {predict_cough(parser.parse_args().audio_file):.3f}")

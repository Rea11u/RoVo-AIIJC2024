import numpy as np
import librosa
import noisereduce as nr
import soundfile as sf
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

# Ð¤ÑƒÐ½ÐºÑ†Ð¸Ñ Ð´Ð»Ñ ÑƒÐ»ÑƒÑ‡ÑˆÐµÐ½Ð¸Ñ ÐºÐ°Ñ‡ÐµÑÑ‚Ð²Ð° Ð°ÑƒÐ´Ð¸Ð¾
def improve_audio_quality(y, sr):
    # ÐÐ¾Ñ€Ð¼Ð°Ð»Ð¸Ð·Ð°Ñ†Ð¸Ñ Ð³Ñ€Ð¾Ð¼ÐºÐ¾ÑÑ‚Ð¸
    y = librosa.util.normalize(y)
    
    # ÐŸÐ¾Ð´Ð°Ð²Ð»ÐµÐ½Ð¸Ðµ ÑˆÑƒÐ¼Ð° Ñ Ð¿Ð¾Ð¼Ð¾Ñ‰ÑŒÑŽ noisereduce
    y_denoised = nr.reduce_noise(y=y, sr=sr)
    
    return y_denoised

# ÐŸÑ€Ð¸Ð¼ÐµÑ€ Ð¸ÑÐ¿Ð¾Ð»ÑŒÐ·Ð¾Ð²Ð°Ð½Ð¸Ñ Ñ„ÑƒÐ½ÐºÑ†Ð¸Ð¸
if __name__ == "__main__":
    # Ð—Ð°Ð³Ñ€ÑƒÐ·ÐºÐ° Ñ‚ÐµÑÑ‚Ð¾Ð²Ð¾Ð³Ð¾ Ð°ÑƒÐ´Ð¸Ð¾
    audio_path = BASE_DIR / 'Datasets' / 'ForTraining' / 'train' / '0a8aa1f4-c930-402c-be33-5fe04e1181e2.mp3'
    y, sr = librosa.load(audio_path, sr=None)
    
    # Ð£Ð»ÑƒÑ‡ÑˆÐµÐ½Ð¸Ðµ ÐºÐ°Ñ‡ÐµÑÑ‚Ð²Ð° Ð°ÑƒÐ´Ð¸Ð¾
    y_improved = improve_audio_quality(y, sr)
    
    # Ð¡Ð¾Ñ…Ñ€Ð°Ð½ÐµÐ½Ð¸Ðµ ÑƒÐ»ÑƒÑ‡ÑˆÐµÐ½Ð½Ð¾Ð³Ð¾ Ð°ÑƒÐ´Ð¸Ð¾
    sf.write('test_audio_improved.wav', y_improved, sr)

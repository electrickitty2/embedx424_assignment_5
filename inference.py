# inferance.py - Wake-word inference on the Arduino Nicla Vision (OpenMV / MicroPython)
# ---------------------------------------------------------------------------------
# Runs the float32 SVDF model trained in assignment_5.ipynb.
#
# The on-device pipeline MUST match the training front-end (Stage 2 of the
# notebook), otherwise the model receives features it was never trained on:
#
#     16 kHz mono mic  ->  1 s clip  ->  49 x 10 MFCC  ->  SVDF model  ->  "stop" / "not"
#
# Copy BOTH files to the board's flash (drag-and-drop in OpenMV IDE):
#     - inferance.py
#     - wake_word_svdf_float32.tflite
#
# NOTE: the exact `audio` / `ml` calls vary slightly between OpenMV firmware
# versions. The 3 spots that may need a tweak for your firmware are flagged
# with  # >> FIRMWARE.
# ---------------------------------------------------------------------------------

import time
import math
import audio
from ulab import numpy as np
from ml import Model                      # >> FIRMWARE: older firmware uses `import tf`

from machine import LED

# ---- Constants: these MUST equal the training values (assignment_5.ipynb) -------
SAMPLE_RATE  = 16000
CLIP_SAMPLES = 16000          # 1 second
FRAME_LENGTH = 480            # 30 ms window
FRAME_STEP   = 320            # 20 ms stride
FFT_LENGTH   = 512
NUM_MEL_BINS = 40
NUM_MFCC     = 10
LOWER_HZ     = 20.0
UPPER_HZ     = 7600.0
NUM_FRAMES   = 1 + (CLIP_SAMPLES - FRAME_LENGTH) // FRAME_STEP   # -> 49

WAKE_WORD  = "stop"           # label 1 in training; label 0 = everything else
THRESHOLD  = 0.5              # raise toward 1.0 for fewer false triggers

# ---- Pick which model to run ----------------------------------------------------
# "float32" -> feed/read plain floats
# "int8"    -> the script quantizes the input and dequantizes the output for you
USE_MODEL = "float32"            # <-- change to "float32" or "int8"

_MODEL_FILES = {
    "float32": "wake_word_svdf_float32.tflite",
    "int8":    "wake_word_svdf_int8.tflite",
}
MODEL_PATH = _MODEL_FILES[USE_MODEL]
USE_INT8   = (USE_MODEL == "int8")

led_red   = LED("LED_RED")
led_green = LED("LED_GREEN")
led_blue  = LED("LED_BLUE")

def all_leds_off():
    led_red.off()
    led_green.off()
    led_blue.off()


# =================================================================================
# Feature extraction: reproduce tf.signal MFCC (mel filterbank + orthonormal DCT-II)
# =================================================================================
def _hz_to_mel(hz):
    # matches tf.signal: 1127 * ln(1 + hz/700)
    return 1127.0 * math.log(1.0 + hz / 700.0)


def _build_mel_matrix():
    # (FFT_LENGTH//2+1, NUM_MEL_BINS) == (257, 40); DC bin (row 0) stays zero, as in TF
    n_bins = FFT_LENGTH // 2 + 1
    nyq = SAMPLE_RATE / 2.0
    bin_mel = [_hz_to_mel(i * nyq / (n_bins - 1)) for i in range(n_bins)]
    lo, hi = _hz_to_mel(LOWER_HZ), _hz_to_mel(UPPER_HZ)
    edges = [lo + (hi - lo) * k / (NUM_MEL_BINS + 1) for k in range(NUM_MEL_BINS + 2)]
    M = np.zeros((n_bins, NUM_MEL_BINS))
    for j in range(NUM_MEL_BINS):
        low_e, ctr_e, up_e = edges[j], edges[j + 1], edges[j + 2]
        for i in range(1, n_bins):                 # skip DC bin i=0
            ls = (bin_mel[i] - low_e) / (ctr_e - low_e)
            us = (up_e - bin_mel[i]) / (up_e - ctr_e)
            w = ls if ls < us else us
            if w > 0.0:
                M[i, j] = w
    return M


def _build_dct_matrix():
    # (NUM_MFCC, NUM_MEL_BINS) orthonormal DCT-II, matching mfccs_from_log_mel_spectrograms
    N = NUM_MEL_BINS
    D = np.zeros((NUM_MFCC, N))
    for k in range(NUM_MFCC):
        scale = math.sqrt(1.0 / N) if k == 0 else math.sqrt(2.0 / N)
        for n in range(N):
            D[k, n] = scale * math.cos(math.pi * k * (2 * n + 1) / (2.0 * N))
    return D


def _build_hann(n):
    # periodic Hann window (tf.signal.stft default)
    return np.array([0.5 - 0.5 * math.cos(2.0 * math.pi * i / n) for i in range(n)])


# Precompute once at startup (these are the expensive parts).
MEL_MATRIX = _build_mel_matrix()
DCT_MATRIX = _build_dct_matrix()
HANN       = _build_hann(FRAME_LENGTH)
_HALF      = FFT_LENGTH // 2 + 1


def compute_mfcc(signal):
    # signal: ulab float32 array of length CLIP_SAMPLES, values in [-1, 1]
    # returns ulab array shaped (1, NUM_FRAMES, NUM_MFCC) ready for the model
    flat = np.zeros(NUM_FRAMES * NUM_MFCC)
    for t in range(NUM_FRAMES):
        start = t * FRAME_STEP
        frame = signal[start:start + FRAME_LENGTH] * HANN
        padded = np.zeros(FFT_LENGTH)
        padded[:FRAME_LENGTH] = frame
        re, im = np.fft.fft(padded)                     # ulab returns (real, imag)
        mag = np.sqrt(re * re + im * im)[:_HALF]         # (257,) magnitude spectrum
        mel = np.dot(mag, MEL_MATRIX)                    # (40,)
        log_mel = np.log(mel + 1e-6)
        flat[t * NUM_MFCC:(t + 1) * NUM_MFCC] = np.dot(DCT_MATRIX, log_mel)  # (10,)
    return flat.reshape((1, NUM_FRAMES, NUM_MFCC))


# =================================================================================
# Audio capture: stream the mic into a 1-second buffer
# =================================================================================
_buf   = np.zeros(CLIP_SAMPLES)
_pos   = 0
_ready = False


def _pcm_to_float(pcm):
    # int16 PCM -> float32 in [-1, 1]  (matches tf.audio.decode_wav)
    if isinstance(pcm, (bytes, bytearray)):
        a = np.frombuffer(pcm, dtype=np.int16)
    else:
        a = pcm                                          # newer firmware: ulab array
    return np.array(a, dtype=np.float) / 32768.0         # ulab float dtype is `float`


def audio_callback(pcm):
    # >> FIRMWARE: called with each mic chunk; type is bytearray or a ulab int16 array
    global _pos, _ready
    if _ready:
        return                                           # wait for main loop to consume
    samples = _pcm_to_float(pcm)
    space = CLIP_SAMPLES - _pos
    take = len(samples) if len(samples) < space else space
    _buf[_pos:_pos + take] = samples[:take]
    _pos += take
    if _pos >= CLIP_SAMPLES:
        _ready = True


def _reset_buffer():
    global _pos, _ready
    _pos = 0
    _ready = False


# Optional: green LED blink on detection (degrades gracefully if unavailable)
try:
    import pyb
    _led = pyb.LED(2)
except Exception:
    _led = None


def _signal_detection():
    if _led is not None:
        _led.on()
        time.sleep_ms(200)
        _led.off()


# =================================================================================
# int8 <-> float helpers (used only when USE_MODEL == "int8")
# =================================================================================
def _io_quant(model, which):
    # returns (scale, zero_point) for the first input/output; defaults (1.0, 0).
    # The values are baked into the .tflite by the int8 converter (notebook Stage 5).
    s = getattr(model, which + "_scale", None)
    z = getattr(model, which + "_zero_point", None)

    def first(v, d):
        if v is None:
            return d
        try:
            return v[0]                     # OpenMV returns a list (one per tensor)
        except (TypeError, IndexError):
            return v
    return (first(s, 1.0), first(z, 0))


def _quantize_input(feats, q):
    # float MFCC -> int8:  q = round(x / scale + zero_point), clipped to [-128, 127]
    scale, zp = q
    v = np.floor(feats / scale + zp + 0.5)
    v = np.clip(v, -128, 127)
    return np.array(v, dtype=np.int8)


def _dequant_output(out_tensor, q):
    # int8 logits -> float probabilities:  x = (q - zero_point) * scale
    scale, zp = q
    v = np.array(out_tensor.flatten(), dtype=np.float)   # ulab float dtype is `float`
    return list((v - zp) * scale)


# =================================================================================
# Main
# =================================================================================
def main():
    model = Model(MODEL_PATH)                            # >> FIRMWARE: older = tf.load(MODEL_PATH)
    q_in  = _io_quant(model, "input")  if USE_INT8 else None
    q_out = _io_quant(model, "output") if USE_INT8 else None
    print("Loaded %s model: %s" % (USE_MODEL, MODEL_PATH))

    # >> FIRMWARE: gain_db / highpass are tuning knobs; defaults are usually fine
    audio.init(channels=1, frequency=SAMPLE_RATE, gain_db=24, highpass=0.9883)
    audio.start_streaming(audio_callback)

    print("Listening for the wake word '%s' ... (Ctrl-C to stop)" % WAKE_WORD)
    try:
        while True:
            if _ready:
                feats = compute_mfcc(_buf)
                if USE_INT8:
                    x = _quantize_input(feats, q_in)
                    out = model.predict([x])
                    probs = _dequant_output(out[0], q_out)   # -> [p(not), p(wake)]
                else:
                    out = model.predict([feats])
                    probs = list(out[0].flatten())           # [p(not), p(wake)]
                p_wake = probs[1]
                if p_wake >= THRESHOLD:
                    print("  >> '%s' DETECTED   p=%.2f" % (WAKE_WORD, p_wake))
                    _signal_detection()
                else:
                    print("     ... p=%.2f" % p_wake)
                _reset_buffer()                          # start the next 1 s window
            time.sleep_ms(10)
    finally:
        audio.stop_streaming()


if __name__ == "__main__":
    main()

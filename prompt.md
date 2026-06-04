# Prompt — Create `assignment_5.ipynb` from `nn_audio_teaching_notebook.ipynb`

## Goal

Produce `assignment_5.ipynb` for EMBDx424 Assignment 5. Start from the existing
teaching notebook `nn_audio_teaching_notebook.ipynb` and turn it into a complete,
runnable assignment that **builds and trains a real SVDF wake-word detector** and
exports it for the Arduino Nicla Vision (OpenMV / TFLite-Micro).

## Rules

1. **Keep the teaching notebook 100% intact.** Copy all 15 existing cells of
   `nn_audio_teaching_notebook.ipynb` verbatim, in order, as the head of the new
   notebook. Do not edit, reorder, or delete any of them. They cover: Step 0 (audio
   as MFCC/spectrogram, simulated data), Step 1 (`single_fc`), Step 2 (CNN), Step 3
   (SVDF — diagram only), Step 4 (RNN/LSTM), and the Final Comparison.
2. **Append a new assignment section** of exactly 10 cells after the last existing
   cell. The teaching notebook only *describes* SVDF with a diagram and trains on
   fake `randn` data; this new section builds the real thing end-to-end on real audio.
3. Output a valid Jupyter notebook (nbformat 4). Cells must run top-to-bottom on
   Google Colab in ~1–2 minutes. Assume TensorFlow/Keras 3 is available in Colab.
4. The MFCC front-end defined here is the **contract** with the on-device
   `inference.py`: frame_length=480, frame_step=320, fft_length=512, 40 mel bins,
   10 MFCCs, 20–7600 Hz, 16 kHz → 49×10 features. Do not change these numbers; the
   microcontroller code reproduces them exactly.

## The 10 appended cells (in order)

### Cell A — markdown: assignment intro
Title `# 🎤 ASSIGNMENT — Build & Train a REAL SVDF Wake-Word Model`. Explain that
everything above used fake `randn` data and the SVDF was only a diagram, and that we
now build it for real. Include a stage table:

| Stage | What we do |
|-------|-----------|
| 1 | Download **real** audio — Google *Mini Speech Commands* |
| 2 | Convert audio → **MFCC** features (`49 × 10`) |
| 3 | Define a **real, trainable SVDF layer** (Keras has none built in) |
| 4 | **Train** the wake-word detector |
| 5 | **Quantize → int8 TFLite** for the microcontroller |
| 6 | Test + notes to **deploy** on the Nicla Vision |

Frame it as **"`stop`" vs. "not-stop"**, controlled by a `WAKE_WORD` variable. Note
that it trains in ~1–2 min on Colab.

### Cell B — code: Stage 1, download real audio
- `import tensorflow as tf`, `numpy as np`, `pathlib, glob, random`.
- Download via `tf.keras.utils.get_file('mini_speech_commands.zip',
  origin='http://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip',
  extract=True, cache_dir='.', cache_subdir='data')`.
- **Important Keras-3 gotcha:** newer Keras unpacks `extract=True` into a nested
  `<name>_extracted/` folder, so do **not** hardcode the path. Define
  `find_dataset_dir(root='data')` that uses `pathlib.Path(root).rglob('mini_speech_commands')`
  and returns the dir whose sub-folders actually contain `*/*.wav` files; raise
  `FileNotFoundError` if none found. Set `DATA_DIR = find_dataset_dir()`.
- List word folders with `tf.io.gfile.listdir`, filter out `README.md`/`.DS_Store`.
- `WAKE_WORD = 'stop'` with an `assert WAKE_WORD in commands`.

### Cell C — code: Stage 2, audio → MFCC + balanced dataset
- `SAMPLE_RATE = 16000`.
- `decode_audio(path)`: `tf.audio.decode_wav(... desired_channels=1,
  desired_samples=SAMPLE_RATE)` then squeeze to `(16000,)`.
- `get_mfcc(waveform)`: `tf.signal.stft(frame_length=480, frame_step=320,
  fft_length=512)` → `tf.abs` → `tf.signal.linear_to_mel_weight_matrix(num_mel_bins=40,
  num_spectrogram_bins=stft.shape[-1], sample_rate=SAMPLE_RATE, lower_edge_hertz=20.0,
  upper_edge_hertz=7600.0)` → `tf.tensordot` → `log(mel + 1e-6)` →
  `tf.signal.mfccs_from_log_mel_spectrograms(...)[..., :10]`. Returns `(49, 10)`.
- Build a **balanced binary** set: all `WAKE_WORD` clips are positive (label 1); draw
  an equal number of negatives from every other word (`random.seed(0)` then shuffle).
- Stack MFCCs into `X` (`float32`, expect `(2000, 49, 10)`), labels `y`.
- Shuffle with `np.random.RandomState(0)` and do an **80/20 train/val split**
  (`X_train,y_train` / `X_val,y_val`).

### Cell D — markdown: explain the SVDF layer
Explain that SVDF factors the weights into two cheap pieces: `W_feature` (≈ α,
feature/frequency projection) and `W_time` (≈ β, temporal filter over a FIFO memory of
the last `memory_size` frames), approximating a full dense layer at low rank
(`W ≈ α × β`). State that the temporal memory is implemented as a **causal depthwise
conv over time** (= FIFO buffer + learned time filter). Include the ASCII diagram of
frame → `[W_feature]` → FIFO memory → `[W_time]` → output.

### Cell E — code: Stage 3, the trainable SVDF layer
Define `class SVDF(tf.keras.layers.Layer)`:
- `__init__(self, units, memory_size, rank=1, activation='relu', **kwargs)`; store
  `units, memory_size, rank`, `num_filters = units*rank`, resolve activation.
- `build`: add weights `W_feature` `(feat, num_filters)` glorot, `W_time`
  `(memory_size, num_filters)` glorot, `bias` `(units,)` zeros.
- `call(inputs)` with `inputs (batch, time, feat)`:
  - `proj = matmul(inputs, W_feature)` → `(b, t, num_filters)`.
  - Implement causal temporal memory as a depthwise conv: expand to `(b,t,1,nf)`,
    causal-pad time by `memory_size-1` on the left, reshape `W_time` to
    `(memory_size,1,num_filters,1)` kernel, `tf.nn.depthwise_conv2d(... padding='VALID')`,
    squeeze.
  - If `rank > 1`, reshape to `(-1, t, units, rank)` and `reduce_sum` over the last axis.
  - Return `activation(conv + bias)` → `(batch, time, units)`.
- `get_config` serializing `units, memory_size, rank, activation` (so the layer can be
  saved/loaded).

### Cell F — code: Stage 4, build + train
- `TIME_STEPS, FREQ_BINS = X_train.shape[1], X_train.shape[2]` (49, 10).
- `tf.keras.Sequential`: `Input((TIME_STEPS, FREQ_BINS))` → `SVDF(64, memory_size=8,
  rank=1)` → `SVDF(64, memory_size=8, rank=1)` → `GlobalAveragePooling1D()` →
  `Dense(2, activation='softmax')`.
- Compile `adam` / `sparse_categorical_crossentropy` / `['accuracy']`, `model.summary()`.
- `model.fit(... epochs=20, batch_size=64, validation_data=(X_val,y_val), verbose=2)`,
  keep `history`.

### Cell G — code: evaluate
- Print validation accuracy from `model.evaluate`.
- Plot train vs. val accuracy across epochs with matplotlib.
- Compute and print a 2×2 confusion matrix (tp/fp/tn/fn) on the validation set,
  labelled with `WAKE_WORD` vs. `not`.

### Cell H — markdown: export float32 vs int8
Explain we export **two** TFLite models for comparison: float32 (larger, matches Keras
exactly, simplest to run) vs int8 (~4× smaller, fast integer math, TFLite-Micro
friendly, small accuracy drop). Note that `representative_dataset` feeds real samples so
the int8 converter can calibrate scales. Use a small pros/cons table.

### Cell I — code: Stage 5, export BOTH models
- **float32:** `tf.lite.TFLiteConverter.from_keras_model(model).convert()` → write
  `wake_word_svdf_float32.tflite`.
- **int8:** new converter with `optimizations=[tf.lite.Optimize.DEFAULT]`, a
  `representative_dataset()` generator yielding `[X_train[i:i+1]]` for ~300 samples,
  `target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS_INT8]`,
  `inference_input_type=tf.int8`, `inference_output_type=tf.int8`; convert → write
  `wake_word_svdf_int8.tflite`.
- Print both file sizes in KB.

### Cell J — code: compare + test + deploy note
- `tflite_accuracy(tflite_model)`: build an `Interpreter`, detect int8 vs float32 from
  the input dtype, quantize the input with the tensor's `quantization` `(scale, zero_point)`
  when int8 (`round(x/s+zp)` clipped to `[-128,127]`), run over `X_val`, return accuracy.
- Print float32 and int8 TFLite validation accuracy side by side.
- Run the float32 interpreter on ~5 validation clips and print predicted vs. true label.
- End with a comment/print explaining that to deploy on the Nicla Vision you convert
  **one** of the `.tflite` files to a C byte array with
  `xxd -i wake_word_svdf_float32.tflite > model_data.cc` (or the int8 file), and that the
  companion `inference.py` reproduces this exact MFCC front-end on-device.

## Acceptance checks

- New notebook = the 15 original teaching cells **unchanged**, followed by the 10 cells
  above (25 cells total).
- `X.shape == (2000, 49, 10)`; model input is `(49, 10)`; final layer `Dense(2, softmax)`.
- Running Stage 5 produces `wake_word_svdf_float32.tflite` and
  `wake_word_svdf_int8.tflite` in the working directory.
- All MFCC constants match the on-device `inference.py` contract listed under **Rules #4**.

# Absolutist Keyword Spotting on a Microcontroller

Real-time, on-device keyword spotting on an **Arduino Nano 33 BLE Sense**. The board listens through its built-in microphone and detects five "absolutist" words: **never, none, all, must, only**. Absolutist language is a known marker in mental-health research. This project builds the kind of low-power, always-listening sensing component a wearable monitor would need. It does not diagnose anything.

Everything from microphone to prediction runs on the microcontroller. A laptop app only displays and logs what the board detects.

## Results

| | |
|---|---|
| Dataset | 10,962 one-second clips, 7 classes |
| Model | 2-layer CNN, 43,255 parameters, **47.7 KB** after int8 quantization |
| Offline test accuracy (float / int8) | **92.8% / 92.2%** (692 held-out clips) |
| Offline accuracy on a new speaker (my voice) | 54.8% |
| Real-time accuracy on the board | **48%** (12/25 prompted words) |
| On-device speed | ~4 inferences per second |

The interesting result is the gap between 92.8% offline and 48% on the board. The offline accuracy on a speaker the model barely saw (54.8%) predicted the real-time result much better than the overall test accuracy did. Most of the loss comes from the new speaker, with more from the different microphone and room, and from each word being seen by only a few inference windows. See [What I learned](#what-i-learned).

## How it works

```
mic (16 kHz PDM) ─► micro frontend: 49×40 spectrogram ─► int8 CNN (TFLite Micro)
   (30 ms window, 20 ms step, noise reduction, PCAN, log)          │
                                                                   ▼
             laptop app ◄── USB serial "DETECT,word,score,ms" ◄── command recognizer
             (live log / accuracy test)                           (score averaging, threshold, suppression)
                                                                   │
                                                                   ▼
                                                  RGB LED: green = keyword, blue = other speech
```

**Model.** Input 49×40 spectrogram → Conv2D (16 filters, 10×8, stride 2) → Dropout 0.3 → Conv2D (32 filters, 5×5, stride 2) → Dropout 0.3 → Dense softmax over 7 classes: `silence, unknown, never, none, all, must, only`. It was selected from 5 variants: 1 vs 2 conv layers, filter counts and dropout rates. Validation accuracy went from 84.2% for the baseline to 93.4%.

**Features match the device.** Training uses TensorFlow's `audio_microfrontend`, the same C code the Arduino runs, so training and on-device spectrograms are identical.

## Engineering problems worth knowing about

- **The frontend state didn't match.** On the board the frontend runs continuously, so its noise-reduction and gain-control state has already adapted to the room when a word arrives. In training, each clip started the frontend from zero. I found this by compiling the TFLite Micro code on a PC and streaming test audio through it. The fix was to prepend 1.5 s of real background noise at the clip's noise level to every training clip, and keep only the last 49 frames.
- **At first the board detected nothing.** The micro_speech recognizer averages scores over a window and needs a minimum number of results. The board runs only ~4 inferences/s, so the default 1000 ms window at threshold 200 caught almost nothing, and a 500 ms window with a minimum count of 3 never fired. Re-simulating at the measured rate gave the final settings: **400 ms window, minimum 2 results, threshold 180/255, 1500 ms suppression**.
- **Threshold tuning.** Lowering the threshold to 150 reduced misses but over-predicted "only", so accuracy dropped from 48% to 40%. I kept 180.
- **New-speaker gap.** My own clips scored 51.6% while the overall test set scored ~91%. Oversampling my clips 9× with volume augmentation did not change that (still 51.6%), so I dropped it. With only ~2% of the training data from my voice, closing this gap needs more speakers, not more copies.

Real-time confusion at the final settings:

| said \ board | never | none | all | must | only | missed |
|---|---|---|---|---|---|---|
| never | **1** | | | 3 | | 1 |
| none | | **4** | | | | 1 |
| all | | | **3** | | | 2 |
| must | | | | **1** | | 4 |
| only | | | 1 | | **3** | 1 |

## Repository layout

```
arduino/kws_absolutist/   Arduino sketch: TFLite Micro inference, recognizer, LED + serial output
base_station/             base_station.py: live detection log and a real-time accuracy test
training/                 kws_training.ipynb: data prep, features, training, tuning, int8 export
```

## Running it

**Hardware:** Arduino Nano 33 BLE Sense.

1. **Deploy the trained model:** the int8 model is already included as `arduino/kws_absolutist/model.cpp`, a C array. Install the **Harvard_TinyMLx** library in the Arduino IDE, select *Arduino Nano 33 BLE*, then upload `kws_absolutist.ino`.
2. **Retrain (optional, Google Colab):** run `training/kws_training.ipynb`. It writes a new `model.cpp`; replace the one in the sketch folder.
3. **Base station:**
   ```bash
   pip install pyserial
   python base_station/base_station.py live          # live detections, logged to CSV
   python base_station/base_station.py test COM3     # 25-prompt real-time accuracy test
   ```
   Close the Arduino IDE Serial Monitor first, because only one program can use the port.

## Data

- [Google Speech Commands v0.02](https://www.tensorflow.org/datasets/catalog/speech_commands) for the "unknown" and "silence" classes
- A university audio dataset of keyword recordings, plus 250 of my own recordings (226 usable after removing empty takes)

Audio is not included in this repo. The dataset isn't mine to redistribute, and my recordings are my voice.

## What I learned

Offline accuracy is only the first check for an embedded model. On paper this model looked finished at 92.8%. On the board it first detected nothing at all. Getting it working meant checking each stage on its own: the model inside the microcontroller interpreter, the feature pipeline on continuous audio, the recognizer at the real inference rate, and finally the speaker gap.

Next steps:
- A faster architecture (depthwise-separable convs) to get more inferences per word
- Per-keyword thresholds ("only" needs a higher one; "must" and "never" lower)
- More speakers in the training data

## Credits

The on-device pipeline builds on the TensorFlow Lite Micro `micro_speech` example (Apache 2.0, The TensorFlow Authors) from the Harvard_TinyMLx library. See [NOTICE](NOTICE). Changes are marked `// KWS:` in the source.

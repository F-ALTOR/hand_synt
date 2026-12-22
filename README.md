# hand_synt

Play a two-voice synthesizer with your hands through a webcam. MediaPipe
tracks your hands, gestures are mapped to synth parameters in real time, and
a small DSP engine (morphed oscillators, feedback delay, one-pole low-pass
filter) streams float32 audio to PyAudio.

No special hardware needed - just a webcam.

## How to play

| Hand | Gesture | Effect |
|---|---|---|
| Left | move up / down | pitch of voice 1 (80-680 Hz) |
| Left | pinch thumb + index | volume of voice 1 |
| Right | move up / down | pitch of voice 2 (150-950 Hz) |
| Right | pinch thumb + index | volume of voice 2 |
| Both | distance between hands | low-pass filter cutoff |
| Both | average height | echo feedback amount |
| Both | vertical offset between hands | tone morphs sine -> saw |

Press `q` to quit, `s` to cycle scales (pentatonic major -> minor -> major ->
chromatic). Frequencies are quantized to the current scale around a 110 Hz
root, so you always stay in key.

## Installation

Tested with Python 3.10 on Windows.

```bash
git clone https://github.com/F-ALTOR/hand_synt.git
cd hand_synt

python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Running

```bash
python app.py             # uses camera 0
python app.py --camera 1  # a different webcam
```

A window opens showing the tracked hands and a live HUD with the current
scale, voice frequencies and effect levels.

## Project layout

```
app.py       entry point: camera loop, gesture overlay, HUD
tracker.py   MediaPipe hand tracking -> per-frame hand data
synth.py     two-voice DSP engine (oscillators, delay, filter)
tests/       unit tests
```

Run the tests with:

```bash
python -m unittest discover -s tests
```

## Tested with

Windows, Python 3.10, mediapipe 0.10.14, OpenCV 5.0, PyAudio 0.2.14,
numpy 2.2. Unit tests plus a live webcam + audio run were done on this setup.

## License

MIT
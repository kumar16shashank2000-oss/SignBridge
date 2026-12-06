# SignBridge: Real-Time Sign Language Communication Assistant

SignBridge is an academic prototype for recognizing a limited vocabulary of hand signs. It combines live static hand-shape recognition from a browser webcam with isolated dynamic word recognition from a video clip. The interface includes English and Hindi language options and audio playback for supported outputs.

The canonical application is [`src/app.py`](src/app.py). The root [`app.py`](app.py) and [`app2.py`](app2.py) are retained as legacy, static-only Streamlit alternatives; they do not provide the dynamic video page.

## Problem statement

People who use sign language may face communication barriers when a conversation partner does not understand the signs. This project demonstrates a computer-vision prototype that recognizes selected static hand shapes and selected dynamic ISL word or phrase clips, then presents an output that can be spoken or played as audio.

The prototype is not a general sign-language translator. It does not recognize continuous signing, construct sentence-level meaning, or provide dynamic recognition from a live webcam stream.

## Objectives

- Detect hand landmarks from live browser webcam frames.
- Classify a constrained set of static letters and digits.
- Classify a constrained set of dynamic signs from an uploaded or bundled video clip.
- Present confidence and status information and provide supported English/Hindi audio output.
- Provide a guide to the supported vocabulary and explain the project pipeline.

## Implemented features

- Live static recognition through Streamlit-WebRTC and MediaPipe Tasks.
- Isolated dynamic video-clip recognition through a separate Python inference process.
- English/Hindi selection, static browser speech output, and recorded audio playback for dynamic labels where the corresponding asset exists.
- Bundled dynamic demonstration clips, custom video upload, top-three dynamic predictions, and confidence display.
- Sign Guide and About the Project pages.

Learning Mode is displayed as planned future work and is not implemented. Static recognition operates on a live webcam. Dynamic recognition operates on a selected video clip only; it is not a continuous live webcam feature. Neither pipeline produces continuous sentence-level translation.

## Application pages

The sidebar in `src/app.py` provides four pages:

1. **Static Sign Recognition** - browser webcam feed, hand landmarks, current static prediction, confidence/status, language selection, and a Speak Sign control.
2. **Dynamic Word Recognition** - choose an available demonstration clip or upload a video, preview it, run inference, view the prediction and top three results, and play available recorded audio.
3. **Sign Guide** - supported static classes and examples of dynamic classes.
4. **About the Project** - a summary of the system architecture and scope.

The dynamic page accepts `.mp4`, `.mov`, and `.avi` uploads. Uploads and any H.264 browser-preview cache are stored under the operating system's temporary directory (under `signbridge/uploads` and `signbridge/video_cache`).

## Technologies

- Python 3.13 for the local main application and Python 3.12 for the separate local dynamic environment. Community Cloud is currently reported to use Python 3.14.10; a clean Linux build for that runtime remains unverified.
- Streamlit and Streamlit-WebRTC for the web interface and browser camera stream.
- MediaPipe Tasks HandLandmarker for detecting up to two hands and their landmarks.
- OpenCV and PyAV for image/video frame handling and video playback preparation.
- NumPy for feature and frame arrays.
- scikit-learn and Joblib for the persisted static classifier.
- Keras with the PyTorch CPU backend for loading and running the dynamic model.
- HTML/JavaScript browser APIs for static speech synthesis and recorded dynamic audio playback.

## System workflow

### Static recognition

1. The browser supplies a camera frame to `BrowserVideoProcessor.recv()` in `src/app.py`.
2. `SignVideoProcessor.process_frame()` in `src/video_processor.py` passes the frame to `HandDetector`.
3. `HandDetector` in `src/vision/hand_detector.py` converts BGR to RGB and runs the MediaPipe Tasks HandLandmarker in video mode.
4. `FeatureExtractor` in `src/vision/feature_extractor.py` converts up to two hands' 21 three-dimensional landmarks into a 126-value feature vector. Each hand is wrist-centered and scaled by its maximum landmark distance; a missing hand is represented by zeros.
5. The loaded scikit-learn classifier produces class probabilities. A five-frame prediction history is used for majority voting; at least three agreeing predictions and a current-frame confidence of at least 0.40 are required to display a recognized sign.
6. The Streamlit page displays the result. Static speech is requested through the browser Web Speech API by `speak_text()` in `src/utils/tts_helper.py`.

### Dynamic video recognition

1. The user selects a tracked demo from `data/dynamic_samples/`, any additional local clips in `external/isl_dynamic/Sample Videos/`, or uploads a video on the Dynamic Word Recognition page.
2. The user selects **Recognize Dynamic Sign**. The app passes the clip path to `predict_dynamic_video()` in `src/models/dynamic_client.py`.
3. The client uses `.venv_dynamic_test` on Windows (or a Windows-only `SIGNBRIDGE_DYNAMIC_PYTHON` override). On Linux it always uses the same active interpreter as Streamlit. `SIGNBRIDGE_DYNAMIC_TIMEOUT_SECONDS` sets the default timeout (120 seconds).
4. The bridge decodes the clip, samples 16 frames uniformly across it (or pads a short clip by repeating its final frame), converts frames to RGB, resizes them to 224 x 224, and forms a float32 input array.
5. Keras loads `models/dynamic/dynamic_model.keras`; its output indices are translated using `models/dynamic/class_mapping.json`.
6. The bridge returns the predicted label, confidence, and ranked predictions as JSON. The UI displays the result and, where available, plays the matching file from `data/audio/en/` or `data/audio/hi/`.

The dynamic model is documented in its evaluation artifact as a frozen ImageNet MobileNetV2 per-frame feature extractor followed by a two-layer bidirectional GRU head (128 and 64 units) and a 61-class softmax output. The bridge loads the trained full model; it does not train a model during application startup.

## Supported vocabulary

- **Static:** letters A, B, C, D, E and digits 0-9.
- **Dynamic video clips:** 61 labels, mapped by `models/dynamic/class_mapping.json`: Bear, Break, Brinjal, Budget, Busy, Cabbage, Carrot, Cauliflower, Chilli, Clean, Close, Come, Cook, Crocodile, Cry, Cucumber, Deer, Drink, Elephant, Exam, Fedup, Fever, Giraffe, Give, Good Morning, Good afternoon, Hello, Hug, Injury, Interview, Jump, Karnataka, Key, Knife, Lemon, Lion, Man, Maths, Maybe, Monkey, Onion, Peacock, Pigeon, Pour, Radish, Sparrow, Still, Switch, Tea, Temple, Thank you, Tiger, Turtle, Umbrella, Uncle, Vegetables, Volcano, What is your Name, Wife, Writer, and Wrong.

English and Hindi audio assets are present under `data/audio/en/` and `data/audio/hi/`. Static speech uses browser-provided speech synthesis; dynamic speech playback uses stored MP3 assets. Availability and pronunciation depend on the selected output and the browser/runtime.

## Required models and runtime assets

The canonical app expects these files/directories at their current paths:

- `models/static_sign_mlp.joblib` - preferred static classifier loaded by `src/video_processor.py`.
- `models/static_sign_extratrees.joblib` - static-classifier fallback if the preferred file is absent.
- `models/mediapipe/hand_landmarker.task` - MediaPipe Tasks hand landmark model.
- `models/dynamic/dynamic_model.keras` - trained dynamic classifier.
- `models/dynamic/class_mapping.json` - dynamic output index-to-label mapping.
- `data/dynamic_samples/` - seven tracked dynamic demonstration videos used by the hosted app.
- `data/audio/en/` and `data/audio/hi/` - stored audio assets used by the audio controls.

`models/static_sign_classifier.joblib` is also present in the repository, but the current `SignVideoProcessor` selects `static_sign_mlp.joblib` first and uses `static_sign_extratrees.joblib` as its fallback.

## Setup

The separate Windows environments keep local development isolated. The dynamic client selects `.venv_dynamic_test` when it exists on Windows, and uses the active application interpreter on Linux, including Community Cloud.

### Main application environment (Python 3.13)

From the repository root in PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Dynamic inference environment (Python 3.12)

From the repository root:

```powershell
py -3.12 -m venv .venv_dynamic_test
.\.venv_dynamic_test\Scripts\python.exe -m pip install -r requirements-dynamic.txt
```

The inspected dynamic environment used CPU PyTorch `2.15.0+cpu`. PyTorch is installed separately because its CPU wheel source is platform/package-index specific and was not part of the captured package list as an installation command. For the inspected Windows CPU setup, the exact package pin and official CPU wheel index command are:

```powershell
.\.venv_dynamic_test\Scripts\python.exe -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
```

The repository has not been tested with a fresh installation from these files. Check the official [PyTorch installation selector](https://pytorch.org/get-started/locally/) for the appropriate command if your operating system, Python version, or CPU/GPU target differs.

## Run the application

From the repository root in PowerShell, start the main Windows environment directly with:

```powershell
.\.venv\Scripts\streamlit.exe run src/app.py
```

The app normally opens at `http://localhost:8501`. If that port is busy, choose another explicitly, for example:

```powershell
.\.venv\Scripts\streamlit.exe run src/app.py --server.port 8502
```

If `.venv` is already activated, `streamlit run src/app.py` is equivalent.

Python statements belong in Python, not after the Streamlit command. For example, inspect the interpreter separately with `python -c "import sys; print(sys.version)"`. Do not append `import sys` to `streamlit run src/app.py`.

Allow browser camera access when prompted to use Static Sign Recognition. Local Dynamic Word Recognition uses the separate `.venv_dynamic_test` Windows environment. Seven curated demo clips are tracked in `data/dynamic_samples/`; a full local sample collection can also be loaded from `external/isl_dynamic/Sample Videos/` when present.

## Streamlit Community Cloud full deployment

Deploy the complete app using:

- **Repository:** `kumar16shashank2000-oss/SignBridge`
- **Branch:** `main`
- **Main file:** `src/app.py`
- **Python:** The reported Community Cloud runtime is Python 3.14.10. The dependency pins are intended for that runtime, but a clean Linux Python 3.14 build was not available during this audit and remains unverified.
- **Dependencies:** Root `requirements.txt` for both recognition engines and `packages.txt` for the observed Linux OpenCV system dependency.

The root requirements contain only one OpenCV distribution, `opencv-contrib-python` (required by MediaPipe). Dynamic inference uses the same OpenCV install, Keras 3.15.1, and the PyTorch 2.15.0 CPU wheel. The local `requirements-dynamic.txt` remains for the separate Windows dynamic environment; Community Cloud does not use it.

The application no longer reads `SIGNBRIDGE_CLOUD_STATIC_PREVIEW`, so an old value of `true` in Cloud secrets cannot disable dynamic inference. No credentials are required for normal operation. Browser camera access uses the existing public STUN server. STUN helps discover a network address but does not relay media and cannot guarantee a connection on restrictive networks. If a network blocks direct WebRTC traffic, configure TURN using credentials from a TURN provider and these Community Cloud Secrets:

```toml
SIGNBRIDGE_TURN_URLS = "turns:your-turn-provider.example:443?transport=tcp,turn:your-turn-provider.example:3478"
SIGNBRIDGE_TURN_USERNAME = "provider-username"
SIGNBRIDGE_TURN_CREDENTIAL = "provider-credential"
```

`SIGNBRIDGE_TURN_URLS` accepts comma-separated provider URLs, such as a UDP and a TLS/TCP endpoint. `SIGNBRIDGE_TURN_USERNAME` and `SIGNBRIDGE_TURN_CREDENTIAL` must match the provider's credentials when authentication is required. The app logs whether TURN is configured and logs server-side ICE, peer, signaling, processor, and frame states; it never logs TURN values. Do not commit credentials or `.streamlit/secrets.toml`.

Community Cloud's available memory and CPU vary by app. Both models are preserved, dynamic jobs are serialized, and uploaded-video frame sampling is bounded to 16 frames. The actual hosted resource allocation and browser WebRTC connection still need validation from the deployed app's logs and browser.

See the [Community Cloud deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy), [dependency guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies), and [resource-limit guidance](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app).

## How to use

1. Start the app and select **Static Sign Recognition** or **Dynamic Word Recognition** from the sidebar.
2. Choose English or Hindi in the language selector.
3. For static recognition, allow webcam access, show a supported hand sign clearly, and hold it steady until enough recent frames agree. Use **Speak Sign** to request browser speech output.
4. For dynamic recognition, select a bundled clip or upload a supported video format, then click **Recognize Dynamic Sign**. Review the prediction and top-three scores; use the audio control when a recording is available.
5. Use **Sign Guide** to review supported classes and **About the Project** for a concise architecture summary.

## Project structure

```text
.
|-- app.py                         # Legacy static-only Streamlit entry point
|-- app2.py                        # Legacy static-only Streamlit UI
|-- README.md
|-- requirements.txt               # Main app environment
|-- requirements-dynamic.txt       # Dynamic inference environment (PyTorch installed separately)
|-- .gitignore
|-- data/
|   `-- audio/
|       |-- en/                     # English MP3 assets
|       `-- hi/                     # Hindi MP3 assets
|-- dataset/
|   |-- raw/static_signs.csv        # Static landmark-feature dataset
|   `-- temp/                       # Runtime uploads and generated video cache
|-- models/
|   |-- static_sign_mlp.joblib
|   |-- static_sign_extratrees.joblib
|   |-- static_sign_classifier.joblib
|   |-- mediapipe/hand_landmarker.task
|   `-- dynamic/
|       |-- dynamic_model.keras
|       `-- class_mapping.json
|-- src/
|   |-- app.py                      # Canonical Streamlit app
|   |-- video_processor.py          # Static prediction pipeline
|   |-- vision/                     # Hand detection and landmark features
|   |-- models/                     # Static training and dynamic inference bridge
|   |-- data/                       # Vocabulary, translations, collection utilities
|   `-- utils/                      # Speech helper
|-- external/isl_dynamic/           # Separate nested Git project and bundled dynamic clips
`-- scratch/                        # Local experiments and benchmark artifacts
```

The external folder contains its own Git repository and project documentation. Git/submodule configuration for the outer repository is intentionally deferred; preserve the nested repository when preparing the source checkout.

## Evaluation and results

The checked-in dynamic evaluation artifact at `external/isl_dynamic/evaluation_results/dynamic_trained/metrics.json` records **99.3% accuracy** (139 of 140 clips) and **0.978 macro-F1** on a 140-clip, 61-class test set. The artifact reports 760 training clips, 143 validation clips, and 140 test clips from the locally available training subset.

These results are within-dataset evaluation only. The external project documentation states that the test recordings share signers and recording conditions with the training data. Therefore this result does **not** establish signer-independent performance or expected accuracy on new users, cameras, lighting, or backgrounds.

No supporting static held-out evaluation report was found in the project artifacts inspected for this README. Accordingly, this README does not report the static 99.4% figure shown in the current UI text as a verified result.

## Limitations

- Static vocabulary is limited to A-E and digits 0-9; it is not full alphabet coverage.
- Dynamic recognition classifies an isolated video clip. It does not run on live dynamic webcam input.
- The system does not recognize continuous signing or translate sign sequences into sentences.
- Learning Mode and guided practice feedback are not implemented.
- Dynamic inference requires the specific separate `.venv_dynamic_test` interpreter path.
- Model confidence is a classifier score and is not a guarantee of correctness.
- Dynamic evaluation does not establish signer-independent generalization.
- Hindi text strings and voice behavior depend on the checked-in mappings and browser/runtime support; verify their rendering and pronunciation on the target machine.

## Future scope

- Expand and independently evaluate static and dynamic vocabularies with signer-disjoint data.
- Add dynamic webcam recognition with temporal buffering and stable output handling.
- Explore continuous sign segmentation and sentence-level translation.
- Implement the planned Learning Mode with guided practice and feedback.
- Make runtime/environment paths configurable and improve installation validation.
- Review multilingual text encoding and test speech output on target browsers.

## Acknowledgements and references

The implementation uses MediaPipe Tasks for hand landmarks, Streamlit and Streamlit-WebRTC for the interface and camera stream, OpenCV/PyAV for video handling, scikit-learn for static classification, and Keras/PyTorch for dynamic inference. The separate project documentation and dependency record are in [`external/isl_dynamic/README.md`](external/isl_dynamic/README.md) and [`external/isl_dynamic/requirements.txt`](external/isl_dynamic/requirements.txt). The upstream external README identifies its source project and author; consult it when tracing that component's dataset/model provenance. PyTorch installation guidance is available from the [official PyTorch selector](https://pytorch.org/get-started/locally/).

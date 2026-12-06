import sys
import os
import hashlib
import logging
import tempfile
import base64
import html
import uuid
# Ensure the project root (parent of src/) is on sys.path so that
# `from src.xxx import ...` works when Streamlit runs src/app.py directly.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import threading
from pathlib import Path
import av
import streamlit as st
from streamlit.logger import get_logger
from streamlit_webrtc import VideoProcessorBase, webrtc_streamer

from src.data.translations import translate_sign, get_spoken_text
from src.utils.tts_helper import speak_text

logger = get_logger("signbridge")


def _cloud_setting(name: str) -> str:
    """Read a deployment value from environment variables or Streamlit secrets."""
    value = os.getenv(name, "").strip()
    if value:
        return value
    try:
        return str(st.secrets.get(name, "")).strip()
    except Exception:
        return ""


def _webrtc_rtc_configuration() -> dict[str, list[dict[str, object]]]:
    """Use STUN by default and optional deployment-provided TURN relay settings."""
    ice_servers: list[dict[str, object]] = [
        {"urls": ["stun:stun.l.google.com:19302"]}
    ]
    turn_urls = [
        url.strip()
        for url in _cloud_setting("SIGNBRIDGE_TURN_URLS").split(",")
        if url.strip()
    ]
    if turn_urls:
        turn_server: dict[str, object] = {"urls": turn_urls}
        username = _cloud_setting("SIGNBRIDGE_TURN_USERNAME")
        credential = _cloud_setting("SIGNBRIDGE_TURN_CREDENTIAL")
        if username and credential:
            turn_server["username"] = username
            turn_server["credential"] = credential
        ice_servers.append(turn_server)
    logger.info(
        "WebRTC ICE configuration: STUN enabled, TURN URL count=%d, "
        "TURN username configured=%s, TURN credential configured=%s",
        len(turn_urls),
        bool(username) if turn_urls else False,
        bool(credential) if turn_urls else False,
    )
    return {"iceServers": ice_servers}


def _attach_webrtc_peer_diagnostics(webrtc_ctx) -> None:
    """Log server-side aiortc connection transitions without exposing secrets."""
    try:
        get_worker = getattr(webrtc_ctx, "_get_worker", None)
        worker = get_worker() if callable(get_worker) else None
        peer = getattr(worker, "pc", None) if worker is not None else None
    except Exception:
        logger.exception("Could not inspect the Streamlit-WebRTC worker")
        return

    if peer is None:
        state = getattr(webrtc_ctx, "state", None)
        logger.info(
            "WebRTC peer connection is not created yet; component playing=%s signalling=%s",
            getattr(state, "playing", None),
            getattr(state, "signalling", None),
        )
        return

    if getattr(peer, "_signbridge_diagnostics_attached", False):
        return

    transitions = (
        ("iceconnectionstatechange", "iceConnectionState"),
        ("connectionstatechange", "connectionState"),
        ("signalingstatechange", "signalingState"),
    )
    try:
        for event_name, state_name in transitions:
            def _log_transition(event_name=event_name, state_name=state_name):
                logger.info(
                    "WebRTC %s changed to %s",
                    state_name,
                    getattr(peer, state_name, "unknown"),
                )

            peer.on(event_name, _log_transition)
        peer._signbridge_diagnostics_attached = True
        logger.info(
            "WebRTC peer connection observed: ICE=%s peer=%s signaling=%s",
            getattr(peer, "iceConnectionState", "unknown"),
            getattr(peer, "connectionState", "unknown"),
            getattr(peer, "signalingState", "unknown"),
        )
    except Exception:
        logger.exception("Could not attach WebRTC peer-state diagnostics")


def _dynamic_sample_video_paths(project_root: Path) -> dict[str, Path]:
    """Find tracked Cloud demos first, then any full local sample collection."""
    sample_directories = [project_root / "data" / "dynamic_samples"]
    sample_directories.append(project_root / "external" / "isl_dynamic" / "Sample Videos")
    sample_paths: dict[str, Path] = {}
    for sample_directory in sample_directories:
        if not sample_directory.is_dir():
            continue
        for video_path in sorted(sample_directory.glob("*.mp4")):
            if video_path.is_file():
                sample_paths.setdefault(video_path.stem, video_path)
    return sample_paths


def _is_browser_ready_video(video_path: Path) -> bool:
    """Return whether a video is a readable H.264 MP4 with browser-friendly pixels."""
    try:
        with av.open(str(video_path), mode="r") as container:
            video_stream = next((s for s in container.streams if s.type == "video"), None)
            if (
                video_stream is None
                or video_path.suffix.lower() != ".mp4"
                or video_stream.codec_context.name.lower() != "h264"
            ):
                return False
            first_frame = next(container.decode(video_stream), None)
            return first_frame is not None and first_frame.format.name == "yuv420p"
    except Exception:
        return False


def _browser_video_path(source_path: Path) -> Path:
    """Use a compatible source video or create/reuse its H.264 MP4 cache."""
    if _is_browser_ready_video(source_path):
        return source_path

    digest = hashlib.sha256()
    with source_path.open("rb") as source_file:
        for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
            digest.update(chunk)

    cache_dir = Path(tempfile.gettempdir()) / "signbridge" / "video_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{digest.hexdigest()}_h264.mp4"

    if cache_path.is_file() and _is_browser_ready_video(cache_path):
        return cache_path

    try:
        with av.open(str(source_path), mode="r") as input_container:
            input_video = next((s for s in input_container.streams if s.type == "video"), None)
            if input_video is None:
                raise ValueError("The selected file does not contain a video stream.")

            audio_streams = [s for s in input_container.streams if s.type == "audio"]
            rate = input_video.average_rate or 25
            with av.open(str(cache_path), mode="w", format="mp4") as output_container:
                output_video = output_container.add_stream("libx264", rate=rate)
                output_video.width = input_video.codec_context.width
                output_video.height = input_video.codec_context.height
                output_video.pix_fmt = "yuv420p"
                output_audio = {
                    stream.index: output_container.add_stream_from_template(stream)
                    for stream in audio_streams
                }

                for packet in input_container.demux(input_video, *audio_streams):
                    if packet.stream.type == "video":
                        for frame in packet.decode():
                            frame = frame.reformat(
                                width=output_video.width,
                                height=output_video.height,
                                format="yuv420p",
                            )
                            for encoded_packet in output_video.encode(frame):
                                output_container.mux(encoded_packet)
                    elif packet.stream.index in output_audio and packet.dts is not None:
                        packet.stream = output_audio[packet.stream.index]
                        output_container.mux(packet)

                for encoded_packet in output_video.encode(None):
                    output_container.mux(encoded_packet)

        if not _is_browser_ready_video(cache_path):
            raise ValueError("The converted video could not be read as H.264 MP4.")
        return cache_path
    except Exception:
        cache_path.unlink(missing_ok=True)
        raise


def _show_browser_video(source_path: Path) -> None:
    """Display a video, reporting conversion failures without stopping the app."""
    try:
        playback_path = _browser_video_path(source_path)
        st.video(playback_path, format="video/mp4", alt="Preview of the selected sign language video")
    except Exception as error:
        st.error(f"Could not prepare this video for playback: {error}")


def _dynamic_audio_path(label: str, selected_language: str) -> Path | None:
    """Find the stored dynamic-sign MP3 for a label and selected language."""
    language_folder = {"English": "en", "Hindi": "hi"}.get(selected_language)
    if not label or language_folder is None:
        return None

    audio_dir = Path(__file__).resolve().parents[1] / "data" / "audio" / language_folder
    normalized_label = "_".join(label.replace("_", " ").split()).casefold()
    for audio_path in audio_dir.glob("*.mp3"):
        filename = audio_path.stem
        if not filename.casefold().startswith("dynamic_"):
            continue
        audio_label = filename[len("dynamic_"):]
        if "_".join(audio_label.replace("_", " ").split()).casefold() == normalized_label:
            return audio_path
    return None


def _show_dynamic_audio_button(label: str, selected_language: str) -> None:
    """Render the dynamic Speak Word control and play its stored pronunciation."""
    audio_path = _dynamic_audio_path(label, selected_language)
    if audio_path is None:
        st.info(f"Recorded audio is not available for {label} in {selected_language}.")
        return

    try:
        audio_data = base64.b64encode(audio_path.read_bytes()).decode("ascii")
    except OSError:
        st.info(f"Recorded audio is not available for {label} in {selected_language}.")
        return

    control_id = f"dynamic-audio-{uuid.uuid4().hex}"
    safe_label = html.escape(label, quote=True)
    audio_src = f"data:audio/mpeg;base64,{audio_data}"
    st.components.v1.html(
        f"""
        <button id="{control_id}-button" class="dynamic-audio-button" type="button"
                aria-label="Speak Word: play recorded audio for {safe_label}">
          🔊 Speak Word / आवाज़ सुनें
        </button>
        <audio id="{control_id}" preload="auto" src="{audio_src}"></audio>
        <style>
          html, body {{ margin: 0; padding: 0; background: transparent; }}
          .dynamic-audio-button {{ width: 100%; min-height: 42px; padding: .45rem 1rem;
            border: 1px solid #cfe3dc; border-radius: 10px; background: #ffffff; color: #185b4c;
            font: 600 14px/1.4 system-ui, sans-serif; cursor: pointer; }}
          .dynamic-audio-button:hover {{ border-color: #8db9aa; color: #123f34; }}
          .dynamic-audio-button:focus-visible {{ outline: 2px solid #13866f; outline-offset: 2px; }}
        </style>
        <script>
          const audio = document.getElementById("{control_id}");
          const button = document.getElementById("{control_id}-button");
          button.addEventListener("click", () => {{
            audio.currentTime = 0;
            const playback = audio.play();
            if (playback && typeof playback.catch === "function") playback.catch(() => {{}});
          }});
        </script>
        """,
        height=50,
        scrolling=False,
    )


class BrowserVideoProcessor(VideoProcessorBase):
    """Connect browser video frames to the existing sign-recognition pipeline."""

    def __init__(self):
        # Load OpenCV and the static model only when webcam recognition starts.
        from src.video_processor import SignVideoProcessor

        logger.info("Initializing static video processor with Python %s", sys.executable)
        try:
            self.processor = SignVideoProcessor()
        except Exception:
            logger.exception("Static video processor initialization failed")
            raise
        logger.info("Static video processor initialized successfully")
        self._frame_count = 0
        # Keep the latest prediction on this WebRTC processor instance.
        self.prediction_lock = threading.Lock()
        self.latest_prediction = {
            "sign": "Waiting for camera",
            "confidence": 0.0,
            "status": "Start the camera and show a hand",
        }

    def recv(self, frame):
        self._frame_count += 1
        if self._frame_count == 1 or self._frame_count % 120 == 0:
            logger.info("WebRTC video frame received by processor; count=%d", self._frame_count)
        try:
            image = frame.to_ndarray(format="bgr24")
            result = self.processor.process_frame(image)
        except Exception:
            logger.exception("Static video frame processing failed at frame %d", self._frame_count)
            raise

        # Publish the newest result safely for the Streamlit page.
        with self.prediction_lock:
            self.latest_prediction = {
                "sign": result["sign"],
                "confidence": result["confidence"],
                "status": result["status"],
            }

        return av.VideoFrame.from_ndarray(result["frame"], format="bgr24")


st.set_page_config(
    page_title="SignBridge | Sign Language Assistant",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .stApp { background: linear-gradient(180deg, #f5f8f7 0%, #ffffff 42%); }
      .block-container { padding-top: 1.8rem; padding-bottom: 2.6rem; max-width: 1450px; }
      [data-testid="stSidebar"] { background: #102d28; }
      [data-testid="stSidebar"] * { color: #f4fbf8; }
      .brand-kicker { color: #13866f; font-size: .76rem; font-weight: 800; letter-spacing: .12em; text-transform: uppercase; }
      .hero-title { color: #163b33; font-size: clamp(2rem, 4vw, 3.2rem); line-height: 1.1; font-weight: 800; margin: .45rem 0 .75rem 0; }
      .hero-copy { color: #526760; font-size: 1rem; line-height: 1.6; max-width: 800px; }
      .metric-card { background: white; border: 1px solid #dfe9e5; border-radius: 16px; padding: 1.05rem 1.2rem; min-height: 124px; box-shadow: 0 4px 16px rgba(18, 54, 45, .045); }
      .metric-label { color: #60736c; font-size: .78rem; font-weight: 700; letter-spacing: .045em; }
      .metric-value { color: #163b33; font-size: 1.9rem; line-height: 1.25; font-weight: 800; margin-top: .4rem; overflow-wrap: anywhere; }
      .metric-note { color: #71827c; font-size: .78rem; line-height: 1.45; margin-top: .3rem; }
      .section-title { color: #173c33; font-weight: 750; font-size: 1.12rem; line-height: 1.35; }
      .soft-panel { background: white; border: 1px solid #dfe9e5; border-radius: 16px; padding: 1.05rem 1.15rem; box-shadow: 0 3px 12px rgba(18, 54, 45, .025); }
      .status-dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; background: #16a085; margin-right: .45rem; }
      .sign-chip { display: inline-block; background: #eaf5f1; color: #185b4c; border: 1px solid #d6ebe3; border-radius: 10px; padding: .35rem .7rem; margin: .2rem .2rem .2rem 0; font-weight: 700; }
      div[data-testid="stAlert"] { border-radius: 12px; }
      div[data-testid="stButton"] > button { min-height: 2.65rem; border-radius: 10px; font-weight: 650; }
      div[data-testid="stSidebar"] div[role="radiogroup"] { gap: .45rem; }
      .soft-panel ol { padding-left: 1.25rem; }
      .soft-panel li { padding-left: .12rem; margin: .3rem 0; line-height: 1.5; }
      [data-testid="stVideo"] video {
        display: block;
        width: 100%;
        max-width: 100%;
        max-height: min(56vh, 460px);
        height: auto;
        object-fit: contain;
        margin-inline: auto;
      }
      @media (max-width: 640px) {
        .block-container { padding-top: 1.15rem; padding-bottom: 1.8rem; }
        .metric-card { padding: .95rem 1rem; min-height: 0; }
        .metric-value { font-size: 1.65rem; }
        [data-testid="stVideo"] video { max-height: min(52vh, 360px); }
      }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("# 🤟 SignBridge")
    st.caption("SIGN LANGUAGE COMMUNICATION ASSISTANT")
    st.divider()
    page = st.radio(
        "NAVIGATION",
        [
            "Static Sign Recognition",
            "Dynamic Word Recognition",
            "Sign Guide",
            "About the Project"
        ],
        label_visibility="visible",
    )
    st.divider()
    st.markdown("**Language / भाषा**")
    selected_language = st.radio(
        "SELECT LANGUAGE",
        ["English", "Hindi"],
        index=0,
        horizontal=True,
        label_visibility="collapsed"
    )
    st.divider()
    st.markdown("**System Architecture**")
    st.markdown("<span class='status-dot'></span> **Static**: MLP Neural Network (A–E, 0–9)", unsafe_allow_html=True)
    st.markdown("<span class='status-dot'></span> **Dynamic**: MobileNetV2 + Bi-GRU (61 Words)", unsafe_allow_html=True)
    st.markdown("<span class='status-dot'></span> **Voice**: Web Speech API (EN / HI)", unsafe_allow_html=True)
    st.caption("Multimodal dual-pipeline architecture.")

st.markdown("<div class='brand-kicker'>Computer vision · Machine learning · Accessibility</div>", unsafe_allow_html=True)
st.markdown("<div class='hero-title'>Real-Time Sign Language<br>Communication and Learning Assistant</div>", unsafe_allow_html=True)
hero_copy = (
    "An assistive multimodal prototype combining static fingerspelling landmark recognition "
    "and dynamic sequence action recognition with multilingual voice output."
)
st.markdown(f"<div class='hero-copy'>{html.escape(hero_copy)}</div>", unsafe_allow_html=True)
st.write("")

if page == "Static Sign Recognition":
    st.markdown("<div class='section-title'>Live Static Recognition Workspace</div>", unsafe_allow_html=True)
    st.caption("Allow camera access when prompted. Keep your hand fully visible and hold one static sign steadily. Some networks may require TURN for WebRTC.")

    left, right = st.columns([1.2, 1], gap="large")

    with left:
        st.markdown("<div class='soft-panel'><span class='section-title'>📷 Camera feed</span><br><span style='color:#71827c;font-size:.85rem'>Hand landmarks are tracked and normalized in real time.</span></div>", unsafe_allow_html=True)
        webrtc_ctx = None

        def _log_webrtc_component_state():
            state = getattr(webrtc_ctx, "state", None)
            logger.info(
                "WebRTC component state changed: playing=%s signalling=%s",
                getattr(state, "playing", None),
                getattr(state, "signalling", None),
            )

        try:
            webrtc_ctx = webrtc_streamer(
                key="sign-language-camera",
                video_processor_factory=BrowserVideoProcessor,
                rtc_configuration=_webrtc_rtc_configuration(),
                on_change=_log_webrtc_component_state,
                media_stream_constraints={
                    "video": {
                        "width": {"ideal": 1280},
                        "height": {"ideal": 720},
                        "frameRate": {"ideal": 24},
                        "facingMode": "user",
                    },
                    "audio": False,
                },
                async_processing=True,
            )
            _attach_webrtc_peer_diagnostics(webrtc_ctx)
        except Exception:
            logger.exception("WebRTC streamer initialization failed")
            webrtc_ctx = None
            st.warning("Webcam streaming could not be initialized. Check browser camera access and reload the page.")
        st.caption("If the camera does not connect, allow browser access and retry. Restrictive networks may require TURN.")
        st.caption("Tip: good lighting, a plain background, and a steady hand can improve recognition.")

    with right:
        @st.fragment(run_every="1s")
        def prediction_panel():
            # Read the prediction from the active WebRTC processor instance.
            if webrtc_ctx is None:
                video_processor = None
            else:
                video_processor = getattr(webrtc_ctx, "video_processor", None)
            if video_processor is None:
                prediction = {
                    "sign": "Waiting for camera",
                    "confidence": 0.0,
                    "status": "Start the camera and show a hand",
                }
            else:
                with video_processor.prediction_lock:
                    prediction = dict(video_processor.latest_prediction)

            raw_sign = prediction["sign"]
            confidence = float(prediction["confidence"])
            raw_status = prediction["status"]
            confidence_text = f"{confidence:.1%}" if raw_sign not in ("Waiting for camera", "No hand detected") else "—"

            display_sign = translate_sign(raw_sign, selected_language)
            display_status = translate_sign(raw_status, selected_language)

            note_text = "Static sign recognition"
            if selected_language == "Hindi" and raw_sign not in ("Waiting for camera", "No hand detected", "Uncertain"):
                note_text = f"मूल संकेत (Original): {raw_sign}"

            st.markdown(
                f"<div class='metric-card'><div class='metric-label'>CURRENT PREDICTION ({selected_language.upper()})</div><div class='metric-value'>{display_sign}</div><div class='metric-note'>{note_text}</div></div>",
                unsafe_allow_html=True,
            )
            st.write("")
            st.markdown(
                f"<div class='metric-card'><div class='metric-label'>MODEL CONFIDENCE</div><div class='metric-value'>{confidence_text}</div><div class='metric-note'>Decision threshold: 40% with temporal voting.</div></div>",
                unsafe_allow_html=True,
            )
            st.write("")
            if raw_status == "Sign recognized":
                st.success(f"● {display_status}")
            elif raw_sign == "Uncertain":
                st.warning(f"● {display_status}")
            else:
                st.info(f"● {display_status}")

            st.write("")
            speak_btn = st.button("🔊 Speak Sign / आवाज़ सुनें", key="tts_static_btn", use_container_width=True)
            if speak_btn:
                speak_text(raw_sign, selected_language)

        prediction_panel()

        st.write("")
        st.markdown("<div class='soft-panel'><div class='section-title'>How to get a static prediction</div><ol><li>Start the camera above.</li><li>Place your hand inside the frame.</li><li>Make a supported sign (A–E or 0–9).</li><li>Hold it steadily until the result stabilizes.</li><li>Click <b>🔊 Speak Sign</b> to hear the pronunciation.</li></ol></div>", unsafe_allow_html=True)

    st.write("")
    st.markdown("<div class='soft-panel'><div class='section-title'>🎓 Learning Mode</div><p style='color:#60736c;margin-bottom:.3rem'>Practice Mode with target sign guidance is planned future scope.</p></div>", unsafe_allow_html=True)

elif page == "Dynamic Word Recognition":
    st.markdown("<div class='section-title'>Dynamic ISL Word Recognition</div>", unsafe_allow_html=True)
    st.caption("Recognize dynamic words and conversational phrases using the pretrained MobileNetV2 + Bi-GRU deep learning model (16 temporal frames).")

    dyn_left, dyn_right = st.columns([1.2, 1], gap="large")

    project_root = Path(__file__).resolve().parents[1]
    sample_video_paths = _dynamic_sample_video_paths(project_root)
    sample_files = list(sample_video_paths)
    featured = ["Hello", "Thank you", "Bear", "Drink", "Come", "Cook", "Clean"]
    available_featured = [name for name in featured if name in sample_video_paths]
    remaining_samples = sorted(name for name in sample_files if name not in available_featured)
    dropdown_options = available_featured + remaining_samples

    with dyn_left:
        input_type = st.radio(
            "Select Video Source",
            ["Sample Demonstration Videos", "Upload Custom Video"],
            horizontal=True,
            key="dynamic_video_source",
        )

        selected_video_path = None

        if input_type == "Sample Demonstration Videos":
            if dropdown_options:
                selected_sample = st.selectbox(
                    "Choose an ISL gesture video clip:",
                    dropdown_options,
                    index=0,
                    key="dynamic_sample_video",
                )
                selected_video_path = sample_video_paths[selected_sample]
                if selected_video_path.is_file():
                    _show_browser_video(selected_video_path)
                else:
                    st.error(f"The selected sample video is missing: {selected_video_path.name}")
                    selected_video_path = None
            else:
                st.warning("No sample videos are available in this installation. Upload a video to preview it.")
        else:
            uploaded_file = st.file_uploader(
                "Upload a gesture video clip (.mp4, .mov, .avi):",
                type=["mp4", "mov", "avi"],
                key="dynamic_video_upload",
            )
            if uploaded_file is not None:
                uploaded_data = uploaded_file.getbuffer()
                upload_suffix = Path(uploaded_file.name).suffix.lower()
                if upload_suffix not in {".mp4", ".mov", ".avi"}:
                    st.error("Please upload an MP4, MOV, or AVI video.")
                else:
                    upload_dir = Path(tempfile.gettempdir()) / "signbridge" / "uploads"
                    upload_path = upload_dir / f"{hashlib.sha256(uploaded_data).hexdigest()}{upload_suffix}"
                    try:
                        upload_dir.mkdir(parents=True, exist_ok=True)
                        if not upload_path.is_file():
                            with upload_path.open("wb") as destination:
                                destination.write(uploaded_data)
                    except OSError as error:
                        st.error(f"Could not store the uploaded video for processing: {error}")
                    else:
                        selected_video_path = upload_path
                        _show_browser_video(upload_path)
                del uploaded_data

        st.write("")

    with dyn_right:
        prediction_slot = st.empty()
        analyze_btn = st.button(
            "🚀 Recognize Dynamic Sign",
            type="primary",
            width="stretch",
            disabled=selected_video_path is None,
            help="Select or upload a video first.",
        )
        speak_slot = st.empty()

    # Run inference and store results in session state so they persist
    # across reruns (e.g. when the Speak button is clicked).
    if analyze_btn and selected_video_path and selected_video_path.exists():
        with st.spinner("Analyzing 16-frame sequence with MobileNetV2 + Bi-GRU..."):
            from src.models.dynamic_client import predict_dynamic_video

            res = predict_dynamic_video(str(selected_video_path))
        st.session_state["dyn_result"] = res

    with dyn_right:
        res = st.session_state.get("dyn_result")
        if res and res.get("success"):
            raw_pred = res.get("predicted_sign", "Unknown")
            confidence = float(res.get("confidence", 0.0))
            top3 = res.get("top3", [])

            display_pred = translate_sign(raw_pred, selected_language)
            note_text = "Deep learning temporal prediction"
            if selected_language == "Hindi":
                note_text = f"मूल संकेत (Original): {raw_pred}"

            with prediction_slot.container():
                st.markdown(
                    f"<div class='metric-card'><div class='metric-label'>PREDICTED DYNAMIC SIGN ({selected_language.upper()})</div><div class='metric-value'>{display_pred}</div><div class='metric-note'>{note_text}</div></div>",
                    unsafe_allow_html=True,
                )
            st.write("")
            st.markdown(
                f"<div class='metric-card'><div class='metric-label'>MODEL CONFIDENCE</div><div class='metric-value'>{confidence:.1%}</div><div class='metric-note'>Softmax confidence score</div></div>",
                unsafe_allow_html=True,
            )
            st.write("")
            st.success(f"● Sign Recognized: **{display_pred}** ({confidence:.1%})")

            with speak_slot.container():
                _show_dynamic_audio_button(raw_pred, selected_language)

            if top3:
                st.write("")
                st.markdown("<div class='soft-panel'><div class='section-title'>Top-3 ranked predictions</div>", unsafe_allow_html=True)
                for item in top3:
                    lbl = item["sign"]
                    lbl_display = translate_sign(lbl, selected_language)
                    c = float(item["confidence"])
                    prediction_label, confidence_bar, confidence_value = st.columns([1.05, 2.2, 0.55], vertical_alignment="center")
                    with prediction_label:
                        st.markdown(f"**{lbl_display}**")
                    with confidence_bar:
                        st.progress(min(max(c, 0.0), 1.0))
                    with confidence_value:
                        st.caption(f"{c:.1%}")
                st.markdown("</div>", unsafe_allow_html=True)
        elif res and not res.get("success"):
            st.error(f"Inference error: {res.get('error', 'Unknown error')}")
        else:
            waiting_sign = "Waiting for video" if selected_language == "English" else "वीडियो की प्रतीक्षा है"
            with prediction_slot.container():
                st.markdown(
                    f"<div class='metric-card'><div class='metric-label'>PREDICTED DYNAMIC SIGN</div><div class='metric-value'>{waiting_sign}</div><div class='metric-note'>Select a sample or upload a clip</div></div>",
                    unsafe_allow_html=True,
                )
            st.write("")
            st.markdown(
                f"<div class='metric-card'><div class='metric-label'>MODEL CONFIDENCE</div><div class='metric-value'>—</div><div class='metric-note'>Click 'Recognize Dynamic Sign' above</div></div>",
                unsafe_allow_html=True,
            )
            st.write("")
            st.markdown(
                """
                <div class='soft-panel'>
                    <div class='section-title'>How Dynamic ISL Recognition Works</div>
                    <ol>
                        <li><b>Input Video</b>: Select an available demonstration clip or upload a video.</li>
                        <li><b>Uniform Sampling</b>: Exactly 16 uniform frames are extracted and resized to 224×224 RGB.</li>
                        <li><b>Deep Learning Inference</b>: A frozen MobileNetV2 CNN extracts spatial embeddings per frame, followed by a 2-layer Bidirectional GRU that evaluates the motion sequence.</li>
                        <li><b>Multilingual Speech</b>: Switch between English and Hindi in the sidebar and click <b>🔊 Speak Word</b>.</li>
                    </ol>
                </div>
                """,
                unsafe_allow_html=True
            )

elif page == "Sign Guide":
    st.markdown("<div class='section-title'>Supported Signs Guide</div>", unsafe_allow_html=True)
    st.write("SignBridge features dual recognition modes designed for Indian Sign Language communication:")
    
    st.markdown("### 1. Static Fingerspelling (Alphabet & Digits)")
    st.caption("Single-frame hand shape recognition powered by MLP Neural Network and MediaPipe Tasks.")
    st.markdown("**Letters / अक्षर**")
    letters = ["A", "B", "C", "D", "E"]
    st.markdown("".join(f"<span class='sign-chip'>{translate_sign(l, selected_language)}</span>" for l in letters), unsafe_allow_html=True)
    
    st.markdown("**Digits / अंक**")
    digits = [str(i) for i in range(10)]
    st.markdown("".join(f"<span class='sign-chip'>{translate_sign(d, selected_language)}</span>" for d in digits), unsafe_allow_html=True)

    st.write("")
    st.markdown("### 2. Dynamic Conversational Words (61 ISL Signs)")
    st.caption("Multi-frame temporal motion recognition powered by MobileNetV2 + Bidirectional GRU.")
    sample_chips = [
        "Hello", "Thank you", "Bear", "Drink", "Come", "Cook", "Clean", "Close",
        "Give", "Hug", "Jump", "Tea", "Temple", "Umbrella", "Busy", "Exam", "Fever", "Wrong"
    ]
    st.markdown("".join(f"<span class='sign-chip'>{translate_sign(w, selected_language)}</span>" for w in sample_chips) + "<span class='sign-chip'>+ 43 more signs</span>", unsafe_allow_html=True)

else:
    st.markdown("<div class='section-title'>About this project</div>", unsafe_allow_html=True)
    st.markdown(
        """
        <div class='soft-panel'>
          <b>Real-Time Sign Language Communication and Learning Assistant (SignBridge)</b><br><br>
          <b>Dual-Pipeline Architecture:</b><br>
          1. <b>Static Recognition Pipeline:</b><br>
             Webcam frame → MediaPipe Tasks HandLandmarker → 126-dim normalized wrist-centered coordinate vector → Multi-Layer Perceptron (MLP) Classifier (99.4% CV accuracy) → Temporal deque voting.<br><br>
          2. <b>Dynamic Word Recognition Pipeline:</b><br>
             Video sequence → 16-frame uniform temporal sampling (224×224) → TimeDistributed MobileNetV2 spatial backbone → 2-layer Bidirectional GRU temporal model → 61-class Softmax.<br><br>
          3. <b>Multilingual & Speech Synthesis:</b><br>
             Integrated English & Hindi vocabulary translation with instant client-side Web Speech synthesis.<br><br>
          <b>Isolation & Stability:</b><br>
          Dynamic inference runs in an isolated backend runtime via an IPC bridge, ensuring zero interference with the real-time WebRTC static sign classifier.
        </div>
        """,
        unsafe_allow_html=True,
    )

st.divider()
st.caption("Academic prototype · Real-time results depend on camera quality, lighting, and movement speed.")

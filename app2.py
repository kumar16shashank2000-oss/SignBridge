import threading

import av
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, webrtc_streamer

from src.video_processor import SignVideoProcessor


# Shared prediction data: the WebRTC worker writes to it and the page reads it.
PREDICTION_LOCK = threading.Lock()
LATEST_PREDICTION = {
    "sign": "Waiting for camera",
    "confidence": 0.0,
    "status": "Start the camera and show a hand",
}


class BrowserVideoProcessor(VideoProcessorBase):
    """Connect browser video frames to the existing sign-recognition pipeline."""

    def __init__(self):
        self.processor = SignVideoProcessor()

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")
        result = self.processor.process_frame(image)

        # Publish the newest result safely for the Streamlit page.
        with PREDICTION_LOCK:
            LATEST_PREDICTION["sign"] = result["sign"]
            LATEST_PREDICTION["confidence"] = result["confidence"]
            LATEST_PREDICTION["status"] = result["status"]

        # Return only the camera image and hand landmarks; prediction text is
        # displayed in webpage cards rather than drawn onto the video.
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
      .block-container { padding-top: 1.6rem; padding-bottom: 2.5rem; max-width: 1450px; }
      [data-testid="stSidebar"] { background: #102d28; }
      [data-testid="stSidebar"] * { color: #f4fbf8; }
      .brand-kicker { color: #13866f; font-size: .78rem; font-weight: 800; letter-spacing: .13em; text-transform: uppercase; }
      .hero-title { color: #163b33; font-size: clamp(2rem, 4vw, 3.2rem); line-height: 1.08; font-weight: 800; margin: .35rem 0 .65rem 0; }
      .hero-copy { color: #526760; font-size: 1.03rem; max-width: 800px; }
      .metric-card { background: white; border: 1px solid #e0eae6; border-radius: 18px; padding: 1.1rem 1.25rem; min-height: 130px; box-shadow: 0 5px 20px rgba(18, 54, 45, .045); }
      .metric-label { color: #60736c; font-size: .85rem; font-weight: 650; }
      .metric-value { color: #163b33; font-size: 2rem; line-height: 1.25; font-weight: 800; margin-top: .35rem; overflow-wrap: anywhere; }
      .metric-note { color: #71827c; font-size: .78rem; margin-top: .25rem; }
      .section-title { color: #173c33; font-weight: 750; font-size: 1.15rem; }
      .soft-panel { background: white; border: 1px solid #e0eae6; border-radius: 18px; padding: 1rem 1.1rem; }
      .status-dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; background: #16a085; margin-right: .45rem; }
      .sign-chip { display: inline-block; background: #eaf5f1; color: #185b4c; border: 1px solid #d6ebe3; border-radius: 10px; padding: .35rem .7rem; margin: .2rem .2rem .2rem 0; font-weight: 700; }
      div[data-testid="stAlert"] { border-radius: 12px; }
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
        ["Live Recognition", "Sign Guide", "About the Project"],
        label_visibility="visible",
    )
    st.divider()
    st.markdown("**Current build**")
    st.markdown("<span class='status-dot'></span> Static sign recognition", unsafe_allow_html=True)
    st.caption("Supported vocabulary: A–E and digits 0–9")
    st.caption("Learning Mode and speech output are planned enhancements.")

st.markdown("<div class='brand-kicker'>Computer vision · Machine learning · Accessibility</div>", unsafe_allow_html=True)
st.markdown("<div class='hero-title'>Real-Time Sign Language<br>Communication and Learning Assistant</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='hero-copy'>A webcam-based prototype that detects hand landmarks and predicts supported letters and numbers in real time.</div>",
    unsafe_allow_html=True,
)
st.write("")

if page == "Live Recognition":
    st.markdown("<div class='section-title'>Live recognition workspace</div>", unsafe_allow_html=True)
    st.caption("Allow camera access when prompted. Keep your hand fully visible and hold one sign steadily.")

    left, right = st.columns([1.65, 1], gap="large")

    with left:
        st.markdown("<div class='soft-panel'><span class='section-title'>📷 Camera feed</span><br><span style='color:#71827c;font-size:.85rem'>Hand landmarks are shown on the live video.</span></div>", unsafe_allow_html=True)
        webrtc_streamer(
            key="sign-language-camera",
            video_processor_factory=BrowserVideoProcessor,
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
        st.caption("Tip: good lighting, a plain background, and a steady hand can improve recognition.")

    with right:
        @st.fragment(run_every="1s")
        def prediction_panel():
            with PREDICTION_LOCK:
                prediction = dict(LATEST_PREDICTION)

            sign = prediction["sign"]
            confidence = float(prediction["confidence"])
            status = prediction["status"]
            confidence_text = f"{confidence:.1%}" if sign not in ("Waiting for camera", "No hand detected") else "—"

            st.markdown(
                f"<div class='metric-card'><div class='metric-label'>CURRENT PREDICTION</div><div class='metric-value'>{sign}</div><div class='metric-note'>The latest model output</div></div>",
                unsafe_allow_html=True,
            )
            st.write("")
            st.markdown(
                f"<div class='metric-card'><div class='metric-label'>MODEL CONFIDENCE</div><div class='metric-value'>{confidence_text}</div><div class='metric-note'>Model confidence is not a guarantee of correctness.</div></div>",
                unsafe_allow_html=True,
            )
            st.write("")
            if status == "Sign recognized":
                st.success(f"● {status}")
            elif sign == "Uncertain":
                st.warning(f"● {status}")
            else:
                st.info(f"● {status}")

        prediction_panel()

        st.markdown("<div class='soft-panel'><div class='section-title'>How to get a prediction</div><ol><li>Start the camera above.</li><li>Place your hand inside the frame.</li><li>Make a supported sign.</li><li>Hold it steadily until the result stabilizes.</li></ol></div>", unsafe_allow_html=True)

    st.write("")
    st.markdown("<div class='soft-panel'><div class='section-title'>🎓 Learning Mode</div><p style='color:#60736c;margin-bottom:.3rem'>Planned enhancement: choose a target sign, practise it, and receive guided feedback. This feature is not active in the current prototype.</p></div>", unsafe_allow_html=True)

elif page == "Sign Guide":
    st.markdown("<div class='section-title'>Supported signs</div>", unsafe_allow_html=True)
    st.write("This prototype currently supports the following trained classes. Recognition quality can vary with hand position, lighting, and how closely a sign matches the training examples.")
    st.markdown("**Letters**")
    st.markdown("".join(f"<span class='sign-chip'>{letter}</span>" for letter in "ABCDE"), unsafe_allow_html=True)
    st.markdown("**Digits**")
    st.markdown("".join(f"<span class='sign-chip'>{digit}</span>" for digit in "0123456789"), unsafe_allow_html=True)
    st.info("Use the Live Recognition page to test the trained model with your webcam.")

else:
    st.markdown("<div class='section-title'>About this project</div>", unsafe_allow_html=True)
    st.markdown(
        """
        <div class='soft-panel'>
          <b>Goal</b><br>Demonstrate a real-time computer-vision pipeline for recognizing a limited vocabulary of hand signs.<br><br>
          <b>Current pipeline</b><br>Webcam frame → MediaPipe hand landmarks → normalized feature vector → trained classifier → stabilized prediction.<br><br>
          <b>Current scope</b><br>Isolated static signs: letters A–E and digits 0–9. Continuous sign-language translation, speech output, and guided learning are not yet implemented.
        </div>
        """,
        unsafe_allow_html=True,
    )

st.divider()
st.caption("Academic prototype · Real-time results depend on camera quality, lighting, and the trained dataset.")

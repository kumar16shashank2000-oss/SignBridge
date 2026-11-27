
import cv2
import av
import streamlit as st

from streamlit_webrtc import (VideoProcessorBase,webrtc_streamer,)

from src.video_processor import SignVideoProcessor


# Browser video adapter.
class BrowserVideoProcessor(VideoProcessorBase):

    def __init__(self):
        # Create one processor for this video session.
        self.processor = SignVideoProcessor()

    
    def recv(self, frame):
        
        # convert video frames to imaeg
        image = frame.to_ndarray(format="bgr24")
    
       # run hand detection 
        result = self.processor.process_frame(image)

        output_frame = result["frame"]
        sign = result["sign"]
        confidence = result["confidence"]
        status = result["status"]

        cv2.putText(
            output_frame, f"Sign: {sign}", (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2
            )
        cv2.putText(
            output_frame, f"Confidence: {confidence:.1%}", (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2
            )   
        cv2.putText(
            output_frame, status, (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2
            )

        return av.VideoFrame.from_ndarray(output_frame, format="bgr24")



# Streamlit page configuration.
st.set_page_config(
    page_title="Sign Language Assistant",
    page_icon="🤟",
    layout="wide",
)

st.title("Real-Time Sign Language Communication and Learning Assistant")

st.write(
    "Recognize supported sign language letters and numbers "
    "using your webcam."
)

st.info(
    "Allow camera access when your browser asks for permission. "
    "Keep your hand visible and hold each sign steadily."
)

# Start the browser webcam.
webrtc_streamer(
    key="sign-language-camera",
    video_processor_factory=BrowserVideoProcessor,
    media_stream_constraints={
        "video": {
            "width":{"ideal":1280},
            "height":{"ideal": 720},
            "frameRate":{"ideal":24},
            "facingMode": "user",
         },
        "audio": False,
    },
    async_processing=True,
)

st.divider()

st.subheader("Learning Mode")
st.write(
    "Practice and guided feedback can be added after "
    "the live recognition workflow is verified."
)

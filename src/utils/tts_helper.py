import html
import uuid
import streamlit as st
from src.data.translations import get_spoken_text

def speak_text(text: str, language: str = "English"):
    """
    Triggers native browser Text-to-Speech using the Web Speech API.
    Uses st.markdown with a unique script injection so the speech runs in
    the main page context (avoiding the sandboxed iframe that
    st.components.v1.html uses, which blocks cross-origin audio).
    """
    if not text or text in ("Waiting for camera", "No hand detected", "Uncertain", "Waiting for video"):
        st.info("No active sign to speak.")
        return

    spoken = get_spoken_text(text, language)
    tts_lang = "hi-IN" if language == "Hindi" else "en-US"
    escaped_text = html.escape(spoken).replace('"', '&quot;')
    # Unique id prevents Streamlit from deduplicating the HTML across reruns
    uid = uuid.uuid4().hex[:10]

    st.markdown(
        f"""
        <div id="tts-{uid}" style="display:none;"></div>
        <script>
        (function() {{
            var synth = window.speechSynthesis;
            if (!synth) return;
            synth.cancel();
            function doSpeak() {{
                var u = new SpeechSynthesisUtterance("{escaped_text}");
                u.lang = "{tts_lang}";
                u.rate = 0.9;
                synth.speak(u);
            }}
            // Voices may load asynchronously; wait briefly if needed.
            if (synth.getVoices().length > 0) {{
                doSpeak();
            }} else {{
                synth.onvoiceschanged = function() {{ doSpeak(); }};
                // Fallback: speak after a short delay even if event doesn't fire.
                setTimeout(doSpeak, 250);
            }}
        }})();
        </script>
        """,
        unsafe_allow_html=True,
    )
    st.toast(f"🔊 Spoken: {spoken} ({language})")

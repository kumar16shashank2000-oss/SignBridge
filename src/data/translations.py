# Controlled Multilingual Translation Mapping (English <-> Hindi)
# Real-Time Sign Language Communication and Learning Assistant

STATIC_HINDI_MAP = {
    # Letters (Fingerspelling phonetic representations)
    "A": "ए (A)",
    "B": "बी (B)",
    "C": "सी (C)",
    "D": "डी (D)",
    "E": "ई (E)",

    # Digits
    "0": "शून्य (0)",
    "1": "एक (1)",
    "2": "दो (2)",
    "3": "तीन (3)",
    "4": "चार (4)",
    "5": "पाँच (5)",
    "6": "छह (6)",
    "7": "सात (7)",
    "8": "आठ (8)",
    "9": "नौ (9)",

    # Status Strings
    "No hand detected": "कोई हाथ नहीं दिखा",
    "Show hand to camera": "हाथ कैमरे के सामने लाएं",
    "Sign recognized": "संकेत पहचाना गया",
    "Hold the sign steadily": "संकेत को स्थिर रखें",
    "Uncertain": "अनिश्चित",
    "Waiting for camera": "कैमरे की प्रतीक्षा है",
    "Start the camera and show a hand": "कैमरा शुरू करें और हाथ दिखाएं",
}

DYNAMIC_HINDI_MAP = {
    "Bear": "भालू (Bear)",
    "Break": "विराम / टूटना (Break)",
    "Brinjal": "बैंगन (Brinjal)",
    "Budget": "बजट (Budget)",
    "Busy": "व्यस्त (Busy)",
    "Cabbage": "पत्तागोभी (Cabbage)",
    "Carrot": "गाजर (Carrot)",
    "Cauliflower": "फूलगोभी (Cauliflower)",
    "Chilli": "मिर्च (Chilli)",
    "Clean": "साफ़ करना (Clean)",
    "Close": "बंद करना (Close)",
    "Come": "आना (Come)",
    "Cook": "पकाना (Cook)",
    "Crocodile": "मगरमच्छ (Crocodile)",
    "Cry": "रोना (Cry)",
    "Cucumber": "खीरा (Cucumber)",
    "Deer": "हिरण (Deer)",
    "Drink": "पीना (Drink)",
    "Elephant": "हाथी (Elephant)",
    "Exam": "परीक्षा (Exam)",
    "Fedup": "तंग आ जाना (Fedup)",
    "Fever": "बुखार (Fever)",
    "Giraffe": "जिराफ़ (Giraffe)",
    "Give": "देना (Give)",
    "Good Morning": "सुप्रभात (Good Morning)",
    "Good afternoon": "शुभ दोपहर (Good afternoon)",
    "Hello": "नमस्ते (Hello)",
    "Hug": "गले लगाना (Hug)",
    "Injury": "चोट (Injury)",
    "Interview": "साक्षात्कार (Interview)",
    "Jump": "कूदना (Jump)",
    "Karnataka": "कर्नाटक (Karnataka)",
    "Key": "चाबी (Key)",
    "Knife": "चाकू (Knife)",
    "Lemon": "नींबू (Lemon)",
    "Lion": "शेर (Lion)",
    "Man": "पुरुष (Man)",
    "Maths": "गणित (Maths)",
    "Maybe": "शायद (Maybe)",
    "Monkey": "बंदर (Monkey)",
    "Onion": "प्याज़ (Onion)",
    "Peacock": "मोर (Peacock)",
    "Pigeon": "कबूतर (Pigeon)",
    "Pour": "डालना (Pour)",
    "Radish": "मूली (Radish)",
    "Sparrow": "गौरैया (Sparrow)",
    "Still": "स्थिर (Still)",
    "Switch": "स्विच (Switch)",
    "Tea": "चाय (Tea)",
    "Temple": "मंदिर (Temple)",
    "Thank you": "धन्यवाद (Thank you)",
    "Tiger": "बाघ (Tiger)",
    "Turtle": "कछुआ (Turtle)",
    "Umbrella": "छाता (Umbrella)",
    "Uncle": "चाचा / अंकल (Uncle)",
    "Vegetables": "सब्जियाँ (Vegetables)",
    "Volcano": "ज्वालामुखी (Volcano)",
    "What is your Name": "आपका नाम क्या है (What is your Name)",
    "Wife": "पत्नी (Wife)",
    "Writer": "लेखक (Writer)",
    "Wrong": "गलत (Wrong)",
}

# Clean spoken representations for TTS (avoids pronouncing English parentheses)
SPOKEN_HINDI_MAP = {
    "A": "ए",
    "B": "बी",
    "C": "सी",
    "D": "डी",
    "E": "ई",
    "0": "शून्य",
    "1": "एक",
    "2": "दो",
    "3": "तीन",
    "4": "चार",
    "5": "पाँच",
    "6": "छह",
    "7": "सात",
    "8": "आठ",
    "9": "नौ",
    "Hello": "नमस्ते",
    "Thank you": "धन्यवाद",
    "Good Morning": "सुप्रभात",
    "Good afternoon": "शुभ दोपहर",
    "Drink": "पीना",
    "Come": "आना",
    "Cook": "पकाना",
    "Clean": "साफ़ करना",
    "Close": "बंद करना",
    "Bear": "भालू",
    "Break": "विराम",
    "Brinjal": "बैंगन",
    "Budget": "बजट",
    "Busy": "व्यस्त",
    "Cabbage": "पत्तागोभी",
    "Carrot": "गाजर",
    "Cauliflower": "फूलगोभी",
    "Chilli": "मिर्च",
    "Crocodile": "मगरमच्छ",
    "Cry": "रोना",
    "Cucumber": "खीरा",
    "Deer": "हिरण",
    "Elephant": "हाथी",
    "Exam": "परीक्षा",
    "Fedup": "तंग आ जाना",
    "Fever": "बुखार",
    "Giraffe": "जिराफ़",
    "Give": "देना",
    "Hug": "गले लगाना",
    "Injury": "चोट",
    "Interview": "साक्षात्कार",
    "Jump": "कूदना",
    "Karnataka": "कर्नाटक",
    "Key": "चाबी",
    "Knife": "चाकू",
    "Lemon": "नींबू",
    "Lion": "शेर",
    "Man": "पुरुष",
    "Maths": "गणित",
    "Maybe": "शायद",
    "Monkey": "बंदर",
    "Onion": "प्याज़",
    "Peacock": "मोर",
    "Pigeon": "कबूतर",
    "Pour": "डालना",
    "Radish": "मूली",
    "Sparrow": "गौरैया",
    "Still": "स्थिर",
    "Switch": "स्विच",
    "Tea": "चाय",
    "Temple": "मंदिर",
    "Tiger": "बाघ",
    "Turtle": "कछुआ",
    "Umbrella": "छाता",
    "Uncle": "चाचा",
    "Vegetables": "सब्जियाँ",
    "Volcano": "ज्वालामुखी",
    "What is your Name": "आपका नाम क्या है",
    "Wife": "पत्नी",
    "Writer": "लेखक",
    "Wrong": "गलत",
}


def translate_sign(sign_text: str, target_language: str = "English") -> str:
    """
    Controlled vocabulary lookup for English and Hindi.
    If Hindi is selected, returns Hindi translation with original English for clarity.
    If no translation is available or English is selected, returns original label.
    """
    if not sign_text or target_language == "English":
        return sign_text

    # Check Static Map
    if sign_text in STATIC_HINDI_MAP:
        return STATIC_HINDI_MAP[sign_text]

    # Check Dynamic Map
    if sign_text in DYNAMIC_HINDI_MAP:
        return DYNAMIC_HINDI_MAP[sign_text]

    # Fallback to original text (do not invent translations)
    return sign_text


def get_spoken_text(sign_text: str, target_language: str = "English") -> str:
    """Return phonetic text to speak via Text-to-Speech."""
    if not sign_text:
        return ""

    if target_language == "Hindi":
        return SPOKEN_HINDI_MAP.get(sign_text, sign_text)

    return sign_text

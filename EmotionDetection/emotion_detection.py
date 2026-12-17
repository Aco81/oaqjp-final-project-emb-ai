import requests


def emotion_detector(text_to_analyze):
    """Return the raw response from Watson NLP Emotion Predict."""
    url = (
        "https://sn-watson-emotion.labs.skills.network"
        "/v1/watson.runtime.nlp.v1/NlpService/EmotionPredict"
    )
    headers = {
        "grpc-metadata-mm-model-id": "emotion_aggregated-workflow_lang_en_stock"
    }
    payload = {"raw_document": {"text": text_to_analyze}}
    response = requests.post(url, headers=headers, json=payload, timeout=30)
    if response.status_code == 400:
        return dict.fromkeys(("anger", "disgust", "fear", "joy", "sadness", "dominant_emotion"))
    response.raise_for_status()
    scores = response.json()["emotionPredictions"][0]["emotion"]
    emotions = {name: scores[name] for name in ("anger", "disgust", "fear", "joy", "sadness")}
    return {**emotions, "dominant_emotion": max(emotions, key=emotions.get)}

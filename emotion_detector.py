from deepface import DeepFace
import numpy as np

def detect_emotion(frame: np.ndarray) -> str:
    """
    Detect dominant emotion from a given frame (numpy image).
    
    Args:
        frame: The input image as a NumPy array.
    
    Returns:
        string: The dominant emotion name or 'neutral' if detection fails.
    """
    try:
        # DeepFace.analyze can directly process a NumPy array.
        analysis = DeepFace.analyze(
            img_path=frame, 
            actions=['emotion'],
            enforce_detection=False
        )
        
        # In newer versions, analyze returns a list of results.
        if isinstance(analysis, list) and analysis:
            # We are interested in the first (or only) face detected
            emotion_data = analysis[0]['emotion']
            dominant_emotion = analysis[0]['dominant_emotion']
            
            # Get the confidence score of the dominant emotion
            confidence = emotion_data[dominant_emotion]
            
            # Return the dominant emotion only if confidence is high
            if confidence > 60:  # Threshold set to 60%
                return dominant_emotion
            else:
                return "neutral"
        
        elif isinstance(analysis, dict):
            # Fallback for older DeepFace versions
            emotion_data = analysis['emotion']
            dominant_emotion = analysis['dominant_emotion']
            confidence = emotion_data[dominant_emotion]
            if confidence > 60:
                return dominant_emotion
            else:
                return "neutral"
        else:
            return "neutral"
            
    except Exception as e:
        print(f"❌ Emotion detection error: {e}")
        return "neutral"

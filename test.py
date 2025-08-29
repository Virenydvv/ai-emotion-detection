import cv2
import numpy as np
from emotion_detector import detect_emotion

# The main application would capture the frame first.
# For testing purposes, let's create a dummy frame.
# In a real scenario, this would come from cv2.VideoCapture(0).read()
dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
# Let's say we put a face on this dummy frame
# (This part is just for demonstration, as you can't put a face on a black image)

# The emoji map is fine as is
emoji_map = {
    'happy': '😄',
    'sad': '😢',
    'angry': '😠',
    'surprise': '😲',
    'fear': '😨',
    'disgust': '🤢',
    'neutral': '😐'
}

def test_emotion_detection(image_frame):
    """
    Test the emotion detection function with a given image frame.
    """
    # Step 1: Detect emotion
    emotion = detect_emotion(image_frame)

    # Step 2: Get emoji
    emoji = emoji_map.get(emotion, '❓')

    # Step 3: Display
    print(f"Detected Emotion: {emotion} {emoji}")
    
    return emotion, emoji

# --- Example Usage ---
if __name__ == "__main__":
    # Load a sample image for testing
    # Replace this with a path to a real image with a face
    try:
        sample_frame = cv2.imread("sample_face.jpg")
        if sample_frame is None:
            print("Error: Could not load sample_face.jpg. Please provide an image file.")
        else:
            detected_emotion, detected_emoji = test_emotion_detection(sample_frame)
            print(f"Test complete. Result: {detected_emotion} {detected_emoji}")
    except Exception as e:
        print(f"An error occurred during testing: {e}")
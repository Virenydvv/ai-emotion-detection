import cv2
import matplotlib.pyplot as plt
from emotion_detector import detect_emotion
from image_generator import generate_3d_emotion_image
from test import emoji_map, playlists


def run_pipeline(image_path="captured.jpg"):
    # Step 1: Detect Emotion
    emotion = detect_emotion(image_path)

    # Step 2: Generate 3D Image
    image_file = generate_3d_emotion_image(emotion, image_path)

    # Step 3: Get Emoji
    emoji = emoji_map.get(emotion, "❓")

    # Step 4: Recommend Playlist
    playlist = playlists.get(emotion, ["Default Track 1", "Default Track 2"])

    # Step 5: Show Output in Terminal
    print("=" * 50)
    print(f"🎭 Detected Emotion: {emotion} {emoji}")
    print(f"🖼️ 3D Image Generated: {image_file}")
    print("🎶 Recommended Playlist:")
    for track in playlist:
        print(f"   - {track}")
    print("=" * 50)

    # Step 6: Display Split Screen (Original + 3D Generated)
    original = cv2.imread(image_path)
    generated = cv2.imread(image_file)

    if original is not None and generated is not None:
        # Convert BGR → RGB for matplotlib
        original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
        generated = cv2.cvtColor(generated, cv2.COLOR_BGR2RGB)

        # Plot side by side
        plt.figure(figsize=(10, 5))

        plt.subplot(1, 2, 1)
        plt.imshow(original)
        plt.title("📷 Captured Image")
        plt.axis("off")

        plt.subplot(1, 2, 2)
        plt.imshow(generated)
        plt.title(f"🖼️ 3D {emotion.capitalize()} Image")
        plt.axis("off")

        plt.show()


# Run
if __name__ == "__main__":
    run_pipeline("captured.jpg")

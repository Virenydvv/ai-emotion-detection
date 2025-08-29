import cv2
import numpy as np
from threading import Thread
import time
import os

# Import the main functions from your other files
from image_generator import generate_3d_emotion_image
from emotion_detector import detect_emotion 

# Global variables to manage the state of the application
generated_image_filename = None
captured_frame = None
is_processing = False
current_emotion = "neutral"
display_message = "Press 'c' to capture"
right_side_message = ""
animation_frames = []
animation_index = 0

def generate_image_async(emotion, frame):
    """
    Starts a new thread to generate the image without blocking the main loop.
    """
    global generated_image_filename, is_processing, display_message, right_side_message, animation_frames
    
    print("Starting image generation...")
    right_side_message = "Generating 3D Animation..."
    
    # Call the image generation function, which now saves frames to a folder
    generated_image_filename = generate_3d_emotion_image(emotion, frame)
    
    print(f"Animation generation finished: {generated_image_filename}")
    right_side_message = "Animation generated!"
    
    # Load the generated frames with the correct path
    frames_path = "generated_frames"
    if os.path.exists(frames_path):
        animation_frames = [cv2.imread(os.path.join(frames_path, f)) for f in sorted(os.listdir(frames_path))]
    
    is_processing = False # Set the flag to false when processing is complete

def main():
    """
    The main application loop for real-time processing.
    """
    global generated_image_filename, captured_frame, is_processing, current_emotion, display_message, right_side_message, animation_frames, animation_index
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Error: Could not open webcam.")
        return

    cv2.namedWindow('Real-time Emotion 3D')
    
    last_emotion_check_time = time.time()
    
    while True:
        if not is_processing and captured_frame is None:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)

            if time.time() - last_emotion_check_time > 3:
                emotion_result = detect_emotion(frame)
                if emotion_result:
                    current_emotion = emotion_result
                last_emotion_check_time = time.time()

            cv2.putText(frame, f"Emotion: {current_emotion}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(frame, display_message, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2, cv2.LINE_AA)
        
        elif is_processing:
            frame = captured_frame
            cv2.putText(frame, "Processing...", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2, cv2.LINE_AA)
        
        else:
            frame = captured_frame
            cv2.putText(frame, "Press 'q' to quit", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2, cv2.LINE_AA)


        # Create a blank canvas for the right side
        right_side_image = np.zeros((frame.shape[0], frame.shape[1], 3), dtype=np.uint8)
        
        # Display animation or message on the right side
        if animation_frames:
            # Resize the animation frames to match the original frame's dimensions
            right_side_image = cv2.resize(animation_frames[animation_index], (frame.shape[1], frame.shape[0]))
            animation_index = (animation_index + 1) % len(animation_frames)
            time.sleep(0.2) # Adjust this for animation speed
        elif right_side_message:
            text_size, _ = cv2.getTextSize(right_side_message, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)
            text_x = (right_side_image.shape[1] - text_size[0]) // 2
            text_y = (right_side_image.shape[0] + text_size[1]) // 2
            cv2.putText(right_side_image, right_side_message, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2, cv2.LINE_AA)

        # Create a combined image for the split screen
        combined_image = np.hstack((frame, right_side_image))

        cv2.imshow('Real-time Emotion 3D', combined_image)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('c') and not is_processing and captured_frame is None:
            captured_frame = frame.copy()
            is_processing = True
            
            thread = Thread(target=generate_image_async, args=(current_emotion, captured_frame))
            thread.start()
        
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import math
import os

# Define the custom skeleton connection joints to draw our hand tracking lines manually
# (Since mp.solutions.drawing_utils is deprecated/not available in Python 3.13)
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),              # Thumb joints
    (5, 6), (6, 7), (7, 8),                      # Index finger joints
    (9, 10), (10, 11), (11, 12),                 # Middle finger joints
    (13, 14), (14, 15), (15, 16),                # Ring finger joints
    (17, 18), (18, 19), (19, 20),                # Pinky joints
    (0, 5), (5, 9), (9, 13), (13, 17), (0, 17)   # Palm boundaries
]

def calculate_distance(p1, p2):
    """Calculate Euclidean distance between two 3D landmarks."""
    return math.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2 + (p1.z - p2.z)**2)

def interpret_landmarks(hand_lms, hand_label):
    """
    Decodes the 21 hand landmarks into Sign Language symbols/numbers based on finger open/close states.
    Returns: (symbol_label, description_text)
    """
    # Determine if fingers are open or closed
    # In image space, the y-axis increases downwards, so a higher point has a LOWER y value.
    index_open = hand_lms[8].y < hand_lms[6].y
    middle_open = hand_lms[12].y < hand_lms[10].y
    ring_open = hand_lms[16].y < hand_lms[14].y
    pinky_open = hand_lms[20].y < hand_lms[18].y
    
    # For thumb: check if it's extended outwards relative to the thumb IP joint.
    # We look at the x-coordinate difference depending on whether it's the Left or Right hand.
    if hand_label == "Right":
        thumb_open = hand_lms[4].x > hand_lms[3].x
    else:
        thumb_open = hand_lms[4].x < hand_lms[3].x

    # Count total open fingers
    fingers_state = [thumb_open, index_open, middle_open, ring_open, pinky_open]
    num_open = sum(fingers_state)
    
    # --- RULE-BASED GESTURE CLASSIFIER ---
    # L Sign: Thumb and Index open
    if thumb_open and index_open and not middle_open and not ring_open and not pinky_open:
        return "L", "Letter 'L' / Pointing"
        
    # Y Sign: Thumb and Pinky open (Hang Loose)
    elif thumb_open and pinky_open and not index_open and not middle_open and not ring_open:
        return "Y", "Letter 'Y' (Hang Loose)"
        
    # V / Peace Sign: Index and Middle open
    elif index_open and middle_open and not thumb_open and not ring_open and not pinky_open:
        return "V", "Number 2 / Peace Sign"
        
    # F / OK Sign: Thumb and Index tips close, Middle, Ring, Pinky open
    # We check if the distance between Thumb Tip (4) and Index Tip (8) is very small.
    elif calculate_distance(hand_lms[4], hand_lms[8]) < 0.04:
        if middle_open and ring_open and pinky_open:
            return "F / OK", "Letter 'F' / OK Sign"
            
    # I Love You (ILY) Sign: Thumb, Index, Pinky open
    if thumb_open and index_open and pinky_open and not middle_open and not ring_open:
        return "ILY", "Sign for 'I Love You'"
        
    # Rock Sign (Sign of the horns): Index and Pinky open
    elif index_open and pinky_open and not thumb_open and not middle_open and not ring_open:
        return "Rock", "Rock On Gesture"

    # Default to simple numbers based on open fingers count
    if num_open == 5:
        return "5", "Five Fingers (Hello/Open Palm)"
    elif num_open == 4 and not thumb_open:
        return "4", "Number 4"
    elif num_open == 3 and not thumb_open and not pinky_open:
        return "3", "Number 3"
    elif num_open == 1:
        if index_open:
            return "1", "Number 1"
        elif thumb_open:
            return "Thumb", "Thumbs Up!"
    elif num_open == 0:
        return "0", "Fist / Number 0"
        
    return "Unknown", "Show a clear gesture"

def main():
    model_path = "hand_landmarker.task"
    
    if not os.path.exists(model_path):
        print(f"Error: Model file '{model_path}' not found.")
        print("Please ensure you have downloaded the model asset file successfully.")
        return

    # Setup the MediaPipe Hands Task configurations
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1
    )
    
    print("Initializing Hand Landmarker detector...")
    detector = vision.HandLandmarker.create_from_options(options)

    # Initialize video capture
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam. Make sure your camera is connected and not in use.")
        return
        
    print("\n" + "="*50)
    print("Sign Language and Gesture Detection Application (v2)")
    print("Press 'q' in the window to quit.")
    print("="*50 + "\n")
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            print("Ignoring empty camera frame.")
            continue
            
        # Flip the frame horizontally for a natural mirror-view look
        frame = cv2.flip(frame, 1)
        h, w, c = frame.shape
        
        # Convert the BGR frame to RGB format
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Create a MediaPipe Image object from the continuous RGB frame
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Run detection
        detection_result = detector.detect(mp_image)
        
        # Process results if a hand was detected
        if detection_result.hand_landmarks:
            # We configure num_hands=1, so we take the first detected hand
            hand_lms = detection_result.hand_landmarks[0]
            handedness = detection_result.handedness[0][0]
            
            # Retrieve hand label ("Left" or "Right") safely
            hand_label = getattr(handedness, 'category_name', getattr(handedness, 'display_name', "Right"))
            
            # 1. Draw hand skeleton lines (Red)
            for start_idx, end_idx in CONNECTIONS:
                p1 = hand_lms[start_idx]
                p2 = hand_lms[end_idx]
                pt1 = (int(p1.x * w), int(p1.y * h))
                pt2 = (int(p2.x * w), int(p2.y * h))
                cv2.line(frame, pt1, pt2, (0, 0, 255), 2)
                
            # 2. Draw joints (Green points)
            for lm in hand_lms:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)
                
            # 3. Interpret gestures and show text
            symbol, description = interpret_landmarks(hand_lms, hand_label)
            
            # Render labels on screen
            cv2.putText(frame, f"Symbol: {symbol}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, description, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        else:
            cv2.putText(frame, "Show your hand", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, cv2.LINE_AA)
            
        # Display output in window
        cv2.imshow("Hand Sign Language Reader", frame)
        
        # Break out of loop if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    # Release resources
    cap.release()
    cv2.destroyAllWindows()
    detector.close()

if __name__ == "__main__":
    main()

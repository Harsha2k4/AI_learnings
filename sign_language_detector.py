# pyrefly: ignore [missing-import]
import cv2
# pyrefly: ignore [missing-import]
import mediapipe as mp
import math

# Initialize MediaPipe Hands helper classes
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Create a hands detection object
# min_detection_confidence: detection threshold (0 to 1)
# min_tracking_confidence: tracking threshold (0 to 1)
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

def calculate_distance(p1, p2):
    """Calculate Euclidean distance between two 3D landmarks."""
    return math.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2 + (p1.z - p2.z)**2)

def interpret_landmarks(hand_landmarks, handedness):
    """
    Decodes hand landmarks into Sign Language symbols/numbers based on finger positions.
    Returns the detected label and a brief description.
    """
    # 1. Get landmarks list
    lm = hand_landmarks.landmark
    
    # Check handedness (Left vs Right hand)
    # MediaPipe class labels are mirrored (i.e. right hand is labeled Left, left hand is labeled Right)
    hand_label = handedness.classification[0].label
    
    # 2. Determine if fingers are open or closed
    # For index, middle, ring, pinky: open if tip is higher (lower y) than PIP joint.
    # Note: in screen space, y decreases as you go UP.
    index_open = lm[mp_hands.HandLandmark.INDEX_FINGER_TIP].y < lm[mp_hands.HandLandmark.INDEX_FINGER_PIP].y
    middle_open = lm[mp_hands.HandLandmark.MIDDLE_FINGER_TIP].y < lm[mp_hands.HandLandmark.MIDDLE_FINGER_PIP].y
    ring_open = lm[mp_hands.HandLandmark.RING_FINGER_TIP].y < lm[mp_hands.HandLandmark.RING_FINGER_PIP].y
    pinky_open = lm[mp_hands.HandLandmark.PINKY_TIP].y < lm[mp_hands.HandLandmark.PINKY_PIP].y
    
    # For thumb: it depends on hand label (Left or Right)
    # A simple way is comparing the thumb tip X coordinate with the thumb IP joint.
    # If Right hand (labeled "Right"): thumb is open if tip is to the right of IP.
    # If Left hand (labeled "Left"): thumb is open if tip is to the left of IP.
    # To be more robust, we can check distance to INDEX_FINGER_MCP.
    thumb_ip = lm[mp_hands.HandLandmark.THUMB_IP]
    thumb_tip = lm[mp_hands.HandLandmark.THUMB_TIP]
    
    if hand_label == "Right":
        thumb_open = thumb_tip.x > thumb_ip.x
    else:
        thumb_open = thumb_tip.x < thumb_ip.x

    # 3. Rule-based Sign / Gesture Classification
    # Count open fingers
    fingers_state = [thumb_open, index_open, middle_open, ring_open, pinky_open]
    num_open = sum(fingers_state)
    
    # Define Sign Rules
    # L Sign: Thumb and Index open
    if thumb_open and index_open and not middle_open and not ring_open and not pinky_open:
        return "L", "Letter 'L' / Pointing"
        
    # Y Sign: Thumb and Pinky open
    elif thumb_open and pinky_open and not index_open and not middle_open and not ring_open:
        return "Y", "Letter 'Y' (Hang Loose)"
        
    # V / Peace Sign: Index and Middle open
    elif index_open and middle_open and not thumb_open and not ring_open and not pinky_open:
        return "V", "Number 2 / Peace Sign"
        
    # ASL OK Sign or Letter 'F': Thumb and Index tips close, Middle, Ring, Pinky open
    # We measure distance between thumb tip and index tip
    elif calculate_distance(lm[mp_hands.HandLandmark.THUMB_TIP], lm[mp_hands.HandLandmark.INDEX_FINGER_TIP]) < 0.04:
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

# Main Webcam Loop
def main():
    # Use cv2.VideoCapture(0) to read from default web camera
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam. Make sure your camera is connected and not in use.")
        return
        
    print("\n" + "="*50)
    print("Sign Language and Gesture Detection Application")
    print("Press 'q' in the window to quit.")
    print("="*50 + "\n")
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            print("Ignoring empty camera frame.")
            continue
            
        # Flip the frame horizontally for a natural mirror-view look
        frame = cv2.flip(frame, 1)
        
        # Convert BGR frame to RGB for MediaPipe processing
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process the frame and find hands
        results = hands.process(rgb_frame)
        
        # If any hand is detected
        if results.multi_hand_landmarks and results.multi_handedness:
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                # 1. Draw hand skeleton overlay on frame
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                    mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2)
                )
                
                # 2. Get decoded sign language symbol
                symbol, description = interpret_landmarks(hand_landmarks, handedness)
                
                # 3. Display the symbol text on the screen
                cv2.putText(
                    frame, 
                    f"Symbol: {symbol}", 
                    (10, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    1.5, 
                    (0, 255, 0), 
                    3, 
                    cv2.LINE_AA
                )
                
                cv2.putText(
                    frame, 
                    description, 
                    (10, 90), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    0.8, 
                    (255, 255, 255), 
                    2, 
                    cv2.LINE_AA
                )
        else:
            # Inform user to show hand when none are detected
            cv2.putText(
                frame, 
                "Show your hand", 
                (10, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                1.0, 
                (0, 0, 255), 
                2, 
                cv2.LINE_AA
            )

        # Show frame in a GUI window
        cv2.imshow("Hand Sign Language Reader", frame)
        
        # Break loop if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    # Clean up and release camera resources
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

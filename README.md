# DriveGuard-AI
AI powered driver drowsiness detection system and voice assistant using google gemini that detects driver drowsiness using computer vision and prevents accidents with real-time alerts. It also features a hands-free voice assistant powered by the Google Gemini API, enabling safe interaction, navigation, and smart assistance while driving.
# ================================
# 🚗 Smart Driver Drowsiness Detection System
# AI + Voice Assistant + Gemini API
# ================================

# ----------- IMPORT LIBRARIES -----------
import cv2                      # For camera & image processing
import pyttsx3                  # For voice assistant
import time
import google.generativeai as genai   # Gemini API

# ----------- SETUP VOICE ENGINE -----------
engine = pyttsx3.init()

def speak(text):
    """
    Function to convert text to speech
    """
    engine.say(text)
    engine.runAndWait()

# ----------- SETUP GEMINI API -----------
def setup_gemini(api_key):
    """
    Configure Gemini API using your API key
    """
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-pro")
    return model

def ask_gemini(model, prompt):
    """
    Send prompt to Gemini and get response
    """
    response = model.generate_content(prompt)
    return response.text

# ----------- DROWSINESS DETECTION FUNCTION -----------
def detect_drowsiness():
    """
    Detects whether eyes are open or closed using OpenCV
    Returns True if drowsy, False otherwise
    """

    # Start webcam
    cap = cv2.VideoCapture(0)

    # Load eye detection model (Haar Cascade)
    eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

    closed_eyes_frames = 0   # Counter for closed eyes
    threshold = 15           # Frames threshold (adjust if needed)

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        # Convert frame to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect eyes
        eyes = eye_cascade.detectMultiScale(gray, 1.3, 5)

        # Draw rectangles around eyes
        for (x, y, w, h) in eyes:
            cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)

        # If no eyes detected → possibly closed
        if len(eyes) == 0:
            closed_eyes_frames += 1
        else:
            closed_eyes_frames = 0

        # Show camera window
        cv2.imshow("Drowsiness Detection", frame)

        # If eyes closed for too long → drowsy
        if closed_eyes_frames > threshold:
            cap.release()
            cv2.destroyAllWindows()
            return True

        # Press 'q' to exit manually
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    return False

# ----------- MAIN PROGRAM -----------
def main():
    """
    Main function to run the system
    """

    # 🔑 Replace with your Gemini API key
    API_KEY = "YOUR_GEMINI_API_KEY"

    # Setup Gemini model
    model = setup_gemini(API_KEY)

    speak("Drowsiness detection system started")

    while True:
        # Check drowsiness
        is_drowsy = detect_drowsiness()

        if is_drowsy:
            # Basic alert
            speak("Warning! You are feeling sleepy. Please wake up!")

            # Ask Gemini for motivational message
            prompt = "Give a short alert message to wake up a sleepy driver"
            response = ask_gemini(model, prompt)

            # Speak AI response
            speak(response)

            # Small delay before restarting
            time.sleep(2)

# ----------- RUN PROGRAM -----------
if __name__ == "__main__":
    main()

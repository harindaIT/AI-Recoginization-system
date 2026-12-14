
import cv2
import numpy as np
import tensorflow as tf
import subprocess
import os
import time
from datetime import datetime
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ==========================================
# 1. LOAD AI MODEL
# ==========================================

MODEL_PATH = "models/object_recognition.keras"

model = tf.keras.models.load_model(MODEL_PATH)

print("AI model loaded successfully!")


# ==========================================
# 2. OBJECT INFORMATION
# ==========================================

object_information = {
    0: {
        "name": "Bottle",
        "role": "Used for storing liquids"
    },
    1: {
        "name": "Cup",
        "role": "Used for drinking"
    },
    2: {
        "name": "Phone",
        "role": "Used for communication"
    }
}

CONFIDENCE_THRESHOLD = 0.60

SAVE_FOLDER = "captured_images"

os.makedirs(SAVE_FOLDER, exist_ok=True)


# ==========================================
# 3. WINDOWS VOICE RESPONSE
# ==========================================

def speak(message):

    try:

        print("\nVOICE:", message)

        powershell_code = r"""
        $ErrorActionPreference = 'Stop'

        Add-Type -AssemblyName System.Speech

        $speaker = New-Object System.Speech.Synthesis.SpeechSynthesizer

        $speaker.Rate = 0
        $speaker.Volume = 100

        $message = [Console]::In.ReadToEnd()

        $speaker.Speak($message)

        $speaker.Dispose()
        """

        subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                powershell_code
            ],
            input=message,
            text=True,
            encoding="utf-8",
            check=True,
            creationflags=subprocess.CREATE_NO_WINDOW
        )

        print("Voice response completed.")

    except subprocess.CalledProcessError as error:

        print("Windows speech error:", error)

    except Exception as error:

        print("Voice error:", error)


# ==========================================
# 4. IMAGE PREPROCESSING
# ==========================================

def prepare_image(frame):

    image = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    image = cv2.resize(
        image,
        (224, 224)
    )

    image = np.array(
        image,
        dtype=np.float32
    )

    image = np.expand_dims(
        image,
        axis=0
    )

    image = preprocess_input(image)

    return image


# ==========================================
# 5. OBJECT RECOGNITION
# ==========================================

def recognize_object(frame):

    image = prepare_image(frame)

    predictions = model.predict(
        image,
        verbose=0
    )[0]

    predicted_id = int(np.argmax(predictions))

    confidence = float(np.max(predictions))

    if confidence >= CONFIDENCE_THRESHOLD:

        information = object_information[predicted_id]

        decision = 1

        name = information["name"]

        role = information["role"]

    else:

        decision = 0

        name = "I don't know this object"

        role = ""

    return decision, name, role, confidence


# ==========================================
# 6. DISPLAY RESULT
# ==========================================

def display_result(frame, decision, name, role, confidence):

    result_image = frame.copy()

    color = (
        (0, 255, 0)
        if decision == 1
        else (0, 0, 255)
    )

    cv2.putText(
        result_image,
        f"{decision} - {name}",
        (10, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2
    )

    if role:

        cv2.putText(
            result_image,
            role,
            (10, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

    cv2.putText(
        result_image,
        f"Confidence: {confidence * 100:.2f}%",
        (10, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.imshow(
        "Recognition Result",
        result_image
    )


# ==========================================
# 7. OPEN CAMERA
# ==========================================

camera = cv2.VideoCapture(0)

if not camera.isOpened():

    print("Error: Camera could not open.")

else:

    print("\n===================================")
    print("       AI OBJECT RECOGNITION")
    print("===================================")
    print("SPACE = Capture and recognize")
    print("Q     = Exit application")
    print("===================================")

    running = True

    try:

        while running:

            success, frame = camera.read()

            if not success:

                print("Camera reading failed.")

                break

            # Camera preview
            cv2.putText(
                frame,
                "SPACE: Capture | Q: Exit",
                (10, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.imshow(
                "AI Object Recognition System",
                frame
            )

            key = cv2.waitKey(1) & 0xFF

            # ==================================
            # EXIT APPLICATION
            # ==================================

            if key == ord("q"):

                running = False

                break

            # ==================================
            # CAPTURE IMAGE
            # ==================================

            elif key == 32:

                captured_image = frame.copy()

                filename = datetime.now().strftime(
                    "capture_%Y%m%d_%H%M%S_%f.jpg"
                )

                image_path = os.path.join(
                    SAVE_FOLDER,
                    filename
                )

                cv2.imwrite(
                    image_path,
                    captured_image
                )

                print("\nImage saved:", image_path)

                # ==================================
                # RECOGNIZE OBJECT
                # ==================================

                decision, name, role, confidence = recognize_object(
                    captured_image
                )

                print("\n========== RECOGNITION RESULT ==========")

                print("Decision:", decision)

                print("Object:", name)

                if role:
                    print("Purpose:", role)

                print(
                    f"Confidence: {confidence * 100:.2f}%"
                )

                print("========================================")

                # ==================================
                # DISPLAY RECOGNITION RESULT
                # ==================================

                display_result(
                    captured_image,
                    decision,
                    name,
                    role,
                    confidence
                )

                # ==================================
                # PREPARE VOICE RESPONSE
                # ==================================

                if decision == 1:

                    message = (
                        f"This is a {name}. "
                        f"{role}."
                    )

                else:

                    message = "I don't know this object."

                # ==================================
                # SPEAK EVERY CAPTURED IMAGE
                # ==================================

                speak(message)

                # ==================================
                # RETURN TO CAMERA
                # ==================================

                cv2.destroyWindow("Recognition Result")

                print("\nReady for the next object.")
                print("SPACE = Capture another image")
                print("Q = Exit application")

                time.sleep(0.3)

    finally:

        # ==================================
        # 8. CLOSE APPLICATION
        # ==================================

        camera.release()

        cv2.destroyAllWindows()

        print("\nAI Object Recognition System closed.")

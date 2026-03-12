from picamera2 import Picamera2
import cv2
import numpy as np
import tflite_runtime.interpreter as tflite
import time

# Load labels
with open("labels.txt") as f:
    labels = [line.strip() for line in f.readlines()]

# Load TensorFlow Lite model
interpreter = tflite.Interpreter(
    model_path="mobilenet_v1_1.0_224_quant.tflite"
)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

height = input_details[0]['shape'][1]
width = input_details[0]['shape'][2]

# Initialize camera
picam2 = Picamera2()
picam2.configure(
    picam2.create_preview_configuration(
        main={"size": (320, 240)}
    )
)
picam2.start()

time.sleep(1)

# FPS calculation
prev_time = 0

while True:

    frame = picam2.capture_array()

    # Resize image for model
    img = cv2.resize(frame, (width, height))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    input_data = np.expand_dims(img, axis=0).astype(np.uint8)

    # Run inference
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()

    output = interpreter.get_tensor(output_details[0]['index'])[0]

    idx = np.argmax(output)
    confidence = output[idx] / 255.0
    label = labels[idx]

    # Display prediction
    if confidence > 0.5:
        text = f"{label} ({confidence:.2f})"
        cv2.putText(frame, text, (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,(0,255,0),2)

    # FPS calculation
    current_time = time.time()
    fps = 1/(current_time-prev_time)
    prev_time = current_time

    cv2.putText(frame, f"FPS: {fps:.2f}", (10,60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,(255,0,0),2)

    cv2.imshow("AI Camera - Raspberry Pi Zero 2 W", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()
picam2.stop()

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import cv2
import numpy as np
from ultralytics import YOLO
import io
import base64  # Added this import

app = FastAPI()

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model
fracture_model = YOLO("models/best.pt")

def preprocess_for_fracture(image):
    img_array = np.array(image)
    if len(img_array.shape) == 2:  # Convert grayscale to RGB
        img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
    return img_array

@app.post("/detect-fractures")
async def detect_fractures(file: UploadFile = File(...), confidence: float = 0.5):
    try:
        # Read image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        
        # Process image
        img_array = preprocess_for_fracture(image)
        results = fracture_model(img_array)[0]
        
        # Prepare response
        detections = []
        detected = False
        
        for result in results.boxes.data.tolist():
            x1, y1, x2, y2, score, class_id = result
            if score > confidence:
                detected = True
                cv2.rectangle(img_array, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 3)
                class_name = results.names[int(class_id)].upper()
                label = f"{class_name} {score:.2f}"
                cv2.putText(img_array, label, (int(x1), int(y1) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                detections.append({
                    "type": class_name,
                    "confidence": float(score),
                    "location": [int(x1), int(y1), int(x2), int(y2)]
                })

        # Convert result image to base64
        _, buffer = cv2.imencode('.png', cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB))
        result_image = base64.b64encode(buffer).decode('utf-8')
        
        return {
            "detected": detected,
            "detections": detections,
            "result_image": result_image,
            "original_size": image.size
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
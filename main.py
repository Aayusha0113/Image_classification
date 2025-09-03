from fastapi import FastAPI,  UploadFile, File, Request
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
import uvicorn
import tensorflow as tf
from PIL import Image   
import numpy as np 
import io

app=FastAPI()

model= tf.keras.models.load_model("mlp_model.keras")
class_names=['Flower', 'Bird', 'Human', 'Elephant', 'Car']
images_size=(64,64)
templates=Jinja2Templates(directory="templates")

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    print("serving index.html")
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        image = image.resize(images_size)
        image_array = np.array(image, dtype=np.float32) 
        image_array = np.expand_dims(image_array, axis=0) #shape:(1,64,64,3 for cnn)

        predictions = model.predict(image_array)
        predicted_class = class_names[np.argmax(predictions)]
        confidence = float(np.max(predictions))

        return JSONResponse({
            "class": predicted_class,
            "confidence": confidence
        })

    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

if __name__=="__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8002, reload=True)
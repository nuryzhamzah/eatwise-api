from fastapi import FastAPI, UploadFile, File, HTTPException
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.convnext import preprocess_input
from PIL import Image
import numpy as np
import json, io, requests, os

IMG_SIZE = (224, 224)
USDA_API_KEY = os.environ.get("USDA_API_KEY")

app = FastAPI()

model = load_model("model/best_model.keras")
CLASS_NAMES = json.load(open("model/class_names.json"))

def predict_food(img_bytes):
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    img = img.resize(IMG_SIZE)

    x = np.array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x.astype("float32"))

    probs = model.predict(x, verbose=0)[0]
    idx = int(np.argmax(probs))

    return CLASS_NAMES[idx]

def fetch_usda_nutrition(food_name):
    url = "https://api.nal.usda.gov/fdc/v1/foods/search"
    params = {
        "api_key": USDA_API_KEY,
        "query": food_name,
        "pageSize": 1
    }

    r = requests.get(url, params=params)
    foods = r.json().get("foods", [])
    nutrients = foods[0].get("foodNutrients", [])

    def get(name):
        for n in nutrients:
            if n.get("nutrientName") == name:
                return n.get("value")
        return None

    return {
        "calories": get("Energy"),
        "protein":  get("Protein"),
        "fat":      get("Total lipid (fat)"),
        "carbs":    get("Carbohydrate, by difference")
    }

@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    food = predict_food(await image.read())
    nutrition = fetch_usda_nutrition(food)
    return {"food": food, "nutrition": nutrition}

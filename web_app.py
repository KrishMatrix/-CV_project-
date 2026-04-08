import json
import os
import re
from io import BytesIO

from dotenv import load_dotenv
import streamlit as st
from google import genai
from PIL import Image

load_dotenv()

MODEL_NAME = "gemini-flash-lite-latest"

PROMPT = """
You are a product label reader. Your task is to find and extract the ingredients list from this product packaging image.

Instructions:
- Look for text labeled "Ingredients", "INGREDIENTS", "Zutaten", "Ingredientes", or similar in any language.
- Extract ONLY the ingredient names.
- Remove quantities (e.g. "50g"), percentages (e.g. "2%"), and parentheses content like E-numbers.
- Each ingredient should be a clean, short string.
- If no ingredients list is found, return an empty list.

Return ONLY a valid JSON array of strings. No explanation, no markdown, no extra text.
Example output: ["Water", "Sugar", "Palm Oil", "Salt", "Vitamin C"]
"""


def extract_ingredients(image: Image.Image, api_key: str) -> list:
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=[PROMPT, image],
    )
    raw = response.text.strip()
    raw = re.sub(r"```json|```", "", raw).strip()
    ingredients = json.loads(raw)
    if not isinstance(ingredients, list):
        raise ValueError("Unexpected response format.")
    return [str(item).strip() for item in ingredients if str(item).strip()]


# --- Page config ---
st.set_page_config(page_title="Ingredient Detector", page_icon="🔍", layout="centered")
st.title("🔍 Ingredient Detector")
st.caption("Upload a product photo and extract its ingredients using Gemini Vision.")

# --- API Key ---
api_key = os.getenv("GEMINI_API_KEY", "")
if not api_key:
    api_key = st.text_input("Gemini API Key", type="password", placeholder="AIza...")
    if not api_key:
        st.info("Enter your Gemini API key to get started.")
        st.stop()

# --- Upload ---
uploaded_file = st.file_uploader(
    "Upload product image", type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file:
    image = Image.open(BytesIO(uploaded_file.read()))

    col1, col2 = st.columns([1, 1])
    with col1:
        st.image(image, caption="Uploaded image", use_container_width=True)

    with col2:
        with st.spinner("Extracting ingredients..."):
            try:
                ingredients = extract_ingredients(image, api_key)
            except json.JSONDecodeError:
                st.error("Could not parse Gemini response. Try a clearer image.")
                st.stop()
            except Exception as e:
                st.error(f"Error: {e}")
                st.stop()

        if ingredients:
            st.success(f"Found **{len(ingredients)}** ingredients")
            for i, ing in enumerate(ingredients, 1):
                st.write(f"{i}. {ing}")

            json_str = json.dumps(
                {"ingredient_count": len(ingredients), "ingredients": ingredients},
                indent=2,
                ensure_ascii=False,
            )
            st.download_button(
                "Download JSON",
                data=json_str,
                file_name="ingredients.json",
                mime="application/json",
            )
        else:
            st.warning("No ingredients found. Try a photo that shows the label clearly.")

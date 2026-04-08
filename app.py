import argparse
import json
import re
import sys
from pathlib import Path

from google import genai
from PIL import Image

# --- CONFIG ---
MODEL_NAME = "gemini-flash-lite-latest"  # or "gemini-2.5-pro" for higher accuracy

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


def load_image_as_pil(image_path: str) -> Image.Image:
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if path.suffix.lower() not in [".jpg", ".jpeg", ".png", ".webp"]:
        raise ValueError(f"Unsupported format: {path.suffix}. Use JPG, PNG, or WEBP.")
    return Image.open(path)


def extract_ingredients(image_path: str, api_key: str) -> list:
    client = genai.Client(api_key=api_key)
    image = load_image_as_pil(image_path)

    print(f"[*] Sending image to Gemini ({MODEL_NAME})...")
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=[PROMPT, image]
    )

    raw = response.text.strip()
    raw = re.sub(r"```json|```", "", raw).strip()

    try:
        ingredients = json.loads(raw)
        if not isinstance(ingredients, list):
            raise ValueError("Response is not a list.")
        return [str(item).strip() for item in ingredients if str(item).strip()]
    except json.JSONDecodeError:
        print(f"[!] Could not parse response:\n{raw}")
        return []


def save_results(ingredients: list, output_path: str = "output.json"):
    result = {"ingredient_count": len(ingredients), "ingredients": ingredients}
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"[✓] Results saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Extract ingredients from product packaging using Gemini Vision.")
    parser.add_argument("--image", required=True, help="Path to product image (JPG/PNG/WEBP)")
    parser.add_argument("--api-key", required=True, help="Your Google Gemini API key")
    parser.add_argument("--output", default="output.json", help="Output JSON file (default: output.json)")
    args = parser.parse_args()

    try:
        ingredients = extract_ingredients(args.image, args.api_key)

        if ingredients:
            print(f"\n[✓] Found {len(ingredients)} ingredients:\n")
            for i, ing in enumerate(ingredients, 1):
                print(f"  {i}. {ing}")
        else:
            print("\n[!] No ingredients found in the image.")

        save_results(ingredients, args.output)

    except FileNotFoundError as e:
        print(f"[ERROR] {e}")
        sys.exit(1)
    except Exception as e:
        print(f"[ERROR] {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

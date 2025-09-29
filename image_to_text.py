from langchain_google_genai import GoogleGenerativeAI


from pdf2image import convert_from_path
import pytesseract

def extract_text_from_images(pdf_path):
    images = convert_from_path(pdf_path)
    all_text = ""
    for img in images:
        text = pytesseract.image_to_string(img)
        all_text += text + "\n"
    return all_text

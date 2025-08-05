import google.generativeai as genai
import PIL.Image
import io
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Get API key from environment variable
API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("GEMINI_API_KEY environment variable is not set. Please add it to your .env file.")

SHOOTING_TARGET_IMAGE = "targets/0001.jpg"

genai.configure(api_key=API_KEY)

def upload_image_and_prompt(image_path, prompt_text):
    """
    Uploads an image to the Gemini API and sends a prompt to get a response.

    Args:
        image_path (str): The file path to the image you want to upload.
        prompt_text (str): The text prompt to send along with the image.

    Returns:
        str: The text response from the Gemini API, or an error message.
    """
    try:
        # Load the image using Pillow
        img = PIL.Image.open(image_path)

        # Initialize the GenerativeModel with a multimodal model (e.g., 'gemini-pro-vision' or 'gemini-2.5-flash')
        # 'gemini-pro-vision' is specifically designed for multimodal inputs.
        # 'gemini-2.5-flash' also supports image understanding.
        model = genai.GenerativeModel('gemini-2.5-flash')

        # Send the image and prompt to the model
        # The image object is passed directly along with the text prompt.
        response = model.generate_content([prompt_text, img])

        # Return the generated text
        return response.text

    except FileNotFoundError:
        return f"Error: Image file not found at '{image_path}'"
    except Exception as e:
        return f"An error occurred: {e}"

if __name__ == "__main__":
    # --- How to use the function ---

    # 1. Provide the path to your image file
    # Make sure to replace 'path/to/your/image.jpg' with the actual path to an image on your system.
    # Example: 'my_image.png' if it's in the same directory as your script.
    image_file = SHOOTING_TARGET_IMAGE

    # 2. Define your prompt
    #my_prompt = "What is in this image? Describe it in detail."
    prompt = """
    I am uploading an image of a paper shooting target. Please analyze the shot grouping and overall shooting pattern. Give me feedback on the following:

    - Shot accuracy (how close to the bullseye)
    - Grouping consistency (tight or spread out)
    - Any visible patterns (e.g., shots pulling to one side)
    - Possible causes or shooter habits that might explain the pattern
    - Suggestions for improvement

    Assume this was a short burst of 5–10 shots from a semi-automatic firearm.
    
    
    return a short text of how a shooter can improve their shooting and how an experienced trainer would improve the shooter's shooting.
    pick the best error and the best solution, make the result short and concise.
    make sure the result is in the same language as the prompt.
    use one sentence to describe the error and the solution.
    if there are multiple errors, concentrate on the most important one, dont generalize the answer.
    """

    print("Sending prompt to Gemini API...")
    #print(f"Sending image '{image_file}' with prompt: '{prompt}' to Gemini API...")
    result = upload_image_and_prompt(image_file, prompt)
    print("\n--- Gemini API Response ---")
    print(result)
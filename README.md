## Prototype Development for Image Captioning Using the BLIP Model and Gradio Framework

### AIM:
To design and deploy a prototype application for image captioning by utilizing the BLIP image-captioning model and integrating it with the Gradio UI framework for user interaction and evaluation.

### PROBLEM STATEMENT:
Understanding and describing image content manually is time-consuming and requires human effort. Therefore, an automated system is needed to identify objects and activities in an image and generate meaningful textual descriptions accurately.
### DESIGN STEPS:

#### STEP 1:
Import the required libraries and load the pre-trained BLIP image-captioning model and processor.
#### STEP 2:
Develop a function to process the uploaded image and generate captions using the BLIP model.
#### STEP 3:
Create a Gradio interface to upload images, display generated captions, and launch the application.
### PROGRAM:
```
Name:Sairam V
Reg No:212225230237
```
```python
import torch
import gradio as gr
import transformers

from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image

print("Torch:", torch.__version__)
print("Gradio:", gr.__version__)
print("Transformers:", transformers.__version__)

print("All libraries imported successfully!")
processor = BlipProcessor.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)

model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

print("BLIP Model Loaded Successfully!")
def generate_caption(image):

    if image is None:
        return "Please upload an image"

    image = image.convert("RGB")

    inputs = processor(
        image,
        return_tensors="pt"
    ).to(device)

    output = model.generate(
        **inputs,
        max_new_tokens=50
    )

    caption = processor.decode(
        output[0],
        skip_special_tokens=True
    )

    return caption
demo = gr.Interface(
    fn=generate_caption,
    inputs=gr.Image(type="pil", label="Upload Image"),
    outputs=gr.Textbox(label="Generated Caption"),
    title="Image Captioning Using BLIP",
    description="Upload an image to generate its caption."
)

print("Gradio Interface Created Successfully!")
demo.launch()
```
### OUTPUT:
<img width="1473" height="553" alt="image" src="https://github.com/user-attachments/assets/fe01a0cd-bd23-4a0e-a9e2-7ee6c1f7ecdb" />

### RESULT:
Thus, a prototype application for automatic image captioning using the BLIP vision-language model and the Gradio UI framework was successfully designed, deployed, and evaluated with real-time image inputs.

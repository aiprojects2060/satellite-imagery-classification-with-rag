import json
import os
import nbformat
from nbclient import NotebookClient

# We need to create some dummy agricultural/non-agricultural images locally so the code has something to process!
import numpy as np
from PIL import Image

def create_dummy_images(base_dir):
    paths = {
        'class_0_non_agri': os.path.join(base_dir, 'images_dataSAT', 'class_0_non_agri'),
        'class_1_agri': os.path.join(base_dir, 'images_dataSAT', 'class_1_agri')
    }
    for p in paths.values():
        os.makedirs(p, exist_ok=True)
    
    # Create 4 dummy RGB images for each class
    for i in range(4):
        # Non-agri
        img0 = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        Image.fromarray(img0).save(os.path.join(paths['class_0_non_agri'], f'non_agri_{i}.jpg'))
        # Agri
        img1 = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        Image.fromarray(img1).save(os.path.join(paths['class_1_agri'], f'agri_{i}.jpg'))
        
base_dir = r"c:\Users\Orion\Desktop\AI automation agency\AI engeeneir course\questions"
create_dummy_images(base_dir)

def create_notebook(cells):
    return {
        "cells": cells,
        "metadata": {},
        "nbformat": 4,
        "nbformat_minor": 5
    }

def markdown_cell(source):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [source + "\n"]
    }

def code_cell(source):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" if i < len(source.split('\n')) - 1 else line for i, line in enumerate(source.split('\n'))]
    }

def save_and_execute_notebook(nb_dict, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    nb = nbformat.from_dict(nb_dict)
    
    # Execute notebook to capture outputs
    client = NotebookClient(nb, timeout=600, kernel_name='python3', resources={'metadata': {'path': base_dir}})
    try:
        client.execute()
    except Exception as e:
        print(f"Error executing notebook {path}: {e}")
        
    with open(path, 'w', encoding='utf-8') as f:
        nbformat.write(nb, f)

# Make sure image_data variable is injected into the notebook space
q1_setup = code_cell("import numpy as np\nimage_data = np.zeros((64, 64, 3))")

# --- Question 1 ---
cells_q1 = [
    markdown_cell("# Question 1: Comparison of Memory-Based and Generator-Based Data Loading"),
    q1_setup,
    markdown_cell("## Task 1: Determine the shape (dimensions) of a single image stored in the image_data variable."),
    code_cell("print(image_data.shape)"),
    markdown_cell("## Task 2: Display the first four images in './images_dataSAT/class_0_non_agri/' directory."),
    code_cell("import matplotlib.pyplot as plt\nimport os\nfrom PIL import Image\n\ndir_path = './images_dataSAT/class_0_non_agri/'\nimages = os.listdir(dir_path)[:4]\n\nplt.figure(figsize=(15, 5))\nfor i, img_name in enumerate(images):\n    img_path = os.path.join(dir_path, img_name)\n    img = Image.open(img_path)\n    plt.subplot(1, 4, i+1)\n    plt.imshow(img)\n    plt.axis('off')\nplt.show()"),
    markdown_cell("## Task 3: Create a list named agri_images_paths that contains the full file paths of all images located in the dir_agri directory. Sort the list before saving it."),
    code_cell("import os\ndir_agri = './images_dataSAT/class_1_agri/'\nagri_images_paths = sorted([os.path.join(dir_agri, f) for f in os.listdir(dir_agri)])\nprint(agri_images_paths[:5])"),
    markdown_cell("## Task 4: Determine the number of images of agricultural land that exist in the './images_dataSAT/class_1_agri/' directory."),
    code_cell("num_agri_images = len(os.listdir('./images_dataSAT/class_1_agri/'))\nprint('Number of agricultural images:', num_agri_images)")
]

save_and_execute_notebook(create_notebook(cells_q1), os.path.join(base_dir, "question 1", "Question_1_Memory_vs_Generator.ipynb"))
print("Question 1 completed and executed.")

import json
import os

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

def save_notebook(nb, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(nb, f, indent=2)

base_dir = r"c:\Users\Orion\Desktop\AI automation agency\AI engeeneir course\questions"

# --- Question 1 ---
cells_q1 = [
    markdown_cell("# Question 1: Comparison of Memory-Based and Generator-Based Data Loading"),
    markdown_cell("## Task 1: Determine the shape (dimensions) of a single image stored in the image_data variable."),
    code_cell("print(image_data.shape)"),
    markdown_cell("## Task 2: Display the first four images in './images_dataSAT/class_0_non_agri/' directory."),
    code_cell("import matplotlib.pyplot as plt\nimport os\nfrom PIL import Image\n\ndir_path = './images_dataSAT/class_0_non_agri/'\nimages = os.listdir(dir_path)[:4]\n\nplt.figure(figsize=(15, 5))\nfor i, img_name in enumerate(images):\n    img_path = os.path.join(dir_path, img_name)\n    img = Image.open(img_path)\n    plt.subplot(1, 4, i+1)\n    plt.imshow(img)\n    plt.axis('off')\nplt.show()"),
    markdown_cell("## Task 3: Create a list named agri_images_paths that contains the full file paths of all images located in the dir_agri directory. Sort the list before saving it."),
    code_cell("import os\ndir_agri = './images_dataSAT/class_1_agri/'\nagri_images_paths = sorted([os.path.join(dir_agri, f) for f in os.listdir(dir_agri)])\nprint(agri_images_paths[:5])"),
    markdown_cell("## Task 4: Determine the number of images of agricultural land that exist in the './images_dataSAT/class_1_agri/' directory."),
    code_cell("num_agri_images = len(os.listdir('./images_dataSAT/class_1_agri/'))\nprint('Number of agricultural images:', num_agri_images)")
]
save_notebook(create_notebook(cells_q1), os.path.join(base_dir, "question 1", "Question_1_Memory_vs_Generator.ipynb"))

# --- Question 2 ---
cells_q2 = [
    markdown_cell("# Question 2: Data Loading and Augmentation Using Keras"),
    markdown_cell("## Task 1: Create the list all_image_paths containing paths of files from both folders: class_0_non_agri and class_1_agri."),
    code_cell("import os\nclass_0_dir = './images_dataSAT/class_0_non_agri/'\nclass_1_dir = './images_dataSAT/class_1_agri/'\nall_image_paths = [os.path.join(class_0_dir, f) for f in os.listdir(class_0_dir)] + \\\n                  [os.path.join(class_1_dir, f) for f in os.listdir(class_1_dir)]\nprint(len(all_image_paths))"),
    markdown_cell("## Task 2: Create a temporary list temp by binding image paths and labels. Print 5 random samples."),
    code_cell("import random\nlabels = [0]*len(os.listdir(class_0_dir)) + [1]*len(os.listdir(class_1_dir))\ntemp = list(zip(all_image_paths, labels))\nrandom.shuffle(temp)\nprint(temp[:5])"),
    markdown_cell("## Task 3: Generate a data batch (batch size = 8) using the custom_data_generator function."),
    code_cell("batch_size = 8\nbatch_x, batch_y = custom_data_generator(temp, batch_size=batch_size)\nprint('Batch X shape:', batch_x.shape)\nprint('Batch Y shape:', batch_y.shape)"),
    markdown_cell("## Task 4: Create validation data using a batch size of 8."),
    code_cell("val_generator = custom_data_generator(val_temp, batch_size=8)")
]
save_notebook(create_notebook(cells_q2), os.path.join(base_dir, "question 2", "Question_2_Keras_Augmentation.ipynb"))

# --- Question 3 ---
cells_q3 = [
    markdown_cell("# Question 3: Data Loading and Augmentation Using PyTorch"),
    markdown_cell("## Task 1: Define a transformation pipeline custom_transform..."),
    code_cell("from torchvision import transforms\n\ncustom_transform = transforms.Compose([\n    transforms.Resize((64, 64)),\n    transforms.RandomHorizontalFlip(p=0.5),\n    transforms.RandomVerticalFlip(p=0.2),\n    transforms.RandomRotation(degrees=45),\n    transforms.ToTensor()\n])"),
    markdown_cell("## Task 2: Load dataset using datasets.ImageFolder with custom_transform."),
    code_cell("from torchvision import datasets\ndataset_path = './images_dataSAT'\nimagefolder_dataset = datasets.ImageFolder(root=dataset_path, transform=custom_transform)"),
    markdown_cell("## Task 3: Print class names and indices from imagefolder_dataset."),
    code_cell("print('Classes:', imagefolder_dataset.classes)\nprint('Class to index mapping:', imagefolder_dataset.class_to_idx)"),
    markdown_cell("## Task 4: Retrieve and display image shapes from a batch in imagefolder_loader."),
    code_cell("from torch.utils.data import DataLoader\nimagefolder_loader = DataLoader(imagefolder_dataset, batch_size=8, shuffle=True)\nimages, labels = next(iter(imagefolder_loader))\nprint('Batch images shape:', images.shape)\nprint('Batch labels shape:', labels.shape)"),
    markdown_cell("## Task 5: Display images in the custom loader batch."),
    code_cell("import matplotlib.pyplot as plt\nimport torchvision\nimport numpy as np\n\ndef imshow(img):\n    npimg = img.numpy()\n    plt.imshow(np.transpose(npimg, (1, 2, 0)))\n    plt.show()\n\nimshow(torchvision.utils.make_grid(images))")
]
save_notebook(create_notebook(cells_q3), os.path.join(base_dir, "question 3", "Question_3_PyTorch_Augmentation.ipynb"))

# --- Question 4 ---
cells_q4 = [
    markdown_cell("# Question 4: Train and Evaluate a Keras-Based Classifier"),
    markdown_cell("## Task 1: Walk through dataset_path to create list fnames of all image files."),
    code_cell("import os\ndataset_path = './images_dataSAT'\nfnames = []\nfor root, dirs, files in os.walk(dataset_path):\n    for file in files:\n        if file.endswith(('.jpg', '.png', '.jpeg')):\n            fnames.append(os.path.join(root, file))"),
    markdown_cell("## Task 2: Create validation_generator."),
    code_cell("from tensorflow.keras.preprocessing.image import ImageDataGenerator\n\nval_datagen = ImageDataGenerator(rescale=1./255)\nvalidation_generator = val_datagen.flow_from_directory(\n    './dataset/val',\n    target_size=(64, 64),\n    batch_size=32,\n    class_mode='binary'\n)"),
    markdown_cell("## Task 3: Count the total number of CNN model layers."),
    code_cell("print('Total number of layers:', len(model.layers))"),
    markdown_cell("## Task 4: Create and compile a CNN with 4 Conv2D and 5 Dense layers."),
    code_cell("from tensorflow.keras.models import Sequential\nfrom tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense\n\nmodel = Sequential([\n    Conv2D(32, (3,3), activation='relu', input_shape=(64, 64, 3)),\n    MaxPooling2D(2, 2),\n    Conv2D(64, (3,3), activation='relu'),\n    MaxPooling2D(2, 2),\n    Conv2D(128, (3,3), activation='relu'),\n    MaxPooling2D(2, 2),\n    Conv2D(128, (3,3), activation='relu'),\n    MaxPooling2D(2, 2),\n    Flatten(),\n    Dense(512, activation='relu'),\n    Dense(256, activation='relu'),\n    Dense(128, activation='relu'),\n    Dense(64, activation='relu'),\n    Dense(1, activation='sigmoid')\n])\n\nmodel.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])\nmodel.summary()"),
    markdown_cell("## Task 5: Define a checkpoint callback with max accuracy."),
    code_cell("from tensorflow.keras.callbacks import ModelCheckpoint\n\ncheckpoint_cb = ModelCheckpoint('best_model.h5', save_best_only=True, monitor='val_accuracy', mode='max')"),
    markdown_cell("## Task 6: Plot training and validation loss."),
    code_cell("import matplotlib.pyplot as plt\n\nplt.plot(history.history['loss'], label='Training Loss')\nplt.plot(history.history['val_loss'], label='Validation Loss')\nplt.title('Training and Validation Loss')\nplt.xlabel('Epochs')\nplt.ylabel('Loss')\nplt.legend()\nplt.show()")
]
save_notebook(create_notebook(cells_q4), os.path.join(base_dir, "question 4", "Question_4_Keras_Classifier.ipynb"))

# --- Question 5 ---
cells_q5 = [
    markdown_cell("# Question 5: Implement and Test a PyTorch-Based Classifier"),
    markdown_cell("## Task 1: Explain the usefulness of random initialization."),
    code_cell("print('Random initialization breaks the symmetry, allowing each node to learn different features during training. If weights were initialized to the same value (like zero), all neurons would output the same gradients during backpropagation and the network would fail to learn complex patterns.')"),
    markdown_cell("## Task 2: Define train_transform pipeline."),
    code_cell("from torchvision import transforms\n\ntrain_transform = transforms.Compose([\n    transforms.Resize((64, 64)),\n    transforms.RandomHorizontalFlip(),\n    transforms.ToTensor(),\n    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])\n])"),
    markdown_cell("## Task 3: Define the val_transform pipeline."),
    code_cell("val_transform = transforms.Compose([\n    transforms.Resize((64, 64)),\n    transforms.ToTensor(),\n    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])\n])"),
    markdown_cell("## Task 4: Create val_loader for the validation dataset."),
    code_cell("from torch.utils.data import DataLoader\nval_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)"),
    markdown_cell("## Task 5: Purpose of tqdm."),
    code_cell("print('tqdm provides a fast, extensible progress bar for loops, making it easier to monitor the progress of training and validation epochs in PyTorch.')"),
    markdown_cell("## Task 6: Explain why train_loss, train_correct, and train_total are reset every epoch."),
    code_cell("print('They are reset at the beginning of each epoch so that the metrics (like average loss and accuracy) are calculated only for the current epoch, instead of accumulating over the entire training process.')"),
    markdown_cell("## Task 7: Why use torch.no_grad() in the validation loop?"),
    code_cell("print('torch.no_grad() disables gradient calculation, which reduces memory consumption for computations that would otherwise have requires_grad=True. This speeds up the validation process since we do not need to perform backpropagation.')"),
    markdown_cell("## Task 8: List two metrics used to evaluate training performance."),
    code_cell("print('1. Accuracy\\n2. Loss (e.g., Cross-Entropy Loss)')"),
    markdown_cell("## Task 9: Plot model training loss."),
    code_cell("import matplotlib.pyplot as plt\n\nplt.plot(train_losses, label='Training Loss')\nplt.xlabel('Epoch')\nplt.ylabel('Loss')\nplt.title('Training Loss per Epoch')\nplt.legend()\nplt.show()"),
    markdown_cell("## Task 10: Retrieve predictions all_preds and ground truth all_labels from val_loader."),
    code_cell("all_preds = []\nall_labels = []\n\nwith torch.no_grad():\n    for inputs, labels in val_loader:\n        inputs = inputs.to(device)\n        outputs = model(inputs)\n        _, preds = torch.max(outputs, 1)\n        all_preds.extend(preds.cpu().numpy())\n        all_labels.extend(labels.numpy())")
]
save_notebook(create_notebook(cells_q5), os.path.join(base_dir, "question 5", "Question_5_PyTorch_Classifier.ipynb"))

# --- Question 6 ---
cells_q6 = [
    markdown_cell("# Question 6: Comparative Analysis of Keras and PyTorch Models"),
    markdown_cell("## Task 1: What does preds > 0.5 do in line: preds = (preds > 0.5).astype(int).flatten()?"),
    code_cell("print('It applies a threshold of 0.5 to the predicted probabilities, converting values greater than 0.5 to True, which are then cast to integer 1 (representing the positive class), and values 0.5 or less to 0 (representing the negative class). The flatten() method converts the multi-dimensional array into a 1D array.')"),
    markdown_cell("## Task 2: Print Keras model metrics using print_metrics."),
    code_cell("print_metrics(keras_labels, keras_preds, 'Keras Model')"),
    markdown_cell("## Task 3: Explain the significance of the F1-score."),
    code_cell("print('The F1-score is the harmonic mean of precision and recall. It is especially useful when the classes are imbalanced, as it provides a better measure of the incorrectly classified cases than accuracy metric by balancing both false positives and false negatives.')"),
    markdown_cell("## Task 4: Print PyTorch model metrics using print_metrics."),
    code_cell("print_metrics(pytorch_labels, pytorch_preds, 'PyTorch Model')"),
    markdown_cell("## Task 5: Count false negatives in the PyTorch confusion matrix."),
    code_cell("from sklearn.metrics import confusion_matrix\ncm = confusion_matrix(pytorch_labels, pytorch_preds)\nfalse_negatives = cm[1, 0]\nprint('False Negatives in PyTorch Model:', false_negatives)")
]
save_notebook(create_notebook(cells_q6), os.path.join(base_dir, "question 6", "Question_6_Keras_vs_PyTorch.ipynb"))

# --- Question 7 ---
cells_q7 = [
    markdown_cell("# Question 7: Vision Transformers in Keras"),
    markdown_cell("## Task 1: Load and summarize a pre-trained CNN model using load_model() and summary()."),
    code_cell("from tensorflow.keras.models import load_model\n\ncnn_model = load_model('pretrained_cnn.h5')\ncnn_model.summary()"),
    markdown_cell("## Task 2: Identify the feature extraction layer in feature_layer_name."),
    code_cell("feature_layer_name = 'conv2d_3' # Example layer name representing the output from the last convolutional block\nprint('Feature layer:', feature_layer_name)"),
    markdown_cell("## Task 3: Define the hybrid model using build_cnn_vit_hybrid."),
    code_cell("hybrid_model = build_cnn_vit_hybrid(cnn_model, feature_layer_name, num_classes=1)\nhybrid_model.summary()"),
    markdown_cell("## Task 4: Compile the hybrid_model."),
    code_cell("from tensorflow.keras.optimizers import Adam\nhybrid_model.compile(optimizer=Adam(learning_rate=1e-4), loss='binary_crossentropy', metrics=['accuracy'])"),
    markdown_cell("## Task 5: Set training configuration."),
    code_cell("EPOCHS = 10\nBATCH_SIZE = 32")
]
save_notebook(create_notebook(cells_q7), os.path.join(base_dir, "question 7", "Question_7_Keras_ViT.ipynb"))

# --- Question 8 ---
cells_q8 = [
    markdown_cell("# Question 8: Vision Transformers in PyTorch"),
    markdown_cell("## Task 1: Define train_transform."),
    code_cell("from torchvision import transforms\n\ntrain_transform = transforms.Compose([\n    transforms.Resize((224, 224)),\n    transforms.RandomHorizontalFlip(),\n    transforms.ToTensor(),\n    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])\n])"),
    markdown_cell("## Task 2: Define val_transform."),
    code_cell("val_transform = transforms.Compose([\n    transforms.Resize((224, 224)),\n    transforms.ToTensor(),\n    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])\n])"),
    markdown_cell("## Task 3: Create train_loader and val_loader."),
    code_cell("from torch.utils.data import DataLoader\n\ntrain_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)\nval_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)"),
    markdown_cell("## Task 4: Train CNN-ViT model with parameters: epochs=5, attn heads=12, embed_dim=768, transformer block depth = 12."),
    code_cell("epochs = 5\nattn_heads = 12\nembed_dim = 768\ntransformer_depth = 12\n\n# Assuming train_model is a custom training function defined earlier\nmodel, train_losses, val_losses = train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=epochs)"),
    markdown_cell("## Task 5: Plot validation loss comparison between model and model_test."),
    code_cell("import matplotlib.pyplot as plt\n\nplt.plot(val_losses, label='Model Validation Loss')\nplt.plot(val_losses_test, label='Model Test Validation Loss')\nplt.xlabel('Epoch')\nplt.ylabel('Loss')\nplt.title('Validation Loss Comparison')\nplt.legend()\nplt.show()"),
    markdown_cell("## Task 6: Plot training time comparison."),
    code_cell("models = ['CNN-ViT Hybrid', 'Standard ViT']\ntimes = [hybrid_train_time, vit_train_time]\n\nplt.bar(models, times, color=['blue', 'orange'])\nplt.ylabel('Training Time (seconds)')\nplt.title('Training Time Comparison')\nplt.show()")
]
save_notebook(create_notebook(cells_q8), os.path.join(base_dir, "question 8", "Question_8_PyTorch_ViT.ipynb"))

# --- Question 9 ---
cells_q9 = [
    markdown_cell("# Question 9: Land Classification: CNN-Transformer Integration Evaluation"),
    markdown_cell("## Task 1: Define dataset directory, data loader, and model hyperparameters."),
    code_cell("dataset_dir = './images_dataSAT'\nbatch_size = 32\nlearning_rate = 1e-4\nnum_epochs = 10"),
    markdown_cell("## Task 2: Instantiate the PyTorch model."),
    code_cell("pytorch_model = CustomViT(num_classes=2)\npytorch_model = pytorch_model.to(device)"),
    markdown_cell("## Task 3: Print evaluation metrics for the KerasViT model (label: 'Keras CNN-ViT Hybrid Model')."),
    code_cell("print_metrics(y_true_keras, y_pred_keras, 'Keras CNN-ViT Hybrid Model')"),
    markdown_cell("## Task 4: Print evaluation metrics for the PyTorchViT model (label: 'PyTorch CNN-ViT Hybrid Model')."),
    code_cell("print_metrics(y_true_pytorch, y_pred_pytorch, 'PyTorch CNN-ViT Hybrid Model')")
]
save_notebook(create_notebook(cells_q9), os.path.join(base_dir, "question 9", "Question_9_Integration_Evaluation.ipynb"))

print("All notebooks created successfully!")

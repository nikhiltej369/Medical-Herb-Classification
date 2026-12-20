'''
import tkinter as tk
from tkinter import filedialog
from tkinter import messagebox
from PIL import Image, ImageTk
import tensorflow as tf
from tensorflow.keras.preprocessing.image import img_to_array, load_img
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.layers import GlobalAveragePooling2D
from tensorflow.keras.layers import Dense
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
import numpy as np

# Create the main application window
app = tk.Tk()
app.title("Medicinal Herb Classification")
app.geometry("800x600")  # Set the initial window size

# Customize the window's appearance
app.iconbitmap("app_icon.ico")# Replace with the path to your app's icon

# Load your trained model (if available)
loaded_model = "C:\\Users\\nikhi\\OneDrive\\Desktop\\Medical_Herb_classification_project\\resnet50_weights_th_dim_ordering_th_kernels_notop.h5"
model_filename = "C:\\Users\\nikhi\\oneDrive\\Desktop\\Medical_Herb_classification_project\\resnet50_weights_th_dim_ordering_th_kernels_notop.h5"# Update with your model file path

try:
    loaded_model = tf.keras.models.load_model(model_filename)
except Exception as e:
    pass

# Initialize class_names here
class_names = ['Alpinia Galanga (Rasna)', 'Amaranthus Viridis (Arive-Dantu)', 'Artocarpus Heterophyllus (Jackfruit)', 'Azadirachta Indica (Neem)', 'Basella Alba (Basale)', 'Brassica Juncea (Indian Mustard)', 'Carissa Carandas (Karanda)', 'Citrus Limon (Lemon)', 'Ficus Auriculata (Roxburgh fig)', 'Ficus Religiosa (Peepal Tree)', 'Hibiscus Rosa-sinensis', 'Jasminum (Jasmine)', 'Mangifera Indica (Mango)', 'Mentha (Mint)', 'Moringa Oleifera (Drumstick)', 'Muntingia Calabura (Jamaica Cherry-Gasagase)', 'Murraya Koenigii (Curry)', 'Nerium Oleander (Oleander)', 'Nyctanthes Arbor-tristis (Parijata)', 'Ocimum Tenuiflorum (Tulsi)', 'Piper Betle (Betel)', 'Plectranthus Amboinicus (Mexican Mint)', 'Pongamia Pinnata (Indian Beech)', 'Psidium Guajava (Guava)', 'Punica Granatum (Pomegranate)', 'Santalum Album (Sandalwood)', 'Syzygium Cumini (Jamun)', 'Syzygium Jambos (Rose Apple)', 'Tabernaemontana Divaricata (Crape Jasmine)', 'Trigonella Foenum-graecum (Fenugreek)']


# Function to train the model (you can implement this)
def train_model():
    global loaded_model
    train_data_dir = "C:\\Users\\nikhi\\OneDrive\\Desktop\\Medical_Herb_classification_project\\medicalleafdatset"
    val_data_dir = "C:\\Users\\nikhi\\OneDrive\\Desktop\\Medical_Herb_classification_project\\medicalleafdatset"

    train_datagen = ImageDataGenerator(
        rescale=1.0/255,
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest')

    val_datagen = ImageDataGenerator(rescale=1.0/255)

    batch_size = 32

    train_generator = train_datagen.flow_from_directory(
        train_data_dir,
        target_size=(224, 224),
        batch_size=batch_size,
        class_mode='categorical')

    val_generator = val_datagen.flow_from_directory(
        val_data_dir,
        target_size=(224, 224),
        batch_size=batch_size,
        class_mode='categorical')

    # Get the number of classes dynamically from your dataset
    num_classes = train_generator.num_classes

    # Load the ResNet50V2 model with custom output layers
    base_model = tf.keras.applications.ResNet50V2(
        include_top=False,
        input_shape=(224, 224, 3))  # Make sure input shape matches your dataset

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(1024, activation='relu')(x)
    predictions = Dense(num_classes, activation='softmax')(x)

    loaded_model = Model(inputs=base_model.input, outputs=predictions)

    for layer in base_model.layers:
        layer.trainable = False

    loaded_model.compile(optimizer=Adam(learning_rate=0.0001),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    num_epochs = 2
    loaded_model.fit(
        train_generator,
        steps_per_epoch=train_generator.samples // batch_size,
        validation_data=val_generator,
        validation_steps=val_generator.samples // batch_size,
        epochs=num_epochs)

    loaded_model.save('medical_herb_detection.h5')

    # Display a message when training is completed
    messagebox.showinfo("Training Complete", "The model has been trained successfully.")
    
# Function to save the model
def save_model():
    if loaded_model:
        model_filename = filedialog.asksaveasfilename(defaultextension=".h5", filetypes=[("H5 Files", "*.h5")])
        if model_filename:
            try:
                loaded_model.save(model_filename)
                messagebox.showinfo("Model Saved", f"The model has been saved to {model_filename}")
            except Exception as e:
               messagebox.showerror("Error", f"An error occurred while saving the model: {str(e)}")
    else:
        messagebox.showwarning("Model Not Loaded", "Load a model before saving.")

# Function to load a model
def load_saved_model():
    global loaded_model
    model_filename = filedialog.askopenfilename(filetypes=[("H5 Files", "*.h5")])
    if model_filename:
        try:
            loaded_model = tf.keras.models.load_model(model_filename)
            messagebox.showinfo("Model Loaded", f"The model {model_filename} has been loaded.")
        except Exception as e:
            messagebox.showerror("Error", f"An error occurred while loading the model: {str(e)}")

# Function to perform predictions
def classify_image():
    if loaded_model:
        file_path = filedialog.askopenfilename()
        if file_path:
            try:
                image = load_img(file_path, target_size=(224, 224))
                image = img_to_array(image)
                image = image / 255.0
                image = np.expand_dims(image, axis=0)

                predictions = loaded_model.predict(image)
                class_index = np.argmax(predictions)
                class_name = class_names[class_index]
                result_label.config(text=f"Class: {class_name}")
            except Exception as e:
                messagebox.showerror("Error", f"An error occurred: {str(e)}")
    else:
        messagebox.showwarning("Model Not Loaded", "Load a model before making predictions.")
# Function to insert background image
def insert_background():
    background_image_path = "C:\\Users\\nikhi\\OneDrive\\Desktop\\Medical_Herb_classification_project\\background_image.jpg" # Replace with the path to your background image
    background_image = Image.open(background_image_path)
    background_image = ImageTk.PhotoImage(background_image)
    background_label = tk.Label(app, image=background_image)
    background_label.place(relwidth=1, relheight=1)  # Cover the entire window with the background
    background_label.image = background_image

# Call the function to insert the background image
insert_background()


# Create buttons for training, saving, loading, and classifying
train_button = tk.Button(app, text="Train Model", command=train_model)
train_button.pack()

save_button = tk.Button(app, text="Save Model", command=save_model)
save_button.pack()

load_button = tk.Button(app, text="Load Model", command=load_saved_model)
load_button.pack()

classify_button = tk.Button(app, text="Classify Image", command=classify_image)
classify_button.pack()


# Create a label to display the classification result
result_label = tk.Label(app, text="Medical Herb Classification", font=("Helvetica", 16))
result_label.pack(pady=20)

# Create a label for "Brought to you by" with a larger font
brought_by_label = tk.Label(app, text="FROM", font=("Helvetica", 20, "bold"))
brought_by_label.place(relx=0.5, rely=0.9, anchor=tk.CENTER)

# Create a label for "Team Hexas" with a smaller font
team_label = tk.Label(app, text="AIML Branch", font=("Helvetica", 16,"bold"))
team_label.place(relx=0.5, rely=0.95, anchor=tk.CENTER)

# Run the application
app.mainloop()
'''
'''
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import tensorflow as tf
from tensorflow.keras.preprocessing.image import img_to_array, load_img
import numpy as np
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

# Create the main application window
app = tk.Tk()
app.title("Medicinal Herb Classification")
app.geometry("800x600")
app.iconbitmap("app_icon.ico")  # Optional: your own icon

# Global variable to hold the model
loaded_model = None

# Correct full model file path
model_filename = "C://Users//nikhi//OneDrive//Desktop//Medical_Herb_classification_project//medical_herb_detection.h5"

# Load the model
try:
    loaded_model = tf.keras.models.load_model(model_filename)
except Exception as e:
    messagebox.showerror("Model Load Error", f"Failed to load model:\n{str(e)}")
    loaded_model = None

# Class names
class_names = ['Alpinia Galanga (Rasna)', 'Amaranthus Viridis (Arive-Dantu)', 'Artocarpus Heterophyllus (Jackfruit)', 'Azadirachta Indica (Neem)',
               'Basella Alba (Basale)', 'Brassica Juncea (Indian Mustard)', 'Carissa Carandas (Karanda)', 'Citrus Limon (Lemon)',
               'Ficus Auriculata (Roxburgh fig)', 'Ficus Religiosa (Peepal Tree)', 'Hibiscus Rosa-sinensis', 'Jasminum (Jasmine)',
               'Mangifera Indica (Mango)', 'Mentha (Mint)', 'Moringa Oleifera (Drumstick)', 'Muntingia Calabura (Jamaica Cherry-Gasagase)',
               'Murraya Koenigii (Curry)', 'Nerium Oleander (Oleander)', 'Nyctanthes Arbor-tristis (Parijata)', 'Ocimum Tenuiflorum (Tulsi)',
               'Piper Betle (Betel)', 'Plectranthus Amboinicus (Mexican Mint)', 'Pongamia Pinnata (Indian Beech)', 'Psidium Guajava (Guava)',
               'Punica Granatum (Pomegranate)', 'Santalum Album (Sandalwood)', 'Syzygium Cumini (Jamun)', 'Syzygium Jambos (Rose Apple)',
               'Tabernaemontana Divaricata (Crape Jasmine)', 'Trigonella Foenum-graecum (Fenugreek)']

# Train Model Function (as-is)
def train_model():
    global loaded_model
    train_data_dir = "C://Users//nikhi//OneDrive//Desktop//Medical_Herb_classification_project//medicalleafdatset"
    val_data_dir = train_data_dir

    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    train_datagen = ImageDataGenerator(rescale=1.0/255, rotation_range=30, width_shift_range=0.2,
                                       height_shift_range=0.2, shear_range=0.2, zoom_range=0.2,
                                       horizontal_flip=True, fill_mode='nearest')
    val_datagen = ImageDataGenerator(rescale=1.0/255)
    batch_size = 32

    train_generator = train_datagen.flow_from_directory(train_data_dir, target_size=(224, 224),
                                                        batch_size=batch_size, class_mode='categorical')
    val_generator = val_datagen.flow_from_directory(val_data_dir, target_size=(224, 224),
                                                    batch_size=batch_size, class_mode='categorical')

    num_classes = train_generator.num_classes
    base_model = tf.keras.applications.ResNet50V2(include_top=False, input_shape=(224, 224, 3))

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(1024, activation='relu')(x)
    predictions = Dense(num_classes, activation='softmax')(x)

    loaded_model = Model(inputs=base_model.input, outputs=predictions)

    for layer in base_model.layers:
        layer.trainable = False

    loaded_model.compile(optimizer=Adam(learning_rate=0.0001), loss='categorical_crossentropy', metrics=['accuracy'])
    loaded_model.fit(train_generator, steps_per_epoch=train_generator.samples // batch_size,
                     validation_data=val_generator, validation_steps=val_generator.samples // batch_size, epochs=2)

    loaded_model.save(model_filename)
    messagebox.showinfo("Training Complete", "The model has been trained and saved successfully.")

# Save model function
def save_model():
    if loaded_model:
        model_file = filedialog.asksaveasfilename(defaultextension=".h5", filetypes=[("H5 Files", "*.h5")])
        if model_file:
            try:
                loaded_model.save(model_file)
                messagebox.showinfo("Model Saved", f"Model saved to:\n{model_file}")
            except Exception as e:
                messagebox.showerror("Error", f"Saving failed:\n{str(e)}")
    else:
        messagebox.showwarning("Warning", "No model loaded to save.")

# Load model manually
def load_saved_model():
    global loaded_model
    model_path = filedialog.askopenfilename(filetypes=[("H5 Files", "*.h5")])
    if model_path:
        try:
            loaded_model = tf.keras.models.load_model(model_path)
            messagebox.showinfo("Model Loaded", f"Model loaded from:\n{model_path}")
        except Exception as e:
            messagebox.showerror("Load Error", f"Could not load model:\n{str(e)}")

# Classify image function
def classify_image():
    if loaded_model:
        file_path = filedialog.askopenfilename()
        if file_path:
            try:
                image = load_img(file_path, target_size=(224, 224))
                image = img_to_array(image)
                image = image / 255.0
                image = np.expand_dims(image, axis=0)
                predictions = loaded_model.predict(image)
                class_index = np.argmax(predictions)
                class_name = class_names[class_index]
                result_label.config(text=f"Class: {class_name}")
            except Exception as e:
                messagebox.showerror("Prediction Error", f"Failed to classify:\n{str(e)}")
    else:
        messagebox.showwarning("Model Not Loaded", "Please load a model before prediction.")

# Optional background image
def insert_background():
    try:
        bg_path = "C://Users//nikhi//OneDrive//Desktop//Medical_Herb_classification_project//background_image.jpg"
        background_image = Image.open(bg_path)
        background_image = ImageTk.PhotoImage(background_image)
        background_label = tk.Label(app, image=background_image)
        background_label.place(relwidth=1, relheight=1)
        background_label.image = background_image
    except:
        pass

insert_background()

# UI Elements
train_button = tk.Button(app, text="Train Model", command=train_model)
train_button.pack()

save_button = tk.Button(app, text="Save Model", command=save_model)
save_button.pack()

load_button = tk.Button(app, text="Load Model", command=load_saved_model)
load_button.pack()

classify_button = tk.Button(app, text="Classify Image", command=classify_image)
classify_button.pack()

result_label = tk.Label(app, text="Medical Herb Classification", font=("Helvetica", 16))
result_label.pack(pady=20)

brought_by_label = tk.Label(app, text="FROM", font=("Helvetica", 20, "bold"))
brought_by_label.place(relx=0.5, rely=0.9, anchor=tk.CENTER)

team_label = tk.Label(app, text="AIML Branch", font=("Helvetica", 16, "bold"))
team_label.place(relx=0.5, rely=0.95, anchor=tk.CENTER)

# Start GUI
app.mainloop()

'''
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import tensorflow as tf
from tensorflow.keras.preprocessing.image import img_to_array, load_img
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

# main application window
app = tk.Tk()
#app.title("Medicinal Herb Classification")
app.title("Plant Leaf Disease Detection By P.NIKHIL TEJ")
app.geometry("800x600")
app.iconbitmap("app_icon.ico")  

# Load the trained model
model_filename = "C:\\Users\\nikhi\\OneDrive\\Desktop\\Medical_Herb_classification_project\\resnet50_weights_th_dim_ordering_th_kernels_notop.h5"
loaded_model = None

try:
    loaded_model = tf.keras.models.load_model(model_filename)
except Exception as e:
    print("Model loading failed:", e)

# Class names

class_names = ['Alpinia_Galanga_Healthy', 'Amaranthus_Viridis_Diseased', 'Artocarpus_Heterophyllus_Healthy', 
               'Azadirachta_Indica_Diseased', 'Basella_Alba_Healthy', 'Brassica_Juncea_Diseased', 
               'Carissa_Carandas_Healthy', 'Citrus_Limon_Diseased', 'Ficus_Auriculata_Healthy', 
               'Ficus_Religiosa_Diseased', 'Hibiscus_Rosa-sinensis_Healthy', 'Jasminum_Diseased', 
               'Mangifera_Indica_Healthy', 'Mentha_Diseased', 'Moringa_Oleifera_Healthy', 
               'Muntingia_Calabura_Diseased', 'Murraya_Koenigii_Healthy', 'Nerium_Oleander_Diseased', 
               'Nyctanthes_Arbor-tristis_Healthy', 'Ocimum_Tenuiflorum_Diseased', 'Piper_Betle_Healthy', 
               'Plectranthus_Amboinicus_Diseased', 'Pongamia_Pinnata_Healthy', 'Psidium_Guajava_Diseased', 
               'Punica_Granatum_Healthy', 'Santalum_Album_Diseased', 'Syzygium_Cumini_Healthy', 
               'Syzygium_Jambos_Diseased', 'Tabernaemontana_Divaricata_Healthy', 'Trigonella_Foenum-graecum_Diseased']


# Function to classify image and extract health status
def classify_image():
    if loaded_model:
        file_path = filedialog.askopenfilename()
        if file_path:
            try:
                image = load_img(file_path, target_size=(224, 224))
                image = img_to_array(image) / 255.0
                image = np.expand_dims(image, axis=0)

                predictions = loaded_model.predict(image)
                class_index = np.argmax(predictions)
                predicted_class = class_names[class_index]

                if "_" in predicted_class:
                    *leaf_parts, status = predicted_class.split("_")
                    leaf_name = " ".join(leaf_parts)
                else:
                    leaf_name = predicted_class
                    status = "Unknown"

                result_label.config(text=f"Class: {leaf_name}\nHealth Status: {status}")
            except Exception as e:
                messagebox.showerror("Error", f"An error occurred: {str(e)}")
    else:
        messagebox.showwarning("Model Not Loaded", "Load a model before making predictions.")

# Train model (your original function unchanged)
def train_model():
    global loaded_model
    train_data_dir = "C:\\Users\\nikhi\\OneDrive\\Desktop\\Medical_Herb_classification_project\\medicalleafdatset"
    val_data_dir = train_data_dir

    train_datagen = ImageDataGenerator(
        rescale=1.0/255, rotation_range=30, width_shift_range=0.2,
        height_shift_range=0.2, shear_range=0.2, zoom_range=0.2,
        horizontal_flip=True, fill_mode='nearest')

    val_datagen = ImageDataGenerator(rescale=1.0/255)
    batch_size = 32

    train_generator = train_datagen.flow_from_directory(
        train_data_dir, target_size=(224, 224), batch_size=batch_size, class_mode='categorical')

    val_generator = val_datagen.flow_from_directory(
        val_data_dir, target_size=(224, 224), batch_size=batch_size, class_mode='categorical')

    num_classes = train_generator.num_classes

    base_model = tf.keras.applications.ResNet50V2(include_top=False, input_shape=(224, 224, 3))
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(1024, activation='relu')(x)
    predictions = Dense(num_classes, activation='softmax')(x)

    loaded_model = Model(inputs=base_model.input, outputs=predictions)

    for layer in base_model.layers:
        layer.trainable = False

    loaded_model.compile(optimizer=Adam(learning_rate=0.0001),
                         loss='categorical_crossentropy', metrics=['accuracy'])

    loaded_model.fit(train_generator,
                     steps_per_epoch=train_generator.samples // batch_size,
                     validation_data=val_generator,
                     validation_steps=val_generator.samples // batch_size,
                     epochs=2)

    loaded_model.save('medical_herb_detection.h5')
    messagebox.showinfo("Training Complete", "The model has been trained successfully.")

# Save model function
def save_model():
    if loaded_model:
        model_filename = filedialog.asksaveasfilename(defaultextension=".h5", filetypes=[("H5 Files", "*.h5")])
        if model_filename:
            try:
                loaded_model.save(model_filename)
                messagebox.showinfo("Model Saved", f"Model saved to {model_filename}")
            except Exception as e:
                messagebox.showerror("Error", f"Error saving model: {str(e)}")
    else:
        messagebox.showwarning("No Model", "Load a model first.")

# Load saved model function
def load_saved_model():
    global loaded_model
    model_filename = filedialog.askopenfilename(filetypes=[("H5 Files", "*.h5")])
    if model_filename:
        try:
            loaded_model = tf.keras.models.load_model(model_filename)
            messagebox.showinfo("Model Loaded", f"Model loaded from {model_filename}")
        except Exception as e:
            messagebox.showerror("Error", f"Error loading model: {str(e)}")

# Insert background image
def insert_background():
    background_image_path = "C:\\Users\\nikhi\\OneDrive\\Desktop\\Medical_Herb_classification_project\\background_image.jpg"
    background_image = Image.open(background_image_path)
    background_image = ImageTk.PhotoImage(background_image)
    background_label = tk.Label(app, image=background_image)
    background_label.place(relwidth=1, relheight=1)
    background_label.image = background_image

insert_background()

# GUI Buttons
train_button = tk.Button(app, text="Train Model", command=train_model)
train_button.pack()

save_button = tk.Button(app, text="Save Model", command=save_model)
save_button.pack()

load_button = tk.Button(app, text="Load Model", command=load_saved_model)
load_button.pack()

classify_button = tk.Button(app, text="Classify Image", command=classify_image)
classify_button.pack()

result_label = tk.Label(app, text="Plant Leaf Disease Detection", font=("Helvetica", 16))
result_label.pack(pady=20)

brought_by_label = tk.Label(app, text="FROM", font=("Helvetica", 20, "bold"))
brought_by_label.place(relx=0.5, rely=0.9, anchor=tk.CENTER)

team_label = tk.Label(app, text="AIML Branch", font=("Helvetica", 16, "bold"))
team_label.place(relx=0.5, rely=0.95, anchor=tk.CENTER)

app.mainloop()


import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import joblib

from skimage.feature import hog
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix,ConfusionMatrixDisplay
from collections import Counter
from tkinter import Tk,filedialog


IMAGE_SIZE=(64,64)
MODEL_NAME="hand_gesture_svm.pkl"
TEST_SIZE=0.2
RANDOM_STATE=42

ORIENTATIONS=9
PIXELS_PER_CELL=(8,8)
CELLS_PER_BLOCK=(2,2)

X=[]
Y=[]


def select_dataset():

    Tk().withdraw()

    folder=filedialog.askdirectory(
        title="Select LeapGestRecog Dataset Folder"
    )

    if not folder:
        print("No dataset selected!")
        exit()

    return folder


def preprocess_image(image):

    if image is None:
        return None

    image=cv2.resize(image,IMAGE_SIZE)
    image=cv2.equalizeHist(image)

    return image


def extract_features(image):

    image=preprocess_image(image)

    features=hog(
        image,
        orientations=ORIENTATIONS,
        pixels_per_cell=PIXELS_PER_CELL,
        cells_per_block=CELLS_PER_BLOCK,
        block_norm="L2-Hys"
    )

    return features


def load_dataset(folder):

    features=[]
    labels=[]

    print("\nLoading dataset...")

    for root,dirs,files in os.walk(folder):

        gesture=os.path.basename(root)

        if "_" not in gesture:
            continue

        parts=gesture.split("_",1)

        if not parts[0].isdigit():
            continue

        gesture_name=parts[1]

        for filename in files:

            if not filename.lower().endswith(
                (".png",".jpg",".jpeg")
            ):
                continue

            path=os.path.join(root,filename)

            image=cv2.imread(
                path,
                cv2.IMREAD_GRAYSCALE
            )

            if image is None:
                continue

            image=preprocess_image(image)

            feature=extract_features(image)

            features.append(feature)
            labels.append(gesture_name)

    if len(features)==0:
        raise ValueError("No valid images found in dataset!")

    print("Dataset loading completed.")

    return np.array(features,dtype=np.float32),np.array(labels)


def display_dataset_information(labels):

    counts=Counter(labels)

    print("\nDataset Information")
    print("-------------------")

    print("Total images:",len(labels))
    print("Number of gesture classes:",len(counts))

    for gesture,count in sorted(counts.items()):
        print(gesture,":",count)

    plt.figure(figsize=(10,5))

    plt.bar(
        list(counts.keys()),
        list(counts.values())
    )

    plt.xlabel("Gesture Classes")
    plt.ylabel("Number of Images")
    plt.title("Distribution of Hand Gesture Images")
    plt.xticks(rotation=45)

    plt.tight_layout()
    plt.show()


def split_dataset(X,Y):

    print("\nSplitting dataset...")

    return train_test_split(
        X,Y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=Y
    )


def train_model(X_train,Y_train):

    print("\nInitializing SVM classifier...")

    model=make_pipeline(
        StandardScaler(),
        LinearSVC(
            C=1.0,
            max_iter=10000,
            random_state=RANDOM_STATE
        )
    )

    print("Training model...")

    model.fit(X_train,Y_train)

    print("Model training completed!")

    return model


def evaluate_model(model,X_test,Y_test):

    print("\nEvaluating model...")

    predictions=model.predict(X_test)

    accuracy=accuracy_score(
        Y_test,
        predictions
    )

    print("\nModel Accuracy:",round(accuracy*100,2),"%")

    print("\nClassification Report:")

    print(
        classification_report(
            Y_test,
            predictions,
            zero_division=0
        )
    )

    cm=confusion_matrix(
        Y_test,
        predictions,
        labels=model.classes_
    )

    print("\nConfusion Matrix:")
    print(cm)

    disp=ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=model.classes_
    )

    fig,ax=plt.subplots(figsize=(10,8))

    disp.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=45
    )

    plt.title("Hand Gesture Recognition Confusion Matrix")
    plt.tight_layout()
    plt.show()

    return accuracy


def save_model(model):

    joblib.dump(model,MODEL_NAME)

    print("\nModel saved as:",MODEL_NAME)


def load_model():

    if not os.path.exists(MODEL_NAME):
        print("Saved model not found!")
        return None

    model=joblib.load(MODEL_NAME)

    print("Model loaded successfully!")

    return model


def predict_image(model,image_path):

    image=cv2.imread(
        image_path,
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:
        print("Unable to load image!")
        return

    processed=preprocess_image(image)

    features=extract_features(processed)

    prediction=model.predict([features])[0]

    print("\nPredicted Gesture:",prediction.upper())

    plt.figure(figsize=(5,5))

    plt.imshow(image,cmap="gray")

    plt.title(
        "Predicted Gesture: "+prediction.upper()
    )

    plt.axis("off")
    plt.show()


def webcam_recognition(model):

    camera=cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Unable to access webcam!")
        return

    print("\nLive Gesture Recognition Started")
    print("Press Q to exit.")

    while True:

        ret,frame=camera.read()

        if not ret:
            break

        frame=cv2.flip(frame,1)

        height,width=frame.shape[:2]

        x1=int(width*0.25)
        y1=int(height*0.15)
        x2=int(width*0.75)
        y2=int(height*0.85)

        roi=frame[y1:y2,x1:x2]

        gray=cv2.cvtColor(
            roi,
            cv2.COLOR_BGR2GRAY
        )

        gray=preprocess_image(gray)

        features=extract_features(gray)

        prediction=model.predict([features])[0]

        cv2.rectangle(
            frame,
            (x1,y1),
            (x2,y2),
            (0,255,0),
            2
        )

        cv2.putText(
            frame,
            "Gesture: "+prediction,
            (30,50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0,255,0),
            2
        )

        cv2.imshow(
            "Hand Gesture Recognition",
            frame
        )

        if cv2.waitKey(1)&0xFF==ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()


def main():

    print("="*50)
    print("       HAND GESTURE RECOGNITION SYSTEM")
    print("          SUPPORT VECTOR MACHINE")
    print("="*50)

    folder=select_dataset()

    X,Y=load_dataset(folder)

    display_dataset_information(Y)

    X_train,X_test,Y_train,Y_test=split_dataset(X,Y)

    print("\nTraining images:",len(X_train))
    print("Testing images:",len(X_test))

    model=train_model(X_train,Y_train)

    evaluate_model(
        model,
        X_test,
        Y_test
    )

    save_model(model)

    while True:

        print("\n========== MAIN MENU ==========")

        print("1. Predict Hand Gesture from Image")
        print("2. Live Webcam Recognition")
        print("3. Load Saved Model")
        print("4. Exit")

        choice=input("\nEnter your choice: ")

        if choice=="1":

            Tk().withdraw()

            image_path=filedialog.askopenfilename(
                title="Select Hand Gesture Image",
                filetypes=[
                    ("Image Files","*.png *.jpg *.jpeg")
                ]
            )

            if image_path:
                predict_image(model,image_path)

        elif choice=="2":

            webcam_recognition(model)

        elif choice=="3":

            loaded_model=load_model()

            if loaded_model is not None:
                model=loaded_model

        elif choice=="4":

            print("Exiting application...")
            break

        else:

            print("Invalid choice! Try again.")


if __name__=="__main__":
    main()

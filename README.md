# Driver Drowsiness Detection System

A real-time driver monitoring system that detects drowsiness using computer vision
techniques and Eye Aspect Ratio (EAR).

## Features
- Real-time eye and face detection using OpenCV and dlib
- Drowsiness detection using Eye Aspect Ratio (EAR)
- Audio alerts and SMS notifications using Twilio API
- Tkinter-based graphical user interface (GUI)

## Technologies Used
- Python
- OpenCV
- dlib
- NumPy
- Tkinter
- Twilio API

## Pretrained Model
Download the facial landmark predictor from dlib:

shape_predictor_68_face_landmarks.dat  
https://github.com/davisking/dlib-models

Place the file in the project root directory before running the application.

## How to Run
1. Install dependencies:
   pip install -r requirements.txt
2. Run the application:
   python main.py
   
## Note
Create a `twilio.env` file using `twilio.env.example` and add your Twilio credentials.

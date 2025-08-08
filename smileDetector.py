import cv2

faceDetector = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
smileDetector = cv2.CascadeClassifier('haarcascade_smile.xml')
webcam = cv2.VideoCapture(0)

while True:
    successfulFrameRead, frame = webcam.read()

    if not successfulFrameRead:
        break

    frame_grayscale = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    faces = faceDetector.detectMultiScale(frame_grayscale)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (100, 200, 50), 4)

        the_faces = frame[y:y+h, x:x+w]
        face_grayscale = cv2.cvtColor(the_faces, cv2.COLOR_BGR2GRAY)

        smiles = smileDetector.detectMultiScale(face_grayscale, scaleFactor=1.7, minNeighbors=20)

        #for (x_, y_, w_, h_) in smiles:
            #cv2.rectangle(the_faces, (x_, y_), (x_+ w_, y_+ h_), (100, 50, 200), 4)

        if len(smiles) > 0:
            cv2.putText(frame, 'Smiling', (x, y+h+40), fontScale= 3, fontFace= cv2.FONT_HERSHEY_PLAIN, color= (255, 255, 255))

    cv2.imshow('Smile Detectior App', frame)
    cv2.waitKey(1)


webcam.release()
cv2.destroyAllWindows()

print('Code Completed by: Theonlying')  

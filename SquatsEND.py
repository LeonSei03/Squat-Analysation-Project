from ultralytics import YOLO
import cv2
import numpy as np
import matplotlib.pyplot as plt
import time

'''
Optimierungen:
 - Winkel von Knie, bzw femur || Boden noch als Bedingung miteinbeziehen für sicheres Ergebnis für valid squat
 - Anzahl an reps mitzählen
 - Live Graphen zeichnen -> Graphen der Y-Richtung und X-Richtung
 - Live feedback geben, während Squat zb sagen Linkes Knie weiter nach außen
 - datum und reps speichern in dokument
 - externe Kamera benutzen mit USB -> cv2.VideoCapture(2) probieren, 0 und 1 meist von Webcam genommen

 verbessern: - Zählt viel zu viele reps mit
             - Müssen die flackernden Yolo Keypoints ausbügeln -> Moving Average 


Geändert: 
reps valid komplett neu aufgerollt ohne depth bereiche nur wenn hüfte unter knie
und Kniewinkel kleiner 90°, kann man noch anpassen aber den Kniewinkel 
zusätzlich nur wenn man sichtbar von unten wieder hoch kommt 

MOVE_EPS gesetzt, um nur bewegungen quasi zu verarbeiten wenn sie mehr als zwei pixel pro frame sind (wegen springenden punkten)
directon in Kamerabild mit einbezogen 

Nachteil --> langsame squads werden nicht mehr richtig gezählt da keine bewegung quasi erkannt wird 
Lösung --> so wie Leon mit glätten der werte

Plots im Stream integrieren: nicht so leicht? 
eventuell auserhalb vom stream? 

was Plotten?
-->Höhe hoch runter Knie u. Hüfte
-->Kniewinkel? Flex? 
-->Hüftwinkel? Flexion/Extension 

geändert 20.11.25:
--> Plot für Kniewinkel Hinzugefügt
--> Schultern als Keypoint erkennen für Trajektore plot und für hüft winkel plot 
--> nach dem beenden gesamtplot anzeigen
-->nur linke seite betrachten 
'''

# Matplotlib in den Interaktiv-Modus schalten, damit Live-Updates möglich sind
plt.ion()

# YOLO Pose Modell wird geladen
model = YOLO("yolov8n-pose.pt")

# Webcam öffnen (0 = Webcam)
cam_var_hotspot = "http://172.20.10.1:4747/video"
cam_var_home = "http://192.168.0.33:4747/video"
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("IP-Kamera nicht erreichbar versuche lokale Webcam")
    cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Keine Kamera verfügbar! Programm wird beendet")
    exit()

# YOLO gibt uns 17 verschiedene Keypoints, nur die die wir brauchen verwenden
Hip_left = 11
Knee_left = 13
Ankle_left = 15
Shoulder_left = 5

reps = 0

direction = "still"          # merkt sich, ob wir uns eher nach oben oder unten bewegen (aktuelle Richtung)
last_direction = "still"     # merkt sich die Richtung aus dem letzten Frame, um Richtungswechsel sauber zu erkennen
last_hip_y = None            # Hüft-y vom letzten Frame, um Bewegung zu berechnen (jetzt geglättet)
MOVE_EPS = 2.0               # minimale Pixelbewegung, um Rauschen zu ignorieren, erst wenn y sich zwei pixel bewegt wird als bewegung gezählt
current_rep_valid = False    # wurde diese Wiederholung irgendwann gültig dann wird auf true gesetzt 

hip_y_values = []
knee_y_values = []
hip_x_values = []
knee_x_values = []
shoulder_y_values = []
shoulder_x_values = []
time_values = []
knee_angle_values = []
hip_angle_values = []

# alles listen nochmal seperat anführen für kompletten plot am ende (his - history)
hip_y_his = []
knee_y_his = []
hip_x_his = []
knee_x_his = []
shoulder_y_his = []
shoulder_x_his = []
time_his = []
knee_angle_his = []
hip_angle_his = []

frame_nr = 0

start_time = time.time()

# Verlauf der Hüfte für Moving Average speichern
hip_y_history = []           # speichert die letzten Hüft-y-Werte
SMOOTH_N = 5                 # wie viele Frames zum Glätten (Moving Average)

# Einstellungen für Live-Plot
MAX_SECONDS = 10             # maximale Anzahl an Punkten im Plot (ältere werden verworfen -> übersichtlicher)
UPDATE_EVERY = 3             # nur alle N Frames den Plot updaten (Performance)

#Figure + Achsen + leere Linien für Live-Plots anlegen
fig, ((ax_time, ax_knee_ang), (ax_xy, ax_hip_angle)) = plt.subplots(2, 2, figsize=(9, 6))


# Funktion zum Punktzeichnen
def draw_point(frame, p):
    x, y = int(p[0]), int(p[1])
    cv2.circle(frame, (x, y), 6, (0, 255, 0), -1)  # kleiner Kreis


# Funktion zum Linienzeichnen
def draw_line(frame, p1, p2):
    x1, y1 = int(p1[0]), int(p1[1])
    x2, y2 = int(p2[0]), int(p2[1])
    cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)


# Winkel berechnen
def angle_calc(p1, p2, p3) -> float:
    v1 = np.asarray(p1 - p2, dtype=float) # temur
    v2 = np.asarray(p3 - p2, dtype=float) # tibia

    cos_alpha_knee = (np.dot(v1, v2)) / (np.linalg.norm(v1) * np.linalg.norm(v2)) # Winkel zwischen zweier Vektoren
    
    # Clippen, damit cos im Bereich [-1, 1] bleibt -> arccos immer definiert, weil yolo evtl bisschen werte über 1 liefern könnte dann geht nix mehr
    cos_alpha_knee = np.clip(cos_alpha_knee, -1.0, 1.0)

    alpha_deg = np.degrees(np.arccos(cos_alpha_knee)) # cos berechnen und in Grad
    return alpha_deg


# Squat prüfen
def is_valid(hip_l, knee_l, ankle_l) -> str:

    angle_femur_tibia_left = angle_calc(hip_l, knee_l, ankle_l)

    if (hip_l[1] > knee_l[1] and angle_femur_tibia_left <= 90):
        status = "valid"
    else:
        status = "invalid"
    return status


def lamp_in_screen(frame, status):
    if status == "valid":
        color = (0, 255, 0) # grün
    else:
        color = (0, 0, 255) # rot

    cv2.circle(frame, (40, 40), 20, color, -1)


def reps_counter(frame, reps):
        cv2.putText(frame, f"Reps: {reps}", (0, 185), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA, False)


def direction_text(frame, direction):
        cv2.putText(frame, f"Dir: {direction}", (0, 220), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA, False)

# fkt damit nur die größte Person im Frame fokussiert wird mit Yolo
def get_main_person_index(result):
    boxes = result.boxes
    # wenn keine boxen vorhanden sind keine personen erkannt also None
    if boxes is None or boxes.xyxy is None or len(boxes.xyxy) == 0:
        return None
    
    # in xyxy sind alle boxen für alle erkannten personen enthalten [x1,y1,x2,y2]
    xyxy = boxes.xyxy  # (num_personen, 4)

    # person suchen die am nähsten steht -> index wird dann definier
    # best_height einfach mal -1 setzen, jede echt box wird größer sein und ersetzt die variable dann
    best_idx = None
    best_height = -1

    # beste box finden und index speichern
    for i, box in enumerate(xyxy):

        y1 = float(box[1])
        y2 = float(box[3])

        height = float(y2 - y1)   # Box-Höhe

        if height > best_height:
            best_height = height
            best_idx = i

    return best_idx

# endlos Schleife die jeden Kamera Frame ausliest
while True:

    current_time = time.time() - start_time

    ret, frame = cap.read()
    if not ret:
        print("Fehler beim Frame --> Verbindung laggt evtl")
        continue

    # falls niemand da ist
    status = "invalid"
    
    # YOLO Inferenz
    results = model(frame, verbose = False)

    # Ergebnisse darstellen
    for r in results:
        if r.keypoints is None:
            continue
        
        key_points_xy = r.keypoints.xy

        # Person mit der größten Box auswählen
        main_idx = get_main_person_index(r)
        if main_idx is None:
            continue

        person = key_points_xy[main_idx]
        hip_l    = person[Hip_left]   
        knee_l   = person[Knee_left]       
        ankle_l  = person[Ankle_left]
        shoulder_l = person[Shoulder_left]

        hip_y = float(hip_l[1])    
        knee_y = float(knee_l[1]) 
        hip_x = float(hip_l[0])    
        knee_x = float(knee_l[0])
        shoulder_y = float(shoulder_l[1])
        shoulder_x = float(shoulder_l[0]) 

        # Knie Winkel
        angle_knee_left = angle_calc(hip_l, knee_l, ankle_l)

        # Hüftwinkel
        angle_hip_left = angle_calc(knee_l, hip_l, shoulder_l)
        hip_y_values.append(hip_y)
        knee_y_values.append(knee_y)
        hip_x_values.append(hip_x)
        knee_x_values.append(knee_x)
        time_values.append(current_time) # statt frames time values 
        knee_angle_values.append(angle_knee_left)
        hip_angle_values.append(angle_hip_left)
        shoulder_y_values.append(shoulder_y)
        shoulder_x_values.append(shoulder_x)

        # nochmal in einen array speichern indem die werte nicht gelöscht werden für gesamtplot 
        hip_y_his.append(hip_y)
        knee_y_his.append(knee_y)
        hip_x_his.append(hip_x)
        knee_x_his.append(knee_x)
        time_his.append(current_time) # statt frames time values 
        knee_angle_his.append(angle_knee_left)
        hip_angle_his.append(angle_hip_left)
        shoulder_y_his.append(shoulder_y)
        shoulder_x_his.append(shoulder_x)

        frame_nr += 1

        # Hüft-y über mehrere Frames glätten -> weniger Zittern, langsamere Squats erkennbar
        hip_y_history.append(hip_y)
        if len(hip_y_history) >= SMOOTH_N:
            hip_y_smooth = float(np.mean(hip_y_history[-SMOOTH_N:]))  # Mittelwert der letzten N Hüftwerte
        else:
            hip_y_smooth = hip_y  # am Anfang noch unglättet verwenden

        # Zeichnen
        draw_point(frame, hip_l)
        draw_point(frame, knee_l)
        draw_point(frame, ankle_l)
        draw_point(frame, shoulder_l)

        draw_line(frame, hip_l, knee_l)
        draw_line(frame, knee_l, ankle_l)

        draw_line(frame, shoulder_l, hip_l)
    
        status = is_valid(hip_l, knee_l, ankle_l)

        # Bewegungslogik mit last_direction und neuer Richtung
        if last_hip_y is not None:

            # Bewegung anhand der geglätteten Hüfte berechnen (hip_y_smooth statt rohem hip_y)
            # hip_y_smooth ist aktueller geglätteter Hüftwert
            # last_hip_y ist der letzte geglättete Hüftwert
            dy = hip_y_smooth - last_hip_y  # >0: nach unten, <0: nach oben (y-Achse zeigt nach unten)

            # Alte Richtung merken (Richtung aus dem letzten Frame)
            last_direction = direction

            # neue Richtung aus dy bestimmen
            if dy > MOVE_EPS:
                new_direction = "down"
            elif dy < -MOVE_EPS:
                new_direction = "up"
            else:
                # wenn die Bewegung zu klein ist (Rauschen), Richtung beibehalten
                new_direction = last_direction

            # Übergang von "down" -> "up" = Wiederholung ist zu Ende
            if last_direction == "down" and new_direction == "up":
                # wir kommen aus der Abwärtsbewegung hoch
                if current_rep_valid:
                    reps += 1      # nur zählen, wenn dieser Squat irgendwann gültig war
                current_rep_valid = False  # für nächste Wiederholung zurücksetzen

            # Start einer neuen Abwärtsbewegung
            if last_direction != "down" and new_direction == "down":
                # neue Wiederholung startet (nach oben -> runter)
                current_rep_valid = False  # erstmal ungültig, bis valid-Pose erreicht wird

            # Während wir nach unten gehen/ unten sind, validen Squat merken
            if new_direction == "down" and status == "valid":
                current_rep_valid = True

            # für den nächsten Frame wird die letzte Richtung zur aktuellen Richtung im neuen Frame
            direction = new_direction

        # aktuelle (geglättete) Hüfthöhe für nächsten Frame merken
        last_hip_y = hip_y_smooth

    # Live-Plot hier einmal pro Frame updaten (nur wenn schon Daten vorhanden sind)
    if len(time_values) > 0 and frame_nr % UPDATE_EVERY == 0:
        # Ältere Punkte wegwerfen, damit der Plot nicht zu voll wird
        while len(time_values) > 0 and (current_time - time_values[0]) > MAX_SECONDS:
            time_values.pop(0) #
            hip_y_values.pop(0)
            knee_y_values.pop(0)
            hip_x_values.pop(0)
            knee_x_values.pop(0)
            knee_angle_values.pop(0)
            hip_angle_values.pop(0)
            shoulder_x_values.pop(0)
            shoulder_y_values.pop(0)
            

    # Plot 1: Zeit über y (hip und knee)
    ax_time.cla()
    ax_time.plot(time_values, hip_y_values, label="Hip")
    ax_time.plot(time_values, knee_y_values, label="Knee")
    ax_time.set_xlabel("time in s")
    ax_time.set_ylabel("y-position")
    ax_time.legend()
    ax_time.invert_yaxis()

    # Plot 2: Schulter über x & y
    ax_xy.cla()
    ax_xy.plot(shoulder_x_values, shoulder_y_values, label="Shoulder")
    ax_xy.set_xlabel("x-position")
    ax_xy.set_ylabel("y-position")
    ax_xy.legend()
    ax_xy.invert_yaxis()

    # Plot 3: Zeit über Knee Winkel 
    ax_knee_ang.cla()
    ax_knee_ang.plot(time_values, knee_angle_values, label="Knee Angle")
    ax_knee_ang.set_xlabel("Time in s")
    ax_knee_ang.set_ylabel("Angle in °")
    ax_knee_ang.legend()
    ax_knee_ang.invert_yaxis()

    # Plot 4: Zeit über hip winkel 
    ax_hip_angle.cla()
    ax_hip_angle.plot(time_values, hip_angle_values, label="Hip Angle")
    ax_hip_angle.set_xlabel("Time in s")
    ax_hip_angle.set_ylabel("Angle in °")
    ax_hip_angle.legend()
    ax_hip_angle.invert_yaxis()

    plt.pause(0.001)

    lamp_in_screen(frame, status)
    reps_counter(frame, reps)
    direction_text(frame, direction)

    cv2.imshow("YOLO Pose Estimation - nur Beine", frame)

    key = cv2.waitKey(1) # hat benutzer in letzter ms eine taste gedrückt? wenn q dann steht in key = 113 und die if greift 

    if key == ord("q"):
        break

# aufnahme- und schreibobjekte freigeben
cap.release()
cv2.destroyAllWindows()

plt.ioff()
plt.close(fig) # Liveplot direkt nach beenden schließen
#plt.show()

# Gesamtplot zeit über höhe knie und hüfte
plt.figure()
plt.plot(time_his, hip_y_his, label="Hip")
plt.plot(time_his, knee_y_his, label="Knee")

plt.xlabel("Time in s")
plt.ylabel("y-position")
plt.legend()
plt.gca().invert_yaxis()

# Gesamtplot trajektore Hüfte Knie 
plt.figure()
plt.plot(hip_x_his, hip_y_his, label="Hip")
plt.plot(knee_x_his, knee_y_his, label="Knee")

plt.xlabel("x-Position")
plt.ylabel("y-Position")
plt.legend()
plt.gca().invert_yaxis()

# Gesamtplot trajektore Schulter 
plt.figure()
plt.plot(shoulder_x_his, shoulder_y_his, label="Shoulder")

plt.xlabel("x-Position")
plt.ylabel("y-Position")
plt.legend()
plt.gca().invert_yaxis()

# Gesamtplot zeit über kniewinkel 
plt.figure()
plt.plot(time_his, knee_angle_his, label="Knee Angle")

plt.xlabel("Time in s")
plt.ylabel("Angle in °")
plt.legend()
plt.gca().invert_yaxis()

# Gesamtplot zeit über hüftwinkel 
plt.figure()
plt.plot(time_his, hip_angle_his, label="Hip Angle")

plt.xlabel("Time in s")
plt.ylabel("Angle in °")
plt.legend()
plt.gca().invert_yaxis()


plt.show()
from ultralytics import YOLO
from huggingface_hub import hf_hub_download
import cv2
import torch
import time
import winsound
from pathlib import Path

# ============================================================
# SETTINGS
# ============================================================

PERSON_CONF = 0.35
PPE_CONF = 0.15

PERSON_IMGSZ = 640
PPE_IMGSZ = 960

# Violation must remain this long before alarm
CONFIRM_SECONDS = 1.5

# Prevent continuous beeping
ALARM_COOLDOWN = 3.0

project_folder = Path(__file__).resolve().parent
video_path = project_folder / "ppe_test.mp4"

root_folder = project_folder.parent
person_model_path = root_folder / "yolo11s.pt"


# ============================================================
# GPU
# ============================================================

if torch.cuda.is_available():

    DEVICE = 0

    print("GPU ENABLED")
    print(torch.cuda.get_device_name(0))

else:

    DEVICE = "cpu"

    print("WARNING: Using CPU")


# ============================================================
# PERSON MODEL
# ============================================================

print("\nLoading person detector...")

if person_model_path.exists():

    person_model = YOLO(
        str(person_model_path)
    )

else:

    person_model = YOLO(
        "yolo11s.pt"
    )

print("Person detector ready.")


# ============================================================
# PPE MODEL
# ============================================================

print("Loading PPE detector...")

ppe_model_path = hf_hub_download(

    repo_id="ayushgupta7777/safetyvision-yolov8",

    filename="v2/best.pt"
)

ppe_model = YOLO(
    ppe_model_path
)

print("PPE detector ready.")


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def box_center(box):

    x1, y1, x2, y2 = box

    return (
        (x1 + x2) // 2,
        (y1 + y2) // 2
    )


def inside(point, box):

    px, py = point

    x1, y1, x2, y2 = box

    return (
        x1 <= px <= x2
        and
        y1 <= py <= y2
    )


def expand_box(
    box,
    frame_width,
    frame_height
):

    x1, y1, x2, y2 = box

    width = x2 - x1
    height = y2 - y1

    x1 = max(
        0,
        x1 - int(width * 0.08)
    )

    x2 = min(
        frame_width - 1,
        x2 + int(width * 0.08)
    )

    y1 = max(
        0,
        y1 - int(height * 0.04)
    )

    y2 = min(
        frame_height - 1,
        y2 + int(height * 0.04)
    )

    return x1, y1, x2, y2


# ============================================================
# VIDEO
# ============================================================

video = cv2.VideoCapture(
    str(video_path)
)

if not video.isOpened():

    print("ERROR: Video could not be opened")
    print(video_path)

    exit()


# ============================================================
# INTERNAL MEMORY
#
# Tracking IDs exist ONLY internally.
# They are NEVER shown on screen.
# ============================================================

violation_start = {}

last_seen = {}

last_alarm_time = 0


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    ret, frame = video.read()

    if not ret:

        print("Video finished")
        break


    frame = cv2.resize(
        frame,
        (1100, 650)
    )

    frame_height, frame_width = (
        frame.shape[:2]
    )

    current_time = time.time()


    # ========================================================
    # PERSON TRACKING
    # ========================================================

    person_results = person_model.track(

        frame,

        persist=True,

        classes=[0],

        conf=PERSON_CONF,

        imgsz=PERSON_IMGSZ,

        device=DEVICE,

        verbose=False
    )


    workers = []


    for box in person_results[0].boxes:

        # Internal tracking ID
        if box.id is None:
            continue


        track_id = int(
            box.id[0]
        )


        x1, y1, x2, y2 = map(

            int,

            box.xyxy[0]
        )


        workers.append({

            "track_id": track_id,

            "box": (
                x1,
                y1,
                x2,
                y2
            )
        })


        last_seen[track_id] = (
            current_time
        )


    # ========================================================
    # PPE DETECTION
    # ========================================================

    ppe_results = ppe_model(

        frame,

        conf=PPE_CONF,

        imgsz=PPE_IMGSZ,

        device=DEVICE,

        verbose=False
    )


    ppe_items = []


    for box in ppe_results[0].boxes:

        class_id = int(
            box.cls[0]
        )

        name = ppe_model.names[
            class_id
        ]

        confidence = float(
            box.conf[0]
        )


        x1, y1, x2, y2 = map(

            int,

            box.xyxy[0]
        )


        ppe_items.append({

            "class": name,

            "confidence": confidence,

            "box": (
                x1,
                y1,
                x2,
                y2
            )
        })


    # ========================================================
    # CAMERA STATUS
    # ========================================================

    camera_violation = False

    camera_missing = []


    # ========================================================
    # PROCESS EACH CURRENT PERSON
    # ========================================================

    for worker in workers:

        track_id = worker[
            "track_id"
        ]

        person_box = worker[
            "box"
        ]


        x1, y1, x2, y2 = (
            person_box
        )


        association_box = expand_box(

            person_box,

            frame_width,

            frame_height
        )


        # ====================================================
        # PPE STATE
        # ====================================================

        present = {

            "HELMET": False,

            "VEST/APRON": False,

            "GOGGLES": False,

            "GLOVES": False
        }


        missing = {

            "HELMET": False,

            "VEST/APRON": False,

            "GOGGLES": False,

            "GLOVES": False
        }


        # ====================================================
        # ASSOCIATE PPE WITH PERSON
        # ====================================================

        for item in ppe_items:

            item_point = box_center(
                item["box"]
            )


            if not inside(
                item_point,
                association_box
            ):

                continue


            name = item["class"]


            # -------------------------
            # PPE PRESENT
            # -------------------------

            if name == "Hardhat":

                present[
                    "HELMET"
                ] = True


            elif name == "Safety Vest":

                present[
                    "VEST/APRON"
                ] = True


            elif name == "Goggles":

                present[
                    "GOGGLES"
                ] = True


            elif name == "Gloves":

                present[
                    "GLOVES"
                ] = True


            # -------------------------
            # PPE MISSING
            # -------------------------

            elif name == "NO-Hardhat":

                missing[
                    "HELMET"
                ] = True


            elif name == "NO-Safety Vest":

                missing[
                    "VEST/APRON"
                ] = True


            elif name == "NO-Goggles":

                missing[
                    "GOGGLES"
                ] = True


            elif name == "NO-Gloves":

                missing[
                    "GLOVES"
                ] = True


        # ====================================================
        # CURRENT VIOLATIONS
        # ====================================================

        current_missing = [

            item

            for item, state
            in missing.items()

            if state
        ]


        # ====================================================
        # TEMPORAL CONFIRMATION
        # ====================================================

        confirmed = False


        if current_missing:

            if track_id not in violation_start:

                violation_start[
                    track_id
                ] = current_time


            violation_duration = (

                current_time

                -

                violation_start[
                    track_id
                ]
            )


            if (
                violation_duration
                >=
                CONFIRM_SECONDS
            ):

                confirmed = True


        else:

            violation_start.pop(
                track_id,
                None
            )


        # ====================================================
        # PERSON STATUS
        # ====================================================

        if confirmed:

            status = "PPE NG"

            person_color = (
                0,
                0,
                255
            )

            camera_violation = True

            camera_missing.extend(
                current_missing
            )


        elif current_missing:

            status = "CHECKING..."

            person_color = (
                0,
                165,
                255
            )


        else:

            # We do NOT claim PPE OK unless
            # the model actually confirms all PPE.

            status = "PPE MONITORING"

            person_color = (
                0,
                200,
                0
            )


        # ====================================================
        # DRAW PERSON
        # ====================================================

        cv2.rectangle(

            frame,

            (x1, y1),

            (x2, y2),

            person_color,

            3
        )


        cv2.putText(

            frame,

            status,

            (
                x1,
                max(
                    125,
                    y1 - 10
                )
            ),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.60,

            person_color,

            2
        )


        # ====================================================
        # PPE PANEL
        # ====================================================

        panel_y = y1 + 25


        ppe_order = [

            "HELMET",

            "VEST/APRON",

            "GOGGLES",

            "GLOVES"
        ]


        for ppe_name in ppe_order:

            if missing[ppe_name]:

                symbol = "NO"

                color = (
                    0,
                    0,
                    255
                )


            elif present[ppe_name]:

                symbol = "YES"

                color = (
                    0,
                    255,
                    0
                )


            else:

                symbol = "?"

                color = (
                    0,
                    215,
                    255
                )


            cv2.putText(

                frame,

                f"{ppe_name}: {symbol}",

                (
                    x1 + 5,
                    panel_y
                ),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.42,

                color,

                1
            )


            panel_y += 20


        # ----------------------------------------------------
        # SHOES
        # ----------------------------------------------------

        # Current pretrained model does not
        # reliably support safety shoes.

        cv2.putText(

            frame,

            "SAFETY SHOES: ?",

            (
                x1 + 5,
                panel_y
            ),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.42,

            (0, 215, 255),

            1
        )


        # ====================================================
        # MISSING PPE MESSAGE
        # ====================================================

        if confirmed:

            missing_text = (

                "MISSING: "

                +

                ", ".join(
                    current_missing
                )
            )


            cv2.putText(

                frame,

                missing_text[:60],

                (
                    x1,
                    min(
                        frame_height - 10,
                        y2 + 25
                    )
                ),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.50,

                (0, 0, 255),

                2
            )


    # ========================================================
    # CLEAN INTERNAL TRACK MEMORY
    # ========================================================

    stale_tracks = []


    for track_id, seen in last_seen.items():

        if (
            current_time - seen
            >
            3
        ):

            stale_tracks.append(
                track_id
            )


    for track_id in stale_tracks:

        last_seen.pop(
            track_id,
            None
        )

        violation_start.pop(
            track_id,
            None
        )


    # ========================================================
    # ALARM
    # ========================================================

    if camera_violation:

        if (

            current_time
            -
            last_alarm_time

            >=

            ALARM_COOLDOWN

        ):

            winsound.Beep(
                2200,
                700
            )

            last_alarm_time = (
                current_time
            )


    # ========================================================
    # TOP DASHBOARD
    # ========================================================

    if camera_violation:

        banner_color = (
            0,
            0,
            255
        )

        title = (
            "CAMERA 1 | PPE VIOLATION"
        )


    else:

        banner_color = (
            0,
            130,
            0
        )

        title = (
            "CAMERA 1 | PPE MONITORING"
        )


    cv2.rectangle(

        frame,

        (0, 0),

        (1100, 100),

        banner_color,

        -1
    )


    cv2.putText(

        frame,

        title,

        (25, 38),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.85,

        (255, 255, 255),

        2
    )


    cv2.putText(

        frame,

        f"PEOPLE IN VIEW: {len(workers)}",

        (25, 75),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.55,

        (255, 255, 255),

        1
    )


    # ========================================================
    # CAMERA MISSING PPE
    # ========================================================

    if camera_missing:

        unique_missing = list(
            dict.fromkeys(
                camera_missing
            )
        )


        alert = (

            "MISSING PPE: "

            +

            ", ".join(
                unique_missing
            )
        )


        cv2.putText(

            frame,

            alert[:70],

            (350, 75),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.50,

            (255, 255, 255),

            2
        )


    # ========================================================
    # DISPLAY
    # ========================================================

    cv2.imshow(

        "Industrial PPE Compliance V7",

        frame
    )


    if (

        cv2.waitKey(1)
        &
        0xFF

        == ord("q")

    ):

        break


# ============================================================
# CLEANUP
# ============================================================

video.release()

cv2.destroyAllWindows()
import os
import cv2
import numpy as np
from ultralytics import YOLO


# ============================================================
# GENEL AYARLAR
# ============================================================

INPUT_VIDEO = "input/GeminiTrafic_Video.mp4"
OUTPUT_VIDEO = "output/gemini_sonuc.mp4"

FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

MODEL_NAME = "yolo11n.pt"
MODEL_IMAGE_SIZE = 640
CONFIDENCE_THRESHOLD = 0.25

SHOW_PREVIEW = True

VEHICLE_CLASS_IDS = [2, 3, 5, 7]


# ============================================================
# HIZ ÖLÇÜM BÖLGELERİ
# ============================================================

LEFT_TOP_LINE_Y = 180
LEFT_BOTTOM_LINE_Y = 360

RIGHT_TOP_LINE_Y = 300
RIGHT_BOTTOM_LINE_Y = 540


# ============================================================
# YOL ÖLÇÜLERİ VE HIZ KALİBRASYONU
# ============================================================

ROAD_WIDTH_METERS = 20.0
ROAD_LENGTH_METERS = 100.0

LEFT_SPEED_FACTOR = 0.50

# Sağ taraftaki değerler sol tarafla dengelendi.
RIGHT_INNER_LANE_SPEED_FACTOR = 0.45
RIGHT_OTHER_LANES_SPEED_FACTOR = 0.55

SPEED_LIMIT_KMH = 90.0

TARGET = np.array(
    [
        [0, 0],
        [ROAD_WIDTH_METERS, 0],
        [
            ROAD_WIDTH_METERS,
            ROAD_LENGTH_METERS
        ],
        [0, ROAD_LENGTH_METERS]
    ],
    dtype=np.float32
)


# ============================================================
# GÖRÜNTÜDEKİ YOL KÖŞELERİ
# ============================================================

LEFT_SOURCE = np.array(
    [
        [205, 0],
        [650, 0],
        [650, 719],
        [0, 719]
    ],
    dtype=np.float32
)

RIGHT_SOURCE = np.array(
    [
        [675, 0],
        [1120, 0],
        [1279, 719],
        [695, 719]
    ],
    dtype=np.float32
)


# ============================================================
# PERSPEKTİF DÖNÜŞÜMÜ
# ============================================================

class ViewTransformer:
    def __init__(self, source, target):
        self.matrix = cv2.getPerspectiveTransform(
            source.astype(np.float32),
            target.astype(np.float32)
        )

    def transform_point(self, point):
        point_array = np.array(
            [[point]],
            dtype=np.float32
        )

        transformed = cv2.perspectiveTransform(
            point_array,
            self.matrix
        )

        return transformed[0][0]


left_transformer = ViewTransformer(
    LEFT_SOURCE,
    TARGET
)

right_transformer = ViewTransformer(
    RIGHT_SOURCE,
    TARGET
)


# ============================================================
# YARDIMCI FONKSİYONLAR
# ============================================================

def get_divider_x(y):
    top_x = 662
    bottom_x = 675

    ratio = y / FRAME_HEIGHT

    return int(
        top_x
        + ((bottom_x - top_x) * ratio)
    )


def get_right_edge_x(y):
    top_x = 1120
    bottom_x = 1279

    ratio = y / FRAME_HEIGHT

    return int(
        top_x
        + ((bottom_x - top_x) * ratio)
    )


def get_road(point):
    x, y = point

    if x < get_divider_x(y):
        return "SOL"

    return "SAG"


def get_right_lane_information(point):
    """
    Sağ yolun orta refüje en yakın şeridini
    diğer sağ şeritlerden ayırır.
    """
    x, y = point

    divider_x = get_divider_x(y)
    right_edge_x = get_right_edge_x(y)

    road_pixel_width = (
        right_edge_x - divider_x
    )

    approximate_lane_width = (
        road_pixel_width / 4
    )

    inner_lane_limit = (
        divider_x
        + approximate_lane_width * 1.25
    )

    if x <= inner_lane_limit:
        return (
            "SAG-IC",
            RIGHT_INNER_LANE_SPEED_FACTOR
        )

    return (
        "SAG",
        RIGHT_OTHER_LANES_SPEED_FACTOR
    )


def crossed_down(previous_y, current_y, line_y):
    return (
        previous_y < line_y
        and current_y >= line_y
    )


def crossed_up(previous_y, current_y, line_y):
    return (
        previous_y > line_y
        and current_y <= line_y
    )


def calculate_distance(point1, point2):
    x_difference = float(
        point2[0] - point1[0]
    )

    y_difference = float(
        point2[1] - point1[1]
    )

    return float(
        np.sqrt(
            x_difference ** 2
            + y_difference ** 2
        )
    )


# ============================================================
# MODEL VE VİDEO
# ============================================================

os.makedirs(
    "output",
    exist_ok=True
)

model = YOLO(MODEL_NAME)
model.fuse()

video = cv2.VideoCapture(
    INPUT_VIDEO
)

if not video.isOpened():
    print("HATA: Video açılamadı!")
    print(INPUT_VIDEO)
    raise SystemExit

fps = video.get(
    cv2.CAP_PROP_FPS
)

frame_count = int(
    video.get(
        cv2.CAP_PROP_FRAME_COUNT
    )
)

if fps <= 0:
    print("HATA: FPS bilgisi okunamadı!")
    video.release()
    raise SystemExit

fourcc = cv2.VideoWriter_fourcc(
    *"mp4v"
)

writer = cv2.VideoWriter(
    OUTPUT_VIDEO,
    fourcc,
    fps,
    (FRAME_WIDTH, FRAME_HEIGHT)
)

if not writer.isOpened():
    print("HATA: Çıkış videosu oluşturulamadı!")
    video.release()
    raise SystemExit


# ============================================================
# TAKİP VERİLERİ
# ============================================================

previous_y_positions = {}

start_frames = {}
start_positions = {}
start_speed_factors = {}
start_lane_names = {}

measured_speeds = {}

completed_vehicles = set()
speeding_vehicles = set()

frame_number = 0
preview_enabled = SHOW_PREVIEW

print("--------------------------------")
print("Araç hız analizi başladı.")
print(f"FPS: {fps}")
print(f"Toplam kare: {frame_count}")
print(f"Sol katsayı: {LEFT_SPEED_FACTOR}")
print(
    "Sağ iç şerit katsayısı: "
    f"{RIGHT_INNER_LANE_SPEED_FACTOR}"
)
print(
    "Sağ diğer şerit katsayısı: "
    f"{RIGHT_OTHER_LANES_SPEED_FACTOR}"
)
print(f"Hız sınırı: {SPEED_LIMIT_KMH} km/h")
print(f"Çıkış: {OUTPUT_VIDEO}")
print("--------------------------------")


# ============================================================
# ANA VİDEO DÖNGÜSÜ
# ============================================================

while True:
    success, frame = video.read()

    if not success:
        break

    frame_number += 1

    if (
        frame.shape[1] != FRAME_WIDTH
        or frame.shape[0] != FRAME_HEIGHT
    ):
        frame = cv2.resize(
            frame,
            (FRAME_WIDTH, FRAME_HEIGHT)
        )

    results = model.track(
        source=frame,
        classes=VEHICLE_CLASS_IDS,
        conf=CONFIDENCE_THRESHOLD,
        imgsz=MODEL_IMAGE_SIZE,
        device="cpu",
        tracker="bytetrack.yaml",
        persist=True,
        verbose=False
    )

    result = results[0]

    # ========================================================
    # YOL ALANLARINI ÇİZ
    # ========================================================

    overlay = frame.copy()

    cv2.fillPoly(
        overlay,
        [LEFT_SOURCE.astype(np.int32)],
        (255, 100, 0)
    )

    cv2.fillPoly(
        overlay,
        [RIGHT_SOURCE.astype(np.int32)],
        (0, 100, 255)
    )

    frame = cv2.addWeighted(
        overlay,
        0.08,
        frame,
        0.92,
        0
    )

    cv2.polylines(
        frame,
        [LEFT_SOURCE.astype(np.int32)],
        True,
        (255, 130, 0),
        2
    )

    cv2.polylines(
        frame,
        [RIGHT_SOURCE.astype(np.int32)],
        True,
        (0, 130, 255),
        2
    )

    # ========================================================
    # SOL ÖLÇÜM ÇİZGİLERİ
    # ========================================================

    cv2.line(
        frame,
        (0, LEFT_TOP_LINE_Y),
        (
            get_divider_x(LEFT_TOP_LINE_Y),
            LEFT_TOP_LINE_Y
        ),
        (255, 130, 0),
        3
    )

    cv2.line(
        frame,
        (0, LEFT_BOTTOM_LINE_Y),
        (
            get_divider_x(LEFT_BOTTOM_LINE_Y),
            LEFT_BOTTOM_LINE_Y
        ),
        (255, 130, 0),
        3
    )

    cv2.putText(
        frame,
        "SOL HIZ BASLANGIC",
        (15, LEFT_TOP_LINE_Y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 130, 0),
        2
    )

    cv2.putText(
        frame,
        "SOL HIZ BITIS",
        (15, LEFT_BOTTOM_LINE_Y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 130, 0),
        2
    )

    # ========================================================
    # SAĞ ÖLÇÜM ÇİZGİLERİ
    # ========================================================

    cv2.line(
        frame,
        (
            get_divider_x(RIGHT_TOP_LINE_Y),
            RIGHT_TOP_LINE_Y
        ),
        (FRAME_WIDTH, RIGHT_TOP_LINE_Y),
        (0, 130, 255),
        3
    )

    cv2.line(
        frame,
        (
            get_divider_x(RIGHT_BOTTOM_LINE_Y),
            RIGHT_BOTTOM_LINE_Y
        ),
        (FRAME_WIDTH, RIGHT_BOTTOM_LINE_Y),
        (0, 130, 255),
        3
    )

    cv2.putText(
        frame,
        "SAG HIZ BITIS",
        (
            get_divider_x(RIGHT_TOP_LINE_Y) + 15,
            RIGHT_TOP_LINE_Y - 10
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 130, 255),
        2
    )

    cv2.putText(
        frame,
        "SAG HIZ BASLANGIC",
        (
            get_divider_x(RIGHT_BOTTOM_LINE_Y) + 15,
            RIGHT_BOTTOM_LINE_Y - 10
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 130, 255),
        2
    )

    left_active = 0
    right_active = 0

    # ========================================================
    # ARAÇLARI İŞLE
    # ========================================================

    if (
        result.boxes is not None
        and result.boxes.id is not None
    ):
        boxes = (
            result.boxes.xyxy
            .int()
            .cpu()
            .tolist()
        )

        class_ids = (
            result.boxes.cls
            .int()
            .cpu()
            .tolist()
        )

        track_ids = (
            result.boxes.id
            .int()
            .cpu()
            .tolist()
        )

        for box, class_id, track_id in zip(
            boxes,
            class_ids,
            track_ids
        ):
            x1, y1, x2, y2 = box

            anchor_point = (
                int((x1 + x2) / 2),
                int(y2)
            )

            road_name = get_road(
                anchor_point
            )

            track_key = (
                road_name,
                track_id
            )

            if road_name == "SOL":
                transformer = left_transformer
                current_lane_name = "SOL"
                current_speed_factor = LEFT_SPEED_FACTOR
                normal_color = (255, 130, 0)
                left_active += 1

            else:
                transformer = right_transformer

                (
                    current_lane_name,
                    current_speed_factor
                ) = get_right_lane_information(
                    anchor_point
                )

                normal_color = (0, 130, 255)
                right_active += 1

            transformed_point = (
                transformer.transform_point(
                    anchor_point
                )
            )

            previous_y = previous_y_positions.get(
                track_key
            )

            if previous_y is not None:
                # =============================================
                # SOL YOL
                # =============================================

                if road_name == "SOL":
                    if (
                        track_key not in start_frames
                        and crossed_down(
                            previous_y,
                            anchor_point[1],
                            LEFT_TOP_LINE_Y
                        )
                    ):
                        start_frames[track_key] = (
                            frame_number
                        )

                        start_positions[track_key] = (
                            transformed_point.copy()
                        )

                        start_speed_factors[track_key] = (
                            current_speed_factor
                        )

                        start_lane_names[track_key] = (
                            current_lane_name
                        )

                    if (
                        track_key in start_frames
                        and track_key not in completed_vehicles
                        and crossed_down(
                            previous_y,
                            anchor_point[1],
                            LEFT_BOTTOM_LINE_Y
                        )
                    ):
                        elapsed_frames = (
                            frame_number
                            - start_frames[track_key]
                        )

                        elapsed_seconds = (
                            elapsed_frames / fps
                        )

                        distance_meters = (
                            calculate_distance(
                                start_positions[track_key],
                                transformed_point
                            )
                        )

                        if elapsed_seconds > 0:
                            speed_factor = (
                                start_speed_factors[
                                    track_key
                                ]
                            )

                            speed_kmh = (
                                distance_meters
                                / elapsed_seconds
                            ) * 3.6 * speed_factor

                            measured_speeds[
                                track_key
                            ] = speed_kmh

                            completed_vehicles.add(
                                track_key
                            )

                            if speed_kmh >= SPEED_LIMIT_KMH:
                                speeding_vehicles.add(
                                    track_key
                                )

                # =============================================
                # SAĞ YOL
                # =============================================

                else:
                    if (
                        track_key not in start_frames
                        and crossed_up(
                            previous_y,
                            anchor_point[1],
                            RIGHT_BOTTOM_LINE_Y
                        )
                    ):
                        start_frames[track_key] = (
                            frame_number
                        )

                        start_positions[track_key] = (
                            transformed_point.copy()
                        )

                        start_speed_factors[track_key] = (
                            current_speed_factor
                        )

                        start_lane_names[track_key] = (
                            current_lane_name
                        )

                    if (
                        track_key in start_frames
                        and track_key not in completed_vehicles
                        and crossed_up(
                            previous_y,
                            anchor_point[1],
                            RIGHT_TOP_LINE_Y
                        )
                    ):
                        elapsed_frames = (
                            frame_number
                            - start_frames[track_key]
                        )

                        elapsed_seconds = (
                            elapsed_frames / fps
                        )

                        distance_meters = (
                            calculate_distance(
                                start_positions[track_key],
                                transformed_point
                            )
                        )

                        if elapsed_seconds > 0:
                            speed_factor = (
                                start_speed_factors[
                                    track_key
                                ]
                            )

                            speed_kmh = (
                                distance_meters
                                / elapsed_seconds
                            ) * 3.6 * speed_factor

                            measured_speeds[
                                track_key
                            ] = speed_kmh

                            completed_vehicles.add(
                                track_key
                            )

                            if speed_kmh >= SPEED_LIMIT_KMH:
                                speeding_vehicles.add(
                                    track_key
                                )

            previous_y_positions[track_key] = (
                anchor_point[1]
            )

            # =================================================
            # ARAÇ ETİKETİ
            # =================================================

            class_name = model.names[class_id]

            display_lane_name = (
                start_lane_names.get(
                    track_key,
                    current_lane_name
                )
            )

            if track_key in measured_speeds:
                speed = measured_speeds[
                    track_key
                ]

                if speed >= SPEED_LIMIT_KMH:
                    label = (
                        f"HIZ IHLALI "
                        f"{display_lane_name} "
                        f"ID:{track_id} "
                        f"{speed:.0f} km/h"
                    )

                    label_color = (0, 0, 255)

                else:
                    label = (
                        f"{display_lane_name} "
                        f"ID:{track_id} "
                        f"{class_name} "
                        f"{speed:.0f} km/h"
                    )

                    label_color = (0, 255, 0)

            elif track_key in start_frames:
                label = (
                    f"{display_lane_name} "
                    f"ID:{track_id} "
                    f"Olculuyor"
                )

                label_color = (0, 255, 255)

            else:
                label = (
                    f"{display_lane_name} "
                    f"ID:{track_id} "
                    f"{class_name}"
                )

                label_color = normal_color

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                label_color,
                2
            )

            cv2.putText(
                frame,
                label,
                (x1, max(25, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                label_color,
                2
            )

            cv2.circle(
                frame,
                anchor_point,
                4,
                (0, 255, 255),
                -1
            )

    # ========================================================
    # KÜÇÜK BİLGİ PANELİ — SOL ALT
    # ========================================================

    panel_overlay = frame.copy()

    cv2.rectangle(
        panel_overlay,
        (10, 590),
        (285, 710),
        (15, 15, 15),
        -1
    )

    frame = cv2.addWeighted(
        panel_overlay,
        0.70,
        frame,
        0.30,
        0
    )

    cv2.rectangle(
        frame,
        (10, 590),
        (285, 710),
        (100, 100, 100),
        1
    )

    cv2.putText(
        frame,
        f"Sol aktif: {left_active}",
        (22, 614),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        (255, 130, 0),
        1
    )

    cv2.putText(
        frame,
        f"Sag aktif: {right_active}",
        (22, 637),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        (0, 130, 255),
        1
    )

    cv2.putText(
        frame,
        f"Olculen: {len(completed_vehicles)}",
        (22, 660),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        (0, 255, 0),
        1
    )

    cv2.putText(
        frame,
        f"Ihlal: {len(speeding_vehicles)}",
        (22, 683),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        (0, 0, 255),
        1
    )

    cv2.putText(
        frame,
        f"Kare: {frame_number}/{frame_count}",
        (22, 704),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (220, 220, 220),
        1
    )

    writer.write(frame)

    if preview_enabled:
        cv2.imshow(
            "Gemini Trafik Hiz Analizi",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            preview_enabled = False
            cv2.destroyAllWindows()

            print(
                "Önizleme kapatıldı. "
                "İşlem devam ediyor."
            )

    if frame_number % 24 == 0:
        progress = (
            frame_number / frame_count
        ) * 100

        print(
            f"İlerleme: %{progress:.1f} "
            f"({frame_number}/{frame_count})"
        )


# ============================================================
# KAPAT
# ============================================================

video.release()
writer.release()
cv2.destroyAllWindows()

print("--------------------------------")
print("İşlem tamamlandı.")
print(
    f"Hızı ölçülen araç: "
    f"{len(completed_vehicles)}"
)
print(
    f"Hız ihlali yapan araç: "
    f"{len(speeding_vehicles)}"
)
print(f"Sonuç videosu: {OUTPUT_VIDEO}")
print("--------------------------------")
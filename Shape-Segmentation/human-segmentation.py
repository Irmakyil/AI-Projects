import os
import sys

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import cv2
from ultralytics import YOLO
import numpy as np

def pro_insan_takibi():
    try:
        # 1. SEGMENTASYON Modeli
        print("Model yükleniyor, lütfen bekleyin...")
        model = YOLO('yolov8n-seg.pt')

        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("HATA: Kamera aygıtı başlatılamadı!")
            return 

        cap.set(3, 1280) 
        cap.set(4, 720)


        while True:
            success, frame = cap.read()
            if not success:
                print("Kamera görüntü akışını kesti!")
                break

            # 2. Takip Modu (Tracking)
            # persist=True : Nesne kısa süre kaybolsa bile ID'sini hatırlar (Tracking).
            # classes=0    : Sadece 'İnsan' sınıfını takip et (COCO datasetinde 0=Person).
            # verbose=False: Terminali gereksiz loglarla doldurma.
            results = model.track(frame, persist=True, verbose=False, classes=0)

            if results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
                track_ids = results[0].boxes.id.cpu().numpy().astype(int)
                
                if results[0].masks is not None:
  
                    masks = results[0].masks.xy 
                    
                    for box, track_id, mask in zip(boxes, track_ids, masks):
                        x1, y1, x2, y2 = box
                        
                        mask_poly = np.array(mask, dtype=np.int32)
                        
                        overlay = frame.copy()
                        np.random.seed(int(track_id))
                        color = np.random.randint(0, 255, (3,)).tolist()
                        
                        cv2.fillPoly(overlay, [mask_poly], color)
                        
                        alpha = 0.4
                        frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)
                        
                        cv2.polylines(frame, [mask_poly], True, color, 2)

                        text = f"ID: {track_id}"
                        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
                        cv2.rectangle(frame, (x1, y1 - 20), (x1 + w, y1), color, -1)
                        cv2.putText(frame, text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

                count_text = f"Anlik Kisi: {len(track_ids)}"
                cv2.rectangle(frame, (10, 10), (250, 50), (0, 0, 0), -1)
                cv2.putText(frame, count_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            cv2.imshow("Profesyonel Insan Takibi (YOLOv8)", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("Kullanıcı çıkış yaptı.")
                break

        cap.release()
        cv2.destroyAllWindows()

    except Exception as e:
        print(f"Bir hata oluştu! \nHata Detayı: {e}")

if __name__ == "__main__":
    pro_insan_takibi()
    
    print("-" * 30)
    input("Pencereyi kapatmak için q tuşuna basın...")
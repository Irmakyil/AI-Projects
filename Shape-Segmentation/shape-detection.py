import os
import cv2
import numpy as np

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

class SekilDedektoru:
    """
    Bu sınıf, görüntüyü katman katman işleyerek geometrik şekilleri (Üçgen, Kare, Daire vb.)
    tespit etmek için tasarlanmıştır.
    """
    def __init__(self):

        self.renkler = {
            "Ucgen": (0, 255, 255),   
            "Kare": (255, 0, 255),    
            "Dikdortgen": (0, 100, 255), 
            "Besgen": (255, 0, 0),  
            "Daire": (0, 255, 0)      
        }

    def on_isleme_katmani(self, img):
        """
        KATMAN 1: Görüntüyü Siyah-Beyaz'a çevirir.
        """
        imgGray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) 
        imgBlur = cv2.GaussianBlur(imgGray, (7, 7), 1)  
        imgCanny = cv2.Canny(imgBlur, 50, 150)         
        return imgCanny

    def analiz_katmani(self, img_contours, original_img):
        """
        KATMAN 2: Kenarlardan yola çıkarak şeklin ismini belirler.
        """
        contours, _ = cv2.findContours(img_contours, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        
        sonuc_img = original_img.copy()

        for cnt in contours:
            area = cv2.contourArea(cnt)

            if area > 1000:
                peri = cv2.arcLength(cnt, True)
                
                # Köşeleri yaklaştır (Approximation)
                # 0.02 hassasiyet katsayısıdır.
                approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
                
                # Köşe Sayısı (Objenin ne olduğunu söyler)
                objCor = len(approx)
                x, y, w, h = cv2.boundingRect(approx)
                objectType = "Tanimsiz"

                # Mantık Kuralları
                if objCor == 3:
                    objectType = "Ucgen"
                elif objCor == 4:
                    # Kare mi Dikdörtgen mi? 
                    aspectRatio = float(w) / float(h)
                    if 0.95 < aspectRatio < 1.05:
                        objectType = "Kare"
                    else:
                        objectType = "Dikdortgen"
                elif objCor == 5:
                    objectType = "Besgen"
                elif objCor > 5:
                    objectType = "Daire"
                
                self.gorsel_katmani(sonuc_img, approx, x, y, w, h, objectType)
        
        return sonuc_img

    def gorsel_katmani(self, img, approx, x, y, w, h, shape_name):
        """
        KATMAN 3: Analiz edilen veriyi ekrana basar.
        """
        color = self.renkler.get(shape_name, (255, 255, 255))
        
        # Şeklin etrafını çiz
        cv2.drawContours(img, [approx], 0, color, 4)
        
        # İsim kutucuğu
        cv2.rectangle(img, (x, y-40), (x+150, y), color, -1) 
        cv2.putText(img, shape_name, (x + 10, y - 10), cv2.FONT_HERSHEY_COMPLEX, 0.7, (0, 0, 0), 2)
        
        # Koordinat bilgisi
        cv2.putText(img, f"Kose: {len(approx)}", (x, y + h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

def main():
    cap = cv2.VideoCapture(0)
    cap.set(3, 1280)
    cap.set(4, 720)
    
    detector = SekilDedektoru()
    
    print("Şekil Algılama Başladı... (Kare, Üçgen, Daire gösterin)")

    while True:
        success, frame = cap.read()
        if not success: break
        
        # 1. Aşama: Görüntüyü Hazırlama
        processed_frame = detector.on_isleme_katmani(frame)
        
        # 2. ve 3. Aşama: Analiz Et ve Çiz
        # processed_frame'i değil, orijinal frame'i boyamak istiyoruz ama analizi processed üzerinden yapıyoruz.
        final_frame = detector.analiz_katmani(processed_frame, frame)
        
        # Kullanıcıya ne gördüğümüzü göster (Sol üst köşe: Canny Filtresi)
        # Küçük bir pencerede makinenin nasıl gördüğünü (siyah-beyaz) gösterelim
        mini_preview = cv2.resize(processed_frame, (320, 180))
        mini_preview = cv2.cvtColor(mini_preview, cv2.COLOR_GRAY2BGR)
        final_frame[0:180, 0:320] = mini_preview
        cv2.putText(final_frame, "Makine Gorusu (Canny)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        cv2.imshow("Layered Shape Detection", final_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
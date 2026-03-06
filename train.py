from ultralytics import YOLO
import torch

def main():
    # ตรวจพบ GPU แล้ว ลุยได้เลย!
    device = 0 
    
    # ชี้ไปที่ไฟล์ yaml ที่อยู่ข้างในโฟลเดอร์ dataset เลย
    # ตรวจสอบชื่อโฟลเดอร์ 'rock-paper-scissors-sxsw-14' ให้ตรงเป๊ะนะครับ
    yaml_path = 'C:/Users/usEr/OneDrive/Desktop/Project/Animal_ObjectDetection/rock-paper-scissors-14/data.yaml'

    model = YOLO('yolov8m.pt') 

    model.train(
        data=yaml_path, 
        epochs=50, 
        imgsz=640, 
        workers=2, 
        batch=8, 
        device=device,
        name='rps_final_project'
    )

if __name__ == '__main__':
    main()
from roboflow import Roboflow

# ใช้ API Key และพิกัดโปรเจกต์ของคุณ
rf = Roboflow(api_key="21kziSV5zBCKtrWxOy4A")
project = rf.workspace("roboflow-58fyf").project("rock-paper-scissors-sxsw")
version = project.version(14)

# สั่งโหลดข้อมูล Format YOLOv8
print("กำลังเริ่มดาวน์โหลด Dataset... กรุณารอสักครู่")
dataset = version.download("yolov8")
print("ดาวน์โหลดเสร็จสมบูรณ์!")
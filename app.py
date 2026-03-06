import random
import base64
import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify
from ultralytics import YOLO

app = Flask(__name__)
model = YOLO('best.pt') # ใช้โมเดล mAP 92% ของคุณ

def determine_winner(user, bot):
    user = user.lower()
    if user == bot: return "DRAW"
    rules = {'rock': 'scissors', 'paper': 'rock', 'scissors': 'paper'}
    if bot == 'rock': return "YOU WIN" if user == 'paper' else "YOU LOSE"
    if bot == 'paper': return "YOU WIN" if user == 'scissors' else "YOU LOSE"
    if bot == 'scissors': return "YOU WIN" if user == 'rock' else "YOU LOSE"
    return "DRAW"

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed', methods=['POST'])
def video_feed():
    data = request.json['image']
    # แปลง Base64 เป็น OpenCV Image
    encoded_data = data.split(',')[1]
    nparr = np.frombuffer(base64.b64decode(encoded_data), np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # 1. AI ตรวจสอบ Real-time
    results = model(img, conf=0.5, verbose=False)
    user_choice = "none"
    
    if len(results[0].boxes) > 0:
        user_choice = model.names[int(results[0].boxes.cls[0])].lower()
        img = results[0].plot() # วาดกรอบลงเฟรม

    # 2. แปลงรูปกลับไปโชว์ที่หน้าเว็บ
    _, buffer = cv2.imencode('.jpg', img)
    processed_img = base64.b64encode(buffer).decode('utf-8')

    return jsonify({
        "processed_img": processed_img,
        "user_choice": user_choice.upper()
    })

# เพิ่ม API สุ่มของ Bot แยกต่างหากเพื่อไม่ให้สุ่มทุกเฟรม
@app.route('/bot_roll', methods=['GET'])
def bot_roll():
    bot_options = [
        {'id': 'rock', 'file': 'hammer.png'},
        {'id': 'paper', 'file': 'Paper.png'},
        {'id': 'scissors', 'file': 'scissors.jpg'}
    ]
    pick = random.choice(bot_options)
    return jsonify({
        "choice": pick['id'].upper(),
        "url": f"/static/bot_images/{pick['file']}"
    })

if __name__ == '__main__':
    app.run(debug=True, threaded=True)
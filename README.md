# Gesture LED Controller (Two-Hand AI + Arduino Uno)

ระบบควบคุมไฟ LED 5mm จำนวน 10 ดวง บน Arduino Uno ด้วยท่าทางนิ้วมือทั้ง 2 ข้างผ่านกล้องเว็บแคมแบบ Real-time พร้อมหน้าจอ Transparent Overlay HUD

## ฟีเจอร์หลัก
- ตรวจจับมือ 2 ข้างพร้อมกัน (`0` ถึง `10` นิ้ว) ด้วย MediaPipe HandLandmarker พร้อมระบบตรวจสอบมุมข้อต่อร่วมกับระยะห่าง
- **โหมดแสดงผล LED 4 รูปแบบ** (สลับด้วยปุ่ม `[M]` หรือท่าทาง):
  - `COUNT` (ค่าเริ่มต้น): `0` ปิดทั้งหมด (`STANDBY`), `1–9` เปิดเรียงซ้ายไปขวา (`ACTIVE`), `10` กระพริบพร้อมกัน (`BLINK ALL`)
  - `WAVE`: ไฟวิ่งสะท้อนไป-กลับตามจำนวนนิ้ว (`1–10`)
  - `BREATH`: ไฟสว่าง-หรี่เป็นจังหวะหายใจ (`1–10`)
  - `BINARY`: แสดงเลขฐานสอง (`0–10`) บน LED ฝั่งขวา
- **ท่าทางสั่งงานพิเศษ (Gesture Commands):**
  - **ท่าชูนิ้วชี้+ก้อย (Rock Pose)** ค้าง ~0.55 วินาที: สลับโหมดไฟอัตโนมัติ
  - **ท่าจีบนิ้วโป้ง-ชี้ (OK Pinch)** เลื่อนมือขึ้น-ลง: ปรับความสว่าง LED (`B:0..255` ผ่าน Software PWM)
- **Simulation Mode & Watchdog:** รันทดสอบกับกล้องได้ทันทีแม้ยังไม่เสียบบอร์ด เชื่อมต่ออัตโนมัติเมื่อเสียบ USB และมี Heartbeat Watchdog ฝั่ง Arduino ดับไฟอัตโนมัติหากขาดการติดต่อเกิน 4 วินาที
- **ปุ่มลัดบนหน้าจอ:** `[M]` สลับโหมด | `[+]` / `[-]` ปรับความสว่าง | `[T]` ทดสอบไฟวิ่ง | `[S]` เปิด/ปิดโครงกระดูกมือ | `[D]` Debug HUD | `[G]` เปิด/ปิด Gesture Commands | `[F]` เต็มจอ | `[Q]` หรือ `ESC` ออก
- **ไฟล์ตั้งค่า `config.json`:** ปรับค่าเริ่มต้น เช่น กล้อง, `stable_frames`, `default_mode`, `default_brightness` ได้โดยไม่ต้องแก้โค้ด

---

## โครงสร้างโฟลเดอร์
```text
gesture-led-controller/
├── arduino/gesture_led/gesture_led.ino   # โค้ด Arduino Uno (อัปโหลดลงบอร์ด 1 ครั้ง)
├── docs/wiring_diagram.png               # รูปผังการต่อวงจร LED 10 ดวง
├── models/hand_landmarker.task           # โมเดล AI ตรวจจับมือ (ทำงานออฟไลน์ได้)
├── src/                                  # ซอร์สโค้ด Python (Config, Detector, Serial, HUD)
├── tests/                                # ชุดทดสอบ Unit Tests
├── config.json                           # ไฟล์ตั้งค่าเริ่มต้นของระบบ
├── requirements.txt                      # รายการแพ็กเกจ Python
├── run.sh                                # ตัวรันอัตโนมัติสำหรับ Linux / macOS
└── run.bat                               # ตัวรันอัตโนมัติสำหรับ Windows
```

---

## การติดตั้งและใช้งานบนเครื่องอื่น (Copy & Run)

### 1. การต่อวงจรและอัปโหลดโค้ด Arduino (ทำ 1 ครั้ง)
1. ต่อวงจรตามภาพใน `docs/wiring_diagram.png`:
   - `LED 1` ถึง `LED 10` (ซ้ายไปขวา) ต่อเข้าขา **`D11, D10, D9, D8, D7, D6, D5, D4, D3, D2`** ผ่านตัวต้านทาน `220–470 Ohm` ตัวละ 1 ตัว
   - ขาสั้น `(-)` ของ LED ทุกดวงต่อเข้า Common GND Rail แล้วต่อเข้าขา **`GND`** ของ Arduino Uno
   - ห้ามใช้ขา `D0 (RX)` และ `D1 (TX)`
2. เปิดไฟล์ `arduino/gesture_led/gesture_led.ino` ด้วย Arduino IDE แล้วกด **Upload** ลงบอร์ด Arduino Uno (เมื่ออัปโหลดแล้ว บอร์ดจะจำโปรแกรมไว้ถาวร นำไปเสียบเครื่องอื่นได้ทันที)

### 2. การรันโปรแกรมบนเครื่องปลายทาง
คัดลอกโฟลเดอร์ `gesture-led-controller` ไปวางที่เครื่องปลายทาง (ไม่จำเป็นต้องคัดลอกโฟลเดอร์ `.venv` ไปด้วย):

**สำหรับ Ubuntu / Linux / macOS:**
```bash
cd gesture-led-controller
chmod +x run.sh
./run.sh
```

**สำหรับ Windows:**
- ดับเบิลคลิกไฟล์ `run.bat` (หรือรัน `run.bat` ใน Command Prompt)

> หมายเหตุ: การรันครั้งแรก สคริปต์จะสร้าง `.venv` และติดตั้งแพ็กเกจให้อัตโนมัติ รอบถัดไปจะเปิดใช้งานได้ทันที

### ตัวเลือกบรรทัดคำสั่งเพิ่มเติม (Optional)
```bash
./run.sh --camera 1             # เปลี่ยนกล้องเว็บแคม (ค่าเริ่มต้น 0)
./run.sh --port /dev/ttyACM0    # ระบุพอร์ต Arduino เอง (ปกติค้นหาให้อัตโนมัติ)
./run.sh --stable-frames 2      # ปรับจำนวนเฟรมหน่วงกันค่าแกว่ง (ค่าเริ่มต้น 2)
```

### กรณีพบปัญหาสิทธิ์พอร์ต USB บน Linux (`Permission denied`)
```bash
sudo usermod -aG dialout $USER
```
จากนั้น Log out แล้ว Log in ใหม่ 1 ครั้ง

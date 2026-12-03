# Hardware build

## Parts list

| Part | Recommended | Notes |
|---|---|---|
| Computer | **Raspberry Pi 5 (4 GB)** or Pi 4 (4 GB) | Pi 5 roughly doubles AI frame rate. Pi Zero 2 W works, but expect about 2-4 detection fps. |
| Storage | 32 GB+ microSD, A2 class | Raspberry Pi OS **64-bit** |
| Camera | **Raspberry Pi Camera Module 3** (or v2) | Use a NoIR version plus IR LEDs for night watch. Pi 5 needs the 22-to-15-pin ribbon. |
| Chassis | 2WD or 4WD robot car chassis with TT gear motors | Any "Raspberry Pi robot car kit" works. |
| Motor driver | **TB6612FNG** (preferred) or L298N | The TB6612 wastes far less battery as heat. |
| Distance sensor | HC-SR04 ultrasonic | Plus a 1 kΩ and a 2 kΩ resistor for the echo divider |
| Battery | 2S Li-ion pack (7.4 V, 2000+ mAh) with BMS | Or 6x AA NiMH for a first test |
| Pi power | **5 V buck converter, 3 A (Pi 4) / 5 A (Pi 5)** | Do not power the Pi from the L298N's 5 V pin |
| Misc | Jumper wires, switch, standoffs, 5 V fan (Pi 5 active cooler) | Continuous AI inference makes the Pi hot |

## Wiring

All GPIO numbers are **BCM** (what the config uses). Physical header pins are in brackets.

```
             Raspberry Pi                         Motor driver (L298N / TB6612)
  GPIO17 [11] ───────────────────────────────►  IN1  / AIN1   left forward
  GPIO27 [13] ───────────────────────────────►  IN2  / AIN2   left backward
  GPIO12 [32] ───────────────────────────────►  ENA  / PWMA   left enable (held HIGH)
  GPIO23 [16] ───────────────────────────────►  IN3  / BIN1   right forward
  GPIO24 [18] ───────────────────────────────►  IN4  / BIN2   right backward
  GPIO13 [33] ───────────────────────────────►  ENB  / PWMB   right enable (held HIGH)
  3V3    [1]  ───────────────────────────────►  (TB6612 only) VCC + STBY
  GND    [6]  ───────────────────────────────►  GND   ◄── COMMON GROUND (essential)

             Raspberry Pi                         HC-SR04
  5V     [2]  ───────────────────────────────►  VCC
  GPIO5  [29] ───────────────────────────────►  TRIG
  GPIO6  [31] ◄──┬── 1 kΩ ───────────────────── ECHO   (ECHO outputs 5 V!)
                 └── 2 kΩ ── GND                     divider brings it to 3.3 V
  GND    [9]  ───────────────────────────────►  GND

  Camera ribbon → CAM/DISP 0 connector
```

**How speed control works:** gpiozero 2.x puts the PWM duty cycle on the direction pins (IN1-IN4) and holds ENA/ENB HIGH. This was confirmed by the hardware-in-the-loop simulation (`guardian-drive run --hil`), which reads the pins back. Both the L298N and the TB6612 accept PWM on those pins.

**L298N users:** remove the ENA/ENB jumpers and wire them to GPIO12/13 as shown. The software then also controls *enable*, so `close()` / a crash de-energises the bridge. (Leaving the jumpers on also drives the motors, but then the board is always enabled.) The original Arduino project had no PWM at all, which is why it only had full speed or stop.

## Power design

```
 2S battery 7.4 V ──► switch ──┬──► motor driver VM / 12V terminal ──► motors
                               │
                               └──► 5 V buck converter (3-5 A) ──► Pi USB-C or 5V/GND pins
                                                     │
 all grounds tied together ◄─────────────────────────┘
```

Why this matters: motors pull current spikes when they start or stall. If the Pi shares a weak regulator with them, the voltage dips and the Pi brownouts and reboots at random. The original project had the same problem with its ESP8266 on the Arduino's 3.3 V pin. Two separate supply paths with a common ground fixes it.

## Camera notes

- Enable nothing manually: Pi OS Bookworm detects the camera automatically. Test it with `rpicam-hello -t 2000`.
- If the image is upside down, set `rotate_180 = true` in `[camera]`.
- For night watch: use a NoIR camera with 850 nm IR illuminators. The tamper detector's "covered" check uses brightness, so set `tamper_enabled = false` if your scene is genuinely pitch black at night without IR.

## First power-on

1. **Lift the robot so the wheels are off the ground.**
2. `./scripts/install.sh` (runs `guardian-drive selftest` at the end)
3. `guardian-drive selftest --wiggle` spins both wheels forward briefly. If a wheel spins backwards, swap that motor's two wires, or swap its `*_forward` / `*_backward` pins in the config.
4. In the dashboard, test the **EMERGENCY STOP** and close the browser tab while driving: the wheels must stop within half a second (the watchdog).
5. Put a hand in front of the ultrasonic sensor: forward motion should be blocked, while turning still works.
6. Put it on the floor and drive.

## v3 / v4 add-ons

Everything below is optional: each part switches on its feature, and the robot runs without it.
Install the extra drivers once: `sudo apt install libportaudio2 && .venv/bin/pip install -e ".[robot]"`, and enable I2C and the serial port in `sudo raspi-config`.

| Part | Feature | Connection | Config |
|---|---|---|---|
| **RPLidar A1/C1** (USB) | mapping, localisation, live obstacles | USB → `/dev/ttyUSB0` | `[autonomy] lidar_port` |
| **Wheel encoders** (motors with Hall encoders, or slotted-disc + IR) | odometry | 4 GPIO, e.g. GPIO16, 26, 22, 25 | `[autonomy] encoder_pins = [16, 26, 22, 25]`, `ticks_per_m` |
| **MPU-6050** IMU | lifted / tipped / impact detection | I2C: SDA GPIO2 [3], SCL GPIO3 [5], 3V3, GND | `[autonomy] imu = true` |
| **INA219** current/voltage sensor | battery percentage, charging, auto-dock | I2C (same bus, address 0x40), in series with the battery + lead | `battery_monitor = "ina219"` |
| **2x TCRT5000** (or Sharp GP2Y0D805) downward IR | cliff / stair stop | GPIO20 [38] front, GPIO21 [40] rear (digital out: LOW = floor seen) | `cliff_front_pin = 20`, `cliff_rear_pin = 21` |
| **Charging dock** | self-charging | two spring contacts or pogo pins on the robot, a 8.4 V 2S charger in the dock, an **AprilTag 36h11 (id 0)** printed at 10 cm above the contacts | place `dock_approach` 0.8 m in front |
| **USB microphone** | smoke/CO alarm, glass break, loud noise | USB | `[audio] device` |
| **SIM7600 / SIM800 modem** | SMS alerts when the internet is down | USB or UART | `[alerts] sms_port`, `sms_numbers` |
| **REYAX RYLR998** LoRa (868/915 MHz) | long-range backup alerts to a base station | USB-UART adapter | `[alerts] lora_port`, `lora_address`; `lora_secret` in `data/secrets.toml` |
| **u-blox NEO-6M / M8N** GPS | outdoor geofence, theft tracking | UART: TX→GPIO15 [10], RX→GPIO14 [8] (`/dev/serial0`; enable the serial port, disable the serial console in `raspi-config`) | `[v4] gps_port`, `geofence` |
| **Coral USB Accelerator** | ~5-10x faster detection | USB 3 | `[detector] accelerator = "edgetpu"`, then `guardian-drive download-model --edgetpu` |
| **Second camera** (any device that can send an HTTPS POST) | fixed camera that dispatches the robot | network | `guardian-drive link-camera porch --place front_door` |

Notes:

- **Cliff sensors fail safe.** The inputs use the Pi's internal pull-up, so a loose wire reads as "no floor", and a read error also counts as a cliff. Mount them 1-2 cm above the floor at the front and rear edges; test on a table edge with the wheels powered off first.
- **Battery percentage** comes from the pack voltage (2S Li-ion: 6.0 V empty, 8.4 V full, non-linear curve in `voltage_to_percent`). The INA219 shunt must sit on the battery side of the switch so it also sees the charging current from the dock.
- **Mapping.** Drive the robot through every room once in manual mode with the lidar connected; the map is saved to `data/map.npz`. Then add your rooms as `[[autonomy.places]]` with their coordinates (shown in the dashboard as you drive).
- **Power budget.** Lidar ~0.5 W, Coral ~2 W peak, modem up to 2 A bursts when transmitting: give the modem its own 5 V supply or a large capacitor.
- **PUF identity on hardware** needs SRAM whose power-up state you can read: an external SPI SRAM (e.g. 23LC1024) read before it is written, or an RP2040/STM32 helper that dumps its uninitialised RAM to the Pi at boot (`data/sram_dump.bin`, `[v4] puf = "sram_dump"`).

## Performance tuning

| Setting | Effect |
|---|---|
| `detector.every_n_frames` | 2 = detect every other frame. Raise it on a Pi Zero / Pi 3. |
| `detector.threads` | 4 on a Pi 4/5 |
| `camera.width/height` | 640x480 is the sweet spot; the model sees 300x300 anyway |
| `web.stream_quality` | Lower JPEG quality = smoother stream on weak Wi-Fi |
| `detector.accelerator` | `edgetpu` with a Coral USB Accelerator frees the CPU for navigation and audio |

/*
 * Gesture LED Controller - Arduino Uno Firmware
 * ---------------------------------------------
 * Controls 10x 5mm LEDs wired to Digital Pins D11 down to D2
 * (matching docs/wiring_diagram.png: LED 1 = D11 ... LED 10 = D2).
 *
 * Serial Protocol (115200 baud, newline-terminated '\n'):
 *   "0"        -> Turn OFF all 10 LEDs
 *   "1".."9"   -> Active count 1..9 (behavior depends on DisplayMode)
 *   "10"       -> Active count 10 (BLINK ALL in COUNT mode)
 *   "T"        -> Run non-blocking LED sweep test (LED 1 -> LED 10 -> LED 1)
 *   "M:COUNT"  -> Bar graph 1..9 + Blink All at 10 (default)
 *   "M:WAVE"   -> Bouncing Knight-Rider wave across 1..N LEDs
 *   "M:BREATH" -> Smooth breathing fade across 1..N LEDs
 *   "M:BINARY" -> 4-bit binary readout on right-aligned LEDs 7..10
 *   "B:<0..255>" -> Set master LED brightness (software PWM across all 10 pins)
 *   "PING"     -> Reply "READY:GESTURE_LED_UNO"
 *
 * Safety:
 *   Heartbeat Watchdog automatically turns off all LEDs if no command arrives
 *   from the host within WATCHDOG_TIMEOUT_MS (4000 ms) after connection.
 */

#include <Arduino.h>

const uint8_t NUM_LEDS = 10;
// Pin order matches Breadboard Left-to-Right (LED 1 -> LED 10)
const uint8_t LED_PINS[NUM_LEDS] = {11, 10, 9, 8, 7, 6, 5, 4, 3, 2};

const unsigned long SERIAL_BAUD = 115200;
const unsigned long BLINK_INTERVAL_MS = 250;
const unsigned long SWEEP_STEP_MS = 60;
const unsigned long WAVE_STEP_MS = 75;
const unsigned long BREATH_STEP_MS = 25;
const unsigned long WATCHDOG_TIMEOUT_MS = 4000;
const unsigned long PWM_STEP_US = 300;  // 31 steps * 300us ~= 9.3ms (~107 Hz)
const uint8_t PWM_LEVELS = 31;

enum DisplayMode {
  DISP_COUNT,
  DISP_WAVE,
  DISP_BREATH,
  DISP_BINARY
};

DisplayMode displayMode = DISP_COUNT;
bool testSweepActive = false;
uint8_t activeCount = 0;
uint8_t masterBrightness = 255;

// Per-LED target intensity (0..255) and quantized software-PWM level (0..31)
uint8_t ledIntensity[NUM_LEDS];
uint8_t ledPwmLevels[NUM_LEDS];
uint8_t pwmTick = 0;
unsigned long lastPwmUs = 0;

// Non-blocking animation timers
unsigned long lastBlinkToggleMs = 0;
bool blinkState = false;

unsigned long lastSweepStepMs = 0;
int8_t sweepIndex = 0;
int8_t sweepDir = 1;

unsigned long lastWaveStepMs = 0;
int8_t waveIndex = 0;
int8_t waveDir = 1;

unsigned long lastBreathStepMs = 0;
int16_t breathValue = 0;
int8_t breathDir = 8;

// Watchdog state
unsigned long lastCommandMs = 0;
bool watchdogArmed = false;
bool watchdogTripped = false;

// Serial line buffer
char rxBuffer[24];
uint8_t rxLen = 0;

void updatePwmLevels() {
  for (uint8_t i = 0; i < NUM_LEDS; i++) {
    uint16_t scaled = (static_cast<uint16_t>(ledIntensity[i]) * masterBrightness) / 255;
    if (scaled == 0) {
      ledPwmLevels[i] = 0;
    } else {
      uint8_t lvl = static_cast<uint8_t>(scaled >> 3);
      ledPwmLevels[i] = (lvl == 0) ? 1 : lvl;
    }
  }
}

void setAllIntensity(uint8_t intensity) {
  for (uint8_t i = 0; i < NUM_LEDS; i++) {
    ledIntensity[i] = intensity;
  }
  updatePwmLevels();
}

void refreshSoftPwm() {
  unsigned long nowUs = micros();
  if (nowUs - lastPwmUs < PWM_STEP_US) {
    return;
  }
  lastPwmUs = nowUs;

  pwmTick++;
  if (pwmTick >= PWM_LEVELS) {
    pwmTick = 0;
  }

  for (uint8_t i = 0; i < NUM_LEDS; i++) {
    digitalWrite(LED_PINS[i], (ledPwmLevels[i] > pwmTick) ? HIGH : LOW);
  }
}

void applyStaticDisplay() {
  if (activeCount == 0) {
    setAllIntensity(0);
    return;
  }

  if (displayMode == DISP_COUNT) {
    if (activeCount >= NUM_LEDS) {
      blinkState = true;
      lastBlinkToggleMs = millis();
      setAllIntensity(255);
    } else {
      for (uint8_t i = 0; i < NUM_LEDS; i++) {
        ledIntensity[i] = (i < activeCount) ? 255 : 0;
      }
      updatePwmLevels();
    }
  } else if (displayMode == DISP_BINARY) {
    for (uint8_t i = 0; i < NUM_LEDS; i++) {
      uint8_t bitPos = (NUM_LEDS - 1) - i;
      bool bitSet = (bitPos < 8) && ((activeCount >> bitPos) & 0x01);
      ledIntensity[i] = bitSet ? 255 : 0;
    }
    updatePwmLevels();
  } else if (displayMode == DISP_WAVE) {
    waveIndex = 0;
    waveDir = 1;
    lastWaveStepMs = millis();
    for (uint8_t i = 0; i < NUM_LEDS; i++) {
      ledIntensity[i] = (i == 0) ? 255 : 0;
    }
    updatePwmLevels();
  } else if (displayMode == DISP_BREATH) {
    breathValue = 40;
    breathDir = 8;
    lastBreathStepMs = millis();
    for (uint8_t i = 0; i < NUM_LEDS; i++) {
      ledIntensity[i] = (i < activeCount) ? static_cast<uint8_t>(breathValue) : 0;
    }
    updatePwmLevels();
  }
}

void startTestSweep() {
  testSweepActive = true;
  sweepIndex = 0;
  sweepDir = 1;
  lastSweepStepMs = millis();
  for (uint8_t i = 0; i < NUM_LEDS; i++) {
    ledIntensity[i] = (i == 0) ? 255 : 0;
  }
  updatePwmLevels();
}

bool parseNonNegativeInt(const char *str, int &outVal) {
  if (str[0] == '\0') {
    return false;
  }
  for (uint8_t i = 0; str[i] != '\0'; i++) {
    if (str[i] < '0' || str[i] > '9') {
      return false;
    }
  }
  outVal = atoi(str);
  return true;
}

void handleCommand(const char *cmd) {
  if (cmd[0] == '\0') {
    return;
  }

  lastCommandMs = millis();
  watchdogArmed = true;
  watchdogTripped = false;

  if (strcmp(cmd, "PING") == 0) {
    Serial.println(F("READY:GESTURE_LED_UNO"));
    return;
  }

  if (strcmp(cmd, "T") == 0 || strcmp(cmd, "t") == 0) {
    startTestSweep();
    Serial.println(F("OK:TEST"));
    return;
  }

  if (strncmp(cmd, "M:", 2) == 0) {
    const char *modeName = cmd + 2;
    if (strcmp(modeName, "COUNT") == 0) {
      displayMode = DISP_COUNT;
    } else if (strcmp(modeName, "WAVE") == 0) {
      displayMode = DISP_WAVE;
    } else if (strcmp(modeName, "BREATH") == 0) {
      displayMode = DISP_BREATH;
    } else if (strcmp(modeName, "BINARY") == 0) {
      displayMode = DISP_BINARY;
    } else {
      return;
    }
    testSweepActive = false;
    applyStaticDisplay();
    Serial.print(F("OK:MODE:"));
    Serial.println(modeName);
    return;
  }

  if (strncmp(cmd, "B:", 2) == 0) {
    int val = 0;
    if (!parseNonNegativeInt(cmd + 2, val)) {
      return;
    }
    if (val < 0) val = 0;
    if (val > 255) val = 255;
    masterBrightness = static_cast<uint8_t>(val);
    updatePwmLevels();
    Serial.print(F("OK:BRIGHTNESS:"));
    Serial.println(masterBrightness);
    return;
  }

  int value = 0;
  if (!parseNonNegativeInt(cmd, value)) {
    return;
  }
  if (value < 0) value = 0;
  if (value > NUM_LEDS) value = NUM_LEDS;

  uint8_t nextCount = static_cast<uint8_t>(value);
  bool countChanged = (nextCount != activeCount);
  activeCount = nextCount;

  if (testSweepActive) {
    testSweepActive = false;
    applyStaticDisplay();
    return;
  }

  if (countChanged || displayMode == DISP_COUNT || displayMode == DISP_BINARY) {
    if (displayMode == DISP_COUNT && activeCount >= NUM_LEDS && !countChanged) {
      // Avoid resetting active blink phase on periodic heartbeat
      return;
    }
    applyStaticDisplay();
  }
}

void processSerial() {
  while (Serial.available() > 0) {
    char c = static_cast<char>(Serial.read());
    if (c == '\r') {
      continue;
    }
    if (c == '\n') {
      rxBuffer[rxLen] = '\0';
      handleCommand(rxBuffer);
      rxLen = 0;
    } else if (rxLen < sizeof(rxBuffer) - 1) {
      rxBuffer[rxLen++] = c;
    } else {
      rxLen = 0;
    }
  }
}

void updateAnimations() {
  unsigned long now = millis();

  if (watchdogArmed && !watchdogTripped && (now - lastCommandMs >= WATCHDOG_TIMEOUT_MS)) {
    watchdogTripped = true;
    testSweepActive = false;
    activeCount = 0;
    setAllIntensity(0);
    Serial.println(F("WARN:WATCHDOG_OFF"));
    return;
  }

  if (testSweepActive) {
    if (now - lastSweepStepMs >= SWEEP_STEP_MS) {
      lastSweepStepMs = now;
      sweepIndex += sweepDir;
      if (sweepIndex >= NUM_LEDS) {
        sweepDir = -1;
        sweepIndex = NUM_LEDS - 2;
      } else if (sweepIndex < 0) {
        testSweepActive = false;
        applyStaticDisplay();
        return;
      }
      for (uint8_t i = 0; i < NUM_LEDS; i++) {
        ledIntensity[i] = (i == static_cast<uint8_t>(sweepIndex)) ? 255 : 0;
      }
      updatePwmLevels();
    }
    return;
  }

  if (activeCount == 0) {
    return;
  }

  if (displayMode == DISP_COUNT && activeCount >= NUM_LEDS) {
    if (now - lastBlinkToggleMs >= BLINK_INTERVAL_MS) {
      lastBlinkToggleMs = now;
      blinkState = !blinkState;
      setAllIntensity(blinkState ? 255 : 0);
    }
  } else if (displayMode == DISP_WAVE) {
    if (now - lastWaveStepMs >= WAVE_STEP_MS) {
      lastWaveStepMs = now;
      if (activeCount == 1) {
        blinkState = !blinkState;
        ledIntensity[0] = blinkState ? 255 : 64;
        for (uint8_t i = 1; i < NUM_LEDS; i++) ledIntensity[i] = 0;
      } else {
        int8_t prevIndex = waveIndex;
        waveIndex += waveDir;
        if (waveIndex >= static_cast<int8_t>(activeCount)) {
          waveDir = -1;
          waveIndex = static_cast<int8_t>(activeCount) - 2;
        } else if (waveIndex < 0) {
          waveDir = 1;
          waveIndex = (activeCount > 1) ? 1 : 0;
        }
        for (uint8_t i = 0; i < NUM_LEDS; i++) {
          if (i == static_cast<uint8_t>(waveIndex)) {
            ledIntensity[i] = 255;
          } else if (i == static_cast<uint8_t>(prevIndex)) {
            ledIntensity[i] = 85;
          } else {
            ledIntensity[i] = 0;
          }
        }
      }
      updatePwmLevels();
    }
  } else if (displayMode == DISP_BREATH) {
    if (now - lastBreathStepMs >= BREATH_STEP_MS) {
      lastBreathStepMs = now;
      breathValue += breathDir;
      if (breathValue >= 255) {
        breathValue = 255;
        breathDir = -8;
      } else if (breathValue <= 16) {
        breathValue = 16;
        breathDir = 8;
      }
      for (uint8_t i = 0; i < NUM_LEDS; i++) {
        ledIntensity[i] = (i < activeCount) ? static_cast<uint8_t>(breathValue) : 0;
      }
      updatePwmLevels();
    }
  }
}

void setup() {
  for (uint8_t i = 0; i < NUM_LEDS; i++) {
    pinMode(LED_PINS[i], OUTPUT);
    digitalWrite(LED_PINS[i], LOW);
    ledIntensity[i] = 0;
    ledPwmLevels[i] = 0;
  }

  Serial.begin(SERIAL_BAUD);
  Serial.println(F("READY:GESTURE_LED_UNO"));

  lastCommandMs = millis();
  activeCount = 0;
  startTestSweep();
}

void loop() {
  processSerial();
  updateAnimations();
  refreshSoftPwm();
}

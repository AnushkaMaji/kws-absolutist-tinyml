/* Command responder for absolutist keyword spotting.
   Based on the TensorFlow Lite Micro "micro_speech" example (Apache 2.0, The TensorFlow Authors).

   What it does:
   1) Sends every NEW detection to the base station (laptop) over USB serial as one line:
        DETECT,<word>,<score 0-255>,<time ms>
      The base station app (base_station.py) reads these lines.
   2) Lights the RGB LED for 1.5 s: GREEN = absolutist keyword, BLUE = unknown speech.
   3) Blinks the orange built-in LED on every inference, to show the model is running. */

#if defined(ARDUINO) && !defined(ARDUINO_ARDUINO_NANO33BLE)
#define ARDUINO_EXCLUDE_CODE
#endif

#ifndef ARDUINO_EXCLUDE_CODE

#include "command_responder.h"
#include "Arduino.h"

void RespondToCommand(tflite::ErrorReporter* error_reporter,
                      int32_t current_time, const char* found_command,
                      uint8_t score, bool is_new_command) {
  static bool is_initialized = false;
  if (!is_initialized) {
    pinMode(LED_BUILTIN, OUTPUT);
    pinMode(LEDR, OUTPUT);
    pinMode(LEDG, OUTPUT);
    pinMode(LEDB, OUTPUT);
    // RGB LEDs on the Nano 33 BLE Sense are active LOW: HIGH = off
    digitalWrite(LEDR, HIGH);
    digitalWrite(LEDG, HIGH);
    digitalWrite(LEDB, HIGH);
    is_initialized = true;
  }
  static int32_t last_command_time = 0;
  static int count = 0;

  // A new detection that is not "silence"
  if (is_new_command && strcmp(found_command, "silence") != 0) {
    // Machine-readable line for the base station
    Serial.print("DETECT,");
    Serial.print(found_command);
    Serial.print(",");
    Serial.print(score);
    Serial.print(",");
    Serial.println(current_time);

    last_command_time = current_time;
    digitalWrite(LEDR, HIGH);
    digitalWrite(LEDG, HIGH);
    digitalWrite(LEDB, HIGH);
    if (strcmp(found_command, "unknown") == 0) {
      digitalWrite(LEDB, LOW);   // blue = speech, but not one of the 5 keywords
    } else {
      digitalWrite(LEDG, LOW);   // green = absolutist keyword detected
    }
  }

  // Switch the RGB LED off 1.5 s after the last detection
  if (last_command_time != 0) {
    if (last_command_time < (current_time - 1500)) {
      last_command_time = 0;
      digitalWrite(LEDR, HIGH);
      digitalWrite(LEDG, HIGH);
      digitalWrite(LEDB, HIGH);
    }
  }

  // Blink the built-in LED on every inference (shows the system is alive)
  ++count;
  digitalWrite(LED_BUILTIN, (count & 1) ? HIGH : LOW);
}

#endif  // ARDUINO_EXCLUDE_CODE

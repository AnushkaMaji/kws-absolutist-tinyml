"""
Base station for the absolutist keyword spotter (Arduino Nano 33 BLE Sense)

The Arduino runs the keyword-spotting model on-device and sends one line over USB serial
for every new detection:
        DETECT,<word>,<score 0-255>,<board time ms>

This app runs on the laptop and has two modes:
  1) live  - shows every detected word as it happens, keeps running counts, and logs to CSV
  2) test  - measures REAL-TIME accuracy: it asks you to say a random keyword, waits for the
             board's answer, and at the end prints accuracy + a confusion table

Usage (Windows PowerShell):
    py -m pip install pyserial
    py base_station.py              -> live mode, finds the Arduino port automatically
    py base_station.py test         -> real-time accuracy test (5 rounds of each keyword)
    py base_station.py live COM5    -> give the port yourself if auto-detect fails
"""
import csv
import random
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime

import serial
import serial.tools.list_ports

KEYWORDS = ["never", "none", "all", "must", "only"]
BAUD = 115200
TEST_ROUNDS_PER_WORD = 5        # test mode: how many times each keyword is prompted
TEST_TIMEOUT_S = 3.0            # test mode: how long to wait for the board after the prompt


def find_arduino_port():
    """Return the first serial port that looks like an Arduino, or None."""
    for p in serial.tools.list_ports.comports():
        desc = f"{p.description} {p.manufacturer or ''}".lower()
        if "arduino" in desc or "nano 33" in desc or p.vid == 0x2341:
            return p.device
    ports = [p.device for p in serial.tools.list_ports.comports()]
    return ports[0] if len(ports) == 1 else None


def open_board(port):
    ser = serial.Serial(port, BAUD, timeout=0.1)
    time.sleep(2.0)                 # give the board a moment after the port opens
    ser.reset_input_buffer()
    return ser


def read_detection(ser):
    """Read one line; return (word, score, board_ms) for DETECT lines, else None."""
    line = ser.readline().decode(errors="ignore").strip()
    if not line:
        return None
    if line.startswith("DETECT,"):
        try:
            _, word, score, t = line.split(",")
            return word, int(score), int(t)
        except ValueError:
            return None
    if line.startswith("READY"):
        print(f"[board] {line}")
    return None


def live_mode(ser):
    log_name = f"detections_{datetime.now():%Y%m%d_%H%M%S}.csv"
    counts = Counter()
    print("\nLIVE MODE - speak near the board. Ctrl+C to stop.\n")
    print(f"{'time':10s} {'word':10s} {'score':>5s}")
    with open(log_name, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["laptop_time", "word", "score", "board_ms"])
        try:
            while True:
                det = read_detection(ser)
                if det is None:
                    continue
                word, score, board_ms = det
                now = datetime.now()
                writer.writerow([now.isoformat(timespec="milliseconds"), word, score, board_ms])
                f.flush()
                counts[word] += 1
                tag = ">> ABSOLUTIST WORD <<" if word in KEYWORDS else "(other speech)"
                print(f"{now:%H:%M:%S}   {word:10s} {score:5d}   {tag}")
        except KeyboardInterrupt:
            pass
    print("\nDetections this session:")
    for w in KEYWORDS + ["unknown"]:
        print(f"  {w:8s} {counts[w]}")
    total_abs = sum(counts[w] for w in KEYWORDS)
    print(f"  absolutist words total: {total_abs}")
    print(f"Log saved to {log_name}")


def test_mode(ser):
    prompts = KEYWORDS * TEST_ROUNDS_PER_WORD
    random.shuffle(prompts)
    results = []                                # (asked, heard)
    confusion = defaultdict(Counter)
    print(f"\nREAL-TIME TEST - {len(prompts)} prompts. Say the word shown, once, after 'NOW'.")
    input("Press Enter to start...")
    for i, word in enumerate(prompts, 1):
        print(f"\n[{i}/{len(prompts)}] Get ready: '{word.upper()}'")
        time.sleep(1.0)
        ser.reset_input_buffer()
        print("   NOW")
        heard = "missed"
        t_end = time.time() + TEST_TIMEOUT_S
        while time.time() < t_end:
            det = read_detection(ser)
            if det and det[0] in KEYWORDS:      # first keyword the board reports
                heard = det[0]
                break
        mark = "correct" if heard == word else "WRONG"
        print(f"   board heard: {heard:8s} -> {mark}")
        results.append((word, heard))
        confusion[word][heard] += 1
        time.sleep(1.5)                         # let the recognizer's suppression window pass

    correct = sum(a == h for a, h in results)
    print(f"\nREAL-TIME ACCURACY: {correct}/{len(results)} = {correct / len(results):.1%}")
    cols = KEYWORDS + ["missed"]
    print("\nRows = word said, columns = what the board reported")
    print(f"{'':8s}" + "".join(f"{c:>8s}" for c in cols))
    for w in KEYWORDS:
        print(f"{w:8s}" + "".join(f"{confusion[w][c]:8d}" for c in cols))
    name = f"realtime_test_{datetime.now():%Y%m%d_%H%M%S}.csv"
    with open(name, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["asked", "heard"])
        writer.writerows(results)
    print(f"\nResults saved to {name}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "live"
    port = sys.argv[2] if len(sys.argv) > 2 else find_arduino_port()
    if port is None:
        print("Could not find the Arduino. Close the Arduino IDE Serial Monitor, then run e.g.:")
        print("    py base_station.py live COM5")
        print("Available ports:", [p.device for p in serial.tools.list_ports.comports()])
        sys.exit(1)
    print(f"Connecting to {port} ...")
    board = open_board(port)
    try:
        test_mode(board) if mode == "test" else live_mode(board)
    finally:
        board.close()

import numpy as np
import sounddevice as sd
from pynput import keyboard
import os
import json
import threading

sample_rate = 44100
base_freq = 440
amplitude = 0.2

vibrato_rate = 5.0
vibrato_depth = 0.0
tremolo_rate = 5.0
tremolo_depth = 0.0

vibrato_up = False
vibrato_down = False
tremolo_up = False
tremolo_down = False

vibrato_speed = 2.0
tremolo_speed = 2.0

global_time = 0

script_folder = os.path.dirname(os.path.abspath(__file__))
json_path = os.path.join(script_folder, "keymaps.json")

with open(json_path, "r") as book:
    all_keymaps = json.load(book)

current_keymap_name = "Asc"
key_map = all_keymaps[current_keymap_name]

active_notes = {}
physically_pressed = set()
current_octave = 0
sustain_active = False
notes_lock = threading.Lock()

def set_keymap(name):
    global current_keymap_name, key_map
    current_keymap_name = name
    key_map = all_keymaps[current_keymap_name]
    print(f"Switched to keymap: {current_keymap_name}")

def next_keymap():
    names = list(all_keymaps.keys())
    current_index = names.index(current_keymap_name)
    next_index = (current_index + 1) % len(names)
    set_keymap(names[next_index])

def audio_callback(outdata, frames, time, status):
    global global_time
    global vibrato_depth, tremolo_depth
    global vibrato_up, vibrato_down, tremolo_up, tremolo_down

    block = np.zeros(frames)
    t_global = (global_time + np.arange(frames)) / sample_rate

    vibrato_lfo = np.sin(2 * np.pi * vibrato_rate * t_global)
    tremolo_lfo = np.sin(2 * np.pi * tremolo_rate * t_global)

    dt = frames / sample_rate

    if vibrato_up:
        vibrato_depth += vibrato_speed * dt
    if vibrato_down:
        vibrato_depth -= vibrato_speed * dt
    if tremolo_up:
        tremolo_depth += tremolo_speed * dt
    if tremolo_down:
        tremolo_depth -= tremolo_speed * dt

    vibrato_depth = np.clip(vibrato_depth, 0, 0.05)
    tremolo_depth = np.clip(tremolo_depth, 0, 1)

    with notes_lock:
        for freq in list(active_notes.keys()):
            phase = active_notes[freq]
            freq_mod = freq * (1 + vibrato_depth * vibrato_lfo)
            phase_inc = freq_mod / sample_rate
            phase_array = phase + np.cumsum(phase_inc)
            wave = np.sin(2 * np.pi * phase_array)
            active_notes[freq] = phase_array[-1]

            if tremolo_depth > 0:
                amp_mod = 1.0 + tremolo_depth * tremolo_lfo
                block += amplitude * amp_mod * wave
            else:
                block += amplitude * wave

    global_time += frames
    outdata[:] = block.reshape(-1, 1)

def on_press(key):
    global current_octave, sustain_active
    global vibrato_up, vibrato_down, tremolo_up, tremolo_down

    if key == keyboard.Key.enter:
        next_keymap()
        return

    if key == keyboard.Key.esc:
        print("--- Prog:End ---")
        return False

    if key in (keyboard.Key.shift, keyboard.Key.shift_l, keyboard.Key.shift_r):
        sustain_active = not sustain_active
        print(f"Sustain: {'ON' if sustain_active else 'OFF'}")

        if not sustain_active:
            with notes_lock:
                for freq in list(active_notes.keys()):
                    if freq not in physically_pressed:
                        del active_notes[freq]
        return

    try:
        k = key.char.lower()

        if k == '8':
            vibrato_up = True
            return
        if k == '7':
            vibrato_down = True
            return
        if k == '0':
            tremolo_up = True
            return
        if k == '9':
            tremolo_down = True
            return

        octave_map = {
            '1': -2,
            '2': -1,
            '3': 0,
            '4': 1,
            '5': 2,
            '6': 3
        }

        if k in octave_map:
            current_octave = octave_map[k]
            print(f"Octave set to: {current_octave}")
            return

        if k in key_map:
            step = key_map[k] + (current_octave * 31)
            freq = base_freq * (2 ** (step / 31))

            physically_pressed.add(freq)
            with notes_lock:
                if freq not in active_notes:
                    active_notes[freq] = 0

    except AttributeError:
        pass

def on_release(key):
    global vibrato_up, vibrato_down, tremolo_up, tremolo_down

    if key in (keyboard.Key.shift, keyboard.Key.shift_l, keyboard.Key.shift_r):
        return

    try:
        k = key.char.lower()

        if k == '8':
            vibrato_up = False
            return
        if k == '7':
            vibrato_down = False
            return
        if k == '0':
            tremolo_up = False
            return
        if k == '9':
            tremolo_down = False
            return

        if k in key_map:
            step = key_map[k] + (current_octave * 31)
            freq = base_freq * (2 ** (step / 31))

            if freq in physically_pressed:
                physically_pressed.remove(freq)

            if not sustain_active:
                with notes_lock:
                    if freq in active_notes:
                        del active_notes[freq]

    except AttributeError:
        pass

stream = sd.OutputStream(
    channels=1,
    callback=audio_callback,
    samplerate=sample_rate
)

print("--- 31-EDO Microtonal Synth ---")
print("Controls:")
print("- Keys, Z to [: Play notes")
print("- ENTER: Swap keymaps")
print("- Keys, 1 to 6: Set Octave (-2 to +3)")
print("- SHIFT: Sustain notes")
print("- 7 or 8: Vibrato Down / Up (hold)")
print("- 9 or 0: Tremolo Down / Up (hold)")
print("- ESC: Quit")

with stream:
    with keyboard.Listener(on_press=on_press, on_release=on_release) as listener:
        listener.join()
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


# pressed_keys maps physical keyboard key -> note data
pressed_keys = {}

# active_notes maps physical keyboard key -> note data
active_notes = {}

current_octave = 0
sustain_active = False
notes_lock = threading.Lock()


timbres = ["sine", "warm", "bright", "hollow", "square"]
current_timbre_index = 0
current_timbre = timbres[current_timbre_index]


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


def next_timbre():
    global current_timbre_index, current_timbre
    current_timbre_index = (current_timbre_index + 1) % len(timbres)
    current_timbre = timbres[current_timbre_index]
    print(f"Timbre for new notes: {current_timbre}")


def make_wave(phase_array, timbre):
    base = 2 * np.pi * phase_array

    if timbre == "sine":
        wave = np.sin(base)

    elif timbre == "warm":
        wave = (
            1.0 * np.sin(base) +
            0.3 * np.sin(2 * base) +
            0.15 * np.sin(3 * base)
        ) * 0.7

    elif timbre == "bright":
        wave = (
            1.0 * np.sin(base) +
            0.7 * np.sin(2 * base) +
            0.5 * np.sin(3 * base) +
            0.3 * np.sin(4 * base)
        ) * 0.45

    elif timbre == "hollow":
        wave = (
            1.0 * np.sin(base) +
            0.5 * np.sin(3 * base) +
            0.25 * np.sin(5 * base)
        ) * 0.6

    elif timbre == "square":
        wave = np.sign(np.sin(base)) * 0.4

    else:
        wave = np.sin(base)

    return wave


def audio_callback(outdata, frames, time, status):
    global global_time
    global vibrato_depth, tremolo_depth
    global vibrato_up, vibrato_down, tremolo_up, tremolo_down

    if status:
        print(status)

    block = np.zeros(frames, dtype=np.float32)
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
        for k in list(active_notes.keys()):
            note_data = active_notes[k]

            freq = note_data["freq"]
            phase = note_data["phase"]
            timbre = note_data["timbre"]

            freq_mod = freq * (1 + vibrato_depth * vibrato_lfo)
            phase_inc = freq_mod / sample_rate
            phase_array = phase + np.cumsum(phase_inc)

            wave = make_wave(phase_array, timbre)
            note_data["phase"] = phase_array[-1]

            if tremolo_depth > 0:
                amp_mod = 1.0 + tremolo_depth * tremolo_lfo
                block += amplitude * amp_mod * wave
            else:
                block += amplitude * wave

    block = np.clip(block, -1.0, 1.0)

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
                for k in list(active_notes.keys()):
                    if k not in pressed_keys:
                        del active_notes[k]
        return

    try:
        k = key.char.lower()

        if k == "'":
            next_timbre()
            return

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
            if k in pressed_keys:
                return

            step = key_map[k] + (current_octave * 31)
            freq = base_freq * (2 ** (step / 31))

            note_data = {
                "freq": freq,
                "phase": 0.0,
                "timbre": current_timbre
            }

            pressed_keys[k] = note_data

            with notes_lock:
                active_notes[k] = {
                    "freq": freq,
                    "phase": 0.0,
                    "timbre": current_timbre
                }

    except AttributeError:
        pass


def on_release(key):
    global vibrato_up, vibrato_down, tremolo_up, tremolo_down

    if key in (keyboard.Key.shift, keyboard.Key.shift_l, keyboard.Key.shift_r):
        return

    try:
        k = key.char.lower()

        if k == "'":
            return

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

        if k in pressed_keys:
            del pressed_keys[k]

            if not sustain_active:
                with notes_lock:
                    if k in active_notes:
                        del active_notes[k]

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
print("- ' : Switch timbre for new notes")
print("- Keys, 1 to 6: Set Octave (-2 to +3)")
print("- SHIFT: Sustain notes")
print("- 7 or 8: Vibrato Down / Up (hold)")
print("- 9 or 0: Tremolo Down / Up (hold)")
print("- ESC: Quit")
print(f"Current timbre for new notes: {current_timbre}")


with stream:
    with keyboard.Listener(on_press=on_press, on_release=on_release) as listener:
        listener.join()
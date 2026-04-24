import numpy as np
import sounddevice as sd
from pynput import keyboard
import threading
 
# Configuration
sample_rate = 44100
base_freq = 442
amplitude = 0.2
 
key_map = {
    'z': 0, 'x': 1, 'c': 2, 'v': 3, 'b': 4, 'n': 5, 'm': 6, ',': 7, '.': 8, '/': 9,
    'a': 10, 's': 11, 'd': 12, 'f': 13, 'g': 14, 'h': 15, 'j': 16, 'k': 17, 'l': 18, ';': 19,
    'q': 20, 'w': 21, 'e': 22, 'r': 23, 't': 24, 'y': 25, 'u': 26, 'i': 27, 'o': 28, 'p': 29, '[': 30
}
 
# State Management
active_notes = {}  # {frequency_key: phase_accumulator}
physically_pressed = set()  # Tracks keys currently held down
current_octave = 0  # 0 is baseline, 1 is +1 octave, -1 is -1 octave, etc.
sustain_active = False
notes_lock = threading.Lock()
 
def audio_callback(outdata, frames, time, status):
    block = np.zeros(frames)
    with notes_lock:
        for freq_key in list(active_notes.keys()):
            # freq_key is the actual calculated frequency
            t = (active_notes[freq_key] + np.arange(frames)) / sample_rate
            block += amplitude * np.sin(2 * np.pi * freq_key * t)
            active_notes[freq_key] += frames
    outdata[:] = block.reshape(-1, 1)
 
def on_press(key):
    global current_octave, sustain_active
    
    # Handle Shift (Sustain)
    if key == keyboard.Key.shift or key == keyboard.Key.shift_r:
        sustain_active = True
        return
 
    try:
        # Handle Octave Change (Numbers 0-9)
        if hasattr(key, 'char') and key.char.isdigit():
            current_octave = int(key.char) - 4  # Map '4' to octave 0
            print(f"Octave set to: {current_octave}")
            return
 
        # Handle Note Play
        k = key.char
        if k in key_map:
            step = key_map[k] + (current_octave * 31)
            freq = base_freq * (2 ** (step / 31))
            
            physically_pressed.add(freq)
            with notes_lock:
                if freq not in active_notes:
                    active_notes[freq] = 0
    except (AttributeError, ValueError):
        pass
 
def on_release(key):
    global sustain_active
    
    if key == keyboard.Key.esc:
        return False
 
    # Handle Shift Release
    if key == keyboard.Key.shift or key == keyboard.Key.shift_r:
        sustain_active = False
        # Remove any notes that are no longer physically held
        with notes_lock:
            for freq in list(active_notes.keys()):
                if freq not in physically_pressed:
                    del active_notes[freq]
        return
 
    try:
        k = key.char
        if k in key_map:
            step = key_map[k] + (current_octave * 31)
            freq = base_freq * (2 ** (step / 31))
            
            if freq in physically_pressed:
                physically_pressed.remove(freq)
            
            # Only stop the sound if sustain is OFF
            if not sustain_active:
                with notes_lock:
                    if freq in active_notes:
                        del active_notes[freq]
    except (AttributeError, ValueError):
        pass
 
stream = sd.OutputStream(channels=1, callback=audio_callback, samplerate=sample_rate)
 
print("--- 31-EDO Microtonal Synth ---")
print("Controls:")
print("- Keys Z through [: Play notes")
print("- Numbers 0-9: Change Octave (4 is default)")
print("- SHIFT: Sustain notes")
print("- ESC: Quit")
 
with stream:
    with keyboard.Listener(on_press=on_press, on_release=on_release) as listener:
        listener.join()
import json
import os
import threading
from dataclasses import dataclass, field

import numpy as np
import sounddevice as sd
from pynput import keyboard


@dataclass
class SynthConfig:
    sample_rate: int = 44100
    base_freq: float = 440.0
    amplitude: float = 0.2
    steps_per_octave: int = 31


@dataclass
class ModulationState:
    vibrato_rate: float = 5.0
    vibrato_depth: float = 0.0
    tremolo_rate: float = 5.0
    tremolo_depth: float = 0.0

    vibrato_up: bool = False
    vibrato_down: bool = False
    tremolo_up: bool = False
    tremolo_down: bool = False

    vibrato_speed: float = 2.0
    tremolo_speed: float = 2.0


class KeymapManager:
    def __init__(self, json_path: str, default_name: str = "Asc"):
        self.json_path = json_path
        self.all_keymaps = self._load_keymaps()
        if default_name not in self.all_keymaps:
            raise ValueError(f"Default keymap '{default_name}' not found in keymaps.json")
        self.current_name = default_name

    def _load_keymaps(self):
        with open(self.json_path, "r") as book:
            return json.load(book)

    @property
    def current_map(self):
        return self.all_keymaps[self.current_name]

    def set_keymap(self, name: str):
        if name not in self.all_keymaps:
            raise ValueError(f"Keymap '{name}' not found")
        self.current_name = name
        print(f"Switched to keymap: {self.current_name}")

    def next_keymap(self):
        names = list(self.all_keymaps.keys())
        current_index = names.index(self.current_name)
        next_index = (current_index + 1) % len(names)
        self.set_keymap(names[next_index])

    def get_step(self, char: str):
        return self.current_map.get(char)


class SynthEngine:
    def __init__(self, config: SynthConfig, modulation: ModulationState):
        self.config = config
        self.modulation = modulation

        self.global_time = 0
        self.active_notes = {}          # frequency -> phase
        self.held_keys = {}             # key_char -> frequency
        self.notes_lock = threading.Lock()

        self.sustain_active = False
        self.current_octave = 0

    def step_to_frequency(self, step: int) -> float:
        return self.config.base_freq * (2 ** (step / self.config.steps_per_octave))

    def set_octave(self, octave: int):
        self.current_octave = octave
        print(f"Octave set to: {self.current_octave}")

    def toggle_sustain(self):
        self.sustain_active = not self.sustain_active
        print(f"Sustain: {'ON' if self.sustain_active else 'OFF'}")

        if not self.sustain_active:
            with self.notes_lock:
                active_freqs = set(self.held_keys.values())
                for freq in list(self.active_notes.keys()):
                    if freq not in active_freqs:
                        del self.active_notes[freq]

    def note_on(self, key_char: str, step: int):
        total_step = step + (self.current_octave * self.config.steps_per_octave)
        freq = self.step_to_frequency(total_step)

        self.held_keys[key_char] = freq
        with self.notes_lock:
            if freq not in self.active_notes:
                self.active_notes[freq] = 0.0

    def note_off(self, key_char: str):
        if key_char not in self.held_keys:
            return

        freq = self.held_keys[key_char]
        del self.held_keys[key_char]

        if not self.sustain_active:
            with self.notes_lock:
                if freq in self.active_notes:
                    del self.active_notes[freq]

    def update_modulation(self, dt: float):
        if self.modulation.vibrato_up:
            self.modulation.vibrato_depth += self.modulation.vibrato_speed * dt
        if self.modulation.vibrato_down:
            self.modulation.vibrato_depth -= self.modulation.vibrato_speed * dt
        if self.modulation.tremolo_up:
            self.modulation.tremolo_depth += self.modulation.tremolo_speed * dt
        if self.modulation.tremolo_down:
            self.modulation.tremolo_depth -= self.modulation.tremolo_speed * dt

        self.modulation.vibrato_depth = np.clip(self.modulation.vibrato_depth, 0, 0.05)
        self.modulation.tremolo_depth = np.clip(self.modulation.tremolo_depth, 0, 1)

    def audio_callback(self, outdata, frames, time_info, status):
        if status:
            print(status)

        block = np.zeros(frames, dtype=np.float32)
        t_global = (self.global_time + np.arange(frames)) / self.config.sample_rate

        vibrato_lfo = np.sin(2 * np.pi * self.modulation.vibrato_rate * t_global)
        tremolo_lfo = np.sin(2 * np.pi * self.modulation.tremolo_rate * t_global)

        dt = frames / self.config.sample_rate
        self.update_modulation(dt)

        with self.notes_lock:
            for freq in list(self.active_notes.keys()):
                phase = self.active_notes[freq]

                freq_mod = freq * (1 + self.modulation.vibrato_depth * vibrato_lfo)
                phase_inc = freq_mod / self.config.sample_rate
                phase_array = phase + np.cumsum(phase_inc)

                wave = np.sin(2 * np.pi * phase_array)
                self.active_notes[freq] = phase_array[-1]

                if self.modulation.tremolo_depth > 0:
                    amp_mod = 1.0 + self.modulation.tremolo_depth * tremolo_lfo
                    block += self.config.amplitude * amp_mod * wave
                else:
                    block += self.config.amplitude * wave

        self.global_time += frames
        outdata[:] = block.reshape(-1, 1)


class KeyboardController:
    def __init__(self, synth: SynthEngine, keymaps: KeymapManager):
        self.synth = synth
        self.keymaps = keymaps

        self.octave_map = {
            '1': -2,
            '2': -1,
            '3': 0,
            '4': 1,
            '5': 2,
            '6': 3
        }

    def get_char(self, key):
        try:
            if key.char is None:
                return None
            return key.char.lower()
        except AttributeError:
            return None

    def on_press(self, key):
        if key == keyboard.Key.enter:
            self.keymaps.next_keymap()
            return

        if key == keyboard.Key.esc:
            print("--- Prog:End ---")
            return False

        if key in (keyboard.Key.shift, keyboard.Key.shift_l, keyboard.Key.shift_r):
            self.synth.toggle_sustain()
            return

        k = self.get_char(key)
        if k is None:
            return

        if k == '8':
            self.synth.modulation.vibrato_up = True
            return
        if k == '7':
            self.synth.modulation.vibrato_down = True
            return
        if k == '0':
            self.synth.modulation.tremolo_up = True
            return
        if k == '9':
            self.synth.modulation.tremolo_down = True
            return

        if k in self.octave_map:
            self.synth.set_octave(self.octave_map[k])
            return

        step = self.keymaps.get_step(k)
        if step is not None:
            self.synth.note_on(k, step)

    def on_release(self, key):
        if key in (keyboard.Key.shift, keyboard.Key.shift_l, keyboard.Key.shift_r):
            return

        k = self.get_char(key)
        if k is None:
            return

        if k == '8':
            self.synth.modulation.vibrato_up = False
            return
        if k == '7':
            self.synth.modulation.vibrato_down = False
            return
        if k == '0':
            self.synth.modulation.tremolo_up = False
            return
        if k == '9':
            self.synth.modulation.tremolo_down = False
            return

        if self.keymaps.get_step(k) is not None:
            self.synth.note_off(k)


def main():
    script_folder = os.path.dirname(os.path.abspath(__file__))
    json_path = os.path.join(script_folder, "keymaps.json")

    config = SynthConfig()
    modulation = ModulationState()
    keymaps = KeymapManager(json_path, default_name="Asc")
    synth = SynthEngine(config, modulation)
    controls = KeyboardController(synth, keymaps)

    stream = sd.OutputStream(
        channels=1,
        callback=synth.audio_callback,
        samplerate=config.sample_rate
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
        with keyboard.Listener(on_press=controls.on_press, on_release=controls.on_release) as listener:
            listener.join()


if __name__ == "__main__":
    main()